%% IMU FILTER CHARACTERIZATION AND DESIGN
% Run this script from MATLAB. Requires Signal Processing Toolbox.
% Input CSV: time_s,ax,ay,az,gx,gy,gz[,sequence]
% Set Fs to the ACTUAL acquisition rate, not the UART receive rate.
% Record all files with the same ODR, sensor ranges and internal filters.
% Results: AnalysisResults/ (CSV tables, plots, MATLAB coefficients).
clear; clc; close all;

%% USER SETTINGS
cfg.root = fullfile(fileparts(mfilename('fullpath')), 'Data');
if ~isfolder(cfg.root) && isfolder('Data'), cfg.root = 'Data'; end
cfg.Fs = 6660;                       % verified native acquisition rate (Hz)
cfg.movement = {'square','triangle','stroke'};
% Add 'circle' when genuine motion recordings replace diagnostic captures.
cfg.table = {'idle_table','idle table','idle-table'};
cfg.hand  = {'idle_hand','idle hand','idle-hand'};
% Old generic 'idle' folder is intentionally NOT used as a noise reference.
cfg.verifiedRate = false;           % set true ONLY after hardware rate verification
cfg.legacyDedup = false;            % diagnostic only; never used for final design
cfg.legacyDuration = 3;             % seconds, only for legacyDedup mode
cfg.rawInt16 = true;                % false if CSV uses physical units rather than raw int16
cfg.maxRepeatFraction = 0.10;       % flag suspicious identical adjacent 6-axis rows
cfg.rateTolerance = 0.10;           % allowed relative host-rate mismatch
cfg.segmentSeconds = 1;             % Welch segment duration, common for all files
cfg.smoothHz = 3;                   % smooth PSD before motion/noise comparison
cfg.motionAboveNoise_dB = 3;        % require PSD >= 2x table noise to count as motion
cfg.axisMinSNR_dB = 3;              % ignore axes with little movement above noise
cfg.passEnergy = 0.95;              % preserve this fraction of estimated movement energy
cfg.stopEnergy = 0.99;              % stopband starts after most motion energy
cfg.capturePercentile = 100;        % 100 = worst observed capture, 90 = more robust
cfg.minTransitionHz = 10;           % engineering minimum, not a measured noise boundary
cfg.roundHz = 5;                    % round band edges upward
cfg.Rp = 1;                         % passband ripple / max IIR loss (dB)
cfg.As = 40;                        % minimum stopband attenuation (dB)
cfg.samplesPerPeriod = 10;          % desired minimum at passband edge
cfg.nyquistFraction = 0.8;          % reserve 20% Nyquist guard band
cfg.candidateRates = [104 208 416 833 1666 3333 6660];
cfg.maxFIROrder = 2048;
cfg.firFrac = 17;                   % coefficient fractional bits
cfg.iirFrac = 24;                   % coefficient fractional bits
% Trajectory preview: relative dead reckoning, not absolute position truth.
cfg.trajectory.enabled = true;
cfg.trajectory.maxPerClass = 3;     % Inf = every accepted movement capture
cfg.trajectory.classes = {};        % empty = all accepted movement classes
cfg.trajectory.plane = 'pca';       % common best-fit plane for freehand motion
% No stationary prefix/suffix assumed. Gyro bias comes from idle_table.
% Initial velocity is unobservable from IMU alone: choose a common value
% (world-frame m/s). Zero is a reference assumption, NOT detected rest.
cfg.trajectory.initialVelocity_mps = [0 0 0];
% Optional known accelerometer offset from independent multi-pose calibration.
cfg.trajectory.accelBias_mps2 = [0 0 0];
% Optional known direction of world-up in the initial sensor frame.
% Empty = robust full-capture estimate in the gyro-stabilized frame.
cfg.trajectory.initialUp = [];
% Correct known filter DC gain for physical-unit trajectory reconstruction.
cfg.trajectory.correctDCGain = true;
cfg.trajectory.accelGPerLSB = 0.000122; % matches repo DataVisualizer.py; VERIFY sensor range
cfg.trajectory.gyroDegPerLSB = 0.00875; % matches repo DataVisualizer.py; VERIFY sensor range
% If rawInt16=false, trajectory expects acceleration in m/s^2 and gyro in deg/s.
cfg.output = fullfile(fileparts(mfilename('fullpath')), 'AnalysisResults', ...
    ['run_' datestr(now,'yyyymmdd_HHMMSSFFF')]); % separate outputs on every run

%% 1. LOAD AND CHECK DATA
assert(isfolder(cfg.root), 'Data folder not found: %s', cfg.root);
assert(cfg.Fs>0 && cfg.segmentSeconds>0 && cfg.passEnergy>0 && ...
    cfg.passEnergy<cfg.stopEnergy && cfg.stopEnergy<1, 'Invalid analysis settings.');
assert(exist('pwelch','file')==2 && exist('firpm','file')==2, ...
    'Signal Processing Toolbox is required.');
if ~isfolder(cfg.output), mkdir(cfg.output); end
fprintf('Output folder: %s\n',cfg.output);
if cfg.legacyDedup
    warning(['LEGACY MODE: identical rows removed and uniform timing assumed. ' ...
        'Spectra are diagnostic only. No filter or sampling-rate recommendation will be made.']);
elseif ~cfg.verifiedRate
    warning(['Nominal Fs is not marked verified. Recommendations are PROVISIONAL. ' ...
        'Check the hardware sample rate and continuity first.']);
end

folders = dir(cfg.root); folders = folders([folders.isdir]);
records = struct('name',{},'class',{},'kind',{},'x',{},'fs',{});
checks = struct('File',{},'Class',{},'Rows',{},'UsedRows',{},'RepeatPct',{}, ...
    'RepeatedTimePct',{},'HostRate_Hz',{},'SequenceFaults',{},'RailPct',{}, ...
    'Used',{},'Reason',{});
axesNames = {'ax','ay','az','gx','gy','gz'};
for d = 1:numel(folders)
    name = folders(d).name;
    if any(strcmpi(name,cfg.table)), kind = 'table'; cls = 'idle_table';
    elseif any(strcmpi(name,cfg.hand)), kind = 'hand'; cls = 'idle_hand';
    elseif any(strcmpi(name,cfg.movement)), kind = 'movement'; cls = lower(name);
    else, continue;
    end
    files = dir(fullfile(cfg.root,name,'*.csv'));
    for k=1:numel(files)
        file=fullfile(files(k).folder,files(k).name);
        try
            T=readtable(file,'VariableNamingRule','preserve');
            v=lower(string(T.Properties.VariableNames));
            [found,ix]=ismember(string(axesNames),v);
            assert(all(found),'Missing required axis columns.');
            x=double(T{:,ix}); n=size(x,1);
            assert(n>=3 && all(isfinite(x(:))),'Too few rows or nonfinite measurements.');
            same=[false; all(diff(x,1,1)==0,2)];
            repeat=100*mean(same(2:end));
            rail=NaN;
            if cfg.rawInt16, rail=100*mean(abs(x(:))>=32700); end
            hostRate=NaN; timeRepeat=NaN; faults=NaN; badTime=false;
            ti=find(ismember(v,["time_s","timestamp_s","timestamp"]),1);
            if ~isempty(ti)
                t=double(T{:,ti}); dt=diff(t);
                if all(isfinite(t)) && t(end)>t(1)
                    hostRate=(n-1)/(t(end)-t(1));
                    timeRepeat=100*mean(dt==0); badTime=any(dt<0);
                else, badTime=true;
                end
            end
            si=find(ismember(v,["sequence","seq","sample_index","sample_sequence"]),1);
            if ~isempty(si)
                seq=double(T{:,si}); ds=diff(seq);
                % Support unsigned 32-bit sequence wrap.
                ds(ds<0)=ds(ds<0)+2^32;
                faults=sum(~isfinite(ds) | ds~=1);
            end
            reason="OK"; used=true; fs=cfg.Fs;
            if cfg.legacyDedup
                x=x(~same,:); fs=size(x,1)/cfg.legacyDuration;
                reason="Legacy timing assumption; diagnostic only";
            elseif isfinite(faults) && faults>0
                used=false; reason="Nonconsecutive sequence numbers";
            elseif repeat>100*cfg.maxRepeatFraction
                used=false; reason="Excessive identical adjacent samples";
            elseif badTime
                used=false; reason="Invalid/nonmonotonic timestamps";
            elseif isfinite(hostRate) && abs(hostRate/cfg.Fs-1)>cfg.rateTolerance
                used=false; reason="Host receive rate inconsistent with configured Fs";
            end
            if size(x,1)<max(16,ceil(fs*cfg.segmentSeconds))
                used=false; reason="Recording too short for Welch segment";
            end
            if used
                records(end+1)=struct('name',files(k).name,'class',cls, ...
                    'kind',kind,'x',x,'fs',fs); %#ok<SAGROW>
            end
            checks(end+1)=struct('File',string(files(k).name),'Class',string(cls), ...
                'Rows',n,'UsedRows',size(x,1)*used,'RepeatPct',repeat, ...
                'RepeatedTimePct',timeRepeat,'HostRate_Hz',hostRate, ...
                'SequenceFaults',faults,'RailPct',rail,'Used',used,'Reason',reason); %#ok<SAGROW>
        catch ME
            warning('Skipping %s: %s', file, ME.message);
        end
    end
end
assert(~isempty(checks),'No readable CSV files found in recognized folders.');
quality=struct2table(checks); writetable(quality,fullfile(cfg.output,'data_quality.csv'));
disp(quality(:,{'Class','Rows','RepeatPct','HostRate_Hz','SequenceFaults','RailPct','Used','Reason'}));
if any(quality.RailPct>0.1), warning('Near-rail raw values detected. Check sensor range/clipping before interpreting bandwidth.'); end
assert(~isempty(records),'No usable files. Inspect data_quality.csv and fix acquisition.');
classes=unique(string({records.class}),'stable');
kind=string({records.kind}); movement=find(kind=="movement"); tableIdx=find(kind=="table"); handIdx=find(kind=="hand");
assert(~isempty(movement),'At least one movement folder with valid recordings is required.');
assert(~isempty(tableIdx),'A valid idle_table noise reference is required. Do not substitute idle_hand.');
if numel(tableIdx)<3, warning('Fewer than three valid idle_table recordings. Noise estimate is uncertain.'); end
if isempty(handIdx), warning('No idle_hand recordings; hand tremor cannot be assessed.'); end
missing=setdiff(string(cfg.movement),classes);
if ~isempty(missing), fprintf('Movement classes not covered: %s\n',strjoin(missing,', ')); end
if any(isnan(quality.SequenceFaults(quality.Used))) && ~cfg.legacyDedup
    warning('Some files lack sequence numbers; missing or duplicate events cannot be ruled out.');
end

%% 2. WELCH POWER SPECTRAL DENSITY
% One-sided PSD, raw counts^2/Hz. Never sum accelerometer and gyro powers.
% Use a shared frequency grid; no extrapolation past any recording Nyquist.
minFs=min([records.fs]);
f=(0:1/cfg.segmentSeconds:floor(minFs/2*cfg.segmentSeconds)/cfg.segmentSeconds)';
P=zeros(numel(f),6,numel(records));
for k=1:numel(records)
    x=records(k).x; fs=records(k).fs;
    x=x-mean(x,1); % remove constant gravity/bias for spectral analysis only
    L=round(cfg.segmentSeconds*fs); nfft=2^nextpow2(max(L,16));
    [p,ff]=pwelch(x,hann(L,'periodic'),floor(L/2),nfft,fs);
    P(:,:,k)=interp1(ff,p,f,'linear');
end
% All files get equal weight regardless of recording duration.
noise=median(P(:,:,tableIdx),3);
if ~isempty(handIdx), hand=median(P(:,:,handIdx),3); else, hand=[]; end
smoothBins=max(1,round(cfg.smoothHz/(f(2)-f(1))));
noiseS=movmean(noise,smoothBins,1);

fig=figure('Name','Measured PSD','Color','w'); tiledlayout(3,2);
for a=1:6
    nexttile; hold on;
    for c=classes(:).'
        idx=find(string({records.class})==c);
        semilogy(f(2:end),max(median(P(2:end,a,idx),3),realmin),'LineWidth',1.2,'DisplayName',c);
    end
    grid on; title(upper(axesNames{a})); xlabel('Frequency (Hz)'); ylabel('counts^2/Hz');
    xlim([f(2) f(end)]); set(gca,'XScale','log');
    if a==1, legend('Interpreter','none','Location','best'); end
end
savePlot(fig,cfg.output,'01_measured_psd');

%% 3. ESTIMATE MOVEMENT BANDWIDTH PER CAPTURE AND AXIS
% Estimate motion PSD as positive excess over table noise, only where the
% smoothed moving PSD exceeds the noise floor by a configurable margin.
% This is a heuristic, not a separation of true motion from all noise.
rows=struct('Class',{},'File',{},'Axis',{},'MovementToNoise_dB',{}, ...
    'Informative',{},'F95_Hz',{},'F99_Hz',{},'PassEnergy_Hz',{},'StopEnergy_Hz',{});
E=zeros(size(P)); informative=false(numel(records),6);
for k=movement(:).'
    ps=movmean(P(:,:,k),smoothBins,1);
    excess=max(ps-noiseS,0);
    excess(ps < noiseS*10^(cfg.motionAboveNoise_dB/10))=0;
    excess(1,:)=0; % exclude DC
    E(:,:,k)=excess;
    for a=1:6
        pn=trapz(f,noiseS(:,a)); pm=trapz(f,ps(:,a));
        snr=10*log10(max(pm-pn,realmin)/max(pn,realmin));
        informative(k,a)=snr>=cfg.axisMinSNR_dB && trapz(f,excess(:,a))>0;
        q=nan(1,4);
        if informative(k,a)
            q=[energyFreq(f,excess(:,a),.95),energyFreq(f,excess(:,a),.99), ...
                energyFreq(f,excess(:,a),cfg.passEnergy),energyFreq(f,excess(:,a),cfg.stopEnergy)];
        end
        rows(end+1)=struct('Class',string(records(k).class),'File',string(records(k).name), ...
            'Axis',string(axesNames{a}),'MovementToNoise_dB',snr,'Informative',informative(k,a), ...
            'F95_Hz',q(1),'F99_Hz',q(2),'PassEnergy_Hz',q(3),'StopEnergy_Hz',q(4)); %#ok<SAGROW>
    end
end
bands=struct2table(rows); writetable(bands,fullfile(cfg.output,'movement_bandwidth.csv'));
mc=unique(bands.Class,'stable');
summary=table('Size',[numel(mc),5],'VariableTypes',{'string','double','double','double','double'}, ...
    'VariableNames',{'Class','Captures','InformativeAxes','PassEdge_Hz','StopEdge_Hz'});
for i=1:numel(mc)
    ii=bands.Class==mc(i); b=bands(ii,:); names=unique(b.File);
    qp=nan(numel(names),1); qs=qp;
    for j=1:numel(names)
        ix=b.File==names(j) & b.Informative;
        if any(ix), qp(j)=max(b.PassEnergy_Hz(ix)); qs(j)=max(b.StopEnergy_Hz(ix)); end
    end
    summary(i,:)={mc(i),numel(names),sum(b.Informative),percentile(qp,cfg.capturePercentile),percentile(qs,cfg.capturePercentile)};
    if numel(names)<5, warning('Class %s has fewer than five valid captures.',mc(i)); end
end
writetable(summary,fullfile(cfg.output,'class_bandwidth.csv')); disp(summary);
assert(any(isfinite(summary.PassEdge_Hz)),'No movement axes are distinguishable from table noise.');
if any(~isfinite(summary.PassEdge_Hz)), warning('At least one movement class lacks informative data; inspect class_bandwidth.csv.'); end
fp=ceil(max(summary.PassEdge_Hz,[],'omitnan')/cfg.roundHz)*cfg.roundHz;
fsb=ceil(max([max(summary.StopEdge_Hz,[],'omitnan'),fp+cfg.minTransitionHz])/cfg.roundHz)*cfg.roundHz;
fp=max(fp,cfg.roundHz); fsb=max(fsb,fp+cfg.minTransitionHz);

fig=figure('Name','Movement and noise comparison','Color','w'); tiledlayout(3,2);
for a=1:6
    nexttile; hold on;
    for i=1:numel(mc)
        idx=movement(string({records(movement).class})==mc(i));
        ps=median(P(:,:,idx),3);
        ratio=10*log10(max(movmean(ps(:,a),smoothBins),realmin)./max(noiseS(:,a),realmin));
        semilogx(f(2:end),ratio(2:end),'DisplayName',mc(i),'LineWidth',1.2);
    end
    if ~isempty(hand)
        ratio=10*log10(max(movmean(hand(:,a),smoothBins),realmin)./max(noiseS(:,a),realmin));
        semilogx(f(2:end),ratio(2:end),'--','DisplayName','idle_hand');
    end
    yline(cfg.motionAboveNoise_dB,':','Motion threshold','HandleVisibility','off');
    xline(fp,'--','Fp','HandleVisibility','off'); xline(fsb,':','Fstop','HandleVisibility','off');
    title(upper(axesNames{a})); xlabel('Frequency (Hz)'); ylabel('PSD / table noise (dB)'); grid on;
    if a==1, legend('Interpreter','none','Location','best'); end
end
savePlot(fig,cfg.output,'02_motion_to_noise');

fig=figure('Name','Cumulative movement energy','Color','w'); tiledlayout(3,2);
for a=1:6
    nexttile; hold on;
    for i=1:numel(mc)
        idx=movement(string({records(movement).class})==mc(i));
        for k=idx(:).'
            if ~informative(k,a), continue; end
            c=cumtrapz(f,E(:,a,k)); plot(f,c/c(end)*100,'Color',[.65 .65 .65],'HandleVisibility','off');
        end
    end
    yline(100*cfg.passEnergy,'--'); yline(100*cfg.stopEnergy,':');
    xline(fp,'--','Fp'); xline(fsb,':','Fstop');
    xlim([0 min(f(end),max(100,2*fsb))]); ylim([0 101]); grid on;
    title(upper(axesNames{a})); xlabel('Frequency (Hz)'); ylabel('Estimated motion energy (%)');
end
savePlot(fig,cfg.output,'03_cumulative_motion_energy');

fprintf('\nEstimated passband edge: %.1f Hz; stopband edge: %.1f Hz\n',fp,fsb);
fprintf('Edges are based on %.0f%% / %.0f%% estimated motion energy, %.0fth capture percentile.\n',100*cfg.passEnergy,100*cfg.stopEnergy,cfg.capturePercentile);
if cfg.legacyDedup
    fprintf('Legacy analysis only: no reliable filter design or sampling-rate recommendation.\n'); return;
end
if fsb>cfg.nyquistFraction*cfg.Fs/2
    warning('Estimated stopband near acquisition Nyquist. Need wider-band characterization or revised thresholds.'); return;
end

%% 4. COMPARE CANDIDATE SAMPLE RATES AND DESIGN BOTH FILTERS
% Require samples-per-period and Nyquist margin. Also check movement energy
% retained below the guarded candidate Nyquist, using all informative axes.
% This is spectral screening, not actual sensor performance at lower ODR.
rates=unique([cfg.candidateRates cfg.Fs]); rates=rates(rates<=cfg.Fs);
result=struct('Fs_Hz',{},'SamplesPerPeriod',{},'GuardedNyquist_Hz',{}, ...
    'WorstMotionBelowGuard_pct',{},'Eligible',{},'FIR_Order',{},'IIR_Order',{}, ...
    'FIR_Ripple_dB',{},'FIR_StopAtten_dB',{},'IIR_PassLoss_dB',{},'IIR_StopAtten_dB',{}, ...
    'FIR_Delay_ms',{},'IIR_DC_Delay_ms',{},'FIR_NoiseRMS_Reduction_dB',{}, ...
    'IIR_NoiseRMS_Reduction_dB',{},'FIR_WorstMotionRMS_pct',{},'IIR_WorstMotionRMS_pct',{},'Status',{});
designs=struct('Fs',{},'b',{},'sos',{},'Fc',{},'f',{},'Hfir',{},'Hiir',{});
for fs=rates(:).'
    guard=cfg.nyquistFraction*fs/2;
    keep=motionBelow(f,E,informative,guard);
    eligible=fs/fp>=cfg.samplesPerPeriod && guard>=fsb && keep>=cfg.stopEnergy;
    r=struct('Fs_Hz',fs,'SamplesPerPeriod',fs/fp,'GuardedNyquist_Hz',guard, ...
        'WorstMotionBelowGuard_pct',100*keep,'Eligible',eligible, ...
        'FIR_Order',NaN,'IIR_Order',NaN,'FIR_Ripple_dB',NaN,'FIR_StopAtten_dB',NaN, ...
        'IIR_PassLoss_dB',NaN,'IIR_StopAtten_dB',NaN,'FIR_Delay_ms',NaN,'IIR_DC_Delay_ms',NaN, ...
        'FIR_NoiseRMS_Reduction_dB',NaN,'IIR_NoiseRMS_Reduction_dB',NaN, ...
        'FIR_WorstMotionRMS_pct',NaN,'IIR_WorstMotionRMS_pct',NaN,'Status',"Not eligible");
    if eligible
        try
            [b,sos,Fc,ff,hf,hi,m]=designFilters(fs,fp,fsb,cfg);
            r.FIR_Order=numel(b)-1; r.IIR_Order=m.iirOrder;
            r.FIR_Ripple_dB=m.firRipple; r.FIR_StopAtten_dB=m.firStop;
            r.IIR_PassLoss_dB=m.iirLoss; r.IIR_StopAtten_dB=m.iirStop;
            r.FIR_Delay_ms=1000*r.FIR_Order/(2*fs); r.IIR_DC_Delay_ms=m.iirDelay;
            [r.FIR_NoiseRMS_Reduction_dB,r.FIR_WorstMotionRMS_pct]=predictEffect(f,noise,E,informative,ff,hf,fs);
            [r.IIR_NoiseRMS_Reduction_dB,r.IIR_WorstMotionRMS_pct]=predictEffect(f,noise,E,informative,ff,hi,fs);
            r.Status="OK";
            designs(end+1)=struct('Fs',fs,'b',b,'sos',sos,'Fc',Fc,'f',ff,'Hfir',hf,'Hiir',hi); %#ok<SAGROW>
        catch ME
            r.Status="Design failed: "+string(ME.message); warning('%g Hz: %s',fs,ME.message);
        end
    end
    result(end+1)=r; %#ok<SAGROW>
end
rateTable=struct2table(result); writetable(rateTable,fullfile(cfg.output,'sampling_rate_comparison.csv')); disp(rateTable);
if isempty(designs), warning('No eligible rate with successful designs. Review thresholds.'); return; end
selected=designs(1); % smallest eligible rate; all designs saved for comparison
if ~cfg.verifiedRate || any(isnan(quality.SequenceFaults(quality.Used)))
    fprintf('\nPROVISIONAL recommendation (acquisition continuity not fully verified)\n');
else, fprintf('\nRecommendation for the recorded movement classes\n'); end
fprintf('Fs = %.1f Hz, Fp = %.1f Hz, Fstop = %.1f Hz, Rp = %.1f dB, As = %.1f dB\n',selected.Fs,fp,fsb,cfg.Rp,cfg.As);
fprintf('FIR order = %d, IIR cutoff = %.3f Hz, SOS = %d\n',numel(selected.b)-1,selected.Fc,size(selected.sos,1));
selRow=rateTable(rateTable.Fs_Hz==selected.Fs,:);
if min(selRow.FIR_WorstMotionRMS_pct,selRow.IIR_WorstMotionRMS_pct)<90
    warning('Predicted worst-axis motion RMS retention below 90%%. Consider increasing passEnergy/Fp and re-running.');
end

%% 5. PLOTS AND FIXED-POINT COEFFICIENTS FOR RECOMMENDED RATE
fs=selected.Fs; ff=selected.f; b=selected.b; sos=selected.sos;
qFIR=round(b*2^cfg.firFrac); qSOS=round(sos*2^cfg.iirFrac);
bq=qFIR/2^cfg.firFrac; sq=qSOS/2^cfg.iirFrac;
hfq=freqz(bq,1,ff,fs); hiq=sosResponse(sq,ff,fs);
maxPole=0;
for k=1:size(sq,1), maxPole=max(maxPole,max(abs(roots(sq(k,4:6))))); end
[mf,af]=responseMetrics(hfq,ff,fp,fsb); [mi,ai,li]=responseMetrics(hiq,ff,fp,fsb);
fprintf('Quantized FIR: ripple %.3f dB; stop %.2f dB\n',mf,af);
fprintf('Quantized IIR: ripple %.3f dB; pass loss %.3f dB; stop %.2f dB; max pole radius %.8f\n',mi,li,ai,maxPole);
if mf>cfg.Rp || af<cfg.As || li>cfg.Rp || mi>cfg.Rp || ai<cfg.As || maxPole>=1
    warning('Quantized coefficients fail one or more requirements. Increase precision or redesign.');
end
writetable(table((0:numel(b)-1)',b(:),qFIR(:),'VariableNames',{'Index','Float','Integer'}),fullfile(cfg.output,'FIR_coefficients.csv'));
writetable(array2table([sos qSOS],'VariableNames',{'b0','b1','b2','a0','a1','a2','Qb0','Qb1','Qb2','Qa0','Qa1','Qa2'}),fullfile(cfg.output,'IIR_SOS_coefficients.csv'));
fig=figure('Name','Filter response','Color','w'); tiledlayout(2,1);
nexttile; hold on; plot(ff,20*log10(max(abs(selected.Hfir),realmin)),'DisplayName','FIR');
plot(ff,20*log10(max(abs(selected.Hiir),realmin)),'DisplayName','IIR');
plot(ff,20*log10(max(abs(hfq),realmin)),'--','DisplayName','FIR quantized');
plot(ff,20*log10(max(abs(hiq),realmin)),'--','DisplayName','IIR quantized');
xline(fp,'--','Fp'); xline(fsb,':','Fstop'); yline(-cfg.As,':'); ylim([-100 3]); xlim([0 min(fs/2,2*fsb)]);
xlabel('Frequency (Hz)'); ylabel('Magnitude (dB)'); grid on; legend('Location','best');
nexttile; hold on;
fd=linspace(0,min(fp*2,fs/2*.95),1000)';
gfir=ones(size(fd))*(numel(b)-1)/2; giir=zeros(size(fd));
for k=1:size(sos,1), giir=giir+grpdelay(sos(k,1:3),sos(k,4:6),fd,fs); end
plot(fd,1000*gfir/fs,'DisplayName','FIR'); plot(fd,1000*giir/fs,'DisplayName','IIR');
xline(fp,'--'); xlabel('Frequency (Hz)'); ylabel('Group delay (ms)'); grid on; legend;
savePlot(fig,cfg.output,'04_filter_responses');

% Example waveform: use the same rate conversion and causal filters as the
% trajectory preview. No filtfilt: the FPGA implementation is causal.
k=movement(1);
[x,yf,yi]=causalStreams(records(k).x,records(k).fs,fs,b,sos);
t=(0:size(x,1)-1)'/fs;
fig=figure('Name','Causal filtering example','Color','w'); tiledlayout(3,2);
for a=1:6
    nexttile; plot(t,x(:,a),'Color',[.65 .65 .65],'DisplayName','Resampled raw'); hold on;
    plot(t,yf(:,a),'DisplayName','FIR'); plot(t,yi(:,a),'DisplayName','IIR');
    title(upper(axesNames{a})); xlabel('Time (s)'); ylabel('Raw counts'); grid on;
    if a==1, legend; end
end
sgtitle(records(k).name,'Interpreter','none'); savePlot(fig,cfg.output,'05_filtered_example');
recommendation=table(selected.Fs,fp,fsb,cfg.Rp,cfg.As,numel(b)-1, ...
    rateTable.IIR_Order(rateTable.Fs_Hz==selected.Fs),selected.Fc,cfg.firFrac,cfg.iirFrac,maxPole, ...
    ~cfg.verifiedRate || any(isnan(quality.SequenceFaults(quality.Used))), ...
    'VariableNames',{'Fs_Hz','Fp_Hz','Fstop_Hz','Rp_dB','As_dB','FIR_Order','IIR_Order', ...
    'IIR_Cutoff_Hz','FIR_FractionalBits','IIR_FractionalBits','QuantizedMaxPole','Provisional'});
writetable(recommendation,fullfile(cfg.output,'recommended_design.csv'));
save(fullfile(cfg.output,'filter_design.mat'),'cfg','fp','fsb','selected','designs','rateTable','summary','b','sos','qFIR','qSOS','maxPole');
fprintf('\nResults saved in %s\n',cfg.output);
fprintf('Noise reduction estimates use the measured table PSD below candidate Nyquist; actual lower-ODR noise and aliasing require hardware validation.\n');
fprintf('Fixed-point results check coefficients only, not internal arithmetic overflow, limit cycles or FPGA timing.\n');

%% 6. OPTIONAL 2D TRAJECTORY COMPARISON
% This uses the selected candidate rate, with anti-aliasing if downsampled.
% The unfiltered reference is BEFORE the proposed FIR/IIR, not before the
% rate-conversion anti-aliasing filter. Both paths use the same input samples.
if cfg.trajectory.enabled
    try
        trajectoryPreview(records,movement,tableIdx,selected,cfg);
    catch ME
        warning('Trajectory preview failed: %s',ME.message);
    end
end

%% LOCAL FUNCTIONS
function fq=energyFreq(f,p,q)
    c=cumtrapz(f,p); if c(end)<=0, fq=NaN; return; end
    i=find(c>=q*c(end),1); fq=f(i);
end
function q=percentile(x,p)
    x=sort(x(isfinite(x))); if isempty(x), q=NaN; return; end
    j=1+(numel(x)-1)*p/100; lo=floor(j); hi=ceil(j); q=x(lo)+(j-lo)*(x(hi)-x(lo));
end
function val=motionBelow(f,E,info,edge)
    val=1; [k,a]=find(info);
    for j=1:numel(k)
        p=E(:,a(j),k(j)); c=cumtrapz(f,p);
        if c(end)>0, val=min(val,interp1(f,c,min(edge,f(end)))/c(end)); end
    end
end
function [b,sos,Fc,ff,hf,hi,m]=designFilters(fs,fp,fsb,cfg)
    dp=(10^(cfg.Rp/20)-1)/(10^(cfg.Rp/20)+1); ds=10^(-cfg.As/20);
    % firpmord is a starting estimate; check the actual response and grow order.
    n=firpmord([fp fsb],[1 0],[dp ds],fs); n=max(2,2*ceil(n/2));
    ff=unique([linspace(0,fs/2,32769)';fp;fsb]);
    % Dense linear grid plus exact band edges; sufficient for these orders.
    while n<=cfg.maxFIROrder
        b=firpm(n,[0 fp fsb fs/2]/(fs/2),[1 1 0 0],[1 dp/ds]);
        hf=freqz(b,1,ff,fs); [r,s,l]=responseMetrics(hf,ff,fp,fsb);
        if all(isfinite(b)) && r<=cfg.Rp && s>=cfg.As && l<=cfg.Rp, break; end
        n=n+max(2,2*ceil(.03*n/2));
    end
    assert(n<=cfg.maxFIROrder,'FIR order exceeds configured limit.');
    [ni,wn]=buttord(fp/(fs/2),fsb/(fs/2),cfg.Rp,cfg.As);
    [z,p,k]=butter(ni,wn,'low'); sos=zp2sos(z,p,k);
    % A Butterworth low-pass has unity DC gain. Distribute that gain per SOS.
    for j=1:size(sos,1), sos(j,1:3)=sos(j,1:3)*sum(sos(j,4:6))/sum(sos(j,1:3)); end
    hi=sosResponse(sos,ff,fs); [ir,is,il]=responseMetrics(hi,ff,fp,fsb);
    gd=0;
    for j=1:size(sos,1)
        temp=grpdelay(sos(j,1:3),sos(j,4:6),[0 0.001],fs); gd=gd+temp(1);
    end
    assert(il<=cfg.Rp+1e-5 && is>=cfg.As-1e-5,'IIR response failed design requirements.');
    Fc=wn*fs/2;
    m=struct('iirOrder',ni,'firRipple',r,'firStop',s,'iirLoss',il,'iirStop',is,'iirRipple',ir,'iirDelay',1000*gd/fs);
end
function h=sosResponse(sos,f,fs)
    h=ones(size(f(:)));
    for j=1:size(sos,1), h=h.*freqz(sos(j,1:3),sos(j,4:6),f(:),fs); end
end
function [r,s,l]=responseMetrics(h,f,fp,fsb)
    d=20*log10(max(abs(h(:)),realmin)); pass=d(f<=fp); stop=d(f>=fsb);
    r=max(pass)-min(pass); s=-max(stop); l=max(0,-min(pass));
end
function [noiseReduction,worstMotion]=predictEffect(f,noise,E,info,ff,h,fs)
    ix=f<=fs/2; fq=f(ix); gain=abs(interp1(ff,h,fq)).^2;
    np=trapz(fq,noise(ix,:),1); nf=trapz(fq,noise(ix,:).*gain,1);
    noiseReduction=median(10*log10(max(np,realmin)./max(nf,realmin)));
    worstMotion=Inf; [k,a]=find(info);
    for j=1:numel(k)
        p=E(:,a(j),k(j)); den=trapz(f,p);
        if den>0, worstMotion=min(worstMotion,100*sqrt(trapz(fq,p(ix).*gain)/den)); end
    end
end
function savePlot(fig,folder,name)
    exportgraphics(fig,fullfile(folder,[name '.png']),'Resolution',180);
    savefig(fig,fullfile(folder,[name '.fig']));
end

function [x,yf,yi]=causalStreams(x,sourceFs,fs,b,sos)
    [p,q]=rat(fs/sourceFs,1e-8);
    if p~=q
        baseline=x(1,:);
        x=resample(x-baseline,p,q)+baseline;
    end
    % Initialize each filter at the first input's steady state.
    % FIR DC gain is preserved exactly; SOS are unity-DC-gain designs.
    x0=x(1,:); xx=x-x0;
    yf=filter(b,1,xx)+x0*sum(b);
    yi=xx;
    for j=1:size(sos,1)
        yi=filter(sos(j,1:3),sos(j,4:6),yi);
    end
    yi=yi+x0;
end

function trajectoryPreview(records,movement,tableIdx,selected,cfg)
    tc=cfg.trajectory; fs=selected.Fs; g=9.80665;
    assert(numel(tc.initialVelocity_mps)==3 && all(isfinite(tc.initialVelocity_mps)), 'Initial velocity must be a finite 3-vector.');
    assert(numel(tc.accelBias_mps2)==3 && all(isfinite(tc.accelBias_mps2)), 'Accel bias must be a finite 3-vector.');
    assert(tc.maxPerClass>=1,'maxPerClass must be at least one.');
    assert(tc.accelGPerLSB>0 && tc.gyroDegPerLSB>0,'Sensor scales must be positive.');
    folder=fullfile(cfg.output,'Trajectories');
    if ~isfolder(folder), mkdir(folder); end
    names=unique(string({records(movement).class}),'stable');
    if ~isempty(tc.classes), names=names(ismember(names,string(tc.classes))); end
    % Gyro zero-rate bias is body-frame and does not depend on sensor pose.
    % Each stationary table recording receives equal weight.
    biases=zeros(numel(tableIdx),3);
    for i=1:numel(tableIdx)
        z=physicalUnits(records(tableIdx(i)).x,cfg,g);
        biases(i,:)=mean(z(:,4:6),1);
    end
    gyroBias=median(biases,1);
    fprintf('Table-derived gyro bias [deg/s]: %.6f %.6f %.6f\n',gyroBias);
    writetable(array2table([biases;gyroBias], ...
        'VariableNames',{'gx_dps','gy_dps','gz_dps'}),fullfile(folder,'gyro_bias.csv'));
    results=struct('Class',{},'File',{},'Stream',{},'Fs_Hz',{}, ...
        'Plane',{},'GravityMethod',{},'GravityEstimateNorm_g',{}, ...
        'GravityDirectionSpread_deg',{},'PathLength_m',{},'EndpointDistance_m',{}, ...
        'EndSpeed_mps',{},'ProjectedPathLength_m',{}, ...
        'ProjectedEndpointDistance_m',{});
    labels={'Raw (at selected rate)','FIR','IIR'};
    colors=[.30 .30 .30; .00 .45 .74; .85 .33 .10];
    for c=names(:).'
        ii=movement(string({records(movement).class})==c);
        ii=ii(1:min(numel(ii),tc.maxPerClass));
        for k=ii(:).'
            rec=records(k);
            try
                [x,yf,yi]=causalStreams(rec.x,rec.fs,fs,selected.b,selected.sos);
                t=(0:size(x,1)-1)'/fs;
                assert(numel(t)>=3,'Capture too short for trajectory.');
                streams={x,yf,yi};
                dcGain=[1 sum(selected.b) prod(sum(selected.sos(:,1:3),2)./sum(selected.sos(:,4:6),2))];
                if tc.correctDCGain
                    assert(all(isfinite(dcGain)) && all(dcGain>0),'Invalid filter DC gain.');
                else
                    dcGain=ones(1,3);
                end
                for j=1:3
                    streams{j}=physicalUnits(streams{j}/dcGain(j),cfg,g);
                    streams{j}(:,1:3)=streams{j}(:,1:3)-reshape(tc.accelBias_mps2,1,3);
                    streams{j}(:,4:6)=streams{j}(:,4:6)-gyroBias;
                end
                % Stabilize raw acceleration in the initial body frame.
                % Estimate one common world-up direction from ALL samples.
                % No part of the recording is assumed to be stationary.
                ref=rotateSpecificForce(streams{1},t,eye(3));
                [up,gravityNorm,gravitySpread,gravityMethod]=estimateUp(ref,tc,g);
                R0=alignUp(up);
                if abs(gravityNorm-1)>0.2 || gravitySpread>30
                    warning('%s: uncertain gravity estimate (norm %.2f g, spread %.1f deg).',rec.name,gravityNorm,gravitySpread);
                end
                % All streams share physical calibration, initial orientation,
                % initial velocity and fixed gravity. No terminal constraints.
                P=cell(1,3); V=P; A=P; endSpeed=zeros(1,3);
                for j=1:3
                    [P{j},V{j},A{j},endSpeed(j)]=deadReckon(streams{j},t,R0,g,tc.initialVelocity_mps);
                end
                % One plane derived from raw trajectory, never independently
                % fitted to each stream or forced to match a target shape.
                B=projectionBasis(tc.plane,P{1});
                XY=cellfun(@(p)p*B,P,'UniformOutput',false);
                allXY=vertcat(XY{:}); lo=min(allXY,[],1); hi=max(allXY,[],1);
                pad=.06*max([hi-lo,.001]); lim=[lo(1)-pad hi(1)+pad lo(2)-pad hi(2)+pad];
                switch lower(tc.plane)
                    case 'xy', axNames={'World X (m)','World Y (m)'};
                    case 'xz', axNames={'World X (m)','World Z (m)'};
                    case 'yz', axNames={'World Y (m)','World Z (m)'};
                    otherwise, axNames={'Common plane U (m)','Common plane V (m)'};
                end
                fig=figure('Name',['Trajectory: ' rec.name],'Color','w','Visible','off', ...
                    'Position',[100 100 1200 860]);
                tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
                for j=1:4
                    nexttile; hold on;
                    if j<=3, show=j; else, show=1:3; end
                    for h=show
                        z=XY{h};
                        plot(z(:,1),z(:,2),'Color',colors(h,:),'LineWidth',1.4,'DisplayName',labels{h});
                        plot(z(1,1),z(1,2),'o','Color',colors(h,:),'MarkerFaceColor','w','HandleVisibility','off');
                        plot(z(end,1),z(end,2),'x','Color',colors(h,:),'LineWidth',1.5,'HandleVisibility','off');
                    end
                    axis equal; axis(lim); grid on; xlabel(axNames{1}); ylabel(axNames{2});
                    if j<=3, title(labels{j}); else, title('Overlay'); legend('Location','best'); end
                end
                note='No rest windows or endpoint constraints | assumed initial velocity';
                sgtitle({sprintf('%s | %.1f Hz | %s',rec.name,fs,upper(tc.plane)), ...
                    ['Relative IMU trajectory (m) | ' note ' | o=start, x=end']},'Interpreter','none');
                [~,base]=fileparts(rec.name); base=char(c+"_"+string(base));
                savePlot(fig,folder,[base '_2D']); close(fig);
                % Save data and diagnostics, including the unprojected 3D path.
                T=table(t,'VariableNames',{'time_s'});
                prefixes={'raw','fir','iir'};
                for j=1:3
                    pr=prefixes{j};
                    T.([pr '_u_m'])=XY{j}(:,1); T.([pr '_v_m'])=XY{j}(:,2);
                    for d=1:3
                        suffix='xyz'; ch=suffix(d);
                        T.([pr '_p' ch '_m'])=P{j}(:,d);
                        T.([pr '_v' ch '_mps'])=V{j}(:,d);
                        T.([pr '_a' ch '_mps2'])=A{j}(:,d);
                    end
                    results(end+1)=struct('Class',c,'File',string(rec.name),'Stream',string(prefixes{j}), ...
                        'Fs_Hz',fs,'Plane',string(tc.plane),'GravityMethod',string(gravityMethod), ...
                        'GravityEstimateNorm_g',gravityNorm,'GravityDirectionSpread_deg',gravitySpread, ...
                        'PathLength_m',sum(vecnorm(diff(P{j}),2,2)), ...
                        'EndpointDistance_m',norm(P{j}(end,:)-P{j}(1,:)), ...
                        'EndSpeed_mps',endSpeed(j), ...
                        'ProjectedPathLength_m',sum(vecnorm(diff(XY{j}),2,2)), ...
                        'ProjectedEndpointDistance_m',norm(XY{j}(end,:)-XY{j}(1,:))); %#ok<AGROW>
                end
                writetable(T,fullfile(folder,[base '_trajectory.csv']));
                save(fullfile(folder,[base '_frame.mat']),'B','R0','tc','fs','gyroBias','up','gravityNorm','gravitySpread','gravityMethod','dcGain');
            catch ME
                warning('Skipping trajectory %s: %s',rec.name,ME.message);
            end
        end
    end
    if ~isempty(results)
        writetable(struct2table(results),fullfile(folder,'trajectory_summary.csv'));
        fprintf('2D trajectory comparisons saved in %s\n',folder);
        fprintf('Trajectory is relative dead reckoning, not measured position. Verify sensor scaling, gravity estimate and initial-velocity assumption.\n');
    end
end

function x=physicalUnits(x,cfg,g)
    if cfg.rawInt16
        x(:,1:3)=x(:,1:3)*(g*cfg.trajectory.accelGPerLSB);
        x(:,4:6)=x(:,4:6)*cfg.trajectory.gyroDegPerLSB;
    end
end

function [up,mag,spread,method]=estimateUp(ref,tc,g)
    % Robust gravity direction from the entire gyro-stabilized capture.
    % Translation remains mixed with gravity; near-1g weighting is a
    % heuristic, not a stationarity detector or an observable gravity truth.
    n=vecnorm(ref,2,2);
    valid=n>1e-8;
    assert(any(valid),'No nonzero specific force to estimate gravity.');
    z=ref(valid,:); n=n(valid);
    weights=1./(1+((n-g)/(.15*g)).^2);
    center=sum(z.*weights,1)/sum(weights);
    mag=norm(center)/g;
    if isempty(tc.initialUp)
        assert(norm(center)>1e-8,'Gravity direction indeterminate.');
        up=center(:)/norm(center); method='Full capture weighted mean';
    else
        u=tc.initialUp(:);
        assert(numel(u)==3 && all(isfinite(u)) && norm(u)>0,'initialUp must be a nonzero finite 3-vector.');
        up=u/norm(u); method='User supplied initial up';
    end
    cosang=max(-1,min(1,(z*up)./n));
    spread=sqrt(sum(weights.*acosd(cosang).^2)/sum(weights));
end

function R=alignUp(a)
    % Minimal proper rotation from body-frame initial specific force to +Z.
    u=a(:)/norm(a); z=[0;0;1]; v=cross(u,z); d=max(-1,min(1,dot(u,z)));
    if norm(v)<1e-10
        if d>0, R=eye(3); else, R=diag([1 -1 -1]); end
    else
        K=skew3(v); R=eye(3)+K+K*K*((1-d)/(dot(v,v)));
    end
end

function aw=rotateSpecificForce(x,t,R)
    % R maps sensor coordinates into the reference frame. The first sample
    % is retained and every gyro interval is integrated, including the start.
    n=size(x,1); aw=zeros(n,3); w=x(:,4:6)*pi/180;
    aw(1,:)=(R*x(1,1:3)')';
    for i=2:n
        dt=t(i)-t(i-1); dtheta=.5*(w(i-1,:)+w(i,:))*dt;
        R=R*expRotation(dtheta);
        aw(i,:)=(R*x(i,1:3)')';
    end
end

function [p,v,a,endSpeed]=deadReckon(x,t,R,g,v0)
    a=rotateSpecificForce(x,t,R)-[0 0 g];
    v=cumtrapz(t,a,1)+reshape(v0,1,3);
    p=cumtrapz(t,v,1);
    endSpeed=norm(v(end,:));
end

function K=skew3(w)
    K=[0 -w(3) w(2); w(3) 0 -w(1); -w(2) w(1) 0];
end

function R=expRotation(dtheta)
    % Rodrigues exponential: no Aerospace/Navigation Toolbox required.
    theta=norm(dtheta); K=skew3(dtheta);
    if theta<1e-8
        R=eye(3)+K+.5*K*K;
    else
        R=eye(3)+(sin(theta)/theta)*K+((1-cos(theta))/theta^2)*K*K;
    end
end

function B=projectionBasis(mode,p)
    switch lower(mode)
        case 'xy', B=[1 0;0 1;0 0];
        case 'xz', B=[1 0;0 0;0 1];
        case 'yz', B=[0 0;1 0;0 1];
        case 'pca'
            % Estimate a common motion plane from raw position only. The
            % same projection is applied unchanged to raw, FIR and IIR.
            [~,~,V]=svd(p-mean(p,1),'econ'); B=V(:,1:2);
            for i=1:2
                [~,j]=max(abs(B(:,i))); if B(j,i)<0, B(:,i)=-B(:,i); end
            end
        otherwise, error('Unknown trajectory plane: %s',mode);
    end
end
