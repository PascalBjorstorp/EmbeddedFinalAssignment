%% Gesture IMU analysis | EmbeddedFinalAssignment | pilot A5/A6
% Run from PCFiles (or repository root). MATLAB R2024b, no extra toolbox.
% The seven-column pilot files contain buffered PC arrival timestamps, not
% sample timestamps. Use a common measured rate and sample order for PSD.
% Design/validation data ONLY: do not include the final held-out test set.
% No filtering, resampling, clipping repair or sample deletion is performed.
clearvars; close all; clc;

%% Settings
projectRoot = pwd;
if isfolder(fullfile(projectRoot,'Data'))
    % Running from project root.
elseif isfolder(fullfile(fileparts(projectRoot),'Data'))
    projectRoot = fileparts(projectRoot); % Running from PCFiles (including Run Section).
else
    projectRoot = '/home/pascal/Embedded/EmbeddedFinalAssignment';
end
pcDir = fullfile(projectRoot,'PCFiles');
dataDir = fullfile(projectRoot,'Data');
outputDir = fullfile(pcDir,'gesture_analysis');
classes = ["idle","square","triangle","circle","stroke"];
pilotPattern = '*_20261207_112*.csv'; % Latest pilot session, all five classes.
% Change to '*.csv' only when Data contains design/validation recordings only.
referenceHz = 784.216654983965; % previous long 833 Hz HP PC-rate measurement
rateTolerance = 0.05;          % flag/reject mismatched ODR or very irregular reception
minSpan_s = 2.5; maxSpan_s = 3.2; % expected three-second capture
accel_mg_per_LSB = 0.122; gyro_dps_per_LSB = 0.00875; g0 = 9.80665;
scale = [repmat(accel_mg_per_LSB*g0/1000,1,3),repmat(gyro_dps_per_LSB,1,3)];
axisNames = ["ax","ay","az","gx","gy","gz"];
axisTitles = ["Acceleration X","Acceleration Y","Acceleration Z","Gyroscope X","Gyroscope Y","Gyroscope Z"];
axisUnits = [repmat("m/s^2",1,3),repmat("deg/s",1,3)];
sensorNames = ["Accelerometer","Gyroscope"];
sensorUnits = ["m/s^2","deg/s"];
welchWindow_s = 1.5; overlapFraction = 0.5;
zoomHz = 50; bandwidthLevels = [0.90 0.95 0.99];
bandEdgesHz = [5 10 15 20 25 30 40 50 80 100];
candidateNominalHz = [52 104 208 416 833];
candidateMeasuredHz = [49.26282 98.32515 196.28377 392.38422 784.21665]; % HP idle rates
candidateGuard = 0.8; % illustrative usable band = 80% of Nyquist, not a filter spec
saveTables = true; saveFigures = true; saveMAT = true;
plotAllTrials = false; % optional one figure per class/sensor, rather than overlaid traces
if ~isfolder(dataDir), error('Data folder not found: %s',dataDir); end
if (saveTables || saveFigures || saveMAT) && ~isfolder(outputDir), mkdir(outputDir); end
colors = lines(numel(classes)); axisColors = lines(3);

%% Load and validate pilot recordings
R = struct([]); Audit = table();
for c = 1:numel(classes)
    files = dir(fullfile(dataDir,classes(c),pilotPattern));
    for k = 1:numel(files)
        path = fullfile(files(k).folder,files(k).name);
        status = "Accepted"; n = 0; span = NaN; fs = NaN; batches = NaN; clip = NaN;
        try
            T = readtable(path);
            n = height(T); vars = string(T.Properties.VariableNames);
            if ~all(ismember(["time_s",axisNames],vars)) || n < 4
                error('Missing required channels or fewer than four samples.');
            end
            tPC = double(T.time_s(:)); raw = double(T{:,cellstr(axisNames)});
            if any(~isfinite([tPC,raw]),'all') || any(diff(tPC)<0)
                error('Nonfinite values or backwards reception timestamps.');
            end
            span = tPC(end)-tPC(1);
            if span > 0, fs = (n-1)/span; end
            batches = nnz(diff(tPC)==0);
            clip = nnz(raw<=-32768 | raw>=32767);
            if ismember("odr_hz",vars) && any(double(T.odr_hz)~=833)
                status = "Excluded: non-833 Hz metadata";
            elseif span<minSpan_s || span>maxSpan_s || ~isfinite(fs)
                status = "Excluded: unexpected duration";
            elseif abs(fs/referenceHz-1)>rateTolerance
                status = "Excluded: reception rate differs from 833 Hz reference";
            elseif any(raw(:)<-32768 | raw(:)>32767 | raw(:)~=round(raw(:)))
                status = "Excluded: invalid signed 16-bit counts";
            end
            % Optional metadata in future pilot files: do not ignore known gaps.
            if ismember("sample_index",vars) && any(diff(double(T.sample_index))~=1)
                status = "Excluded: sample ID discontinuity";
            end
            if status=="Accepted"
                z = struct('class',classes(c),'classIndex',c,'file',string(files(k).name), ...
                    'n',n,'span',span,'fsPC',fs,'tPC',tPC-tPC(1),'raw',raw, ...
                    'X',raw.*scale,'clip',clip,'hasIDs',ismember("sample_index",vars));
                R = [R;z]; %#ok<AGROW>
            end
        catch ME
            status = "Excluded: " + string(ME.message);
        end
        A = table(classes(c),string(files(k).name),n,span,fs,batches,clip,status, ...
            'VariableNames',{'Class','File','Samples','PCSpan_s','PCReceiveHz','EqualAdjacentPCtimes','RailValues','Status'});
        Audit = [Audit;A]; %#ok<AGROW>
    end
end
if isempty(R), error('No valid recordings matched %s in %s.',pilotPattern,dataDir); end
M = numel(R); group = [R.classIndex]'; fsPC = [R.fsPC]'; Fs = median(fsPC);
for c=1:numel(classes)
    if ~any(group==c), error('No accepted recordings for %s.',classes(c)); end
end
fprintf('\nAccepted %d / %d recordings. Common Fs = %.3f Hz (median PC reception).\n',M,height(Audit),Fs);
fprintf('Seven-column files cannot verify sample IDs, CRC errors or true acquisition jitter.\n');
if any([R.clip]>0), warning('One or more recordings contain ADC rail values; inspect clipping before filter design.'); end
if saveTables, writetable(Audit,fullfile(outputDir,'recording_audit.csv')); end

%% Calculate Welch PSD and cumulative spectral power per recording
% One-sided Welch, Hann window, globally mean-centered per capture.
% Global mean removal retains slow within-capture changes; the windowed DC
% bin can still contain slow motion. Include that bin in power accounting.
% Sum PSD across axes separately for accelerometer and gyro (never mix units).
L = min(round(welchWindow_s*Fs),min([R.n])); L = 2*floor(L/2);
f = (0:L/2)'*Fs/L; df = Fs/L;
Paxis = zeros(numel(f),6,M); Psensor = zeros(numel(f),2,M);
Caxis = zeros(numel(f),6,M); Csensor = zeros(numel(f),2,M);
AxisStats = table(); RecordingStats = table(); Retention = table(); Candidates = table();
for k=1:M
    X = R(k).X; Xc = X-mean(X,1);
    P = welchLocal(Xc,Fs,L,overlapFraction);
    Paxis(:,:,k) = P;
    P2 = [sum(P(:,1:3),2),sum(P(:,4:6),2)]; Psensor(:,:,k) = P2;
    Ca = cumulativeLocal(P); Cs = cumulativeLocal(P2);
    Caxis(:,:,k) = Ca; Csensor(:,:,k) = Cs;
    fa = cutoffLocal(Ca,f,bandwidthLevels); fc = cutoffLocal(Cs,f,bandwidthLevels);
    R(k).mean = mean(X,1); R(k).sd = std(X,0,1);
    R(k).f90 = fc(1,:); R(k).f95 = fc(2,:); R(k).f99 = fc(3,:);
    R(k).rms = sqrt(sum(P2,1)*df);
    A = table(repmat(R(k).class,6,1),repmat(R(k).file,6,1),axisNames',axisUnits', ...
        R(k).mean',R(k).sd',min(X,[],1)',max(X,[],1)', ...
        fa(1,:)',fa(2,:)',fa(3,:)',nnzCols(R(k).raw<=-32768 | R(k).raw>=32767)', ...
        'VariableNames',{'Class','File','Axis','Unit','Mean','SD','Min','Max','F90_Hz','F95_Hz','F99_Hz','RailValues'});
    AxisStats=[AxisStats;A]; %#ok<AGROW>
    A=table(R(k).class,R(k).file,R(k).n,R(k).span,R(k).fsPC,Fs,R(k).clip,R(k).hasIDs, ...
        R(k).rms(1),R(k).rms(2),fc(1,1),fc(2,1),fc(3,1),fc(1,2),fc(2,2),fc(3,2), ...
        'VariableNames',{'Class','File','Samples','PCSpan_s','PCReceiveHz','AnalysisHz','RailValues','HasSampleIDs', ...
        'AccelVectorRMS_mps2','GyroVectorRMS_dps','AccelF90_Hz','AccelF95_Hz','AccelF99_Hz','GyroF90_Hz','GyroF95_Hz','GyroF99_Hz'});
    RecordingStats=[RecordingStats;A]; %#ok<AGROW>
    for s=1:2
        for b=bandEdgesHz
            retained = retentionLocal(Cs(:,s),f,b);
            Retention=[Retention;table(R(k).class,R(k).file,sensorNames(s),b,100*retained, ...
                'VariableNames',{'Class','File','Sensor','UpperHz','Retained_pct'})]; %#ok<AGROW>
        end
        for j=1:numel(candidateNominalHz)
            nyq = candidateMeasuredHz(j)/2; guardHz = candidateGuard*nyq;
            Candidates=[Candidates;table(R(k).class,R(k).file,sensorNames(s),candidateNominalHz(j), ...
                candidateMeasuredHz(j),nyq,guardHz,100*retentionLocal(Cs(:,s),f,nyq), ...
                100*retentionLocal(Cs(:,s),f,guardHz), ...
                'VariableNames',{'Class','File','Sensor','NominalHz','MeasuredHz','NyquistHz','GuardHz','IdealRetained_pct','GuardRetained_pct'})]; %#ok<AGROW>
        end
    end
end

%% Optional earlier long stationary 833 Hz HP reference (not a gesture class)
% Data/idle_hand contains the previous 60-second stationary characterization.
% Only accept files explicitly marked preset 7 / ODR 833 in metadata.
Pstationary=[]; fStationary=[]; stationaryFile=""; stationaryFs=NaN;
refFiles=dir(fullfile(dataDir,'idle_hand','idle_*.csv'));
for k=1:numel(refFiles)
    T=readtable(fullfile(refFiles(k).folder,refFiles(k).name));
    if ~all(ismember(["time_s",axisNames,"preset","odr_hz"],string(T.Properties.VariableNames))), continue; end
    if ~all(T.preset==7 & T.odr_hz==833), continue; end
    t=double(T.time_s(:)); X=double(T{:,cellstr(axisNames)}).*scale;
    if t(end)-t(1)<50 || any(~isfinite([t,X]),'all') || any(diff(t)<0), continue; end
    if ismember('sample_index',T.Properties.VariableNames) && any(diff(double(T.sample_index))~=1), continue; end
    stationaryFs=(height(T)-1)/(t(end)-t(1)); Lref=2*floor(round(welchWindow_s*stationaryFs)/2);
    Pstationary=welchLocal(X-mean(X,1),stationaryFs,Lref,overlapFraction);
    fStationary=(0:Lref/2)'*stationaryFs/Lref; stationaryFile=string(refFiles(k).name);
    break; % first valid 833 HP stationary reference
end
if isempty(Pstationary), fprintf('No valid long stationary reference; using new idle class only.\n'); end

%% Class-level summaries (each recording receives equal weight)
ClassSummary=table(); RetentionSummary=table(); CandidateSummary=table(); PSDTable=table();
classPaxis=zeros(numel(f),6,numel(classes)); classP=zeros(numel(f),2,numel(classes));
classC=zeros(numel(f),2,numel(classes)); classCLo=classC; classCHi=classC;
for c=1:numel(classes)
    ix=find(group==c); classPaxis(:,:,c)=median(Paxis(:,:,ix),3); classP(:,:,c)=median(Psensor(:,:,ix),3);
    classC(:,:,c)=median(Csensor(:,:,ix),3);
    for s=1:2
        for j=1:numel(f)
            vals=reshape(Csensor(j,s,ix),[],1);
            classCLo(j,s,c)=percentileLocal(vals,10); classCHi(j,s,c)=percentileLocal(vals,90);
        end
        q90=arrayfun(@(k)R(k).f90(s),ix); q95=arrayfun(@(k)R(k).f95(s),ix); q99=arrayfun(@(k)R(k).f99(s),ix);
        rmsVals=arrayfun(@(k)R(k).rms(s),ix);
        ClassSummary=[ClassSummary;table(classes(c),sensorNames(s),numel(ix),median(rmsVals), ...
            median(q90),median(q95),percentileLocal(q95,90),max(q95),median(q99),percentileLocal(q99,90),max(q99), ...
            'VariableNames',{'Class','Sensor','Recordings','MedianVectorRMS','MedianF90_Hz','MedianF95_Hz','P90F95_Hz','MaxF95_Hz','MedianF99_Hz','P90F99_Hz','MaxF99_Hz'})]; %#ok<AGROW>
        for b=bandEdgesHz
            sel=Retention.Class==classes(c) & Retention.Sensor==sensorNames(s) & Retention.UpperHz==b;
            vals=Retention.Retained_pct(sel);
            RetentionSummary=[RetentionSummary;table(classes(c),sensorNames(s),b,median(vals),percentileLocal(vals,10),min(vals), ...
                'VariableNames',{'Class','Sensor','UpperHz','MedianRetained_pct','P10Retained_pct','MinRetained_pct'})]; %#ok<AGROW>
        end
        for j=1:numel(candidateNominalHz)
            sel=Candidates.Class==classes(c) & Candidates.Sensor==sensorNames(s) & Candidates.NominalHz==candidateNominalHz(j);
            a=Candidates.IdealRetained_pct(sel); b=Candidates.GuardRetained_pct(sel);
            CandidateSummary=[CandidateSummary;table(classes(c),sensorNames(s),candidateNominalHz(j),candidateMeasuredHz(j), ...
                candidateMeasuredHz(j)/2,candidateGuard*candidateMeasuredHz(j)/2,median(a),min(a),median(b),min(b), ...
                'VariableNames',{'Class','Sensor','NominalHz','MeasuredHz','NyquistHz','GuardHz','MedianIdeal_pct','MinIdeal_pct','MedianGuard_pct','MinGuard_pct'})]; %#ok<AGROW>
        end
        PSDTable=[PSDTable;table(repmat(classes(c),numel(f),1),repmat(sensorNames(s),numel(f),1),f,classP(:,s,c), ...
            100*classC(:,s,c),100*classCLo(:,s,c),100*classCHi(:,s,c), ...
            'VariableNames',{'Class','Sensor','Frequency_Hz','MedianSummedPSD','MedianCumulative_pct','P10Cumulative_pct','P90Cumulative_pct'})]; %#ok<AGROW>
    end
end
fprintf('\nRecording quality:\n'); disp(Audit);
fprintf('\nClass bandwidth summary (sensor-wise sum of axis PSDs):\n'); disp(ClassSummary);
fprintf('\nCandidate sampling rates, motion classes only (ideal spectral retention, NOT recognition accuracy):\n');
for j=1:numel(candidateNominalHz)
    for s=1:2
        sel=Candidates.Class~="idle" & Candidates.Sensor==sensorNames(s) & Candidates.NominalHz==candidateNominalHz(j);
        v=Candidates.GuardRetained_pct(sel);
        fprintf('%3g Hz %s: median %.2f%%, worst %.2f%% within %.1f Hz guard band\n', ...
            candidateNominalHz(j),sensorNames(s),median(v),min(v),candidateGuard*candidateMeasuredHz(j)/2);
    end
end

%% Figure 1: Acquisition quality and class counts
figs=gobjects(0); figs(end+1)=figure('Name','Gesture recording quality','Color','w','Position',[80 80 1500 850]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
nexttile; bar(arrayfun(@(c)nnz(group==c),1:numel(classes))); classTicks(classes); ylabel('Recordings'); title('Accepted recordings'); grid on;
nexttile; hold on;
for c=1:numel(classes), ix=find(group==c); scatter(c*ones(size(ix)),fsPC(ix),25,colors(c,:),'filled'); end
yline(Fs,'--k','Common Fs'); yline(referenceHz,':k','Earlier idle rate'); classTicks(classes); ylabel('PC reception rate (Hz)'); title('Rate per recording'); grid on;
nexttile; hold on;
for c=1:numel(classes), ix=find(group==c); scatter(c*ones(size(ix)),[R(ix).span],25,colors(c,:),'filled'); end
classTicks(classes); ylabel('PC timestamp span (s)'); title('Capture duration'); grid on;
nexttile; bar(arrayfun(@(c)sum([R(group==c).clip]),1:numel(classes))); classTicks(classes); ylabel('Rail-valued channel samples'); title('Potential saturation'); grid on;
sgtitle(sprintf('Gesture dataset | %d accepted recordings | common Fs %.2f Hz',M,Fs));

%% Figure 2: Example raw gestures (one representative file per class)
% Use the median acceleration vector RMS recording, not the cleanest trial.
figs(end+1)=figure('Name','Raw gesture examples','Color','w','Position',[80 80 1500 850]);
tiledlayout(numel(classes),2,'TileSpacing','compact','Padding','compact');
for c=1:numel(classes)
    ix=find(group==c); vals=arrayfun(@(k)R(k).rms(1),ix); [~,j]=min(abs(vals-median(vals))); r=R(ix(j));
    t=(0:r.n-1)'/Fs;
    for s=1:2
        a=nexttile; hold on; channels=(s-1)*3+(1:3);
        for j=1:3, plot(t,r.X(:,channels(j)),'Color',axisColors(j,:),'LineWidth',0.9); end
        grid on; ylabel(sensorUnits(s)); xlabel('Time (s)'); xlim([0 max(3,t(end))]);
        title(classes(c)+" | "+sensorNames(s)); if c==1, legend(a,'X','Y','Z','Location','best'); end
    end
end
sgtitle('Raw gesture examples (physical units, offsets retained)');

%% Figure 3: Full-band and low-frequency class PSD (axis-summed, equal trial weight)
figs(end+1)=figure('Name','Gesture PSD comparison','Color','w','Position',[80 80 1500 850]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    for view=1:2
        a=nexttile; hold on; h=gobjects(numel(classes),1);
        for c=1:numel(classes)
            h(c)=semilogy(f,max(classP(:,s,c),realmin),'Color',colors(c,:),'LineWidth',1.3);
        end
        names=classes;
        if ~isempty(Pstationary)
            channels=(s-1)*3+(1:3);
            h(end+1)=semilogy(fStationary,max(sum(Pstationary(:,channels),2),realmin),'k--','LineWidth',1.2);
            names(end+1)="Long stationary 833 HP";
        end
        set(a,'YScale','log'); grid on; xlabel('Frequency (Hz)'); ylabel(sensorUnits(s)+" squared / Hz");
        if view==1, xlim([0 Fs/2]); title(sensorNames(s)+" | full band");
        else, xlim([0 min(zoomHz,Fs/2)]); title(sensorNames(s)+" | low frequencies"); end
        if s==1 && view==1, legend(h,cellstr(names),'Location','best'); end
    end
end
sgtitle('Median gesture Welch PSD | summed axis power | compared with idle');

%% Figure 4: Per-axis low-frequency PSD (optional axis-specific information)
figs(end+1)=figure('Name','Per-axis gesture PSD','Color','w','Position',[80 80 1500 850]);
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for j=1:6
    a=nexttile; hold on; h=gobjects(numel(classes),1);
    for c=1:numel(classes), h(c)=semilogy(f,max(classPaxis(:,j,c),realmin),'Color',colors(c,:),'LineWidth',1.1); end
    set(a,'YScale','log'); grid on; xlim([0 min(zoomHz,Fs/2)]); xlabel('Frequency (Hz)'); ylabel(axisUnits(j)+" squared / Hz"); title(axisTitles(j));
    if j==1, legend(h,cellstr(classes),'Location','best'); end
end
sgtitle('Gesture spectral content per IMU axis');

%% Figure 5: Cumulative spectral power by class (median and trial spread)
figs(end+1)=figure('Name','Cumulative spectral power','Color','w','Position',[80 80 1500 850]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    for view=1:2
        a=nexttile; hold on; h=gobjects(numel(classes),1);
        for c=1:numel(classes)
            % 10th–90th percentile across trials, no probability interpretation.
            if view==2 && c~=1
                fill([f;flipud(f)],100*[classCLo(:,s,c);flipud(classCHi(:,s,c))],colors(c,:), ...
                    'FaceAlpha',0.08,'EdgeColor','none','HandleVisibility','off');
            end
            h(c)=plot(f,100*classC(:,s,c),'Color',colors(c,:),'LineWidth',1.6);
        end
        yline(95,'--k','95%','HandleVisibility','off'); yline(99,':k','99%','HandleVisibility','off');
        grid on; xlabel('Upper frequency (Hz)'); ylabel('Retained spectral power (%)');
        if view==1, xlim([0 Fs/2]); ylim([0 101]); title(sensorNames(s)+" | full band");
        else, xlim([0 min(zoomHz,Fs/2)]); ylim([0 101]); title(sensorNames(s)+" | low-frequency detail"); end
        if s==1 && view==1, legend(h,cellstr(classes),'Location','southeast'); end
    end
end
sgtitle('Cumulative mean-centered spectral power (not classification accuracy)');

%% Figure 6: Bandwidth needed per recording (90%, 95%, 99%)
figs(end+1)=figure('Name','Gesture bandwidth requirements','Color','w','Position',[80 80 1500 850]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    a=nexttile; hold on; hh=gobjects(3,1); markers={'o','s','^'}; offs=[-0.18 0 0.18];
    for q=1:3
        field=sprintf('f%d',round(100*bandwidthLevels(q)));
        for c=1:numel(classes)
            ix=find(group==c); vals=vertcat(R(ix).(field)); v=vals(:,s);
            h=scatter(c+offs(q)+zeros(size(v)),v,28,colors(c,:),markers{q},'filled','MarkerFaceAlpha',0.65);
            if c==1, hh(q)=h; end
            plot(c+offs(q)+[-0.09 0.09],median(v)*[1 1],'-k','LineWidth',1.7,'HandleVisibility','off');
        end
    end
    classTicks(classes); ylabel('Upper frequency (Hz)'); title(sensorNames(s)); grid on;
    legend(hh,'90%','95%','99%','Location','best');
end
sgtitle('Per-recording spectral bandwidth | black lines: class medians');

%% Figure 7: Candidate ODRs — theoretical bandwidth retention
% A bandwidth screen only. Real anti-alias filters require a transition band;
% low-energy high-frequency features may still matter for classification.
figs(end+1)=figure('Name','Candidate ODR comparison','Color','w','Position',[80 80 1500 850]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    for view=1:2
        a=nexttile; hold on; h=gobjects(numel(classes)-1,1); minY=100;
        for c=2:numel(classes)
            vals=zeros(size(candidateNominalHz));
            for j=1:numel(candidateNominalHz)
                sel=Candidates.Class==classes(c) & Candidates.Sensor==sensorNames(s) & Candidates.NominalHz==candidateNominalHz(j);
                if view==1, vals(j)=min(Candidates.IdealRetained_pct(sel)); else, vals(j)=min(Candidates.GuardRetained_pct(sel)); end
            end
            minY=min(minY,min(vals));
            h(c-1)=plot(1:numel(vals),vals,'-o','Color',colors(c,:),'LineWidth',1.5);
        end
        yline(95,'--k','95%','HandleVisibility','off'); yline(99,':k','99%','HandleVisibility','off');
        xticks(1:numel(candidateNominalHz)); xticklabels(string(candidateNominalHz)); xlim([0.8 numel(candidateNominalHz)+0.2]); ylim([max(0,min(94,floor(minY-2))) 101]); grid on;
        xlabel('Nominal candidate ODR (Hz)'); ylabel('Worst trial retention (%)');
        if view==1, title(sensorNames(s)+" | ideal Nyquist limit"); else, title(sensorNames(s)+sprintf(" | %.0f%% of Nyquist",100*candidateGuard)); end
        if s==1 && view==1, legend(h,cellstr(classes(2:end)),'Location','southeast'); end
    end
end
sgtitle('Candidate sampling-rate screen | motion classes only | no resampling performed');

%% Optional figures: every recording independently
if plotAllTrials
    for c=1:numel(classes)
        ix=find(group==c);
        for s=1:2
            channels=(s-1)*3+(1:3); lim=0;
            for k=reshape(ix,1,[]), lim=max(lim,max(abs(R(k).X(:,channels)-R(k).mean(channels)),[],'all')); end
            figs(end+1)=figure('Name',classes(c)+" "+sensorNames(s),'Color','w');
            tiledlayout(ceil(numel(ix)/2),2,'TileSpacing','compact','Padding','compact');
            for j=1:numel(ix)
                r=R(ix(j)); nexttile; hold on; X=r.X(:,channels)-r.mean(channels); t=(0:r.n-1)'/Fs;
                for a=1:3, plot(t,X(:,a),'Color',axisColors(a,:),'LineWidth',0.6); end
                grid on; ylim(max(1e-12,lim)*1.05*[-1 1]); xlabel('Time (s)'); ylabel(sensorUnits(s)); title(sprintf('Trial %d',j));
            end
            sgtitle(classes(c)+" | "+sensorNames(s)+" | mean-centered trials");
        end
    end
end

%% Export data and figures
if saveTables
    writetable(RecordingStats,fullfile(outputDir,'recording_summary.csv'));
    writetable(AxisStats,fullfile(outputDir,'per_axis_bandwidth.csv'));
    writetable(ClassSummary,fullfile(outputDir,'class_bandwidth_summary.csv'));
    writetable(Retention,fullfile(outputDir,'band_retention_per_recording.csv'));
    writetable(RetentionSummary,fullfile(outputDir,'band_retention_summary.csv'));
    writetable(Candidates,fullfile(outputDir,'candidate_rates_per_recording.csv'));
    writetable(CandidateSummary,fullfile(outputDir,'candidate_rates_summary.csv'));
    writetable(PSDTable,fullfile(outputDir,'class_psd.csv'));
end
if saveMAT
    save(fullfile(outputDir,'gesture_analysis.mat'),'R','Audit','RecordingStats','AxisStats','ClassSummary','Retention','RetentionSummary', ...
        'Candidates','CandidateSummary','PSDTable','Fs','f','Paxis','Psensor','Caxis','Csensor','classPaxis','classP','classC', ...
        'Pstationary','fStationary','stationaryFile','stationaryFs','scale','classes','welchWindow_s','overlapFraction','L','pilotPattern');
end
if saveFigures
    for k=1:numel(figs)
        fname=regexprep(char(figs(k).Name),'[^a-zA-Z0-9]+','_');
        out=fullfile(outputDir,sprintf('%02d_%s.png',k,fname));
        try
            exportgraphics(figs(k),out,'Resolution',180);
        catch
            print(figs(k),out,'-dpng','-r180');
        end
    end
end
fprintf('\nOutput: %s\n',outputDir);
fprintf('Interpretation: F95/F99 are energy-based descriptors, NOT validated filter cutoffs.\n');
fprintf('Next: compare candidate rates/filters with anti-aliasing and recording-level validation.\n');

%% Local functions (base MATLAB)
function P=welchLocal(X,Fs,L,overlapFraction)
    n=size(X,1); hop=max(1,round(L*(1-overlapFraction))); starts=1:hop:(n-L+1);
    % Include last complete window so the end of a short gesture is represented.
    if starts(end)~=n-L+1, starts(end+1)=n-L+1; end
    w=0.5-0.5*cos(2*pi*(0:L-1)'/L); P=zeros(L/2+1,size(X,2));
    for start=starts
        Y=fft(X(start:start+L-1,:).*w,L,1); Q=abs(Y(1:L/2+1,:)).^2/(Fs*sum(w.^2));
        Q(2:end-1,:)=2*Q(2:end-1,:); P=P+Q;
    end
    P=P/numel(starts);
end
function C=cumulativeLocal(P)
    cp=cumsum(P,1); total=cp(end,:); C=cp./total; C(:,total<=0)=NaN;
end
function out=cutoffLocal(C,f,levels)
    out=nan(numel(levels),size(C,2));
    for j=1:size(C,2)
        for q=1:numel(levels)
            i=find(C(:,j)>=levels(q),1,'first'); if ~isempty(i), out(q,j)=f(i); end
        end
    end
end
function out=retentionLocal(C,f,upper)
    i=find(f<=upper,1,'last'); if isempty(i), out=0; else, out=C(i); end
end
function out=percentileLocal(x,p)
    x=sort(x(isfinite(x))); if isempty(x), out=NaN; return; end
    t=1+(numel(x)-1)*p/100; lo=floor(t); hi=ceil(t); out=x(lo)+(t-lo)*(x(hi)-x(lo));
end
function out=nnzCols(X), out=sum(X,1); end
function classTicks(classes)
    xticks(1:numel(classes)); xticklabels(cellstr(classes)); xlim([0.5 numel(classes)+0.5]);
end
