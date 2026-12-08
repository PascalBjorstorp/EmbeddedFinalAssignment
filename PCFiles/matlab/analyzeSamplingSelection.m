%% A7 | Why 833 Hz high-performance was selected
% Run from anywhere inside the repository. No additional toolbox required.
% Historical long idle recordings: Data/idle_hand (formerly Data/idle).
% These figures document the decision, not a proof of optimal classification.
clearvars; close all; clc;

%% Settings
projectRoot = pwd;
while ~isfolder(fullfile(projectRoot,'Data')) && ~strcmp(projectRoot,fileparts(projectRoot)), projectRoot=fileparts(projectRoot); end
if ~isfolder(fullfile(projectRoot,'Data'))
    projectRoot = '/home/pascal/Embedded/EmbeddedFinalAssignment';
end
dataDir = fullfile(projectRoot,'Data','idle_hand');
if ~isfolder(dataDir), dataDir=fullfile(projectRoot,'Data','idleStationaryTest'); end
outputDir = fullfile(projectRoot,'PCFiles','matlab','sampling_selection');
saveTables = true; saveFigures = false;
commonBand = [0 20]; % comparison bandwidth, NOT final filter specification
accel_mg_per_LSB = 0.122; gyro_dps_per_LSB = 0.00875; g0 = 9.80665;
scale = [repmat(accel_mg_per_LSB*g0/1000,1,3),repmat(gyro_dps_per_LSB,1,3)];
axesNames = ["ax","ay","az","gx","gy","gz"];
modeNames = ["LP","Normal","HP"];
shortRatio = 0.9; longRatio = 1.5;
selectedPreset = 7;

%% Load historical stationary recordings
files = dir(fullfile(dataDir,'idle_*.csv'));
S = table();
for k=1:numel(files)
    T=readtable(fullfile(files(k).folder,files(k).name));
    required=["time_s",axesNames,"sample_index","odr_hz","mode","preset","timestamp_us"];
    if ~all(ismember(required,string(T.Properties.VariableNames))) || height(T)<2, continue; end
    t=double(T.time_s(:)); span=t(end)-t(1);
    if span<50, continue; end
    assert(all(isfinite(t)) && all(diff(t)>=0),'Invalid PC timestamps in %s',files(k).name);
    assert(numel(unique(T.preset))==1 && numel(unique(T.mode))==1 && numel(unique(T.odr_hz))==1, ...
        'Mixed configurations in %s',files(k).name);
    n=height(T); fs=(n-1)/span; nominal=double(T.odr_hz(1)); mode=double(T.mode(1)); preset=double(T.preset(1));
    assert(ismember(mode,0:2),'Unknown mode');
    ids=diff(double(T.sample_index(:))); dt=diff(double(T.timestamp_us(:)))*1e-6;
    med=median(dt); good=dt>=shortRatio*med & dt<=longRatio*med & dt>0;
    raw=double(T{:,cellstr(axesNames)}); assert(all(isfinite(raw),'all'),'Invalid sensor values');
    X=raw.*scale; sd=std(X,0,1);
    bandRMS=nan(1,6);
    if all(ids==1)
        [P,f]=welchLocal(X,fs,4);
        assert(commonBand(2)<=f(end),'Comparison band exceeds Nyquist');
        fq=[commonBand(1); f(f>commonBand(1)&f<commonBand(2)); commonBand(2)];
        bandRMS=sqrt(max(trapz(fq,interp1(f,P,fq),1),0));
    else
        warning('ID discontinuity in %s: band noise omitted.',files(k).name);
    end
    row=table(preset,modeNames(mode+1),nominal,n,span,fs,100*(fs/nominal-1), ...
        sum(max(ids-1,0)),nnz(ids==0),nnz(ids<0),nnz(dt<=0),nnz(dt>0 & dt<shortRatio*med),nnz(dt>longRatio*med), ...
        1000*std(dt),1000*std(dt(good)),mean(sd(1:3)),mean(bandRMS(1:3)),mean(sd(4:6)),mean(bandRMS(4:6)), ...
        12*fs,round(3*fs),string(files(k).name), ...
        'VariableNames',{'Preset','Mode','NominalHz','Samples','PCSpan_s','PCReceiveHz','Deviation_pct', ...
        'MissingIDs','RepeatedIDs','BackwardIDs','NonpositiveFPGAIntervals','ShortIntervals','LongIntervals', ...
        'TotalJitter_ms','RegularJitter_ms','AccelFullSD_mps2','AccelBandRMS_mps2','GyroFullSD_dps','GyroBandRMS_dps', ...
        'RawPayload_Bps','SamplesPer3s','File'});
    S=[S;row]; %#ok<AGROW>
end
assert(~isempty(S),'No long instrumented idle recordings found in %s',dataDir);
S=sortrows(S,'Preset');
assert(all(ismember(0:7,S.Preset)),'Expected all eight original presets; check Data/idle_hand');
labels=string(S.NominalHz)+" Hz "+S.Mode;
if numel(unique(labels))<height(S), labels=labels+" | "+string((1:height(S))'); end
hp=S.Mode=="HP"; sel=S.Preset==selectedPreset;
assert(any(sel),'833 Hz HP reference missing');
fprintf('\nHistorical acquisition: %d samples in %d recordings.\n',sum(S.Samples),height(S));
disp(S(:,{'Preset','Mode','NominalHz','PCReceiveHz','Deviation_pct','Samples','MissingIDs','RepeatedIDs','ShortIntervals','LongIntervals','TotalJitter_ms','RegularJitter_ms'}));
fprintf('\n833 Hz HP historical PC rate: %.3f Hz; raw six-channel payload: %.2f kB/s.\n',median(S.PCReceiveHz(sel)),median(S.RawPayload_Bps(sel))/1000);
fprintf('Payload excludes UART framing, headers, IDs, CRC, etc.\n');
fprintf('ID checks cannot exclude losses before ID assignment.\n');

%% Figure 1 | Acquisition validation
figs=gobjects(2,1);
figs(1)=figure('Name','Sampling validation','Color','w','Position',[70 70 1250 700]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
nexttile; bar([S.NominalHz,S.PCReceiveHz]); grid on; ylabel('Rate (Hz)');
legend('Nominal','PC reception','Location','northwest'); title('Configured versus measured ODR'); ticks(labels);
nexttile; bar(S.Deviation_pct); grid on; ylabel('Deviation (%)'); title('Deviation from nominal'); ticks(labels);
nexttile; bar([S.TotalJitter_ms,S.RegularJitter_ms]); grid on; ylabel('SD (ms)');
legend('All intervals','Regular intervals','Location','best'); title('FPGA timestamp jitter'); ticks(labels);
nexttile; bar([S.MissingIDs,S.RepeatedIDs,S.BackwardIDs,S.NonpositiveFPGAIntervals,S.ShortIntervals,S.LongIntervals]); grid on;
ylabel('Count'); title('ID integrity and timing anomalies'); ticks(labels);
legend('Missing IDs','Repeated IDs','Backward IDs','Nonpositive intervals','Short intervals','Long intervals','Location','best');
sgtitle('Acquisition validation | stationary recordings');

%% Figure 2 | Why high-rate acquisition is acceptable
% Compare the same physical bandwidth, rather than total unfiltered noise.
figs(2)=figure('Name','Sampling selection','Color','w','Position',[100 100 1200 650]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
nexttile; bar([S.AccelFullSD_mps2,S.AccelBandRMS_mps2]); grid on; ticks(labels);
ylabel('Noise (m/s^2)'); title('Accelerometer | mean axis RMS/SD');
legend('Full-band SD',sprintf('%g-%g Hz RMS',commonBand),'Location','best');
nexttile; bar([S.GyroFullSD_dps,S.GyroBandRMS_dps]); grid on; ticks(labels);
ylabel('Noise (deg/s)'); title('Gyroscope | mean axis RMS/SD');
legend('Full-band SD',sprintf('%g-%g Hz RMS',commonBand),'Location','best');
nexttile; bar(S.SamplesPer3s(hp)); grid on; ticks(labels(hp)); ylabel('Samples per axis'); title('Three-second window | HP');
nexttile; bar(S.RawPayload_Bps(hp)/1000); grid on; ticks(labels(hp)); ylabel('Payload (kB/s)'); title('Six int16 channels | HP');
sgtitle('833 Hz HP trade-off | similar in-band noise, larger data volume');

%% Export
if saveTables || saveFigures
    if ~isfolder(outputDir), mkdir(outputDir); end
end
if saveTables, writetable(S,fullfile(outputDir,'sampling_summary.csv')); end
if saveFigures
    for k=1:numel(figs), exportgraphics(figs(k),fullfile(outputDir,sprintf('figure_%d.png',k)),'Resolution',180); end
end

%% Local functions
function ticks(labels)
    xticks(1:numel(labels)); xticklabels(cellstr(labels)); xtickangle(30); xlim([0.5,numel(labels)+0.5]);
end
function [P,f]=welchLocal(X,fs,window_s)
    % Same stationary PSD procedure as previous idle analysis.
    L=min(size(X,1),max(4,round(fs*window_s))); hop=L-floor(L/2);
    w=0.5-0.5*cos(2*pi*(0:L-1)'/L); nBins=floor(L/2)+1;
    P=zeros(nBins,size(X,2)); nSeg=0;
    for first=1:hop:(size(X,1)-L+1)
        seg=X(first:first+L-1,:); seg=(seg-mean(seg,1)).*w;
        F=fft(seg,L,1); Q=abs(F(1:nBins,:)).^2/(fs*sum(w.^2));
        if mod(L,2)==0, Q(2:end-1,:)=2*Q(2:end-1,:); else, Q(2:end,:)=2*Q(2:end,:); end
        P=P+Q; nSeg=nSeg+1;
    end
    P=P/nSeg; f=(0:nBins-1)'*(fs/L);
end
