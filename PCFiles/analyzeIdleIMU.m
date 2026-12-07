%% Idle IMU analysis | LSM6DSO32 | Embedded Final Assignment
% Place this file in .../EmbeddedFinalAssignment/PCFiles and run it.
% Analyzes all idle_*.csv recordings >= minDuration_s in ../Data/idle.
% No additional MATLAB toolboxes are required (Welch PSD implemented below).
% Assumed sensor scaling: +/-4 g, +/-250 deg/s. Verify register settings.
% The CSV channels are raw counts; FPGA timestamps are NOT used as a
% uniform time grid for the FFT. The measured PC rate is the default Fs.
% No samples are removed, interpolated or 'corrected' in the noise analysis.

clearvars; close all; clc;

%% Settings
scriptDir = pwd;
projectRoot = fileparts(scriptDir);
dataDir = fullfile(projectRoot,'Data','idle');
outputDir = fullfile(scriptDir,'idle_analysis');
minDuration_s = 50;       % exclude the earlier 3-second pilot recordings
accel_mg_per_LSB = 0.122; % +/-4 g; verify against CTRL1_XL
gyro_dps_per_LSB = 0.00875; % +/-250 deg/s; verify against CTRL2_G
g0 = 9.80665;
rateSource = 'pc';       % 'pc', 'fpgaMedian', or 'fpgaMean'; no ODR correction
shortRatio = 0.9; longRatio = 1.5; % relative to median FPGA interval
clusterGap_s = 0.1;      % group close short intervals into one event
welchWindow_s = 4;       % ~0.25 Hz resolution, 50% overlap, periodic Hann
commonBand_Hz = [0 20];  % comparison band, NOT the selected filter cutoff
saveTables = true; saveFigures = false; % figures always displayed

axisNames = ["ax","ay","az","gx","gy","gz"];
axisTitles = ["Acceleration X","Acceleration Y","Acceleration Z", ...
              "Gyroscope X","Gyroscope Y","Gyroscope Z"];
axisUnits = ["m/s^2","m/s^2","m/s^2","deg/s","deg/s","deg/s"];
scale = [repmat(accel_mg_per_LSB*g0/1000,1,3),repmat(gyro_dps_per_LSB,1,3)];
noiseScale = [repmat(1000/g0,1,3),repmat(1000,1,3)];
modeNames = ["Low-power","Normal","High-performance"];
required = ["time_s",axisNames,"sample_index","odr_hz","mode","preset","timestamp_us"];

if ~isfolder(dataDir)
    error('Data folder not found: %s. Place this script in PCFiles or edit dataDir.',dataDir);
end
files = dir(fullfile(dataDir,'idle_*.csv'));
if isempty(files), error('No idle_*.csv files found in %s',dataDir); end
R = struct([]);

%% Load recordings and calculate all statistics
for k = 1:numel(files)
    path = fullfile(files(k).folder,files(k).name);
    T = readtable(path);
    if ~all(ismember(required,string(T.Properties.VariableNames)))
        error('Missing expected columns in %s',files(k).name);
    end
    if height(T)<2, warning('Skipping too-short file: %s',files(k).name); continue; end
    tPC = double(T.time_s(:)); tPC = tPC-tPC(1);
    tFPGA = double(T.timestamp_us(:)); tFPGA = (tFPGA-tFPGA(1))*1e-6;
    if tPC(end)<minDuration_s
        fprintf('Skipping pilot %s (%.2f s)\n',files(k).name,tPC(end)); continue;
    end
    if any(~isfinite([tPC,tFPGA]),'all') || tPC(end)<=0 || tFPGA(end)<=0
        error('Invalid timestamps in %s',files(k).name);
    end
    if numel(unique(T.preset))~=1 || numel(unique(T.mode))~=1 || numel(unique(T.odr_hz))~=1
        error('Configuration changes within %s; split the recording first.',files(k).name);
    end
    n = height(T); preset = double(T.preset(1)); nominal = double(T.odr_hz(1));
    mode = double(T.mode(1));
    if ~ismember(mode,0:2), error('Unexpected mode %g in %s',mode,files(k).name); end
    dID = diff(double(T.sample_index(:)));
    dF = diff(tFPGA); dP = diff(tPC);
    medianDt = median(dF);
    if medianDt<=0, error('Nonpositive median FPGA interval in %s',files(k).name); end
    fsF = (n-1)/tFPGA(end); fsMed = 1/medianDt; fsPC = (n-1)/tPC(end);
    switch rateSource
        case 'pc', fs = fsPC;
        case 'fpgaMedian', fs = fsMed;
        case 'fpgaMean', fs = fsF;
        otherwise, error('Unknown rateSource: %s',rateSource);
    end
    short = find(dF>0 & dF<shortRatio*medianDt);
    long = find(dF>longRatio*medianDt);
    st = tFPGA(short+1);
    if isempty(st), events = zeros(0,1);
    else, events = st([true;diff(st)>clusterGap_s]); end
    eventSpacing = diff(events);
    missing = sum(max(dID-1,0)); repeated = nnz(dID==0); backward = nnz(dID<0);
    badF = nnz(dF<=0); badP = nnz(dP<0); pcBatch = nnz(dP==0);
    idOK = all(dID==1);
    raw = double(T{:,cellstr(axisNames)});
    if any(~isfinite(raw),'all'), error('Nonfinite sensor values in %s',files(k).name); end
    X = raw.*scale; mu = mean(X,1); sd = std(X,0,1); vv = var(X,0,1);
    exactEqual = nnz(all(diff(raw,1,1)==0,2)); % not proof of duplicate acquisition
    q = percentileLocal(dF,[1 99]);
    % Welch assumes approximately uniform physical sampling; use sample order.
    % Do not compute a conventional PSD across known ID discontinuities.
    if idOK
        [P,f,L] = welchLocal(X,fs,welchWindow_s);
        bandRMS = bandRmsLocal(P,f,commonBand_Hz);
        totalRMS = sqrt(sum(P,1)*(fs/L)); % discrete one-sided spectral bin sum
    else
        warning('ID discontinuity in %s: PSD skipped; time-domain stats retained.',files(k).name);
        P = nan(1,6); f = 0; L = NaN; bandRMS = nan(1,6); totalRMS = nan(1,6);
    end
    if badF || badP, warning('Timestamp discontinuity in %s; inspect timing plots.',files(k).name); end
    z = struct('file',string(files(k).name),'preset',preset,'mode',modeNames(mode+1), ...
        'nominal',nominal,'n',n,'tF',tFPGA,'tP',tPC,'dF',dF,'dP',dP, ...
        'fsF',fsF,'fsMed',fsMed,'fsPC',fsPC,'fs',fs,'medianDt',medianDt, ...
        'jitter',std(dF,0),'p01',q(1),'p99',q(2),'short',short,'long',long, ...
        'events',events,'eventSpacing',eventSpacing,'missing',missing,'repeated',repeated, ...
        'backward',backward,'badF',badF,'badP',badP,'pcBatch',pcBatch, ...
        'exactEqual',exactEqual,'X',X,'mu',mu,'sd',sd,'variance',vv, ...
        'P',P,'f',f,'L',L,'bandRMS',bandRMS,'totalRMS',totalRMS);
    R = [R; z]; %#ok<AGROW>
end
if isempty(R), error('No recordings met minDuration_s = %.1f.',minDuration_s); end
[~,ix] = sort([R.preset]); R = R(ix); R = R(:); M = numel(R);
labels = strings(M,1);
for k=1:M
    labels(k) = sprintf('P%d | %g Hz %s',R(k).preset,R(k).nominal,R(k).mode);
    if nnz([R.preset]==R(k).preset)>1
        labels(k) = labels(k)+" | "+erase(R(k).file,["idle_",".csv"]);
    end
end
colors = lines(M);

%% Summary tables
Timing = table([R.preset]',[R.mode]',[R.nominal]',[R.n]', ...
    arrayfun(@(r)r.tP(end),R),arrayfun(@(r)r.tF(end),R), ...
    [R.fsF]',[R.fsMed]',[R.fsPC]',[R.fs]',100*([R.fs]'./[R.nominal]'-1), ...
    1e3./[R.fsF]',1e3*[R.medianDt]',1e3*[R.jitter]', ...
    1e3*arrayfun(@(r)min(r.dF),R),1e3*arrayfun(@(r)max(r.dF),R), ...
    1e3*[R.p01]',1e3*[R.p99]',[R.missing]',[R.repeated]',[R.backward]', ...
    [R.badF]',[R.badP]',arrayfun(@(r)numel(r.short),R), ...
    arrayfun(@(r)numel(r.long),R),arrayfun(@(r)numel(r.events),R), ...
    arrayfun(@(r)medianOrNaN(r.eventSpacing),R), ...
    100*[R.pcBatch]'./([R.n]'-1),[R.exactEqual]',[R.file]', ...
    'VariableNames',{'Preset','Mode','NominalHz','Samples','PCSpan_s','FPGASpan_s', ...
    'FPGAMeanHz','FPGAMedianHz','PCReceiveHz','AnalysisHz','AnalysisDeviation_pct', ...
    'MeanFPGA_ms','MedianFPGA_ms','JitterSD_ms','MinFPGA_ms','MaxFPGA_ms', ...
    'P01FPGA_ms','P99FPGA_ms','MissingIDs','RepeatedIDs','BackwardIDs', ...
    'NonpositiveFPGAIntervals','BackwardPCIntervals','ShortIntervals','LongIntervals', ...
    'ShortEventClusters','MedianEventSpacing_s','EqualPCIntervals_pct', ...
    'ExactAdjacentSixAxisMatches','File'});
Timing.PCminusFPGA_span_s = Timing.PCSpan_s-Timing.FPGASpan_s;
Timing.InternalMissingID_pct = 100*Timing.MissingIDs./(Timing.Samples+Timing.MissingIDs);

Noise = table();
for k=1:M
    r=R(k);
    A=table(repmat(r.preset,6,1),repmat(r.mode,6,1),repmat(r.nominal,6,1), ...
        repmat(r.fs,6,1),axisNames',axisUnits',repmat(r.n,6,1), ...
        r.mu',r.sd',r.variance',r.bandRMS',r.totalRMS', ...
        (r.sd.*noiseScale)',(r.bandRMS.*noiseScale)',repmat(r.file,6,1), ...
        'VariableNames',{'Preset','Mode','NominalHz','AnalysisHz','Axis','Unit','Samples', ...
        'Mean','StdDev','Variance','BandRMS','WelchTotalRMS','StdDev_mg_or_mdps', ...
        'BandRMS_mg_or_mdps','File'});
    if k==1, Noise=A; else, Noise=[Noise;A]; end %#ok<AGROW>
end
fullAccel = arrayfun(@(r)mean(r.sd(1:3))*1000/g0,R);
fullGyro = arrayfun(@(r)mean(r.sd(4:6))*1000,R);
bandAccel = arrayfun(@(r)mean(r.bandRMS(1:3))*1000/g0,R);
bandGyro = arrayfun(@(r)mean(r.bandRMS(4:6))*1000,R);
NoiseSummary=table([R.preset]',[R.mode]',[R.nominal]',[R.fs]', ...
    fullAccel,bandAccel,fullGyro,bandGyro,arrayfun(@(r)norm(r.mu(1:3)),R), ...
    arrayfun(@(r)r.mu(4),R),arrayfun(@(r)r.mu(5),R),arrayfun(@(r)r.mu(6),R), ...
    'VariableNames',{'Preset','Mode','NominalHz','AnalysisHz','AccelMeanSD_mg', ...
    'AccelMeanBandRMS_mg','GyroMeanSD_mdps','GyroMeanBandRMS_mdps', ...
    'AccelMeanVectorNorm_mps2','GyroBiasX_dps','GyroBiasY_dps','GyroBiasZ_dps'});

fprintf('\nAnalyzed %d recordings, %d samples. Fs source: %s\n',M,sum([R.n]),rateSource);
fprintf('Scaling: %.3f mg/LSB, %.5f deg/s/LSB; verify full-scale registers.\n', ...
    accel_mg_per_LSB,gyro_dps_per_LSB);
fprintf('\nTiming summary:\n'); disp(Timing(:,{'Preset','Mode','NominalHz','Samples', ...
    'FPGAMeanHz','FPGAMedianHz','PCReceiveHz','JitterSD_ms','MissingIDs','RepeatedIDs', ...
    'ShortIntervals','LongIntervals','ShortEventClusters','MedianEventSpacing_s','EqualPCIntervals_pct'}));
fprintf('\nNoise summary: axis-average RMS/SD, band %.1f-%.1f Hz:\n',commonBand_Hz);
disp(NoiseSummary);
fprintf('\nPer-axis noise statistics:\n'); disp(Noise(:,{'Preset','Axis','Unit','Mean','StdDev','Variance','BandRMS'}));

%% Figure 1: rates, jitter and integrity

% Calculate absolute jitter in milliseconds
jitterTotal = 1000 * [R.jitter]';
jitterRegular = zeros(M,1);

for k = 1:M
    r = R(k);

    valid = r.dF >= shortRatio * r.medianDt & ...
            r.dF <= longRatio * r.medianDt & ...
            r.dF > 0;

    jitterRegular(k) = 1000 * std(r.dF(valid),0);
end

figs = gobjects(0);
figs(end+1) = figure('Name','Sampling overview','Color','w');
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');

% Top left: Nominal and PC reception rates
nexttile;
bar([[R.nominal]', [R.fsPC]']);
grid on;
ylabel('Rate (Hz)');
title('Nominal and measured rates');
legend('Nominal','PC reception','Location','northwest');
presetTicks(labels);

% Top right: PC reception deviation from nominal
nexttile;
bar(100 * ([R.fsPC]' ./ [R.nominal]' - 1));
grid on;
ylabel('Deviation from nominal (%)');
title('Relative rate deviation');
legend('PC reception','Location','best');
presetTicks(labels);

% Bottom left: Absolute sampling interval jitter
nexttile;
bar([jitterTotal, jitterRegular]);
grid on;
ylabel('Standard deviation (ms)');
title('FPGA sampling interval jitter');
legend('Total jitter','Regular-interval jitter','Location','best');
presetTicks(labels);

% Bottom right: ID integrity and interval anomalies
nexttile;
bar([Timing.MissingIDs, ...
     Timing.RepeatedIDs, ...
     Timing.BackwardIDs, ...
     Timing.ShortIntervals, ...
     Timing.LongIntervals]);
grid on;
ylabel('Count');
title('ID integrity and interval anomalies');
legend('Missing IDs','Repeated IDs','Backward IDs', ...
       'Short intervals','Long intervals','Location','best');
presetTicks(labels);

sgtitle('Sampling validation');

%% Figure 2: Regular sampling interval deviations

figs(end+1) = figure('Name','Regular sampling intervals','Color','w');
tiledlayout(ceil(M/2),2,'TileSpacing','compact','Padding','compact');

for k = 1:M
    r = R(k);
    nexttile;
    hold on;

    % Identify regular intervals
    valid = r.dF >= shortRatio * r.medianDt & ...
            r.dF <= longRatio * r.medianDt & ...
            r.dF > 0;

    % Calculate deviation from median in microseconds
    deviation = (r.dF - r.medianDt) * 1e6;

    % Hide anomalies without modifying original data
    deviation(~valid) = NaN;

    plot(r.tF(2:end), deviation, 'Color',colors(k,:));

    yline(0,'--k','Median');

    grid on;
    xlabel('Elapsed time (s)');
    ylabel('Deviation (\mus)');
    
    title(sprintf('%s | SD %.2f µs', ...
        labels(k), std(deviation(valid),0)), ...
        'Interpreter','none');

    xlim([0 r.tF(end)]);
end

sgtitle('Regular sampling interval deviations');


%% Figure 3: Sampling interval anomalies

figs(end+1) = figure('Name','Sampling interval anomalies','Color','w');
tiledlayout(ceil(M/2),2,'TileSpacing','compact','Padding','compact');

for k = 1:M
    r = R(k);
    nexttile;
    hold on;

    % Reference: typical sampling interval
    yline(1000*r.medianDt,'--k','Median');

    % Short intervals
    scatter(r.tF(r.short+1), ...
            1000*r.dF(r.short), ...
            20,'v','filled', ...
            'MarkerFaceColor',[0.85 0.33 0.10]);

    % Long intervals
    scatter(r.tF(r.long+1), ...
            1000*r.dF(r.long), ...
            20,'^','filled', ...
            'MarkerFaceColor',[0.49 0.18 0.56]);

    grid on;
    xlabel('Elapsed time (s)');
    ylabel('Interval (ms)');

    title(sprintf('%s | %d short | %d long', ...
        labels(k),numel(r.short),numel(r.long)), ...
        'Interpreter','none');

    xlim([0 r.tF(end)]);
    ylim([0 1.1*max(r.dF)*1000]);
end

sgtitle('Sampling interval anomalies');


%% Figure 4: periodic anomalies and timebase disagreement
figs(end+1)=figure('Name','Timing anomalies and PC clock','Color','w');
tl=tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
nexttile; hold on;
for k=1:M, plot(R(k).events,k*ones(size(R(k).events)),'|','Color',colors(k,:),'MarkerSize',10); end
set(gca,'YTick',1:M,'YTickLabel',labels,'TickLabelInterpreter','none'); ylim([0.5 M+0.5]); grid on;
xlabel('FPGA elapsed time (s)'); title('Short-interval event clusters');
nexttile; hold on;
for k=1:M, plot(R(k).eventSpacing,'o-','Color',colors(k,:),'MarkerSize',3); end
xlabel('Consecutive event pair'); ylabel('Separation (s)'); title('Event-cluster spacing'); grid on;
nexttile; hold on;
for k=1:M, plot(R(k).tF,R(k).tP-R(k).tF,'Color',colors(k,:)); end
xlabel('FPGA elapsed time (s)'); ylabel('PC - FPGA elapsed time (s)'); grid on; title('Relative clock drift + reception buffering');
a=nexttile; hold(a,'on'); h=gobjects(M,1);
for k=1:M
    r=R(k); edges=0:1:floor(r.tP(end));
    counts=histcounts(r.tP,edges); h(k)=plot(edges(1:end-1)+0.5,counts,'Color',colors(k,:));
end
xlabel('PC elapsed time (s)'); ylabel('Samples per 1-second bin'); grid on; title('PC reception throughput (full bins)');
sharedLegend(a,h,labels);
sgtitle('Timing anomaly periodicity and independent PC reception');

%% FIGURE 5 Stationary accelerometer and gyroscope measurements

sensorNames = ["Accelerometer","Gyroscope"];
sensorUnits = ["m/s^2","deg/s"];
axisColors = lines(3);

for s = 1:2

    channels = (s-1)*3 + (1:3);

    % Determine common symmetric Y-axis limits
    maxAbs = 0;

    for k = 1:M
        centered = R(k).X(:,channels) - R(k).mu(channels);
        maxAbs = max(maxAbs,max(abs(centered),[],'all'));
    end

    yLimit = 1.05 * maxAbs;

    % Create figure
    figs(end+1) = figure('Name',sensorNames(s),'Color','w');

    tiledlayout(ceil(M/2),2, ...
        'TileSpacing','compact', ...
        'Padding','compact');

    for k = 1:M

        r = R(k);
        a = nexttile;
        hold on;

        % Time based on measured sampling frequency
        t = (0:r.n-1)' / r.fs;

        % Remove constant offset from each axis
        centered = r.X(:,channels) - r.mu(channels);

        h = gobjects(3,1);

        % Plot individual sensor axes
        for j = 1:3
            h(j) = plot(t,centered(:,j), ...
                'Color',axisColors(j,:), ...
                'LineWidth',0.5);
        end

        % Standard deviation per axis
        sigma = std(centered,0,1);

        yline(0,'--k','HandleVisibility','off');

        grid on;
        box on;

        xlim([0 60]);
        ylim([-yLimit yLimit]);

        xlabel('Elapsed time (s)');
        ylabel(sensorUnits(s));

        title(sprintf('%s\nSD: X=%.4f | Y=%.4f | Z=%.4f', ...
            labels(k),sigma(1),sigma(2),sigma(3)), ...
            'Interpreter','none');

    end

    sharedLegend(a,h,["X","Y","Z"]);

    sgtitle(sensorNames(s) + ...
        " stationary measurements (mean-centered)");

end

%% Figure 6: centered per-axis distributions, preserving different noise scales
figs(end+1)=figure('Name','Sensor noise distributions','Color','w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for j=1:6
    a=nexttile; hold(a,'on'); h=gobjects(M,1);
    % A shared bin grid across presets; bin width is one raw quantization step.
    % Each trace is independently centered to show noise rather than DC bias.
    maxAbs=max(arrayfun(@(r)max(abs(r.X(:,j)-r.mu(j))),R));
    halfBins=max(2,ceil(maxAbs/scale(j))+1); edges=(-halfBins:halfBins)*scale(j);
    for k=1:M
        h(k)=histogram(R(k).X(:,j)-R(k).mu(j),edges,'Normalization','pdf', ...
            'DisplayStyle','stairs','EdgeColor',colors(k,:),'LineWidth',1.2);
    end
    xlabel('Measurement - mean ('+axisUnits(j)+")"); ylabel('Probability density'); grid on; title(axisTitles(j));
end
sharedLegend(a,h,labels); sgtitle('Centered idle noise distributions (common bin width per axis)');

%% Figure 7: Gaussian comparison for each axis (standardized)
figs(end+1)=figure('Name','Standardized noise distributions','Color','w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for j=1:6
    a=nexttile; hold(a,'on'); h=gobjects(M+1,1);
    for k=1:M
        if R(k).sd(j)>0, zz=(R(k).X(:,j)-R(k).mu(j))/R(k).sd(j); else, zz=zeros(R(k).n,1); end
        h(k)=histogram(zz,-6:0.2:6,'Normalization','pdf','DisplayStyle','stairs', ...
            'EdgeColor',colors(k,:),'LineWidth',1);
    end
    z=-6:0.02:6; h(end)=plot(z,exp(-z.^2/2)/sqrt(2*pi),'k--','LineWidth',1.4);
    xlabel('Standardized measurement'); ylabel('Probability density'); grid on; title(axisTitles(j));
end
sharedLegend(a,h,[labels;"Standard normal"]); sgtitle('Gaussian reference comparison (visual, not a normality test)');

%% Figure 8: noise magnitude and stationary offsets
figs(end+1)=figure('Name','Noise and bias comparison','Color','w');
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
SD=vertcat(R.sd); MU=vertcat(R.mu);
nexttile; bar(SD(:,1:3)*1000/g0); grid on; ylabel('SD (mg)'); title('Accelerometer noise'); legend('X','Y','Z','Location','best'); presetTicks(labels);
nexttile; bar(SD(:,4:6)*1000); grid on; ylabel('SD (mdps)'); title('Gyroscope noise'); legend('X','Y','Z','Location','best'); presetTicks(labels);
nexttile; bar(MU(:,1:3)); grid on; ylabel('Mean (m/s^2)'); title('Acceleration mean (includes gravity)'); legend('X','Y','Z','Location','best'); presetTicks(labels);
nexttile; bar(MU(:,4:6)); grid on; ylabel('Mean (deg/s)'); title('Stationary gyroscope offset'); legend('X','Y','Z','Location','best'); presetTicks(labels);
sgtitle('Per-axis noise and stationary mean');

%% Figure 9: Welch PSD, six axes, full available band per preset
figs(end+1)=figure('Name','Stationary power spectral density','Color','w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for j=1:6
    a=nexttile; hold(a,'on'); h=gobjects(M,1);
    for k=1:M
        r=R(k); keep=r.f>0 & isfinite(r.P(:,j));
        h(k)=semilogy(r.f(keep),max(r.P(keep,j),realmin),'Color',colors(k,:));
    end
    xline(commonBand_Hz(2),':','Comparison band'); set(gca,'YScale','log'); grid on;
    xlabel('Frequency (Hz)'); ylabel('PSD ('+axisUnits(j)+")^2/Hz"); title(axisTitles(j));
end
sharedLegend(a,h,labels); sgtitle(sprintf('One-sided Welch PSD | %.1f s Hann windows | 50%% overlap | measured Fs',welchWindow_s));

%% Figure 10: cumulative noise RMS and same-band comparison
figs(end+1)=figure('Name','Common-band noise comparison','Color','w');
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
a=nexttile; hold(a,'on'); h=gobjects(M,1);
for k=1:M
    r=R(k); y=sqrt(max(cumtrapz(r.f,r.P(:,1:3),1),0))*1000/g0;
    h(k)=plot(r.f,mean(y,2),'Color',colors(k,:));
end
xlim([0 commonBand_Hz(2)]); grid on; xlabel('Upper frequency (Hz)'); ylabel('Mean axis RMS (mg)'); title('Integrated accelerometer noise');
a=nexttile; hold(a,'on');
for k=1:M
    r=R(k); y=sqrt(max(cumtrapz(r.f,r.P(:,4:6),1),0))*1000;
    h(k)=plot(r.f,mean(y,2),'Color',colors(k,:));
end
xlim([0 commonBand_Hz(2)]); grid on; xlabel('Upper frequency (Hz)'); ylabel('Mean axis RMS (mdps)'); title('Integrated gyroscope noise');
nexttile; bar([fullAccel,bandAccel]); grid on; ylabel('Mean axis RMS (mg)'); title('Accelerometer: full vs common band');
legend('Full-band sample SD','Common-band Welch RMS','Location','best'); presetTicks(labels);
nexttile; bar([fullGyro,bandGyro]); grid on; ylabel('Mean axis RMS (mdps)'); title('Gyroscope: full vs common band');
legend('Full-band sample SD','Common-band Welch RMS','Location','best'); presetTicks(labels);
sgtitle(sprintf('Noise comparison in common %.1f-%.1f Hz band (not a filter specification)',commonBand_Hz));

%% Save reproducible summaries (and optionally all displayed plots)
if saveTables || saveFigures
    if ~isfolder(outputDir), mkdir(outputDir); end
end
if saveTables
    writetable(Timing,fullfile(outputDir,'timing_summary.csv'));
    writetable(Noise,fullfile(outputDir,'noise_per_axis.csv'));
    writetable(NoiseSummary,fullfile(outputDir,'noise_summary.csv'));
end
if saveFigures
    for k=1:numel(figs)
        name=regexprep(get(figs(k),'Name'),'[^a-zA-Z0-9]+','_');
        exportgraphics(figs(k),fullfile(outputDir,sprintf('%02d_%s.png',k,name)),'Resolution',180);
    end
end
fprintf('\nAnalysis complete. Summary folder (if enabled): %s\n',outputDir);

%% Local functions (base MATLAB only)
function q=percentileLocal(x,p)
    x=sort(x(:)); n=numel(x); idx=1+(n-1)*p/100;
    lo=floor(idx); hi=ceil(idx); w=idx-lo;
    q=x(lo).'.*(1-w)+x(hi).'.*w;
end
function m=medianOrNaN(x)
    if isempty(x), m=NaN; else, m=median(x); end
end
function [P,f,L]=welchLocal(X,fs,window_s)
    % Periodic Hann, 50% overlap, segment mean removal, no zero-padding.
    L=min(size(X,1),max(4,round(fs*window_s)));
    hop=L-floor(L/2); w=0.5-0.5*cos(2*pi*(0:L-1)'/L);
    nBins=floor(L/2)+1; P=zeros(nBins,size(X,2)); nSeg=0;
    for start=1:hop:(size(X,1)-L+1)
        seg=X(start:start+L-1,:); seg=(seg-mean(seg,1)).*w;
        F=fft(seg,L,1); Q=abs(F(1:nBins,:)).^2/(fs*sum(w.^2));
        if mod(L,2)==0, Q(2:end-1,:)=2*Q(2:end-1,:);
        else, Q(2:end,:)=2*Q(2:end,:); end
        P=P+Q; nSeg=nSeg+1;
    end
    P=P/nSeg; f=(0:nBins-1)'*(fs/L);
end
function rmsVal=bandRmsLocal(P,f,band)
    if band(1)<f(1) || band(2)>f(end) || band(2)<=band(1)
        warning('Common band not supported by this recording; returning NaN.');
        rmsVal=nan(1,size(P,2)); return;
    end
    fq=[band(1); f(f>band(1)&f<band(2)); band(2)];
    pq=interp1(f,P,fq,'linear'); rmsVal=sqrt(max(trapz(fq,pq,1),0));
end
function presetTicks(labels)
    set(gca,'XTick',1:numel(labels),'XTickLabel',labels,'TickLabelInterpreter','none');
    xtickangle(35);
end
function sharedLegend(ax,h,labels)
    lg=legend(ax,h,labels,'Interpreter','none','Orientation','horizontal','NumColumns',min(4,numel(labels)));
    lg.Layout.Tile='south';
end
