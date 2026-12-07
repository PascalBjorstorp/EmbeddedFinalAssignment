%% A8.1 | Filter specification analysis (833 Hz HP only)
% Run from PCFiles or repository root. No additional toolbox required.
% Uses the exact December 7 pilot-session filename pattern by default.
% Do not include held-out test data in this analysis.
% Candidate responses are illustrative Butterworth designs, NOT final FIR/IIR.
clearvars; close all; clc;

%% Settings
projectRoot=pwd;
if ~isfolder(fullfile(projectRoot,'Data')), projectRoot=fileparts(projectRoot); end
if ~isfolder(fullfile(projectRoot,'Data')), projectRoot='/home/pascal/Embedded/EmbeddedFinalAssignment'; end
dataDir=fullfile(projectRoot,'Data'); outputDir=fullfile(projectRoot,'PCFiles','filter_specifications');
classes=["idle","square","triangle","circle","stroke"];
pilotPattern='*_20261207_112*.csv'; % change only to a design/validation dataset
referenceHz=784.216654983965; rateTolerance=0.05;
minSpan_s=2.5; maxSpan_s=3.2;
accel_mg_per_LSB=0.122; gyro_dps_per_LSB=0.00875; g0=9.80665;
scale=[repmat(accel_mg_per_LSB*g0/1000,1,3),repmat(gyro_dps_per_LSB,1,3)];
axisNames=["ax","ay","az","gx","gy","gz"];
sensorNames=["Accelerometer","Gyroscope"];
units=["(m/s^2)^2/Hz","(deg/s)^2/Hz"];
welchWindow_s=1.5; overlapFraction=0.5;
% Editable candidates: [passband edge Hz, stopband edge Hz, Apass dB, Astop dB]
specNames=["Aggressive","Balanced","Conservative"];
specs=[3 8 1 30; 5 10 1 30; 10 20 1 30];
selectedSpec=2; % starting proposal only, not a finalized choice
saveTables=true; saveFigures=false;
colors=lines(numel(classes)); specColors=lines(size(specs,1));
if saveTables || saveFigures
    if ~isfolder(outputDir), mkdir(outputDir); end
end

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

%% Compute spectra and cumulative power (all individual trials)
% Uniform sample order at median measured reception rate; PC times are batched.
% Mean-center for AC power analysis only. Do not remove DC from actual inputs.
L=2*floor(min(round(welchWindow_s*Fs),min([R.n]))/2);
f=(0:L/2)'*Fs/L; df=Fs/L;
Psensor=zeros(numel(f),2,M); Csensor=Psensor;
for k=1:M
    X=R(k).X; P=welchLocal(X-mean(X,1),Fs,L,overlapFraction);
    Psensor(:,:,k)=[sum(P(:,1:3),2),sum(P(:,4:6),2)];
    Csensor(:,:,k)=cumulativeLocal(Psensor(:,:,k));
end
assert(all(isfinite(Csensor),'all'),'A recording has zero AC power or invalid spectrum.');
classP=zeros(numel(f),2,numel(classes)); classC=classP;
for c=1:numel(classes)
    classP(:,:,c)=median(Psensor(:,:,group==c),3);
    classC(:,:,c)=median(Csensor(:,:,group==c),3);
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

%% Figure 1 | Where is the useful movement and idle power?
figs=gobjects(3,1);
figs(1)=figure('Name','Gesture spectra','Color','w','Position',[80 80 1250 520]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    nexttile; hold on;
    for c=1:numel(classes)
        semilogy(f,max(classP(:,s,c),realmin),'Color',colors(c,:),'LineWidth',1.7,'DisplayName',classes(c));
    end
    if ~isempty(Pstationary)
        cols=(s-1)*3+(1:3);
        semilogy(fStationary,max(sum(Pstationary(:,cols),2),realmin),'k--','LineWidth',1.4,'DisplayName','Stationary reference');
    end
    set(gca,'YScale','log'); grid on; box on; xlim([0 40]);
    xlabel('Frequency (Hz)'); ylabel(units(s)); title(sensorNames(s));
    legend('Location','best');
end
sgtitle('Median gesture PSD | summed axis power');

%% Figure 2 | Retained power versus ideal bandwidth
figs(2)=figure('Name','Gesture bandwidth','Color','w','Position',[80 80 1250 520]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
for s=1:2
    nexttile; hold on;
    for c=1:numel(classes)
        plot(f,100*classC(:,s,c),'Color',colors(c,:),'LineWidth',1.8,'DisplayName',classes(c));
    end
    % Dotted envelope: minimum over every active trial, including stroke 11.
    plot(f,100*min(Csensor(:,s,group~=1),[],3),'k:','LineWidth',1.7,'DisplayName','Worst active trial');
    for hz=[5 10 15 20], xline(hz,':','HandleVisibility','off'); end
    yline(95,'--','95%','HandleVisibility','off');
    xlabel('Upper frequency (Hz)'); ylabel('Retained AC power (%)');
    xlim([0 30]); ylim([0 102]); grid on; box on; title(sensorNames(s)); legend('Location','southeast');
end
sgtitle('Cumulative power | ideal bandwidth, not a realizable filter');

%% Candidate specifications | illustrative minimum-order Butterworth responses
% Use a stable analytical magnitude response with bilinear prewarping.
% This is a specification screening step, NOT causal filtering or FIR design.
J=size(specs,1); assert(numel(specNames)==J,'Give each specification a name');
assert(selectedSpec>=1 && selectedSpec<=J && selectedSpec==round(selectedSpec),'Invalid selectedSpec');
assert(all(specs(:,1)>0 & specs(:,2)>specs(:,1) & specs(:,2)<Fs/2 & specs(:,3)>0 & specs(:,4)>specs(:,3)), ...
    'Invalid passband/stopband constraints.');
order=zeros(J,1); fc=order; actualAp=order; actualAs=order;
fPlot=linspace(0,min(40,Fs/2),6001)'; response=zeros(numel(fPlot),J);
retention=zeros(M,2,J); filteredPower=retention;
for j=1:J
    fp=specs(j,1); fst=specs(j,2); Ap=specs(j,3); As=specs(j,4);
    wp=tan(pi*fp/Fs); ws=tan(pi*fst/Fs);
    ep2=10^(Ap/10)-1; es2=10^(As/10)-1;
    order(j)=ceil(log(es2/ep2)/(2*log(ws/wp)));
    wc=wp/ep2^(1/(2*order(j))); fc(j)=Fs/pi*atan(wc);
    H2=butterPower(f,Fs,wc,order(j));
    response(:,j)=10*log10(max(butterPower(fPlot,Fs,wc,order(j)),realmin));
    actualAp(j)=-10*log10(butterPower(fp,Fs,wc,order(j)));
    actualAs(j)=-10*log10(butterPower(fst,Fs,wc,order(j)));
    for k=1:M
        filteredPower(k,:,j)=sum(Psensor(:,:,k).*H2,1)*df;
        retention(k,:,j)=100*filteredPower(k,:,j)./(sum(Psensor(:,:,k),1)*df);
    end
end
SpecTable=table(specNames',repmat(Fs,J,1),specs(:,1),specs(:,2),specs(:,2)-specs(:,1),specs(:,3),specs(:,4), ...
    order,fc,actualAp,actualAs,'VariableNames',{'Specification','Fs_Hz','Fpass_Hz','Fstop_Hz','Transition_Hz','Apass_dB','Astop_dB', ...
    'IllustrativeButterworthOrder','Butterworth3dB_Hz','LossAtFpass_dB','AttenuationAtFstop_dB'});
fprintf('\nCandidate specifications (illustrative IIR responses only):\n'); disp(SpecTable);
Summary=table(); TrialSummary=table();
basePower=reshape(sum(Psensor,1)*df,2,M)';
for s=1:2
    idle0=median(basePower(group==1,s));
    for j=1:J
        idleF=median(filteredPower(group==1,s,j));
        for c=1:numel(classes)
            ix=find(group==c); a=retention(ix,s,j); [lo,worst]=min(a);
            ratio=10*log10(median(filteredPower(ix,s,j))/idleF);
            ratio0=10*log10(median(basePower(ix,s))/idle0);
            row=table(specNames(j),classes(c),sensorNames(s),numel(ix),median(a),lo,R(ix(worst)).file,ratio,ratio-ratio0, ...
                'VariableNames',{'Specification','Class','Sensor','Trials','MedianRetained_pct','WorstRetained_pct','WorstFile','ClassToIdle_dB','GainVsRaw_dB'});
            Summary=[Summary;row]; %#ok<AGROW>
        end
        for k=1:M
            row=table(specNames(j),R(k).class,R(k).file,sensorNames(s),retention(k,s,j),basePower(k,s),filteredPower(k,s,j), ...
                'VariableNames',{'Specification','Class','File','Sensor','Retained_pct','RawPower','EstimatedFilteredPower'});
            TrialSummary=[TrialSummary;row]; %#ok<AGROW>
        end
    end
end
fprintf('\nRetention and active-to-idle power separation (estimated, not classification):\n'); disp(Summary);

%% Figure 3 | Specification trade-offs
figs(3)=figure('Name','Candidate filter specifications','Color','w','Position',[60 60 1280 800]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
nexttile([1 2]); hold on;
for j=1:J
    plot(fPlot,response(:,j),'Color',specColors(j,:),'LineWidth',1.8, ...
        'DisplayName',sprintf('%s (%g/%g Hz, N=%d)',specNames(j),specs(j,1),specs(j,2),order(j)));
end
% Reference mask for the selected proposal only (not the other candidates).
xline(specs(selectedSpec,1),'--k','Fpass','HandleVisibility','off');
xline(specs(selectedSpec,2),'--k','Fstop','HandleVisibility','off');
yline(-specs(selectedSpec,3),':k','-Apass','HandleVisibility','off');
yline(-specs(selectedSpec,4),':k','-Astop','HandleVisibility','off');
xlabel('Frequency (Hz)'); ylabel('Magnitude (dB)'); grid on; box on;
xlim([0 min(40,Fs/2)]); ylim([-80 2]); legend('Location','southwest');
title("Illustrative Butterworth responses | reference limits: "+specNames(selectedSpec));
for s=1:2
    nexttile; hold on;
    for c=1:numel(classes)
        values=reshape(retention(group==c,s,:),nnz(group==c),J);
        plot(1:J,median(values,1),'-o','Color',colors(c,:),'LineWidth',1.7,'DisplayName',classes(c));
    end
    worst=reshape(min(retention(group~=1,s,:),[],1),1,J);
    plot(1:J,worst,'k:d','LineWidth',1.7,'DisplayName','Worst active trial');
    xticks(1:J); xticklabels(cellstr(specNames)); xlim([0.8 J+0.2]); ylim([0 103]);
    ylabel('Estimated retained AC power (%)'); grid on; box on; title(sensorNames(s));
    legend('Location','best');
end
sgtitle('Filter specification screening | no final filter selected');

%% Save results for Filter Designer
if saveTables
    writetable(SpecTable,fullfile(outputDir,'candidate_specifications.csv'));
    writetable(Summary,fullfile(outputDir,'class_retention_and_power_ratio.csv'));
    writetable(TrialSummary,fullfile(outputDir,'trial_retention.csv'));
end
if saveFigures
    for k=1:numel(figs), exportgraphics(figs(k),fullfile(outputDir,sprintf('figure_%d.png',k)),'Resolution',180); end
end
fprintf('\nFilter Designer starting proposal: Fs=%.4f Hz, Fpass=%g Hz, Fstop=%g Hz, Apass=%g dB, Astop=%g dB.\n',Fs,specs(selectedSpec,:));
fprintf('Use identical constraints for FIR and IIR. Verify deployment Fs and causal behavior separately.\n');

%% Local functions
function H2=butterPower(f,Fs,wc,N)
    % log-domain computation avoids overflow near Nyquist.
    q=tan(pi*min(max(f,0),Fs/2)/Fs)/wc;
    q=max(q,0); a=2*N*log(q); H2=exp(-max(a,0))./(1+exp(-abs(a)));
    H2(f==0)=1; H2(f>=Fs/2)=0;
end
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
