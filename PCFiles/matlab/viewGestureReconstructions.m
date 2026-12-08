function viewGestureReconstructions(mode)
% Interactive 2-D IMU trajectory browser. Run viewGestureReconstructions.
% Data are loaded on demand, with the most recently viewed source cached.
% Uses the measured calibration and the same preliminary 3/8 Hz filters
% as the decimation experiment. No Signal Processing Toolbox required.
% Position is a diagnostic: integration assumes zero initial velocity and
% optionally zero final velocity, not measured absolute position.
if nargin==0, mode="interactive"; end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if ~isfolder(fullfile(root,'Data'))
    root=pwd; if ~isfolder(fullfile(root,'Data')),root=fileparts(root);end
end
assert(isfolder(fullfile(root,'Data')),'Keep this file in PCFiles/matlab or run from the repository.');
dataDir=fullfile(root,'Data');
cal=calibrationLocal();
[fir,sos,fsDesign]=filtersLocal();
entries=indexLocal(dataDir);
assert(~isempty(entries),'No compatible recordings found under %s.',dataDir);
names=["Recorded gestures","Continuous gestures","Calibration reference"];
Dvals=[1 4 8 16 32];
items=struct([]); current=1; lastKey=""; cache=struct();
fig=figure('Name','IMU reconstruction viewer','NumberTitle','off','Color','w',...
    'Units','normalized','Position',[.07 .09 .86 .82],'KeyPressFcn',@keyPress,...
    'WindowScrollWheelFcn',@wheel,'Visible','off','MenuBar','none','ToolBar','figure');
uicontrol(fig,'Style','text','String','Dataset','Units','normalized','Position',[.025 .955 .16 .026],'BackgroundColor','w','HorizontalAlignment','left');
dataset=uicontrol(fig,'Style','popupmenu','String',cellstr(names),'Units','normalized','Position',[.025 .916 .20 .036],'Callback',@datasetChanged);
uicontrol(fig,'Style','text','String','Shape / calibration type','Units','normalized','Position',[.24 .955 .17 .026],'BackgroundColor','w','HorizontalAlignment','left');
shape=uicontrol(fig,'Style','popupmenu','Units','normalized','Position',[.24 .916 .15 .036],'Callback',@shapeChanged);
uicontrol(fig,'Style','text','String','Filter output rate','Units','normalized','Position',[.405 .955 .15 .026],'BackgroundColor','w','HorizontalAlignment','left');
rate=uicontrol(fig,'Style','popupmenu','String',{'Full rate','/4 (~196 Hz)','/8 (~98 Hz)','/16 (~49 Hz)','/32 (~24.5 Hz)'},'Value',4,...
    'Units','normalized','Position',[.405 .916 .16 .036],'Callback',@redraw);
velocity=uicontrol(fig,'Style','checkbox','String','Zero final velocity','Value',1,...
    'BackgroundColor','w','Units','normalized','Position',[.58 .920 .19 .032],'Callback',@redraw);
bad=uicontrol(fig,'Style','checkbox','String','Show flagged','Value',0,...
    'BackgroundColor','w','Units','normalized','Position',[.79 .920 .16 .032],'Callback',@shapeChanged);
prev=uicontrol(fig,'Style','pushbutton','String','< Previous','Units','normalized','Position',[.025 .864 .09 .038],'Callback',@(~,~)move(-1));
next=uicontrol(fig,'Style','pushbutton','String','Next >','Units','normalized','Position',[.12 .864 .09 .038],'Callback',@(~,~)move(1));
slider=uicontrol(fig,'Style','slider','Units','normalized','Position',[.23 .872 .47 .025],'Min',1,'Max',2,'Value',1,'Callback',@slide);
counter=uicontrol(fig,'Style','text','String','','Units','normalized','Position',[.72 .865 .24 .034],...
    'BackgroundColor','w','HorizontalAlignment','left','FontWeight','bold');
info=uicontrol(fig,'Style','text','String','','Units','normalized','Position',[.025 .805 .95 .052],...
    'BackgroundColor','w','HorizontalAlignment','left','FontSize',10);
pos=[.07 .44 .38 .30; .55 .44 .38 .30; .07 .085 .38 .30; .55 .085 .38 .30];
ax=gobjects(4,1);
for k=1:4, ax(k)=axes(fig,'Units','normalized','Position',pos(k,:));end
uicontrol(fig,'Style','text','String','Scroll wheel / Left-Right arrows: previous-next | green dot: start | red cross: end | same PCA plane and scale',...
    'Units','normalized','Position',[.025 .012 .95 .032],'BackgroundColor','w','ForegroundColor',[.3 .3 .3],'HorizontalAlignment','left');
datasetChanged();
if mode=="selftest"
    % Smoke-test actual rendering, selectors and all source types.
    assert(numel(items)>0);
    for ds=1:3
        set(dataset,'Value',ds);datasetChanged();
        assert(~isempty(items),'Empty dataset %d',ds);
        choices=get(shape,'String');
        for j=1:numel(choices)
            set(shape,'Value',j);shapeChanged();
            assert(~isempty(items),'Empty shape selection.');
            assert(isfield(cache,'X'),'Failed to load %s',items(current).label);
            for k=1:4,assert(~isempty(findobj(ax(k),'Type','line')),'Plot failed.');end
        end
        move(1);move(-1);
    end
    set(dataset,'Value',2);datasetChanged();
    set(rate,'Value',5);redraw();set(velocity,'Value',0);redraw();
    fprintf('Viewer self-test passed: %d indexed entries; datasets, selectors and four panels.\n',numel(entries));
    close(fig);return
end
set(fig,'Visible','on');

    function datasetChanged(varargin)
        subset=entries([entries.dataset]==get(dataset,'Value'));
        cls=unique(string({subset.cls}),'stable');
        set(shape,'String',cellstr(["All",cls]),'Value',1);
        shapeChanged();
    end
    function shapeChanged(varargin)
        subset=entries([entries.dataset]==get(dataset,'Value'));
        opts=string(get(shape,'String')); selected=opts(get(shape,'Value'));
        if selected~="All",subset=subset(string({subset.cls})==selected);end
        if ~get(bad,'Value'),subset=subset(~[subset.flagged]);end
        items=subset; current=1;
        redraw();
    end
    function move(step)
        if isempty(items),return;end
        current=max(1,min(numel(items),current+step));redraw();
    end
    function slide(varargin)
        current=round(get(slider,'Value'));redraw();
    end
    function keyPress(~,event)
        switch event.Key
            case {'rightarrow','downarrow','pagedown'},move(1);
            case {'leftarrow','uparrow','pageup'},move(-1);
            case 'home',current=1;redraw();
            case 'end',current=numel(items);redraw();
        end
    end
    function wheel(~,event)
        move(sign(event.VerticalScrollCount));
    end
    function redraw(varargin)
        count=numel(items);
        if count==0
            set(counter,'String','0 / 0');set(info,'String','No unflagged recordings in this selection. Enable Show flagged.');
            set(slider,'Enable','off');set(prev,'Enable','off');set(next,'Enable','off');
            for a=ax',cla(a);end
            return
        end
        current=max(1,min(count,current));
        set(slider,'Min',1,'Max',max(count,2),'Value',current,'SliderStep',[1/max(1,count-1) min(1,10/max(1,count-1))],...
            'Enable',onOff(count>1));
        set(prev,'Enable',onOff(current>1));set(next,'Enable',onOff(current<count));
        set(counter,'String',sprintf('%d / %d',current,count));
        e=items(current);D=Dvals(get(rate,'Value'));zeroEnd=logical(get(velocity,'Value'));
        try
            if lastKey~=e.path
                T=readtable(e.path); raw=double(T{:,{'ax','ay','az','gx','gy','gz'}});
                t=double(T.time_s(:));
                assert(all(isfinite([t,raw]),'all') && all(diff(t)>=0),'Invalid recording.');
                fs=e.fs;
                if ~isfinite(fs),fs=hostRateLocal(t);end
                assert(fs>740 && fs<825,'Recording is not at the supported ~783 Hz acquisition rate.');
                init=cal.pilotInit_s;if e.dataset~=1 || e.first>1,init=cal.continuousInit_s;end
                [X,gate,rest,n0]=compensateLocal(raw,fs,cal,9.80665,init);
                X=X(n0+1:end,:);
                % Filter the whole available record, before extracting a gesture.
                Y=filterFIRLocal(fir,X); Z=filterIIRLocal(sos,X);
                cache=struct('X',X,'FIR',Y,'IIR',Z,'fs',fs,'n0',n0,'rest',rest,'gate',gate(n0+1:end));
                lastKey=e.path;
            end
            lo=max(1,e.first-cache.n0);
            hi=min(size(cache.X,1),e.last-cache.n0);
            if (e.dataset==2 || e.first>1) && e.cls~="idle",hi=min(size(cache.X,1),hi+round(.35*cache.fs));end
            if ~isfinite(hi),hi=size(cache.X,1);end
            assert(hi>lo+2,'Not enough usable samples in this window.');
            ix=lo:hi;dx=lo:D:hi;fs=cache.fs;
            P0=positionLocal(cache.X(ix,:),fs,zeroEnd);
            PI=positionLocal(cache.IIR(dx,:),fs/D,zeroEnd);
            PF=positionLocal(cache.FIR(dx,:),fs/D,zeroEnd);
            % One reference PCA plane for all three trajectories.
            [~,~,V]=svd(P0-mean(P0,1),'econ');basis=V(:,1:2);
            U0=P0*basis;UI=PI*basis;UF=PF*basis;
            uv=[U0;UI;UF]; center=(min(uv,[],1)+max(uv,[],1))/2;
            span=max(.02,max(max(uv,[],1)-min(uv,[],1)))*1.12;
            lim=[center(1)+[-1 1]*span/2,center(2)+[-1 1]*span/2];
            drawOne(ax(1),U0,[.45 .45 .45],sprintf('Compensated, no filter | %.1f Hz',fs),lim);
            drawOne(ax(2),UI,[.12 .47 .71],sprintf('IIR, 3/8 Hz | %.2f Hz',fs/D),lim);
            drawOne(ax(3),UF,[.17 .63 .17],sprintf('FIR, 3/8 Hz | %.2f Hz',fs/D),lim);
            a=ax(4);cla(a);hold(a,'on');
            plot(a,U0(:,1),U0(:,2),'--','Color',[.5 .5 .5],'LineWidth',1.25,'DisplayName','Unfiltered');
            plot(a,UI(:,1),UI(:,2),'Color',[.12 .47 .71],'LineWidth',1.6,'DisplayName','IIR');
            plot(a,UF(:,1),UF(:,2),'Color',[.17 .63 .17],'LineWidth',1.6,'DisplayName','FIR');
            markEnds(a,UI);markEnds(a,UF);finishAxes(a,lim,'Overlay');legend(a,'Location','best');
            warn="";
            if ~cache.rest,warn=warn+" | startup gravity uncertain";end
            if e.flagged,warn=warn+" | FLAGGED: "+e.reason;end
            if ~zeroEnd,warn=warn+" | no endpoint correction";end
            if e.dataset==3,warn=warn+" | calibration reference, not a gesture";end
            set(info,'String',sprintf('%s | %s\n%d output samples | effective %.2f Hz | filter design %.2f Hz | gravity gate %.1f%%%s',...
                e.cls,e.label,numel(dx),fs/D,fsDesign,100*mean(cache.gate(ix)),char(warn)));
            drawnow limitrate;
        catch ME
            lastKey="";cache=struct();
            for a=ax',cla(a);end
            set(info,'String',"Cannot reconstruct "+e.label+": "+string(ME.message));
            if mode=="selftest",rethrow(ME);end
        end
    end
end

function s=onOff(v)
if v,s='on';else,s='off';end
end

function drawOne(ax,U,color,t,lim)
cla(ax);hold(ax,'on');plot(ax,U(:,1),U(:,2),'Color',color,'LineWidth',1.65);
markEnds(ax,U);finishAxes(ax,lim,t);
end

function markEnds(ax,U)
plot(ax,U(1,1),U(1,2),'o','MarkerSize',5,'MarkerFaceColor',[.1 .65 .2],...
    'MarkerEdgeColor','none','HandleVisibility','off');
plot(ax,U(end,1),U(end,2),'x','Color',[.85 .2 .2],'MarkerSize',7,...
    'LineWidth',1.4,'HandleVisibility','off');
end

function finishAxes(ax,lim,t)
axis(ax,'equal');xlim(ax,lim(1:2));ylim(ax,lim(3:4));grid(ax,'on');box(ax,'on');
xlabel(ax,'U (m)');ylabel(ax,'V (m)');title(ax,t,'Interpreter','none');
end

function E=indexLocal(dataDir)
E=struct('dataset',{},'cls',{},'label',{},'path',{},'fs',{},'first',{},'last',{},'flagged',{},'reason',{});
classes=["circle","square","triangle","stroke","idle"];
for cls=classes
    files=dir(fullfile(dataDir,cls,'*.csv'));
    for k=1:numel(files)
        p=fullfile(files(k).folder,files(k).name);
        fid=fopen(p,'r'); if fid<0,continue;end
        hdr=fgetl(fid);fclose(fid);
        if ~ischar(hdr) || ~strcmp(strtrim(hdr),'time_s,ax,ay,az,gx,gy,gz'),continue;end
        % Inspect data quality, retaining flagged captures as optional views.
        try
            T=readtable(p);raw=double(T{:,2:7});t=double(T.time_s);
            if size(raw,1)<4 || any(~isfinite([t,raw]),'all') || any(diff(t)<0),continue;end
            fs=hostRateLocal(t);
            if ~isfinite(fs)||fs<740||fs>825,continue;end
            reasons=strings(0,1);
            if any(raw(:)<-32768 | raw(:)>32767 | raw(:)~=round(raw(:))),continue;end
            if mean(abs(raw(:))>=32700)>.001,reasons(end+1)="near saturation >0.1%";end
            if mean(all(diff(raw,1,1)==0,2))>.10,reasons(end+1)="excessive repeated samples";end
            first=1; last=size(raw,1); label=string(files(k).name);
            meta=replace(string(p),".csv",".json");
            if isfile(meta)
                m=jsondecode(fileread(meta));
                ph=m.phases(strcmp({m.phases.label},'gesture'));
                assert(numel(ph)==1,'Expected one gesture phase.');
                first=double(ph.first_row)+1; last=double(ph.end_row_exclusive);
                assert(first>=1 && last<=size(raw,1) && first<last,'Invalid gesture indices.');
                fs=double(m.sample_rate_hz);
                if isfield(m,'source') && strcmp(m.source,'reconstructed_legacy')
                    label=label+" | synthetic context";
                end
            end
            duration=(last-first)/fs;
            if duration<2.5 || duration>3.2,reasons(end+1)="unexpected duration";end
            E(end+1)=entryLocal(1,cls,label,p,fs,first,last,~isempty(reasons),strjoin(reasons,", ")); %#ok<AGROW>
        catch ME
            warning('Skipping %s: %s',files(k).name,ME.message);
        end
    end
end
sessions=dir(fullfile(dataDir,'calibration','session_*'));
for s=1:numel(sessions)
    session=fullfile(sessions(s).folder,sessions(s).name);
    files=dir(fullfile(session,'*','*','*.json'));
    accepted=containers.Map('KeyType','char','ValueType','any');
    [~,ix]=sort(string(fullfile({files.folder},{files.name})));files=files(ix);
    for k=1:numel(files)
        try
            m=jsondecode(fileread(fullfile(files(k).folder,files(k).name)));
            [~,folder]=fileparts(files(k).folder);[~,base]=fileparts(files(k).name);
            p=fullfile(files(k).folder,m.csv);
            if ~strcmp(m.status,'accepted')||~strcmp(folder,m.task.id)||~strcmp(m.csv,[base '.csv'])||~isfile(p),continue;end
            if ~m.quality.sequence_verified||any(structfun(@(v)v~=0,m.stream_errors))||m.nominal_odr_hz~=833,continue;end
            accepted(m.task.id)={p,m};
        catch
            % Old or incomplete metadata is not a verified recording.
        end
    end
    ids=sort(keys(accepted));
    for k=1:numel(ids)
        v=accepted(ids{k});p=v{1};m=v{2};stage=string(m.task.stage);
        fs=double(m.quality.host_rate_hz);
        if ~isfinite(fs)||fs<740||fs>825,continue;end
        flagged=m.quality.near_rail_fraction>0;reason="";
        if flagged,reason="near saturation";end
        if stage=="gesture"
            cls=string(m.task.gesture);
            for h=1:numel(m.phases)
                ph=m.phases(h);
                if startsWith(string(ph.label),cls+"_")
                    E(end+1)=entryLocal(2,cls,string(m.task.id)+"/"+string(ph.label)+" | "+string(m.csv),...
                        p,fs,double(ph.first_row)+1,double(ph.end_row_exclusive),flagged,reason); %#ok<AGROW>
                elseif startsWith(string(ph.label),"idle")
                    E(end+1)=entryLocal(2,"idle",string(m.task.id)+"/"+string(ph.label)+" | "+string(m.csv),...
                        p,fs,double(ph.first_row)+1,double(ph.end_row_exclusive),flagged,reason); %#ok<AGROW>
                end
            end
        elseif any(stage==["pose","table","hand","rotation"])
            % Display the full capture. Long stationary paths can drift.
            E(end+1)=entryLocal(3,stage,string(m.csv),p,fs,1,double(m.quality.samples),flagged,reason); %#ok<AGROW>
        end
    end
end
end

function e=entryLocal(ds,cls,label,path,fs,first,last,flagged,reason)
e=struct('dataset',ds,'cls',string(cls),'label',string(label),'path',string(path),...
    'fs',fs,'first',first,'last',last,'flagged',logical(flagged),'reason',string(reason));
end

function p=positionLocal(X,fs,zeroEnd)
% Exact midpoint gyro rotation, expressed in the first sample's body frame.
% Quaternion convention [scalar,x,y,z]; body-to-initial rotation.
n=size(X,1);dt=1/fs;q=[1 0 0 0];world=zeros(n,3);world(1,:)=X(1,1:3);
for i=2:n
    omega=.5*(X(i,4:6)+X(i-1,4:6))*pi/180*dt;
    theta=norm(omega); dq=[cos(theta/2),.5*omega];
    if theta>1e-12,dq(2:4)=omega*(sin(theta/2)/theta);end
    a=q(2:4);b=dq(2:4);
    q=[q(1)*dq(1)-dot(a,b),q(1)*b+dq(1)*a+cross(a,b)];q=q/norm(q);
    u=q(2:4);v=X(i,1:3);uv=cross(u,v);
    world(i,:)=v+2*(q(1)*uv+cross(u,uv));
end
v=cumtrapz(world,1)*dt;
if zeroEnd,v=v-linspace(0,1,n)'*v(end,:);end
p=cumtrapz(v,1)*dt;
end

function Y=filterFIRLocal(b,X)
% Exact constant-input steady-state initialization, as in previous analysis.
zi=flipud(cumsum(flipud(b(2:end))))*X(1,:);
Y=filter(b,1,X,zi,1);
end

function Y=filterIIRLocal(sos,X)
Y=X;
for k=1:size(sos,1)
    b=sos(k,1:3);a=sos(k,4:6);
    dc=sum(b)/sum(a);
    zi=[dc-b(1);b(3)-a(3)*dc]*Y(1,:);
    Y=filter(b,a,Y,zi,1);
end
end

function c=calibrationLocal()
% Identical measured parameters to analyzeFilterSpecifications.m.
cal.accelBiasCounts=[247.739968499555 -333.978040923928 22.684732356725];
cal.accelScale=[0.996861083255453 0.994021695218374 0.997366236802380];
cal.gyroBias_dps=[0.74779467 -0.00649019 -0.21806658];
cal.window_s=0.25; cal.dwell_s=0.30;
cal.gyroRMS_dps=8; cal.accelVariation_g=0.05; cal.accelNormTolerance_g=0.04;
cal.gravityTau_s=0.20; cal.gravityMotionTau_s=0.35; cal.gyroBiasTau_s=30;
cal.biasGyroRMS_dps=0.4; cal.biasAccelVariation_g=0.008;
cal.biasAccelNormTolerance_g=0.015; cal.biasDwell_s=0.7;
cal.pilotInit_s=0.20; cal.continuousInit_s=1.0;
cal.accelGPerCount=.000122;cal.gyroDpsPerCount=.00875;
c=cal;
end

function [X,gate,startRest,n0]=compensateLocal(raw,fs,c,g0,init_s)
    % MATLAB port of the validated floating-point Python causal estimator.
    a=(raw(:,1:3)-c.accelBiasCounts).*c.accelScale*c.accelGPerCount;
    w=raw(:,4:6)*c.gyroDpsPerCount;
    n=size(a,1); n0=max(2,round(init_s*fs));
    assert(n>n0,'Insufficient samples for gravity initialization.');
    L=max(1,round(c.window_s*fs));
    am=movmean(a,[L-1 0],1);
    ar=sqrt(max(0,movmean(sum(a.^2,2),[L-1 0])-sum(am.^2,2)));
    wr=sqrt(movmean(sum((w-c.gyroBias_dps).^2,2),[L-1 0]));
    mag=abs(vecnorm(am,2,2)-1);
    gate=dwellLocal(wr<=c.gyroRMS_dps & ar<=c.accelVariation_g & mag<=c.accelNormTolerance_g,fs,c.window_s,c.dwell_s);
    strict=dwellLocal(wr<=c.biasGyroRMS_dps & ar<=c.biasAccelVariation_g & mag<=c.biasAccelNormTolerance_g,fs,c.window_s,c.biasDwell_s);
    a0=a(1:n0,:); w0=w(1:n0,:)-c.gyroBias_dps;
    g=mean(a0,1);
    startRest=sqrt(mean(sum(w0.^2,2)))<=c.gyroRMS_dps && ...
        sqrt(mean(sum((a0-g).^2,2)))<=c.accelVariation_g && abs(norm(g)-1)<=c.accelNormTolerance_g;
    g=a0(1,:);
    for i=2:n0
        omega=0.5*(w0(i,:)+w0(i-1,:))*(pi/180/fs);
        g=g-cross(omega,g)+a0(i,:);
    end
    assert(norm(g)>1e-8,'Gravity initialization indeterminate.'); g=g/norm(g);
    X=nan(n,6); bias=c.gyroBias_dps;
    gain=1-exp(-1/(fs*c.gravityTau_s)); motionGain=1-exp(-1/(fs*c.gravityMotionTau_s)); bgain=1-exp(-1/(fs*c.gyroBiasTau_s));
    for i=n0+1:n
        if strict(i), bias=bias+bgain*(w(i,:)-bias); end
        omega=(0.5*(w(i,:)+w(i-1,:))-bias)*(pi/180/fs);
        g=g-cross(omega,g); g=g/norm(g);
        an=norm(a(i,:));
        if an>1e-8 && abs(an^2-1)<.16
            target=a(i,:)/an;
            conf=max(0,1-(wr(i)/16)^2)*max(0,1-(ar(i)/.10)^2) ...
                *max(0,1-((sum(am(i,:).^2)-1)/.16)^2) ...
                *max(0,1-((an^2-1)/.16)^2)*max(0,1-(norm(target-g)/.10)^2);
            quiet=gate(i) && wr(i)<4 && ar(i)<.025 && mag(i)<.02;
            if quiet
                if i-1<round(2.5*fs), conf=1; else, conf=max(conf,.05); end
            end
            if quiet, k=gain; else, k=motionGain; end
            g=g+k*conf*(target-g); g=g/norm(g);
        end
        X(i,:)=[(a(i,:)-g)*g0,w(i,:)-bias];
    end
    gate(1:n0)=false; % initialization produces no valid compensated output
end

function gate=dwellLocal(ok,fs,window_s,dwell_s)
    gate=false(size(ok)); count=0;
    for i=1:numel(ok)
        if i-1>=floor(window_s*fs) && ok(i), count=count+1; else, count=0; end
        gate(i)=count>=round(dwell_s*fs);
    end
end

function fs=hostRateLocal(t)
    % Host USB arrivals are batched. Fit median slopes between distant batch ends.
    idx=find([diff(t)>0;true]);
    assert(numel(idx)>=8 && t(end)>t(1),'Insufficient distinct arrival times.');
    idx=idx(round(linspace(1,numel(idx),min(24,numel(idx)))));
    dt=t(idx)'-t(idx); di=idx'-idx;
    use=dt>=(t(idx(end))-t(idx(1)))/2;
    fs=median(di(use)./dt(use));
end


function [b,sos,fs]=filtersLocal()
% Preliminary floating-point designs used in the 3/8 Hz decimation tests.
fs=783.64527928;
b=[ ...
    -0.0072372878277051408 -0.0007266103702256708 -0.0007602726961605849 -0.0007947435020591179 -0.00082747054972102409 ...
    -0.000860467243535258 -0.00089133269491302935 -0.00092231288398732431 -0.00095060611800683336 -0.00097860682974219718 ...
    -0.001003944721301204 -0.0010284256320487379 -0.0010499146317591284 -0.0010703954159817198 -0.0010877105501165157 ...
    -0.0011039854322479764 -0.0011168652644036683 -0.0011284989083951225 -0.0011363952060359517 -0.001142538273948472 ...
    -0.0011444428416375707 -0.0011439701995546499 -0.001138658154840957 -0.0011303268098061725 -0.0011164318398321628 ...
    -0.0011002247247377233 -0.0010788981304905721 -0.0010565289643672331 -0.0010303334333573203 -0.0010028328895194507 ...
    -0.00096477036254031753 -0.00091130528983997543 -0.0008762235170411256 -0.00082209543771997757 -0.00076630032273673331 ...
    -0.00070542031906005388 -0.00063922333740079043 -0.00056831865848578017 -0.00049153352250609996 -0.00041024354834146595 ...
    -0.00032270106838609469 -0.0002302730547697949 -0.00013162015609746887 -2.8126575892016608e-05 8.1614052297431978e-05 ...
    0.00019606864518812261 0.00031681563314211536 0.00044212621278019222 0.00057373208900494651 0.00070989946132073536 ...
    0.0008523275086110677 0.00099948381642954811 0.0011529512009403867 0.0013112300528838213 0.0014752646083592616 ...
    0.0016431056006498536 0.0018167949082904763 0.0019934950171870943 0.0021765002631350598 0.0023639686617238729 ...
    0.0025580032857213724 0.0027530996618767185 0.0029511583680045818 0.0031580412982273121 0.0033650396299074068 ...
    0.0035766442108912662 0.0037916993982724662 0.0040093235213932536 0.004230425258339927 0.0044535121675377213 ...
    0.0046799908715423784 0.0049078397684629285 0.0051383805207966806 0.0053698612455418404 0.0056034851812678376 ...
    0.0058374696099213049 0.0060730421350906703 0.0063082755444542095 0.0065445874955524968 0.0067799947762557785 ...
    0.0070159814082284954 0.0072507320587425319 0.0074853600278628205 0.0077180484551475801 0.0079493984721609873 ...
    0.0081784377377592306 0.008405911895897851 0.0086298681879764493 0.0088529631592603481 0.0090716449014476876 ...
    0.0092873218651261316 0.0094977067164076154 0.0097065649737060351 0.0099106375843269132 0.010108805776147691 ...
    0.010303250356450942 0.010492205856140052 0.010675405487029761 0.010853593696926709 0.01102522672702492 ...
    0.011191433705610477 0.011350286658694366 0.011503361127982956 0.011648778722516217 0.011787886602548486 ...
    0.011918897687395588 0.012043104852390815 0.012158768226571725 0.012267376780128408 0.01236712533945972 ...
    0.012459653132295566 0.012543082896802978 0.012618700960455609 0.01268498247824955 0.012743070460719198 ...
    0.012792335722581922 0.012832620122103044 0.012864021093693336 0.012887419562631449 0.012899739079521725 ...
    0.01290445134826025 0.012899739079521725 0.012887419562631449 0.012864021093693336 0.012832620122103044 ...
    0.012792335722581922 0.012743070460719198 0.01268498247824955 0.012618700960455609 0.012543082896802978 ...
    0.012459653132295566 0.01236712533945972 0.012267376780128408 0.012158768226571725 0.012043104852390815 ...
    0.011918897687395588 0.011787886602548486 0.011648778722516217 0.011503361127982956 0.011350286658694366 ...
    0.011191433705610477 0.01102522672702492 0.010853593696926709 0.010675405487029761 0.010492205856140052 ...
    0.010303250356450942 0.010108805776147691 0.0099106375843269132 0.0097065649737060351 0.0094977067164076154 ...
    0.0092873218651261316 0.0090716449014476876 0.0088529631592603481 0.0086298681879764493 0.008405911895897851 ...
    0.0081784377377592306 0.0079493984721609873 0.0077180484551475801 0.0074853600278628205 0.0072507320587425319 ...
    0.0070159814082284954 0.0067799947762557785 0.0065445874955524968 0.0063082755444542095 0.0060730421350906703 ...
    0.0058374696099213049 0.0056034851812678376 0.0053698612455418404 0.0051383805207966806 0.0049078397684629285 ...
    0.0046799908715423784 0.0044535121675377213 0.004230425258339927 0.0040093235213932536 0.0037916993982724662 ...
    0.0035766442108912662 0.0033650396299074068 0.0031580412982273121 0.0029511583680045818 0.0027530996618767185 ...
    0.0025580032857213724 0.0023639686617238729 0.0021765002631350598 0.0019934950171870943 0.0018167949082904763 ...
    0.0016431056006498536 0.0014752646083592616 0.0013112300528838213 0.0011529512009403867 0.00099948381642954811 ...
    0.0008523275086110677 0.00070989946132073536 0.00057373208900494651 0.00044212621278019222 0.00031681563314211536 ...
    0.00019606864518812261 8.1614052297431978e-05 -2.8126575892016608e-05 -0.00013162015609746887 -0.0002302730547697949 ...
    -0.00032270106838609469 -0.00041024354834146595 -0.00049153352250609996 -0.00056831865848578017 -0.00063922333740079043 ...
    -0.00070542031906005388 -0.00076630032273673331 -0.00082209543771997757 -0.0008762235170411256 -0.00091130528983997543 ...
    -0.00096477036254031753 -0.0010028328895194507 -0.0010303334333573203 -0.0010565289643672331 -0.0010788981304905721 ...
    -0.0011002247247377233 -0.0011164318398321628 -0.0011303268098061725 -0.001138658154840957 -0.0011439701995546499 ...
    -0.0011444428416375707 -0.001142538273948472 -0.0011363952060359517 -0.0011284989083951225 -0.0011168652644036683 ...
    -0.0011039854322479764 -0.0010877105501165157 -0.0010703954159817198 -0.0010499146317591284 -0.0010284256320487379 ...
    -0.001003944721301204 -0.00097860682974219718 -0.00095060611800683336 -0.00092231288398732431 -0.00089133269491302935 ...
    -0.000860467243535258 -0.00082747054972102409 -0.0007947435020591179 -0.0007602726961605849 -0.0007266103702256708 ...
    -0.0072372878277051408 ...
].';
sos=[ ...
    4.7307165294994393e-10 9.4614330589988787e-10 4.7307165294994393e-10 1 -0.97283894031580798 0;
    1 2 1 1 -1.9556848354232808 0.95642635282310862;
    1 1 0 1 -1.9823775440675941 0.98312918227398038;
];
end
