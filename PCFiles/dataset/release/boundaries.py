"""Corner-aligned, class- and subtype-conditioned open-path physics generator.
All fitted distributions use original TRAIN recordings only. No test access.
"""
import os,json,csv,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy import signal
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from sklearn.cluster import KMeans
import physics as op
from physics import ROOT,OUT,SRC,CLASSES,MODES,N0,D,W,MU,K,branches,normalize_q12,round_q12,features,Compensator,C,AB,SC,GB,G,W_LSB,spectral_noise,spectrum_factor
MODELS={}
REF={}
KEDGE=8
def headings(units):
    # Central 50% of each edge avoids the rounded corner transitions.
    d=units[:,5,:]-units[:,1,:]
    return np.unwrap(np.arctan2(d[:,1],d[:,0]))
def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi
def angle_vector(h):return np.r_[np.diff(h),wrap(h[-1]-h[0])]
def rotate_edge(v,a):
    c,s=np.cos(a),np.sin(a)
    return v@np.array([[c,s,0],[-s,c,0],[0,0,1]])
def fit_record(item):
    r=op.fit_one(item)
    if r is None:return None
    y,q,rate,_=item
    p,_=op.reconstruct(q,rate)
    a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    a/=a[-1]
    # Enforce no artificial closure. Circle uses four arc sectors, not polygon corners.
    knots=np.r_[0.,r['knots'],1.] if y!=3 else np.linspace(0,1,5)
    if np.min(np.diff(knots))<.035:return None
    n=len(knots)-1
    grid=np.concatenate([np.linspace(l,h,KEDGE+1)[:-1] for l,h in zip(knots[:-1],knots[1:])]+[np.array([1.])])
    path=np.column_stack([np.interp(grid,op.OPEN_U,v) for v in r['path'].T])
    # Explicit independently varying first, interior, and last segment lengths.
    edges=np.stack([path[i*KEDGE:(i+1)*KEDGE+1]-path[i*KEDGE] for i in range(n)])
    lens=np.linalg.norm(np.diff(edges,axis=1),axis=2).sum(1)
    if np.min(lens)<.025:return None
    units=edges[:,1:]/lens[:,None,None]
    # Temporal knots at the same arc locations. Long dwell/slow corner passage stays in the model.
    times=np.interp(grid,a,np.linspace(0,1,len(p)))
    dt=np.diff(times).clip(.002)
    dt/=dt.sum()
    omega=np.column_stack([np.interp(times,op.T,v) for v in r['w'].T])
    # Explicit terminal segment, including an extra turn if detected. Track final 10% of time.
    r['gyro_rms']=float(np.sqrt(np.mean(np.sum((q[:,3:].astype(float)/64)**2,axis=1))))
    h=headings(units)
    # First direction is a nuisance pose variable; signed turns capture polygon identity.
    r.update(heading=h,turn=np.diff(h),end_alignment=wrap(h[-1]-h[0]))
    r.update(n=n,units=units,lens=lens,dt=dt,omega=omega,terminal=float(1-np.interp(.9,np.linspace(0,1,len(p)),a)))
    return r
def fit_group(rows,y,n):
    x=np.stack([np.r_[r['units'].ravel(),np.log(r['lens']),np.log(r['dt']),r['w'].ravel()/50,np.log(r['length']),r['g'],r['bias']/20,r['heading'][0],r['turn'],np.log(r['gyro_rms'])] for r in rows])
    mu=x.mean(0);sd=x.std(0).clip(.02)
    a=n*KEDGE*3;b=n;c=n*KEDGE;d=37*3
    weights=np.r_[np.full(a,1/np.sqrt(a)),np.full(b,.7/np.sqrt(b)),np.full(c,1/np.sqrt(c)),np.full(d,1/np.sqrt(d)),.4,np.full(3,.25),np.full(3,.15),.25,np.full(n-1,.8/np.sqrt(n-1)),.5]
    z=(x-mu)/sd*weights
    _,s,vt=np.linalg.svd(z,full_matrices=False)
    rank=min(26,len(rows)-2,max(6,int(np.searchsorted(np.cumsum(s*s)/max(np.sum(s*s),1e-10),.94)+1)))
    basis=vt[:rank];latent=z@basis.T;scale=latent.std(0).clip(.01);latent/=scale
    # Retain distinct drawing styles within each segment-count subtype.
    nc=min(4,max(1,len(rows)//12))
    cl=KMeans(n_clusters=nc,n_init=10,random_state=20261209).fit_predict(latent[:,:min(8,rank)]) if nc>1 else np.zeros(len(rows),int)
    gc=np.atleast_2d(np.cov(latent,rowvar=False));groups=[]
    for j in range(nc):
        v=latent[cl==j]
        if len(v)<3:continue
        cv=.72*np.atleast_2d(np.cov(v,rowvar=False))+.23*gc+.05*np.diag(np.diag(gc))
        rr=[r for r,k in zip(rows,cl) if k==j]
        groups.append(dict(n=len(v),mean=v.mean(0),chol=np.linalg.cholesky(cv+np.eye(rank)*1e-7),gap=np.array([r['gap'] for r in rr])))
    ang=np.stack([angle_vector(r['heading']) for r in rows])
    center=np.median(ang,axis=0);spread=np.maximum((np.quantile(ang,.9,axis=0)-np.quantile(ang,.1,axis=0))/2.56,np.deg2rad(4))
    az=(ang-center)/spread
    cov=np.atleast_2d(np.cov(az,rowvar=False))*.8+np.eye(n)*.2
    ai=np.linalg.inv(cov)
    ad=np.sqrt(np.einsum('ni,ij,nj->n',az,ai,az))
    return dict(gyro_bounds=np.quantile([r['gyro_rms'] for r in rows],[.025,.975]),angle_center=center,angle_spread=spread,angle_inv=ai,angle_cap=max(2.5,float(np.quantile(ad,.95))*1.12),angle_bounds=np.quantile(ang,[.01,.99],axis=0),mu=mu,sd=sd,weights=weights,basis=basis,scale=scale,groups=groups,n=n,counts=len(rows),bounds=np.quantile([r['lens'] for r in rows],[.01,.99],axis=0),gap=np.array([r['gap'] for r in rows]),len_q=np.quantile([r['length'] for r in rows],[.01,.99]))
def fit_class(rows,y):
    groups={n:fit_group([r for r in rows if r['n']==n],y,n) for n in sorted(set(r['n'] for r in rows)) if sum(r['n']==n for r in rows)>=5}
    amp=np.stack([r['amp'] for r in rows]);med=np.median(amp,axis=0);iq=np.maximum((np.quantile(amp,.9,axis=0)-np.quantile(amp,.1,axis=0))/2.56,.04)
    spec=[(y,r['active'],r['context']) for r in rows]
    return dict(groups=groups,amp_med=med,amp_scale=iq,rates=np.quantile([r['fs'] for r in rows],[.05,.5,.95]),gap_q=np.quantile([r['gap'] for r in rows],[.1,.5,.9,.99]),ref=np.stack([r['path'] for r in rows]),active_spectral=spectrum_factor(spec,1),context_spectral=spectrum_factor(spec,2))
def sample(task):
    y,seed,n,tail=task;m=MODELS[y];rng=np.random.default_rng(seed);gmod=m['groups'][n]
    gps=gmod['groups']
    weights=np.array([v['n']*(.15+np.mean(v['gap']>.10)) if tail else v['n'] for v in gps],float);weights/=weights.sum()
    for attempt in range(1,181):
        k=rng.choice(len(gps),p=weights);gp=gps[k]
        z=gp['mean']+gp['chol']@rng.normal(size=len(gp['mean']))*rng.uniform(.65,1.10)
        x=gmod['mu']+((z*gmod['scale'])@gmod['basis'])/gmod['weights']*gmod['sd']
        j=n*KEDGE*3;units=x[:j].reshape(n,KEDGE,3);lens=np.exp(np.clip(x[j:j+n],-6,1));j+=n
        # Separate endpoint-length coordinates; small conditional residual variation
        # learned from the observed segment-length spread, not forced equal.
        bounds=gmod['bounds'];lens=np.clip(lens,bounds[0]*.85,bounds[1]*1.15)
        if tail:
            # Allow the start/end to move separately within measured length support.
            for e in [0,n-1]:
                lens[e]=np.clip(lens[e]+rng.normal(0,(bounds[1,e]-bounds[0,e])*.12),bounds[0,e]*.75,bounds[1,e]*1.20)
        dt=np.exp(np.clip(x[j:j+n*KEDGE],-8,0));j+=n*KEDGE;dt/=dt.sum()
        omega=x[j:j+111].reshape(37,3)*50;j+=111
        length=float(np.clip(np.exp(x[j]),*gmod['len_q']));g=x[j+1:j+4];bias=np.clip(x[j+4:j+7]*20,-30,30)
        h=np.r_[x[j+7],x[j+7]+np.cumsum(x[j+8:j+7+n])]
        av=angle_vector(h)
        lim=gmod['angle_bounds'];slack=np.deg2rad(5)
        if np.any(av<lim[0]-slack) or np.any(av>lim[1]+slack):continue
        az=(av-gmod['angle_center'])/gmod['angle_spread']
        if np.sqrt(az@gmod['angle_inv']@az)>gmod['angle_cap']:continue
        # Rotate each segment to the jointly sampled heading; preserve its measured
        # local deformation, rather than snapping it onto a straight line.
        old=headings(units)
        units=np.stack([rotate_edge(v,d) for v,d in zip(units,h-old)])
        if np.linalg.norm(g)<.3:continue
        g=g/np.linalg.norm(g)*G
        path=[np.zeros(3)]
        for unit,l in zip(units,lens):
            edge=np.r_[np.zeros((1,3)),unit]
            edge/=max(np.linalg.norm(np.diff(edge,axis=0),axis=1).sum(),1e-8)
            path.extend(path[-1]+edge[1:]*l)
        path=np.array(path);path=gaussian_filter1d(path,.45,axis=0,mode='nearest');path-=path[0]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        if arc[-1]<.5 or arc[-1]>1.6 or np.min(np.diff(arc))<.001:continue
        path/=arc[-1];arc/=arc[-1];gap=float(np.linalg.norm(path[-1]))
        if gap>max(.13,m['gap_q'][-1]*1.15):continue

        path41=np.column_stack([np.interp(op.OPEN_U,arc,v) for v in path.T])
        dist=np.sqrt(np.mean((m['ref']-path41)**2,axis=(1,2))).min()
        if not .004<dist<.16:continue
        fs=float(rng.triangular(*m['rates']));lo=round(4*fs);hi=round(7*fs)
        t=np.arange(round(8.25*fs))/fs;u=np.clip((t-lo/fs)/3,0,1);active=(t>=lo/fs)&(t<=hi/fs)
        tk=np.r_[0,np.cumsum(dt)];tk[-1]=1.
        # Fit actual corner-specific velocity through corresponding time/arc knots.
        # Smooth speed to avoid acceleration jumps from piecewise cubic timing.
        ph=PchipInterpolator(tk,arc)(u)
        speed=gaussian_filter1d(np.gradient(ph,t),max(1,.018*fs),mode='nearest').clip(0)
        ramp=np.minimum(np.minimum(u/.025,(1-u)/.025),1).clip(0,1);taper=np.sin(.5*np.pi*ramp)**2
        speed*=taper*active
        phase=cumulative_trapezoid(speed,t,initial=0)
        if phase[-1]<.5:continue
        speed/=phase[-1];phase/=phase[-1]
        spline=CubicSpline(arc,path,bc_type='natural')
        aw=length*(spline(phase.clip(0,1),2)*speed[:,None]**2+spline(phase.clip(0,1),1)*np.gradient(speed,t)[:,None])
        ww=PchipInterpolator(op.T,omega)(u)*taper[:,None]*active[:,None]
        # Jointly sampled measured gyro magnitude; restrict to the measured subtype
        # support. This prevents sparse temporal knots from inflating angular energy.
        target=float(np.clip(np.exp(x[-1]),*gmod['gyro_bounds']))
        actual_rms=np.sqrt(np.mean(np.sum(ww[active]**2,axis=1)))
        ww*=np.clip(target/max(actual_rms,1e-8),.4,2.0)
        # Joint sample contains the terminal angular motion too, not a copied waveform.
        dr=Rotation.from_rotvec(np.deg2rad((ww[:-1]+ww[1:])*.5/fs)).as_matrix()
        r=np.empty((len(t),3,3));r[0]=Rotation.random(random_state=rng).as_matrix()
        for i in range(len(dr)):r[i+1]=dr[i]@r[i]
        bodyw=np.einsum('tji,tj->ti',r,ww)
        raw=np.rint(np.c_[np.einsum('tji,tj->ti',r,aw+g)/SC+AB,bodyw/W_LSB+GB+bias]+spectral_noise(rng,len(t),lo,hi,m)*rng.uniform(.75,1.15))
        if np.any(np.abs(raw)>=32700):continue
        # Cheap ideal-domain plausibility check before exact integer replay.
        ideal=np.rint(np.c_[np.einsum('tji,tj->ti',r,aw),bodyw]*64)
        if np.max(np.abs(ideal))>32767:continue
        pp=branches(ideal[N0:],lo,fs)
        if pp is None:continue
        if np.sqrt(np.mean(((features(pp[0][1])-m['amp_med'])/m['amp_scale'])**2))>2.8:continue
        comp=Compensator(C)
        try:actual=np.array([v[0] for row in raw.astype(int) if (v:=comp.sample(tuple(row.tolist()))) is not None],dtype=np.int16)
        except OverflowError:continue
        rp=branches(actual,lo,fs)
        if rp is None:continue
        q,starts=rp
        norm=round_q12(q,MU,K)
        if np.any((norm<-32768)|(norm>32767)):continue
        gyro_rms=float(np.sqrt(np.mean(np.sum((q[1,:,3:].astype(float)/64)**2,axis=1))))
        if not gmod['gyro_bounds'][0]*.85<=gyro_rms<=gmod['gyro_bounds'][1]*1.12:continue
        score=float(np.sqrt(np.mean(((features(q[1])-m['amp_med'])/m['amp_scale'])**2)))
        if score>2.8:continue
        bends,angles=op.bends(path41)
        # Compare actual rendered trajectory headings, not only latent coordinates.
        actualh=np.unwrap(np.arctan2((path[np.arange(n)*KEDGE+6]-path[np.arange(n)*KEDGE+2])[:,1],(path[np.arange(n)*KEDGE+6]-path[np.arange(n)*KEDGE+2])[:,0]))
        av=angle_vector(actualh);az=(av-gmod['angle_center'])/gmod['angle_spread']
        if np.sqrt(az@gmod['angle_inv']@az)>gmod['angle_cap']*1.12:continue
        if n==4 and y==2 and abs(av[-1])>max(abs(lim[:, -1]))+slack:continue
        # Difficulty is defined only using real training neighbourhoods in temporal
        # descriptor space, not test predictions or a teacher network.
        ds=op.descriptor(q[1]);same=np.sort(np.linalg.norm(REF[y]-ds,axis=1))[:3].mean()
        other=np.sort(np.linalg.norm(REF[3-y]-ds,axis=1))[:3].mean()
        difficulty=float(same/max(other,1e-8))
        finish='same_edge' if y==2 and n==4 else 'separate_edge'

        if y!=3 and abs(len(bends)-(n-1))>1:continue
        return dict(y=y,seed=seed,fs=fs,q=q,q12=normalize_q12(q,MU,K),starts=starts,path=path41*length,gap=gap,subtype=n,component=int(k),tail=tail,attempt=attempt,segments=(lens/lens.sum()).tolist(),corner_times=tk[KEDGE::KEDGE].tolist(),terminal=float(1-np.interp(.9,u,phase)),angles=angles,detected_bends=len(bends),amp_distance=score,turns_deg=np.rad2deg(av[:-1]).tolist(),end_alignment_deg=float(np.rad2deg(av[-1])),difficulty=difficulty,finish=finish,gyro_rms=gyro_rms)
    return None
def main():
    global MODELS,REF
    t=time.monotonic();f=np.load(SRC/'dataset.npz');mask=(f['splits']=='train')&~f['training_only']&np.isin(f['labels'],[1,2,3])
    tasks=list(zip(f['labels'][mask],f['FIR_q6'][mask],f['nn_rate_hz'][mask],f['recording_ids'][mask]))
    with ProcessPoolExecutor(max_workers=int(os.environ.get("GESTURE_GENERATOR_JOBS","4")),mp_context=get_context("fork")) as ex:rows=[r for r in ex.map(fit_record,tasks,chunksize=4) if r is not None]
    for y in (1,2):
        rr=[r for r in rows if r['y']==y];MODELS[y]=fit_class(rr,y);REF[y]=np.stack([r['desc'] for r in rr])
        print('fit',CLASSES[y],len(rr),'subtypes',{k:v['counts'] for k,v in MODELS[y]['groups'].items()},'gap',MODELS[y]['gap_q'],flush=True)
    seed=202612150000;allout=[];rng=np.random.default_rng(20261209)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("GESTURE_GENERATOR_JOBS","4")),mp_context=get_context("fork")) as ex:
        for y,tag in [(1,'candidate'),(2,'candidate')]:
            m=MODELS[y];ns=list(m['groups']);prob=np.array([m['groups'][n]['counts'] for n in ns],float);prob/=prob.sum()
            plan=[]
            for i in range(600):
                # 300 triangle-tail samples: half moderate gaps and half upper-tail.
                tail=int(i>=300)
                n=int(rng.choice(ns,p=prob))
                plan.append((y,seed,n,tail));seed+=1
            out=[]
            for tries in range(4):
                if not plan:break
                nextplan=[]
                for task,r in zip(plan,ex.map(sample,plan,chunksize=2)):
                    if r is None:nextplan.append((task[0],seed,task[2],task[3]));seed+=1
                    else:
                        r['pool']=tag;out.append(r)
                        if len(out)%100==0:print('draw',tag,CLASSES[y],len(out),flush=True)
                plan=nextplan
            print('accepted',tag,CLASSES[y],len(out),flush=True)
            assert len(out)==600,(tag,y,len(out))
            # Select 300 representative and 300 harder examples independently for
            # each class. The upper half is a deliberate challenge pool, not
            # a claim of mislabeled samples or true classifier margins.
            # Split within gyro-strength quintiles. Both pools then have matched
            # marginal gyro distributions rather than selecting high-gyro cases.
            out.sort(key=lambda r:r['gyro_rms'])
            for block in np.array_split(np.arange(len(out)),5):
                order=sorted(block,key=lambda i:out[i]['difficulty'])
                for j,i in enumerate(order):out[i]['pool']='regular' if j<len(order)//2 else 'boundary'
            allout.extend(out)
    syn=OUT/'synthetic_boundary_physics_v2';syn.mkdir(exist_ok=True)
    static={k:f[k] for k in ('classes','channels','modes','decimation','window_samples')}
    for tag in ['regular','boundary']:
        result=[r for r in allout if r['pool']==tag]
        vals={'labels':[r['y'] for r in result],'recording_ids':[f"{CLASSES[r['y']]}/boundary_v2_{r['seed']}" for r in result],'sessions':['boundary_physics_v2']*len(result),'splits':['train']*len(result),'training_only':[True]*len(result),'sample_rate_hz':[r['fs'] for r in result],'nn_rate_hz':[r['fs']/D for r in result],'raw_start_indices':[r['starts'] for r in result],'mixed_q12':[r['q12'] for r in result]}
        for j,m in enumerate(MODES):vals[m+'_q6']=[r['q'][j] for r in result];vals[m+'_q12']=[r['q12'][j] for r in result]
        np.savez_compressed(syn/f'{tag}.npz',**static,**{k:np.asarray(v) for k,v in vals.items()})
    lineage=[{k:v for k,v in r.items() if k not in ('q','q12','starts','path')} for r in allout]
    with (syn/'lineage.csv').open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(lineage[0]));wr.writeheader();wr.writerows(lineage)
    np.savez_compressed(syn/'paths.npz',paths=np.stack([r['path'] for r in allout]),labels=[r['y'] for r in allout],seeds=[r['seed'] for r in allout])
    report={}
    for tag,y in [('regular',1),('regular',2),('boundary',1),('boundary',2)]:
        rr=[r for r in allout if r['pool']==tag and r['y']==y];fr=[r for r in rows if r['y']==y]
        report[tag+'_'+CLASSES[y]]=dict(n=len(rr),fit_n=len(fr),train_gap=np.quantile([r['gap'] for r in fr],[.1,.5,.9]).tolist(),synthetic_gap=np.quantile([r['gap'] for r in rr],[.1,.5,.9]).tolist(),gap_over_10pct=float(np.mean([r['gap']>.1 for r in rr])),subtypes=np.bincount([r['subtype'] for r in rr]).tolist(),bends=np.bincount([r['detected_bends'] for r in rr]).tolist(),terminal=np.quantile([r['terminal'] for r in rr],[.1,.5,.9]).tolist(),train_terminal=np.quantile([r['terminal'] for r in fr],[.1,.5,.9]).tolist(),mean_attempts=float(np.mean([r['attempt'] for r in rr])),gyro_rms=np.quantile([r['gyro_rms'] for r in rr],[.1,.5,.9]).tolist(),difficulty=np.quantile([r['difficulty'] for r in rr],[.1,.5,.9]).tolist(),end_alignment_4=np.quantile([r['end_alignment_deg'] for r in rr if r['subtype']==4],[.1,.5,.9]).tolist())
    (syn/'quality_report.json').write_text(json.dumps(report,indent=2));print('COMPLETE',report,'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
