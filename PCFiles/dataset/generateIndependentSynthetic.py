#!/usr/bin/env python3
"""Independent class-conditional IMU synthesis (not recording augmentation).

Fit a mixture of probabilistic low-rank motion models to clean training data.
Every output draws fresh latent coefficients from a population distribution;
no individual gesture waveform or source ID is used at generation time.
Gyroscope defines attitude propagation and gravity is restored consistently.
Sensor-domain calibration, measured noise, integer counts and preprocessing
are shared with the augmentation pipeline. This is a statistical motion
simulator, not externally verified geometric ground truth.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans
from scipy.spatial.transform import Rotation
import generateSensorDataset as g

ROOT=g.ROOT
BASE=ROOT/'trainingData_mixed'
GRID=np.linspace(0,6,301)
MODELS={}
FEATURE_SCALE=np.array([.1]*3+[10.]*3)
OUT=None
LOCAL=False
WORLD=False
MODEL_NAME="class_phase_motion_v4"
FFT_N=256

# Population phase model and rotation-invariant novelty metric.
PHASE_Q=np.array([.05,.25,.5,.75,.95])
BOUNDARY=np.array([0.,1.5,5.6,6.])
EPS=1e-8

def phases(series,label):
    if label=='idle':
        return np.array([0.,6.])
    # Compute motion energy relative to class-independent physical units.
    a=series[:,:3]*9.80665
    w=series[:,3:]
    e=np.sum((a/2.)**2,axis=1)+np.sum((w/30.)**2,axis=1)
    e=gaussian_filter1d(e,2)
    mask=(GRID>=1.5)&(GRID<=5.6)
    t=GRID[mask];v=e[mask]
    v=np.maximum(v-np.quantile(e[GRID<1.4],.5),0)+1e-6
    cs=np.cumsum(v);cs/=cs[-1]
    knots=np.interp(PHASE_Q,cs,t)
    # Strictly monotone; avoid timing singularities on very short impulses.
    knots=np.maximum.accumulate(knots-np.arange(5)*.045)+np.arange(5)*.045
    if knots[-1]>5.53:knots-=knots[-1]-5.53
    if knots[0]<1.57:knots+=1.57-knots[0]
    return np.r_[BOUNDARY[:2],knots,BOUNDARY[2:]]

def warp(series,source,dest):
    t=PchipInterpolator(dest,source)(GRID)
    return np.column_stack([np.interp(t,GRID,v) for v in series.T])

def spectrum_factor(rows,index):
    # Normalize each recording's cross-spectrum to robust per-axis median
    # first, preventing high-energy outliers from dominating all draws.
    all_psd=np.stack([r[index] for r in rows])
    power=np.real(np.diagonal(all_psd,axis1=-2,axis2=-1)).sum(axis=1)
    med=np.median(power,axis=0)
    ratio=np.sqrt(np.minimum(1,med*3/np.maximum(power,EPS)))
    psd=np.mean(all_psd*ratio[:,None,:,None]*ratio[:,None,None,:],axis=0)
    actual=np.real(np.diagonal(psd,axis1=-2,axis2=-1)).sum(axis=0)
    scale=np.sqrt(med/np.maximum(actual,EPS))
    psd=psd*scale[None,:,None]*scale[None,None,:]
    eig,vec=np.linalg.eigh(psd)
    return vec*np.sqrt(np.maximum(eig,0))[:,None,:]

def fit_phase(rows,seed,local=False):
    label=rows[0][0]
    x=np.stack([r[1] for r in rows])
    f=np.stack([r[2] for r in rows])
    seq=x[:,3:].reshape(-1,len(GRID),6)*FEATURE_SCALE
    knots=np.stack([phases(v,label) for v in seq])
    ref=np.median(knots,axis=0)
    aligned=np.stack([warp(v,k,ref) for v,k in zip(seq,knots)])
    mat=np.c_[x[:,:3],(aligned/FEATURE_SCALE).reshape(len(x),-1)]
    mu=mat.mean(0)
    _,s,vt=np.linalg.svd(mat-mu,full_matrices=False)
    energy=np.cumsum(s*s)/np.sum(s*s)
    rank=min(48,len(x)-3,max(18,int(np.searchsorted(energy,.975)+1)))
    basis=vt[:rank];z=(mat-mu)@basis.T
    sigma=np.maximum(z.std(0,ddof=1),EPS)
    # Joint motion, duration and signal strength. Timing variables are log
    # gaps, so a fresh Gaussian draw cannot reverse event order.
    if label=='idle':
        timing=np.empty((len(x),0))
    else:
        timing=np.log(np.diff(knots[:,1:-1],axis=1))
    # Targets include FIR energy and raw first-difference energy, all fitted
    # on clean originals only.
    strength=np.log(np.maximum(f[:,[3,4,5,6,7,8]],EPS))
    extra=np.c_[timing,strength]
    em=extra.mean(0);es=np.maximum(extra.std(0,ddof=1),EPS)
    joint=np.c_[z/sigma,(extra-em)/es]
    # Give timing/strength as well as dominant motion modes influence over
    # clustering, then draw full joint coefficients from shrunk covariance.
    nc=(8 if label!='idle' else 5) if local else (5 if label!='idle' else 4)
    if local:
        # Weight dominant temporal modes by actual variance rather than
        # giving noise directions the same weight. Merge small clusters so
        # every component represents at least six genuine captures.
        scale=np.sqrt(sigma[:min(14,rank)]/max(sigma[0],EPS))
        key=np.c_[joint[:,:len(scale)]*scale,joint[:,rank:]*.35]
    else:
        key=np.c_[joint[:,:min(8,rank)],joint[:,rank:]*.75]
    km=KMeans(n_clusters=nc,n_init=20,random_state=seed).fit(key)
    assignments=km.labels_.copy()
    if local:
        for k in range(nc):
            members=np.flatnonzero(assignments==k)
            if 0<len(members)<6:
                others=[j for j in range(nc) if j!=k and np.count_nonzero(assignments==j)>=6]
                if not others:continue
                best=min(others,key=lambda j:np.linalg.norm(key[members].mean(0)-key[assignments==j].mean(0)))
                assignments[members]=best
    global_cov=np.cov(joint,rowvar=False)
    groups=[]
    for k in range(nc):
        v=joint[assignments==k]
        if len(v)<(6 if local else 4):continue
        cov=(.90*np.cov(v,rowvar=False)+.08*global_cov+.02*np.diag(np.diag(global_cov))
             if local else .82*np.cov(v,rowvar=False)+.13*global_cov+.05*np.diag(np.diag(global_cov)))
        groups.append((len(v),v.mean(0),np.linalg.cholesky(cov+np.eye(len(cov))*1e-8)))
    distance=cdist(x,x)/np.sqrt(x.shape[1]);np.fill_diagonal(distance,np.inf)
    nearest=distance.min(1)
    low,high=np.quantile(f,[.005,.995],axis=0);pad=.15*(high-low)
    return dict(mean=mu,basis=basis,groups=groups,rank=rank,sigma=sigma,local=local,
                extra_mean=em,extra_scale=es,reference_knots=ref,
                timing_min=np.min(knots,axis=0),timing_max=np.max(knots,axis=0),
                target_low=np.quantile(f[:,[3,4,5,6,7,8]],.01,axis=0),
                target_high=np.quantile(f[:,[3,4,5,6,7,8]],.99,axis=0),
                train=x,explained=float(energy[rank-1]),
                bounds=(np.maximum(0,low-pad),high+pad),
                reference_nearest=np.quantile(nearest,[.1,.5,.9]),
                min_novelty=float(np.quantile(nearest,.05)*.5),
                active_spectral=spectrum_factor(rows,4),context_spectral=spectrum_factor(rows,5),
                fs=np.quantile([r[3] for r in rows],[.01,.5,.99]),
                features=np.quantile(f,[.1,.5,.9],axis=0))

def sample_phase(m,label,rng):
    weights=np.array([r[0] for r in m['groups']],float)
    k=rng.choice(len(weights),p=weights/weights.sum())
    _,center,chol=m['groups'][k]
    z=center+chol@rng.normal(size=len(center))*(.8 if label=='idle' else .92)
    rank=m['rank']
    vec=m['mean']+(z[:rank]*m['sigma'])@m['basis']
    extra=m['extra_mean']+m['extra_scale']*z[rank:]
    series=vec[3:].reshape(-1,6)*FEATURE_SCALE
    if label!='idle':
        gaps=np.exp(np.clip(extra[:-6],-5,2))
        gaps*=4.1/gaps.sum()
        knots=np.r_[0.,1.5,1.5+np.cumsum(gaps),6.]
        # Only accept timings within the training population's support.
        if np.any(knots[2:-2]<m['timing_min'][2:-2]-.1) or np.any(knots[2:-2]>m['timing_max'][2:-2]+.1):return None
        series=warp(series,m['reference_knots'],knots)
    target=np.clip(np.exp(extra[-6:]),m['target_low'],m['target_high'])
    # Adjust the two coherent physical vector channels, not six unrelated
    # axes. Filtered RMS target accounts for low-frequency sensor dynamics.
    # This is a new latent signal, not a rescaled recording.
    mask=(GRID>=2)&(GRID<5)
    sos=signal.butter(4,3,fs=50,btype='lowpass',output='sos')
    filt=signal.sosfiltfilt(sos,series,axis=0)[mask]
    rms=lambda v:np.sqrt(np.mean(np.sum(v*v,axis=1)))
    current=np.array([rms(filt[:,:3])*9.80665,rms(filt[:,3:])])
    gain=np.clip(target[2:4]/np.maximum(current,EPS),.35,2.5)
    if m.get('local') and label=='idle':
        gain*=np.array([1.45,.85])
    series*=np.repeat(gain,3)[None,:]
    vec=np.r_[vec[:3],(series/FEATURE_SCALE).ravel()]
    novelty=float(np.min(np.linalg.norm(m['train']-vec,axis=1))/np.sqrt(len(vec)))
    if novelty<m['min_novelty']:return None
    return vec,series,target,k,novelty

def descriptor(q6):
    x=np.asarray(q6,dtype=float)/64.
    a=x[:,:3];w=x[:,3:]
    e=np.sum((a/2.)**2,axis=1)+np.sum((w/30.)**2,axis=1)
    e=gaussian_filter1d(e,1.5)
    e=np.maximum(e-np.quantile(e,.1),0)+max(e.mean()*.02,1e-10)
    p=np.cumsum(e);p=(p-p[0])/max(p[-1]-p[0],1e-10)
    u=np.linspace(0,1,64)
    x=np.column_stack([np.interp(u,p,v) for v in x.T])
    a=x[:,:3];w=x[:,3:]
    a/=max(np.sqrt(np.mean(np.sum(a*a,axis=1))),1e-8)
    w/=max(np.sqrt(np.mean(np.sum(w*w,axis=1))),1e-8)
    # Pairwise inner products capture signal shape independent of a common
    # rigid 3D rotation and global vector gain. Time alignment is by energy.
    f=[np.sum(a*a,axis=1),np.sum(w*w,axis=1),np.sum(a*w,axis=1)]
    for lag in (1,4,8,16):
        for v1,v2 in ((a,a),(w,w),(a,w),(w,a)):
            f.append(np.sum(v1[:-lag]*v2[lag:],axis=1))
    return np.concatenate(f)

def fit_reference(q6):
    desc=np.stack([descriptor(v) for v in q6])
    dd=cdist(desc,desc)/np.sqrt(desc.shape[1])
    np.fill_diagonal(dd,np.inf)
    near=dd.min(1)
    return desc,float(np.quantile(near,.05)),np.quantile(near,[.05,.1,.5,.9])

def nearest(q6,ref):
    v=descriptor(q6)
    return float(np.linalg.norm(ref-v,axis=1).min()/np.sqrt(len(v)))


def initial_attitude(gravity):
    # Map the initial measured gravity direction to world +Z. This fixes
    # roll/pitch; yaw remains unobservable and uses the arbitrary SVD
    # alignment chosen by SciPy for one direction (v7 convention).
    return Rotation.align_vectors(np.array([[0.,0.,1.]]),gravity[None,:])[0].as_matrix()

def attitude_path(w,dt,gravity,world_rate=False):
    dr=Rotation.from_rotvec(np.deg2rad((w[:-1]+w[1:])*.5*dt)).as_matrix()
    r=np.empty((len(w),3,3));r[0]=initial_attitude(gravity)
    for i in range(len(dr)):
        r[i+1]=dr[i]@r[i] if world_rate else r[i]@dr[i]
    return r

def fit_record(item):
    rid,label,fir=item
    raw,fs,lo,hi,_=g.read_raw(rid)
    a,w=g.physics(raw)
    # Estimate the observable initial gravity direction. Absolute heading
    # and position are not measured by this six-axis sensor.
    sos=signal.butter(4,12,fs=fs,btype='lowpass',output='sos')
    a=signal.sosfiltfilt(sos,a,axis=0)
    w=signal.sosfiltfilt(sos,w,axis=0)
    tt=np.arange(len(a))/fs
    t=np.interp(GRID,[0,2,5,6],[0,lo/fs,hi/fs,tt[-1]])
    aa=np.column_stack([np.interp(t,tt,v) for v in a.T])
    ww=np.column_stack([np.interp(t,tt,v) for v in w.T])
    # Compute gravity using the angular velocity at the physical sample rate.
    # The source fit uses the same gravity estimator as augmentation.
    gg=g.gravity_track(a,w,fs)
    gravity=np.column_stack([np.interp(t,tt,v) for v in gg.T])
    gravity/=np.linalg.norm(gravity,axis=1)[:,None]
    lin=aa-gravity
    if WORLD:
        r=attitude_path(ww,GRID[1]-GRID[0],gravity[0])
        lin=np.einsum('tij,tj->ti',r,lin)
        ww=np.einsum('tij,tj->ti',r,ww)
    # Preserve physical units and the cross-channel/temporal relationships.
    vector=np.r_[gravity[0]*2,(np.c_[lin,ww]/FEATURE_SCALE).ravel()]
    residual=raw.astype(float)-signal.sosfiltfilt(sos,raw.astype(float),axis=0)
    # Estimate population cross-spectral matrices, separately for active
    # gesture and surrounding context. No residual waveform is retained.
    def spectral(parts):
        window=np.hanning(FFT_N)
        chunks=[v[i:i+FFT_N] for v in parts for i in range(0,len(v)-FFT_N+1,FFT_N//2)]
        if not chunks: raise ValueError('Insufficient signal for spectral fit')
        fft=np.fft.rfft(np.stack(chunks)*window[None,:,None],axis=1)/np.sqrt(np.sum(window**2))
        return np.einsum('nfi,nfj->fij',fft,fft.conj())/len(fft)
    return label,vector,g.features(raw,lo,hi,fir),fs,spectral([residual[lo:hi]]),spectral([residual[:lo],residual[hi:]])


def spectral_noise(rng,n,lo,hi,m):
    hop=FFT_N//2
    taper=np.sin(np.pi*(np.arange(FFT_N)+.5)/FFT_N)
    z=np.zeros((n+FFT_N,6))
    weight=np.zeros((len(z),1))
    # Generate independent complex Gaussian spectral coefficients, not
    # blocks selected from any particular source recording.
    for i in range(0,n,hop):
        frac=np.clip((min(i+FFT_N,hi)-max(i,lo))/FFT_N,0,1)
        a=m['active_spectral'];b=m['context_spectral']
        white=lambda:(rng.normal(size=(FFT_N//2+1,6))+1j*rng.normal(size=(FFT_N//2+1,6)))/np.sqrt(2)
        fa=np.einsum('fij,fj->fi',a,white())
        fb=np.einsum('fij,fj->fi',b,white())
        f=np.sqrt(frac)*fa+np.sqrt(1-frac)*fb
        f[0]=0
        f[-1]=f[-1].real*np.sqrt(2)
        v=np.fft.irfft(f,n=FFT_N,axis=0)*np.sqrt(FFT_N)
        z[i:i+FFT_N]+=v*taper[:,None]
        weight[i:i+FFT_N]+=taper[:,None]**2
    return (z/np.sqrt(np.maximum(weight,1e-12)))[:n]

def sample(label,rng):
    m=MODELS[label]
    drawn=sample_phase(m,label,rng)
    if drawn is None:return None
    vec,series,target,k,novelty=drawn
    return render_sample(label,rng,m,vec,series,novelty,k,target)

def render_sample(label,rng,m,vec,series,novelty,k,target):
    gravity0=g.unit(vec[:3])
    fs=float(rng.triangular(*m['fs']))
    n=round(6*fs)
    lo=round(2*fs);hi=round(5*fs)
    t=np.arange(n)/fs
    interp=CubicSpline(GRID,series,axis=0)(t)
    lin=interp[:,:3]
    w=interp[:,3:]
    # Attitude propagation in the initial sensor frame. The simulated
    # accelerometer reads body-frame linear acceleration plus gravity.
    if WORLD:
        r=attitude_path(w,1/fs,gravity0,world_rate=True)
        lin=np.einsum('tji,tj->ti',r,lin)
        w=np.einsum('tji,tj->ti',r,w)
        gravity=r[:,2,:]
    else:
        dr=Rotation.from_rotvec(np.deg2rad((w[:-1]+w[1:])*.5/fs)).as_matrix()
        gravity=np.empty((n,3));gravity[0]=gravity0
        for i in range(len(dr)): gravity[i+1]=dr[i].T@gravity[i]
    counts=np.c_[(lin+gravity)/g.SC+g.AB,(w+g.GB)/.00875]
    # The new latent waveform has no original noise floor. Use full measured
    # residual instead of the fractional noise applied to augmentations.
    noise=spectral_noise(rng,n,lo,hi,m)
    if target is not None:
        # Match the generated raw first-difference energy to a separately
        # sampled population target. Correlated residuals remain intact.
        native_scale=np.r_[g.SC,np.full(3,.00875)]
        d0=np.diff(counts[lo:hi]*native_scale,axis=0)
        dn=np.diff(noise[lo:hi]*native_scale,axis=0)
        v0=np.array([g.rms(d0[:,:3]),g.rms(d0[:,3:])])
        vn=np.array([g.rms(dn[:,:3]),g.rms(dn[:,3:])])
        gain=np.clip(np.sqrt(np.maximum(target[:2]**2-v0**2,0))/np.maximum(vn,1e-10),.10,3.)
        noise*=np.repeat(gain,3)
    counts=np.rint(counts+noise)
    if np.any(np.abs(counts)>=32700):return None
    return counts.astype(np.int16),fs,lo,hi,novelty,k

def make(item):
    label,seed=item
    rng=np.random.default_rng(seed)
    m=MODELS[label]
    low,high=m['bounds']
    for attempt in range(1,17):
        v=sample(label,rng)
        if v is None:continue
        raw,fs,lo,hi,novelty,cluster=v
        # Reject obvious raw-domain outliers before expensive replay.
        a,w=g.physics(raw[lo:hi]);norm=np.linalg.norm(a,axis=1)
        raw_features=np.array([norm.mean(),norm.std(),g.rms(w),g.rms(np.diff(a,axis=0)),g.rms(np.diff(w,axis=0))])
        if np.any(raw_features<low[:5]) or np.any(raw_features>high[:5]):continue
        try: pp=g.preprocess(raw,lo,fs)
        except OverflowError:continue
        if pp is None:continue
        q6,q12,starts,sat,n=pp
        feat=g.features(raw,lo,hi,q6[1])
        if np.any(feat<low) or np.any(feat>high):continue
        unclipped=g.round_q12(q6,g.MU,g.K)
        win_sat=((unclipped<-32768)|(unclipped>32767)).sum(axis=(1,2))
        if np.any(win_sat):continue
        invariant_novelty=nearest(q6[1],m['novelty_reference'])
        if invariant_novelty<m['invariant_floor']:continue
        rid=f'{label}/independent_{seed}'
        np.savez_compressed(OUT/'raw'/f'independent_{seed}.npz',raw_counts=raw,
                            sample_rate_hz=fs,gesture_raw_bounds=[lo,hi],
                            channels=g.CHANNELS,label=label,seed=seed,
                            model=MODEL_NAME)
        return dict(id=rid,label=label,seed=seed,fs=fs,q6=q6,q12=q12,
                    starts=starts,sat=sat,win_sat=win_sat,n=n,
                    feature=feat,novelty=novelty,cluster=int(cluster),attempt=attempt,
                    geometry_fit=None,invariant_novelty=invariant_novelty)
    return None

def main():
    global OUT,LOCAL,WORLD,MODEL_NAME
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world-frame',action='store_true',help='Model motion in gravity-aligned world frame and simulate sensor attitude')
    p.add_argument('--local-mixture',action='store_true',help='Use local population components with at least six original captures')
    p.add_argument('--per-class',type=int,default=200)
    p.add_argument('--jobs',type=int,default=12)
    p.add_argument('--seed',type=int,default=41000000)
    p.add_argument('--fit-seed',type=int,help='Population fit seed, independent of sample seed')
    p.add_argument('--output',type=Path,default=ROOT/'.build/trainingData_independent_synthetic')
    args=p.parse_args()
    LOCAL=args.local_mixture or args.world_frame
    WORLD=args.world_frame
    MODEL_NAME='class_world_phase_motion_v7' if WORLD else ('class_local_phase_motion_v6' if LOCAL else 'class_phase_motion_v4')
    fit_seed=args.seed if args.fit_seed is None else args.fit_seed
    OUT=args.output.resolve()
    if OUT.exists():raise FileExistsError(OUT)
    g.RAW=(ROOT/'Data').resolve()
    cal=json.loads(g.DEFAULT_CAL.read_text())
    g.C=g.calibration_constants(g.DEFAULT_CAL)
    g.AB=np.asarray(cal['accel_bias_counts'])
    g.SC=np.asarray(cal['accel_scale_multiplier'])*.000122
    g.GB=np.asarray(cal['gyro_bias_dps'])
    g.B=np.asarray(g.coefficients('FIR_coefficients.h','B'))
    g.NUM=np.asarray(g.coefficients('IIR_coefficients.h','NUM')).reshape(-1,3)
    g.DEN=np.asarray(g.coefficients('IIR_coefficients.h','DEN')).reshape(-1,3)
    g.D,g.W,g.MU,g.K=g.hardware_settings();g.DELAY=.20
    g.NOISE,noise_sources=g.noise_model(g.RAW)
    with np.load(BASE/'dataset.npz',allow_pickle=False) as src:
        a={k:src[k] for k in src.files}
    ids=a['recording_ids'];splits=a['splits'];labels=a['labels']
    assert tuple(a['classes'])==g.CLASSES and tuple(a['modes'])==g.MODES
    groups={}
    for rid,s in zip(ids,splits):
        path=g.RAW/(rid+'.csv')
        meta=json.loads(path.with_suffix('.json').read_text())
        key=meta.get('original_sha256') or g.sha256(path)
        groups.setdefault(key,set()).add(str(s))
    assert all(len(s)==1 for s in groups.values()),'Source group leakage'
    clean=np.flatnonzero((splits=='train') & ~a['training_only'])
    tasks=[(str(ids[i]),g.CLASSES[labels[i]],a['FIR_q6'][i]) for i in clean]
    print('Fitting population motion models from',len(tasks),'clean training captures',flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows=list(pool.map(fit_record,tasks,chunksize=4))
    for label in g.CLASSES:
        group_rows=[r for r in rows if r[0]==label]
        MODELS[label]=fit_phase(group_rows,fit_seed,local=LOCAL)
        ix=clean[labels[clean]==g.CLASSES.index(label)]
        ref,floor,stats=fit_reference(a['FIR_q6'][ix])
        MODELS[label].update(novelty_reference=ref,invariant_floor=floor,invariant_reference_quantiles=stats)
        print(label,'invariant novelty floor',round(floor,4),flush=True)
        m=MODELS[label]
        print(label,'rank',m['rank'],'explained',round(m['explained'],3),
              'clusters',[r[0] for r in m['groups']],'novelty floor',round(m['min_novelty'],3),flush=True)
    OUT.mkdir(parents=True);(OUT/'raw').mkdir()
    # Persist the actual probabilistic model, not individual waveforms.
    model_arrays={}
    for label,m in MODELS.items():
        for key in ('mean','basis','fs','reference_nearest','features','active_spectral','context_spectral'):
            model_arrays[label+'_'+key]=m[key]
        for key in ('sigma','extra_mean','extra_scale','reference_knots','timing_min','timing_max','target_low','target_high'):
            model_arrays[label+'_'+key]=m[key]
        model_arrays[label+'_bounds']=np.stack(m['bounds'])
        model_arrays[label+'_weights']=np.array([v[0] for v in m['groups']])
        model_arrays[label+'_centers']=np.stack([v[1] for v in m['groups']])
        model_arrays[label+'_cholesky']=np.stack([v[2] for v in m['groups']])
    np.savez_compressed(OUT/'model.npz',**model_arrays)
    tasks=[(label,args.seed+i*5+j) for i in range(args.per_class) for j,label in enumerate(g.CLASSES)]
    results=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,r in enumerate(pool.map(make,tasks,chunksize=1),1):
            if r is not None:results.append(r)
            if i%50==0 or i==len(tasks):print(i,'/',len(tasks),'accepted',len(results),flush=True)
    if not results:raise RuntimeError('No valid independently generated recordings')
    report=dict(method='independent_'+MODEL_NAME,requested=len(tasks),accepted=len(results),
                seed=args.seed,fit_seed=fit_seed,fit_count=len(clean),noise_sources=noise_sources,
                strict_novelty=True,world_frame=WORLD,
                source_dataset_sha256=g.sha256(BASE/'dataset.npz'),classes={},
                limitations=['IMU-only latent-motion model: no measured absolute position or external orientation ground truth.',
                             'Class membership is learned statistically; exact geometric shape is not certified.',
                             'Only existing same-session validation available.'])
    manifest=list(csv.DictReader((BASE/'manifest.csv').open()))
    lineage=[]
    new={k:[] for k,v in a.items() if v.ndim and len(v)==len(ids)}
    for r in results:
        label=r['label'];y=g.CLASSES.index(label);rid=r['id'];fs=r['fs']
        row=dict(recording_id=rid,label=label,label_id=y,split='train',
                 session='independent_'+MODEL_NAME,training_only=True,source='independent_synthetic',
                 sample_rate_hz=fs,nn_rate_hz=fs/g.D,samples=r['n'],window_samples=g.W,context_near_rail=0)
        vals=dict(labels=y,recording_ids=rid,sessions=row['session'],splits='train',training_only=True,
                  sample_rate_hz=fs,nn_rate_hz=fs/g.D,raw_start_indices=r['starts'],mixed_q12=r['q12'])
        for j,m in enumerate(g.MODES):
            vals[m+'_q6']=r['q6'][j];vals[m+'_q12']=r['q12'][j]
            row[m+'_window_raw_start']=r['starts'][j];row[m+'_saturated_window']=r['win_sat'][j];row[m+'_saturated_full']=r['sat'][j]
        for k in new:new[k].append(vals[k])
        manifest.append(row)
        lineage.append(dict(id=rid,label=label,seed=r['seed'],model=MODEL_NAME,
                            latent_component=r['cluster'],motion_novelty=r['novelty'],attempts=r['attempt'],
                            parent='',source_kind='independent_synthetic',geometry_fit_r2=r['geometry_fit'],invariant_novelty=r['invariant_novelty']))
    for k,v in new.items():a[k]=np.concatenate([a[k],np.asarray(v)],axis=0)
    np.savez_compressed(OUT/'dataset.npz',**a)
    for name,rows in [('manifest',manifest),('lineage',lineage)]:
        with (OUT/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    reference=ROOT/'.build/trainingData_augmented_4k'
    (OUT/'normalization.json').write_bytes((reference/'normalization.json').read_bytes())
    conf=json.loads((reference/'export_config.json').read_text())
    conf.pop('selection',None);conf.pop('recommended_synthetic_sampling_fraction',None)
    conf['generation_model']='independent_'+MODEL_NAME
    conf['generation_fit_seed']=fit_seed
    conf['generation_sample_seed']=args.seed
    conf['strict_novelty']=True
    (OUT/'export_config.json').write_text(json.dumps(conf,indent=2)+'\n')
    for label,m in MODELS.items():
        subset=[r for r in results if r['label']==label]
        if not subset:continue
        f=np.stack([r['feature'] for r in subset])
        report['classes'][label]=dict(count=len(subset),rank=m['rank'],explained=m['explained'],
            reference_nearest=m['reference_nearest'].tolist(),
            novelty_quantiles=np.quantile([r['novelty'] for r in subset],[.1,.5,.9]).tolist(),
            training_feature_quantiles=m['features'].tolist(),
            generated_feature_quantiles=np.quantile(f,[.1,.5,.9],axis=0).tolist(),
            median_feature_ratio=(np.median(f,axis=0)/np.maximum(m['features'][1],1e-9)).tolist())
    report['invariant_novelty']={label:dict(floor=m['invariant_floor'],
         natural_nearest_quantiles=m['invariant_reference_quantiles'].tolist(),
         generated_nearest_quantiles=np.quantile([r['invariant_novelty'] for r in results if r['label']==label],[0,.1,.5,.9]).tolist())
         for label,m in MODELS.items() if any(r['label']==label for r in results)}
    (OUT/'quality_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Accepted',len(results),'class counts',{k:v['count'] for k,v in report['classes'].items()},flush=True)
if __name__=='__main__':main()
