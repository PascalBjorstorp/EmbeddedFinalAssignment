"""Independent phase-aligned probabilistic IMU motion synthesis.

Phase alignment is used ONLY during population model fitting. At sampling time
a joint continuous latent Gaussian mixture generates new phase-domain motion,
timing and sensor-energy targets. It never selects a source waveform.
"""
import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans

GRID=np.linspace(0,6,301)
SCALE=np.array([.1]*3+[10.]*3)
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

def fit(rows,seed,local=False):
    label=rows[0][0]
    x=np.stack([r[1] for r in rows])
    f=np.stack([r[2] for r in rows])
    seq=x[:,3:].reshape(-1,len(GRID),6)*SCALE
    knots=np.stack([phases(v,label) for v in seq])
    ref=np.median(knots,axis=0)
    aligned=np.stack([warp(v,k,ref) for v,k in zip(seq,knots)])
    mat=np.c_[x[:,:3],(aligned/SCALE).reshape(len(x),-1)]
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

def sample(m,label,rng):
    weights=np.array([r[0] for r in m['groups']],float)
    k=rng.choice(len(weights),p=weights/weights.sum())
    _,center,chol=m['groups'][k]
    z=center+chol@rng.normal(size=len(center))*(.8 if label=='idle' else .92)
    rank=m['rank']
    vec=m['mean']+(z[:rank]*m['sigma'])@m['basis']
    extra=m['extra_mean']+m['extra_scale']*z[rank:]
    series=vec[3:].reshape(-1,6)*SCALE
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
    vec=np.r_[vec[:3],(series/SCALE).ravel()]
    novelty=float(np.min(np.linalg.norm(m['train']-vec,axis=1))/np.sqrt(len(vec)))
    if novelty<m['min_novelty']:return None
    return vec,series,target,k,novelty
