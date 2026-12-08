"""Floating-point reference for causal 147-sample IMU geometry."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from numpy.lib.stride_tricks import sliding_window_view

def geometry(q6,rates):
    # Same estimated displacement convention as plotMixtureErrors.py,
    # vectorized over windows. No measured position, class, or PCA orientation used.
    n,t,_=q6.shape
    x=q6.astype(np.float64)/64
    dt=1/rates
    dr=Rotation.from_rotvec((np.deg2rad((x[:,1:,3:]+x[:,:-1,3:])*.5)*dt[:,None,None]).reshape(-1,3)).as_matrix().reshape(n,t-1,3,3)
    r=np.broadcast_to(np.eye(3),(n,3,3)).copy()
    a=x[:,:,:3].copy()
    for i in range(1,t):
        r=r@dr[:,i-1]
        a[:,i]=np.einsum('nij,nj->ni',r,a[:,i])
    v=cumulative_trapezoid(a,axis=1,initial=0)*dt[:,None,None]
    v-=np.linspace(0,1,t)[None,:,None]*v[:,-1:, :]
    pos=cumulative_trapezoid(v,axis=1,initial=0)*dt[:,None,None]
    return pos

def spatial_points(pos):
    """16 arc-length-resampled points and total length in metres."""
    pos=gaussian_filter1d(pos,1,axis=1)
    seg=np.linalg.norm(np.diff(pos,axis=1),axis=2)
    arc=np.c_[np.zeros(len(pos)),np.cumsum(seg,axis=1)]
    length=arc[:,-1]
    p=np.stack([np.column_stack([np.interp(np.linspace(0,l,16),a,v) for v in z.T])
                for a,z,l in zip(arc,pos,length)])
    p=(p-p.mean(1,keepdims=True))/np.maximum(length[:,None,None],.015)
    return p,length

CNN_CHANNELS=('chord_1','chord_2','chord_4','chord_8','length_m','closure_squared')
CNN_TRAJECTORY_INDICES=np.rint(np.linspace(0,146,37)).astype(int)

def cnn_features(pos):
    """Six rotation-invariant channels at 16 equally spaced arc positions.

    Keep 37 positions from the 147-sample trajectory (including endpoints).
    No smoothing, centering, angle normalization or logarithm. Chords are
    squared distances normalized by max(path_length, 0.015 m)**2.
    """
    p=pos[:,CNN_TRAJECTORY_INDICES]
    arc=np.c_[np.zeros(len(p)),np.cumsum(np.linalg.norm(np.diff(p,axis=1),axis=2),axis=1)]
    length=arc[:,-1]
    p=np.stack([np.column_stack([np.interp(np.linspace(0,l,16),a,v) for v in z.T])
                for a,z,l in zip(arc,p,length)])
    scale=np.maximum(length,.015)**2
    i=np.arange(16)
    def chord(a,b):
        return np.sum((p[:,a]-p[:,b])**2,axis=-1)/(scale[:,None] if np.ndim(a) else scale)
    channels=[chord(i,np.minimum(i+k,15)) for k in (1,2,4,8)]
    channels.extend((np.broadcast_to(length[:,None],(len(p),16)),
                     np.broadcast_to(chord(0,15)[:,None],(len(p),16))))
    return np.stack(channels,axis=1).astype(np.float32)

def compact_features(pos):
    """Previous 25-descriptor MLP baseline; retained for numerical comparison."""
    n=16
    p,length=spatial_points(pos)
    norm=lambda x:np.sqrt(np.sum(x*x,axis=-1))
    # Squared normalized chords; no square root needed here.
    base=np.c_[np.log1p(length*10),np.sum((p[:,-1]-p[:,0])**2,axis=1)]
    ds=[np.sum((p[:,lag:]-p[:,:-lag])**2,axis=2) for lag in (2,4,8)]
    turns=[]
    for lag in (1,2):
        v1=p[:,lag:-lag]-p[:,:-2*lag];v2=p[:,2*lag:]-p[:,lag:-lag]
        cos=np.sum(v1*v2,axis=2)/np.maximum(norm(v1)*norm(v2),1e-8)
        turns.append(np.clip(cos,-1,1))
    # Pooled shape descriptors insensitive to start phase and rotation.
    # Include chord means, spread, extrema; corner distribution; planarity
    # and anisotropy via polynomial covariance invariants (no eigenvectors).
    def stats(x):
        return np.c_[x.mean(1),x.std(1),x.min(1),x.max(1)]
    cov=np.einsum('nti,ntj->nij',p,p)/n
    tr=np.trace(cov,axis1=1,axis2=2)
    tr2=np.sum(cov*cov,axis=(1,2))
    # Cross products describe area without finding a PCA plane.
    area=.5*norm(np.sum(np.cross(p,np.roll(p,-1,axis=1)),axis=1))
    return np.c_[base,*[stats(x) for x in ds],*[stats(x) for x in turns],
                 tr,tr2/np.maximum(tr*tr,1e-12),area].astype(np.float32)

def stream_positions(q,rate,w=147):
    # One global attitude propagation and two cumulative integrals.
    # Correct each sliding window to zero initial/final velocity analytically.
    x=q.astype(float)/64;dt=1/rate
    dr=Rotation.from_rotvec(np.deg2rad((x[:-1,3:]+x[1:,3:])*.5*dt)).as_matrix()
    r=np.empty((len(x),3,3));r[0]=np.eye(3)
    for i in range(len(dr)):r[i+1]=r[i]@dr[i]
    a=np.einsum('nij,nj->ni',r,x[:,:3])
    v=cumulative_trapezoid(a,dx=dt,axis=0,initial=0)
    pos=cumulative_trapezoid(v,dx=dt,axis=0,initial=0)
    vp=v[:len(v)-w+1];dv=v[w-1:]-vp
    t=np.arange(w)*dt
    pw=sliding_window_view(pos,w,axis=0).transpose(0,2,1)
    return pw-pw[:,:1]-vp[:,None,:]*t[None,:,None]-.5*dv[:,None,:]*t[None,:,None]**2/t[-1]
