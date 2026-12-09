"""Floating-point reference for causal 147-sample IMU geometry."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

def geometry(q6,rates):
    # Estimated displacement per window. No measured position, class, or PCA orientation used.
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


def feature_windows(q6, rates):
    return np.concatenate([cnn_features(geometry(q6[i:i+512], rates[i:i+512]))
                           for i in range(0, len(q6), 512)])
