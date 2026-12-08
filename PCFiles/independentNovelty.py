"""Amplitude-, timing- and common-rotation-insensitive near-copy audit.

Descriptors are computed from the actual replayed FIR windows. The acceptance
threshold is the 5th percentile of genuine-to-genuine nearest distances in
clean training data. Validation recordings never participate in fitting or
acceptance. This is a conservative empirical test, not a proof of novelty.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d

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
