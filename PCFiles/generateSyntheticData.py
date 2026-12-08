#!/usr/bin/env python3
"""Generate training-only, raw-domain IMU augmentation with reproducible lineage.

Chronological 70/15/15 split per class on genuine eligible captures. All legacy
and context-quality flagged captures are training-only. This is not a subject-
independent or session-independent split. Never augment validation/test parents.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from prepareDataset import preprocess, calibration_constants, WINDOW, DECIMATION
from imu_compensator import Compensator
from testDataHandler import DEFAULT_CAL, coefficients
from DataRecorder import DATA_DIR

def split_dataset(a):
    files, labels, restricted = a['files'], a['labels'], a['training_only']
    train, val, test = [], [], []
    for label in sorted(set(labels)):
        eligible = sorted(files[(labels == label) & ~restricted].tolist())
        n = len(eligible)
        i,j = int(.70*n),int(.85*n)
        train.extend(eligible[:i])
        val.extend(eligible[i:j])
        test.extend(eligible[j:])
    train.extend(files[restricted].tolist())
    assert len(set(train+val+test)) == len(files)
    return dict(train=sorted(train),validation=sorted(val),test=sorted(test))

def synth(item):
    path, seed, c, cal, delay = item
    rng = np.random.default_rng(seed)
    meta = json.loads(path.with_suffix('.json').read_text())
    raw = np.loadtxt(path, delimiter=',', skiprows=1)[:,1:].astype(np.int16)
    rate = float(meta['sample_rate_hz'])
    lo,hi = (meta['phases'][1][k] for k in ('first_row','end_row_exclusive'))
    ab=np.array(cal['accel_bias_counts']);sc=np.array(cal['accel_scale_multiplier'])
    gb=np.array(cal['gyro_bias_dps'])
    a=(raw[:,:3]-ab)*sc*.000122
    w=raw[:,3:]*.00875
    model=Compensator(c)
    gravity=np.empty_like(a);bias=np.empty_like(w)
    n0=c['N0']
    for i,row in enumerate(raw):
        model.sample(tuple(map(int,row)))
        if i>=n0-1:
            gravity[i]=np.asarray(model.g)/2**23
        bias[i]=np.asarray(model.bias)*(.00875/2**16)
    # Back-propagate the initialized direction to the warmup interval.
    corrected=w-bias
    dr=Rotation.from_rotvec(np.deg2rad((corrected[:n0-1]+corrected[1:n0])*.5/rate)).as_matrix()
    for i in range(n0-2,-1,-1):
        gravity[i]=dr[i]@gravity[i+1]
    gravity/=np.linalg.norm(gravity,axis=1)[:,None]
    lin=a-gravity
    axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
    angle=rng.uniform(-np.pi/3,np.pi/3)
    Q=Rotation.from_rotvec(axis*angle).as_matrix()
    speed=rng.uniform(.90,1.10)
    size=1. if path.parent.name=='idle' else rng.uniform(.85,1.15)
    center=(lo+hi-1)/2
    src=np.clip(center+(np.arange(len(raw))-center)*speed,0,len(raw)-1)
    def interp(x):
        return np.column_stack([np.interp(src,np.arange(len(x)),x[:,i]) for i in range(3)])
    g=interp(gravity);g/=np.linalg.norm(g,axis=1)[:,None]
    anew=(g+size*speed**2*interp(lin))@Q.T
    wnew=(speed*interp(corrected))@Q.T
    anew+=rng.normal(0,.0007,anew.shape)
    wnew+=rng.normal(0,.035,wnew.shape)
    x=np.rint(np.c_[anew/(sc*.000122)+ab,(wnew+gb)/.00875])
    if np.any(np.abs(x)>=32700):
        return None
    F,I=preprocess(x.astype(np.int16),c)
    first=[((s-n0+DECIMATION-1)//DECIMATION)*DECIMATION for s in (lo+delay[0],lo+round(delay[1]*rate))]
    windows=[v[k:k+WINDOW*DECIMATION:DECIMATION] for v,k in zip((F,I),first)]
    if any(v.shape!=(WINDOW,6) for v in windows):
        return None
    return (*windows,path.name,path.parent.name,meta['session'],seed,speed,size,angle,rate)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=DATA_DIR.parent/'.build/dataset.npz')
    parser.add_argument('--data',type=Path,default=DATA_DIR)
    parser.add_argument('--calibration',type=Path,default=DEFAULT_CAL)
    parser.add_argument('--output',type=Path,default=DATA_DIR.parent/'.build/synthetic_dataset.npz')
    parser.add_argument('--copies',type=int,default=1)
    parser.add_argument('--seed',type=int,default=20261208)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    if args.copies<1 or args.jobs<1:parser.error('copies and jobs must be positive')
    a=np.load(args.dataset);split=split_dataset(a)
    c=calibration_constants(args.calibration);cal=json.loads(args.calibration.read_text())
    delay=((len(coefficients('FIR_coefficients.h','B'))-1)//2,float(a['iir_delay_s']))
    # Only clean genuine training parents. Legacy and context-flagged files may
    # be used as original training data but are not synthetic parents.
    train=set(split['train'])
    parents=[args.data/str(label)/str(name) for name,label,restricted in zip(a['files'],a['labels'],a['training_only'])
             if name in train and not restricted]
    items=[(p,args.seed+i,c,cal,delay) for i,p in enumerate(parents*args.copies)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        out=[r for r in pool.map(synth,items) if r is not None]
    if not out:raise ValueError('No valid augmented examples')
    F,I,parent,label,session,seed,speed,size,angle,rate=map(np.asarray,zip(*out))
    assert set(parent)<=train and not set(parent)&set(split['validation']+split['test'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,FIR_q6=F,IIR_q6=I,parents=parent,labels=label,sessions=session,
                        seeds=seed,speed=speed,size=size,rotation_angle_rad=angle,
                        sample_rate_hz=rate,training_only=np.ones(len(F),dtype=bool))
    args.output.with_name('dataset_split.json').write_text(json.dumps(split,indent=2)+chr(10))
    print('Split:',{k:len(v) for k,v in split.items()},'clean genuine parents',len(parents))
    print('Generated',len(out),'of',len(items),'synthetic examples; rejected',len(items)-len(out))
    print('Synthetic class counts:',{k:int(np.sum(label==k)) for k in sorted(set(label))})
    print(args.output)

if __name__=='__main__':
    main()
