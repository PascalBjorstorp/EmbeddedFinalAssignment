#!/usr/bin/env python3
"""Sensor-domain IMU augmentation for the current hardware-normalized export.

Original split is authoritative. Fit only clean training recordings and independent
stationary calibration data. Generate raw integer counts, then replay all three
preprocessing branches. Never alter original recordings or the validation set.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation

from exportTrainingData import (
    CLASSES, MODES, CHANNELS, DEFAULT_CAL, DEFAULT_IIR_DELAY, sha256,
)
from imu_hardware_settings import hardware_settings, normalize_q12, round_q12
from prepareDataset import (
    cue_windows, filter_fingerprints, preprocess_streams, preprocessing_constants, read_adc_rows, write_csv,
)

ROOT = Path(__file__).resolve().parents[2]
AB = SC = GB = C = B = NUM = DEN = MU = K = D = W = NOISE = None
DELAY = DEFAULT_IIR_DELAY
RAW = OUT = None
PROFILE = {}
FEATURES = ('accel_norm_mean_g','accel_norm_sd_g','gyro_rms_dps',
            'accel_diff_rms_g','gyro_diff_rms_dps','fir_accel_rms_ms2',
            'fir_gyro_rms_dps','fir_accel_peak_ms2','fir_gyro_peak_dps')


@lru_cache(maxsize=256)
def read_raw(rid):
    path = RAW / (rid + '.csv')
    meta = json.loads(path.with_suffix('.json').read_text())
    with path.open() as stream:
        stream.readline()
        raw = read_adc_rows(stream)[:, 1:].astype(np.int16)
    if len(raw) != meta['samples'] or np.any((raw <= -32700) | (raw >= 32700)):
        raise ValueError(f'Invalid or near-rail clean parent: {rid}')
    phase = meta['phases'][1]
    return raw, float(meta['sample_rate_hz']), phase['first_row'], phase['end_row_exclusive'], meta


def check_source_groups(ids, splits):
    groups = {}
    for rid, split in zip(ids, splits):
        path = RAW / (rid + '.csv')
        meta = json.loads(path.with_suffix('.json').read_text())
        key = meta.get('original_sha256') or sha256(path)
        groups.setdefault(key, set()).add(str(split))
    assert all(len(splits) == 1 for splits in groups.values()), 'Source group leakage'


def configure_preprocessing(calibration):
    global AB, SC, GB, C, B, NUM, DEN, D, W, MU, K
    cal = json.loads(calibration.read_text())
    AB = np.asarray(cal['accel_bias_counts'])
    SC = np.asarray(cal['accel_scale_multiplier']) * .000122
    GB = np.asarray(cal['gyro_bias_dps'])
    C, B, NUM, DEN = preprocessing_constants(calibration)
    D, W, MU, K = hardware_settings()


def physics(x):
    return (x[:,:3].astype(float)-AB)*SC, x[:,3:].astype(float)*.00875-GB


def rms(x):
    return float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))


def features(raw, lo, hi, fir):
    a,w = physics(raw[lo:hi])
    q = fir.astype(float)/64
    norm = np.linalg.norm(a,axis=1)
    return np.array([norm.mean(),norm.std(),rms(w),rms(np.diff(a,axis=0)),
                     rms(np.diff(w,axis=0)),rms(q[:,:3]),rms(q[:,3:]),
                     np.linalg.norm(q[:,:3],axis=1).max(),np.linalg.norm(q[:,3:],axis=1).max()])


def noise_model(data):
    """Keep contiguous high-pass ADC noise blocks from stationary recordings."""
    blocks, sources = [], []
    table = sorted((data/'idleStationaryTest').glob('*.csv'))
    poses = sorted((data/'calibration').glob('**/pose/**/*.csv'))
    for path in table + poses:
        rows = np.loadtxt(path,delimiter=',',skiprows=1)
        x = rows[:,1:7]
        if len(x)<1024 or not np.isfinite(x).all():
            continue
        if rows.shape[1]>=13:
            fs = 1/np.median(np.diff(rows[:,12]))
        elif path.with_suffix('.json').is_file():
            meta=json.loads(path.with_suffix('.json').read_text())
            if meta.get('status')!='accepted' or not meta.get('quality',{}).get('sequence_verified'):
                continue
            fs=float(meta['quality']['count_rate_hz'])
        else:
            continue
        if not 740<fs<850:
            continue
        sos = signal.butter(2,5,fs=fs,btype='highpass',output='sos')
        residual = signal.sosfiltfilt(sos,x,axis=0)
        previous=len(blocks)
        for i in range(256,len(x)-512,256):
            block = residual[i:i+256]
            # Reject nonstationary/transient blocks in the stationary recording.
            a,w = physics(x[i:i+256])
            if np.std(np.linalg.norm(a,axis=1))<.015 and np.max(np.std(w,axis=0))<.5:
                blocks.append(block-block.mean(axis=0))
        if len(blocks)>previous:
            sources.append(str(path.relative_to(data)))
    if len(blocks)<10:
        raise ValueError('Insufficient verified stationary noise blocks')
    return np.stack(blocks),sources


def draw_noise(rng,n):
    # Crossfade adjacent measured blocks to avoid artificial discontinuities.
    overlap=16
    step=NOISE.shape[1]-overlap
    z=np.zeros((n+NOISE.shape[1],6))
    weight=np.zeros((len(z),1))
    fade=np.linspace(0,1,overlap,endpoint=False)
    taper=np.r_[fade,np.ones(NOISE.shape[1]-2*overlap),1-fade][:,None]
    for i in range(0,n,step):
        z[i:i+len(taper)]+=NOISE[rng.integers(len(NOISE))]*taper
        weight[i:i+len(taper)]+=taper
    return (z/np.maximum(weight,1e-12))[:n]


def preprocess(raw,lo,fs):
    streams = preprocess_streams(raw, C, B, NUM, DEN, D, reject_clipping=True)
    if streams is None:
        return None
    cropped = cue_windows(streams, lo, C['N0'], D, W, (len(B)-1)//2, round(DELAY*fs), require_full=True)
    if cropped is None:
        return None
    windows, starts = cropped
    q6 = np.stack(windows)
    q12=normalize_q12(q6,MU,K)
    sat=np.array([np.count_nonzero((r<-32768)|(r>32767)) for r in (round_q12(v,MU,K) for v in streams)])
    return q6,q12,np.array(starts)*D+C['N0'],sat,len(streams[0])


def unit(v):
    return v/np.linalg.norm(v)


def gravity_track(a,w,fs):
    # Propagate startup gravity using the recorded gyro trajectory.
    dr=Rotation.from_rotvec(np.deg2rad((w[:-1]+w[1:])*.5/fs)).as_matrix()
    g=np.empty_like(a)
    n=min(round(.7*fs),len(a)-1)
    g[0]=unit(a[:max(1,round(.1*fs))].mean(axis=0))
    # Prefer near-stationary startup samples in the first body frame.
    R=np.eye(3); refs=[]
    for i in range(n):
        if abs(np.linalg.norm(a[i])-1)<.035 and np.linalg.norm(w[i])<8:
            refs.append(R@a[i])
        R=R@dr[i]
    if refs:
        g[0]=unit(np.mean(refs,axis=0))
    for i in range(len(dr)):
        g[i+1]=dr[i].T@g[i]
    return g


def synthesize(raw,fs,lo,hi,label,method,rng):
    a,w=physics(raw)
    speed=size=1.
    angle=0.
    if method=='motion':
        g=gravity_track(a,w,fs)
        start=unit(a[:min(lo,round(.25*fs))].mean(axis=0))
        poses=PROFILE[label]['poses']
        dots=np.clip(poses@start,-1,1)
        nearest=np.argsort(-dots)[1:min(16,len(poses))]
        target=poses[rng.choice(nearest)] if len(nearest) else start
        cross=np.cross(start,target)
        norm=np.linalg.norm(cross)
        # Interpolate toward another observed grip/pose of the same class.
        angle=min(np.arccos(np.clip(start@target,-1,1))*rng.uniform(.25,.8),np.deg2rad(12))
        Q=Rotation.from_rotvec(cross/max(norm,1e-12)*angle).as_matrix()
        if label!='idle':
            spread=PROFILE[label]['spread']
            speed=float(np.exp(rng.uniform(-min(.055,spread[0]),min(.055,spread[0]))))
            size=float(np.exp(rng.uniform(-min(.095,spread[1]),min(.095,spread[1]))))
        # Scale gyro by speed and linear acceleration by size*speed^2.
        src=np.arange(int((len(raw)-1)/speed)+1)*speed
        interp=lambda x: np.column_stack([np.interp(src,np.arange(len(x)),v) for v in x.T])
        gg=interp(g)
        gg/=np.linalg.norm(gg,axis=1)[:,None]
        a=(gg+size*speed**2*interp(a-g))@Q.T
        w=(speed*interp(w))@Q.T
        center=(lo+hi-1)/(2*speed)
        length=hi-lo
        lo=int(round(center-(length-1)/2))
        hi=lo+length
    x=np.c_[a/SC+AB,(w+GB)/.00875]
    # Add fractional noise to the parent's existing noise floor.
    noise_scale=float(rng.uniform(.15,.35) if method=='noise' else rng.uniform(.15,.30))
    residual=draw_noise(rng,len(x))
    if method=='motion':
        # Restore high-frequency variance lost during interpolation.
        sos=signal.butter(2,30,fs=fs,btype='highpass',output='sos')
        diff_sd=lambda v: np.std(np.diff(signal.sosfiltfilt(sos,v.astype(float),axis=0),axis=0),axis=0)
        target,current,available=map(diff_sd,(raw,x,residual))
        missing=np.sqrt(np.maximum(0,target**2-current**2))
        scale=np.clip(missing/np.maximum(available,1e-9),noise_scale,1.25)
    else:
        scale=np.full(6,noise_scale)
    x=np.rint(x+scale*residual)
    noise_scale=float(scale.mean())
    if lo<C['N0'] or hi>=len(x) or np.any(np.abs(x)>=32700):
        return None
    return x.astype(np.int16),lo,hi,speed,size,angle,noise_scale


def parent_info(item):
    rid,label,fir=item
    raw,fs,lo,hi,meta=read_raw(rid)
    a,_=physics(raw)
    return rid,label,features(raw,lo,hi,fir),unit(a[:min(lo,round(.25*fs))].mean(axis=0))


@lru_cache(maxsize=256)
def verified_parent(rid):
    raw,fs,lo,hi,_=read_raw(rid)
    pp=preprocess(raw,lo,fs)
    if pp is None:
        raise ValueError(f'Invalid source preprocessing: {rid}')
    return pp[0]


def generate(item):
    rid,label,method,seed,expected=item
    rng=np.random.default_rng(seed)
    raw,fs,lo,hi,meta=read_raw(rid)
    original=verified_parent(rid)
    if not np.array_equal(original,expected):
        raise ValueError(f'Hardware reference replay differs from source export: {rid}')
    lower,upper=PROFILE[label]['bounds']
    parent_q12 = round_q12(original, MU, K)
    parent_sat = ((parent_q12 < -32768) | (parent_q12 > 32767)).sum(axis=(1, 2))
    for attempt in range(4):
        made=synthesize(raw,fs,lo,hi,label,method,rng)
        if made is None:
            continue
        x,l,h,speed,size,angle,noise_scale=made
        pp=preprocess(x,l,fs)
        if pp is None:
            continue
        q6,q12,starts,sat,n=pp
        feat=features(x,l,h,q6[1])
        if np.any(feat<lower) or np.any(feat>upper):
            continue
        # Do not introduce normalized window clipping beyond the parent.
        rounded = round_q12(q6, MU, K)
        window_sat = ((rounded < -32768) | (rounded > 32767)).sum(axis=(1, 2))
        if np.any(window_sat > parent_sat):
            continue
        stem = f'synthetic_{seed}_{method}'
        sid = f'{label}/{stem}'
        np.savez_compressed(OUT/'raw'/f'{stem}.npz',raw_counts=x,
                            sample_rate_hz=fs,gesture_raw_bounds=[l,h],channels=CHANNELS,
                            parent=rid,method=method,seed=seed)
        return dict(id=sid,parent=rid,label=label,method=method,seed=seed,fs=fs,
                    session=meta['session'],q6=q6,q12=q12,starts=starts,sat=sat,n=n,
                    window_sat=window_sat,features=feat,speed=speed,size=size,
                    angle_deg=np.rad2deg(angle),noise_scale=noise_scale,attempts=attempt+1)
    return None


def main():
    global NOISE, RAW, OUT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'trainingData_mixed')
    p.add_argument('--data',type=Path,default=ROOT/'Data')
    p.add_argument('--output',type=Path,default=ROOT/'.build/trainingData_augmented')
    p.add_argument('--calibration',type=Path,default=DEFAULT_CAL)
    p.add_argument('--per-class',type=int,default=200,help='Requested augmented examples per class, half each method')
    p.add_argument('--jobs',type=int,default=12)
    p.add_argument('--seed',type=int,default=20261208)
    args=p.parse_args()
    if args.per_class<2 or args.jobs<1:
        p.error('Require at least two samples per class and one worker')
    RAW=args.data.resolve();OUT=args.output.resolve()
    if OUT.exists() or OUT==RAW or RAW in OUT.parents:
        p.error('Use a new output directory outside raw Data')
    a=dict(np.load(args.source/'dataset.npz',allow_pickle=False))
    with (args.source/'manifest.csv').open() as f:
        manifest=list(csv.DictReader(f))
    lookup={r['recording_id']:r for r in manifest}
    ids=a['recording_ids']; splits=a['splits']; labels=a['labels']
    assert len(lookup)==len(ids)==len(set(ids)) and set(ids)==set(lookup)
    assert all(lookup[r]['split']==s for r,s in zip(ids,splits))
    assert not np.any(a['training_only'] & (splits!='train'))
    check_source_groups(ids, splits)
    configure_preprocessing(args.calibration)
    assert D==int(a['decimation']) and W==int(a['window_samples'])
    assert tuple(a['modes'])==MODES and tuple(a['classes'])==CLASSES
    for m in MODES:
        assert np.array_equal(normalize_q12(a[m+'_q6'],MU,K),a[m+'_q12']), 'Normalization mismatch'
    NOISE,noise_sources=noise_model(RAW)
    clean=np.flatnonzero((splits=='train') & ~a['training_only'])
    tasks=[(str(ids[i]),CLASSES[labels[i]],a['FIR_q6'][i]) for i in clean]
    print(f'Fitting {len(clean)} clean training parents; {len(NOISE)} stationary noise blocks.',flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        info=list(pool.map(parent_info,tasks,chunksize=4))
    rng=np.random.default_rng(args.seed)
    byid={str(r):i for i,r in enumerate(ids)}
    for label in CLASSES:
        entries=[r for r in info if r[1]==label]
        f=np.stack([r[2] for r in entries]);poses=np.stack([r[3] for r in entries])
        low,high=np.quantile(f,[.005,.995],axis=0)
        pad=.15*(high-low)
        spread=np.std(np.log(np.maximum(f[:,[6,5]],1e-9)),axis=0)
        PROFILE[label]={'poses':poses,'bounds':(np.maximum(0,low-pad),high+pad),'spread':spread}
    OUT.mkdir(parents=True)
    (OUT/'raw').mkdir()
    tasks=[]
    for label in CLASSES:
        parents=np.array([r[0] for r in info if r[1]==label])
        for method,count in [('noise',args.per_class//2),('motion',args.per_class-args.per_class//2)]:
            selected=[]
            while len(selected)<count:
                selected.extend(rng.permutation(parents).tolist())
            for rid in selected[:count]:
                i=byid[rid]
                tasks.append((rid,label,method,args.seed+len(tasks),np.stack([a[m+'_q6'][i] for m in MODES])))
    print(f'Generating {len(tasks)} sensor-domain examples.',flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,r in enumerate(pool.map(generate,tasks,chunksize=2),1):
            if r is not None: results.append(r)
            if i%100==0 or i==len(tasks): print(f'{i}/{len(tasks)} processed, {len(results)} accepted',flush=True)
    if not results: raise ValueError('No valid augmented examples')
    for r in results:
        assert splits[byid[r['parent']]]=='train' and not a['training_only'][byid[r['parent']]]
    # Preserve real arrays exactly, add synthetic rows only to training.
    new={k:[] for k in ('labels','recording_ids','sessions','splits','training_only','sample_rate_hz','nn_rate_hz','raw_start_indices')}
    for m in MODES:
        new[m+'_q6']=[];new[m+'_q12']=[]
    new['mixed_q12']=[]
    lineage=[]
    for r in results:
        vals=(CLASSES.index(r['label']),r['id'],r['session'],'train',True,r['fs'],r['fs']/D,r['starts'])
        for key,v in zip(list(new)[:8],vals):new[key].append(v)
        for j,m in enumerate(MODES):
            new[m+'_q6'].append(r['q6'][j]);new[m+'_q12'].append(r['q12'][j])
        new['mixed_q12'].append(r['q12'])
        row=dict(lookup[r['parent']])
        row.update(recording_id=r['id'],split='train',training_only=True,source='synthetic_'+r['method'],
                   samples=r['n'],context_near_rail=0)
        for j,m in enumerate(MODES):
            row.update({m+'_window_raw_start':r['starts'][j],m+'_saturated_window':r['window_sat'][j],m+'_saturated_full':r['sat'][j]})
        manifest.append(row)
        lineage.append({k:r[k] for k in ('id','parent','label','method','seed','speed','size','angle_deg','noise_scale','attempts')})
    for key,v in new.items():
        a[key]=np.concatenate([a[key],np.asarray(v)],axis=0)
    np.savez_compressed(OUT/'dataset.npz',**a)
    write_csv(OUT/'manifest.csv', manifest)
    write_csv(OUT/'lineage.csv', lineage)
    norm={'normalization':'hardware','channels':CHANNELS,'modes':{m:{'MU_Q6':MU.tolist(),'K_Q20':K.tolist()} for m in MODES}}
    config={'normalization':'hardware','window_samples':W,'decimation':D,'calibration_path':str(args.calibration),
            'calibration_sha256':sha256(args.calibration),'fir_delay_samples':(len(B)-1)//2,'iir_delay_s_approx':DELAY,
            **filter_fingerprints(B, NUM, DEN),
            'split_policy':'Preserved current export 70/30 recording-group split; synthetic rows train only',
            'source_dataset_sha256':sha256(args.source/'dataset.npz'),'source_manifest_sha256':sha256(args.source/'manifest.csv')}
    for name,obj in [('normalization',norm),('export_config',config)]:
        (OUT/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
    # Validation is read only after generation; never used to fit or accept candidates.
    val=np.flatnonzero(splits=='validation')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        validation=list(pool.map(parent_info,[(str(ids[i]),CLASSES[labels[i]],a['FIR_q6'][i]) for i in val],chunksize=4))
    report={'requested':len(tasks),'accepted':len(results),'rejected':len(tasks)-len(results),
            'noise_sources':noise_sources,'noise_blocks':len(NOISE),'noise_std_counts':NOISE.reshape(-1,6).std(axis=0).tolist(),
            'features':FEATURES,'classes':{},'seed':args.seed,
            'limitations':['Only within-session held-out recordings; no independent test set.',
                           'Motion is measurement-conditioned synthesis, not ground-truth 6-DoF simulation.',
                           'FIR/IIR are causal software filter references; compensation is integer reference.',
                           'Noise-only augmentation adds a fraction of measured noise; motion synthesis compensates interpolation attenuation using estimated missing high-frequency variance.']}
    for label in CLASSES:
        train=np.stack([r[2] for r in info if r[1]==label])
        real=np.stack([r[2] for r in validation if r[1]==label])
        subset=[r for r in results if r['label']==label]
        syn=np.stack([r['features'] for r in subset])
        report['classes'][label]={'count':len(subset),'methods':{m:sum(r['method']==m for r in subset) for m in ('noise','motion')},
            'train_p10_p50_p90':np.quantile(train,[.1,.5,.9],axis=0).tolist(),
            'validation_p10_p50_p90':np.quantile(real,[.1,.5,.9],axis=0).tolist(),
            'synthetic_p10_p50_p90':np.quantile(syn,[.1,.5,.9],axis=0).tolist(),
            'synthetic_to_validation_median_ratio':(np.median(syn,axis=0)/np.maximum(np.median(real,axis=0),1e-12)).tolist()}
    (OUT/'quality_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{'count':v['count'],'methods':v['methods'],'median_ratio':np.round(v['synthetic_to_validation_median_ratio'],2).tolist()} for k,v in report['classes'].items()},indent=2))
    print(f'Saved {len(results)} augmented + {len(ids)} original recordings to {OUT}',flush=True)


if __name__=='__main__':
    main()
