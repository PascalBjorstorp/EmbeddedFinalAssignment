"""Training-only, compensated-sensor-domain augmentation; no geometric reconstruction."""
import os,sys,json,csv,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/".build/reconstructed_release/augmented"
sys.path.insert(0,str(ROOT/'PCFiles/dataset'))
from imu_compensator import Compensator
from imu_hardware_settings import hardware_settings,normalize_q12,round_q12
from testDataHandler import DEFAULT_CAL,calibration_constants,coefficients
from prepareDataset import quantize
C=calibration_constants(DEFAULT_CAL);N0=C['N0'];D,W,MU,K=hardware_settings()
B=np.asarray(coefficients('FIR_coefficients.h','B'));NUM=np.asarray(coefficients('IIR_coefficients.h','NUM')).reshape(-1,3);DEN=np.asarray(coefficients('IIR_coefficients.h','DEN')).reshape(-1,3)
BASE=ROOT/'.build/reconstructed_release/originals'
MODES=('unfiltered','FIR','IIR')
CLASSES=('idle','square','triangle','circle','stroke')
def branches(x,lo,fs):
    fir=signal.lfilter(B,[1.],x,axis=0);iir=x
    for i in (1,3,5):iir=signal.lfilter(NUM[i],DEN[i],iir*NUM[i-1,0],axis=0)
    iir=iir*NUM[-1,0]
    starts=np.array([(lo+delay-N0+D-1)//D for delay in (0,(len(B)-1)//2,round(.20*fs))])
    if any(k<0 or k+W>len(x[::D]) for k in starts):return None
    if any(np.max(np.abs(v))>32767 for v in (x,fir,iir)):return None
    q=np.stack([quantize(v)[::D][k:k+W] for v,k in zip((x,fir,iir),starts)])
    return q,starts*D+N0
def parent(item):
    rid,y,expected=item;p=ROOT/'Data'/(rid+'.csv')
    meta=json.loads(p.with_suffix('.json').read_text())
    raw=np.loadtxt(p,delimiter=',',skiprows=1)[:,1:].astype(np.int16)
    assert np.abs(raw.astype(int)).max()<32700
    model=Compensator(C);x=np.array([v[0] for row in raw if (v:=model.sample(tuple(map(int,row)))) is not None],dtype=float)
    lo,hi=(meta['phases'][1][k] for k in ('first_row','end_row_exclusive'));fs=meta['sample_rate_hz']
    q,_=branches(x,lo,fs);assert np.array_equal(q,expected),rid
    # A robust temporal motion envelope, used only to reject crops losing parent motion.
    # No position, orientation integration, or shape features.
    a=x[lo-N0:hi-N0,:3]/64;g=x[lo-N0:hi-N0,3:]/64
    energy=np.sum(a*a,axis=1)+np.sum((g/20)**2,axis=1)
    energy=np.maximum(energy-np.quantile(energy,.05),0)
    return dict(rid=rid,label=y,fs=fs,lo=lo,hi=hi,x=x.astype(np.float32),energy=energy,session=meta['session'])
PARENTS=[]
def generate(task):
    idx,seed=task;p=PARENTS[idx];rng=np.random.default_rng(seed)
    x=p['x'];fs=p['fs'];lo=p['lo'];hi=p['hi'];y=p['label'];n=len(x)
    center=(lo+hi-1)/2-N0;axis=np.arange(n,dtype=float)
    for attempt in range(1,81):
        # Broad fixed sensor-frame rotation of both vectors, not time-varying.
        # A quarter of samples retain close-to-original orientations.
        if rng.random()<.25:
            rot=Rotation.from_rotvec(rng.normal(size=3)*.10)
        else:rot=Rotation.random(random_state=rng)
        R=rot.as_matrix()
        speed=1. if y==0 else rng.uniform(.88,1.20)
        size=rng.uniform(.78,1.25) if y else rng.uniform(.85,1.15)
        shift=rng.uniform(-.055,.055)*fs if y else 0
        src=(axis-center-shift)*speed+center
        # Reject changes that lose more than 5% of the original motion energy
        # from the fixed gesture window; retain actual measured context.
        st=(lo-N0+D-1)//D*D;en=st+(W-1)*D
        e=p['energy'];coords=np.arange(lo-N0,hi-N0)
        a,b=(st-center-shift)*speed+center,(en-center-shift)*speed+center
        if y and e[(coords>=a)&(coords<=b)].sum()<.95*e.sum():continue
        z=np.column_stack([np.interp(src,axis,v,left=v[0],right=v[-1]) for v in x.T])
        z[:,:3]=size*speed**2*(z[:,:3]@R.T);z[:,3:]=speed*(z[:,3:]@R.T)
        # Mild sensor gain variation and bias offset, coherent across all filter modes.
        gain=rng.uniform(.97,1.03,6);bias=rng.normal(0,[.025*64]*3+[.15*64]*3)
        z=z*gain+bias
        # Avoid unrealistic saturation. Compensated acceleration is conservative
        # compared with the raw +/-4g sensor range; gyro range from ADC scale.
        if np.max(np.abs(z[:,:3]))>3*9.80665*64 or np.max(np.abs(z[:,3:]))>280*64:continue
        pp=branches(np.rint(z),lo,fs)
        if pp is None:continue
        q,starts=pp
        norm=round_q12(q,MU,K)
        if np.any((norm<-32768)|(norm>32767)):continue
        return dict(id=f'{CLASSES[y]}/temporal_aug_v2_{seed}',parent=p['rid'],label=y,session=p['session'],q=q,q12=normalize_q12(q,MU,K),starts=starts,fs=fs,seed=seed,speed=speed,size=size,shift_s=shift/fs,rotation_deg=np.rad2deg(rot.magnitude()),quaternion=rot.as_quat().tolist(),gain=gain.tolist(),bias_q6=bias.tolist(),attempts=attempt)
    return None
def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    global PARENTS
    OUT.mkdir(parents=True,exist_ok=True)
    t=time.monotonic();f=np.load(BASE/'dataset.npz')
    arr={k:f[k] for k in f.files}
    manifest=list(csv.DictReader((BASE/'manifest.csv').open()))
    cats=np.array([r['category'] for r in manifest]);ids=arr['recording_ids'];y=arr['labels']
    assert [r['recording_id'] for r in manifest]==ids.tolist()
    clean=np.flatnonzero((cats=='O')&(arr['splits']=='train')&~arr['training_only'])
    tasks=[(str(ids[i]),int(y[i]),np.stack([arr[m+'_q6'][i] for m in MODES])) for i in clean]
    print('clean training parents',len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("GESTURE_GENERATOR_JOBS","4")),mp_context=get_context("fork")) as ex:
        for i,v in enumerate(ex.map(parent,tasks,chunksize=2),1):
            PARENTS.append(v)
            if i%100==0:print('replayed parents',i,flush=True)
    rng=np.random.default_rng(20261209)
    results=[];seed=2026120900
    groups=[np.flatnonzero([p['label']==c for p in PARENTS]) for c in range(5)]
    # Each parent is used evenly, with retries for infeasible transformations.
    with ProcessPoolExecutor(max_workers=int(os.environ.get("GESTURE_GENERATOR_JOBS","4")),mp_context=get_context("fork")) as ex:
        for c,group in enumerate(groups):
            accepted=[]
            while len(accepted)<800:
                n=800-len(accepted);selected=np.concatenate([rng.permutation(group) for _ in range((n+len(group)-1)//len(group))])[:n]
                tasks=[(int(i),seed+j) for j,i in enumerate(selected)];seed+=n
                accepted.extend(r for r in ex.map(generate,tasks,chunksize=8) if r is not None)
                print(CLASSES[c],len(accepted),'/800',flush=True)
            results.extend(accepted)
    assert len(results)==4000
    # Preserve original rows (including the fixed validation) and independent synthetic S exactly.
    keep=cats!='A';oldn=len(ids)
    out={}
    for k,v in arr.items():
        out[k]=v[keep] if v.ndim and len(v)==oldn else v
    rows=[r for r,k in zip(manifest,keep) if k]
    lookup={r['recording_id']:r for r in manifest}
    vals={'labels':[r['label'] for r in results],'recording_ids':[r['id'] for r in results],
          'sessions':[r['session'] for r in results],'splits':['train']*len(results),'training_only':[True]*len(results),
          'sample_rate_hz':[r['fs'] for r in results],'nn_rate_hz':[r['fs']/D for r in results],'raw_start_indices':[r['starts'] for r in results],
          'mixed_q12':[r['q12'] for r in results]}
    for j,m in enumerate(MODES):
        vals[m+'_q6']=[r['q'][j] for r in results];vals[m+'_q12']=[r['q12'][j] for r in results]
    for k,v in vals.items():out[k]=np.concatenate([out[k],np.asarray(v)],axis=0)
    lineage=[]
    for r in results:
        m=dict(lookup[r['parent']]);m.update(recording_id=r['id'],split='train',training_only=True,source='temporal_augmented_v2',category='A',context_near_rail=0)
        # Only the exported windows are retained; full-stream saturation was not measured.
        for j,mode in enumerate(MODES):m.update({mode+'_window_raw_start':r['starts'][j],mode+'_saturated_window':0,mode+'_saturated_full':''})
        rows.append(m)
        lineage.append({k:v for k,v in r.items() if k not in ('q','q12','starts')})
    assert len(set(out['recording_ids']))==len(out['recording_ids'])
    oldva=arr['splits']=='validation';newva=out['splits']=='validation'
    for k,v in arr.items():
        if v.ndim and len(v)==oldn:assert np.array_equal(v[oldva],out[k][newva]),k
    assert all(r['parent'] in set(ids[clean]) for r in results)
    np.savez_compressed(OUT/'dataset.npz',**out);write_csv(OUT/'manifest.csv',rows);write_csv(OUT/'lineage.csv',lineage)
    cfg=json.loads((BASE/'export_config.json').read_text());cfg['training_mixture']['counts']['A']=4000;cfg['augmentation_v2']={'seed':20261209,'parents':len(clean),'per_class':800,'domain':'full-rate compensated Q6 IMU stream, before FIR/IIR and decimation','speed':[.88,1.20],'size':[.78,1.25],'shift_s':[-.055,.055],'rotation':'75% uniform SO(3), 25% near identity','retained_motion_energy_min':.95,'limitations':'not raw ADC synthesis; no re-estimation of compensation after rotation; interpolated original boundary values only outside support; no new synthetic S examples'}
    cfg['training_mixture'].setdefault('source_paths',{})['A']=str((OUT/'lineage.csv').relative_to(ROOT));cfg['training_mixture'].setdefault('source_hashes',{})['A']=hashlib.sha256((OUT/'lineage.csv').read_bytes()).hexdigest();cfg['augmentation_v2']['source_hash_A_definition']='SHA256 of new lineage CSV'
    (OUT/'export_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    report={'source_counts':{k:sum(r['category']==k and r['split']=='train' for r in rows) for k in 'OAS'},'validation':int(newva.sum()),'class_counts':np.bincount([r['label'] for r in results],minlength=5).tolist(),'unique_parents':len(set(r['parent'] for r in results)),'angle_quantiles':np.quantile([r['rotation_deg'] for r in results],[0,.1,.5,.9,1]).tolist(),'speed_quantiles':np.quantile([r['speed'] for r in results],[0,.1,.5,.9,1]).tolist(),'size_quantiles':np.quantile([r['size'] for r in results],[0,.1,.5,.9,1]).tolist(),'attempts_mean':float(np.mean([r['attempts'] for r in results])),'validation_bitwise_preserved':True,'test_accessed':False}
    (OUT/'quality_report.json').write_text(json.dumps(report,indent=2));print('COMPLETE',json.dumps(report),'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
