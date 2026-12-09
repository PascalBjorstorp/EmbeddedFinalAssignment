"""Paired v2 augmentation vs augmentation+synthetic fine-tuning, with explicit epoch selection."""
import argparse, csv, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader
from dataset import Dataset, fingerprint
from v3_fixed_qat import FixedQat, PROFILE
from v3_compact_integer import replay
from v3_sweep import Cache, MODES, atomic, epoch_pass, save, seed, validate

BASE=Path(__file__).with_name('v3_0002_baseline.pt')
ARMS=('oa','oas')
NAMES={'oa':'Real + augmented','oas':'Real + augmented + synthetic'}
DATA=Path('.build/trainingData_OAS_v2/dataset.npz')
EXPECTED={'O':475,'A':4000,'S':2100}
BATCH=32
STEPS=48

def read(path):return json.loads(Path(path).read_text())

def load(dpath,base):
    d=Dataset(dpath)
    cfg=read(d.path.parent/'export_config.json')
    assert cfg['dataset_version']=='gesture-training-data-v2' and d.mixture['counts']==EXPECTED
    assert len(d.labels)==6874 and np.count_nonzero(d.splits=='validation')==299
    assert d.window_size==147 and set(d.modes)==set(MODES)
    ck=torch.load(base,map_location='cpu',weights_only=True)
    c=ck['config']
    assert tuple(ck['classes'])==d.classes and c['encoding']=='accumulator'
    assert [l['width'] for l in c['layers']]==[32,32] and [l['kernel'] for l in c['layers']]==[7,7]
    assert c['steps_per_sample']==2 and c['rate_scale']==3 and c['batch_norm'] is False
    return d,ck

def plans(d,epochs,s):
    t=d.splits=='train'
    cats,y,ids=d.categories[t],d.labels[t],d.recording_ids[t]
    n=len(d.modes)
    m={r['recording_id']:float(r['sampling_weight'] or 0.) for r in csv.DictReader(open(d.path.parent/'manifest.csv'))}
    weights=np.array([m[k] for k in ids]); assert np.isfinite(weights).all()
    rng=np.random.default_rng(s+11000)
    count=epochs*STEPS*16
    def draws(src):
        p=np.flatnonzero(cats==src)
        slot=np.concatenate([rng.permutation(p) for _ in range(math.ceil(count/len(p)))])[:count]
        return slot*n+rng.integers(n,size=count)
    real,aug=draws('O'),draws('A')
    replacement=aug.copy()
    # Synthetic is available only for shape classes. Replace class-matched A slots;
    # every sampled index for O and every per-example label and mode stays identical.
    avail=np.flatnonzero(np.isin(y[aug//n],y[cats=='S']))
    total=round(epochs*STEPS*BATCH/6)
    assert len(avail)>=total
    # Spread replacements evenly across epochs; rounding preserves 1/6 on average.
    for e in range(epochs):
        start=e*STEPS*16; end=start+STEPS*16
        ep=avail[(avail>=start)&(avail<end)]
        num=round((e+1)*STEPS*BATCH/6)-round(e*STEPS*BATCH/6)
        chosen=rng.choice(ep,num,replace=False)
        for label in np.unique(y[aug[chosen]//n]):
            dst=chosen[y[aug[chosen]//n]==label]
            pool=np.flatnonzero((cats=='S')&(y==label))
            w=weights[pool]; assert (w>0).all()
            replacement[dst]=rng.choice(pool,len(dst),p=w/w.sum())*n+aug[dst]%n
    assert np.count_nonzero(cats[replacement//n]=='S')==total
    def batches(g):return np.concatenate([real.reshape(-1,16),g.reshape(-1,16)],1)
    left,right=batches(aug),batches(replacement)
    order=np.argsort(rng.random(left.shape),axis=1)
    left=np.take_along_axis(left,order,axis=1);right=np.take_along_axis(right,order,axis=1)
    assert np.array_equal(y[left//n],y[right//n])
    assert np.array_equal(left%n,right%n)
    assert np.array_equal(left[cats[left//n]=='O'],right[cats[right//n]=='O'])
    return {k:p.reshape(epochs,STEPS,BATCH) for k,p in zip(ARMS,(left,right))}

def pct(metric):return 100*metric
def stats(v):
    return {'overall':v['accuracy'],'fir_iir':v['fir_iir_accuracy'],'macro_f1':v['macro_f1'],
            **{m:v['by_mode'][m]['accuracy'] for m in MODES},
            'saturations':{m:v['by_mode'][m]['counters'].get('membrane_saturations',0) for m in MODES}}

def run(args,d,ck,p,arm):
    out=args.out/arm;out.mkdir(parents=True,exist_ok=True)
    with FileLock(out/'.lock',timeout=0):
        c=ck['config']; dev=torch.device(args.device)
        rate=float(ck['nn_rate_hz'])  # preserve deployed LIF decay; don't recompute from new mix
        cache=Cache(d,dev,384)
        ds=cache.get('mixed','train',c); val={k:DataLoader(cache.get(k,'validation',c),batch_size=96) for k in MODES}
        net=FixedQat(c,d.window_size,rate,len(d.classes)).to(dev)
        net.load_state_dict(ck['state_dict'])
        opt=torch.optim.Adam(net.parameters(),lr=args.lr,weight_decay=c['weight_decay'])
        p_hash=hashlib.sha256(p.tobytes()).hexdigest()
        key={'fingerprints':d.fingerprints,'baseline':fingerprint(args.baseline),'seed':args.seed,
             'epochs':args.epochs,'lr':args.lr,'arm':arm,'schedule_sha256':p_hash,
             'script_sha256':fingerprint(Path(__file__))}
        cats=d.categories[d.splits=='train'];n=len(d.modes)
        def epoch_path(e):return out/f'epoch_{e:03}.pt'
        def checkpoint(e,h):
            atomic(epoch_path(e),{'schema':'snn_v3_qat','profile':PROFILE,'key':key,'arm':arm,'epoch':e,
               'qat_epoch':e,'training_phase':'qat','config':c,'state_dict':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
               'optimizer':opt.state_dict(),'window_size':d.window_size,'classes':d.classes,'nn_rate_hz':rate,
               'fingerprints':d.fingerprints,'history':h,'validation':h[-1]})
        exists=sorted(out.glob('epoch_*.pt'))
        if exists:
            prior=torch.load(exists[-1],weights_only=True,map_location=dev)
            if prior['key']!=key:raise ValueError('Resume settings differ; choose a fresh --out.')
            net.load_state_dict(prior['state_dict']);opt.load_state_dict(prior['optimizer'])
            h=prior['history']
        else:
            v=validate(net,val,d.classes,dev)
            fixed=replay(net.eval(),d,compare_float=False)
            h=[{'epoch':0,'validation_loss':v['loss'],'train_loss':None,**stats(fixed)}]
            assert [round(fixed['by_mode'][m]['accuracy']*299) for m in MODES]==[294,287,283]
            checkpoint(0,h);save(out/'history.json',h)
        for e in range(len(h),args.epochs+1):
            t=time.monotonic();seed(args.seed+e)
            tr=epoch_pass(net,DataLoader(ds,batch_sampler=p[e-1].tolist()),d.classes,dev,opt)
            v=validate(net,val,d.classes,dev)
            fixed=replay(net.eval(),d,compare_float=False)
            h.append({'epoch':e,'validation_loss':v['loss'],'train_loss':tr['loss'],**stats(fixed)})
            checkpoint(e,h);save(out/'history.json',h)
            print(f'{arm} e{e:02}/{args.epochs}: integer overall={pct(h[-1]["overall"]):.2f}%, FIR/IIR={pct(h[-1]["fir_iir"]):.2f}%  ({time.monotonic()-t:.1f}s)',flush=True)
        used=p.reshape(-1)//n
        save(out/'history.json',h)
        save(out/'done.json',{'arm':arm,'epochs':args.epochs,
             'draws':{k:int(np.count_nonzero(cats[used]==k)) for k in 'OAS'},
             'unique_recordings_seen':{k:int(len(np.unique(used[cats[used]==k]))) for k in 'OAS'}})

def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    h={a:read(out/a/'history.json') for a in ARMS}
    colors={'oa':'#216eaa','oas':'#ae4f17'}
    fig,ax=plt.subplots(2,2,figsize=(11,6.8),sharex=True,layout='constrained')
    for k,title in zip(['fir_iir','overall','macro_f1','validation_loss'],
                       ['FIR + IIR accuracy','All 3 preprocessing modes','Macro F1 (all modes)','Validation loss']):
        a=ax.flat[['fir_iir','overall','macro_f1','validation_loss'].index(k)]
        for arm,ls in zip(ARMS,('-', '--')):
            x=[r['epoch'] for r in h[arm]]; y=[r[k]*(1 if k=='validation_loss' else 100) for r in h[arm]]
            a.plot(x,y,ls,label=NAMES[arm],color=colors[arm],lw=1.8,marker='o',ms=2.8)
        a.set_title(title);a.grid(alpha=.22);a.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=9))
        a.set_ylabel('Cross-entropy' if k=='validation_loss' else '%')
        a.axvline(0,color='#737373',ls=':',lw=1)
    for a in ax[-1]:a.set_xlabel('Fine-tuning epoch (0 = deployed checkpoint)')
    ax[0,0].legend(loc='best',fontsize=8)
    fig.suptitle('v3-0002 | v2 training data comparison on 299 real validation recordings',fontsize=14)
    for ext in ('png','svg'):fig.savefig(out/f'validation_curves.{ext}',dpi=180)
    plt.close(fig)
    with (out/'comparison.csv').open('w',newline='') as f:
        keys=['epoch','fir_iir','overall','FIR','IIR','unfiltered','macro_f1','train_loss','validation_loss']
        w=csv.writer(f);w.writerow(['arm',*keys])
        for arm in ARMS:
            for r in h[arm]:w.writerow([arm,*(r[k] for k in keys)])
    summary={}
    for arm,q in h.items():
        rows=q[1:] or q
        summary[arm]={'epoch0':q[0],'best_fir_iir':max(rows,key=lambda r:(r['fir_iir'],r['overall'],-r['epoch'])),
                      'best_overall':max(rows,key=lambda r:(r['overall'],r['fir_iir'],-r['epoch'])),
                      'lowest_loss':min(rows,key=lambda r:r['validation_loss']),'last':q[-1]}
    save(out/'summary.json',summary)

def select(out,arm,e):
    if e<0:raise ValueError('Epoch must be nonnegative.')
    p=out/arm/f'epoch_{e:03}.pt'
    ck=torch.load(p,map_location='cpu',weights_only=True)
    assert ck['arm']==arm and ck['epoch']==e
    dest=out/'selected';dest.mkdir(exist_ok=True)
    name=dest/f'{arm}_epoch_{e:03}.pt'
    clean={k:v for k,v in ck.items() if k not in ('optimizer','history')}
    atomic(name,clean);save(name.with_suffix('.json'),ck['validation'])
    print(name,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('snn_v2_pair_results'))
    s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('train')
    a.add_argument('--dataset',type=Path,default=DATA)
    a.add_argument('--baseline',type=Path,default=BASE)
    a.add_argument('--arm',choices=['both',*ARMS],default='both')
    a.add_argument('--epochs',type=int,default=30)
    a.add_argument('--lr',type=float,default=1e-5)
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--threads',type=int,default=4)
    a.add_argument('--device',default='cpu')
    s.add_parser('plot')
    f=s.add_parser('select');f.add_argument('--arm',required=True,choices=ARMS);f.add_argument('--epoch',required=True,type=int)
    args=p.parse_args()
    if args.command=='plot':return plot(args.out)
    if args.command=='select':return select(args.out,args.arm,args.epoch)
    if args.epochs<1 or not 0<args.lr<=1e-3:p.error('Positive epochs and lr in (0, 0.001] required.')
    torch.set_num_threads(args.threads)
    d,ck=load(args.dataset,args.baseline); plan=plans(d,args.epochs,args.seed)
    for arm in ARMS if args.arm=='both' else (args.arm,):run(args,d,ck,plan[arm],arm)
    if args.arm=='both':plot(args.out)

if __name__=='__main__':main()
