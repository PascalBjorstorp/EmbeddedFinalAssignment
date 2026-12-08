#!/usr/bin/env python3
"""Deterministic, resumable V3 ablations on completed joint-search finalists."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, copy, csv, hashlib, json, math, random, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
import yaml
from filelock import FileLock
from torch.utils.data import DataLoader, TensorDataset
from torch.nn import functional as F
from v3_models import SNN

MODES=('FIR','IIR','unfiltered')
HERE=Path(__file__).resolve().parent


def read(p): return json.loads(p.read_text())
def save(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n'); tmp.replace(p)
def atomic(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); torch.save(x,tmp); tmp.replace(p)
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')
    if torch.cuda.is_available(): torch.backends.cudnn.allow_tf32=False


def base_config(old, seed_value):
    if old['readout']!='integrator': raise ValueError('Select integrator baselines for this experiment')
    if not old.get('layers'): raise ValueError('Expected joint-search layer configuration')
    c=copy.deepcopy(old)
    c.update(encoding='accumulator',surrogate_slope=10.,batch_norm=False,
             decay_mode='per_layer' if c['learnable_decay'] else 'fixed',
             threshold_mode='per_layer' if c['learnable_threshold'] else 'fixed',seed=seed_value)
    for layer in c['layers']:
        n=layer.get('neuron',{})
        if 'learnable_decay' in n: n['decay_mode']='per_layer' if n['learnable_decay'] else 'fixed'
        if 'learnable_threshold' in n: n['threshold_mode']='per_layer' if n['learnable_threshold'] else 'fixed'
    return c


def plan_for(cfg, parents, dataset):
    result=[]
    for parent,old in parents:
        for s in cfg['seeds']:
            base=base_config(old,s)
            seen=set()
            for variant,changes in cfg['variants'].items():
                c={**copy.deepcopy(base),**changes}
                # Explicit mode/slope variants apply to every physical LIF.
                for block in c['layers']:
                    for k in ('decay_mode','threshold_mode','surrogate_slope'):
                        if k in changes: block.get('neuron',{}).pop(k,None)
                key=digest(c)
                if key in seen: continue
                seen.add(key)
                cost=SNN(c,dataset.window_size,dataset.rate,len(dataset.classes)).complexity()
                if cost['parameters']>cfg['max_parameters']:
                    if variant=='baseline': raise ValueError(f'{parent} baseline exceeds cap; increase cap or select another parent')
                    print(f'Skip {parent}/{variant}: {cost["parameters"]} parameters',flush=True); continue
                result.append({'id':f'v3-{len(result):04d}','parent':parent,'variant':variant,'config':c,'cost':cost})
    if not result: raise ValueError('Empty experiment plan')
    return result


class Cache:
    def __init__(self,dataset,device,mb):
        self.dataset=dataset; self.device=device; self.limit=int(mb*1024**2); self.items=OrderedDict(); self.bytes=0
    def get(self,mode,split,c):
        from encoding import encode
        key=(mode,split,c['encoding'],c['steps_per_sample'],c['rate_scale'] if c['encoding']=='accumulator' else None)
        if key in self.items:
            self.items.move_to_end(key); return self.items[key][0]
        x,y=self.dataset.load(mode,split,final=split=='test'); q=torch.from_numpy(x)
        steps=c['steps_per_sample']
        if c['encoding']=='direct':
            # Keep compact int16 data in RAM; convert to normalized current per batch.
            values=q.repeat_interleave(steps,dim=1)
        else:
            values=torch.cat([encode(part.to(self.device),c['rate_scale'],steps).cpu() for part in q.split(128)])
        data=TensorDataset(values,torch.from_numpy(y).long()); size=sum(t.numel()*t.element_size() for t in data.tensors)
        if size<=self.limit:
            while self.bytes+size>self.limit: self.bytes-=self.items.popitem(last=False)[1][1]
            self.items[key]=(data,size); self.bytes+=size
        return data


def batches(data,dataset,c,runtime,device,epoch=None):
    workers=runtime['workers']; opts={'num_workers':workers,'pin_memory':device.type=='cuda','persistent_workers':workers>0}
    gen=torch.Generator().manual_seed(c['seed']+(epoch or 0))
    if epoch is not None and getattr(dataset,'mixture',None) is not None:
        from source_sampler import SourceBatchSampler
        sources=np.repeat(dataset.categories[dataset.splits=='train'],len(dataset.modes))
        if len(sources)!=len(data): raise ValueError('O/A/S metadata length mismatch')
        sampler=SourceBatchSampler(sources,dataset.mixture['fractions'],c['batch_size'],int(dataset.mixture['steps_per_epoch']),c['seed']+epoch)
        return DataLoader(data,batch_sampler=sampler,generator=gen,**opts),sampler
    return DataLoader(data,batch_size=c['batch_size'],shuffle=epoch is not None,generator=gen,**opts),None


def metrics(matrix,classes):
    support=matrix.sum(1); pred=matrix.sum(0); tp=matrix.diagonal(); f1=2*tp/np.maximum(support+pred,1)
    return {'macro_f1':float(f1.mean()),'accuracy':float(tp.sum()/matrix.sum()),'confusion_matrix':matrix.tolist(),
            'per_class_f1':dict(zip(classes,f1.tolist()))}


def epoch_pass(model,loader,classes,device,optimizer=None,clip=1.):
    training=optimizer is not None; model.train(training); c=model.config
    n=0; losses=torch.zeros((),device=device); cm=torch.zeros(len(classes)**2,dtype=torch.long,device=device)
    hidden_sums=torch.zeros(len(model.specs),device=device); input_sum=torch.zeros((),device=device)
    alive=[torch.zeros(s.outgoing,dtype=torch.bool,device=device) for s in model.specs]
    with torch.set_grad_enabled(training):
        for x,y in loader:
            x=x.to(device,dtype=torch.float32,non_blocking=True); y=y.to(device,non_blocking=True)
            if c['encoding']=='direct': x=x/4096.
            if training: optimizer.zero_grad(set_to_none=True)
            logits,hidden=model(x); loss=F.cross_entropy(logits,y)
            if training:
                objective=loss+c['spike_regularization']*torch.stack([z.mean() for z in hidden]).mean()
                objective.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True); optimizer.step()
            losses+=loss.detach()*len(y); cm+=torch.bincount(y*len(classes)+logits.argmax(1),minlength=cm.numel()); n+=len(y)
            if not training:
                hidden_sums+=torch.stack([z.sum() for z in hidden]);
                for i,z in enumerate(hidden): alive[i]|=z.bool().any(dim=(0,1))
                if c['encoding']=='accumulator': input_sum+=x.sum()
    r=metrics(cm.reshape(len(classes),-1).cpu().numpy(),classes); r['loss']=float(losses.cpu())/n
    if not math.isfinite(r['loss']): raise FloatingPointError('Nonfinite loss')
    if not training:
        r.update(hidden_spikes_per_window=(hidden_sums/n).cpu().tolist(),dead_neurons=[int((~a).sum().cpu()) for a in alive],input_spikes_per_window=float(input_sum.cpu())/n if c['encoding']=='accumulator' else None)
    return r


def validate(model,loaders,classes,device):
    by={mode:epoch_pass(model,loader,classes,device) for mode,loader in loaders.items()}
    f=[r['macro_f1'] for r in by.values()]
    return {'macro_f1':float(np.mean(f)),'worst_macro_f1':min(f),'loss':float(np.mean([r['loss'] for r in by.values()])), 'by_mode':by,
            'hidden_spikes_per_window':np.mean([r['hidden_spikes_per_window'] for r in by.values()],axis=0).tolist()}


def snapshot(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def score(v): return (v['macro_f1'],v['worst_macro_f1'],-v['loss'])


def run_stage(item,dataset,cache,device,runtime,folder,stage,start,end):
    c=item['config']; seed(c['seed']); model=SNN(c,dataset.window_size,dataset.rate,len(dataset.classes)).to(device)
    optim=(torch.optim.Adam if c['optimizer']=='Adam' else torch.optim.AdamW)(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='max',factor=.5,patience=2) if runtime['scheduler'] else None
    train=cache.get('mixed','train',c); val={m:batches(cache.get(m,'validation',c),dataset,c,runtime,device)[0] for m in MODES}
    path=folder/'latest.pt'; history=[]; best=None; best_state=None
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['config']!=c or saved['fingerprints']!=dataset.fingerprints: raise ValueError('Checkpoint mismatch')
        model.load_state_dict(saved['model']); optim.load_state_dict(saved['optimizer']); history=saved['history']
        if sched: sched.load_state_dict(saved['scheduler'])
        if saved['stage']==stage: best=saved['best']; best_state=saved['best_state']
    if not start<=len(history)<=end: raise ValueError('Unexpected saved epoch')
    for e in range(len(history)+1,end+1):
        t=time.monotonic(); seed(c['seed']+e); loader,sampler=batches(train,dataset,c,runtime,device,e)
        tr=epoch_pass(model,loader,dataset.classes,device,optim,runtime['grad_clip']); v=validate(model,val,dataset.classes,device)
        row={'epoch':e,'train':tr,'validation':v,'seconds':time.monotonic()-t,'learning_rate':optim.param_groups[0]['lr'], 'source_draws':None if sampler is None else sampler.audit()}; history.append(row)
        if best is None or score(v)>score(best['validation']): best=row; best_state=snapshot(model)
        if sched: sched.step(v['macro_f1'])
        atomic(path,{'stage':stage,'config':c,'fingerprints':dataset.fingerprints,'history':history,'best':best,'best_state':best_state,'model':snapshot(model),'optimizer':optim.state_dict(),'scheduler':sched.state_dict() if sched else None})
        save(folder/'history.json',history)
        print(f'  epoch {e:02d}/{end} train {tr["macro_f1"]:.4f} mean {v["macro_f1"]:.4f} worst {v["worst_macro_f1"]:.4f} ({row["seconds"]:.1f}s)',flush=True)
    if best is None: raise RuntimeError('No best epoch in stage')
    model.load_state_dict(best_state)
    checkpoint={'schema':'snn_v3','config':c,'state_dict':best_state,'classes':list(dataset.classes),'window_size':dataset.window_size,'nn_rate_hz':dataset.rate,'fingerprints':dataset.fingerprints,'best_epoch':best['epoch'],'validation':best['validation'],'neuron_constants':model.neuron_constants()}
    atomic(folder/f'stage{stage}_best.pt',checkpoint); atomic(folder/'best.pt',checkpoint)
    return {**item,'stage':stage,'status':'complete','best_epoch':best['epoch'],'epochs_completed':len(history),'train':best['train'],'validation':best['validation'],'neuron_constants':model.neuron_constants()}


def rank(r): return (-r['validation']['macro_f1'],-r['validation']['worst_macro_f1'],r['cost']['parameters'],r['id'])
def table(path,rows):
    cols=['id','parent','variant','seed','parameters','best_epoch','epochs_completed','mean_f1','worst_f1','FIR_f1','IIR_f1','unfiltered_f1','train_f1','hidden_spikes_per_window','dense_macs_per_window','binary_weight_slots_per_window','membrane_updates_per_window']
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for r in sorted(rows,key=rank):
            v=r['validation']; w.writerow({'id':r['id'],'parent':r['parent'],'variant':r['variant'],'seed':r['config']['seed'], 'parameters':r['cost']['parameters'],'best_epoch':r['best_epoch'],'epochs_completed':r['epochs_completed'],'mean_f1':v['macro_f1'],'worst_f1':v['worst_macro_f1'],**{m+'_f1':v['by_mode'][m]['macro_f1'] for m in MODES},'train_f1':r['train']['macro_f1'],'hidden_spikes_per_window':json.dumps(v['hidden_spikes_per_window']),**{k:r['cost'][k] for k in cols[-3:]}})
    tmp.replace(path)


def parent_configs(path,ids,top):
    if ids is None:
        selection=read(path/'selection.json'); decisions=read(path/'decisions.json')
        if '3' not in decisions: raise ValueError('Complete the parent sweep or explicitly provide --baseline-ids')
        ids=selection['finalists'][:top]
    if not ids: raise ValueError('No baselines selected')
    if len(set(ids))!=len(ids) or any(Path(x).name!=x for x in ids): raise ValueError('Invalid baseline IDs')
    return [(x,read(path/'trials'/x/'config.json')) for x in ids]


def main():
    from dataset import Dataset, DEFAULT_DATASET
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,default=HERE/'configs/v3_sweep.yaml'); p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET); p.add_argument('--splits',type=Path); p.add_argument('--baseline-results',type=Path,default=HERE/'results/joint-mixed-v2'); p.add_argument('--baseline-ids',nargs='+'); p.add_argument('--results',type=Path); p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto'); p.add_argument('--resume',action='store_true'); p.add_argument('--plan-only',action='store_true'); p.add_argument('--allow-dataset-change',action='store_true'); a=p.parse_args()
    cfg=yaml.safe_load(a.config.read_text()); epochs=cfg['stages']['epochs']; runtime=cfg['training']
    if not epochs or len(epochs) not in (1,3) or epochs!=sorted(set(epochs)) or min(epochs)<1: p.error('Use one fixed epoch budget or three increasing cumulative stages')
    if len(epochs)==3 and (not 0<=cfg['stages']['min_f1']<=1 or min(cfg['stages']['stage1_max'],cfg['stages']['finalists'])<1): p.error('Invalid promotion settings')
    if runtime.get('class_weighting',False): p.error('V3 intentionally uses unweighted loss for matched ablations')
    torch.set_num_threads(runtime['cpu_threads']); device=torch.device('cuda' if a.device=='cuda' or (a.device=='auto' and torch.cuda.is_available()) else 'cpu')
    if device.type=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    dataset=Dataset(a.dataset,a.splits); out=(a.results or Path(cfg['results'])).resolve()
    code={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('v3_models.py','v3_sweep.py','dataset.py','encoding.py','source_sampler.py') if (HERE/n).exists()}
    sig=digest({'config':cfg,'dataset':dataset.fingerprints,'code':code})
    def new_plan():
        parent=read(a.baseline_results/'experiment.json')
        if parent['dataset']!=dataset.fingerprints and not a.allow_dataset_change: raise ValueError('Parent dataset fingerprint differs. Use original dataset or explicitly pass --allow-dataset-change to retrain matched baselines on a different export.')
        return plan_for(cfg,parent_configs(a.baseline_results,a.baseline_ids,cfg['top_baselines']),dataset)
    if a.plan_only:
        plan=new_plan(); print(json.dumps(plan,indent=2)); print(f'{len(plan)} valid candidates'); return
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(out/'.v3.lock',timeout=0):
        manifest=out/'experiment.json'
        if a.resume:
            exp=read(manifest)
            if exp['signature']!=sig: p.error('Config/dataset/code changed; use a new results directory')
            plan=exp['plan']
        else:
            if manifest.exists() or any((out/'trials').glob('*')): p.error('Existing experiment; use --resume or new --results')
            plan=new_plan(); save(manifest,{'signature':sig,'config':cfg,'dataset':dataset.fingerprints,'dataset_audit':dataset.audit,'plan':plan,'code':code,'parent_results':str(a.baseline_results.resolve())})
        cache=Cache(dataset,device,runtime['cache_mb']); mapping={x['id']:x for x in plan}; ids=list(mapping); decisions_path=out/'decisions.json'; decisions=read(decisions_path) if decisions_path.exists() else {}
        print(f'V3: {len(ids)} candidates, {device}, output {out}',flush=True)
        try:
            for stage,end in enumerate(epochs,1):
                if str(stage) in decisions: continue
                eligible=ids if stage==1 else decisions[str(stage-1)]; rows=[]; failures=[]
                for i,id in enumerate(eligible,1):
                    item=mapping[id]; folder=out/'trials'/id; folder.mkdir(parents=True,exist_ok=True); result=folder/f'stage{stage}.json'
                    if result.exists(): r=read(result)
                    else:
                        save(folder/'config.json',item['config']); print(f'Stage {stage} {i}/{len(eligible)} {id} {item["parent"]}/{item["variant"]}',flush=True)
                        try: r=run_stage(item,dataset,cache,device,runtime,folder,stage,epochs[stage-2] if stage>1 else 0,end)
                        except (torch.cuda.OutOfMemoryError,FloatingPointError) as e:
                            r={**item,'stage':stage,'status':'failed','error':str(e)}
                            if device.type=='cuda': torch.cuda.empty_cache()
                        save(result,r)
                    if r['status']=='complete': rows.append(r)
                    else: failures.append(r)
                    table(out/f'stage{stage}_leaderboard.csv',rows); save(out/f'stage{stage}_failures.json',failures)
                ranked=sorted(rows,key=rank)
                if len(epochs)==3 and stage==1: ranked=[r for r in ranked if r['validation']['macro_f1']>cfg['stages']['min_f1']][:cfg['stages']['stage1_max']]
                elif len(epochs)==3 and stage==2: ranked=ranked[:cfg['stages']['finalists']]
                if stage==len(epochs):
                    table(out/'leaderboard.csv',ranked); save(out/'selection.json',{'finalists':[r['id'] for r in ranked],'best_macro_f1':ranked[0]['id'] if ranked else None})
                decisions[str(stage)]=[r['id'] for r in ranked]; save(decisions_path,decisions)
                print(f'Stage {stage} complete; {len(ranked)} retained',flush=True)
        except KeyboardInterrupt:
            print('Paused. Use the same command with --resume. Last committed epoch retained.',flush=True)

if __name__=='__main__': main()
