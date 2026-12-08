#!/usr/bin/env python3
"""Three-rung joint architecture search. Run from repository root."""
import argparse
import json
import random
import time
import traceback
from pathlib import Path
import torch
import yaml
from filelock import FileLock
from dataset import DEFAULT_DATASET, Dataset
from encoding import EncodingCache
from models import SNN, JOINT_TYPES
from metrics import complexity
from train import device_for, save_json
from results import digest, write_csv, flatten_trial
from staged_train import run_stage
from joint_dashboard import Dashboard

DEFINITION=1

def read(path): return json.loads(path.read_text())

def candidate_plan(cfg,dataset,n):
    rng=random.Random(cfg['sampler_seed']); arch=cfg['architecture']; space=cfg['space']
    configs=[]; seen=set(); attempts=0
    def accept(c):
        nonlocal attempts
        attempts+=1
        key=digest(c)
        if key in seen: return
        model=SNN(c,dataset.window_size,dataset.rate,len(dataset.classes))
        cost=complexity(model)
        if cfg['min_parameters']<=cost['parameters']<=cfg['max_parameters']:
            seen.add(key); configs.append({'id':f'joint-{len(configs):04d}','config':c,'cost':cost})
    # Known useful regimes, resized to fit cap. These are deliberately a small fraction of plan.
    base={k:v[0] for k,v in space.items()}
    base.update(mode='mixed',seed=cfg['training_seed'],family='joint',classifier_width=0,
                rate_scale=6,steps_per_sample=2,tau_ms=20,threshold=1.5,reset='zero',learnable_decay=False,
                learnable_threshold=True,readout='membrane_sum',learning_rate=.003,batch_size=32,
                weight_decay=1e-5,dropout=0.,optimizer='Adam',spike_regularization=1e-4)
    def layer(kind,width=32,k=7):
        d={'type':kind}
        if kind!='depthwise': d['width']=width
        if kind in ('conv','depthwise','separable','separable_spike'): d.update(kernel=k,dilation=1,stride=1)
        if kind in ('depthwise','separable','separable_spike'): d['multiplier']=1
        return d
    # Exact S1-A recipe (85.43% validation F1 at 8 epochs), evaluated anew at 5.
    known={**base,'steps_per_sample':2,'layers':[layer('conv')]}
    if ('conv' in arch['types'] and 1 in arch['depth'] and 32 in arch['widths']
            and 7 in arch['kernel'] and 1 in arch['dilation'] and 1 in arch['stride']
            and all(known[k] in choices for k,choices in space.items())):
        accept(known)
    seeds=[('conv',),('conv','conv'),('conv','pointwise'),('conv','separable'),('separable','separable'),
           ('conv','separable_spike'),('depthwise','pointwise'),('pointwise','pointwise'),('conv','recurrent'),('recurrent',)]
    # Mix known high-capacity dynamics and more excitable deeper regimes.
    for s in seeds:
        if len(configs)>=n: break
        if any(t not in arch['types'] for t in s) or len(s) not in arch['depth']: continue
        for regime in ({}, {'threshold':.5,'tau_ms':80,'steps_per_sample':2,'rate_scale':3,'readout':'integrator'}):
            if len(configs)>=n: break
            c={**base,**regime,'layers':[layer(t) for t in s]}
            # Respect user-customized YAML ranges, including seeded anchors.
            if any(c[k] not in choices for k,choices in space.items()): continue
            if 32 not in arch['widths'] or 7 not in arch['kernel'] or 1 not in arch['dilation'] or 1 not in arch['stride'] or 1 not in arch['multiplier']: continue
            accept(c)
    # Stratify initial block type & depth; randomize all other interacting settings.
    cells=[(t,d) for t in arch['types'] for d in arch['depth']]; rng.shuffle(cells)
    cursor=0
    while len(configs)<n:
        if attempts>max(1000,n*200): raise ValueError('Unable to generate enough distinct valid configurations; widen search ranges.')
        first,depth=cells[cursor%len(cells)]; cursor+=1
        c={k:rng.choice(v) for k,v in space.items()}; c.update(mode='mixed',family='joint',seed=cfg['training_seed'],classifier_width=0)
        layers=[]; specific=rng.random()<arch['layer_specific_probability']
        for i in range(depth):
            t=first if i==0 else rng.choice(arch['types']); d={'type':t}
            if t!='depthwise': d['width']=rng.choice(arch['widths'])
            if t in ('conv','depthwise','separable','separable_spike'):
                for k in ('kernel','dilation','stride'): d[k]=rng.choice(arch[k])
            if t in ('depthwise','separable','separable_spike'): d['multiplier']=rng.choice(arch['multiplier'])
            if specific: d['neuron']={k:rng.choice(space[k]) for k in ('tau_ms','threshold')}
            layers.append(d)
        c['layers']=layers
        if specific: c['output_neuron']={k:rng.choice(space[k]) for k in ('tau_ms','threshold')}
        accept(c)
    return configs


def rank(row):
    v=row['validation']; return (-v['macro_f1'],-v['worst_macro_f1'],row['complexity']['parameters'],row['id'])


def stage_records(out,ids,stage):
    result=[]
    for i in ids:
        p=out/'trials'/i/f'stage{stage}.json'
        if p.exists(): result.append(read(p))
    return result


def table_row(row):
    # Legacy CSV schema for metric-bearing runs, plus explicit stage/status fields.
    if 'validation' in row: data=flatten_trial(row)
    else: data={'id':row['id'],'status':row['status'],'error':row.get('error')}
    data.update(stage=row['stage'],architecture=' → '.join(x['type'] for x in row['config']['layers']),layers=json.dumps(row['config']['layers']))
    return data


def export_csv(path,rows):
    if rows:
        write_csv(path,rows)
    else:
        tmp=path.with_suffix('.csv.tmp'); tmp.write_text('id,status,stage,architecture,validation_macro_f1,validation_worst_macro_f1,parameters\n'); tmp.replace(path)

def tables(out,plan,decisions):
    latest={}; finals=[]
    for item in plan:
        id=item['id']; records=[out/'trials'/id/f'stage{s}.json' for s in (1,2,3)]
        rows=[read(p) for p in records if p.exists()]
        if not rows: continue
        row=rows[-1]; s=row['stage']; decision=decisions.get(str(s))
        if row['status']!='failed':
            row['status']='complete' if s==3 else ('promoted' if id in decision else 'eliminated') if decision is not None else 'screened'
        latest[id]=row
        save_json(out/'trials'/id/'result.json',row)
        if s==3 and row['status']=='complete': finals.append(row)
    ranked=sorted(finals,key=rank)
    export_csv(out/'trials.csv',[table_row(r) for r in latest.values()])
    for s in (1,2,3):
        rows=sorted((r for r in stage_records(out,[i['id'] for i in plan],s) if 'validation' in r),key=rank)
        export_csv(out/f'stage{s}_leaderboard.csv',[table_row(r) for r in rows])
    export_csv(out/'leaderboard.csv',[table_row(r) for r in ranked])
    def objective(r):
        c=r['complexity']; v=r['validation']; return (-v['macro_f1'],-v['worst_macro_f1'],c['parameters'],c['clock_driven_ops_per_window'],c['persistent_state_bytes']+c['weight_bytes_int16'])
    front=[r for r in ranked if not any(all(a<=b for a,b in zip(objective(o),objective(r))) and objective(o)!=objective(r) for o in ranked)]
    export_csv(out/'pareto_front.csv',[table_row(r) for r in front])
    save_json(out/'selection.json',{'finalists':[r['id'] for r in ranked],'pareto_candidates':[r['id'] for r in front],'best_macro_f1':ranked[0]['id'] if ranked else None})


def compact(history):
    return [{'epoch':r['epoch'],'mean':r['validation']['macro_f1'],'worst':r['validation']['worst_macro_f1'],
             'train':r['train']['macro_f1'],'loss':r['validation']['loss'],'seconds':r['seconds'],
             'modes':{k:v['macro_f1'] for k,v in r['validation']['by_mode'].items()},
             'spikes':r['validation']['activity']['hidden_spikes_per_window']} for r in history]


def execute(args,cfg,dataset,out,manifest):
    plan=manifest['plan']; mapping={p['id']:p for p in plan}; ids=list(mapping)
    epochs=cfg['stages']['epochs']; minimum=cfg['stages']['min_f1']; finalists=cfg['stages']['finalists']
    runtime=cfg['training']; device=device_for(args.device); torch.set_num_threads(runtime['cpu_threads'])
    cache=EncodingCache(dataset,device,runtime['cache_mb']); decisions={}
    state_path=out/'decisions.json'
    if state_path.exists(): decisions=read(state_path)
    ui=Dashboard(out,enabled=not args.no_ui,port=args.port)
    started=time.monotonic(); current={}; stage=1; eligible=ids; done=[]; earlier_actual=0; earlier_resolved=0
    def publish(message,history=None,cost=None):
        if history is not None: current['history']=compact(history)
        if cost is not None: current['cost']=cost
        completed=[r for r in done if 'validation' in r]
        leaders=[{'id':r['id'],'mean':r['validation']['macro_f1'],'worst':r['validation']['worst_macro_f1'],'parameters':r['complexity']['parameters'],
                  'layers':[x['type'] for x in r['config']['layers']],'epoch':r['best_epoch']} for r in sorted(completed,key=rank)[:5]]
        # Exact completed work; upper bound shrinks as promotion decisions become known.
        actual=earlier_actual
        stage2_count = len(decisions.get(
            '1', ids[:cfg['stages']['stage1_max']]
        ))
        stage3_count=len(decisions.get('2',range(min(stage2_count,finalists))))
        max_budget=len(ids)*epochs[0]+stage2_count*(epochs[1]-epochs[0])+stage3_count*(epochs[2]-epochs[1])
        delta=epochs[stage-1]-(epochs[stage-2] if stage>1 else 0)
        partial=max(0,len(current.get('history',[]))-(epochs[stage-2] if stage>1 else 0)) if current.get('id') not in {r['id'] for r in done} else 0
        actual+=sum(delta if r['status']!='failed' else r.get('epochs_in_stage',0) for r in done)+partial
        stage_slots=len(eligible)*delta; resolved=len(done)*delta+partial
        # All earlier rungs finished; later survivor counts unknown until promotion.
        ui.update({'message':message,'stage':stage,'stage_total':len(eligible),'stage_done':len(done),'epoch_target':epochs[stage-1],
                   'stage_progress':resolved/max(stage_slots,1) if stage_slots else 1.,'actual_epochs':actual,'max_epoch_budget':max_budget,'resolved_epoch_slots':earlier_resolved+resolved,
                   'budget_final':str(2) in decisions,'initial_candidates':len(ids),'decisions':{k:len(v) for k,v in decisions.items()},
                   'elapsed_seconds':time.monotonic()-started,'device':str(device),'top':leaders,'current':current,
                   'stage_labels':[f"Top {cfg['stages']['stage1_max']} · >{minimum:.0%}",f'Rank · top {finalists}',f'Final · {epochs[2]} epochs']})
    try:
        for stage in (1,2,3):
            eligible=ids if stage==1 else decisions[str(stage-1)]
            done=stage_records(out,eligible,stage); current={}
            earlier_resolved=sum(len(ids if s==1 else decisions[str(s-1)])*(epochs[s-1]-(epochs[s-2] if s>1 else 0)) for s in range(1,stage))
            earlier_actual=sum((epochs[s-1]-(epochs[s-2] if s>1 else 0)) if r['status']!='failed' else r.get('epochs_in_stage',0) for s in range(1,stage) for r in stage_records(out,ids if s==1 else decisions[str(s-1)],s))
            publish('Preparing stage')
            if str(stage) in decisions: continue
            done_ids={r['id'] for r in done}
            for id in eligible:
                if id in done_ids: continue
                item=mapping[id]; directory=out/'trials'/id; directory.mkdir(parents=True,exist_ok=True)
                save_json(directory/'config.json',item['config'])
                current={'id':id,'config':item['config'],'cost':item['cost'],'history':[]}
                publish('Training '+id); print(f'Stage {stage}: {id} ({len(done)+1}/{len(eligible)})',flush=True)
                try:
                    row=run_stage(item['config'],dataset,cache,device,runtime,directory,stage,epochs[stage-2] if stage>1 else 0,epochs[stage-1],
                                  lambda h,c:publish('Training '+id,h,c))
                    row['status']='complete' if stage==3 else 'screened'
                except KeyboardInterrupt: raise
                except (torch.cuda.OutOfMemoryError,FloatingPointError) as exc:
                    (directory/f'stage{stage}_error.txt').write_text(traceback.format_exc())
                    row={'id':id,'stage':stage,'config':item['config'],'status':'failed','error':str(exc),
                         'epochs_in_stage':max(0,len(current['history'])-(epochs[stage-2] if stage>1 else 0))}
                    if device.type=='cuda': torch.cuda.empty_cache()
                # Unexpected errors stop rather than silently marking every trial failed.
                save_json(directory/f'stage{stage}.json',row); done.append(row)
                save_json(directory/'result.json',row)
                write_csv(out/f'stage{stage}_leaderboard.csv',[table_row(r) for r in sorted((r for r in done if 'validation' in r),key=rank)])
                publish('Finished '+id)
                if 'validation' in row: print(f"  mean {row['validation']['macro_f1']:.4f}, worst {row['validation']['worst_macro_f1']:.4f}",flush=True)
            ranked=sorted((r for r in done if 'validation' in r),key=rank)
            if stage == 1:
                qualified = [
                    r for r in ranked
                    if r['validation']['macro_f1'] > minimum
                ]

                promote = [
                    r['id'] for r in qualified[:cfg['stages']['stage1_max']]
                ]

            elif stage == 2:
                promote = [
                    r['id'] for r in ranked[:finalists]
                ]

            else:
                promote = [
                    r['id'] for r in ranked
                ]
            decisions[str(stage)]=promote; save_json(state_path,decisions); tables(out,plan,decisions)
            publish(f'Stage {stage} complete — {len(promote)} '+('promoted' if stage<3 else 'finalists'))
        publish('Sweep complete'); print(f'Finished. Results: {out}',flush=True)
    except KeyboardInterrupt:
        publish('Paused — resume with --resume'); print('Paused; completed epochs saved. Use --resume.',flush=True)
    except Exception:
        publish('Stopped on error — see terminal'); raise
    finally:
        try: tables(out,plan,decisions)
        finally: ui.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).parent/'configs/joint_search.yaml'); p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    p.add_argument('--splits',type=Path); p.add_argument('--results',type=Path); p.add_argument('--trials',type=int); p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--resume',action='store_true'); p.add_argument('--no-ui',action='store_true'); p.add_argument('--port',type=int,default=8765)
    args=p.parse_args(); cfg=yaml.safe_load(args.config.read_text()); n=args.trials if args.trials is not None else cfg['trials']
    if n<1 or cfg['min_parameters']<1 or cfg['min_parameters']>cfg['max_parameters']: p.error('Invalid trial count or parameter bounds')
    ep=cfg['stages']['epochs']
    if len(ep)!=3 or not 0<ep[0]<ep[1]<ep[2] or not 0<=cfg['stages']['min_f1']<=1 or cfg['stages']['finalists']<1: p.error('Invalid stage settings')
    if set(cfg['architecture']['types'])-set(JOINT_TYPES) or min(cfg['architecture']['depth'])<1: p.error('Invalid architecture types/depth')
    dataset=Dataset(args.dataset,args.splits); out=(args.results or Path(cfg['results'])).resolve(); out.mkdir(parents=True,exist_ok=True)
    with FileLock(out/'.joint.lock',timeout=0):
        path=out/'experiment.json'; signature=digest({'definition':DEFINITION,'config':cfg,'dataset':dataset.fingerprints,'trials':n})
        if path.exists()!=args.resume: p.error('Use --resume for an existing experiment, or choose a new --results directory.')
        if args.resume:
            manifest=read(path)
            if manifest.get('signature')!=signature: p.error('Experiment settings/dataset changed; use a new results directory.')
        else:
            if any(out.glob('trials/*')): p.error('Results directory already contains trials.')
            manifest={'signature':signature,'definition':DEFINITION,'config':cfg,'dataset':dataset.fingerprints,'dataset_audit':dataset.audit,'plan':candidate_plan(cfg,dataset,n)}
            save_json(path,manifest)
        execute(args,cfg,dataset,out,manifest)

if __name__=='__main__': main()
