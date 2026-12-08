"""Resumable training for fixed epoch rungs, using the existing training helpers."""
import time
from pathlib import Path
import numpy as np
import torch
from dataset import MIXED
from models import SNN
from metrics import complexity
from train import seed_training, training_loader, training_weights, mode_loaders, _epoch, evaluate_modes, save_json, _checkpoint


def atomic_torch(path, value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,tmp); tmp.replace(path)


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def ranking(val):
    return (val['macro_f1'], val['worst_macro_f1'], -val['loss'])


def run_stage(config,dataset,cache,device,runtime,directory,stage,start,end,on_epoch):
    """Exactly start+1..end epochs, unless resuming an already committed epoch.

    latest.pt is the authoritative transaction: model, optimizer, scheduler,
    history, best state of the current rung. Epoch seeds are deterministic.
    """
    seed_training(config['seed'])
    train=cache.get(MIXED,'train',config['rate_scale'],config['steps_per_sample'])
    validation=mode_loaders(cache,'validation',config,device,runtime['workers'])
    model=SNN(config,dataset.window_size,dataset.rate,len(dataset.classes)).to(device)
    cls=torch.optim.Adam if config['optimizer']=='Adam' else torch.optim.AdamW
    optimizer=cls(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2) if runtime['scheduler'] else None
    weights=None
    if runtime['class_weighting']:
        _,sampler,_=training_loader(train,dataset,config,device,runtime['workers'])
        weights=training_weights(train,dataset,sampler,device)
    latest=directory/'latest.pt'; history=[]; best=None; best_state=None; elapsed_total=0.; peak=None
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=True)
        if saved['config']!=config or saved['fingerprints']!=dataset.fingerprints:
            raise ValueError('Resume checkpoint does not match configuration/dataset')
        history=saved['history']; elapsed_total=saved['seconds']; peak=saved['peak_gpu_mb']
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        if scheduler: scheduler.load_state_dict(saved['scheduler'])
        if saved['stage']==stage: best=saved['best']; best_state=saved['best_state']
        del saved
    if not start<=len(history)<=end:
        raise ValueError(f'Invalid checkpoint epoch {len(history)} for stage {stage}')
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    if history: save_json(directory/'history.json',history)
    on_epoch(history, complexity(model))
    for epoch in range(len(history)+1,end+1):
        tick=time.monotonic()
        # Per-epoch deterministic shuffle/dropout; resume does not depend on RNG from earlier epochs.
        seed_training(config['seed']+epoch)
        batches,sampler,train_count=training_loader(train,dataset,{**config,'seed':config['seed']+epoch},device,runtime['workers'])
        train_metrics=_epoch(model,batches,dataset.classes,device,optimizer=optimizer,weights=weights,clip=runtime['grad_clip'])
        train_seconds=time.monotonic()-tick
        val=evaluate_modes(model,validation,dataset.classes,device,weights=weights,activity=True)
        seconds=time.monotonic()-tick; elapsed_total+=seconds
        row={'epoch':epoch,'train':train_metrics,'validation':val,'seconds':seconds,
             'windows_per_second':(train_count+sum(len(x.dataset) for x in validation.values()))/seconds,
             'training_windows_per_second':train_count/train_seconds,'source_draws':None if sampler is None else sampler.audit(),'learning_rate':optimizer.param_groups[0]['lr']}
        history.append(row)
        if best is None or ranking(val)>ranking(best['validation']):
            best=row; best_state=cpu_state(model)
        if scheduler: scheduler.step(val['macro_f1'])
        if device.type=='cuda': peak=max(peak or 0.,torch.cuda.max_memory_allocated(device)/1024**2)
        atomic_torch(latest,{'config':config,'fingerprints':dataset.fingerprints,'stage':stage,'history':history,
                    'model':cpu_state(model),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict() if scheduler else None,
                    'best':best,'best_state':best_state,'seconds':elapsed_total,'peak_gpu_mb':peak})
        save_json(directory/'history.json',history)
        on_epoch(history,complexity(model))
    # Stage score uses the best epoch WITHIN this stage; continue from last epoch, not best.
    if best is None: raise RuntimeError('No stage best checkpoint')
    model.load_state_dict(best_state)
    _checkpoint(directory/f'stage{stage}_best.pt',model,dataset,best['epoch'],best['validation'],weights)
    _checkpoint(directory/'best.pt',model,dataset,best['epoch'],best['validation'],weights)
    return {'id':directory.name,'config':config,'stage':stage,'best_epoch':best['epoch'],'validation':best['validation'],
            'train':best['train'],'complexity':complexity(model),'epochs_completed':len(history),'stop_reason':'stage_budget',
            'seconds':elapsed_total,'mean_epoch_seconds':float(np.mean([r['seconds'] for r in history])),
            'windows_per_second':float(np.mean([r['windows_per_second'] for r in history])),
            'training_windows_per_second':float(np.mean([r['training_windows_per_second'] for r in history])),
            'peak_gpu_mb':peak,'device':str(device),'neuron_constants':model.neuron_constants()}
