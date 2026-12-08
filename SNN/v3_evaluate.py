#!/usr/bin/env python3
"""Evaluate a V3 checkpoint on a declared validation or test split of the same export."""
import argparse
import json
from pathlib import Path
import torch
from dataset import Dataset, DEFAULT_DATASET
from v3_models import SNN, fold_batch_norm
from v3_sweep import Cache, MODES, batches, validate, atomic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    p.add_argument('--splits',type=Path); p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto'); p.add_argument('--fold-bn-output',type=Path)
    a=p.parse_args(); d=Dataset(a.dataset,a.splits,final_only=a.split=='test'); ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ck.get('schema')!='snn_v3' or ck['fingerprints']!=d.fingerprints:
        p.error('Checkpoint/export mismatch. Independent new-export evaluation requires an explicit compatibility audit.')
    device=torch.device('cuda' if a.device=='cuda' or (a.device=='auto' and torch.cuda.is_available()) else 'cpu')
    if device.type=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    m=SNN(ck['config'],ck['window_size'],ck['nn_rate_hz'],len(ck['classes'])).to(device); m.load_state_dict(ck['state_dict']); m.eval()
    cache=Cache(d,device,256); loaders={mode:batches(cache.get(mode,a.split,m.config),d,m.config,{'workers':0},device)[0] for mode in MODES}
    result=validate(m,loaders,tuple(ck['classes']),device); print(json.dumps(result,indent=2))
    if a.fold_bn_output:
        fold_batch_norm(m); folded=validate(m,loaders,tuple(ck['classes']),device)
        print('Folded validation/test mean F1:',folded['macro_f1'],'original:',result['macro_f1'])
        if a.fold_bn_output.resolve()==a.checkpoint.resolve() or a.fold_bn_output.exists(): p.error('Choose a new file for folded checkpoint')
        a.fold_bn_output.parent.mkdir(parents=True,exist_ok=True)
        atomic(a.fold_bn_output,{**ck,'config':m.config,'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'folded_evaluation':folded})

if __name__=='__main__': main()
