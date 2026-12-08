#!/usr/bin/env python3
"""Train/export the selected 25 -> 64 -> 32 -> 5 geometry MLP."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from geometryFeatures import geometry,compact_features
from trainingDataSources import BUILD,ROOT

def model():
    return nn.Sequential(nn.Linear(25,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,5))

def feature_windows(q,rates):
    return np.concatenate([compact_features(geometry(q[i:i+512],rates[i:i+512])) for i in range(0,len(q),512)])

def save_model(net,mean,std,classes,output,seed):
    weights={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    np.savez_compressed(output,**weights,mean=mean,std=std,classes=classes,seed=seed,
                        architecture=np.array([25,64,32,5]),feature_points=16,window_samples=147)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=BUILD/'trainingData_OAS/dataset.npz')
    p.add_argument('--output',type=Path,default=BUILD/'geometry_classifier.npz')
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    args=p.parse_args()
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    cats={r['recording_id']:r['category'] for r in csv.DictReader((args.dataset.parent/'manifest.csv').open())}
    with np.load(args.dataset) as f:
        y=f['labels'];ids=f['recording_ids'];split=f['splits'];modes=f['modes'];classes=f['classes'];rates=f['nn_rate_hz']
        g=np.stack([feature_windows(f[str(m)+'_q6'],rates) for m in modes],axis=1)
    tr=split=='train';va=split=='validation';cat=np.array([cats[i] for i in ids])
    assert np.all(cat[va]=='O')
    conf=json.loads((args.dataset.parent/'export_config.json').read_text())['training_mixture']
    counts=[round(conf['fractions'][c]*128) for c in 'OAS'];assert sum(counts)==128
    mean=g[tr].mean(axis=(0,1));std=np.maximum(g[tr].std(axis=(0,1)),.01)
    z=torch.tensor(np.clip((g-mean)/std,-10,10),device=dev)
    labels=torch.tensor(y,device=dev).long()
    pools=[(z[(cat==c)&tr].flatten(0,1),labels[(cat==c)&tr].repeat_interleave(3)) for c in 'OAS']
    torch.manual_seed(args.seed)
    net=model().to(dev);rng=torch.Generator(device=dev).manual_seed(args.seed+1000)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0002)
    for step in range(args.steps):
        xx=[];yy=[]
        for (x,l),n in zip(pools,counts):
            if n:
                ix=torch.randint(len(x),(n,),generator=rng,device=dev);xx.append(x[ix]);yy.append(l[ix])
        loss=nn.functional.cross_entropy(net(torch.cat(xx)),torch.cat(yy));opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
    net.eval()
    with torch.no_grad():pred=net(z[va].flatten(0,1)).reshape(-1,3,5).argmax(-1).cpu().numpy()
    cm=np.bincount((y[va,None]*5+pred).ravel(),minlength=25).reshape(5,5)
    print('Validation accuracy',np.trace(cm)/cm.sum(),'confusion',cm.tolist())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_model(net,mean,std,classes,args.output,args.seed)
if __name__=='__main__':main()
