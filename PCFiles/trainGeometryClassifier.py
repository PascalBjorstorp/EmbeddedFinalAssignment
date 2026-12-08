#!/usr/bin/env python3
"""Train/export the compact spatial CNN with sliding-window shift augmentation."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from geometryFeatures import geometry,cnn_features,CNN_CHANNELS,CNN_TRAJECTORY_INDICES
from trainingDataSources import BUILD

WINDOW_SHIFTS=(-16,-8,8,16)

class GeometryCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(6,8,3,padding=1),nn.ReLU(),
                                nn.Conv1d(8,8,3,padding=1),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(40,16),nn.ReLU(),nn.Linear(16,5))

    def forward(self,x):
        h=self.conv(x)
        return self.head(torch.cat((nn.functional.avg_pool1d(h,4).flatten(1),h.amax(-1)),1))

def model():
    return GeometryCNN()

def feature_windows(q,rates):
    return np.concatenate([cnn_features(geometry(q[i:i+512],rates[i:i+512])) for i in range(0,len(q),512)])

def shifted_window(q,shift):
    """Training-only zero-motion padding, in compensated physical Q6 units."""
    v=np.zeros_like(q)
    if shift>0:v[:,shift:]=q[:,:-shift]
    elif shift<0:v[:,:shift]=q[:,-shift:]
    else:v[:]=q
    return v

def save_model(net,mean,std,classes,output,seed):
    weights={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    np.savez_compressed(output,**weights,mean=np.asarray(mean).reshape(6,1),
                        std=np.asarray(std).reshape(6,1),classes=classes,seed=seed,
                        architecture='geometry_cnn_compact_v2',channels=CNN_CHANNELS,
                        trajectory_indices=CNN_TRAJECTORY_INDICES,feature_points=16,window_samples=147)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=BUILD/'trainingData_OAS/dataset.npz')
    p.add_argument('--output',type=Path,default=BUILD/'geometry_classifier.npz')
    p.add_argument('--seed',type=int,default=6)
    p.add_argument('--steps',type=int,default=3200)
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    args=p.parse_args()
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    cats={r['recording_id']:r['category'] for r in csv.DictReader((args.dataset.parent/'manifest.csv').open())}
    with np.load(args.dataset) as f:
        y=f['labels'];ids=f['recording_ids'];split=f['splits'];modes=f['modes'];classes=f['classes'];rates=f['nn_rate_hz']
        tr=split=='train';va=split=='validation';cat=np.array([cats[i] for i in ids])
        assert np.all(cat[va]=='O') and np.all(tr|va)
        g=np.stack([feature_windows(f[str(m)+'_q6'],rates) for m in modes],axis=1)
        shifted=np.stack([np.stack([feature_windows(shifted_window(f[str(m)+'_q6'][tr],s),rates[tr])
                           for m in modes],axis=1) for s in WINDOW_SHIFTS])
    conf=json.loads((args.dataset.parent/'export_config.json').read_text())['training_mixture']
    counts=[round(conf['fractions'][c]*128) for c in 'OAS'];assert sum(counts)==128
    mean=g[tr].mean(axis=(0,1,3),keepdims=True)
    std=np.maximum(g[tr].std(axis=(0,1,3),keepdims=True),.0001)
    z=torch.tensor(np.clip((g[tr]-mean)/std,-10,10),device=dev).flatten(0,1)
    aug=torch.tensor(np.clip((shifted-mean)/std,-10,10),device=dev).flatten(1,2)
    labels=torch.tensor(y[tr],device=dev).long().repeat_interleave(3)
    pools=[torch.tensor(np.flatnonzero(np.repeat(cat[tr]==c,3)),device=dev) for c in 'OAS']
    torch.manual_seed(args.seed)
    net=model().to(dev);rng=torch.Generator(device=dev).manual_seed(args.seed+1000)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0002)
    for step in range(args.steps):
        ix=torch.cat([pool[torch.randint(len(pool),(n,),generator=rng,device=dev)]
                      for pool,n in zip(pools,counts)])
        mask=torch.rand(len(ix),generator=rng,device=dev)<.5
        j=torch.randint(len(WINDOW_SHIFTS),(len(ix),),generator=rng,device=dev)
        x=torch.where(mask[:,None,None],aug[j,ix],z[ix])
        loss=nn.functional.cross_entropy(net(x),labels[ix]);opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
    net.eval()
    with torch.no_grad():
        v=torch.tensor(np.clip((g[va]-mean)/std,-10,10),device=dev)
        pred=net(v.flatten(0,1)).reshape(-1,3,5).argmax(-1).cpu().numpy()
    cm=np.bincount((y[va,None]*5+pred).ravel(),minlength=25).reshape(5,5)
    print('Validation accuracy',np.trace(cm)/cm.sum(),'confusion',cm.tolist())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_model(net,mean,std,classes,args.output,args.seed)
if __name__=='__main__':main()
