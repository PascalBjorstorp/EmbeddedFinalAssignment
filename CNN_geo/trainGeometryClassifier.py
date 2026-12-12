#!/usr/bin/env python3
"""Train/export the compact spatial CNN with shifted and partial gesture augmentation.

Original recordings contribute real recorded motion around the gesture to the moved windows. Next to the checkpoint the
script writes <name>_metrics.json and <name>_training.json (loss, learning rate and validation accuracy of every run,
plotted by plotTrainingCurve.py). The same seed, data and software give the same weights and the same curve.
Exported model: --seed 8128 with the v2 training archive."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from geometryFeatures import geometry,feature_windows,CNN_CHANNELS,CNN_TRAJECTORY_INDICES

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from PCFiles.dataset.training_dataset import Dataset, DEFAULT_DATASET
from PCFiles.dataset.source_sampler import SourceBatchSampler
BUILD=ROOT/'.build'

WINDOW_SHIFTS=(-16,-12,-8,-4,4,8,12,16)
PARTIAL_SHIFTS=(-24,-32,-40,-48,-64,-80,24,32,40,48,56,64,80)
EVALUATION_INTERVAL=100  # validation accuracy is logged every 100 updates
GEOMETRY_THRESHOLD=27
MOTION_THRESHOLD=10

class GeometryCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(6,12,3,padding=1),nn.ReLU(),
                                nn.Conv1d(12,12,3,padding=1),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(60,16),nn.ReLU(),nn.Linear(16,5))

    def forward(self,x):
        h=self.conv(x)
        return self.head(torch.cat((nn.functional.avg_pool1d(h,4).flatten(1),h.amax(-1)),1))

def shifted_window(q,shift):
    """Training-only zero-motion padding, in compensated physical Q6 units."""
    v=np.zeros_like(q)
    if shift>0:v[:,shift:]=q[:,:-shift]
    elif shift<0:v[:,:shift]=q[:,-shift:]
    else:v[:]=q
    return v

def moved_windows(q,ids,mode,shift,streams):
    """Windows moved by `shift` samples. Original recordings take the samples of their recorded stream around the window,
    so a moved window holds real motion; samples beyond the recording and recordings without a stream (augmented,
    synthetic) get zero-motion padding."""
    out=shifted_window(q,shift)
    for i,rid in enumerate(ids):
        if rid in streams:
            x,ws=streams[rid]
            a=int(ws[mode])-shift
            lo,hi=max(a,0),min(a+147,len(x[mode]))
            out[i]=0;out[i,lo-a:hi-a]=x[mode][lo:hi]
    return out

def context_streams(f,ids,modes,folder):
    """Full decimated Q6 streams (mode, samples, 6) and cue window starts of the original recordings ids, from
    exportTrainingData.py; every recording must be there and its cue slice must equal the dataset window."""
    row={rid:i for i,rid in enumerate(f['recording_ids'])}
    out={}
    for path in folder.glob('*/*.npz'):
        with np.load(path) as d:
            rid=str(d['recording_id'])
            if rid not in ids:continue
            x=np.stack([d[m+'_q6'] for m in modes]);ws=d['window_starts'][[list(d['modes']).index(m) for m in modes]]
            if not all(np.array_equal(x[k,ws[k]:ws[k]+147],f[m+'_q6'][row[rid]]) for k,m in enumerate(modes)):
                raise ValueError(f'{path}: full stream does not match the dataset window')
            out[rid]=(x,ws)
    if missing:=set(ids)-set(out):
        raise ValueError(f'{len(missing)} original recordings have no full stream in {folder}')
    return out

def longest_run(mask):
    edges=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])).reshape(-1,2)
    return int((edges[:,1]-edges[:,0]).max(initial=0))

def continuous(net,mean,std,streams,labels,rates,dev):
    """Slide the window over each whole validation recording: per recording and mode the longest run of the true class
    (geometric classes) and the longest run of a wrong geometric class."""
    correct,wrong=[],[]
    for rid,(x,_) in streams.items():
        for mode in range(3):
            q=np.lib.stride_tricks.sliding_window_view(x[mode],147,axis=0).transpose(0,2,1)
            z=torch.tensor(np.clip((feature_windows(q,np.full(len(q),rates[rid]))-mean[0])/std[0],-10,10),device=dev)
            with torch.no_grad():p=net(z).argmax(-1).cpu().numpy()
            runs=lambda k:longest_run(p==k)
            y=labels[rid]
            if 0<y<4:correct.append(runs(y))
            wrong.append(max(runs(k) for k in (1,2,3) if k!=y))
    return dict(shortest_correct_run=min(correct),longest_wrong_run=max(wrong),missed=int(sum(c<GEOMETRY_THRESHOLD for c in correct)),
                false_shapes=int(sum(w>=GEOMETRY_THRESHOLD for w in wrong)),correct_runs=len(correct))

def save_model(net,mean,std,classes,output,seed):
    weights={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    np.savez_compressed(output,**weights,mean=np.asarray(mean).reshape(6,1),
                        std=np.asarray(std).reshape(6,1),classes=classes,seed=seed,
                        architecture='geometry_cnn_compact_v3',channels=CNN_CHANNELS,
                        confirmation_thresholds=np.array([MOTION_THRESHOLD,GEOMETRY_THRESHOLD,GEOMETRY_THRESHOLD,GEOMETRY_THRESHOLD,MOTION_THRESHOLD]),
                        trajectory_indices=CNN_TRAJECTORY_INDICES,feature_points=16,window_samples=147)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    p.add_argument('--output',type=Path,default=BUILD/'geometry_classifier.npz')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--streams',type=Path,default=ROOT/'trainingData_mixed',help='full validation recordings (exportTrainingData.py)')
    args=p.parse_args()
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset=Dataset(args.dataset)
    conf=dataset.mixture
    if conf is None:
        raise ValueError(f'{dataset.path} is not an O/A/S mixture export.')
    y,ids,split=dataset.labels,dataset.recording_ids,dataset.splits
    modes,classes,cat=dataset.modes,dataset.classes,dataset.categories
    tr,va=split=='train',split=='validation'
    with np.load(dataset.path) as f:
        rates=f['nn_rate_hz']
        streams=context_streams(f,set(ids[va]),[str(m) for m in modes],args.streams)
        context=context_streams(f,set(ids[tr&(cat=='O')]),[str(m) for m in modes],args.streams)
        print(f'Real context for {len(context)} training and {len(streams)} validation originals')
        g=np.stack([feature_windows(f[str(m)+'_q6'],rates) for m in modes],axis=1)
        shifted=np.stack([np.stack([feature_windows(moved_windows(f[str(m)+'_q6'][tr],ids[tr],k,s,context),rates[tr])
                           for k,m in enumerate(modes)],axis=1) for s in WINDOW_SHIFTS])
        # Arc-length fraction from the original full 147-point reconstruction.
        # Classify truncated geometric trajectories below 60% as strokes.
        partial_modes=[];fraction_modes=[]
        for mi,m in enumerate(modes):
            q=f[str(m)+'_q6'][tr];r=rates[tr]
            pos=np.concatenate([geometry(q[i:i+512],r[i:i+512]) for i in range(0,len(q),512)])
            arc=np.c_[np.zeros(len(pos)),np.cumsum(np.linalg.norm(np.diff(pos,axis=1),axis=2),axis=1)]
            length=np.maximum(arc[:,-1],1e-12)
            partial_modes.append(np.stack([feature_windows(moved_windows(q,ids[tr],mi,k,context),r) for k in PARTIAL_SHIFTS]))
            fraction_modes.append(np.stack([arc[:,146-k]/length if k>0 else (arc[:,-1]-arc[:,-k])/length for k in PARTIAL_SHIFTS]))
        partial=np.stack(partial_modes,axis=2);fractions=np.stack(fraction_modes,axis=2)
    sampler=SourceBatchSampler(np.repeat(cat[tr],3),conf['fractions'],128,args.steps,args.seed+1000,
                               weights=np.repeat(dataset.sampling_weights[tr],3),
                               labels=np.repeat(y[tr],3) if conf.get('sampling_weight_column') else None)
    mean=g[tr].mean(axis=(0,1,3),keepdims=True)
    std=np.maximum(g[tr].std(axis=(0,1,3),keepdims=True),.0001)
    z=torch.tensor(np.clip((g[tr]-mean)/std,-10,10),device=dev).flatten(0,1)
    aug=torch.tensor(np.clip((shifted-mean)/std,-10,10),device=dev).flatten(1,2)
    part=torch.tensor(np.clip((partial-mean)/std,-10,10),device=dev).flatten(1,2)
    fraction=torch.tensor(fractions,device=dev).flatten(1,2)
    labels=torch.tensor(y[tr],device=dev).long().repeat_interleave(3)
    torch.manual_seed(args.seed)
    net=GeometryCNN().to(dev);rng=torch.Generator(device=dev).manual_seed(args.seed+1000)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0002)
    v=torch.tensor(np.clip((g[va]-mean)/std,-10,10),device=dev)
    def validation_confusion():
        was_training=net.training;net.eval()
        with torch.no_grad():pred=net(v.flatten(0,1)).reshape(-1,3,5).argmax(-1).cpu().numpy()
        net.train(was_training)
        return np.bincount((y[va,None]*5+pred).ravel(),minlength=25).reshape(5,5)
    # Training curve of this run. Logging reads values only and draws no random numbers, so it does not change the weights.
    history=dict(loss=[],learning_rate=[],validation_step=[],validation_accuracy=[])
    for step,batch in enumerate(sampler,1):
        ix=torch.as_tensor(batch,device=dev,dtype=torch.long)
        u=torch.rand(len(ix),generator=rng,device=dev)
        j=torch.randint(len(WINDOW_SHIFTS),(len(ix),),generator=rng,device=dev)
        k=torch.randint(len(PARTIAL_SHIFTS),(len(ix),),generator=rng,device=dev)
        partial_mask=u<.25;shift_mask=u<.7
        target=labels[ix];geometric=(target>0)&(target<4)
        weight=torch.where(geometric&partial_mask&(fraction[k,ix]<.60),0.,1.)
        targets=nn.functional.one_hot(target,5).float()*weight[:,None]+nn.functional.one_hot(torch.full_like(target,4),5).float()*(1-weight[:,None])
        other=torch.where(partial_mask[:,None,None],part[k,ix],aug[j,ix])
        x=torch.where(shift_mask[:,None,None],other,z[ix])
        loss=nn.functional.cross_entropy(net(x),targets)
        history['learning_rate'].append(opt.param_groups[0]['lr'])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        history['loss'].append(round(loss.item(),6))
        if step%EVALUATION_INTERVAL==0 or step==args.steps:
            cm=validation_confusion()
            history['validation_step'].append(step);history['validation_accuracy'].append(float(np.trace(cm)/cm.sum()))
    print('Actual training source draws:',sampler.audit())
    net.eval()
    cm=validation_confusion()
    print('Validation accuracy',np.trace(cm)/cm.sum(),'confusion',cm.tolist())
    label_of=dict(zip(ids,y));rate_of=dict(zip(ids,rates))
    metrics=dict(seed=args.seed,validation_accuracy=float(np.trace(cm)/cm.sum()),validation_errors=int(cm.sum()-np.trace(cm)),
                 **continuous(net,mean,std,streams,label_of,rate_of,dev))
    print('Validation metrics',json.dumps(metrics))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_model(net,mean,std,classes,args.output,args.seed)
    args.output.with_name(args.output.stem+'_metrics.json').write_text(json.dumps(metrics,indent=1)+'\n')
    # The training curve belongs to this checkpoint: same seed, data and settings give the same weights and the same curve.
    sha=hashlib.sha256();sha.update(args.dataset.read_bytes())
    record=dict(seed=args.seed,steps=args.steps,batch_size=128,optimizer='AdamW lr 0.003 weight_decay 0.001',
                schedule='cosine annealing to 0.0002',dataset=f'{args.dataset.parent.name}/{args.dataset.name}',dataset_sha256=sha.hexdigest(),
                torch=torch.__version__,device=dev.type,evaluation_interval=EVALUATION_INTERVAL,**history)
    args.output.with_name(args.output.stem+'_training.json').write_text(json.dumps(record,separators=(',',':'))+'\n')
if __name__=='__main__':main()
