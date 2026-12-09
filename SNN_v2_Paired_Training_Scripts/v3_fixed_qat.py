"""15-epoch V3 QAT under an explicit PYNQ-Z2-oriented *proposed* integer contract."""
import argparse, csv, hashlib, json, statistics, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from filelock import FileLock
from dataset import Dataset
from v3_models import SNN, Spike, Separable, fold_batch_norm
from v3_sweep import Cache, MODES, atomic, batches, digest, epoch_pass, save, score, seed, validate

Q=4096
STATE_FRAC=8
STATE_Q=1<<STATE_FRAC
MODELS=('v3-0002','v3-0001','v3-0018','v3-0000','v3-0010')
PROFILE={'input':'existing signed 16-bit Q12 -> exact integer accumulator, binary spikes',
         'weights':{'bits':16,'frac':12,'signed':True},
         'bias_drive':{'bits':32,'frac':12,'signed':True},
         'separable_intermediate':{'bits':16,'frac':12,'signed':True},
         'membrane':{'bits':16,'frac':STATE_FRAC,'signed':True},
         'threshold':{'bits':16,'frac':12,'signed':True},
         'beta':{'bits':16,'frac':15,'signed':False,'max_code':32768},
         'accumulator':{'dot_bits':48,'readout_bits':32},
         'rounding':'nearest, ties to even; leakage rounded to Q12, add Q12 drive, narrow and saturate Q8 membrane, compare against Q12 threshold',
         'status':'Proposed fixed-point SNN profile, not a committed RTL implementation or on-board measurement.'}


def q(x,s,lo,hi):
    z=torch.round(x*s).clamp(lo,hi)/s
    return x+(z-x).detach()


def q16(x): return q(x,Q,-32768,32767)
def q32(x): return q(x.to(torch.float64),Q,-2147483648,2147483647).to(x.dtype)


def conv(layer,x,wide=False):
    w=q16(layer.weight); b=q32(layer.bias)
    if wide:
        # Products of two Q12 terms and their sums are exact in float64 at these widths.
        y=F.conv1d(x.double(),w.double(),None,layer.stride,0,layer.dilation,layer.groups)
        y=q(y,Q,-2**47,2**47-1)+b.double().view(1,-1,1)
        return q32(y).float()
    # Binary-vector dot products fit exactly in the float32 integer mantissa.
    y=F.conv1d(x,w,b,layer.stride,0,layer.dilation,layer.groups)
    return y


class FixedQat(SNN):
    def forward(self,x):
        if self.config['encoding']!='accumulator' or self.config['readout']!='integrator':
            raise ValueError('This fixed-point verification only implements accumulator + integrator.')
        hidden=[]
        for t,n,norm,spec in zip(self.transforms,self.neurons,self.norms,self.specs):
            if not isinstance(norm,nn.Identity) or n.recurrent is not None:
                raise ValueError('Fold BN before QAT; recurrent layers are outside this run.')
            xp=F.pad(x.transpose(1,2),(spec.history,0))
            if isinstance(t,Separable):
                drive=conv(t.pointwise,q16(conv(t.depthwise,xp)),wide=True)
            elif isinstance(t,nn.Conv1d):
                drive=q32(conv(t,xp))
            else:
                raise ValueError('Unsupported hidden transform')
            drive=drive.transpose(1,2)
            beta,threshold=n.constants()
            beta=q(beta,32768,0,32768); threshold=q16(threshold)
            v=torch.zeros_like(drive[:,0]); trace=[]
            for current in drive.unbind(dim=1):
                # Leakage rounding retains wider range until after the drive is added.
                leak=q(beta.double()*v.double(),Q,-2147483648,2147483647)
                v=q(leak+current.double(),STATE_Q,-32768,32767).float()
                spike=Spike.apply(v-threshold,n.slope)
                trace.append(spike)
                v=(v*(1-spike.detach())) if n.reset=='zero' else q(v-threshold*spike.detach(),STATE_Q,-32768,32767)
            x=torch.stack(trace,dim=1); hidden.append(x); x=self.dropout(x)
        drive=q32(F.linear(x,q16(self.output.weight),q32(self.output.bias)))
        # Every class has the same positive divisor; it only scales the training loss.
        return q32(drive.sum(dim=1))/drive.shape[1],hidden


def args_model(src):
    ck=torch.load(src,map_location='cpu',weights_only=True)
    b=SNN(ck['config'],ck['window_size'],ck['nn_rate_hz'],len(ck['classes']))
    b.load_state_dict(ck['state_dict']); fold_batch_norm(b.eval())
    m=FixedQat(b.config,ck['window_size'],ck['nn_rate_hz'],len(ck['classes']))
    m.load_state_dict(b.state_dict())
    return m,ck


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parents',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--lr',type=float,default=0.0003)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    d=Dataset(a.dataset); device=torch.device('cpu')
    runtime={'workers':0}
    if a.smoke:
        for id in MODELS:
            m,ck=args_model(a.parents/'trials'/id/'stage3_best.pt')
            assert ck['fingerprints']==d.fingerprints
            src=Cache(d,device,256).get('FIR','validation',m.config)
            x,y=src.tensors
            logits,hidden=m(x[:3].float()); F.cross_entropy(logits,y[:3]).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            assert torch.isfinite(logits).all() and all(((z==0)|(z==1)).all() for z in hidden)
            print('PASS fake-quant forward/backward',id,flush=True)
        return
    a.out.mkdir(parents=True,exist_ok=True)
    sources={id:a.parents/'trials'/id/'stage3_best.pt' for id in MODELS}
    run={'contract':PROFILE,'epochs':a.epochs,'lr':a.lr,'threads':a.threads,'dataset':d.fingerprints,
         'code':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('v3_fixed_qat.py','v3_models.py','v3_sweep.py','encoding.py','source_sampler.py','dataset.py')},
         'sources':{i:hashlib.sha256(x.read_bytes()).hexdigest() for i,x in sources.items()}}
    run['signature']=digest(run)
    with FileLock(a.out/'.qat.lock',timeout=0):
        manifest=a.out/'experiment.json'
        if manifest.exists() and json.loads(manifest.read_text())!=run: raise ValueError('Resume configuration mismatch')
        if not manifest.exists(): save(manifest,run)
        cache=Cache(d,device,256)
        for id,src in sources.items():
            dest=a.out/id; dest.mkdir(exist_ok=True)
            m,ck=args_model(src); c=m.config
            if ck['fingerprints']!=d.fingerprints: raise ValueError('Dataset mismatch')
            train=cache.get('mixed','train',c); val={k:batches(cache.get(k,'validation',c),d,c,runtime,device)[0] for k in MODES}
            opt=(torch.optim.Adam if c['optimizer']=='Adam' else torch.optim.AdamW)(m.parameters(),lr=a.lr,weight_decay=c['weight_decay'])
            resume=dest/'resume.pt'; h=[];best=None; best_state=None
            if resume.exists():
                old=torch.load(resume,map_location='cpu',weights_only=True)
                m.load_state_dict(old['state_dict']);opt.load_state_dict(old['optimizer']);h=old['history'];best=old['best'];best_state=old['best_state']
            initial=dest/'initial_ptq.json'
            if not initial.exists():save(initial,validate(m,val,d.classes,device))
            print(id,'resume after',len(h),flush=True)
            for e in range(len(h)+1,a.epochs+1):
                t=time.monotonic(); seed(42+e)
                loader,sampler=batches(train,d,c,runtime,device,e)
                tr=epoch_pass(m,loader,d.classes,device,opt,1.)
                v=validate(m,val,d.classes,device)
                row={'epoch':e,'train':tr,'validation':v,'seconds':time.monotonic()-t,'source_draws':sampler.audit() if sampler else None}
                h.append(row)
                state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                if best is None or score(v)>score(best['validation']):best=row;best_state=state
                atomic(resume,{'state_dict':state,'optimizer':opt.state_dict(),'history':h,'best':best,'best_state':best_state})
                save(dest/'history.json',h)
                print(f"{id} epoch {e:02d}/{a.epochs} mean {v['macro_f1']:.4f} worst {v['worst_macro_f1']:.4f} ({row['seconds']:.1f}s)",flush=True)
            assert len(h)==a.epochs and best is not None
            for name,state,row in [('best',best_state,best),('final',m.state_dict(),h[-1])]:
                atomic(dest/f'{name}.pt',{'schema':'snn_v3_qat','profile':PROFILE,'id':id,'config':c,'state_dict':state,
                                        'validation':row['validation'],'qat_epoch':row['epoch'],'window_size':d.window_size,
                                        'nn_rate_hz':d.rate,'classes':d.classes,'fingerprints':d.fingerprints})
        print('QAT complete: all models finished all epochs.',flush=True)


if __name__=='__main__':main()
