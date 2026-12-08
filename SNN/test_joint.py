"""CPU smoke tests; run from repository root: python SNN/test_joint.py."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import copy
import numpy as np
import torch
import yaml
from models import SNN
from metrics import complexity, _potential_accumulations
from encoding import EncodingCache
from staged_train import run_stage
from joint_search import candidate_plan, execute

class Synthetic:
    classes=('idle','square','triangle','circle','stroke')
    channels=('ax','ay','az','gx','gy','gz')
    window_size=8; rate=50.; fingerprints={'synthetic':'v1'}; audit={'split_policy':'synthetic'}
    def load(self,mode,split,*,final=False):
        assert split!='test'
        n=15 if mode=='mixed' else 5
        y=np.arange(n,dtype=np.int64)%5
        x=np.zeros((n,self.window_size,6),dtype=np.int16)
        for i,k in enumerate(y): x[i,:,k]=8192
        return x,y


def main():
    torch.set_num_threads(1); data=Synthetic(); cfg=yaml.safe_load((Path(__file__).parent/'configs/joint_search.yaml').read_text())
    plan=candidate_plan(cfg,data,500)
    assert len(plan)==500 and all(500<=p['cost']['parameters']<=50000 for p in plan)
    assert len({str(p['config']) for p in plan})==500
    print('500 unique valid configurations: OK')
    base=copy.deepcopy(plan[0]['config']); base.update(steps_per_sample=1,batch_size=5,rate_scale=2,threshold=.5,tau_ms=80,dropout=0.,readout='membrane_sum')
    # Exact legacy parameter count and preserved original state-dict layout.
    legacy={k:v for k,v in base.items() if k!='layers'}; legacy.update(family='conv',widths=[128,128],kernel=7,dilation=1,stride=1,classifier_width=0,learnable_threshold=True,learnable_decay=False)
    m=SNN(legacy,147,48.741); assert complexity(m)['parameters']==126344
    assert 'transforms.0.weight' in m.state_dict() and 'neurons.0.threshold_parameter' in m.state_dict()
    print('Legacy conv-0003 count and key layout: OK')
    for t in ('conv','pointwise','depthwise','separable','separable_spike','fc','recurrent'):
        c={**base,'layers':[{'type':t,'width':16,'kernel':3,'stride':2,'dilation':2,'multiplier':2},{'type':'pointwise','width':16}]}
        m=SNN(c,data.window_size,data.rate); x=torch.ones(2,data.window_size,12); scores,spikes=m(x)
        assert scores.shape==(2,5) and [s.shape[1:] for s in spikes]==[(s.steps,s.outgoing) for s in m.specs]
        scores.sum().backward(); assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        cost=complexity(m); weights=sum(p.numel() for name,p in m.named_parameters() if not name.endswith(('beta_parameter','threshold_parameter')))
        assert weights==cost['weight_bytes_int8'],(t,weights,cost)
        # Event count for all-one inputs, including left padding and stride.
        spec=m.specs[0]; expected=sum(sum(j*spec.stride-d*spec.dilation>=0 for d in range(spec.kernel)) for j in range(spec.steps))*spec.incoming*(spec.intermediate//spec.incoming if spec.intermediate else spec.outgoing//spec.groups)
        assert torch.all(_potential_accumulations(x,spec)==expected),(t,expected)
    print('All block types, backward pass, grouped parameter and event accounting: OK')
    base['layers']=[{'type':'conv','width':16,'kernel':3,'stride':1,'dilation':1},{'type':'separable_spike','width':16,'kernel':3,'stride':1,'dilation':1,'multiplier':1}]
    runtime=cfg['training']; runtime['cpu_threads']=1; runtime['workers']=0
    cache=EncodingCache(data,torch.device('cpu'),max_mb=8); device=torch.device('cpu')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); a=root/'a'; b=root/'b'; a.mkdir(); b.mkdir(); noop=lambda h,c:None
        run_stage(base,data,cache,device,runtime,a,1,0,2,noop)
        run_stage(base,data,cache,device,runtime,a,2,2,4,noop)
        def interrupt(h,c):
            if len(h)==1: raise KeyboardInterrupt
        try: run_stage(base,data,cache,device,runtime,b,1,0,2,interrupt)
        except KeyboardInterrupt: pass
        run_stage(base,data,cache,device,runtime,b,1,0,2,noop)
        run_stage(base,data,cache,device,runtime,b,2,2,4,noop)
        aa=torch.load(a/'latest.pt',weights_only=True); bb=torch.load(b/'latest.pt',weights_only=True)
        assert len(aa['history'])==len(bb['history'])==4
        assert all(torch.equal(v,bb['model'][k]) for k,v in aa['model'].items())
        assert aa['scheduler']==bb['scheduler']
        assert aa['optimizer']['param_groups']==bb['optimizer']['param_groups']
        for key,state in aa['optimizer']['state'].items():
            for k,v in state.items():
                assert torch.equal(v,bb['optimizer']['state'][key][k]) if torch.is_tensor(v) else v==bb['optimizer']['state'][key][k]
        print('Interrupted/resumed training matches uninterrupted weights, optimizer and scheduler: OK')
        # Tiny full tournament; threshold 0 admits all, 2/1/1 epochs exercises ranking and promotion.
        out=root/'tournament';out.mkdir(); c=copy.deepcopy(cfg);c['stages']={'epochs':[1,2,3],'min_f1':0.,'finalists':2}
        sample=[]
        for i in range(3):
            job={**base,'threshold':.5+i*.25}; sample.append({'id':f'joint-{i:04d}','config':job,'cost':complexity(SNN(job,data.window_size,data.rate))})
        manifest={'plan':sample}; args=SimpleNamespace(device='cpu',no_ui=True,port=0)
        execute(args,c,data,out,manifest)
        import json
        decisions=json.loads((out/'decisions.json').read_text()); assert [len(decisions[str(i)]) for i in (1,2,3)]==[3,2,2]
        assert (out/'leaderboard.csv').exists() and (out/'pareto_front.csv').exists()
        for id in decisions['3']:
            saved=torch.load(out/'trials'/id/'best.pt',weights_only=True)
            assert saved['best_epoch']==3
        # Already complete resume must not train again.
        execute(args,c,data,out,manifest)
        assert json.loads((out/'decisions.json').read_text())==decisions
        print('Three-stage tournament, result export and completed-run resume: OK')
        out2=root/'no-survivors';out2.mkdir();c['stages']['min_f1']=1.
        execute(args,c,data,out2,manifest)
        rejected=json.loads((out2/'decisions.json').read_text());assert rejected=={'1':[],'2':[],'3':[]}
        assert (out2/'leaderboard.csv').exists()
        print('All-rejected sweep produces valid empty outputs: OK')
    print('All joint smoke tests passed.')

if __name__=='__main__': main()
