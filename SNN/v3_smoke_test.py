"""CPU smoke tests; run in repository root with its normal Python environment."""
import copy
import tempfile
from pathlib import Path
import numpy as np
import torch
from v3_models import SNN, fold_batch_norm
from v3_sweep import Cache, base_config, plan_for, run_stage, read, seed


BASE={'family':'joint','mode':'mixed','seed':42,'classifier_width':0,
      'layers':[{'type':'conv','width':8,'kernel':3,'stride':1,'dilation':1},
                {'type':'separable','width':8,'kernel':3,'stride':1,'dilation':1,'multiplier':1}],
      'rate_scale':3,'steps_per_sample':2,'tau_ms':80,'threshold':.5,'reset':'zero',
      'learnable_decay':False,'learnable_threshold':True,'readout':'integrator','learning_rate':.003,
      'batch_size':4,'weight_decay':1e-5,'dropout':0.,'optimizer':'Adam','spike_regularization':1e-4}
C=base_config(BASE,42)


class Toy:
    classes=('idle','square','triangle','circle','stroke'); window_size=6; rate=50.
    fingerprints={'toy':'v1'}; mixture=None
    def load(self,mode,split,final=False):
        n=20 if mode=='mixed' else 10
        rng=np.random.default_rng(42 if split=='train' else 43)
        return rng.integers(-8192,8192,(n,self.window_size,6),dtype=np.int16), np.arange(n)%5


def test_models():
    for variant in ({}, {'encoding':'direct'}, {'encoding':'direct','steps_per_sample':1},
                    {'surrogate_slope':2}, {'decay_mode':'per_neuron','threshold_mode':'per_neuron'},
                    {'readout':'recurrent_lif','readout_width':8}, {'readout':'leaky_integrator'}, {'batch_norm':True}):
        c={**C,**variant}; seed(42); m=SNN(c,6,50)
        x=torch.randn(4,m.steps,m.input_channels) if c['encoding']=='direct' else torch.randint(0,2,(4,m.steps,m.input_channels)).float()
        y,h=m(x); assert y.shape==(4,5) and torch.isfinite(y).all()
        assert all(torch.all((a==0)|(a==1)) for a in h)
        y.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        if c['decay_mode']=='per_neuron': assert all(n.beta_parameter.shape==(n.width,) for n in m.neurons)
        if c['threshold_mode']=='per_neuron': assert all(n.threshold_parameter.shape==(n.width,) for n in m.neurons)
        m.eval(); altered=x.clone(); altered[:,8 if m.steps>8 else 4:]+=1
        cutoff=8 if m.steps>8 else 4
        with torch.no_grad():
            _,a=m(x); _,b=m(altered)
            jump=1
            for spec,aa,bb in zip(m.specs,a,b):
                jump*=spec.stride; keep=(cutoff+jump-1)//jump
                torch.testing.assert_close(aa[:,:keep],bb[:,:keep],rtol=0,atol=0)
        if c['batch_norm']:
            with torch.no_grad():
                before=m(x)[0]; folded=fold_batch_norm(copy.deepcopy(m)); after=folded(x)[0]
                torch.testing.assert_close(before,after,rtol=1e-5,atol=1e-6)
        if c['encoding']=='direct': assert m.complexity()['dense_macs_per_window']>0
    for kind in ('pointwise','depthwise','separable_spike','recurrent'):
        c={**C,'layers':[{'type':kind,'width':8,'kernel':3,'stride':2,'dilation':2,'multiplier':2}]}
        m=SNN(c,6,50); y,h=m(torch.zeros(2,12,12)); assert y.shape==(2,5)
    print('PASS model variants, gradients, causality and BN folding')


def test_legacy():
    try: from models import SNN as Legacy
    except ModuleNotFoundError as e:
        if e.name!='models': raise
        print('SKIP legacy parity: run inside repository to test against models.py'); return
    seed(123); old=Legacy(BASE,6,50,5); seed(123); new=SNN(C,6,50,5)
    assert old.state_dict().keys()==new.state_dict().keys()
    for k,v in old.state_dict().items(): torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)
    x=torch.randint(0,2,(4,12,12)).float(); old.eval(); new.eval()
    y,h=old(x); yy,hh=new(x); torch.testing.assert_close(y,yy,rtol=1e-6,atol=1e-7)
    for a,b in zip(h,hh): torch.testing.assert_close(a,b,rtol=0,atol=0)
    print('PASS exact baseline initialization and inference parity with models.py')


def test_resume():
    d=Toy(); device=torch.device('cpu'); cache=Cache(d,device,2)
    runtime={'workers':0,'scheduler':True,'grad_clip':1.}
    cfg={'seeds':[42],'max_parameters':40000,'variants':{'baseline':{},'direct':{'encoding':'direct'},'repeat':{}}}
    plan=plan_for(cfg,[('parent',BASE)],d); assert len(plan)==2
    for item in plan:
        with tempfile.TemporaryDirectory() as root:
            p=Path(root); a=p/'a'; b=p/'b'; a.mkdir(); b.mkdir()
            run_stage(item,d,cache,device,runtime,a,1,0,2)
            # Simulate interruption after first committed epoch, then resume within same stage.
            run_stage(item,d,cache,device,runtime,b,1,0,1)
            run_stage(item,d,cache,device,runtime,b,1,0,2)
            aa=torch.load(a/'latest.pt',weights_only=True); bb=torch.load(b/'latest.pt',weights_only=True)
            for k,v in aa['model'].items(): torch.testing.assert_close(v,bb['model'][k],rtol=0,atol=0)
            assert aa['scheduler']==bb['scheduler']
            assert [r['validation'] for r in aa['history']]==[r['validation'] for r in bb['history']]
            run_stage(item,d,cache,device,runtime,b,2,2,3)
            assert len(read(b/'history.json'))==3
    print('PASS deterministic plan, encoding cache, training, checkpoint resume and stage continuation')


if __name__=='__main__':
    torch.set_num_threads(1); test_models(); test_legacy(); test_resume(); print('V3 smoke tests passed.')
