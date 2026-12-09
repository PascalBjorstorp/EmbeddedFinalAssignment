#!/usr/bin/env python3
"""Drop into EmbeddedFinalAssignment/SNN. Run with the repo's Python environment.

From the repo root:
  python SNN/sweep_architectures.py --jobs 15 --cpu-budget 30
  python SNN/sweep_architectures.py --device cuda --jobs 1 --out .build/snn-sweep-cuda
  python SNN/sweep_architectures.py --list

Default: 60 epochs, from scratch, preserved release-v2 split, real + augmented
only, 48 batches/epoch. Use a new --out when changing settings. Repeating an
identical command continues from the most recent completed epoch.
Architecture changes require a corresponding HLS datapath change and timing check.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT = ROOT / ".build/trainingData_OAS_v2/dataset.npz"
MODES = ("FIR", "IIR", "unfiltered")
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
RATE = 48.74062390896801
Q12 = 4096
I16 = (-32768, 32767)
I32 = (-2147483648, 2147483647)

# Block entries: width, kernel, dilation, stride, transform, LIF tau (ms).
def conv(w, k, d=1, s=1, tau=80):
    return w, k, d, s, "conv", tau

ARCH = {
    "baseline":        (conv(32, 7), conv(32, 7)),
    "compact_24":      (conv(24, 7), conv(24, 7)),
    "wide_input":      (conv(48, 7), conv(24, 7)),
    "wide_readout":    (conv(24, 7), conv(48, 7)),
    "small_local":     (conv(32, 3), conv(32, 5)),
    "wide_local":      (conv(32,11), conv(32, 5)),
    "wide_second":     (conv(32, 7), conv(32,11)),
    "dilated_d2":      (conv(32, 5), conv(32, 7, d=2)),
    "dilated_d4":      (conv(32, 7), conv(32, 7, d=4)),
    "two_scale":       (conv(32, 7), (32,7,4,1,"split",80)),
    "deep_bottleneck": (conv(32, 7), conv(16, 1), conv(32, 7, d=2)),
    "deep_pyramid":    (conv(20, 5), conv(24, 5), conv(32, 5, d=2)),
    "stride2":        (conv(32, 7), conv(32, 7, s=2)),
    "separable":      (conv(32, 7), (32,9,2,1,"separable",80)),
    "fast_slow_lif":  (conv(32, 7, tau=40), conv(32, 7, tau=160)),
}

def deps():
    global np, torch, nn, F, Dataset, SourceBatchSampler
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    sys.path.insert(0, str(ROOT))
    from PCFiles.dataset.training_dataset import Dataset
    from PCFiles.dataset.source_sampler import SourceBatchSampler

def build_model(name):
    class FixedLIF(torch.autograd.Function):
        @staticmethod
        def forward(ctx, drive, threshold, beta):
            gate = threshold.detach() * Q12
            voltage = torch.empty(drive.shape, device=drive.device, dtype=torch.float32)
            spikes = torch.empty_like(voltage)
            state = torch.zeros_like(drive[0])
            for i, current in enumerate((drive * Q12).unbind()):
                q8 = (((state * (beta / 2048)).round() + current) / 16).round().clamp(*I16)
                fired = q8 * 16 >= gate
                voltage[i] = q8 / 256
                spikes[i] = fired
                state = q8.masked_fill(fired, 0)
            ctx.save_for_backward(voltage, spikes, threshold)
            ctx.beta = beta
            return spikes

        @staticmethod
        def backward(ctx, grad):
            voltage, spikes, threshold = ctx.saved_tensors
            local = grad / (1 + 10 * (voltage - threshold).abs()).square()
            carry = torch.zeros_like(voltage[0])
            out = torch.empty_like(voltage)
            for i in range(len(voltage) - 1, -1, -1):
                out[i] = local[i] + carry * (1 - spikes[i])
                carry = out[i] * (ctx.beta / 32768)
            return out.double(), -local.sum(), None

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            cin, jump = 12, 1
            self.blocks = nn.ModuleList()
            self.betas = []
            for w,k,d,s,kind,tau in ARCH[name]:
                def layer(outgoing, dilation, groups=1):
                    return nn.Conv1d(cin,outgoing,k,stride=s,dilation=dilation,groups=groups)
                if kind == "split":
                    self.blocks.append(nn.ModuleList((layer(w//2,1),layer(w//2,d))))
                elif kind == "separable":
                    self.blocks.append(nn.ModuleList((layer(cin,d,cin),nn.Conv1d(cin,w,1))))
                else:
                    self.blocks.append(nn.ModuleList((layer(w,d),)))
                jump *= s
                self.betas.append(round(32768 * math.exp(-1000 / (RATE*2*tau) * jump)))
                cin = w
            self.readout = nn.Linear(cin, len(CLASSES))
            initial = torch.tensor((.5-.05)/3.95).logit()
            self.threshold = nn.Parameter(initial.repeat(len(self.blocks)))

        def thresholds(self):
            return .05 + 3.95 * self.threshold.sigmoid()

        def forward(self, encoded, trace=False):
            x = encoded.transpose(1,2).float()
            hidden = []
            for spec, block, beta, gate in zip(ARCH[name], self.blocks, self.betas, quant(self.thresholds(), I16)):
                kind = spec[4]
                if kind == "split":
                    y = torch.cat([conv_drive(x, b) for b in block],dim=1)
                elif kind == "separable":
                    mid = conv_drive(x,block[0]).clamp(I16[0]/Q12,I16[1]/Q12)
                    y = conv_drive(mid,block[1],fractional=True)
                else:
                    y = conv_drive(x,block[0])
                x = FixedLIF.apply(y.permute(2,0,1).contiguous(),gate,beta).permute(1,2,0)
                hidden.append(x)
            dots = F.linear(x.transpose(1,2),quant(self.readout.weight,I16)).double()
            drive = (dots + quant(self.readout.bias.double(),I32)).clamp(I32[0]/Q12,I32[1]/Q12)
            sums = drive.sum(1).clamp(I32[0]/Q12,I32[1]/Q12)
            return sums, hidden if trace else torch.stack([x.mean() for x in hidden]).mean(), x.shape[-1]

    return Model()

def quant(x, limits):
    z=(x.detach()*Q12).round().clamp(*limits)/Q12
    return z + (x-x.detach())

def conv_drive(x, layer, fractional=False):
    pad=(layer.kernel_size[0]-1)*layer.dilation[0]
    w=quant(layer.weight,I16)
    if fractional:
        dots=F.conv1d(F.pad(x.double(),(pad,0)),w.double(),stride=layer.stride,dilation=layer.dilation,groups=layer.groups)
        dots=quant(dots,(-2**47,2**47-1))
    else:
        # Keep binary inputs and Q12 weights exact; validate independently on CPU.
        dots=F.conv1d(F.pad(x,(pad,0)),w,stride=layer.stride,dilation=layer.dilation,groups=layer.groups).double()
    return (dots + quant(layer.bias.double(),I32)[None,:,None]).clamp(I32[0]/Q12,I32[1]/Q12)

def encode(x):
    values=x.to(torch.int32)
    inc=torch.stack((values,-values),dim=-1).flatten(-2).clamp(0,3*Q12).repeat_interleave(2,dim=1)
    n=inc.cumsum(dim=1,dtype=torch.int32)//(3*Q12)
    return torch.diff(n,dim=1,prepend=torch.zeros_like(n[:,:1])).bool()

def codes(x, limits):
    return np.rint(x.detach().double().cpu().numpy()*Q12).clip(*limits).astype(np.int64)

def rounddiv(x, divisor):
    q,r=np.divmod(x,divisor)
    return q + ((2*r>divisor)|((2*r==divisor)&(q%2!=0)))

def integer_affine(x, layer, fractional=False, depth=False):
    w,b=codes(layer.weight,I16),codes(layer.bias,I32)
    if isinstance(layer,nn.Linear):
        dot=x@w.T
    else:
        k,d,s,g=layer.kernel_size[0],layer.dilation[0],layer.stride[0],layer.groups
        h=(k-1)*d
        xp=np.pad(x,((0,0),(h,0),(0,0))) if h else x
        taps=np.lib.stride_tricks.sliding_window_view(xp,h+1,axis=1)[:,::s,:,::d]
        if g>1:
            dot=np.einsum("btck,ck->btc",taps,w[:,0,:],optimize=False)
        else:
            dot=taps.reshape(*taps.shape[:2],-1)@w.reshape(len(w),-1).T
    if fractional:
        dot=rounddiv(dot,Q12)
    return (dot+b).clip(*(I16 if depth else I32))

def integer_scores(model,name,encoded,trace=False):
    x=encoded.cpu().numpy().astype(np.int64)
    hidden=[]
    for spec,layers,beta,gate in zip(ARCH[name], model.blocks, model.betas, codes(model.thresholds(),I16)):
        kind=spec[4]
        if kind=="split":
            drive=np.concatenate([integer_affine(x,l) for l in layers],axis=2)
        elif kind=="separable":
            drive=integer_affine(integer_affine(x,layers[0],depth=True),layers[1],fractional=True)
        else:
            drive=integer_affine(x,layers[0])
        x=np.empty_like(drive)
        state=np.zeros_like(drive[:,0])
        for i,current in enumerate(drive.swapaxes(0,1)):
            state=rounddiv(rounddiv(state*beta,2048)+current,16).clip(*I16)
            fire=state*16>=gate
            x[:,i]=fire
            state=np.where(fire,0,state)
        if trace:
            hidden.append(x)
    return integer_affine(x,model.readout).sum(1).clip(*I32),hidden

def dump(path, obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def checkpoint(path,obj):
    tmp=path.with_suffix(".pt.tmp")
    torch.save(obj,tmp)
    tmp.replace(path)

def batches(x):
    return torch.cat([encode(torch.from_numpy(part)) for part in np.array_split(x, max(1,(len(x)+127)//128))])

def worker(a):
    deps()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if a.device=="cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment. Try --device cpu.")
    device=torch.device(a.device)
    d=Dataset(a.dataset)
    if d.window_size!=147 or d.classes!=CLASSES or set(d.modes)!=set(MODES):
        raise SystemExit("Expected the repository's 147×6 signed-Q12 export and class map.")
    tmask=d.splits=="train"
    if np.any(d.training_only[~tmask]) or np.any(d.categories[~tmask]!="O"):
        raise ValueError("Non-real or training-only examples found outside training.")
    counts={c:int(np.sum(d.categories[tmask]==c)) for c in ("O","A","S")}
    if not counts["A"] or (a.include_synthetic and not counts["S"]):
        raise ValueError("Use the release-v2 mixture export, not trainingData_mixed/dataset.npz.")
    cp=a.out
    cp.mkdir(parents=True,exist_ok=True)
    spec={"arch":ARCH[a.worker],"config":a.worker,"seed":a.seed,"dataset":d.export_fingerprints,
          "epochs":a.epochs,"steps":a.steps,"batch_size":a.batch_size,
          "include_synthetic":a.include_synthetic,"device":a.device,"threads":a.threads,
          "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    spec=json.loads(json.dumps(spec))
    manifest=cp/"run.json"
    if manifest.exists() and json.loads(manifest.read_text())!=spec:
        raise ValueError(f"{cp} settings changed. Use a new --out or restore the original settings.")
    dump(manifest,spec)
    if (cp/"done.json").is_file():
        return
    frac=dict(d.mixture["fractions"]) if a.include_synthetic else {"O":.5,"A":.5,"S":0.}
    selected=tmask & np.isin(d.categories,[c for c,p in frac.items() if p>0])
    idx=np.repeat(selected[tmask],len(d.modes))
    raw,labels=d.load("mixed","train")
    tx=batches(raw[idx]); del raw
    labels=labels[idx].astype(np.int64)
    ty=torch.from_numpy(labels)
    sources=np.repeat(d.categories[selected],len(d.modes))
    weights=np.repeat(d.sampling_weights[selected],len(d.modes))
    val={}
    for mode in MODES:
        x,y=d.load(mode,"validation")
        val[mode]=(batches(x),y.astype(np.int64))
    model=build_model(a.worker).to(device)
    params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=3e-5)
    history=[]
    prior=sorted(cp.glob("epoch_*.pt"))
    if prior:
        ck=torch.load(prior[-1],weights_only=True,map_location=device)
        if ck["settings"]!=spec:
            raise ValueError("Checkpoint does not match run settings.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"]); history=ck["history"]
    print(f"{a.worker} seed {a.seed}: {params:,} params; train records O/A/S {counts}; "
          f"sampling {frac}; {len(val['FIR'][1])} validation windows per mode; resume epoch {len(history)}",flush=True)
    # Verify both the hidden spikes and signed scores on fixed reference examples.
    model.eval()
    with torch.no_grad():
        vb=val["FIR"][0][:8]
        score,hidden,_=model(vb.to(device),trace=True)
        exact,exact_hidden=integer_scores(model,a.worker,vb,trace=True)
        if (not np.array_equal((score.cpu().numpy()*Q12).round(),exact)
            or any(not np.array_equal(x.transpose(1,2).cpu().numpy(),y) for x,y in zip(hidden,exact_hidden))):
            raise RuntimeError("QAT forward does not match the independent integer replay on this device.")

    for epoch in range(len(history)+1,a.epochs+1):
        start=time.monotonic()
        model.train()
        sampler=SourceBatchSampler(sources,frac,a.batch_size,a.steps,a.seed*100003+epoch,
                                   weights=weights,labels=labels)
        total_loss=torch.zeros((),device=device)
        lr=opt.param_groups[0]["lr"]
        for ix in sampler:
            opt.zero_grad(set_to_none=True)
            out,rate,ticks=model(tx[ix].to(device))
            loss=F.cross_entropy((out/ticks).float(),ty[ix].to(device))
            (loss+1e-4*rate).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            total_loss+=loss.detach()
        sched.step()
        model.eval()
        cm={}
        with torch.no_grad():
            for mode,(vx,vy) in val.items():
                scores=np.concatenate([integer_scores(model,a.worker,z)[0] for z in vx.split(32)])
                pred=scores.argmax(1)
                cm[mode]=np.bincount(vy*5+pred,minlength=25).reshape(5,5)
        two=cm["FIR"]+cm["IIR"]
        recall=two.diagonal()/two.sum(1)
        row={"epoch":epoch,"train_loss":float(total_loss.item()/a.steps),"lr":lr,
             "accuracy":float(two.trace()/two.sum()),"square":float(recall[1]),"triangle":float(recall[2]),
             "by_mode_accuracy":{m:float(z.trace()/z.sum()) for m,z in cm.items()},
             "confusion":{m:z.tolist() for m,z in cm.items()},
             "seconds":round(time.monotonic()-start,2)}
        history.append(row)
        checkpoint(cp/f"epoch_{epoch:04}.pt",{"settings":spec,"history":history,
                   "model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":sched.state_dict()})
        dump(cp/"history.json",history)
        print(f"{epoch:03d}/{a.epochs:03d} loss={row['train_loss']:.4f} "
              f"fixed FIR/IIR={row['accuracy']:.2%} Sq={row['square']:.2%} "
              f"Tri={row['triangle']:.2%} ({row['seconds']}s)",flush=True)
    # Use settled performance late in the run, not the best single accuracy spike.
    def key(i):
        tail=history[max(0,i-4):i+1]
        return (min(min(r["square"],r["triangle"]) for r in tail),
                sum(r["accuracy"] for r in tail)/len(tail),-i)
    start=min(len(history)-1,max(4,math.ceil(a.epochs*.6)-1))
    i=max(range(start,len(history)),key=key)
    r=history[i]
    p=cp/f"epoch_{r['epoch']:04}.pt"
    dump(cp/"done.json",{k:r[k] for k in ("epoch","accuracy","square","triangle")}|
         {"config":a.worker,"seed":a.seed,"parameters":params,"shape_floor":key(i)[0],
          "tail_accuracy":key(i)[1],"checkpoint":p.name,"source_records":counts})

def report(out, expected):
    runs=[]
    for config,seed in expected:
        p=out/f"{config}_s{seed}"/"done.json"
        if p.is_file():
            r=json.loads(p.read_text())
            r["checkpoint"]=str(p.parent.name+"/"+r["checkpoint"])
            runs.append(r)
    if not runs:
        return
    runs.sort(key=lambda r:(-r["shape_floor"],-r["tail_accuracy"],r["parameters"]))
    with (out/"leaderboard.csv").open("w",newline="") as f:
        keys=[k for k in runs[0] if k!="source_records"]
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        writer.writeheader(); writer.writerows(runs)
    from statistics import median
    agg=[]
    for config in dict.fromkeys(r["config"] for r in runs):
        group=[r for r in runs if r["config"]==config]
        base={r["seed"]:r for r in runs if r["config"]=="baseline"}
        paired=[(r,base[r["seed"]]) for r in group if r["seed"] in base]
        entry={"config":config,"completed_seeds":len(group),"expected_seeds":sum(c==config for c,_ in expected),
               "worst_shape_floor":min(r["shape_floor"] for r in group),
               "median_tail_accuracy":median(r["tail_accuracy"] for r in group),
               "median_square":median(r["square"] for r in group),
               "median_triangle":median(r["triangle"] for r in group),
               "parameters":group[0]["parameters"],
               "beats_baseline_both_every_seed":bool(len(paired)==sum(c==config for c,_ in expected)
                   and all(r["square"]>=b["square"] and r["triangle"]>b["triangle"]
                           and r["tail_accuracy"]>=b["tail_accuracy"] for r,b in paired))}
        agg.append(entry)
    agg.sort(key=lambda r:(r["completed_seeds"]!=r["expected_seeds"],-r["worst_shape_floor"],-r["median_tail_accuracy"],r["parameters"]))
    with (out/"architectures.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(agg[0]))
        writer.writeheader(); writer.writerows(agg)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib to generate validation_curves.png.")
    else:
        fig,axes=plt.subplots(2,2,figsize=(14,9),layout="constrained")
        for r in runs:
            hist=json.loads((out/Path(r["checkpoint"]).parent/"history.json").read_text())
            for ax,k,title in zip(axes.flat,("accuracy","square","triangle","train_loss"),
                                  ("FIR/IIR fixed-point validation","Square validation recall","Triangle validation recall","Training cross-entropy")):
                ax.plot([h["epoch"] for h in hist],[h[k]*(1 if k=="train_loss" else 100) for h in hist],
                        label=f'{r["config"]} s{r["seed"]}',lw=1,alpha=.8)
                ax.set(title=title,xlabel="Epoch",ylabel="Loss" if k=="train_loss" else "%")
                ax.grid(alpha=.21)
        axes[0,0].legend(fontsize=6, ncol=2)
        fig.savefig(out/"validation_curves.png",dpi=140)
        plt.close(fig)
    print(f"Saved validation results for {len(runs)}/{len(expected)} runs in {out}",flush=True)

def launcher(a,names,seeds,parser):
    # Setup once, not 15 parallel downloads of the same release.
    sys.path.insert(0,str(ROOT))
    try:
        from PCFiles.dataset.training_dataset import Dataset
    except ImportError as e:
        parser.error(f"Place this file in SNN/ on current main and use a Python environment with torch and numpy: {e}")
    d=Dataset(a.dataset)
    count=int(((d.splits=="train")&(d.categories=="A")).sum())
    if not count:
        parser.error("Pass the release-v2 export (.build/trainingData_OAS_v2/dataset.npz), not the real-only legacy NPZ.")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.device=="cuda":
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is not available in this Python environment. Use the repo's GPU environment or --device cpu.")
    count_cpus=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    budget=min(a.cpu_budget,count_cpus)
    expected=[(n,s) for s in seeds for n in names]
    jobs=min(a.jobs if a.jobs else (1 if a.device=="cuda" else 15),budget,len(expected))
    if a.device=="cuda" and jobs>1:
        print(f"Warning: {jobs} jobs share one GPU's VRAM. Start with --jobs 1 if unsure.",flush=True)
    threads=min(a.threads,budget//jobs) if a.threads else max(1,min(2,budget//jobs))
    print(f"{jobs} concurrent {a.device} job(s) × {threads} CPU threads; {len(expected)} total runs",flush=True)
    env={**os.environ,"OMP_NUM_THREADS":str(threads),"OPENBLAS_NUM_THREADS":str(threads),
         "MKL_NUM_THREADS":str(threads),"NUMEXPR_NUM_THREADS":str(threads),
         "CUBLAS_WORKSPACE_CONFIG":":4096:8","PYTHONUNBUFFERED":"1"}
    pending=iter(expected)
    active={}
    failures=[]
    try:
        while True:
            while len(active)<jobs:
                task=next(pending,None)
                if task is None:
                    break
                n,seed=task
                out=a.out/f"{n}_s{seed}"
                out.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,str(Path(__file__).resolve()),"--worker",n,"--seed",str(seed),
                     "--dataset",str(a.dataset),"--out",str(out),"--device",a.device,
                     "--epochs",str(a.epochs),"--steps",str(a.steps),"--batch-size",str(a.batch_size),
                     "--threads",str(threads)]
                if a.include_synthetic:
                    cmd+=["--include-synthetic"]
                with (out/"train.log").open("a") as log:
                    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
                active[p]=out
                print(f"Started {out.name} (log: {out/'train.log'})",flush=True)
            if not active:
                break
            time.sleep(.5)
            for p,out in list(active.items()):
                code=p.poll()
                if code is not None:
                    active.pop(p)
                    print(f"{out.name}: {'finished' if code==0 else f'failed ({code}); see train.log'}",flush=True)
                    if code:
                        failures.append(out.name)
    except KeyboardInterrupt:
        for p in active:
            p.terminate()
        for p in active:
            try: p.wait(timeout=4)
            except subprocess.TimeoutExpired: p.kill()
        print("Stopped. Re-run the same command to resume from saved epochs.")
        report(a.out,expected)
        return 130
    report(a.out,expected)
    return 1 if failures else 0

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list",action="store_true",help="list the architecture IDs")
    parser.add_argument("--dataset",type=Path,default=DEFAULT)
    parser.add_argument("--out",type=Path,default=ROOT/".build/snn-architecture-sweep")
    parser.add_argument("--configs",default=",".join(ARCH),help="comma-separated subset of --list")
    parser.add_argument("--seeds",default="42",help="comma-separated seeds, e.g. 42,43,44")
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--steps",type=int,default=48)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--jobs",type=int,help="parallel trials (CPU 15, GPU 1 by default)")
    parser.add_argument("--cpu-budget",type=int,default=30)
    parser.add_argument("--threads",type=int,help="CPU threads/job, default at most 2")
    parser.add_argument("--include-synthetic",action="store_true",help="use repo O/A/S quotas instead of O/A only")
    parser.add_argument("--worker",choices=ARCH,help=argparse.SUPPRESS)
    parser.add_argument("--seed",type=int,help=argparse.SUPPRESS)
    a=parser.parse_args()
    if a.list:
        for k,v in ARCH.items(): print(k,":",v)
        return 0
    if min(a.epochs,a.steps,a.batch_size,a.cpu_budget,a.jobs if a.jobs is not None else 1,
           a.threads if a.threads is not None else 1)<1:
        parser.error("Epochs, steps, batch size, CPU budget, jobs and threads must be positive.")
    a.dataset=a.dataset.expanduser().resolve()
    a.out=a.out.expanduser().resolve()
    if a.worker:
        worker(a)
        return 0
    names=list(dict.fromkeys(x.strip() for x in a.configs.split(",") if x.strip()))
    try:
        seeds=list(dict.fromkeys(int(s) for s in a.seeds.split(",")))
    except ValueError:
        parser.error("Seeds must be comma-separated integers.")
    if not names or any(n not in ARCH for n in names) or any(not 0<=s<2**31 for s in seeds):
        parser.error("Use --list for valid config IDs; seeds must be nonnegative and below 2^31.")
    return launcher(a,names,seeds,parser)

if __name__=="__main__":
    raise SystemExit(main())
