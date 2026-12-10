#!/usr/bin/env python3
"""CPU reproducibility sweep of the four selected SNN configurations.

Place inside EmbeddedFinalAssignment/SNN/ and run:
    python sweep_snn_gyro_seeds.py

Standalone: uses the existing repository dataset/sampler/test preprocessing,
not train_snn_gyro_noise.py. Defaults to 12 concurrent processes sharing 30 distinct logical CPUs
(six workers get 3 CPUs and six get 2). Keeps the original O:A ratio of 1:4 among non-synthetic draws.
Each model starts from scratch. Selection uses validation only. Test recordings
are preprocessed once, never used for training or checkpoint selection.
"""
import os
# Set before importing NumPy/PyTorch; each worker is also CPU-affinity limited.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "3"
import argparse
import csv
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
MODES = ("FIR", "IIR", "unfiltered")
Q12 = 4096
I16 = (-32768, 32767)
I32 = (-2147483648, 2147483647)
BASELINE = ROOT / "VitisFiles/hls/SNN/direct_weights.h"
BETA = 28824


def quant(x, limits):
    """Quantization-aware training: Q12 forward, straight-through gradient."""
    code = (x.detach() * Q12).round().clamp(*limits) / Q12
    return code + (x - x.detach())


def round_q12(x):
    code = (x.detach() * Q12).round() / Q12
    return code + (x - x.detach())


class FixedLIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, drive, threshold):
        # drive [T,B,C], real units, exactly on Q12 grid.
        # Same two round-to-even steps, Q8 state, reset-to-zero and
        # comparison as VitisFiles/hls/SNN/SNN.cpp.
        state = torch.zeros_like(drive[0], dtype=torch.float64)
        voltage = torch.empty_like(drive, dtype=torch.float32)
        spikes = torch.empty_like(voltage)
        gate = threshold.detach().double() * Q12
        for t, current in enumerate(drive.unbind(0)):
            state = (((state * BETA / 2048).round() + current * Q12) / 16).round().clamp(*I16)
            fire = state * 16 >= gate
            voltage[t] = state / 256
            spikes[t] = fire
            state = state.masked_fill(fire, 0)
        ctx.save_for_backward(voltage, spikes, threshold)
        ctx.drive_dtype = drive.dtype
        return spikes

    @staticmethod
    def backward(ctx, grad):
        voltage, spikes, threshold = ctx.saved_tensors
        local = grad / (1 + 10 * (voltage - threshold).abs()).square()
        carry = torch.zeros_like(voltage[0])
        out = torch.empty_like(voltage)
        for t in range(len(voltage)-1, -1, -1):
            out[t] = local[t] + carry * (1 - spikes[t])
            carry = out[t] * (BETA / 32768)
        return out.to(ctx.drive_dtype), -local.sum().to(threshold.dtype)


class DirectSNN(nn.Module):
    """Exactly the deployed 14,208-parameter topology, no rate encoder."""
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(6, 40, 9, groups=2)
        self.b = nn.Conv1d(40, 40, 1)
        self.c = nn.Conv1d(40, 40, 7, dilation=3)
        self.readout = nn.Linear(40, 5)
        self.threshold = nn.Parameter(torch.full((3,), math.log((.5-.05)/(4-.5))))

    def thresholds(self):
        return .05 + 3.95 * self.threshold.sigmoid()

    @staticmethod
    def conv_drive(x, layer, fractional):
        # Fractional input needs full precision before ties-to-even rounding.
        # Subsequent spike*Q12 convolutions have integer sums < 2**24.
        w = quant(layer.weight, I16)
        pad = (layer.kernel_size[0] - 1) * layer.dilation[0]
        if fractional:
            dot = F.conv1d(F.pad(x.double(), (pad, 0)), w.double(),
                           dilation=layer.dilation, groups=layer.groups)
            dot = round_q12(dot)
        else:
            dot = F.conv1d(F.pad(x.float(), (pad, 0)), w.float(),
                           dilation=layer.dilation, groups=layer.groups).double()
        return (dot + quant(layer.bias.double(), I32)[None, :, None]).clamp(I32[0]/Q12, I32[1]/Q12)

    def forward(self, x, trace=False):
        # x [B,147,6] in signed Q12 integers, AX AY AZ GX GY GZ.
        x = x.transpose(1, 2).double().repeat_interleave(2, dim=2) / Q12
        gates = quant(self.thresholds(), I16)
        # Trace is useful for independent integer verification.
        hidden = []
        for i, layer in enumerate((self.a, self.b, self.c)):
            drive = self.conv_drive(x, layer, fractional=(i == 0))
            x = FixedLIF.apply(drive.permute(2, 0, 1).contiguous(), gates[i]).permute(1, 2, 0)
            hidden.append(x)
        dot = F.linear(x.transpose(1, 2), quant(self.readout.weight, I16)).double()
        drive = (dot + quant(self.readout.bias.double(), I32)).clamp(I32[0]/Q12, I32[1]/Q12)
        scores = drive.sum(1).clamp(I32[0]/Q12, I32[1]/Q12)
        rate = torch.stack([h.mean() for h in hidden]).mean()
        return scores, hidden if trace else rate


def augment_gyro(x, noise, mu, gain, rng, granularity):
    """Multiplicative uniform noise on physical gyro; acceleration unchanged.

    q12 = (q6 - mu_q6)*gain_q20/2**14, so applying gain to physical
    gyro instead of its centered Q12 value requires undoing the offset.
    Operate at the model input (after filtering), not on raw ADC captures.
    """
    if noise == 0:
        return x
    x = x.clone()
    gyro = x[..., 3:].double()
    offset = mu * gain / 16384
    shape = gyro.shape if granularity == "sample" else (gyro.shape[0], 1, 3)
    factor = 1 + (2 * torch.rand(shape, dtype=torch.float64, device=x.device, generator=rng) - 1) * noise
    q = (gyro + offset) * factor - offset
    # RTL normalization rounds half away from zero and saturates to int16.
    q = q.sign() * (q.abs() + .5).floor()
    x[..., 3:] = q.clamp(*I16).to(x.dtype)
    return x


def exact_reference(model, windows):
    """Independent integer replay for a small parity test, not used in training."""
    def codes(p, bounds):
        return np.rint(p.detach().cpu().double().numpy() * Q12).clip(*bounds).astype(np.int64)
    def rd(x, denom):
        q, r = np.divmod(x, denom)
        return q + ((2*r > denom) | ((2*r == denom) & (q % 2 != 0)))
    x = np.repeat(windows.astype(np.int64), 2, axis=1)
    gates = codes(model.thresholds(), I16)
    hidden = []
    for i, layer in enumerate((model.a, model.b, model.c)):
        w = codes(layer.weight, I16)
        b = codes(layer.bias, I32)
        k, d, g = layer.kernel_size[0], layer.dilation[0], layer.groups
        h = (k-1)*d
        padded = np.pad(x, ((0,0),(h,0),(0,0)))
        taps = np.lib.stride_tricks.sliding_window_view(padded, h+1, axis=1)[..., ::d]
        pieces = []
        for j in range(g):
            cin, cout = x.shape[2]//g, len(w)//g
            a = taps[:, :, j*cin:(j+1)*cin, :].reshape(x.shape[0], x.shape[1], -1)
            ww = w[j*cout:(j+1)*cout].reshape(cout, -1)
            pieces.append(a @ ww.T)
        dot = np.concatenate(pieces, axis=-1)
        if i == 0:
            dot = rd(dot, Q12)
        drive = (dot+b).clip(*I32)
        state = np.zeros_like(drive[:,0])
        x = np.empty_like(drive)
        for t in range(drive.shape[1]):
            state = rd(rd(state*BETA, 2048)+drive[:,t], 16).clip(*I16)
            fire = state*16 >= gates[i]
            x[:,t] = fire
            state = np.where(fire, 0, state)
        hidden.append(x)
    w = codes(model.readout.weight, I16)
    b = codes(model.readout.bias, I32)
    return (x @ w.T+b).clip(*I32).sum(1).clip(*I32), hidden


@torch.no_grad()
def verify_integer(model, windows, device):
    model.eval()
    sample = np.asarray(windows[:4], dtype=np.int16)
    scores, hidden = model(torch.from_numpy(sample).to(device), trace=True)
    expected, expected_hidden = exact_reference(model, sample)
    if not np.array_equal(np.rint(scores.cpu().numpy()*Q12), expected):
        raise RuntimeError("QAT scores do not match exact integer replay.")
    for got, want in zip(hidden, expected_hidden):
        if not np.array_equal(got.transpose(1,2).cpu().numpy(), want):
            raise RuntimeError("QAT spikes do not match exact integer replay.")


@torch.no_grad()
def predict(model, x, device, batch):
    model.eval()
    result = []
    for i in range(0, len(x), batch):
        scores, _ = model(torch.as_tensor(x[i:i+batch], device=device))
        result.append(scores.argmax(1).cpu().numpy())
    return np.concatenate(result)


def confusion(y, pred):
    return np.bincount(np.asarray(y, dtype=np.int64)*5 + pred, minlength=25).reshape(5,5)


def accuracy(cm):
    return float(np.trace(cm)/cm.sum())


def prepare_test(data, jobs):
    # Reuse the repository's real-test evaluator for identical cue alignment,
    # calibration, compensation, filtering, decimation and Q12 normalization.
    import evaluate_test as ev
    groups = [sorted((data/c).glob("*.csv")) for c in CLASSES]
    if not all(groups):
        raise FileNotFoundError(f"Missing one or more classes in {data}")
    paths = [p for group in groups for p in group]
    y = np.repeat(np.arange(5), [len(g) for g in groups])
    decimation, window, mu, gain = ev.hardware_settings()
    if window != 147 or set(ev.MODES) != set(MODES) or tuple(ev.CLASSES) != CLASSES:
        raise ValueError("Unexpected test window or class map.")
    constants = ev.preprocessing_constants(ev.DEFAULT_CAL)
    tasks = [(p, constants, decimation, window, mu, gain) for p in paths]
    result = []
    if jobs == 1:
        for t in tasks:
            result.append(ev.prepare_recording(t))
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context('spawn')) as pool:
            for item in pool.map(ev.prepare_recording, tasks, chunksize=4):
                result.append(item)
    views = np.stack([r[0] for r in result])
    return {m:views[:,tuple(ev.MODES).index(m)].copy() for m in MODES}, y, paths



# Set inter-op threads only once per spawned process, even with multiple jobs.
_worker_initialized = False


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train_trial(task):
    global _worker_initialized
    from PCFiles.dataset.training_dataset import Dataset
    from PCFiles.dataset.source_sampler import SourceBatchSampler
    from PCFiles.dataset.imu_hardware_settings import hardware_settings

    a, noise, synthetic, seed, cores, folder, test_path = task
    os.sched_setaffinity(0, set(cores))
    for tid in Path("/proc/self/task").iterdir():
        try:
            os.sched_setaffinity(int(tid.name), set(cores))
        except ProcessLookupError:
            pass
    torch.set_num_threads(len(cores))
    if not _worker_initialized:
        torch.set_num_interop_threads(1)
        _worker_initialized = True
    torch.random.default_generator.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cpu")
    rng = torch.Generator(device=device).manual_seed(seed + 100000)
    folder.mkdir(parents=True, exist_ok=False)
    d = Dataset(a.dataset)
    if d.window_size != 147 or tuple(d.classes) != CLASSES or tuple(d.channels) != ("ax", "ay", "az", "gx", "gy", "gz"):
        raise ValueError("Dataset does not match the deployed SNN contract.")
    if d.mixture is None:
        raise ValueError("Expected the repository O/A/S release dataset.")
    dec, window, hw_mu, hw_gain = hardware_settings()
    norm = d.normalization["modes"]["FIR"]
    mu, gain = np.asarray(norm["MU_Q6"]), np.asarray(norm["K_Q20"])
    if window != d.window_size or dec != d.decimation or not np.array_equal(mu, hw_mu) or not np.array_equal(gain, hw_gain):
        raise ValueError("Training export and hardware normalization/timing disagree.")
    mu = torch.as_tensor(mu[3:], dtype=torch.float64)
    gain = torch.as_tensor(gain[3:], dtype=torch.float64)
    if torch.any(gain == 0):
        raise ValueError("Zero gyro normalization gain.")
    train = d.splits == "train"
    if np.any(d.training_only[~train]) or np.any(d.categories[~train] != "O"):
        raise ValueError("Generated examples outside the training split.")
    # Maintain original 1:4 O:A ratio; replace proportional O and A draws.
    frac = {"O": (1-synthetic)/5, "A": 4*(1-synthetic)/5, "S": synthetic}
    raw, labels = d.load("mixed", "train")
    tx = torch.from_numpy(raw)
    labels = labels.astype(np.int64)
    ty = torch.from_numpy(labels)
    sources = np.repeat(d.categories[train], len(d.modes))
    weights = np.repeat(d.sampling_weights[train], len(d.modes))
    val = {m: d.load(m, "validation") for m in MODES}
    model = DirectSNN().to(device)
    assert sum(p.numel() for p in model.parameters()) == 14208
    verify_integer(model, val["FIR"][0], device)
    settings = dict(architecture="direct_mix_late_pointwise", parameters=14208,
                    seed=seed, epochs=a.epochs, steps=a.steps, batch_size=a.batch_size,
                    noise=noise, granularity="sample", fractions=frac, device="cpu",
                    threads=len(cores), logical_cpus=cores, beta_q15=BETA,
                    dataset_fingerprints=d.export_fingerprints)
    atomic_json(folder/"settings.json", settings)
    opt = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=3e-5)
    history, best_key = [], None
    best_path = folder/"best.pt"
    first_eligible = min(a.epochs-1, max(4, math.ceil(a.epochs*.6)-1))
    with (folder/"training.log").open("w", buffering=1) as log:
        for epoch in range(1, a.epochs+1):
            start = time.monotonic()
            model.train()
            sampler = SourceBatchSampler(sources, frac, a.batch_size, a.steps,
                                         seed*100003+epoch, weights=weights, labels=labels)
            total = torch.zeros((), device=device)
            for ix in sampler:
                x = augment_gyro(tx[ix], noise, mu, gain, rng, "sample")
                y = ty[ix]
                opt.zero_grad(set_to_none=True)
                scores, rate = model(x)
                loss = F.cross_entropy((scores/294).float(), y)
                (loss+1e-4*rate).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                total += loss.detach()
            sched.step()
            cm = {m: confusion(y, predict(model, x, device, a.batch_size)) for m,(x,y) in val.items()}
            two = cm["FIR"] + cm["IIR"]
            recall = two.diagonal()/two.sum(1)
            row = dict(epoch=epoch, loss=float(total.item()/a.steps), accuracy=accuracy(two),
                       square=float(recall[1]), triangle=float(recall[2]),
                       by_mode={m: accuracy(z) for m,z in cm.items()},
                       seconds=time.monotonic()-start)
            history.append(row)
            tail = history[-5:]
            key = (min(min(r["square"],r["triangle"]) for r in tail),
                   sum(r["accuracy"] for r in tail)/len(tail), -epoch)
            if epoch-1 >= first_eligible and (best_key is None or key > best_key):
                best_key = key
                torch.save(dict(model=model.state_dict(), epoch=epoch, settings=settings), best_path)
            atomic_json(folder/"history.json", history)
            log.write(f"{epoch:03d}/{a.epochs:03d} loss={row['loss']:.4f} validation FIR/IIR={row['accuracy']:.2%} ({row['seconds']:.1f}s)\n")
    torch.save(dict(model=model.state_dict(), epoch=a.epochs, settings=settings), folder/"last.pt")
    ck = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    verify_integer(model, val["FIR"][0], device)
    # Only open independent test arrays AFTER model/epoch selection.
    with np.load(test_path, allow_pickle=False) as data:
        y = data["labels"]
        verify_integer(model, data["FIR"], device)
        cms = {m: confusion(y, predict(model, data[m], device, a.batch_size)) for m in MODES}
        results = {m: accuracy(cms[m]) for m in MODES}
        pooled = cms["FIR"] + cms["IIR"]
        recall = dict(zip(CLASSES, (pooled.diagonal()/pooled.sum(1)).tolist()))
    results["FIR/IIR"] = (results["FIR"] + results["IIR"])/2
    results["all modes"] = sum(results[m] for m in MODES)/3
    result = dict(noise=noise, synthetic=synthetic, seed=seed, recall_FIR_IIR=recall, selected_epoch=ck["epoch"],
                  validation=history[ck["epoch"]-1]["accuracy"], recordings=len(y), **results)
    atomic_json(folder/"test_results.json", result)
    return result


CONFIGS = ((0.0, 1/3), (0.2, 1/3), (0.2, 0.5), (0.5, 0.5))
SEEDS = (41, 42, 43)
COLUMNS = ("FIR", "IIR", "unfiltered", "FIR/IIR", "all modes")


def load_seed44(a, results):
    """Use only the previous CPU sweep's compatible local seed 44 records."""
    prior = []
    for noise, syn in CONFIGS:
        folder = a.previous / f"synthetic{round(syn*100):02d}_noise{round(noise*100):02d}"
        try:
            settings = json.loads((folder/"settings.json").read_text())
            r = json.loads((folder/"test_results.json").read_text())
            current_folder = a.out / f"synthetic{round(syn*100):02d}_noise{round(noise*100):02d}_seed41"
            current = json.loads((current_folder/"settings.json").read_text())
            keys = ("architecture", "parameters", "epochs", "steps", "batch_size", "noise", "granularity", "fractions", "device", "beta_q15", "dataset_fingerprints")
            if settings["seed"] != 44 or any(settings[k] != current[k] for k in keys):
                raise ValueError("Training settings or dataset fingerprints differ")
            if not math.isclose(r["noise"], noise) or not math.isclose(r["synthetic"], syn):
                raise ValueError("Noise/synthetic settings differ")
            if any(not 0 <= float(r[m]) <= 1 for m in COLUMNS):
                raise ValueError("Invalid accuracy")
            # Check the actual normalized test arrays, not just recording count.
            with np.load(a.previous/"test_windows.npz", allow_pickle=False) as old, np.load(a.out/"test_windows.npz", allow_pickle=False) as new:
                if any(not np.array_equal(old[k], new[k]) for k in ("labels", *MODES)):
                    raise ValueError("Test arrays differ")
            prior.append(dict(r, seed=44, reused=True))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Seed 44 not reused for noise={noise:.0%}, synthetic={syn:.1%}: {exc}", file=sys.stderr)
    return prior


def summarize(results):
    summaries = []
    for noise, syn in CONFIGS:
        rows = sorted((r for r in results if r["noise"] == noise and r["synthetic"] == syn), key=lambda r:r["seed"])
        if not rows:
            continue
        v = np.array([r["FIR/IIR"] for r in rows])
        rec = [r["recall_FIR_IIR"] for r in rows if "recall_FIR_IIR" in r]
        summaries.append(dict(noise=noise, synthetic=syn, n=len(rows),
            by_seed={str(r["seed"]):r["FIR/IIR"] for r in rows},
            mean={m:float(np.mean([r[m] for r in rows])) for m in COLUMNS},
            sample_std=float(v.std(ddof=1)) if len(v)>1 else None,
            worst=float(v.min()), best=float(v.max()),
            recall_n=len(rec), mean_recall_FIR_IIR={c:float(np.mean([r[c] for r in rec])) for c in CLASSES} if rec else {}))
    return summaries


def main():
    from PCFiles.dataset.training_dataset import DEFAULT_DATASET, ensure_dataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--test-data", type=Path, default=ROOT/"TestData/raw")
    parser.add_argument("--out", type=Path, default=ROOT/".build/snn-gyro-seed-sweep")
    parser.add_argument("--previous", type=Path, default=ROOT/".build/snn-gyro-synthetic-sweep")
    parser.add_argument("--cores", type=int, default=30, help="Total logical CPU budget across workers")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-seed44", action="store_true", help="Do not include prior seed 44 results")
    parser.add_argument("--quiet", action="store_true", help="Suppress intermediate progress")
    a = parser.parse_args()
    if not 1 <= a.workers <= 12 or min(a.epochs,a.steps,a.batch_size)<1 or a.cores<a.workers:
        parser.error("Workers must be 1..12, cores >= workers, and other counts positive.")
    if not hasattr(os, "sched_getaffinity"):
        parser.error("This script requires Linux CPU affinity support.")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < a.cores:
        parser.error(f"Only {len(cpus)} logical CPUs are available; {a.cores} requested.")
    cpus = cpus[:a.cores]
    q, remainder = divmod(a.cores, a.workers)
    # Interleave extra-core allocations, giving six workers three and six two by default.
    sizes = [q + ((i+1)*remainder//a.workers - i*remainder//a.workers) for i in range(a.workers)]
    slots, pos = [], 0
    for n in sizes:
        slots.append(cpus[pos:pos+n]); pos += n
    a.out = a.out.resolve()
    a.previous = a.previous.resolve()
    if a.out.exists() and any(a.out.iterdir()):
        parser.error(f"Output directory is not empty: {a.out}; choose a new --out.")
    a.out.mkdir(parents=True, exist_ok=True)
    a.dataset = ensure_dataset(a.dataset)
    a.test_data = a.test_data.resolve()
    if not a.quiet:
        print(f"Preprocessing test recordings; {a.workers} workers / {a.cores} logical CPUs (allocation {sizes}).", flush=True)
    test, labels, _ = prepare_test(a.test_data, 1)
    test_path = a.out/"test_windows.npz"
    np.savez(test_path, labels=labels, **test)
    if len(labels)!=500:
        print(f"Warning: expected 500 test recordings, found {len(labels)}.", file=sys.stderr)
    combos = [(noise,syn,seed) for noise,syn in CONFIGS for seed in SEEDS]
    results, failures = [], []
    from concurrent.futures import as_completed
    if not a.quiet:
        print(f"Starting {len(combos)} trials; epoch logs in {a.out}.", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as pool:
        for start in range(0,len(combos),a.workers):
            futures = {}
            for slot,(noise,syn,seed) in enumerate(combos[start:start+a.workers]):
                folder = a.out/f"synthetic{round(syn*100):02d}_noise{round(noise*100):02d}_seed{seed}"
                task = (a,noise,syn,seed,slots[slot],folder,test_path)
                futures[pool.submit(train_trial,task)] = (noise,syn,seed)
            for future in as_completed(futures):
                noise,syn,seed = futures[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    failures.append(dict(noise=noise,synthetic=syn,seed=seed,error=repr(exc)))
                if not a.quiet:
                    print(f"Finished {len(results)+len(failures)}/{len(combos)} trials (failed: {len(failures)}).", flush=True)
                atomic_json(a.out/"sweep_results.json",dict(results=sorted(results,key=lambda r:(r["synthetic"],r["noise"],r["seed"])),failures=failures))
    if not a.no_seed44:
        results.extend(load_seed44(a, results))
    results.sort(key=lambda r:(r["synthetic"],r["noise"],r["seed"]))
    summary = summarize(results)
    atomic_json(a.out/"sweep_results.json",dict(results=results,summary=summary,failures=failures))
    with (a.out/"sweep_results.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise_percent","synthetic_percent","seed","reused",*COLUMNS,*CLASSES])
        for r in results:
            writer.writerow([round(r["noise"]*100),round(r["synthetic"]*100,4),r["seed"],r.get("reused",False),*[r[m] for m in COLUMNS],*[r.get("recall_FIR_IIR",{}).get(c,"") for c in CLASSES]])
    print("\nFIR/IIR accuracy per seed; SD = sample standard deviation (percentage points).")
    print(f"{'Synthetic':>10} {'Noise':>7} {'Seed 41':>9} {'Seed 42':>9} {'Seed 43':>9} {'Seed 44*':>9} {'Mean':>9} {'SD pp':>7} {'Worst':>9} {'All mean':>9} {'N':>3}")
    print("-"*106)
    def pct(v): return f"{v:.2%}" if v is not None else "--"
    for r in summary:
        by = r["by_seed"]
        sd = f"{100*r['sample_std']:.2f}" if r["sample_std"] is not None else "--"
        print(f"{r['synthetic']:>10.1%} {r['noise']:>7.0%}"+"".join(f" {pct(by.get(str(k))):>9}" for k in (41,42,43,44))+f" {pct(r['mean']['FIR/IIR']):>9} {sd:>7} {pct(r['worst']):>9} {pct(r['mean']['all modes']):>9} {r['n']:>3}")
    print("* Seed 44 reused from previous CPU sweep if settings and test inputs match.")
    if failures:
        for f in failures:
            print(f"Failed: noise={f['noise']:.0%}, synthetic={f['synthetic']:.1%}, seed={f['seed']}: {f['error']}",file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
