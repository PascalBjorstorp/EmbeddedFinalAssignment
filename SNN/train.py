"""Train and evaluate one configuration while keeping test evaluation separate."""
import json
import math
import os
import random
import time
from pathlib import Path

# Needed by deterministic matrix multiplication on CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import MIXED, MODES
from metrics import Activity, classification, complexity
from models import SNN
from source_sampler import SourceBatchSampler


class BudgetReached(Exception):
    pass


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def device_for(request):
    if request == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if request == "cuda":
        raise RuntimeError("The installed PyTorch cannot access CUDA or ROCm.")
    return torch.device("cpu")


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = False


def loader(encoded, config, device, workers, *, shuffle=False):
    return DataLoader(encoded, batch_size=config["batch_size"], shuffle=shuffle,
                      num_workers=workers, persistent_workers=workers > 0,
                      pin_memory=device.type == "cuda",
                      generator=torch.Generator().manual_seed(config["seed"]))


def _epoch(model, batches, classes, device, *, optimizer=None, weights=None,
           clip=1.0, activity=False, deadline=None):
    learning = optimizer is not None
    model.train(learning)
    matrix = torch.zeros(len(classes)**2, dtype=torch.long, device=device)
    summed_loss = torch.zeros((), device=device)
    samples = 0
    observer = Activity(model, classes, device) if activity else None
    with torch.set_grad_enabled(learning):
        for x, y, saturated in batches:
            if deadline is not None and time.monotonic() >= deadline:
                raise BudgetReached
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if learning:
                optimizer.zero_grad(set_to_none=True)
            scores, hidden = model(x)
            loss = F.cross_entropy(scores, y, weight=weights, reduction="none").mean()
            if learning:
                objective = loss
                if model.config["spike_regularization"]:
                    firing = torch.stack([layer.mean() for layer in hidden]).mean()
                    objective = objective + model.config["spike_regularization"] * firing
                objective.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            summed_loss += loss.detach() * len(y)
            guessed = scores.argmax(1)
            matrix += torch.bincount(y * len(classes) + guessed, minlength=matrix.numel())
            samples += len(y)
            if observer:
                observer.add(x, hidden, y, saturated.to(device, non_blocking=True))
    result = classification(matrix.reshape(len(classes), -1).cpu().numpy(), classes)
    result["loss"] = float(summed_loss.cpu()) / samples
    if not math.isfinite(result["loss"]):
        raise FloatingPointError("Nonfinite loss.")
    if observer:
        result["activity"] = observer.report()
    return result


def _checkpoint(path, model, dataset, epoch, validation, weights):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "schema": 2, "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": model.config, "classes": list(dataset.classes), "channels": list(dataset.channels),
        "window_size": dataset.window_size, "nn_rate_hz": dataset.rate,
        "fingerprints": dataset.fingerprints, "best_epoch": epoch, "validation": validation,
        "class_weights": weights.detach().cpu() if weights is not None else None,
        "neurons": model.neuron_constants(),
    }, temporary)
    temporary.replace(path)


def load_checkpoint(path, dataset, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != 2 or saved["fingerprints"] != dataset.fingerprints:
        raise ValueError("Checkpoint is incompatible with this dataset or checkpoint schema.")
    model = SNN(saved["config"], dataset.window_size, saved["nn_rate_hz"], len(dataset.classes))
    model.load_state_dict(saved["state_dict"])
    return model.to(device), saved


def mode_loaders(cache, split, config, device, workers):
    return {mode: loader(cache.get(mode, split, config["rate_scale"], config["steps_per_sample"],
                                   final=split == "test"), config, device, workers)
            for mode in MODES}


def evaluate_modes(model, batches, classes, device, *, weights=None, activity=False, deadline=None):
    by_mode = {mode: _epoch(model, mode_batches, classes, device,
                            weights=weights, activity=activity, deadline=deadline)
               for mode, mode_batches in batches.items()}
    result = {"by_mode": by_mode}
    for metric in ("loss", "accuracy", "macro_f1", "balanced_accuracy"):
        values = [entry[metric] for entry in by_mode.values()]
        result[metric] = float(np.mean(values))
        if metric != "loss":
            result[f"worst_{metric}"] = min(values)
            result[f"std_{metric}"] = float(np.std(values))
    if activity:
        costs = complexity(model)
        event_cost = "potential_event_synaptic_accumulations_per_window"
        reports = [entry["activity"] for entry in by_mode.values()]
        result["activity"] = {key: np.mean([report[key] for report in reports], axis=0).tolist()
                              for key, value in reports[0].items() if key != "dead_neurons"
                              and not isinstance(value, dict)}
        for entry in by_mode.values():
            entry["complexity"] = {**costs, event_cost: entry["activity"][event_cost]}
    return result


def training_loader(train,dataset,config,device,workers):
    """One common O/A/S loader for both conventional and staged search."""
    mixture=getattr(dataset,"mixture",None)
    if mixture is None:
        return loader(train,config,device,workers,shuffle=True),None,len(train)
    sources=np.repeat(dataset.categories[dataset.splits=="train"],len(dataset.modes))
    assert len(sources)==len(train)
    steps=int(mixture["steps_per_epoch"])
    sampler=SourceBatchSampler(sources,mixture["fractions"],config["batch_size"],steps,config["seed"])
    batches=DataLoader(train,batch_sampler=sampler,num_workers=workers,
                       persistent_workers=workers>0,pin_memory=device.type=="cuda")
    return batches,sampler,steps*config["batch_size"]


def training_weights(train,dataset,sampler,device):
    if sampler is None:
        counts=torch.bincount(train.tensors[1],minlength=len(dataset.classes)).float()
    else:
        counts=sum(float(f)*torch.bincount(train.tensors[1][idx],minlength=len(dataset.classes)).float()/len(idx)
                   for f,idx in zip(sampler.fractions,sampler.pools) if f>0)
    return (counts.sum()/(len(counts)*counts)).to(device)


def train_trial(config, dataset, cache, device, runtime, directory, trial, deadline=None, *, on_epoch=None):
    """Keep the best validation checkpoint and write each completed epoch promptly."""
    seed_training(config["seed"])
    started = time.monotonic()
    workers = runtime["workers"]
    train = cache.get(MIXED, "train", config["rate_scale"], config["steps_per_sample"])
    train_batches, sampler, train_count = training_loader(train,dataset,config,device,workers)
    val_batches = mode_loaders(cache, "validation", config, device, workers)
    val_count = sum(len(batches.dataset) for batches in val_batches.values())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = SNN(config, dataset.window_size, dataset.rate, len(dataset.classes)).to(device)
    cls = torch.optim.Adam if config["optimizer"] == "Adam" else torch.optim.AdamW
    optimizer = cls(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    schedule = None
    if runtime["scheduler"]:
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                               factor=0.5, patience=2)
    weights = training_weights(train,dataset,sampler,device) if runtime["class_weighting"] else None
    history, best, best_epoch = [], None, 0
    stop = "epochs"
    checkpoint = directory / "best.pt"
    for epoch in range(1, runtime["epochs"]+1):
        tick = time.monotonic()
        train_metrics = _epoch(model, train_batches, dataset.classes, device, optimizer=optimizer,
                               weights=weights, clip=runtime["grad_clip"], deadline=deadline)
        training_elapsed = time.monotonic() - tick
        val_metrics = evaluate_modes(model, val_batches, dataset.classes, device,
                                     weights=weights, deadline=deadline)
        elapsed = time.monotonic() - tick
        score = val_metrics["macro_f1"]
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics,
                        "seconds": elapsed, "windows_per_second": (train_count+val_count)/elapsed,
                        "training_windows_per_second": train_count/training_elapsed,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "source_draws_cumulative":None if sampler is None else sampler.audit()})
        rank = (score, val_metrics["worst_macro_f1"], -val_metrics["loss"])
        if best is None or rank > best:
            best, best_epoch = rank, epoch
            _checkpoint(checkpoint, model, dataset, epoch, val_metrics, weights)
        save_json(directory / "history.json", history)
        if on_epoch is not None:
            on_epoch(history[-1])
        trial.report(score, step=epoch)
        if epoch >= runtime["min_epochs"] and trial.should_prune():
            stop = "pruned"
            break
        if schedule:
            schedule.step(score)
        if epoch >= runtime["min_epochs"] and epoch - best_epoch >= runtime["patience"]:
            stop = "early_stopping"
            break

    costs = complexity(model)
    del optimizer, schedule, model
    model, saved = load_checkpoint(checkpoint, dataset, device)
    detailed = evaluate_modes(model, val_batches, dataset.classes, device, weights=weights, activity=True)
    peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
    return {
        "source_sampling": None if sampler is None else {"fractions":dataset.mixture["fractions"],"drawn":sampler.audit(),"steps_per_epoch":len(sampler)},
        "config": config, "best_epoch": best_epoch, "validation": detailed,
        "train": history[best_epoch-1]["train"], "complexity": costs,
        "epochs_completed": len(history), "stop_reason": stop, "seconds": time.monotonic()-started,
        "mean_epoch_seconds": float(np.mean([row["seconds"] for row in history])),
        "windows_per_second": float(np.mean([row["windows_per_second"] for row in history])),
        "training_windows_per_second": float(np.mean([row["training_windows_per_second"] for row in history])),
        "peak_gpu_mb": peak, "device": str(device), "neuron_constants": saved["neurons"],
    }
