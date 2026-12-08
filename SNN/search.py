#!/usr/bin/env python3
"""Run or resume an Optuna search using only the exported train and validation splits."""
import argparse
import json
import time
import traceback
import uuid
from pathlib import Path

import optuna
import torch
import yaml
from filelock import FileLock
from optuna.trial import TrialState

from dataset import DEFAULT_DATASET, MIXED, Dataset
from encoding import EncodingCache
from models import CONV_LAYER_TYPES, FAMILIES, READOUTS, SNN
from progress import SweepProgress
from results import digest, leaderboard, read_trials, refresh_tables, shortlist
from train import BudgetReached, device_for, save_json, train_trial

DEFINITION = 2
BASE = {
    "mode": MIXED, "seed": 42, "widths": [16], "kernel": 5, "dilation": 1, "stride": 1,
    "classifier_width": 0, "rate_scale": 4, "steps_per_sample": 1, "tau_ms": 80,
    "threshold": 1.0, "reset": "subtract", "learnable_decay": False,
    "learnable_threshold": False, "readout": "integrator", "learning_rate": 0.001,
    "batch_size": 32, "weight_decay": 0.0001, "dropout": 0.0, "optimizer": "AdamW",
    "spike_regularization": 0.0,
}
RUNTIME = {
    "epochs": 25, "min_epochs": 4, "patience": 6, "workers": 0, "cpu_threads": 2,
    "cache_mb": 160, "scheduler": True, "grad_clip": 1.0, "class_weighting": False,
}
FIXED = {"smoke", "robustness", "preprocessing", "controlled"}


def canonical(values):
    config = {**BASE, **values}
    for key in ("kernel", "dilation", "stride", "classifier_width"):
        if config["family"] != "conv":
            config[key] = BASE[key]
    if (config["family"] not in FAMILIES or config["mode"] != MIXED
            or config["readout"] not in READOUTS or config["reset"] not in {"subtract", "zero"}
            or config["optimizer"] not in {"Adam", "AdamW"} or not config["widths"]
            or any(w < 1 for w in config["widths"]) or config["tau_ms"] <= 0
            or config["threshold"] <= 0 or config["learning_rate"] <= 0
            or config["batch_size"] < 1 or not 0 <= config["dropout"] < 1
            or min(config["kernel"], config["dilation"], config["stride"], config["rate_scale"],
                   config["steps_per_sample"]) < 1 or config["classifier_width"] < 0):
        raise ValueError(f"Invalid trial settings: {config}")
    if "layer_types" in config:
        types = config["layer_types"]
        if (config["family"] != "conv" or not isinstance(types, list)
                or len(types) != len(config["widths"])
                or any(kind not in CONV_LAYER_TYPES for kind in types)):
            raise ValueError("Provide one conv or pointwise layer type per hidden width.")
    return config


def broad_config(trial, family, config):
    result = {**config.get("defaults", {}), "family": family}
    for key, choices in config["space"].items():
        result[key] = trial.suggest_categorical(key, choices)
    space = config["architectures"][family]
    depth = trial.suggest_categorical("depth", space["layers"])
    widths = space["widths"]
    width = trial.suggest_categorical("width", widths)
    pattern = "constant"
    if depth > 1 and (family == "fc" and width > min(widths) or family == "conv" and width < max(widths)):
        pattern = trial.suggest_categorical("width_pattern",
                                            ["constant", "decreasing" if family == "fc" else "increasing"])
    direction = {"constant": 0, "decreasing": -1, "increasing": 1}[pattern]
    result["widths"] = [widths[max(0, min(len(widths)-1, widths.index(width) + direction*i))]
                        for i in range(depth)]
    if family == "conv":
        for key in ("kernel", "dilation", "stride", "classifier_width"):
            result[key] = trial.suggest_categorical(key, space[key])
    return canonical(result)


def nearby(trial, name, grid, value):
    if all(isinstance(item, (int, float)) for item in grid):
        anchor = min(range(len(grid)), key=lambda i: abs(grid[i] - value))
        offset = trial.suggest_int(f"{name}_offset", -1, 1)
        return grid[max(0, min(len(grid)-1, anchor + offset))]
    return trial.suggest_categorical(name, grid)


def targeted_config(trial, family, config, anchors):
    options = [anchor for anchor in anchors if anchor["family"] == family]
    selected = trial.suggest_int("anchor", 0, len(options)-1)
    result = dict(options[selected])
    for key, grid in config.get("local_space", {}).items():
        result[key] = nearby(trial, key, grid, result[key])
    limits = config["local_architectures"][family]
    depth = nearby(trial, "depth", limits["layers"], len(result["widths"]))
    grid = limits["widths"]
    first = nearby(trial, "width", grid, result["widths"][0])
    old = result["widths"]
    result["widths"] = [
        min(grid, key=lambda width: abs(width - first * old[min(i, len(old)-1)] / old[0]))
        for i in range(depth)
    ]
    if family == "conv":
        for key in ("kernel", "dilation", "stride", "classifier_width"):
            result[key] = nearby(trial, key, limits[key], result[key])
    return canonical(result)


def fixed_plan(kind, config, anchors):
    defaults = config.get("defaults", {})
    if kind in {"robustness", "preprocessing"}:
        return [canonical({**anchor, "seed": seed}) for anchor in anchors for seed in config["seeds"]]
    if kind == "targeted":
        return [canonical(anchor) for anchor in anchors]
    if kind == "controlled":
        return [canonical({**defaults, **item, "seed": seed})
                for item in config["variants"] for seed in config["seeds"]]
    return [canonical({**defaults, **item}) for item in config.get("baselines", [])]


def trial_dir(directory, family, number):
    run = directory / "trials" / f"{family}-{number:04d}"
    run.mkdir(parents=True, exist_ok=True)
    return run


def close_trial(study, trial, run, state, status, result):
    record = {"id": run.name, "status": status, **result}
    save_json(run / "result.json", record)
    trial.set_user_attr("status", status)
    if state == TrialState.COMPLETE:
        study.tell(trial, record["validation"]["macro_f1"])
    else:
        study.tell(trial, state=state)


def recover(study, family, directory):
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        run = trial_dir(directory, family, trial.number)
        result_file = run / "result.json"
        # A termination between saving the result and finalizing SQLite can
        # be recovered without retraining a completed model.
        if result_file.exists():
            saved = json.loads(result_file.read_text())
            states = {"complete": TrialState.COMPLETE, "pruned": TrialState.PRUNED,
                      "duplicate": TrialState.PRUNED, "failed": TrialState.FAIL,
                      "interrupted": TrialState.FAIL}
            status = saved["status"]
            store = optuna.trial.Trial(study, trial._trial_id)
            close_trial(study, store, run, states[status], status, saved)
            continue
        store = optuna.trial.Trial(study, trial._trial_id)
        params = trial.user_attrs.get("trial_config")
        config_file = run / "config.json"
        if params is None and config_file.exists():
            params = json.loads(config_file.read_text())
            store.set_user_attr("trial_config", params)
            store.set_user_attr("key", digest(params))
        close_trial(study, store, run, TrialState.FAIL, "interrupted",
                    {"config": params or {}, "error": "Previous process stopped before finalizing trial."})


def run_search(args):
    config = yaml.safe_load(args.config.read_text())
    kind = config["kind"]
    if kind not in {"broad", "targeted", *FIXED}:
        raise ValueError(f"Unknown search kind {kind!r}.")
    dataset = Dataset(args.dataset or Path(config.get("dataset", DEFAULT_DATASET)), args.splits)
    runtime = {**RUNTIME, **config.get("training", {})}
    if args.epochs is not None:
        runtime["epochs"] = args.epochs
        runtime["min_epochs"] = min(runtime["min_epochs"], args.epochs)
    if min(runtime[key] for key in ("epochs", "min_epochs", "patience", "cpu_threads")) < 1:
        raise ValueError("Epoch limits, patience and CPU threads must be positive.")
    if runtime["min_epochs"] > runtime["epochs"] or min(runtime["workers"], runtime["cache_mb"]) < 0:
        raise ValueError("Check minimum epochs, data loader workers and cache size.")
    output = (args.results or Path(config["results"])).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".search.lock", timeout=0):
        manifest_path = output / "experiment.json"
        if manifest_path.exists() != args.resume:
            raise ValueError("Use --resume for an existing experiment or choose a new results directory.")
        source = args.source or config.get("source")
        settings = {"definition": DEFINITION, "config": config, "training": runtime,
                    "dataset": dataset.fingerprints, "source": str(Path(source).resolve()) if source else None}
        signature = digest(settings)
        if args.resume:
            experiment = json.loads(manifest_path.read_text())
            if experiment["signature"] != signature:
                raise ValueError("Dataset or experiment settings changed. Use a new results directory.")
        else:
            anchors = []
            if kind in {"targeted", "robustness", "preprocessing"}:
                if not source:
                    raise ValueError(f"{kind} requires a source experiment.")
                source_settings = json.loads((Path(source) / "experiment.json").read_text())
                if source_settings["dataset"] != dataset.fingerprints:
                    raise ValueError("Source experiment used a different dataset.")
                if source_settings["definition"] != DEFINITION:
                    raise ValueError("Source experiment must use mixed training and per-mode validation.")
                anchors = shortlist(Path(source), config["shortlist"])
            experiment = {**settings, "signature": signature, "id": uuid.uuid4().hex,
                          "anchors": anchors, "dataset_audit": dataset.audit}
            save_json(manifest_path, experiment)
        execute(args, config, kind, runtime, experiment["anchors"], output, dataset)


def execute(args, config, kind, runtime, anchors, output, dataset):
    device = device_for(args.device)
    torch.set_num_threads(runtime["cpu_threads"])
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"{kind} on {hardware} ({device}); {dataset.window_size} × {len(dataset.channels)}, "
          f"{dataset.rate:.3f} Hz; {dataset.audit['split_policy']}.", flush=True)
    cache = EncodingCache(dataset, device, runtime["cache_mb"])
    planned = fixed_plan(kind, config, anchors)
    if kind == "controlled":
        cap = config["max_parameters"]
        if not isinstance(cap, int) or cap < 1:
            raise ValueError("max_parameters must be a positive integer.")
        for job in planned:
            model = SNN(job, dataset.window_size, dataset.rate, len(dataset.classes))
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if count > cap:
                raise ValueError(f"Variant {job['variant']} has {count:,} parameters, above the {cap:,} cap.")
    families = FAMILIES if kind == "broad" else tuple(f for f in FAMILIES
                                                       if any(p["family"] == f for p in planned))
    if not families:
        raise ValueError("The search has no planned families.")
    timeout = args.time_limit if args.time_limit is not None else config.get("time_budget_seconds")
    deadline = None if timeout is None else time.monotonic() + timeout
    limit = args.trials if args.trials is not None else config.get("trials", len(planned))
    if kind == "controlled":
        limit = min(limit, len(planned))
    options = config.get("pruning", {})
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=options.get("startup_trials", 5),
                                         n_warmup_steps=runtime["min_epochs"])
              if options.get("enabled", kind not in FIXED) else optuna.pruners.NopPruner())
    studies = {family: optuna.create_study(
        storage=f"sqlite:///{output / 'search.db'}", study_name=family,
        direction="maximize", pruner=pruner, load_if_exists=args.resume,
    ) for family in families}
    for family, study in studies.items():
        recover(study, family, output)
    dashboard = SweepProgress(limit, runtime["epochs"], leaderboard(read_trials(output)))
    duplicates = 0
    while True:
        histories = {f: study.get_trials(deepcopy=False) for f, study in studies.items()}
        done = {f: [t for t in history if t.user_attrs.get("status") in {"complete", "failed", "pruned"}]
                for f, history in histories.items()}
        consumed = sum(map(len, done.values()))
        if consumed >= limit or (deadline is not None and time.monotonic() >= deadline):
            break
        seen = {t.user_attrs.get("key") for history in done.values() for t in history}
        pending = [job for job in planned if digest(job) not in seen]
        for history in histories.values():
            for previous in reversed(history):
                if previous.user_attrs.get("status") != "interrupted":
                    continue
                job = previous.user_attrs.get("trial_config")
                if job and digest(job) not in seen:
                    pending.insert(0, job)
                    break
        if not pending and kind in FIXED:
            break
        available = {job["family"] for job in pending} if pending else set(families)
        family = min((name for name in families if name in available), key=lambda f: len(done[f]))
        study = studies[family]
        # Recompute the RNG seed from persisted history for deterministic continuation.
        sampler_seed = config.get("sampler_seed", 42) + 997 * FAMILIES.index(family) + len(histories[family])
        study.sampler = optuna.samplers.TPESampler(seed=sampler_seed)
        trial = study.ask()
        run = trial_dir(output, family, trial.number)
        job = next((job for job in pending if job["family"] == family), None)
        if job is None:
            job = (broad_config(trial, family, config) if kind == "broad"
                   else targeted_config(trial, family, config, anchors))
        key = digest(job)
        save_json(run / "config.json", job)
        trial.set_user_attr("key", key)
        trial.set_user_attr("trial_config", job)
        if key in seen:
            close_trial(study, trial, run, TrialState.PRUNED, "duplicate", {"config": job})
            duplicates += 1
            if duplicates >= 75:
                print("Search stopped after 75 consecutive duplicate suggestions.", flush=True)
                break
            continue
        duplicates = 0
        variant = f"{job['variant']} " if "variant" in job else ""
        status = (f"Running {run.name}  {variant}{job['mode']} {job['widths']} "
                  f"at {job['steps_per_sample']} steps/sample")
        dashboard.start(consumed, status)
        if not dashboard.enabled:
            print(f"{status} ({consumed+1}/{limit})", flush=True)
        try:
            result = train_trial(job, dataset, cache, device, runtime, run, trial, deadline,
                                 on_epoch=dashboard.record_epoch if dashboard.enabled else None)
            pruned = result["stop_reason"] == "pruned"
            close_trial(study, trial, run, TrialState.PRUNED if pruned else TrialState.COMPLETE,
                        "pruned" if pruned else "complete", result)
            status = (f"{run.name}  {'Pruned' if pruned else 'Finished'}  "
                      f"F1 mean {result['validation']['macro_f1']:.4f}  "
                      f"worst {result['validation']['worst_macro_f1']:.4f}  best epoch {result['best_epoch']}")
        except (KeyboardInterrupt, BudgetReached) as exc:
            close_trial(study, trial, run, TrialState.FAIL, "interrupted",
                        {"config": job, "error": type(exc).__name__})
            status = "Experiment saved. Use --resume to retry the interrupted trial."
            dashboard.finish(consumed, status, dashboard.leaders)
            if not dashboard.enabled:
                print(status, flush=True)
            break
        except Exception as exc:
            (run / "error.txt").write_text(traceback.format_exc())
            close_trial(study, trial, run, TrialState.FAIL, "failed", {"config": job, "error": str(exc)})
            status = f"{run.name} failed: {exc}"
            if device.type == "cuda":
                torch.cuda.empty_cache()
        ranked = refresh_tables(output, kind)
        dashboard.finish(consumed+1, status, ranked)
        if not dashboard.enabled:
            print(status, flush=True)
    refresh_tables(output, kind)
    print(f"Results saved in {output}", flush=True)
    if kind in {"smoke", "controlled"} and any(t.user_attrs.get("status") == "failed"
                                              for study in studies.values() for t in study.get_trials()):
        raise RuntimeError("One or more trials failed. See the trial error logs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Override the dataset configured in the YAML (default: original mixed export)")
    parser.add_argument("--splits", type=Path, help="Override the export's recording assignments")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--results", type=Path, help="Override the experiment directory")
    parser.add_argument("--source", type=Path, help="Override the experiment used for shortlisting")
    parser.add_argument("--trials", type=int, help="Total completed/pruned/failed trials across families")
    parser.add_argument("--epochs", type=int, help="Override the budget per trial")
    parser.add_argument("--time-limit", type=float, help="Wall-clock budget in seconds for this invocation")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(value is not None and value <= 0 for value in (args.trials, args.epochs, args.time_limit)):
        parser.error("Trial, epoch and time limits must be positive.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_search(args)


if __name__ == "__main__":
    main()
