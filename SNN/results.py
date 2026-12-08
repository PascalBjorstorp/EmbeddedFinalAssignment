"""Incremental experiment summaries and hardware-aware candidate selection."""
import csv
import hashlib
import json

import numpy as np

from train import save_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_trials(directory):
    return [json.loads(path.read_text()) for path in sorted(directory.glob("trials/*/result.json"))]


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def leaderboard(rows):
    return sorted((t for t in rows if t["status"] == "complete"),
                  key=lambda t: (-t["validation"]["macro_f1"], -worst_f1(t),
                                 t["complexity"]["parameters"]))


def worst_f1(row):
    val = row["validation"]
    return val.get("worst_macro_f1", val["macro_f1"])


def smallest_competitive(rows):
    best = rows[0]
    competitive = [row for row in rows
                   if row["validation"]["macro_f1"] >= best["validation"]["macro_f1"] - 0.03
                   and worst_f1(row) >= worst_f1(best) - 0.03]
    return min(competitive, key=lambda row: (row["complexity"]["parameters"], -worst_f1(row)))


def pareto(rows):
    values = np.asarray([
        [-t["validation"]["macro_f1"], -worst_f1(t), t["complexity"]["parameters"],
         t["complexity"]["clock_driven_ops_per_window"], t["complexity"]["persistent_state_bytes"],
         t["complexity"]["weight_bytes_int8"],
         sum(t["validation"]["activity"]["hidden_spikes_per_window"])] for t in rows
    ])
    return [t for t, value in zip(rows, values)
            if not np.any(np.all(values <= value, axis=1) & np.any(values < value, axis=1))]


def configuration_id(config):
    return digest({key: value for key, value in config.items() if key not in {"seed", "mode"}})


def shortlist(directory, count):
    rows = leaderboard(read_trials(directory))
    if not rows:
        raise ValueError(f"No completed trials to shortlist in {directory}.")
    experiment = json.loads((directory / "experiment.json").read_text())
    if experiment["config"]["kind"] == "robustness":
        groups = {}
        for row in rows:
            groups.setdefault(configuration_id(row["config"]), []).append(row)
        # Rank a model by its mean across seeds. Retain the representative
        # metadata and costs for the resulting configuration.
        rows = leaderboard([
            {**group[0], "validation": {**group[0]["validation"],
             "macro_f1": float(np.mean([r["validation"]["macro_f1"] for r in group])),
             "worst_macro_f1": float(np.mean([worst_f1(r) for r in group]))}}
            for group in groups.values()
        ])
    front = pareto(rows)
    smallest = smallest_competitive(rows)
    selected = {}
    for row in [rows[0], smallest, max(rows, key=worst_f1), *front, *rows]:
        config = row["config"]
        selected.setdefault(configuration_id(config), config)
        if len(selected) == count:
            break
    return list(selected.values())


def flatten_trial(trial):
    fields = {key: trial.get(key) for key in
              ("id", "status", "error", "best_epoch", "epochs_completed", "seconds",
               "mean_epoch_seconds", "windows_per_second", "training_windows_per_second",
               "peak_gpu_mb", "device")}
    fields.update({key: json.dumps(val) if isinstance(val, list) else val
                   for key, val in trial.get("config", {}).items()})
    if "validation" in trial:
        val = trial["validation"]
        fields.update({f"validation_{key}": value for key, value in val.items()
                       if isinstance(value, (int, float))})
        fields.update({f"train_{key}": trial["train"][key] for key in
                       ("loss", "accuracy", "macro_f1", "balanced_accuracy")})
        fields.update({key: json.dumps(val) if isinstance(val, list) else val
                       for key, val in trial["complexity"].items()})
        fields.update({key: val for key, val in val["activity"].items()
                       if isinstance(val, (int, float))})
        fields["hidden_spikes_per_window"] = sum(val["activity"]["hidden_spikes_per_window"])
        for mode, metrics in val.get("by_mode", {}).items():
            prefix = f"validation_{mode.lower()}"
            fields.update({f"{prefix}_{key}": metrics[key] for key in ("accuracy", "macro_f1")})
            fields.update({f"{prefix}_{key}": value for key, value in metrics["activity"].items()
                           if isinstance(value, (int, float))})
            fields[f"{prefix}_hidden_spikes_per_window"] = sum(metrics["activity"]["hidden_spikes_per_window"])
    return fields


def aggregate(rows):
    groups = {}
    for row in rows:
        cfg = row["config"]
        validation = row["validation"]
        modes = {cfg["mode"]: validation, **validation.get("by_mode", {})}
        for mode, metrics in modes.items():
            groups.setdefault((configuration_id(cfg), mode), []).append((row, metrics))
    results = []
    for (model, mode), runs in groups.items():
        metrics = {field: np.array([validation[field] for _, validation in runs])
                   for field in ("accuracy", "macro_f1", "worst_accuracy", "worst_macro_f1")
                   if field in runs[0][1]}
        summary = {f"{field}_{fn}": float(getattr(values, fn)(**extra))
                   for field, values in metrics.items()
                   for fn, extra in (("mean", {}), ("std", {"ddof": int(len(runs) > 1)}))}
        first = runs[0][0]
        variant = {"variant": first["config"]["variant"]} if "variant" in first["config"] else {}
        results.append({"model": model[:12], "mode": mode, "family": first["config"]["family"],
                        "seeds": len({row["config"]["seed"] for row, _ in runs}),
                        "parameters": first["complexity"]["parameters"], **variant, **summary})
    return sorted(results, key=lambda row: -row["macro_f1_mean"])


def rank_consistency(rows):
    by_seed = {}
    for row in rows:
        cfg = row["config"]
        by_seed.setdefault(cfg["seed"], {})[configuration_id(cfg)] = row["validation"]["macro_f1"]
    ranking = []
    for i, (seed, scores) in enumerate(sorted(by_seed.items())):
        for other_seed, other_scores in sorted(by_seed.items())[i+1:]:
            common = sorted(scores.keys() & other_scores.keys())
            if len(common) < 2:
                continue
            ranks = []
            for values in (scores, other_scores):
                points = np.array([values[key] for key in common])
                rank = (points[:, None] > points).sum(1) + 0.5*(points[:, None] == points).sum(1)
                ranks.append(rank)
            correlation = float(np.corrcoef(*ranks)[0, 1]) if all(rank.std() for rank in ranks) else None
            ranking.append({"seeds": [seed, other_seed], "paired_models": len(common),
                            "spearman": correlation})
    return ranking


def refresh_tables(directory, kind):
    trials = read_trials(directory)
    ranked = leaderboard(trials)
    front = pareto(ranked)
    write_csv(directory / "trials.csv", list(map(flatten_trial, trials)))
    write_csv(directory / "leaderboard.csv", list(map(flatten_trial, ranked)))
    write_csv(directory / "pareto_front.csv", list(map(flatten_trial, front)))
    if not ranked:
        return ranked
    save_json(directory / "selection.json", {
        "best_macro_f1": ranked[0]["id"],
        "best_worst_case_macro_f1": max(ranked, key=worst_f1)["id"],
        "smallest_within_0.03_macro_f1": smallest_competitive(ranked)["id"],
        "lowest_hidden_activity": min(ranked, key=lambda t: sum(
            t["validation"]["activity"]["hidden_spikes_per_window"]))["id"],
        "lowest_estimated_memory": min(ranked, key=lambda t: t["complexity"]["persistent_state_bytes"]
                                        + t["complexity"]["weight_bytes_int16"])["id"],
        "pareto_candidates": [row["id"] for row in front],
    })
    if kind in {"robustness", "preprocessing", "controlled"}:
        write_csv(directory / f"{kind}.csv", aggregate(ranked))
    if kind == "robustness":
        save_json(directory / "rank_consistency.json", rank_consistency(ranked))
    return ranked
