#!/usr/bin/env python3
"""Generate validation and cost figures from saved trial results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import MODES
from results import aggregate, leaderboard, pareto, read_trials, worst_f1

COLORS = {"fc": "#2869a4", "conv": "#128075", "recurrent": "#bf5033"}
LABELS = {"fc": "Fully connected", "conv": "Temporal convolution", "recurrent": "Recurrent"}
MODE_LABELS = {"FIR": "FIR", "IIR": "IIR", "unfiltered": "Compensated unfiltered"}


def save(fig, folder, name):
    for extension in ("png", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def scatter(ax, rows, x, y, xlabel, ylabel, *, log=False):
    for family, color in COLORS.items():
        group = [r for r in rows if r["config"]["family"] == family]
        if group:
            ax.scatter([x(r) for r in group], [y(r) for r in group], c=color,
                       label=LABELS[family], alpha=0.68, s=28)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if log:
        ax.set_xscale("log")
    ax.grid(alpha=0.22)
    ax.legend(loc="best", frameon=False, fontsize=8)


def controlled_learning_curves(directory, folder, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    multiple_seeds = len({row["config"]["seed"] for row in rows}) > 1
    for row in sorted(rows, key=lambda row: (row["config"]["variant"], row["config"]["seed"])):
        config = row["config"]
        structure = " → ".join("Conv" if layer == "conv" else "PW" for layer in config["layer_types"])
        label = f"{config['variant']} · {structure}"
        if multiple_seeds:
            label += f" · seed {config['seed']}"
        history_file = directory / "trials" / row["id"] / "history.json"
        history = json.loads(history_file.read_text())
        for ax, metric in zip(axes, ("macro_f1", "worst_macro_f1")):
            ax.plot([point["epoch"] for point in history],
                    [point["validation"][metric] for point in history], marker=".", label=label)
    for ax, label in zip(axes, ("Mean across pipelines", "Worst pipeline")):
        ax.set(title=label, xlabel="Epoch", ylabel="Validation macro F1")
        ax.grid(alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, folder, "controlled_learning_curves")


def charts(directory):
    rows = leaderboard(read_trials(directory))
    if not rows:
        print(f"No completed trials in {directory}")
        return
    experiment = json.loads((directory / "experiment.json").read_text())
    classes = experiment["dataset_audit"]["classes"]
    folder = directory / "figures"
    folder.mkdir(exist_ok=True)
    if experiment["config"]["kind"] == "controlled":
        controlled_learning_curves(directory, folder, rows)

    def acc(row):
        return row["validation"]["accuracy"]

    def f1(row):
        return row["validation"]["macro_f1"]

    def cost(row):
        return row["complexity"]["clock_driven_ops_per_window"]

    def activity(row):
        return sum(row["validation"]["activity"]["hidden_spikes_per_window"])

    def params(row):
        return row["complexity"]["parameters"]

    def cfg(name):
        return lambda row: row["config"][name]

    def scatter_figure(name, panels, selection=rows):
        fig, axes = plt.subplots(1, len(panels), figsize=(5.4*len(panels), 3.9), layout="constrained")
        for ax, panel in zip(np.atleast_1d(axes), panels):
            x, y, xlabel, ylabel, log = panel
            scatter(ax, selection, x, y, xlabel, ylabel, log=log)
        save(fig, folder, name)

    mixed = "by_mode" in rows[0]["validation"]
    accuracy_label = "Mean validation accuracy" if mixed else "Validation accuracy"
    f1_label = "Mean validation macro F1" if mixed else "Validation macro F1"
    ops_label = "Estimated operations per window"
    scatter_figure("accuracy_vs_parameters", [(params, acc, "Trainable parameters", accuracy_label, True)])
    scatter_figure("f1_vs_operations", [(cost, f1, ops_label, f1_label, True)])
    scatter_figure("accuracy_vs_activity", [(activity, acc, "Hidden spikes per window", accuracy_label, False)])
    scores = [(f1, f1_label)]
    if mixed:
        scores.append((worst_f1, "Worst validation macro F1"))
    fig, axes = plt.subplots(1, len(scores), figsize=(5.4*len(scores), 4.2), layout="constrained")
    front = pareto(rows)
    for ax, (metric, label) in zip(np.atleast_1d(axes), scores):
        scatter(ax, rows, cost, metric, ops_label, label, log=True)
        ax.scatter([cost(r) for r in front], [metric(r) for r in front], s=85, facecolors="none",
                   edgecolors="black", linewidths=1.1, label="Multi-metric Pareto front")
        ax.legend(frameon=False, fontsize=8)
    save(fig, folder, "pareto_front")

    fig, ax = plt.subplots(figsize=(6, 4.0), layout="constrained")
    groups = [(family, [f1(row) for row in rows if row["config"]["family"] == family])
              for family in COLORS]
    groups = [(family, values) for family, values in groups if values]
    ax.boxplot([values for _, values in groups])
    for i, (family, values) in enumerate(groups, 1):
        ax.scatter(np.linspace(i-0.09, i+0.09, len(values)), values, s=13, alpha=0.5,
                   color=COLORS[family])
    ax.set_xticks(range(1, len(groups)+1), [LABELS[family] for family, _ in groups])
    ax.set_ylabel(f1_label)
    ax.grid(axis="y", alpha=0.22)
    save(fig, folder, "architecture_families")
    scatter_figure("depth_and_width", [
        (lambda r: r["complexity"]["hidden_layers"], f1, "Hidden depth", f1_label, False),
        (lambda r: max(r["complexity"]["hidden_widths"]), f1, "Maximum hidden width", f1_label, False)])
    conv = [r for r in rows if r["config"]["family"] == "conv"]
    if conv:
        scatter_figure("convolutional_kernel_count", [
            (lambda r: sum(r["complexity"]["conv_channels"]), f1, "Total convolutional kernels",
             f1_label, False)], conv)
        scatter_figure("kernel_size_and_receptive_field", [
            (cfg("kernel"), f1, "Kernel taps", f1_label, False),
            (lambda r: 1000*r["complexity"]["receptive_field_seconds"], f1,
             "Convolutional receptive field (ms)", f1_label, False)], conv)
    scatter_figure("encoding_scale", [
        (cfg("rate_scale"), acc, "Rate scale", accuracy_label, False),
        (cfg("rate_scale"), activity, "Rate scale", "Hidden spikes per window", False)])
    scatter_figure("simulation_steps", [
        (cfg("steps_per_sample"), acc, "Simulation steps per IMU sample", accuracy_label, False),
        (cfg("steps_per_sample"), cost, "Simulation steps per IMU sample", ops_label, False)])
    scatter_figure("membrane_time_constant", [
        (cfg("tau_ms"), f1, "Initial membrane time constant (ms)", f1_label, True)])

    ids = json.loads((directory / "selection.json").read_text())
    selected = list(dict.fromkeys([ids["best_macro_f1"], ids.get("best_worst_case_macro_f1", ids["best_macro_f1"]),
                                    ids["smallest_within_0.03_macro_f1"], ids["lowest_hidden_activity"],
                                    ids["lowest_estimated_memory"]]))
    lookup = {row["id"]: row for row in rows}
    for ident in selected:
        row = lookup[ident]
        val = row["validation"]
        modes = val.get("by_mode", {row["config"]["mode"]: val})
        matrices = {mode: np.asarray(metrics["confusion_matrix"]) for mode, metrics in modes.items()}
        maximum = max(matrix.max() for matrix in matrices.values())
        fig, axes = plt.subplots(1, len(modes), figsize=(4.5*len(modes), 4.2), layout="constrained")
        for ax, (mode, matrix) in zip(np.atleast_1d(axes), matrices.items()):
            image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
            for i, j in np.ndindex(matrix.shape):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > maximum * 0.55 else "#263545")
            ax.set_xticks(range(len(classes)), classes, rotation=25)
            ax.set_yticks(range(len(classes)), classes)
            ax.set(title=MODE_LABELS[mode], xlabel="Predicted class", ylabel="Recorded class")
        fig.suptitle(f"{ident} · validation")
        fig.colorbar(image, ax=np.atleast_1d(axes).tolist(), label="Recordings")
        save(fig, folder, f"confusion_{ident}")

        history_file = directory / "trials" / ident / "history.json"
        history = json.loads(history_file.read_text())
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
        for ax, key, label in zip(axes, ("loss", "macro_f1"), ("Cross-entropy", "Macro F1")):
            for split, color in (("train", "#2869a4"), ("validation", "#bf5033")):
                ax.plot([point["epoch"] for point in history], [point[split][key] for point in history],
                        marker=".", color=color, label=split.capitalize())
            ax.axvline(row["best_epoch"], color="#666666", linestyle="--", linewidth=1)
            ax.set(xlabel="Epoch", ylabel=label)
            ax.grid(alpha=0.22)
            ax.legend(frameon=False)
        fig.suptitle(ident)
        save(fig, folder, f"learning_{ident}")

    if mixed:
        fig, ax = plt.subplots(figsize=(6.1, 4.1), layout="constrained")
        positions = np.arange(len(MODES))
        for ident in selected:
            metrics = lookup[ident]["validation"]["by_mode"]
            ax.plot(positions, [metrics[mode]["macro_f1"] for mode in MODES], marker="o", label=ident)
        ax.set_xticks(positions, [MODE_LABELS[mode] for mode in MODES])
        ax.set_ylabel("Validation macro F1")
        ax.legend(title="Checkpoint", frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.22)
        save(fig, folder, "preprocessing_comparison")

    if experiment["config"]["kind"] in {"robustness", "preprocessing"}:
        fig, ax = plt.subplots(figsize=(6, 4.1), layout="constrained")
        summaries = [row for row in aggregate(rows) if row["mode"] in MODES]
        modes = ["unfiltered", "FIR", "IIR"]
        for model in dict.fromkeys(row["model"] for row in summaries):
            group = [row for row in summaries if row["model"] == model]
            group.sort(key=lambda row: modes.index(row["mode"]))
            ax.errorbar([modes.index(row["mode"]) for row in group], [row["macro_f1_mean"] for row in group],
                        yerr=[row["macro_f1_std"] for row in group], marker="o", capsize=3, label=model)
        ax.set_xticks(range(len(modes)), ["Compensated only", "FIR", "IIR"])
        ax.set_ylabel("Validation macro F1 (mean ± SD)")
        ax.legend(title="Matched architecture", frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.22)
        save(fig, folder, "preprocessing_by_seed")
    print(f"Figures saved in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    directories = ([args.results] if (args.results / "experiment.json").is_file()
                   else sorted(path.parent for path in args.results.glob("*/experiment.json")))
    if not directories:
        parser.error("No saved experiment found under --results.")
    for directory in directories:
        charts(directory)


if __name__ == "__main__":
    main()
