#!/usr/bin/env python3
"""Evaluate one selected checkpoint explicitly on validation or the held-out test."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import DEFAULT_DATASET, Dataset
from encoding import EncodingCache
from train import device_for, evaluate_modes, load_checkpoint, mode_loaders, save_json, seed_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--splits", type=Path, help="Override the export's recording assignments")
    parser.add_argument("--holdout", type=Path, help="Future independent export of test recordings")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export-weights", type=Path, help="Optional floating-point deployment arrays (NPZ)")
    args = parser.parse_args()
    if (args.split == "test") != (args.holdout is not None):
        parser.error("--split test requires --holdout; validation uses the experiment export.")
    dataset = Dataset(args.dataset, args.splits)
    device = device_for(args.device)
    torch.set_num_threads(2)
    model, checkpoint = load_checkpoint(args.checkpoint, dataset, device)
    config = checkpoint["config"]
    seed_training(config["seed"])
    evaluation_data = dataset
    if args.holdout:
        evaluation_data = Dataset(args.holdout, split_path=None, final_only=True)
        if (evaluation_data.classes != dataset.classes or evaluation_data.channels != dataset.channels
                or evaluation_data.preprocessing != dataset.preprocessing
                or evaluation_data.normalization["modes"] != dataset.normalization["modes"]):
            raise ValueError("The test export must use the training export's channels and preprocessing.")
        test_ids = evaluation_data.recording_ids[evaluation_data.splits == "test"]
        if set(test_ids) & set(dataset.recording_ids):
            raise ValueError("The test export overlaps the experiment recordings.")
    cache = EncodingCache(evaluation_data, device, max_mb=0)
    batches = mode_loaders(cache, args.split, config, device, args.workers)
    weights = checkpoint["class_weights"]
    scores = evaluate_modes(model, batches, dataset.classes, device,
                            weights=weights.to(device) if weights is not None else None, activity=True)
    recordings = int(np.count_nonzero(evaluation_data.splits == args.split))
    output = args.output or args.checkpoint.with_name(f"{args.split}_evaluation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, {"split": args.split, "checkpoint": str(args.checkpoint.resolve()),
                       "config": config, "classes": dataset.classes, "fingerprints": dataset.fingerprints,
                       "evaluation_fingerprints": evaluation_data.fingerprints,
                       "recordings": recordings, "metrics": scores})
    print(f"{args.split}: {recordings} recordings per mode")
    for mode, metrics in scores["by_mode"].items():
        print(f"  {mode}: accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}")
    print(f"Mean macro F1 {scores['macro_f1']:.4f}, worst {scores['worst_macro_f1']:.4f}. {output}")
    if args.export_weights:
        weights = {name: tensor.detach().cpu().numpy() for name, tensor in model.named_parameters()
                   if not name.endswith(("beta_parameter", "threshold_parameter"))}
        constants = model.neuron_constants()
        args.export_weights.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.export_weights, **weights,
                            beta=[entry["beta"] for entry in constants],
                            threshold=[entry["threshold"] for entry in constants],
                            dt_ms=[entry["dt_ms"] for entry in constants])
        save_json(args.export_weights.with_suffix(".json"), {
            "config": config, "classes": dataset.classes, "channels": dataset.channels,
            "window_size": dataset.window_size, "nn_rate_hz": checkpoint["nn_rate_hz"],
            "neuron_constants": constants, "fingerprints": dataset.fingerprints,
        })


if __name__ == "__main__":
    main()
