#!/usr/bin/env python3
"""Evaluate a trained direct CNN checkpoint on TestData/processed, without retraining."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_mlp import IMUCNN, RESULTS, StridedIMUCNN
from Data_extraction import CHANNELS, CLASSES, Q12_SCALE


DEFAULT_DATASET = ROOT / "TestData" / "processed" / "dataset.npz"
DEFAULT_CHECKPOINT = RESULTS / "strided_12_experiment" / "imu_cnn.pt"
MODES = ("unfiltered", "FIR", "IIR")
WINDOW_SIZE = 147
MAGNITUDE_FEATURES = "squared_sum_of_standardized_axes"


def main():
    class_names = tuple(name for name, _ in sorted(CLASSES.items(), key=lambda item: item[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--preprocessing", type=Path,
                        help="Defaults to preprocessing.npz beside the checkpoint.")
    parser.add_argument("--mode", choices=MODES, default="FIR")
    args = parser.parse_args()

    preprocessing_path = args.preprocessing or args.checkpoint.parent / "preprocessing.npz"
    for path in (args.dataset, args.checkpoint, preprocessing_path):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture", "direct")
    if architecture not in ("direct", "strided"):
        raise ValueError(f"Unsupported checkpoint architecture: {architecture!r}.")
    if (checkpoint.get("num_channels") != len(CHANNELS)
            or checkpoint.get("model_input_channels") != 8
            or checkpoint.get("magnitude_features") != MAGNITUDE_FEATURES
            or checkpoint.get("num_classes") != len(class_names)
            or checkpoint.get("window_size") != WINDOW_SIZE
            or tuple(checkpoint.get("class_names", ())) != class_names):
        raise ValueError("Checkpoint dimensions, features, or class order are incompatible.")

    with np.load(preprocessing_path, allow_pickle=False) as preprocessing:
        mean = preprocessing["mean"].astype(np.float32)
        std = preprocessing["std"].astype(np.float32)
    if (mean.shape != (len(CHANNELS),) or std.shape != (len(CHANNELS),)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError("Invalid training normalization values.")

    with np.load(args.dataset, allow_pickle=False) as dataset:
        classes = tuple(dataset["classes"].tolist())
        channels = tuple(dataset["channels"].tolist())
        splits = dataset["splits"]
        labels = dataset["labels"].astype(np.int64)
        inputs = dataset[f"{args.mode}_q12"]
        if not np.all(splits == "test"):
            raise ValueError("Processed dataset contains rows outside the independent test split.")
        if "training_only" in dataset.files and np.any(dataset["training_only"]):
            raise ValueError("Processed test dataset contains training-only recordings.")
        if classes != class_names or channels != CHANNELS:
            raise ValueError("Test dataset class order or sensor channel order is incompatible.")
        if (inputs.dtype != np.int16
                or inputs.shape != (len(labels), WINDOW_SIZE, len(CHANNELS))):
            raise ValueError(f"Unexpected {args.mode} Q12 input shape or dtype: {inputs.shape}, {inputs.dtype}.")

    if len(labels) == 0 or np.any(labels < 0) or np.any(labels >= len(class_names)):
        raise ValueError("Test dataset has no labels or contains invalid class IDs.")

    inputs = inputs.astype(np.float32) / Q12_SCALE
    inputs = (inputs - mean) / std
    model_input = torch.from_numpy(np.ascontiguousarray(inputs.transpose(0, 2, 1)))

    if architecture == "direct":
        model = IMUCNN()
    else:
        state = checkpoint["model_state_dict"]
        channels_hidden = int(checkpoint.get(
            "hidden_channels", state["features.0.weight"].shape[0]))
        model = StridedIMUCNN(channels=channels_hidden)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    predictions = []
    with torch.no_grad():
        for batch in model_input.split(128):
            predictions.extend(model(batch.to(device)).argmax(dim=1).cpu().tolist())
    predictions = np.asarray(predictions, dtype=np.int64)

    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    correct = int(np.count_nonzero(predictions == labels))
    print(f"Architecture: {architecture}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test mode: {args.mode}")
    print(f"Test windows: {len(labels)}")
    print(f"Accuracy: {correct / len(labels):.2%} ({correct}/{len(labels)})")
    print("Per-class accuracy:")
    for index, name in enumerate(class_names):
        count = int(confusion[index].sum())
        if count:
            print(f"  {name}: {confusion[index, index] / count:.2%} "
                  f"({confusion[index, index]}/{count})")
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion)


if __name__ == "__main__":
    main()
