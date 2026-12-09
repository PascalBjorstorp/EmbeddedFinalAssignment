"""Evaluate a saved CNN checkpoint on the independent processed test dataset."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import cnn_mlp as base
from Data_extraction import Q12_SCALE


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results" / "pytorch" / "oas_squared_magnitude" / "all"
DEFAULT_CHECKPOINT = RESULTS / "imu_cnn.pt"
DEFAULT_PREPROCESSING = RESULTS / "preprocessing.npz"
DEFAULT_DATASET = ROOT / "TestData" / "processed" / "dataset.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--preprocessing", type=Path, default=DEFAULT_PREPROCESSING)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--mode", choices=("unfiltered", "FIR", "IIR"), default="FIR")
    args = parser.parse_args()

    for path in (args.checkpoint, args.preprocessing, args.dataset):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    with np.load(args.preprocessing, allow_pickle=False) as preprocessing:
        mean = preprocessing["mean"].astype(np.float32)
        std = preprocessing["std"].astype(np.float32)
        class_names = tuple(preprocessing["class_names"].tolist())
        channels = preprocessing["channels"].astype(np.int64)
        window_size = int(preprocessing["window_size"])

    with np.load(args.dataset, allow_pickle=False) as dataset:
        dataset_classes = tuple(dataset["classes"].tolist())
        modes = tuple(dataset["modes"].tolist())
        labels = dataset["labels"].astype(np.int64)
        splits = dataset["splits"]
        if args.mode not in modes:
            raise ValueError(f"Test dataset does not contain preprocessing mode {args.mode!r}.")
        if not np.all(splits == "test"):
            raise ValueError("Independent test dataset contains rows outside the test split.")
        if dataset_classes != class_names or tuple(checkpoint["class_names"]) != class_names:
            raise ValueError("Checkpoint, preprocessing, and test dataset class orders differ.")
        windows = dataset[f"{args.mode}_q12"].astype(np.float32) / Q12_SCALE
        windows = windows[:, :, channels]

    num_channels = int(checkpoint["num_channels"])
    num_classes = int(checkpoint["num_classes"])
    if (num_channels != len(channels) or num_classes != len(class_names)
            or window_size != checkpoint["window_size"]):
        raise ValueError("Checkpoint dimensions do not match preprocessing metadata.")
    if (mean.shape != (num_channels,) or std.shape != (num_channels,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError("Invalid training normalization values.")
    if windows.shape != (len(labels), window_size, num_channels):
        raise ValueError(f"Unexpected test window shape: {windows.shape}.")
    if not np.array_equal(np.unique(labels), np.arange(num_classes)):
        raise ValueError("Test dataset must contain every model class.")
    if (checkpoint["pool_bins"] != base.POOL_BINS
            or checkpoint["dropout"] != base.DROPOUT):
        raise ValueError("Checkpoint architecture does not match cnn_mlp.py.")

    windows = (windows - mean) / std
    loader = base.make_loader(windows, labels)
    model = base.IMUCNN(num_channels, num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    predictions = []
    with torch.no_grad():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            total_loss += criterion(logits, targets.to(device)).item() * len(targets)
            predictions.extend(logits.argmax(dim=1).cpu().numpy())

    predictions = np.asarray(predictions)
    accuracy = float(np.mean(predictions == labels))
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)

    print(f"Test mode: {args.mode}")
    print(f"Test recordings: {len(labels)}")
    print(f"Test loss: {total_loss / len(labels):.4f}")
    print(f"Test accuracy: {accuracy:.2%} ({np.count_nonzero(predictions == labels)}/{len(labels)})")
    print("Per-class accuracy:")
    for index, name in enumerate(class_names):
        count = int(confusion[index].sum())
        print(f"  {name}: {confusion[index, index] / count:.2%} ({confusion[index, index]}/{count})")
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion)


if __name__ == "__main__":
    main()
