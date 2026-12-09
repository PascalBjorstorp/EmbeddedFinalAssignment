"""Compare compact 1D CNN architectures on the existing IMU data split.

Run with: python cnn_architecture_experiments.py
Optionally limit runtime with: python cnn_architecture_experiments.py --epochs 60
Limit the sweep with --families, --kernel-sizes, or --paddings.
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import cnn_mlp as base
from Data_extraction import CLASSES, load_data, DATA_PATH


OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "pytorch" / "kernel_padding_sweep_oas"
MODEL_FAMILIES = {
    "baseline_2conv": {"kind": "standard", "widths": (32, 16)},
    "small_1conv": {"kind": "standard", "widths": (16,)},
    "wide_2conv": {"kind": "standard", "widths": (64, 32)},
    "deep_3conv": {"kind": "standard", "widths": (32, 32, 16)},
    "depthwise_pointwise": {"kind": "separable", "widths": (32, 16)},
}
KERNEL_SIZES = (3, 5, 7, 9, 11, 15)
PADDING_MODES = ("same", "valid")


def make_candidates(families, kernel_sizes, paddings):
    candidates = {}
    for family in families:
        for kernel_size in kernel_sizes:
            for padding in paddings:
                name = f"{family}_k{kernel_size}_{padding}"
                candidates[name] = {
                    **MODEL_FAMILIES[family],
                    "family": family,
                    "kernel_size": kernel_size,
                    "padding": padding,
                }
    return candidates


class ConfigurableCNN(nn.Module):
    """Standard or depthwise-separable 1D CNN with global temporal pooling."""
    def __init__(self, num_channels, num_classes, widths, kind, kernel_size,
                 padding_mode, dropout):
        super().__init__()
        padding = kernel_size // 2 if padding_mode == "same" else 0
        blocks = []
        input_channels = num_channels
        for width in widths:
            if kind == "separable":
                blocks.extend((
                    nn.Conv1d(input_channels, input_channels, kernel_size=kernel_size,
                              padding=padding, groups=input_channels, bias=False),
                    nn.BatchNorm1d(input_channels),
                    nn.ReLU(),
                    nn.Conv1d(input_channels, width, kernel_size=1, bias=False),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                ))
            else:
                blocks.extend((
                    nn.Conv1d(input_channels, width, kernel_size=kernel_size,
                              padding=padding),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                ))
            blocks.append(nn.MaxPool1d(2))
            input_channels = width
        blocks.extend((nn.AdaptiveAvgPool1d(base.POOL_BINS), nn.Flatten(start_dim=1)))
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(widths[-1] * base.POOL_BINS, num_classes)

    def forward(self, inputs):
        return self.classifier(self.dropout(self.features(inputs)))


def metrics_from_confusion(confusion):
    true_positive = np.diag(confusion).astype(np.float64)
    precision = true_positive / np.maximum(confusion.sum(axis=0), 1)
    recall = true_positive / np.maximum(confusion.sum(axis=1), 1)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    accuracy = float(true_positive.sum() / max(confusion.sum(), 1))
    return accuracy, float(f1.mean())


def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    total = 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            loss = criterion(logits, targets.to(device))
            predictions = logits.argmax(dim=1).cpu().numpy()
            target_values = targets.numpy()
            np.add.at(confusion, (target_values, predictions), 1)
            count = len(target_values)
            total_loss += loss.item() * count
            total += count
    accuracy, macro_f1 = metrics_from_confusion(confusion)
    return total_loss / total, accuracy, macro_f1, confusion


def save_training_curves(name, history, output_path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_accuracy"], label="Training")
    axes[0].plot(epochs, history["val_accuracy"], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    axes[1].plot(epochs, history["train_loss"], label="Training")
    axes[1].plot(epochs, history["val_loss"], label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_model(spec, num_channels, num_classes, dropout):
    return ConfigurableCNN(
        num_channels, num_classes, spec["widths"], spec["kind"],
        spec["kernel_size"], spec["padding"], dropout)


def train_architecture(name, spec, train_data, val_loader,
                       num_channels, num_classes, device, epochs):
    torch.manual_seed(base.SEED)
    model = build_model(spec, num_channels, num_classes, base.DROPOUT).to(device)
    torch.manual_seed(base.SEED)
    train_loader = base.training_loader(train_data, base.SEED)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=base.LR_FACTOR,
        patience=base.LR_PATIENCE, min_lr=base.MIN_LR,
    ) if base.USE_LR_SCHEDULER else None)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = {key: [] for key in (
        "train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate")}
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = base.run_epoch(
            model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = base.run_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["learning_rate"].append(learning_rate)
        if scheduler is not None:
            scheduler.step(val_loss)
        print(f"  {name} {epoch:03d}/{epochs}: train={train_accuracy:.2%} "
              f"val={val_accuracy:.2%} val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= base.EARLY_STOP_PATIENCE:
                break

    base.report_source_draws(train_loader)
    if best_state is None:
        raise RuntimeError(f"{name} did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    val_loss, val_accuracy, val_macro_f1, _ = evaluate(
        model, val_loader, criterion, device, num_classes)
    elapsed = time.perf_counter() - started
    parameter_count = sum(parameter.numel() for parameter in model.parameters()
                          if parameter.requires_grad)
    result = {
        "name": name,
        "family": spec["family"],
        "kind": spec["kind"],
        "widths": "-".join(map(str, spec["widths"])),
        "kernel_size": spec["kernel_size"],
        "padding": spec["padding"],
        "parameters": parameter_count,
        "best_epoch": best_epoch,
        "train_loss": history["train_loss"][best_epoch - 1],
        "train_accuracy": history["train_accuracy"][best_epoch - 1],
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_macro_f1,
        "seconds": elapsed,
    }
    return result, best_state, history


def save_confusion_matrix(confusion, class_names, output_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Recordings")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title="Architecture winner: held-out test")
    threshold = confusion.max() / 2
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            color = "white" if confusion[row, column] > threshold else "black"
            ax.text(column, row, str(confusion[row, column]),
                    ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Sweep CNN families, kernel sizes, and padding.")
    parser.add_argument("--epochs", type=int, default=base.EPOCHS,
                        help="Maximum epochs for each architecture (default: current CNN setting).")
    parser.add_argument("--families", nargs="+", choices=MODEL_FAMILIES,
                        default=list(MODEL_FAMILIES),
                        help="CNN families/depths to compare; defaults to all five.")
    parser.add_argument("--kernel-sizes", nargs="+", type=int, choices=KERNEL_SIZES,
                        default=[3, 5, 7],
                        help="Odd temporal kernel sizes to compare; defaults to 3, 5, and 7.")
    parser.add_argument("--paddings", nargs="+", choices=PADDING_MODES,
                        default=list(PADDING_MODES),
                        help="same preserves length; valid shrinks it.")
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--results", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    OUTPUT_DIR = args.results
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    candidates = make_candidates(args.families, args.kernel_sizes, args.paddings)

    np.random.seed(base.SEED)
    torch.manual_seed(base.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; seed: {base.SEED}; max epochs/configuration: {args.epochs}")
    print(f"Candidates: {len(candidates)} configurations")

    recordings, labels, metadata = load_data(
        mode=base.TRAINING_MODE, split=None, return_metadata=True, dataset_path=args.dataset)
    labels = np.asarray(labels, dtype=np.int32)
    class_names = [name for name, _ in sorted(CLASSES.items(), key=lambda item: item[1])]
    train_idx, val_idx, test_idx = base.fixed_source_split(labels, metadata)
    val_idx = val_idx[metadata["preprocessing_modes"][val_idx] == base.VALIDATION_MODE]
    test_idx = test_idx[metadata["preprocessing_modes"][test_idx] == base.VALIDATION_MODE]

    X_train, y_train, contexts = base.make_dataset(
        recordings, labels, train_idx, return_context=True)
    X_val, y_val = base.make_dataset(recordings, labels, val_idx)
    X_test, y_test = base.make_dataset(recordings, labels, test_idx)
    mean = X_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = X_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    print("Split windows:", len(X_train), "train,", len(X_val), "validation,",
          len(X_test), "test")
    print("The test split is reserved for the validation-selected winner; not a fresh independent test.")
    train_data = base.make_training_data(X_train, y_train, contexts, mean, std, metadata, train_idx)
    val_loader = base.make_loader(X_val, y_val)
    results = []
    checkpoints = {}
    histories = {}
    for name, spec in candidates.items():
        print(f"\nTraining {name}: {spec}")
        result, state, history = train_architecture(
            name, spec, train_data, val_loader, X_train.shape[-1],
            len(class_names), device, args.epochs)
        results.append(result)
        checkpoints[name] = state
        histories[name] = history
        curve_dir = OUTPUT_DIR / "training_curves"
        history_dir = OUTPUT_DIR / "training_histories"
        curve_dir.mkdir(parents=True, exist_ok=True)
        history_dir.mkdir(parents=True, exist_ok=True)
        save_training_curves(name, history, curve_dir / f"{name}.png")
        np.savez(history_dir / f"{name}.npz", **history)
        print(f"  best val macro-F1={result['val_macro_f1']:.4f}; "
              f"parameters={result['parameters']:,}; time={result['seconds']:.1f}s")

    winner = max(results, key=lambda row: (
        row["val_macro_f1"], row["val_accuracy"], -row["parameters"]))
    winner_name = winner["name"]
    winner_spec = candidates[winner_name]
    winner_model = build_model(winner_spec, X_test.shape[-1], len(class_names), base.DROPOUT)
    winner_model.load_state_dict(checkpoints[winner_name])
    winner_model.to(device)
    test_loader = base.make_loader(X_test, y_test)
    test_loss, test_accuracy, test_macro_f1, test_confusion = evaluate(
        winner_model, test_loader, nn.CrossEntropyLoss(), device, len(class_names))
    winner["test_loss"] = test_loss
    winner["test_accuracy"] = test_accuracy
    winner["test_macro_f1"] = test_macro_f1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.sort(key=lambda row: (
        row["val_macro_f1"], row["val_accuracy"], -row["parameters"]), reverse=True)
    fieldnames = ("name", "family", "kind", "widths", "kernel_size", "padding",
                  "parameters", "best_epoch", "train_loss", "train_accuracy",
                  "val_loss", "val_accuracy",
                  "val_macro_f1", "seconds", "test_loss", "test_accuracy",
                  "test_macro_f1")
    with (OUTPUT_DIR / "architecture_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key, "") for key in fieldnames})

    np.savez(OUTPUT_DIR / "preprocessing.npz", mean=mean, std=std,
             class_names=class_names, channels=base.CHANNELS[base.CHANNEL_MODE],
             window_size=base.WINDOW_SIZE, sample_rate_hz=base.SAMPLE_RATE_HZ,
             train_recording_ids=np.unique(metadata["recording_ids"][train_idx]),
             val_recording_ids=np.unique(metadata["recording_ids"][val_idx]),
             test_recording_ids=np.unique(metadata["recording_ids"][test_idx]))
    torch.save({"architecture": winner_spec,
                "model_state_dict": checkpoints[winner_name],
                "num_channels": X_train.shape[-1], "num_classes": len(class_names),
                "class_names": class_names, "window_size": base.WINDOW_SIZE,
                "pool_bins": base.POOL_BINS, "dropout": base.DROPOUT,
                "best_epoch": winner["best_epoch"]}, OUTPUT_DIR / "best_model.pt")
    save_confusion_matrix(test_confusion, class_names,
                          OUTPUT_DIR / "test_confusion_matrix.png")

    print(f"\nValidation-selected architecture: {winner_name}")
    print(f"Validation macro-F1: {winner['val_macro_f1']:.4f}; "
          f"test accuracy: {test_accuracy:.2%}; test macro-F1: {test_macro_f1:.4f}")
    print(f"Saved comparison, winner checkpoint, preprocessing and confusion matrix to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()