"""Compare raw IMU input with simple engineered signal features.

Run with: python cnn_feature_experiments.py --epochs 60
Use --features to run a smaller subset of the experiment.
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


OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "pytorch" / "feature_experiments_multiseed_oas"
FEATURES = {
    "raw": (),
    "magnitude": ("magnitude",),
    "squared_magnitude": ("squared_magnitude",),
    "derivative": ("derivative",),
    "magnitude_derivative": ("magnitude", "derivative"),
    "statistics": ("statistics",),
    "all": ("magnitude", "derivative", "statistics"),
}
STATISTICS_PER_CHANNEL = 6


def split_recordings_for_seed(labels, recording_ids, training_only, seed):
    labels = np.asarray(labels)
    recording_ids = np.asarray(recording_ids)
    training_only = np.asarray(training_only, dtype=bool)
    unique_ids, first_indices, inverse = np.unique(
        recording_ids, return_index=True, return_inverse=True)
    recording_labels = labels[first_indices]
    recording_training_only = training_only[first_indices]
    if (not np.array_equal(labels, recording_labels[inverse])
            or not np.array_equal(training_only, recording_training_only[inverse])):
        raise ValueError("Recording labels and metadata must be consistent across mode variants.")

    rng = np.random.default_rng(seed)
    train_ids, val_ids, test_ids = [], [], []
    for label in np.unique(recording_labels):
        class_indices = np.flatnonzero(recording_labels == label)
        forced_train = class_indices[recording_training_only[class_indices]]
        eligible = class_indices[~recording_training_only[class_indices]]
        n_val = max(1, int(round(base.VALIDATION_FRACTION * len(class_indices))))
        n_test = max(1, int(round(base.TEST_FRACTION * len(class_indices))))
        if len(eligible) < n_val + n_test:
            raise ValueError(f"Class {label}: not enough eligible recordings for validation and test.")
        shuffled = rng.permutation(eligible)
        val_ids.extend(unique_ids[shuffled[:n_val]])
        test_ids.extend(unique_ids[shuffled[n_val:n_val+n_test]])
        train_ids.extend(unique_ids[forced_train])
        train_ids.extend(unique_ids[shuffled[n_val+n_test:]])

    splits = []
    for group_ids in (train_ids, val_ids, test_ids):
        indices = np.flatnonzero(np.isin(recording_ids, group_ids))
        splits.append(rng.permutation(indices))
    return tuple(splits)


def temporal_features(inputs, feature_mode):
    channels = [inputs]
    if "magnitude" in feature_mode:
        if inputs.shape[1] == 6:
            channels.extend((
                torch.linalg.vector_norm(inputs[:, :3], dim=1, keepdim=True),
                torch.linalg.vector_norm(inputs[:, 3:6], dim=1, keepdim=True),
            ))
        elif inputs.shape[1] == 3:
            channels.append(torch.linalg.vector_norm(inputs, dim=1, keepdim=True))
        else:
            raise ValueError("Magnitude features require three or six IMU channels.")
    if "squared_magnitude" in feature_mode:
        squared_channels = base.append_squared_magnitude(inputs)
        channels.append(squared_channels[:, inputs.shape[1]:])
    if "derivative" in feature_mode:
        difference = inputs[:, :, 1:] - inputs[:, :, :-1]
        channels.append(torch.nn.functional.pad(difference, (1, 0)))
    return torch.cat(channels, dim=1)


def window_statistics(inputs):
    difference = inputs[:, :, 1:] - inputs[:, :, :-1]
    values = (
        inputs.mean(dim=2),
        inputs.std(dim=2, unbiased=False),
        inputs.square().mean(dim=2).sqrt(),
        inputs.amin(dim=2),
        inputs.amax(dim=2),
        difference.abs().mean(dim=2),
    )
    return torch.cat(values, dim=1)


def fit_statistics_normalization(X_train):
    inputs = torch.from_numpy(np.ascontiguousarray(X_train.transpose(0, 2, 1))).float()
    statistics = window_statistics(inputs)
    mean = statistics.mean(dim=0, keepdim=True)
    std = statistics.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return mean, std


class FeatureCNN(nn.Module):
    """The current CNN with optional derived channels and a statistics branch."""
    def __init__(self, num_channels, num_classes, feature_mode,
                 statistics_mean=None, statistics_std=None):
        super().__init__()
        self.feature_mode = feature_mode
        temporal_channels = num_channels
        if "magnitude" in feature_mode or "squared_magnitude" in feature_mode:
            temporal_channels += 2 if num_channels == 6 else 1
        if "derivative" in feature_mode:
            temporal_channels += num_channels
        self.temporal_features = nn.Sequential(
            nn.Conv1d(temporal_channels, 32, kernel_size=15, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 16, kernel_size=7, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(base.POOL_BINS),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=base.DROPOUT),
        )
        classifier_features = 16 * base.POOL_BINS
        if "statistics" in feature_mode:
            if statistics_mean is None or statistics_std is None:
                raise ValueError("Statistics normalization must be fitted on training data.")
            self.register_buffer("statistics_mean", statistics_mean)
            self.register_buffer("statistics_std", statistics_std)
            self.statistics_branch = nn.Sequential(
                nn.Linear(num_channels * STATISTICS_PER_CHANNEL, 32),
                nn.ReLU(),
                nn.Dropout(p=base.DROPOUT),
            )
            classifier_features += 32
        else:
            self.statistics_branch = None
        self.classifier = nn.Linear(classifier_features, num_classes)

    def forward(self, inputs):
        temporal = temporal_features(inputs, self.feature_mode)
        encoded = self.temporal_features(temporal)
        if self.statistics_branch is not None:
            statistics = window_statistics(inputs)
            statistics = (statistics - self.statistics_mean) / self.statistics_std
            encoded = torch.cat((encoded, self.statistics_branch(statistics)), dim=1)
        return self.classifier(encoded)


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


def save_confusion_matrix(confusion, class_names, output_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Recordings")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title="Feature experiment winner: held-out test")
    threshold = confusion.max() / 2
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            color = "white" if confusion[row, column] > threshold else "black"
            ax.text(column, row, str(confusion[row, column]),
                    ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_summary(results, output_path):
    summary_fields = (
        "name", "features", "runs", "parameters_mean",
        "val_accuracy_mean", "val_accuracy_std", "val_macro_f1_mean",
        "val_macro_f1_std", "test_accuracy_mean", "test_accuracy_std",
        "test_macro_f1_mean", "test_macro_f1_std", "seconds_mean", "seconds_std",
    )
    summary = []
    for name in dict.fromkeys(result["name"] for result in results):
        group = [result for result in results if result["name"] == name]
        row = {"name": name, "features": group[0]["features"], "runs": len(group)}
        for metric in ("parameters", "val_accuracy", "val_macro_f1",
                       "test_accuracy", "test_macro_f1", "seconds"):
            values = np.asarray([result[metric] for result in group], dtype=np.float64)
            row[f"{metric}_mean"] = float(values.mean())
            if metric != "parameters":
                row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    summary.sort(key=lambda row: row["val_macro_f1_mean"], reverse=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)
    return summary


def train_feature_model(name, feature_mode, train_data, val_loader,
                        num_channels, num_classes, statistics_mean,
                        statistics_std, device, epochs, seed):
    torch.manual_seed(seed)
    model = FeatureCNN(
        num_channels, num_classes, feature_mode,
        statistics_mean, statistics_std).to(device)
    torch.manual_seed(seed)
    train_loader = base.training_loader(train_data, seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=base.LR_FACTOR,
        patience=base.LR_PATIENCE, min_lr=base.MIN_LR,
    ) if base.USE_LR_SCHEDULER else None)

    history = {key: [] for key in (
        "train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate")}
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            count = targets.size(0)
            total_loss += loss.item() * count
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += count
        train_loss = total_loss / total
        train_accuracy = correct / total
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
        raise RuntimeError(f"Feature variant {name} did not produce a checkpoint.")
    model.load_state_dict(best_state)
    val_loss, val_accuracy, val_macro_f1, _ = evaluate(
        model, val_loader, criterion, device, num_classes)
    elapsed = time.perf_counter() - started
    parameter_count = sum(parameter.numel() for parameter in model.parameters()
                          if parameter.requires_grad)
    result = {
        "name": name,
        "features": "+".join(feature_mode) if feature_mode else "raw",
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


def main():
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(
        description="Compare raw, magnitude, and combined features across random seeds.")
    parser.add_argument("--epochs", type=int, default=base.EPOCHS,
                        help="Maximum epochs per feature and seed (default: current CNN setting).")
    parser.add_argument("--features", nargs="+", choices=FEATURES,
                        default=["raw", "magnitude", "all"],
                        help="Feature variants to run; defaults to raw, magnitude, and all.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46],
                        help="Random seeds; defaults to five paired runs.")
    parser.add_argument("--summary-only", action="store_true",
                        help="Rebuild the aggregate CSV from saved per-seed results without training.")
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--results", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    OUTPUT_DIR = args.results
    if args.summary_only:
        results_path = OUTPUT_DIR / "feature_seed_results.csv"
        if not results_path.is_file():
            parser.error(f"Per-seed results not found: {results_path}")
        with results_path.open(newline="", encoding="utf-8") as stream:
            saved_results = list(csv.DictReader(stream))
        if not saved_results:
            parser.error(f"Per-seed results are empty: {results_path}")
        summary = write_summary(saved_results, OUTPUT_DIR / "feature_seed_summary.csv")
        print(f"Regenerated summary from {len(saved_results)} saved runs:")
        for row in summary:
            print(f"{row['name']}: val macro-F1={row['val_macro_f1_mean']:.4f} "
                  f"+/- {row['val_macro_f1_std']:.4f}; "
                  f"test macro-F1={row['test_macro_f1_mean']:.4f} "
                  f"+/- {row['test_macro_f1_std']:.4f}")
        return
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique integer values")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; seeds: {args.seeds}; max epochs/variant: {args.epochs}")
    print(f"Feature variants: {', '.join(args.features)}")
    print("O/A/S runs keep the fixed original holdout across all seeds and feature variants.")
    print("Test scores use a subdivision of the existing original holdout, not a fresh independent test.")

    recordings, labels, metadata = load_data(
        mode=base.TRAINING_MODE, split=None, return_metadata=True, dataset_path=args.dataset)
    labels = np.asarray(labels, dtype=np.int32)
    class_names = [name for name, _ in sorted(CLASSES.items(), key=lambda item: item[1])]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    curve_dir = OUTPUT_DIR / "training_curves"
    history_dir = OUTPUT_DIR / "training_histories"
    confusion_dir = OUTPUT_DIR / "test_confusion_matrices"
    curve_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    confusion_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    split_metadata = {}

    for seed in args.seeds:
        print(f"\n=== Seed {seed} ===")
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        train_idx, val_idx, test_idx = (base.fixed_source_split(labels, metadata) if metadata["mixture"] is not None else
            split_recordings_for_seed(labels, metadata["recording_ids"], metadata["training_only"], seed))
        val_idx = val_idx[metadata["preprocessing_modes"][val_idx] == base.VALIDATION_MODE]
        test_idx = test_idx[metadata["preprocessing_modes"][test_idx] == base.VALIDATION_MODE]
        for indices in (train_idx, val_idx, test_idx):
            if not np.array_equal(np.unique(labels[indices]), np.arange(len(class_names))):
                raise ValueError(f"Seed {seed} produced a split missing one or more classes.")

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
        statistics_mean, statistics_std = fit_statistics_normalization(X_train)
        train_data = base.make_training_data(X_train, y_train, contexts, mean, std, metadata, train_idx)
        val_loader = base.make_loader(X_val, y_val)
        test_loader = base.make_loader(X_test, y_test)
        print(f"Split windows: {len(X_train)} train, {len(X_val)} validation, "
              f"{len(X_test)} test")

        split_metadata[seed] = {
            "train_recording_ids": np.unique(metadata["recording_ids"][train_idx]),
            "val_recording_ids": np.unique(metadata["recording_ids"][val_idx]),
            "test_recording_ids": np.unique(metadata["recording_ids"][test_idx]),
        }
        seed_results = []
        seed_checkpoints = {}
        seed_confusions = {}
        for name in args.features:
            feature_mode = FEATURES[name]
            run_name = f"{name}_seed_{seed}"
            print(f"\nTraining {run_name}: {feature_mode or ('raw input',)}")
            result, state, history = train_feature_model(
                name, feature_mode, train_data, val_loader, X_train.shape[-1],
                len(class_names), statistics_mean, statistics_std,
                device, args.epochs, seed)
            model = FeatureCNN(
                X_test.shape[-1], len(class_names), feature_mode,
                statistics_mean, statistics_std).to(device)
            model.load_state_dict(state)
            test_loss, test_accuracy, test_macro_f1, test_confusion = evaluate(
                model, test_loader, nn.CrossEntropyLoss(), device, len(class_names))
            result.update({
                "seed": seed,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "test_macro_f1": test_macro_f1,
            })
            seed_results.append(result)
            all_results.append(result)
            seed_checkpoints[name] = state
            seed_confusions[name] = test_confusion
            save_training_curves(
                run_name, history, curve_dir / f"{run_name}.png")
            np.savez(history_dir / f"{run_name}.npz", **history)
            save_confusion_matrix(
                test_confusion, class_names,
                confusion_dir / f"{run_name}.png")
            print(f"  val macro-F1={result['val_macro_f1']:.4f}; "
                  f"test macro-F1={test_macro_f1:.4f}")

        seed_winner = max(seed_results, key=lambda row: (
            row["val_macro_f1"], row["val_accuracy"], -row["parameters"]))
        winner_name = seed_winner["name"]
        winner_mode = FEATURES[winner_name]
        torch.save({
            "feature_variant": winner_name,
            "feature_mode": winner_mode,
            "model_state_dict": seed_checkpoints[winner_name],
            "num_channels": X_train.shape[-1],
            "num_classes": len(class_names),
            "class_names": class_names,
            "window_size": base.WINDOW_SIZE,
            "pool_bins": base.POOL_BINS,
            "dropout": base.DROPOUT,
            "seed": seed,
            "best_epoch": seed_winner["best_epoch"],
        }, OUTPUT_DIR / f"best_model_seed_{seed}.pt")
        np.savez(
            OUTPUT_DIR / f"preprocessing_seed_{seed}.npz",
            mean=mean, std=std,
            statistics_mean=statistics_mean.numpy(),
            statistics_std=statistics_std.numpy(),
            class_names=class_names,
            channels=base.CHANNELS[base.CHANNEL_MODE],
            window_size=base.WINDOW_SIZE,
            sample_rate_hz=base.SAMPLE_RATE_HZ,
            **split_metadata[seed])
        print(f"Seed {seed} validation-selected: {winner_name}; "
              f"held-out test accuracy={seed_winner['test_accuracy']:.2%}")

    fieldnames = ("seed", "name", "features", "parameters", "best_epoch",
                  "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                  "val_macro_f1", "seconds", "test_loss", "test_accuracy",
                  "test_macro_f1")
    with (OUTPUT_DIR / "feature_seed_results.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in all_results:
            writer.writerow(result)

    summary = write_summary(all_results, OUTPUT_DIR / "feature_seed_summary.csv")

    print("\nRepeated-holdout summary (mean +/- standard deviation):")
    for row in summary:
        print(f"{row['name']}: val macro-F1={row['val_macro_f1_mean']:.4f} "
              f"+/- {row['val_macro_f1_std']:.4f}; "
              f"test macro-F1={row['test_macro_f1_mean']:.4f} "
              f"+/- {row['test_macro_f1_std']:.4f}")
    print(f"Saved per-seed results, summary, plots, histories, checkpoints and splits to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()