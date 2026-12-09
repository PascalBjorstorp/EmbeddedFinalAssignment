"""Software proof of concept: six-axis IMU -> 1D CNN.
PyTorch version. Place next to Data_extraction.py (load_data() and CLASSES).
Run: python cnn_mlp.py
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
import matplotlib
matplotlib.use("Agg")  # Save plots even without a graphical desktop.
import matplotlib.pyplot as plt

# ----------------------- Configuration -----------------------
SEED = 42
SAMPLE_RATE_HZ = 48.741
WINDOW_SIZE = 147
CHANNEL_MODE = "all"  # "all", "accel", or "gyro"
TRAINING_MODE = "mixed"
VALIDATION_MODE = "FIR"
VALIDATION_FRACTION = 0.40
TEST_FRACTION = 0.0
EPOCHS = 200
BATCH_SIZE = 128
# Training-only improvements; set switches/values to baseline for ablations.
POOL_BINS = 8
DROPOUT = 0.20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
USE_LR_SCHEDULER = True
LR_FACTOR = 0.5
LR_PATIENCE = 5
MIN_LR = 1e-5
EARLY_STOP_PATIENCE = 25

USE_AUGMENTATION = False  # A is already sensor-conditioned; do not distort O or S.
AUG_PROB = 0.8
AUG_SCALE = 0.10   # scale motion deviations by 0.9 to 1.1
AUG_NOISE_STD = 0.02  # in normalized units
RESULTS = Path(__file__).resolve().parent / "results" / "pytorch" / "oas_squared_magnitude" / CHANNEL_MODE
CHANNELS = {"all": [0, 1, 2, 3, 4, 5], "accel": [0, 1, 2], "gyro": [3, 4, 5]}


def split_recordings(labels, recording_ids, training_only):
    """Create a stratified split by recording, keeping mode variants together."""
    labels = np.asarray(labels)
    recording_ids = np.asarray(recording_ids)
    training_only = np.asarray(training_only, dtype=bool)
    if not (labels.shape == recording_ids.shape == training_only.shape):
        raise ValueError("Labels, recording IDs, and training-only flags must have matching shapes.")

    unique_ids, first_indices, inverse = np.unique(
        recording_ids, return_index=True, return_inverse=True)
    recording_labels = labels[first_indices]
    recording_training_only = training_only[first_indices]
    if (not np.array_equal(labels, recording_labels[inverse])
            or not np.array_equal(training_only, recording_training_only[inverse])):
        raise ValueError("Rows for each recording must have consistent labels and metadata.")

    rng = np.random.default_rng(SEED)
    train_ids, val_ids, test_ids = [], [], []
    for label in np.unique(recording_labels):
        class_indices = np.flatnonzero(recording_labels == label)
        forced_train = class_indices[recording_training_only[class_indices]]
        eligible = class_indices[~recording_training_only[class_indices]]
        n_val = max(1, int(round(VALIDATION_FRACTION * len(class_indices))))
        n_test = max(1, int(round(TEST_FRACTION * len(class_indices))))
        if len(eligible) < n_val + n_test:
            raise ValueError(f"Class {label}: not enough eligible recordings for validation and test.")
        shuffled = rng.permutation(eligible)
        val_ids.extend(unique_ids[shuffled[:n_val]])
        test_ids.extend(unique_ids[shuffled[n_val:n_val+n_test]])
        train_ids.extend(unique_ids[forced_train])
        train_ids.extend(unique_ids[shuffled[n_val+n_test:]])

    index_splits = []
    for group_ids in (train_ids, val_ids, test_ids):
        indices = np.flatnonzero(np.isin(recording_ids, group_ids))
        index_splits.append(rng.permutation(indices))
    return tuple(index_splits)


def fixed_source_split(labels, metadata):
    """Keep the generator's fixed training split; subdivide only O validation.

    The test subdivision is not an independent test: the original holdout has
    already been used for model selection. Identical split for every seed.
    """
    if metadata["mixture"] is None:
        return split_recordings(labels, metadata["recording_ids"], metadata["training_only"])
    ids = metadata["recording_ids"]
    categories = metadata["categories"]
    split = metadata["splits"]
    train = np.flatnonzero(split == "train")
    holdout = np.flatnonzero(split == "validation")
    if not np.all(categories[holdout] == "O") or not np.all(split[categories != "O"] == "train"):
        raise ValueError("Generated recordings must never enter evaluation.")
    rng = np.random.default_rng(42)
    val_ids, test_ids = [], []
    for c in np.unique(labels):
        eligible = rng.permutation(np.unique(ids[holdout[labels[holdout] == c]]))
        if len(eligible) < 2:
            raise ValueError("Each class requires at least two held-out original recordings.")
        mid = (len(eligible)+1)//2
        val_ids.extend(eligible[:mid])
        test_ids.extend(eligible[mid:])
    val = holdout[np.isin(ids[holdout], val_ids)]
    test = holdout[np.isin(ids[holdout], test_ids)]
    assert len(set(ids[train]) & set(ids[holdout])) == 0
    assert len(val)+len(test)==len(holdout)
    return train, val, test


def make_training_data(X, y, contexts, mean, std, metadata, indices):
    """Attach source identity to normalized windows, in the same row order."""
    mixture = metadata["mixture"]
    if mixture is None and USE_AUGMENTATION:
        return AugmentedTrainingDataset(contexts, y, mean, std)
    data = TensorDataset(torch.from_numpy(np.ascontiguousarray(X.transpose(0,2,1))).float(),
                         torch.as_tensor(y, dtype=torch.long))
    data.source_mixture = mixture
    data.source_categories = metadata["categories"][indices]
    if mixture is not None:
        ids = metadata["recording_ids"][indices]
        counts = {c:len(np.unique(ids[data.source_categories==c])) for c in "OAS"}
        if counts != mixture["counts"]:
            raise ValueError(f"Training pool mismatch: {counts} != {mixture['counts']}")
        print("Training source recordings:", counts, "sampling fractions:", mixture["fractions"])
    return data


def training_loader(data, seed):
    from source_sampler import SourceBatchSampler
    mixture = getattr(data, "source_mixture", None)
    if mixture is None:
        return DataLoader(data, batch_size=BATCH_SIZE, shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
    sampler = SourceBatchSampler(data.source_categories, mixture["fractions"], BATCH_SIZE,
                                 mixture["steps_per_epoch"], seed)
    return DataLoader(data, batch_sampler=sampler)


def report_source_draws(loader):
    sampler = loader.batch_sampler
    if hasattr(sampler, "audit"):
        counts = sampler.audit()
        print("Actual training source draws:", counts)
        return counts
    return None


def prepare_window(recording, return_context=False):
    """Select channels from an already-windowed, normalized IMU recording."""
    raw = np.asarray(recording, dtype=np.float32)
    if raw.shape != (WINDOW_SIZE, 6):
        raise ValueError(f"Expected a prepared window of shape ({WINDOW_SIZE}, 6), got {raw.shape}.")
    if not np.isfinite(raw).all():
        raise ValueError("Recording contains NaN or infinity.")
    window = raw[:, CHANNELS[CHANNEL_MODE]]
    if not return_context:
        return window
    return window, (window.copy(), 0)


def make_dataset(recordings, labels, indices, return_context=False):
    windows, contexts = [], []
    for idx in indices:
        try:
            prepared = prepare_window(recordings[idx], return_context=return_context)
            if return_context:
                window, context = prepared
                windows.append(window)
                contexts.append(context)
            else:
                windows.append(prepared)
        except ValueError as exc:
            raise ValueError(f"Recording index {idx}, label {labels[idx]}: {exc}") from exc
    result = (np.stack(windows), labels[indices].astype(np.int32))
    return (*result, contexts) if return_context else result


class AugmentedTrainingDataset(Dataset):
    """Random augmentation on training examples only, after fixed normalization."""
    def __init__(self, contexts, labels, mean, std):
        self.contexts = [
            (torch.from_numpy(np.ascontiguousarray(((x-mean)/std).T)).float(), center)
            for x, center in contexts
        ]
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        context, center = self.contexts[idx]
        augment = torch.rand(()).item() < AUG_PROB
        start = center
        if augment:
            # Every offset in the context is a valid crop of real samples.
            max_offset = context.shape[1] - WINDOW_SIZE
            start = int(torch.randint(max_offset+1, ()).item())
        x = context[:, start:start+WINDOW_SIZE].clone()
        if augment:
            # One mild gain per recording, around each channel's temporal mean.
            # This preserves the channel offsets and relative motion amplitudes.
            gain = 1 + AUG_SCALE * (2*torch.rand(())-1)
            offset = x.mean(dim=1, keepdim=True)
            x = offset + gain * (x-offset)
            x = x + AUG_NOISE_STD * torch.randn_like(x)
        return x, self.labels[idx]


def append_squared_magnitude(inputs):
    """Append per-sample squared acceleration and gyro magnitudes to (B, C, T) input."""
    if inputs.ndim != 3 or inputs.shape[1] not in (3, 6):
        raise ValueError("Expected IMU input with shape (batch, 3 or 6, time).")
    channels = [inputs]
    if inputs.shape[1] == 6:
        channels.extend((
            inputs[:, :3].square().sum(dim=1, keepdim=True),
            inputs[:, 3:6].square().sum(dim=1, keepdim=True),
        ))
    else:
        channels.append(inputs.square().sum(dim=1, keepdim=True))
    return torch.cat(channels, dim=1)


class IMUCNN(nn.Module):
    """Six-axis IMU CNN with squared accel/gyro magnitudes derived in forward."""
    def __init__(self, num_channels, num_classes):
        super().__init__()
        if num_channels not in (3, 6):
            raise ValueError("Squared magnitude features require three or six IMU channels.")
        magnitude_channels = 2 if num_channels == 6 else 1
        self.features = nn.Sequential(
            nn.Conv1d(num_channels + magnitude_channels, 32, kernel_size=15, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 16, kernel_size=7, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(POOL_BINS),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=DROPOUT),
        )
        self.classifier = nn.Linear(16*POOL_BINS, num_classes)

    def forward(self, x):
        return self.classifier(self.features(append_squared_magnitude(x)))


def make_loader(X, y, shuffle=False):
    # NumPy recordings are (batch, time, channels). PyTorch Conv1d
    # expects (batch, channels, time). Keep sensor ordering unchanged.
    inputs = torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).float()
    targets = torch.from_numpy(y.astype(np.int64))
    return DataLoader(TensorDataset(inputs, targets), batch_size=BATCH_SIZE,
                      shuffle=shuffle, generator=torch.Generator().manual_seed(SEED))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            n = targets.size(0)
            total_loss += loss.item() * n
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += n
    return total_loss / total, correct / total


def main():
    from Data_extraction import load_data, CLASSES, DATA_PATH
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    results = args.results

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch device: {device}")
    if WINDOW_SIZE < 4:
        raise ValueError("WINDOW_SIZE must be >= 4.")
    if VALIDATION_MODE not in ("unfiltered", "FIR", "IIR"):
        raise ValueError("VALIDATION_MODE must be 'unfiltered', 'FIR', or 'IIR'.")

    results.mkdir(parents=True, exist_ok=True)
    recordings, labels, metadata = load_data(
        mode=TRAINING_MODE, split=None, return_metadata=True, dataset_path=args.dataset)
    labels = np.asarray(labels, dtype=np.int32)
    class_names = [name for name, _ in sorted(CLASSES.items(), key=lambda p: p[1])]
    num_classes = len(class_names)
    expected_labels = np.arange(num_classes)
    if len(recordings) != len(labels) or not np.array_equal(np.unique(labels), expected_labels):
        raise ValueError("Data must contain every consecutive class label.")
    train_idx, val_idx, test_idx = fixed_source_split(labels, metadata)
    if metadata["mixture"] is not None:
        print("Evaluation uses two disjoint subdivisions of the fixed original holdout; not an independent test.")
    val_idx = val_idx[metadata["preprocessing_modes"][val_idx] == VALIDATION_MODE]
    test_idx = test_idx[metadata["preprocessing_modes"][test_idx] == VALIDATION_MODE]
    for split_name, indices in (("Train", train_idx), ("Validation", val_idx), ("Test", test_idx)):
        split_labels = labels[indices]
        if not np.array_equal(np.unique(split_labels), expected_labels):
            raise ValueError(f"{split_name} split must contain every class, including idle.")
        recording_count = len(np.unique(metadata["recording_ids"][indices]))
        print(f"{split_name} split: {recording_count} recordings, {len(indices)} windows")
    print(f"\nSampling rate: {SAMPLE_RATE_HZ:.2f} Hz")
    print(f"Window duration: {WINDOW_SIZE / SAMPLE_RATE_HZ:.3f} s")
    print(f"Training modes: {TRAINING_MODE}; validation mode: {VALIDATION_MODE}")
    print(f"Channels: {CHANNEL_MODE}; classes: {class_names}")
    print("CNN inputs: standardized axes plus squared magnitude features (sum of squares)")

    X_train, y_train, train_contexts = make_dataset(
        recordings, labels, train_idx, return_context=True)
    X_val, y_val = make_dataset(recordings, labels, val_idx)
    X_test, y_test = make_dataset(recordings, labels, test_idx)
    print("\nTensor shapes (recordings, time steps, channels):")
    for name, X, y in (("Train", X_train, y_train), ("Validation", X_val, y_val),
                       ("Test", X_test, y_test)):
        print(name, X.shape, "class counts:", np.bincount(y, minlength=num_classes))

    # Fit normalization using TRAINING data only, independently per channel.
    mean = X_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = X_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std
    np.savez(results / "preprocessing.npz", mean=mean, std=std,
             class_names=class_names, channels=CHANNELS[CHANNEL_MODE],
             magnitude_features="squared_sum_of_standardized_axes",
             sample_rate_hz=SAMPLE_RATE_HZ, window_size=WINDOW_SIZE,
             training_mode=TRAINING_MODE, validation_mode=VALIDATION_MODE,
             seed=SEED, validation_fraction=len(val_idx)/len(np.unique(metadata["recording_ids"])),
             test_fraction=len(test_idx)/len(np.unique(metadata["recording_ids"])),
             train_recording_ids=np.unique(metadata["recording_ids"][train_idx]),
             val_recording_ids=np.unique(metadata["recording_ids"][val_idx]),
             test_recording_ids=np.unique(metadata["recording_ids"][test_idx]))

    train_data = make_training_data(X_train, y_train, train_contexts, mean, std, metadata, train_idx)
    train_loader = training_loader(train_data, SEED)
    print(f"Dropout: {DROPOUT}; AdamW weight decay: {WEIGHT_DECAY}; LR scheduler: {USE_LR_SCHEDULER}")
    val_loader = make_loader(X_val, y_val)
    test_loader = make_loader(X_test, y_test)
    model = IMUCNN(X_train.shape[-1], num_classes).to(device)
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    criterion = nn.CrossEntropyLoss()  # Includes log-softmax; no softmax in forward().
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
    ) if USE_LR_SCHEDULER else None)
    history = {key: [] for key in ("loss", "accuracy", "val_loss", "val_accuracy")}
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    lr_history = []
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        lr_history.append(lr)
        loss, acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        for key, value in zip(history, (loss, acc, val_loss, val_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:02d}/{args.epochs}: loss={loss:.4f}, accuracy={acc:.2%}, "
              f"val_loss={val_loss:.4f}, val_accuracy={val_acc:.2%}, lr={lr:.2e}")
        if scheduler is not None:
            scheduler.step(val_loss)
            if optimizer.param_groups[0]["lr"] < lr:
                print(f"Learning rate reduced to {optimizer.param_groups[0]['lr']:.2e}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= EARLY_STOP_PATIENCE:
                print(f"Early stopping: validation loss has not improved for {EARLY_STOP_PATIENCE} epochs.")
                break
    source_draws = report_source_draws(train_loader)
    if best_state is None:
        raise RuntimeError("No valid checkpoint; check data and training loss.")
    print(f"Restoring epoch {best_epoch} (validation loss {best_loss:.4f})")
    model.load_state_dict(best_state)
    val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
    test_loss, test_accuracy = run_epoch(model, test_loader, criterion, device)
    model.eval()
    with torch.no_grad():
        test_logits = torch.cat([model(inputs.to(device)).cpu() for inputs, _ in test_loader])
    test_predictions = test_logits.argmax(dim=1).numpy()
    print(f"\nValidation accuracy: {val_accuracy*100:.2f}% (loss: {val_loss:.4f})")
    print(f"Held-out test accuracy: {test_accuracy*100:.2f}% (loss: {test_loss:.4f})")

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (y_test, test_predictions), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Recordings")
    ax.set_xticks(np.arange(num_classes))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticks(np.arange(num_classes))
    ax.set_yticklabels(class_names)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"Held-out test confusion matrix ({VALIDATION_MODE})")
    threshold = confusion.max() / 2
    for row in range(num_classes):
        for column in range(num_classes):
            color = "white" if confusion[row, column] > threshold else "black"
            ax.text(column, row, str(confusion[row, column]),
                    ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(results / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot(history[metric], label="Training")
        ax.plot(history["val_" + metric], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=metric.capitalize())
        ax.legend()
    fig.tight_layout()
    fig.savefig(results / "training_curves.png", dpi=150)
    plt.close(fig)

    torch.save({"model_state_dict": best_state, "num_channels": X_train.shape[-1],
                "model_input_channels": X_train.shape[-1] + (2 if X_train.shape[-1] == 6 else 1),
                "magnitude_features": "squared_sum_of_standardized_axes",
                "num_classes": num_classes, "window_size": WINDOW_SIZE,
                "class_names": class_names, "pool_bins": POOL_BINS, "dropout": DROPOUT,
                "sample_rate_hz": SAMPLE_RATE_HZ, "training_mode": TRAINING_MODE,
                "validation_mode": VALIDATION_MODE, "best_epoch": best_epoch}, results / "imu_cnn.pt")
    np.savez(results / "training_history.npz", **history, learning_rate=lr_history,
             best_epoch=best_epoch, dropout=DROPOUT, weight_decay=WEIGHT_DECAY,
             augmentation=USE_AUGMENTATION, aug_probability=AUG_PROB,
             aug_scale=AUG_SCALE, aug_noise_std=AUG_NOISE_STD, scheduler=USE_LR_SCHEDULER,
             batch_size=BATCH_SIZE, seed=SEED, pool_bins=POOL_BINS)
    if source_draws is not None:
        import json
        (results / "source_sampling.json").write_text(json.dumps({"mixture":metadata["mixture"],"draws":source_draws},indent=2)+"\n")
    print(f"Saved model, normalization and training history to {results}")


if __name__ == "__main__":
    main()
