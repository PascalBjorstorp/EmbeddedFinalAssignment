from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / ".build/trainingData_OAS_v2/dataset.npz"
ORIGINAL_DATA_PATH = ROOT / "trainingData_mixed/dataset.npz"
sys.path.insert(0, str(ROOT))
from PCFiles.dataset.training_dataset import Dataset as SourceDataset, ensure_dataset

CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
CLASSES = {"idle": 0, "square": 1, "triangle": 2, "circle": 3, "stroke": 4}
MODES = ("unfiltered", "FIR", "IIR")
Q12_SCALE = 4096.0


def load_data(mode="FIR", split=None, return_metadata=False, dataset_path=None):
    """Load fixed-size IMU windows as float32 arrays with labels.

    Use mode="mixed" to include all three preprocessing modes. Set split=None
    to return all recordings for a caller-managed split, or use an archive split.
    """
    if mode not in (*MODES, "mixed"):
        raise ValueError(f"mode must be one of {(*MODES, 'mixed')}, got {mode!r}.")
    if split not in (None, "train", "validation"):
        raise ValueError("split must be 'train', 'validation', or None.")
    if mode == "mixed" and split == "validation":
        raise ValueError("Choose one preprocessing mode for validation.")
    path = Path(dataset_path) if dataset_path is not None else DATA_PATH
    path = ensure_dataset(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {path}. Run python PCFiles/dataset/prepareTrainingMixture.py from the repository root.")
    # Validate lineage, source counts and fixed split with the same reader as SNN.
    source = None if path.resolve() == ORIGINAL_DATA_PATH.resolve() else SourceDataset(path)
    if source is not None and source.mixture is None:
        raise ValueError("Expected an O/A/S mixture export. Use the original archive explicitly for original-only experiments.")
    with np.load(path, allow_pickle=False) as data:
        classes = tuple(data["classes"].tolist())
        channels = tuple(data["channels"].tolist())
        modes = tuple(data["modes"].tolist())
        labels = data["labels"].astype(np.int32)
        splits = data["splits"]
        recording_ids = data["recording_ids"]
        sessions = data["sessions"]
        training_only = data["training_only"]
        categories = np.full(len(labels), "O") if source is None else source.categories
        mixture = None if source is None else source.mixture
        weights = np.ones(len(labels)) if source is None else source.sampling_weights

        if classes != tuple(CLASSES) or channels != CHANNELS or modes != MODES:
            raise ValueError("Dataset class, channel, or preprocessing-mode metadata is unexpected.")

        if mode == "mixed":
            if "mixed_q12" in data.files:
                windows = data["mixed_q12"]
            else:
                windows = np.stack([data[f"{name}_q12"] for name in MODES], axis=1)
            if windows.ndim != 4 or windows.shape[1] != len(MODES):
                raise ValueError(f"Expected mixed_q12 with shape (N, {len(MODES)}, T, 6), got {windows.shape}.")
            windows = windows.reshape(-1, *windows.shape[2:])
            labels = np.repeat(labels, len(MODES))
            splits = np.repeat(splits, len(MODES))
            recording_ids = np.repeat(recording_ids, len(MODES))
            sessions = np.repeat(sessions, len(MODES))
            training_only = np.repeat(training_only, len(MODES))
            categories = np.repeat(categories, len(MODES))
            weights = np.repeat(weights, len(MODES))
            preprocessing_modes = np.tile(np.asarray(MODES), len(labels) // len(MODES))
        else:
            windows = data[f"{mode}_q12"]
            preprocessing_modes = np.full(len(labels), mode)

        if windows.dtype != np.int16 or windows.ndim != 3 or windows.shape[2] != len(CHANNELS):
            raise ValueError(f"Expected signed Q12 windows with shape (N, T, 6), got {windows.shape} ({windows.dtype}).")
        if split is not None:
            selected = splits == split
            windows = windows[selected]
            labels = labels[selected]
            recording_ids = recording_ids[selected]
            sessions = sessions[selected]
            training_only = training_only[selected]
            categories = categories[selected]
            weights = weights[selected]
            preprocessing_modes = preprocessing_modes[selected]

    if not len(windows):
        raise ValueError(f"No recordings found for mode={mode!r}, split={split!r}.")
    windows = windows.astype(np.float32) / Q12_SCALE
    metadata = {
        "recording_ids": recording_ids,
        "sessions": sessions,
        "training_only": training_only,
        "preprocessing_modes": preprocessing_modes,
        "splits": splits,
        "categories": categories,
        "mixture": mixture,
        "sampling_weights": weights,
    }
    result = (list(windows), labels)
    return (*result, metadata) if return_metadata else result


if __name__ == "__main__":
    recordings, labels = load_data(mode="mixed", split=None)
    print("Windows across all modes:", len(recordings))
    print("Window shape:", recordings[0].shape)
    for class_name, label in CLASSES.items():
        print(f"{class_name}: {np.sum(labels == label)}")
