"""Load the shared O/A/S training mixture for the direct CNN: every recording in all three filter modes."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PCFiles.dataset.training_dataset import DEFAULT_DATASET as DATA_PATH, Dataset

CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
CLASSES = {"idle": 0, "square": 1, "triangle": 2, "circle": 3, "stroke": 4}
MODES = ("unfiltered", "FIR", "IIR")
Q12_SCALE = 4096.0


def load_data(dataset_path=DATA_PATH):
    """Q12 windows as float (rows: recording x mode), labels and per-row metadata (ids, split, source, weights, mode)."""
    source = Dataset(dataset_path)
    if source.mixture is None:
        raise ValueError(f"{source.path} is not an O/A/S mixture export.")
    with np.load(source.path, allow_pickle=False) as data:
        if (tuple(data["classes"].tolist()) != tuple(CLASSES) or tuple(data["channels"].tolist()) != CHANNELS
                or tuple(data["modes"].tolist()) != MODES):
            raise ValueError("Dataset class, channel, or preprocessing-mode metadata is unexpected.")
        windows = data["mixed_q12"]                                      # (recordings, mode, 147, 6) int16
        if windows.dtype != np.int16 or windows.shape != (len(source.labels), len(MODES), 147, len(CHANNELS)):
            raise ValueError("Mixed windows must be signed Q12 (recording, mode, 147, 6).")

        def rows(values):
            return np.repeat(values, len(MODES))
        metadata = {"recording_ids": rows(source.recording_ids), "splits": rows(source.splits),
                    "categories": rows(source.categories), "sampling_weights": rows(source.sampling_weights),
                    "preprocessing_modes": np.tile(MODES, len(windows)), "mixture": source.mixture,
                    "normalization": source.normalization["modes"]["FIR"]}
        labels = rows(data["labels"].astype(np.int32))
    windows = windows.reshape(-1, *windows.shape[2:]).astype(np.float32) / Q12_SCALE
    return windows, labels, metadata
