"""Helpers shared by the dataset exporters (exportTrainingData.py, generateSensorDataset.py)."""
import numpy as np


def quantize(x):
    return np.clip(np.sign(x)*np.floor(np.abs(x)+.5), -32768, 32767).astype(np.int16)


def recording_quality(raw, lo, hi):
    near_rail = np.any(np.abs(raw.astype(np.int32)) >= 32700, axis=1)
    gesture = int(np.count_nonzero(near_rail[lo:hi]))
    return gesture, int(np.count_nonzero(near_rail)) - gesture


def normalization(train_q6):
    """Compute train-only constants in FPGA AX AY AZ GX GY GZ order."""
    x = np.asarray(train_q6, dtype=np.float64).reshape(-1, 6)
    mu = np.rint(x.mean(0)).astype(np.int64)
    sd = x.std(0, ddof=1)/64
    if np.any(~np.isfinite(sd)) or np.any(sd <= 0):
        raise ValueError("Nonpositive training standard deviation")
    k = np.floor(2**20/sd+.5).astype(np.int64)
    if np.any((k < 1) | (k > 2**31-1)):
        raise ValueError("Normalization gains exceed VHDL integer range")
    return mu, k
