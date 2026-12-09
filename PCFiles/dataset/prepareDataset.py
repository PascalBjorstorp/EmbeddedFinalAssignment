"""Read raw ADC rows and replay the IMU training preprocessing."""
import csv
import hashlib

import numpy as np
from scipy import signal

from imu_compensator import Compensator
from testDataHandler import calibration_constants, coefficients


def read_adc_rows(stream, *, batch_timestamps=False):
    """Read time and six signed ADC channels after the CSV header."""
    rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    if rows.shape[1] != 7 or not np.isfinite(rows).all():
        raise ValueError(f"{stream.name}: invalid ADC columns or nonfinite data")
    times, counts = rows[:, 0], rows[:, 1:]
    steps = np.diff(times)
    if (np.any(steps < 0) or (not batch_timestamps and np.any(steps == 0))
            or np.any(counts != np.rint(counts)) or np.any((counts < -32768) | (counts > 32767))):
        raise ValueError(f"{stream.name}: invalid timestamp or raw counts")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantize(x):
    return np.clip(np.sign(x)*np.floor(np.abs(x)+.5), -32768, 32767).astype(np.int16)


def preprocessing_constants(calibration):
    c = calibration_constants(calibration)  # Verify against the HLS constants.
    b = np.asarray(coefficients("FIR_coefficients.h", "B"), dtype=np.float64)
    num = np.asarray(coefficients("IIR_coefficients.h", "NUM")).reshape(-1, 3)
    den = np.asarray(coefficients("IIR_coefficients.h", "DEN")).reshape(-1, 3)
    if len(b) != 261 or num.shape != (7, 3) or den.shape != (7, 3):
        raise ValueError("Filter headers differ from the expected 261-tap FIR and three SOS IIR")
    if not np.all(np.isfinite(b)) or not np.allclose(b, b[::-1], atol=1e-14, rtol=0):
        raise ValueError("Unexpected FIR coefficients")
    if not np.isfinite(num).all() or not np.isfinite(den).all():
        raise ValueError("Nonfinite IIR coefficients")
    for section in (1, 3, 5):
        if den[section, 0] != 1 or np.any(np.abs(np.roots(den[section])) >= 1):
            raise ValueError("Invalid or unstable IIR section")
    return c, b, num, den


def filter_fingerprints(b, num, den):
    return {
        "fir_coefficients_sha256": hashlib.sha256(b.astype("<f8").tobytes()).hexdigest(),
        "iir_coefficients_sha256": hashlib.sha256(np.r_[num.ravel(), den.ravel()].astype("<f8").tobytes()).hexdigest(),
    }


def filter_streams(x, b, num, den):
    """Filter the full stream with zero initial state and separate IIR gains."""
    fir = signal.lfilter(b, [1.0], x, axis=0)
    iir = x
    for i in range(1, len(num) - 1, 2):
        iir = signal.lfilter(num[i], den[i], iir * num[i-1, 0], axis=0)
    return fir, iir * num[-1, 0]


def preprocess_streams(raw, c, b, num, den, decimation, *, reject_clipping=False, progress=None):
    """Return decimated Q6 streams in unfiltered, FIR, IIR order."""
    model = Compensator(c)
    valid = []
    if progress is not None:
        progress("Compensating recorded IMU", 5)
    for i, row in enumerate(raw.astype(np.int16, copy=False).tolist()):
        if (result := model.sample(row)) is not None:
            valid.append(result[0])
        if progress is not None and i % 2048 == 0:
            progress("Compensating recorded IMU", 5 + int(40*i/len(raw)))
    x = np.asarray(valid, dtype=np.float64)
    if x.shape != (len(raw) - c["N0"], 6):
        raise ValueError("Unexpected compensation warm-up or insufficient data")
    if progress is not None:
        progress("Filtering and decimating", 48)
    fir, iir = filter_streams(x, b, num, den)
    if reject_clipping and any(np.any(np.abs(v) > 32767.5) for v in (fir, iir)):
        return None
    # Quantization is per sample, so only quantize retained values.
    return tuple(np.ascontiguousarray(quantize(v[::decimation])) for v in (x, fir, iir))


def cue_windows(streams, cue, warmup, decimation, window, fir_delay, iir_delay, *, require_full=False):
    """Crop at the first retained sample at or after each mode's delayed cue."""
    starts = [(cue + delay - warmup + decimation - 1) // decimation
              for delay in (0, fir_delay, iir_delay)]
    if require_full and any(not 0 <= start <= len(stream) - window for stream, start in zip(streams, starts)):
        return None
    starts = tuple(min(max(start, 0), len(stream)) for stream, start in zip(streams, starts))
    return tuple(stream[start:start+window] for stream, start in zip(streams, starts)), starts


def recording_quality(raw, lo, hi):
    near_rail = np.any(np.abs(raw.astype(np.int32)) >= 32700, axis=1)
    gesture = int(np.count_nonzero(near_rail[lo:hi]))
    return gesture, int(np.count_nonzero(near_rail)) - gesture
