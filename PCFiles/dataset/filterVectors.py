#!/usr/bin/env python3
"""Test vectors for the C simulation of FIR_lowpass and IIR_lowpass (VitisFiles/hls/<core>/test_data).

The cores filter six lanes of 16 bit samples (bus lane order GX GY GZ AX AY AZ) in double precision and round the
result to 16 bit. The expected outputs are made with the same double arithmetic in the same order as the C++, so
the C simulation has to match them exactly. As a second check the same input is run through the path that makes the
training data (scipy lfilter, prepareDataset.quantize); the number of outputs where the two differ is printed.

    python3 PCFiles/dataset/filterVectors.py

Files per core (prefix fir / iir): <prefix>_in.txt, one line "lane0 ... lane5" per sample, and
<prefix>_expected.txt, one line with the six filtered lanes per sample. Run it again after the coefficient headers change.
"""
from pathlib import Path

import numpy as np
from scipy import signal

from prepareDataset import quantize as quantize_array
from testDataHandler import HLS, ROOT, coefficients

SEED = 20261209
LANES = 6


def stimulus():
    """Directed and random 16 bit input, [samples, lanes]: warm-up, steps, rails, noise, sines and a real recording."""
    rng = np.random.RandomState(SEED)
    parts = []
    impulse = np.zeros((300, LANES)); impulse[20] = 20000
    parts.append(impulse)                                   # impulse response and the first, partly empty windows
    parts.append(np.vstack([np.full((300, LANES), 16384.), np.full((300, LANES), -16384.)]))  # steps through every tap
    rails = np.tile([[32767.] * LANES, [-32768.] * LANES], (60, 1))
    parts += [rails, np.full((300, LANES), 32767.), np.full((300, LANES), -32768.)]           # saturation at the rails
    parts.append(rng.randint(-32768, 32768, size=(400, LANES)).astype(float))                 # full-scale noise
    n = np.arange(400)[:, None]
    parts.append(8000 * np.sin(2 * np.pi * n * (0.002 + 0.003 * np.arange(LANES)) + np.arange(LANES)))
    recording = sorted((ROOT / "Data/circle").glob("*.csv"))[0]
    raw = np.loadtxt(recording, delimiter=",", skiprows=1)[:600, 1:7]                         # ax ay az gx gy gz
    parts.append(raw[:, [3, 4, 5, 0, 1, 2]])                                                  # to lane order GX GY GZ AX AY AZ
    x = np.clip(np.rint(np.vstack(parts)), -32768, 32767)
    return x.astype(np.int64)


def quantize(values):
    """Round to 16 bit like imu_filter::quantize: half away from zero, measured on the fraction, saturating."""
    whole = np.trunc(values)
    fraction = values - whole
    return np.clip(whole + (fraction >= .5) - (fraction <= -.5), -32768, 32767).astype(np.int64)


def fir_cpp_order(x, b):
    """FIR_lowpass.cpp: sum over the symmetric pairs from tap 0 up, then the centre tap, one double add after the other."""
    taps, middle = len(b), len(b) // 2
    padded = np.vstack([np.zeros((taps, x.shape[1])), x.astype(float)])
    total = np.zeros(x.shape, dtype=float)
    for tap in range(middle):
        near = padded[taps - tap:taps - tap + len(x)]
        far = padded[taps - (taps - 1 - tap):taps - (taps - 1 - tap) + len(x)]
        total += b[tap] * (near + far)
    return quantize(total + b[middle] * padded[taps - middle:taps - middle + len(x)])


def iir_cpp_order(x, num, den):
    """IIR_lowpass.cpp: three transposed direct form II sections with the gain row in front of each, then the last gain."""
    z1 = np.zeros((3, LANES)); z2 = np.zeros((3, LANES))
    out = np.zeros(x.shape, dtype=float)
    for n, sample in enumerate(x.astype(float)):
        value = sample
        for section in range(3):
            row = 2 * section + 1
            scaled = value * num[3 * (row - 1)]
            filtered = num[3 * row] * scaled + z1[section]
            z1[section] = num[3 * row + 1] * scaled - den[3 * row + 1] * filtered + z2[section]
            z2[section] = num[3 * row + 2] * scaled - den[3 * row + 2] * filtered
            value = filtered
        out[n] = value * num[-3]
    return quantize(out)


def training_path(x, b, num, den):
    """The filters of exportTrainingData.py: scipy lfilter on the whole stream, then prepareDataset.quantize."""
    fir = signal.lfilter(b, [1.0], x.astype(float), axis=0)
    iir = x.astype(float)
    for i in range(1, len(num) // 3 - 1, 2):
        iir = signal.lfilter(num[3 * i:3 * i + 3], den[3 * i:3 * i + 3], iir * num[3 * (i - 1)], axis=0)
    iir = iir * num[-3]
    return quantize_array(fir).astype(np.int64), quantize_array(iir).astype(np.int64)


def write(directory, prefix, x, y):
    directory.mkdir(parents=True, exist_ok=True)
    np.savetxt(directory / f"{prefix}_in.txt", x, fmt="%d")
    np.savetxt(directory / f"{prefix}_expected.txt", y, fmt="%d")


def main():
    b = coefficients("FIR_coefficients.h", "B")
    num = coefficients("IIR_coefficients.h", "NUM")
    den = coefficients("IIR_coefficients.h", "DEN")
    assert len(b) == 261 and np.allclose(b, b[::-1]) and len(num) == len(den) == 21
    x = stimulus()
    fir, iir = fir_cpp_order(x, b), iir_cpp_order(x, num, den)
    training_fir, training_iir = training_path(x, b, num, den)
    for name, ours, theirs in (("FIR", fir, training_fir), ("IIR", iir, training_iir)):
        differ = int(np.count_nonzero(ours != theirs))
        print(f"{name}: {len(x)} samples x {LANES} lanes; training path (lfilter) differs in {differ} of {ours.size} outputs"
              f"{'' if not differ else f', largest {int(np.abs(ours - theirs).max())} LSB'}")
    write(HLS / "FIR_lowpass/test_data", "fir", x, fir)
    write(HLS / "IIR_lowpass/test_data", "iir", x, iir)


if __name__ == "__main__":
    main()
