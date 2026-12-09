#!/usr/bin/env python3
"""Test vectors for the C simulation of FIR_lowpass and IIR_lowpass (VitisFiles/hls/<core>/test_data).

The cores filter six lanes of 16 bit samples (bus lane order GX GY GZ AX AY AZ) in fixed point and round the result to
16 bit. The expected outputs are made by the integer models of filterFixed.py, which do the same arithmetic, so the
C simulation has to match them exactly. As a second check the same input is run through the path that makes the
training data (scipy lfilter in double, prepareDataset.quantize); the number of outputs where the two differ is printed.
That number is not guaranteed to be zero (an output that lies within 1e-8 of a rounding tie can go either way) but it is
zero on all recorded data.

    python3 PCFiles/dataset/filterVectors.py            # write the vectors
    python3 PCFiles/dataset/filterVectors.py --survey   # compare with the training path on every recording in Data/

Files per core (prefix fir / iir): <prefix>_in.txt, one line "lane0 ... lane5" per sample, and
<prefix>_expected.txt, one line with the six filtered lanes per sample. Run it again after the coefficient headers change
(and filterFixed.py before it, to bring the constants of the cores up to date).
"""
import sys

import numpy as np
from scipy import signal

from filterFixed import fir_filter, iir_filter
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


def fixed_point(x):
    """The cores' arithmetic (filterFixed.py) for every lane of x, [samples, lanes]."""
    fir = np.stack([fir_filter(x[:, lane]) for lane in range(LANES)], axis=1)
    iir = np.stack([iir_filter(x[:, lane]) for lane in range(LANES)], axis=1)
    return fir.astype(np.int64), iir.astype(np.int64)


def training_path(x, b, num, den):
    """The filters of exportTrainingData.py: scipy lfilter on the whole stream, then prepareDataset.quantize."""
    fir = signal.lfilter(b, [1.0], x.astype(float), axis=0)
    iir = x.astype(float)
    for i in range(1, len(num) // 3 - 1, 2):
        iir = signal.lfilter(num[3 * i:3 * i + 3], den[3 * i:3 * i + 3], iir * num[3 * (i - 1)], axis=0)
    iir = iir * num[-3]
    return quantize_array(fir).astype(np.int64), quantize_array(iir).astype(np.int64)


def compare(x):
    """Fixed point filters against the training path on x: [(name, ours, differing outputs, largest difference)]."""
    b = coefficients("FIR_coefficients.h", "B")
    num = coefficients("IIR_coefficients.h", "NUM")
    den = coefficients("IIR_coefficients.h", "DEN")
    assert len(b) == 261 and np.allclose(b, b[::-1]) and len(num) == len(den) == 21
    ours = fixed_point(x)
    theirs = training_path(x, b, num, den)
    return [(name, o, int(np.count_nonzero(o != t)), int(np.abs(o - t).max()))
            for name, o, t in zip(("FIR", "IIR"), ours, theirs)]


def write(directory, prefix, x, y):
    directory.mkdir(parents=True, exist_ok=True)
    np.savetxt(directory / f"{prefix}_in.txt", x, fmt="%d")
    np.savetxt(directory / f"{prefix}_expected.txt", y, fmt="%d")


def survey():
    """Counts the outputs on which the fixed point filters and the training path differ, over every recording."""
    files = [f for f in sorted((ROOT / "Data").glob("*/*.csv")) if "calibration" not in f.name]
    totals = {"FIR": [0, 0, 0], "IIR": [0, 0, 0]}  # outputs, differing, largest difference
    for number, file in enumerate(files, 1):
        raw = np.loadtxt(file, delimiter=",", skiprows=1)[:, 1:7]
        x = np.clip(np.rint(raw[:, [3, 4, 5, 0, 1, 2]] * 2), -32768, 32767).astype(np.int64)  # lane order, scale of the filter input
        for name, ours, differ, largest in compare(x):
            totals[name][0] += ours.size
            totals[name][1] += differ
            totals[name][2] = max(totals[name][2], largest)
        print(f"\r{number}/{len(files)} recordings", end="", flush=True)
    print()
    for name, (outputs, differ, largest) in totals.items():
        print(f"{name}: {outputs} outputs, {differ} differ from the training path" + (f" (largest {largest} LSB)" if differ else ""))


def main():
    x = stimulus()
    fir, iir = fixed_point(x)
    for name, _, differ, largest in compare(x):
        print(f"{name}: {len(x)} samples x {LANES} lanes; training path (lfilter) differs in {differ} of {x.size} outputs"
              f"{'' if not differ else f', largest {largest} LSB'}")
    write(HLS / "FIR_lowpass/test_data", "fir", x, fir)
    write(HLS / "IIR_lowpass/test_data", "iir", x, iir)


if __name__ == "__main__":
    survey() if "--survey" in sys.argv else main()
