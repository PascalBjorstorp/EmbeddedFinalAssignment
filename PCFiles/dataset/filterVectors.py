#!/usr/bin/env python3
"""Write FIR/IIR C-simulation vectors in GX GY GZ AX AY AZ lane order.

The integer reference supplies the expected 16-bit outputs. The floating-point
training path can differ near rounding ties. Use --survey to compare all Data/ CSVs.
"""
import sys

import numpy as np

from filterFixed import fir_filter, iir_filter
from prepareDataset import filter_streams, quantize
from testDataHandler import HLS, ROOT, coefficients

SEED = 20261209
LANES = 6


def stimulus():
    """Directed and random 16 bit input, [samples, lanes]: warm-up, steps, rails, noise, sines and a real recording."""
    rng = np.random.RandomState(SEED)
    parts = []
    impulse = np.zeros((300, LANES))
    impulse[20] = 20000
    parts.append(impulse)
    parts.extend(np.full((300, LANES), v) for v in (16384., -16384.))
    rails = np.tile([[32767.] * LANES, [-32768.] * LANES], (60, 1))
    parts += [rails, np.full((300, LANES), 32767.), np.full((300, LANES), -32768.)]
    parts.append(rng.randint(-32768, 32768, size=(400, LANES)).astype(float))
    n = np.arange(400)[:, None]
    parts.append(8000 * np.sin(2 * np.pi * n * (0.002 + 0.003 * np.arange(LANES)) + np.arange(LANES)))
    recording = sorted((ROOT / "Data/circle").glob("*.csv"))[0]
    raw = np.loadtxt(recording, delimiter=",", skiprows=1, max_rows=600)[:, 1:7]
    parts.append(raw[:, [3, 4, 5, 0, 1, 2]])
    x = np.clip(np.rint(np.vstack(parts)), -32768, 32767)
    return x.astype(np.int64)


def fixed_point(x):
    """The cores' arithmetic (filterFixed.py) for every lane of x, [samples, lanes]."""
    fir = np.stack([fir_filter(x[:, lane]) for lane in range(LANES)], axis=1)
    iir = np.stack([iir_filter(x[:, lane]) for lane in range(LANES)], axis=1)
    return fir.astype(np.int64), iir.astype(np.int64)


def training_path(x, b, num, den):
    fir, iir = filter_streams(x.astype(float), b, np.asarray(num).reshape(-1, 3), np.asarray(den).reshape(-1, 3))
    return quantize(fir).astype(np.int64), quantize(iir).astype(np.int64)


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
    for name, expected, differ, largest in compare(x):
        print(f"{name}: {len(x)} samples x {LANES} lanes; training path (lfilter) differs in {differ} of {x.size} outputs"
              f"{'' if not differ else f', largest {largest} LSB'}")
        write(HLS / f"{name}_lowpass/test_data", name.lower(), x, expected)


if __name__ == "__main__":
    survey() if "--survey" in sys.argv else main()
