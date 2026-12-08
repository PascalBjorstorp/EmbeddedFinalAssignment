#!/usr/bin/env python3
"""Convert labelled raw captures to aligned Q6, 147x6 FIR and IIR windows.

No split, augmentation or normalization is fitted here: do those only after
assigning entire recording sessions to training/validation/test.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

from imu_compensator import Compensator
from testDataHandler import coefficients, DEFAULT_CAL, calibration_constants
from DataRecorder import DATA_DIR, CSV_COLUMNS, SHAPES

WINDOW, DECIMATION = 147, 16
CHANNELS = CSV_COLUMNS[1:]


def quantize(x):
    return np.clip(np.sign(x)*np.floor(np.abs(x)+.5), -32768, 32767).astype(np.int16)


def preprocess(raw, c):
    model = Compensator(c)
    valid = [r[0] for row in raw if (r := model.sample(tuple(map(int, row)))) is not None]
    x = np.asarray(valid, dtype=np.float64)
    if not len(x):
        raise ValueError("Recording ends during compensation initialization")
    b = coefficients("FIR_coefficients.h", "B")
    num = np.asarray(coefficients("IIR_coefficients.h", "NUM")).reshape(-1, 3)
    den = np.asarray(coefficients("IIR_coefficients.h", "DEN")).reshape(-1, 3)
    fir = signal.lfilter(b, [1.], x, axis=0)
    iir = x
    for i in range(1, len(num)-1, 2):
        iir = signal.lfilter(num[i], den[i], iir*num[i-1, 0], axis=0)
    return quantize(fir), quantize(iir*num[-1, 0])


def extract(item):
    path, c, delay = item
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["csv"] != path.name or meta["shape"] != path.parent.name:
        raise ValueError(f"{path}: metadata does not match recording")
    if meta.get("status") != "accepted":
        raise ValueError(f"{path}: not an accepted recording")
    with path.open() as f:
        if tuple(next(csv.reader(f))) != CSV_COLUMNS:
            raise ValueError(f"{path}: unexpected CSV header")
        rows = np.loadtxt(f, delimiter=",")
    x = rows[:,1:]
    if (len(rows) != meta["samples"] or not np.isfinite(rows).all()
        or np.any(np.diff(rows[:,0]) <= 0) or np.any(x != np.rint(x))
        or np.any((x < -32768) | (x > 32767))):
        raise ValueError(f"{path}: invalid raw samples")
    phases = meta["phases"]
    if [p["label"] for p in phases] != ["before", "gesture", "after"]:
        raise ValueError(f"{path}: invalid phases")
    lo, hi = phases[1]["first_row"], phases[1]["end_row_exclusive"]
    rate = float(meta["sample_rate_hz"])
    if (not 740 <= rate <= 850 or not c["N0"] <= lo < hi < len(rows)
        or phases[0]["first_row"] != 0 or phases[0]["end_row_exclusive"] != lo
        or phases[2]["first_row"] != hi or phases[2]["end_row_exclusive"] != len(rows)
        or not 2.5 <= (hi-lo)/rate <= 3.2):
        raise ValueError(f"{path}: invalid rate or phase boundaries")
    fir, iir = preprocess(x.astype(np.int16), c)
    # First valid compensated sample has raw index N0, and decimation
    # retains that sample then every 16th. Never restart its phase at GO.
    starts = [lo+delay[0], lo+round(delay[1]*rate)]
    first = [(s-c["N0"]+DECIMATION-1)//DECIMATION*DECIMATION for s in starts]
    windows = [v[k:k+WINDOW*DECIMATION:DECIMATION] for v,k in zip((fir,iir),first)]
    if any(w.shape != (WINDOW,6) for w in windows):
        raise ValueError(f"{path}: insufficient post-gesture context")
    return (*windows, meta["shape"], meta["session"], bool(meta["training_only"]),
            path.name, rate, [k+c["N0"] for k in first])


def extract_checked(item):
    path = item[0]
    meta = json.loads(path.with_suffix(".json").read_text())
    raw = np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:]
    lo, hi = (meta["phases"][1][k] for k in ("first_row", "end_row_exclusive"))
    gesture_near_rail = int(np.count_nonzero(np.any(np.abs(raw[lo:hi]) >= 32700, axis=1)))
    context_near_rail = int(np.count_nonzero(np.any(np.abs(raw) >= 32700, axis=1))) - gesture_near_rail
    result = extract(item)
    # Keep raw data intact. Exclude potentially clipped gestures from curated input;
    # context-only saturation is training-only, never a validation/test example.
    return result, gesture_near_rail, context_near_rail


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


def normalize_q12(x, mu, k):
    p = (np.asarray(x, dtype=np.int64)-mu)*k
    return np.clip(np.sign(p)*((np.abs(p)+8192)//16384), -32768, 32767).astype(np.int16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    parser.add_argument("--output", type=Path, default=DATA_DIR.parent/".build/dataset.npz")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--iir-delay", type=float, default=.20,
                        help="Approximate IIR window alignment in seconds (frequency-dependent delay)")
    args = parser.parse_args()
    if args.jobs < 1 or not 0 <= args.iir_delay <= .5:
        parser.error("Use positive jobs and IIR delay in [0,0.5] seconds")
    c = calibration_constants(args.calibration)
    delay = ((len(coefficients("FIR_coefficients.h","B"))-1)//2, args.iir_delay)
    paths = [p for shape in SHAPES.values() for p in sorted((args.data/shape).glob("*.csv"))
             if p.with_suffix(".json").is_file()]
    if not paths:
        raise ValueError("No labelled CSV/JSON recordings")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        checked = list(pool.map(extract_checked, [(p,c,delay) for p in paths]))
    rejected = [(r[5], int(g), int(ctx)) for r,g,ctx in checked if g]
    accepted = [(r,ctx) for r,g,ctx in checked if not g]
    results = [(*r[:4], bool(r[4]) or bool(ctx), *r[5:]) for r,ctx in accepted]
    fir,iir,labels,sessions,training_only,files,rates,starts = map(np.asarray, zip(*results))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, FIR_q6=fir,IIR_q6=iir,labels=labels,
                        sessions=sessions,training_only=training_only,files=files,
                        sample_rate_hz=rates,raw_start_indices=starts,channels=CHANNELS,
                        fir_delay_samples=delay[0],iir_delay_s=delay[1],
                        context_near_rail=np.asarray([ctx for r,ctx in accepted]),
                        excluded_files=np.asarray([v[0] for v in rejected], dtype=str),
                        excluded_gesture_near_rail=np.asarray([v[1] for v in rejected], dtype=int))
    print(f"{len(labels)} recordings, each {WINDOW}x6; {training_only.sum()} training-only; {len(rejected)} near-rail gestures excluded.")
    print("Q6 physical values; divide by 64. Normalization must be fitted on training only.")
    print(args.output)


if __name__ == "__main__":
    main()
