#!/usr/bin/env python3
"""Cache IMU preprocessing once for CNN/SNN training.

Lives next to imu_compensator.py, testDataHandler.py and
prepareDataset.py. Writes <repo>/trainingData_mixed/.
The cache includes whole valid decimated streams and aligned gesture windows
grouped by recording, with one Q12 view per preprocessing mode.
By default, normalization follows the saved Vivado design or the VHDL defaults.
No spike encoding is applied (encoder parameters can be swept later).
"""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

from imu_compensator import Compensator
from imu_hardware_settings import (
    CHANNELS, VIVADO_FILES, data_handler_bd, hardware_settings, normalize_q12, round_q12,
)
from testDataHandler import DEFAULT_CAL, calibration_constants, coefficients
from prepareDataset import quantize, normalization, recording_quality

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
MODES = ("unfiltered", "FIR", "IIR")
SPLITS = ("train", "validation", "test")
DEFAULT_IIR_DELAY = 0.20


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover(data):
    records, skipped = [], []
    for label in CLASSES:
        folder = data / label
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.glob("*.csv")):
            rid = f"{label}/{path.stem}"
            meta_path = path.with_suffix(".json")
            if not meta_path.is_file():
                raise ValueError(f"Missing recording metadata: {meta_path}")
            meta = json.loads(meta_path.read_text())
            if meta.get("test_only") or meta.get("dataset") == "independent_test":
                raise ValueError(f"{path}: independent test capture cannot enter training export")
            if meta.get("status") != "accepted":
                skipped.append({"recording_id": rid, "reason": "not accepted"})
                continue
            if meta.get("shape") != label or meta.get("csv") != path.name:
                raise ValueError(f"{path}: metadata does not match recording")
            if not meta.get("session") or "training_only" not in meta:
                raise ValueError(f"{path}: missing session or training_only metadata")
            records.append(dict(path=path, id=rid, label=label, meta=meta))
    if not records:
        raise ValueError("No accepted recordings in the five class folders")
    return records, skipped


def assign_splits(records, seed, session_splits=None, existing=None):
    """Assign original recording groups before expanding the preprocessing modes."""
    rng = np.random.default_rng(seed)
    groups = {}
    for r in records:
        key = r["meta"].get("original_sha256") or sha256(r["path"])
        groups.setdefault(key, []).append(r)
    for group in groups.values():
        if len({r["label"] for r in group}) != 1:
            raise ValueError("Identical source recording has conflicting labels")
    if existing is not None:
        if set(existing) != {r["id"] for r in records}:
            raise ValueError("The saved split and current export have different recording IDs.")
        assignment = dict(existing)
    elif session_splits is not None:
        assignment = {r["id"]: session_splits.get(r["meta"]["session"]) for r in records}
    else:
        assignment = dict.fromkeys((r["id"] for r in records), "train")
        for label in CLASSES:
            matching = [group for group in groups.values() if group[0]["label"] == label]
            eligible = [group for group in matching if not any(r["meta"]["training_only"] for r in group)]
            rng.shuffle(eligible)
            target = round(0.30 * sum(map(len, matching)))
            selected = {0: []}
            for group in eligible:
                for count, picked in list(selected.items()):
                    reached = count + len(group)
                    if reached <= target and reached not in selected:
                        selected[reached] = [*picked, *group]
                if target in selected:
                    break
            if target not in selected:
                raise ValueError(f"{label}: cannot assign {target} validation recordings")
            assignment.update({r["id"]: "validation" for r in selected[target]})
    for group in groups.values():
        choices = {assignment[r["id"]] for r in group}
        if len(choices) != 1 or not choices.issubset(SPLITS):
            raise ValueError(f"Missing, invalid or conflicting group split: {group[0]['id']}")
        if choices != {"train"} and any(r["meta"]["training_only"] for r in group):
            raise ValueError(f"Training-only group assigned outside train: {group[0]['id']}")
    active = tuple(split for split in SPLITS if split in assignment.values())
    if existing is None and session_splits is None:
        active = ("train", "validation")
    for label in CLASSES:
        for split in active:
            if not any(r["label"] == label and assignment[r["id"]] == split for r in records):
                raise ValueError(f"No {label} recordings in {split}")
    return assignment


def process_record(item):
    """Reset compensation/filter state once per original recording."""
    r, c, b, num, den, decimation, window, iir_delay = item
    path, meta = r["path"], r["meta"]
    with path.open() as f:
        if tuple(next(csv.reader(f))) != ("time_s", *CHANNELS):
            raise ValueError(f"{path}: unexpected CSV header")
        rows = np.loadtxt(f, delimiter=",", ndmin=2)
    if rows.shape != (meta["samples"], 7) or not np.isfinite(rows).all():
        raise ValueError(f"{path}: invalid sample count or nonfinite data")
    raw = rows[:, 1:]
    if (np.any(np.diff(rows[:, 0]) <= 0) or np.any(raw != np.rint(raw))
            or np.any((raw < -32768) | (raw > 32767))):
        raise ValueError(f"{path}: invalid timestamp or raw counts")
    phases = meta["phases"]
    if [p["label"] for p in phases] != ["before", "gesture", "after"]:
        raise ValueError(f"{path}: invalid recording phases")
    lo, hi = phases[1]["first_row"], phases[1]["end_row_exclusive"]
    fs = float(meta["sample_rate_hz"])
    n0 = c["N0"]
    if (not 740 <= fs <= 850 or not n0 <= lo < hi < len(raw)
            or phases[0]["first_row"] != 0 or phases[0]["end_row_exclusive"] != lo
            or phases[2]["first_row"] != hi or phases[2]["end_row_exclusive"] != len(raw)
            or not 2.5 <= (hi-lo)/fs <= 3.2):
        raise ValueError(f"{path}: invalid timing or phase boundaries")
    gesture_near_rail, context_near_rail = recording_quality(raw, lo, hi)
    if gesture_near_rail:
        return {"skipped": {"recording_id": r["id"], "reason": "near-rail gesture samples",
                            "gesture_near_rail": gesture_near_rail, "context_near_rail": context_near_rail}}
    if context_near_rail:
        meta = {**meta, "training_only": True}

    streams, windows, raw_indices, starts = preprocess_windows(
        raw, fs, lo, c, b, num, den, decimation, window, iir_delay)
    if any(w.shape != (window, 6) for w in windows.values()):
        raise ValueError(f"{path}: insufficient post-gesture context for {window} samples")
    return dict(id=r["id"], label=r["label"], path=path, meta=meta, streams=streams,
                windows=windows, raw_indices=raw_indices, starts=starts,
                fs=fs, gesture_bounds=(lo, hi), context_near_rail=context_near_rail)


def preprocess_windows(raw, fs, lo, c, b, num, den, decimation, window, iir_delay):
    """Apply the training export's causal processing and cue alignment."""
    # Full-rate states are retained through before/gesture/after; no filtfilt.
    n0 = c["N0"]
    model = Compensator(c)
    valid = [o[0] for row in raw.astype(np.int16)
             if (o := model.sample(tuple(map(int, row)))) is not None]
    x = np.asarray(valid, dtype=np.float64)
    if x.shape != (len(raw)-n0, 6):
        raise ValueError("Unexpected compensation valid sequence")
    fir = signal.lfilter(b, [1.0], x, axis=0)
    iir = x
    for i in range(1, len(num)-1, 2):
        iir = signal.lfilter(num[i], den[i], iir*num[i-1, 0], axis=0)
    iir = iir*num[-1, 0]

    # Quantize to the Q6 output of the existing HLS filters BEFORE decimation.
    streams = {m: quantize(v)[::decimation].copy()
               for m, v in zip(MODES, (x, fir, iir))}
    raw_indices = np.arange(n0, len(raw), decimation, dtype=np.int64)
    # Preserve the existing prepareDataset delay-alignment convention.
    # Same gesture cue for all modes, with branch-specific causal delays.
    delays = (0, (len(b)-1)//2, round(iir_delay*fs))
    starts = {m: int(np.searchsorted(raw_indices, lo+d)) for m,d in zip(MODES, delays)}
    windows = {m: streams[m][k:k+window] for m,k in starts.items()}
    return streams, windows, raw_indices, starts


def saturation_count(x, mu, k):
    rounded = round_q12(x, mu, k)
    return int(np.count_nonzero((rounded < -32768) | (rounded > 32767)))


def preprocessing_constants(calibration):
    # This checks that the chosen calibration matches the actual HLS constants.
    c = calibration_constants(calibration)
    b = np.asarray(coefficients("FIR_coefficients.h", "B"), dtype=np.float64)
    num = np.asarray(coefficients("IIR_coefficients.h", "NUM")).reshape(-1, 3)
    den = np.asarray(coefficients("IIR_coefficients.h", "DEN")).reshape(-1, 3)
    if len(b) != 261 or num.shape != (7,3) or den.shape != (7,3):
        raise ValueError("Filter headers differ from the expected 261-tap FIR and three SOS IIR")
    if not np.all(np.isfinite(b)) or not np.allclose(b, b[::-1], atol=1e-14, rtol=0):
        raise ValueError("Unexpected FIR coefficients")
    if not np.isfinite(num).all() or not np.isfinite(den).all():
        raise ValueError("Nonfinite IIR coefficients")
    for i in (1,3,5):
        if den[i,0] != 1 or np.any(np.abs(np.roots(den[i])) >= 1):
            raise ValueError("Invalid or unstable IIR section")
    return c, b, num, den


def export(args):
    decimation, hardware_window, hardware_mu, hardware_k = hardware_settings()
    window = hardware_window if args.window is None else args.window
    records, skipped = discover(args.data)
    session_map = json.loads(args.session_splits.read_text()) if args.session_splits else None
    saved = json.loads(args.assignments_from.read_text()) if args.assignments_from else None
    c, b, num, den = preprocessing_constants(args.calibration)
    print(f"Preprocessing {len(records)} accepted recordings with {args.jobs} workers.", flush=True)
    tasks = ((r,c,b,num,den,decimation,window,args.iir_delay) for r in records)
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, result in enumerate(pool.map(process_record, tasks, chunksize=4), 1):
            if "skipped" in result:
                skipped.append(result["skipped"])
            else:
                results.append(result)
            if i % 25 == 0 or i == len(records):
                print(f"  {i}/{len(records)}", flush=True)
    splits = assign_splits(results, args.seed, session_map, saved["assignments"] if saved else None)
    active = tuple(split for split in SPLITS if split in splits.values())
    use_hardware = args.normalization == "hardware"
    if use_hardware:
        norms = dict.fromkeys(MODES, (hardware_mu, hardware_k))
    else:
        # Only training gesture windows determine the fitted constants.
        train = [r for r in results if splits[r["id"]] == "train"]
        if not train:
            raise ValueError("Shared FIR normalization needs training recordings to fit.")
        norms = dict.fromkeys(MODES, normalization(np.stack([r["windows"]["FIR"] for r in train])))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for label in CLASSES:
        (output/label).mkdir(exist_ok=True)
    # Refuse stale class files, rather than silently mixing two exports.
    expected_paths = {output/(r["id"]+".npz") for r in results}
    stale = {p for label in CLASSES for p in (output/label).glob("*.npz")} - expected_paths
    if stale:
        raise ValueError(f"Output has {len(stale)} stale recording files; use a clean --output directory")
    combined = {"labels": [], "recording_ids": [], "sessions": [], "splits": [],
                "training_only": [], "sample_rate_hz": [], "nn_rate_hz": [],
                "raw_start_indices": []}
    for m in MODES:
        combined[f"{m}_q6"] = []
        combined[f"{m}_q12"] = []
    manifest = []
    for r in results:
        split = splits[r["id"]]
        label_id = CLASSES.index(r["label"])
        payload = dict(raw_sample_indices=r["raw_indices"],
                       time_s=r["raw_indices"]/r["fs"],
                       channels=np.asarray(CHANNELS), label=np.int64(label_id),
                       class_name=r["label"], split=split, session=r["meta"]["session"],
                       recording_id=r["id"], sample_rate_hz=r["fs"],
                       nn_rate_hz=r["fs"]/decimation,
                       gesture_raw_bounds=r["gesture_bounds"],
                       training_only=bool(r["meta"]["training_only"]),
                       window_starts=np.asarray([r["starts"][m] for m in MODES]),
                       modes=np.asarray(MODES))
        row = dict(recording_id=r["id"], label=r["label"], label_id=label_id,
                   split=split, session=r["meta"]["session"],
                   training_only=bool(r["meta"]["training_only"]),
                   source=r["meta"].get("source", "unknown"),
                   sample_rate_hz=r["fs"], nn_rate_hz=r["fs"]/decimation,
                   samples=len(r["raw_indices"]), window_samples=window,
                   context_near_rail=r["context_near_rail"])
        for m in MODES:
            mu,k = norms[m]
            full_q6 = r["streams"][m]
            full_q12 = normalize_q12(full_q6,mu,k)
            start = r["starts"][m]
            payload[f"{m}_q6"] = full_q6
            payload[f"{m}_q12"] = full_q12
            combined[f"{m}_q6"].append(full_q6[start:start+window])
            combined[f"{m}_q12"].append(full_q12[start:start+window])
            row[f"{m}_window_raw_start"] = int(r["raw_indices"][start])
            row[f"{m}_saturated_window"] = saturation_count(r["windows"][m],mu,k)
            row[f"{m}_saturated_full"] = saturation_count(full_q6,mu,k)
        np.savez_compressed(output/(r["id"]+".npz"), **payload)
        for key,value in (("labels",label_id),("recording_ids",r["id"]),
                          ("sessions",r["meta"]["session"]),("splits",split),
                          ("training_only",bool(r["meta"]["training_only"])),
                          ("sample_rate_hz",r["fs"]),("nn_rate_hz",r["fs"]/decimation),
                          ("raw_start_indices",[row[f"{m}_window_raw_start"] for m in MODES])):
            combined[key].append(value)
        manifest.append(row)
    arrays = {key: np.asarray(value) for key,value in combined.items()}
    # One row and split per recording. Expand the mode axis only after masking by split.
    arrays["mixed_q12"] = np.stack([arrays[f"{mode}_q12"] for mode in MODES], axis=1)
    np.savez_compressed(output/"dataset.npz", **arrays, classes=np.asarray(CLASSES),
                        channels=np.asarray(CHANNELS), modes=np.asarray(MODES),
                        decimation=decimation, window_samples=window)
    with (output/"manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)
    report = {"normalization": args.normalization, "fit_split": None if use_hardware else "train",
              "fit_data": None if use_hardware else "aligned gesture windows only", "channels": CHANNELS,
              "modes": {m:{"MU_Q6": mu.tolist(), "K_Q20": k.tolist(),
                           "vhdl_generics": {**{f"MU_{ch.upper()}": int(v) for ch,v in zip(CHANNELS,mu)},
                                             **{f"K_{ch.upper()}": int(v) for ch,v in zip(CHANNELS,k)}}}
                        for m,(mu,k) in norms.items()}}
    if use_hardware:
        report["vhdl_defaults"] = str((VIVADO_FILES / "DataHandler/Normalization.vhd").relative_to(ROOT))
        bd = data_handler_bd()
        if bd.is_file():
            report["block_design"] = str(bd.relative_to(ROOT))
    (output/"normalization.json").write_text(json.dumps(report,indent=2)+"\n")
    split_policy = "session" if session_map is not None else "70/30 stratified recording-group split"
    config = {"seed":saved.get("seed") if saved else args.seed,
              "split_policy":saved["policy"] if saved else split_policy,
              "session_splits":session_map,"normalization":args.normalization,
              "window_samples":window,"decimation":decimation,
              "calibration_path":str(args.calibration),"calibration_sha256":sha256(args.calibration),
              "fir_delay_samples":(len(b)-1)//2,"iir_delay_s_approx":args.iir_delay,
              "fir_coefficients_sha256":hashlib.sha256(b.astype("<f8").tobytes()).hexdigest(),
              "iir_coefficients_sha256":hashlib.sha256(np.concatenate((num.ravel(),den.ravel())).astype("<f8").tobytes()).hexdigest(),
              "notes":["Q6 physical units: divide by 64; Q12 normalized units: divide by 4096.",
                       "Unfiltered means compensated, no FIR/IIR; decimation can alias. This is a software comparison path, not a verified raw FPGA NN path.",
                       "Window alignment follows prepareDataset.py; IIR delay is approximate. Full sequences preserve original raw sample indices.",
                       "Floating-point SciPy filter reference matches the mathematical HLS filter; the fixed point FIR/IIR cores give the same integers on all recordings (filterVectors.py --survey), bit-exact RTL equality has not been established by this exporter.",
                       "Legacy reconstructed recordings are training-only.",
                       "Near-rail gesture recordings are excluded and context-only near-rail recordings are training-only.",
                       "Recording-level split may share acquisition sessions across splits; it does not demonstrate session or user generalization."],
              "skipped":skipped}
    (output/"export_config.json").write_text(json.dumps(config,indent=2)+"\n")
    print("\nRecordings per split:")
    for label in CLASSES:
        print(label, {s:sum(r["label"]==label and r["split"]==s for r in manifest) for s in active})
    for m in MODES:
        print(f"{m} window saturation by split:", {s:round(100*sum(r[f'{m}_saturated_window'] for r in manifest if r['split']==s)/
              (window*6*sum(r['split']==s for r in manifest)),4) for s in active})
    print(f"\nSaved {len(results)} recordings and dataset.npz to {output}")
    print("mixed_q12 axes: recording, preprocessing mode, time, IMU channel.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"Data")
    parser.add_argument("--output", type=Path, default=ROOT/"trainingData_mixed")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--window", type=int, help="Override the window size from window.vhd")
    parser.add_argument("--iir-delay", type=float, default=DEFAULT_IIR_DELAY)
    parser.add_argument("--seed", type=int, default=42)
    split_options = parser.add_mutually_exclusive_group()
    split_options.add_argument("--session-splits", type=Path, help="JSON mapping each session to train, validation or test")
    split_options.add_argument("--assignments-from", type=Path, help="Reuse a recording assignment manifest from training_dataset.py")
    parser.add_argument("--normalization", choices=("hardware", "shared-fir"),
                        default="hardware",
                        help="Use Vivado constants (default), or fit shared constants from the training FIR windows")
    args = parser.parse_args()
    if args.jobs < 1 or (args.window is not None and args.window < 1) or not 0 <= args.iir_delay <= .5:
        parser.error("Require jobs/window > 0 and IIR delay in [0,0.5] s")
    if args.output.resolve() == args.data.resolve() or args.data.resolve() in args.output.resolve().parents:
        parser.error("Output must be outside raw Data folder")
    export(args)


if __name__ == "__main__":
    main()
