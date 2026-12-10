#!/usr/bin/env python3
"""Replay labelled raw test captures through the preprocessing and HLS SNN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SNN_HLS = ROOT / "VitisFiles/hls/SNN"
sys.path.insert(0, str(ROOT / "PCFiles/dataset"))
from exportTrainingData import (
    CHANNELS, CLASSES, DEFAULT_CAL, DEFAULT_IIR_DELAY, MODES, hardware_settings,
    normalize_q12, preprocess_windows, preprocessing_constants, recording_quality, sha256,
)

# The HLS score top also verifies the same lane order and inference as SNNClassify.
HLS_RUNNER = r"""
#include "snn.h"
#include <fstream>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    std::ifstream input(argv[1], std::ios::binary);
    std::ofstream output(argv[2], std::ios::binary);
    if (!input || !output) return 1;

    hls::stream<snn::Sample> samples;
    hls::stream<snn::Result> results;
    int16_t window[snn::window_samples][snn::channels];
    constexpr int lanes[] = {3, 4, 5, 0, 1, 2};
    while (input.read(reinterpret_cast<char *>(window), sizeof window)) {
        for (const auto &row : window) {
            snn::Sample sample = 0;
            for (int axis = 0; axis < snn::channels; ++axis) {
                const int bit = 16 * lanes[axis];
                sample.range(bit + 15, bit) = static_cast<uint16_t>(row[axis]);
            }
            samples.write(sample);
        }
        SNN(samples, results);
        if (!samples.empty() || results.empty()) return 1;
        const auto result = results.read();
        int32_t scores[snn::classes];
        for (int c = 0; c < snn::classes; ++c) {
            const ap_int<32> score = result.range(32 * c + 31, 32 * c);
            scores[c] = score.to_int();
        }
        output.write(reinterpret_cast<const char *>(scores), sizeof scores);
    }
    return input.eof() && input.gcount() == 0 && output ? 0 : 1;
}
"""


def vitis_include():
    if path := os.environ.get("XILINX_VITIS"):
        return Path(path) / "include"
    if vpp := shutil.which("v++"):
        return Path(vpp).resolve().parents[1] / "include"
    return next(iter(sorted(Path("/tools").glob("*/Vitis/include"), reverse=True)), None)


def read_recording(path):
    with path.open() as stream:
        if tuple(next(csv.reader(stream), ())) != ("time_s", *CHANNELS):
            raise ValueError(f"{path}: expected raw IMU CSV columns")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    if rows.shape[1] != 7 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError(f"{path}: malformed or empty recording")
    times, raw = rows[:, 0], rows[:, 1:]
    if (times[0] != 0 or np.any(np.diff(times) <= 0) or np.any(raw != np.rint(raw))
            or np.any((raw < -32768) | (raw > 32767))):
        raise ValueError(f"{path}: invalid timestamps or raw ADC counts")
    meta = path.with_suffix(".json")
    if meta.is_file():
        info = json.loads(meta.read_text())
        phases = info["phases"]
        if (info["csv"] != path.name or info["shape"] != path.parent.name
                or info["samples"] != len(raw) or info["status"] != "accepted"
                or [p["label"] for p in phases] != ["before", "gesture", "after"]):
            raise ValueError(f"{path}: invalid recording metadata")
        rate = float(info["sample_rate_hz"])
        start, stop = phases[1]["first_row"], phases[1]["end_row_exclusive"]
        if (phases[0]["first_row"], phases[0]["end_row_exclusive"],
                phases[2]["first_row"], phases[2]["end_row_exclusive"]) != (0, start, stop, len(raw)):
            raise ValueError(f"{path}: recording phases do not cover the CSV")
        cue_source = "metadata"
    else:
        # DataRecorder --test saves four seconds before and after the
        # three-second gesture and writes time_s = row / measured rate.
        rate = (len(raw) - 1) / times[-1]
        start = round(4 * rate)
        stop = start + round(3 * rate)
        if stop + start != len(raw):
            raise ValueError(f"{path}: row count disagrees with the 4/3/4-second test protocol")
        cue_source = "recorder_protocol"
    if (not 740 <= rate <= 850 or not 0 < start < stop < len(raw)
            or not np.allclose(times, np.arange(len(raw)) / rate, rtol=0, atol=1e-6)):
        raise ValueError(f"{path}: timestamps or cues do not match the recorded sample rate")
    return raw.astype(np.int16), rate, start, stop, cue_source


def prepare_recording(task):
    path, constants, decimation, window, mu, gain = task
    raw, rate, start, stop, source = read_recording(path)
    calibration, *filters = constants
    if start < calibration["N0"]:
        raise ValueError(f"{path}: gesture starts before calibration warm-up")
    _, windows, indices, starts = preprocess_windows(
        raw, rate, start, calibration, *filters, decimation, window, DEFAULT_IIR_DELAY)
    if any(values.shape != (window, len(CHANNELS)) for values in windows.values()):
        raise ValueError(f"{path}: insufficient post-gesture samples for a full window")
    views = np.stack([normalize_q12(windows[mode], mu, gain) for mode in MODES])
    near_rail, _ = recording_quality(raw, start, stop)
    return views, (rate, start, stop, source, near_rail), [int(indices[starts[m]]) for m in MODES]


def infer_hls(windows, include):
    with TemporaryDirectory(prefix="snn-evaluation-") as directory:
        temporary = Path(directory)
        driver, program = temporary / "infer.cpp", temporary / "infer"
        inputs, outputs = temporary / "input.bin", temporary / "scores.bin"
        driver.write_text(HLS_RUNNER)
        subprocess.run(["g++", "-std=c++14", "-O2", "-I", str(include), "-I", str(SNN_HLS),
                        str(SNN_HLS / "SNN.cpp"), str(driver), "-o", str(program)], check=True)
        windows.tofile(inputs)
        subprocess.run([str(program), str(inputs), str(outputs)], check=True)
        return np.fromfile(outputs, dtype=np.int32).reshape(*windows.shape[:-2], len(CLASSES))


def metrics(expected, predicted):
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (expected, predicted), 1)
    correct = confusion.diagonal()
    support, chosen = confusion.sum(1), confusion.sum(0)
    f1 = 2 * correct / (support + chosen)
    return dict(accuracy=float(correct.sum() / support.sum()), macro_f1=float(f1.mean()),
                correct=int(correct.sum()), confusion_matrix=confusion.tolist(),
                per_class={name: dict(support=int(support[i]), recall=float(correct[i] / support[i]),
                                      f1=float(f1[i])) for i, name in enumerate(CLASSES)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "TestData/raw")
    parser.add_argument("--output", type=Path, default=ROOT / ".build/snn-test-results")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--vitis-include", type=Path, default=vitis_include())
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not args.vitis_include or not (args.vitis_include / "ap_int.h").is_file() or not (
            args.vitis_include / "hls_stream.h").is_file():
        parser.error("Use --vitis-include to select the Vitis HLS header directory")
    if not shutil.which("g++"):
        parser.error("g++ is needed to run the HLS C++ model")
    groups = [sorted((args.data / label).glob("*.csv")) for label in CLASSES]
    if not all(groups):
        parser.error("--data must contain CSV recordings in each of the five class folders")
    paths = [path for group in groups for path in group]
    expected = np.repeat(np.arange(len(CLASSES)), [len(group) for group in groups])
    decimation, window, mu, gain = hardware_settings()
    if window != 147:
        parser.error("The direct-input HLS model expects 147 samples per window")
    constants = preprocessing_constants(DEFAULT_CAL)
    tasks = ((p, constants, decimation, window, mu, gain) for p in paths)
    prepared = []
    print(f"Preprocessing {len(paths)} test captures using {args.jobs} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(prepare_recording, tasks, chunksize=4):
            prepared.append(result)
            if len(prepared) % 50 == 0 or len(prepared) == len(paths):
                print(f"  {len(prepared)}/{len(paths)}", flush=True)
    windows, details, starts = zip(*prepared)
    scores = infer_hls(np.stack(windows), args.vitis_include.resolve())
    predicted = scores.argmax(axis=-1)
    by_mode = {mode: metrics(expected, predicted[:, index]) for index, mode in enumerate(MODES)}
    for mode, result in by_mode.items():
        print(f"{mode:10}  {result['correct']}/{len(paths)}"
              f"  accuracy {result['accuracy']:.2%}  macro F1 {result['macro_f1']:.2%}")
    f1 = [result["macro_f1"] for result in by_mode.values()]
    summary = dict(recordings=len(paths), scores_by_mode=by_mode, mean_macro_f1=float(np.mean(f1)),
                   worst_macro_f1=min(f1), classes=CLASSES, window_samples=window, decimation=decimation,
                   weights_sha256=sha256(SNN_HLS / "direct_weights.h"), calibration_sha256=sha256(DEFAULT_CAL),
                   normalization=dict(mu_q6=mu.tolist(), gain_q20=gain.tolist()),
                   reconstructed_cues=sum(d[3] == "recorder_protocol" for d in details),
                   recordings_with_near_rail_gesture_samples=sum(d[4] > 0 for d in details))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["recording", "expected", "mode", "prediction", "sample_rate_hz",
                         "gesture_start_row", "gesture_end_row_exclusive", "cue_source",
                         "near_rail_gesture_samples", "window_start_row", *[f"score_{c}_q12" for c in CLASSES]])
        for row, path in enumerate(paths):
            for index, mode in enumerate(MODES):
                writer.writerow([path.relative_to(args.data), CLASSES[expected[row]], mode,
                                 CLASSES[predicted[row, index]], *details[row], starts[row][index],
                                 *scores[row, index].tolist()])
    print(f"Mean macro F1 {np.mean(f1):.2%} | worst mode {min(f1):.2%} | {args.output}")


if __name__ == "__main__":
    main()
