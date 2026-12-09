"""Offline recordings, inference and event analysis for the gesture GUI."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT / "CNN_geo", ROOT / "PCFiles/dataset"):
    sys.path.insert(0, str(folder))
from geometryFeatures import geometry, cnn_features
from geometryCnnModel import float_activations
from testDataHandler import DEFAULT_CAL
from prepareDataset import preprocess_streams, preprocessing_constants, read_adc_rows
from imu_hardware_settings import hardware_settings, normalize_q12

NETWORKS = ("Geometric CNN", "Direct CNN", "SNN")
MODES = ("Raw", "FIR", "IIR")
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
WINDOW = 147
HISTORY = WINDOW - 1
UNKNOWN = -1
DEFAULT_MODEL = ROOT / "CNN_geo/models/geometry_classifier.npz"
DEFAULT_THRESHOLDS = np.tile([10, 27, 27, 27, 10], (3, 1))


@dataclass
class Recording:
    samples: np.ndarray  # sample, mode, channel; Q6
    timestamps: np.ndarray  # seconds relative to first inference window end
    predictions: np.ndarray  # window, network, mode; -1 = unavailable
    metadata: dict

    def validate(self):
        n = len(self.samples)
        if self.samples.shape != (n, 3, 6) or self.samples.dtype != np.int16 or n < WINDOW:
            raise ValueError("Expected at least 147 synchronized signed Q6 samples")
        if (self.timestamps.shape != (n,) or not np.isfinite(self.timestamps).all()
                or not np.all(np.diff(self.timestamps) > 0) or abs(self.timestamps[HISTORY]) > 1e-8):
            raise ValueError("Invalid sample timestamps or prehistory")
        if (self.predictions.shape != (n-HISTORY, 3, 3)
                or self.predictions.dtype.kind != "i"
                or np.any((self.predictions < UNKNOWN) | (self.predictions >= len(CLASSES)))):
            raise ValueError("Invalid prediction array")
        if self.metadata.get("format") != 1 or self.metadata.get("window") != WINDOW:
            raise ValueError("Unsupported recording format")
        if tuple(self.metadata.get("classes", ())) != CLASSES or tuple(self.metadata.get("modes", ())) != MODES or tuple(self.metadata.get("networks", ())) != NETWORKS:
            raise ValueError("Unexpected class, network or mode order")
        self.thresholds                                 # raises if the confirmation thresholds are invalid
        rate = self.rate
        if not np.isfinite(rate) or rate <= 0 or not np.allclose(np.diff(self.timestamps), 1/rate, rtol=1e-5, atol=1e-8):
            raise ValueError("Missing or irregular sample indices; cannot replay as uniform windows")
        return self

    @property
    def rate(self):
        return float(self.metadata["rate_hz"])

    @property
    def times(self):
        return self.timestamps[HISTORY:]

    @property
    def thresholds(self):
        values = np.asarray(self.metadata.get("thresholds", DEFAULT_THRESHOLDS), dtype=int)
        if values.shape != (3, 5) or np.any(values < 1):
            raise ValueError("Invalid confirmation thresholds")
        return values

    def window(self, index):
        if not 0 <= index < len(self.predictions):
            raise IndexError(index)
        return self.samples[index:index+WINDOW].transpose(1, 0, 2)

    def window_q12(self, index):
        """Normalized input for direct CNN/SNN, using this recording's RTL constants."""
        norm = self.metadata["normalization"]
        return normalize_q12(self.window(index), np.array(norm["mu_q6"]), np.array(norm["gain_q20"]))

    def save(self, path):
        self.validate()
        with Path(path).open("wb") as file:
            np.savez_compressed(file, samples_q6=self.samples, timestamps=self.timestamps,
                                sample_indices=np.arange(len(self.samples), dtype=np.int64)-HISTORY,
                                predictions=self.predictions,
                                metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            samples = data["samples_q6"]
            if not np.array_equal(data["sample_indices"], np.arange(len(samples))-HISTORY):
                raise ValueError("Missing or nonconsecutive sample indices")
            return cls(samples, data["timestamps"], data["predictions"],
                       json.loads(data["metadata"].item())).validate()


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path, progress=lambda *_: None):
    """Replay raw ADC counts using the existing causal preprocessing reference."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta.get("status") != "accepted":
        raise ValueError("Recording was not accepted by the acquisition tool")
    quality = meta.get("quality", {})
    if any(quality.get("stream_errors", {}).values()):
        raise ValueError("Source recording contains acquisition errors")
    fs = float(quality.get("count_rate_hz", meta.get("sample_rate_hz", 0)))
    if not 740 <= fs <= 850:
        raise ValueError("Missing or unexpected measured acquisition rate")
    with path.open() as file:
        if file.readline().strip().lower() != "time_s,ax,ay,az,gx,gy,gz":
            raise ValueError("Expected original IMU CSV (time_s,ax,ay,az,gx,gy,gz)")
        rows = read_adc_rows(file, batch_timestamps=True)
    expected = quality.get("samples", meta.get("samples", len(rows)))
    if len(rows) != expected:
        raise ValueError("CSV sample count differs from recording metadata")
    # Verified USB batch timestamps can repeat or arrive with gaps.
    if not quality.get("sequence_verified", False):
        steps = np.diff(rows[:, 0])
        if np.any(steps == 0):
            raise ValueError("Batch timestamps without verified sample sequence")
        if np.max(steps, initial=0) > 2.5/fs:
            raise ValueError("Unverified source timestamps contain a gap")
    decimation, window, mu, gain = hardware_settings()
    if window != WINDOW:
        raise ValueError("Hardware window differs from GUI contract")
    c, b, num, den = preprocessing_constants(DEFAULT_CAL)
    samples = np.stack(preprocess_streams(rows[:, 1:], c, b, num, den, decimation, progress=progress), axis=1)
    if len(samples) < WINDOW:
        raise ValueError("Not enough real samples after compensation warm-up for a complete window")
    rate = fs/decimation
    offset = (c["N0"]+HISTORY*decimation)/fs
    phases = [{"label": p["label"], "start": p["first_row"]/fs-offset,
               "end": p["end_row_exclusive"]/fs-offset}
              for p in meta.get("phases", []) if "first_row" in p and "end_row_exclusive" in p]
    metadata = dict(format=1, window=WINDOW, rate_hz=rate, source=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                    source_start_s=offset, source_kind="PC replay of raw ADC counts",
                    sequence_verified=bool(quality.get("sequence_verified", meta.get("sequence_verified", False))),
                    synthetic_context=any(p.get("synthetic", False) for p in meta.get("phases", [])),
                    classes=CLASSES, networks=NETWORKS, modes=MODES, phases=phases,
                    thresholds=DEFAULT_THRESHOLDS.tolist(), models={}, calibration_sha256=fingerprint(DEFAULT_CAL),
                    normalization={"mu_q6": mu.tolist(), "gain_q20": gain.tolist()},
                    preprocessing="Integer compensation; floating-point causal FIR/IIR, rounded Q6; not measured FPGA output")
    return Recording(samples, (np.arange(len(samples))-HISTORY)/rate,
                     np.full((len(samples)-HISTORY, 3, 3), UNKNOWN, dtype=np.int8), metadata).validate()


def infer_geometry(recording, model_path=DEFAULT_MODEL, progress=lambda *_: None):
    """CPU inference with the actual exported checkpoint; no Torch dependency."""
    with np.load(model_path, allow_pickle=False) as archive:
        model = {k: archive[k] for k in archive.files}
    if (str(model["architecture"]) != "geometry_cnn_compact_v3"
            or int(model["window_samples"]) != WINDOW or tuple(model["classes"]) != CLASSES):
        raise ValueError("Incompatible geometric checkpoint")
    n = len(recording.predictions)
    for m in range(3):
        q = np.lib.stride_tricks.sliding_window_view(recording.samples[:, m], WINDOW, axis=0).transpose(0,2,1)
        for start in range(0, n, 256):
            end = min(start+256, n)
            indices = np.flatnonzero(recording.predictions[start:end, 0, m] == UNKNOWN) + start
            if not len(indices):
                continue
            pos = geometry(q[indices], np.full(len(indices), recording.rate))
            z = np.clip((cnn_features(pos)-model["mean"])/model["std"], -10, 10)
            h = float_activations(model, z)[-1]
            logits = h@model["head.2.weight"].T+model["head.2.bias"]
            recording.predictions[indices, 0, m] = logits.argmax(1)
            progress(f"Geometric CNN · {MODES[m]}", 50+int(48*(m*n+end)/(3*n)))
    recording.metadata.setdefault("models", {})[NETWORKS[0]] = dict(architecture=str(model["architecture"]),
        seed=int(model["seed"]), sha256=fingerprint(model_path), execution="PC floating-point")
    return recording.validate()


def load_recording(path, progress=lambda *_: None):
    if Path(path).suffix.lower() != ".npz":
        return infer_geometry(read_csv(path, progress), progress=progress)
    recording = Recording.load(path)
    geo = recording.predictions[:, 0, :]
    if np.any(geo == UNKNOWN) and DEFAULT_MODEL.is_file():
        provenance = recording.metadata.get("models", {}).get(NETWORKS[0], {})
        same_model = (provenance.get("execution") == "PC floating-point"
                      and provenance.get("sha256") == fingerprint(DEFAULT_MODEL))
        # Do not silently mix software results with measured hardware results.
        if np.all(geo == UNKNOWN) and not provenance or same_model:
            infer_geometry(recording, progress=progress)
    return recording


def confirm(predictions, thresholds):
    """Confirm a class after thresholds[class] equal consecutive predictions. The class then holds from the first
    prediction of that run on (it is dated back), until another class is confirmed. Returns the confirmed sequence and
    the events (run start, class, index where it was confirmed)."""
    state = candidate = UNKNOWN
    count = 0
    out = np.full(len(predictions), UNKNOWN, dtype=np.int8)
    events = []
    for i, value in enumerate(predictions):
        p = int(value)
        if p == UNKNOWN:
            state = candidate = UNKNOWN
            count = 0
            continue
        count = count+1 if candidate == p else 1
        candidate = p
        if count >= thresholds[p] and p != state:
            state = p
            out[i-count+1:i] = p
            events.append((i-count+1, p, i))
        out[i] = state
    return out, events


def confirm_all(recording, thresholds):
    result = np.full_like(recording.predictions, UNKNOWN)
    events = {}
    for net in range(3):
        for mode in range(3):
            result[:, net, mode], events[net, mode] = confirm(recording.predictions[:, net, mode], thresholds[net])
    return result, events


def project(recording, index, mode):
    """All 147 points; one orthonormal PCA basis shared by every branch."""
    positions = geometry(recording.window(index), np.full(3, recording.rate))
    reference = positions[mode]
    _, _, basis = np.linalg.svd(reference-reference.mean(axis=0), full_matrices=False)
    return (positions @ basis[:2].T) * 100  # cm; all trajectories start at zero


def discover_recordings():
    data = ROOT / "Data"
    continuous = sorted(data.glob("calibration/session_*/gesture/filter_*/*.csv"))
    originals = sorted(p for c in CLASSES for p in (data/c).glob("*.csv"))
    return continuous + originals

