"""Read the hardware-normalized export and its experiment split manifest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
MODES = ("FIR", "IIR", "unfiltered")
MIXED = "mixed"
SPLITS = ("train", "validation", "test")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / ".build/trainingData_OAS_v2/dataset.npz"


def ensure_dataset(path=DEFAULT_DATASET):
    """Fetch the pinned shared dataset on first use; never replace custom exports."""
    path = Path(path).resolve()
    if path == DEFAULT_DATASET.resolve() and not path.is_file():
        from .prepareTrainingMixture import prepare_v2
        prepare_v2(path.parent)
    return path


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Dataset:
    def __init__(self, path, split_path=None, *, final_only=False):
        self.path = ensure_dataset(path)
        folder = self.path.parent
        files = [self.path, *(folder / name for name in
                              ("manifest.csv", "normalization.json", "export_config.json"))]
        self.export_fingerprints = {file.name: fingerprint(file) for file in files}
        self.fingerprints = self.export_fingerprints.copy()
        self.normalization = json.loads(files[2].read_text())
        config = json.loads(files[3].read_text())
        self.preprocessing = {key: config[key] for key in
                              ("decimation", "window_samples", "calibration_sha256",
                               "fir_coefficients_sha256", "iir_coefficients_sha256",
                               "fir_delay_samples", "iir_delay_s_approx")}
        with files[1].open(newline="") as stream:
            manifest = list(csv.DictReader(stream))
        with np.load(self.path, allow_pickle=False) as data:
            self.classes = tuple(data["classes"].tolist())
            self.channels = tuple(data["channels"].tolist())
            self.window_size = int(data["window_samples"])
            self.decimation = int(data["decimation"])
            self.labels = data["labels"]
            self.splits = data["splits"]
            ids = data["recording_ids"]
            sessions = data["sessions"]
            training_only = data["training_only"]
            rates = data["nn_rate_hz"]
            self.modes = tuple(data["modes"].tolist())
            self.has_mixed = "mixed_q12" in data.files
            if not set(f"{mode}_q12" for mode in MODES).issubset(data.files):
                raise ValueError("The export must contain the three Q12 input streams.")
        if self.channels != CHANNELS or len(self.classes) != 5 or set(self.classes) != {
            "idle", "square", "triangle", "circle", "stroke"
        }:
            raise ValueError("Unexpected class map or IMU channel order in the export.")
        if (tuple(self.normalization["channels"]) != self.channels
                or set(self.normalization["modes"]) != set(MODES)
                or set(self.modes) != set(MODES) or len(self.modes) != len(MODES)
                or self.normalization["normalization"] != config["normalization"]):
            raise ValueError("Normalization metadata does not match the dataset channels or modes.")
        norms = self.normalization["modes"]
        if any(norms[mode][key] != norms[MODES[0]][key]
               for mode in MODES for key in ("MU_Q6", "K_Q20")):
            raise ValueError("Mixed training requires identical normalization constants for all three modes.")
        size = len(ids)
        if any(a.shape != (size,) for a in (self.labels, self.splits, sessions, training_only, rates)):
            raise ValueError("The export has mismatched recording metadata.")
        if (len(set(ids)) != size or self.labels.dtype.kind not in "iu"
                or np.any((self.labels < 0) | (self.labels >= len(self.classes)))):
            raise ValueError("Duplicate recording IDs or invalid labels in the export.")
        if not set(self.splits).issubset(SPLITS) or np.any(training_only & (self.splits != "train")):
            raise ValueError("Invalid split assignments or a training-only recording outside train.")
        if (self.window_size < 1 or self.decimation < 1
                or config["window_samples"] != self.window_size or config["decimation"] != self.decimation
                or not np.isfinite(rates).all() or np.any(rates <= 0)):
            raise ValueError("The export timing metadata is inconsistent.")
        lookup = {row["recording_id"]: row for row in manifest}
        if len(lookup) != len(manifest) or set(lookup) != set(ids):
            raise ValueError("The manifest and dataset recording IDs differ.")
        for i, record_id in enumerate(ids):
            row = lookup[record_id]
            if (row["split"] != self.splits[i] or row["session"] != sessions[i]
                    or int(row["label_id"]) != self.labels[i]
                    or row["label"] != self.classes[self.labels[i]]
                    or (row["training_only"].lower() == "true") != bool(training_only[i])):
                raise ValueError(f"Manifest metadata differs for {record_id}.")
        self.recording_ids = ids
        self.training_only = training_only
        self.categories = np.array([lookup[r].get("category", "O") for r in ids])
        self.mixture = config.get("training_mixture")
        self.sampling_weights = np.ones(len(ids), dtype=np.float64)
        if self.mixture is not None and self.mixture.get("sampling_weight_column"):
            col = self.mixture["sampling_weight_column"]
            self.sampling_weights = np.array([float(lookup[r][col]) for r in ids])
            if not np.isfinite(self.sampling_weights).all() or np.any(self.sampling_weights < 0):
                raise ValueError("Invalid training sampling weights.")
            train = self.splits == "train"
            if np.any(self.sampling_weights[~train] != 0) or np.any(self.sampling_weights[train] <= 0):
                raise ValueError("Sampling weights must be positive only for training rows.")
            for c in ("O", "A", "S"):
                if not np.isclose(self.sampling_weights[train & (self.categories == c)].sum(), 1):
                    raise ValueError(f"Sampling weights for {c} must sum to one.")
        if not np.isin(self.categories, ("O", "A", "S")).all():
            raise ValueError("Invalid O/A/S category.")
        if np.any((self.categories != "O") & (self.splits != "train")):
            raise ValueError("Generated recordings are training-only.")
        if self.mixture is not None:
            if "category" not in manifest[0]:
                raise ValueError("Mixture requires explicit source categories.")
            if split_path is not None:
                raise ValueError("Mixture split is fixed by original-parent lineage; do not override it.")
            counts = {c: int(np.sum((self.splits=="train")&(self.categories==c))) for c in ("O","A","S")}
            if counts != self.mixture["counts"]:
                raise ValueError("Training mixture source counts differ from the manifest.")
            fractions = self.mixture["fractions"]
            if set(fractions) != set(counts) or not np.isfinite(list(fractions.values())).all() or any(v<0 for v in fractions.values()) or not np.isclose(sum(fractions.values()),1):
                raise ValueError("Invalid training source fractions.")
            if any(fractions[c]>0 and counts[c]==0 for c in counts) or int(self.mixture["steps_per_epoch"])<1:
                raise ValueError("Empty active training pool or invalid epoch length.")
            lineage_path = folder / "lineage.csv"
            with lineage_path.open(newline="") as stream:
                lineage = list(csv.DictReader(stream))
            generated = {str(r):str(c) for r,c in zip(ids,self.categories) if c!="O"}
            parents = set(ids[(self.splits=="train")&(self.categories=="O")&~training_only])
            # All A parents must remain in the clean training partition.
            if len(lineage)!=len(generated) or set(row["id"] for row in lineage)!=set(generated):
                raise ValueError("Generated lineage does not match the mixture.")
            for row in lineage:
                cat=generated[row["id"]]
                if row["category"]!=cat or (cat=="A" and row["parent"] not in parents) or (cat=="S" and (row["parent"] or row["source_kind"]!="independent_synthetic")):
                    raise ValueError("Invalid generated source lineage.")
            self.export_fingerprints["lineage.csv"]=fingerprint(lineage_path)
            self.fingerprints["lineage.csv"]=self.export_fingerprints["lineage.csv"]
        split_policy = config["split_policy"]
        if split_path is not None:
            split_path = Path(split_path)
            split = json.loads(split_path.read_text())
            assignments = split["assignments"]
            if split["export_fingerprints"] != self.export_fingerprints or set(assignments) != set(ids):
                raise ValueError("The split manifest belongs to a different export.")
            self.splits = np.array([assignments[record_id] for record_id in ids])
            if not set(self.splits).issubset(SPLITS) or np.any(training_only & (self.splits != "train")):
                raise ValueError("Invalid experiment split or training-only data outside train.")
            self.fingerprints["experiment_split"] = fingerprint(split_path)
            split_policy = split["policy"]
        required = {"test"} if final_only else {"train", "validation"}
        if not required.issubset(set(self.splits)):
            raise ValueError("The dataset is missing a split required for this operation.")
        active = [split for split in SPLITS if split in self.splits]
        for split in active:
            if set(self.labels[self.splits == split]) != set(range(len(self.classes))):
                raise ValueError(f"{split} must contain each of the exported classes.")
        self.rate = float(np.median(rates[self.splits == ("test" if final_only else "train")]))
        if self.mixture is not None:
            self.rate = float(self.mixture["original_nn_rate_hz"])
            if not np.isfinite(self.rate) or self.rate<=0:
                raise ValueError("Invalid original reference NN sample rate.")
        split_sessions = {split: set(sessions[self.splits == split]) for split in active}
        self.audit = {
            "recordings": size, "window_samples": self.window_size, "decimation": self.decimation,
            "channels": self.channels, "classes": self.classes,
            "split_policy": split_policy, "exported_split_policy": config["split_policy"],
            "counts": {split: dict(zip(self.classes, np.bincount(
                self.labels[self.splits == split], minlength=len(self.classes)).tolist()))
                       for split in active},
            "session_overlap": {f"{a}/{b}": len(split_sessions[a] & split_sessions[b])
                                for i, a in enumerate(active) for b in active[i+1:]},
            "training_only_records": int(training_only.sum()),
            "source_counts": {split: {c: int(np.sum((self.splits==split)&(self.categories==c)))
                                       for c in ("O","A","S")} for split in active},
            "training_mixture": self.mixture,
            "training_examples_by_mode": dict.fromkeys(MODES, int(np.count_nonzero(self.splits == "train"))),
            "training_median_nn_hz": self.rate,
            "normalization": self.normalization["normalization"],
            "fingerprints": self.fingerprints,
        }

    def load(self, mode, split, *, final=False):
        if split not in SPLITS or (split == "test" and not final):
            raise ValueError("Test inputs are reserved for explicit final evaluation.")
        if mode not in MODES and (mode != MIXED or split != "train"):
            raise ValueError("Use a single preprocessing mode for evaluation.")
        mask = self.splits == split
        if not mask.any():
            raise ValueError(f"The current experiment has no {split} recordings.")
        with np.load(self.path, allow_pickle=False) as data:
            window = (self.window_size, len(self.channels))
            if mode == MIXED and not self.has_mixed:
                # Legacy exports already contain the three views with matching recording indices.
                arrays = [data[f"{name}_q12"] for name in self.modes]
                if any(a.dtype != np.int16 or a.shape != (len(mask), *window) for a in arrays):
                    raise ValueError("Each legacy mode must contain signed Q12 windows of the exported size.")
                array = np.stack(arrays, axis=1)
            else:
                array = data[f"{mode}_q12"]
            shape = (len(self.modes), *window) if mode == MIXED else window
            if array.dtype != np.int16 or array.shape != (len(mask), *shape):
                raise ValueError(f"{mode}_q12 must be signed Q12 with the exported window size.")
            values, labels = array[mask], self.labels[mask]
            if mode == MIXED:
                return values.reshape(-1, *window), np.repeat(labels, len(self.modes))
            return values, labels


def build_split(dataset, raw_dir, seed):
    """Split recording groups within class and reserve legacy groups for training."""
    groups = {}
    for row, record in enumerate(dataset.recording_ids):
        csv_path = Path(raw_dir) / f"{record}.csv"
        metadata = json.loads(csv_path.with_suffix(".json").read_text())
        source_id = metadata.get("original_sha256") or fingerprint(csv_path)
        groups.setdefault(source_id, []).append(row)
    if any(len({dataset.labels[row] for row in group}) != 1 for group in groups.values()):
        raise ValueError("Identical source recordings have conflicting classes.")
    rng = np.random.default_rng(seed)
    assignments = {record: "train" for record in dataset.recording_ids.tolist()}
    for label in range(len(dataset.classes)):
        target = round(0.30 * int(np.count_nonzero(dataset.labels == label)))
        eligible = [group for group in groups.values() if dataset.labels[group[0]] == label
                    and not np.any(dataset.training_only[group])]
        rng.shuffle(eligible)
        # Find a group allocation without splitting any original recording.
        selected = {0: []}
        for group in eligible:
            for count, picked in list(selected.items()):
                reached = count + len(group)
                if reached <= target and reached not in selected:
                    selected[reached] = [*picked, *group]
            if target in selected:
                break
        if target not in selected:
            raise ValueError(f"Cannot assign {target} validation recordings for {dataset.classes[label]}.")
        for row in selected[target]:
            assignments[str(dataset.recording_ids[row])] = "validation"
    return {"policy": "70/30 stratified recording-group split", "seed": seed,
            "export_fingerprints": dataset.export_fingerprints, "assignments": assignments}


def main():
    parser = argparse.ArgumentParser(description="Save a recording-level 70/30 training split.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--raw-data", type=Path, default=ROOT / "Data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dataset = Dataset(args.dataset, split_path=None)
    split = build_split(dataset, args.raw_data, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(split, stream, indent=2)
        stream.write("\n")
    print(Dataset(args.dataset, split_path=args.output).audit["counts"])


if __name__ == "__main__":
    main()
