#!/usr/bin/env python3
"""Install the pinned v2 gesture training dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / ".build"
V2_RELEASE = "gesture-training-data-v2"
V2_ASSET = "gesture-training-data-v2.tar"
V2_SHA256 = "6057008cad53e4b0e51be47037708e7394aa0e1b5b848a2b4084525eb50d8ab5"
V2_FOLDER = "trainingData_OAS_v2"
V2_FILES = {"dataset.npz", "manifest.csv", "lineage.csv", "normalization.json", "export_config.json"}


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_v2(output, archive=None):
    """Check the release hash and install through a temporary sibling directory."""
    output = output.resolve()
    if output.exists():
        config = json.loads((output / "export_config.json").read_text())
        if config.get("dataset_version") != V2_RELEASE or not all((output / name).is_file() for name in V2_FILES):
            raise ValueError(f"Existing directory is not the v2 dataset: {output}")
        print("Using existing v2 mixture:", output, flush=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        if archive is None:
            archive = tmp / V2_ASSET
            url = f"https://github.com/PascalBjorstorp/EmbeddedFinalAssignment/releases/download/{V2_RELEASE}/{V2_ASSET}"
            print("Downloading", url, flush=True)
            urllib.request.urlretrieve(url, archive)
        if fingerprint(archive) != V2_SHA256:
            raise ValueError("Dataset release checksum mismatch")

        stage = tmp / "stage"
        stage.mkdir()
        seen = set()
        with tarfile.open(archive) as tar:
            for member in tar:
                parts = Path(member.name).parts
                if (not member.isfile() or len(parts) != 2 or parts[0] != V2_FOLDER
                        or parts[1] not in V2_FILES or parts[1] in seen):
                    raise ValueError(f"Unexpected archive member: {member.name}")
                name = parts[1]
                seen.add(name)
                with tar.extractfile(member) as src, (stage / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        if seen != V2_FILES:
            raise ValueError("Incomplete training dataset")
        stage.rename(output)
    print("Installed", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BUILD / V2_FOLDER)
    parser.add_argument("--archive", type=Path, help="Install from a local copy of the exact release archive")
    args = parser.parse_args()
    prepare_v2(args.output, args.archive)


if __name__ == "__main__":
    main()
