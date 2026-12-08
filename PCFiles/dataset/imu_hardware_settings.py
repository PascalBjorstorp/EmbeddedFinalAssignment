"""Use the saved DataHandler configuration, with portable VHDL defaults."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIVADO_FILES = ROOT / "VivadoFiles"
DEFAULT_PROJECT = ROOT / "Vivado/IMU_data_transmitter/Vivado.xpr"
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")


def data_handler_bd(project=DEFAULT_PROJECT):
    return project.parent / f"{project.stem}.srcs/sources_1/bd/DataHandler/DataHandler.bd"


def vhdl_defaults(path):
    source = re.sub(r"--[^\n]*", "", path.read_text())
    return {
        name.upper(): int(value.replace("_", ""))
        for name, value in re.findall(
            r"\b(\w+)\s*:\s*(?:integer|positive)\s*:=\s*(-?\d[\d_]*)", source, re.I
        )
    }


def hardware_settings(project=DEFAULT_PROJECT):
    path = data_handler_bd(project)
    components = json.loads(path.read_text())["design"]["components"] if path.is_file() else {}
    decimator = vhdl_defaults(VIVADO_FILES / "DataHandler/Decimation.vhd")
    normalizer = vhdl_defaults(VIVADO_FILES / "DataHandler/Normalization.vhd")
    for cell, defaults in (("Decimation", decimator), ("Normalization", normalizer)):
        parameters = components.get(cell, {}).get("parameters", {})
        for name in defaults.keys() & parameters.keys():
            defaults[name] = int(parameters[name]["value"])

    decimation = decimator["FACTOR"]
    window = vhdl_defaults(VIVADO_FILES / "Inference/window.vhd")["G_WINDOW_SIZE"]
    mu = np.array([normalizer[f"MU_{ch.upper()}"] for ch in CHANNELS], dtype=np.int64)
    k = np.array([normalizer[f"K_{ch.upper()}"] for ch in CHANNELS], dtype=np.int64)
    return decimation, window, mu, k


def round_q12(values, mu, k):
    # Match the signed 17-bit subtraction and the Q26 to Q12 RTL rounding.
    difference = (np.asarray(values, dtype=np.int64) - mu + 65536) % 131072 - 65536
    product = difference * k
    return (product + 8192 - (product < 0)) // 16384


def normalize_q12(values, mu, k):
    return np.clip(round_q12(values, mu, k), -32768, 32767).astype(np.int16)
