"""Read decimation, window length and normalization from the gesture RTL."""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIVADO_FILES = ROOT / "VivadoFiles"
DEFAULT_PROJECT = ROOT / "Vivado/IMU_data_transmitter/Vivado.xpr"
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")


def vhdl_settings(path):
    source = re.sub(r"--[^\n]*", "", path.read_text())
    return {
        name.upper(): int(value.replace("_", ""))
        for name, value in re.findall(
            r"\b(\w+)\s*:\s*(?:integer|positive)\s*:=\s*(-?\d[\d_]*)", source, re.I
        )
    }


def hardware_settings():
    decimation = vhdl_settings(VIVADO_FILES / "DataHandler/Decimation.vhd")["FACTOR"]
    window = vhdl_settings(VIVADO_FILES / "Inference/network_runner.vhd")["WINDOW_SIZE"]
    normalizer = vhdl_settings(VIVADO_FILES / "DataHandler/Normalization.vhd")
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
