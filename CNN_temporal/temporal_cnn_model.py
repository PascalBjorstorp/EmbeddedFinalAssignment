#!/usr/bin/env python3
"""Bit-exact integer model of the HLS core VitisFiles/hls/temporal_cnn/temporal_cnn.cpp; writes its constants and vectors.

  python CNN_temporal/temporal_cnn_model.py [--model CNN_temporal/models/temporal_cnn.npz]

One window of 147 normalized samples (Q12, AX AY AZ GX GY GZ) in, five logits out; the largest is the class. network()
mirrors the HLS stages with the same integer widths and roundings, vectorised over windows. Writes temporal_cnn_constants.h
and test_data/temporal_{in,expected}.txt (validation windows of every filter mode plus directed full-scale windows), and
prints how often the integer model agrees with the float model on the validation recordings.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "CNN_geo")]
from CNN_temporal.temporal_cnn import CLASSES, LAYERS, MODEL, MODES, Q12, WIDTH
from geometryCnnModel import decl, rnd          # same rounding and C declarations as the geometric CNN
from PCFiles.dataset.training_dataset import DEFAULT_DATASET, ensure_dataset

HLS = ROOT / "VitisFiles/hls/temporal_cnn"
WEIGHT_BITS, ACTIVATION_BITS, INPUT_BITS, ACCUMULATOR_BITS = 12, 14, 16, 40
MANTISSA = 16                                   # standardisation scale A in [2^16, 2^17): fits the 18 bit DSP port
BIN_STARTS = (0, 2, 5, 7)                       # adaptive average pool 10 -> 4: bins of 3 positions
VECTORS_PER_MODE = 40


def fold(m):
    """Conv weights/biases with BatchNorm folded in, and the dense layer with the 1/3 of the average bins."""
    layers = []
    for i in range(3):
        conv, bn = f"features.{3 * i}", f"features.{3 * i + 1}"
        g = m[f"{bn}.weight"] / np.sqrt(m[f"{bn}.running_var"] + 1e-5)
        layers.append((m[f"{conv}.weight"] * g[:, None, None], (m[f"{conv}.bias"] - m[f"{bn}.running_mean"]) * g + m[f"{bn}.bias"]))
    w = m["out.weight"].reshape(5, WIDTH, 5).copy()
    w[:, :, :4] /= 3                                    # the core sums the 3 positions of a bin instead of averaging
    return layers, (w.reshape(5, -1), m["out.bias"])


def convolve(x, w, b, stride):
    """Conv1d with zero padding k // 2, any integer or float dtype: (n, c, t) -> (n, o, t')."""
    k = w.shape[-1]
    xp = np.pad(x, ((0, 0), (0, 0), (k // 2, k // 2)))
    n_out = (x.shape[-1] + 2 * (k // 2) - k) // stride + 1
    cols = np.stack([xp[:, :, j:j + stride * n_out:stride] for j in range(k)], -1)        # (n, c, t', k)
    return np.einsum("ock,nctk->not", w, cols) + b[None, :, None]


def pool(h):
    """(n, 16, 10) -> (n, 80): per channel the sums of the four 3-position bins, then the maximum (PyTorch order)."""
    sums = np.stack([h[:, :, s:s + 3].sum(-1) for s in BIN_STARTS], -1)
    return np.concatenate([sums, h.max(-1, keepdims=True)], -1).reshape(len(h), -1)


def float_network(z, layers, dense):
    acts = []
    for (w, b), (_, _, s) in zip(layers, LAYERS):
        z = np.maximum(convolve(z, w, b, s), 0)
        acts.append(z)
    return pool(z) @ dense[0].T + dense[1], acts


def constants(model, dataset):
    """Integer constants: standardisation, weights, biases and the layer shifts."""
    if tuple(model["classes"]) != CLASSES:
        raise ValueError(f"model class order {tuple(model['classes'])} is not {CLASSES}: the core would report wrong IDs")
    m = {k: model[k].astype(np.float64) for k in model.files if model[k].dtype.kind == "f"}
    mean, std = m["mean"], m["std"]
    # z * 2^FZ = rnd(q12 * A, SA) - B; FZ is the largest that holds every int16 input in INPUT_BITS without saturation
    fz = int(np.floor(np.log2((2**(INPUT_BITS - 1) - 1) / ((32768 / Q12 + np.abs(mean)) / std).max())))
    a = 2.0**fz / (Q12 * std)
    sa = MANTISSA - np.floor(np.log2(a)).astype(int)
    A = np.rint(a * 2.0**sa).astype(np.int64)
    sa, A = np.where(A == 2**(MANTISSA + 1), sa - 1, sa), np.where(A == 2**(MANTISSA + 1), A // 2, A)   # keep A < 2^17
    c = {"A": A, "SA": sa, "B": np.rint(mean / std * 2**fz).astype(np.int64), "fz": fz}
    layers, dense = fold(m)
    with np.load(ensure_dataset(dataset)) as d:
        train = d["splits"] == "train"
        x = np.concatenate([d[f"{mode}_q12"][train] for mode in MODES]).astype(np.float64) / Q12
    _, acts = float_network(((x - mean) / std).transpose(0, 2, 1), layers, dense)
    frac = [int(np.floor(np.log2((2**ACTIVATION_BITS - 1) / a.max()))) for a in acts]    # largest activation just fits
    fin = [fz] + frac
    for i, (w, b) in enumerate(layers + [dense]):
        fw = int(np.floor(np.log2((2**(WEIGHT_BITS - 1) - 1) / np.abs(w).max())))
        c[f"w{i}"] = np.rint(w * 2**fw).astype(np.int64)
        c[f"b{i}"] = np.rint(b * 2**(fw + fin[i])).astype(np.int64)
        if i < 3:
            c[f"s{i}"] = fw + fin[i] - frac[i]
            if not 1 <= c[f"s{i}"] <= ACCUMULATOR_BITS - 2:
                raise ValueError(f"layer {i} shift {c[f's{i}']} does not fit temporal_cnn.cpp")
    for i, top in enumerate((2**(INPUT_BITS - 1), 2**ACTIVATION_BITS - 1, 2**ACTIVATION_BITS - 1, 3 * (2**ACTIVATION_BITS - 1))):
        w = c[f"w{i}"]
        bound = np.abs(w).reshape(len(w), -1).sum(1) * top + np.abs(c[f"b{i}"])
        if bound.max() >= 2**(ACCUMULATOR_BITS - 1):
            raise ValueError(f"layer {i} can overflow the {ACCUMULATOR_BITS} bit accumulator")
    return c


def standardise(q12, c):
    """(n, 147, 6) int16 -> (n, 6, 147) network input, Q.fz in INPUT_BITS."""
    x = q12.astype(np.int64).transpose(0, 2, 1)
    return rnd(x * c["A"][None, :, None], c["SA"][None, :, None]) - c["B"][None, :, None]


def network(q12, c):
    """Integer logits (n, 5) of the HLS core."""
    h = standardise(q12, c)
    for i, (_, _, stride) in enumerate(LAYERS):
        acc = convolve(h, c[f"w{i}"], c[f"b{i}"], stride)
        h = np.where(acc <= 0, 0, np.minimum(rnd(acc, c[f"s{i}"]), 2**ACTIVATION_BITS - 1))
    return pool(h) @ c["w3"].T + c["b3"]


def loop_order(w, lanes=4):
    """(16, in, k) conv weights in the core's read order: [lane group][tap][input channel][lane], flattened."""
    o, i, k = w.shape
    return w.reshape(o // lanes, lanes, i, k).transpose(0, 3, 2, 1).reshape(-1)


def emit_constants(path, c):
    a = "Conv1D {}, BatchNorm folded, flat in read order [lane group][tap][input channel][lane]; CONV{}_SHIFT rounds to 14 bit"
    text = (
        "// temporal_cnn_constants.h - constants of temporal_cnn.cpp, generated by CNN_temporal/temporal_cnn_model.py: do not edit.\n"
        "#pragma once\n#include <ap_int.h>\n\n"
        f"// Network input z = ((q12 * SCALE) >> SHIFT) - OFFSET (Q.{c['fz']}, 16 bit) per axis AX AY AZ GX GY GZ.\n"
        + decl("STANDARDISE_SCALE", c["A"], "") + decl("STANDARDISE_SHIFT", c["SA"], "") + decl("STANDARDISE_OFFSET", c["B"], "")
        + decl("CONV1_WEIGHT", loop_order(c["w0"]), a.format("6 -> 16 kernel 7 stride 4", 1)) + decl("CONV1_BIAS", c["b0"], "")
        + decl("CONV2_WEIGHT", loop_order(c["w1"]), a.format("16 -> 16 kernel 5 stride 2", 2)) + decl("CONV2_BIAS", c["b1"], "")
        + decl("CONV3_WEIGHT", loop_order(c["w2"]), a.format("16 -> 16 kernel 5 stride 2", 3)) + decl("CONV3_BIAS", c["b2"], "")
        + decl("DENSE_WEIGHT", c["w3"].reshape(-1), "Dense 80 -> 5, flat [class][channel][4 bin sums, maximum]; logits = raw accumulators")
        + decl("DENSE_BIAS", c["b3"], "")
        + f"constexpr int CONV1_SHIFT = {c['s0']}, CONV2_SHIFT = {c['s1']}, CONV3_SHIFT = {c['s2']};\n")
    path.write_text(text.rstrip("\n") + "\n")


def directed_windows():
    """Inputs no recording holds: rest, both full scales, alternating full scale, a ramp and uniform noise."""
    rng = np.random.default_rng(0)
    t = np.arange(147)[:, None]
    w = [np.zeros((147, 6)), np.full((147, 6), 32767), np.full((147, 6), -32768),
         np.where((t + np.arange(6)) % 2, 32767, -32768) * np.ones((147, 6)), (t * 445 - 32768) * np.ones((1, 6))]
    w += [rng.integers(-32768, 32768, (147, 6)) for _ in range(3)]
    return np.stack(w).astype(np.int16)


def emit_vectors(folder, dataset, c):
    with np.load(ensure_dataset(dataset)) as d:
        val = np.flatnonzero(d["splits"] == "validation")[:VECTORS_PER_MODE]
        q = np.concatenate([d[f"{mode}_q12"][val] for mode in MODES] + [directed_windows()])
    folder.mkdir(exist_ok=True)
    np.savetxt(folder / "temporal_in.txt", q.reshape(-1, 6), fmt="%d")
    np.savetxt(folder / "temporal_expected.txt", network(q, c).argmax(1), fmt="%d")
    return len(q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--hls-dir", type=Path, default=HLS)
    args = ap.parse_args()
    model = np.load(args.model)
    c = constants(model, args.dataset)
    emit_constants(args.hls_dir / "temporal_cnn_constants.h", c)
    n = emit_vectors(args.hls_dir / "test_data", args.dataset, c)
    print(f"wrote temporal_cnn_constants.h and {n} C-sim windows to {args.hls_dir}")
    layers, dense = fold({k: model[k].astype(np.float64) for k in model.files if model[k].dtype.kind == "f"})
    with np.load(ensure_dataset(args.dataset)) as d:
        val = d["splits"] == "validation"
        y = d["labels"][val]
        for mode in MODES:
            q = d[f"{mode}_q12"][val]
            pf = float_network(((q / Q12 - model["mean"]) / model["std"]).transpose(0, 2, 1), layers, dense)[0].argmax(1)
            pi = network(q, c).argmax(1)
            print(f"validation {mode:10s} integer {np.mean(pi == y):.2%}  float {np.mean(pf == y):.2%}  agree {np.mean(pi == pf):.2%}")

if __name__ == "__main__":
    main()
