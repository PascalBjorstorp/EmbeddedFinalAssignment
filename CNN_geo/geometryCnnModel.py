#!/usr/bin/env python3
"""Bit-exact integer model of the geometric CNN cores, VitisFiles/hls/geometry_features and geometry_cnn.

One window of 147 compensated samples (AX AY AZ GX GY GZ, signed Q6 m/s^2 and deg/s) goes in, five logits come
out (idle, square, triangle, circle, stroke); the largest is the class. geometry_positions() and feature_integers()
are the features core, standardise() and network() the CNN core. Every function mirrors one stage of the HLS code
with the same integer widths and roundings, vectorised over windows. The floating-point reference is geometryFeatures.py.

  geometryCnnModel.py [--model MODEL] [--dataset DATASET] [--vectors SAMPLES.npz]

writes geometry_features_constants.h and geometry_cnn_constants.h; the latter holds the CNN weights, the
standardisation and the activation ranges seen on the training windows of DATASET for MODEL. --vectors writes the
C-simulation vectors of both cores for SAMPLES.npz (one array per input mode, each shaped (samples, 6)), plus a
fourth input mode of directed windows that no recording holds (rest, full scale, a constant offset, a large circle).
"""
import argparse
import re
from pathlib import Path

import numpy as np

from geometryFeatures import CNN_TRAJECTORY_INDICES as IDX, cnn_features, geometry

ROOT = Path(__file__).resolve().parents[1]
HLS_DIR = ROOT / "VitisFiles/hls"
RATE = float(re.search(r"measured sample rate ([\d.]+) Hz", (ROOT / "VitisFiles/hls/imu_compensate/imu_compensate.cpp").read_text())[1]) / 16
MODES = ("unfiltered", "FIR", "IIR")
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
FEATURE_START, FEATURE_WINDOWS = 32, 24     # windows of the features test: first window of each mode, number of windows

# ---- fixed-point formats, the same as in geometry_features.cpp and geometry_cnn.cpp ("Q.n": the unit is 2^-n; F* = fraction bits, S* = shifts) ----
FH, SH = 24, 12      # half-angle h: Q.FH rad, from the gyro sum (Q6 deg/s) times GYRO_TO_ANGLE >> SH
SQ = 7               # |gyro sum| from the square root table: Q.SQ
SHA, FA = 17, 26     # angle a = |h|: |gyro sum| times GYRO_TO_ANGLE >> SHA, Q.FA rad
SHP = 20             # phase a / (pi/2) = |gyro sum| times GYRO_TO_PHASE >> SHP, Q.24
FD, FSG = 20, 20     # rotation increments 1 - cos a and h (1 - sigma): Q.FD; sigma = 1 - sin(a)/a: Q.FSG
FQ, FQR = 23, 16     # attitude quaternion Q.FQ; cut to Q.FQR for the rotation of the acceleration
FT = 16              # 2 (v x x) of the rotation, Q.FT counted from the Q6 input
FAC = 16             # acceleration in the world frame: Q.FAC m/s^2
FCK = 10             # ENDPOINT_FIX = k^2 / 146: Q.FCK
PSH = 8              # position unit: 2^-(14 - PSH) of dt^2 / 4 (see position_unit)
FSEG = 2             # segment and arc length: Q.FSEG position LSBs
FTI = 14             # interpolation fraction along a segment: Q.FTI
FR = 14              # normalised position (position / arc length): Q.FR
FF = 22              # chord and closure features: Q.FF
FZ = 10              # standardised network input: Q.FZ
WEIGHT_BITS, ACTIVATION_BITS = 12, 14     # CNN weights (signed) and activations (unsigned)
MANTISSA = 17                             # bits of the reciprocal mantissa r in reciprocal()


def rnd(x, s):
    """Round half up and shift right by s (a shift left for s <= 0)."""
    x = np.asarray(x, dtype=np.int64)
    s = np.asarray(s)
    return np.where(s > 0, (x + (np.int64(1) << np.maximum(s - 1, 0))) >> np.maximum(s, 0), x << np.maximum(-s, 0))


def sat(x, bits):
    return np.clip(x, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)


# ---- the three lookup tables: 257 entries, 24 fraction bits, 16-bit interpolation fraction ----
_M = 1 + np.arange(257) / 256
TABLES = (np.rint(np.sqrt(_M) * 2**24).astype(np.int64), np.rint(1 / _M * 2**24).astype(np.int64),
          np.rint(np.sin(np.arange(257) / 256 * np.pi / 2) * 2**24).astype(np.int64))
SQRT, RECIPROCAL, SINE = TABLES
SQRT2 = int(np.rint(2**.5 * 2**16))


def lut(table, p):
    """table(p / 2^24) by linear interpolation, p in [0, 2^24]."""
    i = np.minimum(p >> 16, 255)
    f = p - (i << 16)
    return rnd((table[i] << 16) + f * (table[i + 1] - table[i]), 16)


def normalise(x):
    """x > 0 -> (fraction of the leading-one mantissa 1.m as 24 bits, bit length)."""
    nb = np.frexp(np.maximum(x, 1).astype(np.float64))[1].astype(np.int64)
    m = np.where(nb >= 25, x >> np.maximum(nb - 25, 0), x << np.maximum(25 - nb, 0))
    return m - (1 << 24), nb


def sqrt_int(x, fo):
    """sqrt(x) of an integer as Q.fo (0 for x = 0)."""
    u, nb = normalise(x)
    y = lut(SQRT, u)
    y = np.where((nb - 1) % 2 == 1, rnd(y * SQRT2, 16), y)
    return np.where(x > 0, rnd(y, 24 - ((nb - 1) >> 1) - fo), 0)


def reciprocal(x):
    """1/x of an integer x > 0 as (r, s): 1/x = r / 2^s with r in (2^16, 2^17]."""
    u, nb = normalise(x)
    return rnd(lut(RECIPROCAL, u), 24 - MANTISSA), MANTISSA + nb - 1


def cross(a, b):
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


def geometry_positions(q6):
    """Corrected positions at the 37 trajectory samples, (windows, 37, 3), in units of position_unit() metres."""
    n = len(q6)
    x = q6.astype(np.int64)
    s = x[:, 1:, 3:] + x[:, :-1, 3:]                                      # gyro sum, 17 bit
    khi = int(np.rint(np.pi / 180 * .25 / RATE / 64 * 2**(FH + SH)))      # Q6 deg/s sum -> half-angle
    kpi = int(np.rint(np.pi / 180 * .25 / RATE / 64 * 2 / np.pi * 2**(24 - SQ + SHP)))
    h = rnd(s * khi, SH)                                                  # half-angle, Q.FH
    sq = (s * s).sum(-1)
    ssq = sqrt_int(sq, SQ)                                                # |sum|, Q.SQ
    a = rnd(ssq * khi, SHA)                                               # angle, Q.FA
    phase = rnd(ssq * kpi, SHP)                                           # angle * 2/pi * 2^24
    sine, cosine = lut(SINE, phase), lut(SINE, (1 << 24) - phase)
    r, rs = reciprocal(np.maximum(a, 1))
    sigma = np.where(sq > 0, (1 << FSG) - rnd(sine * r, rs + 24 - FA - FSG), 0)   # 1 - sin(a)/a
    dv = rnd(h - rnd(h * sigma[..., None], FSG), FH - FD)        # rotation-vector increment, Q.FD
    dl = np.where(sq > 0, rnd((1 << 24) - cosine, 24 - FD), 0)            # 1 - cos(a), Q.FD
    qw, qv = np.full(n, 1 << FQ, dtype=np.int64), np.zeros((n, 3), dtype=np.int64)
    acc = np.zeros((n, 147, 3), dtype=np.int64)
    xa = sat(x[:, :, :3], 13)
    acc[:, 0] = xa[:, 0] << (FAC - 6)
    for j in range(1, 147):
        v, d = dv[:, j - 1], dl[:, j - 1]
        nw = rnd((qw << FD) - qw * d - (qv * v).sum(1), FD)
        nv = rnd((qv << FD) - qv * d[:, None] + qw[:, None] * v + cross(qv, v), FD)
        e = rnd((1 << (2 * FQ)) - nw * nw - (nv * nv).sum(1), FQ + 1)     # (1 - |q|^2) / 2, one Newton step
        qw, qv = nw + rnd(nw * e, FQ), nv + rnd(nv * e[:, None], FQ)
        wr, vr = rnd(qw, FQ - FQR), rnd(qv, FQ - FQR)
        t = rnd(2 * cross(vr, xa[:, j]), FQR + 6 - FT)
        acc[:, j] = rnd((xa[:, j] << (FQR + FT - 6)) + wr[:, None] * t + cross(vr, t), FQR + FT - FAC)
    v2 = np.cumsum(np.concatenate([np.zeros((n, 1, 3), dtype=np.int64), acc[:, :-1] + acc[:, 1:]], 1), axis=1)
    p4 = np.cumsum(np.concatenate([np.zeros((n, 1, 3), dtype=np.int64), v2[:, :-1] + v2[:, 1:]], 1), axis=1)
    ck = np.rint(IDX.astype(float)**2 / 146 * 2**FCK).astype(np.int64)    # linear endpoint velocity correction
    return sat(rnd(p4[:, IDX] - rnd(v2[:, 146:147] * ck[None, :, None], FCK), PSH + FAC - 14), 23)


def position_unit():
    """Metres per position LSB."""
    return 1 / RATE**2 / 4 / 2**FAC * 2**(PSH + FAC - 14)


def feature_integers(pc):
    """The 66 values of the features core per window: 4 chord channels x 16 points (Q.FF), length (Q.FSEG), closure (Q.FF)."""
    n = len(pc)
    d = pc[:, 1:] - pc[:, :-1]
    seg = sqrt_int((d * d).sum(-1), FSEG)
    arc = np.zeros((n, 37), dtype=np.int64)
    for i in range(36):
        arc[:, i + 1] = np.minimum(arc[:, i] + seg[:, i], (1 << 25) - 1)
    length = arc[:, -1]
    k15 = int(np.rint(2**20 / 15))
    ar = np.arange(n)
    pts = np.zeros((n, 16, 3), dtype=np.int64)
    for m in range(1, 15):
        target = rnd(m * k15 * length, 20)
        i = np.clip((arc <= target[:, None]).sum(1) - 1, 0, 35)           # segment holding the target arc position
        r, rs = reciprocal(np.maximum(seg[ar, i], 1))
        t = np.clip(rnd((target - arc[ar, i]) * r, rs - FTI), 0, (1 << FTI) - 1)
        pts[:, m] = pc[ar, i] + rnd(t[:, None] * (pc[ar, i + 1] - pc[ar, i]), FTI)
    pts[:, 15] = pc[:, 36]
    floor = int(np.rint(.015 / position_unit() * 2**FSEG))
    r, rs = reciprocal(np.maximum(length, floor))
    pn = sat(rnd(pts * r[:, None, None], (rs - FSEG - FR)[:, None, None]), 17)    # positions / max(length, 15 mm), Q.FR
    k = np.arange(16)
    chords = [((pn[:, k] - pn[:, np.minimum(k + lag, 15)])**2).sum(-1) for lag in (1, 2, 4, 8)]
    closure = (pn[:, 15]**2).sum(-1)
    return np.concatenate([rnd(c, 2 * FR - FF) for c in chords] + [length[:, None], rnd(closure, 2 * FR - FF)[:, None]], 1)


def affine(scale, mean, std, fv):
    """z = (v * scale / 2^fv - mean) / std as (A, shift, B): z * 2^FZ = rnd(v * A, shift) - B."""
    a = scale / std / 2**fv
    sh = MANTISSA - int(np.floor(np.log2(a)))
    if not 1 <= sh - FZ <= 44:                      # geometry_cnn.cpp rounds a 45 bit product with (1 << (shift - 1))
        raise ValueError(f"standardisation shift {sh - FZ} is outside 1..44: std {std} does not fit geometry_cnn.cpp")
    return int(np.rint(a * 2**sh)), sh - FZ, int(np.rint(mean / std * 2**FZ))


def standardise(f, c):
    """(windows, 6, 16) Q.FZ network input, clipped to +-10; length and closure repeat along the 16 positions."""
    z = np.empty((len(f), 6, 16), dtype=np.int64)
    for ch, (a, sh, b) in enumerate(c["affine"]):
        v = f[:, 16 * ch:16 * ch + 16] if ch < 4 else f[:, 60 + ch:61 + ch]
        z[:, ch] = np.clip(rnd(v * a, sh) - b, -10 << FZ, 10 << FZ)
    return z


def convolve(x, w, b):
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1)))
    return sum(np.einsum("oc,ncl->nol", w[:, :, k], xp[:, :, k:k + 16]) for k in range(3)) + b[None, :, None]


def network(z, c):
    """Integer CNN: logits as accumulator values (the argmax is the class)."""
    top = (1 << ACTIVATION_BITS) - 1
    h1 = np.clip(rnd(np.maximum(convolve(z, c["w1"], c["b1"]), 0), c["s1"]), 0, top)
    h2 = np.clip(rnd(np.maximum(convolve(h1, c["w2"], c["b2"]), 0), c["s2"]), 0, top)
    v = np.concatenate([rnd(h2.reshape(len(h2), 12, 4, 4).sum(-1), 2).reshape(len(h2), -1), h2.max(-1)], 1)
    h3 = np.clip(rnd(np.maximum(v @ c["w3"].T + c["b3"], 0), c["s3"]), 0, top)
    return h3 @ c["w4"].T + c["b4"]


def logits(q6, c, chunk=2000):
    out = []
    for i in range(0, len(q6), chunk):
        out.append(network(standardise(feature_integers(geometry_positions(q6[i:i + chunk])), c), c))
    return np.concatenate(out)


def float_activations(net, z):
    """Floating-point forward pass of the exported model, returning the post-ReLU activations."""
    def conv(x, w, b):
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1)))
        return sum(np.einsum("oc,ncl->nol", w[:, :, k], xp[:, :, k:k + 16]) for k in range(3)) + b[None, :, None]
    h1 = np.maximum(conv(z, net["conv.0.weight"], net["conv.0.bias"]), 0)
    h2 = np.maximum(conv(h1, net["conv.2.weight"], net["conv.2.bias"]), 0)
    v = np.concatenate([h2.reshape(len(h2), 12, 4, 4).mean(-1).reshape(len(h2), -1), h2.max(-1)], 1)
    return h1, h2, np.maximum(v @ net["head.0.weight"].T + net["head.0.bias"], 0)


def constants(model, dataset):
    """Integer constants for the exported model: standardisation, weights, biases and layer shifts."""
    net = {k: model[k].astype(np.float64) for k in model.files if model[k].dtype.kind == "f"}
    mean, std = model["mean"].ravel().astype(np.float64), model["std"].ravel().astype(np.float64)
    scales = (1.0, 1.0, 1.0, 1.0, position_unit() / 2**FSEG, 1.0)
    fv = (FF, FF, FF, FF, 0, FF)
    c = {"affine": [affine(scales[i], mean[i], std[i], fv[i]) for i in range(6)]}
    with np.load(dataset) as d:
        train = d["splits"] == "train"
        windows = np.concatenate([feature_windows(d[f"{m}_q6"][train], d["nn_rate_hz"][train]) for m in MODES])
    z = np.clip((windows - mean[None, :, None]) / std[None, :, None], -10, 10)
    h1, h2, h3 = float_activations(net, z)
    frac = {}
    for name, a in (("h1", h1), ("h2", h2), ("h3", h3)):                  # fraction bits so the largest activation just fits
        frac[name] = int(np.floor(np.log2(((1 << ACTIVATION_BITS) - 1) / a.max())))
    fin = {"w1": FZ, "w2": frac["h1"], "w3": frac["h2"], "w4": frac["h3"]}
    for i, key in enumerate(("conv.0", "conv.2", "head.0", "head.2"), 1):
        w = net[f"{key}.weight"]
        fw = int(np.floor(np.log2(((1 << (WEIGHT_BITS - 1)) - 1) / np.abs(w).max())))
        c[f"w{i}"] = np.rint(w * 2**fw).astype(np.int64)
        c[f"b{i}"] = np.rint(net[f"{key}.bias"] * 2**(fw + fin[f"w{i}"])).astype(np.int64)
        if i < 4:
            c[f"s{i}"] = fw + fin[f"w{i}"] - frac[f"h{i}"]
            if not 1 <= c[f"s{i}"] <= 38:           # geometry_cnn.cpp rounds a 40 bit accumulator with (1 << (SHIFT - 1))
                raise ValueError(f"layer shift {c[f's{i}']} is outside 1..38: the weights do not fit geometry_cnn.cpp")
    return c


def feature_windows(q6, rates):
    return np.concatenate([cnn_features(geometry(q6[i:i + 512], rates[i:i + 512])) for i in range(0, len(q6), 512)]).astype(np.float64)


# ---- constants headers and test vectors ----

def literal(x, indent, width=110):
    """C initialiser of a numpy array, wrapped at `width` columns."""
    if x.ndim == 0:
        return str(x)
    inline = "{" + ", ".join(literal(y, 0) for y in x) + "}"
    if indent + len(inline) <= width:
        return inline
    pad = " " * (indent + 2)
    items = [literal(y, indent + 2) for y in x]
    if any("\n" in item for item in items):
        body = ",\n".join(pad + item for item in items)
    else:
        lines, line = [], ""
        for item in items:
            if line and len(pad) + len(line) + 2 + len(item) > width:
                lines.append(pad + line + ",")
                line = item
            else:
                line = line + ", " + item if line else item
        body = "\n".join(lines + [pad + line])
    return "{\n" + body + "\n" + " " * indent + "}"


def decl(name, vals, comment):
    """One constant with the narrowest ap_(u)int that holds its values."""
    a = np.asarray(vals)
    signed = bool((a < 0).any())
    bits = max(int(abs(v)).bit_length() for v in a.ravel()) + signed
    dim = "".join(f"[{n}]" for n in a.shape)
    return (f"// {comment}\n" if comment else "") + f"static const ap_{'' if signed else 'u'}int<{max(bits, 1)}> {name}{dim} = {literal(a, 0)};\n\n"


def emit_features_constants(path):
    """Write geometry_features_constants.h: the lookup tables and the trajectory sampling. They do not depend on the model."""
    khi = int(np.rint(np.pi / 180 * .25 / RATE / 64 * 2**(FH + SH)))
    kpi = int(np.rint(np.pi / 180 * .25 / RATE / 64 * 2 / np.pi * 2**(24 - SQ + SHP)))
    slot = np.full(147, 63)
    slot[IDX] = np.arange(37)
    text = (
        "// geometry_features_constants.h - the constants of geometry_features.cpp, generated by CNN_geo/geometryCnnModel.py: do not edit.\n"
        "// Lookup tables and the trajectory sampling.\n"
        "#pragma once\n#include <ap_int.h>\n\n"
        f"// Sample period {1 / RATE * 1000:.4f} ms: the measured IMU rate of imu_compensate.cpp divided by the decimation 16.\n\n"
        + decl("GYRO_TO_ANGLE", khi, f"Sum of two gyro samples (Q6 deg/s) -> half-angle in rad, 2^-{FH + SH} rad per LSB; >> {SH} gives Q.{FH}")
        + decl("GYRO_TO_PHASE", kpi, f"|gyro sum| (Q.{SQ}) -> half-angle / (pi/2); with the shift by {SHP} the phase comes out in Q.24")
        + decl("MIN_LENGTH", int(np.rint(.015 / position_unit() * 2**FSEG)), f"15 mm in units of the arc length (Q.{FSEG} position LSB)")
        + decl("ONE_FIFTEENTH", int(np.rint(2**20 / 15)), "2^20 / 15: the 16 resampled points lie 1/15 of the arc length apart")
        + decl("SQRT2", SQRT2, "2^16 sqrt(2): the square root of an odd power of two")
        + decl("LOOKUP", TABLES, "257 entries with 24 fraction bits: [0] sqrt(1 + i/256), [1] 1 / (1 + i/256), [2] sin(i/256 * pi/2)")
        + "constexpr int NOT_KEPT = 63;\n\n"
        + decl("TRAJECTORY_SLOT", slot, "Trajectory point fed by each of the 147 window samples, NOT_KEPT for the others")
        + decl("ENDPOINT_FIX", np.rint(IDX.astype(float)**2 / 146 * 2**FCK).astype(np.int64),
               f"k^2 / 146 (2^-{FCK}) for the sample index k of each trajectory point: the endpoint velocity correction")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip("\n") + "\n")


def emit_cnn_constants(path, c):
    """Write geometry_cnn_constants.h: the standardisation and the weights of the trained CNN."""
    affine_a, affine_s, affine_b = ([t[i] for t in c["affine"]] for i in range(3))
    conv = "Conv1D {} kernel 3, 12-bit weights; the bias has the accumulator scale, which CONV{}_SHIFT rounds down to the activation"
    text = (
        "// geometry_cnn_constants.h - the constants of geometry_cnn.cpp, generated by CNN_geo/geometryCnnModel.py: do not edit.\n"
        "// The standardisation and the weights of the trained CNN.\n"
        "#pragma once\n#include <ap_int.h>\n\n"
        "// Network input z = ((feature * SCALE) >> SHIFT) - OFFSET (Q.10) of the 6 channels: 4 chord lags, length, closure.\n"
        + decl("STANDARDISE_SCALE", affine_a, "") + decl("STANDARDISE_SHIFT", affine_s, "") + decl("STANDARDISE_OFFSET", affine_b, "")
        + decl("CONV1_WEIGHT", c["w1"], conv.format("6 -> 12", 1)) + decl("CONV1_BIAS", c["b1"], "")
        + decl("CONV2_WEIGHT", c["w2"], conv.format("12 -> 12", 2)) + decl("CONV2_BIAS", c["b2"], "")
        + decl("DENSE1_WEIGHT", c["w3"], "Dense 60 -> 16 (average-pool values, then max-pool values), ReLU, shift DENSE1_SHIFT") + decl("DENSE1_BIAS", c["b3"], "")
        + decl("DENSE2_WEIGHT", c["w4"], "Dense 16 -> 5: the logits are the raw accumulators (idle, square, triangle, circle, stroke)") + decl("DENSE2_BIAS", c["b4"], "")
        + f"constexpr int CONV1_SHIFT = {c['s1']}, CONV2_SHIFT = {c['s2']}, DENSE1_SHIFT = {c['s3']};\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip("\n") + "\n")


def directed_samples():
    """Seven windows of 147 samples (ax ay az gx gy gz, Q6) that no recording holds: rest, a constant 1 g offset without
    rotation, full-scale constants, full-scale alternation, a large circle in acceleration only (its path is longer than
    the 25 bit arc length), a fast spin, and noise. The windows slide into each other, so the transitions are tested too."""
    t = np.arange(147)
    zero, full = np.zeros(147, dtype=np.int64), np.full(147, 32767)
    alternating = np.where(t % 2, -32768, 32767)
    circle = np.rint(768 * np.cos(2 * np.pi * t / 146)).astype(np.int64)
    noise = np.random.default_rng(0).integers(-32768, 32768, (147, 6))
    parts = [np.stack([zero] * 6, 1),
             np.stack([np.full(147, 628), zero, zero, zero, zero, zero], 1),
             np.stack([full, -full - 1, full, full, -full - 1, full], 1),
             np.stack([alternating, -1 - alternating] * 3, 1),
             np.stack([circle, circle, zero, zero, zero, zero], 1),
             np.stack([zero, zero, zero, zero, zero, np.full(147, 10000)], 1),
             noise]
    return np.concatenate(parts).astype(np.int64)


def emit_vectors(hls_dir, samples, c):
    """Both cores see the same samples ('mode ax ay az gx gy gz' per sample) of each input mode, windows slide by 1.
    Modes 0..2 are the arrays of SAMPLES.npz (MODES), mode 3 is directed_samples().
    geometry_cnn (the whole chain): expected 'mode class' per window.
    geometry_features: expected 'mode f0..f65' per window, for FEATURE_WINDOWS windows per recorded mode and for every
    window of the directed mode (it keeps no state)."""
    for core in ("geometry_features", "geometry_cnn"):
        (hls_dir / core / "test_data").mkdir(parents=True, exist_ok=True)
    chain = [open(hls_dir / "geometry_cnn/test_data" / name, "w") for name in ("geometry_in.txt", "geometry_expected.txt")]
    parts = [open(hls_dir / "geometry_features/test_data" / name, "w") for name in ("features_in.txt", "features_expected.txt")]
    for mode, q in enumerate([samples[name] for name in MODES] + [directed_samples()]):
        windows = np.lib.stride_tricks.sliding_window_view(q, 147, axis=0).transpose(0, 2, 1)
        out = logits(windows, c)
        for row in q:
            chain[0].write(f"{mode} " + " ".join(map(str, row)) + "\n")
        for label in out.argmax(1):
            chain[1].write(f"{mode} {label}\n")
        first, count = (FEATURE_START, FEATURE_WINDOWS) if mode < len(MODES) else (0, len(windows))
        for row in q[first:first + 146 + count]:
            parts[0].write(f"{mode} " + " ".join(map(str, row)) + "\n")
        for f in feature_integers(geometry_positions(windows[first:first + count])):
            parts[1].write(f"{mode} " + " ".join(map(str, f)) + "\n")
    for f in chain + parts:
        f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path(__file__).parent / "models/geometry_classifier.npz")
    ap.add_argument("--dataset", type=Path, default=ROOT / ".build/trainingData_OAS/dataset.npz")
    ap.add_argument("--hls-dir", type=Path, default=HLS_DIR)
    ap.add_argument("--vectors", type=Path, metavar="SAMPLES.npz")
    args = ap.parse_args()
    c = constants(np.load(args.model), args.dataset)
    emit_features_constants(args.hls_dir / "geometry_features/geometry_features_constants.h")
    emit_cnn_constants(args.hls_dir / "geometry_cnn/geometry_cnn_constants.h", c)
    print(f"wrote the constants headers of geometry_features and geometry_cnn in {args.hls_dir} (sample rate {RATE:.4f} Hz)")
    if args.vectors:
        emit_vectors(args.hls_dir, np.load(args.vectors), c)
        print("wrote test vectors to the test_data folders of both cores")


if __name__ == "__main__":
    main()
