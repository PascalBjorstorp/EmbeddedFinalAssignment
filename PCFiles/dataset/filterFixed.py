#!/usr/bin/env python3
"""Bit exact integer models of FIR_lowpass and IIR_lowpass, and the generator of the constants in their C++ cores.

The cores (VitisFiles/hls/FIR_lowpass, IIR_lowpass) filter six lanes of 16 bit samples in fixed point. The models here
do the same integer arithmetic, so the C simulation, the RTL and these functions give identical outputs. The exact
filter is the one defined by the coefficients in FIR_coefficients.h and IIR_coefficients.h (the double values of the
MATLAB export): the fixed point filters differ from it by about 1e-10 LSB (FIR) and 1e-8 LSB (IIR) before the result is
rounded to 16 bit, the same as the rounding noise of the double precision filters they replace (2e-11 and 2e-8 LSB).

    python3 PCFiles/dataset/filterFixed.py           # rewrite the constants of both cores, print the widths
    python3 PCFiles/dataset/filterFixed.py --check   # only check that the constants in the cores are current

Number formats (all integers; F is the number of fractional bits)
    FIR   y = sum_k c[k] x[n-k],  c = round(B * 2^54)  (49 bit, split c = high * 2^24 + low for the 25 x 18 bit multiplier)
    IIR   three transposed direct form II sections, numerator 1 2 1, state with 40 fractional bits. The poles lie close
          to z = 1, so DEN[1] is close to -2 and DEN[2] close to 1: the coefficients are D1 = DEN[1] + 2 and
          D2 = 1 - DEN[2], which are small (below 2^-4) and need fewer bits for the same absolute precision:
              sc = (v * G + 2^52) >> 53          G  = round(gain * 2^53)
              f  = sc + z1
              z1 = 2 sc + 2 f - ((P1 * f + 2^52) >> 53) + z2        P1 = round(D1 * 2^53)
              z2 = sc - f + ((P2 * f + 2^52) >> 53)                 P2 = round(D2 * 2^53)
          G, P1 and P2 (at most 50 bit) are split into two signed 25 bit digits for the multiplier.
    Both round the result half away from zero to 16 bit with saturation.
"""
import re
import sys
from fractions import Fraction
from math import ceil, log2
from pathlib import Path

import numpy as np

from testDataHandler import HLS, coefficients

SAMPLE_BITS = 16
SAMPLE_MAX = 1 << (SAMPLE_BITS - 1)  # |x| <= 32768
FIR_FRACTION = 54
FIR_SPLIT = 24
IIR_FRACTION = 53
IIR_STATE_FRACTION = 40
IIR_DIGIT_BITS = 25  # a coefficient is high * 2^25 + low, two signed digits (the 25 bit operand of the DSP48E1)
IIR_SLICE_BITS = 17  # a state value is cut into unsigned slices of 17 bit (the 18 bit operand), the top one signed
SECTIONS = 3

GENERATED = re.compile(r"// ==== generated.*?// ==== end generated ====\n", re.S)


def bits(value):
    """Width of the smallest signed two's complement integer that holds value (or -value)."""
    return abs(int(value)).bit_length() + 1


def rounded(value, fraction):
    """round(value * 2^fraction) of an exact binary value (a double or Fraction), halves up."""
    return (Fraction(value) * (1 << fraction) + Fraction(1, 2)).__floor__()


def round_half_away(value, shift):
    """round(value / 2^shift) on a Python int, ties away from zero (the rule of prepareDataset.quantize)."""
    half = 1 << (shift - 1)
    return (value + half) >> shift if value >= 0 else -((-value + half) >> shift)


def saturate(value):
    return max(-SAMPLE_MAX, min(SAMPLE_MAX - 1, value))


# ============================================================ FIR
def fir_coefficients():
    b = list(coefficients("FIR_coefficients.h", "B"))
    assert len(b) == 261 and all(b[k] == b[260 - k] for k in range(261)), "expected the symmetric 261 tap export"
    return [rounded(v, FIR_FRACTION) for v in b]


def fir_raw(x):
    """Raw sums (integers with 54 fractional bits) of one lane, x zero before the first sample. Exact."""
    c = fir_coefficients()
    low = np.array([v & ((1 << FIR_SPLIT) - 1) for v in c], dtype=np.int64)
    high = np.array([v >> FIR_SPLIT for v in c], dtype=np.int64)
    x = np.asarray(x, dtype=np.int64)
    # both partial sums stay below 2^48, so int64 is exact
    high_sum = np.convolve(x, high)[:len(x)]
    low_sum = np.convolve(x, low)[:len(x)]
    return [(int(h) << FIR_SPLIT) + int(l) for h, l in zip(high_sum, low_sum)]


def fir_filter(x):
    return [saturate(round_half_away(v, FIR_FRACTION)) for v in fir_raw(x)]


def fir_widths():
    """Widths for the running sums of the core, from the coefficient table: worst case over all |x| <= 32768."""
    c = fir_coefficients()
    high = [v >> FIR_SPLIT for v in c]
    low = [v & ((1 << FIR_SPLIT) - 1) for v in c]
    # entry k < 130 multiplies the pair sum of taps k and 260 - k (|pair| <= 2 * 32768), entry 130 one sample
    weight = [2 * SAMPLE_MAX] * 130 + [SAMPLE_MAX]
    high_bound = sum(abs(high[k]) * weight[k] for k in range(131))
    low_bound = sum(low[k] * weight[k] for k in range(131))
    raw_bound = sum(abs(v) for v in c) * SAMPLE_MAX
    return {"high": bits(high_bound), "low": bits(low_bound), "raw": bits(raw_bound),
            "high_coeff": max(bits(v) for v in high)}


def fir_block():
    c = fir_coefficients()
    w = fir_widths()
    pair = [(c[k] >> FIR_SPLIT, c[k] & ((1 << FIR_SPLIT) - 1)) for k in range(131)]
    assert w["high_coeff"] <= 25
    lines = ["// ==== generated by PCFiles/dataset/filterFixed.py from FIR_coefficients.h: do not edit ====",
             f"// c = round(B * 2^{FIR_FRACTION}) = COEFF_HIGH * 2^{FIR_SPLIT} + COEFF_LOW. Entry k is the tap pair (k, 260 - k), entry 130 the centre tap.",
             f"constexpr int FRACTION_BITS = {FIR_FRACTION};",
             f"constexpr int SPLIT_BITS = {FIR_SPLIT};",
             f"constexpr int HIGH_SUM_BITS = {w['high']};   // worst case of sum(COEFF_HIGH * pair)",
             f"constexpr int LOW_SUM_BITS = {w['low']};   // worst case of sum(COEFF_LOW * pair)",
             f"constexpr int RAW_BITS = {w['raw']};   // worst case of the whole sum",
             f"static const ap_int<25> COEFF_HIGH[131] = {{{', '.join(str(h) for h, _ in pair)}}};",
             f"static const ap_uint<{FIR_SPLIT}> COEFF_LOW[131] = {{{', '.join(str(l) for _, l in pair)}}};",
             "// ==== end generated ====\n"]
    return "\n".join(lines)


# ============================================================ IIR
def iir_coefficients():
    """(gain, d1, d2) per section as integers with IIR_FRACTION fractional bits; DEN[1] = -2 + d1, DEN[2] = 1 - d2."""
    num = np.asarray(coefficients("IIR_coefficients.h", "NUM")).reshape(-1, 3)
    den = np.asarray(coefficients("IIR_coefficients.h", "DEN")).reshape(-1, 3)
    assert len(num) == 2 * SECTIONS + 1, "expected three sections with four gain rows"
    for s in range(SECTIONS):
        assert tuple(num[2 * s + 1]) == (1, 2, 1) and den[2 * s + 1][0] == 1, "sections must have numerator 1 2 1"
    assert num[-1][0] == 1, "the last gain row must be 1"
    gain = [rounded(num[2 * s][0], IIR_FRACTION) for s in range(SECTIONS)]
    d1 = [rounded(Fraction(den[2 * s + 1][1]) + 2, IIR_FRACTION) for s in range(SECTIONS)]
    d2 = [rounded(1 - Fraction(den[2 * s + 1][2]), IIR_FRACTION) for s in range(SECTIONS)]
    return gain, d1, d2


def digits(c):
    """c = high * 2^25 + low with both digits signed 25 bit."""
    high = (c + (1 << (IIR_DIGIT_BITS - 1))) >> IIR_DIGIT_BITS
    low = c - (high << IIR_DIGIT_BITS)
    assert bits(high) <= IIR_DIGIT_BITS and bits(low) <= IIR_DIGIT_BITS, f"{c} does not fit two digits"
    return high, low


def iir_raw(x):
    """Pre-rounding output (40 fractional bits) of one lane for the integer samples x; zero state before the first one."""
    gain, d1, d2 = iir_coefficients()
    fs, f = IIR_STATE_FRACTION, IIR_FRACTION
    half = 1 << (f - 1)
    z1 = [0] * SECTIONS
    z2 = [0] * SECTIONS
    out = []
    for sample in np.asarray(x, dtype=np.int64).tolist():
        v = sample << fs
        for s in range(SECTIONS):
            sc = (v * gain[s] + half) >> f
            filtered = sc + z1[s]
            z1[s] = 2 * sc + 2 * filtered - ((d1[s] * filtered + half) >> f) + z2[s]
            z2[s] = sc - filtered + ((d2[s] * filtered + half) >> f)
            v = filtered
        out.append(v)
    return out


def iir_filter(x):
    return [saturate(round_half_away(v, IIR_STATE_FRACTION)) for v in iir_raw(x)]


def iir_widths():
    """State width from the L1 norm of the impulse response to every node: |node| <= 32768 * L1 for all inputs."""
    num = np.asarray(coefficients("IIR_coefficients.h", "NUM")).reshape(-1, 3)
    den = np.asarray(coefficients("IIR_coefficients.h", "DEN")).reshape(-1, 3)
    z1 = [0.0] * SECTIONS
    z2 = [0.0] * SECTIONS
    l1 = [[0.0] * 4 for _ in range(SECTIONS)]  # per section: sc, f, z1, z2
    for n in range(60000):  # the slowest pole has radius 0.992, so 0.992^60000 is far below any double
        v = 1.0 if n == 0 else 0.0
        for s in range(SECTIONS):
            sc = v * num[2 * s][0]
            f = sc + z1[s]
            z1[s], z2[s] = 2 * sc - den[2 * s + 1][1] * f + z2[s], sc - den[2 * s + 1][2] * f
            for i, value in enumerate((sc, f, z1[s], z2[s])):
                l1[s][i] += abs(value)
            v = f
    # one bit of margin on top of the bound for the rounding noise of the state (a few 2^-40)
    nodes = [[bits(SAMPLE_MAX * l1[s][i] * (1 << IIR_STATE_FRACTION) + 1) for i in range(4)] for s in range(SECTIONS)]
    return {"state": max(max(row[1:]) for row in nodes), "scaled": max(row[0] for row in nodes), "nodes": nodes}


def iir_schedule(state_bits, digit_limit):
    """The order of the digit x slice products of one wide multiplication, and the widths its sum needs.

    A product is sum of digit d x slice s at the weight 2^(25 d + 17 s). The products are added in order of rising
    weight with a sum that shifts right instead of the products left: acc = (acc >> shift) + product, where shift is the
    distance to the weight before. The bits that fall out of acc are the bits of the product below the weight of the
    step; only the top DROP_BITS of them matter for the rounding at 2^FRACTION and are kept in `dropped` (a register
    that takes the new bits in at the top). The rounded product is
        (acc << (last weight - FRACTION)) + ((dropped + 1) >> 1)
    Returns slices, steps (digit, slice, shift), the width of acc and DROP_BITS."""
    slices = -(-state_bits // IIR_SLICE_BITS)
    top_bits = state_bits - IIR_SLICE_BITS * (slices - 1)  # the top slice is signed
    weights = sorted((IIR_DIGIT_BITS * d + IIR_SLICE_BITS * s, d, s) for d in range(2) for s in range(slices))
    steps = [(d, s, (w - weights[k - 1][0]) if k else 0) for k, (w, d, s) in enumerate(weights)]
    # IIR_lowpass.cpp builds a multiplexer for exactly these shifts (shifted_down); the first step starts from zero
    assert {sh for _, _, sh in steps[1:]} <= {IIR_DIGIT_BITS - IIR_SLICE_BITS, 2 * IIR_SLICE_BITS - IIR_DIGIT_BITS, IIR_SLICE_BITS}
    slice_max = [(1 << IIR_SLICE_BITS) - 1] * (slices - 1) + [1 << (top_bits - 1)]
    # |acc| after step k is at most the sum of the largest products of steps up to k, in units of weight k (plus the floor)
    bound = max(sum(-(-(digit_limit * slice_max[s]) >> (weights[k][0] - w)) for w, d, s in weights[:k + 1]) + 1
                for k in range(len(weights)))
    last = weights[-1][0]
    drop = last - (IIR_FRACTION - 1)
    assert last >= IIR_FRACTION and max(sh for _, _, sh in steps) <= drop, "the dropped bits must reach FRACTION"
    return slices, steps, bits(bound), drop


def wide_round(c, v, state_bits, schedule):
    """What multiply_lanes computes for coefficient c and state value v: (c * v + 2^(FRACTION-1)) >> FRACTION, step by step."""
    slices, steps, acc_bits, drop = schedule
    high, low = digits(c)
    top_bits = state_bits - IIR_SLICE_BITS * (slices - 1)
    unsigned = v & ((1 << state_bits) - 1)
    pieces = [(unsigned >> (IIR_SLICE_BITS * j)) & ((1 << IIR_SLICE_BITS) - 1) for j in range(slices - 1)]
    top = unsigned >> (IIR_SLICE_BITS * (slices - 1))
    pieces.append(top - (1 << top_bits) if top >> (top_bits - 1) else top)
    acc = 0
    dropped = 0
    for k, (d, s, shift) in enumerate(steps):
        if k:
            dropped = (dropped >> shift) | ((acc & ((1 << shift) - 1)) << (drop - shift))
            acc >>= shift
        acc += (high if d else low) * pieces[s]
        assert bits(acc) <= acc_bits
    last = IIR_DIGIT_BITS * steps[-1][0] + IIR_SLICE_BITS * steps[-1][1]
    return (acc << (last - IIR_FRACTION)) + ((dropped + 1) >> 1)


def check_schedule(state_bits, schedule, table):
    """The stepwise product equals the rounded exact product, also for the largest and smallest values."""
    import random
    rng = random.Random(0)
    top = 1 << (state_bits - 1)
    cases = [(c, v) for c in table for v in (-top, top - 1, 0, 1, -1, top >> 3)]
    cases += [(rng.choice(table), rng.randrange(-top, top)) for _ in range(20000)]
    for c, v in cases:
        want = (c * v + (1 << (IIR_FRACTION - 1))) >> IIR_FRACTION
        assert wide_round(c, v, state_bits, schedule) == want, f"stepwise product differs for {c} * {v}"


def iir_block():
    gain, d1, d2 = iir_coefficients()
    w = iir_widths()
    table = [(gain[s], d1[s], d2[s]) for s in range(SECTIONS)]
    pairs = [[digits(c) for c in row] for row in table]
    digit_limit = max(abs(v) for row in pairs for pair in row for v in pair)
    schedule = iir_schedule(w["state"], digit_limit)
    check_schedule(w["state"], schedule, [c for row in table for c in row])
    slices, steps, acc_bits, drop = schedule
    coeff_bits = max(bits(c) for row in table for c in row)
    high = ", ".join("{" + ", ".join(str(pair[0]) for pair in row) + "}" for row in pairs)
    low = ", ".join("{" + ", ".join(str(pair[1]) for pair in row) + "}" for row in pairs)
    last = IIR_DIGIT_BITS * steps[-1][0] + IIR_SLICE_BITS * steps[-1][1]
    lines = ["// ==== generated by PCFiles/dataset/filterFixed.py from IIR_coefficients.h: do not edit ====",
             "// Every section has numerator 1 2 1 and the last gain row is 1 (checked by the generator). Its coefficients",
             f"// are the gain, D1 = DEN[1] + 2 and D2 = 1 - DEN[2], each round(c * 2^{IIR_FRACTION}) and cut into two signed digits:",
             "// COEFF[section][gain, D1, D2] = COEFF_HIGH * 2^25 + COEFF_LOW.",
             f"constexpr int FRACTION = {IIR_FRACTION};   // fractional bits of the coefficients",
             f"constexpr int STATE_FRACTION = {IIR_STATE_FRACTION};   // fractional bits of the state",
             f"constexpr int STATE_BITS = {w['state']};   // widest of f, z1, z2 over all sections (worst case, |x| <= 32768)",
             f"constexpr int COEFF_BITS = {coeff_bits};   // widest coefficient",
             f"static const ap_int<{IIR_DIGIT_BITS}> COEFF_HIGH[{SECTIONS}][3] = {{{high}}};",
             f"static const ap_int<{IIR_DIGIT_BITS}> COEFF_LOW[{SECTIONS}][3] = {{{low}}};",
             f"// The {slices} slices of a state value times the 2 digits of a coefficient make {2 * slices} products (steps), added in order of",
             f"// rising weight 2^(25 digit + 17 slice) with acc = (acc >> STEP_SHIFT) + product; the bits shifted out are kept in",
             f"// DROPPED_BITS wide `dropped`. Rounded product = (acc << LAST_SHIFT) + ((dropped + 1) >> 1).",
             f"constexpr int SLICES = {slices};",
             f"constexpr int STEPS = {len(steps)};",
             f"constexpr int ACC_BITS = {acc_bits};   // widest partial sum",
             f"constexpr int DROPPED_BITS = {drop};",
             f"constexpr int LAST_SHIFT = {last - IIR_FRACTION};",
             f"static const int STEP_DIGIT[STEPS] = {{{', '.join(str(d) for d, _, _ in steps)}}};",
             f"static const int STEP_SLICE[STEPS] = {{{', '.join(str(sl) for _, sl, _ in steps)}}};",
             f"static const int STEP_SHIFT[STEPS] = {{{', '.join(str(sh) for _, _, sh in steps)}}};",
             "// ==== end generated ====\n"]
    return "\n".join(lines)


# ============================================================ GENERATOR
CORES = {"FIR_lowpass": fir_block, "IIR_lowpass": iir_block}


def rewrite(check_only):
    stale = []
    for core, block in CORES.items():
        path = HLS / core / f"{core}.cpp"
        text = path.read_text()
        if not GENERATED.search(text):
            raise ValueError(f"{path} has no generated block")
        new = GENERATED.sub(lambda _: block(), text, count=1)
        if new != text:
            stale.append(core)
            if not check_only:
                path.write_text(new)
    return stale


def main():
    check_only = "--check" in sys.argv
    stale = rewrite(check_only)
    print("FIR widths:", fir_widths())
    print("IIR widths:", iir_widths())
    if check_only:
        if stale:
            sys.exit(f"constants out of date in: {', '.join(stale)}")
        print("constants are current")
    else:
        print("rewrote constants in:", ", ".join(stale) if stale else "nothing (already current)")


if __name__ == "__main__":
    main()
