#!/usr/bin/env python3
"""Verify and export the direct CNN as a fixed-point HLS reference package.

Run from the repository root with the CNN training environment:
    python CNN_direct/direct_cnn_hls_export.py

The script evaluates only the fixed FIR validation recordings. It checks the
folded floating-point reference against PyTorch, sweeps fixed-point formats,
and exports constants and validation vectors only when the selected format
meets the requested prediction agreement without saturation or overflow.
"""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

import cnn_mlp as base
from Data_extraction import CLASSES, DATA_PATH, load_data


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results" / "pytorch" / "oas_squared_magnitude" / base.CHANNEL_MODE
DEFAULT_CHECKPOINT = RESULTS / "imu_cnn.pt"
DEFAULT_PREPROCESSING = RESULTS / "preprocessing.npz"
DEFAULT_OUTPUT = ROOT / ".build" / "direct_cnn_hls"
Q12_SCALE = 4096
NORM_FRACTION_BITS = 24
NORM_COEFFICIENT_BITS = 32
ACCUMULATOR_BITS = 56
MAGNITUDE_FEATURES = "squared_sum_of_standardized_axes"
CLASS_NAMES = tuple(name for name, _ in sorted(CLASSES.items(), key=lambda item: item[1]))


@dataclass(frozen=True)
class FixedFormat:
    bits: int
    integer_bits: int

    @property
    def fraction_bits(self):
        return self.bits - self.integer_bits

    @property
    def label(self):
        return f"{self.bits}:{self.integer_bits}"


def parse_formats(values, option, maximum_bits):
    formats = []
    for value in values:
        try:
            bits, integer_bits = (int(part) for part in value.split(":"))
        except (TypeError, ValueError):
            raise ValueError(f"{option} entries must use BITS:INTEGER_BITS, got {value!r}.") from None
        if not 2 <= bits <= maximum_bits or not 1 <= integer_bits < bits:
            raise ValueError(f"Invalid {option} format {value!r}; expected 2..{maximum_bits} bits and 1..BITS-1 integer bits.")
        formats.append(FixedFormat(bits, integer_bits))
    if not formats:
        raise ValueError(f"Provide at least one {option} format.")
    if len(set(formats)) != len(formats):
        raise ValueError(f"{option} formats must be unique.")
    return formats


def round_shift(values, shift):
    """Signed round-to-nearest, ties away from zero, then arithmetic shift."""
    values = np.asarray(values, dtype=np.int64)
    if shift < 0:
        return values << -shift
    if shift == 0:
        return values
    magnitude = (np.abs(values) + (1 << (shift - 1))) >> shift
    return np.where(values < 0, -magnitude, magnitude)


def signed_limits(bits):
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def quantize_signed(values, bits, fraction_bits):
    low, high = signed_limits(bits)
    scaled = np.rint(np.asarray(values, dtype=np.float64) * (1 << fraction_bits))
    saturations = int(np.count_nonzero((scaled < low) | (scaled > high)))
    quantized = np.clip(scaled, low, high).astype(np.int64)
    return quantized, saturations


def load_validation(checkpoint_path, preprocessing_path, dataset_path):
    if base.CHANNEL_MODE != "all":
        raise ValueError("The direct CNN HLS exporter currently requires CHANNEL_MODE='all'.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("magnitude_features") != MAGNITUDE_FEATURES:
        raise ValueError("Checkpoint is not marked as using squared magnitudes. Retrain with the current cnn_mlp.py first.")
    if checkpoint.get("num_channels") != 6 or tuple(checkpoint.get("class_names", ())) != CLASS_NAMES:
        raise ValueError("Checkpoint channel count or class ordering is incompatible with the HLS exporter.")

    with np.load(preprocessing_path, allow_pickle=False) as data:
        if str(data["magnitude_features"].item()) != MAGNITUDE_FEATURES:
            raise ValueError("Preprocessing file does not describe the squared-magnitude input transform.")
        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)
        channels = tuple(data["channels"].tolist())
    if (mean.shape != (6,) or std.shape != (6,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError("Expected six finite channel means and positive standard deviations.")
    if channels != tuple(range(6)):
        raise ValueError(f"Expected AX, AY, AZ, GX, GY, GZ channel order, got {channels}.")

    recordings, labels, metadata = load_data(
        mode=base.TRAINING_MODE, split=None, return_metadata=True, dataset_path=dataset_path)
    labels = np.asarray(labels, dtype=np.int32)
    _, validation_indices, _ = base.fixed_source_split(labels, metadata)
    validation_indices = validation_indices[
        metadata["preprocessing_modes"][validation_indices] == base.VALIDATION_MODE]
    if not len(validation_indices):
        raise ValueError("The fixed FIR validation split is empty.")
    windows, targets = base.make_dataset(recordings, labels, validation_indices)
    raw_q12_float = windows.astype(np.float64) * Q12_SCALE
    raw_q12 = np.rint(raw_q12_float)
    if np.max(np.abs(raw_q12_float - raw_q12)) > 1e-3:
        raise ValueError("Dataset windows cannot be represented as exact signed Q12 inputs.")
    if np.any(raw_q12 < -32768) or np.any(raw_q12 > 32767):
        raise ValueError("Dataset Q12 input is outside signed int16 range.")
    raw_q12 = raw_q12.astype(np.int16)

    model = base.IMUCNN(6, len(CLASS_NAMES))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    standardized = ((raw_q12.astype(np.float32) / Q12_SCALE) - mean) / std
    model_input = torch.from_numpy(np.ascontiguousarray(standardized.transpose(0, 2, 1)))
    with torch.no_grad():
        torch_logits = model(model_input).cpu().numpy().astype(np.float32)
    return mean, std, raw_q12, targets, standardized, model, torch_logits


def fold_conv_batch_norm(conv, batch_norm):
    weight = conv.weight.detach().cpu().numpy().astype(np.float64)
    bias = (np.zeros(conv.out_channels, dtype=np.float64) if conv.bias is None
            else conv.bias.detach().cpu().numpy().astype(np.float64))
    gamma = batch_norm.weight.detach().cpu().numpy().astype(np.float64)
    beta = batch_norm.bias.detach().cpu().numpy().astype(np.float64)
    running_mean = batch_norm.running_mean.detach().cpu().numpy().astype(np.float64)
    running_var = batch_norm.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(running_var + batch_norm.eps)
    folded_weight = (weight * scale[:, None, None]).astype(np.float32)
    folded_bias = (beta + (bias - running_mean) * scale).astype(np.float32)
    return folded_weight, folded_bias


def extract_folded_parameters(model):
    expected = (
        (model.features[0], model.features[1], 8, 32, 15, 2),
        (model.features[4], model.features[5], 32, 16, 7, 2),
    )
    folded = []
    for conv, batch_norm, in_channels, out_channels, kernel, padding in expected:
        if (conv.in_channels != in_channels or conv.out_channels != out_channels
                or conv.kernel_size != (kernel,) or conv.padding != (padding,)
                or conv.stride != (1,) or batch_norm.num_features != out_channels):
            raise ValueError("CNN convolution/BatchNorm architecture differs from the HLS exporter contract.")
        folded.append(fold_conv_batch_norm(conv, batch_norm))
    if (model.features[3].kernel_size != 2 or model.features[3].stride != 2
            or model.features[7].kernel_size != 2 or model.features[7].stride != 2
            or model.features[8].output_size != 8
            or model.classifier.in_features != 128
            or model.classifier.out_features != len(CLASS_NAMES)):
        raise ValueError("CNN pooling or classifier architecture differs from the HLS exporter contract.")
    dense_weight = model.classifier.weight.detach().cpu().numpy().astype(np.float32)
    dense_bias = model.classifier.bias.detach().cpu().numpy().astype(np.float32)
    return (*folded[0], *folded[1], dense_weight, dense_bias)


def append_squared_magnitude_numpy(inputs):
    parts = [inputs]
    parts.extend((
        np.square(inputs[:, :3]).sum(axis=1, keepdims=True),
        np.square(inputs[:, 3:6]).sum(axis=1, keepdims=True),
    ))
    return np.concatenate(parts, axis=1).astype(np.float32)


def conv_float(inputs, weight, bias, padding):
    padded = np.pad(inputs, ((0, 0), (0, 0), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[2], axis=2)
    return (np.einsum("nclk,ock->nol", windows, weight, optimize=True)
            + bias[None, :, None]).astype(np.float32)


def max_pool2(inputs):
    output_length = inputs.shape[2] // 2
    return inputs[:, :, :2 * output_length].reshape(
        inputs.shape[0], inputs.shape[1], output_length, 2).max(axis=3)


def adaptive_average_pool(inputs, output_size):
    length = inputs.shape[2]
    outputs = []
    for index in range(output_size):
        start = (index * length) // output_size
        end = ((index + 1) * length + output_size - 1) // output_size
        outputs.append(inputs[:, :, start:end].mean(axis=2))
    return np.stack(outputs, axis=2)


def float_reference(inputs, parameters):
    conv1_weight, conv1_bias, conv2_weight, conv2_bias, dense_weight, dense_bias = parameters
    values = append_squared_magnitude_numpy(inputs.transpose(0, 2, 1))
    values = np.maximum(conv_float(values, conv1_weight, conv1_bias, 2), 0)
    values = max_pool2(values)
    values = np.maximum(conv_float(values, conv2_weight, conv2_bias, 2), 0)
    values = max_pool2(values)
    values = adaptive_average_pool(values, 8).reshape(len(values), -1)
    return (values @ dense_weight.T + dense_bias).astype(np.float32)


def standardise_fixed(raw_q12, mean, std, activation_format, norm_fraction_bits):
    activation_fraction_bits = activation_format.fraction_bits
    if norm_fraction_bits <= activation_fraction_bits:
        raise ValueError("Normalization coefficient precision must exceed activation fractional precision.")
    scale = 1.0 / (Q12_SCALE * std.astype(np.float64))
    offset = -mean.astype(np.float64) / std.astype(np.float64)
    scale_unclipped = np.rint(scale * (1 << norm_fraction_bits))
    offset_unclipped = np.rint(offset * (1 << norm_fraction_bits))
    coefficient_low, coefficient_high = signed_limits(NORM_COEFFICIENT_BITS)
    coefficient_saturations = int(
        np.count_nonzero((scale_unclipped < coefficient_low) | (scale_unclipped > coefficient_high))
        + np.count_nonzero((offset_unclipped < coefficient_low) | (offset_unclipped > coefficient_high)))
    scale_q = np.clip(scale_unclipped, coefficient_low, coefficient_high).astype(np.int64)
    offset_q = np.clip(offset_unclipped, coefficient_low, coefficient_high).astype(np.int64)
    raw = raw_q12.astype(np.int64).transpose(0, 2, 1)
    standardized = round_shift(
        raw * scale_q[None, :, None] + offset_q[None, :, None],
        norm_fraction_bits - activation_fraction_bits,
    )
    low, high = signed_limits(activation_format.bits)
    axis_saturation = int(np.count_nonzero((standardized < low) | (standardized > high)))
    standardized = np.clip(standardized, low, high)
    accel_squared = np.square(standardized[:, :3]).sum(axis=1, keepdims=True)
    gyro_squared = np.square(standardized[:, 3:6]).sum(axis=1, keepdims=True)
    accel_q = round_shift(accel_squared, activation_fraction_bits)
    gyro_q = round_shift(gyro_squared, activation_fraction_bits)
    magnitude = np.concatenate((accel_q, gyro_q), axis=1)
    magnitude_saturation = int(np.count_nonzero((magnitude < low) | (magnitude > high)))
    magnitude = np.clip(magnitude, low, high)
    return (np.concatenate((standardized, magnitude), axis=1).astype(np.int64),
            scale_q, offset_q, {
                "normalization_coefficients": coefficient_saturations,
                "standardized_axes": axis_saturation,
                "squared_magnitudes": magnitude_saturation,
            })


def quantize_layer(weight, bias, activation_format, weight_format):
    q_weight, weight_saturation = quantize_signed(
        weight, weight_format.bits, weight_format.fraction_bits)
    bias_scale = 1 << (activation_format.fraction_bits + weight_format.fraction_bits)
    scaled_bias = np.rint(bias.astype(np.float64) * bias_scale)
    low, high = signed_limits(ACCUMULATOR_BITS)
    bias_saturation = int(np.count_nonzero((scaled_bias < low) | (scaled_bias > high)))
    q_bias = np.clip(scaled_bias, low, high).astype(np.int64)
    return q_weight, q_bias, weight_saturation, bias_saturation


def accumulator_overflows(values):
    low, high = signed_limits(ACCUMULATOR_BITS)
    return int(np.count_nonzero((values < low) | (values > high)))


def required_accumulator_bits(weight, bias, activation_bits):
    """Bound each layer's MAC sum over every representable signed activation."""
    max_activation_magnitude = 1 << (activation_bits - 1)
    reduction_axes = tuple(range(1, weight.ndim))
    absolute_weight_sums = np.abs(weight.astype(np.int64)).sum(axis=reduction_axes)
    absolute_bounds = (
        absolute_weight_sums * max_activation_magnitude
        + np.abs(bias.astype(np.int64))
    )
    max_bound = int(np.max(absolute_bounds))
    return max(2, max_bound.bit_length() + 1)


def requantize_activation(accumulator, weight_format, activation_format):
    values = round_shift(accumulator, weight_format.fraction_bits)
    values = np.maximum(values, 0)
    _, high = signed_limits(activation_format.bits)
    saturations = int(np.count_nonzero(values > high))
    return np.minimum(values, high).astype(np.int64), saturations


def conv_fixed(inputs, weight, bias, padding):
    padded = np.pad(inputs, ((0, 0), (0, 0), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[2], axis=2)
    accumulator = np.einsum(
        "nclk,ock->nol", windows, weight, dtype=np.int64, optimize=True)
    accumulator += bias[None, :, None]
    return accumulator


def dense_fixed(inputs, weight, bias):
    return np.einsum("ni,oi->no", inputs, weight, dtype=np.int64, optimize=True) + bias[None, :]


def adaptive_average_pool_fixed(inputs, output_size):
    length = inputs.shape[2]
    outputs = []
    for index in range(output_size):
        start = (index * length) // output_size
        end = ((index + 1) * length + output_size - 1) // output_size
        total = inputs[:, :, start:end].sum(axis=2)
        outputs.append((total + (end - start) // 2) // (end - start))
    return np.stack(outputs, axis=2).astype(np.int64)


def run_fixed_candidate(raw_q12, mean, std, parameters, activation_format, weight_format, norm_fraction_bits):
    activation_fraction_bits = activation_format.fraction_bits
    conv1_weight, conv1_bias, conv2_weight, conv2_bias, dense_weight, dense_bias = parameters
    q_input, scale_q, offset_q, saturations = standardise_fixed(
        raw_q12, mean, std, activation_format, norm_fraction_bits)
    layers = []
    for weight, bias in (
        (conv1_weight, conv1_bias),
        (conv2_weight, conv2_bias),
        (dense_weight, dense_bias),
    ):
        layers.append(quantize_layer(weight, bias, activation_format, weight_format))
    (q_conv1_weight, q_conv1_bias, conv1_weight_sat, conv1_bias_sat), \
        (q_conv2_weight, q_conv2_bias, conv2_weight_sat, conv2_bias_sat), \
        (q_dense_weight, q_dense_bias, dense_weight_sat, dense_bias_sat) = layers
    layer_accumulator_bits = {
        "conv1": required_accumulator_bits(q_conv1_weight, q_conv1_bias, activation_format.bits),
        "conv2": required_accumulator_bits(q_conv2_weight, q_conv2_bias, activation_format.bits),
        "dense": required_accumulator_bits(q_dense_weight, q_dense_bias, activation_format.bits),
    }

    counts = {
        **saturations,
        "conv1_weight_saturations": conv1_weight_sat,
        "conv2_weight_saturations": conv2_weight_sat,
        "dense_weight_saturations": dense_weight_sat,
        "conv1_bias_saturations": conv1_bias_sat,
        "conv2_bias_saturations": conv2_bias_sat,
        "dense_bias_saturations": dense_bias_sat,
        "conv1_accumulator_overflows": 0,
        "conv2_accumulator_overflows": 0,
        "dense_accumulator_overflows": 0,
        "conv1_activation_saturations": 0,
        "conv2_activation_saturations": 0,
    }

    def activate(accumulator, layer):
        counts[f"{layer}_accumulator_overflows"] += accumulator_overflows(accumulator)
        values, clipped = requantize_activation(accumulator, weight_format, activation_format)
        counts[f"{layer}_activation_saturations"] += clipped
        return values

    h1 = activate(conv_fixed(q_input, q_conv1_weight, q_conv1_bias, 2), "conv1")
    h1 = max_pool2(h1)
    h2 = activate(conv_fixed(h1, q_conv2_weight, q_conv2_bias, 2), "conv2")
    h2 = max_pool2(h2)
    pooled = adaptive_average_pool_fixed(h2, 8).reshape(len(h2), -1)
    logits_acc = dense_fixed(pooled, q_dense_weight, q_dense_bias)
    counts["dense_accumulator_overflows"] = accumulator_overflows(logits_acc)
    logits = logits_acc.astype(np.float64) / (
        1 << (activation_fraction_bits + weight_format.fraction_bits))
    predictions = logits_acc.argmax(axis=1)
    overflow_free = sum(value for key, value in counts.items()
                        if key.endswith("_accumulator_overflows")) == 0
    no_saturation = sum(value for key, value in counts.items()
                        if not key.endswith("_accumulator_overflows")) == 0
    return {
        "predictions": predictions,
        "logits": logits,
        "counts": counts,
        "overflow_free": overflow_free,
        "no_saturation": no_saturation,
        "scale_q": scale_q,
        "offset_q": offset_q,
        "quantized": {
            "conv1_weight": q_conv1_weight,
            "conv1_bias": q_conv1_bias,
            "conv2_weight": q_conv2_weight,
            "conv2_bias": q_conv2_bias,
            "dense_weight": q_dense_weight,
            "dense_bias": q_dense_bias,
        },
        "layer_accumulator_bits": layer_accumulator_bits,
    }


def c_array(values):
    values = np.asarray(values)
    if values.ndim == 1:
        return "{" + ", ".join(str(int(value)) for value in values) + "}"
    return "{\n" + ",\n".join("    " + c_array(row) for row in values) + "\n}"


def write_constants(output_path, result, activation_format, weight_format, norm_fraction_bits):
    quantized = result["quantized"]
    header = f"""// Generated by CNN_direct/direct_cnn_hls_export.py; do not edit.
#pragma once
#include <ap_int.h>

#define DIRECT_INPUT_SAMPLES 147
#define DIRECT_SENSOR_CHANNELS 6
#define DIRECT_MODEL_INPUT_CHANNELS 8
#define DIRECT_CLASSES {len(CLASS_NAMES)}
#define DIRECT_INPUT_FRACTION_BITS 12
#define DIRECT_NORMALIZATION_COEFFICIENT_BITS {NORM_COEFFICIENT_BITS}
#define DIRECT_ACTIVATION_BITS {activation_format.bits}
#define DIRECT_ACTIVATION_INTEGER_BITS {activation_format.integer_bits}
#define DIRECT_ACTIVATION_FRACTION_BITS {activation_format.fraction_bits}
#define DIRECT_WEIGHT_BITS {weight_format.bits}
#define DIRECT_WEIGHT_INTEGER_BITS {weight_format.integer_bits}
#define DIRECT_WEIGHT_FRACTION_BITS {weight_format.fraction_bits}
#define DIRECT_NORMALIZATION_FRACTION_BITS {norm_fraction_bits}
#define DIRECT_ACCUMULATOR_BITS {ACCUMULATOR_BITS}
#define DIRECT_CONV1_ACCUMULATOR_BITS {result["layer_accumulator_bits"]["conv1"]}
#define DIRECT_CONV2_ACCUMULATOR_BITS {result["layer_accumulator_bits"]["conv2"]}
#define DIRECT_DENSE_ACCUMULATOR_BITS {result["layer_accumulator_bits"]["dense"]}

// Inputs are Q12 AX, AY, AZ, GX, GY, GZ. Standardize each axis first,
// using round_shift(raw * scale + offset, NORM_FRAC - ACTIVATION_FRAC),
// then append accel and gyro sums of squares in that order.
static const ap_int<{NORM_COEFFICIENT_BITS}> DIRECT_INPUT_SCALE_Q[6] = {c_array(result["scale_q"])};
static const ap_int<{NORM_COEFFICIENT_BITS}> DIRECT_INPUT_OFFSET_Q[6] = {c_array(result["offset_q"])};
static const ap_int<{weight_format.bits}> DIRECT_CONV1_WEIGHT[32][8][15] =
{c_array(quantized["conv1_weight"])};
static const ap_int<{ACCUMULATOR_BITS}> DIRECT_CONV1_BIAS[32] =
{c_array(quantized["conv1_bias"])};
static const ap_int<{weight_format.bits}> DIRECT_CONV2_WEIGHT[16][32][7] =
{c_array(quantized["conv2_weight"])};
static const ap_int<{ACCUMULATOR_BITS}> DIRECT_CONV2_BIAS[16] =
{c_array(quantized["conv2_bias"])};
static const ap_int<{weight_format.bits}> DIRECT_DENSE_WEIGHT[5][128] =
{c_array(quantized["dense_weight"])};
static const ap_int<{ACCUMULATOR_BITS}> DIRECT_DENSE_BIAS[5] =
{c_array(quantized["dense_bias"])};
// Class IDs: 0 idle, 1 square, 2 triangle, 3 circle, 4 stroke.
"""
    output_path.write_text(header, encoding="utf-8")


def write_vectors(output_dir, raw_q12, labels, float_predictions, fixed_result):
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed_predictions = fixed_result["predictions"].astype(np.int32)
    np.savez_compressed(
        output_dir / "validation_vectors.npz",
        input_q12=raw_q12,
        labels=labels.astype(np.int32),
        float_predictions=float_predictions.astype(np.int32),
        fixed_predictions=fixed_predictions,
        fixed_logits=fixed_result["logits"],
    )
    np.savetxt(output_dir / "validation_input_q12.txt",
               raw_q12.reshape(len(raw_q12), -1), fmt="%d")
    np.savetxt(output_dir / "validation_expected_fixed.txt",
               fixed_predictions, fmt="%d")
    np.savetxt(output_dir / "validation_labels.txt", labels, fmt="%d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--preprocessing", type=Path, default=DEFAULT_PREPROCESSING)
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--activation-formats", nargs="+",
                        default=[
                            "16:6", "16:4", "18:5", "20:6",
                            "24:8", "24:9", "24:10", "24:11", "24:12",
                        ],
                        help="Candidate BITS:INTEGER_BITS formats, e.g. 16:4.")
    parser.add_argument("--weight-formats", nargs="+",
                        default=["8:2", "12:3", "16:4", "18:4"],
                        help="Candidate signed weight BITS:INTEGER_BITS formats.")
    parser.add_argument("--min-agreement", type=float, default=1.0,
                        help="Required fixed-vs-PyTorch validation prediction agreement (0..1).")
    parser.add_argument("--norm-fraction-bits", type=int, default=NORM_FRACTION_BITS)
    parser.add_argument("--float-reference-tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    if not 0 < args.min_agreement <= 1:
        parser.error("--min-agreement must be in (0, 1].")
    if args.norm_fraction_bits < 1:
        parser.error("--norm-fraction-bits must be positive.")
    if args.norm_fraction_bits >= NORM_COEFFICIENT_BITS:
        parser.error(f"--norm-fraction-bits must be less than {NORM_COEFFICIENT_BITS}.")
    try:
        activation_formats = parse_formats(args.activation_formats, "--activation-formats", 24)
        weight_formats = parse_formats(args.weight_formats, "--weight-formats", 18)
    except ValueError as exc:
        parser.error(str(exc))
    for path in (args.checkpoint, args.preprocessing, args.dataset):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    mean, std, raw_q12, labels, standardized, model, torch_logits = load_validation(
        args.checkpoint, args.preprocessing, args.dataset)
    parameters = extract_folded_parameters(model)
    numpy_logits = float_reference(standardized, parameters)
    float_error = float(np.max(np.abs(numpy_logits - torch_logits)))
    float_agreement = float(np.mean(numpy_logits.argmax(axis=1) == torch_logits.argmax(axis=1)))
    if float_error > args.float_reference_tolerance or float_agreement != 1.0:
        raise RuntimeError(
            f"Folded float reference differs from PyTorch: max logit error={float_error:.6g}, "
            f"prediction agreement={float_agreement:.2%}.")
    print(f"Folded float reference: max logit error {float_error:.6g}; predictions match PyTorch.")

    rows = []
    candidate_results = []
    float_predictions = torch_logits.argmax(axis=1)
    for activation_format in activation_formats:
        if activation_format.fraction_bits >= args.norm_fraction_bits:
            parser.error(f"Normalization fractional bits must exceed {activation_format.label}'s fractional bits.")
        for weight_format in weight_formats:
            result = run_fixed_candidate(
                raw_q12, mean, std, parameters, activation_format, weight_format,
                args.norm_fraction_bits)
            agreement = float(np.mean(result["predictions"] == float_predictions))
            fixed_accuracy = float(np.mean(result["predictions"] == labels))
            torch_accuracy = float(np.mean(float_predictions == labels))
            row = {
                "activation_format": activation_format.label,
                "weight_format": weight_format.label,
                "validation_windows": len(labels),
                "pytorch_accuracy": torch_accuracy,
                "fixed_accuracy": fixed_accuracy,
                "prediction_agreement": agreement,
                "max_abs_logit_error": float(np.max(np.abs(result["logits"] - torch_logits))),
                "standardized_axis_saturations": result["counts"]["standardized_axes"],
                "squared_magnitude_saturations": result["counts"]["squared_magnitudes"],
                "conv1_weight_saturations": result["counts"]["conv1_weight_saturations"],
                "conv2_weight_saturations": result["counts"]["conv2_weight_saturations"],
                "dense_weight_saturations": result["counts"]["dense_weight_saturations"],
                "conv1_bias_saturations": result["counts"]["conv1_bias_saturations"],
                "conv2_bias_saturations": result["counts"]["conv2_bias_saturations"],
                "dense_bias_saturations": result["counts"]["dense_bias_saturations"],
                "conv1_activation_saturations": result["counts"]["conv1_activation_saturations"],
                "conv2_activation_saturations": result["counts"]["conv2_activation_saturations"],
                "conv1_accumulator_overflows": result["counts"]["conv1_accumulator_overflows"],
                "conv2_accumulator_overflows": result["counts"]["conv2_accumulator_overflows"],
                "dense_accumulator_overflows": result["counts"]["dense_accumulator_overflows"],
            }
            row["passes_numeric_checks"] = (
                result["no_saturation"] and result["overflow_free"]
                and agreement >= args.min_agreement)
            rows.append(row)
            candidate_results.append((row, result, activation_format, weight_format))
            saturation_summary = ", ".join(
                f"{key}={value}" for key, value in result["counts"].items()
                if not key.endswith("_accumulator_overflows") and value
            ) or "none"
            print(f"A={activation_format.label} W={weight_format.label}: "
                  f"agreement={agreement:.2%}, fixed accuracy={fixed_accuracy:.2%}, "
                  f"saturations={sum(value for key, value in result['counts'].items() if not key.endswith('_accumulator_overflows'))}, "
                  f"accumulator overflows={sum(value for key, value in result['counts'].items() if key.endswith('_accumulator_overflows'))}; "
                  f"saturation sources: {saturation_summary}")

    args.output.mkdir(parents=True, exist_ok=True)
    sweep_path = args.output / "fixedpoint_sweep.csv"
    with sweep_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    eligible = [item for item in candidate_results if item[0]["passes_numeric_checks"]]
    if not eligible:
        raise RuntimeError(
            f"No format met agreement >= {args.min_agreement:.2%} with zero saturation/overflow. "
            f"Review {sweep_path}, then add candidate formats or explicitly lower --min-agreement.")
    selected_row, selected, activation_format, weight_format = min(
        eligible, key=lambda item: (
            item[2].bits * item[3].bits, item[2].bits, item[3].bits,
            -item[2].fraction_bits, -item[3].fraction_bits))
    write_constants(args.output / "direct_cnn_constants.h", selected,
                    activation_format, weight_format, args.norm_fraction_bits)
    write_vectors(args.output, raw_q12, labels, float_predictions, selected)
    metadata = {
        "checkpoint": str(args.checkpoint.resolve()),
        "preprocessing": str(args.preprocessing.resolve()),
        "dataset": str(args.dataset.resolve()),
        "validation_mode": base.VALIDATION_MODE,
        "validation_windows": len(labels),
        "class_names": CLASS_NAMES,
        "input_q_format": "signed Q12 int16, AX AY AZ GX GY GZ",
        "input_feature_order": "standardized axes, accel squared magnitude, gyro squared magnitude",
        "activation_format": activation_format.label,
        "weight_format": weight_format.label,
        "normalization_fraction_bits": args.norm_fraction_bits,
        "accumulator_bits": ACCUMULATOR_BITS,
        "layer_accumulator_bits": selected["layer_accumulator_bits"],
        "rounding": "runtime shifts: nearest ties away from zero; stored parameters: np.rint ties to even",
        "float_folded_max_logit_error": float_error,
        "float_folded_prediction_agreement": float_agreement,
        "selected_fixedpoint": selected_row,
    }
    (args.output / "export_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Selected A={activation_format.label}, W={weight_format.label}; "
          f"validation agreement={selected_row['prediction_agreement']:.2%}.")
    print(f"Exported constants and validation vectors to {args.output}")


if __name__ == "__main__":
    main()
