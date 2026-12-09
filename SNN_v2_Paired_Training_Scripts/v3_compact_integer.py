"""Independent integer validation of the compact V3 encoding experiment.

This is a numerical FPGA-target simulation, not an HLS or board result.
"""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from torch import nn

from dataset import Dataset
from encoding import encode
from v3_models import SNN, Separable, fold_batch_norm
from v3_fixed_integer import Q, _affine, _check_bound, _clip, _lif
from v3_sweep import MODES, metrics

STATE_FRAC = 8


@torch.no_grad()
def integer_forward(model, encoded):
    """Return exact Q12 score sums, hidden spike traces, and saturation counts.

    Input is binary for accumulator encoding and signed Q12 current codes
    (already repeated over each sample's ticks) for direct encoding.
    """
    if model.training or any(not isinstance(n, nn.Identity) for n in model.norms):
        raise ValueError("An eval-mode BN-folded model is required.")
    encoding = model.config["encoding"]
    if encoding not in ("accumulator", "direct") or model.config["readout"] != "integrator":
        raise ValueError("Expected accumulator/direct encoding and integrator readout.")
    x = encoded.detach().cpu().numpy() if torch.is_tensor(encoded) else np.asarray(encoded)
    if x.ndim != 3 or x.shape[1:] != (model.steps, model.input_channels) or not x.shape[0]:
        raise ValueError("Unexpected encoded input shape.")
    direct = encoding == "direct"
    if direct:
        if x.dtype.kind != "i":
            raise ValueError("Direct input must use signed integer Q12 codes.")
        _check_bound(x, 16, "direct input")
    elif not np.all((x == 0) | (x == 1)):
        raise ValueError("Expected binary accumulator input.")
    x = x.astype(np.int64, copy=False)
    hidden, stats = [], {}
    for i, (layer, neuron) in enumerate(zip(model.transforms, model.neurons)):
        if neuron.recurrent is not None:
            raise ValueError("Recurrent hidden layers are unsupported.")
        wide = direct and i == 0
        if isinstance(layer, Separable):
            depth = _affine(x, layer.depthwise, stats, input_frac12=wide, output_bits=16)
            drive = _affine(depth, layer.pointwise, stats, input_frac12=True)
        elif isinstance(layer, (nn.Conv1d, nn.Linear)):
            drive = _affine(x, layer, stats, input_frac12=wide)
        else:
            raise ValueError(f"Unsupported transform {type(layer).__name__}.")
        x = _lif(drive, neuron, stats, STATE_FRAC)
        hidden.append(x.astype(bool))
    sums = _affine(x, model.output, stats).sum(axis=1, dtype=np.int64)
    _check_bound(sums, 48, "readout accumulator")
    return _clip(sums, 32, stats, "readout_saturations"), hidden, stats


@torch.no_grad()
def replay(model, dataset, batch_size=32, *, compare_float=True):
    """Validate every real window in all modes; retain paired per-window predictions."""
    if batch_size < 1:
        raise ValueError("Positive batch size required.")
    out = {}
    direct = model.config["encoding"] == "direct"
    steps = model.config["steps_per_sample"]
    device = next(model.parameters()).device
    for mode in MODES:
        q12, y = dataset.load(mode, "validation")
        predictions, float_predictions, counters = [], [], {}
        spike_counts = np.zeros(len(model.specs), dtype=np.int64)
        opportunities = np.zeros(len(model.specs), dtype=np.int64)
        input_spikes, input_opportunities = 0, 0
        for batch in torch.from_numpy(q12).split(batch_size):
            x = batch.repeat_interleave(steps, dim=1) if direct else encode(
                batch, model.config["rate_scale"], steps
            )
            scores, hidden, stats = integer_forward(model, x)
            predictions.extend(scores.argmax(axis=1).tolist())
            if compare_float:
                xf = x.to(device=device, dtype=torch.float32)
                if direct:
                    xf = xf / Q
                logits, _ = model(xf)
                float_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            for key, value in stats.items():
                if key in {"weight_saturations", "bias_saturations", "threshold_saturations",
                           "beta_saturations"}:
                    counters[key] = max(counters.get(key, 0), value)
                else:
                    counters[key] = counters.get(key, 0) + value
            spike_counts += [np.count_nonzero(h) for h in hidden]
            opportunities += [h.size for h in hidden]
            if not direct:
                input_spikes += int(torch.count_nonzero(x))
                input_opportunities += x.numel()
        n = len(dataset.classes)
        confusion = lambda p: np.bincount(y * n + np.asarray(p), minlength=n*n).reshape(n, n)
        row = {
            **metrics(confusion(predictions), dataset.classes),
            "predictions": predictions, "labels": y.tolist(),
            "hidden_spike_rates": (spike_counts / opportunities).tolist(),
            "hidden_spikes_per_window": (spike_counts / len(y)).tolist(),
            "input_spike_rate": input_spikes / input_opportunities if input_opportunities else None,
            "counters": counters,
        }
        if compare_float:
            row["float"] = {**metrics(confusion(float_predictions), dataset.classes),
                            "predictions": float_predictions}
            row["argmax_disagreements"] = int(np.sum(np.asarray(predictions) != float_predictions))
        out[mode] = row
    result = {
        "accuracy": statistics.mean(v["accuracy"] for v in out.values()),
        "fir_iir_accuracy": statistics.mean(out[k]["accuracy"] for k in ("FIR", "IIR")),
        "macro_f1": statistics.mean(v["macro_f1"] for v in out.values()),
        "worst_macro_f1": min(v["macro_f1"] for v in out.values()),
        "by_mode": out,
    }
    if compare_float:
        result["float_accuracy"] = statistics.mean(v["float"]["accuracy"] for v in out.values())
        result["float_fir_iir_accuracy"] = statistics.mean(
            out[k]["float"]["accuracy"] for k in ("FIR", "IIR")
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    d = Dataset(args.dataset)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck.get("fingerprints") != d.fingerprints:
        parser.error("Checkpoint and dataset fingerprints differ.")
    model = SNN(ck["config"], d.window_size, d.rate, len(d.classes))
    model.load_state_dict(ck["state_dict"])
    result = replay(fold_batch_norm(model.eval()), d, args.batch_size)
    data = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
