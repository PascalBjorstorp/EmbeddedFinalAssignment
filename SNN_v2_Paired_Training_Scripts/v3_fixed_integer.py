"""Independent integer replay for folded v3 FPGA-target SNNs (not RTL simulation)."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from v3_models import SNN, Separable

Q = 4096
BETA_Q = 32768


def _bounds(bits):
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def _check_bound(a, bits, name):
    lo, hi = _bounds(bits)
    if a.min() < lo or a.max() > hi:
        raise OverflowError(f'{name} exceeds {bits} signed bits')


def _clip(a, bits, stats, name):
    lo, hi = _bounds(bits)
    stats[name] = stats.get(name, 0) + int(np.count_nonzero((a < lo) | (a > hi)))
    return np.clip(a, lo, hi)


def _quant(t, scale, lo, hi, stats, name):
    f = t.detach().cpu().double().numpy()
    if not np.isfinite(f).all():
        raise ValueError(f'Nonfinite {name}')
    q = np.rint(f * scale)
    stats[name] = stats.get(name, 0) + int(np.count_nonzero((q < lo) | (q > hi)))
    return np.clip(q, lo, hi).astype(np.int64)


def round_even_divide(values, divisor):
    """Integer nearest ties to even, including negative values."""
    q, remainder = np.divmod(values, divisor)
    half = divisor // 2
    return q + ((remainder > half) | ((remainder == half) & ((q & 1) != 0)))


def _affine(x, layer, stats, *, input_frac12=False, output_bits=32):
    """Integer 1D affine: [batch,time,channels], left padding for convolutions."""
    w = _quant(layer.weight, Q, *_bounds(16), stats, 'weight_saturations')
    bias = (0 if layer.bias is None else
            _quant(layer.bias, Q, *_bounds(32), stats, 'bias_saturations'))
    if isinstance(layer, nn.Linear):
        dot = x @ w.T
    else:
        k, dilation, stride = layer.kernel_size[0], layer.dilation[0], layer.stride[0]
        history = (k - 1) * dilation
        xp = np.pad(x, ((0, 0), (history, 0), (0, 0))) if history else x
        taps = np.lib.stride_tricks.sliding_window_view(xp, history + 1, axis=1)
        taps = taps[:, ::stride, :, ::dilation]
        g = layer.groups
        fan = w.shape[1] * k
        if g == x.shape[-1] and g > 1:
            wg = w.reshape(g, w.shape[0] // g, k)
            dot = np.einsum('btgk,gmk->btgm', taps, wg, optimize=False)
            dot = dot.reshape(taps.shape[0], taps.shape[1], w.shape[0])
        else:
            ww = w.reshape(g, w.shape[0] // g, fan)
            tap = taps.reshape(taps.shape[0], taps.shape[1], g, fan)
            dot = np.concatenate([tap[:, :, i] @ ww[i].T for i in range(g)], axis=-1)
    _check_bound(dot, 48, 'affine accumulator')
    if input_frac12:
        dot = round_even_divide(dot, Q)
    return _clip(dot + bias, output_bits, stats,
                 'depthwise_saturations' if output_bits == 16 else 'drive_saturations')


def _lif(drive, neuron, stats, state_frac):
    beta, threshold = neuron.constants()
    beta = _quant(beta, BETA_Q, 0, BETA_Q, stats, 'beta_saturations')
    threshold = _quant(threshold, Q, *_bounds(16), stats, 'threshold_saturations')
    state = np.zeros_like(drive[:, 0])
    spikes = np.empty_like(drive)
    saturated = 0
    lo, hi = _bounds(16)
    state_to_q12 = 1 << (12-state_frac)
    leak_divisor = BETA_Q // state_to_q12
    for t, current in enumerate(drive.swapaxes(0, 1)):
        pre_q12 = round_even_divide(state * beta, leak_divisor) + current
        potential = (round_even_divide(pre_q12, state_to_q12)
                     if state_to_q12 != 1 else pre_q12)
        saturated += int(np.count_nonzero((potential < lo) | (potential > hi)))
        potential = np.clip(potential, lo, hi)
        fire = potential * state_to_q12 >= threshold
        spikes[:, t] = fire
        if neuron.reset == 'zero':
            state = np.where(fire, 0, potential)
        elif neuron.reset == 'subtract':
            post_q12 = potential * state_to_q12 - threshold * fire
            post = (round_even_divide(post_q12, state_to_q12)
                    if state_to_q12 != 1 else post_q12)
            saturated += int(np.count_nonzero((post < lo) | (post > hi)))
            state = np.clip(post, lo, hi)
        else:
            raise ValueError(f'Unsupported reset {neuron.reset!r}')
    stats['membrane_saturations'] = stats.get('membrane_saturations', 0) + saturated
    stats['membrane_updates'] = stats.get('membrane_updates', 0) + int(drive.size)
    return spikes


@torch.no_grad()
def integer_forward(model, encoded, *, return_stats=False, state_frac=12):
    """Replay folded eval model on exact binary windows; return NumPy float64 logits.

    Readout sums are present in the optional statistics for integer argmax.
    """
    if type(state_frac) is not int or not 1 <= state_frac <= 12:
        raise ValueError('state_frac must be an integer in [1, 12]')
    if model.training or any(not isinstance(n, nn.Identity) for n in model.norms):
        raise ValueError('Replay needs an eval-mode, BN-folded model.')
    if model.config['encoding'] != 'accumulator' or model.config['readout'] != 'integrator':
        raise ValueError('Replay supports accumulator encoding and integrator readout only.')
    if torch.is_tensor(encoded):
        encoded = encoded.detach().cpu().numpy()
    x = np.asarray(encoded)
    if x.ndim != 3 or x.shape[1:] != (model.steps, model.input_channels):
        raise ValueError('Unexpected encoded input shape')
    if not x.shape[0] or not np.all((x == 0) | (x == 1)):
        raise ValueError('Expected non-empty binary windows')
    x = x.astype(np.int64, copy=False)
    stats = {}
    for layer, neuron in zip(model.transforms, model.neurons):
        if neuron.recurrent is not None:
            raise ValueError('Recurrent neuron replay is not implemented')
        if isinstance(layer, Separable):
            depth = _affine(x, layer.depthwise, stats, output_bits=16)
            drive = _affine(depth, layer.pointwise, stats, input_frac12=True)
        elif isinstance(layer, (nn.Conv1d, nn.Linear)):
            drive = _affine(x, layer, stats)
        else:
            raise ValueError(f'Unsupported transform {type(layer).__name__}')
        x = _lif(drive, neuron, stats, state_frac)
    drive = _affine(x, model.output, stats)
    sums = drive.sum(axis=1, dtype=np.int64)
    _check_bound(sums, 48, 'readout accumulator')
    sums = _clip(sums, 32, stats, 'readout_saturations')
    stats['max_abs_readout_q12'] = int(np.abs(sums).max())
    # For any hidden spike pattern, each output's per-tick extrema are the
    # bias plus all negative or all positive weights, respectively.
    ow = _quant(model.output.weight, Q, *_bounds(16), {}, 'unused')
    ob = (0 if model.output.bias is None else
          _quant(model.output.bias, Q, *_bounds(32), {}, 'unused'))
    lo, hi = _bounds(32)
    lower = np.clip(np.minimum(ow, 0).sum(axis=1) + ob, lo, hi) * drive.shape[1]
    upper = np.clip(np.maximum(ow, 0).sum(axis=1) + ob, lo, hi) * drive.shape[1]
    stats['readout_lower_bound_q12'] = int(lower.min())
    stats['readout_upper_bound_q12'] = int(upper.max())
    stats['readout_int32_proven'] = bool(lower.min() >= lo and upper.max() <= hi)
    logits = sums.astype(np.float64) / (Q * drive.shape[1])
    if return_stats:
        stats['readout_sums_q12'] = sums
        return logits, stats
    return logits


def verify_checkpoint(model, dataset, batch_size=32, *, state_frac=12):
    """Aggregate integer confusion/results across the three original validation views."""
    from encoding import encode
    from v3_sweep import MODES, metrics

    by_mode = {}
    for mode in MODES:
        q12, y = dataset.load(mode, 'validation')
        totals = {}
        predictions = []
        for batch in torch.from_numpy(q12).split(batch_size):
            x = encode(batch, model.config['rate_scale'], model.config['steps_per_sample'])
            _, stats = integer_forward(model, x, return_stats=True, state_frac=state_frac)
            predictions.append(stats.pop('readout_sums_q12').argmax(axis=1))
            for k, v in stats.items():
                if k in ('weight_saturations', 'bias_saturations', 'beta_saturations',
                         'threshold_saturations', 'max_abs_readout_q12'):
                    totals[k] = max(totals.get(k, 0), v)
                elif k in ('readout_lower_bound_q12', 'readout_upper_bound_q12',
                           'readout_int32_proven'):
                    totals[k] = v
                else:
                    totals[k] = totals.get(k, 0) + v
        n = len(dataset.classes)
        cm = np.bincount(y * n + np.concatenate(predictions), minlength=n*n).reshape(n,n)
        by_mode[mode] = {**metrics(cm, dataset.classes), 'integer_counters': totals}
    fs = [r['macro_f1'] for r in by_mode.values()]
    return {'macro_f1': float(np.mean(fs)), 'worst_macro_f1': min(fs),
            'mean_accuracy': float(np.mean([r['accuracy'] for r in by_mode.values()])),
            'by_mode': by_mode}


def main():
    from dataset import Dataset
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--state-frac', type=int, choices=range(1,13), default=12)
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('Positive batch size required')
    d = Dataset(a.dataset)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    if ck['fingerprints'] != d.fingerprints:
        p.error('Checkpoint/export mismatch')
    model = SNN(ck['config'], ck['window_size'], ck['nn_rate_hz'], len(ck['classes']))
    model.load_state_dict(ck['state_dict'])
    print(json.dumps(verify_checkpoint(model.eval(), d, a.batch_size, state_frac=a.state_frac), indent=2))


if __name__ == '__main__':
    main()
