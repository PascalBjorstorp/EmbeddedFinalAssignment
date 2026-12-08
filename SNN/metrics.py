"""Classification, spike measurements and explicitly theoretical hardware costs."""
import math

import numpy as np
import torch
from torch.nn import functional as F


def classification(matrix, classes):
    support = matrix.sum(1)
    correct = matrix.diagonal()
    precision = correct / np.maximum(matrix.sum(0), 1)
    recall = correct / np.maximum(support, 1)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {name: {"precision": float(p), "recall": float(r),
                             "f1": float(f), "support": int(n)}
                      for name, p, r, f, n in zip(classes, precision, recall, f1, support)},
        "confusion_matrix": matrix.tolist(),
    }


def complexity(model):
    layers = [*model.specs, model.output_spec]
    weights = sum(layer.incoming * layer.outgoing * layer.kernel for layer in layers)
    biases = sum(layer.outgoing for layer in layers)
    recurrent_weights = sum(layer.outgoing**2 for layer in layers if layer.recurrent)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stored = weights + biases + recurrent_weights
    lif_layers = layers if model.output_lif is not None else layers[:-1]
    neurons = sum(layer.outgoing for layer in lif_layers)
    membrane_updates = sum(layer.steps * layer.outgoing for layer in lif_layers)
    history_bits = sum(layer.incoming * layer.history for layer in layers)
    recurrent_state_bits = sum(layer.outgoing for layer in layers if layer.recurrent)
    input_steps = model.steps
    recurrent_ops = sum(layer.steps * layer.outgoing**2 for layer in layers if layer.recurrent)
    dense = sum(layer.steps * layer.incoming * layer.kernel * layer.outgoing
                for layer in layers) + recurrent_ops
    # Six sign/clamp pairs per measurement, then add, compare and conditional
    # subtract for each of the twelve channels in a dense update budget.
    encoder_checks = 12 * (input_steps // model.config["steps_per_sample"])
    encoder_steps = 36 * input_steps
    output_updates = model.output_spec.steps * model.output_spec.outgoing
    # Update, threshold and reset each clock-enabled LIF neuron. Readout state
    # is estimated at 32 bits and membranes at 16 bits.
    clock_driven = dense + 5 * membrane_updates + output_updates + encoder_checks + encoder_steps
    state_bytes = (2 * neurons + 4 * model.output_spec.outgoing
                   + math.ceil(recurrent_state_bits/8))
    return {
        "parameters": parameters, "neurons": neurons, "hidden_layers": len(layers)-1,
        "hidden_widths": [layer.outgoing for layer in model.specs],
        "conv_channels": model.config["widths"] if model.config["family"] == "conv" else [],
        "kernel_sizes": [layer.kernel for layer in model.specs if layer.kernel > 1],
        "receptive_field_steps": model.field,
        "receptive_field_imu_samples": model.field / model.config["steps_per_sample"],
        "receptive_field_seconds": model.field * model.dt_ms / 1000,
        "layer_steps": [layer.steps for layer in layers],
        "weight_bytes_int8": stored, "weight_bytes_int16": 2 * stored,
        "neuron_constant_bytes_int16": 4 * len(lif_layers),
        "neuron_state_bytes": state_bytes, "conv_history_bytes": math.ceil(history_bits/8),
        "persistent_state_bytes": state_bytes + math.ceil(history_bits/8),
        "recurrent_weights": recurrent_weights, "recurrent_weight_bytes_int16": 2*recurrent_weights,
        "recurrent_ops_per_window": recurrent_ops,
        "dense_synaptic_ops_per_window": dense,
        "membrane_updates_per_window": membrane_updates,
        "encoder_ops_per_window": encoder_checks + encoder_steps,
        "clock_driven_ops_per_window": clock_driven,
        "clock_driven_ops_per_step": clock_driven / input_steps,
    }


def _potential_accumulations(inputs, spec):
    per_step = inputs.sum(-1)
    if spec.kernel != 1:
        kernel = inputs.new_ones((1, 1, spec.kernel))
        per_step = F.conv1d(F.pad(per_step[:, None, :], (spec.history, 0)),
                            kernel, stride=spec.stride, dilation=spec.dilation)
    return per_step.reshape(len(inputs), -1).sum(1) * spec.outgoing


class Activity:
    def __init__(self, model, classes, device):
        self.model, self.classes = model, classes
        self.windows = torch.zeros(len(classes), device=device)
        # Input count, one column per hidden layer, saturated values and potential operations.
        self.sums = torch.zeros((len(classes), len(model.specs)+3), dtype=torch.float64, device=device)
        self.alive = [torch.zeros(layer.outgoing, dtype=torch.bool, device=device)
                      for layer in model.specs]

    def add(self, spikes, hidden, labels, saturated):
        one_hot = F.one_hot(labels, len(self.classes))
        self.windows += one_hot.sum(0)
        counts = [spikes.sum(dim=(1, 2))]
        events = torch.zeros_like(counts[0])
        for i, (layer, emitted) in enumerate(zip(self.model.specs, hidden)):
            events += _potential_accumulations(spikes, layer)
            if layer.recurrent:
                events += emitted[:, :-1].sum(dim=(1, 2)) * layer.outgoing
            counts.append(emitted.sum(dim=(1, 2)))
            self.alive[i] |= emitted.bool().any(dim=(0, 1))
            spikes = emitted
        events += _potential_accumulations(spikes, self.model.output_spec)
        counts.extend((saturated, events))
        self.sums += one_hot.T.double() @ torch.stack(counts, dim=1).double()

    def report(self):
        counts = self.windows.cpu().numpy()
        totals = self.sums.cpu().numpy()
        capacities = [layer.steps * layer.outgoing for layer in self.model.specs]
        input_capacity = 12 * self.model.steps
        original_values = 6 * self.model.steps / self.model.config["steps_per_sample"]

        def summarize(values, windows):
            rates = values / max(windows, 1)
            hidden = rates[1:-2]
            return {
                "input_spikes_per_window": float(rates[0]), "input_firing_rate": float(rates[0]/input_capacity),
                "input_spike_sparsity": float(1 - rates[0]/input_capacity),
                "hidden_spikes_per_window": hidden.tolist(),
                "hidden_firing_rate": (hidden/capacities).tolist(),
                "hidden_spike_sparsity": (1 - hidden/capacities).tolist(),
                "encoding_saturation_pct": float(100 * rates[-2] / original_values),
                "potential_event_synaptic_accumulations_per_window": float(rates[-1]),
            }

        result = summarize(totals.sum(0), counts.sum())
        result["dead_neurons"] = [int((~mask).sum().cpu()) for mask in self.alive]
        result["by_class"] = {name: summarize(totals[i], counts[i])
                              for i, name in enumerate(self.classes)}
        active = np.array([name != "idle" for name in self.classes])
        result["active_gestures"] = summarize(totals[active].sum(0), counts[active].sum())
        result["idle"] = result["by_class"]["idle"]
        return result
