"""Surrogate-gradient LIF models with causal, explicitly clocked computation."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

FAMILIES = ("fc", "conv", "recurrent")
CONV_LAYER_TYPES = ("conv", "pointwise")
READOUTS = ("spike_count", "membrane_sum", "membrane_mean", "membrane_final",
            "membrane_max", "integrator")


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, distance):
        ctx.save_for_backward(distance)
        return (distance >= 0).to(distance.dtype)

    @staticmethod
    def backward(ctx, grad):
        distance, = ctx.saved_tensors
        return grad / (1 + 10 * distance.abs()).square()


class LIF(nn.Module):
    def __init__(self, dt_ms, config, recurrent_width=0):
        super().__init__()
        beta = math.exp(-dt_ms / config["tau_ms"])
        threshold = config["threshold"]
        if config["learnable_decay"]:
            beta = min(max(beta, 1e-6), 1-1e-6)
            self.beta_parameter = nn.Parameter(torch.tensor(math.log(beta / (1-beta))))
        else:
            self.register_buffer("fixed_beta", torch.tensor(beta))
        if config["learnable_threshold"]:
            ratio = (threshold - 0.05) / 3.95
            if not 0 < ratio < 1:
                raise ValueError("Learnable thresholds must start in (0.05, 4).")
            self.threshold_parameter = nn.Parameter(torch.tensor(math.log(ratio / (1-ratio))))
        else:
            self.register_buffer("fixed_threshold", torch.tensor(threshold, dtype=torch.float32))
        self.reset = config["reset"]
        self.recurrent = nn.Linear(recurrent_width, recurrent_width, bias=False) if recurrent_width else None
        self.dt_ms = dt_ms

    def constants(self):
        beta = self.beta_parameter.sigmoid() if hasattr(self, "beta_parameter") else self.fixed_beta
        threshold = (0.05 + 3.95*self.threshold_parameter.sigmoid()
                     if hasattr(self, "threshold_parameter") else self.fixed_threshold)
        return beta, threshold

    def forward(self, current, *, membranes=False):
        beta, threshold = self.constants()
        potential = torch.zeros_like(current[:, 0])
        spike = torch.zeros_like(potential)
        spike_trace, membrane_trace = [], []
        for drive in current.unbind(dim=1):
            if self.recurrent is not None:
                drive = drive + self.recurrent(spike)
            potential = beta * potential + drive
            spike = Spike.apply(potential - threshold)
            spike_trace.append(spike)
            if membranes:
                membrane_trace.append(potential)
            if self.reset == "subtract":
                potential = potential - threshold * spike.detach()
            else:
                potential = potential * (1 - spike.detach())
        return torch.stack(spike_trace, dim=1), (
            torch.stack(membrane_trace, dim=1) if membranes else None
        )


@dataclass(frozen=True)
class LayerSpec:
    incoming: int
    outgoing: int
    steps: int
    kernel: int = 1
    dilation: int = 1
    stride: int = 1
    recurrent: bool = False

    @property
    def history(self):
        return (self.kernel - 1) * self.dilation


class SNN(nn.Module):
    def __init__(self, config, window, rate, num_classes=5):
        super().__init__()
        self.config = config
        self.steps = window * config["steps_per_sample"]
        self.dt_ms = 1000 / (rate * config["steps_per_sample"])
        steps, incoming, jump = self.steps, 12, 1
        self.field = 1
        self.specs = []
        self.transforms, self.neurons = nn.ModuleList(), nn.ModuleList()
        widths = config["widths"]
        layer_types = config.get("layer_types", ["conv"] * len(widths))
        for layer, width in enumerate(widths + ([config["classifier_width"]]
                                                if config["classifier_width"] else [])):
            if config["family"] == "conv" and layer < len(widths) and layer_types[layer] == "conv":
                kernel, dilation, stride = (config[name] for name in ("kernel", "dilation", "stride"))
                transform = nn.Conv1d(incoming, width, kernel, stride=stride, dilation=dilation)
            else:
                # Pointwise layers mix channels at each time step and retain a LIF stage.
                kernel = dilation = stride = 1
                transform = nn.Linear(incoming, width)
            recurrent = config["family"] == "recurrent"
            steps = (steps + stride - 1) // stride
            spec = LayerSpec(incoming, width, steps, kernel, dilation, stride, recurrent)
            self.field += spec.history * jump
            jump *= stride
            self.specs.append(spec)
            self.transforms.append(transform)
            self.neurons.append(LIF(self.dt_ms * jump, config, width if recurrent else 0))
            incoming = width
        self.output = nn.Linear(incoming, num_classes)
        self.output_spec = LayerSpec(incoming, num_classes, steps)
        self.output_lif = None if config["readout"] == "integrator" else LIF(self.dt_ms * jump, config)
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, spikes):
        hidden = []
        for transform, neuron, spec in zip(self.transforms, self.neurons, self.specs):
            if isinstance(transform, nn.Conv1d):
                inputs = F.pad(spikes.transpose(1, 2), (spec.history, 0))
                drive = transform(inputs).transpose(1, 2)
            else:
                drive = transform(spikes)
            spikes, _ = neuron(drive)
            hidden.append(spikes)
            spikes = self.dropout(spikes)
        drive = self.output(spikes)
        mode = self.config["readout"]
        if mode == "integrator":
            return drive.mean(dim=1), hidden
        output_spikes, membrane = self.output_lif(drive, membranes=mode != "spike_count")
        if mode == "spike_count":
            scores = output_spikes.sum(dim=1)
        elif mode == "membrane_sum":
            scores = membrane.sum(dim=1)
        elif mode == "membrane_mean":
            scores = membrane.mean(dim=1)
        elif mode == "membrane_final":
            scores = membrane[:, -1]
        else:
            scores = membrane.amax(dim=1)
        return scores, hidden

    def neuron_constants(self):
        layers = list(self.neurons)
        if self.output_lif is not None:
            layers.append(self.output_lif)
        return [{"beta": float(beta.detach().cpu()), "threshold": float(threshold.detach().cpu()),
                 "dt_ms": neuron.dt_ms, "reset": neuron.reset}
                for neuron in layers for beta, threshold in [neuron.constants()]]
