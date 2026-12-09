#!/usr/bin/env python3
"""Train the fixed v3-0002 architecture and export its Vitis HLS weight header."""
import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PCFiles.dataset.training_dataset import DEFAULT_DATASET, Dataset
from PCFiles.dataset.source_sampler import SourceBatchSampler
from VitisFiles.hls.SNN.import_golden import CLASSES, MODES, render_weights

WINDOW = 147
TICKS = 294
Q12 = 4096
BETA_Q15 = 28824
I16 = (-32768, 32767)
I32 = (-2147483648, 2147483647)
SEED = 42


def encode(q12):
    """Reproduce the FPGA's independent unsigned accumulators per sign and axis."""
    counts = q12.to(torch.int32)
    increments = torch.stack((counts, -counts), dim=-1).flatten(-2)
    increments = increments.clamp(0, 3 * Q12).repeat_interleave(2, dim=1)
    crossings = increments.cumsum(dim=1, dtype=torch.int32) // (3 * Q12)
    return torch.diff(crossings, dim=1, prepend=torch.zeros_like(crossings[:, :1])).bool()


def quantize_q12(values, bounds):
    return (values * Q12).round().clamp(*bounds)


def quantized(values, bounds):
    # Keep the exact rounded forward value and pass gradients through the cast.
    exact = quantize_q12(values.detach(), bounds) / Q12
    return exact + (values - values.detach())


def saturate_q12(values):
    return values.clamp(I32[0] / Q12, I32[1] / Q12)


class LIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, drive, threshold):
        # Double precision preserves every integer bit even for saturated Q12 drives.
        threshold_q12 = threshold.detach() * Q12
        voltage = torch.empty(drive.shape, device=drive.device, dtype=torch.float32)
        spikes = torch.empty_like(voltage)
        state = torch.zeros_like(drive[0])
        for tick, drive_q12 in enumerate((drive * Q12).unbind()):
            leak_q12 = (state * (BETA_Q15 / 2048)).round()
            next_q8 = ((leak_q12 + drive_q12) / 16).round().clamp(*I16)
            fired = next_q8 * 16 >= threshold_q12
            voltage[tick] = next_q8 / 256
            spikes[tick] = fired
            state = next_q8.masked_fill(fired, 0)
        ctx.save_for_backward(voltage, spikes, threshold)
        return spikes

    @staticmethod
    def backward(ctx, grad_spikes):
        voltage, spikes, threshold = ctx.saved_tensors
        # Fast-sigmoid surrogate, straight-through rounding, and detached spike reset.
        grad_surrogate = grad_spikes / (1 + 10 * (voltage - threshold).abs()).square()
        carry = torch.zeros_like(voltage[0])
        grad_drive = torch.empty_like(voltage)
        for tick in range(len(voltage) - 1, -1, -1):
            grad_drive[tick] = grad_surrogate[tick] + carry * (1 - spikes[tick])
            carry = grad_drive[tick] * (BETA_Q15 / 32768)
        return grad_drive.to(torch.float64), -grad_surrogate.sum()


class SNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.ModuleList((nn.Conv1d(12, 32, 7), nn.Conv1d(32, 32, 7)))
        self.readout = nn.Linear(32, len(CLASSES))
        # Matches the bounded, learnable per-layer threshold initialized at 0.5.
        initial = torch.tensor((0.5 - 0.05) / 3.95).logit()
        self.threshold = nn.Parameter(initial.repeat(2))

    def thresholds(self):
        return 0.05 + 3.95 * self.threshold.sigmoid()

    def forward(self, encoded):
        spikes = encoded.transpose(1, 2).float()
        rates = []
        thresholds = quantized(self.thresholds(), I16)
        for conv, threshold in zip(self.conv, thresholds):
            # Binary inputs and at most 224 signed Q12 terms make the FP32 dot exact.
            weight = quantized(conv.weight, I16)
            dot = F.conv1d(F.pad(spikes, (6, 0)), weight)
            drive = saturate_q12(dot.double() + quantized(conv.bias.double(), I32)[None, :, None])
            spikes = LIF.apply(drive.permute(2, 0, 1).contiguous(), threshold).permute(1, 2, 0)
            rates.append(spikes.mean())
        dot = F.linear(spikes.transpose(1, 2), quantized(self.readout.weight, I16))
        drive = saturate_q12(dot.double() + quantized(self.readout.bias.double(), I32))
        return saturate_q12(drive.sum(dim=1)), torch.stack(rates).mean()

    @torch.no_grad()
    def integer_parameters(self):
        data = {}
        for index, layer in enumerate((*self.conv, self.readout)):
            data[f"layer_{index}_weight_q12"] = quantize_q12(layer.weight, I16).cpu().numpy().astype(np.int16)
            data[f"layer_{index}_bias_q12"] = quantize_q12(layer.bias.double(), I32).cpu().numpy().astype(np.int32)
        thresholds = quantize_q12(self.thresholds(), I16).cpu().numpy().astype(np.int16)
        for index, threshold in enumerate(thresholds):
            data[f"layer_{index}_beta_q15"] = np.asarray(BETA_Q15, dtype=np.uint16)
            data[f"layer_{index}_threshold_q12"] = np.asarray(threshold)
        return data


def loader(dataset, mode, split, batch_size):
    x, y = dataset.load(mode, split)
    encoded = torch.cat([encode(torch.from_numpy(batch)) for batch in np.array_split(x, (len(x) + 127) // 128)])
    data = TensorDataset(encoded, torch.from_numpy(y.astype(np.int64)))
    if split == "train" and dataset.mixture is not None:
        selected = dataset.splits == "train"
        n = len(dataset.modes) if mode == "mixed" else 1
        sampler = SourceBatchSampler(np.repeat(dataset.categories[selected], n),
                                     dataset.mixture["fractions"], batch_size,
                                     dataset.mixture["steps_per_epoch"], SEED,
                                     weights=np.repeat(dataset.sampling_weights[selected], n),
                                     labels=y if dataset.mixture.get("sampling_weight_column") else None)
        return DataLoader(data, batch_sampler=sampler)
    return DataLoader(data, batch_size=batch_size, shuffle=split == "train")


def train_epoch(model, batches, optimizer, device):
    total_loss = torch.zeros((), device=device)
    seen = 0
    for inputs, labels in batches:
        optimizer.zero_grad(set_to_none=True)
        scores, rate = model(inputs.to(device))
        loss = F.cross_entropy((scores / TICKS).float(), labels.to(device))
        (loss + 0.0001 * rate).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.detach() * len(labels)
        seen += len(labels)
    return total_loss.item() / seen


@torch.no_grad()
def validate(model, validation, device):
    n_classes = len(CLASSES)
    by_mode = {}
    for mode, batches in validation.items():
        counts = torch.zeros(n_classes ** 2, dtype=torch.int64, device=device)
        for inputs, labels in batches:
            scores, _ = model(inputs.to(device))
            pairs = labels.to(device) * n_classes + scores.argmax(dim=1)
            counts += torch.bincount(pairs, minlength=counts.numel())
        confusion = counts.reshape(n_classes, n_classes).cpu().numpy()
        correct = confusion.diagonal()
        f1 = (2 * correct / (confusion.sum(axis=0) + confusion.sum(axis=1))).mean()
        by_mode[mode] = (f1, correct.sum() / confusion.sum())
    return by_mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=ROOT / ".build/snn-training/snn_weights.h")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("CUDA is unavailable in this Python environment")
    device = "cuda" if cuda_available and args.device != "cpu" else "cpu"
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    # The binary dot products must retain all their FP32 mantissa bits.
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    dataset = Dataset(args.dataset)
    if dataset.window_size != WINDOW or dataset.classes != CLASSES:
        parser.error("HLS expects 147 samples and class order idle, square, triangle, circle, stroke")
    train = loader(dataset, "mixed", "train", args.batch_size)
    validation = {mode: loader(dataset, mode, "validation", args.batch_size) for mode in MODES}
    print(f"{device} | {len(train.dataset) // len(MODES)} training recordings × {len(MODES)} modes"
          f" | {len(validation[MODES[0]].dataset)} validation recordings per mode", flush=True)

    model = SNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.00001)
    best = (-1.0, -1.0)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss = train_epoch(model, train, optimizer, device)
        model.eval()
        scores = validate(model, validation, device)
        f1 = [score[0] for score in scores.values()]
        rank = (float(np.mean(f1)), min(f1))
        if rank > best:
            best, best_epoch, weights = rank, epoch, model.integer_parameters()
        details = " | ".join(f"{mode} F1 {f:.1%}, acc {acc:.1%}" for mode, (f, acc) in scores.items())
        print(f"Epoch {epoch:2}/{args.epochs} | loss {loss:.4f} | {details}"
              f" | mean {rank[0]:.1%}, worst {rank[1]:.1%}", flush=True)

    provenance = ("// Generated by SNN/train_snn.py for v3-0002.\n"
                  f"// Dataset SHA-256: {dataset.export_fingerprints[dataset.path.name]}\n"
                  f"// Epoch {best_epoch}, mean validation macro F1 {best[0]:.4f}, worst {best[1]:.4f}.\n")
    header = render_weights(weights, provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(header)
            stream.close()
            temp.replace(args.output)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Wrote {args.output} from epoch {best_epoch}.")


if __name__ == "__main__":
    main()
