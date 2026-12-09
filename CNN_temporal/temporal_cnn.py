#!/usr/bin/env python3
"""Temporal CNN: one normalized 147-sample IMU window (Q12, AX AY AZ GX GY GZ) in, gesture class out.

  python CNN_temporal/temporal_cnn.py [--seed N] [--output MODEL.npz]    train, save, report the validation accuracy

Network: Conv1d 6->16 (kernel 7, stride 4) -> 16->16 (5, 2) -> 16->16 (5, 2), each BatchNorm + ReLU; per channel four
average bins and the global maximum (80 values) -> dense 5. About 62k multiply-accumulates.
Training: the shared O/A/S mixture (PCFiles/dataset) in all three filter modes, early stopping on the FIR validation
recordings. Augmentation happens in sensor units (the Normalization.vhd scaling is undone first): random sensor
rotation, speed change and time shift, amplitude gain and noise. temporal_cnn_model.py turns the model into the HLS core.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PCFiles.dataset.physical_augment import PhysicalAugment
from PCFiles.dataset.source_sampler import SourceBatchSampler
from PCFiles.dataset.training_dataset import DEFAULT_DATASET, Dataset, ensure_dataset

MODEL = Path(__file__).parent / "models/temporal_cnn.npz"
MODES = ("unfiltered", "FIR", "IIR")
CLASSES = ("idle", "square", "triangle", "circle", "stroke")           # the class IDs of the HLS core
LAYERS = ((6, 7, 4), (16, 5, 2), (16, 5, 2))        # (input channels, kernel, stride); 16 output channels each
WIDTH, BINS, Q12 = 16, 4, 4096.0
AUGMENT = dict(p=0.8, rotation=180.0, speed=0.12, shift=0.07, gain=0.15, noise=0.015)


class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*[m for c, k, s in LAYERS for m in
                                        (nn.Conv1d(c, WIDTH, k, s, k // 2), nn.BatchNorm1d(WIDTH), nn.ReLU())])
        self.out = nn.Linear(WIDTH * (BINS + 1), 5)

    def forward(self, x):                               # x: (batch, 6, 147), standardized
        h = self.features(x)
        pooled = torch.cat([nn.functional.adaptive_avg_pool1d(h, BINS), h.amax(-1, keepdim=True)], -1)
        return self.out(pooled.flatten(1))


def predict(net, x, mean, std, device):
    net.eval()
    with torch.no_grad():
        z = torch.from_numpy(((x - mean) / std).transpose(0, 2, 1).copy()).to(device)
        return torch.cat([net(c) for c in z.split(512)]).cpu().numpy()


def evaluate(net, mean, std, device, path):
    """Accuracy and confusion matrix on the validation recordings, per filter mode."""
    with np.load(path) as d:
        val = d["splits"] == "validation"
        y = d["labels"][val].astype(np.int64)
        for mode in MODES:
            p = predict(net, d[f"{mode}_q12"][val].astype(np.float32) / Q12, mean, std, device).argmax(1)
            confusion = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
            print(f"validation {mode:10s} {np.mean(p == y):.2%} ({np.sum(p == y)}/{len(y)})  rows=true: {confusion.tolist()}")


def train(args, device):
    data = Dataset(args.dataset)
    if tuple(data.classes) != CLASSES:
        raise ValueError(f"dataset class order {data.classes} is not {CLASSES}")
    with np.load(data.path) as d:
        split, labels = d["splits"], d["labels"].astype(np.int64)
        x = np.stack([d[f"{m}_q12"] for m in MODES], 1).astype(np.float32) / Q12      # (recordings, mode, 147, 6)
    train_rows = np.flatnonzero(split == "train")
    xt = x[train_rows].reshape(-1, 147, 6)
    yt = np.repeat(labels[train_rows], 3)
    mean, std = xt.mean((0, 1)), xt.std((0, 1))
    xv, yv = x[split == "validation", 1], labels[split == "validation"]             # FIR validation recordings
    mixture = data.mixture
    sampler = SourceBatchSampler(np.repeat(data.categories[train_rows], 3), mixture["fractions"], 128,
                                 mixture["steps_per_epoch"], args.seed, weights=np.repeat(data.sampling_weights[train_rows], 3))
    augment = PhysicalAugment(data.normalization["modes"]["FIR"], mean, std, device, **AUGMENT)
    zt = torch.from_numpy(((xt - mean) / std).transpose(0, 2, 1).copy()).to(device)
    yt = torch.from_numpy(yt).to(device)

    torch.manual_seed(args.seed)
    net = TemporalCNN().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, stale = np.inf, None, 0
    for epoch in range(args.epochs):
        net.train()
        for batch in sampler:
            batch = torch.as_tensor(batch, device=device)
            loss = loss_fn(net(augment(zt[batch])), yt[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        logits = torch.from_numpy(predict(net, xv, mean, std, device))
        val_loss = loss_fn(logits, torch.from_numpy(yv)).item()
        schedule.step(val_loss)
        print(f"epoch {epoch + 1}: validation loss {val_loss:.4f}, accuracy {np.mean(logits.argmax(1).numpy() == yv):.2%}")
        if val_loss < best:
            best, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif (stale := stale + 1) >= 30:
            break
    net.load_state_dict(best_state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **{k: v.numpy() for k, v in best_state.items()}, mean=mean, std=std,
                        classes=np.array(data.classes), seed=args.seed)
    print(f"saved {args.output}")
    return net, mean, std


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--output", type=Path, default=MODEL)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, mean, std = train(args, device)
    evaluate(net, mean, std, device, ensure_dataset(args.dataset))


if __name__ == "__main__":
    main()
