"""Exact deterministic accumulator encoding of signed Q12 values."""
from collections import OrderedDict

import torch
from torch.utils.data import TensorDataset


def encode(q12, rate_scale, steps_per_sample):
    """Return bool [batch, simulation step, AX+, AX-, AY+, AY-, ...]."""
    if (rate_scale < 1 or int(rate_scale) != rate_scale
            or steps_per_sample < 1 or int(steps_per_sample) != steps_per_sample):
        raise ValueError("Rate scale and steps per sample must be positive integers.")
    limit = int(rate_scale) * 4096
    counts = q12.to(torch.int32)
    signed = torch.stack((counts, -counts), dim=-1).flatten(-2)
    increments = signed.clamp(0, limit).repeat_interleave(int(steps_per_sample), dim=1)
    # Each prefix quotient counts spikes through that step, from a zero reset.
    prefix = torch.div(increments.cumsum(dim=1), limit, rounding_mode="floor")
    return torch.diff(prefix, dim=1, prepend=torch.zeros_like(prefix[:, :1])).bool()


class EncodingCache:
    def __init__(self, dataset, device, max_mb=160):
        self.dataset = dataset
        self.device = device
        self.max_bytes = int(max_mb * 1024**2)
        self.cache = OrderedDict()
        self.bytes = 0

    def get(self, mode, split, scale, steps, *, final=False):
        if split == "test" and not final:
            raise ValueError("Test encoding requires explicit final evaluation.")
        key = (mode, split, scale, steps)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key][0]
        values, labels = self.dataset.load(mode, split, final=final)
        q12 = torch.from_numpy(values)
        spikes = torch.cat([encode(part.to(self.device), scale, steps).cpu() for part in q12.split(128)])
        # Flat rates clipped above one, counted over all original samples and axes.
        saturated = (q12.to(torch.int32).abs() > int(scale)*4096).sum(dim=(1, 2))
        encoded = TensorDataset(spikes, torch.from_numpy(labels).long(), saturated)
        size = sum(tensor.nelement()*tensor.element_size() for tensor in encoded.tensors)
        if size <= self.max_bytes:
            while self.bytes + size > self.max_bytes:
                self.bytes -= self.cache.popitem(last=False)[1][1]
            self.cache[key] = (encoded, size)
            self.bytes += size
        return encoded
