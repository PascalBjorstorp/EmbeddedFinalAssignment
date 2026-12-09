"""Training-only augmentation of standardized IMU windows in sensor units (shared by the CNN trainers).

The windows are normalized like Normalization.vhd (q12 = (q6 - MU) * K) and then standardized ((x - mean) / std); both
are undone, so rotation, speed and gain act on physical m/s^2 and deg/s before the window is standardized again.
"""
import numpy as np
import torch


def rotations(n, max_degrees, device):
    """n rotation matrices: random axis, angle uniform in [0, max_degrees] (Rodrigues)."""
    axis = torch.nn.functional.normalize(torch.randn(n, 3, device=device), dim=1)
    angle = torch.deg2rad(torch.rand(n, 1, 1, device=device) * max_degrees)
    k = torch.zeros(n, 3, 3, device=device)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(1, 2)
    return torch.eye(3, device=device) + angle.sin() * k + (1 - angle.cos()) * k @ k


class PhysicalAugment:
    """Augment standardized AX AY AZ GX GY GZ windows with probability p."""

    def __init__(self, normalization, mean, std, device, *, p, rotation=0.0, speed=0.0, shift=0.0,
                 gain=0.0, noise=0.0):
        to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=device)[None, :, None]
        self.mu = to(normalization["MU_Q6"]) / 64
        self.k = to(normalization["K_Q20"]) / 2**20
        self.mean, self.std = to(mean), to(std)
        self.p, self.rotation, self.speed, self.shift, self.gain, self.noise = p, rotation, speed, shift, gain, noise

    def __call__(self, z):
        b, n, t = z.shape
        dev = z.device
        x = (z * self.std + self.mean) / self.k + self.mu                # sensor units
        if self.rotation:
            r = rotations(b, self.rotation, dev)
            x = torch.cat((r @ x[:, :3], r @ x[:, 3:]), dim=1)
        if self.gain:
            x = x * torch.exp((torch.rand(b, 1, 1, device=dev) * 2 - 1) * np.log(1 + self.gain))
        if self.noise:
            x = x + self.noise * torch.randn_like(x) * x.std((0, 2), keepdim=True)
        if self.speed:                                                    # time warp around a shifted centre
            speed = 1 + (torch.rand(b, 1, device=dev) * 2 - 1) * self.speed
            centre = (t - 1) * (0.5 + (torch.rand(b, 1, device=dev) - 0.5) * self.shift)
            pos = (centre + (torch.arange(t, device=dev) - (t - 1) / 2) * speed).clamp(0, t - 1)
            lo = pos.floor().long().clamp(max=t - 2)
            w = (pos - lo)[:, None]
            lo = lo[:, None].expand(-1, n, -1)
            x = x.gather(2, lo) * (1 - w) + x.gather(2, lo + 1) * w
        out = ((x - self.mu) * self.k - self.mean) / self.std
        return torch.where(torch.rand(b, 1, 1, device=dev) < self.p, out, z)
