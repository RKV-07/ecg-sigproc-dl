"""Small CPU models for smoke/e2e tests. The real runs (S0-S5) use the paper's backbones from the
benchmark repo (resnet1d_wang, xresnet1d101); this TinyNet only exercises the plumbing."""
from __future__ import annotations

import math

import torch
from torch import nn


class SincConv1d(nn.Module):
    """F9: learnable band-pass bank (SincNet-style), applied per lead with shared filters."""

    def __init__(self, n_filters: int = 4, kernel: int = 31, fs: int = 100):
        super().__init__()
        self.kernel, self.fs, self.n_filters = kernel, fs, n_filters
        self.low_hz = nn.Parameter(torch.linspace(0.5, 30, n_filters))
        self.band_hz = nn.Parameter(torch.full((n_filters,), 8.0))
        n = torch.arange(-(kernel // 2), kernel // 2 + 1).float()
        self.register_buffer("n", n)
        self.register_buffer("window", torch.hamming_window(kernel, periodic=False))

    def filters(self) -> torch.Tensor:
        low = self.low_hz.abs() + 0.1
        high = torch.clamp(low + self.band_hz.abs() + 0.5, max=self.fs / 2 - 0.1)
        t = self.n / self.fs

        def sinc_lp(f):
            x = 2 * math.pi * f[:, None] * t[None, :]
            return torch.where(t[None, :] == 0, 2 * f[:, None].expand_as(x), torch.sin(x) / (math.pi * t[None, :] + 1e-12))

        band = (sinc_lp(high) - sinc_lp(low)) * self.window[None, :]
        return (band / (band.abs().max(dim=1, keepdim=True).values + 1e-8)).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T) -> (B, C*F, T)
        b, c, t = x.shape
        y = nn.functional.conv1d(x.reshape(b * c, 1, t), self.filters(), padding=self.kernel // 2)
        return y.reshape(b, c * self.n_filters, t)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = nn.Conv1d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        return torch.relu(self.b2(self.c2(h)) + self.skip(x))


class TinyNet(nn.Module):
    """Concat-pooling head like the paper; far smaller backbone."""

    def __init__(self, in_ch: int, n_classes: int, width: int = 16, sinc: bool = False, fs: int = 100):
        super().__init__()
        self.sinc = SincConv1d(fs=fs) if sinc else None
        cin = in_ch * (self.sinc.n_filters if sinc else 1)
        self.body = nn.Sequential(_Block(cin, width, 2), _Block(width, 2 * width, 2))
        self.head = nn.Sequential(nn.Linear(4 * width, 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, n_classes))

    def forward(self, x):
        if self.sinc is not None:
            x = self.sinc(x)
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))
