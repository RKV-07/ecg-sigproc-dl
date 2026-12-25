"""Front ends F0-F8 from the frozen grid (notes/02_experiment_grid.md).

All take x of shape (N, C, T) float32 and return (N, C', T). F9 (learnable sinc layer)
lives in models.py because it is part of the network. F10 (spectrogram) is a P2 stretch.
Every transform acts on each record independently, so there is no cross-record leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pywt
from scipy import signal

from .frft import frft

FS = 100  # Hz, the paper's setting


def _sos_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def f0_raw(x, fs=FS):
    return x.astype(np.float32)


def f1_bandpass(x, fs=FS, lo=0.5, hi=40.0, order=4):
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return _sos_filter(x, sos)


def f2_highpass(x, fs=FS, cutoff=0.5, order=2):
    sos = signal.butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return _sos_filter(x, sos)


def _dwt_band(x: np.ndarray, wavelet: str, level: int, band: int) -> np.ndarray:
    """Reconstruct detail band D<band> alone at full length (1 = finest)."""
    coeffs = pywt.wavedec(x, wavelet, level=level, axis=-1)
    keep = [np.zeros_like(c) for c in coeffs]
    keep[len(coeffs) - band] = coeffs[len(coeffs) - band]
    return pywt.waverec(keep, wavelet, axis=-1)[..., : x.shape[-1]]


def f3_dwt_bands(x, fs=FS, wavelet="db4", level=5, bands=(2, 3, 4, 5)):
    parts = [x.astype(np.float32)] + [_dwt_band(x, wavelet, level, b).astype(np.float32) for b in bands]
    return np.concatenate(parts, axis=1)


def f4_dwt_denoise(x, fs=FS, wavelet="db4", level=5):
    coeffs = pywt.wavedec(x, wavelet, level=level, axis=-1)
    sigma = np.median(np.abs(coeffs[-1]), axis=-1, keepdims=True) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(x.shape[-1]))
    den = [coeffs[0]] + [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
    return pywt.waverec(den, wavelet, axis=-1)[..., : x.shape[-1]].astype(np.float32)


def teager(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    out[..., 1:-1] = x[..., 1:-1] ** 2 - x[..., :-2] * x[..., 2:]
    out[..., 0], out[..., -1] = out[..., 1], out[..., -2]
    return out


def f5_energy(x, fs=FS):
    base = f1_bandpass(x, fs)
    env = np.abs(signal.hilbert(base, axis=-1)).astype(np.float32)
    return np.concatenate([base, env, teager(base)], axis=1)


def _frft_with_raw(x, alpha):
    mag = np.abs(frft(x.astype(np.float32), alpha)).astype(np.float32)
    return np.concatenate([x.astype(np.float32), mag], axis=1)


def f6_frft_01(x, fs=FS):
    return _frft_with_raw(x, 0.1)


def f7_frft_05(x, fs=FS):
    return _frft_with_raw(x, 0.5)


def f8_multiview(x, fs=FS):
    # Frozen spec: raw + F1 + F3 = 12 + 12 + 60 = 84 (raw appears twice; see deviation_log.md)
    return np.concatenate([f0_raw(x, fs), f1_bandpass(x, fs), f3_dwt_bands(x, fs)], axis=1)


@dataclass(frozen=True)
class FrontEnd:
    id: str
    name: str
    fn: Callable
    channel_factor: int  # output channels = factor * input leads


REGISTRY: dict[str, FrontEnd] = {
    f.id: f
    for f in [
        FrontEnd("F0", "raw", f0_raw, 1),
        FrontEnd("F1", "bandpass_0.5-40", f1_bandpass, 1),
        FrontEnd("F2", "highpass_0.5", f2_highpass, 1),
        FrontEnd("F3", "dwt_db4_bands_D2-D5+raw", f3_dwt_bands, 5),
        FrontEnd("F4", "dwt_db4_denoise", f4_dwt_denoise, 1),
        FrontEnd("F5", "bandpass+hilbert+teager", f5_energy, 3),
        FrontEnd("F6", "raw+frft_mag_a0.1", f6_frft_01, 2),
        FrontEnd("F7", "raw+frft_mag_a0.5", f7_frft_05, 2),
        FrontEnd("F8", "multiview_raw+F1+F3", f8_multiview, 7),
        FrontEnd("F9", "learnable_sinc_layer", f0_raw, 1),  # input is raw; layer is in the model
    ]
}


def apply(front_id: str, x: np.ndarray, fs: int = FS) -> np.ndarray:
    return REGISTRY[front_id].fn(x, fs)


class ChannelNormalizer:
    """Per-channel z-score using TRAIN statistics only."""

    def fit(self, x: np.ndarray) -> "ChannelNormalizer":
        self.mean = x.mean(axis=(0, 2), keepdims=True)
        self.std = x.std(axis=(0, 2), keepdims=True) + 1e-6
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)
