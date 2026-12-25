"""Robustness perturbations (frozen grid, section 6). All act on (N, C, T) float arrays."""
from __future__ import annotations

import numpy as np


def _power(x: np.ndarray) -> np.ndarray:
    return np.mean(x ** 2, axis=-1, keepdims=True)


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """White Gaussian noise at a target SNR per record and lead (signal power from that lead)."""
    if np.isinf(snr_db):
        return x.copy()
    noise = rng.standard_normal(x.shape).astype(x.dtype)
    noise *= np.sqrt(_power(x) / (10 ** (snr_db / 10)) / (_power(noise) + 1e-12))
    return x + noise


def add_real_noise(x: np.ndarray, noise_bank: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix a random segment of a noise recording (e.g. MIT-BIH NST, resampled to 100 Hz).

    noise_bank: (K, T_noise) array; segments of length T are drawn at random, one per record and lead.
    """
    if np.isinf(snr_db):
        return x.copy()
    n, c, t = x.shape
    out = np.empty_like(x)
    for i in range(n):
        seg = np.empty((c, t), dtype=x.dtype)
        for j in range(c):
            rec = noise_bank[rng.integers(len(noise_bank))]
            start = rng.integers(0, len(rec) - t + 1)
            seg[j] = rec[start:start + t]
        seg *= np.sqrt(_power(x[i]) / (10 ** (snr_db / 10)) / (_power(seg) + 1e-12))
        out[i] = x[i] + seg
    return out


def add_baseline_wander(x: np.ndarray, amp_rel: float, fs: int, rng: np.random.Generator, freq: float = 0.3) -> np.ndarray:
    """Sinusoidal drift with amplitude amp_rel times each lead's std, random phase."""
    t = np.arange(x.shape[-1]) / fs
    phase = rng.uniform(0, 2 * np.pi, size=(x.shape[0], x.shape[1], 1))
    drift = np.sin(2 * np.pi * freq * t + phase) * amp_rel * x.std(axis=-1, keepdims=True)
    return (x + drift).astype(x.dtype)


def scale_amplitude(x: np.ndarray, factor: float) -> np.ndarray:
    return (x * factor).astype(x.dtype)


def drop_leads(x: np.ndarray, n_drop: int, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    for i in range(x.shape[0]):
        out[i, rng.choice(x.shape[1], size=n_drop, replace=False)] = 0
    return out


# Frozen condition list (grid section 6). Powerline is skipped at 100 Hz (Nyquist = 50 Hz).
SNRS = [float("inf"), 20, 15, 10, 5, 0]
BASELINE_AMPS = [0.5, 1.0, 2.0]
SCALES = [0.5, 2.0]
DROPS = [1, 3]
