"""Synthetic multi-label ECG-like data for smoke tests only. Never used for any reported result.

Labels (learnable by construction): 0 fast rate, 1 wide QRS, 2 premature beat, 3 ST offset, 4 low amplitude.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["fast_rate", "wide_qrs", "premature", "st_offset", "low_amp"]


def make_synthetic_ecg(n: int, fs: int = 100, t: int = 1000, leads: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    time = np.arange(t) / fs
    x = np.zeros((n, leads, t), dtype=np.float32)
    y = np.zeros((n, len(CLASSES)), dtype=np.float32)
    for i in range(n):
        hr = rng.uniform(50, 115)
        wide = rng.random() < 0.35
        premature = rng.random() < 0.35
        st = rng.random() < 0.35
        low = rng.random() < 0.35
        y[i] = [hr > 82, wide, premature, st, low]
        sigma = 0.045 if wide else 0.022
        rr = 60.0 / hr
        beats = list(np.arange(rng.uniform(0.2, 0.6), t / fs, rr))
        if premature and len(beats) > 4:
            k = rng.integers(2, len(beats) - 2)
            beats[k] -= 0.35 * rr
        gain = rng.uniform(0.7, 1.3, size=(leads, 1)) * (0.35 if low else 1.0)
        sig = np.zeros((leads, t))
        for b in beats:
            sig += gain * (np.exp(-0.5 * ((time - b) / sigma) ** 2) + 0.3 * np.exp(-0.5 * ((time - b - 0.28) / 0.05) ** 2))
            if st:
                sig += gain * 0.25 * ((time > b + 0.07) & (time < b + 0.22)) * 1.0
        drift = rng.uniform(0.0, 0.4) * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * time + rng.uniform(0, 6.28))
        x[i] = (sig + drift + 0.03 * rng.standard_normal((leads, t))).astype(np.float32)
    return x, y
