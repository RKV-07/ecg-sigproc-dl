"""Discrete fractional Fourier transform (eigenvector method, Candan-style).

F^a = V diag(exp(-i*pi/2*a*k)) V^T, where V are the real eigenvectors of the
Grunbaum matrix S that commutes with the unitary DFT, ordered by Hermite index k.
Properties verified in tests/test_frft.py: a=0 identity, a=1 unitary DFT,
index additivity, unitarity, and [S, F] = 0.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def dft_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n) / np.sqrt(n)


def grunbaum_matrix(n: int) -> np.ndarray:
    idx = np.arange(n)
    s = np.zeros((n, n))
    s[idx, idx] = 2 * np.cos(2 * np.pi * idx / n) - 4
    s[idx, (idx + 1) % n] += 1
    s[idx, (idx - 1) % n] += 1
    return s


@lru_cache(maxsize=8)
def _basis(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (V, k): eigenvectors by descending S-eigenvalue and Hermite indices."""
    w, v = np.linalg.eigh(grunbaum_matrix(n))
    v = v[:, np.argsort(-w)]
    ks = np.arange(n, dtype=int)
    if n % 2 == 0:  # Hermite index N-1 does not exist for even N; the last one is N
        ks[-1] = n
    # Rank order matches the Hermite index only for the lower half of the spectrum. For the upper
    # half the S-eigenvalue order drifts, which would make alpha=1 differ from the DFT. Fix: read
    # each eigenvector's true DFT eigenvalue (-i)^k4 and shift k by the smallest amount (<= 2) that
    # makes k = k4 (mod 4). alpha=1 is then the exact DFT; unitarity and additivity hold by
    # construction. Limitation: fractional behaviour of the highest-order components is approximate.
    lam = np.sum(v * (dft_matrix(n) @ v), axis=0)
    k4 = np.round(-np.angle(lam) / (np.pi / 2)).astype(int) % 4
    d = (k4 - ks) % 4
    shift = np.where(d == 3, -1, d)  # 0, 1, 2, or -1
    ks = ks + shift
    ks = np.where(ks < 0, ks + 4, ks)
    return v, ks.astype(float)


@lru_cache(maxsize=32)
def frft_matrix(n: int, alpha: float) -> np.ndarray:
    """Matrix M with (F^alpha x) = M @ x. alpha is the fraction of a quarter turn (1 = DFT)."""
    v, ks = _basis(n)
    d = np.exp(-0.5j * np.pi * alpha * ks)
    return (v * d) @ v.T


def frft(x: np.ndarray, alpha: float, centered: bool = True, chunk: int = 4096) -> np.ndarray:
    """FrFT along the last axis. centered=True puts the time origin mid-record."""
    x = np.asarray(x)
    n = x.shape[-1]
    m = frft_matrix(n, float(alpha)).astype(np.complex64 if x.dtype == np.float32 else np.complex128)
    flat = x.reshape(-1, n)
    if centered:
        flat = np.roll(flat, n // 2, axis=-1)
    out = np.empty(flat.shape, dtype=m.dtype)
    for i in range(0, flat.shape[0], chunk):
        out[i:i + chunk] = flat[i:i + chunk] @ m.T
    if centered:
        out = np.roll(out, -(n // 2), axis=-1)
    return out.reshape(x.shape)
