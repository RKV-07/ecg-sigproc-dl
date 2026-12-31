"""Cropping and windowing, faithful to upstream's TimeseriesDatasetCrops + aggregate_predictions.

Upstream facts (code/models/timeseries_utils.py, fastai_model.py), verified by reading the source:
  * train: one random crop of `win` samples per ECG per epoch, start = randint(0, T-win-1) with
    Python's INCLUSIVE randint, i.e. offsets 0..T-win-1. The last valid start (T-win) is never
    drawn (an off-by-one). `crop_mode="upstream"` keeps it, `"full"` draws 0..T-win.
  * eval: chunks start at range(0, T, stride) and a chunk is kept only if it has >= win samples,
    so starts are 0, stride, ..., T-win (7 windows for T=1000, win=250, stride=125).
  * record-level prediction = element-wise MAX over the windows' sigmoid probabilities.
Arrays are channel-first here: X has shape (N, C, T).
"""
from __future__ import annotations

import numpy as np


def eval_starts(t: int, win: int, stride: int) -> list[int]:
    return list(range(0, t - win + 1, stride))


def crop_offsets(rng: np.random.Generator, n: int, t: int, win: int, crop_mode: str = "upstream") -> np.ndarray:
    if t < win:
        raise ValueError(f"record length {t} shorter than window {win}")
    if t == win:
        return np.zeros(n, dtype=np.int64)  # upstream: no randomness when the lengths are equal
    if crop_mode == "upstream":
        return rng.integers(0, t - win, size=n)  # 0 .. t-win-1 inclusive
    if crop_mode == "full":
        return rng.integers(0, t - win + 1, size=n)  # 0 .. t-win inclusive
    raise ValueError(f"unknown crop_mode {crop_mode!r}")


def take_crops(x: np.ndarray, offsets: np.ndarray, win: int) -> np.ndarray:
    """x: (B, C, T); returns (B, C, win), crop b starting at offsets[b]."""
    idx = offsets[:, None] + np.arange(win)[None, :]
    return np.take_along_axis(x, idx[:, None, :], axis=2)


def eval_windows(x: np.ndarray, win: int, stride: int) -> tuple[np.ndarray, int]:
    """All eval windows, record-major: record i's windows are consecutive (like upstream's idmap).

    Returns (windows of shape (N*W, C, win), W)."""
    starts = eval_starts(x.shape[-1], win, stride)
    if not starts:
        raise ValueError("no complete window fits in the record")
    w = np.stack([x[:, :, s:s + win] for s in starts], axis=1)  # (N, W, C, win)
    return w.reshape(-1, x.shape[1], win), len(starts)


def aggregate_max(preds: np.ndarray, n_windows: int) -> np.ndarray:
    """(N*W, K) window predictions, record-major -> (N, K) element-wise max per record."""
    return preds.reshape(-1, n_windows, preds.shape[-1]).max(axis=1)
