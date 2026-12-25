"""Metrics following Strodthoff et al.: macro AUC (primary), Fmax (CAFA-style, secondary),
bootstrap CIs that redraw until every class has a positive, and a paired bootstrap for H1.

NOTE: for the S0 reproduction we will call the repo's own evaluation utilities; this module
is used for the new experiments and is unit-tested against scikit-learn.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    aucs = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(aucs))


def fmax(y: np.ndarray, p: np.ndarray, grid: int = 101) -> float:
    """Sample-centric Fmax: precision over samples with >=1 prediction at tau, recall over all
    samples with >=1 true label (CAFA convention)."""
    has_true = y.sum(1) > 0
    best = 0.0
    for tau in np.linspace(0, 1, grid):
        pred = p >= tau
        n_pred = pred.sum(1)
        tp = (pred & (y > 0)).sum(1)
        covered = n_pred > 0
        if covered.sum() == 0:
            continue
        prec = np.mean(tp[covered] / n_pred[covered])
        rec = np.mean(tp[has_true] / y[has_true].sum(1))
        if prec + rec > 0:
            best = max(best, 2 * prec * rec / (prec + rec))
    return float(best)


def _draw(y: np.ndarray, rng: np.random.Generator, max_tries: int = 1000) -> np.ndarray:
    n = len(y)
    for _ in range(max_tries):
        idx = rng.integers(0, n, n)
        s = y[idx].sum(0)
        if np.all((s > 0) & (s < n)):
            return idx
    raise RuntimeError("could not draw a bootstrap sample with every class present")


def bootstrap_indices(y: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    """Fixed bootstrap index sets, reused for every model so comparisons are paired."""
    rng = np.random.default_rng(seed)
    return np.stack([_draw(y, rng) for _ in range(n_boot)])


def bootstrap_ci(y, p, metric=macro_auc, boot_idx=None, n_boot=1000, seed=0, alpha=0.05):
    if boot_idx is None:
        boot_idx = bootstrap_indices(y, n_boot, seed)
    vals = np.array([metric(y[i], p[i]) for i in boot_idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return metric(y, p), float(lo), float(hi)


def paired_diff_ci(y, p_a, p_b, metric=macro_auc, boot_idx=None, n_boot=1000, seed=0, alpha=0.05):
    """CI for metric(A) - metric(B) on identical bootstrap samples (H1 test)."""
    if boot_idx is None:
        boot_idx = bootstrap_indices(y, n_boot, seed)
    d = np.array([metric(y[i], p_a[i]) - metric(y[i], p_b[i]) for i in boot_idx])
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return metric(y, p_a) - metric(y, p_b), float(lo), float(hi)
