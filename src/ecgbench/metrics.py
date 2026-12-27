"""Metrics and bootstrap, faithful to Strodthoff et al. / helme/ecg_ptbxl_benchmarking.

Definitions (verified against upstream's committed exp0 results, see tests/test_metrics_oracle.py):

* macro AUC: sklearn ``roc_auc_score(average='macro')`` (label-centric, one-vs-rest).
* Fmax: sample-centric, CAFA-style. For each threshold t in ``arange(0, 1.01, 1/100)``:
  precision = mean over samples that have >= 1 prediction >= t of TP/predicted,
  recall    = mean over ALL samples of TP/true. Fmax = max_t 2PR/(P+R).
  Upstream deleted this function in commit 6f566dc (2020-08-19); this is the version from
  ``git show 6f566dc^:code/utils/utils.py``. It is NOT the beta=2 challenge metric.
* Bootstrap: upstream used 100 draws and the 5th/95th percentiles (a 90% interval) although the
  paper text says 95%. We report both. Our own draws are seeded and FROZEN in a file that is
  never overwritten, so every model is compared on identical resamples (paired comparisons).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro (label-centric) AUC. Raises if a class has only one outcome, like upstream."""
    return float(roc_auc_score(y_true, y_pred, average="macro"))


def fmax_cafa(y_true: np.ndarray, y_pred: np.ndarray, num_thresholds: int = 100) -> float:
    y = np.asarray(y_true) > 0.5
    p = np.asarray(y_pred)
    n_pos = y.sum(axis=1)
    if (n_pos == 0).any():
        raise ValueError("Fmax is undefined for samples without any positive label (upstream filters these out)")
    thresholds = np.arange(0.00, 1.01, 1.0 / num_thresholds, float)  # same expression as upstream
    prec = np.empty(len(thresholds))
    rec = np.empty(len(thresholds))
    for k, t in enumerate(thresholds):
        pb = p >= t
        tp = (y & pb).sum(axis=1)
        den = pb.sum(axis=1)
        covered = den > 0
        prec[k] = np.mean(tp[covered] / den[covered]) if covered.any() else np.nan
        rec[k] = np.mean(tp / n_pos)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (2 * prec * rec) / (prec + rec)
    return float(f[np.nanargmax(f)])


# ---------------------------------------------------------------- bootstrap
def bootstrap_indices(y: np.ndarray, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Seeded resamples (n_boot, N). A draw is redrawn until every class has at least one
    positive AND one negative, so macro AUC is defined (upstream only required a positive)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty((n_boot, n), dtype=np.int32)
    for b in range(n_boot):
        for _ in range(10_000):
            idx = rng.integers(0, n, n)
            s = y[idx].sum(axis=0)
            if np.all((s > 0) & (s < n)):
                out[b] = idx
                break
        else:
            raise RuntimeError("could not draw a bootstrap sample with every class present")
    return out


def save_frozen_ids(path: str | Path, ids: np.ndarray, seed: int) -> None:
    """Write ids + a sidecar with seed and sha256. Refuses to overwrite (upstream silently did)."""
    path = Path(path)
    side = path.with_suffix(".json")
    if path.exists() or side.exists():
        raise FileExistsError(f"{path} already exists; bootstrap ids are frozen and must not be regenerated")
    np.save(path, ids, allow_pickle=False)
    side.write_text(json.dumps({"seed": seed, "n_boot": int(ids.shape[0]), "n": int(ids.shape[1]),
                                "sha256": hashlib.sha256(ids.tobytes()).hexdigest()}, indent=2) + "\n")


def load_frozen_ids(path: str | Path) -> np.ndarray:
    path = Path(path)
    ids = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(ids.tobytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"{path}: contents do not match the recorded sha256 (file changed after freezing)")
    return ids


def percentile_ci(values: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval; level 0.95 -> 2.5/97.5, level 0.90 -> 5/95 (upstream's choice)."""
    a = (1 - level) / 2
    lo, hi = np.quantile(values, [a, 1 - a])
    return float(lo), float(hi)


def bootstrap_summary(y, p, metric=macro_auc, boot_idx=None, n_boot=1000, seed=0) -> dict:
    """Point estimate, bootstrap mean and both 90% and 95% intervals."""
    if boot_idx is None:
        boot_idx = bootstrap_indices(y, n_boot, seed)
    vals = np.array([metric(y[i], p[i]) for i in boot_idx])
    lo95, hi95 = percentile_ci(vals, 0.95)
    lo90, hi90 = percentile_ci(vals, 0.90)
    return {"point": float(metric(y, p)), "mean": float(vals.mean()), "lower95": lo95, "upper95": hi95,
            "lower90": lo90, "upper90": hi90, "n_boot": int(len(boot_idx))}


def bootstrap_ci(y, p, metric=macro_auc, boot_idx=None, n_boot=1000, seed=0, alpha=0.05):
    s = bootstrap_summary(y, p, metric, boot_idx, n_boot, seed)
    if alpha == 0.05:
        return s["point"], s["lower95"], s["upper95"]
    vals = np.array([metric(y[i], p[i]) for i in (boot_idx if boot_idx is not None else bootstrap_indices(y, n_boot, seed))])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return s["point"], float(lo), float(hi)


def paired_diff_ci(y, p_a, p_b, metric=macro_auc, boot_idx=None, n_boot=1000, seed=0, alpha=0.05):
    """CI for metric(A) - metric(B) on identical resamples (the H1 test in the frozen grid)."""
    if boot_idx is None:
        boot_idx = bootstrap_indices(y, n_boot, seed)
    d = np.array([metric(y[i], p_a[i]) - metric(y[i], p_b[i]) for i in boot_idx])
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, p_a) - metric(y, p_b)), float(lo), float(hi)
