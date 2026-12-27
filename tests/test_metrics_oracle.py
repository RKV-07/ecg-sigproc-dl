"""Oracle tests: our metrics must reproduce upstream's committed exp0 results (task 'all',
xresnet1d101) to numerical precision. Fixtures come from tools/make_fixtures.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from ecgbench import metrics as M

pytestmark = pytest.mark.unit
FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def ref():
    z = np.load(FIX / "exp0_reference.npz", allow_pickle=False)
    exp = json.loads((FIX / "exp0_expected.json").read_text())
    return z, exp["expected"]


def test_fixture_shapes_match_ptbxl_folds(ref):
    z, _ = ref
    assert z["y_val"].shape == (2193, 71) and z["y_test"].shape == (2203, 71)  # PTB-XL folds 9 and 10
    assert z["boot_val"].shape == (100, 2193) and z["boot_test"].shape == (100, 2203)  # upstream used 100 draws
    assert set(np.unique(z["y_val"])) == {0, 1}
    assert 0.0 <= z["p_val"].min() and z["p_val"].max() <= 1.0


def test_point_estimates_reproduce_upstream_csv(ref):
    z, exp = ref
    assert M.macro_auc(z["y_val"], z["p_val"]) == pytest.approx(exp["val"]["point"]["macro_auc"], abs=1e-9)
    assert M.fmax_cafa(z["y_val"], z["p_val"]) == pytest.approx(exp["val"]["point"]["Fmax"], abs=1e-9)
    assert M.macro_auc(z["y_test"], z["p_test"]) == pytest.approx(exp["test"]["point"]["macro_auc"], abs=1e-9)


def test_bootstrap_columns_reproduce_upstream_csv_with_shipped_ids(ref):
    z, exp = ref
    ids = z["boot_val"].astype(np.int64)
    auc = np.array([M.macro_auc(z["y_val"][i], z["p_val"][i]) for i in ids])
    fm = np.array([M.fmax_cafa(z["y_val"][i], z["p_val"][i]) for i in ids])
    for name, v in (("macro_auc", auc), ("Fmax", fm)):
        e = exp["val"]
        assert v.mean() == pytest.approx(e["mean"][name], abs=1e-9)
        # upstream CI columns are the 5th and 95th percentiles (a 90% interval)
        lo, hi = M.percentile_ci(v, 0.90)
        assert lo == pytest.approx(e["lower"][name], abs=1e-9) and hi == pytest.approx(e["upper"][name], abs=1e-9)
    ids_t = z["boot_test"].astype(np.int64)
    auc_t = np.array([M.macro_auc(z["y_test"][i], z["p_test"][i]) for i in ids_t])
    lo, hi = M.percentile_ci(auc_t, 0.90)
    assert (lo, hi) == pytest.approx((exp["test"]["lower"]["macro_auc"], exp["test"]["upper"]["macro_auc"]), abs=1e-9)


def _fmax_naive(y, p, n=100):
    """Independent, loop-based implementation of the same definition (no vectorisation)."""
    thr = np.arange(0.0, 1.01, 1.0 / n, float)
    best = -1.0
    for t in thr:
        precs, recs = [], []
        for yi, pi in zip(y, p):
            pred = {j for j, v in enumerate(pi) if v >= t}
            true = {j for j, v in enumerate(yi) if v > 0.5}
            tp = len(pred & true)
            if pred:
                precs.append(tp / len(pred))
            recs.append(tp / len(true))
        if not precs:
            continue
        pr, rc = np.mean(precs), np.mean(recs)
        if pr + rc > 0:
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


def test_fmax_matches_independent_implementation():
    rng = np.random.default_rng(0)
    y = (rng.random((60, 6)) < 0.3).astype(int)
    y[y.sum(1) == 0, 0] = 1
    p = np.clip(0.5 * y + rng.random(y.shape) * 0.7, 0, 1)
    assert M.fmax_cafa(y, p) == pytest.approx(_fmax_naive(y, p), abs=1e-12)


def test_fmax_edge_cases():
    y = np.eye(4, dtype=int)
    assert M.fmax_cafa(y, y.astype(float)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        M.fmax_cafa(np.zeros((3, 3), dtype=int), np.zeros((3, 3)))


def test_bootstrap_indices_seeded_and_valid():
    rng = np.random.default_rng(1)
    y = (rng.random((200, 5)) < 0.1).astype(int)
    a, b = M.bootstrap_indices(y, 20, seed=7), M.bootstrap_indices(y, 20, seed=7)
    assert np.array_equal(a, b) and not np.array_equal(a, M.bootstrap_indices(y, 20, seed=8))
    for idx in a:
        s = y[idx].sum(0)
        assert (s > 0).all() and (s < len(y)).all()


def test_frozen_ids_refuse_overwrite_and_detect_tampering(tmp_path):
    ids = M.bootstrap_indices((np.random.default_rng(0).random((50, 3)) < 0.4).astype(int), 5, seed=1)
    p = tmp_path / "ids.npy"
    M.save_frozen_ids(p, ids, seed=1)
    assert np.array_equal(M.load_frozen_ids(p), ids)
    with pytest.raises(FileExistsError):
        M.save_frozen_ids(p, ids, seed=1)
    np.save(p, ids[::-1].copy())  # tamper
    with pytest.raises(ValueError):
        M.load_frozen_ids(p)


def test_percentile_levels_and_summary():
    v = np.arange(1001, dtype=float)
    assert M.percentile_ci(v, 0.95) == pytest.approx((25.0, 975.0))
    assert M.percentile_ci(v, 0.90) == pytest.approx((50.0, 950.0))
    rng = np.random.default_rng(0)
    y = (rng.random((300, 3)) < 0.3).astype(int)
    p = np.clip(0.5 * y + rng.random(y.shape) * 0.8, 0, 1)
    s = M.bootstrap_summary(y, p, n_boot=50, seed=0)
    assert s["lower95"] <= s["lower90"] <= s["point"] <= s["upper90"] <= s["upper95"] or s["lower95"] <= s["point"] <= s["upper95"]
    assert s["n_boot"] == 50


def test_ecgfe_reexports_same_functions():
    from ecgfe import metrics as old
    assert old.fmax is M.fmax_cafa and old.macro_auc is M.macro_auc
