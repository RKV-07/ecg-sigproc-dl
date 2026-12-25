import json
import time

import numpy as np
import pytest

from ecgfe import noise
from ecgfe.metrics import macro_auc
from ecgfe.pipeline import predict, run_one, run_screen, select_top, write_rows
from ecgfe.synth import make_synthetic_ecg


def _data(n_tr, n_va):
    xtr, ytr = make_synthetic_ecg(n_tr, seed=10)
    xva, yva = make_synthetic_ecg(n_va, seed=11)
    return xtr, ytr, xva, yva


@pytest.mark.smoke
def test_smoke_end_to_end(tmp_path):
    """Tiny pass: front end -> train-only normalisation -> train -> windows -> AUC -> AWGN sweep -> results file."""
    t0 = time.time()
    data = _data(160, 60)
    row, model, norm = run_one("F1", data, seed=1, epochs=6)
    assert row["channels"] == 12 and np.isfinite(row["val_auc"])
    assert row["val_auc"] > 0.65, f"model did not learn the synthetic task: {row['val_auc']:.3f}"

    # negative control: same recipe with shuffled training labels must do clearly worse.
    # (A fixed threshold alone is weak: the synthetic low-amplitude label is separable by any
    # amplitude-sensitive network, even an untrained one, at AUC 0 or 1 depending on weight sign.)
    xtr, ytr, xva, yva = data
    shuffled = []
    for s in range(3):
        ys = ytr[np.random.default_rng(100 + s).permutation(len(ytr))]
        shuffled.append(run_one("F1", (xtr, ys, xva, yva), seed=s + 1, epochs=6)[0]["val_auc"])
    assert row["val_auc"] - np.mean(shuffled) > 0.10, (row["val_auc"], shuffled)

    # robustness hook: AUC must not improve under heavy noise
    from ecgfe import frontends
    xva, yva = data[2], data[3]
    rng = np.random.default_rng(0)
    aucs = {}
    for snr in [float("inf"), 0]:
        xn = noise.add_awgn(xva, snr, rng)
        aucs[snr] = macro_auc(yva, predict(model, norm.transform(frontends.apply("F1", xn))))
    assert aucs[0] <= aucs[float("inf")] + 0.02

    out = tmp_path / "smoke.csv"
    write_rows([row], out)
    assert out.read_text().startswith("front,seed")
    assert time.time() - t0 < 120


@pytest.mark.e2e
def test_e2e_all_front_ends_screen_select_robust(tmp_path):
    """Every front end F0-F9 through the screening loop, the frozen selection rule, and a robustness sweep."""
    data = _data(200, 80)
    ids = [f"F{i}" for i in range(10)]
    rows = run_screen(ids, data, seed=1, epochs=3)
    assert [r["front"] for r in rows] == ids
    assert all(np.isfinite(r["val_auc"]) for r in rows)
    assert {r["channels"] for r in rows} == {12, 24, 36, 60, 84}
    chosen = select_top(rows)
    assert len(set(chosen)) == len(chosen) and {"F0", "F1"} <= set(chosen) and len(chosen) in (3, 4, 5)

    # reproducibility: same config -> same result
    again = run_screen(["F3"], data, seed=1, epochs=3)[0]
    first = next(r for r in rows if r["front"] == "F3")
    assert again["val_auc"] == pytest.approx(first["val_auc"], abs=1e-6)
    assert again["config_hash"] == first["config_hash"]

    # full frozen robustness condition list on the selected F1 model
    from ecgfe import frontends
    row, model, norm = run_one("F1", data, seed=1, epochs=3)
    xva, yva = data[2], data[3]
    rng = np.random.default_rng(0)
    conds = [("awgn", s, noise.add_awgn(xva, s, rng)) for s in noise.SNRS]
    conds += [("wander", a, noise.add_baseline_wander(xva, a, 100, rng)) for a in noise.BASELINE_AMPS]
    conds += [("scale", s, noise.scale_amplitude(xva, s)) for s in noise.SCALES]
    conds += [("lead_drop", d, noise.drop_leads(xva, d, rng)) for d in noise.DROPS]
    res = []
    for kind, level, xn in conds:
        auc = macro_auc(yva, predict(model, norm.transform(frontends.apply("F1", xn))))
        assert np.isfinite(auc)
        res.append({"kind": kind, "level": str(level), "auc": auc})
    assert len(res) == 6 + 3 + 2 + 2
    (tmp_path / "robust.json").write_text(json.dumps(res))
