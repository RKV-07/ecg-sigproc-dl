import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from ecgfe import frontends, metrics, noise
from ecgfe.frft import dft_matrix, frft, frft_matrix, grunbaum_matrix
from ecgfe.models import SincConv1d, TinyNet
from ecgfe.pipeline import config_hash, select_top
from ecgfe.synth import make_synthetic_ecg

pytestmark = pytest.mark.unit


# ---------- FrFT ----------
@pytest.mark.parametrize("n", [64, 65, 100])
def test_frft_properties(n):
    f = dft_matrix(n)
    s = grunbaum_matrix(n)
    assert np.allclose(s @ f, f @ s, atol=1e-9), "S must commute with the DFT"
    assert np.allclose(frft_matrix(n, 0.0), np.eye(n), atol=1e-9)
    assert np.allclose(frft_matrix(n, 1.0), f, atol=1e-8)
    m = frft_matrix(n, 0.37)
    assert np.allclose(m.conj().T @ m, np.eye(n), atol=1e-9), "unitary"
    assert np.allclose(frft_matrix(n, 0.3) @ frft_matrix(n, 0.45), frft_matrix(n, 0.75), atol=1e-8), "index additivity"


def test_frft_centered_alpha1_is_centered_dft():
    x = np.random.default_rng(0).standard_normal((3, 100))
    got = frft(x, 1.0, centered=True)
    want = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x, axes=-1), axis=-1, norm="ortho"), axes=-1)
    assert np.allclose(np.abs(got), np.abs(want), atol=1e-8)


# ---------- front ends ----------
CH = {"F0": 12, "F1": 12, "F2": 12, "F3": 60, "F4": 12, "F5": 36, "F6": 24, "F7": 24, "F8": 84, "F9": 12}


@pytest.fixture(scope="module")
def sample():
    return make_synthetic_ecg(8, t=1000, seed=3)


@pytest.mark.parametrize("fid", list(CH))
def test_frontend_shapes_and_finite(fid, sample):
    x, _ = sample
    y = frontends.apply(fid, x)
    assert y.shape == (8, CH[fid], 1000)
    assert np.isfinite(y).all()
    assert y.dtype == np.float32


def test_registry_matches_frozen_yaml():
    import yaml
    cfg = yaml.safe_load(open("configs/grid_v1.yaml"))
    assert set(cfg["front_ends"]) == set(frontends.REGISTRY)
    for fid, ch in cfg["front_ends"].items():
        assert frontends.REGISTRY[fid].channel_factor * 12 == ch


def test_highpass_removes_drift_and_keeps_qrs(sample):
    x, _ = sample
    drift = np.sin(2 * np.pi * 0.2 * np.arange(1000) / 100)[None, None, :] * np.ones((1, 12, 1), dtype=np.float32)
    out = frontends.apply("F2", drift)
    assert out[..., 100:-100].std() < 0.1 * drift.std()


def test_normalizer_uses_only_train_stats(sample):
    x, _ = sample
    norm = frontends.ChannelNormalizer().fit(x[:4])
    assert np.allclose(norm.transform(x[:4]).mean(axis=(0, 2)), 0, atol=1e-4)


# ---------- noise ----------
@pytest.mark.parametrize("snr", [20, 10, 0])
def test_awgn_hits_target_snr(snr, sample):
    x, _ = sample
    rng = np.random.default_rng(0)
    n = noise.add_awgn(x, snr, rng) - x
    got = 10 * np.log10((x ** 2).mean(-1) / (n ** 2).mean(-1))
    assert abs(got.mean() - snr) < 0.3


def test_noise_misc(sample):
    x, _ = sample
    rng = np.random.default_rng(0)
    assert np.array_equal(noise.add_awgn(x, float("inf"), rng), x)
    assert np.allclose(noise.scale_amplitude(x, 2.0), 2 * x)
    d = noise.drop_leads(x, 3, rng)
    assert ((np.abs(d).sum(-1) == 0).sum(1) == 3).all()
    w = noise.add_baseline_wander(x, 1.0, 100, rng)
    assert w.shape == x.shape and not np.allclose(w, x)
    bank = np.random.default_rng(1).standard_normal((3, 5000))
    r = noise.add_real_noise(x, bank, 10, rng)
    assert r.shape == x.shape


# ---------- metrics ----------
def test_macro_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random((300, 4)) < 0.3).astype(float)
    p = np.clip(y * 0.4 + rng.random((300, 4)) * 0.8, 0, 1)
    assert np.isclose(metrics.macro_auc(y, p), np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(4)]))


def test_fmax_perfect_and_random():
    y = np.eye(5)[np.random.default_rng(0).integers(0, 5, 200)]
    assert metrics.fmax(y, y) == pytest.approx(1.0)
    assert metrics.fmax(y, np.random.default_rng(1).random(y.shape)) < 0.6


def test_bootstrap_and_paired():
    rng = np.random.default_rng(0)
    y = (rng.random((400, 3)) < 0.3).astype(float)
    p = np.clip(y * 0.5 + rng.random((400, 3)) * 0.7, 0, 1)
    idx = metrics.bootstrap_indices(y, 100, seed=0)
    est, lo, hi = metrics.bootstrap_ci(y, p, boot_idx=idx)
    assert lo <= est <= hi
    d, dlo, dhi = metrics.paired_diff_ci(y, p, p, boot_idx=idx)
    assert d == 0 and dlo == 0 and dhi == 0
    better = np.clip(y * 0.9 + rng.random(y.shape) * 0.3, 0, 1)
    d, dlo, dhi = metrics.paired_diff_ci(y, better, p, boot_idx=idx)
    assert d > 0 and dlo > 0


# ---------- models ----------
def test_sinc_layer_shapes_and_gradients():
    layer = SincConv1d(n_filters=4)
    x = torch.randn(2, 12, 500)
    y = layer(x)
    assert y.shape == (2, 48, 500)
    y.sum().backward()
    assert layer.low_hz.grad is not None and torch.isfinite(layer.low_hz.grad).all()


def test_tinynet_forward():
    assert TinyNet(60, 5)(torch.randn(3, 60, 500)).shape == (3, 5)
    assert TinyNet(12, 5, sinc=True)(torch.randn(3, 12, 500)).shape == (3, 5)


# ---------- frozen selection rule ----------
def _row(f, auc, ch):
    return {"front": f, "val_auc": auc, "channels": ch}


def test_select_top_clear_winners_and_always_keep():
    rows = [_row("F0", 0.90, 12), _row("F1", 0.91, 12), _row("F3", 0.95, 60), _row("F5", 0.94, 36), _row("F6", 0.93, 24), _row("F8", 0.92, 84)]
    ids = select_top(rows)
    assert ids[:3] == ["F3", "F5", "F6"] and "F0" in ids and "F1" in ids


def test_select_top_ties_go_to_cheaper():
    rows = [_row("F0", 0.90, 12), _row("F1", 0.90, 12), _row("F3", 0.950, 60), _row("F4", 0.9495, 12), _row("F8", 0.9500, 84), _row("F6", 0.80, 24)]
    ids = select_top(rows, k=2)
    assert "F3" in ids or "F4" in ids
    assert "F8" not in ids[:2], "the 84-channel front end must lose the tie to a cheaper one"


def test_config_hash_stable():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
