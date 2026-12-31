"""End-to-end plumbing of the ported benchmark on synthetic ECGs: real resnet1d_wang + faithful
trainer + windowed prediction + metrics. Synthetic only; no reported number comes from here."""
import time

import numpy as np
import pytest
import torch

from ecgbench.metrics import macro_auc
from ecgbench.models import build_model
from ecgbench.train import TrainConfig, fit, predict
from ecgfe import frontends
from ecgfe.synth import make_synthetic_ecg


def _data(n_tr=160, n_va=64):
    xtr, ytr = make_synthetic_ecg(n_tr, seed=20)
    xva, yva = make_synthetic_ecg(n_va, seed=21)
    return xtr, ytr, xva, yva


def _run(name, front, ytr_override=None, epochs=6, seed=1):
    xtr, ytr, xva, yva = _data()
    ftr, fva = frontends.apply(front, xtr), frontends.apply(front, xva)
    norm = frontends.ChannelNormalizer().fit(ftr)
    ftr, fva = norm.transform(ftr), norm.transform(fva)
    torch.manual_seed(seed)
    model = build_model(name, ytr.shape[1], ftr.shape[1])
    fit(model, ftr, ytr if ytr_override is None else ytr_override, TrainConfig(epochs=epochs, bs=32, seed=seed, lr=1e-2))
    return macro_auc(yva, predict(model, fva))


@pytest.mark.smoke
def test_ported_wang_learns_and_beats_shuffled_labels():
    t0 = time.time()
    real = _run("resnet1d_wang", "F1")
    ytr = _data()[1]
    shuffled = [_run("resnet1d_wang", "F1", ytr[np.random.default_rng(50 + s).permutation(len(ytr))], seed=s + 1) for s in range(2)]
    assert real > 0.7, real
    assert real - np.mean(shuffled) > 0.10, (real, shuffled)
    assert time.time() - t0 < 300


@pytest.mark.e2e
@pytest.mark.parametrize("front", ["F0", "F3", "F5", "F6"])
def test_backbone_accepts_every_front_end_channel_count(front):
    xtr, ytr, xva, yva = _data(64, 32)
    ftr = frontends.ChannelNormalizer().fit(frontends.apply(front, xtr)).transform(frontends.apply(front, xtr))
    model = build_model("resnet1d_wang", 5, ftr.shape[1])
    fit(model, ftr, ytr, TrainConfig(epochs=1, bs=32))
    p = predict(model, ftr[:8])
    assert p.shape == (8, 5) and np.isfinite(p).all()


@pytest.mark.e2e
def test_xresnet_trains_one_epoch_and_predicts():
    xtr, ytr, _, _ = _data(64, 8)
    ftr = frontends.ChannelNormalizer().fit(xtr).transform(xtr)
    model = build_model("xresnet1d101", 5, 12)
    hist = fit(model, ftr, ytr, TrainConfig(epochs=1, bs=32))
    assert np.isfinite(hist[0]["train_loss"])
    assert predict(model, ftr[:4]).shape == (4, 5)
