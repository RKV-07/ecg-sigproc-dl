import math

import numpy as np
import pytest
import torch
from torch import nn

from ecgbench import windows as W
from ecgbench.models import build_model
from ecgbench.train import TrainConfig, annealing_cos, fit, one_cycle, predict, steps_per_epoch

pytestmark = pytest.mark.unit


# ======================================================================= windows
def test_eval_windows_match_upstream_chunking():
    assert W.eval_starts(1000, 250, 125) == [0, 125, 250, 375, 500, 625, 750]  # the chunk at 875 is dropped
    assert W.eval_starts(250, 250, 125) == [0]
    assert W.eval_starts(300, 250, 125) == [0]


def test_crop_offsets_upstream_never_draws_last_start():
    rng = np.random.default_rng(0)
    o = W.crop_offsets(rng, 200_000, 1000, 250, "upstream")
    assert o.min() == 0 and o.max() == 749  # offset 750 never drawn (inherited off-by-one)
    assert W.crop_offsets(np.random.default_rng(0), 200_000, 1000, 250, "full").max() == 750
    assert np.all(W.crop_offsets(rng, 5, 250, 250) == 0)  # equal lengths: no randomness
    with pytest.raises(ValueError):
        W.crop_offsets(rng, 3, 100, 250)


def test_take_crops_and_windows_values():
    x = np.arange(2 * 3 * 1000, dtype=np.float32).reshape(2, 3, 1000)
    c = W.take_crops(x, np.array([0, 749]), 250)
    assert c.shape == (2, 3, 250) and np.array_equal(c[1], x[1, :, 749:999]) and np.array_equal(c[0], x[0, :, :250])
    w, nw = W.eval_windows(x, 250, 125)
    assert nw == 7 and w.shape == (14, 3, 250)
    assert np.array_equal(w[0], x[0, :, :250]) and np.array_equal(w[6], x[0, :, 750:]) and np.array_equal(w[7], x[1, :, :250])


def test_aggregate_max_is_record_major():
    p = np.arange(2 * 7 * 3, dtype=float).reshape(14, 3)
    out = W.aggregate_max(p, 7)
    assert out.shape == (2, 3) and np.array_equal(out[0], p[6]) and np.array_equal(out[1], p[13])


# ======================================================================= schedule vs fastai replay
def _fastai_replay(total, lr_max, pct_start=0.3, div=25.0, final_div=None, moms=(0.95, 0.85)):
    """Literal re-statement of fastai 1.0.61 callbacks/one_cycle.py + callback.py Scheduler:
    values are set in on_train_begin, then updated in on_batch_end AFTER each optimiser step."""
    final_div = div * 1e4 if final_div is None else final_div  # one_cycle.py:14
    a1 = int(total * pct_start)  # :29-31
    a2 = total - a1
    cos = lambda s, e, p: e + (s - e) / 2 * (math.cos(math.pi * p) + 1)  # callback.py:364-367

    class Sched:
        def __init__(self, start, end, n_iter):
            self.start, self.end, self.n_iter, self.n = start, end, n_iter, 0

        def step(self):  # callback.py:387-390
            self.n += 1
            return cos(self.start, self.end, self.n / self.n_iter)

        @property
        def is_done(self):
            return self.n >= self.n_iter

    low = lr_max / div
    lr_s = [Sched(low, lr_max, a1), Sched(lr_max, lr_max / final_div, a2)]
    mo_s = [Sched(moms[0], moms[1], a1), Sched(moms[1], moms[0], a2)]
    lr, mom, idx = lr_s[0].start, mo_s[0].start, 0
    used = []
    for _ in range(total):
        used.append((lr, mom))  # this batch's optimiser step uses the current values
        assert idx < 2
        lr, mom = lr_s[idx].step(), mo_s[idx].step()
        if lr_s[idx].is_done:
            idx += 1
    return np.array(used)


@pytest.mark.parametrize("total", [10, 137, 1000, 5000])
@pytest.mark.parametrize("lr_max", [1e-2, 3e-3])
def test_one_cycle_equals_fastai_state_machine(total, lr_max):
    lr, mom = one_cycle(total, lr_max)
    ref = _fastai_replay(total, lr_max)
    assert np.allclose(lr, ref[:, 0], rtol=0, atol=1e-15)
    assert np.allclose(mom, ref[:, 1], rtol=0, atol=1e-15)


def test_one_cycle_landmarks():
    total, lr_max = 1000, 1e-2
    lr, mom = one_cycle(total, lr_max)
    a1 = int(total * 0.3)
    assert lr[0] == pytest.approx(lr_max / 25) and mom[0] == pytest.approx(0.95)
    assert lr[a1] == pytest.approx(lr_max) and mom[a1] == pytest.approx(0.85)
    assert lr.argmax() == a1 and mom.argmin() == a1
    assert lr[-1] > lr_max / 250_000 and lr[-1] < 1e-3 * lr_max  # approaches lr_max/250000 from above
    assert np.all(np.diff(lr[: a1 + 1]) > 0) and np.all(np.diff(lr[a1:]) < 0)


def test_steps_per_epoch_drops_last_batch():
    assert steps_per_epoch(10, 4) == 2 and steps_per_epoch(17_441, 128) == 136 and steps_per_epoch(128, 128) == 1


# ======================================================================= optimiser, replayed by hand
def _tiny(c=2, t=20, k=3, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(c * t, k))


def test_fit_equals_manual_decoupled_wd_adam_replay():
    """10 steps of fit() == an explicit implementation: p *= (1 - wd*lr); Adam(betas=(mom_k, 0.99), eps=1e-8)."""
    c, t, k, bs = 2, 20, 3, 4
    n = bs * 10
    rng = np.random.default_rng(5)
    x = rng.standard_normal((n, c, t)).astype(np.float32)
    y = (rng.random((n, k)) < 0.5).astype(np.float32)
    cfg = TrainConfig(epochs=1, bs=bs, win=t, stride=t, seed=7, lr=5e-2, wd=1e-1)

    model = _tiny(c, t, k)
    ref = _tiny(c, t, k)
    ref.load_state_dict(model.state_dict())
    fit(model, x, y, cfg)

    lr_arr, mom_arr = one_cycle(10, cfg.lr, cfg.pct_start, cfg.div_factor, cfg.final_div, cfg.moms)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed)).numpy()
    m1 = [torch.zeros_like(p) for p in ref.parameters()]
    v = [torch.zeros_like(p) for p in ref.parameters()]
    for step in range(10):
        idx = perm[step * bs:(step + 1) * bs]
        loss = nn.functional.binary_cross_entropy_with_logits(ref(torch.from_numpy(x[idx])), torch.from_numpy(y[idx]))
        grads = torch.autograd.grad(loss, list(ref.parameters()))
        lr, b1, b2 = float(lr_arr[step]), float(mom_arr[step]), cfg.beta2
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(ref.parameters(), grads)):
                p.mul_(1 - cfg.wd * lr)
                m1[i] = b1 * m1[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                mhat = m1[i] / (1 - b1 ** (step + 1))  # torch uses the CURRENT beta1 in the correction
                vhat = v[i] / (1 - b2 ** (step + 1))
                p.sub_(lr * mhat / (vhat.sqrt() + 1e-8))
    for p, q in zip(model.parameters(), ref.parameters()):
        assert torch.allclose(p, q, atol=2e-6, rtol=1e-5), (p - q).abs().max().item()


def test_weight_decay_hits_every_parameter_including_bn_and_bias():
    """With zero gradients Adam's update is zero, so each parameter must shrink by exactly (1 - wd*lr)."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv1d(2, 4, 3), nn.BatchNorm1d(4), nn.Flatten(), nn.Linear(4 * 18, 2))
    for p in m[-1].parameters():
        p.data.zero_()  # logits are exactly 0 -> gradient to everything before is 0
    before = {k: v.clone() for k, v in m.named_parameters()}
    x = np.random.default_rng(0).standard_normal((4, 2, 20)).astype(np.float32)
    y = np.zeros((4, 2), np.float32)
    cfg = TrainConfig(epochs=1, bs=4, win=20, stride=20, lr=1e-2, wd=1e-2)
    fit(m, x, y, cfg)
    lr0 = one_cycle(1, cfg.lr)[0][0]
    # the output layer receives gradients; everything before it must only decay
    for name in ("0.weight", "0.bias", "1.weight", "1.bias"):
        assert torch.allclose(dict(m.named_parameters())[name], before[name] * (1 - cfg.wd * lr0), rtol=1e-6, atol=1e-8), name


def test_training_is_deterministic_and_seed_dependent():
    x = np.random.default_rng(0).standard_normal((24, 2, 40)).astype(np.float32)
    y = (np.random.default_rng(1).random((24, 3)) < 0.5).astype(np.float32)

    def run(seed):
        m = _tiny(2, 30, 3)  # crops are 30 samples long
        fit(m, x, y, TrainConfig(epochs=3, bs=8, win=30, stride=10, seed=seed))
        return torch.cat([p.flatten() for p in m.parameters()])

    a, b, c = run(1), run(1), run(2)
    assert torch.equal(a, b) and not torch.allclose(a, c)


def test_resume_after_interruption_equals_straight_run(tmp_path):
    x = np.random.default_rng(0).standard_normal((24, 12, 250)).astype(np.float32)
    y = (np.random.default_rng(1).random((24, 5)) < 0.5).astype(np.float32)
    cfg = TrainConfig(epochs=4, bs=8, seed=3)

    def fresh():
        torch.manual_seed(11)
        return build_model("resnet1d_wang", 5, 12)

    straight = fresh()
    fit(straight, x, y, cfg)

    interrupted = fresh()
    fit(interrupted, x, y, cfg, run_dir=tmp_path, stop_after_epoch=2)  # "Colab disconnect" after epoch 2
    resumed = fresh()  # new process: fresh model, then resume from the checkpoint
    hist = fit(resumed, x, y, cfg, run_dir=tmp_path)
    assert [h["epoch"] for h in hist] == [1, 2, 3, 4]
    for (ka, a), (kb, b) in zip(straight.state_dict().items(), resumed.state_dict().items()):
        assert ka == kb and torch.allclose(a.float(), b.float(), atol=1e-6, rtol=1e-5), ka


def test_resume_refuses_changed_config(tmp_path):
    x = np.zeros((8, 2, 40), np.float32)
    y = np.zeros((8, 3), np.float32)
    cfg = TrainConfig(epochs=2, bs=4, win=30, stride=10)
    fit(_tiny(2, 30, 3), x, y, cfg, run_dir=tmp_path, stop_after_epoch=1)
    with pytest.raises(ValueError):
        fit(_tiny(2, 30, 3), x, y, TrainConfig(epochs=2, bs=4, win=30, stride=10, lr=1e-3), run_dir=tmp_path)


# ======================================================================= prediction
def test_predict_is_sigmoid_then_max_over_windows():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Flatten(), nn.Linear(2 * 50, 4))
    x = np.random.default_rng(0).standard_normal((5, 2, 120)).astype(np.float32)
    got = predict(m, x, win=50, stride=25)
    starts = W.eval_starts(120, 50, 25)
    assert starts == [0, 25, 50, 70][:3] or len(starts) == 3  # 0, 25, 50 (a chunk at 75 would be too short)
    want = np.stack([
        np.max([torch.sigmoid(m(torch.from_numpy(x[i:i + 1, :, s:s + 50]))).detach().numpy()[0] for s in starts], axis=0)
        for i in range(5)])
    assert got.shape == (5, 4) and np.allclose(got, want, atol=1e-6)
    assert np.all((got >= 0) & (got <= 1))


def test_predict_uses_eval_mode():
    m = build_model("resnet1d_wang", 5, 12)
    x = np.random.default_rng(0).standard_normal((4, 12, 250)).astype(np.float32)
    m.train()
    a = predict(m, x)
    assert not m.training
    assert np.array_equal(a, predict(m, x))  # no dropout noise, BN uses running stats
