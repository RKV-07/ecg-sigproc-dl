"""Plain-PyTorch trainer reproducing fastai 1.0.61's `Learner(...).fit_one_cycle(50, 1e-2)` as used by
upstream for resnet1d_wang / xresnet1d101. Every default below was read from the fastai source
(see notes/deviation_log.md and tests/test_train.py, which replays fastai's scheduler state machine):

  * optimiser: torch.optim.Adam, betas=(0.9, 0.99) (fastai's "AdamW"), eps=1e-8, Adam weight_decay=0
  * weight decay: DECOUPLED, p *= 1 - wd*lr before every step, on ALL parameters (bn_wd=True), wd=1e-2
  * schedule (OneCycleScheduler): n = floor(N/bs)*epochs steps; phase 1 = int(0.3*n) steps with cosine
    lr from lr_max/25 to lr_max and momentum (Adam beta1) 0.95 -> 0.85; phase 2 = the rest, lr_max to
    lr_max/250000 and momentum 0.85 -> 0.95. lr(k) is the value used for batch k (0-indexed).
  * batches: size 128, shuffled, last partial batch dropped; BCE-with-logits (mean); no clipping
  * the LAST epoch's weights are the result (no checkpoint selection)
Not reproduced on purpose: lr_find (plot only; it only consumed RNG) and fastai's data loader RNG.
Nothing in upstream is seeded; here every source of randomness is, and the state is checkpointed so a
Colab disconnect can resume bit-for-bit (CPU).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .windows import aggregate_max, crop_offsets, eval_windows, take_crops


@dataclass
class TrainConfig:
    epochs: int = 50
    bs: int = 128
    lr: float = 1e-2
    wd: float = 1e-2
    win: int = 250
    stride: int = 125
    seed: int = 1
    pct_start: float = 0.3
    div_factor: float = 25.0
    final_div: float | None = None  # None -> div_factor * 1e4, as in fastai
    moms: tuple = (0.95, 0.85)
    beta2: float = 0.99
    crop_mode: str = "upstream"  # "upstream" keeps the offset-750 off-by-one; "full" fixes it
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, default=str)


# ------------------------------------------------------------------ schedule
def annealing_cos(start: float, end: float, pct: float) -> float:
    return end + (start - end) / 2 * (math.cos(math.pi * pct) + 1)


def one_cycle(total_steps: int, lr_max: float, pct_start: float = 0.3, div_factor: float = 25.0,
              final_div: float | None = None, moms=(0.95, 0.85)):
    """Return (lr, mom) arrays of length total_steps: the values used for each batch k = 0..total_steps-1."""
    final_div = div_factor * 1e4 if final_div is None else final_div
    a1 = int(total_steps * pct_start)
    a2 = total_steps - a1
    low = lr_max / div_factor
    lr = np.empty(total_steps)
    mom = np.empty(total_steps)
    for k in range(total_steps):
        if k <= a1:
            pct = k / a1 if a1 else 1.0
            lr[k], mom[k] = annealing_cos(low, lr_max, pct), annealing_cos(moms[0], moms[1], pct)
        else:
            pct = (k - a1) / a2
            lr[k], mom[k] = annealing_cos(lr_max, lr_max / final_div, pct), annealing_cos(moms[1], moms[0], pct)
    return lr, mom


def steps_per_epoch(n: int, bs: int) -> int:
    return n // bs  # train loader uses drop_last=True


# ------------------------------------------------------------------ training
def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state(gen: torch.Generator, np_rng: np.random.Generator) -> dict:
    return {"torch_gen": gen.get_state(), "torch_global": torch.get_rng_state(), "numpy": np_rng.bit_generator.state}


def _set_rng_state(gen: torch.Generator, np_rng: np.random.Generator, st: dict) -> None:
    gen.set_state(st["torch_gen"])
    torch.set_rng_state(st["torch_global"])
    np_rng.bit_generator.state = st["numpy"]


def fit(model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, cfg: TrainConfig,
        run_dir: str | Path | None = None, stop_after_epoch: int | None = None, log=None) -> list[dict]:
    """Train `model` on (N, C, T) float32 inputs and (N, K) multi-hot float32 targets.

    If run_dir is given, a checkpoint is written after every epoch and an existing one is resumed.
    `stop_after_epoch` is for tests (simulates an interrupted run)."""
    device = torch.device(cfg.device)
    model.to(device)
    n, _, t = x_train.shape
    spe = steps_per_epoch(n, cfg.bs)
    if spe == 0:
        raise ValueError(f"batch size {cfg.bs} larger than the training set ({n})")
    total = spe * cfg.epochs
    lr_arr, mom_arr = one_cycle(total, cfg.lr, cfg.pct_start, cfg.div_factor, cfg.final_div, cfg.moms)

    opt = torch.optim.Adam(model.parameters(), lr=lr_arr[0], betas=(cfg.moms[0], cfg.beta2), eps=1e-8, weight_decay=0.0)
    gen = torch.Generator().manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)  # dropout and any other global-RNG consumer
    loss_fn = nn.BCEWithLogitsLoss()
    history: list[dict] = []
    start_epoch = 0

    ckpt_path = None
    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(cfg.to_json() + "\n")
        ckpt_path = run_dir / "last.pt"
        if ckpt_path.exists():
            st = torch.load(ckpt_path, map_location=device, weights_only=True)
            if st["config"] != cfg.to_json():
                raise ValueError("checkpoint was written with a different config; refusing to resume")
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            _set_rng_state(gen, np_rng, st["rng"])
            history, start_epoch = st["history"], st["epoch"]

    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train)
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        offs = crop_offsets(np_rng, n, t, cfg.win, cfg.crop_mode)
        running = 0.0
        for b in range(spe):
            k = epoch * spe + b
            idx = perm[b * cfg.bs:(b + 1) * cfg.bs].numpy()
            xb = torch.from_numpy(take_crops(x_train[idx], offs[idx], cfg.win)).to(device)
            yb = yt[idx].to(device)
            lr, mom = float(lr_arr[k]), float(mom_arr[k])
            for g in opt.param_groups:
                g["lr"] = lr
                g["betas"] = (mom, cfg.beta2)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():  # decoupled weight decay on every parameter, then the Adam step
                for p in model.parameters():
                    p.mul_(1 - cfg.wd * lr)
            opt.step()
            running += loss.item()
        history.append({"epoch": epoch + 1, "train_loss": running / spe, "lr_end": lr, "mom_end": mom})
        if log:
            log(history[-1])
        if ckpt_path is not None:
            _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": _rng_state(gen, np_rng),
                          "history": history, "epoch": epoch + 1, "config": cfg.to_json()}, ckpt_path)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            break
    return history


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, win: int = 250, stride: int = 125, bs: int = 256,
            device: str = "cpu") -> np.ndarray:
    """Record-level probabilities: sigmoid on each half-overlapping window, then max over windows."""
    model.to(device).eval()
    windows, nw = eval_windows(x, win, stride)
    out = []
    for i in range(0, len(windows), bs):
        out.append(torch.sigmoid(model(torch.from_numpy(windows[i:i + bs]).to(device))).cpu().numpy())
    return aggregate_max(np.concatenate(out), nw)
