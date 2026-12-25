"""Training loop, window-based prediction (paper's protocol), screening and the frozen selection rule."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import frontends
from .metrics import macro_auc
from .models import TinyNet


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def git_commit(root: Path | None = None) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def fit(model, xtr, ytr, epochs=3, lr=3e-3, bs=32, win=500, seed=1):
    """Random-window training with BCE + AdamW + 1-cycle, mirroring the paper's recipe."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    xt, yt = torch.from_numpy(xtr), torch.from_numpy(ytr)
    n = len(xt)
    steps = epochs * ((n + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            start = int(torch.randint(0, xt.shape[-1] - win + 1, (1,), generator=g))
            loss = loss_fn(model(xt[idx][..., start:start + win]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        history.append(total / n)
    return history


@torch.no_grad()
def predict(model, x, win=500, bs=64):
    """Half-overlapping windows, element-wise max over windows (paper's test-time protocol)."""
    model.eval()
    t = x.shape[-1]
    starts = list(range(0, t - win + 1, win // 2))
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs])
        probs = torch.stack([torch.sigmoid(model(xb[..., s:s + win])) for s in starts])
        out.append(probs.amax(0).numpy())
    return np.concatenate(out)


def run_one(front_id, data, seed=1, epochs=3, width=16, win=500):
    """Train/evaluate one front end on the VALIDATION fold. Returns (row, model, normalizer)."""
    xtr, ytr, xva, yva = data
    ftr, fva = frontends.apply(front_id, xtr), frontends.apply(front_id, xva)
    norm = frontends.ChannelNormalizer().fit(ftr)  # train statistics only
    ftr, fva = norm.transform(ftr), norm.transform(fva)
    model = TinyNet(ftr.shape[1], ytr.shape[1], width=width, sinc=(front_id == "F9"))
    hist = fit(model, ftr, ytr, epochs=epochs, seed=seed, win=win)
    auc = macro_auc(yva, predict(model, fva, win=win))
    cfg = {"front": front_id, "seed": seed, "epochs": epochs, "width": width, "win": win}
    row = {**cfg, "val_auc": auc, "final_loss": hist[-1], "channels": int(ftr.shape[1]), "config_hash": config_hash(cfg), "commit": git_commit(Path(__file__).parent)}
    return row, model, norm


def run_screen(front_ids, data, seed=1, epochs=3, **kw):
    return [run_one(f, data, seed=seed, epochs=epochs, **kw)[0] for f in front_ids]


def select_top(rows, k=3, tie=0.002, always=("F0", "F1")):
    """Frozen selection rule (grid section 5).

    Take the top-k front ends by validation AUC. Front ends clearly above the k-th place
    (by more than `tie`) are chosen outright. Remaining slots go to the group within `tie`
    of the k-th place, cheapest first (fewest channels, then higher AUC). F0 and F1 are
    always added for comparison.
    """
    ranked = sorted(rows, key=lambda r: -r["val_auc"])
    cut = ranked[min(k, len(ranked)) - 1]["val_auc"]
    chosen = [r for r in ranked if r["val_auc"] > cut + tie]
    group = sorted(
        (r for r in ranked if abs(r["val_auc"] - cut) <= tie or r["val_auc"] > cut + tie and r not in chosen),
        key=lambda r: (r["channels"], -r["val_auc"]),
    )
    for r in group:
        if len(chosen) >= k:
            break
        if r not in chosen:
            chosen.append(r)
    ids = [r["front"] for r in chosen[:k]]
    for a in always:
        if a not in ids and any(r["front"] == a for r in rows):
            ids.append(a)
    return ids


def write_rows(rows, path):
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
