# Reproduce

Everything below runs on a CPU laptop with synthetic data. Nothing here touches PTB-XL yet, and no reported number comes from these tests.

```bash
make setup          # venv + numpy/scipy/sklearn/pywavelets/torch (CPU)
make test           # fast unit tests: FrFT, front ends, noise, metrics (oracle vs upstream), backbones (parity vs upstream), windows, trainer, frozen-grid hash
make smoke          # tiny synthetic end-to-end pass + shuffled-label negative control (~10-20 s)
make e2e            # all front ends F0-F9 through screening, the frozen selection rule, and the full robustness condition list (~15 s)
make freeze-check   # the frozen grid note must still match notes/grid_v1.sha256
```

Last run (2026-12-31, 4-core CPU): `pytest -q` gave **94 passed in about 62 s**.

## What is frozen
`notes/02_experiment_grid.md` (v1, approved 2026-12-25). Its SHA-256 is in `notes/grid_v1.sha256`; `configs/grid_v1.yaml` is the machine-readable copy. Changes go in `notes/deviation_log.md` and create a v2.

## The local port (src/ecgbench/), no data needed
- `metrics.py`: macro AUC, CAFA Fmax, seeded/frozen bootstrap. Reproduces upstream's committed results to 1e-9.
- `models.py`: resnet1d_wang and xresnet1d101 in plain PyTorch 2.x. Parity with upstream's own modules (run under torch 2.x through a fastai shim) on state-dict layout, forward outputs and gradients. Needs the read-only clone in `../reference/upstream` (the oracle tests skip without it).
- `windows.py`: the 250-sample random crop (upstream's offsets 0..749) and the 7 evaluation windows with max aggregation.
- `train.py`: Adam (0.9, 0.99) + decoupled weight decay 1e-2 on all parameters + fastai's one-cycle schedule, checked by replaying fastai's scheduler state machine and a hand-written optimiser step; resumable checkpoints.

## Not built yet
- Data stage (goes last, by decision): PTB-XL v1.0.1 / v1.0.3 download, labels, folds, scaler. Then S0 reproduction on real data, S1 screening, S2 final runs, S3 real-noise robustness, S4 ablation.
- Colab notebook for the heavy runs.

## Layout
```
src/ecgfe/   frft.py frontends.py noise.py metrics.py models.py pipeline.py synth.py
tests/       test_units.py test_pipeline.py test_grid_frozen.py
configs/     grid_v1.yaml
notes/       01 paper note, 02 frozen grid, deviation_log.md, grid_v1.sha256
```
