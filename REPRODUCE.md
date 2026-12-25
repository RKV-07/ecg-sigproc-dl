# Reproduce

Everything below runs on a CPU laptop with synthetic data. Nothing here touches PTB-XL yet, and no reported number comes from these tests.

```bash
make setup          # venv + numpy/scipy/sklearn/pywavelets/torch (CPU)
make test           # 30 fast unit tests (FrFT properties, front-end shapes, noise SNR, metrics, selection rule, frozen-grid hash)
make smoke          # tiny synthetic end-to-end pass + shuffled-label negative control (~10-20 s)
make e2e            # all front ends F0-F9 through screening, the frozen selection rule, and the full robustness condition list (~15 s)
make freeze-check   # the frozen grid note must still match notes/grid_v1.sha256
```

Last run (2026-12-25, 4-core CPU): `pytest -q` gave 32 passed in about 17 s.

## What is frozen
`notes/02_experiment_grid.md` (v1, approved 2026-12-25). Its SHA-256 is in `notes/grid_v1.sha256`; `configs/grid_v1.yaml` is the machine-readable copy. Changes go in `notes/deviation_log.md` and create a v2.

## Not built yet (needs your go-ahead for data)
- PTB-XL download (100 Hz only) and the benchmark repo's models/metrics port.
- S0 reproduction of the paper's raw baseline, S1 screening, S2 final runs, S3 real-data robustness (incl. MIT-BIH NST noise), S4 ablation.
- Colab notebook for the heavy runs.

## Layout
```
src/ecgfe/   frft.py frontends.py noise.py metrics.py models.py pipeline.py synth.py
tests/       test_units.py test_pipeline.py test_grid_frozen.py
configs/     grid_v1.yaml
notes/       01 paper note, 02 frozen grid, deviation_log.md, grid_v1.sha256
```
