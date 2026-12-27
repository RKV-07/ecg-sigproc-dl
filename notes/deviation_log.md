# Deviation log

Entries are appended with date, what changed, and why. Nothing has been run on real data yet.

- 2026-12-25: implementation note, not a deviation. F8 is specified as 84 channels = F0 (12) + F1 (12) + F3 (60). F3 already contains the raw channels, so raw appears twice in F8. Implemented exactly as frozen.
- 2026-12-25: test-design note, not a grid deviation. The smoke test uses a shuffled-label negative control instead of a fixed AUC threshold alone, because the synthetic low-amplitude label is separable by any amplitude-sensitive network (untrained nets scored AUC 0.0 or 1.0 on it).
- 2026-12-28: DECISIONS recorded after the upstream-code audit (these clarify the frozen grid, which did not name a dataset version or metric details; they do not edit it).
  1. Dataset: reproduce S0 on PTB-XL v1.0.1 (the paper's version; contains duplicate ECGs, some across folds, removed in v1.0.2/1.0.3). Main experiments on v1.0.3. The raw-baseline gap between versions is reported.
  2. Fidelity: the raw baseline is a faithful port of upstream (global scalar normalisation, crop offsets 0..749, last-epoch weights, same head). Fixes and per-channel normalisation are separate labelled arms.
  3. Scope: resnet1d_wang and xresnet1d101 on PTB-XL only. ICBEB, Wavelet+NN, finetuning, LSTM/GRU/Inception/FCN, ensemble and naive are dropped.
  4. Metrics: macro AUC primary. Fmax = sample-centric CAFA F_max recovered from upstream git history (commit 6f566dc^); reproduces upstream's committed exp0 val values to 1e-9. It is not the beta=2 challenge metric. Own seeded bootstrap (1000 draws, frozen ids), reported at 95% and 90% (upstream code used 100 draws and the 5/95 percentiles although the paper text says 95%).
  5. Acceptance for "reproduced": mean test macro AUC over 3 seeds inside the paper's 95% CI.
  6. License: GPL-3.0 (derivative of upstream).
- 2026-12-28: upstream's own tests/test_utils.py is not fixed or run: we do not vendor upstream, so its test suite is out of scope; our oracle tests replace it.
- 2026-12-28: oracle-test limitation: giving samples with no prediction precision 0 instead of excluding them gives the identical Fmax on exp0, so this convention is not pinned by the test (it does not affect Fmax there, because every sample is covered at the optimal threshold).
