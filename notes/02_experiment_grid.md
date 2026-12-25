# Note 02 — Pre-registered experiment grid (FROZEN v1, approved 2026-12-25)

**Frozen before any front-end result was seen.** This file must not change. Its SHA-256 is recorded in `grid_v1.sha256` and checked by `tests/test_grid_frozen.py`. Any change is logged in `deviation_log.md` and makes a new version (v2), never an edit.

Approval covered the grid as drafted. Items 2-4 of section 10 were accepted as written; Colab capacity was not stated, so P1/P2 stay conditional.

Base paper and protocol: see note 01. Folds 1–8 train, fold 9 validation, fold 10 test, 100 Hz, macro AUC primary, Fmax secondary, 1,000-sample bootstrap.

## 1. Hypotheses (falsifiable)
- **H1 (accuracy).** At least one front end beats raw input on the primary task (super-diag) with the same backbone. "Beats" = positive paired-bootstrap 95% CI on the AUC difference, measured on the same test samples.
- **H2 (robustness).** A front end exists whose AUC drops less than raw at 5 dB SNR (AWGN and real noise), by at least 0.02 AUC less loss.
- **H3 (task dependence).** The best front end differs between super-diag and rhythm. A null result (same winner, or raw wins) is reported as such.

## 2. Fixed settings (not tuned per front end)
- Same hyperparameters, epochs and schedule as the paper's raw baseline (read from the repo configs: **VERIFY**). Only the input channel count changes. Not tuning per front end avoids a confound, and is stated as a limitation.
- Per-channel z-scoring uses **train-fold statistics only**.
- Filters and transforms act on each record independently, so no cross-record leakage. Windows are cut after the transform. Test-time windowing and max-aggregation follow the paper.
- Seeds 1, 2, 3 for final runs, seed 1 for screening.

## 3. Front ends (all output channels × time, so the same 1D backbones apply)
| ID | Front end | Channels (12 leads →) | Notes |
|---|---|---|---|
| F0 | Raw (paper baseline) | 12 | reproduction target |
| F1 | Zero-phase Butterworth band-pass 0.5–40 Hz | 12 | classical baseline |
| F2 | High-pass 0.5 Hz only (baseline wander) | 12 | isolates drift removal |
| F3 | DWT db4 band stack, bands D2–D5 + raw | 60 | multi-band |
| F4 | DWT db4 soft-threshold denoise | 12 | denoise, same shape |
| F5 | F1 + Hilbert envelope + Teager energy | 36 | energy channels |
| F6 | Block-FrFT magnitude, α = 0.1 | 12 (+12 raw = 24) | block size 4096-equivalent scaled to 1,000 samples (VERIFY) |
| F7 | Block-FrFT magnitude, α = 0.5 | 24 | |
| F8 | Multi-view: raw + F1 + F3 | 84 | "kitchen sink" control |
| F9 | Learnable SincNet-style first layer | 12 in | "let the network learn it" control |
| F10 | Spectrogram-as-channels (stretch, P2) | 12 × 8 bands | |

**Deliberately excluded:** EMD/VMD (per-signal decomposition of about 262k signals is too slow for the budget), 2D scalogram/CWT CNNs (would break the "same backbone" rule), 50 Hz notch at 100 Hz (50 Hz is the Nyquist frequency, so the filter is meaningless there; it only enters the 500 Hz arm).

## 4. Backbones and tasks
- Backbones: **resnet1d_wang** (best single model on super-diag in the paper) and **xresnet1d101** (best single on rhythm). The second backbone is cut first if time runs short.
- Tasks: super-diag (primary), rhythm (secondary).

## 5. Stages
| Stage | What | Runs |
|---|---|---|
| S0 Reproduce | F0 raw, both backbones, both tasks, seed 1, test fold, compared with the paper's CIs | 4 |
| S1 Screen | F0–F9 on resnet1d_wang, super-diag, seed 1, **validation fold only** (test fold closed) | 10 |
| Selection rule | take the **top 3** front ends by validation AUC (ties within 0.002 go to the cheaper one), always keep F0 and F1 for comparison | 0 |
| S2 Final | 5 front ends × (resnet1d_wang on super-diag + rhythm, xresnet1d101 on super-diag) × 3 seeds, then open the test fold once | 45 |
| S3 Robustness | inference-only evaluation of every S2 model under the noise suite below | 0 training |
| S4 Ablation | best front end: remove one component at a time (channel groups, bands, α, lead subset), resnet1d_wang, super-diag, 3 seeds, validation fold | ~12 |
| S5 500 Hz arm (P2) | F0, F1 plus the two best frequency-domain front ends at 500 Hz, resnet1d_wang, super-diag, seed 1 | 4 (each about 5× the cost) |

Total about **75 training runs**, of which 59 are P0/P1. Time per run is **unknown** until the smoke test measures it on Colab. The plan assumes nothing about it.

## 6. Robustness suite (applied to the test fold, never used for training)
- **AWGN** at SNR ∞, 20, 15, 10, 5, 0 dB.
- **Real noise:** MIT-BIH Noise Stress Test (electrode motion, muscle artifact, baseline wander), resampled to 100 Hz and mixed in at the same SNRs. Needs a small extra download (VERIFY size).
- **Baseline wander:** synthetic sinusoid at 0.3 Hz at three amplitudes.
- **Amplitude scaling:** ×0.5 and ×2.
- **Lead dropout:** 1 and 3 random leads zeroed.
- Powerline interference is skipped at 100 Hz (see above) and added only in the 500 Hz arm.
- Report AUC per condition and the **drop from clean**, with bootstrap CIs.

## 7. Priorities (cut rule if time runs short)
- **P0 (must):** S0 on super-diag, S1, S2 on super-diag with resnet1d_wang, S3.
- **P1:** rhythm task, the second backbone, S4.
- **P2 (nice):** S5, F10, and the optional LLM report layer.
- Time check at each stage boundary. If a stage overruns, drop from the bottom of this list, not from the rules above.

## 8. Compute and storage
- Heavy training on **Colab** (Colab disk, results saved to Drive). Locally: CPU smoke tests on a ~200-record slice only.
- Precomputed multi-channel front ends are large (for example F3 at 60 channels × 21,837 records × 1,000 samples × float16 is about 2.6 GB), so they are built on Colab disk and cached by config hash, never stored on the local ~5 GB disk.
- Every run is restartable: config in the repo, checkpoints and a results JSON per run.

## 9. Outputs
`results/s0_repro.csv`, `s1_screen.csv`, `s2_final.csv`, `s3_robust.csv`, `s4_ablation.csv`, each row tagged with config hash, seed and git commit. The manuscript reads only these files.

## 10. Decisions (accepted as drafted on 2026-12-25)
1. Approve or edit the front-end list (add, drop, rename).
2. Approve the two backbones (or swap xresnet1d101 for something lighter).
3. How much Colab do you realistically have (free tier, Pro, or institute GPU)? This sets whether P1 and P2 are in scope.
4. The H1 and H2 thresholds above are my proposals. Change them if you prefer other bars.

## Deviations
See `deviation_log.md` (separate file so this one stays frozen).
