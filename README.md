# ECG — Which signal representation helps a deep ECG model most?

**Working title:** *Beyond the Raw Waveform: A Signal-Processing Front-End Study on the PTB-XL Deep-Learning Benchmark*

**Status:** outline only. Base paper read (see `notes/01_strodthoff2021_what_they_established.md`). Nothing downloaded or run yet. Every number in the eventual draft must come from code in this folder. This is the active project. `../Spectral/` is paused until ECG has a reproduction table.

## Base paper (reproduce, then extend)
Strodthoff, Wagner, Schaeffter, Samek. *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL.* IEEE JBHI 2021. [arXiv 2004.13701](https://arxiv.org/abs/2004.13701). Code and leaderboard: [helme/ecg_ptbxl_benchmarking](https://www.github.com/helme/ecg_ptbxl_benchmarking). A later [reproducibility study](https://www.medrxiv.org/content/10.1101/2025.01.27.25321112.full.pdf) is a second reference point.

Paper read in full (from the arXiv PDF) and the repo README. The repo code and `ecg_env.yml` are **not yet read**, so items marked VERIFY below are open.

**What the paper established (short):** PTB-XL has 21,837 ten-second 12-lead ECGs from 18,885 patients and 71 statements. Folds 1–8 train, fold 9 validates, fold 10 tests, at 100 Hz. CNNs (ResNet/Inception) and an ensemble are best on macro AUC with bootstrap CIs. The deep models used **raw signals with no preprocessing, by design**. Their wavelet+NN baseline is weak (AUC .874 vs ~.93 on super-diag) and the authors say that comparison may be unfair at 100 Hz.

**Gaps we fill:** (1) no signal-processing front end was studied on deep backbones; (2) the frequency-domain baseline needs a higher sampling rate to be fair; (3) robustness to artifacts is named but not measured.

## Division of labour
- **Discovery:** signal-processing representations and model selection.
- **Computation:** the deep models from the paper (CNN family). Deep learning is the engine, not the claim.
- **Optional stretch:** an LLM report layer that can never change a label (see "Stretch").

## Tasks (proposed, you confirm)
- **Primary:** super-diagnostic (5 classes: NORM, CD, MI, HYP, STTC).
- **Secondary:** rhythm (12 statements), where timing and spectral representations should matter most.
- Later, if time: sub-diagnostic, form, all.

## Step 1 — Reproduce
Re-run the paper's benchmark on the primary and secondary tasks with the dataset's patient-wise folds (train 1–8, validation 9, test 10). Primary metric: macro AUC; secondary: Fmax; 1,000-sample bootstrap CIs.

Target numbers (paper's Table II, "x(yy)" = x ± 0.00yy):
| Task | Model | AUC | Fmax |
|---|---|---|---|
| super-diag | resnet1d_wang | .930(06) | .823(10) |
| super-diag | xresnet1d101 | .928(06) | .815(12) |
| super-diag | Wavelet+NN | .874(08) | .734(11) |
| rhythm | xresnet1d101 | .957(15) | .917(08) |
| rhythm | Wavelet+NN | .890(25) | .869(10) |

**Tolerance:** a result counts as reproduced if it falls inside the paper's 95% CI. Gaps are reported, not tuned away. The old `ecg_env.yml` (2020) may need porting to current PyTorch with the same splits and metrics.

## Step 2 — Extend: one increment, stated before running
**Hypothesis:** the input representation moves performance and robustness at least as much as the choice among strong backbones.

Front-ends to compare, all feeding the *same* backbone(s) from Step 1 (not limited to DWT or FrFT+TERMA):
1. Raw waveform (the paper's baseline).
2. Classical filtering variants: zero-phase Butterworth band-pass, baseline-wander removal, notch.
3. Wavelets: multi-band DWT (several mother wavelets), CWT scalograms.
4. Time–frequency: STFT / spectrogram, Stockwell (S) transform.
5. Fractional Fourier transform with swept angle and block size.
6. Adaptive decompositions: EMD / VMD (if the compute budget allows).
7. Wavelet scattering features.
8. Energy and envelope channels: Hilbert envelope, Teager–Kaiser energy.
9. Learnable filter bank (SincNet-style) as a "let the network learn it" control.

**Model selection rule:** choose representation (and backbone) on the validation fold only. The test fold is opened once. At least 3 seeds, bootstrap confidence intervals.

**Sampling-rate arm:** frequency-domain front ends (CWT, STFT, Stockwell, scattering) get an extra run at 500 Hz on a restricted set, since the paper itself says 100 Hz may be unfair to them.

**Experiment grid:** will be cut to a small, pre-registered list (front-ends × backbones × tasks × seeds) sized for Colab, and approved before any download.

## Step 3 — Stress-test (four tiers, one command each)
- `make smoke`: 2 records or a few hundred ECGs, under a minute.
- `make e2e`: every stage on a small slice, checking stage contracts and caching.
- `make ablate`: drop or swap one component at a time (each front-end, each channel group, each lead subset).
- `make robust`: AWGN at several SNRs (e.g. 0–20 dB), baseline wander, powerline interference, amplitude scaling, lead dropout. Report degradation per representation.

## Compute plan
PTB-XL at 100 Hz (about 1,000 samples per lead, 12 leads) to fit a ~5 GB free disk. Fetch only the 100 Hz records (VERIFY sizes first); 500 Hz only for the small frequency-domain arm. Local CPU for preprocessing and smoke tests, Colab for deep-model training. Every Colab run restartable (config in repo, checkpoints saved).

## Stretch (only if time allows)
A pretrained LLM that receives verified evidence only (class probabilities, the representation used, top contributing features) and writes a rationale plus an accept/refer suggestion. Tests: faithfulness (delete cited evidence), hallucination rate, and a comparison against a plain confidence threshold. It never changes the label. Dropped first if the schedule slips.

## Planned layout
```
configs/  data/(gitignored)  src/  tests/  results/  paper/  notes/  REPRODUCE.md  Makefile
```

## Deliverables
~6-page preprint, repo, `notes/` one-page summary of what the base paper established, and a half-page "please check" list for the guiding professor.

## Open items
- Confirm the tasks above and the experiment grid.
- VERIFY in the repo: window length (paper implies 500 steps at 100 Hz; a 2.5 s figure also appears), `ecg_env.yml` versions, experiment names, download size.
- Guide: not decided.
- Authorship: this is a new project built on a third-party benchmark. Agree order with any guide.
- Selection odds for the program stay low whatever we do.
