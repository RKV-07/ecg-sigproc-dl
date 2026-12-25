# Note 01 — What the base paper established

**Paper:** N. Strodthoff, P. Wagner, T. Schaeffter, W. Samek, *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*, IEEE JBHI 2021. [arXiv 2004.13701](https://arxiv.org/abs/2004.13701).
**Code:** [helme/ecg_ptbxl_benchmarking](https://www.github.com/helme/ecg_ptbxl_benchmarking) (GPL-3.0).
**Source of this note:** the arXiv PDF (read from the saved copy) and the repo README. I have **not** yet read the repo's code or `ecg_env.yml`. Items marked **VERIFY** must be checked there before use. The paper's own numbers are quoted exactly as printed.

## 1. Claims
1. First public benchmark on PTB-XL: 21,837 ten-second 12-lead ECGs from 18,885 patients, 71 SCP-ECG statements (44 diagnostic, 19 form, 12 rhythm).
2. Across 1D time-series classifiers, CNNs (ResNet / Inception-style) are best or tied, and an ensemble is best on most tasks.
3. Random (non-patient) splits **overestimate** generalisation (their Table VI).
4. 100 Hz is enough for time-domain models. 500 Hz gave no significant gain for them.
5. Transfer from PTB-XL to ICBEB2018 helps, most in small-data regimes.
6. Extras: age/sex prediction, signal-quality assessment, hierarchical per-class AUC analysis, a "hidden stratification" finding, a first uncertainty analysis, and an exploratory interpretability study.

## 2. Protocol
- **Folds:** the dataset's 10 stratified patient-wise folds. Train = folds 1–8, validation = fold 9, **test = fold 10** (README leaderboard). Folds 9 and 10 are the "clean" (human-validated) folds.
- **Input:** 100 Hz, 12 leads, **raw signal with no preprocessing**. The authors say they deliberately skipped baseline-wander removal and filtering because it "introduce[s] further hyperparameters".
- **Training:** random fixed-length windows from the record (acts as augmentation), binary cross-entropy for multi-label, AdamW with 1-cycle LR schedule, fast.ai / PyTorch. Test-time: half-overlapping windows, element-wise **max** aggregation. Window length: Appendix II implies 500 steps at 100 Hz (5 s). A "2.5 s" figure also appears in the text. **VERIFY** in the repo configs.
- **Conv head:** concat-pooling, then one 128-unit hidden layer, with batch-norm and dropout 0.25 / 0.5.
- **Metrics:** primary = macro AUC (term-centric); secondary = Fmax (sample-centric). 95% CIs from **1,000 bootstrap** resamples of the test set. Rare classes are deliberately kept.

## 3. Models compared
lstm, lstm_bidir, fcn_wang, resnet1d_wang, xresnet1d101, inception1d, a **Wavelet + shallow NN** baseline, an ensemble, and a naive prior baseline. (The repo also lists other variants.)

## 4. Key numbers to reproduce (paper's Table II; "x(yy)" means x ± 0.00yy)
| Task | Model | AUC | Fmax |
|---|---|---|---|
| super-diag (5 classes) | resnet1d_wang | .930(06) | .823(10) |
| super-diag | xresnet1d101 | .928(06) | .815(12) |
| super-diag | inception1d | .921(06) | .810(11) |
| super-diag | ensemble | .934(05) | .825(12) |
| super-diag | Wavelet+NN | .874(08) | .734(11) |
| rhythm | xresnet1d101 | .957(15) | .917(08) |
| rhythm | ensemble | .965(07) | .915(09) |
| rhythm | Wavelet+NN | .890(25) | .869(10) |
| all (71) | ensemble | .929(08) | .769(08) |

Appendix II (Table VI, super-diag): random split vs patient-wise split, e.g. ensemble .934(05) patient-wise vs .937(05) random. For the single models the gap is small and the sign varies, so the leakage effect is modest on this task, **not** large.

**Reproduction tolerance (proposed):** a result counts as reproduced if it falls inside the paper's 95% CI. Bootstrap half-widths are about ±0.005–0.015 AUC on these tasks.

## 5. Gaps this project can fill (the increment)
1. **No signal-processing front end was studied.** All deep models ran on raw data by design. A systematic comparison of representations feeding the same backbone is open.
2. **The wavelet baseline is weak** (.874 vs ~.93) and the authors themselves say the comparison may be unfair at 100 Hz, because frequency-domain models may need a higher rate. Our front-end study should include a 500 Hz arm for the frequency-domain inputs.
3. **Robustness to artifacts is named as "more obvious issues"** but never measured. AWGN, baseline wander, powerline noise, amplitude scaling and lead dropout sweeps are new.
4. Uncertainty and interpretability are explored only briefly. We could compare them across representations.

## 6. Primary task proposal (for you to confirm)
- **Primary:** super-diagnostic (5 classes). Fastest to train, a clear headline number, narrow CIs.
- **Secondary:** rhythm (12 statements), where spectral and timing representations should matter most. A weaker front-end gain here would itself be informative.
- Leave "all", "form" and sub-diagnostic tasks for later.

## 7. Risks and things to VERIFY
- `ecg_env.yml` dates from 2020 (old PyTorch / fast.ai / cudatoolkit). It may not install today. Plan to port the model code to current PyTorch while keeping the **same data splits and metrics**, and check the port against the published numbers.
- `get_datasets.sh` downloads full PTB-XL. With ~5 GB free disk, fetch only the 100 Hz records (and 500 Hz for the small subset used in the frequency-domain arm). **VERIFY** the sizes before downloading.
- Full reproduction "takes up to several hours" on a GPU. Colab free-tier limits mean checkpoints and restartable runs are needed.
- Many front-ends × several seeds × tasks is a large grid. The experiment grid will be cut to a small, pre-registered set (see the next step).
- The repo's README does not give package versions or a list of experiment names. **VERIFY** in `code/`.

## 8. Next step (needs your approval)
Draft a **pre-registered experiment grid** (front-ends × backbones × tasks × seeds) sized for Colab, then set up `make smoke` on a 200-record slice. No data is downloaded before you approve the grid.
