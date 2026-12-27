# Notice and attribution

This repository (`ecg-sigproc-dl`) is licensed under the **GNU GPL v3** (see `LICENSE`).

It builds on, and in `src/ecgbench/` ports parts of, the benchmark code accompanying:

> N. Strodthoff, P. Wagner, T. Schaeffter, W. Samek, *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*, IEEE J. Biomed. Health Inform. 25(5), 2021. arXiv:2004.13701.

- Upstream code: https://github.com/helme/ecg_ptbxl_benchmarking (GPL-3.0), reference commit `cdbf4e66d7e57d9b6a2657b6024716212b8d0afa`. File hashes are in `notes/upstream_manifest.sha256`.
- `tests/fixtures/exp0_reference.npz` and `exp0_expected.json` contain small reference arrays and values taken from upstream's committed `output/exp0/` (task "all", xresnet1d101), converted to plain NumPy with `tools/convert_ndarray_dump.py`. They are used only to check our metric code.
- The training recipe follows fastai v1.0.61 (Apache-2.0, https://github.com/fastai/fastai1); no fastai code is copied. Behaviour was read from its source and re-implemented in plain PyTorch.
- Dataset: PTB-XL (Wagner et al., *Sci. Data* 7, 154, 2020), distributed by PhysioNet. Check its own license and citation requirements before redistributing any data. No dataset files are stored in this repository.
