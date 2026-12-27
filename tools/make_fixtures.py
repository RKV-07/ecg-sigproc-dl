"""Build tests/fixtures/exp0_reference.npz + exp0_expected.json from a local clone of upstream.

usage: python -I tools/make_fixtures.py <path-to-ecg_ptbxl_benchmarking>
Reads upstream's ndarray.dump files with the non-executing reader (never unpickles).
"""
import csv, hashlib, json, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from convert_ndarray_dump import read_ndarray_dump as rd

up = Path(sys.argv[1])
e = up / "output/exp0"
m = e / "models/fastai_xresnet1d101"
arrs = dict(
    y_val=rd(e / "data/y_val.npy").astype(np.int8), y_test=rd(e / "data/y_test.npy").astype(np.int8),
    p_val=rd(m / "y_val_pred.npy"), p_test=rd(m / "y_test_pred.npy"),
    boot_val=rd(e / "val_bootstrap_ids.npy").astype(np.int16), boot_test=rd(e / "test_bootstrap_ids.npy").astype(np.int16),
)
out = Path(__file__).resolve().parents[1] / "tests/fixtures"
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "exp0_reference.npz", **arrs)

exp = {}
for split, f in [("val", "val_results.csv"), ("test", "te_results.csv"), ("train", "tr_results.csv")]:
    rows = list(csv.reader(open(m / "results" / f)))
    hdr = rows[0][1:]
    exp[split] = {r[0]: dict(zip(hdr, map(float, r[1:]))) for r in rows[1:]}
sha = subprocess.check_output(["git", "-C", str(up), "rev-parse", "HEAD"], text=True).strip()
meta = {"upstream_repo": "helme/ecg_ptbxl_benchmarking", "upstream_sha": sha, "task": "all (71 classes), exp0, xresnet1d101",
        "note": "tr_results.csv values are recorded but train arrays are not stored in the repo.", "expected": exp}
(out / "exp0_expected.json").write_text(json.dumps(meta, indent=2) + "\n")

# manifest of the upstream files this port depends on
files = sorted(p for pat in ["code/**/*.py", "README.md", "LICENSE", "ecg_env.yml", "get_datasets.sh", "tests/*.py",
                             "output/exp0/data/y_*.npy", "output/exp0/*_bootstrap_ids.npy",
                             "output/exp0/models/fastai_xresnet1d101/y_*_pred.npy",
                             "output/exp0/models/fastai_xresnet1d101/results/*.csv"] for p in up.glob(pat))
lines = [f"# upstream helme/ecg_ptbxl_benchmarking @ {sha}", "# sha256  path (relative to upstream root)"]
lines += [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(up)}" for p in files]
(Path(__file__).resolve().parents[1] / "notes/upstream_manifest.sha256").write_text("\n".join(lines) + "\n")
print({k: (v.shape, str(v.dtype)) for k, v in arrs.items()}, "manifest files:", len(files))
