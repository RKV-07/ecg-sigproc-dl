"""Write tests/fixtures/model_layout.json (state-dict keys and shapes) for the two backbones."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgbench.models import build_model
out = {n: [[k, list(v.shape)] for k, v in build_model(n, 5, 12).state_dict().items()] for n in ("resnet1d_wang", "xresnet1d101")}
p = Path(__file__).resolve().parents[1] / "tests/fixtures/model_layout.json"
p.write_text(json.dumps(out)); print({k: len(v) for k, v in out.items()}, p)
