"""Numerical parity of ecgbench.models with upstream's own modules.

Upstream's model files are imported (unmodified, from the hash-verified clone in
../reference/upstream) under PyTorch 2.x with a tiny fastai shim whose functions are copied from
fastai 1.0.61. We then compare state-dict layout and forward outputs. Skipped when the reference
clone is absent. This executes upstream's model-definition code (GPL-3.0), which we audited.
"""
import sys
import types
import typing
from pathlib import Path

import pytest
import torch
from torch import nn

from ecgbench.models import build_model

pytestmark = pytest.mark.unit
REF = Path(__file__).resolve().parents[2] / "reference" / "upstream" / "code"


def _install_fastai_shim():
    """Names that upstream pulls from fastai v1 (`Flatten`, `bn_drop_lin`, `listify`, typing aliases)."""
    class Flatten(nn.Module):  # fastai/layers.py:25-28
        def __init__(self, full=False):
            super().__init__()
            self.full = full

        def forward(self, x):
            return x.view(-1) if self.full else x.view(x.size(0), -1)

    def bn_drop_lin(n_in, n_out, bn=True, p=0.0, actn=None):  # fastai/layers.py:44-50
        layers = [nn.BatchNorm1d(n_in)] if bn else []
        if p != 0:
            layers.append(nn.Dropout(p))
        layers.append(nn.Linear(n_in, n_out))
        if actn is not None:
            layers.append(actn)
        return layers

    def listify(p=None, q=None):
        if p is None:
            return []
        if isinstance(p, str) or not hasattr(p, "__iter__"):
            return [p]
        return list(p)

    fastai = types.ModuleType("fastai")
    layers = types.ModuleType("fastai.layers")
    core = types.ModuleType("fastai.core")
    layers.Flatten, layers.bn_drop_lin = Flatten, bn_drop_lin
    core.listify, core.Optional, core.Collection = listify, typing.Optional, typing.Collection
    core.Floats = typing.Union[float, typing.Collection[float]]
    sys.modules.update({"fastai": fastai, "fastai.layers": layers, "fastai.core": core})


@pytest.fixture(scope="module")
def upstream():
    if not (REF / "models" / "resnet1d.py").exists():
        pytest.skip("reference clone not present (reference/upstream)")
    _install_fastai_shim()
    sys.path.insert(0, str(REF))
    try:
        import models.basic_conv1d as bc
        import models.resnet1d as rn
        import models.xresnet1d as xr
        yield types.SimpleNamespace(resnet1d_wang=rn.resnet1d_wang, xresnet1d101=xr.xresnet1d101, weight_init=bc.weight_init)
    finally:
        sys.path.remove(str(REF))
        for k in [k for k in sys.modules if k == "models" or k.startswith("models.") or k.startswith("fastai")]:
            del sys.modules[k]


def _upstream_model(up, name, nc, c):
    kw = dict(num_classes=nc, input_channels=c, kernel_size=5, ps_head=0.5, lin_ftrs_head=[128])
    m = getattr(up, name)(**kw)
    m.apply(up.weight_init)  # as fastai_model.fit() does
    return m


@pytest.mark.parametrize("name", ["resnet1d_wang", "xresnet1d101"])
@pytest.mark.parametrize("c", [12, 84])
def test_state_dict_layout_identical_to_upstream(upstream, name, c):
    theirs = _upstream_model(upstream, name, 5, c)
    ours = build_model(name, 5, c)
    a = [(k, tuple(v.shape)) for k, v in theirs.state_dict().items()]
    b = [(k, tuple(v.shape)) for k, v in ours.state_dict().items()]
    assert a == b
    assert sum(p.numel() for p in theirs.parameters()) == sum(p.numel() for p in ours.parameters())


@pytest.mark.parametrize("name", ["resnet1d_wang", "xresnet1d101"])
def test_forward_parity_with_upstream_weights(upstream, name):
    torch.manual_seed(0)
    theirs = _upstream_model(upstream, name, 5, 12).eval()
    ours = build_model(name, 5, 12).eval()
    ours.load_state_dict(theirs.state_dict(), strict=True)
    # give BatchNorm non-trivial running statistics so eval-mode parity is meaningful
    x = torch.randn(8, 12, 250)
    theirs.train()
    with torch.no_grad():
        theirs(x)
    ours.load_state_dict(theirs.state_dict(), strict=True)
    theirs.eval(), ours.eval()
    with torch.no_grad():
        ya, yb = theirs(x), ours(x)
    assert torch.allclose(ya, yb, atol=1e-5, rtol=1e-5), (ya - yb).abs().max().item()


@pytest.mark.parametrize("name", ["resnet1d_wang", "xresnet1d101"])
def test_gradients_match_upstream(upstream, name):
    torch.manual_seed(1)
    theirs = _upstream_model(upstream, name, 5, 12).eval()  # eval: no dropout noise, BN uses running stats
    ours = build_model(name, 5, 12).eval()
    ours.load_state_dict(theirs.state_dict(), strict=True)
    x, y = torch.randn(4, 12, 250), (torch.rand(4, 5) < 0.4).float()
    f = nn.BCEWithLogitsLoss()
    f(theirs(x), y).backward()
    f(ours(x), y).backward()
    for (k, p), (_, q) in zip(theirs.named_parameters(), ours.named_parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-5, rtol=1e-4), k
