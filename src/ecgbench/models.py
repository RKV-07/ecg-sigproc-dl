"""resnet1d_wang and xresnet1d101 in plain PyTorch 2.x, ported from helme/ecg_ptbxl_benchmarking
(GPL-3.0, commit cdbf4e6) without fastai. Structure, hyper-parameters and initialisation follow
upstream; fastai-v1 helpers (Flatten, bn_drop_lin, listify) are re-implemented from the fastai
1.0.61 source. Numerical parity with upstream's modules is tested in tests/test_models_oracle.py.

Behaviour kept on purpose (faithful baseline, see notes/deviation_log.md):
  * the classification head is concat-pool (max, then avg) -> BN -> Dropout -> Linear (bias=True),
  * `weight_init` is applied AFTER construction, exactly as upstream's fit() does, so it overrides
    xresnet's zero-gamma BatchNorm init (BN weight=1, bias=0, convs/linears Kaiming-normal),
  * BasicBlock1d blocks after the first in a stage ignore `kernel_size` (upstream quirk; it does
    not matter for resnet1d_wang, whose stages each hold one block).
`in_channels` is a real argument (we feed 12 to 84 channels from the front ends).
"""
from __future__ import annotations

import torch
import torch.nn as nn

# ---------------------------------------------------------------- fastai-v1 helpers (re-implemented)


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class AdaptiveConcatPool1d(nn.Module):
    """cat([max, avg]) over time, output 2*C features (max first, like upstream)."""

    def __init__(self):
        super().__init__()
        self.ap, self.mp = nn.AdaptiveAvgPool1d(1), nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        return torch.cat([self.mp(x), self.ap(x)], 1)


def _listify(p):
    if p is None:
        return []
    if isinstance(p, (list, tuple)):
        return list(p)
    return [p]


def bn_drop_lin(n_in, n_out, bn=True, p=0.0, actn=None):
    layers = [nn.BatchNorm1d(n_in)] if bn else []
    if p != 0:
        layers.append(nn.Dropout(p))
    layers.append(nn.Linear(n_in, n_out))  # bias=True, as in fastai 1.0.61
    if actn is not None:
        layers.append(actn)
    return layers


def create_head1d(nf, nc, lin_ftrs=None, ps=0.5, bn_final=False, bn=True, act="relu", concat_pooling=True):
    lin_ftrs = [2 * nf if concat_pooling else nf, nc] if lin_ftrs is None else [2 * nf if concat_pooling else nf] + list(lin_ftrs) + [nc]
    ps = _listify(ps)
    if len(ps) == 1:
        ps = [ps[0] / 2] * (len(lin_ftrs) - 2) + ps
    actns = [nn.ReLU() if act == "relu" else nn.ELU()] * (len(lin_ftrs) - 2) + [None]
    layers = [AdaptiveConcatPool1d() if concat_pooling else nn.MaxPool1d(2), Flatten()]
    for ni, no, p, actn in zip(lin_ftrs[:-1], lin_ftrs[1:], ps, actns):
        layers += bn_drop_lin(ni, no, bn, p, actn)
    if bn_final:
        layers.append(nn.BatchNorm1d(lin_ftrs[-1], momentum=0.01))
    return nn.Sequential(*layers)


def weight_init(m: nn.Module) -> None:
    """Upstream's `weight_init`, applied with model.apply(weight_init) after construction."""
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    if isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


# ---------------------------------------------------------------- resnet1d (Wang et al. variant)


def _conv(in_planes, out_planes, stride=1, kernel_size=3):
    return nn.Conv1d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=(kernel_size - 1) // 2, bias=False)


class BasicBlock1d(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, kernel_size=(3, 3), downsample=None):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = [kernel_size, kernel_size // 2 + 1]
        self.conv1 = _conv(inplanes, planes, stride=stride, kernel_size=kernel_size[0])
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv(planes, planes, kernel_size=kernel_size[1])
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        return self.relu(out)


class ResNet1d(nn.Sequential):
    def __init__(self, block, layers, kernel_size=3, num_classes=2, input_channels=3, inplanes=64, fix_feature_dim=True,
                 kernel_size_stem=None, stride_stem=2, pooling_stem=True, stride=2, lin_ftrs_head=None, ps_head=0.5,
                 bn_final_head=False, bn_head=True, act_head="relu", concat_pooling=True):
        self.inplanes = inplanes
        tmp = []
        if kernel_size_stem is None:
            kernel_size_stem = kernel_size[0] if isinstance(kernel_size, list) else kernel_size
        tmp.append(nn.Conv1d(input_channels, inplanes, kernel_size=kernel_size_stem, stride=stride_stem,
                             padding=(kernel_size_stem - 1) // 2, bias=False))
        tmp.append(nn.BatchNorm1d(inplanes))
        tmp.append(nn.ReLU(inplace=True))
        if pooling_stem is True:
            tmp.append(nn.MaxPool1d(kernel_size=3, stride=2, padding=1))
        for i, _ in enumerate(layers):
            if i == 0:
                tmp.append(self._make_layer(block, inplanes, layers[0], kernel_size=kernel_size))
            else:
                tmp.append(self._make_layer(block, inplanes if fix_feature_dim else (2 ** i) * inplanes, layers[i],
                                            stride=stride, kernel_size=kernel_size))
        nf = (inplanes if fix_feature_dim else (2 ** len(layers) * inplanes)) * block.expansion
        tmp.append(create_head1d(nf, nc=num_classes, lin_ftrs=lin_ftrs_head, ps=ps_head, bn_final=bn_final_head,
                                 bn=bn_head, act=act_head, concat_pooling=concat_pooling))
        super().__init__(*tmp)

    def _make_layer(self, block, planes, blocks, stride=1, kernel_size=3):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(nn.Conv1d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                                       nn.BatchNorm1d(planes * block.expansion))
        layers = [block(self.inplanes, planes, stride, kernel_size, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))  # upstream ignores kernel_size here
        return nn.Sequential(*layers)


def resnet1d_wang(**kw):
    kw.setdefault("kernel_size", [5, 3])
    kw.setdefault("kernel_size_stem", 7)
    kw.setdefault("stride_stem", 1)
    kw.setdefault("pooling_stem", False)
    kw.setdefault("inplanes", 128)
    return ResNet1d(BasicBlock1d, [1, 1, 1], **kw)


# ---------------------------------------------------------------- xresnet1d (fastai xresnet adapted to 1D)


def _bn(nf, zero=False):
    bn = nn.BatchNorm1d(nf)
    bn.bias.data.fill_(1e-3)  # upstream's _get_norm; overridden later by init_cnn / weight_init
    bn.weight.data.fill_(0.0 if zero else 1.0)
    return bn


class ConvLayer1d(nn.Sequential):
    """conv -> BatchNorm -> (ReLU), the order produced by fastai's bn_1st=True."""

    def __init__(self, ni, nf, ks=3, stride=1, act=True, zero_bn=False):
        conv = nn.Conv1d(ni, nf, kernel_size=ks, stride=stride, padding=(ks - 1) // 2, bias=False)
        nn.init.kaiming_normal_(conv.weight)
        layers = [conv, _bn(nf, zero_bn)]
        if act:
            layers.append(nn.ReLU())
        super().__init__(*layers)


class ResBlock1d(nn.Module):
    def __init__(self, expansion, ni, nf, stride=1, kernel_size=3):
        super().__init__()
        nh2 = nf
        nh1 = nh2
        nf, ni = nf * expansion, ni * expansion
        if expansion == 1:
            layers = [ConvLayer1d(ni, nh2, kernel_size, stride=stride), ConvLayer1d(nh2, nf, kernel_size, act=False, zero_bn=True)]
        else:
            layers = [ConvLayer1d(ni, nh1, 1), ConvLayer1d(nh1, nh2, kernel_size, stride=stride),
                      ConvLayer1d(nh2, nf, 1, act=False, zero_bn=True)]
        self.convs = nn.Sequential(*layers)
        self.convpath = nn.Sequential(self.convs)
        idpath = []
        if ni != nf:
            idpath.append(ConvLayer1d(ni, nf, 1, act=False))
        if stride != 1:
            idpath.insert(0, nn.AvgPool1d(2, ceil_mode=True))  # pool_first=True
        self.idpath = nn.Sequential(*idpath)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convpath(x) + self.idpath(x))


def _init_cnn(m: nn.Module) -> None:
    if getattr(m, "bias", None) is not None:
        nn.init.constant_(m.bias, 0)
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight)
    for c in m.children():
        _init_cnn(c)


class XResNet1d(nn.Sequential):
    def __init__(self, expansion, layers, input_channels=3, num_classes=1000, stem_szs=(32, 32, 64), kernel_size=5,
                 kernel_size_stem=5, widen=1.0, lin_ftrs_head=None, ps_head=0.5, bn_final_head=False, bn_head=True,
                 act_head="relu", concat_pooling=True):
        self.expansion = expansion
        sz = [input_channels, *stem_szs]
        stem = [ConvLayer1d(sz[i], sz[i + 1], ks=kernel_size_stem, stride=2 if i == 0 else 1) for i in range(3)]
        block_szs = [int(o * widen) for o in [64, 64, 64, 64] + [32] * (len(layers) - 4)]
        block_szs = [64 // expansion] + block_szs
        blocks = [self._make_layer(ni=block_szs[i], nf=block_szs[i + 1], blocks=l, stride=1 if i == 0 else 2, kernel_size=kernel_size)
                  for i, l in enumerate(layers)]
        head = create_head1d(block_szs[-1] * expansion, nc=num_classes, lin_ftrs=lin_ftrs_head, ps=ps_head,
                             bn_final=bn_final_head, bn=bn_head, act=act_head, concat_pooling=concat_pooling)
        super().__init__(*stem, nn.MaxPool1d(kernel_size=3, stride=2, padding=1), *blocks, head)
        _init_cnn(self)

    def _make_layer(self, ni, nf, blocks, stride, kernel_size):
        return nn.Sequential(*[ResBlock1d(self.expansion, ni if i == 0 else nf, nf, stride=stride if i == 0 else 1,
                                          kernel_size=kernel_size) for i in range(blocks)])


def xresnet1d101(**kw):
    return XResNet1d(4, [3, 4, 23, 3], **kw)


# ---------------------------------------------------------------- factory used by the experiments

MODELS = {"resnet1d_wang": resnet1d_wang, "xresnet1d101": xresnet1d101}


def build_model(name: str, num_classes: int, in_channels: int, kernel_size: int = 5, ps_head: float = 0.5,
                lin_ftrs_head=(128,), faithful_init: bool = True) -> nn.Sequential:
    """Build a backbone exactly as upstream's fastai_model._get_learner + fit() do.

    The wrapper passes kernel_size=5, ps_head=0.5, lin_ftrs_head=[128]; fit() then applies
    `weight_init` to the whole model (faithful_init=True). Set faithful_init=False for the
    'clean' arm that keeps the constructors' own initialisation.
    """
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; supported: {sorted(MODELS)}")
    model = MODELS[name](num_classes=num_classes, input_channels=in_channels, kernel_size=kernel_size,
                         ps_head=ps_head, lin_ftrs_head=list(lin_ftrs_head))
    if faithful_init:
        model.apply(weight_init)
    return model
