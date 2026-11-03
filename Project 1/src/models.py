"""Residual networks for 32x32 inputs, all built from one configurable ResNet class.

Every architecture is registered in ARCHS by name so train.py can build it from a string and
predict.py can rebuild it from a run's saved config. Add new variants there.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PARAM_LIMIT = 5_000_000


class PreActBlock(nn.Module):
    """BN-ReLU-conv twice, identity or 1x1 projection skip (He et al. 2016, identity mappings)."""

    def __init__(self, cin, cout, stride, k=3, drop=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, k, stride, k // 2, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, k, 1, k // 2, bias=False)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()
        self.proj = None
        if stride != 1 or cin != cout:
            self.proj = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        o = F.relu(self.bn1(x))
        skip = self.proj(o) if self.proj is not None else x
        o = self.conv1(o)
        o = self.conv2(self.drop(F.relu(self.bn2(o))))
        return o + skip


class BasicBlock(nn.Module):
    """Original post-activation block, y = ReLU(S(x) + F(x)), as written in the competition brief."""

    def __init__(self, cin, cout, stride, k=3, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, k, stride, k // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, k, 1, k // 2, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()
        self.proj = nn.Identity()
        if stride != 1 or cin != cout:
            self.proj = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        o = F.relu(self.bn1(self.conv1(x)))
        o = self.bn2(self.conv2(self.drop(o)))
        return F.relu(o + self.proj(x))


BLOCKS = {"pre": PreActBlock, "post": BasicBlock}


class ResNet(nn.Module):
    def __init__(self, widths, depths, strides=None, stem=None, block="pre", k=3, drop=0.0, num_classes=10):
        super().__init__()
        strides = strides or [1] + [2] * (len(widths) - 1)
        stem = stem or widths[0]
        self.pre = block == "pre"
        Block = BLOCKS[block]
        self.stem = nn.Conv2d(3, stem, 3, 1, 1, bias=False)
        self.stem_bn = nn.Identity() if self.pre else nn.Sequential(nn.BatchNorm2d(stem), nn.ReLU(inplace=True))
        layers, cin = [], stem
        for w, d, s in zip(widths, depths, strides):
            for i in range(d):
                layers.append(Block(cin, w, s if i == 0 else 1, k=k, drop=drop))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.head_bn = nn.BatchNorm2d(cin) if self.pre else nn.Identity()
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.layers(self.stem_bn(self.stem(x)))
        if self.pre:
            x = F.relu(self.head_bn(x))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


def wrn(depth, base, drop=0.0, **kw):
    """Wide ResNet with stage widths base, 2*base, 4*base (base = 16k in Zagoruyko & Komodakis)."""
    n = (depth - 4) // 6
    return ResNet([base, 2 * base, 4 * base], [n] * 3, stem=16, block="pre", drop=drop, **kw)


# Names ending in _T are over the 5M limit and exist only as distillation teachers.
ARCHS = {
    # ResNet-18 layout with widths scaled to fit the budget
    "r18w42": lambda **kw: ResNet([42, 84, 168, 336], [2, 2, 2, 2], **kw),
    "r18_T": lambda **kw: ResNet([64, 128, 256, 512], [2, 2, 2, 2], **kw),
    "r10w96": lambda **kw: ResNet([96, 192, 384], [1, 1, 1], **kw),
    "wrn22_4": lambda **kw: wrn(22, 64, **kw),
    "wrn28_w58": lambda **kw: wrn(28, 58, **kw),
    "wrn16_8_T": lambda **kw: wrn(16, 128, **kw),
    "wrn28_10_T": lambda **kw: wrn(28, 160, **kw),
}


def build(arch, **kw):
    return ARCHS[arch](**kw)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name in ARCHS:
        m = build(name)
        n = n_params(m)
        print(f"{name:10s} {n / 1e6:6.2f}M {'OK' if n <= PARAM_LIMIT else 'over limit'}")
