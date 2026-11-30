import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ONE change vs c_dsunet_strip_gn_v1.py (prop_018): the second stem conv, a dense 3x3
# c1->c1 at stride 2 (224^2, ~20% of all model MACs), is replaced by a depthwise-separable
# residual block DSRes(c1) (dw3x3+GN+ReLU, pw1x1+GN, identity add, ReLU) when ds_stem=True.
# Receptive field of the stem, stride and channel count are unchanged. ds_stem=False
# rebuilds the parent exactly.

_NORM = {"type": "gn", "groups": 8}


def Norm(c):
    if _NORM["type"] == "bn":
        return nn.BatchNorm2d(c)
    g = math.gcd(c, _NORM["groups"])
    return nn.GroupNorm(g, c)


def cbr(cin, cout, k=3, s=1, d=1, groups=1):
    p = d * (k // 2)
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, dilation=d, groups=groups, bias=False),
                         Norm(cout), nn.ReLU(inplace=True))


class DSRes(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(c, c, 3, 1, d, dilation=d, groups=c, bias=False),
                                Norm(c), nn.ReLU(inplace=True))
        self.pw = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), Norm(c))

    def forward(self, x):
        return F.relu(x + self.pw(self.dw(x)), inplace=True)


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(cin, cin, 3, 2, 1, groups=cin, bias=False), Norm(cin))
        self.pw = cbr(cin, cout, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class StripPool(nn.Module):
    def __init__(self, c):
        super().__init__()
        m = max(c // 2, 8)
        self.red = cbr(c, m, 1)
        self.ch = nn.Sequential(nn.Conv2d(m, m, (3, 1), 1, (1, 0), bias=False), Norm(m))
        self.cw = nn.Sequential(nn.Conv2d(m, m, (1, 3), 1, (0, 1), bias=False), Norm(m))
        self.out = nn.Conv2d(m, c, 1)

    def forward(self, x):
        h, w = x.shape[2:]
        y = self.red(x)
        a = self.ch(F.adaptive_avg_pool2d(y, (h, 1))).expand(-1, -1, h, w)
        b = self.cw(F.adaptive_avg_pool2d(y, (1, w))).expand(-1, -1, h, w)
        g = torch.sigmoid(self.out(F.relu(a + b)))
        return x * g + x


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.fuse = cbr(cin + cskip, cout, 1)
        self.blk = DSRes(cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.blk(self.fuse(torch.cat([x, skip], 1)))


class DSUNetStripGN(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128), dec=(64, 32, 16), norm="gn", gn_groups=8,
                 ds_stem=True, num_classes=1):
        super().__init__()
        _NORM["type"] = norm
        _NORM["groups"] = gn_groups
        c1, c2, c3, c4 = widths
        second = DSRes(c1) if ds_stem else cbr(c1, c1, 3)
        self.stem = nn.Sequential(cbr(3, c1, 3, 2), second)
        self.e2 = nn.Sequential(Down(c1, c2), DSRes(c2), DSRes(c2))
        self.e3 = nn.Sequential(Down(c2, c3), DSRes(c3), DSRes(c3, 2), StripPool(c3))
        self.e4 = nn.Sequential(Down(c3, c4), DSRes(c4, 1), DSRes(c4, 2), DSRes(c4, 4), DSRes(c4, 8),
                                StripPool(c4))
        self.gp = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c4, c4, 1), nn.Sigmoid())
        self.u3 = Up(c4, c3, dec[0])
        self.u2 = Up(dec[0], c2, dec[1])
        self.u1 = Up(dec[1], c1, dec[2])
        self.head = nn.Sequential(cbr(dec[2], dec[2], 3), nn.Conv2d(dec[2], num_classes, 1))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        H, W = x.shape[2:]
        s1 = self.stem(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        s4 = s4 * self.gp(s4) + s4
        d = self.u3(s4, s3)
        d = self.u2(d, s2)
        d = self.u1(d, s1)
        y = self.head(d)
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)


def build_model(num_classes=1, **kwargs):
    return DSUNetStripGN(num_classes=num_classes, **kwargs)
