import torch
import torch.nn as nn
import torch.nn.functional as F

_NORM = {'momentum': 0.01}


def norm(c):
    return nn.BatchNorm2d(c, momentum=_NORM['momentum'])


def cbr(cin, cout, k=3, s=1, d=1, g=1, act=True):
    if isinstance(k, int):
        pad = d * (k // 2)
    else:
        pad = (d * (k[0] // 2), d * (k[1] // 2))
    layers = [nn.Conv2d(cin, cout, k, s, padding=pad, dilation=d, groups=g, bias=False), norm(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def dwsep(cin, cout, k=3):
    return nn.Sequential(cbr(cin, cin, k, g=cin), cbr(cin, cout, 1))


def drop_path(x, p, training):
    if p <= 0.0 or not training:
        return x
    keep = 1.0 - p
    mask = x.new_empty((x.shape[0], 1, 1, 1)).bernoulli_(keep)
    return x * mask / keep


class SE(nn.Module):
    """Squeeze-excitation with hard-sigmoid gate (MobileNetV3 style, mobile friendly)."""
    def __init__(self, c, r=4):
        super().__init__()
        m = max(8, c // r)
        self.fc1 = nn.Conv2d(c, m, 1)
        self.fc2 = nn.Conv2d(m, c, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = self.fc2(F.relu(self.fc1(s)))
        return x * F.hardsigmoid(s)


class IRBlock(nn.Module):
    """Inverted residual. block='dir': dw 3x3 + dw 1xL + dw Lx1 summed (directional)."""
    def __init__(self, cin, cout, s=1, e=4, d=1, k=3, block='ir', L=7, dp=0.0, se=False):
        super().__init__()
        hid = cin * e
        self.use_res = (s == 1 and cin == cout)
        self.dp = dp
        self.expand = cbr(cin, hid, 1)
        self.block = block
        if block == 'dir' and s == 1:
            self.dw = nn.Sequential(nn.Conv2d(hid, hid, 3, 1, d, dilation=d, groups=hid, bias=False), norm(hid))
            self.dwh = nn.Sequential(nn.Conv2d(hid, hid, (1, L), 1, (0, d * (L // 2)), dilation=d, groups=hid, bias=False), norm(hid))
            self.dwv = nn.Sequential(nn.Conv2d(hid, hid, (L, 1), 1, (d * (L // 2), 0), dilation=d, groups=hid, bias=False), norm(hid))
        else:
            self.block = 'ir'
            self.dw = nn.Sequential(nn.Conv2d(hid, hid, k, s, d * (k // 2), dilation=d, groups=hid, bias=False), norm(hid))
        self.se = SE(hid) if se else nn.Identity()
        self.proj = cbr(hid, cout, 1, act=False)

    def forward(self, x):
        y = self.expand(x)
        if self.block == 'dir':
            y = self.dw(y) + self.dwh(y) + self.dwv(y)
        else:
            y = self.dw(y)
        y = self.proj(self.se(F.relu(y)))
        if self.use_res:
            return x + drop_path(y, self.dp, self.training)
        return y


class StripContext(nn.Module):
    def __init__(self, c):
        super().__init__()
        mid = max(c // 2, 16)
        self.red = cbr(c, mid, 1)
        self.h_conv = nn.Sequential(nn.Conv2d(mid, mid, (1, 3), padding=(0, 1), bias=False), norm(mid))
        self.v_conv = nn.Sequential(nn.Conv2d(mid, mid, (3, 1), padding=(1, 0), bias=False), norm(mid))
        self.g_conv = nn.Conv2d(mid, mid, 1)
        self.fuse = cbr(mid, c, 1, act=False)

    def forward(self, x):
        h, w = x.shape[-2:]
        y = self.red(x)
        ph = self.h_conv(F.adaptive_avg_pool2d(y, (1, w))).expand(-1, -1, h, w)
        pv = self.v_conv(F.adaptive_avg_pool2d(y, (h, 1))).expand(-1, -1, h, w)
        pg = self.g_conv(F.adaptive_avg_pool2d(y, 1)).expand(-1, -1, h, w)
        a = F.relu(ph + pv + pg + y)
        return F.relu(x + self.fuse(a))


class DecBlock(nn.Module):
    def __init__(self, cin, cskip, cout, k=3, drop=0.0):
        super().__init__()
        self.proj = cbr(cin + cskip, cout, 1)
        self.dw = cbr(cout, cout, k, g=cout)
        self.pw = cbr(cout, cout, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = self.proj(torch.cat([self.drop(x), skip], 1))
        return x + self.pw(self.dw(x))


class LiteCrack(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128, 192), depths=(0, 2, 3, 5, 3), expansion=4,
                 dilations3=(1,), dilations4=(1, 2, 4, 8), dilations5=(1, 2, 4), dec=(128, 64, 32, 16),
                 k=3, block='dir', L=7, dir_stages=(3, 4, 5), dec_k=3,
                 drop_path_rate=0.15, dec_drop=0.1, se_stages=(), ctx4=False, head_dw=True):
        super().__init__()
        c1, c2, c3, c4, c5 = widths
        s1 = [cbr(3, c1, 3, 2)]
        for _ in range(depths[0]):
            s1.append(dwsep(c1, c1))
        self.s1 = nn.Sequential(*s1)
        n_res = sum(max(n - 1, 0) for n in depths[1:])
        self._bi = 0

        def dp_next():
            r = drop_path_rate * self._bi / max(n_res - 1, 1)
            self._bi += 1
            return r

        def stage(idx, cin, cout, n, dils):
            b = block if idx in dir_stages else 'ir'
            se = idx in se_stages
            blocks = [IRBlock(cin, cout, 2, expansion, 1, k, se=se)]
            for i in range(n - 1):
                d = dils[(i + 1) % len(dils)]
                blocks.append(IRBlock(cout, cout, 1, expansion, d, k, b, L, dp_next(), se=se))
            return nn.Sequential(*blocks)

        self.s2 = stage(2, c1, c2, depths[1], (1,))
        self.s3 = stage(3, c2, c3, depths[2], dilations3)
        self.s4 = stage(4, c3, c4, depths[3], dilations4)
        self.ctx4 = StripContext(c4) if ctx4 else nn.Identity()
        self.s5 = stage(5, c4, c5, depths[4], dilations5)
        self.ctx = StripContext(c5)
        d4, d3, d2, d1 = dec
        self.d4 = DecBlock(c5, c4, d4, dec_k, dec_drop)
        self.d3 = DecBlock(d4, c3, d3, dec_k, dec_drop)
        self.d2 = DecBlock(d3, c2, d2, dec_k, 0.0)
        self.d1 = DecBlock(d2, c1, d1, dec_k, 0.0)
        hconv = dwsep(d1, d1) if head_dw else cbr(d1, d1, 3)
        self.head = nn.Sequential(hconv, nn.Conv2d(d1, 1, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.ctx4(self.s4(f3))
        f5 = self.ctx(self.s5(f4))
        y = self.d4(f5, f4)
        y = self.d3(y, f3)
        y = self.d2(y, f2)
        y = self.d1(y, f1)
        y = self.head(y)
        return F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)


def build_model(bn_momentum=0.01, **kwargs):
    _NORM['momentum'] = bn_momentum
    for k, v in list(kwargs.items()):
        if isinstance(v, list):
            kwargs[k] = tuple(v)
    return LiteCrack(**kwargs)
