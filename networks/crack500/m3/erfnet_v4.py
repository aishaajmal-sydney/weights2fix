import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ERFNet-lite-U, round 4. Builds on erfnet_v3.py (runs 009-013).
# Goal: foldable (mobile-friendly) NF variant that closes the gap to GN+sp (run_010/012/013).
# New options (all ~0 FLOPs, all foldable into conv weights/biases at deploy):
#   alpha_init   : NF residual scalar, reparameterised alpha = scale * a  (scale=10, a init alpha_init/10).
#                  Under fixed Adam lr 5e-5 a x10 multiplier makes the scalar move 10x faster.
#   fixup        : Fixup-style scalar biases (x10 reparam, init 0) before c1 and c3 of each NF residual branch.
#   sp_gain      : learnable strip-pool output gain gamma = scale * b (b init 0): out = x + gamma * x * sigmoid(.)
#                  (NF only; GN strip pool unchanged = x*g + x).
#   in_std       : per-image per-channel input standardisation as first op (lighting robustness).
# Hybrid: norm_hi (s2/s4 encoder + decoder) and norm_lo (s8 stack + context) may differ, e.g. hi='nf', lo='gn'.
# With alpha_init=0, fixup=False, sp_gain=False, in_std=False the net equals erfnet_v3.

_CFG = {}
RELU_GAIN = 1.7139  # sqrt(2 / (1 - 1/pi))
SCALE = 10.0


class _CachedStdConv(nn.Conv2d):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._cache = None
        self._key = None

    def _std_weight(self):
        raise NotImplementedError

    def forward(self, x):
        if self.training:
            w = self._std_weight()
        else:
            g = getattr(self, 'gain', None)
            key = (self.weight._version, self.weight.data_ptr(), None if g is None else g._version)
            if self._cache is None or self._key != key or self._cache.device != x.device \
                    or self._cache.dtype != x.dtype:
                with torch.no_grad():
                    self._cache = self._std_weight().detach().to(x.dtype)
                self._key = key
            w = self._cache
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)


class WSConv2d(_CachedStdConv):
    def _std_weight(self):
        w = self.weight
        m = w.mean(dim=(1, 2, 3), keepdim=True)
        v = w.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        return (w - m) / torch.sqrt(v + 1e-5)


class SWSConv2d(_CachedStdConv):
    def __init__(self, *a, **k):
        k['bias'] = True
        super().__init__(*a, **k)
        self.gain = nn.Parameter(torch.ones(self.out_channels, 1, 1, 1))
        nn.init.kaiming_normal_(self.weight, nonlinearity='linear')
        nn.init.zeros_(self.bias)

    def _std_weight(self):
        w = self.weight
        fan_in = w[0].numel()
        m = w.mean(dim=(1, 2, 3), keepdim=True)
        v = w.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        return self.gain * (w - m) * torch.rsqrt(v * fan_in + 1e-4)


def _n():
    return _CFG.get('cur', 'gn')


def Norm(c):
    n = _n()
    if n == 'gn':
        g = math.gcd(c, 4 if c <= 16 else 8)
        return nn.GroupNorm(g, c)
    if n == 'nf':
        return nn.Identity()
    return nn.BatchNorm2d(c, momentum=_CFG.get('bn_mom', 0.1))


def Conv(*a, **k):
    n = _n()
    if n == 'gn':
        return WSConv2d(*a, **k)
    if n == 'nf':
        return SWSConv2d(*a, **k)
    return nn.Conv2d(*a, **k)


class Act(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = RELU_GAIN if _n() == 'nf' else 1.0

    def forward(self, x):
        x = F.relu(x)
        return x * self.g if self.g != 1.0 else x


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = Conv(cin, cout - cin, 3, 2, 1, bias=False)
        self.pool = nn.MaxPool2d(2, 2)
        self.bn = Norm(cout)
        self.act = Act()

    def forward(self, x):
        return self.act(self.bn(torch.cat([self.conv(x), self.pool(x)], 1)))


class NB1D(nn.Module):
    def __init__(self, c, d=1, p=0.0):
        super().__init__()
        self.nf = _n() == 'nf'
        self.c1 = Conv(c, c, (3, 1), padding=(1, 0), bias=True)
        self.c2 = Conv(c, c, (1, 3), padding=(0, 1), bias=False)
        self.b1 = Norm(c)
        self.c3 = Conv(c, c, (3, 1), padding=(d, 0), dilation=(d, 1), bias=True)
        self.c4 = Conv(c, c, (1, 3), padding=(0, d), dilation=(1, d), bias=False)
        self.b2 = Norm(c)
        self.a1, self.a2, self.a3 = Act(), Act(), Act()
        self.drop = nn.Dropout2d(p) if p > 0 else nn.Identity()
        self.fixup = self.nf and _CFG.get('fixup', False)
        if self.nf:
            self.alpha = nn.Parameter(torch.full((1,), _CFG.get('alpha_init', 0.0) / SCALE))
            if self.fixup:
                self.fb1 = nn.Parameter(torch.zeros(1))
                self.fb2 = nn.Parameter(torch.zeros(1))
        elif _CFG.get('zero_gamma', False):
            nn.init.zeros_(self.b2.weight)

    def forward(self, x):
        if self.fixup:
            y = self.a1(self.c1(x + SCALE * self.fb1))
        else:
            y = self.a1(self.c1(x))
        y = self.a2(self.b1(self.c2(y)))
        if self.fixup:
            y = y + SCALE * self.fb2
        y = self.a3(self.c3(y))
        y = self.drop(self.b2(self.c4(y)))
        if self.nf:
            return x + (SCALE * self.alpha) * y
        return F.relu(y + x)


class StripPool(nn.Module):
    def __init__(self, c):
        super().__init__()
        m = c // 2
        self.red = nn.Sequential(Conv(c, m, 1, bias=False), Norm(m), Act())
        self.ch = nn.Sequential(Conv(m, m, (3, 1), padding=(1, 0), bias=False), Norm(m))
        self.cw = nn.Sequential(Conv(m, m, (1, 3), padding=(0, 1), bias=False), Norm(m))
        self.act = Act()
        self.out = Conv(m, c, 1, bias=True)
        self.use_gain = _n() == 'nf' and _CFG.get('sp_gain', False)
        if self.use_gain:
            self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        H, W = x.shape[2:]
        y = self.red(x)
        h = self.ch(F.adaptive_avg_pool2d(y, (H, 1)))
        w = self.cw(F.adaptive_avg_pool2d(y, (1, W)))
        g = torch.sigmoid(self.out(self.act(h + w)))
        if self.use_gain:
            return x + (SCALE * self.gamma) * (x * g)
        return x * g + x


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.proj = nn.Sequential(Conv(cin + cskip, cout, 1, bias=False), Norm(cout), Act())

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.proj(torch.cat([x, skip], 1))


class ERFNetV4(nn.Module):
    def __init__(self, ch=(16, 32, 64), n_s4=2, dils=(2, 4, 8, 16, 2, 4, 8, 16), n_dec=(1, 1),
                 norm='nf', norm_lo=None, norm_hi=None, bn_mom=0.01, drop=(0.03, 0.1),
                 zero_gamma=True, ctx='strip_pool', alpha_init=0.2, fixup=True, sp_gain=True,
                 in_std=True):
        super().__init__()
        nlo = norm_lo or norm
        nhi = norm_hi or norm
        self.in_std = in_std
        _CFG.clear()
        _CFG.update(bn_mom=bn_mom, zero_gamma=zero_gamma, alpha_init=alpha_init,
                    fixup=fixup, sp_gain=sp_gain)
        c1, c2, c3 = ch
        _CFG['cur'] = nhi
        self.d1 = Down(3, c1)
        self.d2 = Down(c1, c2)
        self.e2 = nn.Sequential(*[NB1D(c2, 1, drop[0]) for _ in range(n_s4)])
        _CFG['cur'] = nlo
        self.d3 = Down(c2, c3)
        self.e3 = nn.Sequential(*[NB1D(c3, d, drop[1]) for d in dils])
        self.ctx = StripPool(c3) if ctx == 'strip_pool' else nn.Identity()
        _CFG['cur'] = nhi
        self.u2 = Up(c3, c2, c2)
        self.r2 = nn.Sequential(*[NB1D(c2, 1, 0.0) for _ in range(n_dec[0])])
        self.u1 = Up(c2, c1, c1)
        self.r1 = nn.Sequential(*[NB1D(c1, 1, 0.0) for _ in range(n_dec[1])])
        self.head = nn.Conv2d(c1, 1, 1)
        _CFG.clear()

    def forward(self, x):
        H, W = x.shape[2:]
        if self.in_std:
            m = x.mean(dim=(2, 3), keepdim=True)
            s = x.var(dim=(2, 3), keepdim=True, unbiased=False)
            x = (x - m) * torch.rsqrt(s + 1e-5)
        s2 = self.d1(x)
        s4 = self.e2(self.d2(s2))
        s8 = self.ctx(self.e3(self.d3(s4)))
        y = self.r2(self.u2(s8, s4))
        y = self.r1(self.u1(y, s2))
        return F.interpolate(self.head(y), size=(H, W), mode='bilinear', align_corners=False)


def build_model(**kw):
    return ERFNetV4(**kw)
