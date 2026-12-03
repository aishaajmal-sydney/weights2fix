import torch
import torch.nn as nn
import torch.nn.functional as F

# litecrack3: litecrack2 (run_004/run_007) + options for regularisation (Dropout2d in the
# deep encoder / decoder) and normalisation type (BN or GroupNorm; GN is batch-independent,
# which may reduce the epoch-to-epoch validation noise caused by batch size 2).

NORM = {'type': 'bn', 'groups': 8}


def make_norm(c):
    if NORM['type'] == 'gn':
        g = NORM['groups']
        while c % g:
            g //= 2
        return nn.GroupNorm(max(g, 1), c)
    return nn.BatchNorm2d(c)


def cbr(cin, cout, k=3, s=1, d=1, g=1, act=True):
    if isinstance(k, int):
        pad = d * (k // 2)
    else:
        pad = (d * (k[0] // 2), d * (k[1] // 2))
    layers = [nn.Conv2d(cin, cout, k, s, padding=pad, dilation=d, groups=g, bias=False),
              make_norm(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, dil=1, strip=0, drop=0.0):
        super().__init__()
        self.use_res = stride == 1 and cin == cout
        self.c1 = cbr(cin, cout, 3, stride)
        self.c2 = cbr(cout, cout, 3, 1, dil, act=False)
        self.strip = strip
        if strip:
            self.sh = cbr(cout, cout, (1, strip), g=cout, act=False)
            self.sv = cbr(cout, cout, (strip, 1), g=cout, act=False)
        self.short = None if self.use_res else cbr(cin, cout, 1, stride, act=False)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        y = self.c1(x)
        z = self.c2(self.drop(y))
        if self.strip:
            z = z + self.sh(y) + self.sv(y)
        s = x if self.use_res else self.short(x)
        return F.relu(z + s)


class StripContext(nn.Module):
    def __init__(self, c):
        super().__init__()
        mid = max(c // 2, 16)
        self.red = cbr(c, mid, 1)
        self.h = cbr(mid, mid, (1, 3), act=False)
        self.v = cbr(mid, mid, (3, 1), act=False)
        self.g = nn.Conv2d(mid, mid, 1)
        self.fuse = nn.Sequential(nn.Conv2d(mid, c, 1, bias=True))

    def forward(self, x):
        H, W = x.shape[-2:]
        y = self.red(x)
        ph = self.h(F.adaptive_avg_pool2d(y, (1, W))).expand(-1, -1, H, W)
        pv = self.v(F.adaptive_avg_pool2d(y, (H, 1))).expand(-1, -1, H, W)
        pg = self.g(F.adaptive_avg_pool2d(y, 1))
        att = torch.sigmoid(self.fuse(F.relu(ph + pv + pg)))
        return x * att + x


class Up(nn.Module):
    def __init__(self, cin, cskip, cout, strip=0, drop=0.0):
        super().__init__()
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.conv = cbr(cin + cskip, cout, 3)
        self.strip = strip
        if strip:
            self.sh = cbr(cout, cout, (1, strip), g=cout, act=False)
            self.sv = cbr(cout, cout, (strip, 1), g=cout, act=False)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        y = self.conv(self.drop(torch.cat([x, skip], 1)))
        if self.strip:
            y = F.relu(y + self.sh(y) + self.sv(y))
        return y


class LiteCrack3(nn.Module):
    def __init__(self, widths=(16, 32, 48, 96, 128), depths=(1, 2, 2, 2), dils=(1, 2, 4),
                 dec=(64, 48, 32, 16), enc_strip=9, dec_strip=9, strip_stages=(1, 2, 3),
                 enc_drop=0.0, dec_drop=0.0, head_drop=0.0, norm='bn', bn_mom=0.1):
        super().__init__()
        NORM['type'] = norm
        w = widths
        self.stem = nn.Sequential(cbr(3, w[0], 3, 2), cbr(w[0], w[0], 3))  # s2
        stages = []
        cin = w[0]
        for i, (c, n) in enumerate(zip(w[1:], depths)):
            st = enc_strip if i in strip_stages else 0
            dp = enc_drop if i >= 2 else 0.0
            blocks = [ConvBlock(cin, c, 2, strip=st, drop=dp)]
            for j in range(1, n):
                d = dils[(j - 1) % len(dils)] if i >= 2 else 1
                blocks.append(ConvBlock(c, c, 1, d, strip=st, drop=dp))
            stages.append(nn.Sequential(*blocks))
            cin = c
        self.stages = nn.ModuleList(stages)
        self.ctx = StripContext(w[-1])
        self.up4 = Up(w[4], w[3], dec[0], dec_strip, dec_drop)
        self.up3 = Up(dec[0], w[2], dec[1], dec_strip, dec_drop)
        self.up2 = Up(dec[1], w[1], dec[2], dec_strip, 0.0)
        self.up1 = Up(dec[2], w[0], dec[3], 0, 0.0)
        hc = dec[3]
        self.head = nn.Sequential(cbr(hc, hc, 3),
                                  nn.Dropout2d(head_drop) if head_drop > 0 else nn.Identity(),
                                  nn.Conv2d(hc, 1, 1))
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = bn_mom

    def forward(self, x):
        H, W = x.shape[-2:]
        s2 = self.stem(x)
        s4 = self.stages[0](s2)
        s8 = self.stages[1](s4)
        s16 = self.stages[2](s8)
        s32 = self.ctx(self.stages[3](s16))
        y = self.up4(s32, s16)
        y = self.up3(y, s8)
        y = self.up2(y, s4)
        y = self.up1(y, s2)
        y = self.head(y)
        return F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)


def build_model(**kwargs):
    for k in ('widths', 'depths', 'dils', 'dec', 'strip_stages'):
        if k in kwargs:
            kwargs[k] = tuple(kwargs[k])
    return LiteCrack3(**kwargs)
