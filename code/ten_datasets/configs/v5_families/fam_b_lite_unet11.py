import torch
import torch.nn as nn
import torch.nn.functional as F

# lite_unet11: builds on lite_unet6 / run_010 (76.68 mDS, 3.33 GF, 5.86 ms).
# Data: crack width at 448 median 16 px, p10 7 px (labels are fairly wide). Latency of run_010 is
# dominated by 224x224 tensors (full 3x3 stem conv 32->32 and the stride-2 decoder block).
# Here: decoder ends at stride 4 (112x112, ~2 cells across a p10-width crack), the stride-2 path
# is reduced to one thin stem conv (no stride-2 skip). Optionally a light stride-2 refinement head
# that uses the stem features (cheap, c0 channels) to sharpen edges: 'hr_head'.
# Everything else (fused stride-4 stage, IR stages, strip + PPM context, regularisation) as run_010.


def Norm(c):
    g = 8 if c % 8 == 0 else (4 if c % 4 == 0 else 1)
    return nn.GroupNorm(g, c)


def cna(cin, cout, k=3, s=1, d=1, groups=1, act=True, norm=True):
    pad = d * (k // 2)
    layers = [nn.Conv2d(cin, cout, k, s, padding=pad, dilation=d, groups=groups, bias=not norm)]
    if norm:
        layers.append(Norm(cout))
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def drop_path(x, p, training):
    if p <= 0.0 or not training:
        return x
    keep = 1.0 - p
    mask = x.new_empty(x.shape[0], 1, 1, 1).bernoulli_(keep)
    return x * mask / keep


class IR(nn.Module):
    def __init__(self, cin, cout, s=1, e=4, d=1, dp=0.0, fused=False):
        super().__init__()
        mid = cin * e
        self.use_res = (s == 1 and cin == cout)
        self.dp = dp
        if fused:
            self.body = nn.Sequential(cna(cin, mid, k=3, s=s, d=d), cna(mid, cout, k=1, act=False))
        else:
            self.body = nn.Sequential(cna(cin, mid, k=1, norm=False),
                                      cna(mid, mid, k=3, s=s, d=d, groups=mid),
                                      cna(mid, cout, k=1, act=False))

    def forward(self, x):
        y = self.body(x)
        if self.use_res:
            return x + drop_path(y, self.dp, self.training)
        return y


class StripContext(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = nn.Conv2d(c, c, 1)
        self.v = nn.Conv2d(c, c, 1)
        self.hconv = nn.Conv2d(c, c, (1, 3), padding=(0, 1), groups=c)
        self.vconv = nn.Conv2d(c, c, (3, 1), padding=(1, 0), groups=c)
        self.g = nn.Conv2d(c, c, 1)
        self.fuse = cna(c, c, k=1)

    def forward(self, x):
        H, W = x.shape[-2:]
        ph = self.hconv(self.h(F.adaptive_avg_pool2d(x, (1, W)))).expand(-1, -1, H, W)
        pv = self.vconv(self.v(F.adaptive_avg_pool2d(x, (H, 1)))).expand(-1, -1, H, W)
        g = torch.sigmoid(self.g(F.adaptive_avg_pool2d(x, 1)))
        return x + self.fuse(F.relu(ph + pv)) * g


class PPM(nn.Module):
    def __init__(self, c, bins=(1, 2, 4, 8)):
        super().__init__()
        r = max(c // 4, 8)
        self.bins = bins
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(c, r, 1, bias=False), nn.ReLU(inplace=True)) for _ in bins])
        self.fuse = cna(c + r * len(bins), c, k=1)

    def forward(self, x):
        H, W = x.shape[-2:]
        outs = [x]
        for b, br in zip(self.bins, self.branches):
            y = br(F.adaptive_avg_pool2d(x, b))
            outs.append(F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False))
        return x + self.fuse(torch.cat(outs, 1))


class DecBlock(nn.Module):
    def __init__(self, cin, cskip, cout, p=0.0, d=1):
        super().__init__()
        self.proj = cna(cin + cskip, cout, k=1)
        self.dw = cna(cout, cout, k=3, d=d, groups=cout)
        self.pw = cna(cout, cout, k=1)
        self.drop = nn.Dropout2d(p) if p > 0 else nn.Identity()

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = self.proj(torch.cat([x, skip], 1))
        return self.drop(x + self.pw(self.dw(x)))


class LiteUNet11(nn.Module):
    def __init__(self, widths=(24, 48, 64, 128, 176), depths=(1, 3, 4, 5, 3), dec=(128, 64, 48),
                 expands=(2, 6, 4, 4), dil2=True, ppm=True, d1_dil=2, hr_head=False,
                 drop_path=0.3, p_enc=0.3, p_dec=0.2, num_classes=1):
        super().__init__()
        c0, c1, c2, c3, c4 = widths
        self.stem = cna(3, c0, s=2)
        n_res = sum(max(n - 1, 0) for n in depths[1:])
        self._i = 0

        def rate():
            r = drop_path * self._i / max(n_res - 1, 1)
            self._i += 1
            return r

        def stage(cin, cout, n, dils, e, fu):
            blocks = [IR(cin, cout, s=2, e=e, fused=fu)]
            for i in range(n - 1):
                blocks.append(IR(cout, cout, s=1, e=e, d=dils[i % len(dils)], dp=rate(), fused=fu))
            return nn.Sequential(*blocks)

        self.s1 = stage(c0, c1, depths[1], [1], expands[0], True)
        self.s2 = stage(c1, c2, depths[2], [1, 2] if dil2 else [1], expands[1], False)
        self.s3 = stage(c2, c3, depths[3], [1, 2, 4], expands[2], False)
        self.s4 = stage(c3, c4, depths[4], [1, 2], expands[3], False)
        ctx = [StripContext(c4)]
        if ppm:
            ctx.append(PPM(c4))
        self.ctx = nn.Sequential(*ctx)
        self.enc_drop = nn.Dropout2d(p_enc) if p_enc > 0 else nn.Identity()
        d3, d2, d1 = dec
        self.d3 = DecBlock(c4, c3, d3, p_dec)
        self.d2 = DecBlock(d3, c2, d2, p_dec)
        self.d1 = DecBlock(d2, c1, d1, 0.0, d=d1_dil)
        self.hr_head = hr_head
        if hr_head:
            # stride-2 refinement: upsampled d1 features (reduced) + stem features -> logits
            self.hr_red = cna(d1, c0, k=1)
            self.hr_dw = cna(c0, c0, k=3, groups=c0)
            self.head = nn.Conv2d(c0, num_classes, 1)
        else:
            self.head = nn.Conv2d(d1, num_classes, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        f0 = self.stem(x)
        f1 = self.s1(f0)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.enc_drop(self.ctx(self.s4(f3)))
        y = self.d3(f4, f3)
        y = self.d2(y, f2)
        y = self.d1(y, f1)
        if self.hr_head:
            y = self.hr_red(y)
            y = F.interpolate(y, size=f0.shape[-2:], mode='bilinear', align_corners=False) + f0
            y = y + self.hr_dw(y)
        y = self.head(y)
        return F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)


def build_model(num_classes=1, **kwargs):
    kwargs['num_classes'] = num_classes
    for k in ('widths', 'depths', 'dec', 'expands'):
        if k in kwargs:
            kwargs[k] = tuple(kwargs[k])
    return LiteUNet11(**kwargs)
