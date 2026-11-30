import torch
import torch.nn as nn
import torch.nn.functional as F

# unetlite6 = unetlite5 (GroupNorm residual compact U-Net) + spatial dropout regularisation
# against late-epoch overfitting observed in run_019/020/021.
_NORM = {'groups': 4}


def norm(c):
    g = min(_NORM['groups'], c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def cbr(cin, cout, k=3, s=1, d=1, g=1):
    p = d * (k - 1) // 2
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, dilation=d, groups=g, bias=False),
                         norm(cout), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, dil=1, drop=0.0):
        super().__init__()
        self.c1 = cbr(cin, cout, 3, stride, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, dil, dilation=dil, bias=False), norm(cout))
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), norm(cout))

    def forward(self, x):
        s = x if self.sc is None else self.sc(x)
        return F.relu(self.c2(self.drop(self.c1(x))) + s, inplace=True)


class StripContext(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = nn.Conv2d(c, c, (1, 3), padding=(0, 1), groups=c, bias=True)
        self.v = nn.Conv2d(c, c, (3, 1), padding=(1, 0), groups=c, bias=True)
        self.g = nn.Conv2d(c, c, 1)
        self.fuse = cbr(c, c, 1)

    def forward(self, x):
        H, W = x.shape[2:]
        ph = self.h(F.adaptive_avg_pool2d(x, (1, W))).expand(-1, -1, H, W)
        pv = self.v(F.adaptive_avg_pool2d(x, (H, 1))).expand(-1, -1, H, W)
        gate = torch.sigmoid(ph + pv + self.g(F.adaptive_avg_pool2d(x, 1)))
        return self.fuse(x * gate) + x


class UNetLite6(nn.Module):
    def __init__(self, ch=(8, 16, 24, 48, 64), dils=(1, 2), drop_enc=0.1, drop_head=0.1, num_classes=1):
        super().__init__()
        self.stem = nn.Sequential(cbr(3, ch[0], 3, 2), cbr(ch[0], ch[0], 3))  # s2
        enc = []
        for i in range(1, 5):
            dr = drop_enc if i >= 2 else 0.0
            blocks = [ResBlock(ch[i - 1], ch[i], 2, drop=dr)]
            if i == 4:
                blocks += [ResBlock(ch[4], ch[4], 1, d, drop=dr) for d in dils]
                blocks.append(StripContext(ch[4]))
            enc.append(nn.Sequential(*blocks))
        self.enc = nn.ModuleList(enc)
        self.dec = nn.ModuleList([cbr(ch[i + 1] + ch[i], ch[i]) for i in range(3, -1, -1)])
        self.hdrop = nn.Dropout2d(drop_head) if drop_head > 0 else nn.Identity()
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def forward(self, x):
        size = x.shape[2:]
        feats = [self.stem(x)]
        for e in self.enc:
            feats.append(e(feats[-1]))
        d = feats[4]
        for j, i in enumerate(range(3, -1, -1)):
            d = F.interpolate(d, size=feats[i].shape[2:], mode='bilinear', align_corners=False)
            d = self.dec[j](torch.cat([d, feats[i]], 1))
        return F.interpolate(self.head(self.hdrop(d)), size=size, mode='bilinear', align_corners=False)


def build_model(gn_groups=4, num_classes=1, **kwargs):
    _NORM['groups'] = gn_groups
    for k in ('ch', 'dils'):
        if k in kwargs:
            kwargs[k] = tuple(kwargs[k])
    return UNetLite6(num_classes=num_classes, **kwargs)
