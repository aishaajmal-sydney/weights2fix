"""GN residual U-Net + built-in regularisation (model_designer, round 3).
Identical to gn_unet.py (run_001/005 base) when dropblock_p=0 and drop_path=0.
Adds:
  - DropBlock (self-written, train-only; identity in eval) after every ResBlock of the
    levels listed in dropblock_levels (encoder AND decoder), block size per level.
    Level i has stride 2**i (0=full res, 1=s2, 2=s4, 3=s8, 4=s16).
  - Stochastic depth (drop-path) on the residual branch of encoder ResBlocks,
    rate rising linearly from 0 to drop_path over encoder blocks.
  - optional transformer bottleneck (as gn_unet.py) and optional SA-UNet spatial attention before head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c, g=8):
    g = min(g, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


class DropBlock(nn.Module):
    def __init__(self, p=0.1, k=3):
        super().__init__()
        self.p, self.k = p, k

    def forward(self, x):
        if not self.training or self.p <= 0:
            return x
        B, C, H, W = x.shape
        k = min(self.k, H, W)
        gamma = self.p / (k * k) * (H * W) / ((H - k + 1) * (W - k + 1))
        seed = (torch.rand(B, C, H, W, device=x.device, dtype=x.dtype) < gamma).to(x.dtype)
        block = F.max_pool2d(seed, k, 1, k // 2)
        if block.shape[-2:] != (H, W):
            block = block[..., :H, :W]
        keep = 1.0 - block
        scale = keep.numel() / keep.sum().clamp(min=1.0)
        return x * keep * scale


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, groups=8, drop_path=0.0):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = gn(cout, groups)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = gn(cout, groups)
        self.act = nn.GELU()
        self.dp = drop_path
        if cin == cout and stride == 1:
            self.skip = nn.Identity()
        else:
            layers = []
            if stride > 1:
                layers.append(nn.AvgPool2d(stride, stride))
            layers += [nn.Conv2d(cin, cout, 1, bias=False), gn(cout, groups)]
            self.skip = nn.Sequential(*layers)

    def forward(self, x):
        y = self.act(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        if self.training and self.dp > 0:
            keep = 1.0 - self.dp
            m = (torch.rand(y.shape[0], 1, 1, 1, device=y.device, dtype=y.dtype) < keep).to(y.dtype)
            y = y * m / keep
        return self.act(y + self.skip(x))


class MHSA(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(o.transpose(1, 2).reshape(B, N, D))


class TBlock(nn.Module):
    def __init__(self, d, heads, mlp=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = MHSA(d, heads)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * mlp)
        self.dw = nn.Conv2d(d * mlp, d * mlp, 3, 1, 1, groups=d * mlp)
        self.fc2 = nn.Linear(d * mlp, d)

    def forward(self, x, H, W):
        x = x + self.attn(self.ln1(x))
        y = self.fc1(self.ln2(x))
        B, N, C = y.shape
        y = self.dw(y.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)
        return x + self.fc2(F.gelu(y))


class TransformerBottleneck(nn.Module):
    def __init__(self, c, d=256, layers=4, heads=8):
        super().__init__()
        self.inp = nn.Conv2d(c, d, 1)
        self.pos = nn.Conv2d(d, d, 3, 1, 1, groups=d)
        self.blocks = nn.ModuleList([TBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Conv2d(d, c, 1, bias=False), gn(c))

    def forward(self, x):
        B, _, H, W = x.shape
        t = self.inp(x)
        t = t + self.pos(t)
        t = t.flatten(2).transpose(1, 2)
        for b in self.blocks:
            t = b(t, H, W)
        t = self.ln(t).transpose(1, 2).reshape(B, -1, H, W)
        return F.gelu(x + self.out(t))


class SpatialAttn(nn.Module):
    """SA-UNet spatial attention: channel mean+max -> 7x7 conv -> sigmoid (starts ~open)."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, 1, 3)
        nn.init.zeros_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 2.0)

    def forward(self, x):
        a = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.conv(a))


class GNUNetReg(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 512), enc_blocks=(1, 2, 2, 2, 2), dec_blocks=1,
                 dropblock_p=0.0, dropblock_levels=(2, 3, 4), dropblock_sizes=(5, 3, 3),
                 drop_path=0.0, trans_layers=0, trans_dim=256, trans_heads=8,
                 spatial_attn=False, groups=8):
        super().__init__()
        L = len(widths)
        dbk = dict(zip(dropblock_levels, dropblock_sizes))

        def db(i):
            return DropBlock(dropblock_p, dbk[i]) if (dropblock_p > 0 and i in dbk) else nn.Identity()

        n_enc = sum(enc_blocks)
        rates = [drop_path * j / max(n_enc - 1, 1) for j in range(n_enc)]
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), gn(widths[0], groups), nn.GELU())
        self.enc = nn.ModuleList()
        j = 0
        for i in range(L):
            cin = widths[0] if i == 0 else widths[i - 1]
            blocks = []
            for b in range(enc_blocks[i]):
                blocks.append(ResBlock(cin if b == 0 else widths[i], widths[i],
                                       (1 if i == 0 else 2) if b == 0 else 1, groups, rates[j]))
                blocks.append(db(i))
                j += 1
            self.enc.append(nn.Sequential(*blocks))
        self.bott = TransformerBottleneck(widths[-1], trans_dim, trans_layers, trans_heads) if trans_layers > 0 else nn.Identity()
        self.red = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(L - 2, -1, -1):
            c = widths[i]
            self.red.append(nn.Sequential(nn.Conv2d(widths[i + 1], c, 1, bias=False), gn(c, groups), nn.GELU()))
            blocks = []
            for b in range(dec_blocks):
                blocks.append(ResBlock(2 * c if b == 0 else c, c, 1, groups))
                blocks.append(db(i))
            self.dec.append(nn.Sequential(*blocks))
        self.sa = SpatialAttn() if spatial_attn else nn.Identity()
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for blk in self.enc:
            x = blk(x)
            feats.append(x)
        x = self.bott(feats[-1])
        for red, dec, s in zip(self.red, self.dec, feats[:-1][::-1]):
            x = F.interpolate(red(x), size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
        return self.head(self.sa(x))


def build_model(**kw):
    for k in ("widths", "enc_blocks", "dropblock_levels", "dropblock_sizes"):
        if k in kw:
            kw[k] = tuple(kw[k])
    return GNUNetReg(**kw)
