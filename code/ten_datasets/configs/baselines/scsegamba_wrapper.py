"""Wrapper: SCSegamba (CVPR 2025) as a baseline under our fixed protocol.

Source: https://github.com/Karl1109/SCSegamba (cloned to third_party/SCSegamba). The network code is
used unchanged. This file only:
  - provides small PyTorch stand-ins for the mmcv / mmcls helpers the backbone imports
    (norm/dropout builders, BaseModule, the backbone registry, positional-embedding resize,
    adaptive padding). These are re-implementations of the same simple functions, so the
    network itself is unchanged, and the old mmcv-full version the repository pins is not needed,
  - a PyTorch RMSNorm stand-in for the Triton one (imported but not used: use_rms_norm=False),
  - requires the real compiled mamba_ssm selective-scan kernel,
  - resizes 448x448 input to 512x512 (the decoder's sizes are hard-coded for 512) and back.
No pretrained weights (trains from scratch, as in the paper). Output is a raw logit map.
"""
import math
import os
import sys
import types
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

NET_SIZE = 512


def _root():
    return os.environ.get("CRACK_ROOT", os.getcwd())


def _mod(name, path=None, **attrs):
    m = types.ModuleType(name)
    m.__path__ = [path] if path else []
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def _to_2tuple(x):
    return tuple(x) if isinstance(x, (list, tuple)) else (x, x)


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg

    def init_weights(self):
        pass


class ModuleList(nn.ModuleList):
    def __init__(self, modules=None, init_cfg=None):
        super().__init__(modules)


class _Registry:
    def register_module(self, *a, **k):
        return lambda cls: cls


def _build_norm_layer(cfg, num_features, postfix=""):
    cfg = dict(cfg)
    t = cfg.pop("type")
    if t == "LN":
        return f"ln{postfix}", nn.LayerNorm(num_features, eps=cfg.get("eps", 1e-5))
    if t in ("BN", "BN2d", "SyncBN"):
        return f"bn{postfix}", nn.BatchNorm2d(num_features, eps=cfg.get("eps", 1e-5))
    if t == "GN":
        return f"gn{postfix}", nn.GroupNorm(cfg["num_groups"], num_features, eps=cfg.get("eps", 1e-5))
    raise ValueError(f"unsupported norm type {t}")


def _build_conv_layer(cfg, *args, **kwargs):
    return nn.Conv2d(*args, **kwargs)


def _trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


def _build_dropout(cfg):
    cfg = dict(cfg)
    t = cfg.pop("type")
    p = cfg.get("drop_prob", cfg.get("p", 0.0))
    if t == "DropPath":
        from timm.layers import DropPath
        return DropPath(p)
    return nn.Dropout(p)


class AdaptivePadding(nn.Module):
    """Same behaviour as mmcv's AdaptivePadding: pad so the input is fully covered by the filter."""

    def __init__(self, kernel_size=1, stride=1, dilation=1, padding="corner"):
        super().__init__()
        assert padding in ("same", "corner")
        self.padding = padding
        self.kernel_size = _to_2tuple(kernel_size)
        self.stride = _to_2tuple(stride)
        self.dilation = _to_2tuple(dilation)

    def get_pad_shape(self, input_shape):
        ih, iw = input_shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        oh, ow = math.ceil(ih / sh), math.ceil(iw / sw)
        pad_h = max((oh - 1) * sh + (kh - 1) * self.dilation[0] + 1 - ih, 0)
        pad_w = max((ow - 1) * sw + (kw - 1) * self.dilation[1] + 1 - iw, 0)
        return pad_h, pad_w

    def forward(self, x):
        pad_h, pad_w = self.get_pad_shape(x.size()[-2:])
        if pad_h > 0 or pad_w > 0:
            if self.padding == "corner":
                x = F.pad(x, [0, pad_w, 0, pad_h])
            else:
                x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2])
        return x


def _resize_pos_embed(pos_embed, src_shape, dst_shape, mode="bicubic", num_extra_tokens=1):
    if src_shape[0] == dst_shape[0] and src_shape[1] == dst_shape[1]:
        return pos_embed
    _, L, C = pos_embed.shape
    src_h, src_w = src_shape
    extra = pos_embed[:, :num_extra_tokens]
    w = pos_embed[:, num_extra_tokens:].reshape(1, src_h, src_w, C).permute(0, 3, 1, 2)
    w = F.interpolate(w, size=dst_shape, align_corners=False, mode=mode)
    w = torch.flatten(w, 2).transpose(1, 2)
    return torch.cat((extra, w), dim=1)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, **kwargs):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x, *a, **k):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _stubs(repo):
    # mmcv (only the helpers the backbone uses)
    _mod("mmcv")
    _mod("mmcv.cnn", build_norm_layer=_build_norm_layer, build_conv_layer=_build_conv_layer)
    _mod("mmcv.cnn.utils")
    _mod("mmcv.cnn.utils.weight_init", trunc_normal_=_trunc_normal_)
    _mod("mmcv.cnn.bricks")
    _mod("mmcv.cnn.bricks.transformer", build_dropout=_build_dropout, AdaptivePadding=AdaptivePadding)
    _mod("mmcv.runner")
    _mod("mmcv.runner.base_module", BaseModule=BaseModule, ModuleList=ModuleList)
    _mod("mmcv.utils", to_2tuple=_to_2tuple)
    # mmcls: real files for SAVSS_dev, stand-ins for the registry/utils (skips mmcls/__init__.py)
    _mod("mmcls", path=os.path.join(repo, "mmcls"))
    _mod("mmcls.models")
    _mod("mmcls.models.builder", BACKBONES=_Registry())
    _mod("mmcls.models.utils", resize_pos_embed=_resize_pos_embed, to_2tuple=_to_2tuple)
    _mod("mmcls.models.backbones")
    _mod("mmcls.models.backbones.base_backbone", BaseBackbone=BaseModule)
    # mamba_ssm: the real selective-scan CUDA kernel is required; RMSNorm stand-in (unused).
    # Register the package without running its __init__ (which imports the Mamba-2/3 language
    # models and their extra dependencies, none of which SCSegamba uses).
    import importlib.util
    spec = importlib.util.find_spec("mamba_ssm")
    if spec is not None and "mamba_ssm" not in sys.modules:
        _mod("mamba_ssm", path=list(spec.submodule_search_locations)[0])
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn  # noqa: F401
    except Exception as e:
        raise RuntimeError("SCSegamba needs the compiled mamba_ssm selective-scan kernel; see the setup notes. "
                           f"Import error: {e}")
    try:
        from mamba_ssm.ops.triton.layernorm import RMSNorm as _r  # noqa: F401
    except Exception:
        sys.modules["mamba_ssm.ops.triton.layernorm"] = types.SimpleNamespace(RMSNorm=RMSNorm)


class Wrapped(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        h, w = x.shape[-2:]
        if (h, w) != (NET_SIZE, NET_SIZE):
            x = F.interpolate(x, size=(NET_SIZE, NET_SIZE), mode="bilinear", align_corners=False)
        y = self.net(x)
        if y.shape[-2:] != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return y


def build_model():
    repo = os.path.join(_root(), "third_party", "SCSegamba")
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"SCSegamba code not found at {repo} (git clone it into third_party/)")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    _stubs(repo)
    from models.decoder import build
    # Newer PyTorch keeps the memory layout of permuted inputs through convolutions, so the
    # .view() calls in DySample (copied from the DySample repo) fail on non-contiguous tensors.
    # Making the inputs contiguous gives exactly the same values.
    import models.DySample as ds
    if not getattr(ds.DySample, "_contig_patch", False):
        _orig_sample = ds.DySample.sample
        ds.DySample.sample = lambda self, x, offset: _orig_sample(self, x.contiguous(), offset.contiguous())
        ds.DySample._contig_patch = True
    args = SimpleNamespace(device="cpu", BCELoss_ratio=0.83, DiceLoss_ratio=0.17)
    model, _ = build(args)
    return Wrapped(model)
