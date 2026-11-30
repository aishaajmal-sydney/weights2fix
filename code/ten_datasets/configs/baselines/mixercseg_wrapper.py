"""Wrapper: MixerCSeg (CVPR 2026) as a baseline under our fixed protocol.

Source: https://github.com/spiderforest/MixerCSeg (cloned to third_party/MixerCSeg). The network code
is used unchanged. This file only:
  - provides stand-ins for two logging/checkpoint helpers imported from mmcv/mmsegmentation and for
    fvcore (FLOP counting), none of which the forward pass uses,
  - uses the PyTorch cross-scan instead of Triton (V100-safe),
  - requires the compiled selective-scan kernel (selective_scan_cuda_oflex); without it the code
    would fall back to a pure-Python loop that is far too slow to train,
  - resizes 448x448 input to 512x512 (the HoG module needs multiples of 512) and the output back.
No pretrained weights (trains from scratch, as in the paper). Output is a raw logit map.
"""
import os
import sys
import types
from types import SimpleNamespace

import torch.nn as nn
import torch.nn.functional as F

NET_SIZE = 512


def _root():
    return os.environ.get("CRACK_ROOT", os.getcwd())


def _stub(name, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    m = types.ModuleType(name)
    m.__path__ = []
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def _stubs():
    try:
        from mmseg.utils import get_root_logger  # noqa: F401
    except Exception:
        import logging
        _stub("mmseg")
        _stub("mmseg.utils", get_root_logger=lambda *a, **k: logging.getLogger("mixercseg"))
    try:
        from mmcv.runner import _load_checkpoint  # noqa: F401
    except Exception:
        _stub("mmcv")
        _stub("mmcv.runner", _load_checkpoint=lambda *a, **k: {})
    try:
        import fvcore.nn  # noqa: F401
    except Exception:
        def _na(*a, **k):
            raise RuntimeError("fvcore not installed")
        _stub("fvcore")
        _stub("fvcore.nn", FlopCountAnalysis=_na, flop_count_str=_na, flop_count=_na, parameter_count=_na)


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


def _oflex_from_mamba():
    """If VMamba's own kernel (selective_scan_cuda_oflex) is not built, provide it through the
    official mamba_ssm kernel (selective_scan_cuda). MixerCSeg's blocks run the scan in float32
    (forward type v2, force_fp32), where both kernels compute the same selective scan, so the
    network is unchanged; only the CUDA implementation differs."""
    try:
        import selective_scan_cuda_oflex  # noqa: F401
        return "oflex"
    except ImportError:
        pass
    try:
        import selective_scan_cuda as ssc
    except ImportError:
        return None
    import torch

    def fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows=1, oflex=True):
        if u.dtype != torch.float32:
            raise RuntimeError("mamba kernel shim expects float32 inputs (force_fp32)")
        return ssc.fwd(u, delta, A, B, C, D, None, delta_bias, delta_softplus)

    def bwd(u, delta, A, B, C, D, delta_bias, dout, x, delta_softplus, nrows=1):
        return ssc.bwd(u, delta, A, B, C, D, None, delta_bias, dout.float(), x, None, None,
                       delta_softplus, False)

    sys.modules["selective_scan_cuda_oflex"] = types.SimpleNamespace(fwd=fwd, bwd=bwd)
    return "mamba"


def build_model():
    repo = os.path.join(_root(), "third_party", "MixerCSeg")
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"MixerCSeg code not found at {repo} (git clone it into third_party/)")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    _stubs()
    kernel = _oflex_from_mamba()
    print(f"[mixercseg] selective-scan kernel: {kernel}", flush=True)
    from models import build_MixerCSeg
    csms6s = sys.modules.get("VMamba.models.csms6s")
    if csms6s is None or not getattr(csms6s, "WITH_SELECTIVESCAN_OFLEX", False):
        raise RuntimeError("MixerCSeg needs the compiled selective_scan_cuda_oflex kernel "
                           "(third_party/MixerCSeg/VMamba/models/kernels/selective_scan); see the setup notes")
    csm = sys.modules.get("VMamba.models.csm_triton")
    if csm is not None:
        csm.WITH_TRITON = False
    args = SimpleNamespace(device="cpu", load_width=NET_SIZE, load_height=NET_SIZE,
                           BCELoss_ratio=0.87, DiceLoss_ratio=0.13)
    model, _ = build_MixerCSeg(args)
    # Mixed precision (AMP, part of our protocol): MixerCSeg writes the outputs of its global/local
    # mixer modules back into the float32 scan output in place (vmamba.py, `ys[...] = g_ys`).
    # Under autocast those outputs are float16 and PyTorch refuses the mixed-dtype write. Casting
    # them to float32 makes the write valid; the values and the network are unchanged.
    n = 0
    for m in model.modules():
        for name in ("global_module", "local_module"):
            sub = getattr(m, name, None)
            if isinstance(sub, nn.Module):
                sub.register_forward_hook(lambda mod, inp, out: out.float() if hasattr(out, "float") else out)
                n += 1
    print(f"[mixercseg] float32 cast on {n} mixer outputs", flush=True)
    return Wrapped(model)
