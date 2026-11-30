"""Wrapper: LKT-Net (Large-kernel Pooling Transformer) as a baseline under our fixed protocol.

Source: https://github.com/wjxcsust2024/LKT-Net (cloned to third_party/LKT-Net). The network code is
used unchanged. This file only:
  - provides an empty stand-in for `Separable_convolution` (imported by block.py but missing from
    the repository; its S_conv is never used),
  - resizes the 448x448 input to 512x512 (the network's sizes are hard-coded for 512) and resizes
    the output logits back to the input size.
The model has no pretrained weights; it always trains from scratch. Output is a raw logit map.
"""
import os
import sys
import types

import torch.nn as nn
import torch.nn.functional as F

NET_SIZE = 512


def _root():
    return os.environ.get("CRACK_ROOT", os.getcwd())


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
    repo = os.path.join(_root(), "third_party", "LKT-Net")
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"LKT-Net code not found at {repo} (git clone it into third_party/)")
    # The repository contains a script called statistics.py that would hide Python's own
    # `statistics` module (used by triton/torch). Load the real one first and put the repository
    # at the END of the search path so it never shadows installed modules.
    import statistics  # noqa: F401
    import timm  # noqa: F401
    if repo not in sys.path:
        sys.path.append(repo)
    if "Separable_convolution" not in sys.modules:
        stub = types.ModuleType("Separable_convolution")
        stub.S_conv = None
        sys.modules["Separable_convolution"] = stub
    import Net as lkt
    return Wrapped(lkt.Net())
