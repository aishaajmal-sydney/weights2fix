"""Wrapper: RIFT (2026, MIT licence) as a lightweight crack-segmentation baseline.

Source: https://github.com/xauat-liushipeng/RIFT (cloned to third_party/RIFT). Pure PyTorch, no
custom kernels. The network code is used unchanged, with the architecture settings from the
paper's README and the training script's defaults (kernel 13, expand 2.0, drop-path 0.05, GN 8).
The output size is set to our 448x448 input, so no resizing is needed. Trains from scratch, as in
the paper. Output is a raw logit map.

  variant="B": dims 32,64,128,192  depths 2,2,3,2  decoder 64   (RIFT-B)
  variant="T": dims 16,32,64,128   depths 2,2,2,1  decoder 48   (RIFT-T)
"""
import os
import sys

import torch.nn as nn
import torch.nn.functional as F

SIZE = 448
VARIANTS = {"B": dict(dims=(32, 64, 128, 192), depths=(2, 2, 3, 2), decoder_dim=64),
            "T": dict(dims=(16, 32, 64, 128), depths=(2, 2, 2, 1), decoder_dim=48)}


class Wrapped(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y = self.net(x)
        if y.shape[-2:] != x.shape[-2:]:
            y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return y


def build_model(variant="B"):
    repo = os.path.join(os.environ.get("CRACK_ROOT", os.getcwd()), "third_party", "RIFT")
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"RIFT code not found at {repo} (git clone it into third_party/)")
    if repo not in sys.path:
        sys.path.append(repo)
    from rift import RIFT
    net = RIFT(kernel_size=13, expand_ratio=2.0, drop_path_rate=0.05, gn_groups=8,
               out_size=(SIZE, SIZE), **VARIANTS[variant])
    return Wrapped(net)
