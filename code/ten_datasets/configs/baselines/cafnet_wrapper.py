"""Wrapper: CAFNet (CrackAwareFusionNet) as a baseline under our fixed protocol.

Source: https://github.com/ankthuw/CAFNet (cloned to third_party/CAFNet). The network code is used
unchanged. This file only:
  - stubs pytorch_lightning / torchmetrics (used only for training/logging, not by forward()),
  - chooses whether the ResNet18 branch starts from ImageNet weights (pretrained=True, as in the
    original code) or from scratch (pretrained=False),
  - returns only the main prediction (the model returns a 6-tuple; element 0 is the logit map).
Input 448x448 works directly (divisible by 32); output is a raw logit map at full resolution.
"""
import os
import sys
import types

import torch.nn as nn


def _root():
    return os.environ.get("CRACK_ROOT", os.getcwd())


def _stub_training_libs():
    try:
        import pytorch_lightning  # noqa: F401
    except Exception:
        pl = types.ModuleType("pytorch_lightning")

        class LightningModule(nn.Module):
            def save_hyperparameters(self, *a, **k):
                pass
        pl.LightningModule = LightningModule
        sys.modules["pytorch_lightning"] = pl
    try:
        import torchmetrics.classification  # noqa: F401
    except Exception:
        tm = types.ModuleType("torchmetrics")
        tmc = types.ModuleType("torchmetrics.classification")

        class _Metric(nn.Module):
            def __init__(self, *a, **k):
                super().__init__()
        for n in ["BinaryAccuracy", "BinaryF1Score", "BinaryJaccardIndex", "BinaryPrecision", "BinaryRecall"]:
            setattr(tmc, n, type(n, (_Metric,), {}))
        tm.classification = tmc
        sys.modules["torchmetrics"] = tm
        sys.modules["torchmetrics.classification"] = tmc


class Wrapped(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y = self.net(x)
        return y[0] if isinstance(y, (tuple, list)) else y


def build_model(pretrained: bool = True):
    repo = os.path.join(_root(), "third_party", "CAFNet", "CrackAwareFusionNet")
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"CAFNet code not found at {repo} (git clone it into third_party/)")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    _stub_training_libs()
    import torchvision.models as tvm
    orig = tvm.resnet18
    tvm.resnet18 = lambda weights=None, **k: orig(weights=(tvm.ResNet18_Weights.DEFAULT if pretrained else None), **k)
    try:
        import model as cafnet_model
    finally:
        tvm.resnet18 = orig
    net = cafnet_model.CrackAwareFusionNet()
    for attr in ["loss_fn", "accuracy", "f1_score", "recall", "precision", "jaccard_ind", "dice_loss_fn"]:
        if hasattr(net, attr):
            delattr(net, attr)   # training-only metric/loss objects; not part of the network
    return Wrapped(net)
