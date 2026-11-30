"""Build a model from a config: segmentation_models_pytorch or agent-written custom code."""
from __future__ import annotations

import importlib.util
import os


def build_model(cfg: dict, models_dir: str | None = None, pretrained_override: bool | None = None,
                num_classes: int = 1):
    """num_classes >= 2 (multi-class task): smp models get that many output channels, and a custom model file's
    build_model receives num_classes=<C> if its signature names that parameter (binary tasks: nothing is passed)."""
    m = cfg["model"]
    if m["type"] == "smp":
        import segmentation_models_pytorch as smp
        pre = m.get("pretrained", True) if pretrained_override is None else pretrained_override
        return smp.create_model(arch=m["arch"], encoder_name=m["encoder"],
                                encoder_weights="imagenet" if pre else None,
                                in_channels=3, classes=num_classes if num_classes >= 2 else 1,
                                **m.get("kwargs", {}))
    path = m["file"] if os.path.exists(m["file"]) else os.path.join(models_dir or "", os.path.basename(m["file"]))
    spec = importlib.util.spec_from_file_location(f"custom_{os.path.basename(path)[:-3]}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kw = dict(m.get("kwargs", {}))
    if num_classes >= 2:
        import inspect
        try:
            if "num_classes" in inspect.signature(mod.build_model).parameters:
                kw["num_classes"] = num_classes
        except (TypeError, ValueError):
            pass
    model = mod.build_model(**kw)
    C = (cfg.get("model") or {}).get("patch_head_classes")
    if C:   # a binary model re-used for a multi-class dataset (Weights2Fix base models): new output layer
        model = patch_head(model, int(C))
    return model


def patch_head(model, num_classes: int, size: int = 256):
    """Give a 1-output-channel segmentation model `num_classes` output channels by replacing its OUTPUT conv
    (the last 1-channel Conv2d executed in a forward pass; internal 1-channel convs such as attention maps run
    earlier and are left alone). Everything else keeps its architecture. Checked: output must have C channels."""
    import torch
    import torch.nn as nn
    order = []
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: order.append(n))
             for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and m.out_channels == 1]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    if not order:
        raise ValueError("patch_head: no 1-channel Conv2d output layer found")
    name = order[-1]
    old = model.get_submodule(name)
    new = nn.Conv2d(old.in_channels, num_classes, old.kernel_size, old.stride, old.padding, old.dilation,
                    old.groups, old.bias is not None, old.padding_mode)
    parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
    setattr(parent, name.rsplit(".", 1)[-1], new)
    with torch.no_grad():
        out = model(torch.zeros(1, 3, size, size))
    if out.shape[1] != num_classes:
        raise ValueError(f"patch_head: replaced {name}, but the output has {out.shape[1]} channels, not {num_classes}")
    model.train(was)
    model._patched_head = name
    return model
