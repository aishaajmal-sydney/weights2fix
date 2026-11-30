"""Build a model from a config: segmentation_models_pytorch or agent-written custom code."""
from __future__ import annotations

import importlib.util
import os


def build_model(cfg: dict, models_dir: str | None = None, pretrained_override: bool | None = None):
    m = cfg["model"]
    if m["type"] == "smp":
        import segmentation_models_pytorch as smp
        pre = m.get("pretrained", True) if pretrained_override is None else pretrained_override
        return smp.create_model(arch=m["arch"], encoder_name=m["encoder"],
                                encoder_weights="imagenet" if pre else None,
                                in_channels=3, classes=1, **m.get("kwargs", {}))
    path = m["file"] if os.path.exists(m["file"]) else os.path.join(models_dir or "", os.path.basename(m["file"]))
    spec = importlib.util.spec_from_file_location(f"custom_{os.path.basename(path)[:-3]}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_model(**m.get("kwargs", {}))
