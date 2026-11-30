"""Experiment config = the search space.

The training protocol (data, split, 448x448, Dice loss, Adam 5e-5, batch 2,
colour jitter + hflip) is FIXED in configs/experiment.yaml and identical for every
model, as in Chen et al. Agents only choose the MODEL, plus how many epochs to use
for a quick search run (the final evaluation always uses the full protocol).
"""
from __future__ import annotations

import os
import re

SMP_ARCHS = ["unet", "unetplusplus", "manet", "linknet", "fpn", "pspnet",
             "deeplabv3", "deeplabv3plus", "pan", "upernet", "segformer", "dpt"]
FILE_RE = re.compile(r"^[A-Za-z0-9_]+\.py$")


def schema_doc(protocol: dict, policy: str = "any", classes: int = 1) -> str:
    from .codepolicy import policy_text
    s = protocol["image_size"]
    C = classes if classes >= 2 else 1
    if C == 1:
        out_doc = f"a float tensor [B,3,{s},{s}] (ImageNet-normalised RGB) to crack LOGITS [B,1,{s},{s}] (no sigmoid)."
        pred_doc = f"prediction threshold = {protocol.get('threshold')}"
    else:
        out_doc = (f"a float tensor [B,3,{s},{s}] (ImageNet-normalised RGB) to class LOGITS [B,{C},{s},{s}] (one "
                   f"channel per class, no softmax).\n  build_model must accept a num_classes argument (the pipeline "
                   f"passes num_classes={C}) and use it for the number of output channels.")
        pred_doc = "prediction = argmax over the class channels"
    return f"""
EXPERIMENT CONFIG (JSON). Only the model can be chosen; training is fixed.

Option A - a segmentation_models_pytorch model:
  {{"model": {{"type": "smp", "arch": one of {SMP_ARCHS},
              "encoder": any smp encoder name (e.g. resnet18, resnet34, efficientnet-b0..b7,
                         mobilenet_v2, mit_b0..mit_b5, or "tu-<timm_name>" for timm encoders),
              "pretrained": true/false (ImageNet weights for the encoder),
              "kwargs": {{optional extra smp arguments, e.g. "decoder_channels": [128,64,32,16,8]}} }},
   "search": {{"epochs": 1..{protocol['epochs']}}},
   "seed": 42}}

Option B - your own PyTorch model (write it first with write_model):
  {{"model": {{"type": "custom", "file": "my_model.py", "kwargs": {{...}} }},
   "search": {{"epochs": ...}}, "seed": 42}}
  The file must define build_model(**kwargs) -> torch.nn.Module that maps
  {out_doc}
  {policy_text(policy)}
  Use check_model to test a design (shape, parameters, FLOPs, latency) before training it.

FIXED PROTOCOL (applies to every model, you cannot change it):
  image size {s}x{s}, loss = {protocol['loss']}, optimizer = {protocol['optimizer']} lr {protocol['lr']},
  batch size {protocol['batch_size']}, augmentation = {protocol['augment']},
  full training = {protocol['epochs']} epochs, {pred_doc}.
  "search.epochs" only shortens YOUR search runs to save budget. The final submitted model is
  retrained by the independent evaluator with the full {protocol['epochs']}-epoch protocol.
"""


def validate(cfg: dict, protocol: dict, models_dir: str | None = None,
             allow_custom: bool = True) -> tuple[dict, list[str]]:
    errs: list[str] = []
    if not isinstance(cfg, dict):
        return {}, ["config must be a JSON object"]
    extra = set(cfg) - {"model", "search", "seed"}
    if extra:
        errs.append(f"unknown top-level fields {sorted(extra)}; only model, search and seed are "
                    f"allowed (the training protocol is fixed)")
    m = dict(cfg.get("model") or {})
    out = {"model": m,
           "search": {"epochs": (cfg.get("search") or {}).get("epochs", protocol["epochs"])},
           "seed": cfg.get("seed", 42)}
    t = m.get("type")
    if t == "smp":
        extra = set(m) - {"type", "arch", "encoder", "pretrained", "kwargs"}
        if extra:
            errs.append(f"unknown model fields {sorted(extra)}")
        if m.get("arch") not in SMP_ARCHS:
            errs.append(f"model.arch must be one of {SMP_ARCHS}")
        if not isinstance(m.get("encoder"), str) or not m.get("encoder"):
            errs.append("model.encoder must be a non-empty string")
        m.setdefault("pretrained", True)
        if not isinstance(m["pretrained"], bool):
            errs.append("model.pretrained must be true/false")
    elif t == "custom":
        if not allow_custom:
            errs.append("custom models are disabled in this experiment")
        extra = set(m) - {"type", "file", "kwargs"}
        if extra:
            errs.append(f"unknown model fields {sorted(extra)}")
        f = m.get("file", "")
        if not isinstance(f, str) or not FILE_RE.match(os.path.basename(f)):
            errs.append("model.file must be a python file name like my_model.py")
        elif models_dir is not None and not os.path.exists(os.path.join(models_dir, os.path.basename(f))) \
                and not os.path.exists(f):
            errs.append(f"model file {f} not found; write it with write_model first")
    else:
        errs.append('model.type must be "smp" or "custom"')
    m.setdefault("kwargs", {})
    if not isinstance(m["kwargs"], dict):
        errs.append("model.kwargs must be an object")
    e = out["search"]["epochs"]
    if isinstance(e, bool) or not isinstance(e, int) or not 1 <= e <= protocol["epochs"]:
        errs.append(f"search.epochs must be an int in [1, {protocol['epochs']}]")
    sd = out["seed"]
    if isinstance(sd, bool) or not isinstance(sd, int) or sd < 0:
        errs.append("seed must be a non-negative int")
    return out, errs
