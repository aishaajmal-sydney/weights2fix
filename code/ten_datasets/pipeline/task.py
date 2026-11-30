"""What kind of segmentation task the experiment config describes (added for the multi-class datasets, Nov 2026).

Binary (the crack studies, unchanged): data.num_classes absent or 1. Models output 1 logit channel, sigmoid +
threshold, Dice loss, mDS = per-image Dice of the foreground class.
Multi-class (e.g. CDW): data.num_classes = C >= 2. Models output C logit channels, softmax / argmax, loss =
cross-entropy + soft multi-class Dice (pixels labelled 255 are ignored), mDS = per-image mean Dice over the classes
present in the label or the prediction, mIoU = dataset-level mean IoU over classes (the usual multi-class metric).
Data in the packed format (data.format: packed) comes from pack_datasets.py: {split}_img.npy / {split}_mask.npy.
"""
from __future__ import annotations

IGNORE = 255


def num_classes(exp: dict) -> int:
    return int((exp.get("data") or {}).get("num_classes") or 1)


def is_multiclass(exp: dict) -> bool:
    return num_classes(exp) >= 2


def out_channels(exp: dict) -> int:
    return num_classes(exp) if is_multiclass(exp) else 1


def class_names(exp: dict) -> list[str]:
    D = exp.get("data") or {}
    names = D.get("class_names")
    if names:
        return list(names)
    return [f"class_{i}" for i in range(num_classes(exp))] if is_multiclass(exp) else ["background", "crack"]


def has_reference(exp: dict) -> bool:
    R = exp.get("reference") or {}
    return R.get("mds") is not None


def reference(exp: dict) -> dict:
    R = dict(exp.get("reference") or {})
    R.setdefault("name", "none")
    for k in ("mds", "miou", "params_m", "gflops", "latency_ms"):
        R.setdefault(k, None)
    return R
