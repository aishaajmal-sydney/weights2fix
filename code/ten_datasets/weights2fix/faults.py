"""Planted faults for task 1 (repair). Each fault is deterministic given (type, seed) and is recorded in a spec
that the agent never sees, so success can be checked: did the agent find the faulty layer and restore accuracy?

Fault types
  zero_layer    a convolution's weights set to zero (a path of the network goes silent)
  scale_layer   a layer's weights multiplied by 50 (a convolution, or a normalisation layer's gain when the network
                normalises a scaled convolution away, e.g. GroupNorm)

Every layer fault is checked to change the network's output on a fixed probe input; layers where it has no effect
are skipped.
  sign_flip     a convolution's weights negated
  channel_swap  a convolution's output channels permuted (its consumers now read the wrong channels)
  bn_stats      a BatchNorm layer's running variance multiplied by 100 and mean shifted (only if the model has BN)
  output_bias   the final layer's bias lowered by 6 (the model predicts almost no crack). Multi-class models: the
                bias of the class the model predicts most on the probe images is RAISED by the same amount, so the
                model predicts that class almost everywhere.

The output layer (multi-class base models: the layer patch_head replaced) is never a candidate for the layer faults.
"""
from __future__ import annotations

import random

TYPES = ["zero_layer", "scale_layer", "sign_flip", "channel_swap", "bn_stats", "output_bias", "scale_small",
         "noise"]


def _convs(model):
    import torch.nn as nn
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]


NORMS = ("BatchNorm1d", "BatchNorm2d", "GroupNorm", "LayerNorm", "InstanceNorm2d")


def _probe(model, x=None):
    """Network output on fixed probe images (real validation images when given, else a fixed random input)."""
    import torch
    model.eval()
    if x is not None:
        with torch.no_grad():
            return model(x).float()
    g = torch.Generator().manual_seed(1234)
    for s in (128, 224, 448):
        try:
            with torch.no_grad():
                return model(torch.randn(1, 3, s, s, generator=g)).float()
        except Exception:
            continue
    return None


def _changed(a, b, tol=0.05) -> bool:
    if a is None or b is None or a.shape != b.shape:
        return True
    return float((a - b).abs().mean() / (a.abs().mean() + 1e-8)) > tol


def plant(model, ftype: str, seed: int = 0, probe_x=None) -> dict:
    """Apply the fault in place; return its spec (hidden from the agent).

    Layer faults pick, in a seed-determined order, the first layer where the fault really changes the network's
    output: e.g. scaling a convolution that is followed by GroupNorm is normalised away, so it is skipped (and for
    scale_layer the normalisation layer's own gain becomes a candidate too)."""
    import torch
    import torch.nn as nn
    from .core import output_head
    rng = random.Random(seed)
    head_name, head = output_head(model)
    convs = _convs(model)
    if not convs:
        raise ValueError("model has no Conv2d layers")
    if getattr(model, "_patched_head", None):      # multi-class base model: everything but the first and output layer
        inner = [c for c in convs if c[0] != head_name][1:] or convs
    else:                                          # original rule: not the first or last layer
        inner = convs[1:-1] or convs
    with torch.no_grad():
        if ftype in ("zero_layer", "scale_layer", "sign_flip", "channel_swap", "scale_small", "noise"):
            cands = [c for c in inner if c[1].weight.shape[0] > 1] or inner
            if ftype in ("scale_layer", "scale_small", "noise"):
                cands = cands + [(n, m) for n, m in model.named_modules() if type(m).__name__ in NORMS
                                 and getattr(m, "weight", None) is not None]
            rng.shuffle(cands)
            ref = _probe(model, probe_x)
            for name, m in cands:
                saved = {k: v.detach().clone() for k, v in m.named_parameters(recurse=False)}
                spec = _apply_layer_fault(m, ftype, rng)
                if _changed(ref, _probe(model, probe_x)):
                    return {"type": ftype, "seed": seed, "module": name, "detail": spec}
                for k, v in saved.items():                      # no visible effect: undo, try the next layer
                    getattr(m, k).copy_(v)
            raise ValueError(f"no layer where '{ftype}' changes the output (fault type not applicable)")
        if ftype == "bn_stats":
            bns = [(n, b) for n, b in model.named_modules() if isinstance(b, (nn.BatchNorm2d, nn.BatchNorm1d))
                   and b.running_var is not None]
            if not bns:
                raise ValueError("model has no BatchNorm with running statistics (fault type not applicable)")
            name, b = rng.choice(bns[1:-1] or bns)
            b.running_var.mul_(100.0)
            b.running_mean.add_(3.0)
            return {"type": ftype, "seed": seed, "module": name, "detail": "running_var x100, running_mean +3"}
        if ftype == "output_bias":
            name, m = (head_name, head) if head is not None else convs[-1]
            if m.bias is None:
                raise ValueError("final convolution has no bias (fault type not applicable)")
            out = _probe(model, probe_x)                    # shift sized to the model's own logits (Dice-trained
            shift = max(6.0, round(float(out.max() - out.min()) * 0.6, 1))   # models give very large logits)
            if m.out_channels >= 2:                         # multi-class: push the dominant class everywhere
                k = int(torch.bincount(out.argmax(1).flatten(), minlength=m.out_channels).argmax())
                m.bias[k] += shift
                return {"type": ftype, "seed": seed, "module": name, "detail": f"bias of class {k} +{shift}",
                        "class": k}
            m.bias.sub_(shift)
            return {"type": ftype, "seed": seed, "module": name, "detail": f"final bias -{shift}"}
    raise ValueError(f"unknown fault type {ftype}; choose from {TYPES}")


def _apply_layer_fault(m, ftype, rng) -> str:
    import torch
    if ftype == "zero_layer":
        m.weight.zero_()
        return "weights set to 0"
    if ftype == "scale_layer":
        m.weight.mul_(50.0)
        return f"{type(m).__name__} weights x50"
    if ftype == "scale_small":
        m.weight.mul_(3.0)
        return f"{type(m).__name__} weights x3"
    if ftype == "noise":
        g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
        sd = float(m.weight.detach().float().std()) or 1e-3
        m.weight.add_(torch.randn(m.weight.shape, generator=g).to(m.weight.dtype) * 0.5 * sd)
        return f"{type(m).__name__} weights + Gaussian noise (0.5 x weight std)"
    if ftype == "sign_flip":
        m.weight.neg_()
        return "weights negated"
    perm = list(range(m.weight.shape[0]))
    while perm == sorted(perm):
        rng.shuffle(perm)
    idx = torch.tensor(perm)
    m.weight.copy_(m.weight[idx])
    if m.bias is not None:
        m.bias.copy_(m.bias[idx])
    return f"output channels permuted {perm[:16]}{'...' if len(perm) > 16 else ''}"
