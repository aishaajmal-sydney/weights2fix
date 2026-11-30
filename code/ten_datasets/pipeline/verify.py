"""Automated code checks for an agent-written model (the deterministic part of the code verifier).

Checks, on a random batch (no data, no training):
  - the model builds and follows the model code rule (checked by the caller)
  - train-mode forward on a batch of 2 gives logits of shape [2,C,S,S] with finite values (C = 1 for binary)
  - a Dice-loss backward pass gives finite gradients; parameters that receive no gradient are reported
  - eval-mode forward on 1 image is finite and deterministic
  - parameters and GFLOPs (batch 1) against the brief's hard limits (latency is measured on the GPU
    during training; this check usually runs on a CPU)
CLI (used by the verify tools):
  python -m pipeline.verify --config '{"model": {...}}' --models_dir DIR --size 448 --limits '{"params_m": 5}'
"""
from __future__ import annotations

import argparse
import json
import math


def verify_model(model, size: int = 448, limits: dict | None = None, classes: int = 1) -> dict:
    C = classes if classes >= 2 else 1
    import torch
    torch.manual_seed(0)
    fails, warns, meas = [], [], {}
    meas["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        fails.append("the model has no trainable parameters")
    # 1) train-mode forward + backward
    model.train()
    x = torch.randn(2, 3, size, size)
    y = (torch.rand(2, 1, size, size) > 0.95).float() if C == 1 else torch.randint(0, C, (2, size, size))
    try:
        out = model(x)
    except Exception as e:
        return {"passed": False, "failures": [f"train-mode forward failed: {type(e).__name__}: {e}"],
                "warnings": warns, "measurements": meas}
    if not hasattr(out, "shape"):
        fails.append(f"forward must return a tensor of logits, got {type(out).__name__}")
        return {"passed": False, "failures": fails, "warnings": warns, "measurements": meas}
    meas["output_shape"] = list(out.shape)
    if list(out.shape) != [2, C, size, size]:
        fails.append(f"output shape {list(out.shape)} != [2, {C}, {size}, {size}]"
                     + (f" (one logit channel per class: {C} classes)" if C > 1 else ""))
    if not torch.isfinite(out).all():
        fails.append("train-mode output contains NaN or Inf")
    lo, hi = float(out.min()), float(out.max())
    meas["logit_range"] = [round(lo, 3), round(hi, 3)]
    if C == 1 and 0.0 <= lo and hi <= 1.0:
        warns.append("outputs are all within [0, 1]: make sure the model returns LOGITS (no sigmoid); "
                     "the protocol applies the sigmoid itself")
    if not fails:
        if C == 1:
            p = torch.sigmoid(out.float())
            loss = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        else:
            loss = torch.nn.functional.cross_entropy(out.float(), y)
        try:
            loss.backward()
        except Exception as e:
            fails.append(f"backward failed: {type(e).__name__}: {e}")
        else:
            no_grad = [n for n, p_ in trainable if p_.grad is None]
            bad = [n for n, p_ in trainable if p_.grad is not None and not torch.isfinite(p_.grad).all()]
            zero = [n for n, p_ in trainable if p_.grad is not None and float(p_.grad.abs().sum()) == 0.0]
            meas["params_without_gradient"] = len(no_grad)
            if no_grad:
                (fails if len(no_grad) == len(trainable) else warns).append(
                    f"{len(no_grad)} of {len(trainable)} parameter tensors receive no gradient (unused layers?): "
                    + ", ".join(no_grad[:8]))
            if bad:
                fails.append("non-finite gradients in: " + ", ".join(bad[:8]))
            if zero and len(zero) > len(trainable) // 2:
                warns.append(f"{len(zero)} parameter tensors have exactly zero gradient on a random batch")
    # 2) eval-mode forward: finite and deterministic
    model.eval()
    with torch.no_grad():
        x1 = torch.randn(1, 3, size, size)
        try:
            a, b = model(x1), model(x1)
            if not torch.isfinite(a).all():
                fails.append("eval-mode output contains NaN or Inf")
            elif float((a - b).abs().max()) > 1e-4:
                warns.append("eval-mode output is not deterministic (dropout or randomness active in eval?)")
            if list(a.shape) != [1, C, size, size]:
                fails.append(f"eval output shape {list(a.shape)} != [1, {C}, {size}, {size}] (batch of 1)")
        except Exception as e:
            fails.append(f"eval-mode forward (batch 1) failed: {type(e).__name__}: {e}")
    # 3) cost against the brief's hard limits
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            model(torch.randn(1, 3, size, size))
        meas["gflops"] = float(fc.get_total_flops()) / 2e9
    except Exception as e:
        meas["gflops"] = None
        warns.append(f"FLOPs could not be counted: {str(e)[:150]}")
    for k, v in (limits or {}).items():
        x = meas.get(k)
        if k == "latency_ms":
            warns.append(f"latency limit {v} ms is checked on the GPU during training (not measured here)")
        elif isinstance(x, (int, float)) and x > v:
            fails.append(f"{k} = {x:.2f} exceeds the brief's hard limit {v}")
    meas = {k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else v) for k, v in meas.items()}
    return {"passed": not fails, "failures": fails, "warnings": warns, "measurements": meas}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models_dir", default=None)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--limits", default="{}")
    ap.add_argument("--classes", type=int, default=1, help="number of classes (1 = binary, one logit channel)")
    args = ap.parse_args()
    from .models import build_model
    cfg = json.loads(args.config)
    try:
        model = build_model(cfg, args.models_dir, pretrained_override=False, num_classes=args.classes)
        res = verify_model(model, args.size, json.loads(args.limits), args.classes)
    except Exception as e:
        import traceback
        res = {"passed": False, "failures": [f"model could not be built: {type(e).__name__}: {e}"],
               "warnings": [], "traceback": traceback.format_exc()[-2000:]}
    print("VERIFY_JSON " + json.dumps(res))


if __name__ == "__main__":
    main()
