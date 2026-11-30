"""Efficiency profiling: parameters, FLOPs and inference latency for one 448x448 image.

Conventions (report them in the paper):
- params_m: trainable + non-trainable parameters, in millions.
- gflops: multiply-accumulates in billions (fvcore/thop convention, which most segmentation
  papers call "FLOPs"). flops_2x_g = 2 x MACs is also stored.
- latency_ms: batch size 1, FP32, model forward only, mean of timed runs after warm-up,
  with CUDA synchronisation. Compare only numbers measured on the SAME GPU.

CLI (used by the check_model tool):
  python -m pipeline.profile --config '{"model": {...}}' --models_dir DIR [--size 448]
"""
from __future__ import annotations

import argparse
import json
import time


def profile_model(model, size: int = 448, device=None, warmup: int = 20, iters: int = 100, classes: int = 1) -> dict:
    import torch
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    out = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    with torch.no_grad():
        y = model(x)
    shape = list(y.shape) if hasattr(y, "shape") else None
    out["output_shape"] = shape
    out["output_ok"] = shape == [1, classes if classes >= 2 else 1, size, size]
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            model(x)
        f = float(fc.get_total_flops())
        out["flops_2x_g"] = f / 1e9
        out["gflops"] = f / 2e9
    except Exception as e:  # some custom ops are not counted
        out["gflops"] = None
        out["flops_error"] = str(e)[:200]
    if device.type != "cuda":   # CPU latency says nothing about GPU latency
        out["latency_ms"] = None
        out["latency_note"] = "no GPU here; latency is measured on the GPU during run_experiment"
        out["device"] = "cpu"
        return out
    sync = torch.cuda.synchronize
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        sync()
    out["latency_ms"] = (time.perf_counter() - t0) / iters * 1000
    out["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON string or path to a yaml/json config")
    ap.add_argument("--models_dir", default=None)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--classes", type=int, default=1)
    args = ap.parse_args()
    import os
    import yaml
    from .models import build_model
    cfg = yaml.safe_load(open(args.config)) if os.path.exists(args.config) else json.loads(args.config)
    try:
        model = build_model(cfg, args.models_dir, pretrained_override=False, num_classes=args.classes)
        res = profile_model(model, args.size, classes=args.classes)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2500:]}
    print("PROFILE_JSON " + json.dumps(res))


if __name__ == "__main__":
    main()
