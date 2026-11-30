"""Non-LLM baselines, each with no gradient training (fine-tuning, the one baseline that trains, lives elsewhere).

  repair  : bn_recalibration  - recompute BatchNorm running statistics on training images (data, no gradients)
            norm_outlier_reset - find the conv layer whose weight norm is the strongest outlier relative to layers of
                                 the same shape, and rescale it to the median norm of its peers (data-free)
  compress: magnitude_prune    - structured L1 channel pruning with torch_pruning to a target GFLOPs (no fine-tuning)
  improve : uniform_soup       - average the weights of several trained seeds of the same configuration
            threshold_tune     - choose the sigmoid threshold that maximises mDS on the search images (equivalent to
                                 shifting the final bias by -logit(t)); no data beyond the agent's search images
  quantize: quant_mse_clip     - per tensor, clip weights to the range that minimises the quantisation error of that
                                 tensor (data-free, standard post-training quantisation practice)
  compress: magprune_bnrecal   - magnitude pruning, then BatchNorm re-calibration on training images (no training)
"""
from __future__ import annotations


def bn_recalibration(model, scorer_train, n_images: int = 200) -> dict:
    import torch
    import torch.nn as nn
    bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))]
    if not bns:
        return {"applied": False, "reason": "no BatchNorm layers"}
    for b in bns:
        b.reset_running_stats()
        b.momentum = None                     # cumulative average over all batches
    model.train()
    n = 0
    with torch.no_grad():
        for xs, _ in scorer_train.loader(batch_size=8):      # cached images (image-condition changes included)
            if n >= n_images:
                break
            xs = xs[:n_images - n]
            model(xs)
            n += len(xs)
    model.eval()
    return {"applied": True, "bn_layers": len(bns), "images": n}


def norm_outlier_reset(model) -> dict:
    """Data-free: among layers of the same kind (convolutions; normalisation gains), find the one whose weight RMS is
    the strongest outlier from its group's median, and rescale it to that median."""
    import math
    import torch
    import torch.nn as nn
    norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm, nn.InstanceNorm2d)
    groups = {"conv": [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)],
              "norm": [(n, m) for n, m in model.named_modules() if isinstance(m, norm_types)
                       and getattr(m, "weight", None) is not None]}
    best = None
    with torch.no_grad():
        for g, layers in groups.items():
            if len(layers) < 3:
                continue
            rms = {n: float(m.weight.detach().pow(2).mean().sqrt()) for n, m in layers}
            med = float(torch.tensor(list(rms.values())).median())
            for n, v in rms.items():
                dev = abs(math.log(max(v, 1e-12) / max(med, 1e-12)))
                if best is None or dev > best[0]:
                    best = (dev, g, n, v, med)
        if best is None:
            return {"applied": False, "reason": "too few layers"}
        dev, g, name, v, med = best
        m = dict(groups[g])[name]
        if v == 0:
            return {"applied": False, "module": name, "reason": "all-zero layer cannot be rescaled"}
        m.weight.mul_(med / v)
    return {"applied": True, "module": name, "group": g, "rms_before": v, "rms_median": med}


def magnitude_prune(model, target_gflops: float, size: int = 448, target_params_m: float | None = None) -> dict:
    try:
        import torch_pruning as tp
    except ImportError:
        return {"applied": False, "reason": "torch_pruning not installed (pip install torch-pruning)"}
    import torch
    from .core import efficiency
    ex = torch.randn(1, 3, size, size)
    e0 = efficiency(model, size)
    base = e0["gflops"]
    ok = lambda e: (e["gflops"] is not None and e["gflops"] <= target_gflops
                    and (target_params_m is None or e["params_m"] <= target_params_m))
    if base is None or ok(e0):
        return {"applied": False, "reason": f"already at {base} GFLOPs"}
    last = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    import math
    gn = [m.num_groups for m in model.modules() if isinstance(m, torch.nn.GroupNorm)]
    round_to = math.lcm(*gn) if gn else None       # keep GroupNorm channel counts divisible (same rule as the agent)
    ratio, step = 0.0, float(__import__("os").environ.get("W2F_PRUNE_STEP", 0.05))
    e2, errors = None, []
    while ratio < 0.95 - 1e-9:
        ratio = round(ratio + step, 4)
        m2 = None
        for rt in ((None, round_to) if round_to else (None,)):   # plain first; GroupNorm-rounded if plain breaks
            m2 = __import__("copy").deepcopy(model)
            last2 = [m for m in m2.modules() if isinstance(m, torch.nn.Conv2d)][-1]
            try:
                with torch.enable_grad():      # dependency tracing needs autograd (no training)
                    pr = tp.pruner.MagnitudePruner(m2, ex, importance=tp.importance.MagnitudeImportance(p=1),
                                                   pruning_ratio=ratio, ignored_layers=[last2], round_to=rt)
                with torch.no_grad():
                    pr.step()
                    m2(torch.randn(1, 3, 64, 64))
                e2 = efficiency(m2, size)
                break
            except Exception as e:
                errors.append(f"ratio {ratio:.2f} round_to {rt}: {type(e).__name__}: {str(e)[:200]}")
                m2 = None
        if m2 is None:
            continue
        if ok(e2):
            model.__dict__.update(m2.__dict__)
            return {"applied": True, "pruning_ratio": round(ratio, 2), "step": step, "gflops_before": base,
                    "gflops_after": e2["gflops"], "params_m_after": e2["params_m"], "errors": errors[:5]}
    return {"applied": False, "reason": f"target not reached by 95% pruning (last: {e2})", "errors": errors[:5]}


def quant_mse_clip(model, bits: int) -> dict:
    """Clip each Conv/Linear weight tensor to the range c*max|W| (c in [0.2, 1]) that minimises ||W - Q(W)||^2 for
    per-tensor symmetric quantisation; after this, the deployed (quantised) model uses the finer grid."""
    import torch
    from .core import QUANT_TYPES
    qmax = 2 ** (bits - 1) - 1
    chosen = {}
    with torch.no_grad():
        for name, m in model.named_modules():
            if type(m).__name__ not in QUANT_TYPES or getattr(m, "weight", None) is None:
                continue
            w = m.weight.data
            mx = float(w.abs().max())
            if mx == 0:
                continue
            best = None
            for c in torch.linspace(0.2, 1.0, 41).tolist():
                s = c * mx / qmax
                err = float(((w.clamp(-c * mx, c * mx) / s).round().clamp(-qmax, qmax) * s - w).pow(2).sum())
                if best is None or err < best[0]:
                    best = (err, c)
            c = best[1]
            m.weight.data = w.clamp(-c * mx, c * mx)
            chosen[name] = round(c, 3)
    return {"applied": True, "bits": bits, "clip_ratio_median": float(sorted(chosen.values())[len(chosen) // 2])
            if chosen else None, "tensors": len(chosen)}


def threshold_tune(model, scorer, grid=None) -> dict:
    """Pick the sigmoid threshold maximising (approximate) mean per-image Dice on the scorer's images; the reported
    score is then computed with the official metric at that threshold."""
    import numpy as np
    import torch
    grid = grid or [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]
    sums = np.zeros(len(grid)); n = 0
    model.eval()
    with torch.no_grad():
        for x, y in scorer.loader():
            p = torch.sigmoid(model(x).float())[:, 0]
            g = y[:, 0] > 0.5
            for j, t in enumerate(grid):
                pr = p >= t
                inter = (pr & g).flatten(1).sum(1).float()
                den = pr.flatten(1).sum(1).float() + g.flatten(1).sum(1).float()
                dice = torch.where(den > 0, 2 * inter / den.clamp(min=1), torch.ones_like(den))
                sums[j] += float(dice.sum())
            n += x.shape[0]
    j = int(np.argmax(sums))
    return {"applied": True, "threshold": grid[j], "approx_mds_at_threshold": round(100 * sums[j] / max(n, 1), 2),
            "approx_mds_at_0.5": round(100 * sums[grid.index(0.5)] / max(n, 1), 2) if 0.5 in grid else None}


def uniform_soup(models: list) -> dict:
    import torch
    sds = [m.state_dict() for m in models]
    avg = {k: (sum(sd[k].float() for sd in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point()
           else sds[0][k] for k in sds[0]}
    models[0].load_state_dict(avg)
    return {"applied": True, "n_models": len(models)}
