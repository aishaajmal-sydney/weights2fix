"""Train ONE model with the FIXED protocol (Chen et al.) and evaluate it on a given split.

Called by pipeline.runner (search runs) and eval_hidden.evaluate_final (final runs):
  python -m pipeline.train --config run/config.yaml --exp configs/experiment.yaml \
      --run_dir run/ --max_seconds 3600 --epochs 20 [--eval_list val.txt]
Writes run_dir/model.pt and run_dir/metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import yaml

from .data import make_dataset
from .metrics import MultiSegMetrics, SegMetrics
from .task import IGNORE, class_names, is_multiclass, num_classes


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_loss(logits, target, eps: float = 1.0):
    import torch
    p = torch.sigmoid(logits.float())
    inter = (p * target).sum()
    return 1 - (2 * inter + eps) / (p.sum() + target.sum() + eps)


def multiclass_loss(logits, target, eps: float = 1.0):
    """Multi-class protocol loss: cross-entropy + soft Dice averaged over the classes present in the batch's labels.
    Pixels labelled IGNORE (255) count in neither term."""
    import torch
    import torch.nn.functional as F
    logits = logits.float()
    C = logits.shape[1]
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    valid = (target != IGNORE).unsqueeze(1).float()
    t = F.one_hot(target.clamp(0, C - 1), C).permute(0, 3, 1, 2).float() * valid
    p = torch.softmax(logits, 1) * valid
    inter, ps, ts = (p * t).sum((0, 2, 3)), p.sum((0, 2, 3)), t.sum((0, 2, 3))
    present = ts > 0
    dice = (2 * inter + eps) / (ps + ts + eps)
    dl = 1 - (dice[present].mean() if present.any() else dice.mean())
    return ce + dl


def evaluate(model, loader, threshold, device, amp, keep_names=False, collect=None, classes: int = 1,
             names=None) -> SegMetrics:
    """collect: optional list; receives packed binary predictions (np.packbits, row-major) per image, or uint8
    class-id maps for a multi-class model (classes >= 2)."""
    import torch
    if classes >= 2:
        met = MultiSegMetrics(classes, IGNORE)
        model.eval()
        k = 0
        with torch.no_grad():
            for x, y in loader:
                with torch.autocast(device_type=device.type, enabled=amp):
                    pr = model(x.to(device)).float().argmax(1).cpu().numpy().astype(np.uint8)
                for pi, yi in zip(pr, y.numpy()):
                    met.update(pi, yi, names[k] if names and k < len(names) else str(k))
                    if collect is not None:
                        collect.append(pi)
                    k += 1
        return met
    met = SegMetrics(threshold)
    model.eval()
    k = 0
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                p = torch.sigmoid(model(x.to(device)).float()).cpu().numpy()
            for pi, yi in zip(p[:, 0], y.numpy()[:, 0]):
                met.update(pi, yi, str(k))
                if collect is not None:
                    collect.append(np.packbits(pi >= threshold))
                k += 1
    return met


def save_val_examples(run_dir, met, names, packed, n_fixed=8, n_worst=8):
    """Error examples for the evidence tools: per-image validation Dice for every image, plus the predicted
    masks of a fixed spread of images and of the worst images. One small file per run (inode quota)."""
    dice = np.array(met.dice[:len(names)]) * 100
    n = len(dice)
    fixed = sorted(set(np.linspace(0, n - 1, min(n_fixed, n)).astype(int).tolist()))
    worst = [int(i) for i in np.argsort(dice) if int(i) not in fixed][:n_worst]
    idx = fixed + worst
    np.savez_compressed(os.path.join(run_dir, "val_examples.npz"), names=np.array(names), dice=dice.astype(np.float32),
                        idx=np.array(idx), kind=np.array(["fixed"] * len(fixed) + ["worst"] * len(worst)),
                        preds=np.stack([packed[i] for i in idx]) if idx else np.zeros((0, 1), np.uint8),
                        pred_format=np.array("labels" if packed and np.asarray(packed[0]).ndim == 2 else "packbits"))
    return [{"image": names[i], "val_dice": round(float(dice[i]), 1)} for i in worst]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp", required=True, help="experiment yaml (data + fixed protocol)")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--max_seconds", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--models_dir", default=None)
    ap.add_argument("--eval_list", default=None, help="list file to evaluate on (default: val list)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit_train", type=int, default=None)
    ap.add_argument("--limit_val", type=int, default=None)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from .models import build_model
    from .profile import profile_model

    t0 = time.time()
    cfg = yaml.safe_load(open(args.config))
    cfg.setdefault("seed", 42)
    cfg.setdefault("search", {"epochs": args.epochs})
    cfg["model"].setdefault("kwargs", {})
    exp = yaml.safe_load(open(args.exp))
    P, D = exp["protocol"], exp["data"]
    set_seed(cfg["seed"])
    log = lambda m: print(f"[{time.time() - t0:8.1f}s] {m}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(P.get("amp", True)) and dev.type == "cuda"

    MC, C = is_multiclass(exp), num_classes(exp)
    CN = class_names(exp)
    model = build_model(cfg, args.models_dir, num_classes=C if MC else 1).to(dev)
    log(f"model built: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params")
    size = P["image_size"]
    train_ds, _ = make_dataset(D, D["train_list"], size, P["augment"], args.limit_train, MC)
    val_ds, val_names = make_dataset(D, D["val_list"], size, [], args.limit_val, MC)
    tl = DataLoader(train_ds, batch_size=P["batch_size"], shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=dev.type == "cuda", persistent_workers=args.workers > 0)
    vl = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=args.workers)
    assert P["optimizer"] == "adam" and P["loss"] == ("dice_ce" if MC else "dice"), "protocol mismatch"
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history, best, best_ep = [], -1.0, 0
    last_ckpt, best_ckpt = os.path.join(args.run_dir, "model.pt"), os.path.join(args.run_dir, "model_best_val.pt")
    epoch_time, val_time, stop = None, 60.0, "completed"
    for ep in range(1, args.epochs + 1):
        te = time.time()
        model.train()
        tot, nb = 0.0, 0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, enabled=amp):
                logits = model(x)
            want = (y.shape[0], C) + tuple(y.shape[1:]) if MC else tuple(y.shape)
            if tuple(logits.shape) != want:
                raise RuntimeError(f"model output shape {tuple(logits.shape)} != expected {want}")
            loss = multiclass_loss(logits, y) if MC else dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            nb += 1
        if not math.isfinite(tot):
            stop = "diverged (NaN loss)"
            break
        epoch_time = time.time() - te
        tv = time.time()
        vm = evaluate(model, vl, P.get("threshold", 0.5), dev, amp, classes=C if MC else 1).result()
        val_time = time.time() - tv
        history.append({"epoch": ep, "train_loss": round(tot / max(nb, 1), 5), "val_mds": round(vm["mds"], 3),
                        "val_miou": round(vm["miou"], 3), "elapsed_s": round(time.time() - t0, 1)})
        log(json.dumps(history[-1]))
        torch.save(model.state_dict(), last_ckpt)
        if vm["mds"] > best:
            best, best_ep = vm["mds"], ep
            torch.save(model.state_dict(), best_ckpt)
        remaining = args.max_seconds - (time.time() - t0)
        if ep < args.epochs and remaining < (epoch_time + val_time) * 1.1 + 120:
            stop = "time_limit"
            break

    which = P.get("final_checkpoint", "last")
    if which == "best_val" and os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=dev))
        torch.save(model.state_dict(), last_ckpt)
    # final evaluation: validation split (search runs) or the given list (evaluator: hidden test)
    if args.eval_list:
        ev_ds, names = make_dataset(D, args.eval_list, size, [], None, MC)
        el = DataLoader(ev_ds, batch_size=8, shuffle=False, num_workers=args.workers)
    else:
        el, names = vl, val_names
    packed = [] if not args.eval_list else None
    met = evaluate(model, el, P.get("threshold", 0.5), dev, amp, collect=packed, classes=C if MC else 1, names=names)
    met.names = names[:len(met.names)]
    res = met.result(CN) if MC else met.result()
    error_examples = None
    if packed is not None:      # search run: keep error examples (never for the hidden test set)
        try:
            error_examples = save_val_examples(args.run_dir, met, names[:len(packed)], packed)
        except Exception as e:  # never fail a run because of the evidence file
            log(f"could not save validation examples: {e}")
    log("profiling")
    try:
        prof = profile_model(model, size, dev, classes=C if MC else 1)
    except Exception as e:
        prof = {"error": str(e)[:300]}
    out = {"eval": res, "eval_list": args.eval_list or D["val_list"], "checkpoint": which,
           "best_val_mds": best, "best_val_epoch": best_ep, "epochs_done": len(history),
           "epochs_requested": args.epochs, "stop_reason": stop, "history": history,
           "profile": prof, "train_seconds": time.time() - t0, "amp": amp}
    if error_examples is not None:
        out["error_examples"] = error_examples
    if args.eval_list:
        out["per_image_dice"] = met.per_image()
    json.dump(out, open(os.path.join(args.run_dir, "metrics.json"), "w"), indent=2)
    log(f"done: mDS={res['mds']:.2f} mIoU={res['miou']:.2f} params={prof.get('params_m')} "
        f"GFLOPs={prof.get('gflops')} latency={prof.get('latency_ms')}")


if __name__ == "__main__":
    main()
