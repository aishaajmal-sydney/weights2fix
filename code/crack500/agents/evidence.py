"""Evidence tools for fixed team v3 / single agent v3: let agents LOOK at training/validation images, labels
and prediction overlays (Claude reads images), and summarise per-image validation errors of a run.
Never reads the hidden test list."""
from __future__ import annotations

import base64
import io
import os
import random

import numpy as np

PANEL = 256      # pixels per panel sent to the model (keeps image tokens small)


def _png_block(arr: np.ndarray) -> dict:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(buf.getvalue()).decode()}}


def _resize(a, nearest=False):
    import cv2
    return cv2.resize(a, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def _overlay(img, gt, pred=None):
    """Panels: image | label (white) | prediction overlay (green = correct crack, red = false alarm,
    blue = missed crack). Without a prediction: image | label."""
    img, gt = _resize(img), _resize(gt.astype(np.float32)) > 0     # area resize keeps thin cracks visible
    lab = np.zeros_like(img); lab[gt] = 255
    panels = [img, lab]
    if pred is not None:
        pr = _resize(pred.astype(np.float32)) > 0
        ov = (img * 0.45).astype(np.uint8)
        ov[pr & gt] = (0, 230, 0); ov[pr & ~gt] = (255, 40, 40); ov[~pr & gt] = (60, 120, 255)
        panels.append(ov)
    sep = np.full((PANEL, 4, 3), 128, np.uint8)
    row = [panels[0]]
    for p in panels[1:]:
        row += [sep, p]
    return np.concatenate(row, axis=1)


def _pairs(ctx, split):
    from pipeline.data import read_pairs
    D = ctx.exp_cfg["data"]
    lst = {"train": D["train_list"], "val": D["val_list"]}[split]
    return read_pairs(D["data_root"], lst)


def view_samples(ctx, agent, split="val", n=4, run_id=None, which="worst", seed=0):
    """Return content blocks (text + images)."""
    from pipeline.data import load_image, load_mask
    n = max(1, min(int(n), 4))
    size = ctx.exp_cfg["protocol"]["image_size"]
    if ctx.runner.fake:
        return "(fake mode) image viewing is not available without the real dataset."
    blocks = []
    if run_id:
        path = os.path.join(ctx.runner.runs_dir, os.path.basename(run_id), "val_examples.npz")
        if not os.path.exists(path):
            return f"no validation examples saved for {run_id} (failed run, or run made before v3)."
        z = np.load(path, allow_pickle=False)
        names, dice, idx, kind, preds = z["names"], z["dice"], z["idx"], z["kind"], z["preds"]
        sel = [k for k in range(len(idx)) if kind[k] == ("worst" if which == "worst" else "fixed")]
        if which == "random":
            sel = list(range(len(idx))); random.Random(seed).shuffle(sel)
        sel = sel[:n]
        pairs = {os.path.basename(a): (a, b) for a, b in _pairs(ctx, "val")}
        blocks.append({"type": "text", "text": (
            f"{run_id}: validation images ({which}). Each row: image | label | prediction overlay "
            f"(green = correct crack, red = false alarm, blue = missed crack). Per-image Dice over all "
            f"{len(dice)} validation images: median {np.median(dice):.1f}, p10 {np.percentile(dice, 10):.1f}, "
            f"p90 {np.percentile(dice, 90):.1f}.")})
        for k in sel:
            i = int(idx[k]); nm = str(names[i])
            if nm not in pairs:
                continue
            ip, mp = pairs[nm]
            pred = np.unpackbits(preds[k])[:size * size].reshape(size, size)
            blocks.append({"type": "text", "text": f"{nm}: Dice {dice[i]:.1f}"})
            blocks.append(_png_block(_overlay(load_image(ip, size), load_mask(mp, size), pred)))
        return blocks
    pairs = _pairs(ctx, split)
    pick = random.Random(seed).sample(range(len(pairs)), min(n, len(pairs)))
    blocks.append({"type": "text", "text": f"{split} images (seed {seed}). Each row: image | label (white = crack)."})
    for i in pick:
        ip, mp = pairs[i]
        m = load_mask(mp, size)
        blocks.append({"type": "text", "text": f"{os.path.basename(ip)}: crack pixels {100 * m.mean():.2f}%"})
        blocks.append(_png_block(_overlay(load_image(ip, size), m)))
    return blocks


def error_summary(ctx, agent, run_id):
    """Text summary of a run's per-image validation errors (cheap, no images)."""
    path = os.path.join(ctx.runner.runs_dir, os.path.basename(run_id), "val_examples.npz")
    if not os.path.exists(path):
        return f"no validation examples saved for {run_id}"
    z = np.load(path, allow_pickle=False)
    d, names = z["dice"], z["names"]
    q = lambda p: round(float(np.percentile(d, p)), 1)
    order = np.argsort(d)
    lines = [f"{run_id}: per-image validation Dice over {len(d)} images: mean {d.mean():.1f}, p10 {q(10)}, "
             f"p25 {q(25)}, median {q(50)}, p75 {q(75)}, p90 {q(90)}; images below 40: {(d < 40).sum()}, "
             f"below 20: {(d < 20).sum()}.", "Worst 10: " + ", ".join(f"{names[i]} ({d[i]:.1f})" for i in order[:10])]
    return "\n".join(lines)


def compare_errors(ctx, agent, run_a, run_b):
    """Per-image comparison of two runs on the same validation images (which images improved or got worse)."""
    za, zb = (np.load(os.path.join(ctx.runner.runs_dir, os.path.basename(r), "val_examples.npz"), allow_pickle=False)
              if os.path.exists(os.path.join(ctx.runner.runs_dir, os.path.basename(r), "val_examples.npz")) else None
              for r in (run_a, run_b))
    if za is None or zb is None:
        return "both runs need saved validation examples"
    if list(za["names"]) != list(zb["names"]):
        return "the two runs were evaluated on different validation images"
    diff = zb["dice"] - za["dice"]
    o = np.argsort(diff)
    nm = za["names"]
    return (f"{run_b} minus {run_a}, per image: mean {diff.mean():+.2f}, images better by >5: {(diff > 5).sum()}, "
            f"worse by >5: {(diff < -5).sum()} (of {len(diff)}).\nMost improved: "
            + ", ".join(f"{nm[i]} ({diff[i]:+.1f})" for i in o[::-1][:6]) + "\nMost worsened: "
            + ", ".join(f"{nm[i]} ({diff[i]:+.1f})" for i in o[:6]))
