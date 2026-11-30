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


PALETTE = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128],
                    [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195], [128, 128, 0],
                    [255, 215, 180], [0, 0, 128]] + [[255, 255, 255]] * 236, np.uint8)
PALETTE[255] = (128, 128, 128)


def _mc_overlay(img, gt, pred=None):
    """Multi-class panels: image | label (class colours) | prediction (class colours) | errors (red = wrong class,
    grey = unlabelled). Without a prediction: image | label."""
    img = _resize(img)
    g = _resize(gt.astype(np.uint8), nearest=True)
    panels = [img, PALETTE[g]]
    if pred is not None:
        pr = _resize(pred.astype(np.uint8), nearest=True)
        panels.append(PALETTE[pr])
        err = (img * 0.45).astype(np.uint8)
        err[(pr != g) & (g != 255)] = (255, 40, 40)
        err[g == 255] = (128, 128, 128)
        panels.append(err)
    sep = np.full((PANEL, 4, 3), 128, np.uint8)
    row = [panels[0]]
    for p in panels[1:]:
        row += [sep, p]
    return np.concatenate(row, axis=1)


def _legend(names):
    return "Class colours: " + ", ".join(f"{i} {c} = RGB{tuple(int(v) for v in PALETTE[i])}" for i, c in enumerate(names))


def _view_packed(ctx, split, n, run_id, which, seed):
    from pipeline.data import PackedTiles, packed_names
    from pipeline.task import class_names
    D = ctx.exp_cfg["data"]
    key = {"train": D["train_list"], "val": D["val_list"]}[split if run_id is None else "val"]
    ds = PackedTiles(D["data_root"], key)
    names, CN = packed_names(D["data_root"], key), class_names(ctx.exp_cfg)
    blocks = []
    if run_id:
        path = os.path.join(ctx.runner.runs_dir, os.path.basename(run_id), "val_examples.npz")
        if not os.path.exists(path):
            return f"no validation examples saved for {run_id} (failed run?)."
        z = np.load(path, allow_pickle=False)
        rn, dice, idx, kind, preds = z["names"], z["dice"], z["idx"], z["kind"], z["preds"]
        sel = [k for k in range(len(idx)) if kind[k] == ("worst" if which == "worst" else "fixed")]
        if which == "random":
            sel = list(range(len(idx))); random.Random(seed).shuffle(sel)
        pos = {nm: i for i, nm in enumerate(names)}
        blocks.append({"type": "text", "text": (
            f"{run_id}: validation tiles ({which}). Each row: image | label | prediction | errors (red = wrong class, "
            f"grey = unlabelled). {_legend(CN)}. Per-tile mean class Dice over all {len(dice)} validation tiles: "
            f"median {np.median(dice):.1f}, p10 {np.percentile(dice, 10):.1f}, p90 {np.percentile(dice, 90):.1f}.")})
        for k in sel[:n]:
            nm = str(rn[int(idx[k])])
            if nm not in pos:
                continue
            j = pos[nm]
            blocks.append({"type": "text", "text": f"{nm}: Dice {dice[int(idx[k])]:.1f}"})
            blocks.append(_png_block(_mc_overlay(ds.image(j), ds.mask(j), preds[k])))
        return blocks
    pick = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    blocks.append({"type": "text", "text": f"{split} tiles (seed {seed}). Each row: image | label. {_legend(CN)}."})
    for j in pick:
        m = ds.mask(j)
        u, c = np.unique(m, return_counts=True)
        share = ", ".join(f"{CN[int(a)] if a != 255 else 'unlabelled'} {100 * b / m.size:.1f}%" for a, b in zip(u, c))
        blocks.append({"type": "text", "text": f"{names[j]}: {share}"})
        blocks.append(_png_block(_mc_overlay(ds.image(j), m)))
    return blocks


def view_samples(ctx, agent, split="val", n=4, run_id=None, which="worst", seed=0):
    """Return content blocks (text + images)."""
    from pipeline.data import load_image, load_mask
    n = max(1, min(int(n), 4))
    if ctx.exp_cfg["data"].get("format") == "packed" and not ctx.runner.fake:
        return _view_packed(ctx, split, n, run_id, which, seed)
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
