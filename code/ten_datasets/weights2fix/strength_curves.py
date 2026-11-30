"""Does an adaptation transfer to other strengths of the same image condition? (no API calls; GPU or CPU)

For every dataset, the networks adapted to poor lighting (start, normalisation recalibration, agent, agent with the
recalibration tool) are rebuilt exactly as for test scoring and evaluated on test images darkened at several
strengths. Strength 1.0 reproduces the poor-lighting condition used in the experiments exactly (same formula and
random noise per image); 0 is the original image; strengths above 1 are darker than anything the methods saw.

  python -m weights2fix.strength_curves --out results/qual/strength_lowlight          # all ten datasets
  python -m weights2fix.strength_curves --datasets floodnet,hbd --limit 300 --out ...
Writes <out>.json (mDS per dataset, method and strength; per-image Dice at strength 1) and <out>.png/.pdf.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weights2fix import core  # noqa: E402
from weights2fix.qual_fig import DS_LABEL, Case, dev  # noqa: E402

LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
METHODS = [("Start", None), ("BN recal.", "bn_recalibration"), ("Agent", "agent_r0"), ("Agent + tool", "agentrecal_r0")]


def lowlight(x, s, seed, ids):
    """Poor lighting at strength s (s = 1: exactly core.shift_images(..., 'lowlight'); s = 0: unchanged)."""
    import cv2
    if s <= 0:
        return x.copy()
    out = np.empty_like(x)
    for i, im in enumerate(x):
        rng = np.random.default_rng([seed, int(ids[i])])
        f = 255.0 * (im.astype(np.float32) / 255.0) ** (1.0 + 0.8 * s) * (1.0 - 0.55 * s)
        f = f + rng.normal(0.0, 6.0 * s, f.shape)
        f = np.clip(f, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(f[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 70])
        out[i] = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
    return out


def scorer_at(clean, s):
    """A copy of the clean test scorer whose cached images are darkened at strength s."""
    if clean._x is None:
        clean._build_cache()
    sc = copy.copy(clean)
    ids = clean.idx if getattr(clean, "packed", False) else list(range(len(clean._x)))
    sc._x = lowlight(clean._x, s, core.SPLIT_SEED["test"], ids)
    sc.shift = None                        # images are already shifted; never shift again on read
    return sc


def run_dataset(ds, limit):
    base = os.path.join("results", "w2f_mc", ds)
    dirs = {lab: (os.path.join(base, f"adapt__lowlight__{name}") if name else None) for lab, name in METHODS}
    dirs = {k: v for k, v in dirs.items() if v is None or os.path.exists(os.path.join(v, "result.json"))}
    case = Case([d for d in dirs.values() if d], "configs/experiment.yaml")
    st = case.st
    clean = core.Scorer(core.with_data(case.exp, st.get("data_config")), "test", limit)
    if getattr(clean, "packed", False):
        clean.cache_tiles = max(clean.cache_tiles, len(clean.idx))
    scorers = {s: scorer_at(clean, s) for s in LEVELS}
    res = {"dataset": ds, "test_images": len(clean.pairs), "levels": LEVELS, "mds": {}, "per_image_at_1": {}}
    for lab, d in dirs.items():
        model, _ = case.build(d)
        model = model.to(dev()).eval()
        res["mds"][lab] = []
        for s in LEVELS:
            r = scorers[s].score(model)
            res["mds"][lab].append(float(r["mds"]))
            if s == 1.0:
                res["per_image_at_1"][lab] = [float(v) for v in r["per_image_dice"]]
        print(f"   {DS_LABEL.get(ds, ds):10s} {lab:13s} " + " ".join(f"{v:6.2f}" for v in res["mds"][lab]), flush=True)
    return res


def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"Start": "#8a8984", "BN recal.": "#eb6834", "Agent": "#1baf7a", "Agent + tool": "#2a78d6"}
    STY = {"Start": (0, (3, 2)), "BN recal.": "-", "Agent": "-", "Agent + tool": "-"}
    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    n = len(results)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(7.2, 1.55 * rows + 0.3), squeeze=False)
    for ax, r in zip(axs.flat, results):
        for lab, ys in r["mds"].items():
            ax.plot(r["levels"], ys, color=COL[lab], ls=STY[lab], lw=1.4, marker="o", ms=2.5, label=lab)
        ax.axvline(1.0, color="#b5b4af", lw=0.6, ls=":")
        ax.set_title(DS_LABEL.get(r["dataset"], r["dataset"]), fontsize=7.5, pad=2)
        ax.set_xticks([0, 0.5, 1, 1.5])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axs.flat[n:]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("Test mDS")
    for ax in axs[-1, :]:
        ax.set_xlabel("Darkening strength")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out + ".pdf", bbox_inches="tight")
    fig.savefig(out + ".png", dpi=250, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DS_LABEL))
    ap.add_argument("--limit", type=int, default=400, help="evenly spaced test images per dataset (0 = all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    core.torch_setup()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    results = []
    for ds in [d for d in a.datasets.split(",") if d]:
        try:
            results.append(run_dataset(ds, a.limit or None))
        except Exception as e:                      # one broken dataset should not stop the others
            print(f"!! {ds}: {type(e).__name__}: {e}", flush=True)
        json.dump(results, open(a.out + ".json", "w"))
    plot(results, a.out)
    print(f"wrote {a.out}.json / .png / .pdf")


if __name__ == "__main__":
    main()
