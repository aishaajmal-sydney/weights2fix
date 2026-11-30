"""Qualitative figure for the Weights2Fix paper: test images with the predictions of the starting network, the
baselines and the agent (per-image Dice in each panel). No API calls; runs on CPU or GPU.

Every network is rebuilt exactly as test_eval.py rebuilds it (starting network = healthy network + fault /
quantisation / image-condition change; agent = replay of the submitted edits; baselines = the same deterministic
baseline again), so the panels show the networks that were scored in the paper.

Columns are cases (one per dataset, or one per task). For each column the test image is chosen automatically and
honestly: among test images that contain the target (crack / a non-background class), the one whose gain of the
main method over the starting network is closest to the MEDIAN gain, i.e. a typical image, not the best one.
Use --pick COLUMN=INDEX to override.

Ten-dataset adaptation figure (run from the b2m-multiclass folder; S2DS is left out because of its licence):
  python -m weights2fix.qual_fig adapt_mc --shift lowlight --out results/qual/adapt_lowlight
CRACK500 tasks figure (run from the crack-metaagent folder, with this package's path):
  python weights2fix/qual_fig.py crack500 --out results/qual/crack500
List what would be used, without building anything:
  ... --dry
Outputs: <out>.png, <out>.pdf (the figure) and <out>.npz + <out>.json (all panels and scores, for re-layout).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weights2fix import baselines, core, edits  # noqa: E402
from weights2fix.run import make_base_fn  # noqa: E402

EXCLUDE = {"s2ds"}           # dataset licence: must not be shared or distributed -> never shown in a figure
DS_LABEL = {"bijie": "Bijie", "cdw": "CDW", "corrosion": "Corrosion", "deepcrack": "DeepCrack",
            "floodnet": "FloodNet", "hbd": "HBD", "loveda": "LoveDA", "railsem19": "RailSem19",
            "rescuenet": "RescueNet", "s2ds": "S2DS"}
METHOD_LABEL = {"start": "Start", "bn_recalibration": "BN recal.", "logit_bias_tune": "Logit-bias tuning",
                "norm_outlier_reset": "Outlier reset", "quant_mse_clip": "MSE clipping",
                "magnitude_prune": "Magnitude pruning", "magprune_bnrecal": "Mag. pruning + BN",
                "threshold_tune": "Threshold tuning", "random_search": "Random search",
                "agent": "Agent", "agentrecal": "Agent + tool", "none": "Start"}
TASK_LABEL = {"repair": "Repair", "quantize": "Quantisation", "compress": "Compression", "adapt": "Adaptation",
              "improve": "Improvement", "improve_targeted": "Improvement (targeted)"}

_DEV = None


def dev():
    global _DEV
    if _DEV is None:
        import torch
        _DEV = os.environ.get("W2F_TEST_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    return _DEV


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def method_key(d):
    """'agent', 'agentrecal' or the baseline name of a result folder."""
    res = load(os.path.join(d, "result.json")) or {}
    m = res.get("method", "")
    if m == "agent":
        return "agentrecal" if "agentrecal" in os.path.basename(d) else "agent"
    return m.split(":", 1)[1] if ":" in m else m


# ------------------------------------------------------------------ rebuilding the scored networks (as test_eval.py)
class Case:
    """One starting network (setup) and the final networks of several methods on it, on its test images."""

    def __init__(self, dirs, exp_path):
        self.dirs = dirs
        self.st = load(os.path.join(dirs[0], "setup.json"))
        self.exp_path = self.st.get("exp") or exp_path
        self.exp = yaml.safe_load(open(self.exp_path))
        st = self.st
        if st["task"] == "adapt":
            self.test = core.target_scorer(self.exp, "test", st.get("data_config"), st.get("shift"))
            self.clean = core.target_scorer(self.exp, "test", st.get("data_config"), None)
        else:
            self.test = self.clean = core.Scorer(self.exp, "test")
        fault = (st.get("fault") or {}).get("type")
        self.base_fn = make_base_fn(st["run_dir"], fault, st.get("seed", 0),
                                    core.probe_images(self.exp) if st.get("probe") == "val4" else None,
                                    st.get("start_logit_bias"))
        self.deploy = (lambda m: core.quantized_copy(m, st["bits"])) if st["task"] == "quantize" else (lambda m: m)

    def build(self, d):
        """(network as deployed, scorer) of one result folder; d=None -> the starting network."""
        st, exp, test = self.st, self.exp, self.test
        final = self.base_fn()
        if d is None:
            return self.deploy(final), test
        res = load(os.path.join(d, "result.json"))
        scorer = test
        if res["method"] == "agent":
            for e in load(os.path.join(d, "submission.json"))["edits"]:
                r = edits.replay(final, e, test.size)
                if not r["ok"]:
                    raise SystemExit(f"{d}: replay failed: {r['error']}")
        else:
            b = res["method"].split(":", 1)[1]
            if b == "bn_recalibration":
                baselines.bn_recalibration(final, core.target_scorer(exp, "train", st.get("data_config"),
                                                                     st.get("shift"), 200)
                                           if st["task"] == "adapt" else core.Scorer(exp, "train", 200))
            elif b == "norm_outlier_reset":
                baselines.norm_outlier_reset(final)
            elif b in ("magnitude_prune", "magprune_bnrecal"):
                step = (res.get("info") or {}).get("step")
                if step is not None:
                    os.environ["W2F_PRUNE_STEP"] = str(step)
                baselines.magnitude_prune(final, st["target_gflops"], test.size, st.get("target_params_m"))
                if b == "magprune_bnrecal":
                    baselines.bn_recalibration(final, core.Scorer(exp, "train", 200))
            elif b == "quant_mse_clip":
                baselines.quant_mse_clip(final, st["bits"])
            elif b == "threshold_tune":
                scorer = core.with_threshold(test, res["threshold"])
            elif b == "logit_bias_tune":
                baselines.apply_logit_bias(final, res["info"]["biases"])
            elif b == "random_search":
                import torch
                final.load_state_dict(torch.load(os.path.join(d, "random_search_final.pt"), map_location="cpu"))
        return self.deploy(final), scorer

    def per_image(self, model, scorer):
        r = scorer.score(model.to(dev()).eval())
        return np.array(r["per_image_dice"], float), float(r["mds"])

    def prediction(self, model, scorer, k):
        """Class-id map (multi-class) or 0/1 mask (binary) of test image k."""
        sub = core.subset_scorer(scorer, [k])
        r = sub.score(model.to(dev()).eval(), keep_preds=True)
        if getattr(scorer, "packed", False):
            return np.asarray(r["preds"][0])
        s = scorer.size
        return np.unpackbits(r["packed_preds"][0])[:s * s].reshape(s, s).astype(np.uint8)

    def image(self, sc, k):
        if getattr(sc, "packed", False):
            return np.asarray(sc.image(k))
        if sc._x is None:
            sc._build_cache()
        return sc._x[k]

    def label(self, k):
        sc = self.test
        if getattr(sc, "packed", False):
            return np.asarray(sc.label(k))
        if sc._y is None:
            sc._build_cache()
        return sc._y[k]

    def has_target(self, k):
        y = self.label(k)
        if getattr(self.test, "packed", False):
            return bool(((y != 0) & (y != 255)).mean() > 0.02)     # at least 2% of pixels in a non-background class
        return bool(y.sum() > 0)


def make_column(title, dirs, exp_path, main, pick=None):
    """rows: [(label, dir or None)] -> dict with panels and scores for one column."""
    case = Case([d for _, d in dirs if d], exp_path)
    n = len(case.test.pairs)
    print(f"[{title}] {n} test images; building {len(dirs)} networks", flush=True)
    scores, models = {}, {}
    for lab, d in dirs:
        m, sc = case.build(d)
        pi, mds = case.per_image(m, sc)
        scores[lab], models[lab] = (pi, mds, sc), m
        print(f"   {lab:22s} test mDS {mds:6.2f}   ({d or 'starting network'})", flush=True)
    if pick is None:
        ok = [k for k in range(n) if case.has_target(k)] or list(range(n))
        gain = scores[main][0][ok] - scores["Start"][0][ok]
        med = float(np.median(gain))
        pick = ok[int(np.argmin(np.abs(gain - med)))]
        print(f"   picked test image {pick} ({case.test.names[pick]}): gain {gain[ok.index(pick)]:+.1f} "
              f"(median gain {med:+.1f} over {len(ok)} images with target)", flush=True)
    col = {"title": title, "index": int(pick), "name": str(case.test.names[pick]),
           "packed": bool(getattr(case.test, "packed", False)),
           "class_names": list(getattr(case.test, "class_names", ["background", "crack"])),
           "task": case.st["task"], "shift": case.st.get("shift"),
           "image": case.image(case.test, pick), "gt": case.label(pick), "rows": []}
    if case.st["task"] == "adapt":
        col["clean"] = case.image(case.clean, pick)
    for lab, d in dirs:
        pi, mds, sc = scores[lab]
        col["rows"].append({"label": lab, "dir": d, "pred": case.prediction(models[lab], sc, pick),
                            "dice": float(pi[pick]), "test_mds": mds})
    return col


# ------------------------------------------------------------------ case selection
def mc_adapt_columns(shift, datasets):
    cols = []
    for ds in datasets:
        if ds in EXCLUDE:
            continue
        base = os.path.join("results", "w2f_mc", ds)
        f = lambda name: (os.path.join(base, f"adapt__{shift}__{name}")
                          if os.path.exists(os.path.join(base, f"adapt__{shift}__{name}", "result.json")) else None)
        rows = [("Start", None), ("BN recal.", f("bn_recalibration")), ("Agent", f("agent_r0")),
                ("Agent + tool", f("agentrecal_r0"))]
        rows = [(l, d) for l, d in rows if l == "Start" or d]
        if len(rows) < 2:
            print(f"   {ds}: no adaptation results for {shift}, skipped")
            continue
        main = "Agent + tool" if any(l == "Agent + tool" for l, _ in rows) else rows[-1][0]
        cols.append((DS_LABEL.get(ds, ds), rows, main))
    return cols


def crack_case_groups(tasks, pattern="results/w2f_*/*"):
    """Result folders grouped by starting network (same task, network, fault, seed, bits, condition)."""
    G = {}
    for d in sorted(glob.glob(pattern)):
        if "w2f_qual" in d or os.path.basename(d).startswith("_") or not os.path.isdir(d):
            continue
        st, tr = load(os.path.join(d, "setup.json")), load(os.path.join(d, "test_result.json"))
        if not st or not tr or st.get("task") not in tasks:
            continue
        key = json.dumps([st["task"], st["run_dir"], st.get("fault"), st.get("seed", 0), st.get("bits"),
                          st.get("shift"), st.get("data_config"), st.get("target_gflops"), st.get("probe"),
                          st.get("start_logit_bias")], sort_keys=True, default=str)
        G.setdefault(key, {"task": st["task"], "start": tr["start_test_mds"], "m": {}})
        G[key]["m"].setdefault(method_key(d), (d, tr["final_test_mds"]))
    return G


def median_case(G, t, label):
    """(rows, main) of the case of task t whose agent - best baseline difference is the median, or None."""
    cands = []
    for g in G.values():
        if g["task"] != t or "agent" not in g["m"]:
            continue
        bl = {k: v for k, v in g["m"].items() if k not in ("agent", "agentrecal", "none", "random_search")}
        if not bl:
            continue
        bk = max(bl, key=lambda k: bl[k][1])
        cands.append((g["m"]["agent"][1] - bl[bk][1], g, bk))
    if not cands:
        print(f"   {label} {t}: no test-scored case with an agent run and a baseline, skipped")
        return None
    cands.sort(key=lambda c: c[0])
    diff, g, bk = cands[len(cands) // 2]
    print(f"   {label} {t}: {len(cands)} cases; median case agent - best baseline {diff:+.2f} "
          f"({os.path.basename(g['m']['agent'][0])})")
    return [("Start", None), (METHOD_LABEL.get(bk, bk), g["m"][bk][0]), ("Agent", g["m"]["agent"][0])]


def mc_task_columns(task, datasets, bits=None):
    """One column per dataset (S2DS excluded) for one task on the ten further datasets."""
    cols = []
    for ds in datasets:
        if ds in EXCLUDE:
            continue
        G = crack_case_groups({task}, os.path.join("results", "w2f_mc", ds, "*"))
        if bits:
            G = {k: g for k, g in G.items() if json.loads(k)[4] == bits}
        rows = median_case(G, task, DS_LABEL.get(ds, ds))
        if rows:
            cols.append((DS_LABEL.get(ds, ds), rows, "Agent"))
    return cols


def crack_columns(tasks):
    """One column per task: the case whose agent gain over the best baseline is the median among that task's cases."""
    G = crack_case_groups(tasks)
    cols = []
    for t in tasks:
        cands = []
        for g in G.values():
            if g["task"] != t or "agent" not in g["m"]:
                continue
            bl = {k: v for k, v in g["m"].items() if k not in ("agent", "agentrecal", "none", "random_search")}
            if not bl:
                continue
            bk = max(bl, key=lambda k: bl[k][1])
            cands.append((g["m"]["agent"][1] - bl[bk][1], g, bk))
        if not cands:
            print(f"   {t}: no test-scored case with an agent run and a baseline, skipped")
            continue
        cands.sort(key=lambda c: c[0])
        diff, g, bk = cands[len(cands) // 2]
        print(f"   {t}: {len(cands)} cases; median case agent - best baseline {diff:+.2f} "
              f"({os.path.dirname(g['m']['agent'][0])}, {os.path.basename(g['m']['agent'][0])})")
        rows = [("Start", None), (METHOD_LABEL.get(bk, bk), g["m"][bk][0]), ("Agent", g["m"]["agent"][0])]
        cols.append((TASK_LABEL.get(t, t), rows, "Agent"))
    return cols


# ------------------------------------------------------------------ drawing
def render(mask_or_map, packed):
    if packed:
        return core.colorize(mask_or_map)
    m = (np.asarray(mask_or_map) > 0).astype(np.uint8) * 255
    return np.repeat(m[:, :, None], 3, axis=2)


def draw(cols, out, row_labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    nc, nr = len(cols), len(row_labels)
    w = min(7.2, 1.0 + 1.25 * nc)
    cell = (w - 0.55) / nc
    fig, axes = plt.subplots(nr, nc, figsize=(w, 0.25 + cell * nr), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.04})
    for j, c in enumerate(cols):
        byl = {r["label"]: r for r in c["rows"]}
        start_lab = c["rows"][0]["label"]
        for i, lab in enumerate(row_labels):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.3)
            if lab == "Original":
                img = c.get("clean")
            elif lab == "Image":
                img = c["image"]
            elif lab == "GT":
                img = render(c["gt"], c["packed"])
            else:
                r = byl.get(lab if lab != "Start" else start_lab)
                img = None if r is None else render(r["pred"], c["packed"])
                if r is not None:
                    ax.text(0.03, 0.04, f"{r['dice']:.1f}", transform=ax.transAxes, fontsize=6, color="black",
                            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
            if img is None:
                ax.set_facecolor("#eeeeee")
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes, color="#888888")
            else:
                ax.imshow(img, interpolation="nearest")
            if i == 0:
                ax.set_title(c["title"], fontsize=7, pad=2)
            if j == 0:
                ax.set_ylabel("Start" if lab == "Start" and start_lab == "Start" else
                              (start_lab if lab == "Start" else lab), fontsize=7)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print(f"wrote {out}.png / .pdf")


def save(cols, out):
    arr, meta = {}, []
    for j, c in enumerate(cols):
        arr[f"c{j}_image"], arr[f"c{j}_gt"] = c["image"], c["gt"]
        if "clean" in c:
            arr[f"c{j}_clean"] = c["clean"]
        rows = []
        for i, r in enumerate(c["rows"]):
            arr[f"c{j}_r{i}"] = r["pred"]
            rows.append({k: r[k] for k in ("label", "dir", "dice", "test_mds")})
        meta.append({k: c[k] for k in ("title", "index", "name", "packed", "class_names", "task", "shift")} |
                    {"rows": rows, "legend": core.legend(c["class_names"]) if c["packed"] else "crack = white"})
    np.savez_compressed(out + ".npz", **arr)
    json.dump(meta, open(out + ".json", "w"), indent=1)
    print(f"wrote {out}.npz / .json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figure", choices=["adapt_mc", "crack500", "task_mc"])
    ap.add_argument("--task", default="repair", help="task_mc: repair, quantize, compress or improve")
    ap.add_argument("--bits", type=int, default=None, help="task_mc quantize: only cases with these bits (e.g. 3)")
    ap.add_argument("--shift", default="lowlight")
    ap.add_argument("--datasets", default=",".join(DS_LABEL))
    ap.add_argument("--tasks", default="repair,quantize,compress,adapt")
    ap.add_argument("--exp", default="configs/experiment.yaml")
    ap.add_argument("--pick", action="append", default=[], help="COLUMN_TITLE=TEST_IMAGE_INDEX")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    core.torch_setup()
    if a.figure == "adapt_mc":
        spec = mc_adapt_columns(a.shift, [d for d in a.datasets.split(",") if d])
        row_labels = ["Original", "Image", "GT", "Start", "BN recal.", "Agent", "Agent + tool"]
    elif a.figure == "task_mc":
        spec = mc_task_columns(a.task, [d for d in a.datasets.split(",") if d], a.bits)
        row_labels = ["Image", "GT", "Start", "Baseline", "Agent"]
    else:
        spec = crack_columns([t for t in a.tasks.split(",") if t])
        row_labels = ["Image", "GT", "Start", "Baseline", "Agent"]
    picks = dict(p.split("=", 1) for p in a.pick)
    for title, rows, main_ in spec:
        print(f"{title:14s} " + " | ".join(f"{l}: {d or '-'}" for l, d in rows))
    if a.dry:
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cols = []
    for title, rows, main_ in spec:
        try:
            cols.append(make_column(title, rows, a.exp, main_, int(picks[title]) if title in picks else None))
        except Exception as e:                                # one broken case should not stop the figure
            print(f"!! {title}: {type(e).__name__}: {e}", flush=True)
    if a.figure in ("crack500", "task_mc"):                   # baseline differs per column: one generic row label
        for c in cols:
            c["rows"][1]["label"], c["baseline_name"] = "Baseline", c["rows"][1]["label"]
        for c in cols:                                         # keep the baseline's name for the caption
            c["title"] = f"{c['title']}\n({c['baseline_name']})"
    save(cols, a.out)
    draw(cols, a.out, row_labels)
    for c in cols:
        print(f"{c['title'].splitlines()[0]:14s} image {c['index']:4d} " +
              "  ".join(f"{r['label']} {r['dice']:.1f}" for r in c["rows"]))


if __name__ == "__main__":
    main()
