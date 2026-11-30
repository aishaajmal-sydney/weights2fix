"""Does repair success depend on WHERE the fault is? (no new runs; reads results/w2f_repair)

  python -m weights2fix.analysis_position
For every repair case, the damaged layer's position in the forward pass (0 = first layer that runs, 1 = last) is
measured by running each model once on a random input with hooks. Cases are binned into early / middle / late
thirds; recovery rates per bin and per fault type are written to results/w2f_repair/position.md.
Motivation: Ahmed (arXiv 2611.08070) reports that LLM weight-reading is accurate at the network's edges (first and
last layers, simple statistics) but does not trace information through the middle.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "w2f_repair")


def forward_order(run_dir):
    import torch
    from weights2fix import core
    m, _ = core.load_run(run_dir)
    order, hooks = [], []
    for name, mod in m.named_modules():
        if name and list(mod.parameters(recurse=False)):
            hooks.append(mod.register_forward_pre_hook(
                lambda _m, _i, n=name: order.append(n) if n not in order else None))
    with torch.no_grad():
        m(torch.randn(1, 3, 448, 448))
    for h in hooks:
        h.remove()
    return {n: i / max(1, len(order) - 1) for i, n in enumerate(order)}


def main():
    from weights2fix import core
    core.torch_setup()
    rows, pos_cache = [], {}
    for d in sorted(glob.glob(os.path.join(OUT, "*__*__s*__*"))):
        if len(os.path.basename(d).split("__")) != 4:
            continue
        r = json.load(open(os.path.join(d, "result.json"))) if os.path.exists(os.path.join(d, "result.json")) else None
        if not r or r.get("method") == "skipped":
            continue
        st = json.load(open(os.path.join(d, "setup.json")))
        layer = (st.get("fault") or {}).get("module")
        rd = st["run_dir"]
        if rd not in pos_cache:
            pos_cache[rd] = forward_order(os.path.join(ROOT, rd) if not os.path.isabs(rd) else rd)
        # a fault on a norm layer or parameter-less parent: use the closest named module with parameters
        pos = pos_cache[rd].get(layer)
        if pos is None:
            cands = [k for k in pos_cache[rd] if k.startswith(layer + ".") or layer.startswith(k + ".")]
            pos = pos_cache[rd][cands[0]] if cands else None
        t = json.load(open(os.path.join(d, "test_result.json"))) if os.path.exists(os.path.join(d, "test_result.json")) \
            else {}
        model, fault, seed, method = os.path.basename(d).split("__")
        rows.append({"model": model, "fault": fault, "seed": seed, "method": method, "layer": layer,
                     "position": None if pos is None else round(pos, 3),
                     "bin": None if pos is None else ("early" if pos < 1 / 3 else "middle" if pos < 2 / 3 else "late"),
                     "recovered_val": bool(r["val_mds"] >= r["healthy_val_mds"] - 1.0),
                     "gain_val": r["val_mds"] - r["start_val_mds"],
                     "recovered_test": (None if not t else bool(t["final_test_mds"] >= t["healthy_test_mds"] - 1.0)),
                     "named": r.get("fault_module_named")})
    with open(os.path.join(OUT, "position.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pct = lambda xs: (f"{100 * sum(xs) / len(xs):.0f}% ({sum(xs)}/{len(xs)})" if xs else "-")
    L = ["# Repair success by fault position (forward-pass order; early < 1/3 <= middle < 2/3 <= late)\n",
         "| Position | Method | Cases | Recovered (val) | Recovered (test) | Mean gain (val mDS) | Named layer |",
         "|---|---|---|---|---|---|---|"]
    for b in ("early", "middle", "late"):
        for m in ("agent", "norm_outlier_reset"):
            g = [r for r in rows if r["bin"] == b and r["method"] == m]
            if g:
                L.append(f"| {b} | {m} | {len(g)} | {pct([r['recovered_val'] for r in g])} | "
                         f"{pct([r['recovered_test'] for r in g if r['recovered_test'] is not None])} | "
                         f"{sum(r['gain_val'] for r in g) / len(g):+.1f} | "
                         f"{pct([bool(r['named']) for r in g]) if m == 'agent' else '-'} |")
    L += ["", "Agent only, by fault and position (recovered on validation):", "",
          "| Fault | early | middle | late |", "|---|---|---|---|"]
    for f in sorted({r["fault"] for r in rows}):
        cells = []
        for b in ("early", "middle", "late"):
            g = [r["recovered_val"] for r in rows if r["fault"] == f and r["bin"] == b and r["method"] == "agent"]
            cells.append(pct(g))
        L.append(f"| {f} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    open(os.path.join(OUT, "position.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
