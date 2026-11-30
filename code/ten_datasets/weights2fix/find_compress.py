"""List submitted Brief2Model runs ABOVE the edge limit (> 5 M params or > 8 GFLOPs): candidates for the compression
experiment. Size is MEASURED here (model.pt + config), not read from the registry. Flags models with attention
(transformer blocks), which torch_pruning cannot prune here.

  python -m weights2fix.find_compress
"""
import collections
import glob
import json
import os
import re
import sqlite3

import torch
import yaml

from weights2fix import core

torch.set_num_threads(4)
ATTN = re.compile(r"attn|attention|patch_embed|MultiheadAttention|mit_b|segformer|transformer|swin|vit", re.I)
skip, rows = collections.Counter(), []
for ws in sorted(glob.glob("results/trials/*")):
    sf = os.path.join(ws, "final_submission.json")
    if not os.path.exists(sf):
        skip["no final_submission.json"] += 1
        continue
    try:
        rid = (json.load(open(sf)) or {}).get("run_id")
    except Exception:
        rid = None
    if not rid:
        skip["no run_id submitted"] += 1
        continue
    rd = os.path.join(ws, "runs", rid)
    if not os.path.exists(os.path.join(rd, "model.pt")):
        skip["no model.pt"] += 1
        continue
    try:
        model, cfg = core.load_run(rd)
        e = core.efficiency(model, 448)
    except Exception as ex:
        skip[f"load failed: {type(ex).__name__}"] += 1
        continue
    p, g = e["params_m"], e.get("gflops")
    if p <= 5.0 and (g is not None and g <= 8.0):
        skip["within edge limit"] += 1
        continue
    val = None
    db = os.path.join(ws, "registry.sqlite")
    if os.path.exists(db):
        r = sqlite3.connect(db).execute("SELECT val_score FROM runs WHERE run_id=?", (rid,)).fetchone()
        val = r[0] if r else None
    mc = cfg["model"]
    if mc.get("type") == "smp":
        desc, text = f"smp {mc.get('arch')}/{mc.get('encoder')}", f"{mc.get('arch')} {mc.get('encoder')}"
    else:
        f = os.path.join(rd, os.path.basename(mc.get("file", "")))
        desc, text = "custom " + os.path.basename(mc.get("file", "")), open(f).read() if os.path.exists(f) else ""
    kind = "ATTENTION" if ATTN.search(text + " " + " ".join(n for n, _ in model.named_modules())) else "cnn"
    rows.append((rd, p, g, val, desc, kind))

print(f"{'run':55s} {'params':>7s} {'GFLOPs':>7s} {'val':>6s}  kind       model")
for rd, p, g, val, desc, kind in sorted(rows, key=lambda x: -(x[3] or 0)):
    gs = f"{g:7.2f}" if g is not None else "      ?"
    vs = f"{val:6.2f}" if isinstance(val, (int, float)) else "     ?"
    print(f"{rd:55s} {p:7.2f} {gs} {vs}  {kind:9s}  {desc}")
print("skipped:", dict(skip))
