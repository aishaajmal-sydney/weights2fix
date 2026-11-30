"""How much does each image-condition change (or a new dataset) cost each round-2 model? Validation mDS, no agent.

  python -m weights2fix.shift_check [--limit 120]
"""
import argparse
import os

import yaml

from weights2fix import core
from weights2fix.round2 import ADAPT_DATA, ADAPT_SHIFTS, MODELS, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=120, help="validation images per condition (speed)")
ap.add_argument("--exp", default="configs/experiment.yaml")
a = ap.parse_args()
core.torch_setup()
exp = yaml.safe_load(open(a.exp))
conds = [("clean", None, None)] + [(s, None, s) for s in ADAPT_SHIFTS]
conds += [(k, f, None) for k, f in ADAPT_DATA.items() if os.path.exists(os.path.join(ROOT, f))]
scorers = {c: core.target_scorer(exp, "val", d, s, a.limit) if (d or s) else core.Scorer(exp, "val", a.limit)
           for c, d, s in conds}
print(f"{'model':20s} " + " ".join(f"{c:>10s}" for c, _, _ in conds))
for m, rd in MODELS.items():
    model = core.load_run(rd)[0]
    print(f"{m:20s} " + " ".join(f"{scorers[c].score(model)['mds']:10.2f}" for c, _, _ in conds), flush=True)
