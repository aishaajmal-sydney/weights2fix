"""Can torch_pruning prune these models? Tries a 10% magnitude prune at 64x64 (seconds, no scoring).

  python -m weights2fix.check_prunable RUN_DIR [RUN_DIR ...]
"""
import copy
import math
import sys

import torch

from weights2fix import core

for rd in sys.argv[1:]:
    try:
        import torch_pruning as tp
        model, cfg = core.load_run(rd)
        attn = sorted({type(m).__name__ for m in model.modules()
                       if "attention" in type(m).__name__.lower() or isinstance(m, torch.nn.MultiheadAttention)})
        gn = [m.num_groups for m in model.modules() if isinstance(m, torch.nn.GroupNorm)]
        m2 = copy.deepcopy(model)
        last = [m for m in m2.modules() if isinstance(m, torch.nn.Conv2d)][-1]
        ex = torch.randn(1, 3, 64, 64)
        with torch.enable_grad():
            pr = tp.pruner.MagnitudePruner(m2, ex, importance=tp.importance.MagnitudeImportance(p=1),
                                           pruning_ratio=0.1, ignored_layers=[last],
                                           round_to=math.lcm(*gn) if gn else None)
        with torch.no_grad():
            pr.step()
            m2(ex)
        p0 = sum(p.numel() for p in model.parameters()) / 1e6
        p1 = sum(p.numel() for p in m2.parameters()) / 1e6
        print(f"PRUNABLE      {rd}: {p0:.2f} M -> {p1:.2f} M at 10% | attention-type modules: {attn or 'none'}")
    except Exception as e:
        print(f"NOT PRUNABLE  {rd}: {type(e).__name__}: {str(e)[:200]}")
