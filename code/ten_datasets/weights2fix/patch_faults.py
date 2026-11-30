"""Add two harder fault types to weights2fix/faults.py (run once; safe to run again):

  scale_small  a layer's weights multiplied by 3 (subtle; a convolution, or a normalisation gain)
  noise        Gaussian noise (0.5 x the layer's weight spread) added to a layer: information is lost, so an exact
               undo is impossible (tests partial repair)

  python -m weights2fix.patch_faults
"""
from __future__ import annotations

import os
import sys

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faults.py")

EDITS = [
    ('TYPES = ["zero_layer", "scale_layer", "sign_flip", "channel_swap", "bn_stats", "output_bias"]',
     'TYPES = ["zero_layer", "scale_layer", "sign_flip", "channel_swap", "bn_stats", "output_bias", "scale_small",\n'
     '         "noise"]'),
    ('if ftype in ("zero_layer", "scale_layer", "sign_flip", "channel_swap"):',
     'if ftype in ("zero_layer", "scale_layer", "sign_flip", "channel_swap", "scale_small", "noise"):'),
    ('            if ftype == "scale_layer":\n                cands = cands + [',
     '            if ftype in ("scale_layer", "scale_small", "noise"):\n                cands = cands + ['),
    ('    if ftype == "scale_layer":\n        m.weight.mul_(50.0)\n        return f"{type(m).__name__} weights x50"\n',
     '    if ftype == "scale_layer":\n        m.weight.mul_(50.0)\n        return f"{type(m).__name__} weights x50"\n'
     '    if ftype == "scale_small":\n        m.weight.mul_(3.0)\n        return f"{type(m).__name__} weights x3"\n'
     '    if ftype == "noise":\n'
     '        g = torch.Generator().manual_seed(rng.randrange(2 ** 31))\n'
     '        sd = float(m.weight.detach().float().std()) or 1e-3\n'
     '        m.weight.add_(torch.randn(m.weight.shape, generator=g).to(m.weight.dtype) * 0.5 * sd)\n'
     '        return f"{type(m).__name__} weights + Gaussian noise (0.5 x weight std)"\n'),
]


def main():
    s = open(P).read()
    if '"scale_small"' in s and 'if ftype == "noise":' in s:
        print("faults.py already patched (scale_small, noise)")
        return
    for old, new in EDITS:
        if s.count(old) != 1:
            sys.exit(f"PATCH FAILED: could not find this text exactly once in faults.py:\n{old}\n"
                     "Send weights2fix/faults.py to Claude.")
        s = s.replace(old, new)
    open(P + ".bak", "w").write(open(P).read())
    open(P, "w").write(s)
    print("faults.py patched: new fault types scale_small (x3) and noise (backup: faults.py.bak)")


if __name__ == "__main__":
    main()
