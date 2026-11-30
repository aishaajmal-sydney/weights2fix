"""Wrapper: LETNet ("Lightweight Real-time Semantic Segmentation Network with Efficient Transformer
and CNN", Xu et al., IEEE T-ITS 2023) as a lightweight edge baseline.

Source: https://github.com/IVIPLab/LETNet (cloned to third_party/LETNet, MIT licence). The network
(Network/model/LETNet.py) is used unchanged with classes=1 (one crack logit map). This file only:
  - provides empty stand-ins for `torchsummary` and `IPython` (imported but only used in __main__),
  - maps the import `model.patch` (inconsistent path in the repository) to module/patch.py.
The network already resizes its output to the input size. Trains from scratch, as in the paper.

Fix to the published code (both copies in the repository have the same problem): the long skip
connection LC3 is defined as LongConnection(32, 16) but its output is added to a 32-channel
feature map (`self.upsample_1(output4 + self.LC3(output3))`), so the released model cannot run.
We define LC3 with 32 output channels, the only size consistent with the forward pass. This adds
about 0.8 k parameters and does not change anything else.
"""
import os
import sys
import types


def build_model():
    root = os.path.join(os.environ.get("CRACK_ROOT", os.getcwd()), "third_party", "LETNet", "Network", "model")
    if not os.path.isdir(root):
        raise FileNotFoundError(f"LETNet code not found at {root} (git clone it into third_party/)")
    for name, attrs in (("torchsummary", {"summary": lambda *a, **k: None}),
                        ("IPython", {"embed": lambda *a, **k: None})):
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            sys.modules[name] = m
    if root not in sys.path:
        sys.path.append(root)
    import module.patch as patch
    pkg = types.ModuleType("model")
    pkg.__path__ = []
    sys.modules["model"], sys.modules["model.patch"] = pkg, patch
    import LETNet as let
    net = let.LETNet(classes=1)
    net.LC3 = let.LongConnection(32, 32, 3)  # see the note above
    return net
