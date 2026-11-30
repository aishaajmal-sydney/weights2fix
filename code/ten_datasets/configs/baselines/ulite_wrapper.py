"""Wrapper: U-Lite ("1M parameters are enough? A lightweight CNN-based model for medical image
segmentation", Dinh et al., 2023) as a lightweight edge baseline.

Source: https://github.com/duong-db/U-Lite (cloned to third_party/U-Lite). Pure PyTorch; the network
(models/ULite.py) is used unchanged. It outputs one logit map at the input size (448 is divisible by
the network's 32x downsampling). Trains from scratch, as in the paper.
"""
import importlib.util
import os


def build_model():
    path = os.path.join(os.environ.get("CRACK_ROOT", os.getcwd()), "third_party", "U-Lite", "models", "ULite.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"U-Lite code not found at {path} (git clone it into third_party/)")
    spec = importlib.util.spec_from_file_location("ulite_src", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ULite()
