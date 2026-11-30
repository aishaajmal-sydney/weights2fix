"""Data checks (step 1 of the modelling layer): basic facts about the TRAIN and VALIDATION data.
Never reads the hidden test list. Results are cached per workspace."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .data import read_pairs


def dataset_stats(data_root: str, list_file: str, size: int, max_images: int = 400) -> dict:
    pairs = read_pairs(data_root, list_file)
    n_total = len(pairs)
    step = max(1, n_total // max_images)
    orig_sizes, frac, widths, n_empty, comps = {}, [], [], 0, []
    for ip, mp in pairs[::step]:
        m0 = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if m0 is None:
            continue
        h, w = m0.shape
        orig_sizes[f"{w}x{h}"] = orig_sizes.get(f"{w}x{h}", 0) + 1
        m = (cv2.resize(m0, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        area = int(m.sum())
        frac.append(area / m.size)
        if area == 0:
            n_empty += 1
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        comps.append(n - 1)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = sum(cv2.arcLength(c, True) for c in contours)
        if perim > 0:
            widths.append(2 * area / perim)   # thin structure: area ~ length * width, perimeter ~ 2 * length
    f = np.array(frac) if frac else np.zeros(1)
    wd = np.array(widths) if widths else np.zeros(1)
    return {
        "list": list_file, "images_total": n_total, "images_checked": len(frac),
        "original_sizes": dict(sorted(orig_sizes.items(), key=lambda x: -x[1])[:5]),
        "model_input_size": f"{size}x{size}",
        "crack_pixel_percent": {"mean": round(float(100 * f.mean()), 2), "median": round(100 * float(np.median(f)), 2),
                                "p10": round(100 * float(np.percentile(f, 10)), 2),
                                "p90": round(100 * float(np.percentile(f, 90)), 2)},
        "images_without_crack_percent": round(100 * n_empty / max(len(frac), 1), 1),
        "approx_crack_width_px_at_input_size": {"median": round(float(np.median(wd)), 1),
                                                "p10": round(float(np.percentile(wd, 10)), 1),
                                                "p90": round(float(np.percentile(wd, 90)), 1)},
        "crack_components_per_image_median": float(np.median(comps)) if comps else 0.0,
    }


def check_data(exp_cfg: dict, cache_path: str, fake: bool = False) -> dict:
    if os.path.exists(cache_path):
        return json.load(open(cache_path))
    if fake:
        res = {"note": "fake mode: synthetic statistics", "train": {"images_total": 1896,
               "crack_pixel_percent": {"mean": 4.1, "median": 3.2}, "images_without_crack_percent": 0.0,
               "approx_crack_width_px_at_input_size": {"median": 5.8, "p10": 2.9, "p90": 11.0}}}
    else:
        D, size = exp_cfg["data"], exp_cfg["protocol"]["image_size"]
        res = {"train": dataset_stats(D["data_root"], D["train_list"], size),
               "val": dataset_stats(D["data_root"], D["val_list"], size)}
    json.dump(res, open(cache_path, "w"), indent=2)
    return res
