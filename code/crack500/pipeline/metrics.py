"""mDS and mIoU as in Chen et al.: Dice = 2|P∩T|/(|P|+|T|), IoU = |P∩T|/|P∪T|,
computed per image at a fixed threshold and averaged over images ("mean").
Dataset-level (global) versions are reported too, because papers differ in how
the mean is taken. Confirm with the authors' evaluation code before the final table."""
from __future__ import annotations

import numpy as np


class SegMetrics:
    def __init__(self, threshold: float = 0.5):
        self.t = threshold
        self.dice, self.iou, self.names = [], [], []
        self.tp = self.fp = self.fn = 0

    def update(self, prob: np.ndarray, gt: np.ndarray, name: str = ""):
        p, g = prob >= self.t, gt.astype(bool)
        inter, ps, gs = int((p & g).sum()), int(p.sum()), int(g.sum())
        union = ps + gs - inter
        if ps + gs == 0:                   # no crack and nothing predicted = perfect
            d = i = 1.0
        else:
            d, i = 2 * inter / (ps + gs), inter / union
        self.dice.append(d)
        self.iou.append(i)
        self.names.append(name)
        self.tp += inter
        self.fp += ps - inter
        self.fn += gs - inter

    def result(self) -> dict:
        n = len(self.dice)
        tp, fp, fn = self.tp, self.fp, self.fn
        return {
            "mds": 100 * float(np.mean(self.dice)) if n else 0.0,       # PRIMARY (%)
            "miou": 100 * float(np.mean(self.iou)) if n else 0.0,
            "global_dice": 100 * 2 * tp / max(2 * tp + fp + fn, 1),
            "global_iou": 100 * tp / max(tp + fp + fn, 1),
            "precision": 100 * tp / max(tp + fp, 1),
            "recall": 100 * tp / max(tp + fn, 1),
            "n_images": n,
            "threshold": self.t,
        }

    def per_image(self) -> dict[str, float]:
        return {n: 100 * d for n, d in zip(self.names, self.dice)}
