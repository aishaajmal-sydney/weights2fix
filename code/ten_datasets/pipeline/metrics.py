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


class MultiSegMetrics:
    """Multi-class version (Nov 2026). update() takes predicted and true class-id maps; pixels labelled `ignore`
    are left out. Per image: Dice of every class present in the label or the prediction, averaged -> mDS (mean over
    images, PRIMARY, same role as the binary mDS). Over the dataset: a confusion matrix -> per-class IoU and Dice;
    mIoU = mean IoU over classes that occur in the labels (the standard multi-class score)."""

    def __init__(self, num_classes: int, ignore: int = 255):
        self.C, self.ignore = num_classes, ignore
        self.dice, self.iou, self.names = [], [], []
        self.cm = np.zeros((num_classes, num_classes), np.int64)   # rows = true, cols = predicted

    def update(self, pred: np.ndarray, gt: np.ndarray, name: str = ""):
        valid = gt != self.ignore
        g, p = gt[valid].astype(np.int64), np.clip(pred[valid].astype(np.int64), 0, self.C - 1)
        if g.size == 0:                    # nothing labelled in this image: counts as perfect (keeps rows aligned)
            self.dice.append(1.0)
            self.iou.append(1.0)
            self.names.append(name)
            return
        g = np.clip(g, 0, self.C - 1)
        self.cm += np.bincount(g * self.C + p, minlength=self.C * self.C).reshape(self.C, self.C)
        gc, pc = np.bincount(g, minlength=self.C), np.bincount(p, minlength=self.C)
        inter = np.bincount(g[g == p], minlength=self.C)
        present = (gc + pc) > 0
        d = 2 * inter[present] / (gc[present] + pc[present])
        i = inter[present] / (gc[present] + pc[present] - inter[present])
        self.dice.append(float(d.mean()))
        self.iou.append(float(i.mean()))
        self.names.append(name)

    def per_class(self) -> dict:
        tp = np.diag(self.cm).astype(float)
        gt, pr = self.cm.sum(1).astype(float), self.cm.sum(0).astype(float)
        iou = np.where(gt + pr - tp > 0, tp / np.maximum(gt + pr - tp, 1), np.nan)
        dice = np.where(gt + pr > 0, 2 * tp / np.maximum(gt + pr, 1), np.nan)
        return {"iou": iou, "dice": dice, "occurs": gt > 0, "precision": tp / np.maximum(pr, 1),
                "recall": tp / np.maximum(gt, 1)}

    def result(self, class_names: list[str] | None = None) -> dict:
        n = len(self.dice)
        pc = self.per_class()
        occ = pc["occurs"]
        mean = lambda a: 100 * float(np.nanmean(a[occ])) if occ.any() else 0.0
        names = class_names or [f"class_{i}" for i in range(self.C)]
        return {
            "mds": 100 * float(np.mean(self.dice)) if n else 0.0,          # PRIMARY (%): per-image mean class Dice
            "miou": mean(pc["iou"]),                                      # dataset-level mean IoU over classes
            "image_miou": 100 * float(np.mean(self.iou)) if n else 0.0,
            "global_dice": mean(pc["dice"]),                              # dataset-level mean class Dice
            "global_iou": mean(pc["iou"]),
            "precision": mean(pc["precision"]),                           # macro over classes
            "recall": mean(pc["recall"]),
            "pixel_accuracy": 100 * float(np.trace(self.cm) / max(self.cm.sum(), 1)),
            "per_class_iou": {names[k]: (round(100 * float(pc["iou"][k]), 2) if occ[k] else None)
                              for k in range(self.C)},
            "n_images": n,
            "num_classes": self.C,
        }

    def per_image(self) -> dict[str, float]:
        return {n: 100 * d for n, d in zip(self.names, self.dice)}
