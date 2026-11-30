"""Weights2Fix core: load a trained Brief2Model checkpoint, score it, describe its weights and activations.

Two data formats (Nov 2026): the original list format (CRACK500 etc., binary, sigmoid + threshold) and the packed
multi-class format of pack_datasets.py (S x S tiles in .npy files, class ids, 255 = ignore; argmax over C logit
channels; mDS = per-image mean Dice over the classes present, mIoU over the dataset). Scorer() picks the right one.

Everything here works on CPU (the persistent session has no GPU); latency is measured later on a GPU.
No function in this file trains or computes gradients.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE_RUN_DIR = None      # set by run.py: the checkpoint the remote evaluation server rebuilds models from


def torch_setup():
    import torch
    torch.set_num_threads(max(1, int(os.environ.get("W2F_THREADS", usable_cpus()))))
    return torch


def usable_cpus() -> int:
    """CPUs this process may actually use (os.cpu_count() reports the whole machine, e.g. 48 on a 1-CPU session)."""
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    try:                                                     # cgroup v2 CPU quota, if any
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, max(1, int(float(q) / float(per))))
    except Exception:
        pass
    try:                                                     # the site's own limit (Gadi persistent sessions: 1)
        n = min(n, max(2, int(os.environ["OMP_NUM_THREADS"])))
    except Exception:
        pass
    return max(1, n)


def load_run(run_dir: str):
    """A Brief2Model run folder holds config.yaml, the agent's model file and model.pt (last-epoch weights)."""
    import torch
    from pipeline.models import build_model
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))
    model = build_model(cfg, run_dir, pretrained_override=False)   # weights come from model.pt
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu"))
    model.eval()
    return model, cfg


def weights_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


class ListScorer:
    """Validation (or test) scoring with the Brief2Model metric (per-image mean Dice at threshold 0.5).

    The images are decoded and resized ONCE and kept in memory (uint8), so each evaluation is only forward passes."""

    packed = False
    classes = 1

    def __init__(self, exp_cfg: dict, split: str = "val", limit: int | None = None, workers: int = 0):
        from pipeline.data import CrackPairs, read_pairs
        D, P = exp_cfg["data"], exp_cfg["protocol"]
        lst = {"val": D["val_list"], "test": D["test_list"], "train": D["train_list"]}[split]
        self.pairs = read_pairs(D["data_root"], lst, limit)
        self.size, self.threshold, self.workers = P["image_size"], P["threshold"], workers
        self.ds = CrackPairs(self.pairs, self.size, [])
        self.names = [os.path.basename(a) for a, _ in self.pairs]
        self._x = self._y = None

    def _build_cache(self):
        """uint8 resized RGB + masks, exactly as pipeline.data loads them; normalised per batch (bit-identical)."""
        import time
        import numpy as np
        from pipeline.data import load_image, load_mask
        t0 = time.time()
        self._x = np.stack([load_image(ip, self.size) for ip, _ in self.pairs])            # N,H,W,3 uint8
        self._y = np.stack([load_mask(mp, self.size) for _, mp in self.pairs])             # N,H,W uint8
        self.cache_seconds = round(time.time() - t0, 1)

    def loader(self, batch_size: int = 8):
        import numpy as np
        import torch
        from pipeline.data import normalize
        if self._x is None:
            self._build_cache()
        for i in range(0, len(self._x), batch_size):
            x = np.stack([normalize(im).transpose(2, 0, 1) for im in self._x[i:i + batch_size]])
            yield torch.from_numpy(x), torch.from_numpy(self._y[i:i + batch_size][:, None].astype(np.float32))

    def score(self, model, keep_preds: bool = False) -> dict:
        import time
        import torch
        from pipeline.train import evaluate
        packed = [] if keep_preds else None
        dev = next(model.parameters()).device
        loader = self.loader()
        t0 = time.time()
        with torch.no_grad():
            met = evaluate(model, loader, self.threshold, dev, False, collect=packed)
        self.last_seconds = round(time.time() - t0, 1)
        res = met.result()
        res["per_image_dice"] = [100 * d for d in met.dice]
        if keep_preds:
            res["packed_preds"] = packed
        return res


def Scorer(exp_cfg: dict, split: str = "val", limit: int | None = None, workers: int = 0):
    """The scorer for the experiment's data format (list format -> ListScorer, packed tiles -> PackedScorer)."""
    if (exp_cfg.get("data") or {}).get("format") == "packed":
        return PackedScorer(exp_cfg, split, limit)
    return ListScorer(exp_cfg, split, limit, workers)


def spaced(n: int, k: int | None) -> list[int]:
    """k evenly spaced indices out of n (all of them if k is None or >= n); deterministic."""
    if not k or k >= n:
        return list(range(n))
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, int(k))})


class PackedScorer:
    """Multi-class scoring on packed S x S tiles (pack_datasets.py). `limit` takes evenly spaced tiles (tiles of one
    photo are stored next to each other, so the first N would cover only a few photos). Tiles are read from the
    memory-mapped .npy files; up to W2F_CACHE_TILES (default 400) are kept in memory for fast repeated scoring.
    Image-condition changes (adaptation) are applied per tile with RNG (seed, global tile index), so a tile looks the
    same whether it is scored alone, in a subset or in the full split."""
    packed = True

    def __init__(self, exp_cfg: dict, split: str = "val", limit: int | None = None):
        from pipeline.data import packed_names
        D, P = exp_cfg["data"], exp_cfg["protocol"]
        self.root, self.split = D["data_root"], split
        self.X = np.load(os.path.join(self.root, f"{split}_img.npy"), mmap_mode="r")
        self.Y = np.load(os.path.join(self.root, f"{split}_mask.npy"), mmap_mode="r")
        self.idx = spaced(len(self.X), limit)
        names = packed_names(self.root, split)
        self.names = [names[i] for i in self.idx]
        self.pairs = [(n, n) for n in self.names]          # length / compatibility with the list format only
        self.size = int(P["image_size"])
        self.threshold = P.get("threshold", 0.5)            # unused (argmax); kept for a common interface
        self.classes = int(D.get("num_classes") or 2)
        self.class_names = list(D.get("class_names") or [f"class_{k}" for k in range(self.classes)])
        self.shift, self.shift_seed = None, 0
        self.cache_tiles = int(os.environ.get("W2F_CACHE_TILES", 400))
        self.exp_path = exp_cfg.get("_path")                # needed for remote (GPU) evaluation
        self._x = self._y = None

    def _read(self, pos):
        ids = [self.idx[p] for p in pos]
        x = np.stack([np.asarray(self.X[i]) for i in ids])
        if self.shift:
            x = shift_images(x, self.shift, self.shift_seed, ids=ids)
        return x, np.stack([np.asarray(self.Y[i]) for i in ids])

    def _build_cache(self):
        import time
        t0 = time.time()
        self._x, self._y = self._read(range(len(self.idx)))
        self.cache_seconds = round(time.time() - t0, 1)

    def image(self, k):
        return self._x[k] if self._x is not None else self._read([k])[0][0]

    def label(self, k):
        return self._y[k] if self._y is not None else np.asarray(self.Y[self.idx[k]])

    def loader(self, batch_size: int = 8):
        import torch
        from pipeline.data import normalize
        if self._x is None and len(self.idx) <= self.cache_tiles:
            self._build_cache()
        for i in range(0, len(self.idx), batch_size):
            pos = range(i, min(i + batch_size, len(self.idx)))
            x, y = (self._x[i:i + batch_size], self._y[i:i + batch_size]) if self._x is not None else self._read(pos)
            xn = np.stack([normalize(np.ascontiguousarray(im)).transpose(2, 0, 1) for im in x])
            yield torch.from_numpy(xn), torch.from_numpy(np.ascontiguousarray(y).astype(np.int64))

    def score(self, model, keep_preds: bool = False) -> dict:
        import time
        import torch
        from pipeline.train import evaluate
        qdir = os.environ.get("W2F_EVAL_DIR")
        if qdir and self.exp_path and REMOTE_RUN_DIR:       # GPU evaluation server (weights2fix/remote.py)
            from . import remote
            if remote.alive(qdir):
                r = remote.score(qdir, model, self, keep_preds, REMOTE_RUN_DIR)
                if r is not None:
                    return r
        preds = [] if keep_preds else None
        dev = next(model.parameters()).device
        t0 = time.time()
        with torch.no_grad():
            met = evaluate(model, self.loader(), self.threshold, dev, False, collect=preds, classes=self.classes,
                           names=self.names)
        self.last_seconds = round(time.time() - t0, 1)
        res = met.result(self.class_names)
        res["per_image_dice"] = [100 * d for d in met.dice]
        if keep_preds:
            res["preds"] = preds                              # uint8 class-id maps, one per tile
        return res


def subset_scorer(sc: "Scorer", idx) -> "Scorer":
    """A Scorer on a subset of another Scorer's images (shares its decoded cache)."""
    import copy
    idx = [int(i) for i in idx]
    if getattr(sc, "packed", False):
        s = copy.copy(sc)
        s.idx = [sc.idx[i] for i in idx]
        s.names = [sc.names[i] for i in idx]
        s.pairs = [(n, n) for n in s.names]
        s._x = sc._x[idx] if sc._x is not None else None
        s._y = sc._y[idx] if sc._y is not None else None
        return s
    from pipeline.data import CrackPairs
    if sc._x is None:
        sc._build_cache()
    s = copy.copy(sc)
    s.pairs = [sc.pairs[i] for i in idx]
    s.names = [sc.names[i] for i in idx]
    s.ds = CrackPairs(s.pairs, sc.size, [])
    s._x, s._y = sc._x[idx], sc._y[idx]
    return s


# ------------------------------------------------------------------ adaptation (task: adapt)
SHIFTS = {   # realistic image-condition changes for the deployment of a trained model
    "drone": "aerial drone images: low resolution (1/3 scale), motion blur and JPEG compression",
    "phone": "phone-camera images: sensor noise, slight defocus blur and strong JPEG compression",
    "lowlight": "images taken in poor lighting: dark, low contrast, with sensor noise",
}


def shift_images(x, profile: str, seed: int = 0, ids=None):
    """Deterministic image-condition change of a uint8 RGB batch (N,H,W,3); image i uses RNG (seed, ids[i]) (ids
    default: 0..N-1, the original behaviour)."""
    import cv2
    import numpy as np
    out = np.empty_like(x)
    for i, im in enumerate(x):
        rng = np.random.default_rng([seed, int(ids[i]) if ids is not None else i])
        H, W = im.shape[:2]
        if profile == "drone":
            small = cv2.resize(im, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
            f = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            L = 9
            k = np.zeros((L, L), np.float32)
            k[L // 2, :] = 1.0
            k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), float(rng.uniform(0, 180)), 1.0),
                               (L, L))
            f = cv2.filter2D(f, -1, k / max(float(k.sum()), 1e-6))
            q = 40
        elif profile == "phone":
            f = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.2)
            f = f + rng.normal(0.0, 22.0, f.shape)
            q = 15
        elif profile == "lowlight":
            f = 255.0 * (im.astype(np.float32) / 255.0) ** 1.8 * 0.45
            f = f + rng.normal(0.0, 6.0, f.shape)
            q = 70
        else:
            raise ValueError(f"unknown shift {profile}")
        f = np.clip(f, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(f[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, q])
        out[i] = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
    return out


def shifted(sc: "Scorer", profile: str, seed: int = 0) -> "Scorer":
    """A Scorer on the same images after an image-condition change (labels unchanged)."""
    import copy
    if getattr(sc, "packed", False):
        s = copy.copy(sc)
        s.shift, s.shift_seed = profile, seed
        s._x = shift_images(sc._x, profile, seed, ids=sc.idx) if sc._x is not None else None
        return s
    if sc._x is None:
        sc._build_cache()
    s = copy.copy(sc)
    s._x = shift_images(sc._x, profile, seed)
    s.shift = profile
    return s


def with_data(exp_cfg: dict, data_yaml: str | None) -> dict:
    """The experiment config with its data section replaced by another dataset's (e.g. configs/data_deepcrack.yaml)."""
    import copy
    if not data_yaml:
        return exp_cfg
    e = copy.deepcopy(exp_cfg)
    e["data"] = {**e["data"], **yaml.safe_load(open(data_yaml))}
    return e


SPLIT_SEED = {"val": 0, "train": 1, "test": 2}


def target_scorer(exp_cfg: dict, split: str, data_yaml: str | None = None, shift: str | None = None,
                  limit: int | None = None) -> "Scorer":
    """Images of the deployment (target) condition: another dataset and/or an image-condition change."""
    sc = Scorer(with_data(exp_cfg, data_yaml), split, limit)
    return shifted(sc, shift, SPLIT_SEED[split]) if shift else sc


def with_threshold(sc: "Scorer", t: float) -> "Scorer":
    import copy
    s = copy.copy(sc)
    s.threshold = float(t)
    return s


# ------------------------------------------------------------------ quantisation (task: quantize)
QUANT_TYPES = ("Conv1d", "Conv2d", "ConvTranspose2d", "Linear")


def quantize_weights_(model, bits: int) -> int:
    """In place: every Conv/Linear weight tensor -> symmetric per-tensor round-to-nearest with `bits` bits,
    scale = max|W| / (2^(bits-1) - 1). Biases and normalisation layers stay in float. Returns #tensors."""
    import torch
    qmax = 2 ** (bits - 1) - 1
    n = 0
    with torch.no_grad():
        for m in model.modules():
            if type(m).__name__ in QUANT_TYPES and getattr(m, "weight", None) is not None:
                w = m.weight.data
                s = float(w.abs().max()) / qmax
                if s > 0:
                    m.weight.data = (w / s).round().clamp(-qmax, qmax) * s
                n += 1
    return n


def quantized_copy(model, bits: int):
    import copy
    m = copy.deepcopy(model)
    quantize_weights_(m, bits)
    m.eval()
    return m


# ------------------------------------------------------------------ error profile (task: improve_targeted)
def error_profile(model, scorer: "Scorer") -> dict:
    """Where the model fails on the scorer's images (1 evaluation): thin vs thick cracks found, missed cracks,
    false-alarm blobs, errors near crack boundaries, and the worst images. Uses the scorer's threshold.
    Multi-class (packed) data: error_profile_mc."""
    if getattr(scorer, "packed", False):
        return error_profile_mc(model, scorer)
    import cv2
    res = scorer.score(model, keep_preds=True)
    size = scorer.size
    k3 = np.ones((3, 3), np.uint8)
    tp = fp = fn = 0
    thin_hit = thin_all = thick_hit = thick_all = 0
    comp_missed = comp_all = 0
    fa_blobs = fa_px = 0
    band_err = other_err = 0
    for i, pk in enumerate(res["packed_preds"]):
        pred = np.unpackbits(pk)[:size * size].reshape(size, size).astype(np.uint8)
        gt = scorer._y[i].astype(np.uint8)
        tp += int((pred & gt).sum()); fp += int((pred & (1 - gt)).sum()); fn += int(((1 - pred) & gt).sum())
        n_c, lab = cv2.connectedComponents(gt, connectivity=8)
        for c in range(1, n_c):
            comp = (lab == c).astype(np.uint8)
            hit = int((comp & pred).sum()); tot = int(comp.sum())
            thick = cv2.erode(comp, k3, iterations=2).sum() > 0        # crack wider than ~5 px somewhere
            if thick:
                thick_hit += hit; thick_all += tot
            else:
                thin_hit += hit; thin_all += tot
            comp_all += 1
            comp_missed += int(hit < 0.2 * tot)
        near_gt = cv2.dilate(gt, k3, iterations=2)
        n_p, plab = cv2.connectedComponents(pred, connectivity=8)
        for c in range(1, n_p):
            blob = plab == c
            if not (blob & (near_gt > 0)).any():
                fa_blobs += 1; fa_px += int(blob.sum())
        band = cv2.dilate(gt, k3, iterations=2) - cv2.erode(gt, k3, iterations=2)
        err = (pred ^ gt)
        band_err += int((err & band).sum()); other_err += int((err & (1 - band)).sum())
    n = len(res["packed_preds"])
    d = np.array(res["per_image_dice"])
    order = np.argsort(d)
    pct = lambda a, b: round(100.0 * a / b, 1) if b else None
    return {"images": n, "val_mds": round(float(res["mds"]), 2), "threshold": scorer.threshold,
            "pixel_precision": pct(tp, tp + fp), "pixel_recall": pct(tp, tp + fn),
            "recall_thin_cracks": pct(thin_hit, thin_all), "recall_thick_cracks": pct(thick_hit, thick_all),
            "thin_crack_pixel_share": pct(thin_all, thin_all + thick_all),
            "cracks_missed_pct": pct(comp_missed, comp_all), "cracks_total": comp_all,
            "false_alarm_blobs_per_image": round(fa_blobs / max(n, 1), 2), "false_alarm_pixel_share_of_errors":
            pct(fa_px, fp + fn), "errors_within_2px_of_crack_boundary_pct": pct(band_err, band_err + other_err),
            "worst_images": [{"image": scorer.names[int(i)], "dice": round(float(d[int(i)]), 1)} for i in order[:8]]}


def error_profile_mc(model, scorer: "PackedScorer") -> dict:
    """Multi-class error profile (1 evaluation): per-class pixel share, recall, precision and IoU; the most common
    confusions (true class -> predicted class, as a share of all wrong pixels); classes predicted in tiles where they
    do not occur (false alarms) and classes present but never predicted (misses); errors near class boundaries; the
    worst tiles. Pixels labelled 255 are ignored."""
    import cv2
    res = scorer.score(model, keep_preds=True)
    C, names = scorer.classes, scorer.class_names
    k3 = np.ones((3, 3), np.uint8)
    cm = np.zeros((C, C), np.int64)
    fa_tiles = np.zeros(C, np.int64); fa_px = np.zeros(C, np.int64)
    miss_tiles = np.zeros(C, np.int64); occ_tiles = np.zeros(C, np.int64)
    band_err = other_err = 0
    for i, pred in enumerate(res["preds"]):
        gt = np.asarray(scorer.label(i))
        valid = gt != 255
        g = np.clip(gt[valid].astype(np.int64), 0, C - 1)
        p = np.clip(pred[valid].astype(np.int64), 0, C - 1)
        if g.size == 0:
            continue
        cm += np.bincount(g * C + p, minlength=C * C).reshape(C, C)
        gc, pc = np.bincount(g, minlength=C), np.bincount(p, minlength=C)
        occ_tiles += gc > 0
        miss_tiles += (gc > 0) & (pc == 0)
        absent = (gc == 0) & (pc > 0)
        fa_tiles += absent; fa_px += np.where(absent, pc, 0)
        g8 = np.where(valid, gt, 0).astype(np.uint8)
        edge = (cv2.dilate(g8, k3) != cv2.erode(g8, k3)).astype(np.uint8)       # pixels at a class boundary
        band = cv2.dilate(edge, k3, iterations=2) > 0
        err = (pred != gt) & valid
        band_err += int((err & band).sum()); other_err += int((err & ~band).sum())
    tp = np.diag(cm).astype(float); gt_n = cm.sum(1).astype(float); pr_n = cm.sum(0).astype(float)
    wrong = float(cm.sum() - tp.sum())
    pct = lambda a, b: round(100.0 * float(a) / float(b), 1) if b else None
    per_class = [{"class": names[k], "pixel_share": pct(gt_n[k], gt_n.sum()), "recall": pct(tp[k], gt_n[k]),
                  "precision": pct(tp[k], pr_n[k]), "iou": pct(tp[k], gt_n[k] + pr_n[k] - tp[k]),
                  "tiles_with_class": int(occ_tiles[k]), "tiles_missed_entirely": int(miss_tiles[k]),
                  "false_alarm_tiles": int(fa_tiles[k])} for k in range(C)]
    off = [(int(cm[a, b]), a, b) for a in range(C) for b in range(C) if a != b and cm[a, b] > 0]
    off.sort(reverse=True)
    n = len(res["preds"])
    d = np.array(res["per_image_dice"])
    order = np.argsort(d)
    return {"images": n, "val_mds": round(float(res["mds"]), 2), "val_miou": round(float(res["miou"]), 2),
            "pixel_accuracy": round(float(res["pixel_accuracy"]), 2), "per_class": per_class,
            "top_confusions": [{"true": names[a], "predicted_as": names[b], "share_of_wrong_pixels": pct(c, wrong)}
                               for c, a, b in off[:8]],
            "false_alarm_pixel_share_of_errors": pct(fa_px.sum(), wrong),
            "errors_within_2px_of_class_boundary_pct": pct(band_err, band_err + other_err),
            "worst_images": [{"image": scorer.names[int(i)], "dice": round(float(d[int(i)]), 1)} for i in order[:8]]}


PALETTE = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128],
                    [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195], [128, 128, 0],
                    [255, 215, 180], [0, 0, 128], [128, 128, 128]], np.uint8)


def colorize(classmap) -> np.ndarray:
    """Class-id map -> RGB (class k gets PALETTE[k % 21]; 255 = ignore -> white)."""
    c = np.asarray(classmap)
    out = PALETTE[np.where(c == 255, 0, c) % len(PALETTE)].copy()
    out[c == 255] = 255
    return out


def overlay_mc(img, gt, pred, panel: int = 320) -> np.ndarray:
    """Panels: image | label (class colours) | prediction (class colours) | errors (red = wrong pixel)."""
    import cv2
    rs = lambda a, nearest: cv2.resize(a, (panel, panel), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    im = rs(np.ascontiguousarray(img), False)
    lab = rs(colorize(gt), True)
    pr = rs(colorize(pred), True)
    wrong = rs(((np.asarray(pred) != np.asarray(gt)) & (np.asarray(gt) != 255)).astype(np.uint8), True) > 0
    err = (im * 0.45).astype(np.uint8)
    err[wrong] = (255, 40, 40)
    sep = np.full((panel, 4, 3), 128, np.uint8)
    return np.concatenate([im, sep, lab, sep, pr, sep, err], axis=1)


def legend(class_names) -> str:
    cols = ["black", "red", "green", "yellow", "blue", "orange", "purple", "cyan", "magenta", "lime", "pink", "teal",
            "lavender", "brown", "beige", "maroon", "mint", "olive", "apricot", "navy", "grey"]
    return ", ".join(f"{n} = {cols[k % len(cols)]}" for k, n in enumerate(class_names)) + ", ignored = white"


def output_head(model):
    """(name, module) of the network's output layer: the layer patch_head replaced (multi-class base models), else the
    last Conv2d in module order."""
    import torch.nn as nn
    name = getattr(model, "_patched_head", None)
    if name:
        try:
            return name, model.get_submodule(name)
        except Exception:
            pass
    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    return convs[-1] if convs else (None, None)


def probe_images(exp_cfg: dict, n: int = 4):
    """The first n validation images (normalised): a fixed, deterministic probe used when planting faults.
    Packed data: n evenly spaced validation tiles."""
    import numpy as np
    import torch
    from pipeline.data import load_image, normalize, read_pairs
    D, P = exp_cfg["data"], exp_cfg["protocol"]
    if D.get("format") == "packed":
        X = np.load(os.path.join(D["data_root"], "val_img.npy"), mmap_mode="r")
        return torch.from_numpy(np.stack([normalize(np.asarray(X[i])).transpose(2, 0, 1) for i in spaced(len(X), n)]))
    pairs = read_pairs(D["data_root"], D["val_list"], n)
    return torch.from_numpy(np.stack([normalize(load_image(ip, P["image_size"])).transpose(2, 0, 1) for ip, _ in pairs]))


def efficiency(model, size: int = 448) -> dict:
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    out = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    try:
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            model(torch.randn(1, 3, size, size))
        out["gflops"] = float(fc.get_total_flops()) / 2e9
    except Exception as e:  # pragma: no cover
        out["gflops"] = None
        out["flops_error"] = str(e)[:200]
    return out


def _r(x, d=4):
    return float(round(float(x), d))


def layer_table(model) -> list[dict]:
    """One row per module that owns parameters or buffers: type, shapes, and summary statistics."""
    import torch
    rows = []
    for name, mod in model.named_modules():
        own = list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False))
        if not own:
            continue
        row = {"module": name or "(root)", "type": type(mod).__name__}
        for pname, t in own:
            if not torch.is_tensor(t) or t.numel() == 0 or not t.is_floating_point():
                continue
            t = t.detach().float()
            row[pname] = {"shape": list(t.shape), "mean": _r(t.mean()), "std": _r(t.std()) if t.numel() > 1 else 0.0,
                          "absmax": _r(t.abs().max()), "zero_frac": _r((t == 0).float().mean(), 3)}
        rows.append(row)
    return rows


def param_detail(model, module: str) -> dict:
    """Detailed statistics of one module: per-output-channel norms for weights, BN statistics, etc."""
    import torch
    mods = dict(model.named_modules())
    if module not in mods:
        return {"error": f"no module '{module}'"}
    mod, out = mods[module], {"module": module, "type": type(mods[module]).__name__, "repr": repr(mods[module])[:400]}
    for pname, t in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
        if not torch.is_tensor(t) or not t.is_floating_point() or t.numel() == 0:
            continue
        t = t.detach().float()
        d = {"shape": list(t.shape), "mean": _r(t.mean()), "std": _r(t.std()) if t.numel() > 1 else 0.0,
             "min": _r(t.min()), "max": _r(t.max()), "zero_frac": _r((t == 0).float().mean(), 3),
             "nan_or_inf": int((~torch.isfinite(t)).sum())}
        if t.dim() >= 2:  # per output channel norm
            n = t.flatten(1).norm(dim=1)
            q = torch.quantile(n, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
            d["out_channel_norm_quantiles"] = [_r(x) for x in q]
            d["dead_out_channels"] = int((n == 0).sum())
        elif t.dim() == 1 and t.numel() <= 64:
            d["values"] = [_r(x) for x in t]
        out[pname] = d
    return out


def read_values(model, module: str, param: str, start: int = 0, count: int = 256) -> dict:
    """Raw numbers of one tensor (flattened), at most 1024 at a time."""
    mods = dict(model.named_modules())
    if module not in mods:
        return {"error": f"no module '{module}'"}
    t = dict(list(mods[module].named_parameters(recurse=False)) + list(mods[module].named_buffers(recurse=False))).get(param)
    if t is None:
        return {"error": f"no tensor '{param}' in '{module}'"}
    flat = t.detach().float().flatten()
    count = max(1, min(int(count), 1024))
    vals = flat[int(start): int(start) + count]
    return {"module": module, "param": param, "shape": list(t.shape), "start": int(start),
            "values": [round(float(v), 5) for v in vals]}


def activation_stats(model, scorer: "Scorer", n_images: int = 8) -> list[dict]:
    """Forward a few validation images and summarise every leaf module's output (no gradients)."""
    import torch
    stats, hooks = [], []

    def hook(name):
        def f(_, __, out):
            if torch.is_tensor(out) and out.is_floating_point():
                o = out.detach().float()
                stats.append({"module": name, "shape": list(o.shape[1:]), "mean": _r(o.mean()), "std": _r(o.std()),
                              "zero_frac": _r((o == 0).float().mean(), 3), "absmax": _r(o.abs().max()),
                              "nan_or_inf": int((~torch.isfinite(o)).sum())})
        return f
    for name, mod in model.named_modules():
        if name and not list(mod.children()):
            hooks.append(mod.register_forward_hook(hook(name)))
    try:
        xs = next(scorer.loader(batch_size=min(n_images, len(scorer.pairs))))[0]   # cached (and shifted) images
        with torch.no_grad():
            model(xs)
    finally:
        for h in hooks:
            h.remove()
    return stats


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1, default=str)


def summary_quantiles(xs) -> dict:
    a = np.asarray(xs, dtype=float)
    q = lambda p: round(float(np.percentile(a, p)), 1)
    return {"mean": round(float(a.mean()), 2), "p10": q(10), "median": q(50), "p90": q(90),
            "below_20": int((a < 20).sum()), "n": int(a.size)}
