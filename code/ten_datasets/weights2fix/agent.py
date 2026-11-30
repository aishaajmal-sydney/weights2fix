"""Weights2Fix agent: a Claude agent that inspects and edits a trained network's weights (no gradient training),
with a fixed budget of model evaluations, then submits one version with an explanation.

State = the starting model (the trained checkpoint, plus the planted fault for task 1) and an ordered list of edit
scripts. A version is "starting model + the first k edits"; any version can be rebuilt exactly by replaying.
"""
from __future__ import annotations

import json
import os
import time

from agents.llm import ClaudeAgent, Tool

from . import core, edits, sandbox

S = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
STR, INT = {"type": "string"}, {"type": "integer"}

TASK_TEXT = {
    "repair": ("TASK: REPAIR. This {net} was delivered with validation mDS {healthy:.2f}. Its "
               "stored weights have since been damaged, and it now scores {start:.2f}. Find what is wrong in the "
               "weights and repair it, so that it performs as delivered. You do not have the original weights."),
    "compress": ("TASK: COMPRESS. Make this {net} smaller and faster for an edge device while "
                 "keeping accuracy. Target: at most {target_gflops} GFLOPs (now {start_gflops:.2f}){params_text} with "
                 "the smallest possible loss of validation mDS (now {start:.2f}). Retraining is not available. A "
                 "submission that misses the target counts as a failure."),
    "improve": ("TASK: IMPROVE. This {net} is healthy and fully trained (validation mDS "
                "{start:.2f}). Improve its validation mDS by editing its weights. Retraining is not available."),
    "adapt": ("TASK: ADAPT TO NEW CONDITIONS. This {net} was trained on {source_text} "
              "(validation mDS {healthy:.2f} there). It is now deployed on {target_text}, where it scores {start:.2f}. "
              "Improve its mDS on these new images by editing its weights. The evaluations, error profiles and "
              "prediction views use labelled images of the new condition. Retraining is not available."),
    "improve_targeted": (
        "TASK: TARGETED IMPROVEMENT. This {net} is healthy and fully trained (validation mDS "
        "{start:.2f}). Improve it by editing its weights; retraining is not available. Work in rounds: (1) call "
        "error_profile (and view_predictions) to find ONE specific, recurring failure (for example {failure_examples}); "
        "(2) state which layers "
        "you believe cause it and why; (3) edit only those, evaluate, and keep the edit only if it helps; (4) "
        "re-profile and repeat for the next failure (at most 3 rounds). In your submission, name each failure you "
        "targeted, the layers you changed, and the measured effect."),
    "quantize": (
        "TASK: QUANTISATION REPAIR. This network ({healthy:.2f} validation mDS in full precision) will run on an edge "
        "device with {bits}-bit weights: EVERY Conv/Linear weight tensor is quantised per tensor, symmetric, round to "
        "nearest, with scale = max|W| / (2^({bits}-1) - 1); biases and normalisation layers stay in float. After this "
        "naive quantisation it scores {start:.2f}. You edit the FLOAT weights; every evaluation, activation_stats and "
        "view_predictions reports the QUANTISED network, and the quantised version of what you submit is what counts. "
        "Make the quantised network perform as close to full precision as possible."),
}

SYSTEM = """You are an expert in neural networks working directly in WEIGHT SPACE. You can read a trained
network's weights and activations and change them with Python code, but you cannot train it: gradients, optimisers
and training mode are blocked. Think like an engineer diagnosing a machine: form a hypothesis from the evidence,
test it with an edit, keep it only if it helps.

{task}

THE MODEL
{model_text}
Architecture source code:
```python
{code}
```

TOOLS AND BUDGET
- list_layers / layer_detail / read_weights: inspect weights (free).
- activation_stats: forward a few validation images and summarise every layer's output (costs 1 evaluation).
- run_edit(code): Python that changes `model` in place (also usable for analysis with print). Allowed: torch, nn,
  F, math, np. Each successful edit that changes weights creates a new version. You may read and change weights
  here, but you may NOT run the network or any of its layers on any input (real or synthetic), and you may not
  re-implement its forward computation to do so: the network is run only through the tools below that cost
  evaluations.
- evaluate: validation mDS, {eval_extra}precision, recall, per-image spread, params and GFLOPs of the current
  version (costs 1 evaluation).
- view_predictions: overlays of predictions on validation images (costs 1 evaluation).
{prune_line}{profile_line}- revert(version): go back to an earlier version (free). Version 0 = the model you were given.
- submit(version, explanation): your final answer. Explain what you found and changed.
You have {budget} evaluations in total. Work step by step and submit before the budget runs out."""


BINARY_TEXT = {
    "net": "crack-segmentation network", "source_text": "clean CRACK500 images",
    "failure_examples": "missed thin cracks, false-alarm blobs on joints or texture, thick or blurry crack boundaries",
    "model_text": ("Input: an RGB image (448x448, ImageNet-normalised). Output: crack logits [1,1,448,448]; a pixel is "
                   "a crack where\nsigmoid(logit) >= 0.5. Metric: mDS = mean per-image Dice score (%) on the "
                   "validation images."),
    "eval_extra": "", "profile_text": ("thin vs thick crack recall, missed cracks, false-alarm blobs,\n  boundary "
                                       "errors, worst images")}


def multiclass_text(dataset_desc: str, class_names: list, size: int) -> dict:
    C = len(class_names)
    return {
        "net": f"segmentation network for {dataset_desc}", "source_text": "clean images from its training dataset",
        "failure_examples": ("one class often predicted as another, a rare class that is missed, false alarms of a "
                             "class in images where it does not occur, errors along class boundaries"),
        "model_text": (f"Input: an RGB image ({size}x{size}, ImageNet-normalised). Output: logits [1,{C},{size},{size}],"
                       f" one channel per class; each pixel gets the class with the largest logit (argmax).\n"
                       f"Classes (channel: name): " + ", ".join(f"{k}: {n}" for k, n in enumerate(class_names)) +
                       ".\nMetric: mDS = per-image mean Dice (%) over the classes present in that image's label or "
                       "prediction, averaged over the validation images (pixels labelled 255 are ignored); mIoU "
                       "(dataset-level mean IoU over classes) is also reported."),
        "eval_extra": "mIoU, per-class IoU, ",
        "profile_text": ("per-class recall, precision and IoU, the most common confusions between classes,\n  false "
                         "alarms of absent classes, missed classes, boundary errors, worst images")}


def _attr_sig(model):
    return tuple(sorted((n, tuple(sorted(k for k in vars(m) if not k.startswith('_'))))
                        for n, m in model.named_modules()))


class Session:
    def __init__(self, task, base_fn, scorer, out_dir, llm_cfg, client, model_code, budget=50, info=None,
                 allow_pruning_lib=False, ledger=None, max_turns=30, max_sessions=8, deploy=None, recal_fn=None):
        self.recal_fn = recal_fn                   # adapt (option A): re-estimates normalisation statistics on target images
        self.task, self.base_fn, self.scorer, self.out = task, base_fn, scorer, out_dir
        self.deploy = deploy                       # e.g. quantisation: what is scored is deploy(model)
        self.budget, self.used, self.allow_tp = budget, 0, allow_pruning_lib
        self.edits, self.log, self.submitted, self.best = [], [], None, None
        self.info = info or {}
        self.model = base_fn()
        self.ledger = ledger
        os.makedirs(out_dir, exist_ok=True)
        self.texts = {**BINARY_TEXT, **{k: v for k, v in self.info.items() if k in BINARY_TEXT}}
        task_text = TASK_TEXT[task].format(**{**self.info, **self.texts})
        if self.info.get("start_note"):
            task_text += " " + self.info["start_note"]
        prune_line = ("- prune_channels(module, channels): remove output channels of one Conv2d; our code adjusts every "
                      "layer that\n  depends on them (next convs, norms, residual partners) and reports the new size. "
                      "This is the only way\n  to change the network's structure. Free; creates a new version.\n"
                      "- prune_ratio(ratios): {module: fraction} - for each Conv2d, remove that fraction of its output "
                      "channels with the\n  smallest L1 weight norm (one version per layer). Free. If a removal "
                      "breaks a constraint (e.g. GroupNorm\n  groups), that call is undone and the layer is named.\n"
                      if allow_pruning_lib else "")
        profile_line = (f"- error_profile: where the current version fails ({self.texts['profile_text']}) on the "
                        "validation images (costs 1\n  evaluation).\n" if task.startswith("improve") or task == "adapt"
                        else "")
        if recal_fn is not None:
            profile_line += ("- recalibrate_normalisation(layers): re-estimate the running mean and variance of the "
                             "BatchNorm layers from\n  200 unlabelled training images of the new condition (all "
                             "BatchNorm layers, or only the named ones); the\n  weights are not changed. Creates a new "
                             "version (costs 1 evaluation).\n")
        system = SYSTEM.format(task=task_text, code=model_code[:12000], budget=budget, prune_line=prune_line,
                               profile_line=profile_line, model_text=self.texts["model_text"],
                               eval_extra=self.texts["eval_extra"])
        ctx = type("Ctx", (), {})()
        ctx.workspace, ctx.ledger, ctx.client = out_dir, ledger, client
        self.agent = ClaudeAgent("surgeon", system, self._tools(), ctx, llm_cfg, client=client, max_turns=max_turns)
        self.max_sessions = max_sessions

    # ------------------------------------------------------------------ state
    def _scored(self):
        m = self.deploy(self.model) if self.deploy else self.model
        m._w2f_recipe = {"edits": list(self.edits)}      # lets a remote evaluation server rebuild the structure
        return m

    def _rebuild(self, k, edit_list=None):
        m = self.base_fn()
        for e in (self.edits if edit_list is None else edit_list)[:k]:
            r = edits.replay(m, e, self.scorer.size)
            if not r["ok"]:
                raise RuntimeError(f"replay failed: {r['error']}")
        return m

    def _meets_target(self, eff) -> bool:
        """Compression: does this version meet the size target? (Other tasks: always True.)"""
        if self.task != "compress":
            return True
        tg, tp = self.info.get("target_gflops"), self.info.get("target_params_m")
        return bool(eff.get("gflops") is not None and (tg is None or eff["gflops"] <= tg + 1e-9) and
                    (tp is None or eff.get("params_m", 1e9) <= tp + 1e-9))

    def rebuild_submission(self, sub):
        """Rebuild the submitted model from the edits saved AT SUBMISSION (not the later edit list). If that cannot be
        replayed, fall back to the best evaluated version, then to the unedited model, and say so."""
        tries = [("submitted", sub.get("edits", self.edits[:sub["version"]]))]
        if getattr(self, "best_edits", None) is not None:
            tries.append(("best evaluated version", self.best_edits))
        tries.append(("unedited model (no replayable edits)", []))
        errs = []
        for label, el in tries:
            try:
                m = self._rebuild(len(el), el)
                m._w2f_recipe = {"edits": list(el)}
                if errs:                                   # keep test scoring consistent with what was scored here
                    core.save_json(os.path.join(self.out, "submission_original.json"), sub)
                    core.save_json(os.path.join(self.out, "submission.json"),
                                   {**sub, "version": len(el), "edits": list(el), "fallback": label})
                return m, (None if not errs else f"used {label}; " + " | ".join(errs))
            except RuntimeError as e:
                errs.append(f"{label}: {str(e)[:200]}")
        raise RuntimeError(" | ".join(errs))

    def _record(self, kind, **kw):
        e = dict(kind=kind, t=time.time(), version=len(self.edits), used=self.used, **kw)
        self.log.append(e)
        with open(os.path.join(self.out, "log.jsonl"), "a") as f:
            f.write(json.dumps(e, default=str) + "\n")

    def _charge(self):
        if self.used >= self.budget:
            return False
        self.used += 1
        return True

    # ------------------------------------------------------------------ tools
    def _tools(self):
        J = lambda x: json.dumps(x, indent=1, default=str)

        def list_layers(ctx, agent):
            return J(core.layer_table(self.model))

        def layer_detail(ctx, agent, module):
            return J(core.param_detail(self.model, module))

        def read_weights(ctx, agent, module, param="weight", start=0, count=256):
            return J(core.read_values(self.model, module, param, start, count))

        def activation_stats(ctx, agent, n_images=8):
            if not self._charge():
                return "evaluation budget used up; submit now"
            s = core.activation_stats(self._scored(), self.scorer, n_images)
            self._record("activation_stats")
            return J(s) + f"\n(evaluations used {self.used}/{self.budget})"

        def run_edit(ctx, agent, code, note=""):
            before = core.weights_hash(self.model)
            attrs0 = _attr_sig(self.model)                 # values stored on the model count as edits
            r = sandbox.run(code, self.model)
            if not r["ok"]:
                self.model = self._rebuild(len(self.edits))           # undo partial changes
                self._record("edit_failed", note=note, code=code, error=r["error"])
                return f"EDIT FAILED (model unchanged, still version {len(self.edits)}): {r['error']}\n{r['output']}"
            if core.weights_hash(self.model) == before and _attr_sig(self.model) == attrs0:      # names, shapes and values unchanged
                self._record("analysis", note=note, code=code)
                return f"(no weights changed; still version {len(self.edits)})\n{r['output']}"
            self.edits.append(code)
            self._record("edit", note=note, code=code)
            return f"OK: now version {len(self.edits)}.\n{r['output']}"

        def prune_channels(ctx, agent, module, channels, note=""):
            e = {"op": "prune", "module": module, "channels": [int(c) for c in channels]}
            r = edits.apply_prune(self.model, module, channels, self.scorer.size)
            if not r["ok"]:
                self.model = self._rebuild(len(self.edits))
                self._record("edit_failed", note=note, code=e, error=r["error"])
                return f"PRUNE FAILED (model unchanged, still version {len(self.edits)}): {r['error']}"
            self.edits.append(e)
            eff = core.efficiency(self.model, self.scorer.size)
            self._record("edit", note=note, code=e, efficiency=eff)
            return (f"OK: now version {len(self.edits)}. {r['output']}\nnow {eff.get('params_m', 0):.3f} M parameters, "
                    f"{(eff.get('gflops') or 0):.3f} GFLOPs")

        def prune_ratio(ctx, agent, ratios, note=""):
            import torch.nn as nn
            v0, done = len(self.edits), []
            for mod, frac in dict(ratios).items():
                m = dict(self.model.named_modules()).get(mod)
                if not isinstance(m, nn.Conv2d):
                    msg = f"'{mod}' is not a Conv2d"
                else:
                    n = m.out_channels
                    k = min(max(int(round(float(frac) * n)), 0), n - 1)
                    if k == 0:
                        continue
                    idx = m.weight.detach().flatten(1).abs().sum(1).argsort()[:k].tolist()
                    e = {"op": "prune", "module": mod, "channels": [int(c) for c in idx]}
                    r = edits.apply_prune(self.model, mod, idx, self.scorer.size)
                    if r["ok"]:
                        self.edits.append(e)
                        self._record("edit", note=note or f"prune_ratio {mod} {frac}", code=e)
                        done.append(f"{mod}: -{k}/{n}")
                        continue
                    msg = r["error"]
                self.edits = self.edits[:v0]                       # undo this whole call
                self.model = self._rebuild(v0)
                self._record("edit_failed", note=note, code={"op": "prune_ratio", "ratios": ratios}, error=msg)
                return f"PRUNE_RATIO FAILED at {mod}: {msg}. Undone; still version {v0}."
            eff = core.efficiency(self.model, self.scorer.size)
            return (f"OK: now version {len(self.edits)}. Removed {', '.join(done) or 'nothing'}.\nnow "
                    f"{eff.get('params_m', 0):.3f} M parameters, {(eff.get('gflops') or 0):.3f} GFLOPs")

        def error_profile(ctx, agent):
            if not self._charge():
                return "evaluation budget used up; submit now"
            p = core.error_profile(self._scored(), self.scorer)
            p["version"] = len(self.edits)
            self._record("error_profile", result={k: v for k, v in p.items() if k != "worst_images"})
            if self.best is None or p["val_mds"] > self.best["val_mds"]:
                self.best = {"version": len(self.edits), "val_mds": p["val_mds"]}
                self.best_edits = list(self.edits)
            return J(p) + f"\n(evaluations used {self.used}/{self.budget})"

        def evaluate(ctx, agent):
            if not self._charge():
                return "evaluation budget used up; submit now"
            res = self.scorer.score(self._scored())
            eff = core.efficiency(self.model, self.scorer.size)
            out = {"version": len(self.edits), "val_mds": round(res["mds"], 2), "val_miou": round(res["miou"], 2),
                   "precision": round(res["precision"], 2), "recall": round(res["recall"], 2),
                   "per_image_dice": core.summary_quantiles(res["per_image_dice"]), **{k: round(v, 3) if isinstance(
                       v, float) else v for k, v in eff.items()}}
            if getattr(self.scorer, "packed", False):
                out["per_class_iou"] = res.get("per_class_iou")
            if self.task == "compress":
                out["target_met"] = self._meets_target(eff)
            self._record("evaluate", result=out)
            if self._meets_target(eff) and (self.best is None or out["val_mds"] > self.best["val_mds"]):
                self.best = out                           # compression: only versions that meet the target count
                self.best_edits = list(self.edits)        # the actual edits, not only the version number
            return J(out) + f"\n(evaluations used {self.used}/{self.budget})"

        def view_predictions(ctx, agent, which="worst", n=3):
            if not self._charge():
                return "evaluation budget used up; submit now"
            import numpy as np
            from agents.evidence import _overlay, _png_block
            from pipeline.data import load_image, load_mask
            res = self.scorer.score(self._scored(), keep_preds=True)
            d = np.array(res["per_image_dice"])
            order = list(np.argsort(d)) if which == "worst" else list(np.linspace(0, len(d) - 1, int(n)).astype(int))
            if getattr(self.scorer, "packed", False):
                blocks = [{"type": "text", "text": f"version {len(self.edits)}: image | label | prediction | errors "
                                                   f"(red = wrong pixel). Colours: {core.legend(self.scorer.class_names)}"}]
                for i in order[:max(1, min(int(n), 4))]:
                    i = int(i)
                    blocks.append({"type": "text", "text": f"{self.scorer.names[i]}: Dice {d[i]:.1f}"})
                    blocks.append(_png_block(core.overlay_mc(self.scorer.image(i), self.scorer.label(i),
                                                             res["preds"][i])))
                self._record("view_predictions")
                return blocks
            blocks = [{"type": "text", "text": f"version {len(self.edits)}: image | label | prediction (green correct, "
                                               f"red false alarm, blue missed)"}]
            size = self.scorer.size
            for i in order[:max(1, min(int(n), 4))]:
                ip, mp = self.scorer.pairs[int(i)]
                pred = np.unpackbits(res["packed_preds"][int(i)])[:size * size].reshape(size, size)
                blocks.append({"type": "text", "text": f"{self.scorer.names[int(i)]}: Dice {d[int(i)]:.1f}"})
                img = self.scorer._x[int(i)] if getattr(self.scorer, "_x", None) is not None else load_image(ip, size)
                lab = self.scorer._y[int(i)] if getattr(self.scorer, "_y", None) is not None else load_mask(mp, size)
                blocks.append(_png_block(_overlay(img, lab, pred)))
            self._record("view_predictions")
            return blocks

        def recalibrate_normalisation(ctx, agent, layers=None, note=""):
            import torch.nn as nn
            if self.recal_fn is None:
                return "not available"
            if not self._charge():
                return "evaluation budget used up; submit now"
            bns = [n for n, m in self.model.named_modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))
                   and m.running_var is not None]
            if not bns:
                return "the network has no BatchNorm layers with running statistics; nothing to recalibrate"
            sel = bns if not layers else [n for n in layers if n in bns]
            if layers and not sel:
                return f"none of {list(layers)[:10]} is a BatchNorm layer with running statistics; available: {bns[:40]}"
            mods = dict(self.model.named_modules())
            momentum = {n: mods[n].momentum for n in bns}
            keep = {n: (mods[n].running_mean.clone(), mods[n].running_var.clone()) for n in bns if n not in sel}
            try:
                info = self.recal_fn(self.model)
                for n, (mu, var) in keep.items():                  # layers not chosen keep their statistics
                    mods[n].running_mean.copy_(mu)
                    mods[n].running_var.copy_(var)
                for n in bns:                                      # (momentum matters only in training)
                    mods[n].momentum = momentum[n]
                self.model.eval()
                path = os.path.abspath(os.path.join(self.out, f"recal_v{len(self.edits) + 1}.pt"))
                edits.save_buffers(self.model, path, sel)
            except Exception as e:
                self.model = self._rebuild(len(self.edits))
                self._record("edit_failed", note=note, code="recalibrate_normalisation", error=str(e))
                return f"RECALIBRATION FAILED (model unchanged, still version {len(self.edits)}): {e}"
            e = {"op": "load_buffers", "file": path, "layers": len(sel)}
            self.edits.append(e)
            self._record("edit", note=note, code=e, recal=info)
            return (f"OK: now version {len(self.edits)}. Re-estimated the statistics of {len(sel)} BatchNorm layers "
                    f"from {info.get('images')} images of the new condition. (evaluations used {self.used}/{self.budget})")

        def revert(ctx, agent, version):
            req = int(version)
            if req < 0 or req > len(self.edits):           # never silently change the requested version (Nov 2026)
                self._record("revert_refused", requested=req, existing=len(self.edits))
                return (f"REFUSED: version {req} does not exist; versions 0..{len(self.edits)} exist now "
                        f"(a revert discards all later versions).")
            v = req
            dropped = len(self.edits) - v
            self.edits = self.edits[:v]
            self.model = self._rebuild(v)
            self._record("revert", requested=req)
            return (f"now at version {v}" + (f"; versions {v + 1}..{v + dropped} were discarded and no longer exist"
                                              if dropped else ""))

        def submit(ctx, agent, version, explanation):
            req = int(version)
            if req < 0 or req > len(self.edits):           # never silently submit a different version (Nov 2026)
                self._record("submit_refused", version=req, error=f"version {req} does not exist")
                return (f"SUBMIT REFUSED: version {req} does not exist; versions 0..{len(self.edits)} exist now "
                        f"(a revert discards all later versions). Rebuild the version you want, evaluate it, and "
                        f"submit it by its current number.")
            v = req
            try:                                           # the submission must be reproducible from its edits
                m = self._rebuild(v)
            except RuntimeError as e:
                self._record("submit_refused", version=v, error=str(e)[:500])
                return (f"SUBMIT REFUSED: version {v} cannot be reproduced from its edits ({str(e)[:300]}). "
                        f"Revert to an earlier version and rebuild it, or submit another version.")
            if self.task == "compress" and not self._meets_target(core.efficiency(m, self.scorer.size)):
                note = " WARNING: this version does NOT meet the size target, so it counts as a failure."
            else:
                note = ""
            self.submitted = {"version": v, "explanation": explanation, "edits": list(self.edits[:v])}
            core.save_json(os.path.join(self.out, "submission.json"), self.submitted)
            self._record("submit", explanation=explanation[:3000])
            return f"submitted version {v}.{note}"

        return [
            Tool("list_layers", "All layers with parameter shapes and summary statistics.", S({}), list_layers),
            Tool("layer_detail", "Detailed statistics of one layer (per-channel norms, BatchNorm statistics, values).",
                 S({"module": STR}, ["module"]), layer_detail),
            Tool("read_weights", "Raw numbers of one tensor (flattened, up to 1024).",
                 S({"module": STR, "param": STR, "start": INT, "count": INT}, ["module"]), read_weights),
            Tool("activation_stats", "Every layer's output statistics on a few validation images (1 evaluation).",
                 S({"n_images": INT}), activation_stats),
            Tool("run_edit", "Run Python that inspects or changes `model` in place (no gradients).",
                 S({"code": STR, "note": STR}, ["code"]), run_edit),
            Tool("evaluate", "Validation mDS etc. of the current version (1 evaluation).", S({}), evaluate),
            Tool("view_predictions", "Prediction overlays on validation images: which='worst' or 'spread' (1 evaluation).",
                 S({"which": {"type": "string", "enum": ["worst", "spread"]}, "n": INT}), view_predictions),
            *([Tool("prune_channels", "Remove output channels of one Conv2d (dependent layers are adjusted).",
                    S({"module": STR, "channels": {"type": "array", "items": INT}, "note": STR}, ["module", "channels"]),
                    prune_channels)] if self.allow_tp else []),
            *([Tool("prune_ratio", "Remove a fraction of each named Conv2d's lowest-L1 output channels.",
                    S({"ratios": {"type": "object", "additionalProperties": {"type": "number"}}, "note": STR},
                      ["ratios"]), prune_ratio)] if self.allow_tp else []),
            *([Tool("error_profile", "Where the current version fails on the validation images (1 evaluation).",
                    S({}), error_profile)] if self.task.startswith("improve") or self.task == "adapt" else []),
            *([Tool("recalibrate_normalisation", "Re-estimate BatchNorm running statistics from 200 unlabelled images "
                    "of the new condition (all BatchNorm layers, or only those named). New version (1 evaluation).",
                    S({"layers": {"type": "array", "items": STR}, "note": STR}), recalibrate_normalisation)]
              if self.recal_fn is not None else []),
            Tool("revert", "Return to an earlier version (0 = as given).", S({"version": INT}, ["version"]), revert),
            Tool("submit", "Submit one version as your final answer, with your explanation.",
                 S({"version": INT, "explanation": STR}, ["version", "explanation"]), submit),
        ]

    # ------------------------------------------------------------------ loop
    def run(self):
        msg = "Start. Inspect the model, form hypotheses, edit, evaluate, and submit."
        for s in range(self.max_sessions):
            self.agent.run(msg)
            if self.submitted or self.used >= self.budget or (self.ledger and self.ledger.tokens_exhausted()):
                break
            msg = (f"Continue (session {s + 2}). You are at version {len(self.edits)}; evaluations used "
                   f"{self.used}/{self.budget}; best validation so far: {self.best}. Submit when you are done.")
        if not self.submitted:
            if getattr(self, "best_edits", None) is not None:   # restore the best evaluated edit history
                self.edits = list(self.best_edits)
                self.model = self._rebuild(len(self.edits))
            v = len(self.edits) if getattr(self, "best_edits", None) is not None else \
                (self.best or {}).get("version", len(self.edits))
            self.submitted = {"version": v, "explanation": "(no explicit submission: best evaluated version)",
                              "edits": self.edits[:v], "auto": True}
            core.save_json(os.path.join(self.out, "submission.json"), self.submitted)
        return self.submitted
