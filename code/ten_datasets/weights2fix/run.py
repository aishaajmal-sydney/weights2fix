"""Run one Weights2Fix experiment (agent or non-LLM baseline) on one trained Brief2Model checkpoint.

  # task 1 (repair): plant a fault, let the agent repair it  (persistent session: needs internet for Claude)
  python -m weights2fix.run --run_dir results/trials/single_v3_edge_t02/runs/run_018 \
      --task repair --fault zero_layer --seed 0 --budget 50 --out results/w2f/pilot_zero_s0
  # the same setup with a non-LLM baseline instead of the agent (no API)
  python -m weights2fix.run ... --baseline bn_recalibration      (or norm_outlier_reset, none)
  # compress / improve
  python -m weights2fix.run --run_dir ... --task compress --target_gflops 0.3 --out ...
  python -m weights2fix.run --run_dir ... --task improve --out ...
  # round 2
  python -m weights2fix.run --run_dir ... --task quantize --bits 4 --out ...          [--baseline quant_mse_clip]
  python -m weights2fix.run --run_dir ... --task improve_targeted --val_split half --out ...   [--baseline threshold_tune]
  python -m weights2fix.run --run_dir ... --task compress --target_gflops 8 --target_params_m 5 --search_subset 100

Writes <out>/setup.json (hidden from the agent: fault spec, healthy and starting scores), log.jsonl, transcripts/,
submission.json and result.json (validation only). The hidden test set is scored separately: weights2fix.test_eval.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weights2fix import baselines, core, faults  # noqa: E402


def make_base_fn(run_dir, fault, seed, probe=None, bias=None):
    """bias: per-class output offsets from a logit_bias_tune result (improve, option 'start from logit-bias tuning'),
    added after loading so that v0 is the bias-tuned network; the replay and the test rebuild it the same way."""
    def base_fn():
        m, _ = core.load_run(run_dir)
        if fault:
            faults.plant(m, fault, seed, probe)
        if bias is not None:
            baselines.apply_logit_bias(m, bias)
        return m
    return base_fn


def model_file_name(cfg):
    m = cfg["model"]
    return m.get("file") or f"smp:{m.get('arch')}/{m.get('encoder')}"


def model_source(cfg, run_dir, model):
    """The model's code for the agent: the Brief2Model file, or (library models such as smp) a description plus the
    module tree."""
    m = cfg["model"]
    if m.get("file"):
        p = os.path.join(run_dir, os.path.basename(m["file"]))
        if os.path.exists(p):
            return open(p).read()
    return (f"# Library model (segmentation_models_pytorch): arch={m.get('arch')}, encoder={m.get('encoder')}, "
            f"kwargs={m.get('kwargs', {})}\n# No source file; the module tree follows.\n" + str(model))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--task", choices=["repair", "compress", "improve", "improve_targeted", "quantize", "adapt"], required=True)
    ap.add_argument("--fault", choices=faults.TYPES, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target_gflops", type=float, default=None)
    ap.add_argument("--target_ratio", type=float, default=None, help="compress: target = ratio x current GFLOPs")
    ap.add_argument("--budget", type=int, default=50, help="model evaluations (forward passes over validation)")
    ap.add_argument("--baseline", default=None, help="none | bn_recalibration | norm_outlier_reset | magnitude_prune "
                    "| magprune_bnrecal | quant_mse_clip | threshold_tune | logit_bias_tune (multi-class) | random_search")
    ap.add_argument("--dataset_desc", default=None, help="multi-class: short description of the dataset for the agent")
    ap.add_argument("--exp", default="configs/experiment.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--token_cap", type=int, default=6_000_000)
    ap.add_argument("--val_limit", type=int, default=None, help="debug: score on fewer validation images")
    ap.add_argument("--mock", action="store_true", help="scripted mock client (offline test)")
    ap.add_argument("--allow_no_effect", action="store_true", help="run even if the fault does not lower val mDS")
    ap.add_argument("--bits", type=int, default=4, help="quantize: weight bits")
    ap.add_argument("--target_params_m", type=float, default=None, help="compress: also at most this many M params")
    ap.add_argument("--val_split", choices=["all", "half"], default="all",
                    help="half: the agent searches on even validation images; odd ones are a hidden check set")
    ap.add_argument("--search_subset", type=int, default=None,
                    help="agent searches on N evenly spaced validation images (speed); results use all of them")
    ap.add_argument("--shift", choices=sorted(core.SHIFTS), default=None,
                    help="adapt: image-condition change applied to the target images")
    ap.add_argument("--data", default=None, help="adapt: YAML with another dataset's data section (new dataset)")
    ap.add_argument("--recal_tool", action="store_true",
                    help="adapt: give the agent the recalibrate_normalisation tool (same images as the baseline)")
    ap.add_argument("--start_from_bias", default=None,
                    help="improve: result.json of a logit_bias_tune run; the agent starts from that bias-tuned network")
    a = ap.parse_args()
    if a.task == "adapt" and not (a.shift or a.data):
        raise SystemExit("--task adapt needs --shift and/or --data")
    if a.task == "repair" and not a.fault:
        raise SystemExit("--task repair needs --fault")
    if a.task == "compress" and a.target_gflops is None and a.target_ratio is None:
        raise SystemExit("--task compress needs --target_gflops or --target_ratio")
    torch = core.torch_setup()
    exp = yaml.safe_load(open(a.exp))
    exp["_path"] = os.path.abspath(a.exp)
    core.REMOTE_RUN_DIR = os.path.abspath(a.run_dir)      # used only when a GPU evaluation server is running
    os.makedirs(a.out, exist_ok=True)
    packed = (exp.get("data") or {}).get("format") == "packed"
    if packed and a.val_limit is None:
        a.val_limit = int(os.environ.get("W2F_VAL_TILES", 200))     # evenly spaced validation tiles (CPU time)
    scorer = core.Scorer(exp, "val", a.val_limit)
    t0 = time.time()
    deploy = (lambda m: core.quantized_copy(m, a.bits)) if a.task == "quantize" else (lambda m: m)
    if a.task == "quantize" and a.fault:
        raise SystemExit("--task quantize takes no --fault")

    healthy, cfg = core.load_run(a.run_dir)
    h = scorer.score(healthy)
    source_val = None
    if a.task == "adapt":                      # the agent works on the target condition from here on
        source_val = h["mds"]
        scorer = core.target_scorer(exp, "val", a.data, a.shift, a.val_limit)
        h = scorer.score(healthy)
    probe = core.probe_images(exp)
    start_bias = None
    if a.start_from_bias:
        if not a.task.startswith("improve"):
            raise SystemExit("--start_from_bias is for the improve tasks")
        start_bias = [float(x) for x in json.load(open(a.start_from_bias))["info"]["biases"]]
    base_fn = make_base_fn(a.run_dir, a.fault, a.seed, probe, start_bias)
    start_model = base_fn()
    spec = faults.plant(core.load_run(a.run_dir)[0], a.fault, a.seed, probe) if a.fault else None
    s = scorer.score(deploy(start_model))
    eff = core.efficiency(start_model, scorer.size)
    if a.task == "compress" and a.target_gflops is None:
        a.target_gflops = round(a.target_ratio * eff["gflops"], 3)
    n = len(scorer.pairs)
    split = None
    if a.val_split == "half":
        split = (list(range(0, n, 2)), list(range(1, n, 2)))            # (agent's search images, hidden check)
        search = core.subset_scorer(scorer, split[0])
    elif a.search_subset and a.search_subset < n:
        search = core.subset_scorer(scorer, sorted(set(int(round(x)) for x in
                                                       __import__("numpy").linspace(0, n - 1, a.search_subset))))
    else:
        search = scorer
    setup = {"run_dir": a.run_dir, "task": a.task, "fault": spec, "seed": a.seed, "budget": a.budget,
             "healthy_val_mds": h["mds"], "start_val_mds": s["mds"], "start_efficiency": eff,
             "target_gflops": a.target_gflops, "target_params_m": a.target_params_m, "bits": a.bits
             if a.task == "quantize" else None, "val_split": a.val_split, "search_images": len(search.pairs),
             "probe": "val4", "model_file": model_file_name(cfg), "baseline": a.baseline,
             "shift": a.shift, "data_config": a.data, "source_val_mds": source_val,
             "torch_threads": torch.get_num_threads(), "val_images": len(scorer.pairs),
             "cache_seconds": getattr(scorer, "cache_seconds", None), "seconds_per_evaluation": scorer.last_seconds,
             "healthy_val_miou": h.get("miou"), "start_val_miou": s.get("miou"), "exp": a.exp,
             "dataset": (exp.get("data") or {}).get("dataset"), "val_limit": a.val_limit,
             "dataset_desc": a.dataset_desc, "start_logit_bias": start_bias,
             "start_from": "logit_bias_tune" if start_bias is not None else None, "recal_tool": bool(a.recal_tool)}
    if split:
        setup["start_val_search_mds"] = core.subset_scorer(scorer, split[0]).score(deploy(start_model))["mds"]
        setup["start_val_check_mds"] = core.subset_scorer(scorer, split[1]).score(deploy(start_model))["mds"]
    core.save_json(os.path.join(a.out, "setup.json"), setup)
    print(json.dumps({k: setup[k] for k in ("task", "fault", "healthy_val_mds", "start_val_mds", "val_images",
                                            "torch_threads", "cache_seconds", "seconds_per_evaluation")}, default=str),
          flush=True)
    if a.task in ("repair", "quantize") and s["mds"] >= h["mds"] - 1.0 and not a.allow_no_effect:
        core.save_json(os.path.join(a.out, "result.json"), {"method": "skipped", "reason": "damage had no effect on "
                       "validation mDS (start within 1 of healthy)", **setup})
        print("SKIPPED: the damage did not lower validation mDS; no agent or baseline run", flush=True)
        return
    scored_with = scorer                                  # threshold_tune scores at its own threshold

    if a.baseline:
        m = base_fn()
        if a.baseline == "bn_recalibration":
            info = baselines.bn_recalibration(m, core.target_scorer(exp, "train", a.data, a.shift, 200)
                                              if a.task == "adapt" else core.Scorer(exp, "train", 200))
        elif a.baseline == "norm_outlier_reset":
            info = baselines.norm_outlier_reset(m)
        elif a.baseline == "magnitude_prune":
            info = baselines.magnitude_prune(m, a.target_gflops, scorer.size, a.target_params_m)
        elif a.baseline == "magprune_bnrecal":
            info = baselines.magnitude_prune(m, a.target_gflops, scorer.size, a.target_params_m)
            info["bn_recal"] = baselines.bn_recalibration(m, core.Scorer(exp, "train", 200))
        elif a.baseline == "quant_mse_clip":
            info = baselines.quant_mse_clip(m, a.bits)
        elif a.baseline == "threshold_tune":
            info = baselines.threshold_tune(m, search)
            scored_with = core.with_threshold(scorer, info["threshold"])
        elif a.baseline == "logit_bias_tune":
            info = baselines.logit_bias_tune(m, search)
        elif a.baseline == "random_search":
            # same evaluation budget and search images as the agent, no reasoning; on the GPU when the job has one
            dev = os.environ.get("W2F_SEARCH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
            m.to(dev)
            info = baselines.random_search(m, search, deploy, a.budget, a.seed)
            m.to("cpu")
            torch.save(m.state_dict(), os.path.join(a.out, "random_search_final.pt"))
        else:
            info = {"applied": False, "reason": "no change"}
        r = scored_with.score(deploy(m))
        result = {"method": f"baseline:{a.baseline}", "info": info, "val_mds": r["mds"], "val_miou": r["miou"],
                  "per_class_iou": r.get("per_class_iou"), "efficiency": core.efficiency(m, scorer.size), **setup}
    else:
        from agents.llm import make_client
        from pipeline.budget import Ledger
        llm = exp["llm"]
        client = None
        if a.mock and os.environ.get("W2F_MOCK_MC"):
            from weights2fix.selftest_mc import MockClientMC
            client = MockClientMC(a.task)
        elif a.mock and os.environ.get("W2F_MOCK2"):
            from weights2fix.selftest2 import MockClient2
            client = MockClient2(a.task)
        elif a.mock:
            from weights2fix.selftest import MockClient
            client = MockClient()
        else:
            client = make_client(llm)
        ledger = Ledger(os.path.join(a.out, "ledger.json"), 1, 1, 1, 0, a.token_cap, llm.get("price_per_mtok"))
        from weights2fix.agent import Session
        code = model_source(cfg, a.run_dir, start_model)
        info = {"healthy": source_val if a.task == "adapt" else h["mds"], "start": (setup.get("start_val_search_mds") or s["mds"]),
                "start_gflops": eff.get("gflops") or 0.0, "target_gflops": a.target_gflops, "bits": a.bits,
                "target_params_m": a.target_params_m,
                "target_text": (core.SHIFTS[a.shift] if a.shift else "")
                + (" of " if a.shift and a.data else "") + (f"images from another crack dataset "
                                                            f"({os.path.basename(a.data).replace('data_', '').replace('.yaml', '')})"
                                                            if a.data else ""),
                "params_text": (f" and at most {a.target_params_m} M parameters (now {eff['params_m']:.2f})"
                                if a.target_params_m else "")}
        if start_bias is not None:
            info["start_note"] = ("Its output-layer biases have already been tuned per class by an automatic search "
                                  "(logit-bias tuning); this tuned network is your starting point (version 0). "
                                  "Improve it further.")
        if packed:
            from weights2fix.agent import multiclass_text
            info.update(multiclass_text(a.dataset_desc or exp["data"].get("dataset", "multi-class"),
                                        scorer.class_names, scorer.size))
            info["target_text"] = core.SHIFTS[a.shift] if a.shift else info["target_text"]
        recal_fn = None
        if a.recal_tool:
            if a.task != "adapt":
                raise SystemExit("--recal_tool is for the adapt task")
            recal_src = core.target_scorer(exp, "train", a.data, a.shift, 200)      # exactly the baseline's images
            recal_fn = lambda m: baselines.bn_recalibration(m, recal_src)
        sess = Session(a.task, base_fn, search, a.out, llm, client, code, a.budget, info,
                       allow_pruning_lib=(a.task == "compress"), ledger=ledger,
                       deploy=deploy if a.task == "quantize" else None, recal_fn=recal_fn)
        sub = sess.run()
        m, replay_note = sess.rebuild_submission(sub)
        r = scorer.score(deploy(m))
        result = {"method": "agent", "submitted_version": sub["version"], "auto_submitted": sub.get("auto", False),
                  "explanation": sub["explanation"], "val_mds": r["mds"], "val_miou": r["miou"],
                  "per_class_iou": r.get("per_class_iou"),
                  "efficiency": core.efficiency(m, scorer.size), "evaluations_used": sess.used, "replay_note": replay_note,
                  "llm_cost_usd": ledger.llm_cost_usd(), "tokens": ledger.s["tokens"], **setup}
        if spec:
            result["fault_module_named"] = spec["module"] in sub["explanation"]
    if a.baseline:
        result["threshold"] = scored_with.threshold
    if split:
        result["val_search_mds"] = core.subset_scorer(scored_with, split[0]).score(deploy(m))["mds"]
        result["val_check_mds"] = core.subset_scorer(scored_with, split[1]).score(deploy(m))["mds"]
    if a.task == "compress":
        e = result["efficiency"]
        result["target_met"] = bool(e.get("gflops") is not None and e["gflops"] <= a.target_gflops + 1e-9 and
                                    (a.target_params_m is None or e["params_m"] <= a.target_params_m + 1e-9))
    result["recovered"] = (a.task in ("repair", "quantize") and result["val_mds"] >= h["mds"] - 1.0)
    result["wall_minutes"] = round((time.time() - t0) / 60, 1)
    core.save_json(os.path.join(a.out, "result.json"), result)
    print(json.dumps({k: result.get(k) for k in ("method", "val_mds", "healthy_val_mds", "start_val_mds", "recovered",
                                                 "fault_module_named", "evaluations_used", "llm_cost_usd")},
                     default=str), flush=True)


if __name__ == "__main__":
    main()
