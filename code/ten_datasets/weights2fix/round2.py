"""Weights2Fix ROUND 2: three experiments, each resumable (a job is skipped once its result.json exists).

  python -m weights2fix.round2 list    --exp quant|improve|compress       # the jobs, nothing is run
  python -m weights2fix.round2 run     --exp quant  --shard 0 --of 2      # (start each shard in its own tmux)
  python -m weights2fix.round2 test    --exp quant                        # hidden test set, once, after the runs
  python -m weights2fix.round2 summary --exp quant                        # -> results/w2f_<exp>/summary.md

quant    (realistic damage) 4 models x {4, 3} bits: agent (2 repeats) + naive quantisation + MSE clipping.
         The 3-bit and 4-bit cases whose naive quantisation loses < 1 mDS are recorded as SKIPPED.
improve  4 models: general improve and targeted improve (2 repeats each) + threshold tuning. The agent searches on
         the even validation images; the odd ones are a hidden check set; the test set is scored once at the end.
adapt    4 models x {drone, phone, lowlight} image conditions on CRACK500 (+ DeepCrack, if configured): agent
         (2 repeats) + no change + BN re-estimation on target images + threshold tuning; search on even validation
         images, odd ones hidden; test images of the same condition scored once at the end.
compress 3 models over the edge limit -> edge target (<= 8 GFLOPs and <= 5 M parameters): agent (search on 100
         validation images for speed; final scores on all) + magnitude pruning + pruning with BN re-calibration.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS = {   # the repair models (finished v1/v3 edge submissions)
    "m1_single_v3_t02": "results/trials/single_v3_edge_t02/runs/run_018",
    "m2_single_t04": "results/trials/single_edge_t04/runs/run_027",
    "m3_fixed_t05": "results/trials/fixed_edge_t05/runs/run_018",
    "m4_single_t03": "results/trials/single_edge_t03/runs/run_020",
}
COMPRESS_MODELS = {   # finished submissions above the edge limit (5 M params, 8 GFLOPs)
    "c1_fixed_gpu_t03": "results/trials/fixed_gpu_t03/runs/run_012",     # 13.9 M, 54.4 GFLOPs, val 77.23
}
# Not prunable with torch_pruning (checked 11 Nov 2026 with check_prunable; fails at the first step, for the baseline
# and the agent's pruning tools alike) - reported as a limitation, not run:
#   meta_t01/run_014 (hrstem_unet, patch-embedding attention), optuna_edge_t03/run_001 (smp MAnet / MiT-b0),
#   meta_gpu_t03/run_017 (resunet_ctx2_gn_reg: index error), single_gpu_t03/run_011 (crackunet3: hard-coded reshape).
# Second compression setting: the four round-2 models (already within the edge limit), target = HALF their GFLOPs.
HALF_RATIO = 0.5
HALF_SKIP = {"m3_fixed_t05"}   # not prunable (custom reshape: "shape '[8, -1]' is invalid"), reported as a limitation
EDGE = {"target_gflops": 8.0, "target_params_m": 5.0}
CAPS = {"quant": 60.0, "improve": 60.0, "compress": 80.0, "adapt": 60.0}
TOKEN_CAPS = {"quant": 2_000_000, "improve": 2_000_000, "compress": 4_000_000, "adapt": 2_000_000}   # per agent run
ADAPT_SHIFTS = ("drone", "phone", "lowlight")        # CRACK500 images under three deployment conditions
ADAPT_DATA = {"deepcrack": "configs/data_deepcrack.yaml"}   # a second crack dataset (run only if the file exists)


def jobs(exp):
    """[(name, method, args)] for an experiment."""
    J = []
    if exp == "quant":
        for m, rd in MODELS.items():
            for b in (4, 3):
                base = ["--run_dir", rd, "--task", "quantize", "--bits", str(b), "--budget", "50"]
                for r in (0, 1):
                    J.append((f"{m}__q{b}__agent_r{r}", "agent", base))
                J.append((f"{m}__q{b}__quant_naive", "baseline", base + ["--baseline", "none"]))
                J.append((f"{m}__q{b}__quant_mse_clip", "baseline", base + ["--baseline", "quant_mse_clip"]))
    elif exp == "improve":
        for m, rd in MODELS.items():
            base = ["--run_dir", rd, "--val_split", "half", "--budget", "50"]
            for task in ("improve", "improve_targeted"):
                for r in (0, 1):
                    J.append((f"{m}__{task}__agent_r{r}", "agent", base + ["--task", task]))
            J.append((f"{m}__improve__threshold_tune", "baseline",
                      base + ["--task", "improve", "--baseline", "threshold_tune"]))
    elif exp == "adapt":
        settings = [(sh, ["--shift", sh]) for sh in ADAPT_SHIFTS]
        settings += [(k, ["--data", f]) for k, f in ADAPT_DATA.items() if os.path.exists(os.path.join(ROOT, f))]
        for m, rd in MODELS.items():
            for cond, extra in settings:
                base = ["--run_dir", rd, "--task", "adapt", "--val_split", "half", "--budget", "50", *extra]
                for r in (0, 1):
                    J.append((f"{m}__{cond}__agent_r{r}", "agent", base))
                for b in ("none", "bn_recalibration", "threshold_tune"):
                    J.append((f"{m}__{cond}__{b}", "baseline", base + ["--baseline", b]))
    elif exp == "compress":
        for m, rd in COMPRESS_MODELS.items():
            base = ["--run_dir", rd, "--task", "compress", "--target_gflops", str(EDGE["target_gflops"]),
                    "--target_params_m", str(EDGE["target_params_m"])]
            J.append((f"{m}__edge__agent", "agent", base + ["--budget", "30", "--search_subset", "100"]))
            J.append((f"{m}__edge__magnitude_prune", "baseline", base + ["--baseline", "magnitude_prune"]))
            J.append((f"{m}__edge__magprune_bnrecal", "baseline", base + ["--baseline", "magprune_bnrecal"]))
        for m, rd in MODELS.items():
            if m in HALF_SKIP:
                continue
            base = ["--run_dir", rd, "--task", "compress", "--target_ratio", str(HALF_RATIO)]
            J.append((f"{m}__half__agent", "agent", base + ["--budget", "30", "--search_subset", "100"]))
            J.append((f"{m}__half__magnitude_prune", "baseline", base + ["--baseline", "magnitude_prune"]))
            J.append((f"{m}__half__magprune_bnrecal", "baseline", base + ["--baseline", "magprune_bnrecal"]))
    else:
        sys.exit(f"unknown experiment {exp}")
    return J


def out_dir(exp):
    return os.path.join(ROOT, "results", f"w2f_{exp}")


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def spent(exp):
    return sum(float((load(p) or {}).get("llm_cost_usd") or 0)
               for p in glob.glob(os.path.join(out_dir(exp), "*agent*", "result.json")))


def run(exp, shard, of, token_cap, max_usd, exp_cfg):
    O = out_dir(exp)
    os.makedirs(os.path.join(O, "logs"), exist_ok=True)
    groups = {}                                   # keep all jobs of one model (and bit width) in the same shard
    for j in jobs(exp):
        groups.setdefault(j[0].rsplit("__", 1)[0], []).append(j)
    keys = sorted(groups)
    todo = [j for i, k in enumerate(keys) if i % of == shard for j in groups[k]]
    t0 = time.time()
    for k, (name, kind, args) in enumerate(todo, 1):
        d = os.path.join(O, name)
        if os.path.exists(os.path.join(d, "result.json")):
            continue
        if os.path.isdir(d):                      # unfinished from a stopped run: start it clean
            import shutil
            shutil.rmtree(d)
        if kind == "agent" and spent(exp) >= max_usd:
            print(f"STOP agent runs: spending US${spent(exp):.2f} >= cap {max_usd}", flush=True)
            continue
        cmd = [sys.executable, "-m", "weights2fix.run", *args, "--exp", exp_cfg, "--out", d,
               "--token_cap", str(token_cap)]
        with open(os.path.join(O, "logs", name + ".log"), "w") as lf:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
        r = load(os.path.join(d, "result.json")) or {}
        if rc:
            msg = "ERROR (see logs/)"
        elif r.get("method") == "skipped":
            msg = "SKIPPED (damage had no effect)"
        else:
            msg = f"val {r.get('start_val_mds', 0):.2f} -> {r.get('val_mds', 0):.2f}"
            if "val_check_mds" in r:
                msg += f" | check half {r.get('start_val_check_mds', 0):.2f} -> {r['val_check_mds']:.2f}"
            if "target_met" in r:
                e = r.get("efficiency") or {}
                msg += f" | {e.get('gflops') or 0:.2f} GFLOPs {e.get('params_m', 0):.2f} M target_met={r['target_met']}"
            if kind == "agent":
                msg += f" | evals {r.get('evaluations_used')} US${r.get('llm_cost_usd') or 0:.2f}"
        print(f"[{k}/{len(todo)} {(time.time() - t0) / 3600:.1f} h] {name}: {msg}", flush=True)
    print(f"shard {shard}/{of} done; {exp} agent spending US${spent(exp):.2f}", flush=True)


def test(exp, exp_cfg, batch=8):
    todo = []
    for d in sorted(glob.glob(os.path.join(out_dir(exp), "*__*"))):
        r = load(os.path.join(d, "result.json"))
        if r and r.get("method") != "skipped" and not os.path.exists(os.path.join(d, "test_result.json")):
            todo.append(d)
    print(f"{len(todo)} folders to score on the test set", flush=True)
    for i in range(0, len(todo), batch):
        subprocess.run([sys.executable, "-m", "weights2fix.test_eval", *todo[i:i + batch], "--exp", exp_cfg], cwd=ROOT)


def rows(exp):
    R = []
    for d in sorted(glob.glob(os.path.join(out_dir(exp), "*__*"))):
        r = load(os.path.join(d, "result.json"))
        if not r:
            continue
        t = load(os.path.join(d, "test_result.json")) or {}
        parts = os.path.basename(d).split("__")
        e = r.get("efficiency") or {}
        R.append({"name": os.path.basename(d), "model": parts[0], "cond": parts[1], "method": parts[2],
                  "skipped": r.get("method") == "skipped", "healthy_val": r.get("healthy_val_mds"),
                  "start_val": r.get("start_val_mds"), "final_val": r.get("val_mds"),
                  "start_check": r.get("start_val_check_mds"), "final_check": r.get("val_check_mds"),
                  "healthy_test": t.get("healthy_test_mds"), "start_test": t.get("start_test_mds"),
                  "final_test": t.get("final_test_mds"), "gflops": e.get("gflops"), "params_m": e.get("params_m"),
                  "target_met": r.get("target_met"), "threshold": r.get("threshold"),
                  "evals": r.get("evaluations_used"), "usd": r.get("llm_cost_usd"), "auto": r.get("auto_submitted")})
    return R


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def summary(exp):
    R = rows(exp)
    if not R:
        sys.exit("no results yet")
    O = out_dir(exp)
    with open(os.path.join(O, "cases.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0]))
        w.writeheader()
        w.writerows(R)
    L = [f"# Weights2Fix round 2: {exp}\n"]
    groups = {}
    for r in R:
        groups.setdefault((r["model"], r["cond"]), []).append(r)
    if exp == "quant":
        L += ["| Model | Bits | Healthy val | Naive quantised val | MSE clipping val | Agent val (mean of runs) | "
              "Healthy test | Naive test | MSE clipping test | Agent test (mean) | Agent US$ |", "|" + "---|" * 11]
        for (m, c), g in sorted(groups.items()):
            by = {x["method"]: x for x in g}
            ag = [x for x in g if x["method"].startswith("agent") and not x["skipped"]]
            if any(x["skipped"] for x in g) and not ag:
                L.append(f"| {m} | {c[1:]} | skipped: naive quantisation lost < 1 mDS |" + " |" * 8)
                continue
            mean = lambda k: (sum(x[k] for x in ag if x[k] is not None) / max(1, sum(x[k] is not None for x in ag))
                              if any(x[k] is not None for x in ag) else None)
            nv, mc = by.get("quant_naive", {}), by.get("quant_mse_clip", {})
            L.append(f"| {m} | {c[1:]} | {f2(nv.get('healthy_val'))} | {f2(nv.get('final_val'))} | "
                     f"{f2(mc.get('final_val'))} | {f2(mean('final_val'))} | {f2(nv.get('healthy_test'))} | "
                     f"{f2(nv.get('final_test'))} | {f2(mc.get('final_test'))} | {f2(mean('final_test'))} | "
                     f"{sum(x['usd'] or 0 for x in ag):.2f} |")
    elif exp in ("improve", "adapt"):
        L += ["| Model | Method | Start val (all) | Final val (all) | Start check half | Final check half | "
              "Start test | Final test | Test change | Threshold | US$ |", "|" + "---|" * 11]
        for r in sorted(R, key=lambda x: (x["model"], x["cond"], x["method"])):
            ch = (r["final_test"] - r["start_test"]) if r["final_test"] is not None and r["start_test"] is not None \
                else None
            L.append(f"| {r['model']} | {r['cond']} {r['method']} | {f2(r['start_val'])} | {f2(r['final_val'])} | "
                     f"{f2(r['start_check'])} | {f2(r['final_check'])} | {f2(r['start_test'])} | {f2(r['final_test'])}"
                     f" | {'-' if ch is None else f'{ch:+.2f}'} | {r['threshold'] if r['threshold'] else '-'} | "
                     f"{f2(r['usd']) if r['usd'] else '-'} |")
    else:
        L += ["| Model | Method | GFLOPs | Params (M) | Target met | Start val | Final val | Start test | Final test |"
              " Evals | US$ |", "|" + "---|" * 11]
        for r in sorted(R, key=lambda x: (x["model"], x["method"])):
            L.append(f"| {r['model']} | {r['method']} | {f2(r['gflops'])} | {f2(r['params_m'])} | {r['target_met']} | "
                     f"{f2(r['start_val'])} | {f2(r['final_val'])} | {f2(r['start_test'])} | {f2(r['final_test'])} | "
                     f"{r['evals'] if r['evals'] is not None else '-'} | {f2(r['usd']) if r['usd'] else '-'} |")
    text = "\n".join(L) + f"\n\nAgent spending: US${spent(exp):.2f}. Per-run details: {os.path.join(O, 'cases.csv')}\n"
    open(os.path.join(O, "summary.md"), "w").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "test", "summary"])
    ap.add_argument("--exp", required=True, choices=["quant", "improve", "compress", "adapt"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--token_cap", type=int, default=None)
    ap.add_argument("--max_usd", type=float, default=None)
    ap.add_argument("--config", default="configs/experiment.yaml")
    a = ap.parse_args()
    if a.cmd == "list":
        for name, kind, args in jobs(a.exp):
            print(f"{name:45s} {kind:8s} {' '.join(args)}")
        print(f"{len(jobs(a.exp))} jobs; spending cap US${a.max_usd or CAPS[a.exp]}")
    elif a.cmd == "run":
        run(a.exp, a.shard, a.of, a.token_cap or TOKEN_CAPS[a.exp], a.max_usd or CAPS[a.exp], a.config)
    elif a.cmd == "test":
        test(a.exp, a.config)
    else:
        summary(a.exp)


if __name__ == "__main__":
    main()
