"""Weights2Fix on the 10 packed datasets: all five tasks on every dataset's base network (results/w2f_base/), each
case resumable (a case is skipped once its result.json exists).

  python -m weights2fix.multi check                                  # base networks, data, CPU time per evaluation
  python -m weights2fix.multi list   [--datasets a,b] [--tasks t,u]  # the cases, nothing is run
  python -m weights2fix.multi run    --shard 0 --of 3                # run (one tmux session per shard, agents node)
  python -m weights2fix.multi status                                 # done / skipped / errors / to do, spending
  python -m weights2fix.multi test   [--datasets ...]                # hidden test set, once (run in a PBS job)
  python -m weights2fix.multi summary                                # -> results/w2f_mc/summary.md and cases.csv

Per dataset (one base network: the 3x-longer run <ds>_long if it finished, else <ds>):
  repair   8 fault types (seed 0): agent + norm_outlier_reset (+ bn_recalibration for bn_stats)
  quant    4 and 3 bits: agent + naive quantisation + MSE clipping
  improve  general and targeted (agent searches on even validation tiles, odd ones are a hidden check):
           agent + logit_bias_tune (the multi-class form of threshold tuning)
  compress half the GFLOPs: agent (search on 100 tiles) + magnitude pruning +/- BN re-calibration
  adapt    drone / phone / lowlight image conditions (search on even tiles, odd hidden): agent + no change +
           BN re-estimation on target images + logit_bias_tune
Validation = W2F_VAL_TILES evenly spaced validation tiles (scripts/w2f_mc_launch.sh sets 100; run.py's own default
is 200); test = the whole test split. Agent cases run on the agents node (internet); baselines can run in a PBS job
on the normal queue (python -m weights2fix.multi run --kind baseline), which is much faster on 48 CPUs.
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
BASE = os.path.join(ROOT, "results", "w2f_base")
OUT = os.path.join(ROOT, "results", "w2f_mc")

DATASETS = {
    "bijie": "landslides in satellite images (Bijie landslide dataset)",
    "cdw": "construction and demolition waste in skip bins (CDW)",
    "corrosion": "corrosion condition states on steel structures",
    "deepcrack": "cracks in pavement and concrete surfaces (DeepCrack)",
    "floodnet": "flood damage in aerial drone images (FloodNet)",
    "hbd": "building components in photos of buildings (HBD)",
    "loveda": "land cover in high-resolution satellite images (LoveDA)",
    "railsem19": "railway scenes from a train's front camera (RailSem19)",
    "rescuenet": "hurricane damage in aerial drone images (RescueNet)",
    "s2ds": "structural defects on concrete surfaces (S2DS)",
}
TASKS = ("repair", "quant", "improve", "compress", "adapt")
FAULTS = ["scale_layer", "scale_small", "sign_flip", "zero_layer", "channel_swap", "noise", "output_bias", "bn_stats"]
SHIFTS = ("drone", "phone", "lowlight")
BUDGET = {"repair": 50, "quant": 50, "improve": 50, "compress": 30, "adapt": 50}
TOKEN_CAP = {"repair": 2_000_000, "quant": 2_000_000, "improve": 2_000_000, "compress": 4_000_000, "adapt": 2_000_000}
MAX_USD = float(os.environ.get("W2F_MAX_USD", 250))      # stop starting agent runs above this total spend


def base_dir(ds):
    """The dataset's base network: the longer (3x) run if it finished, else the original one."""
    for d in (f"{ds}_long", ds):
        p = os.path.join(BASE, d)
        if os.path.exists(os.path.join(p, "model.pt")) and os.path.exists(os.path.join(p, "metrics.json")):
            return p
    return None


def cases(datasets=None, tasks=None, repeats=1):
    """[(dataset, task, name, kind, args)] in run order."""
    C = []
    for ds in datasets or DATASETS:
        rd = base_dir(ds)
        if rd is None:
            continue
        common = ["--run_dir", rd, "--exp", os.path.join(rd, "experiment.yaml"), "--dataset_desc", DATASETS[ds]]
        for task in tasks or TASKS:
            J = []
            if task == "repair":
                for f in FAULTS:
                    b = common + ["--task", "repair", "--fault", f, "--seed", "0", "--budget", str(BUDGET[task])]
                    J += [(f"{f}__agent_r{r}", "agent", b) for r in range(repeats)]
                    J.append((f"{f}__norm_outlier_reset", "baseline", b + ["--baseline", "norm_outlier_reset"]))
                    if f == "bn_stats":
                        J.append((f"{f}__bn_recalibration", "baseline", b + ["--baseline", "bn_recalibration"]))
            elif task == "quant":
                for bits in (4, 3):
                    b = common + ["--task", "quantize", "--bits", str(bits), "--budget", str(BUDGET[task])]
                    J += [(f"q{bits}__agent_r{r}", "agent", b) for r in range(repeats)]
                    J.append((f"q{bits}__quant_naive", "baseline", b + ["--baseline", "none"]))
                    J.append((f"q{bits}__quant_mse_clip", "baseline", b + ["--baseline", "quant_mse_clip"]))
            elif task == "improve":
                b = common + ["--val_split", "half", "--budget", str(BUDGET[task])]
                for t in ("improve", "improve_targeted"):
                    J += [(f"{t}__agent_r{r}", "agent", b + ["--task", t]) for r in range(repeats)]
                J.append(("improve__logit_bias_tune", "baseline", b + ["--task", "improve", "--baseline",
                                                                       "logit_bias_tune"]))
                if os.environ.get("W2F_IMPROVE_FROM_LBT"):     # option 2: the agent starts from the bias-tuned network
                    lbt = os.path.join(case_dir(ds, "improve", "improve__logit_bias_tune"), "result.json")
                    J += [(f"improve_lbt__agent_r{r}", "agent", b + ["--task", "improve", "--start_from_bias", lbt])
                          for r in range(repeats)]
            elif task == "compress":
                b = common + ["--task", "compress", "--target_ratio", "0.5"]
                J += [(f"half__agent_r{r}", "agent", b + ["--budget", str(BUDGET[task]), "--search_subset", "100"])
                      for r in range(repeats)]
                J.append(("half__magnitude_prune", "baseline", b + ["--baseline", "magnitude_prune"]))
                J.append(("half__magprune_bnrecal", "baseline", b + ["--baseline", "magprune_bnrecal"]))
            elif task == "adapt":
                for sh in SHIFTS:
                    b = common + ["--task", "adapt", "--shift", sh, "--val_split", "half", "--budget", str(BUDGET[task])]
                    J += [(f"{sh}__agent_r{r}", "agent", b) for r in range(repeats)]
                    if os.environ.get("W2F_ADAPT_RECAL"):      # option A: the agent also has recalibrate_normalisation
                        J += [(f"{sh}__agentrecal_r{r}", "agent", b + ["--recal_tool"]) for r in range(repeats)]
                    for bl in ("none", "bn_recalibration", "logit_bias_tune"):
                        J.append((f"{sh}__{bl}", "baseline", b + ["--baseline", bl]))
            C += [(ds, task, name, kind, args) for name, kind, args in J]
    return C


def case_dir(ds, task, name):
    return os.path.join(OUT, ds, f"{task}__{name}")


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def spent():
    return sum(float((load(p) or {}).get("llm_cost_usd") or 0)
               for p in glob.glob(os.path.join(OUT, "*", "*agent*", "result.json")))


def run(shard, of, datasets, tasks, repeats, kind_filter=None):
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    groups = {}                                    # one (dataset, task) group stays in one shard
    for c in cases(datasets, tasks, repeats):
        if kind_filter and c[3] != kind_filter:
            continue
        groups.setdefault((c[0], c[1]), []).append(c)
    keys = sorted(groups, key=lambda k: (TASKS.index(k[1]), k[0]))     # task by task, all datasets
    todo = [c for i, k in enumerate(keys) if i % of == shard for c in groups[k]]
    t0 = time.time()
    for k, (ds, task, name, kind, args) in enumerate(todo, 1):
        d = case_dir(ds, task, name)
        if os.path.exists(os.path.join(d, "result.json")):
            continue
        if os.path.isdir(d):                       # unfinished from a stopped run: start it clean
            import shutil
            shutil.rmtree(d)
        if kind == "agent" and spent() >= MAX_USD:
            print(f"STOP agent runs: spending US${spent():.2f} >= cap {MAX_USD}", flush=True)
            continue
        cmd = [sys.executable, "-m", "weights2fix.run", *args, "--out", d, "--token_cap", str(TOKEN_CAP[task])]
        log = os.path.join(OUT, "logs", f"{ds}__{task}__{name}.log")
        with open(log, "w") as lf:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
        r = load(os.path.join(d, "result.json")) or {}
        if rc:
            msg = f"ERROR (see {log})"
        elif r.get("method") == "skipped":
            msg = "SKIPPED (damage had no effect)"
        else:
            msg = f"val {r.get('start_val_mds', 0):.2f} -> {r.get('val_mds', 0):.2f}"
            if "val_check_mds" in r:
                msg += f" | check half {r.get('start_val_check_mds', 0):.2f} -> {r['val_check_mds']:.2f}"
            if "target_met" in r:
                e = r.get("efficiency") or {}
                msg += f" | {e.get('gflops') or 0:.2f} GFLOPs target_met={r['target_met']}"
            if kind == "agent":
                msg += f" | evals {r.get('evaluations_used')} US${r.get('llm_cost_usd') or 0:.2f}"
        print(f"[{k}/{len(todo)} {(time.time() - t0) / 3600:.1f} h] {ds} {task} {name}: {msg}", flush=True)
    print(f"shard {shard}/{of} done; total agent spending US${spent():.2f}", flush=True)


def status(datasets, tasks, repeats):
    rows = {}
    for ds, task, name, kind, args in cases(datasets, tasks, repeats):
        d = case_dir(ds, task, name)
        r = load(os.path.join(d, "result.json"))
        st = ("skipped" if r and r.get("method") == "skipped" else "done" if r else
              "error" if os.path.exists(os.path.join(OUT, "logs", f"{ds}__{task}__{name}.log")) and not
              os.path.isdir(d) else "running/partial" if os.path.isdir(d) else "todo")
        rows.setdefault((ds, task), {}).setdefault(st, 0)
        rows[(ds, task)][st] += 1
    print(f"{'dataset':10s} {'task':9s} done skipped partial todo")
    for (ds, task), c in sorted(rows.items()):
        print(f"{ds:10s} {task:9s} {c.get('done', 0):4d} {c.get('skipped', 0):7d} "
              f"{c.get('running/partial', 0) + c.get('error', 0):7d} {c.get('todo', 0):4d}")
    tested = len(glob.glob(os.path.join(OUT, "*", "*", "test_result.json")))
    print(f"test-scored folders: {tested}; agent spending so far: US${spent():.2f} (cap {MAX_USD})")


def check():
    import yaml
    from weights2fix import core
    core.torch_setup()
    for ds in DATASETS:
        rd = base_dir(ds)
        if rd is None:
            print(f"{ds:10s} NO BASE NETWORK (results/w2f_base/{ds}[_long] without model.pt + metrics.json)")
            continue
        exp = yaml.safe_load(open(os.path.join(rd, "experiment.yaml")))
        m, cfg = core.load_run(rd)
        val = core.Scorer(exp, "val", 20)
        r = val.score(m)
        full_val, full_test = core.Scorer(exp, "val"), core.Scorer(exp, "test")
        eff = core.efficiency(m, val.size)
        head = core.output_head(m)[0]
        met = load(os.path.join(rd, "metrics.json")) or {}
        print(f"{ds:10s} base {os.path.basename(rd):14s} classes {val.classes:2d} head '{head}' "
              f"GFLOPs {eff.get('gflops') or 0:.2f} | val tiles {len(full_val.pairs)} test tiles {len(full_test.pairs)} | "
              f"20-tile val mDS {r['mds']:.1f} (training run's full val {((met.get('eval') or {}).get('mds') or 0):.1f})"
              f" | {val.last_seconds / 20:.2f} s per tile -> ~{val.last_seconds / 20 * 200 / 60:.1f} min per "
              f"200-tile evaluation", flush=True)


def test(datasets, batch=8):
    todo = []
    for d in sorted(glob.glob(os.path.join(OUT, "*", "*__*"))):
        if not os.path.isdir(d) or os.path.basename(os.path.dirname(d)) == "logs":
            continue
        if datasets and os.path.basename(os.path.dirname(d)) not in datasets:
            continue
        r = load(os.path.join(d, "result.json"))
        if r and r.get("method") != "skipped" and not os.path.exists(os.path.join(d, "test_result.json")):
            todo.append(d)
    print(f"{len(todo)} folders to score on the test set", flush=True)
    for i in range(0, len(todo), batch):
        subprocess.run([sys.executable, "-m", "weights2fix.test_eval", *todo[i:i + batch]], cwd=ROOT)


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def summary():
    R = []
    for d in sorted(glob.glob(os.path.join(OUT, "*", "*__*"))):
        if not os.path.isdir(d) or os.path.basename(os.path.dirname(d)) == "logs":
            continue
        r = load(os.path.join(d, "result.json"))
        if not r:
            continue
        t = load(os.path.join(d, "test_result.json")) or {}
        task, cond, method = (os.path.basename(d).split("__") + ["", ""])[:3]
        e = r.get("efficiency") or {}
        R.append({"dataset": os.path.basename(os.path.dirname(d)), "task": task, "cond": cond, "method": method,
                  "skipped": r.get("method") == "skipped", "healthy_val": r.get("healthy_val_mds"),
                  "start_val": r.get("start_val_mds"), "final_val": r.get("val_mds"),
                  "start_check": r.get("start_val_check_mds"), "final_check": r.get("val_check_mds"),
                  "healthy_test": t.get("healthy_test_mds"), "start_test": t.get("start_test_mds"),
                  "final_test": t.get("final_test_mds"), "final_test_miou": t.get("final_test_miou"),
                  "start_test_miou": t.get("start_test_miou"), "gflops": e.get("gflops"),
                  "params_m": e.get("params_m"), "target_met": r.get("target_met"), "evals": r.get("evaluations_used"),
                  "usd": r.get("llm_cost_usd"), "auto": r.get("auto_submitted")})
    if not R:
        sys.exit("no results yet")
    with open(os.path.join(OUT, "cases.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0]))
        w.writeheader()
        w.writerows(R)
    L = ["# Weights2Fix on the 10 packed datasets\n",
         "Scores are mDS (%); test = whole test split, scored once. Start = the damaged / quantised / shifted network "
         "before any change; healthy = the base network.\n"]
    for task in TASKS:
        rows = [r for r in R if r["task"] == task]
        if not rows:
            continue
        L += [f"\n## {task}\n", "| Dataset | Case | Method | Healthy test | Start test | Final test | Change | "
              "Final val | Check half | Target met | Evals | US$ |", "|" + "---|" * 12]
        for r in sorted(rows, key=lambda x: (x["dataset"], x["cond"], x["method"])):
            if r["skipped"]:
                L.append(f"| {r['dataset']} | {r['cond']} | {r['method']} | skipped: damage had no effect |" + " |" * 8)
                continue
            ch = (r["final_test"] - r["start_test"]) if r["final_test"] is not None and r["start_test"] is not None \
                else None
            L.append(f"| {r['dataset']} | {r['cond']} | {r['method']} | {f2(r['healthy_test'])} | {f2(r['start_test'])}"
                     f" | {f2(r['final_test'])} | {'-' if ch is None else f'{ch:+.2f}'} | {f2(r['final_val'])} | "
                     f"{f2(r['final_check'])} | {'-' if r['target_met'] is None else r['target_met']} | "
                     f"{r['evals'] if r['evals'] is not None else '-'} | {f2(r['usd']) if r['usd'] else '-'} |")
    text = "\n".join(L) + f"\n\nAgent spending: US${spent():.2f}. Per-case details: {os.path.join(OUT, 'cases.csv')}\n"
    open(os.path.join(OUT, "summary.md"), "w").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "list", "run", "status", "test", "summary"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--datasets", default=None, help="comma-separated subset")
    ap.add_argument("--tasks", default=None, help="comma-separated subset of " + ",".join(TASKS))
    ap.add_argument("--repeats", type=int, default=1, help="agent runs per case")
    ap.add_argument("--kind", choices=["agent", "baseline"], default=None,
                    help="run only agent cases (agents node: needs the internet) or only baselines (any node)")
    a = ap.parse_args()
    ds = a.datasets.split(",") if a.datasets else None
    tk = a.tasks.split(",") if a.tasks else None
    if a.cmd == "check":
        check()
    elif a.cmd == "list":
        C = cases(ds, tk, a.repeats)
        for d, t, name, kind, args in C:
            print(f"{d:10s} {t:9s} {name:32s} {kind}")
        n_agent = sum(c[3] == "agent" for c in C)
        print(f"{len(C)} cases ({n_agent} agent runs, {len(C) - n_agent} baselines); missing base networks: "
              f"{[d for d in (ds or DATASETS) if base_dir(d) is None]}")
    elif a.cmd == "run":
        run(a.shard, a.of, ds, tk, a.repeats, a.kind)
    elif a.cmd == "status":
        status(ds, tk, a.repeats)
    elif a.cmd == "test":
        test(ds)
    else:
        summary()


if __name__ == "__main__":
    main()
