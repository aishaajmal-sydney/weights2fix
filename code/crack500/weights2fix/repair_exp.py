"""Weights2Fix FULL REPAIR EXPERIMENT: 4 models x 8 fault types x 3 seeds; the Claude agent and the non-LLM rule.
Resumable: every case is skipped once its result.json exists, so a stopped run just continues.

  python -m weights2fix.repair_exp plan                  # which cases apply  -> results/w2f_repair/plan.json
  python -m weights2fix.repair_exp run --shard 0 --of 2  # run cases (start shard 0 and 1 in two tmux sessions)
  python -m weights2fix.repair_exp test                  # score finished cases ONCE on the hidden test set
  python -m weights2fix.repair_exp summary               # tables -> results/w2f_repair/summary.md / cases.csv

A case = (model, fault, seed). The seed decides which layer is damaged; a case whose (fault, layer) repeats an earlier
seed is dropped (identical problem). Faults that do not lower validation mDS are recorded as SKIPPED by run.py.
Methods: agent (budget 50 evaluations) and norm_outlier_reset (the data-free statistics rule); for bn_stats also
bn_recalibration. The 'do nothing' score is the starting score, stored in every result.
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
OUT = os.path.join(ROOT, "results", "w2f_repair")

MODELS = {   # submitted Brief2Model edge checkpoints: different searches, sizes and architectures
    "m1_single_v3_t02": "results/trials/single_v3_edge_t02/runs/run_018",   # 0.16 M, val 74.96 (pilot model)
    "m2_single_t04": "results/trials/single_edge_t04/runs/run_027",         # 0.18 M, val 75.64
    "m3_fixed_t05": "results/trials/fixed_edge_t05/runs/run_018",           # 0.27 M, val 75.57
    "m4_single_t03": "results/trials/single_edge_t03/runs/run_020",         # 1.87 M, val 74.51
}
FAULTS = ["scale_layer", "scale_small", "sign_flip", "zero_layer", "channel_swap", "noise", "output_bias", "bn_stats"]
SEEDS = [0, 1, 2]
SEEDLESS = {"output_bias"}          # always the same layer and shift: one seed only


def methods_for(fault):
    return ["agent", "norm_outlier_reset"] + (["bn_recalibration"] if fault == "bn_stats" else [])


def case_dir(c, method):
    return os.path.join(OUT, f"{c['model']}__{c['fault']}__s{c['seed']}__{method}")


def load_json(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------------- plan
def plan(exp_path):
    import yaml
    from weights2fix import core, faults
    core.torch_setup()
    exp = yaml.safe_load(open(os.path.join(ROOT, exp_path)))
    probe = core.probe_images(exp)
    cases, skipped = [], []
    for name, rd in MODELS.items():
        if not os.path.exists(os.path.join(ROOT, rd, "model.pt")):
            skipped.append({"model": name, "reason": f"no checkpoint at {rd}"})
            continue
        for f in FAULTS:
            if f not in faults.TYPES:
                skipped.append({"model": name, "fault": f, "reason": "fault type missing: run patch_faults first"})
                continue
            seen = set()
            for s in ([0] if f in SEEDLESS else SEEDS):
                m, _ = core.load_run(os.path.join(ROOT, rd))
                try:
                    spec = faults.plant(m, f, s, probe)
                except ValueError as e:
                    skipped.append({"model": name, "fault": f, "seed": s, "reason": str(e)[:200]})
                    break
                if spec["module"] in seen:
                    skipped.append({"model": name, "fault": f, "seed": s, "reason": f"same layer as an earlier seed "
                                    f"({spec['module']})"})
                    continue
                seen.add(spec["module"])
                cases.append({"model": name, "run_dir": rd, "fault": f, "seed": s, "module": spec["module"],
                              "detail": spec["detail"]})
        print(f"{name}: {sum(c['model'] == name for c in cases)} cases", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump({"cases": cases, "skipped": skipped, "exp": exp_path}, open(os.path.join(OUT, "plan.json"), "w"),
              indent=1)
    n_agent = len(cases)
    print(f"\nPLAN: {len(cases)} cases -> {n_agent} agent runs + {sum(len(methods_for(c['fault'])) - 1 for c in cases)}"
          f" baseline runs; {len(skipped)} combinations not applicable (see plan.json)")


# ----------------------------------------------------------------------------------------------------------- run
def spent_usd():
    tot = 0.0
    for p in glob.glob(os.path.join(OUT, "*__agent", "result.json")):
        r = load_json(p) or {}
        tot += float(r.get("llm_cost_usd") or 0)
    return tot


def run(shard, of, budget, token_cap, max_usd):
    P = load_json(os.path.join(OUT, "plan.json"))
    if not P:
        sys.exit("no plan yet: python -m weights2fix.repair_exp plan")
    jobs = [(c, m) for c in P["cases"] for m in methods_for(c["fault"])]
    jobs = [(c, m) for (c, m) in jobs if P["cases"].index(c) % of == shard]
    logs = os.path.join(OUT, "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = time.time()
    for k, (c, m) in enumerate(jobs, 1):
        d = case_dir(c, m)
        if os.path.exists(os.path.join(d, "result.json")):
            continue
        if m == "agent" and spent_usd() >= max_usd:
            print(f"STOP: agent spending reached US${spent_usd():.2f} (limit {max_usd}); baselines continue",
                  flush=True)
            continue
        cmd = [sys.executable, "-m", "weights2fix.run", "--run_dir", c["run_dir"], "--task", "repair",
               "--fault", c["fault"], "--seed", str(c["seed"]), "--budget", str(budget),
               "--token_cap", str(token_cap), "--exp", P["exp"], "--out", d]
        if m != "agent":
            cmd += ["--baseline", m]
        with open(os.path.join(logs, os.path.basename(d) + ".log"), "w") as lf:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
        r = load_json(os.path.join(d, "result.json")) or {}
        status = ("ERROR (see logs/)" if rc else r.get("method") == "skipped" and "SKIPPED (no effect)" or
                  f"val {r.get('start_val_mds', 0):.2f} -> {r.get('val_mds', 0):.2f} (healthy "
                  f"{r.get('healthy_val_mds', 0):.2f}) recovered={r.get('recovered')}"
                  + (f" evals={r.get('evaluations_used')} US${r.get('llm_cost_usd') or 0:.2f}" if m == "agent" else ""))
        print(f"[{k}/{len(jobs)} {(time.time() - t0) / 3600:.1f} h] {os.path.basename(d)}: {status}", flush=True)
    print(f"shard {shard}/{of} done; agent spending so far US${spent_usd():.2f}", flush=True)


# ---------------------------------------------------------------------------------------------------------- test
def test(exp_path, batch):
    todo = []
    for d in sorted(d for d in glob.glob(os.path.join(OUT, "*__*__s*__*")) if len(os.path.basename(d).split("__")) == 4):
        r = load_json(os.path.join(d, "result.json"))
        if r and r.get("method") != "skipped" and not os.path.exists(os.path.join(d, "test_result.json")):
            todo.append(d)
    print(f"{len(todo)} folders to score on the test set", flush=True)
    for i in range(0, len(todo), batch):
        subprocess.run([sys.executable, "-m", "weights2fix.test_eval", *todo[i:i + batch], "--exp", exp_path],
                       cwd=ROOT)


# ------------------------------------------------------------------------------------------------------- summary
def summary():
    rows = []
    for d in sorted(d for d in glob.glob(os.path.join(OUT, "*__*__s*__*")) if len(os.path.basename(d).split("__")) == 4):
        r = load_json(os.path.join(d, "result.json"))
        if not r:
            continue
        model, fault, seed, method = os.path.basename(d).split("__")
        t = load_json(os.path.join(d, "test_result.json")) or {}
        row = {"model": model, "fault": fault, "seed": seed[1:], "method": method,
               "layer": (r.get("fault") or {}).get("module"), "skipped": r.get("method") == "skipped",
               "healthy_val": r.get("healthy_val_mds"), "start_val": r.get("start_val_mds"), "final_val": r.get("val_mds"),
               "healthy_test": t.get("healthy_test_mds"), "start_test": t.get("start_test_mds"),
               "final_test": t.get("final_test_mds"), "named_layer": r.get("fault_module_named"),
               "evals": r.get("evaluations_used"), "usd": r.get("llm_cost_usd")}
        for sp in ("val", "test"):
            h, f = row[f"healthy_{sp}"], row[f"final_{sp}"]
            row[f"recovered_{sp}"] = None if h is None or f is None else bool(f >= h - 1.0)
            row[f"exact_{sp}"] = None if h is None or f is None else bool(abs(f - h) < 0.05)
        rows.append(row)
    if not rows:
        sys.exit("no results yet")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "cases.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def pct(xs):
        xs = [x for x in xs if x is not None]
        return f"{100 * sum(xs) / len(xs):.0f}% ({sum(xs)}/{len(xs)})" if xs else "-"

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return f"{sum(xs) / len(xs):.2f}" if xs else "-"

    live = [r for r in rows if not r["skipped"]]
    lines = ["# Weights2Fix full repair experiment\n",
             f"{len(set((r['model'], r['fault'], r['seed']) for r in live))} cases with an effective fault; "
             f"{len(set((r['model'], r['fault'], r['seed']) for r in rows if r['skipped']))} skipped (fault had no "
             "effect). Recovered = within 1 mDS of the healthy model; exact = within 0.05.\n",
             "| Fault | Method | Cases | Recovered (val) | Recovered (test) | Exact (test) | Mean start val | "
             "Mean final val | Named layer | Mean evals | Total US$ |", "|" + "---|" * 11]
    def line(label, m, g):
        agent = m == "agent"
        return (f"| {label} | {m} | {len(g)} | {pct([r['recovered_val'] for r in g])} | "
                f"{pct([r['recovered_test'] for r in g])} | {pct([r['exact_test'] for r in g])} | "
                f"{mean([r['start_val'] for r in g])} | {mean([r['final_val'] for r in g])} | "
                f"{pct([r['named_layer'] for r in g]) if agent else '-'} | "
                f"{mean([r['evals'] for r in g]) if agent else '-'} | "
                f"{sum(r['usd'] or 0 for r in g):.2f} |" if agent else
                f"| {label} | {m} | {len(g)} | {pct([r['recovered_val'] for r in g])} | "
                f"{pct([r['recovered_test'] for r in g])} | {pct([r['exact_test'] for r in g])} | "
                f"{mean([r['start_val'] for r in g])} | {mean([r['final_val'] for r in g])} | - | - | - |")

    for f in FAULTS:
        for m in ("agent", "norm_outlier_reset", "bn_recalibration"):
            g = [r for r in live if r["fault"] == f and r["method"] == m]
            if g:
                lines.append(line(f, m, g))
    for m in ("agent", "norm_outlier_reset"):
        g = [r for r in live if r["method"] == m]
        if g:
            lines.append(line("**all**", m, g))
    text = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "summary.md"), "w").write(text)
    print(text)
    print(f"per-case details: {os.path.join(OUT, 'cases.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "test", "summary"])
    ap.add_argument("--exp", default="configs/experiment.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--token_cap", type=int, default=2_000_000, help="per agent run")
    ap.add_argument("--max_usd", type=float, default=150.0, help="stop starting agent runs above this total")
    ap.add_argument("--batch", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a.exp)
    elif a.cmd == "run":
        run(a.shard, a.of, a.budget, a.token_cap, a.max_usd)
    elif a.cmd == "test":
        test(a.exp, a.batch)
    else:
        summary()


if __name__ == "__main__":
    main()
