"""Random-search baseline for the CRACK500 study: one run per agent case, with the agent's evaluation budget.

Run from the CRACK500 project folder (crack-metaagent), with this package's path, e.g.:
  python weights2fix/search_baseline.py --tasks repair
  python .../search_baseline.py --tasks quantize,improve,improve_targeted,adapt
  python .../search_baseline.py --list            # only show the cases
For every agent folder in results/w2f_{repair,quant,improve,adapt} it reads setup.json and runs the same case
(same network, fault, seed, bits, image condition, validation split and budget) with --baseline random_search, writing
results/w2f_search/<case>__random_search. Finished cases are skipped, so the script can be re-run after a time-out.
Test scoring afterwards: python .../test_eval.py results/w2f_search/*__random_search
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def cases(tasks, pattern="results/w2f_*/*", datasets=None):
    out = {}
    for d in sorted(glob.glob(pattern)):
        name = os.path.basename(d)
        if not os.path.isdir(d) or name.startswith("_") or "__agent" not in name or "w2f_search" in d:
            continue
        if "lbt" in name:                                      # logit-bias follow-up starts from another network
            continue
        if pattern.startswith("results/w2f_mc"):               # ten further datasets: prefix the dataset name
            ds = os.path.basename(os.path.dirname(d))
            if datasets and ds not in datasets:
                continue
            name = f"{ds}__{name}"
        if not os.path.exists(os.path.join(d, "setup.json")):
            continue
        st = json.load(open(os.path.join(d, "setup.json")))
        if st.get("task") not in tasks or st.get("task") == "compress":
            continue
        case = re.sub(r"__agent.*$", "", name)                 # agent_r0 / agent_r1 / agent__not_replayable -> one case
        out.setdefault(case, st)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="repair,quantize,improve,improve_targeted,adapt")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out_root", default="results/w2f_search")
    ap.add_argument("--mc", action="store_true", help="the ten further datasets (run from b2m-multiclass)")
    ap.add_argument("--datasets", default=None, help="--mc only: comma-separated subset")
    a = ap.parse_args()
    if a.mc and a.out_root == "results/w2f_search":
        a.out_root = "results/w2f_search_mc"
    todo = cases(set(a.tasks.replace(":", ",").split(",")), "results/w2f_mc/*/*" if a.mc else "results/w2f_*/*",
                 set(a.datasets.replace(":", ",").split(",")) if a.datasets else None)
    print(f"{len(todo)} cases", flush=True)
    for case, st in todo.items():
        out = os.path.join(a.out_root, f"{case}__random_search")
        if a.list:
            print(case, st["task"], (st.get("fault") or {}).get("type"), st.get("bits"), st.get("shift"),
                  st.get("data_config"), st.get("val_split"), st.get("budget"))
            continue
        if os.path.exists(os.path.join(out, "result.json")):
            continue
        cmd = [sys.executable, os.path.join(HERE, "run.py"), "--run_dir", st["run_dir"], "--task", st["task"],
               "--seed", str(st.get("seed", 0)), "--budget", str(st.get("budget") or 50),
               "--val_split", st.get("val_split") or "all", "--baseline", "random_search", "--out", out]
        if st.get("exp"):
            cmd += ["--exp", st["exp"]]
        if (st.get("fault") or {}).get("type"):
            cmd += ["--fault", st["fault"]["type"]]
        if st["task"] == "quantize":
            cmd += ["--bits", str(st["bits"])]
        if st.get("shift"):
            cmd += ["--shift", st["shift"]]
        if st.get("data_config"):
            cmd += ["--data", st["data_config"]]
        if st.get("val_limit"):
            cmd += ["--val_limit", str(st["val_limit"])]
        print(">>", case, flush=True)
        r = subprocess.run(cmd)
        if r.returncode:
            print(f"!! {case} failed (exit {r.returncode})", flush=True)
            continue
        res = json.load(open(os.path.join(out, "result.json")))       # same starting network as the agent's case?
        d = abs(res.get("start_val_mds", 0) - st.get("start_val_mds", 0))
        flag = "OK " if d < 0.05 else "MISMATCH"
        print(f"{flag} {case}: start val {res.get('start_val_mds', 0):.2f} (agent case {st.get('start_val_mds', 0):.2f})"
              f" -> {res.get('val_mds', 0):.2f}", flush=True)


if __name__ == "__main__":
    main()
