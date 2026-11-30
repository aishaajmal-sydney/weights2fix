"""Run ONE trial of ONE condition. Every condition gets the same data, runner and budget.

  python run_trial.py --condition single  --trial 1
  python run_trial.py --condition fixed   --trial 1
  python run_trial.py --condition fixed_v2 --trial 1   (fixed team v2: same roles, added process rules)
  python run_trial.py --condition fixed_v3 --trial 1  (eight-agent team, Elyas's design; see agents/team_v3.py)
  python run_trial.py --condition fixed_v3_shared   --trial 1  (ablation: no independent drafting)
  python run_trial.py --condition fixed_v3_noverify --trial 1  (ablation: no code verifier agent)
  python run_trial.py --condition single_v3 --trial 1  (single agent with the same evidence tools and selection rule)
  python run_trial.py --condition fixed_v4 --trial 1  (v3 + explore/commit, leaner team, seeds only at the end)
  python run_trial.py --condition single_v4 --trial 1 (single_v3 + the same seed rule)
  python run_trial.py --condition fixed_v5a --trial 1 (v5 "converge, then refine": lead designer + advisers, noise gate;
                                                      a = three families fixed in advance, b = agents choose <= 3)
  python run_trial.py --condition single_v5a --trial 1 (the same v5 rules for the single agent; also fixed_v5b, single_v5b)
  python run_trial.py --condition meta    --trial 1
  python run_trial.py --condition optuna  --trial 1
  python run_trial.py --condition random  --trial 1

Debugging:
  --fake   simulate training (no GPU; still calls Claude) to test agent orchestration cheaply
  --smoke  real training on a few images with a tiny budget to test the whole pipeline
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time

import yaml

from agents.team import TeamRunner, auto_submit_if_missing, fixed_team_spec, single_agent_spec
from agents.tools import ToolContext
from pipeline.budget import Ledger
from pipeline.registry import Registry
from pipeline.runner import ExperimentRunner

CONDITIONS = ["single", "fixed", "fixed_v2", "fixed_v3", "fixed_v3_shared", "fixed_v3_noverify", "single_v3",
              "fixed_v4", "single_v4", "fixed_v5a", "fixed_v5b", "single_v5a", "single_v5b", "fixed_v6a", "fixed_v6b", "single_v6a", "single_v6b", "meta", "optuna", "random"]


def load_cfg(path: str, smoke: bool) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if smoke:
        cfg = copy.deepcopy(cfg)
        cfg["budget"].update({"gpu_hours": cfg["smoke"]["gpu_hours"], "max_runs": cfg["smoke"]["max_runs"],
                              "per_run_max_hours": cfg["smoke"]["gpu_hours"], "min_run_minutes": 0.5})
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=CONDITIONS, required=True)
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--out", default="results/trials")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted v3 search in its existing "
                    "workspace (runs, proposals, notes, budget kept)")
    ap.add_argument("--brief", default=None, help="brief JSON from agents.intake (same for every condition)")
    ap.add_argument("--knowledge", default=None, help="v6 (fixed_v6a/b, single_v6a/b): the condition's persistent "
                    "knowledge graph (sqlite), read at the start; agents.knowledge ingest adds the search afterwards")
    ap.add_argument("--scenario", default=None, help="deployment scenario, e.g. edge or gpu (used in the "
                    "workspace name and by the Optuna search space)")
    args = ap.parse_args()

    cfg = load_cfg(args.config, args.smoke)
    if args.brief:
        from agents.intake import brief_text
        cfg["human_brief"] = brief_text(args.brief)
        cfg["human_brief_file"] = os.path.abspath(args.brief)
    cfg["scenario"] = args.scenario
    tag = "_fake" if args.fake else ("_smoke" if args.smoke else "")
    scen = f"_{args.scenario}" if args.scenario else ""
    ws = os.path.join(args.out, f"{args.condition}{scen}_t{args.trial:02d}{tag}")
    if args.resume:
        if not (args.condition.startswith(("fixed_v3", "fixed_v4", "fixed_v5", "single_v5", "fixed_v6", "single_v6"))
                or args.condition in ("single_v3", "single_v4")):
            raise SystemExit("--resume is supported for the v3 conditions only")
        if not os.path.exists(os.path.join(ws, "ledger.json")):
            raise SystemExit(f"nothing to resume in {ws}")
        if os.path.exists(os.path.join(ws, "trial_summary.json")):
            raise SystemExit(f"{ws} already finished")
        cfg = yaml.safe_load(open(os.path.join(ws, "experiment_config.yaml")))   # the search's own frozen config
        cfg["llm"].update({k: v for k, v in load_cfg(args.config, False)["llm"].items()
                           if k in ("cache_conversation", "credit_wait_hours")})   # cost-only settings
        with open(os.path.join(ws, "resumed.log"), "a") as f:
            f.write(f"resumed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    elif os.path.exists(ws):
        if not args.overwrite:
            raise SystemExit(f"{ws} exists (use --overwrite to restart it, or --resume to continue it)")
        shutil.rmtree(ws)
    if not args.resume:
        os.makedirs(ws)
        with open(os.path.join(ws, "experiment_config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f)

    b = cfg["budget"]
    ledger = Ledger(os.path.join(ws, "ledger.json"), b["gpu_hours"], b["max_runs"], b["per_run_max_hours"],
                    b["min_run_minutes"], b.get("llm_token_cap"), cfg["llm"].get("price_per_mtok"),
                    wall_hours=b.get("wall_hours"))
    registry = Registry(os.path.join(ws, "registry.sqlite"))
    cfg_path = os.path.abspath(os.path.join(ws, "experiment_config.yaml"))
    runner = ExperimentRunner(ws, cfg, cfg_path, ledger, registry, fake=args.fake, smoke=args.smoke)
    ctx = ToolContext(workspace=ws, exp_cfg=cfg, runner=runner, ledger=ledger, registry=registry)

    t0 = time.time()
    spec = None
    if args.condition in ("optuna", "random"):
        from baselines.optuna_search import run_search
        ledger.set_phase(1.0)
        run_search(ctx, cfg, random_only=args.condition == "random", seed=args.trial)
    else:
        from agents.llm import make_client
        ctx.client = make_client(cfg["llm"])
        if args.condition.startswith(("fixed_v5", "single_v5", "fixed_v6", "single_v6")):
            from agents.team_v5 import SingleV5, TeamV5
            opt = args.condition[-1]
            v6 = "_v6" in args.condition
            if v6:   # v6: starting families and knowledge from the condition's graph (agents/knowledge.py)
                from agents import knowledge
                if not args.knowledge:
                    raise SystemExit("--knowledge <graph.sqlite> is required for the v6 conditions")
                opt = knowledge.setup_search(args.knowledge, ws, cfg, start=opt)
                print(f"v6: knowledge graph {args.knowledge} -> v5 option {opt}", flush=True)
            runner_v3 = SingleV5(ctx, cfg, opt) if args.condition.startswith("single") else TeamV5(ctx, cfg, opt)
            if v6:
                knowledge.add_tools(runner_v3)
            if args.resume:
                print("resuming:", runner_v3.restore(), flush=True)
            info = runner_v3.run()
            spec = {"agents": list(getattr(runner_v3, "agents", {"solo": 1})), "v5": info}
        elif args.condition in ("fixed_v4", "single_v4"):
            from agents.team_v4 import SingleV4, TeamV4
            runner_v3 = SingleV4(ctx, cfg) if args.condition == "single_v4" else TeamV4(ctx, cfg)
            if args.resume:
                print("resuming:", runner_v3.restore(), flush=True)
            info = runner_v3.run()
            spec = {"agents": list(getattr(runner_v3, "agents", {"solo": 1})), "v4": info}
        elif args.condition.startswith("fixed_v3") or args.condition == "single_v3":
            from agents.team_v3 import SingleV3, TeamV3
            mode = {"fixed_v3": "full", "fixed_v3_shared": "shared", "fixed_v3_noverify": "noverify"}.get(args.condition)
            runner_v3 = SingleV3(ctx, cfg) if args.condition == "single_v3" else TeamV3(ctx, cfg, mode)
            if args.resume:
                print("resuming:", runner_v3.restore(), flush=True)
            info = runner_v3.run()
            spec = {"agents": list(getattr(runner_v3, "agents", {"solo": 1})), "v3": info}
        elif args.condition == "meta":
            from agents.meta import MetaOrchestrator
            spec = MetaOrchestrator(ctx, cfg).run()
        else:
            spec = (single_agent_spec() if args.condition == "single"
                    else fixed_team_spec(2 if args.condition == "fixed_v2" else 1))
            ledger.set_phase(1.0)
            team = TeamRunner(ctx, cfg)
            team.run_phase(spec, phase=1)
            team.wrap_up(spec)

    sub = auto_submit_if_missing(ctx)
    summary = {"condition": args.condition, "trial": args.trial, "fake": args.fake, "smoke": args.smoke,
               "wall_hours": (time.time() - t0) / 3600, "gpu_hours_used": ledger.s["gpu_seconds"] / 3600,
               "runs_used": ledger.s["runs"], "tokens": ledger.s["tokens"],
               "per_agent_tokens": ledger.s["per_agent_tokens"], "llm_cost_usd": ledger.llm_cost_usd(),
               "submission": sub, "n_agents": len(spec["agents"]) if spec else 0,
               "brief_file": cfg.get("human_brief_file"), "scenario": args.scenario}
    with open(os.path.join(ws, "trial_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
