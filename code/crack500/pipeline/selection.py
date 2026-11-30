"""Final-selection routine shared by fixed team v3 and single agent v3 (Elyas's selection rule).

Candidates are COMPLETED full-length runs (search.epochs == protocol epochs, status ok, all epochs done).
Runs of the exact same configuration (same model code version + same kwargs) form one candidate; its score
is the FINAL-EPOCH validation mDS averaged over all completed seeds. A candidate is eligible if it meets the
brief's hard limits (selection.hard_limits[scenario] in the experiment config). Allowed accuracy trade-offs
are judged against the BEST eligible candidate (tie band selection.tie_band_mds[scenario]), so downgrades
cannot be chained.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics


def code_sha(path: str) -> str | None:
    if not path or not os.path.exists(path):
        return None
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def config_key(run: dict, runs_dir: str) -> str:
    """Identity of a configuration: model code version + kwargs (seed and epochs excluded)."""
    extra = run.get("extra") or {}
    m = (run.get("config") or {}).get("model", {})
    if m.get("type") == "custom":
        sha = extra.get("code_sha") or code_sha(os.path.join(runs_dir, run["run_id"], os.path.basename(m.get("file", ""))))
        ident = f"{m.get('file')}@{sha}"
    else:
        ident = f"smp:{m.get('arch')}/{m.get('encoder')}/{m.get('pretrained')}"
    return ident + " " + json.dumps(m.get("kwargs") or {}, sort_keys=True)


def settings(exp_cfg: dict) -> tuple[dict, float]:
    sel = exp_cfg.get("selection") or {}
    scen = exp_cfg.get("scenario") or "default"
    limits = (sel.get("hard_limits") or {}).get(scen) or {}
    band = (sel.get("tie_band_mds") or {}).get(scen, sel.get("tie_band_mds_default", 0.5))
    return limits, float(band)


def within_limits(profile: dict, limits: dict) -> tuple[bool, list[str]]:
    bad = []
    for k, v in limits.items():
        x = (profile or {}).get(k)
        if not isinstance(x, (int, float)):
            bad.append(f"{k} unknown")
        elif x > v:
            bad.append(f"{k} {x:.2f} > {v}")
    return not bad, bad


def candidates(registry, exp_cfg: dict, runs_dir: str) -> list[dict]:
    full = exp_cfg["protocol"]["epochs"]
    limits, _ = settings(exp_cfg)
    groups: dict[str, dict] = {}
    for r in registry.all():
        m = r.get("metrics") or {}
        if r["status"] != "ok" or (r["config"] or {}).get("search", {}).get("epochs") != full \
                or m.get("epochs_done") != full:
            continue
        key = config_key(r, runs_dir)
        g = groups.setdefault(key, {"key": key, "runs": [], "seeds": [], "scores": [], "profile": m.get("profile") or {}})
        g["runs"].append(r["run_id"])
        g["seeds"].append(r["config"].get("seed"))
        g["scores"].append(m.get("eval", {}).get("mds"))
        g["author"] = (r.get("extra") or {}).get("author", r["agent"])
        g["proposal"] = (r.get("extra") or {}).get("proposal_id")
    out = []
    for g in groups.values():
        s = [x for x in g["scores"] if isinstance(x, (int, float))]
        g["mean_val_mds"] = statistics.mean(s) if s else None
        g["seed_std"] = statistics.stdev(s) if len(s) > 1 else None
        g["n_seeds"] = len(s)
        g["eligible"], g["limit_issues"] = within_limits(g["profile"], limits)
        out.append(g)
    out.sort(key=lambda g: g["mean_val_mds"] or -1, reverse=True)
    return out


def table(registry, exp_cfg: dict, runs_dir: str) -> dict:
    limits, band = settings(exp_cfg)
    cands = candidates(registry, exp_cfg, runs_dir)
    best = next((g for g in cands if g["eligible"]), None)
    rows = []
    for g in cands:
        p = g["profile"]
        rows.append({"config": g["key"], "runs": g["runs"], "seeds": g["seeds"], "n_seeds": g["n_seeds"],
                     "mean_final_val_mds": round(g["mean_val_mds"], 2) if g["mean_val_mds"] is not None else None,
                     "seed_std": round(g["seed_std"], 2) if g["seed_std"] is not None else None,
                     "params_m": p.get("params_m"), "gflops": p.get("gflops"), "latency_ms": p.get("latency_ms"),
                     "eligible": g["eligible"], "limit_issues": g["limit_issues"],
                     "within_tie_band_of_best": bool(best and g["eligible"] and g["mean_val_mds"] is not None
                                                     and g["mean_val_mds"] >= best["mean_val_mds"] - band),
                     "author": g.get("author"), "proposal": g.get("proposal")})
    return {"rule": ("Candidates = completed full-length runs. Score = final-epoch validation mDS averaged over all "
                     "completed seeds of the exact configuration. Eligible = within the brief's hard limits. A "
                     f"cheaper candidate may be chosen only if it is within {band} mDS of the BEST eligible "
                     "candidate (never of the current choice), following the brief's tie rules."),
            "hard_limits": limits, "tie_band_mds": band,
            "best_eligible": best["key"] if best else None,
            "best_eligible_mean": round(best["mean_val_mds"], 2) if best else None,
            "candidates": rows}


def check_submission(registry, exp_cfg: dict, runs_dir: str, run_id: str) -> str | None:
    """Return None if run_id may be submitted under the rule, else the reason it may not."""
    _, band = settings(exp_cfg)
    cands = candidates(registry, exp_cfg, runs_dir)
    if not cands:
        return None   # no completed full-length run exists: the final submission is always allowed
    mine = next((g for g in cands if run_id in g["runs"]), None)
    if mine is None:
        return (f"{run_id} is not a completed {exp_cfg['protocol']['epochs']}-epoch run. Select from completed "
                f"full-length candidates (see selection_table).")
    if not mine["eligible"]:
        if any(g["eligible"] for g in cands):
            return f"{run_id} breaks the brief's hard limits ({'; '.join(mine['limit_issues'])})."
        return None
    best = next(g for g in cands if g["eligible"])
    if mine["mean_val_mds"] < best["mean_val_mds"] - band:
        return (f"{run_id}'s configuration scores {mine['mean_val_mds']:.2f} (mean over {mine['n_seeds']} seeds), "
                f"more than {band} mDS below the best eligible candidate ({best['mean_val_mds']:.2f}, runs "
                f"{best['runs']}). Choose that one or a candidate within the tie band.")
    return None
