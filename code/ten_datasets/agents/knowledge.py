"""Brief2Model v6: a persistent knowledge graph shared by the SEQUENTIAL searches of one condition (Nov 2026).

Question: does accumulated, validated knowledge help a team more than a single agent? Each condition (fixed_v6* =
team, single_v6* = single agent) runs a CHAIN of searches t01, t02, ... One graph per condition, so each learns only
from its own earlier searches. Conditions: fixed_v6a, fixed_v6b, single_v6a, single_v6b. The v5 rules are unchanged;
only where the starting families come from differs:
  - search 1 (empty graph): exactly v5 option a (the three given families) for *_v6a, or v5 option b (the agents
    choose up to 3 families) for *_v6b;
  - search k > 1: like v5 option a, but the three starting families are the best designs IN THE GRAPH (best mean
    full-length validation mDS within the brief's hard limits, one per design line where possible), and the agents
    also get a summary of earlier searches and validated lessons, plus two tools (query_knowledge, write_lesson).
What goes into the graph (agents.knowledge ingest, after a search ends; mostly automatic, from facts only):
  search nodes (condition, budget used, submitted design), design nodes (exact code + kwargs, size, FLOPs, latency),
  run nodes (VALIDATION scores, epochs, seed), edges run-tests->design, design-derived_from->design,
  search-submitted->design, and lessons that passed a check against the search's own runs.
TEST SCORES ARE NEVER STORED: later searches must not choose designs using the hidden test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import statistics
import time

NOISE, CONFIRMED = 1.5, 0.5        # the v5 noise rule: a lesson's gain must clear run-to-run noise
MAX_LESSONS = 8                    # per search


# ------------------------------------------------------------------------------------------------- storage
class Graph:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.code_dir = os.path.join(os.path.dirname(self.path), os.path.splitext(os.path.basename(path))[0] + "_designs")
        os.makedirs(self.code_dir, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, type TEXT, search TEXT, data TEXT, created REAL);"
            "CREATE TABLE IF NOT EXISTS edges (src TEXT, rel TEXT, dst TEXT, data TEXT, UNIQUE(src, rel, dst));")
        self.db.commit()

    def put(self, nid, typ, search, data):
        self.db.execute("INSERT OR REPLACE INTO nodes VALUES (?,?,?,?,?)", (nid, typ, search, json.dumps(data), time.time()))

    def link(self, src, rel, dst, data=None):
        self.db.execute("INSERT OR IGNORE INTO edges VALUES (?,?,?,?)", (src, rel, dst, json.dumps(data or {})))

    def get(self, nid):
        r = self.db.execute("SELECT id, type, search, data FROM nodes WHERE id=?", (nid,)).fetchone()
        return {"id": r[0], "type": r[1], "search": r[2], **json.loads(r[3])} if r else None

    def nodes(self, typ):
        return [{"id": a, "type": b, "search": c, **json.loads(d)}
                for a, b, c, d in self.db.execute("SELECT id, type, search, data FROM nodes WHERE type=? "
                                                  "ORDER BY created", (typ,))]

    def edges(self, rel, src=None, dst=None):
        q, a = "SELECT src, dst FROM edges WHERE rel=?", [rel]
        if src:
            q, a = q + " AND src=?", a + [src]
        if dst:
            q, a = q + " AND dst=?", a + [dst]
        return self.db.execute(q, a).fetchall()

    def commit(self):
        self.db.commit()


# ------------------------------------------------------------------------------------------------- facts
def _fmt(p: dict) -> str:
    f = lambda v, n: f"{v:.{n}f}" if isinstance(v, (int, float)) else "?"
    p = p or {}
    return f"{f(p.get('params_m'), 2)} M params, {f(p.get('gflops'), 2)} GFLOPs, {f(p.get('latency_ms'), 1)} ms"


def _design_id(code: bytes, kwargs: dict) -> str:
    return "design:" + hashlib.sha256(code + json.dumps(kwargs or {}, sort_keys=True).encode()).hexdigest()[:12]


def design_stats(g: Graph, limits: dict) -> list[dict]:
    """Every design with its full-length validation scores (all searches), profile and whether it meets the limits."""
    from pipeline import selection
    runs = {r["id"]: r for r in g.nodes("run")}
    out = []
    for d in g.nodes("design"):
        sc = [runs[r]["val_mds"] for r, _ in g.edges("tests", dst=d["id"]) if r in runs and runs[r]["full"]
              and isinstance(runs[r].get("val_mds"), (int, float))]
        ok, _ = selection.within_limits(d.get("profile") or {}, limits)
        out.append(dict(d, full_scores=sc, mean=statistics.mean(sc) if sc else None, n=len(sc), within_limits=ok))
    return out


def _root(g: Graph, did: str) -> str:
    seen, cur = set(), did
    while cur not in seen:
        seen.add(cur)
        par = g.edges("derived_from", src=cur)
        if not par:
            return cur
        cur = par[0][1]
    return cur


def top_designs(g: Graph, limits: dict, k: int = 3) -> list[dict]:
    """Best designs within the limits by mean full-length validation mDS; one per design line where possible."""
    cand = sorted([d for d in design_stats(g, limits) if d["mean"] is not None and d["within_limits"]],
                  key=lambda d: -d["mean"])
    picked, roots = [], set()
    for d in cand:
        r = _root(g, d["id"])
        if r not in roots:
            picked.append(d)
            roots.add(r)
        if len(picked) == k:
            return picked
    for d in cand:                         # fewer distinct lines than k: fill with the next best designs
        if d not in picked:
            picked.append(d)
        if len(picked) == k:
            break
    return picked


def ingest(graph_path: str, ws: str) -> str:
    """Add one finished search to the graph (idempotent). Validation results only."""
    import yaml
    from pipeline import selection
    from pipeline.registry import Registry
    g = Graph(graph_path)
    name = os.path.basename(os.path.normpath(ws))
    sid = f"search:{name}"
    if g.get(sid):
        return f"{name}: already in the graph"
    cfg = yaml.safe_load(open(os.path.join(ws, "experiment_config.yaml")))
    full = cfg["protocol"]["epochs"]
    runs_dir = os.path.join(ws, "runs")
    reg = Registry(os.path.join(ws, "registry.sqlite"))
    rows = [r for r in reg.all() if r["status"] == "ok"]
    run_design, key_design = {}, {}
    for r in rows:
        m = (r.get("config") or {}).get("model", {})
        if m.get("type") != "custom":
            continue
        src = os.path.join(runs_dir, r["run_id"], os.path.basename(m.get("file", "")))
        if not os.path.exists(src):
            continue
        code = open(src, "rb").read()
        did = _design_id(code, m.get("kwargs") or {})
        cf = os.path.join(g.code_dir, did.split(":")[1] + ".py")
        if not os.path.exists(cf):
            open(cf, "wb").write(code)
        met = r.get("metrics") or {}
        prof = {k: (met.get("profile") or {}).get(k) for k in ("params_m", "gflops", "latency_ms")}
        if not g.get(did):
            g.put(did, "design", name, {"file": os.path.basename(m["file"]), "code_file": cf,
                                        "kwargs": m.get("kwargs") or {}, "profile": prof, "first_search": name,
                                        "first_run": r["run_id"], "rationale": (r.get("rationale") or "")[:400]})
        run_design[r["run_id"]] = did
        key_design[selection.config_key(r, runs_dir)] = did
        ev = met.get("eval") or {}
        rid = f"run:{name}/{r['run_id']}"
        g.put(rid, "run", name, {"val_mds": ev.get("mds"), "val_miou": ev.get("miou"),
                                 "epochs": met.get("epochs_done"),
                                 "full": met.get("epochs_done") == full or name.endswith("_smoke"),
                                 "seed": (r.get("config") or {}).get("seed"), "gpu_h": (r.get("gpu_seconds") or 0) / 3600})
        g.link(rid, "tests", did)
        g.link(rid, "in", sid)
    # lineage: the single agent's parent is a run id; the team's is a proposal id (via proposals.jsonl)
    prop_design = {}
    pp = os.path.join(ws, "proposals.jsonl")
    if os.path.exists(pp):
        for r in rows:
            pid = (r.get("extra") or {}).get("proposal_id")
            if pid and r["run_id"] in run_design:
                prop_design[pid] = run_design[r["run_id"]]
    import re
    for r in rows:
        par = str((r.get("extra") or {}).get("parent") or "")
        m = re.search(r"(run|prop)_\d{3,}", par)
        par = m.group(0) if m else par
        pd = run_design.get(par) or prop_design.get(par)
        cd = run_design.get(r["run_id"])
        if pd and cd and pd != cd:
            g.link(cd, "derived_from", pd)
    sub = {}
    for f in ("final_submission.json", "trial_summary.json"):
        p = os.path.join(ws, f)
        if os.path.exists(p):
            j = json.load(open(p))
            sub = j.get("submission") or j
            if sub.get("run_id"):
                break
    led = json.load(open(os.path.join(ws, "ledger.json"))) if os.path.exists(os.path.join(ws, "ledger.json")) else {}
    sd = run_design.get(sub.get("run_id"))
    g.put(sid, "search", name, {"condition": name.split("_")[0] + "_" + name.split("_")[1], "dataset":
                                cfg["data"]["dataset"], "gpu_h": led.get("gpu_seconds", 0) / 3600, "runs": len(rows),
                                "submitted_run": sub.get("run_id"), "submitted_val_mds": sub.get("val_score")})
    if sd:
        g.link(sid, "submitted", sd)
    n_l = 0
    lp = os.path.join(ws, "lessons.jsonl")
    if os.path.exists(lp):
        for i, line in enumerate(open(lp)):
            L = json.loads(line)
            if not L.get("accepted"):
                continue
            lid = f"lesson:{name}/{i + 1}"
            g.put(lid, "lesson", name, {k: L[k] for k in ("claim", "topic", "gain", "better", "worse", "n_better",
                                                           "n_worse") if k in L})
            for side in ("better", "worse"):
                g.link(lid, "supported_by", f"run:{name}/{L[side]}")
            n_l += 1
    g.commit()
    return f"{name}: {len(rows)} runs, {len(set(run_design.values()))} designs, {n_l} lessons added"


# ------------------------------------------------------------------------------------------------- texts
def summary_text(g: Graph, limits: dict) -> str:
    searches = g.nodes("search")
    if not searches:
        return ("KNOWLEDGE FROM EARLIER SEARCHES: none yet (this is the first search of the chain). What you learn is "
                "kept for later searches: record checked lessons with write_lesson before you submit.")
    lines = ["KNOWLEDGE FROM EARLIER SEARCHES OF THIS CONDITION (validation results only; test scores are never "
             "stored). Use query_knowledge for details and design code.", "Earlier searches:"]
    for s in searches:
        lines.append(f"  {s['id'].split(':')[1]}: {s['runs']} runs, {s['gpu_h']:.1f} GPU-h, submitted "
                     f"{s.get('submitted_run')} (val mDS {s.get('submitted_val_mds')})")
    lines.append("Best designs so far (mean final-epoch validation mDS of full-length runs, within the brief's limits):")
    for d in sorted(top_designs(g, limits, 6), key=lambda d: -d["mean"]):
        p = d.get("profile") or {}
        lines.append(f"  {d['id']}: {d['mean']:.2f} over {d['n']} run(s) | {_fmt(p)} | first in {d['first_search']} "
                     f"({d['file']})")
    les = g.nodes("lesson")[-15:]
    if les:
        lines.append("Checked lessons (each passed the noise rule on the runs cited):")
        for L in les:
            lines.append(f"  [{L.get('topic', '-')}] {L['claim']} (+{L.get('gain', 0):.2f} mDS, {L['id'].split(':')[1]})")
    lines.append("Before you submit, record what this search learned with write_lesson (checked against your runs; "
                 "accepted lessons are passed to later searches).")
    return "\n".join(lines)


def families_from(g: Graph, limits: dict, dest_dir: str) -> dict:
    """The three starting families for this search (FAMILIES_A format), copied into dest_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    fams = {}
    for name, d in zip(("family_A", "family_B", "family_C"), top_designs(g, limits, 3)):
        fname = f"kg_{name[-1].lower()}_{d['id'].split(':')[1][:8]}.py"
        shutil.copy(d["code_file"], os.path.join(dest_dir, fname))
        p = d.get("profile") or {}
        desc = (f"best design line {name[-1]} from earlier searches ({d['id']}, first in {d['first_search']}): mean "
                f"full-length validation mDS {d['mean']:.2f} over {d['n']} run(s); {_fmt(p)}")
        fams[name] = (fname, desc, d.get("kwargs") or {})
    return fams


# ------------------------------------------------------------------------------------------------- set-up for a search
def setup_search(graph_path: str, ws: str, cfg: dict, start: str = "b") -> str:
    """Called by run_trial for the v6 conditions BEFORE the team is built. start: the chain's option for its FIRST
    search ('a' = the three given v5 families, 'b' = agents choose). Later searches always start from the graph's
    three best designs (v5 option a mechanics). Patches the v5 family list and texts for this process.
    The choice is frozen in the workspace (knowledge_snapshot.json) so a resumed search sees the same knowledge."""
    from pipeline import selection
    from . import prompts_v5 as P5
    from . import team_v5
    snap_p = os.path.join(ws, "knowledge_snapshot.json")
    fam_dir = os.path.join(ws, "kg_families")
    if os.path.exists(snap_p):
        snap = json.load(open(snap_p))
    else:
        g = Graph(graph_path)
        limits, _ = selection.settings(cfg)
        fams = families_from(g, limits, fam_dir) if g.nodes("search") else {}
        snap = {"graph": os.path.abspath(graph_path), "searches_known": [s["id"] for s in g.nodes("search")],
                "families": {k: list(v) for k, v in fams.items()}, "summary": summary_text(g, limits), "start": start,
                "t": time.time()}
        if len(fams) == 3:
            snap.update(option="a", families_from="graph")
        elif not g.nodes("search"):          # first search of the chain: the chain's own starting option
            snap.update(option=start, families_from="v5 given families" if start == "a" else "agents choose")
        else:                                # fewer than three usable designs: the agents choose, with the knowledge
            snap.update(option="b", families_from="agents choose (graph has fewer than 3 usable designs)")
        json.dump(snap, open(snap_p, "w"), indent=1)
    if snap["option"] == "a" and snap.get("families_from") == "graph":
        P5.FAMILIES_A = {k: tuple(v) for k, v in snap["families"].items()}
        team_v5.FAMILY_DIR = fam_dir
    base = P5.families_text
    P5.families_text = lambda option, _b=base, _s=snap["summary"]: _b(option) + "\n\n" + _s
    cfg["knowledge_graph"] = snap["graph"]
    return snap["option"]


# ------------------------------------------------------------------------------------------------- agent tools
def t_query_knowledge(ctx, agent, what="designs", design_id=None):
    from pipeline import selection
    g = Graph(ctx.exp_cfg["knowledge_graph"])
    limits, _ = selection.settings(ctx.exp_cfg)
    if what == "designs":
        rows = sorted(design_stats(g, limits), key=lambda d: -(d["mean"] if d["mean"] is not None else -1))[:15]
        if not rows:
            return "No designs in the knowledge graph yet."
        return "\n".join(f"{d['id']}: mean val mDS {d['mean'] if d['mean'] is None else round(d['mean'], 2)} over "
                         f"{d['n']} full run(s), within limits {d['within_limits']}, profile {d.get('profile')}, "
                         f"first in {d['first_search']}, derived from "
                         f"{[p for _, p in g.edges('derived_from', src=d['id'])] or 'none'}; rationale: "
                         f"{d.get('rationale', '')[:200]}" for d in rows)
    if what == "design":
        d = g.get(design_id or "")
        if not d:
            return f"unknown design {design_id}; use what='designs' for the list."
        return (f"{design_id} (kwargs {json.dumps(d.get('kwargs'))}, profile {d.get('profile')}):\n"
                + open(d["code_file"]).read())
    if what == "lessons":
        les = g.nodes("lesson")
        return "\n".join(f"{L['id']} [{L.get('topic')}]: {L['claim']} (+{L.get('gain')} mDS; better "
                         f"{L.get('better')}, worse {L.get('worse')})" for L in les) or "No lessons yet."
    if what == "searches":
        return "\n".join(json.dumps(s) for s in g.nodes("search")) or "No earlier searches."
    return "what must be one of: designs, design, lessons, searches"


def _scores(ctx, run_id):
    """Full-length validation mDS of every seed of the run's exact configuration (code + kwargs)."""
    from pipeline import selection
    full = ctx.exp_cfg["protocol"]["epochs"]
    r = ctx.registry.get(run_id)
    if not r or r["status"] != "ok" or (r.get("metrics") or {}).get("epochs_done") != full:
        return None
    key = selection.config_key(r, ctx.runner.runs_dir)
    out = []
    for x in ctx.registry.all():
        m = x.get("metrics") or {}
        if (x["status"] == "ok" and m.get("epochs_done") == full
                and selection.config_key(x, ctx.runner.runs_dir) == key):
            v = (m.get("eval") or {}).get("mds")
            if isinstance(v, (int, float)):
                out.append(float(v))
    return out


def t_write_lesson(ctx, agent, claim, topic, better_run, worse_run):
    lp = os.path.join(ctx.workspace, "lessons.jsonl")
    prev = [json.loads(l) for l in open(lp)] if os.path.exists(lp) else []
    if sum(p.get("accepted", False) for p in prev) >= MAX_LESSONS:
        return f"lesson limit reached ({MAX_LESSONS} accepted lessons per search)."
    b, w = _scores(ctx, better_run), _scores(ctx, worse_run)
    rec = {"t": time.time(), "agent": agent, "claim": str(claim)[:500], "topic": str(topic)[:60],
           "better": better_run, "worse": worse_run}
    if not b or not w:
        rec.update(accepted=False, reason="both runs must be completed full-length runs of this search")
    else:
        gain = statistics.mean(b) - statistics.mean(w)
        need = CONFIRMED if min(len(b), len(w)) >= 2 else NOISE
        rec.update(gain=round(gain, 2), n_better=len(b), n_worse=len(w), need=need, accepted=gain >= need,
                   reason="" if gain >= need else f"gain {gain:.2f} mDS is below the noise rule ({need} mDS for "
                   f"{'2+' if need == CONFIRMED else '1'} seed(s)); not stored")
    with open(lp, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return (f"lesson ACCEPTED (+{rec['gain']} mDS, {rec['n_better']} vs {rec['n_worse']} seed(s)); it will be passed "
            f"to later searches." if rec["accepted"] else f"lesson NOT stored: {rec['reason']}")


def add_tools(runner_v3):
    """Give every agent query_knowledge; the lead, the analyst and the single agent also get write_lesson."""
    from .llm import Tool
    from .team_v3 import S, STR
    q = Tool("query_knowledge", "Read the persistent knowledge graph of earlier searches of this condition "
             "(validation results only). what: 'designs' (best designs, scores, size, lineage), 'design' (the code "
             "of one design, give design_id), 'lessons' (checked lessons), 'searches'.",
             S({"what": STR, "design_id": STR}, ["what"]), t_query_knowledge)
    w = Tool("write_lesson", "Record a lesson for LATER searches, e.g. 'adding X to the head improved thin-crack "
             "recall'. Give the full-length run that is better and the one it beat; it is stored only if the gain "
             "clears the noise rule (>= 1.5 mDS single seed, >= 0.5 averaged over >= 2 seeds). At most 8 per search.",
             S({"claim": STR, "topic": STR, "better_run": STR, "worse_run": STR},
               ["claim", "topic", "better_run", "worse_run"]), t_write_lesson)
    agents = getattr(runner_v3, "agents", None) or {"solo": runner_v3.agent}
    for name, a in agents.items():
        a.tools["query_knowledge"] = q
        if name in ("lead", "analyst", "solo"):
            a.tools["write_lesson"] = w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ingest", "show"])
    ap.add_argument("--graph", required=True)
    ap.add_argument("--workspace", nargs="*", default=[])
    ap.add_argument("--scenario", default="edge")
    ap.add_argument("--config", default="configs/experiment.yaml")
    a = ap.parse_args()
    if a.cmd == "ingest":
        for w in a.workspace:
            print(ingest(a.graph, w))
    else:
        import yaml
        from pipeline import selection
        cfg = yaml.safe_load(open(a.config))
        cfg["scenario"] = a.scenario
        print(summary_text(Graph(a.graph), selection.settings(cfg)[0]))
