"""Fixed team v3: Elyas's eight-agent design (research lead + data specialist + literature specialist + three
independent designers + code verifier + experimental analyst), and the matched single agent v3.

Coordination is event-driven and SEQUENTIAL (one agent session at a time, one training run at a time):
  - the lead runs in sessions; its tools start the other agents' sessions (ask_agent, request_proposals,
    verify_proposal) and paid training (run_proposal, lead only);
  - designers draft in separate sessions; a designer cannot see another designer's unreleased draft or model
    files; drafts are released together, then one critique round;
  - verification = automatic code checks + the verifier agent; failures are routed back to the author for
    repair (at most `max_repair_rounds`), then re-verified;
  - after every run the analyst reports immediately; the report is returned to the lead with the result;
  - every proposal, critique, recommendation and decision is an append-only event (proposals.jsonl, items.jsonl);
    every run carries an evidence record (author, proposal, parent, hypothesis, code version, data version, seed,
    epochs, actual cost) in the registry.
Ablations (same everything else):
  shared   -> no independent drafting: designers see earlier drafts, proposals released immediately, no critique
  noverify -> no verifier agent: automatic checks only (the same gate the single agent v3 has)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

from pipeline import selection
from pipeline.budget import BudgetExceeded

from . import evidence, prompts_v3 as P
from .llm import ClaudeAgent, Tool
from .prompts import task_brief
from .tools import CATALOG, t_write_model, t_read_model, t_check_model

DESIGNERS = ["designer_a", "designer_b", "designer_c"]
TEAM = ["lead", "data_specialist", "literature_specialist", *DESIGNERS, "verifier", "analyst"]
S = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
STR, INT = {"type": "string"}, {"type": "integer"}


def _j(x):
    return json.dumps(x, indent=1, default=str)


# --------------------------------------------------------------------------------------------------------------
# append-only stores
# --------------------------------------------------------------------------------------------------------------
class EventStore:
    """Append-only JSONL; the current state of an item is the fold of its events."""

    def __init__(self, path, prefix):
        self.path, self.prefix = path, prefix

    def _events(self):
        if not os.path.exists(self.path):
            return []
        return [json.loads(l) for l in open(self.path) if l.strip()]

    def append(self, ev: dict):
        ev = dict(ev, t=time.time())
        with open(self.path, "a") as f:
            f.write(json.dumps(ev, default=str) + "\n")

    def new_id(self):
        n = len({e["id"] for e in self._events() if e.get("op") == "create"})
        return f"{self.prefix}_{n + 1:03d}"

    def all(self) -> dict[str, dict]:
        state: dict[str, dict] = {}
        for e in self._events():
            if e["op"] == "create":
                state[e["id"]] = dict(e["data"], id=e["id"], history=[])
            elif e["id"] in state:
                it = state[e["id"]]
                if e["op"] == "update":
                    it.update(e["data"])
                elif e["op"] == "append":
                    it.setdefault(e["field"], []).append(e["data"])
                it["history"].append({k: e[k] for k in ("op", "t") if k in e} | {"by": e.get("by")})
        return state

    def get(self, i):
        return self.all().get(i)


def data_version(exp_cfg) -> str:
    D = exp_cfg["data"]
    h = hashlib.sha256()
    for k in ("train_list", "val_list"):
        p = os.path.join(D["data_root"], D[k])
        h.update(open(p, "rb").read() if os.path.exists(p) else k.encode())
    return h.hexdigest()[:12]


# --------------------------------------------------------------------------------------------------------------
# shared helpers used by both the team and the single agent
# --------------------------------------------------------------------------------------------------------------
class Base:
    def __init__(self, ctx, exp_cfg):
        self.ctx, self.cfg = ctx, exp_cfg
        self.tcfg = exp_cfg.get("team_v3", {})
        self.acfg = exp_cfg["agents"]
        self.limits, self.band = selection.settings(exp_cfg)
        self.data_ver = data_version(exp_cfg)
        ctx.extra["v3"] = self
        self.items = EventStore(os.path.join(ctx.workspace, "items.jsonl"), "rec")
        self.checks_used = 0
        self.resumed = False

    # ---- state that must survive a restart (--resume) ----
    def mark_passed(self, sha):
        if not sha:
            return
        ps = self.ctx.extra.setdefault("passed_sha", set())
        ps.add(sha)
        json.dump(sorted(ps), open(os.path.join(self.ctx.workspace, "passed_sha.json"), "w"))

    def restore(self):
        """Rebuild in-memory state from the files of an interrupted search (nothing is re-run)."""
        ws = self.ctx.workspace
        self.resumed = True
        p = os.path.join(ws, "model_owners.json")
        if os.path.exists(p):
            self.owner.update(json.load(open(p)))
        ps = self.ctx.extra.setdefault("passed_sha", set())
        p = os.path.join(ws, "passed_sha.json")
        if os.path.exists(p):
            ps.update(json.load(open(p)))
        for r in self.ctx.registry.all():                     # code that was trained had passed the checks
            if (r.get("extra") or {}).get("code_sha"):
                ps.add(r["extra"]["code_sha"])
        if hasattr(self, "props"):
            for pr in self.props.all().values():
                for v in pr.get("verifications", []):
                    if (v.get("auto") or {}).get("passed"):
                        ps.add(v["auto"].get("code_sha"))
                if pr.get("verified_sha"):
                    ps.add(pr["verified_sha"])
            self.round = max([pr.get("round", 0) for pr in self.props.all().values()] or [0])
            self.release_drafts()        # a drafting round cut off by the interruption: release what exists
        # usage counters (model checks, literature searches) from the transcripts
        checks = profile = 0
        tdir = os.path.join(ws, "transcripts")
        for fn in (os.listdir(tdir) if os.path.isdir(tdir) else []):
            for line in open(os.path.join(tdir, fn)):
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("kind") == "tool":
                    n = e["data"].get("name")
                    checks += n == "run_checks"
                    profile += n == "check_model"
        if hasattr(self, "props"):
            checks += sum(len(pr.get("verifications", [])) for pr in self.props.all().values())
        self.checks_used, self.ctx.profile_calls = checks, profile
        lit = os.path.join(ws, "literature.jsonl")
        self.ctx.extra["lit_calls"] = sum(1 for _ in open(lit)) if os.path.exists(lit) else 0
        ps.discard(None)
        json.dump(sorted(ps), open(os.path.join(ws, "passed_sha.json"), "w"))
        return {"passed_code_versions": len(ps), "model_checks_used": checks + profile,
                "literature_searches_used": self.ctx.extra["lit_calls"], "runs_so_far": self.ctx.ledger.s["runs"]}

    RESUME_NOTICE = ("NOTICE: this search was interrupted (the API credit ran out) and has now been resumed. Nothing was "
                     "lost: runs, proposals, notes, decisions and the budget used so far are as before. Continue the work.")

    # ---- model checks (shared 80-call cap for check_model + run_checks) ----
    def _cap_ok(self):
        cap = self.cfg["budget"].get("max_profile_calls", 80)
        used = self.ctx.profile_calls + self.checks_used
        return used < cap, cap

    def auto_check(self, agent, model_file, kwargs=None) -> dict:
        ok, cap = self._cap_ok()
        if not ok:
            return {"passed": False, "failures": [f"model check limit reached ({cap} per search)"], "warnings": []}
        self.checks_used += 1
        cfg = {"model": {"type": "custom", "file": model_file, "kwargs": kwargs or {}}, "search": {"epochs": 1}}
        res = self.ctx.runner.verify(cfg, agent=agent, limits=self.limits)
        res["code_sha"] = selection.code_sha(os.path.join(self.ctx.runner.models_dir, os.path.basename(model_file)))
        return res

    def file_sha(self, model_file):
        return selection.code_sha(os.path.join(self.ctx.runner.models_dir, os.path.basename(model_file)))

    # ---- spending summary for the planning rule (exploration / refinement / confirmation) ----
    def spend_text(self):
        full = self.cfg["protocol"]["epochs"]
        rows = self.ctx.registry.all()
        short = [r for r in rows if (r["config"] or {}).get("search", {}).get("epochs") != full]
        longr = [r for r in rows if (r["config"] or {}).get("search", {}).get("epochs") == full]
        h = lambda rs: sum(r["gpu_seconds"] for r in rs) / 3600
        ok_full = [r for r in longr if r["status"] == "ok"]
        mean_full = (h(ok_full) / len(ok_full)) if ok_full else None
        return (f"Spending so far: {len(short)} short runs ({h(short):.2f} GPU-h), {len(longr)} full-length runs "
                f"({h(longr):.2f} GPU-h)" + (f"; measured cost of one full run: {mean_full:.2f} GPU-h." if mean_full
                                              else "; no completed full-length run yet."))

    def stall_notice(self, k=4):
        rows = [r for r in self.ctx.registry.all() if r["status"] == "ok"]
        if len(rows) < k + 2:
            return ""
        def best_at(rs, ep):
            v = [r["val_score"] for r in rs if (r["config"]["search"]["epochs"] == ep and r["val_score"] is not None)]
            return max(v) if v else None
        improved = False
        for r in rows[-k:]:
            ep = r["config"]["search"]["epochs"]
            before = best_at(rows[:rows.index(r)], ep)
            if before is None or (r["val_score"] or -1) > before:
                improved = True
        return ("" if improved else f"NOTICE: progress has stalled: none of the last {k} runs improved on the best "
                f"earlier run with the same number of epochs. Ask for a new explanation or a new design family.")

    def run_record(self, author, proposal_id, parent, hypothesis, model_file, epochs, seed):
        return {"author": author, "proposal_id": proposal_id, "parent": parent, "hypothesis": hypothesis,
                "code_file": model_file, "code_sha": self.file_sha(model_file), "data_version": self.data_ver,
                "split": f"{self.cfg['data']['train_list']}/{self.cfg['data']['val_list']}", "epochs": epochs,
                "seed": seed}

    def submit(self, agent, run_id, justification):
        why = selection.check_submission(self.ctx.registry, self.cfg, self.ctx.runner.runs_dir, run_id)
        if why:
            return "NOT SUBMITTED: " + why
        r = self.ctx.registry.get(run_id)
        if not r or r["status"] != "ok":
            return f"{run_id} is not a successful run"
        tab = selection.table(self.ctx.registry, self.cfg, self.ctx.runner.runs_dir)
        json.dump({"run_id": run_id, "agent": agent, "justification": justification, "val_score": r["val_score"],
                   "selection_table": tab, "gpu_h_used": self.ctx.ledger.s["gpu_seconds"] / 3600, "auto": False,
                   "t": time.time()}, open(self.ctx.submission_path, "w"), indent=2)
        return f"submitted {run_id} (the last submission counts)"

    def auto_submit(self):
        """Always allow a final submission: best eligible candidate under the rule, else best validation run."""
        if os.path.exists(self.ctx.submission_path):
            return
        tab = selection.table(self.ctx.registry, self.cfg, self.ctx.runner.runs_dir)
        best = next((c for c in tab["candidates"] if c["eligible"]), None)
        rid = best["runs"][0] if best else (self.ctx.registry.best() or {}).get("run_id")
        if rid:
            r = self.ctx.registry.get(rid)
            json.dump({"run_id": rid, "agent": "auto", "auto": True, "val_score": r["val_score"],
                       "justification": "no explicit submission; chosen automatically by the selection rule",
                       "selection_table": tab}, open(self.ctx.submission_path, "w"), indent=2)

    def open_items_text(self):
        its = [i for i in self.items.all().values() if not i.get("decision")]
        props = [p for p in getattr(self, "props", None).all().values()
                 if p.get("status") in ("released", "verified") and not p.get("decision")] if hasattr(self, "props") else []
        if not its and not props:
            return "Open items: none."
        lines = ["Open items awaiting a decision (accept / reject with reason / defer):"]
        lines += [f"- {i['id']} from {i['by']}: {i['text'][:160]}" for i in its[-15:]]
        lines += [f"- {p['id']} ({p['author']}, {p['status']}): {p['title'][:120]}" for p in props[-15:]]
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# tool implementations (fn(ctx, agent, **inputs)); `V(ctx)` is the coordinator
# --------------------------------------------------------------------------------------------------------------
V = lambda ctx: ctx.extra["v3"]

_PLAN = re.compile(r"around 6 GPU-hours for exploration \(short screening runs\), 12 for refinement and 6 for")


def scale_plan(text: str, exp_cfg: dict) -> str:
    """The 6/12/6 planning guide is 1/4, 1/2, 1/4 of the GPU budget; scale it if the budget is not 24 GPU-h."""
    g = float(exp_cfg["budget"]["gpu_hours"])
    if abs(g - 24.0) < 1e-9:
        return text
    f = lambda x: f"{x:g}"
    return _PLAN.sub(f"around {f(g / 4)} GPU-hours for exploration (short screening runs), {f(g / 2)} for refinement "
                     f"and {f(g / 4)} for", text)


def budget_note(exp_cfg: dict) -> str:
    """When this search's budget differs from the frozen brief's (24 GPU-h, 30 runs), say so explicitly."""
    b = exp_cfg["budget"]
    if abs(float(b["gpu_hours"]) - 24.0) < 1e-9 and int(b["max_runs"]) == 30:
        return ""
    return (f"NOTE: this search has a budget of {b['gpu_hours']:g} GPU-hours and {b['max_runs']} training runs. This "
            f"replaces the 24 GPU-hours / 30 runs stated in the brief. All other rules are unchanged.\n")


def t_run_checks(ctx, agent, model_file, kwargs=None):
    v = V(ctx)
    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs or "{}")
    if not v.can_read(agent, model_file):
        return "you cannot use another designer's unreleased model file"
    res = v.auto_check(agent, model_file, kwargs)
    if res.get("passed"):
        v.mark_passed(res.get("code_sha"))
    return _j(res)


def t_selection_table(ctx, agent):
    return _j(selection.table(ctx.registry, ctx.exp_cfg, ctx.runner.runs_dir))


def t_submit_final_v3(ctx, agent, run_id, justification=""):
    return V(ctx).submit(agent, run_id, justification)


def t_recommend(ctx, agent, text, about=""):
    v = V(ctx)
    i = v.items.new_id()
    v.items.append({"op": "create", "id": i, "by": agent, "data": {"by": agent, "text": text[:3000], "about": about}})
    return f"recorded {i}; the lead must accept, reject or defer it"


def t_view_samples(ctx, agent, split="val", n=4, run_id="", which="worst", seed=0):
    return evidence.view_samples(ctx, agent, split=split, n=n, run_id=run_id or None, which=which, seed=seed)


def t_error_summary(ctx, agent, run_id):
    return evidence.error_summary(ctx, agent, run_id)


def t_compare_errors(ctx, agent, run_a, run_b):
    return evidence.compare_errors(ctx, agent, run_a, run_b)


def t_write_model_v3(ctx, agent, filename, code):
    v = V(ctx)
    owner = v.owner.get(filename)
    if owner and owner != agent:
        return f"{filename} belongs to {owner}; write your design to a new file name"
    v.owner[filename] = agent
    json.dump(v.owner, open(os.path.join(ctx.workspace, "model_owners.json"), "w"), indent=1)
    return t_write_model(ctx, agent, filename, code)


def t_read_model_v3(ctx, agent, filename):
    if not V(ctx).can_read(agent, filename):
        return "this file belongs to another designer's unreleased draft"
    return t_read_model(ctx, agent, filename)


def t_check_model_v3(ctx, agent, config):
    if isinstance(config, str):
        config = json.loads(config)
    f = (config.get("model") or {}).get("file", "")
    if f and not V(ctx).can_read(agent, f):
        return "you cannot use another designer's unreleased model file"
    v = V(ctx)
    cache = getattr(v, "profile_cache", None)
    key = None
    if cache is not None and f:
        key = f"{v.file_sha(f)} {json.dumps(config.get('model', {}).get('kwargs') or {}, sort_keys=True)}"
        if key in cache:
            return cache[key] + "\n(cached: identical code was already profiled; not charged)"
    ok, cap = v._cap_ok()
    if not ok:
        return f"model check limit reached ({cap} per search)"
    out = t_check_model(ctx, agent, config)
    if key is not None and '"status": "ok"' in out:
        cache[key] = out
    return out


# ---- designers ----
def t_submit_proposal(ctx, agent, title, hypothesis, parent, expected_benefit, expected_cost, falsifier,
                      model_file, kwargs=None):
    v = V(ctx)
    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs or "{}")
    if v.owner.get(model_file) != agent:
        return f"{model_file} is not a model file you wrote (write_model first)"
    sha = v.file_sha(model_file)
    if sha not in ctx.extra.get("passed_sha", set()):
        return "run_checks must pass on the current version of this file before you submit it"
    if hasattr(v, "parent_problem"):
        why = v.parent_problem(agent, parent)
        if why:
            return why
    pid = v.props.new_id()
    v.props.append({"op": "create", "id": pid, "by": agent, "data": {
        "author": agent, "round": v.round, "title": title, "hypothesis": hypothesis, "parent": parent,
        "expected_benefit": expected_benefit, "expected_cost": expected_cost, "falsifier": falsifier,
        "model_file": model_file, "kwargs": kwargs or {}, "code_sha": sha,
        "status": "released" if v.mode == "shared" else "draft", "runs": [], "critiques": []}})
    return f"proposal {pid} submitted" + ("" if v.mode == "shared" else " (private until all drafts are released)")


def t_update_proposal(ctx, agent, proposal_id, model_file, note, kwargs=None):
    v = V(ctx)
    p = v.props.get(proposal_id)
    if not p or p["author"] != agent:
        return "you can only update your own proposals"
    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs or "{}")
    if v.owner.get(model_file) != agent:
        return f"{model_file} is not a model file you wrote"
    sha = v.file_sha(model_file)
    if sha not in ctx.extra.get("passed_sha", set()):
        return "run_checks must pass on the current version of this file first"
    v.props.append({"op": "update", "id": proposal_id, "by": agent, "data": {
        "model_file": model_file, "kwargs": kwargs if kwargs is not None else p["kwargs"], "code_sha": sha,
        "status": "repaired" if p["status"] in ("failed_verification",) else p["status"], "verified_sha": None}})
    v.props.append({"op": "append", "id": proposal_id, "by": agent, "field": "notes", "data": note[:2000]})
    return f"{proposal_id} updated"


def t_read_proposals(ctx, agent, ids=""):
    v = V(ctx)
    want = [x.strip() for x in ids.split(",") if x.strip()] if ids else None
    rows = [p for p in v.props.all().values() if v.can_see(agent, p) and (not want or p["id"] in want)]
    if not rows:
        return "no proposals visible to you yet"
    return "\n\n".join(v.proposal_text(p) for p in rows[-12:])


def t_post_critique(ctx, agent, proposal_id, text):
    v = V(ctx)
    p = v.props.get(proposal_id)
    if not p or not v.can_see(agent, p) or p["author"] == agent:
        return "you can critique only other designers' released proposals"
    if not v.critique_open:
        return "the critique round is closed"
    v.props.append({"op": "append", "id": proposal_id, "by": agent, "field": "critiques",
                    "data": {"by": agent, "text": text[:2000]}})
    return "critique recorded"


# ---- verifier ----
def t_submit_verdict(ctx, agent, proposal_id, verdict, issues=None):
    V(ctx).pending_verdict = {"proposal_id": proposal_id, "verdict": verdict, "issues": issues or []}
    return "verdict recorded"


# ---- lead ----
def t_ask_agent(ctx, agent, agent_name, task):
    v = V(ctx)
    allowed = getattr(v, "askable", ["data_specialist", "literature_specialist", "analyst"] + DESIGNERS)
    if agent_name not in allowed:
        return f"agent_name must be one of {allowed}"
    if agent_name in DESIGNERS:
        task += ("\n(This is not an independent drafting round: released proposals are visible to you. If you "
                 "produce a new design, submit it with submit_proposal; it is released immediately.)")
        v.adhoc = True
    try:
        return f"REPORT FROM {agent_name}:\n" + v.session(agent_name, f"Task from the lead:\n{task}")
    finally:
        v.adhoc = False
        v.release_drafts()


def t_request_proposals(ctx, agent, designers, focus):
    return V(ctx).request_proposals(designers, focus)


def t_verify_proposal(ctx, agent, proposal_id):
    return V(ctx).verify_proposal(proposal_id)


def t_run_proposal(ctx, agent, proposal_id, epochs, seed=42, rationale=""):
    return V(ctx).run_proposal(proposal_id, epochs, seed, rationale)


def t_record_decision(ctx, agent, item_id, decision, reason):
    v = V(ctx)
    if decision not in ("accept", "reject", "defer"):
        return "decision must be accept, reject or defer"
    d = {"decision": decision, "reason": reason[:2000], "by": agent}
    if item_id.startswith("prop_") and v.props.get(item_id):
        v.props.append({"op": "update", "id": item_id, "by": agent, "data": {"decision": d}})
        if decision == "reject":
            v.props.append({"op": "update", "id": item_id, "by": agent, "data": {"status": "rejected"}})
    elif item_id.startswith("rec_") and v.items.get(item_id):
        v.items.append({"op": "update", "id": item_id, "by": agent, "data": {"decision": d}})
    elif re.fullmatch(r"run_\d{3,}", item_id) and v.ctx.registry.get(item_id):
        v.items.append({"op": "create", "id": v.items.new_id(), "by": agent,
                        "data": {"by": agent, "text": f"next decision after {item_id}", "about": item_id,
                                 "decision": d}})
    else:
        return f"unknown item {item_id}"
    return f"{decision} recorded for {item_id}"


def t_list_open_items(ctx, agent):
    return V(ctx).open_items_text()


def t_finish_search(ctx, agent, reason):
    if not os.path.exists(ctx.submission_path):
        return "call submit_final first"
    V(ctx).finished = reason
    return "the search will end after this session"


# ---- single agent v3: training gated by the automatic checks ----
def t_run_experiment_v3(ctx, agent, model_file, epochs, rationale, parent="none", seed=42, kwargs=None):
    v = V(ctx)
    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs or "{}")
    sha = v.file_sha(model_file)
    if sha is None:
        return f"no model file {model_file}"
    if sha not in ctx.extra.get("passed_sha", set()):
        return "this version of the file has not passed run_checks; run it first"
    cfg = {"model": {"type": "custom", "file": model_file, "kwargs": kwargs or {}}, "search": {"epochs": int(epochs)},
           "seed": int(seed)}
    if hasattr(v, "seed_gate"):
        why = v.seed_gate(cfg)
        if why:
            return why
    extra = v.run_record(agent, None, parent, rationale, model_file, int(epochs), int(seed))
    try:
        out = ctx.runner.run(cfg, agent=agent, rationale=rationale, extra=extra)
    except BudgetExceeded as e:
        return _j({"status": "budget_exhausted", "message": str(e)})
    if out.get("status") in ("ok", "failed"):
        ctx.runs_this_session += 1
    return _j(out)


_SPEC = {
    "run_checks": ("Automatic code checks of a model file (build, output shape, finite outputs, gradients, "
                   "parameters and FLOPs against the brief's hard limits). Counts toward the model-check limit.",
                   S({"model_file": STR, "kwargs": {"type": "object"}}, ["model_file"]), t_run_checks),
    "selection_table": ("Final-selection candidates under the selection rule (completed full-length runs, "
                        "final-epoch validation mDS averaged over seeds, limits, tie band).", S({}), t_selection_table),
    "submit_final": ("Submit the final run (must satisfy the selection rule).",
                     S({"run_id": STR, "justification": STR}, ["run_id", "justification"]), t_submit_final_v3),
    "recommend": ("Record a recommendation or finding; the lead must accept, reject or defer it.",
                  S({"text": STR, "about": STR}, ["text"]), t_recommend),
    "view_samples": ("Look at images: training/validation images with labels (split, n<=4, seed), or a run's "
                     "validation predictions as overlays (run_id, which = worst | fixed | random).",
                     S({"split": {"type": "string", "enum": ["train", "val"]}, "n": INT, "run_id": STR,
                        "which": {"type": "string", "enum": ["worst", "fixed", "random"]}, "seed": INT}),
                     t_view_samples),
    "error_summary": ("Per-image validation Dice distribution and worst images of a run.", S({"run_id": STR}, ["run_id"]),
                      t_error_summary),
    "compare_errors": ("Per-image comparison of two runs: which validation images improved or got worse.",
                       S({"run_a": STR, "run_b": STR}, ["run_a", "run_b"]), t_compare_errors),
    "write_model": ("Write a Python model file defining build_model(**kwargs) -> torch.nn.Module.",
                    S({"filename": STR, "code": STR}, ["filename", "code"]), t_write_model_v3),
    "read_model": ("Read a model file.", S({"filename": STR}, ["filename"]), t_read_model_v3),
    "check_model": (CATALOG["check_model"].description, CATALOG["check_model"].input_schema, t_check_model_v3),
    "submit_proposal": ("Submit a design proposal (after run_checks passed on its model file).",
                        S({"title": STR, "hypothesis": STR, "parent": STR, "expected_benefit": STR,
                           "expected_cost": STR, "falsifier": STR, "model_file": STR, "kwargs": {"type": "object"}},
                          ["title", "hypothesis", "parent", "expected_benefit", "expected_cost", "falsifier",
                           "model_file"]), t_submit_proposal),
    "update_proposal": ("Repair or revise one of your proposals (new code version must pass run_checks).",
                        S({"proposal_id": STR, "model_file": STR, "note": STR, "kwargs": {"type": "object"}},
                          ["proposal_id", "model_file", "note"]), t_update_proposal),
    "read_proposals": ("Read proposals visible to you (optionally ids='prop_001,prop_002').", S({"ids": STR}),
                       t_read_proposals),
    "post_critique": ("Critique another designer's released proposal (critique round only).",
                      S({"proposal_id": STR, "text": STR}, ["proposal_id", "text"]), t_post_critique),
    "submit_verdict": ("Give your verdict on the proposal's code: pass, or fail with concrete defects.",
                       S({"proposal_id": STR, "verdict": {"type": "string", "enum": ["pass", "fail"]},
                          "issues": {"type": "array", "items": STR}}, ["proposal_id", "verdict"]), t_submit_verdict),
    "ask_agent": ("Give a task to data_specialist, literature_specialist, analyst or a designer; returns its report.",
                  S({"agent_name": STR, "task": STR}, ["agent_name", "task"]), t_ask_agent),
    "request_proposals": ("Independent drafting round: the listed designers draft privately from the same "
                          "evidence; proposals are released together, then one critique round.",
                          S({"designers": {"type": "array", "items": {"type": "string", "enum": DESIGNERS}},
                             "focus": STR}, ["designers", "focus"]), t_request_proposals),
    "verify_proposal": ("Verify a proposal's code (automatic checks + code verifier); failures are routed to "
                        "the author for repair and re-verified.", S({"proposal_id": STR}, ["proposal_id"]),
                        t_verify_proposal),
    "run_proposal": ("Train a VERIFIED proposal with the fixed protocol (costs GPU budget; sequential). The "
                     "analyst reports on the result immediately.",
                     S({"proposal_id": STR, "epochs": INT, "seed": INT, "rationale": STR},
                       ["proposal_id", "epochs", "rationale"]), t_run_proposal),
    "record_decision": ("Accept, reject (with reason) or defer a proposal (prop_), recommendation (rec_), or "
                        "record the next decision after a run (run_).",
                        S({"item_id": STR, "decision": {"type": "string", "enum": ["accept", "reject", "defer"]},
                           "reason": STR}, ["item_id", "decision", "reason"]), t_record_decision),
    "list_open_items": ("Proposals and recommendations still awaiting a decision.", S({}), t_list_open_items),
    "finish_search": ("End the search (after submit_final) when no useful affordable experiment remains.",
                      S({"reason": STR}, ["reason"]), t_finish_search),
    "run_experiment": ("Train a model file that passed run_checks in its current version, with the fixed protocol "
                       "(costs GPU budget; sequential). Returns validation results and efficiency.",
                       S({"model_file": STR, "epochs": INT, "rationale": STR, "parent": STR, "seed": INT,
                          "kwargs": {"type": "object"}}, ["model_file", "epochs", "rationale"]), t_run_experiment_v3),
}
V3_TOOLS = {n: Tool(n, d, s, f) for n, (d, s, f) in _SPEC.items()}


def v3_tools(names):
    return [V3_TOOLS[n] if n in V3_TOOLS else CATALOG[n] for n in names]


COMMON = ["get_task_info", "budget_status", "read_notes", "list_runs", "get_results"]
TOOLS = {
    "lead": COMMON + ["write_note", "read_literature", "read_proposals", "ask_agent", "request_proposals",
                      "verify_proposal", "run_proposal", "record_decision", "list_open_items", "selection_table",
                      "submit_final", "finish_search", "error_summary"],
    "data_specialist": COMMON + ["check_data", "view_samples", "error_summary", "compare_errors", "recommend",
                                 "read_proposals"],
    "literature_specialist": ["get_task_info", "read_notes", "search_literature", "read_literature", "recommend"],
    "designer": COMMON + ["check_data", "read_literature", "view_samples", "error_summary", "write_model",
                          "read_model", "check_model", "run_checks", "submit_proposal", "update_proposal",
                          "read_proposals", "post_critique"],
    "verifier": ["get_task_info", "read_proposals", "read_model", "run_checks", "submit_verdict"],
    "analyst": COMMON + ["read_logs", "error_summary", "compare_errors", "view_samples", "selection_table",
                         "read_proposals", "recommend"],
    "single": COMMON + ["write_note", "check_data", "search_literature", "read_literature", "view_samples",
                        "error_summary", "compare_errors", "write_model", "read_model", "check_model", "run_checks",
                        "run_experiment", "read_logs", "selection_table", "submit_final"],
}
ROLE_PROMPTS = {"lead": P.LEAD, "data_specialist": P.DATA_SPECIALIST, "literature_specialist": P.LITERATURE,
                "verifier": P.VERIFIER, "analyst": P.ANALYST,
                **{d: P.DESIGNERS[d] + "\n" + P.DESIGNER_COMMON for d in DESIGNERS}}


# --------------------------------------------------------------------------------------------------------------
# the eight-agent team
# --------------------------------------------------------------------------------------------------------------
class TeamV3(Base):
    def __init__(self, ctx, exp_cfg, mode="full"):
        super().__init__(ctx, exp_cfg)
        assert mode in ("full", "shared", "noverify")
        self.mode = mode
        self.props = EventStore(os.path.join(ctx.workspace, "proposals.jsonl"), "prop")
        self.owner: dict[str, str] = {}
        self.round, self.drafting, self.critique_open, self.adhoc = 0, False, False, False
        self.pending_verdict, self.finished = None, None
        members = [m for m in TEAM if not (m == "verifier" and mode == "noverify")]
        self.agents = {}
        for m in members:
            tools = TOOLS["designer" if m in DESIGNERS else m]
            system = (task_brief(exp_cfg) + f"\nYOUR NAME: {m}\nTEAM: {', '.join(members)}\n" + scale_plan(ROLE_PROMPTS[m], exp_cfg)
                      + "\nUse only the tools you have.")
            if mode == "shared" and m in DESIGNERS:
                system += ("\nIn this team, drafts are NOT private: you can read proposals submitted earlier in the "
                           "same round and may build on them.")
            self.agents[m] = ClaudeAgent(m, system, v3_tools(tools), ctx, exp_cfg["llm"],
                                         max_turns=self.acfg["max_turns_per_invocation"])
        json.dump({"condition": f"fixed_v3_{mode}", "members": members, "tools": {
            m: [t for t in TOOLS["designer" if m in DESIGNERS else m]] for m in members},
            "prompts": {m: scale_plan(ROLE_PROMPTS[m], exp_cfg) for m in members}},
            open(os.path.join(ctx.workspace, "team_v3_spec.json"), "w"), indent=1)

    # ---- visibility ----
    def can_see(self, agent, p):
        return p["status"] != "draft" or p["author"] == agent or agent == "lead" and not self.drafting

    def can_read(self, agent, filename):
        o = self.owner.get(os.path.basename(filename))
        if not o or o == agent or agent not in DESIGNERS:
            return True
        mine = [p for p in self.props.all().values() if p["model_file"] == os.path.basename(filename)]
        return any(p["status"] != "draft" for p in mine) or (self.mode == "shared")

    def proposal_text(self, p):
        crit = "".join(f"\n  critique by {c['by']}: {c['text']}" for c in p.get("critiques", []))
        notes = "".join(f"\n  note: {n}" for n in p.get("notes", []))
        dec = p.get("decision") or {}
        return (f"[{p['id']}] by {p['author']} (round {p['round']}, status {p['status']}"
                + (f", decision {dec.get('decision')}: {dec.get('reason')}" if dec else "") + f")\n"
                f"  title: {p['title']}\n  hypothesis: {p['hypothesis']}\n  parent: {p['parent']}\n"
                f"  expected benefit: {p['expected_benefit']}\n  expected cost: {p['expected_cost']}\n"
                f"  falsifier: {p['falsifier']}\n  model: {p['model_file']} {json.dumps(p['kwargs'])} "
                f"(code {p.get('code_sha')})\n  runs: {p.get('runs') or 'none'}{crit}{notes}")

    # ---- sessions ----
    def session(self, name, msg, max_turns=None):
        a = self.agents[name]
        old = a.max_turns
        if max_turns:
            a.max_turns = max_turns
        try:
            return a.run(msg)
        finally:
            a.max_turns = old

    def release_drafts(self):
        for p in self.props.all().values():
            if p["status"] == "draft":
                self.props.append({"op": "update", "id": p["id"], "by": "system", "data": {"status": "released"}})

    def request_proposals(self, designers, focus):
        designers = [d for d in dict.fromkeys(designers) if d in DESIGNERS]
        if not designers:
            return f"designers must be chosen from {DESIGNERS}"
        self.round += 1
        before = set(self.props.all())
        evidence_msg = (f"DRAFTING ROUND {self.round}. The lead asks:\n{focus}\n\nShared evidence: read the notes, "
                        f"the list of runs and the released proposals. Submit your proposal with submit_proposal.")
        self.drafting = self.mode != "shared"
        reports = {}
        for d in designers:
            reports[d] = self.session(d, evidence_msg)
        self.drafting = False
        self.release_drafts()
        new = [p for k, p in self.props.all().items() if k not in before]
        if self.mode != "shared" and self.tcfg.get("critique", True) and len(new) >= 2:
            self.critique_open = True
            authors = sorted({p["author"] for p in new})
            for d in authors:
                self.session(d, f"CRITIQUE ROUND {self.round}. Read the newly released proposals of the other "
                                f"designers ({', '.join(p['id'] for p in new if p['author'] != d)}) with read_proposals. "
                                f"Post at most one focused critique per proposal (post_critique): defects, risks, "
                                f"unfair comparisons, overlap with existing designs. Then stop.",
                             max_turns=self.tcfg.get("critique_turns", 6))
            self.critique_open = False
        new = [p for k, p in self.props.all().items() if k not in before]
        missing = [d for d in designers if not any(p["author"] == d for p in new)]
        out = [f"{len(new)} proposals released in round {self.round}."]
        if missing:
            out.append("No proposal from: " + ", ".join(f"{d} (report: {reports[d][:300]})" for d in missing))
        out += [self.proposal_text(p) for p in new]
        return "\n\n".join(out)

    def verify_proposal(self, pid):
        p = self.props.get(pid)
        if not p:
            return f"unknown proposal {pid}"
        if p["status"] in ("draft", "rejected"):
            return f"{pid} is {p['status']}"
        log = []
        for attempt in range(self.tcfg.get("max_repair_rounds", 2) + 1):
            p = self.props.get(pid)
            auto = self.auto_check("verifier", p["model_file"], p["kwargs"])
            if auto.get("passed"):
                self.mark_passed(auto.get("code_sha"))
            issues = list(auto.get("failures", []))
            verdict = "pass" if auto.get("passed") else "fail"
            if auto.get("passed") and self.mode != "noverify":
                self.pending_verdict = None
                self.session("verifier", f"Verify {pid}.\n{self.proposal_text(p)}\n\nAUTOMATIC CHECK REPORT:\n{_j(auto)}"
                                         f"\nRead the code with read_model and call submit_verdict.",
                             max_turns=self.tcfg.get("verifier_turns", 10))
                v = self.pending_verdict or {"verdict": "pass", "issues": ["(verifier gave no verdict)"]}
                verdict, issues = v["verdict"], list(v.get("issues") or [])
            log.append(f"attempt {attempt + 1}: {verdict}" + (f" - {'; '.join(issues)}" if issues else "")
                       + (f" | warnings: {'; '.join(auto.get('warnings', []))}" if auto.get("warnings") else ""))
            self.props.append({"op": "append", "id": pid, "by": "verifier", "field": "verifications",
                               "data": {"attempt": attempt + 1, "verdict": verdict, "issues": issues,
                                        "auto": {k: auto.get(k) for k in ("passed", "failures", "warnings",
                                                                          "measurements", "code_sha")}}})
            if verdict == "pass":
                self.props.append({"op": "update", "id": pid, "by": "verifier",
                                   "data": {"status": "verified", "verified_sha": auto.get("code_sha")}})
                return f"{pid} VERIFIED.\n" + "\n".join(log)
            self.props.append({"op": "update", "id": pid, "by": "verifier", "data": {"status": "failed_verification"}})
            if attempt == self.tcfg.get("max_repair_rounds", 2):
                break
            self.session(p["author"], f"REPAIR {pid}. Verification failed:\n- " + "\n- ".join(issues)
                         + "\nFix exactly these defects, check with run_checks, then call update_proposal.")
        return f"{pid} FAILED verification after repairs.\n" + "\n".join(log)

    def run_proposal(self, pid, epochs, seed, rationale):
        p = self.props.get(pid)
        if not p:
            return f"unknown proposal {pid}"
        if not p.get("verified_sha"):
            return f"{pid} is not verified (verify_proposal first)"
        if self.file_sha(p["model_file"]) != p["verified_sha"]:
            return f"{pid}'s code changed after verification; verify it again"
        cfg = {"model": {"type": "custom", "file": p["model_file"], "kwargs": p["kwargs"]},
               "search": {"epochs": int(epochs)}, "seed": int(seed)}
        extra = self.run_record(p["author"], pid, p["parent"], p["hypothesis"], p["model_file"], int(epochs), int(seed))
        extra["requested_by"] = "lead"
        try:
            out = self.ctx.runner.run(cfg, agent=p["author"], rationale=f"[{pid}] {rationale}", extra=extra)
        except BudgetExceeded as e:
            return _j({"status": "budget_exhausted", "message": str(e),
                       "hint": "No more runs are possible. Call selection_table and submit_final."})
        if out.get("status") in ("ok", "failed"):
            self.ctx.runs_this_session += 1
        if out.get("run_id") and out.get("status") in ("ok", "failed"):
            self.props.append({"op": "append", "id": pid, "by": "lead", "field": "runs", "data": out["run_id"]})
            if p["status"] == "verified":
                self.props.append({"op": "update", "id": pid, "by": "lead", "data": {"status": "trained"}})
        report = ""
        if out.get("status") == "ok":
            report = self.session("analyst", f"NEW RESULT {out['run_id']} for {pid} ({epochs} epochs, seed {seed}).\n"
                                             f"{self.proposal_text(self.props.get(pid))}\nResult:\n{_j(out)}\n"
                                             f"Report now and recommend the next comparison.",
                                  max_turns=self.tcfg.get("analyst_turns", 10))
        return _j(out) + ("\n\nANALYST REPORT:\n" + report if report else "")

    # ---- main loop ----
    def run(self):
        led = self.ctx.ledger
        led.set_phase(1.0)
        sessions, stagnant = 0, 0
        msg = budget_note(self.cfg) + P.START_LEAD.format(budget=led.status_text("lead"))
        if self.resumed:
            msg = P.CONTINUE_LEAD.format(budget=led.status_text("lead"), spend=self.spend_text(),
                                         open_items=self.open_items_text(), notice=self.RESUME_NOTICE)
        while not led.phase_exhausted() and sessions < self.acfg["max_invocations"] and not self.finished:
            self.ctx.runs_this_session = 0
            self.session("lead", msg)
            sessions += 1
            stagnant = stagnant + 1 if self.ctx.runs_this_session == 0 else 0
            if stagnant >= self.acfg["stagnation_rounds"] + 1:
                break
            msg = P.CONTINUE_LEAD.format(budget=led.status_text("lead"), spend=self.spend_text(),
                                         open_items=self.open_items_text(), notice=(self.stall_notice() + (
                                             "\nNOTICE: no training run was started in the last session."
                                             if stagnant else "")))
        if not self.finished and not led.tokens_exhausted():
            self.agents["lead"].max_turns = 8
            self.session("lead", P.WRAP_UP)
        self.auto_submit()
        return {"lead_sessions": sessions, "finished": self.finished}


# --------------------------------------------------------------------------------------------------------------
# single agent v3 (same evidence tools, gate and selection rule; no team)
# --------------------------------------------------------------------------------------------------------------
class SingleV3(Base):
    def __init__(self, ctx, exp_cfg):
        super().__init__(ctx, exp_cfg)
        self.owner = {}
        system = (task_brief(exp_cfg) + "\nYOUR NAME: solo\n" + scale_plan(P.SINGLE_V3, exp_cfg)
                  + "\nUse only the tools you have.\n" + budget_note(exp_cfg))
        self.agent = ClaudeAgent("solo", system, v3_tools(TOOLS["single"]), ctx, exp_cfg["llm"],
                                 max_turns=self.acfg["max_turns_per_invocation"])
        json.dump({"condition": "single_v3", "tools": TOOLS["single"], "prompt": P.SINGLE_V3},
                  open(os.path.join(ctx.workspace, "team_v3_spec.json"), "w"), indent=1)

    def can_read(self, agent, filename):
        return True

    def run(self):
        led = self.ctx.ledger
        led.set_phase(1.0)
        sessions, stagnant = 0, 0
        while not led.phase_exhausted() and sessions < self.acfg["max_invocations"]:
            self.ctx.runs_this_session = 0
            notice = self.stall_notice()
            if self.resumed and sessions == 0:
                notice = (notice + "\n" + self.RESUME_NOTICE).strip()
            self.agent.run(P.CONTINUE_SINGLE.format(budget=led.status_text("solo"), spend=self.spend_text(),
                                                    notice=notice))
            sessions += 1
            stagnant = stagnant + 1 if self.ctx.runs_this_session == 0 else 0
            if stagnant >= self.acfg["stagnation_rounds"]:
                break
        if not led.tokens_exhausted():
            self.agent.max_turns = 8
            self.agent.run(P.WRAP_UP)
        self.auto_submit()
        return {"sessions": sessions}
