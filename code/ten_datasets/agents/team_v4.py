"""Fixed team v4 and single agent v4: the v3 design plus three changes decided from the v3 search logs
(see agents/prompts_v4.py):
  1 explore -> commit phases (lead commits to one design; all designers refine it from different angles)
  2 leaner team (data specialist merged into the analyst; analyst reports after full-length runs only)
  3 seed repeats only in the last 15% of the budget, and only for the top-2 full-length candidates
Everything else is inherited from v3 unchanged."""
from __future__ import annotations

import json
import os

from pipeline import selection
from pipeline.budget import BudgetExceeded

from . import evidence, prompts_v4 as P4
from .llm import ClaudeAgent, Tool
from .prompts import task_brief
from .prompts_v3 import CONTINUE_LEAD, WRAP_UP
from .team_v3 import (DESIGNERS, S, STR, TOOLS, TeamV3, SingleV3, V, _j, budget_note, scale_plan, v3_tools)

MEMBERS = ["lead", "analyst", "literature_specialist", *DESIGNERS, "verifier"]
EXPLORE_FRACTION = 0.25        # exploration budget (share of GPU hours)
FORCE_COMMIT_FRACTION = 0.40   # if the lead has not committed by then, commit automatically to the best design
CONFIRM_FROM = 0.85            # seed repeats allowed only after this share of the GPU budget


# ---------------------------------------------------------------- seed rule (shared by team and single agent)
def prospective_key(runner, cfg):
    m = cfg["model"]
    sha = selection.code_sha(os.path.join(runner.models_dir, os.path.basename(m["file"])))
    return f"{m['file']}@{sha} " + json.dumps(m.get("kwargs") or {}, sort_keys=True)


def seed_gate(base, cfg):
    """None if the run may start, else the reason it may not (repeat of an already-trained configuration)."""
    ctx = base.ctx
    key, ep = prospective_key(ctx.runner, cfg), cfg["search"]["epochs"]
    done = [r for r in ctx.registry.all() if r["status"] == "ok" and r["config"]["search"]["epochs"] == ep
            and selection.config_key(r, ctx.runner.runs_dir) == key]
    if not done:
        return None
    used = ctx.ledger.s["gpu_seconds"] / ctx.ledger.total_s
    if used < CONFIRM_FROM:
        return (f"SEED RULE: this exact configuration was already trained for {ep} epochs ({done[0]['run_id']}). "
                f"Seed repeats are allowed only in the last 15% of the GPU budget (now {100 * used:.0f}% used). "
                f"Try a new design or change instead.")
    if ep != base.cfg["protocol"]["epochs"]:
        return "SEED RULE: extra seeds are allowed only for full-length candidates."
    top2 = [c["key"] for c in selection.candidates(ctx.registry, base.cfg, ctx.runner.runs_dir) if c["eligible"]][:2]
    if key not in top2:
        return "SEED RULE: extra seeds are allowed only for the top 2 eligible full-length candidates (see selection_table)."
    return None


# ---------------------------------------------------------------- amendment A (5 Nov, from the MAST analysis)
class ChecksMixin:
    """A1 identical code is never charged twice (automatic checks and profiling are cached by code version);
    A2 the remaining model-check quota is shown every session, with a warning near the end."""

    def _init_checks(self):
        self.check_cache, self.profile_cache = {}, {}

    def auto_check(self, agent, model_file, kwargs=None) -> dict:
        sha = self.file_sha(model_file)
        key = f"{sha} {json.dumps(kwargs or {}, sort_keys=True)}"
        if sha and key in self.check_cache:
            return dict(self.check_cache[key], cached=True)
        res = super().auto_check(agent, model_file, kwargs)
        if res.get("code_sha") and not any("limit reached" in f for f in res.get("failures", [])):
            self.check_cache[key] = res
        return res

    def spend_text(self):
        cap = self.cfg["budget"].get("max_profile_calls", 80)
        used = self.ctx.profile_calls + self.checks_used
        warn = (" WARNING: few model checks left - check only designs you intend to train." if used >= 0.75 * cap
                else "")
        return super().spend_text() + f"\nModel checks used: {used} of {cap} (repeat checks of identical code are free).{warn}"


# ---------------------------------------------------------------- lead tools for the phases
def t_commit_to(ctx, agent, proposal_id, reason):
    return V(ctx).commit(proposal_id, reason, by=agent)


def t_reopen_exploration(ctx, agent, reason):
    return V(ctx).reopen(reason)


V4_EXTRA = {
    "commit_to": Tool("commit_to", "COMMIT phase: commit the team to one design (a proposal); from then on all "
                      "proposals must build on it.", S({"proposal_id": STR, "reason": STR}, ["proposal_id", "reason"]),
                      t_commit_to),
    "reopen_exploration": Tool("reopen_exploration", "Reopen exploration once, if the committed line has stopped "
                               "improving (give the evidence).", S({"reason": STR}, ["reason"]), t_reopen_exploration),
}


class TeamV4(ChecksMixin, TeamV3):
    def __init__(self, ctx, exp_cfg):
        # do not call TeamV3.__init__ (different members/prompts); set up the same state
        from .team_v3 import Base, EventStore
        Base.__init__(self, ctx, exp_cfg)
        self.mode = "full"
        self.props = EventStore(os.path.join(ctx.workspace, "proposals.jsonl"), "prop")
        self.owner: dict[str, str] = {}
        self.round, self.drafting, self.critique_open, self.adhoc = 0, False, False, False
        self.pending_verdict, self.finished = None, None
        self.askable = ["analyst", "literature_specialist"] + DESIGNERS
        self._init_checks()
        self.state_path = os.path.join(ctx.workspace, "phase.json")
        self.phase = {"phase": "explore", "committed": None, "reopened": False, "history": []}
        tools = {"lead": TOOLS["lead"], "analyst": TOOLS["analyst"] + ["check_data"],
                 "literature_specialist": TOOLS["literature_specialist"], "verifier": TOOLS["verifier"],
                 **{d: TOOLS["designer"] for d in DESIGNERS}}
        prompts = {"lead": P4.LEAD, "analyst": P4.ANALYST, "verifier": None, "literature_specialist": None}
        from .team_v3 import ROLE_PROMPTS
        for d in DESIGNERS:
            explore, commit = P4.DESIGNERS[d]
            prompts[d] = explore + "\n" + P4.DESIGNER_COMMON + " " + commit
        prompts["verifier"], prompts["literature_specialist"] = ROLE_PROMPTS["verifier"], ROLE_PROMPTS["literature_specialist"]
        self.agents = {}
        for m in MEMBERS:
            system = (task_brief(exp_cfg) + f"\nYOUR NAME: {m}\nTEAM: {', '.join(MEMBERS)}\n"
                      + scale_plan(prompts[m], exp_cfg) + "\nUse only the tools you have.")
            ts = v3_tools(tools[m]) + ([V4_EXTRA["commit_to"], V4_EXTRA["reopen_exploration"]] if m == "lead" else [])
            self.agents[m] = ClaudeAgent(m, system, ts, ctx, exp_cfg["llm"],
                                         max_turns=self.acfg["max_turns_per_invocation"])
        json.dump({"condition": "fixed_v4", "members": MEMBERS, "tools": tools, "prompts": prompts},
                  open(os.path.join(ctx.workspace, "team_v3_spec.json"), "w"), indent=1)

    # ---- phase state ----
    def _save_phase(self):
        json.dump(self.phase, open(self.state_path, "w"), indent=1)

    def restore(self):
        info = super().restore()
        if os.path.exists(self.state_path):
            self.phase = json.load(open(self.state_path))
        info["phase"] = self.phase["phase"]
        return info

    def lineage(self):
        c = self.phase.get("committed")
        if not c:
            return set()
        allp = self.props.all()
        fam, grew = {c}, True
        while grew:
            grew = False
            for pid, p in allp.items():
                if pid not in fam and str(p.get("parent", "")).strip() in fam:
                    fam.add(pid)
                    grew = True
        return fam

    def commit(self, pid, reason, by="lead"):
        p = self.props.get(pid)
        if not p:
            return f"unknown proposal {pid}"
        if not p.get("runs"):
            return f"{pid} has not been trained yet; commit to a design with results"
        self.phase.update(phase="commit", committed=pid)
        self.phase["history"].append({"event": "commit", "proposal": pid, "by": by, "reason": reason[:500],
                                      "gpu_h": round(self.ctx.ledger.s["gpu_seconds"] / 3600, 2)})
        self._save_phase()
        return (f"COMMITTED to {pid} ({p['title']}). From now on every proposal must have parent {pid} or one of its "
                f"descendants. Designers refine it: A accuracy, B failure cases, C efficiency.")

    def reopen(self, reason):
        if self.phase["phase"] != "commit":
            return "exploration is already open"
        if self.phase.get("reopened"):
            return "exploration can be reopened only once"
        self.phase.update(phase="explore", reopened=True)
        self.phase["history"].append({"event": "reopen", "reason": reason[:500],
                                      "gpu_h": round(self.ctx.ledger.s["gpu_seconds"] / 3600, 2)})
        self._save_phase()
        return "exploration reopened; commit again (commit_to) once a design clearly leads"

    def parent_problem(self, agent, parent):
        if self.phase["phase"] != "commit":
            return None
        fam = self.lineage()
        if str(parent).strip() not in fam:
            return (f"COMMIT PHASE: your proposal must build on the committed design. Set parent to one of "
                    f"{sorted(fam)} and modify that design (read_model its file, write a new file).")
        return None

    def auto_commit(self):
        """Fallback: the lead has not committed by FORCE_COMMIT_FRACTION -> commit to the design of the best run at the
        longest epoch count trained so far."""
        rows = [r for r in self.ctx.registry.all() if r["status"] == "ok" and (r.get("extra") or {}).get("proposal_id")]
        if not rows:
            return None
        ep = max(r["config"]["search"]["epochs"] for r in rows)
        best = max((r for r in rows if r["config"]["search"]["epochs"] == ep), key=lambda r: r["val_score"] or -1)
        return self.commit(best["extra"]["proposal_id"], f"automatic: best validation at {ep} epochs ({best['run_id']})",
                           by="system")

    # ---- proposals: no critique round in the commit phase; phase-specific instructions ----
    def request_proposals(self, designers, focus):
        if self.phase["phase"] == "commit":
            c = self.props.get(self.phase["committed"])
            focus = (f"COMMIT PHASE. Committed design: {c['id']} ({c['title']}, file {c['model_file']}). Build on it "
                     f"or on one of its descendants {sorted(self.lineage())} from YOUR commit-phase angle.\n" + focus)
            old = self.tcfg.get("critique", True)
            self.tcfg["critique"] = False
            try:
                return super().request_proposals(designers, focus)
            finally:
                self.tcfg["critique"] = old
        return super().request_proposals(designers, "EXPLORE PHASE.\n" + focus)

    # ---- runs: seed rule; analyst after full-length runs only ----
    def seed_gate(self, cfg):
        return seed_gate(self, cfg)

    def run_proposal(self, pid, epochs, seed, rationale):
        p = self.props.get(pid)
        if not p:
            return f"unknown proposal {pid}"
        if not p.get("verified_sha"):
            return f"{pid} is not verified (verify_proposal first)"
        if self.file_sha(p["model_file"]) != p["verified_sha"]:
            return f"{pid}'s code changed after verification; verify it again"
        if self.phase["phase"] == "commit" and pid not in self.lineage():
            return f"COMMIT PHASE: {pid} is not part of the committed design line {sorted(self.lineage())}"
        cfg = {"model": {"type": "custom", "file": p["model_file"], "kwargs": p["kwargs"]},
               "search": {"epochs": int(epochs)}, "seed": int(seed)}
        why = self.seed_gate(cfg)
        if why:
            return why
        extra = self.run_record(p["author"], pid, p["parent"], p["hypothesis"], p["model_file"], int(epochs), int(seed))
        extra.update(requested_by="lead", phase=self.phase["phase"])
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
        if out.get("status") != "ok":
            return _j(out)
        if int(epochs) == self.cfg["protocol"]["epochs"]:
            report = self.session("analyst", f"NEW FULL-LENGTH RESULT {out['run_id']} for {pid} (seed {seed}).\n"
                                             f"{self.proposal_text(self.props.get(pid))}\nResult:\n{_j(out)}\n"
                                             f"Report now and recommend the next step.",
                                  max_turns=self.tcfg.get("analyst_turns", 10))
            return _j(out) + "\n\nANALYST REPORT:\n" + report
        return _j(out) + "\n\nAUTOMATIC ERROR SUMMARY:\n" + evidence.error_summary(self.ctx, "lead", out["run_id"])

    # ---- main loop: phase notices and the automatic commit fallback ----
    def run(self):
        led = self.ctx.ledger
        led.set_phase(1.0)
        sessions, stagnant = 0, 0
        msg = budget_note(self.cfg) + P4.START_LEAD.format(budget=led.status_text("lead"))
        if self.resumed:
            msg = CONTINUE_LEAD.format(budget=led.status_text("lead"), spend=self.spend_text(),
                                       open_items=self.open_items_text(), notice=self.RESUME_NOTICE + self.phase_text())
        while not led.phase_exhausted() and sessions < self.acfg["max_invocations"] and not self.finished:
            self.ctx.runs_this_session = 0
            self.session("lead", msg)
            sessions += 1
            stagnant = stagnant + 1 if self.ctx.runs_this_session == 0 else 0
            if stagnant >= self.acfg["stagnation_rounds"] + 1:
                break
            used = led.s["gpu_seconds"] / led.total_s
            notice = self.stall_notice()
            if self.phase["phase"] == "explore":
                if used >= FORCE_COMMIT_FRACTION:
                    r = self.auto_commit()
                    if r:
                        notice += "\nNOTICE: the exploration budget is used up; " + r
                elif used >= EXPLORE_FRACTION:
                    notice += ("\nNOTICE: the exploration budget (about a quarter of the GPU hours) is used. Commit now "
                               "to the leading design with commit_to.")
            if used >= CONFIRM_FROM:
                notice += "\nNOTICE: the confirmation phase has started: extra seeds are now allowed for the top 2 candidates."
            msg = CONTINUE_LEAD.format(budget=led.status_text("lead"), spend=self.spend_text(),
                                       open_items=self.open_items_text(), notice=notice + self.phase_text() + (
                                           "\nNOTICE: no training run was started in the last session." if stagnant else ""))
        if not self.finished and not led.tokens_exhausted():
            self.agents["lead"].max_turns = 8
            self.session("lead", WRAP_UP)
        self.auto_submit()
        return {"lead_sessions": sessions, "finished": self.finished, "phase": self.phase}

    def phase_text(self):
        c = self.phase.get("committed")
        return (f"\nPHASE: {self.phase['phase'].upper()}" + (f" (committed design {c}; line {sorted(self.lineage())})"
                                                              if self.phase["phase"] == "commit" else ""))


class SingleV4(ChecksMixin, SingleV3):
    """Single agent v4: v3 plus the same seed rule (the other two changes concern the team only)."""

    def __init__(self, ctx, exp_cfg):
        super().__init__(ctx, exp_cfg)
        self._init_checks()
        system = (task_brief(exp_cfg) + "\nYOUR NAME: solo\n" + scale_plan(P4.SINGLE, exp_cfg)
                  + "\nUse only the tools you have.\n" + budget_note(exp_cfg))
        self.agent = ClaudeAgent("solo", system, v3_tools(TOOLS["single"]), ctx, exp_cfg["llm"],
                                 max_turns=self.acfg["max_turns_per_invocation"])
        json.dump({"condition": "single_v4", "tools": TOOLS["single"], "prompt": P4.SINGLE},
                  open(os.path.join(ctx.workspace, "team_v3_spec.json"), "w"), indent=1)

    def seed_gate(self, cfg):
        return seed_gate(self, cfg)
