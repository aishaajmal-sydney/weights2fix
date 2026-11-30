"""C3: the meta-agent (the 'master agent' that designs and oversees the swarm).

Loop:
  phase 1: meta-agent designs a team -> team works until checkpoint 1 (e.g. 40% budget)
  phase 2: meta-agent reviews results and redesigns (or keeps) -> team works until checkpoint 2
  ...     last phase runs until 100% of the budget.
The meta-agent's own tokens are charged to the same ledger as everyone else's.
"""
from __future__ import annotations

import json
import os

from .llm import ClaudeAgent
import time

from .prompts import META_AGENT_PROMPT, META_REDESIGN_MESSAGE, META_REVIEWER_PROMPT, task_brief
from .team import TeamRunner, validate_spec
from .tools import CATALOG, SUBMIT_REVIEW, SUBMIT_TEAM_SPEC, catalog_text


def _archive_text(path: str | None) -> str:
    if not path or not os.path.exists(path):
        return ""
    with open(path) as f:
        rows = [json.loads(l) for l in f][-10:]
    lines = ["\nARCHIVE OF PREVIOUS DESIGNS FROM DEVELOPMENT RUNS (design summary -> score):"]
    for r in rows:
        lines.append(f"- {r.get('summary', '')} -> val_mDS={r.get('score')}")
    return "\n".join(lines)


class MetaOrchestrator:
    def __init__(self, ctx, exp_cfg: dict):
        self.ctx, self.cfg = ctx, exp_cfg
        mc, ac = exp_cfg["meta"], exp_cfg["agents"]
        system = task_brief(exp_cfg) + "\n" + META_AGENT_PROMPT.format(
            max_agents=mc["max_agents"], max_turns=ac["max_turns_per_invocation"],
            tool_catalog=catalog_text(exp_cfg)) + _archive_text(mc.get("archive_path"))
        tools = [CATALOG[n] for n in ("get_task_info", "budget_status", "list_runs", "get_results", "read_notes", "read_model")]
        self.meta = ClaudeAgent("meta", system, tools + [SUBMIT_TEAM_SPEC], ctx, exp_cfg["llm"], max_turns=15)
        ctx.spec_validator = lambda spec: validate_spec(spec, exp_cfg)
        self.team = TeamRunner(ctx, exp_cfg)
        self.reviewer = None
        if mc.get("reviewer"):
            rtools = [CATALOG[n] for n in ("get_task_info", "budget_status", "list_runs", "get_results",
                                           "read_notes", "read_model", "read_logs", "read_literature")]
            self.reviewer = ClaudeAgent("meta_reviewer", task_brief(exp_cfg) + "\n" + META_REVIEWER_PROMPT,
                                        rtools + [SUBMIT_REVIEW], ctx, exp_cfg["llm"], max_turns=10)
        self.review_dir = os.path.join(ctx.workspace, "reviews")
        os.makedirs(self.review_dir, exist_ok=True)

    def _review(self, kind: str, message: str, phase: int) -> dict | None:
        """Ask the meta-level reviewer for a verdict; saved to reviews/."""
        if not self.reviewer or self.ctx.ledger.tokens_exhausted():
            return None
        self.ctx.extra["pending_review"] = None
        self.reviewer.run(message)
        rev = self.ctx.extra.get("pending_review")
        if rev is None:
            self.reviewer.run("Call submit_review now.")
            rev = self.ctx.extra.get("pending_review")
        if rev is None:
            return None
        rev = {**rev, "kind": kind, "phase": phase, "t": time.time()}
        json.dump(rev, open(os.path.join(self.review_dir, f"phase_{phase}_{kind}.json"), "w"), indent=2)
        return rev

    def _design(self, message: str, phase: int = 1) -> dict | None:
        spec = self._design_once(message)
        for r in range(self.cfg["meta"].get("max_review_rounds", 1)):
            if spec is None:
                break
            rev = self._review("design", "Review this TEAM DESIGN proposed by the meta-agent for phase "
                               f"{phase}:\n{json.dumps(spec, indent=1)}", phase)
            if not rev or rev["verdict"] != "revise":
                break
            revised = self._design_once(
                "The META-LEVEL REVIEWER asks you to revise your team design:\n- " + "\n- ".join(rev["issues"]) +
                f"\n{rev.get('summary', '')}\nAddress each point, then call submit_team_spec again (you may keep "
                "parts you disagree with, but explain why in the rationale).")
            spec = revised or spec
        return spec

    def _design_once(self, message: str) -> dict | None:
        self.ctx.pending_spec = None
        for _ in range(self.cfg["meta"]["max_spec_attempts"]):
            self.meta.run(message)
            if self.ctx.pending_spec:
                return self.ctx.pending_spec
            message = "You did not submit a valid team spec. Call submit_team_spec now."
        return None

    def run(self):
        led = self.ctx.ledger
        checkpoints = [c for c in self.cfg["meta"]["redesign_checkpoints"] if 0 < c < 1] + [1.0]
        spec, reports = None, {}
        for phase, until in enumerate(checkpoints, start=1):
            if led.fraction_used() >= until or led.tokens_exhausted():
                continue
            if phase == 1:
                msg = "Design the multi-agent system for phase 1. Start with get_task_info."
            else:
                msg = META_REDESIGN_MESSAGE.format(
                    phase=phase - 1, budget=led.status_text(),
                    reports="\n\n".join(f"[{k}]\n{v[-3000:]}" for k, v in reports.items()) or "(none)")
                audit = self._review("audit", f"AUDIT the team's work in phase {phase - 1}: look at the runs, "
                                     "notes and model code, and report problems.", phase - 1)
                if audit:
                    msg += ("\n\nMETA-LEVEL REVIEWER AUDIT of the last phase (verdict: " + audit["verdict"] + "):\n- "
                            + "\n- ".join(audit["issues"] or ["no issues"]) + f"\n{audit.get('summary', '')}")
            new_spec = self._design(msg, phase)
            if new_spec is None:
                if spec is None:
                    raise RuntimeError("meta-agent failed to produce a valid team spec")
                new_spec = spec  # keep previous design
            spec = new_spec
            alloc = {a["name"]: a["budget_fraction"] for a in spec["agents"] if a.get("budget_fraction") is not None}
            led.set_phase(until, alloc)
            reports = self.team.run_phase(spec, phase)
        if spec:
            self.team.wrap_up(spec)
            self._review("final", "FINAL AUDIT: the budget is used up. Review the whole trial (runs, notes, models, "
                         "and the submitted model in the notes) and report problems a reader of the results "
                         "should know about. This review is recorded for diagnostics.", len(checkpoints))
        return spec
