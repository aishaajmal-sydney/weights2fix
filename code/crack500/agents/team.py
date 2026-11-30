"""Team specification + orchestrator.

All three agentic conditions are expressed as a TeamSpec and run by the same TeamRunner:
  C1 single agent      -> hand-written spec, topology "single"
  C2 fixed team        -> hand-written spec, topology "round_robin"
  C3 meta-agent        -> spec written (and rewritten) by the meta-agent
So the ONLY difference between conditions is who designs the team.
"""
from __future__ import annotations

import json
import os

from .llm import ClaudeAgent
from .prompts import (CONTINUE_MESSAGE, FIXED_TEAM, FIXED_TEAM_ORDER, FIXED_TEAM_V2, SINGLE_AGENT_ROLE,
                      task_brief)
from .tools import ASSIGNABLE, tools_for

TOPOLOGIES = ("single", "round_robin", "hub_and_spoke")


def validate_spec(spec: dict, exp_cfg: dict) -> list[str]:
    errs = []
    max_agents = exp_cfg["meta"]["max_agents"]
    max_turns = exp_cfg["agents"]["max_turns_per_invocation"]
    custom = exp_cfg["agents"].get("allow_custom_models", True)
    topo = spec.get("topology")
    agents = spec.get("agents") or []
    if topo not in TOPOLOGIES:
        errs.append(f"topology must be one of {TOPOLOGIES}")
    if not 1 <= len(agents) <= max_agents:
        errs.append(f"need 1..{max_agents} agents")
    names = [a.get("name", "") for a in agents]
    if len(set(names)) != len(names) or not all(n.replace("_", "").isalnum() for n in names):
        errs.append("agent names must be unique and alphanumeric/underscore")
    if topo == "single" and len(agents) != 1:
        errs.append("topology 'single' needs exactly 1 agent")
    if topo == "hub_and_spoke":
        if spec.get("lead") not in names:
            errs.append("hub_and_spoke needs 'lead' set to one of the agent names")
        if len(agents) < 2:
            errs.append("hub_and_spoke needs at least 2 agents")
    fr = 0.0
    for a in agents:
        for t in a.get("tools", []):
            if t not in ASSIGNABLE + ["get_task_info", "budget_status", "read_notes", "write_note", "delegate"]:
                errs.append(f"agent {a.get('name')}: unknown tool '{t}'")
            if t in ("write_model", "read_model") and not custom:
                errs.append("custom models are disabled in this experiment")
        if not a.get("system_prompt", "").strip():
            errs.append(f"agent {a.get('name')}: empty system_prompt")
        bf = a.get("budget_fraction")
        if bf is not None:
            if not (0 <= bf <= 1):
                errs.append(f"agent {a.get('name')}: budget_fraction must be in [0,1]")
            fr += bf
        mt = a.get("max_turns", max_turns)
        if not (isinstance(mt, int) and 1 <= mt <= max_turns):
            errs.append(f"agent {a.get('name')}: max_turns must be 1..{max_turns}")
    if exp_cfg["meta"].get("require_literature_reviewer") and not any(
            "literature" in (a.get("role", "") + " " + a.get("name", "")).lower() for a in agents):
        errs.append('the team must include a literature reviewer (an agent whose role contains "literature reviewer")')
    if fr > 1.0 + 1e-6:
        errs.append(f"budget fractions sum to {fr:.2f} > 1")
    return errs


def single_agent_spec() -> dict:
    return {"rationale": "C1 baseline", "topology": "single", "agents": [{
        "name": "solo", "role": "does everything", "system_prompt": SINGLE_AGENT_ROLE,
        "tools": ["run_experiment", "check_model", "write_model", "read_model", "get_results", "list_runs",
                  "read_logs", "submit_final"]}]}


def fixed_team_spec(version: int = 1) -> dict:
    """v1: the original frozen team. v2: same roles, order, tools and topology; prompts add TEAM_PROCESS_RULES_V2."""
    prompts = FIXED_TEAM_V2 if version == 2 else FIXED_TEAM
    tools = {"literature_reviewer": ["list_runs"],
             "planner": ["list_runs", "get_results"],
             "model_designer": ["list_runs", "get_results", "check_model", "write_model", "read_model"],
             "trainer": ["run_experiment", "read_logs", "get_results", "read_model"],
             "evaluator": ["list_runs", "get_results", "read_logs", "submit_final"]}
    return {"rationale": f"C2 fixed team v{version}", "topology": "round_robin", "agents": [
        {"name": n, "role": n, "system_prompt": prompts[n], "tools": tools[n]} for n in FIXED_TEAM_ORDER]}


class TeamRunner:
    def __init__(self, ctx, exp_cfg: dict):
        self.ctx, self.cfg = ctx, exp_cfg
        self.acfg = exp_cfg["agents"]

    def _build(self, spec: dict) -> dict[str, ClaudeAgent]:
        agents = {}
        for a in spec["agents"]:
            names = list(a["tools"])
            if spec["topology"] == "hub_and_spoke" and a["name"] == spec.get("lead"):
                names.append("delegate")
            elif "delegate" in names:
                names.remove("delegate")
            system = (task_brief(self.cfg) + f"\nYOUR NAME: {a['name']}\n" + a["system_prompt"])
            if spec["topology"] == "hub_and_spoke":
                others = [f"{b['name']} ({b['role']})" for b in spec["agents"] if b["name"] != a["name"]]
                system += "\nTEAM MEMBERS: " + ", ".join(others)
            agents[a["name"]] = ClaudeAgent(a["name"], system, tools_for(names), self.ctx, self.cfg["llm"],
                                            max_turns=a.get("max_turns", self.acfg["max_turns_per_invocation"]))
        return agents

    def _msg(self, name: str, extra: str = "") -> str:
        return CONTINUE_MESSAGE.format(budget=self.ctx.ledger.status_text(name)) + extra

    def run_phase(self, spec: dict, phase: int = 1) -> dict[str, str]:
        """Run the team until this phase's budget is used, it stagnates, or safety limits hit.
        Returns each agent's last report."""
        os.makedirs(os.path.join(self.ctx.workspace, "team_specs"), exist_ok=True)
        with open(os.path.join(self.ctx.workspace, "team_specs", f"phase_{phase}.json"), "w") as f:
            json.dump(spec, f, indent=2)
        agents = self._build(spec)
        reports: dict[str, str] = {}
        led = self.ctx.ledger
        stagnant, invocations = 0, 0
        topo = spec["topology"]

        if topo == "hub_and_spoke":
            def delegate(caller, name, task):
                if name not in agents or name == spec["lead"]:
                    return f"unknown worker '{name}'. Workers: {[n for n in agents if n != spec['lead']]}"
                rep = agents[name].run(f"Task from {caller}:\n{task}\n\nBudget status:\n{led.status_text(name)}")
                reports[name] = rep
                return f"REPORT FROM {name}:\n{rep}"
            self.ctx.delegate_fn = delegate
        else:
            self.ctx.delegate_fn = None

        order = [spec["lead"]] if topo == "hub_and_spoke" else [a["name"] for a in spec["agents"]]
        rounds = 0
        while not led.phase_exhausted() and invocations < self.acfg["max_invocations"] \
                and rounds < self.acfg["max_rounds"]:
            self.ctx.runs_this_session = 0
            for name in order:
                if led.phase_exhausted():
                    break
                reports[name] = agents[name].run(self._msg(name, f"\n(Round {rounds + 1}.)"))
                invocations += 1
            rounds += 1
            stagnant = stagnant + 1 if self.ctx.runs_this_session == 0 else 0
            if stagnant >= self.acfg["stagnation_rounds"]:
                break
        self.ctx.delegate_fn = None
        return reports

    def wrap_up(self, spec: dict):
        """Budget is gone: give the agent that owns submit_final one short session to submit."""
        owner = next((a["name"] for a in spec["agents"] if "submit_final" in a["tools"]), None)
        if owner is None or self.ctx.ledger.tokens_exhausted():
            return
        agent = self._build(spec)[owner]
        agent.max_turns = 8
        agent.run("The GPU budget for the whole system is now used up. No more experiments are "
                  "possible. Review the runs (list_runs / get_results) and call submit_final with the "
                  "single best run, chosen on validation evidence. Then stop.")


def auto_submit_if_missing(ctx) -> dict:
    if os.path.exists(ctx.submission_path):
        with open(ctx.submission_path) as f:
            return json.load(f)
    best = ctx.registry.best()
    sub = {"run_id": best["run_id"] if best else None, "agent": "auto", "auto": True,
           "justification": "no explicit submission; best validation run chosen automatically",
           "val_score": best["val_score"] if best else None}
    with open(ctx.submission_path, "w") as f:
        json.dump(sub, f, indent=2)
    return sub
