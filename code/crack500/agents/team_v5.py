"""Fixed team v5 and single agent v5 ("converge, then refine"), decided from the v4 log analysis (see agents/prompts_v5.py).
The SAME rules apply to both conditions; only the team structure differs:
  1 families: (a) three families fixed in advance (configs/v5_families, the same files for team and single agent) or
    (b) at most three families chosen by the agents;
  2 forced commit by 25% of the GPU budget (automatic if needed), never reopened; the committed design is the HEAD;
  3 refinement on ONE line: every new design must have the HEAD as parent; bundled changes;
  4 noise gate after every full-length refinement run: the refinement replaces the head only if it beats it by
    >= NOISE mDS (single seed) or >= CONFIRMED mDS averaged over >= 2 seeds; a positive gain below NOISE unlocks ONE
    confirmation seed (of the refinement, and of the head if it has only one);
  5 team only: in the refinement phase only designer_a (lead designer) proposes; designer_b and designer_c advise on
    each draft (one critique each) and designer_a may revise once.
Inherited unchanged from v4: model-check quota and cache, verifier, analyst after full-length runs, top-2 seeds in the
last 15% of the budget, selection rule, resume."""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics

from pipeline import selection
from pipeline.budget import BudgetExceeded

from . import evidence, prompts_v5 as P5
from .llm import ClaudeAgent, Tool
from .prompts import task_brief
from .prompts_v3 import CONTINUE_LEAD, CONTINUE_SINGLE, WRAP_UP
from .team_v3 import DESIGNERS, ROLE_PROMPTS, S, STR, TOOLS, TeamV3, _j, budget_note, scale_plan, t_run_experiment_v3, \
    v3_tools
from .team_v4 import CONFIRM_FROM, MEMBERS, SingleV4, TeamV4, V4_EXTRA, prospective_key
from .team_v4 import seed_gate as seed_gate_v4

EXPLORE_FRACTION = 0.25          # commit by this share of the GPU budget (automatic commit at this point)
WARN_FRACTION = 0.20             # remind the lead / agent to commit
MAX_FAMILIES = 3
FAMILY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "v5_families")
_PID = re.compile(r"prop_\d{3,}")
_RID = re.compile(r"run_\d{3,}")


def _first(rx, s):
    m = rx.search(str(s or ""))
    return m.group(0) if m else None


# ---------------------------------------------------------------- shared helpers (team and single agent)
class V5Mixin:
    """Phase state, the noise gate and the v5 seed rule. Subclasses provide key_of(item) for a head/child item."""

    def _init_v5(self, option):
        assert option in ("a", "b")
        self.option = option
        self.state_path = os.path.join(self.ctx.workspace, "phase.json")
        self.phase = {"phase": "explore", "committed": None, "head": None, "option": option, "confirm_ok": [],
                      "pending": None, "gates": [], "history": []}

    def _save_phase(self):
        json.dump(self.phase, open(self.state_path, "w"), indent=1)

    def used_frac(self):
        led = self.ctx.ledger
        return led.s["gpu_seconds"] / led.total_s

    def full_scores(self, key):
        full = self.cfg["protocol"]["epochs"]
        out = []
        for r in self.ctx.registry.all():
            m = r.get("metrics") or {}
            if (r["status"] == "ok" and (r["config"] or {}).get("search", {}).get("epochs") == full
                    and m.get("epochs_done") == full and selection.config_key(r, self.ctx.runner.runs_dir) == key):
                v = (m.get("eval") or {}).get("mds")
                if isinstance(v, (int, float)):
                    out.append(float(v))
        return out

    def gate(self, child, head):
        """Compare a refinement with the head on completed full-length runs; returns a message for the agents."""
        ck, hk = self.key_of(child), self.key_of(head)
        c, h = (self.full_scores(ck) if ck else []), (self.full_scores(hk) if hk else [])
        if not h:
            return (f"GATE (pending): the head {head} has no completed full-length run yet, so {child} cannot be "
                    f"judged. Train the head at full length first.")
        if not c:
            return f"GATE (pending): {child} has no completed full-length run yet."
        cm, hm = statistics.mean(c), statistics.mean(h)
        gain = cm - hm
        rec = {"child": child, "head": head, "child_scores": c, "head_scores": h, "gain": round(gain, 3),
               "gpu_h": round(self.ctx.ledger.s["gpu_seconds"] / 3600, 2)}
        if gain >= P5.NOISE or (len(c) >= 2 and gain >= P5.CONFIRMED):
            rec["decision"] = "accept"
            self.phase.update(head=child, pending=None)
            self.phase["confirm_ok"] = []
            msg = (f"GATE: ACCEPTED. {child} ({cm:.2f} mDS over {len(c)} seed(s)) beats the head {head} ({hm:.2f} over "
                   f"{len(h)}) by {gain:+.2f}. {child} is now the HEAD: build the next bundle on it.")
        elif gain > 0 and len(c) < 2:
            rec["decision"] = "confirm"
            ok = set(self.phase.get("confirm_ok", []))
            ok.add(ck)
            if len(h) < 2:
                ok.add(hk)
            self.phase.update(confirm_ok=sorted(ok), pending=child)
            msg = (f"GATE: WITHIN NOISE. {child} ({cm:.2f}) vs head {head} ({hm:.2f}): gain {gain:+.2f} is below "
                   f"{P5.NOISE}. One confirmation seed of {child}" + (f" and of the head {head}" if len(h) < 2 else "")
                   + f" is allowed now; the refinement replaces the head if its 2-seed mean beats the head by "
                     f">= {P5.CONFIRMED}. Otherwise the head stays.")
        else:
            rec["decision"] = "reject"
            if self.phase.get("pending") == child:
                self.phase["pending"] = None
            self.phase["confirm_ok"] = [k for k in self.phase.get("confirm_ok", []) if k not in (ck,)]
            msg = (f"GATE: NOT ACCEPTED. {child} ({cm:.2f} over {len(c)} seed(s)) vs head {head} ({hm:.2f} over "
                   f"{len(h)}): gain {gain:+.2f}. The head stays {head}; build the next bundle on it.")
        self.phase["gates"].append(rec)
        self._save_phase()
        return msg

    def seed_gate(self, cfg):
        """v5: one confirmation seed for gated items is allowed at any time; otherwise the v4 rule."""
        ctx = self.ctx
        key, ep = prospective_key(ctx.runner, cfg), cfg["search"]["epochs"]
        if ep == self.cfg["protocol"]["epochs"] and key in self.phase.get("confirm_ok", []) \
                and len(self.full_scores(key)) < 2:
            return None
        why = seed_gate_v4(self, cfg)
        if why and self.phase["phase"] == "commit":
            why += " (v5: confirmation seeds are allowed only after a gate result WITHIN NOISE.)"
        return why

    def phase_text(self):
        p = self.phase
        if p["phase"] != "commit":
            return f"\nPHASE: EXPLORE (commit by {int(100 * EXPLORE_FRACTION)}% of the GPU budget)."
        hk = self.key_of(p["head"])
        hs = self.full_scores(hk) if hk else []
        t = (f"\nPHASE: REFINE. HEAD = {p['head']}" + (f" ({statistics.mean(hs):.2f} mDS over {len(hs)} seed(s))"
                                                      if hs else " (no full-length score yet)"))
        if p.get("pending"):
            t += f"; awaiting confirmation: {p['pending']}"
        if p["gates"]:
            g = p["gates"][-1]
            t += f"; last gate: {g['child']} {g['decision']} ({g['gain']:+.2f})"
        return t

    def restore_phase(self):
        if os.path.exists(self.state_path):
            self.phase = json.load(open(self.state_path))


# ---------------------------------------------------------------- team
class TeamV5(V5Mixin, TeamV4):
    def __init__(self, ctx, exp_cfg, option="b"):
        from .team_v3 import Base, EventStore
        Base.__init__(self, ctx, exp_cfg)
        self.mode = "full"
        self.props = EventStore(os.path.join(ctx.workspace, "proposals.jsonl"), "prop")
        self.owner: dict[str, str] = {}
        self.round, self.drafting, self.critique_open, self.adhoc = 0, False, False, False
        self.pending_verdict, self.finished = None, None
        self.askable = ["analyst", "literature_specialist"] + DESIGNERS
        self._init_checks()
        self._init_v5(option)
        tools = {"lead": TOOLS["lead"], "analyst": TOOLS["analyst"] + ["check_data"],
                 "literature_specialist": TOOLS["literature_specialist"], "verifier": TOOLS["verifier"],
                 **{d: TOOLS["designer"] for d in DESIGNERS}}
        prompts = {"lead": P5.fill(P5.LEAD, option), "analyst": P5.ANALYST,
                   "verifier": ROLE_PROMPTS["verifier"], "literature_specialist": ROLE_PROMPTS["literature_specialist"]}
        for d in DESIGNERS:
            prompts[d] = P5.DESIGNERS[d] + "\n" + P5.fill(P5.DESIGNER_COMMON, option)
        self.agents = {}
        for m in MEMBERS:
            system = (task_brief(exp_cfg) + f"\nYOUR NAME: {m}\nTEAM: {', '.join(MEMBERS)}\n"
                      + scale_plan(prompts[m], exp_cfg) + "\nUse only the tools you have.")
            ts = v3_tools(tools[m]) + ([V4_EXTRA["commit_to"]] if m == "lead" else [])
            self.agents[m] = ClaudeAgent(m, system, ts, ctx, exp_cfg["llm"],
                                         max_turns=self.acfg["max_turns_per_invocation"])
        json.dump({"condition": f"fixed_v5{option}", "members": MEMBERS, "tools": tools, "prompts": prompts},
                  open(os.path.join(ctx.workspace, "team_v3_spec.json"), "w"), indent=1)
        if option == "a" and not self.props.all():
            self._seed_families()

    def _seed_families(self):
        """Option (a): the three given family files become released proposals (prop_001..003), one per designer."""
        for (fam, (fname, desc, kw)), d in zip(P5.FAMILIES_A.items(), DESIGNERS):
            shutil.copy(os.path.join(FAMILY_DIR, fname), os.path.join(self.ctx.runner.models_dir, fname))
            self.owner[fname] = d
            pid = self.props.new_id()
            self.props.append({"op": "create", "id": pid, "by": "system", "data": {
                "author": d, "round": 0, "title": f"{fam}: {desc.split(';')[0]}", "hypothesis": f"given {fam}",
                "parent": "none", "expected_benefit": "given family (best earlier results)", "expected_cost": desc,
                "falsifier": "-", "model_file": fname, "kwargs": kw, "code_sha": self.file_sha(fname),
                "status": "released", "runs": [], "critiques": [], "family": fam}})
        json.dump(self.owner, open(os.path.join(self.ctx.workspace, "model_owners.json"), "w"), indent=1)

    def restore(self):
        info = TeamV3.restore(self)
        self.restore_phase()
        info["phase"] = self.phase["phase"]
        return info

    # ---- families and lineage ----
    def root(self, pid):
        seen, cur = set(), pid
        while cur and cur not in seen:
            seen.add(cur)
            p = self.props.get(cur)
            if not p:
                return None
            par = _first(_PID, p.get("parent"))
            if not par:
                return cur
            cur = par
        return cur

    def family_roots(self):
        return sorted({self.root(k) for k in self.props.all()} - {None})

    def key_of(self, pid):
        if not pid:
            return None
        full = self.cfg["protocol"]["epochs"]
        rows = [r for r in self.ctx.registry.all() if r["status"] == "ok" and (r.get("extra") or {}).get(
            "proposal_id") == pid and r["config"]["search"]["epochs"] == full]
        if rows:
            return selection.config_key(rows[-1], self.ctx.runner.runs_dir)
        p = self.props.get(pid)
        if not p:
            return None
        cfg = {"model": {"type": "custom", "file": p["model_file"], "kwargs": p["kwargs"]}, "search": {"epochs": full}}
        return prospective_key(self.ctx.runner, cfg)

    def parent_problem(self, agent, parent):
        par = _first(_PID, parent)
        if self.phase["phase"] == "commit":
            head = self.phase["head"]
            if agent != "designer_a":
                return ("REFINE PHASE: only designer_a (the lead designer) proposes designs. You are an adviser: "
                        "post critiques and suggestions instead.")
            if par != head:
                return f"REFINE PHASE: parent must be the current HEAD {head} (you gave '{parent}')."
            return None
        if par:
            if not self.props.get(par):
                return f"unknown parent proposal {par}"
            if self.option == "a" and self.root(par) not in [p for p, x in self.props.all().items() if x.get("family")]:
                return "FIXED FAMILIES: the parent must be one of the given family proposals or a design built on them."
            return None
        if self.option == "a":
            fams = [f"{k} ({x['family']})" for k, x in self.props.all().items() if x.get("family")]
            return ("FIXED FAMILIES: new families are not allowed. Set parent to one of the given family proposals "
                    f"{fams} (or a design built on them) and modify its code.")
        if len(self.family_roots()) >= MAX_FAMILIES:
            return (f"FAMILY LIMIT: {MAX_FAMILIES} families have already been started ({self.family_roots()}). Build on "
                    f"one of them (set parent to a proposal of that family).")
        return None

    # ---- commit: forced, never reopened; the committed design is the head ----
    def commit(self, pid, reason, by="lead"):
        if self.phase["phase"] == "commit":
            return f"already committed (head {self.phase['head']}); in v5 the commit cannot be changed"
        out = TeamV4.commit(self, pid, reason, by)
        if not out.startswith("COMMITTED"):
            return out
        self.phase["head"] = pid
        self._save_phase()
        return (f"COMMITTED to {pid}. It is now the HEAD of the line. Refinement: request_proposals (designer_a drafts a "
                f"bundled refinement with parent {pid}; designer_b and designer_c advise; designer_a may revise once), "
                f"verify, train at full length; the noise gate decides whether it replaces the head.")

    def reopen(self, reason):
        return "v5: exploration cannot be reopened"

    # ---- proposals: lead designer drafts, advisers comment ----
    def request_proposals(self, designers, focus):
        if self.phase["phase"] != "commit":
            return TeamV4.request_proposals(self, designers, focus)
        hid = self.phase["head"]
        h = self.props.get(hid)
        before = set(self.props.all())
        f = (f"COMMIT PHASE. Committed design: {hid}. HEAD = {hid} ({h['title']}, file {h['model_file']}, kwargs "
             f"{json.dumps(h['kwargs'])}).{self.phase_text()}\nBuild ONE refinement on the HEAD (parent = {hid}) that "
             f"bundles 2-4 related changes.\n" + focus)
        old = self.tcfg.get("critique", True)
        self.tcfg["critique"] = False
        try:
            out = TeamV3.request_proposals(self, ["designer_a"], f)
        finally:
            self.tcfg["critique"] = old
        new = [k for k, p in self.props.all().items() if k not in before and p["author"] == "designer_a"]
        for pid in new:
            self.critique_open = True
            for d in ("designer_b", "designer_c"):
                self.session(d, f"ADVICE ROUND for {pid}. Read it (read_proposals ids='{pid},{hid}') and the code "
                                f"(read_model). Post ONE critique on {pid} (post_critique) with concrete, buildable "
                                f"suggestions from your adviser angle. Then stop.",
                             max_turns=self.tcfg.get("critique_turns", 6))
            self.critique_open = False
            self.session("designer_a", f"REVISE {pid}. Read the advisers' critiques (read_proposals ids='{pid}'). If "
                                       f"they strengthen the bundle, write a new file, run_checks, then update_proposal; "
                                       f"otherwise reply in one sentence why not. Then stop.", max_turns=10)
        return out + "".join("\n\nAFTER ADVICE:\n" + self.proposal_text(self.props.get(k)) for k in new)

    # ---- runs: only the head line; noise gate after every full-length refinement run ----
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
        head = self.phase.get("head")
        if self.phase["phase"] == "commit":
            parent = _first(_PID, p.get("parent"))
            confirm = prospective_key(self.ctx.runner, cfg) in self.phase.get("confirm_ok", [])
            if pid != head and parent != head and not confirm:
                return (f"REFINE PHASE: only the HEAD {head} and refinements built on it can be trained ({pid} has "
                        f"parent {p.get('parent')}).")
        why = self.seed_gate(cfg)
        if why:
            return why
        extra = self.run_record(p["author"], pid, p["parent"], p["hypothesis"], p["model_file"], int(epochs), int(seed))
        extra.update(requested_by="lead", phase=self.phase["phase"], head=head)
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
        gate_msg = ""
        full = int(epochs) == self.cfg["protocol"]["epochs"]
        if full and self.phase["phase"] == "commit":
            pend = self.phase.get("pending")
            if pid != head and _first(_PID, p.get("parent")) == head:
                gate_msg = self.gate(pid, head)
            elif pend and pid in (pend, head):                 # a confirmation seed: judge the pending refinement again
                gate_msg = self.gate(pend, head)
        if full:
            report = self.session("analyst", f"NEW FULL-LENGTH RESULT {out['run_id']} for {pid} (seed {seed}).\n"
                                             f"{self.proposal_text(self.props.get(pid))}\nResult:\n{_j(out)}\n"
                                             f"{gate_msg}\nReport now and recommend the next step.",
                                  max_turns=self.tcfg.get("analyst_turns", 10))
            return _j(out) + (f"\n\n{gate_msg}" if gate_msg else "") + "\n\nANALYST REPORT:\n" + report
        return _j(out) + "\n\nAUTOMATIC ERROR SUMMARY:\n" + evidence.error_summary(self.ctx, "lead", out["run_id"])

    # ---- main loop: forced commit at 25% ----
    def run(self):
        led = self.ctx.ledger
        led.set_phase(1.0)
        sessions, stagnant = 0, 0
        msg = budget_note(self.cfg) + P5.START_LEAD.format(budget=led.status_text("lead"))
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
            notice = self.commit_notice()
            if self.used_frac() >= CONFIRM_FROM:
                notice += "\nNOTICE: the confirmation phase has started: extra seeds are now allowed for the top 2 candidates."
            msg = CONTINUE_LEAD.format(budget=led.status_text("lead"), spend=self.spend_text(),
                                       open_items=self.open_items_text(), notice=notice + self.phase_text() + (
                                           "\nNOTICE: no training run was started in the last session." if stagnant else ""))
        if not self.finished and not led.tokens_exhausted():
            self.agents["lead"].max_turns = 8
            self.session("lead", WRAP_UP)
        self.auto_submit()
        return {"lead_sessions": sessions, "finished": self.finished, "phase": self.phase}

    def commit_notice(self):
        if self.phase["phase"] == "commit":
            return ""
        u = self.used_frac()
        if u >= EXPLORE_FRACTION:
            r = self.auto_commit()
            return ("\nNOTICE: the exploration budget is used up; " + r) if r else ""
        if u >= WARN_FRACTION:
            return "\nNOTICE: the exploration budget is almost used. Commit now (commit_to) on full-length evidence."
        return ""


# ---------------------------------------------------------------- single agent
def t_commit_run(ctx, agent, run_id, reason):
    return ctx.extra["v3"].commit_run(run_id, reason, by=agent)


def t_run_experiment_v5(ctx, agent, model_file, epochs, rationale, parent="none", seed=42, kwargs=None):
    v = ctx.extra["v3"]
    if isinstance(kwargs, str):
        kwargs = json.loads(kwargs or "{}")
    cfg = {"model": {"type": "custom", "file": model_file, "kwargs": kwargs or {}}, "search": {"epochs": int(epochs)},
           "seed": int(seed)}
    why = v.parent_problem_run(parent, cfg)
    if why:
        return why
    out = t_run_experiment_v3(ctx, agent, model_file, epochs, rationale, parent, seed, kwargs)
    try:
        res = json.loads(out)
    except (json.JSONDecodeError, TypeError):
        return out
    if res.get("status") == "ok" and res.get("run_id"):
        g = v.after_run(res["run_id"], parent, int(epochs))
        if g:
            out += "\n\n" + g
    return out


class SingleV5(V5Mixin, SingleV4):
    def __init__(self, ctx, exp_cfg, option="b"):
        SingleV4.__init__(self, ctx, exp_cfg)
        self._init_v5(option)
        prompt = P5.fill(P5.SINGLE, option)
        tools = [t for t in v3_tools(TOOLS["single"]) if t.name != "run_experiment"]
        tools.append(Tool("run_experiment", "Train a model file that passed run_checks in its current version, with the "
                          "fixed protocol. parent: 'none' or a family name for a new design (explore only), else the "
                          "run_id it modifies (after the commit: the HEAD run).",
                          S({"model_file": STR, "epochs": {"type": "integer"}, "rationale": STR, "parent": STR,
                             "seed": {"type": "integer"}, "kwargs": {"type": "object"}},
                            ["model_file", "epochs", "rationale", "parent"]), t_run_experiment_v5))
        tools.append(Tool("commit_to", "Commit to one design: give a completed full-length run_id; it becomes the HEAD.",
                          S({"run_id": STR, "reason": STR}, ["run_id", "reason"]), t_commit_run))
        system = (task_brief(exp_cfg) + "\nYOUR NAME: solo\n" + scale_plan(prompt, exp_cfg)
                  + "\nUse only the tools you have.\n" + budget_note(exp_cfg))
        self.agent = ClaudeAgent("solo", system, tools, ctx, exp_cfg["llm"],
                                 max_turns=self.acfg["max_turns_per_invocation"])
        json.dump({"condition": f"single_v5{option}", "tools": [t.name for t in tools], "prompt": prompt},
                  open(os.path.join(ctx.workspace, "team_v3_spec.json"), "w"), indent=1)
        if option == "a":
            for fname, _, _ in P5.FAMILIES_A.values():
                dst = os.path.join(ctx.runner.models_dir, fname)
                if not os.path.exists(dst):
                    shutil.copy(os.path.join(FAMILY_DIR, fname), dst)

    def restore(self):
        info = SingleV4.restore(self)
        self.restore_phase()
        info["phase"] = self.phase["phase"]
        return info

    # ---- lineage over runs ----
    def run_parent(self, rid):
        r = self.ctx.registry.get(rid)
        return str(((r or {}).get("extra") or {}).get("parent") or "none").strip() if r else None

    def root(self, rid):
        seen, cur = set(), rid
        while cur and cur not in seen:
            seen.add(cur)
            par = self.run_parent(cur)
            if par is None:
                return None
            if par in P5.FAMILIES_A:
                return par
            nxt = _first(_RID, par)
            if not nxt:
                r = self.ctx.registry.get(cur)
                return "file:" + os.path.basename(r["config"]["model"]["file"])
            cur = nxt
        return None

    def family_roots(self):
        return sorted({self.root(r["run_id"]) for r in self.ctx.registry.all()} - {None})

    def key_of(self, rid):
        r = self.ctx.registry.get(rid) if rid else None
        return selection.config_key(r, self.ctx.runner.runs_dir) if r else None

    def parent_problem_run(self, parent, cfg):
        par = str(parent or "none").strip()
        rid = _first(_RID, par)
        if self.phase["phase"] == "commit":
            head = self.phase["head"]
            if rid == head:
                return None
            if prospective_key(self.ctx.runner, cfg) in self.phase.get("confirm_ok", []):
                return None
            return f"REFINE PHASE: parent must be the HEAD run {head} (you gave '{parent}')."
        if rid:
            if not self.ctx.registry.get(rid):
                return f"unknown parent run {rid}"
            if self.option == "a" and self.root(rid) not in P5.FAMILIES_A:
                return "FIXED FAMILIES: the parent run must belong to one of the given families."
            return None
        if self.option == "a":
            if par in P5.FAMILIES_A:
                return None
            return (f"FIXED FAMILIES: parent must be one of {list(P5.FAMILIES_A)} (first run of a given family) or a "
                    f"run built on them.")
        fam = "file:" + os.path.basename(cfg["model"]["file"])
        roots = self.family_roots()
        if fam not in roots and len(roots) >= MAX_FAMILIES:
            return (f"FAMILY LIMIT: {MAX_FAMILIES} families have already been started ({roots}). Build on one of them "
                    f"(parent = a run of that family).")
        return None

    def commit_run(self, run_id, reason, by="solo"):
        if self.phase["phase"] == "commit":
            return f"already committed (head {self.phase['head']}); in v5 the commit cannot be changed"
        r = self.ctx.registry.get(run_id)
        full = self.cfg["protocol"]["epochs"]
        if not r or r["status"] != "ok":
            return f"{run_id} is not a successful run"
        if by != "system" and r["config"]["search"]["epochs"] != full:
            return f"commit on full-length evidence: {run_id} is not a {full}-epoch run"
        self.phase.update(phase="commit", committed=run_id, head=run_id)
        self.phase["history"].append({"event": "commit", "run": run_id, "by": by, "reason": reason[:500],
                                      "gpu_h": round(self.ctx.ledger.s["gpu_seconds"] / 3600, 2)})
        self._save_phase()
        return (f"COMMITTED to {run_id}. It is now the HEAD: every new run must have parent {run_id} (until the noise "
                f"gate names a new head).")

    def auto_commit(self):
        cands = [c for c in selection.candidates(self.ctx.registry, self.cfg, self.ctx.runner.runs_dir) if c["eligible"]]
        if cands:
            return self.commit_run(cands[0]["runs"][0], "automatic: best eligible full-length candidate", by="system")
        rows = [r for r in self.ctx.registry.all() if r["status"] == "ok"]
        if not rows:
            return None
        ep = max(r["config"]["search"]["epochs"] for r in rows)
        best = max((r for r in rows if r["config"]["search"]["epochs"] == ep), key=lambda r: r["val_score"] or -1)
        return self.commit_run(best["run_id"], f"automatic: best validation at {ep} epochs", by="system")

    def after_run(self, run_id, parent, epochs):
        if self.phase["phase"] != "commit" or epochs != self.cfg["protocol"]["epochs"]:
            return ""
        head, pend = self.phase["head"], self.phase.get("pending")
        key = self.key_of(run_id)
        if key == self.key_of(head):                       # another seed of the head itself, not a refinement
            return self.gate(pend, head) if pend else ""
        if pend and key == self.key_of(pend):              # a confirmation seed of the pending refinement
            return self.gate(run_id, head)
        if _first(_RID, parent) == head:
            return self.gate(run_id, head)
        return ""

    def run(self):
        led = self.ctx.ledger
        led.set_phase(1.0)
        sessions, stagnant = 0, 0
        while not led.phase_exhausted() and sessions < self.acfg["max_invocations"]:
            self.ctx.runs_this_session = 0
            notice = self.stall_notice()
            if self.phase["phase"] != "commit":
                u = self.used_frac()
                if u >= EXPLORE_FRACTION:
                    r = self.auto_commit()
                    if r:
                        notice += "\nNOTICE: the exploration budget is used up; " + r
                elif u >= WARN_FRACTION:
                    notice += "\nNOTICE: the exploration budget is almost used. Commit now (commit_to) on full-length evidence."
            if self.used_frac() >= CONFIRM_FROM:
                notice += "\nNOTICE: the confirmation phase has started: extra seeds are now allowed for the top 2 candidates."
            notice += self.phase_text()
            if self.resumed and sessions == 0:
                notice = (notice + "\n" + self.RESUME_NOTICE).strip()
            self.agent.run(CONTINUE_SINGLE.format(budget=led.status_text("solo"), spend=self.spend_text(),
                                                  notice=notice))
            sessions += 1
            stagnant = stagnant + 1 if self.ctx.runs_this_session == 0 else 0
            if stagnant >= self.acfg["stagnation_rounds"]:
                break
        if not led.tokens_exhausted():
            self.agent.max_turns = 8
            self.agent.run(WRAP_UP)
        self.auto_submit()
        return {"sessions": sessions, "phase": self.phase}
