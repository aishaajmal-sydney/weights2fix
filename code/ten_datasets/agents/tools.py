"""Tools the agents can call. The same implementations are used by every condition.
Agents act only through these tools (no shell), so the hidden test split stays hidden.
NOTE: agent-written model code runs inside training; run trials where the test list is
not readable by that process if you need a hard guarantee."""
from __future__ import annotations

import json
import os
import py_compile
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pipeline.budget import BudgetExceeded
from pipeline.schema import schema_doc
from pipeline.task import has_reference, out_channels, reference

from .llm import Tool
from .prompts import task_brief


@dataclass
class ToolContext:
    workspace: str
    exp_cfg: dict
    runner: Any
    ledger: Any
    registry: Any
    client: Any = None
    delegate_fn: Callable | None = None
    pending_spec: dict | None = None
    spec_validator: Callable | None = None
    runs_this_session: int = 0
    profile_calls: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def notes_path(self):
        return os.path.join(self.workspace, "notes.jsonl")

    @property
    def submission_path(self):
        return os.path.join(self.workspace, "final_submission.json")


def _j(x):
    return json.dumps(x, indent=1, default=str)


def _cached_encoders() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, "cached_encoders.txt")
    if not os.path.exists(p):
        return "unknown (assume only common smp encoders are available)"
    return ", ".join(l.strip() for l in open(p) if l.strip())


def t_get_task_info(ctx, agent):
    return (task_brief(ctx.exp_cfg) + "\n" + schema_doc(ctx.exp_cfg["protocol"], ctx.exp_cfg["agents"].get("custom_model_policy", "any"),
                                                       out_channels(ctx.exp_cfg)) +
            "\nPRETRAINED ENCODERS AVAILABLE OFFLINE (other pretrained weights will FAIL to load; "
            "use pretrained=false or one of these): " + _cached_encoders() +
            "\nMODEL FILES WRITTEN SO FAR: " + (", ".join(sorted(os.listdir(ctx.runner.models_dir))) or "none") +
            "\n\nBUDGET\n" + ctx.ledger.status_text(agent))


def t_run_experiment(ctx, agent, config, rationale=""):
    if isinstance(config, str):
        config = json.loads(config)
    try:
        out = ctx.runner.run(config, agent=agent, rationale=rationale)
    except BudgetExceeded as e:
        return _j({"status": "budget_exhausted", "message": str(e),
                   "hint": "No more runs are possible now. Write notes and, if you have submit_final, submit."})
    if out.get("status") in ("ok", "failed"):
        ctx.runs_this_session += 1
    return _j(out)


def t_check_model(ctx, agent, config):
    if isinstance(config, str):
        config = json.loads(config)
    cap = ctx.exp_cfg["budget"].get("max_profile_calls", 80)
    if ctx.profile_calls >= cap:
        return f"check_model limit reached ({cap} calls per trial)"
    ctx.profile_calls += 1
    res = ctx.runner.check_model(config, agent=agent)
    if has_reference(ctx.exp_cfg):
        res["reference"] = {k: ctx.exp_cfg["reference"][k] for k in ("name", "params_m", "gflops", "latency_ms")}
    return _j(res)


def t_write_model(ctx, agent, filename, code):
    if not ctx.exp_cfg["agents"].get("allow_custom_models", True):
        return "custom models are disabled in this experiment"
    if not re.fullmatch(r"[A-Za-z0-9_]+\.py", filename):
        return "filename must look like my_model.py"
    path = os.path.join(ctx.runner.models_dir, filename)
    with open(path, "w") as f:
        f.write(code)
    try:
        py_compile.compile(path, doraise=True)
    except py_compile.PyCompileError as e:
        return f"saved, but it does not compile: {e}"
    if "def build_model" not in code:
        return "saved, but it has no build_model(**kwargs) function; add one"
    from pipeline.codepolicy import check_code
    bad = check_code(code, ctx.exp_cfg["agents"].get("custom_model_policy", "any"))
    if bad:
        return ("saved, but it BREAKS the model code rule and cannot be checked or trained until fixed: "
                + "; ".join(bad))
    return (f"saved {filename}. Use it with config {{\"model\": {{\"type\": \"custom\", \"file\": \"{filename}\"}}}}. "
            f"Run check_model on it before training.")


def t_read_model(ctx, agent, filename):
    path = os.path.join(ctx.runner.models_dir, os.path.basename(filename))
    if not os.path.exists(path):
        return f"no model file {filename}. Files: {sorted(os.listdir(ctx.runner.models_dir))}"
    return open(path).read()


def t_get_results(ctx, agent, run_id):
    r = ctx.registry.get(run_id)
    if not r:
        return f"no run {run_id}"
    m = r["metrics"] or {}
    hist = m.get("history", [])
    if len(hist) > 12:
        step = max(1, len(hist) // 12)
        hist = hist[::step] + [hist[-1]]
    return _j({"run_id": run_id, "agent": r["agent"], "status": r["status"], "rationale": r["rationale"],
               "gpu_hours": round(r["gpu_seconds"] / 3600, 3), "config": r["config"], "val": m.get("eval"),
               "efficiency": m.get("profile"), "epochs_done": m.get("epochs_done"),
               "best_val_mds": m.get("best_val_mds"), "best_val_epoch": m.get("best_val_epoch"),
               "stop_reason": m.get("stop_reason"), "history": hist, "error": r["error"]})


def _model_str(c):
    m = c["model"]
    if m["type"] == "smp":
        return f"smp:{m['arch']}/{m['encoder']}{'' if m.get('pretrained', True) else '(scratch)'}"
    return f"custom:{m['file']}" + (f" {json.dumps(m['kwargs'])}" if m.get("kwargs") else "")


def t_list_runs(ctx, agent, sort_by="val_mds", limit=30):
    rows = ctx.registry.all()
    if sort_by == "val_mds":
        rows.sort(key=lambda r: r["val_score"] or -1, reverse=True)
    rows = rows[:limit]
    if not rows:
        return "no runs yet"
    R = reference(ctx.exp_cfg)
    lines = ([f"reference {R['name']}: mDS {R['mds']} | {R['params_m']} M | {R['gflops']} GFLOPs | {R['latency_ms']} ms"]
             if has_reference(ctx.exp_cfg) else []) + [
             "run_id | agent | status | val_mDS | val_mIoU | params_M | GFLOPs | latency_ms | epochs | gpu_h | model"]
    f = lambda x: f"{x:.2f}" if isinstance(x, (int, float)) else "-"
    for r in rows:
        m = r["metrics"] or {}
        v, p = m.get("eval", {}), m.get("profile", {})
        lines.append(f"{r['run_id']} | {r['agent']} | {r['status']} | {f(v.get('mds'))} | {f(v.get('miou'))} | "
                     f"{f(p.get('params_m'))} | {f(p.get('gflops'))} | {f(p.get('latency_ms'))} | "
                     f"{m.get('epochs_done', '-')} | {r['gpu_seconds'] / 3600:.2f} | {_model_str(r['config'])}")
    return "\n".join(lines)


def t_budget_status(ctx, agent):
    return ctx.ledger.status_text(agent) + f"\ncheck_model calls used: {ctx.profile_calls}"


def t_read_logs(ctx, agent, run_id, tail=60):
    if not re.fullmatch(r"run_\d{3,}", run_id or ""):
        return "invalid run_id"
    p = os.path.join(ctx.runner.runs_dir, run_id, "train.log")
    if not os.path.exists(p):
        return "no log"
    return "".join(open(p, errors="replace").readlines()[-min(int(tail), 300):])


def t_read_notes(ctx, agent, last_n=40):
    if not os.path.exists(ctx.notes_path):
        return "(notebook is empty)"
    notes = [json.loads(l) for l in open(ctx.notes_path)][-int(last_n):]
    return "\n\n".join(f"--- [{n['agent']} @ {n['gpu_h_used']:.2f} GPU-h] ---\n{n['text']}" for n in notes)


def t_write_note(ctx, agent, text):
    with open(ctx.notes_path, "a") as f:
        f.write(json.dumps({"t": time.time(), "agent": agent, "text": text[:6000],
                            "gpu_h_used": ctx.ledger.s["gpu_seconds"] / 3600}) + "\n")
    return "note saved"


def t_submit_final(ctx, agent, run_id, justification=""):
    r = ctx.registry.get(run_id)
    if not r or r["status"] != "ok":
        return f"{run_id} is not a successful run"
    json.dump({"run_id": run_id, "agent": agent, "justification": justification, "val_score": r["val_score"],
               "gpu_h_used": ctx.ledger.s["gpu_seconds"] / 3600, "auto": False, "t": time.time()},
              open(ctx.submission_path, "w"), indent=2)
    return f"submitted {run_id} (you can resubmit later; the last submission counts)"


def t_check_data(ctx, agent):
    from pipeline.datacheck import check_data
    res = check_data(ctx.exp_cfg, os.path.join(ctx.workspace, "data_check.json"), fake=ctx.runner.fake)
    return _j(res)


def t_search_literature(ctx, agent, query):
    """Literature search through the Claude API web-search tool. Counts against the trial's token budget."""
    if not ctx.exp_cfg["agents"].get("allow_literature", True):
        return "literature search is disabled in this experiment"
    cap = ctx.exp_cfg["budget"].get("max_literature_calls", 20)
    n = ctx.extra.get("lit_calls", 0)
    if n >= cap:
        return f"literature search limit reached ({cap} searches per trial)"
    ctx.extra["lit_calls"] = n + 1
    if ctx.runner.fake:
        return f"(fake mode) no real search performed for '{query}'."
    llm = ctx.exp_cfg["llm"]
    resp = ctx.client.messages.create(
        model=llm["model"], max_tokens=2000,
        tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
        messages=[{"role": "user", "content":
                   f"Search the scientific literature for: {query}\n\nReturn a concise summary (max ~300 words): "
                   f"the most relevant papers (title, year, venue if known), their key architectural ideas, and any "
                   f"reported accuracy/efficiency numbers. Say clearly when something is uncertain."}])
    u = resp.usage
    ctx.ledger.charge_tokens(agent, {"input": getattr(u, "input_tokens", 0), "output": getattr(u, "output_tokens", 0),
                                     "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
                                     "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0})
    text = "\n".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    with open(os.path.join(ctx.workspace, "literature.jsonl"), "a") as f:
        f.write(json.dumps({"t": time.time(), "agent": agent, "query": query, "summary": text}) + "\n")
    return text or "no results"


def t_read_literature(ctx, agent, last_n=10):
    p = os.path.join(ctx.workspace, "literature.jsonl")
    if not os.path.exists(p):
        return "(no literature notes yet)"
    rows = [json.loads(l) for l in open(p)][-int(last_n):]
    return "\n\n".join(f"--- [{r['agent']}] query: {r['query']} ---\n{r['summary']}" for r in rows)


def t_submit_review(ctx, agent, verdict, issues, summary=""):
    ctx.extra["pending_review"] = {"verdict": verdict, "issues": issues, "summary": summary}
    return "review saved"


def t_delegate(ctx, agent, agent_name, task):
    if ctx.delegate_fn is None:
        return "delegation is not available in this topology"
    return ctx.delegate_fn(agent, agent_name, task)


def t_submit_team_spec(ctx, agent, **spec):
    errors = ctx.spec_validator(spec) if ctx.spec_validator else []
    if errors:
        return "INVALID team spec, fix and resubmit:\n- " + "\n- ".join(errors)
    ctx.pending_spec = spec
    return "team spec accepted. You can stop now."


S = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
STR, INT = {"type": "string"}, {"type": "integer"}
CFG = {"type": "object", "description": "experiment config following the schema (model, search, seed)"}

CATALOG: dict[str, Tool] = {t.name: t for t in [
    Tool("get_task_info", "Full task description, targets, config schema and budget.", S({}), t_get_task_info),
    Tool("run_experiment", "Train and validate one model with the fixed protocol. Blocks until finished. "
         "Costs budget. Returns validation mDS/mIoU and params/FLOPs/latency.",
         S({"config": CFG, "rationale": {"type": "string", "description": "the hypothesis being tested"}},
           ["config", "rationale"]), t_run_experiment),
    Tool("check_model", "Build a model and measure parameters, FLOPs, latency and output shape WITHOUT "
         "training. Cheap; not charged as a run.", S({"config": CFG}, ["config"]), t_check_model),
    Tool("write_model", "Write a Python file defining build_model(**kwargs) -> torch.nn.Module (a custom "
         "architecture).", S({"filename": STR, "code": STR}, ["filename", "code"]), t_write_model),
    Tool("read_model", "Read a model file written earlier.", S({"filename": STR}, ["filename"]), t_read_model),
    Tool("get_results", "Full details of one run: config, validation metrics, efficiency, curve, errors.",
         S({"run_id": STR}, ["run_id"]), t_get_results),
    Tool("list_runs", "Table of runs so far with accuracy and efficiency.",
         S({"sort_by": {"type": "string", "enum": ["val_mds", "time"]}, "limit": INT}), t_list_runs),
    Tool("budget_status", "Remaining GPU hours, runs and tokens.", S({}), t_budget_status),
    Tool("check_data", "Basic facts about the training and validation data (image sizes, share of pixels per "
         "class, object sizes, images without foreground). Free; results are cached.", S({}), t_check_data),
    Tool("search_literature", "Search published papers for ideas (e.g. efficient segmentation architectures for this "
         "task). Uses web search; limited number per trial; costs LLM tokens.",
         S({"query": STR}, ["query"]), t_search_literature),
    Tool("read_logs", "Last lines of a run's training log (for debugging failures).",
         S({"run_id": STR, "tail": INT}, ["run_id"]), t_read_logs),
    Tool("read_notes", "Read the shared notebook (most recent notes).", S({"last_n": INT}), t_read_notes),
    Tool("write_note", "Add a note to the shared notebook.", S({"text": STR}, ["text"]), t_write_note),
    Tool("submit_final", "Submit the final model (a run_id) for hidden-test evaluation.",
         S({"run_id": STR, "justification": STR}, ["run_id", "justification"]), t_submit_final),
    Tool("read_literature", "Read the shared literature notes (summaries of papers found so far by any agent).",
         S({"last_n": INT}), t_read_literature),
    Tool("delegate", "Give a sub-task to a worker agent; returns the worker's report.",
         S({"agent_name": STR, "task": STR}, ["agent_name", "task"]), t_delegate),
]}

BASE_TOOLS = ["get_task_info", "budget_status", "read_notes", "write_note", "check_data", "search_literature",
              "read_literature"]
ASSIGNABLE = ["run_experiment", "check_model", "write_model", "read_model", "get_results", "list_runs",
              "read_logs", "submit_final"]

TEAM_SPEC_SCHEMA = S({
    "rationale": {"type": "string", "description": "why this design"},
    "topology": {"type": "string", "enum": ["single", "round_robin", "hub_and_spoke"]},
    "lead": {"type": "string", "description": "lead agent name (hub_and_spoke only)"},
    "agents": {"type": "array", "items": S({
        "name": {"type": "string"}, "role": {"type": "string"}, "system_prompt": {"type": "string"},
        "tools": {"type": "array", "items": {"type": "string"}},
        "budget_fraction": {"type": "number"}, "max_turns": {"type": "integer"},
    }, ["name", "role", "system_prompt", "tools"])},
}, ["rationale", "topology", "agents"])

SUBMIT_REVIEW = Tool(
    "submit_review", "Submit your review: verdict 'approve' or 'revise', and the concrete issues found.",
    S({"verdict": {"type": "string", "enum": ["approve", "revise"]},
       "issues": {"type": "array", "items": {"type": "string"}},
       "summary": {"type": "string"}}, ["verdict", "issues"]), t_submit_review)

SUBMIT_TEAM_SPEC = Tool("submit_team_spec", "Submit the multi-agent system design for the next phase.",
                        TEAM_SPEC_SCHEMA, t_submit_team_spec)


def tools_for(names: list[str]) -> list[Tool]:
    seen, out = set(), []
    for n in list(BASE_TOOLS) + list(names):
        if n not in seen and n in CATALOG:
            seen.add(n)
            out.append(CATALOG[n])
    return out


def catalog_text(exp_cfg: dict) -> str:
    custom = exp_cfg["agents"].get("allow_custom_models", True)
    return "\n".join(f"- {n}: {CATALOG[n].description}" for n in ASSIGNABLE
                     if custom or n not in ("write_model", "read_model"))
