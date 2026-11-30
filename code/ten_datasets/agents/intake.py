"""One-time intake with the human (Elyas's workflow).

1. The human writes the task, objectives and important points ONCE (configs/human_brief.md).
2. The meta-agent reads it and asks clarifying questions ONCE (one round, at most N questions).
3. The human answers in the terminal.
4. The meta-agent writes the final brief. Everything is saved to a JSON file.

The SAME saved brief is then given to every condition (meta-agent, fixed team, single agent), so the
comparison stays fair. After the intake no human input is used.

  python -m agents.intake --human configs/human_brief.md --out results/briefs/crack500.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.llm import ClaudeAgent, Tool, make_client  # noqa: E402
from pipeline.budget import Ledger  # noqa: E402

INTAKE_PROMPT = """You are the META-AGENT that will lead an autonomous machine-learning project. Before you
start, you get ONE chance to talk to the person who needs the model. After this conversation you will
work on your own for hours, with no further human input, and then return a final model.

WHO YOU ARE TALKING TO: assume an engineer on a construction site. They know their job and their site
very well, but they have NO machine-learning background. They do not know what mDS, IoU, parameters,
FLOPs or milliseconds of latency mean, and they cannot say how much accuracy they would trade for speed.
It is YOUR job to turn their practical needs into technical targets.

Read their brief and the fixed facts below. Then:
1. Call ask_human ONCE with your clarifying questions (at most {max_q}). Rules for the questions:
   - Use plain, everyday language. No ML jargon, no metric names, no numbers they cannot judge.
   - Ask only about their work and situation: where and on what device the tool will run, whether
     results are needed on the spot or can wait, which mistake is worse for them (missing a real crack
     or a false alarm), and practical conditions on site (internet, battery, lighting).
   - Do NOT ask them to choose between accuracy, speed and size, or how much accuracy they would give
     up. They cannot judge this; deciding the trade-off from their situation is YOUR job.
   - Do NOT ask what kind of cracks or images they have. Cracks differ between projects; the
     agents must find out from the dataset itself, and the model must suit that dataset.
   - Where it helps, offer 2-3 simple options to choose from. "Not sure" is always a valid answer.
   - Do not ask about things the fixed facts already decide.
2. After reading the answers, call submit_brief with a clear, complete final brief that any agent can
   follow without the human. It must contain, in this order:
   a) THE HUMAN'S NEEDS: what they said, quoted faithfully in their own words.
   b) TECHNICAL INTERPRETATION: how you translate those needs into objectives, their priority order,
      acceptable trade-offs (e.g. how much accuracy may be given up for speed/size), and how the final
      model should be chosen. Also state which existing (human-designed) models the final model should
      be compared with, given the deployment: e.g. lightweight models for an on-device tool, larger
      state-of-the-art models for a tool that runs on a powerful GPU. Mark clearly which targets come from the human's answers and which are
      your own assumptions (e.g. where they answered "not sure"), and give a short reason for each.
   c) The constraints from the fixed facts.
   Do not invent requirements the human did not give; where you must assume, say so.

FIXED FACTS (cannot be changed by anyone)
{facts}

HUMAN'S BRIEF
{human}
"""


def _read_answers(questions: list[str]) -> list[dict]:
    print("\n" + "=" * 70 + "\nThe meta-agent has some questions. Type your answer after each one.\n"
          "Finish an answer with an EMPTY line.\n" + "=" * 70, flush=True)
    qa = []
    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. {q}\n> ", end="", flush=True)
        lines = []
        while True:
            line = sys.stdin.readline()
            if not line or not line.strip():
                break
            lines.append(line.rstrip("\n"))
        qa.append({"question": q, "answer": "\n".join(lines).strip() or "(no answer)"})
    return qa


def run_intake(exp_cfg: dict, human_text: str, out_path: str, client=None, max_q: int = 6,
               answer_fn=None) -> dict:
    state = {"qa": None, "brief": None}
    P = exp_cfg["protocol"]
    from pipeline.task import class_names, has_reference, is_multiclass
    MC = is_multiclass(exp_cfg)
    loss = "cross-entropy + Dice loss" if MC else "Dice loss"
    facts = (f"Dataset: {exp_cfg['data']['dataset']} (fixed split). Training protocol fixed for every model: "
             f"{P['image_size']}x{P['image_size']}, {loss}, Adam lr {P['lr']}, batch {P['batch_size']}, "
             f"{P['epochs']} epochs, augmentation {P['augment']}. Only the model architecture may differ. "
             f"Metrics: mDS, mIoU, parameters, FLOPs, latency.")
    if MC:
        facts += (f" Task: {exp_cfg['data'].get('task', 'multi-class segmentation')}. Classes: "
                  f"{', '.join(class_names(exp_cfg))}. {exp_cfg['data'].get('description', '')}")
    if has_reference(exp_cfg):
        facts += (f" Reference: {exp_cfg['reference']['name']} "
                  f"(mDS {exp_cfg['reference']['mds']}, {exp_cfg['reference']['params_m']} M params, "
                  f"{exp_cfg['reference']['gflops']} GFLOPs, {exp_cfg['reference']['latency_ms']} ms; this is a "
                  f"TEST-set score from the paper, while scores during the search are on the validation set).")
    else:
        facts += " No published reference exists under this protocol."
    B = exp_cfg.get("budget", {})
    facts += (f"\nCompute budget per approach: {B.get('gpu_hours')} GPU-hours on one NVIDIA V100, at most "
              f"{B.get('max_runs')} training runs, at most {B.get('per_run_max_hours')} GPU-hours per run; runs "
              f"are sequential. Short schedules may be used to screen designs. Latency is measured on the V100 "
              f"(batch 1, FP32, {P['image_size']}x{P['image_size']}).")
    pol = (exp_cfg.get("agents") or {}).get("custom_model_policy")
    if pol:
        from pipeline.codepolicy import policy_text
        facts += ("\nResearch rule: in each run, design an architecture, test it, and improve it. "
                  + policy_text(pol))
    facts += ("\nData: images and objects differ between projects. Check the dataset (e.g. image sizes, object "
              "sizes, share of pixels per class) and design for what it actually contains." if MC else
              "\nData: cracks and images differ between projects. Check the dataset (e.g. image "
              "sizes, crack widths, crack share of pixels) and design for the cracks it actually contains.")
    seeds = (exp_cfg.get("evaluation") or {}).get("final_seeds")
    if seeds:
        facts += (f"\nOne final model is submitted. An independent evaluator retrains it with the full "
                  f"protocol and {len(seeds)} seeds and reports the test-set score.")

    def ask_human(ctx, agent, questions):
        if state["qa"] is not None:
            return "You already asked your questions; only one round is allowed. Now call submit_brief."
        qs = [str(q) for q in questions][:max_q]
        state["qa"] = (answer_fn or _read_answers)(qs)
        return json.dumps(state["qa"], indent=1)

    def submit_brief(ctx, agent, brief):
        state["brief"] = brief
        return "brief saved"

    tools = [
        Tool("ask_human", f"Ask the human up to {max_q} clarifying questions, once.",
             {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
              "required": ["questions"]}, ask_human),
        Tool("submit_brief", "Save the final brief that all agents will follow.",
             {"type": "object", "properties": {"brief": {"type": "string"}}, "required": ["brief"]},
             submit_brief),
    ]
    ws = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(ws, exist_ok=True)
    ledger = Ledger(os.path.join(ws, "intake_ledger.json"), 1, 1, 1)

    class Ctx:  # minimal context for ClaudeAgent
        pass
    ctx = Ctx()
    ctx.workspace, ctx.ledger = ws, ledger
    ctx.client = client or make_client(exp_cfg["llm"])
    prompt = INTAKE_PROMPT.format(max_q=max_q, facts=facts, human=human_text)
    if MC:   # the same rules, with the crack-specific examples made general
        prompt = (prompt.replace("(missing a real crack\n     or a false alarm)", "(missing or mislabelling a real "
                                 "object, or a false alarm)")
                  .replace("Do NOT ask what kind of cracks or images they have. Cracks differ between projects; the",
                           "Do NOT ask what kind of objects or images they have. Data differ between projects; the"))
    agent = ClaudeAgent("meta_intake", prompt,
                        tools, ctx, exp_cfg["llm"], max_turns=6)
    agent.run("Start the intake now.")
    if state["brief"] is None:
        agent.run("Please call submit_brief now with the final brief.")
    if state["brief"] is None:
        raise RuntimeError("the meta-agent did not produce a brief")
    out = {"created": time.strftime("%Y-%m-%d %H:%M"), "human_brief": human_text, "questions_and_answers":
           state["qa"] or [], "final_brief": state["brief"], "intake_tokens": ledger.s["tokens"]}
    json.dump(out, open(out_path, "w"), indent=2)
    write_record(out, os.path.splitext(out_path)[0] + "_intake_record.md")
    return out


def write_record(out: dict, path: str):
    """Human-readable record of the intake (for the paper's appendix)."""
    lines = [f"# Intake record ({out['created']})", "", "## Human brief", "", out["human_brief"].strip(), "",
             "## Questions asked by the meta-agent and the human's answers", ""]
    for i, x in enumerate(out["questions_and_answers"], 1):
        lines += [f"**Q{i}.** {x['question']}", "", f"**A{i}.** {x['answer']}", ""]
    lines += ["## Final brief (given to every approach)", "", out["final_brief"].strip(), ""]
    open(path, "w").write("\n".join(lines))


def brief_text(path: str) -> str:
    """The text given to every agent in every condition."""
    b = json.load(open(path))
    qa = "\n".join(f"- Q: {x['question']}\n  A: {x['answer']}" for x in b["questions_and_answers"])
    return (f"{b['final_brief']}\n\n(Original human brief:)\n{b['human_brief']}\n\n"
            f"(Questions asked at the start and the human's answers:)\n{qa or '- none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="configs/human_brief.md")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--max_questions", type=int, default=6)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} already exists. A brief is made once; delete it only if you really "
                         f"want to redo the intake.")
    exp = yaml.safe_load(open(a.config))
    out = run_intake(exp, open(a.human).read(), a.out, max_q=a.max_questions)
    print("\n" + "=" * 70 + "\nFINAL BRIEF (given to every condition):\n" + "=" * 70)
    print(out["final_brief"])
    print(f"\nSaved to {a.out}")
    print(f"Readable record of questions and answers: {os.path.splitext(a.out)[0]}_intake_record.md")


if __name__ == "__main__":
    main()
