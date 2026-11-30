"""Fix the auto-submission bug (Weights2Fix, 7 Nov).

Bug: when the agent did not call submit, the session auto-submitted "the best evaluated version" by its version
NUMBER. If the agent had reverted and made new edits after that evaluation, the number pointed at a different edit
history, so a wrong model could be submitted (e.g. 2.42 instead of the best evaluated 52.53).

  python -m weights2fix.fix_auto patch            # 1) fix agent.py for all future runs (safe while runs continue)
  python -m weights2fix.fix_auto patch2           # 1b) no hidden state between edits (exact replay)
  python -m weights2fix.fix_auto rerun            # 3) move non-replayable runs aside so they are run again
  python -m weights2fix.fix_auto rescore [dirs]   # 2) rebuild the true best version of finished auto-submitted
                                                  #    runs from log.jsonl, re-score on validation, update result.json
                                                  #    (default: every results/w2f_repair/*__agent and results/w2f/*)
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
AGENT = os.path.join(ROOT, "weights2fix", "agent.py")

PATCHES = [
    ('            if self.best is None or out["val_mds"] > self.best["val_mds"]:\n'
     '                self.best = out\n',
     '            if self.best is None or out["val_mds"] > self.best["val_mds"]:\n'
     '                self.best = out\n'
     '                self.best_edits = list(self.edits)        # the actual edits, not only the version number\n'),
    ('            v = (self.best or {}).get("version", len(self.edits))\n',
     '            if getattr(self, "best_edits", None) is not None:   # restore the best evaluated edit history\n'
     '                self.edits = list(self.best_edits)\n'
     '                self.model = self._rebuild(len(self.edits))\n'
     '            v = len(self.edits) if getattr(self, "best_edits", None) is not None else \\\n'
     '                (self.best or {}).get("version", len(self.edits))\n'),
]


def patch():
    s = open(AGENT).read()
    if "self.best_edits = list(self.edits)" in s:
        print("agent.py already patched")
        return
    for old, new in PATCHES:
        if s.count(old) != 1:
            sys.exit(f"PATCH FAILED: text not found exactly once in agent.py:\n{old}\nSend weights2fix/agent.py to Claude.")
        s = s.replace(old, new)
    open(AGENT + ".bak", "w").write(open(AGENT).read())
    open(AGENT, "w").write(s)
    print("agent.py patched: auto-submission now keeps the best evaluated edits (backup: agent.py.bak)")


SANDBOX = os.path.join(ROOT, "weights2fix", "sandbox.py")
SB_OLD = "    return sorted(set(errs))\n"
SB_NEW = (
    "    for node in ast.walk(tree):                      # no state kept on library modules between edits\n"
    "        targets = node.targets if isinstance(node, ast.Assign) else (\n"
    "            [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else [])\n"
    "        for t in targets:\n"
    "            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id in (\n"
    "                    \"torch\", \"nn\", \"F\", \"np\", \"math\", \"tp\"):\n"
    "                errs.append(f\"do not store values on '{t.value.id}' (nothing is kept between run_edit calls; \"\n"
    "                            f\"recompute what you need inside each edit)\")\n"
    "    return sorted(set(errs))\n")
AG_OLD1 = "            before = core.weights_hash(self.model)\n"
AG_NEW1 = ("            before = core.weights_hash(self.model)\n"
           "            attrs0 = _attr_sig(self.model)                 # values stored on the model count as edits\n")
AG_OLD2 = "            if core.weights_hash(self.model) == before:"
AG_NEW2 = "            if core.weights_hash(self.model) == before and _attr_sig(self.model) == attrs0:"
AG_OLD3 = "class Session:\n"
AG_NEW3 = ("def _attr_sig(model):\n"
           "    return tuple(sorted((n, tuple(sorted(k for k in vars(m) if not k.startswith('_'))))\n"
           "                        for n, m in model.named_modules()))\n\n\n"
           "class Session:\n")


def patch2():
    sb, ag = open(SANDBOX).read(), open(AGENT).read()
    if "no state kept on library modules" not in sb:
        if sb.count(SB_OLD) != 1:
            sys.exit("PATCH FAILED (sandbox.py): send weights2fix/sandbox.py to Claude")
        open(SANDBOX + ".bak2", "w").write(sb)
        open(SANDBOX, "w").write(sb.replace(SB_OLD, SB_NEW))
        print("sandbox.py patched: storing values on torch/nn/F/np/math is refused")
    else:
        print("sandbox.py already patched")
    if "_attr_sig" not in ag:
        for old in (AG_OLD1, AG_OLD2, AG_OLD3):
            if ag.count(old) != 1:
                sys.exit(f"PATCH FAILED (agent.py): text not found exactly once:\n{old}\nSend weights2fix/agent.py to Claude")
        open(AGENT + ".bak2", "w").write(ag)
        ag = ag.replace(AG_OLD1, AG_NEW1).replace(AG_OLD2, AG_NEW2).replace(AG_OLD3, AG_NEW3)
        open(AGENT, "w").write(ag)
        print("agent.py patched: steps that store values on the model are recorded as edits (exact replay)")
    else:
        print("agent.py already patched (hidden state)")


def rerun():
    """Delete the runs listed in not_replayable.json so the experiment runs them again."""
    import shutil
    p = os.path.join(ROOT, "results", "w2f_repair", "not_replayable.json")
    if not os.path.exists(p):
        sys.exit("nothing to re-run")
    for d in json.load(open(p)):
        if os.path.isdir(d):
            shutil.move(d, d + "__not_replayable")
            print("moved aside for re-run:", os.path.basename(d))
    os.remove(p)
    print("the running experiment (or a restart of it) will re-run these cases")


def best_history(log_path):
    """Replay log.jsonl: edits append, reverts truncate; return (best val, edits at that evaluation)."""
    edits, best = [], None
    for line in open(log_path):
        e = json.loads(line)
        k = e.get("kind")
        if k == "edit":
            edits.append(e["code"])
        elif k == "revert":
            edits = edits[:int(e["version"])]
        elif k == "evaluate":
            v = e["result"]["val_mds"]
            if int(e["result"]["version"]) != len(edits):
                raise RuntimeError(f"log replay out of step at t={e.get('t')}: version {e['result']['version']} vs "
                                   f"{len(edits)} edits")
            if best is None or v > best[0]:
                best = (v, list(edits))
    return best


def rescore(dirs):
    import yaml
    from weights2fix import core, edits as E
    from weights2fix.run import make_base_fn
    core.torch_setup()
    scorers = {}
    n_fixed = 0
    failed = []
    for d in dirs:
        rp, lp = os.path.join(d, "result.json"), os.path.join(d, "log.jsonl")
        if not (os.path.exists(rp) and os.path.exists(lp)):
            continue
        r = json.load(open(rp))
        if r.get("method") != "agent" or not r.get("auto_submitted") or r.get("auto_fix_applied"):
            continue
        st = json.load(open(os.path.join(d, "setup.json")))
        best = best_history(lp)
        if best is None:
            print(f"{os.path.basename(d)}: no evaluation in the log; submission = starting model")
            best = (st["start_val_mds"], [])
        exp_path = "configs/experiment.yaml"
        if exp_path not in scorers:
            exp = yaml.safe_load(open(os.path.join(ROOT, exp_path)))
            scorers[exp_path] = (exp, core.Scorer(exp, "val"), core.probe_images(exp))
        exp, scorer, probe = scorers[exp_path]
        fault = (st.get("fault") or {}).get("type")
        m = make_base_fn(st["run_dir"], fault, st.get("seed", 0), probe if st.get("probe") == "val4" else None)()
        bad = None
        for code in best[1]:
            res = E.replay(m, code, scorer.size)
            if not res["ok"]:
                bad = res["error"]
                break
        if bad:
            failed.append(d)
            print(f"{os.path.basename(d)}: NOT REPLAYABLE ({bad[:120]}) -> will be re-run", flush=True)
            continue
        sc = scorer.score(m)
        old = r["val_mds"]
        json.dump(r, open(os.path.join(d, "result_before_autofix.json"), "w"), indent=1)
        sub = {"version": len(best[1]), "explanation": "(no explicit submission: best evaluated version, rebuilt from "
               "the log after the auto-submission fix)", "edits": best[1], "auto": True}
        core.save_json(os.path.join(d, "submission.json"), sub)
        r.update(val_mds=sc["mds"], val_miou=sc["miou"], submitted_version=len(best[1]),
                 efficiency=core.efficiency(m, scorer.size), auto_fix_applied=True,
                 recovered=(r.get("task", st.get("task")) == "repair" and sc["mds"] >= r["healthy_val_mds"] - 1.0))
        core.save_json(rp, r)
        tr = os.path.join(d, "test_result.json")
        if os.path.exists(tr):
            os.rename(tr, os.path.join(d, "test_result_before_autofix.json"))
        n_fixed += 1
        flag = "" if abs(sc["mds"] - best[0]) < 0.05 else f"  (log said {best[0]:.2f}: CHECK)"
        print(f"{os.path.basename(d)}: val {old:.2f} -> {sc['mds']:.2f} (best evaluated version){flag}", flush=True)
    print(f"{n_fixed} auto-submitted runs re-scored")
    if failed:
        json.dump(failed, open(os.path.join(ROOT, "results", "w2f_repair", "not_replayable.json"), "w"), indent=1)
        print(f"{len(failed)} runs could not be replayed (they relied on values kept between steps); to re-run them:\n"
              f"  python -m weights2fix.fix_auto rerun")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("patch", "patch2", "rescore", "rerun"):
        sys.exit(__doc__)
    if sys.argv[1] == "patch":
        patch()
    elif sys.argv[1] == "patch2":
        patch2()
    elif sys.argv[1] == "rerun":
        rerun()
    else:
        dirs = sys.argv[2:] or (sorted(glob.glob(os.path.join(ROOT, "results", "w2f_repair", "*__agent")))
                                + sorted(glob.glob(os.path.join(ROOT, "results", "w2f", "*_agent")))
                                + [os.path.join(ROOT, "results", "w2f", "improve_run018")])
        rescore(dirs)
