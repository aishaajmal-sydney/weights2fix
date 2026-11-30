"""Weights2Fix remote evaluation (client side): score a model on a GPU job instead of this CPU.

The agent must run where there is internet (Gadi's agents node, 2 CPU threads), but scoring 100 768x768 tiles takes
~2 minutes there and ~seconds on a GPU. A GPU job (weights2fix.eval_server) watches a queue folder on /scratch.
A request = the model's weights (state_dict) + the structural edits made so far (pruning changes layer shapes) +
which images to score (experiment, split, tile ids, image-condition change). The server rebuilds the network from the
base checkpoint, applies the structural edits, loads the weights, scores, and writes the result back.

Used automatically by PackedScorer.score when W2F_EVAL_DIR is set and a server is alive; any problem (no server, time
out, rebuild mismatch) returns None and the caller scores locally on the CPU instead, so a run never fails because of
the server. Results are identical up to GPU/CPU floating-point rounding.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid

HEARTBEAT = "server_alive"


def alive(qdir: str, max_age: float = 60.0) -> bool:
    try:
        return time.time() - os.path.getmtime(os.path.join(qdir, HEARTBEAT)) < max_age
    except OSError:
        return False


def _note(msg):
    print(f"[remote eval] {msg}", file=sys.stderr, flush=True)


def score(qdir: str, model, scorer, keep_preds: bool, run_dir: str, timeout: float | None = None):
    import numpy as np
    import torch
    timeout = float(timeout or os.environ.get("W2F_EVAL_TIMEOUT", 900))
    rid = f"{os.uname().nodename}_{os.getpid()}_{uuid.uuid4().hex[:10]}"
    tmp = os.path.join(qdir, f".tmp_{rid}")
    req_dir, run_dir_q, done = (os.path.join(qdir, rid + s) for s in (".req", ".run", ".done"))
    rec = getattr(model, "_w2f_recipe", None) or {}
    req = {"run_dir": run_dir, "edits": rec.get("edits", []), "exp": scorer.exp_path, "split": scorer.split,
           "idx": [int(i) for i in scorer.idx], "shift": scorer.shift, "shift_seed": scorer.shift_seed,
           "keep_preds": bool(keep_preds), "client": rid}
    t0 = time.time()
    try:
        os.makedirs(tmp)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(tmp, "state.pt"))
        json.dump(req, open(os.path.join(tmp, "request.json"), "w"), default=str)
        os.rename(tmp, req_dir)
    except Exception as e:
        _note(f"could not write request ({type(e).__name__}: {e}); scoring locally")
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    res_path = os.path.join(done, "result.json")
    while not os.path.exists(res_path):
        waited = time.time() - t0
        unclaimed = os.path.exists(req_dir)
        if waited > timeout or (unclaimed and not alive(qdir, 120)) or (not unclaimed and not alive(qdir, 300)
                                                                         and not os.path.exists(res_path)):
            for p in (req_dir, run_dir_q):                       # withdraw the request if still possible
                try:
                    os.rename(p, p + ".abandoned")
                    shutil.rmtree(p + ".abandoned", ignore_errors=True)
                except OSError:
                    pass
            _note(f"no answer after {waited:.0f} s (server alive: {alive(qdir)}); scoring locally")
            return None
        time.sleep(0.3)
    try:
        res = json.load(open(res_path))
        if "error" in res:
            _note(f"server could not score: {res['error'][:300]}; scoring locally")
            return None
        if keep_preds:
            res["preds"] = list(np.load(os.path.join(done, "preds.npy")))
    except Exception as e:
        _note(f"could not read the answer ({type(e).__name__}: {e}); scoring locally")
        return None
    finally:
        shutil.rmtree(done, ignore_errors=True)
    scorer.last_seconds = round(time.time() - t0, 1)
    res["remote_seconds"] = res.pop("seconds", None)
    return res
