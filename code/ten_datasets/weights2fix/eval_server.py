"""Weights2Fix evaluation server (runs as a GPU job; no internet needed). See weights2fix/remote.py.

  python -m weights2fix.eval_server --queue results/w2f_mc/eval_queue [--idle_minutes 120]

Watches the queue folder: claims a request (<id>.req -> <id>.run, an atomic rename, so several servers can share one
queue), rebuilds the network (base checkpoint -> structural edits -> the client's weights), scores it on the GPU with
exactly the scorer the client described, writes result.json (+ preds.npy) and renames to <id>.done. Writes a
heartbeat file every few seconds; exits after --idle_minutes without requests (so an idle server stops costing SU).
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("W2F_EVAL_DIR", None)            # the server itself always scores locally

from weights2fix import core, edits  # noqa: E402
from weights2fix.remote import HEARTBEAT  # noqa: E402


class Server:
    def __init__(self, qdir, max_scorers=24):
        import torch
        self.torch = torch
        self.qdir = qdir
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bases, self.exps = {}, {}
        self.scorers = collections.OrderedDict()
        self.max_scorers = max_scorers
        self.served = 0

    def exp(self, path):
        import yaml
        if path not in self.exps:
            e = yaml.safe_load(open(path))
            e["_path"] = path
            self.exps[path] = e
        return self.exps[path]

    def scorer(self, req):
        key = (req["exp"], req["split"], tuple(req["idx"]), req.get("shift"), req.get("shift_seed", 0))
        if key in self.scorers:
            self.scorers.move_to_end(key)
            return self.scorers[key]
        s = core.PackedScorer(self.exp(req["exp"]), req["split"])
        names = s.names
        s.idx = list(req["idx"])
        s.names = [names[i] for i in s.idx]
        s.pairs = [(n, n) for n in s.names]
        s.shift, s.shift_seed = req.get("shift"), req.get("shift_seed", 0)
        s.cache_tiles = 10 ** 9
        s._build_cache()
        self.scorers[key] = s
        while len(self.scorers) > self.max_scorers:
            self.scorers.popitem(last=False)
        return s

    def model(self, req, sd, size):
        rd = req["run_dir"]
        if rd not in self.bases:
            self.bases[rd] = core.load_run(rd)[0].cpu()
        attempts = [[e for e in req["edits"] if isinstance(e, dict)], list(req["edits"])]   # structure only, then all
        err = None
        for el in attempts:
            m = copy.deepcopy(self.bases[rd])
            try:
                for e in el:
                    r = edits.replay(m, e, size)
                    if not r["ok"]:
                        raise RuntimeError(f"replay failed: {r['error']}")
                m.load_state_dict(sd, strict=True)
                return m
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:500]}"
        raise RuntimeError(f"could not rebuild the client's network: {err}")

    def handle(self, run):
        import numpy as np
        t0 = time.time()
        req = json.load(open(os.path.join(run, "request.json")))
        sd = self.torch.load(os.path.join(run, "state.pt"), map_location="cpu")
        sc = self.scorer(req)
        m = self.model(req, sd, sc.size).to(self.dev).eval()
        r = sc.score(m, keep_preds=req.get("keep_preds", False))
        if req.get("keep_preds"):
            np.save(os.path.join(run, "preds.npy"), np.stack(r.pop("preds")).astype(np.uint8))
        r["seconds"] = round(time.time() - t0, 2)
        r["device"] = str(self.dev)
        return r

    def beat(self):
        with open(os.path.join(self.qdir, HEARTBEAT), "w") as f:
            f.write(f"{time.time()} served={self.served} device={self.dev}\n")

    def loop(self, idle_minutes):
        os.makedirs(self.qdir, exist_ok=True)
        last_req, last_beat = time.time(), 0.0
        print(f"eval server on {self.dev}, queue {self.qdir}", flush=True)
        while True:
            if time.time() - last_beat > 5:
                self.beat()
                last_beat = time.time()
            reqs = sorted((os.path.join(self.qdir, d) for d in os.listdir(self.qdir) if d.endswith(".req")),
                          key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0)
            if not reqs:
                if time.time() - last_req > idle_minutes * 60:
                    print(f"idle for {idle_minutes} min: stopping ({self.served} evaluations served)", flush=True)
                    try:
                        os.remove(os.path.join(self.qdir, HEARTBEAT))
                    except OSError:
                        pass
                    return
                time.sleep(0.2)
                continue
            r = reqs[0]
            run = r[:-4] + ".run"
            try:
                os.rename(r, run)                    # claim (atomic); another server may have taken it
            except OSError:
                continue
            last_req = time.time()
            try:
                res = self.handle(run)
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {str(e)[:1500]}"}
            try:                                     # the client may have given up and withdrawn the request
                tmp = os.path.join(run, "result.json.tmp")
                json.dump(res, open(tmp, "w"), default=str)
                os.rename(tmp, os.path.join(run, "result.json"))
                os.rename(run, r[:-4] + ".done")
            except OSError:
                pass
            self.served += 1
            print(f"[{time.strftime('%H:%M:%S')}] {os.path.basename(r)[:-4]}: "
                  f"{'ERROR ' + res['error'][:150] if 'error' in res else 'mDS %.2f in %.1f s' % (res['mds'], res['seconds'])}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--idle_minutes", type=float, default=120)
    a = ap.parse_args()
    core.torch_setup()
    Server(os.path.abspath(a.queue)).loop(a.idle_minutes)


if __name__ == "__main__":
    main()
