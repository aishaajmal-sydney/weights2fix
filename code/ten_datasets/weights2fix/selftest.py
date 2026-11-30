"""Weights2Fix self-test on Gadi (needs torch; no GPU, no API key, ~1-2 min):

  python -m weights2fix.selftest
Builds a tiny synthetic dataset and a tiny trained-looking model, then checks: fault planting, the sandbox's
refusals (gradients, training, files), the agent loop end to end with a scripted mock client (edit, revert,
evaluate, view, submit, replay), the non-LLM baselines, and the hidden-test scoring script.
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TINY = """import torch.nn as nn
def build_model(**kw):
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 1, 1))
"""

FIX = """convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
rms = {n: float(m.weight.pow(2).mean().sqrt()) for n, m in convs}
med = sorted(rms.values())[len(rms) // 2]
worst = max(rms, key=lambda n: abs(math.log(max(rms[n], 1e-12) / med)))
dict(convs)[worst].weight.mul_(med / rms[worst])
print('rescaled', worst)
"""


class MockClient:
    """Scripted stand-in for Claude: inspect, try a forbidden edit, fix, evaluate, revert, re-apply, submit."""

    def __init__(self):
        self.ids = itertools.count()
        self.messages = self

    def _r(self, blocks, stop="tool_use"):
        class St:
            def __init__(s, m): s.m = m
            def __enter__(s): return s
            def __exit__(s, *a): return False
            def get_final_message(s): return s.m
        return St(NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=500, output_tokens=100,
                                                                cache_creation_input_tokens=0, cache_read_input_tokens=0)))

    def stream(self, **kw):
        turn = (len(kw["messages"]) - 1) // 2
        steps = [("list_layers", {}), ("activation_stats", {"n_images": 2}), ("evaluate", {}),
                 ("run_edit", {"code": "loss = model(torch.zeros(1,3,8,8)).sum()\nloss.backward()", "note": "forbidden"}),
                 ("run_edit", {"code": "model.train()", "note": "forbidden"}),
                 ("run_edit", {"code": FIX, "note": "rescale the outlier layer"}),
                 ("evaluate", {}), ("revert", {"version": 0}),
                 ("run_edit", {"code": FIX, "note": "re-apply"}),
                 ("view_predictions", {"which": "worst", "n": 2}),
                 ("submit", {"version": 1, "explanation": "one layer had weights ~50x its peers; rescaled it"})]
        if turn < len(steps):
            n, a = steps[turn]
            return self._r([NS(type="tool_use", id=f"tu_{next(self.ids)}", name=n, input=a)])
        return self._r([NS(type="text", text="done")], "end_turn")


def build_env(tmp):
    import cv2
    import numpy as np
    import torch
    import yaml
    d = os.path.join(tmp, "data")
    os.makedirs(d)
    lines = []
    for i in range(12):
        img = np.random.RandomState(i).randint(0, 255, (64, 64, 3)).astype("uint8")
        m = np.zeros((64, 64), "uint8"); m[20 + i:24 + i, :] = 255
        img[m > 0] = 30
        cv2.imwrite(f"{d}/{i}.jpg", img); cv2.imwrite(f"{d}/{i}.png", m)
        lines.append(f"{i}.jpg {i}.png")
    for s in ("train", "val", "test"):
        open(f"{d}/{s}.txt", "w").write("\n".join(lines))
    exp = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment.yaml")))
    exp["data"].update(data_root=d, train_list="train.txt", val_list="val.txt", test_list="test.txt")
    exp["protocol"]["image_size"] = 64
    ep = os.path.join(tmp, "exp.yaml"); yaml.safe_dump(exp, open(ep, "w"))
    run = os.path.join(tmp, "run"); os.makedirs(run)
    open(f"{run}/tiny.py", "w").write(TINY)
    yaml.safe_dump({"model": {"type": "custom", "file": "tiny.py", "kwargs": {}}, "search": {"epochs": 80}, "seed": 0},
                   open(f"{run}/config.yaml", "w"))
    sys.path.insert(0, ROOT)
    from pipeline.models import build_model
    torch.manual_seed(0)
    torch.save(build_model({"model": {"type": "custom", "file": "tiny.py", "kwargs": {}}}, run).state_dict(),
               f"{run}/model.pt")
    return ep, run


def sh(*args):
    p = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"FAILED: {' '.join(args)}\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
    return p.stdout


def main():
    sys.path.insert(0, ROOT)
    import torch
    from weights2fix import core, faults, sandbox
    tmp = tempfile.mkdtemp()
    try:
        ep, run = build_env(tmp)
        # faults + sandbox
        for ft in faults.TYPES:
            m, _ = core.load_run(run)
            before = core.weights_hash(m)
            spec = faults.plant(m, ft, 0)
            assert core.weights_hash(m) != before, ft
        m, _ = core.load_run(run)
        for bad in ["model.train()", "x = model[0].weight.grad", "import os", "torch.save(model, 'x')",
                    "opt = torch.optim.SGD(model.parameters(), 0.1)", "model.__class__"]:
            assert sandbox.run(bad, m)["error"].startswith("REFUSED"), bad
        for bad in ["y = model(torch.zeros(1, 3, 16, 16))", "y = model[0](torch.zeros(1, 3, 16, 16))",
                    "y = model.forward(torch.zeros(1, 3, 16, 16))",
                    "y = F.conv2d(torch.zeros(1, 3, 16, 16), model[0].weight)"]:
            r = sandbox.run(bad, m)
            assert not r["ok"] and r["error"].startswith("REFUSED"), (bad, r)
        assert sandbox.run("model[0].weight.mul_(2.0)\nprint('ok')", m)["ok"]
        # GroupNorm model (like the pilot's litecrack3): scaling a conv is normalised away, so the fault must move on
        import torch.nn as nn
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.ReLU())
        for ft in ("zero_layer", "scale_layer", "sign_flip", "channel_swap"):
            torch.manual_seed(0)
            g = nn.Sequential(blk(3, 8), blk(8, 8), blk(8, 8), blk(8, 8), nn.Conv2d(8, 1, 1)).eval()
            ref = faults._probe(g)
            spec = faults.plant(g, ft, 0)
            assert faults._changed(ref, faults._probe(g)), (ft, spec)
        # structural pruning tool (compress): our code removes channels and adjusts dependent layers; exact replay
        try:
            import torch_pruning  # noqa: F401
            from weights2fix import edits
            pm, _ = core.load_run(run)
            p0 = sum(p.numel() for p in pm.parameters())
            r = edits.apply_prune(pm, "3", [0, 1, 2], 64)
            assert r["ok"], r
            p1 = sum(p.numel() for p in pm.parameters())
            pm2, _ = core.load_run(run)
            assert edits.replay(pm2, {"op": "prune", "module": "3", "channels": [0, 1, 2]}, 64)["ok"]
            x = torch.randn(1, 3, 64, 64)
            assert p1 < p0 and torch.equal(pm(x), pm2(x))
            assert not edits.apply_prune(pm, "3", list(range(5)), 64)["ok"]       # cannot remove every channel
            print(f"pruning tool ok: parameters {p0} -> {p1}, exact replay")
        except ImportError:
            print("pruning tool NOT tested: pip install torch-pruning (needed only for the compress task)")
        print("faults and sandbox ok: 6 fault types (each changes the output, also with GroupNorm); gradients, "
              "training, files, optimisers, dunders and running the network inside edits refused")
        # agent end to end (mock) + baselines + test scoring
        out = os.path.join(tmp, "w2f")
        sh("weights2fix.run", "--run_dir", run, "--task", "repair", "--fault", "scale_layer", "--exp", ep,
           "--out", f"{out}/agent", "--budget", "10", "--mock", "--allow_no_effect")
        res = json.load(open(f"{out}/agent/result.json"))
        log = [json.loads(l) for l in open(f"{out}/agent/log.jsonl")]
        kinds = [e["kind"] for e in log]
        assert kinds.count("edit_failed") == 2 and "revert" in kinds and res["submitted_version"] == 1, kinds
        assert res["evaluations_used"] == 4, res["evaluations_used"]
        print(f"agent loop ok: refusals, edit, revert, replay, submit; evaluations {res['evaluations_used']}; "
              f"val mDS start {res['start_val_mds']:.2f} -> {res['val_mds']:.2f}")
        for b, f in (("norm_outlier_reset", "scale_layer"), ("bn_recalibration", "bn_stats"), ("none", "zero_layer")):
            sh("weights2fix.run", "--run_dir", run, "--task", "repair", "--fault", f, "--exp", ep,
               "--out", f"{out}/{b}", "--baseline", b, "--allow_no_effect")
        print("baselines ok:", {b: round(json.load(open(f"{out}/{b}/result.json"))["val_mds"], 2)
                                for b in ("norm_outlier_reset", "bn_recalibration", "none")})
        print(sh("weights2fix.test_eval", f"{out}/agent", f"{out}/norm_outlier_reset", "--exp", ep).strip())
        # search baseline: same evaluation budget, random greedy perturbation, saved weights replayed at test time
        sh("weights2fix.run", "--run_dir", run, "--task", "repair", "--fault", "scale_layer", "--exp", ep,
           "--out", f"{out}/random_search", "--baseline", "random_search", "--budget", "8", "--allow_no_effect")
        rs = json.load(open(f"{out}/random_search/result.json"))
        assert rs["info"]["evaluations"] == 8 and len(rs["info"]["trace"]) == 8, rs["info"]
        assert rs["val_mds"] >= rs["start_val_mds"] - 1e-6, (rs["val_mds"], rs["start_val_mds"])
        assert os.path.exists(f"{out}/random_search/random_search_final.pt")
        sh("weights2fix.run", "--run_dir", run, "--task", "quantize", "--bits", "3", "--exp", ep,
           "--out", f"{out}/random_search_q", "--baseline", "random_search", "--budget", "5", "--allow_no_effect")
        tline = sh("weights2fix.test_eval", f"{out}/random_search", f"{out}/random_search_q", "--exp", ep).strip()
        tr = json.load(open(f"{out}/random_search/test_result.json"))
        assert tr["method"] == "baseline:random_search", tr["method"]
        print(f"search baseline ok: 8 evaluations, {rs['info']['accepted']} kept, val mDS "
              f"{rs['start_val_mds']:.2f} -> {rs['val_mds']:.2f}; quantize run and test replay ok")
        print(tline)
        print("\nWEIGHTS2FIX SELF-TEST PASSED")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
