"""Weights2Fix MULTI-CLASS self-test (needs torch + torch_pruning; no GPU, no API key; a few minutes):

  python -m weights2fix.selftest_mc
Builds a tiny packed 3-class dataset (64x64 tiles) and a tiny network whose 1-channel output layer is replaced by a
3-class one (as for the Weights2Fix base models), then checks with a scripted mock Claude:
  the packed scorer (mDS / mIoU, evenly spaced subsets, image-condition changes by global tile id),
  fault planting (never the output layer; output_bias pushes one class everywhere), the baselines (logit-bias tuning,
  magnitude pruning keeps the class channels, MSE clipping, BN re-calibration, outlier reset),
  all five tasks end to end through weights2fix.run (agent and baselines), and the hidden-test scoring script.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from weights2fix.selftest import FIX, MockClient  # noqa: E402

TINY = """import torch.nn as nn
def build_model(**kw):
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 1, 1))
"""
CLIP = """for m in model.modules():
    if isinstance(m, nn.Conv2d):
        mx = float(m.weight.abs().max())
        m.weight.clamp_(-0.7 * mx, 0.7 * mx)
print('clipped')
"""
BIAS = """head = [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]
head.bias[1] += 0.05
print('raised class 1 logit')
"""
STEPS = {
    "repair": [("list_layers", {}), ("evaluate", {}), ("run_edit", {"code": FIX, "note": "rescale outlier"}),
               ("evaluate", {}), ("view_predictions", {"which": "worst", "n": 2}),
               ("submit", {"version": 1, "explanation": "rescaled the outlier layer"})],
    "quantize": [("evaluate", {}), ("run_edit", {"code": CLIP, "note": "clip ranges"}), ("evaluate", {}),
                 ("submit", {"version": 1, "explanation": "clipped outliers"})],
    "improve": [("evaluate", {}), ("run_edit", {"code": BIAS}), ("evaluate", {}),
                ("submit", {"version": 1, "explanation": "bias"})],
    "improve_targeted": [("error_profile", {}), ("run_edit", {"code": BIAS}), ("evaluate", {}), ("error_profile", {}),
                         ("submit", {"version": 1, "explanation": "class 1 under-predicted; raised its bias"})],
    "compress": [("prune_ratio", {"ratios": {"3": 0.25}}), ("evaluate", {}),
                 ("prune_channels", {"module": "9", "channels": [0]}),          # output layer: must be refused
                 ("prune_ratio", {"ratios": {"6": 0.5}}), ("evaluate", {}),
                 ("submit", {"version": 2, "explanation": "pruned layers 3 and 6"})],
    "adapt": [("error_profile", {}), ("run_edit", {"code": BIAS}), ("evaluate", {}),
              ("view_predictions", {"which": "spread", "n": 2}),
              ("submit", {"version": 1, "explanation": "bias for the new condition"})],
}


STEPS["adapt_recal"] = [("recalibrate_normalisation", {}), ("evaluate", {}), ("run_edit", {"code": BIAS}),
                        ("evaluate", {}), ("submit", {"version": 2, "explanation": "recalibrated, then bias"})]


class MockClientMC(MockClient):
    def __init__(self, task):
        super().__init__()
        self.steps = STEPS["adapt_recal" if task == "adapt" and os.environ.get("W2F_MOCK_RECAL") else task]

    def stream(self, **kw):
        from types import SimpleNamespace as NS
        turn = (len(kw["messages"]) - 1) // 2
        if turn < len(self.steps):
            n, a = self.steps[turn]
            return self._r([NS(type="tool_use", id=f"tu_{next(self.ids)}", name=n, input=a)])
        return self._r([NS(type="text", text="done")], "end_turn")


def build_env(tmp, C=3, S=64, n=12):
    import numpy as np
    import torch
    import yaml
    from pipeline.models import build_model
    d = os.path.join(tmp, "packed", "tiny")
    os.makedirs(d)
    meta = {"classes": ["background", "thing", "stuff"], "num_classes": C, "tile": S, "splits": {}}
    for k, split in enumerate(("train", "val", "test")):
        rng = np.random.default_rng(k)
        X = rng.integers(0, 255, (n, S, S, 3)).astype(np.uint8)
        Y = np.zeros((n, S, S), np.uint8)
        for i in range(n):
            Y[i, 10 + i:30 + i, :] = 1
            Y[i, :, 40:50] = 2
            Y[i, :3, :3] = 255
            X[i][Y[i] == 1] = (200, 30, 30)
            X[i][Y[i] == 2] = (30, 30, 200)
        np.save(os.path.join(d, f"{split}_img.npy"), X)
        np.save(os.path.join(d, f"{split}_mask.npy"), Y)
        meta["splits"][split] = {"tiles": n, "sources": [f"photo{j}.jpg" for j in range(n // 2)],
                                 "tile_index": [[i // 2, (i % 2) * S, 0] for i in range(n)]}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment_cdw.yaml")))
    exp = {"llm": base["llm"],
           "data": {"dataset": "tiny", "format": "packed", "data_root": d, "train_list": "train", "val_list": "val",
                    "test_list": "test", "num_classes": C, "class_names": meta["classes"]},
           "protocol": dict(base["protocol"], image_size=S)}
    run = os.path.join(tmp, "run")
    os.makedirs(run)
    ep = os.path.join(run, "experiment.yaml")
    yaml.safe_dump(exp, open(ep, "w"))
    open(f"{run}/tiny.py", "w").write(TINY)
    cfg = {"model": {"type": "custom", "file": "tiny.py", "kwargs": {}, "patch_head_classes": C}, "seed": 0}
    yaml.safe_dump(cfg, open(f"{run}/config.yaml", "w"))
    torch.manual_seed(0)
    m = build_model(cfg, run)
    with torch.no_grad():                    # make class 0 the usual winner (like a trained model's background)
        m[9].bias.copy_(torch.tensor([1.0, 0.0, -0.5]))
    torch.save(m.state_dict(), f"{run}/model.pt")
    return ep, run, exp


def sh(args, env=None):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FAILED: {' '.join(args)}")
    return r.stdout


def J(p):
    return json.load(open(p))


def main():
    import numpy as np
    import torch
    from weights2fix import baselines, core, faults
    core.torch_setup()
    tmp = tempfile.mkdtemp()
    ok = []
    try:
        ep, run, exp = build_env(tmp)
        # ------------------------------------------------------------------ scorer
        m, _ = core.load_run(run)
        assert core.output_head(m)[0] == "9" and m[9].out_channels == 3
        val = core.Scorer(exp, "val")
        assert val.packed and len(val.pairs) == 12 and val.classes == 3
        r = val.score(m, keep_preds=True)
        assert 0 <= r["mds"] <= 100 and "miou" in r and len(r["preds"]) == 12 and r["preds"][0].shape == (64, 64)
        sub = core.Scorer(exp, "val", 4)
        assert sub.idx == [0, 4, 7, 11], sub.idx                       # evenly spaced, not the first 4
        base = core.Scorer(exp, "val")
        base._build_cache()                                            # cached path
        s1 = core.shifted(base, "phone", 0)
        assert s1._x is not None
        s2 = core.subset_scorer(s1, [5])
        s3 = core.Scorer(exp, "val"); s3.cache_tiles = 0; s3 = core.shifted(s3, "phone", 0)
        a = s1.image(5); b = s2.image(0); c = s3.image(5)
        assert np.array_equal(a, b) and np.array_equal(a, c), "shifted tile differs between cached/subset/streamed"
        assert core.probe_images(exp).shape == (4, 3, 64, 64)
        p = core.error_profile(m, val)
        assert len(p["per_class"]) == 3 and "top_confusions" in p
        ok.append("packed scorer, subsets, shifts, error profile")
        # ------------------------------------------------------------------ faults
        probe = core.probe_images(exp)
        for f in faults.TYPES:
            mm, _ = core.load_run(run)
            try:
                spec = faults.plant(mm, f, 0, probe)
            except ValueError as e:
                print(f"   fault {f}: not applicable ({e})")
                continue
            if f != "output_bias":
                assert spec["module"] != "9", f"{f} damaged the output layer"
            else:
                assert spec["module"] == "9" and "class" in spec
                pr = mm(probe).argmax(1)
                assert float((pr == spec["class"]).float().mean()) > 0.95, "output_bias did not push one class"
        ok.append("faults (output layer protected; output_bias pushes one class)")
        # ------------------------------------------------------------------ baselines
        mm, _ = core.load_run(run)
        info = baselines.logit_bias_tune(mm, val)
        assert len(info["biases"]) == 3 and info["approx_mds_after"] >= info["approx_mds_before"]
        m0, _ = core.load_run(run)
        baselines.apply_logit_bias(m0, info["biases"])
        assert torch.allclose(m0[9].bias, mm[9].bias)
        mp, _ = core.load_run(run)
        g0 = core.efficiency(mp, 64)["gflops"]
        pi = baselines.magnitude_prune(mp, 0.5 * g0, 64)
        assert pi["applied"], pi
        assert mp(torch.zeros(1, 3, 64, 64)).shape[1] == 3, "pruning changed the number of classes"
        mq, _ = core.load_run(run)
        baselines.quant_mse_clip(mq, 3)
        mb, _ = core.load_run(run)
        assert baselines.bn_recalibration(mb, core.Scorer(exp, "train", 8))["applied"]
        ok.append("baselines (logit-bias tuning, pruning keeps classes, MSE clipping, BN re-calibration)")
        # ------------------------------------------------------------------ end to end via weights2fix.run
        env = {"W2F_MOCK_MC": "1"}
        common = ["--run_dir", run, "--exp", ep, "--dataset_desc", "a tiny test set", "--val_limit", "12",
                  "--allow_no_effect"]
        runs = {
            "repair_agent": ["--task", "repair", "--fault", "scale_layer", "--mock", "--budget", "10"],
            "repair_outlier": ["--task", "repair", "--fault", "scale_layer", "--baseline", "norm_outlier_reset"],
            "quant_agent": ["--task", "quantize", "--bits", "4", "--mock", "--budget", "10"],
            "quant_naive": ["--task", "quantize", "--bits", "4", "--baseline", "none"],
            "improve_t_agent": ["--task", "improve_targeted", "--val_split", "half", "--mock", "--budget", "10"],
            "improve_lbt": ["--task", "improve", "--val_split", "half", "--baseline", "logit_bias_tune"],
            "compress_agent": ["--task", "compress", "--target_ratio", "0.9", "--search_subset", "6", "--mock",
                               "--budget", "10"],
            "compress_mp": ["--task", "compress", "--target_ratio", "0.5", "--baseline", "magprune_bnrecal"],
            "adapt_agent": ["--task", "adapt", "--shift", "phone", "--val_split", "half", "--mock", "--budget", "10"],
            "adapt_bn": ["--task", "adapt", "--shift", "phone", "--val_split", "half", "--baseline",
                         "bn_recalibration"],
            "adapt_lbt": ["--task", "adapt", "--shift", "lowlight", "--val_split", "half", "--baseline",
                          "logit_bias_tune"],
        }
        outs = []
        for name, extra in runs.items():
            out = os.path.join(tmp, "res", name)
            sh(["weights2fix.run", *common, *extra, "--out", out], env)
            res = J(os.path.join(out, "result.json"))
            assert res["method"] != "skipped" and res.get("val_miou") is not None, (name, res.get("method"))
            if name == "compress_agent":
                log = open(os.path.join(out, "log.jsonl")).read()
                assert "output layer" in log, "pruning the output layer was not refused"
                assert res["submitted_version"] == 2
            if name.endswith("_agent"):
                assert res["submitted_version"] >= 1, (name, res.get("submitted_version"))
            outs.append(out)
            print(f"   {name:16s} val {res['start_val_mds']:.2f} -> {res['val_mds']:.2f}", flush=True)
        ok.append("all five tasks end to end (agent with mock client, and baselines)")
        # ------------------------------------------------------------------ remote (GPU) evaluation server
        qdir = os.path.join(tmp, "queue")
        os.makedirs(qdir)
        srv = subprocess.Popen([sys.executable, "-m", "weights2fix.eval_server", "--queue", qdir, "--idle_minutes", "5"],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            from weights2fix import remote
            t0 = __import__("time").time()
            while not remote.alive(qdir) and __import__("time").time() - t0 < 120:
                __import__("time").sleep(0.5)
            assert remote.alive(qdir), "evaluation server did not start"
            for name in ("repair_agent", "quant_agent", "compress_agent", "adapt_agent", "improve_t_agent"):
                out2 = os.path.join(tmp, "res_remote", name)
                sh(["weights2fix.run", *common, *runs[name], "--out", out2], {**env, "W2F_EVAL_DIR": qdir})
                a, b = J(os.path.join(tmp, "res", name, "result.json")), J(os.path.join(out2, "result.json"))
                for k in ("healthy_val_mds", "start_val_mds", "val_mds"):
                    assert abs(a[k] - b[k]) < 1e-3, (name, k, a[k], b[k])
                print(f"   remote {name:16s} val {b['start_val_mds']:.2f} -> {b['val_mds']:.2f} (same as local)", flush=True)
            beat = open(os.path.join(qdir, remote.HEARTBEAT)).read()
            served = int(beat.split("served=")[1].split()[0])
            assert served >= 15, f"only {served} evaluations went to the server"
            left = [d for d in os.listdir(qdir) if d.endswith((".req", ".run", ".done")) or d.startswith(".tmp")]
            assert not left, f"queue not cleaned up: {left}"
        finally:
            srv.terminate()
            out = srv.communicate(timeout=30)[0]
        errs = [ln for ln in out.splitlines() if "ERROR" in ln]
        assert not errs, "server errors: " + " | ".join(errs[:3])
        ok.append(f"remote evaluation server ({served} evaluations, identical scores, incl. pruned and quantised)")
        sh(["weights2fix.test_eval", *outs])
        for out in outs:
            t = J(os.path.join(out, "test_result.json"))
            assert t["final_test_miou"] is not None and t["test_images"] == 12
        ok.append("hidden-test scoring")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n".join(f"OK  {x}" for x in ok))
    print("ALL MULTI-CLASS CHECKS PASSED")


if __name__ == "__main__":
    main()
