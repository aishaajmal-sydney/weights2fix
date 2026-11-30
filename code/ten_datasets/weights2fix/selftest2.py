"""Weights2Fix ROUND-2 self-test on Gadi (needs torch + torch_pruning; no GPU, no API key; a few minutes):

  python -m weights2fix.selftest2
Checks, on a tiny synthetic dataset and model, with a scripted mock Claude:
  quantisation (deploy, naive and MSE-clipping baselines, agent end to end, test scoring),
  targeted improvement (split validation, error_profile tool, threshold tuning baseline, test scoring),
  compression (prune_ratio tool, search subset, edge targets, magnitude pruning +/- BN re-calibration, test scoring),
and that a repair run still behaves exactly as before.
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from weights2fix.selftest import MockClient, build_env, sh  # noqa: E402

CLIP = """for m in model.modules():
    if isinstance(m, nn.Conv2d):
        mx = float(m.weight.abs().max())
        m.weight.clamp_(-0.7 * mx, 0.7 * mx)
print('clipped')
"""
BIAS = """convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
convs[-1].bias.add_(0.05)
print('shifted output bias')
"""
STEPS = {
    "quantize": [("evaluate", {}), ("run_edit", {"code": CLIP, "note": "clip ranges"}), ("evaluate", {}),
                 ("view_predictions", {"which": "worst", "n": 1}),
                 ("submit", {"version": 1, "explanation": "clipped outliers so the 4-bit grid is finer"})],
    "improve_targeted": [("error_profile", {}), ("run_edit", {"code": BIAS, "note": "fewer missed thin cracks"}),
                         ("evaluate", {}), ("error_profile", {}),
                         ("submit", {"version": 1, "explanation": "missed thin cracks; shifted the output bias"})],
    "improve": [("evaluate", {}), ("run_edit", {"code": BIAS}), ("evaluate", {}),
                ("submit", {"version": 1, "explanation": "bias shift"})],
    "compress": [("prune_ratio", {"ratios": {"3": 0.25}}), ("evaluate", {}),
                 ("prune_ratio", {"ratios": {"6": 0.99, "0": 0.5, "nonexistent": 0.5}}),
                 ("submit", {"version": 1, "explanation": "pruned a quarter of layer 3"})],
}


class MockClient2(MockClient):
    def __init__(self, task):
        super().__init__()
        self.steps = STEPS[task]

    def stream(self, **kw):
        turn = (len(kw["messages"]) - 1) // 2
        if turn < len(self.steps):
            n, a = self.steps[turn]
            return self._r([NS(type="tool_use", id=f"tu_{next(self.ids)}", name=n, input=a)])
        return self._r([NS(type="text", text="done")], "end_turn")


def J(p):
    return json.load(open(p))


def main():
    import torch
    from weights2fix import baselines, core
    os.environ["W2F_MOCK2"] = "1"
    tmp = tempfile.mkdtemp()
    try:
        ep, run = build_env(tmp)
        out = os.path.join(tmp, "r2")
        # ---------------------------------------------------------------- quantisation
        m, _ = core.load_run(run)
        q = core.quantized_copy(m, 4)
        w = [x.weight for x in q.modules() if isinstance(x, torch.nn.Conv2d)][0]
        s = float(w.abs().max()) / 7
        assert len(torch.unique(w)) <= 15 and torch.allclose(w / s, (w / s).round(), atol=1e-4)
        assert core.weights_hash(m) != core.weights_hash(q)          # original untouched, copy quantised
        m2, _ = core.load_run(run)
        err0 = sum(float((x.weight - core.quantized_copy(m2, 3).get_submodule(n).weight).pow(2).sum())
                   for n, x in m2.named_modules() if isinstance(x, torch.nn.Conv2d))
        baselines.quant_mse_clip(m2, 3)
        q2 = core.quantized_copy(m2, 3)
        m3, _ = core.load_run(run)
        err1 = sum(float((x.weight - q2.get_submodule(n).weight).pow(2).sum())
                   for n, x in m3.named_modules() if isinstance(x, torch.nn.Conv2d))
        assert err1 <= err0 + 1e-9, (err0, err1)
        print(f"quantisation ok: 4-bit grid, original untouched; MSE clipping lowers 3-bit error {err0:.4f} -> {err1:.4f}")
        for name, extra in (("q_agent", ["--mock"]), ("q_naive", ["--baseline", "none"]),
                            ("q_clip", ["--baseline", "quant_mse_clip"])):
            sh("weights2fix.run", "--run_dir", run, "--task", "quantize", "--bits", "3", "--exp", ep, "--out",
               f"{out}/{name}", "--budget", "10", "--allow_no_effect", *extra)
        ra = J(f"{out}/q_agent/result.json")
        assert ra["submitted_version"] == 1 and ra["evaluations_used"] == 3, ra
        assert J(f"{out}/q_naive/result.json")["val_mds"] == J(f"{out}/q_naive/setup.json")["start_val_mds"]
        print("quantisation runs ok:", {k: round(J(f"{out}/{k}/result.json")["val_mds"], 2)
                                        for k in ("q_naive", "q_clip", "q_agent")})
        # ---------------------------------------------------------------- targeted improvement
        sc = core.Scorer(__import__("yaml").safe_load(open(ep)), "val")
        prof = core.error_profile(m, sc)
        assert prof["images"] == 12 and "recall_thin_cracks" in prof, prof
        for name, extra in (("i_targeted", ["--task", "improve_targeted", "--mock"]),
                            ("i_general", ["--task", "improve", "--mock"]),
                            ("i_thr", ["--task", "improve", "--baseline", "threshold_tune"])):
            sh("weights2fix.run", "--run_dir", run, "--val_split", "half", "--exp", ep, "--out", f"{out}/{name}",
               "--budget", "10", *extra)
        rt = J(f"{out}/i_targeted/result.json")
        assert rt["evaluations_used"] == 3 and "val_check_mds" in rt and J(f"{out}/i_targeted/setup.json")[
            "search_images"] == 6, rt
        kinds = [json.loads(x)["kind"] for x in open(f"{out}/i_targeted/log.jsonl")]
        assert kinds.count("error_profile") == 2, kinds
        rthr = J(f"{out}/i_thr/result.json")
        assert 0 < rthr["threshold"] < 1, rthr
        print(f"improvement runs ok: targeted check-half {rt['start_val_check_mds'] if 'start_val_check_mds' in rt else J(f'{out}/i_targeted/setup.json')['start_val_check_mds']:.2f} -> "
              f"{rt['val_check_mds']:.2f}; threshold tuning picked t={rthr['threshold']}")
        # ---------------------------------------------------------------- compression
        for name, extra in (("c_agent", ["--search_subset", "4", "--budget", "10", "--mock"]),
                            ("c_mag", ["--baseline", "magnitude_prune"]),
                            ("c_magbn", ["--baseline", "magprune_bnrecal"])):
            sh("weights2fix.run", "--run_dir", run, "--task", "compress", "--target_ratio", "0.9",
               "--target_params_m", "1", "--exp", ep, "--out", f"{out}/{name}", *extra)
        rc = J(f"{out}/c_agent/result.json")
        kinds = [json.loads(x)["kind"] for x in open(f"{out}/c_agent/log.jsonl")]
        assert rc["submitted_version"] == 1 and kinds.count("edit_failed") == 1 and "target_met" in rc, (rc, kinds)
        assert J(f"{out}/c_agent/setup.json")["search_images"] == 4
        print("compression runs ok:", {k: (round(J(f'{out}/{k}/result.json')['efficiency']['gflops'], 4),
                                           J(f'{out}/{k}/result.json').get('target_met'))
                                       for k in ("c_agent", "c_mag", "c_magbn")})
        # ---------------------------------------------------------------- test scoring for every kind
        dirs = [f"{out}/{k}" for k in ("q_agent", "q_naive", "q_clip", "i_targeted", "i_general", "i_thr",
                                       "c_agent", "c_mag", "c_magbn")]
        print(sh("weights2fix.test_eval", *dirs, "--exp", ep).strip())
        for d in dirs:
            t = J(f"{d}/test_result.json")
            assert t["final_test_mds"] is not None
        # val and test sets are identical in the synthetic data: replay must reproduce the validation score
        for k in ("q_agent", "q_clip", "c_agent", "i_targeted", "i_thr", "c_magbn"):
            v, t = J(f"{out}/{k}/result.json")["val_mds"], J(f"{out}/{k}/test_result.json")["final_test_mds"]
            assert abs(v - t) < 1e-6, (k, v, t)
        print("test scoring ok: every method is rebuilt exactly (synthetic val == test reproduces the scores)")
        # ---------------------------------------------------------------- repair unchanged
        os.environ.pop("W2F_MOCK2")
        sh("weights2fix.run", "--run_dir", run, "--task", "repair", "--fault", "scale_layer", "--exp", ep,
           "--out", f"{out}/repair", "--budget", "10", "--mock", "--allow_no_effect")
        rr = J(f"{out}/repair/result.json")
        assert rr["submitted_version"] == 1 and rr["evaluations_used"] == 4, rr
        print("repair still ok (same mock run as the original self-test)")
        print("\nWEIGHTS2FIX ROUND-2 SELF-TEST PASSED")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
