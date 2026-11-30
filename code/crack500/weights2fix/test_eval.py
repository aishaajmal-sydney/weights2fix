"""Score Weights2Fix results ONCE on the hidden test set (run after the experiment; never shown to the agent).

  python -m weights2fix.test_eval results/w2f/pilot_*
For each experiment folder: rebuilds the healthy model, the starting model (with the planted fault) and the final
model (agent: replay of the submitted edits; baseline: the same deterministic baseline again), and scores all three
on the test set. Writes <out>/test_result.json and prints one line each.
"""
from __future__ import annotations

import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weights2fix import baselines, core, edits  # noqa: E402
from weights2fix.run import make_base_fn  # noqa: E402


def main(dirs, exp_path="configs/experiment.yaml"):
    core.torch_setup()
    exp = yaml.safe_load(open(exp_path))
    clean_test, cache = None, {}
    for d in dirs:
        st, res = json.load(open(os.path.join(d, "setup.json"))), json.load(open(os.path.join(d, "result.json")))
        if st["task"] == "adapt":              # test images of the same target condition (never seen by the agent)
            key = (st.get("data_config"), st.get("shift"))
            if key not in cache:
                cache[key] = core.target_scorer(exp, "test", *key)
            test = cache[key]
        else:
            clean_test = clean_test or core.Scorer(exp, "test")
            test = clean_test
        fault = (st.get("fault") or {}).get("type")
        base_fn = make_base_fn(st["run_dir"], fault, st.get("seed", 0),
                               core.probe_images(exp) if st.get("probe") == "val4" else None)
        healthy = core.load_run(st["run_dir"])[0]
        final = base_fn()
        deploy = (lambda m: core.quantized_copy(m, st["bits"])) if st["task"] == "quantize" else (lambda m: m)
        scorer = test
        if res["method"] == "agent":
            sub = json.load(open(os.path.join(d, "submission.json")))
            for e in sub["edits"]:
                r = edits.replay(final, e, test.size)
                if not r["ok"]:
                    raise SystemExit(f"{d}: replay failed: {r['error']}")
        else:
            b = res["method"].split(":", 1)[1]
            if b == "bn_recalibration":
                baselines.bn_recalibration(final, core.target_scorer(exp, "train", st.get("data_config"),
                                                                     st.get("shift"), 200)
                                           if st["task"] == "adapt" else core.Scorer(exp, "train", 200))
            elif b == "norm_outlier_reset":
                baselines.norm_outlier_reset(final)
            elif b in ("magnitude_prune", "magprune_bnrecal"):
                step = (res.get("info") or {}).get("step")
                if step is not None:
                    os.environ["W2F_PRUNE_STEP"] = str(step)
                baselines.magnitude_prune(final, st["target_gflops"], test.size, st.get("target_params_m"))
                if b == "magprune_bnrecal":
                    baselines.bn_recalibration(final, core.Scorer(exp, "train", 200))
            elif b == "quant_mse_clip":
                baselines.quant_mse_clip(final, st["bits"])
            elif b == "threshold_tune":
                scorer = core.with_threshold(test, res["threshold"])
        out = {"healthy_test_mds": test.score(healthy)["mds"], "start_test_mds": test.score(deploy(base_fn()))["mds"],
               "final_test_mds": scorer.score(deploy(final))["mds"], "final_efficiency": core.efficiency(final, test.size),
               "method": res["method"], "task": st["task"], "fault": st.get("fault"),
               "threshold": scorer.threshold}
        core.save_json(os.path.join(d, "test_result.json"), out)
        print(f"{os.path.basename(d):30s} {res['method']:28s} test mDS healthy {out['healthy_test_mds']:.2f} | "
              f"start {out['start_test_mds']:.2f} | final {out['final_test_mds']:.2f}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    exp = "configs/experiment.yaml"
    if "--exp" in args:
        i = args.index("--exp")
        exp = args[i + 1]
        args = args[:i] + args[i + 2:]
    main(args, exp)
