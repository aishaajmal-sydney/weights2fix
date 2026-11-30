"""The automatic experiment pipeline:

  config (model only) -> validate -> budget check -> train with the FIXED protocol
  (subprocess, hard time limit) -> validation mDS/mIoU + params/FLOPs/latency
  -> registry -> charge budget

`fake=True` simulates training (no GPU) to debug agent orchestration cheaply.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import yaml

from .budget import BudgetExceeded, Ledger
from .registry import Registry
from .codepolicy import check_code
from .schema import validate
from .task import out_channels, reference

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def efficiency_verdict(val: dict, prof: dict, ref: dict) -> dict:
    """Compare a run with the reference model (PoolingCrack) on each axis."""
    def cmp(v, r, lower_better=True):
        if v is None or r is None:
            return None
        return v < r if lower_better else v > r
    v = {"more_accurate": cmp(val.get("mds"), ref.get("mds"), lower_better=False),
         "smaller": cmp(prof.get("params_m"), ref.get("params_m")),
         "fewer_flops": cmp(prof.get("gflops"), ref.get("gflops")),
         "faster": cmp(prof.get("latency_ms"), ref.get("latency_ms"))}
    v["beats_reference_on_all"] = all(x is True for x in v.values())
    return v


class ExperimentRunner:
    def __init__(self, workspace: str, exp_cfg: dict, exp_cfg_path: str, ledger: Ledger,
                 registry: Registry, fake: bool = False, smoke: bool = False):
        self.ws, self.cfg, self.cfg_path = workspace, exp_cfg, exp_cfg_path
        self.ledger, self.registry, self.fake, self.smoke = ledger, registry, fake, smoke
        self.runs_dir = os.path.join(workspace, "runs")
        self.models_dir = os.path.join(workspace, "models")
        os.makedirs(self.runs_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        self.protocol, self.ref = exp_cfg["protocol"], reference(exp_cfg)
        self.classes = out_channels(exp_cfg)

    def run(self, config: dict, agent: str = "human", rationale: str = "", extra: dict | None = None) -> dict:
        cfg, errors = validate(config, self.protocol, self.models_dir, self.cfg["agents"]["allow_custom_models"])
        if (not errors and self.cfg["agents"].get("require_custom_models") and cfg["model"]["type"] != "custom"
                and agent not in ("optuna", "random", "human")):
            errors.append("In this study every run must train an architecture you designed: write it with "
                          "write_model (you may reuse pretrained encoders or library blocks inside your code), "
                          "check it with check_model, then train it with model.type='custom'.")
        errors += self._policy_errors(cfg, agent)
        if errors:
            return {"status": "invalid_config", "errors": errors, "charged_gpu_hours": 0}
        if cfg["model"]["type"] == "custom":   # snapshot the model code with the run
            src = os.path.join(self.models_dir, os.path.basename(cfg["model"]["file"]))
        max_s = self.ledger.check_start(agent)  # may raise BudgetExceeded
        run_id = self.registry.new_id()
        run_dir = os.path.join(self.runs_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)
        if cfg["model"]["type"] == "custom":
            snap = os.path.join(run_dir, os.path.basename(src))
            with open(src) as a, open(snap, "w") as b:
                b.write(a.read())
            cfg["model"]["file"] = os.path.basename(src)
        with open(os.path.join(run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        t0 = time.time()
        if self.fake:
            status, metrics, err, elapsed = self._fake(cfg, run_dir, max_s)
        else:
            self.last_charge_s, self.not_started = 0.0, False
            status, metrics, err = self._train(cfg, run_dir, max_s)
            elapsed = self.last_charge_s   # GPU time only (queue waiting is not charged)
        if getattr(self, "not_started", False):     # never reached a GPU: no run, no GPU time charged
            self.ledger.s["not_started_runs"] = self.ledger.s.get("not_started_runs", 0) + 1
            self.ledger._save()
        else:
            self.ledger.charge_run(agent, elapsed)
        val = (metrics or {}).get("eval", {})
        self.registry.add(run_id=run_id, agent=agent, rationale=rationale[:2000], started=t0, status=status,
                          gpu_seconds=elapsed, val_score=val.get("mds"), config=cfg, metrics=metrics, error=err,
                          **({"extra": dict(extra, actual_gpu_hours=round(elapsed / 3600, 4))} if extra else {}))
        out = {"run_id": run_id, "status": status, "gpu_hours": round(elapsed / 3600, 3)}
        if status == "ok":
            prof = metrics.get("profile", {})
            out["val"] = {k: round(val[k], 2) for k in ("mds", "miou", "precision", "recall") if k in val}
            if val.get("per_class_iou"):
                out["val"]["per_class_iou"] = val["per_class_iou"]
            out["efficiency"] = {k: (round(prof[k], 3) if isinstance(prof.get(k), float) else prof.get(k))
                                 for k in ("params_m", "gflops", "latency_ms", "device")}
            out["vs_reference"] = efficiency_verdict(val, prof, self.ref)
            out.update({k: metrics.get(k) for k in ("epochs_done", "epochs_requested", "best_val_mds",
                                                     "best_val_epoch", "stop_reason")})
            out["note"] = (f"Validation mDS after {metrics.get('epochs_done')} epochs; the reference "
                           f"({self.ref['name']}) was trained for {self.protocol['epochs']} epochs and "
                           f"scored on the TEST set, so short runs are only indicative." if self.ref.get("mds")
                           is not None else f"Validation mDS after {metrics.get('epochs_done')} epochs. The final "
                           f"model is retrained for {self.protocol['epochs']} epochs and scored on the hidden test "
                           f"set, so short runs are only indicative.")
        else:
            out["error"] = err
        if self.smoke and cfg["search"]["epochs"] != self.cfg["smoke"]["epochs"]:
            out["smoke_note"] = (f"SMOKE TEST: every run is capped at {self.cfg['smoke']['epochs']} epoch(s) on a "
                                 f"few images, whatever epochs you request. Results test the pipeline, not designs.")
        out["budget_left"] = {"gpu_hours": round(self.ledger.remaining_s() / 3600, 2),
                              "runs": self.ledger.remaining_runs()}
        return out

    def _train(self, cfg, run_dir, max_s):
        """Returns (status, metrics, error) and sets self.last_charge_s (GPU seconds to charge)."""
        epochs = self.cfg["smoke"]["epochs"] if self.smoke else cfg["search"]["epochs"]
        cmd = [sys.executable, "-m", "pipeline.train", "--config", os.path.join(run_dir, "config.yaml"),
               "--exp", self.cfg_path, "--run_dir", run_dir, "--max_seconds", str(int(max_s)),
               "--epochs", str(epochs), "--models_dir", run_dir,
               "--workers", str(self.cfg["training"]["num_workers"])]
        if self.smoke:
            sm = self.cfg["smoke"]
            cmd += ["--limit_train", str(sm["limit_train"]), "--limit_val", str(sm["limit_val"])]
        log_path = os.path.join(run_dir, "train.log")
        backend = self.cfg.get("execution", {}).get("backend", "local")
        if backend == "pbs":
            rc, err = self._run_pbs(cmd, run_dir, max_s)
            if err:
                return "failed", None, err
        else:
            t0 = time.time()
            try:
                with open(log_path, "w") as log:
                    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT,
                                        timeout=max_s * 1.1 + 180).returncode
            except subprocess.TimeoutExpired:
                self.last_charge_s = time.time() - t0
                return "failed", None, "killed: exceeded its time limit"
            self.last_charge_s = time.time() - t0
        mpath = os.path.join(run_dir, "metrics.json")
        if rc == 0 and os.path.exists(mpath):
            return "ok", json.load(open(mpath)), None
        tail = "".join(open(log_path, errors="replace").readlines()[-30:])
        return "failed", None, f"exit code {rc}. Log tail:\n{tail}"

    def _run_pbs(self, cmd, run_dir, max_s):
        """Submit one training run as a PBS GPU job (Gadi) and wait for it.
        The agents run in a persistent session (internet); GPU nodes have no internet."""
        pc = self.cfg["execution"]["pbs"]
        wall = int(max_s * 1.1 + 900)
        walltime = f"{wall // 3600:02d}:{wall % 3600 // 60:02d}:00"
        q = lambda p: f"'{p}'"
        script = "\n".join([
            "#!/bin/bash",
            f"#PBS -P {pc['project']}", f"#PBS -q {pc['queue']}",
            f"#PBS -l ngpus={pc['ngpus']},ncpus={pc['ncpus']},mem={pc['mem']},walltime={walltime}",
            f"#PBS -l storage={pc['storage']}", "#PBS -j oe", f"#PBS -o {run_dir}/pbs.out",
            f"#PBS -N {os.path.basename(run_dir)}",
            f"cd {PROJECT_ROOT}", *pc.get("setup", []),
            f"date +%s > {run_dir}/job_start",
            " ".join(q(c) for c in cmd) + f" > {run_dir}/train.log 2>&1",
            f"echo $? > {run_dir}/job_exit",
            f"date +%s > {run_dir}/job_end", ""])
        jp = os.path.join(run_dir, "job.pbs")
        open(jp, "w").write(script)
        sub = subprocess.run(["qsub", jp], capture_output=True, text=True)
        if sub.returncode != 0:
            self.last_charge_s, self.not_started = 0.0, True
            return None, f"qsub failed: {sub.stderr.strip()[:500]}"
        job = sub.stdout.strip()
        open(os.path.join(run_dir, "job_id"), "w").write(job + "\n")
        t_sub, poll = time.time(), pc.get("poll_seconds", 30)
        max_queue = pc.get("max_queue_hours", 12) * 3600
        exit_f, start_f, end_f = (os.path.join(run_dir, f) for f in ("job_exit", "job_start", "job_end"))
        while not os.path.exists(exit_f):
            time.sleep(poll)
            if not os.path.exists(start_f) and time.time() - t_sub > max_queue:
                subprocess.run(["qdel", job], capture_output=True)
                self.last_charge_s, self.not_started = 0.0, True
                return None, f"job {job} waited more than {pc.get('max_queue_hours', 12)} h in the queue; cancelled (not charged, does not count as a run). Simply try again."
            st = subprocess.run(["qstat", "-x", "-f", job], capture_output=True, text=True).stdout
            if "job_state = F" in st and not os.path.exists(exit_f):
                time.sleep(poll)   # let the file system catch up
                if not os.path.exists(exit_f):
                    start = float(open(start_f).read()) if os.path.exists(start_f) else time.time()
                    self.last_charge_s = max(0.0, time.time() - start)
                    tail = open(os.path.join(run_dir, "pbs.out"), errors="replace").read()[-1500:] \
                        if os.path.exists(os.path.join(run_dir, "pbs.out")) else ""
                    return None, f"PBS job {job} ended without finishing (walltime or node error). {tail}"
        time.sleep(2)
        try:
            self.last_charge_s = float(open(end_f).read()) - float(open(start_f).read())
        except Exception:
            self.last_charge_s = time.time() - t_sub
        return int(open(exit_f).read().strip() or 1), None

    def _fake(self, cfg, run_dir, max_s):
        """Deterministic pseudo-results (no GPU) for testing the agents."""
        h = int(hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), 16)
        m = cfg["model"]
        size_hint = {"resnet18": 14, "resnet34": 24, "resnet50": 32, "mobilenet_v2": 7, "mit_b0": 4,
                     "mit_b1": 14, "mit_b2": 27, "efficientnet-b0": 6, "efficientnet-b4": 20,
                     "efficientnet-b7": 67}.get(m.get("encoder", ""), 8 + h % 30)
        ep = cfg["search"]["epochs"]
        secs = min(max_s, 60 * (3 + ep * 1.2))
        mds = 62 + 6 * (1 - 1 / (1 + ep / 15)) + 2 * m.get("pretrained", True) + (h % 400) / 100
        prof = {"params_m": float(size_hint), "gflops": float(size_hint * 0.8 + h % 7),
                "latency_ms": float(4 + size_hint * 0.4 + h % 5), "device": "fake"}
        val = {"mds": mds, "miou": mds - 14, "precision": mds + 3, "recall": mds - 2}
        metrics = {"eval": val, "profile": prof, "epochs_done": ep, "epochs_requested": ep,
                   "best_val_mds": mds, "best_val_epoch": ep, "stop_reason": "fake", "history": []}
        json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"))
        open(os.path.join(run_dir, "train.log"), "w").write("fake training run\n")
        return "ok", metrics, None, secs

    def _policy_errors(self, cfg: dict, agent: str) -> list[str]:
        """Agent-written code must follow agents.custom_model_policy (baselines are exempt)."""
        if cfg.get("model", {}).get("type") != "custom" or agent in ("human",):
            return []
        policy = self.cfg["agents"].get("custom_model_policy", "any")
        path = os.path.join(self.models_dir, os.path.basename(cfg["model"]["file"]))
        if not os.path.exists(path):
            return []
        bad = check_code(open(path).read(), policy)
        return [f"{cfg['model']['file']} breaks the model code rule ({policy}): " + "; ".join(bad)] if bad else []

    def verify(self, config: dict, agent: str = "agent", limits: dict | None = None) -> dict:
        """Automated code checks (pipeline.verify). Not charged as a run."""
        cfg, errors = validate(config, self.protocol, self.models_dir, self.cfg["agents"]["allow_custom_models"])
        if not errors:
            errors += self._policy_errors(cfg, agent)
        if errors:
            return {"passed": False, "failures": errors, "warnings": [], "measurements": {}}
        if self.fake:
            try:
                import torch  # noqa: F401
            except ImportError:
                h = int(hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), 16)
                return {"passed": True, "fake": True, "failures": [], "warnings": [],
                        "measurements": {"params_m": 0.5 + h % 40 / 10, "gflops": 0.5 + h % 50 / 10,
                                         "output_shape": [2, self.classes, self.protocol["image_size"], self.protocol["image_size"]]}}
        cmd = [sys.executable, "-m", "pipeline.verify", "--config", json.dumps(cfg), "--models_dir", self.models_dir,
               "--size", str(self.protocol["image_size"]), "--limits", json.dumps(limits or {}),
               "--classes", str(self.classes)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=900)
        except subprocess.TimeoutExpired:
            return {"passed": False, "failures": ["automated checks timed out (900 s)"], "warnings": []}
        line = next((l for l in p.stdout.splitlines() if l.startswith("VERIFY_JSON ")), None)
        if not line:
            return {"passed": False, "failures": [(p.stderr or p.stdout)[-2000:]], "warnings": []}
        return json.loads(line[len("VERIFY_JSON "):])

    def check_model(self, config: dict, agent: str = "agent") -> dict:
        """Build + profile a model WITHOUT training (cheap). Not charged as a run."""
        cfg, errors = validate(config, self.protocol, self.models_dir, self.cfg["agents"]["allow_custom_models"])
        if not errors:
            errors += self._policy_errors(cfg, agent)
        if errors:
            return {"status": "invalid_config", "errors": errors}
        if self.fake:
            try:
                import torch  # noqa: F401  (profile for real if torch exists locally)
            except ImportError:
                h = int(hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), 16)
                return {"status": "ok", "fake": True, "params_m": 5 + h % 30, "gflops": 4 + h % 25,
                        "latency_ms": 5 + h % 15, "output_ok": True}
        cmd = [sys.executable, "-m", "pipeline.profile", "--config", json.dumps(cfg),
               "--models_dir", self.models_dir, "--size", str(self.protocol["image_size"]),
               "--classes", str(self.classes)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=600)
        except subprocess.TimeoutExpired:
            return {"status": "error", "error": "profiling timed out (600 s)"}
        line = next((l for l in p.stdout.splitlines() if l.startswith("PROFILE_JSON ")), None)
        if not line:
            return {"status": "error", "error": (p.stderr or p.stdout)[-2500:]}
        res = json.loads(line[len("PROFILE_JSON "):])
        res["status"] = "error" if "error" in res else "ok"
        return res


__all__ = ["ExperimentRunner", "BudgetExceeded", "efficiency_verdict"]
