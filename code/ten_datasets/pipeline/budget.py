"""Budget ledger: the single source of truth for GPU time, run count and LLM tokens.
The pipeline (not the agents) enforces it, so no condition can overspend."""
from __future__ import annotations

import json
import os
import time


class BudgetExceeded(Exception):
    pass


class Ledger:
    def __init__(self, path: str, gpu_hours: float, max_runs: int, per_run_max_hours: float,
                 min_run_minutes: float = 5, token_cap: int | None = None, prices: dict | None = None,
                 wall_hours: float | None = None):
        self.path = path
        self.total_s = gpu_hours * 3600
        self.max_runs = max_runs
        self.per_run_max_s = per_run_max_hours * 3600
        self.min_run_s = min_run_minutes * 60
        self.token_cap = token_cap
        self.prices = prices or {}
        self.wall_s = wall_hours * 3600 if wall_hours else None
        if os.path.exists(path):
            with open(path) as f:
                self.s = json.load(f)
        else:
            self.s = {"started_at": time.time(), "gpu_seconds": 0.0, "runs": 0, "per_agent": {}, "tokens": {},
                      "per_agent_tokens": {}, "phase": None}
            self._save()

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.s, f, indent=2)
        os.replace(tmp, self.path)

    # ---------------- GPU / runs ----------------
    def remaining_s(self) -> float:
        return max(0.0, self.total_s - self.s["gpu_seconds"])

    def remaining_runs(self) -> int:
        return max(0, self.max_runs - self.s["runs"])

    def fraction_used(self) -> float:
        return max(self.s["gpu_seconds"] / self.total_s, self.s["runs"] / self.max_runs)

    def set_phase(self, until_fraction: float, allocations: dict[str, float] | None = None):
        """Limit spending until `until_fraction` of the total budget is used.
        allocations: agent -> fraction of THIS phase's GPU time (rest is a shared pool)."""
        start = self.s["gpu_seconds"]
        length = max(0.0, until_fraction * self.total_s - start)
        run_limit = max(0, round(until_fraction * self.max_runs) - self.s["runs"])
        self.s["phase"] = {"start_s": start, "length_s": length, "start_runs": self.s["runs"],
                           "run_limit": run_limit, "alloc_s": {a: f * length for a, f in (allocations or {}).items()},
                           "used_s": {}}
        self._save()

    def phase_remaining_s(self) -> float:
        p = self.s["phase"]
        if not p:
            return self.remaining_s()
        return max(0.0, min(self.remaining_s(), p["length_s"] - (self.s["gpu_seconds"] - p["start_s"])))

    def phase_remaining_runs(self) -> int:
        p = self.s["phase"]
        if not p:
            return self.remaining_runs()
        return max(0, min(self.remaining_runs(), p["run_limit"] - (self.s["runs"] - p["start_runs"])))

    def wall_remaining_s(self) -> float | None:
        if not self.wall_s:
            return None
        return max(0.0, self.wall_s - (time.time() - self.s.get("started_at", time.time())))

    def phase_exhausted(self) -> bool:
        if self.wall_s and self.wall_remaining_s() < self.min_run_s:
            return True
        return self.phase_remaining_s() < self.min_run_s or self.phase_remaining_runs() <= 0 \
            or self.tokens_exhausted()

    def check_start(self, agent: str) -> float:
        """Return max seconds this run may use, or raise BudgetExceeded."""
        if self.wall_s and self.wall_remaining_s() < self.min_run_s:
            raise BudgetExceeded("the wall-clock time limit for this trial has been reached")
        if self.remaining_runs() <= 0:
            raise BudgetExceeded("run limit reached for this trial")
        if self.phase_remaining_runs() <= 0:
            raise BudgetExceeded("run limit reached for this phase")
        avail = min(self.phase_remaining_s(), self.per_run_max_s)
        p = self.s["phase"]
        if p and agent in p["alloc_s"]:
            avail = min(avail, p["alloc_s"][agent] - p["used_s"].get(agent, 0.0))
        if avail < self.min_run_s:
            raise BudgetExceeded(f"only {avail / 60:.1f} GPU-minutes available to '{agent}' "
                                 f"(minimum per run is {self.min_run_s / 60:.0f})")
        return avail

    def charge_run(self, agent: str, seconds: float):
        self.s["gpu_seconds"] += seconds
        self.s["runs"] += 1
        a = self.s["per_agent"].setdefault(agent, {"gpu_seconds": 0.0, "runs": 0})
        a["gpu_seconds"] += seconds
        a["runs"] += 1
        if self.s["phase"]:
            u = self.s["phase"]["used_s"]
            u[agent] = u.get(agent, 0.0) + seconds
        self._save()

    # ---------------- LLM tokens ----------------
    def charge_tokens(self, agent: str, usage: dict):
        for d in (self.s["tokens"], self.s["per_agent_tokens"].setdefault(agent, {})):
            for k, v in usage.items():
                d[k] = d.get(k, 0) + int(v or 0)
        self._save()

    def total_tokens(self) -> int:
        t = self.s["tokens"]
        return sum(t.get(k, 0) for k in ("input", "output", "cache_write", "cache_read"))

    def tokens_exhausted(self) -> bool:
        return bool(self.token_cap) and self.total_tokens() >= self.token_cap

    def llm_cost_usd(self) -> float | None:
        if not self.prices or any(self.prices.get(k) is None for k in ("input", "output")):
            return None
        t = self.s["tokens"]
        return sum(t.get(k, 0) / 1e6 * (self.prices.get(k) or 0.0)
                   for k in ("input", "output", "cache_write", "cache_read"))

    def status_text(self, agent: str | None = None) -> str:
        lines = [f"GPU budget: {self.s['gpu_seconds'] / 3600:.2f} / {self.total_s / 3600:.2f} h used "
                 f"({self.remaining_s() / 3600:.2f} h left)",
                 f"Runs: {self.s['runs']} / {self.max_runs} used ({self.remaining_runs()} left)",
                 f"Max time for one run: {self.per_run_max_s / 3600:.2f} h"]
        if self.s["phase"]:
            lines.append(f"Current phase: {self.phase_remaining_s() / 3600:.2f} h and "
                         f"{self.phase_remaining_runs()} runs left in this phase")
            p = self.s["phase"]
            if agent and agent in p["alloc_s"]:
                left = p["alloc_s"][agent] - p["used_s"].get(agent, 0.0)
                lines.append(f"Your personal allocation this phase: {max(left, 0) / 3600:.2f} h left")
        if self.wall_s:
            lines.append(f"Wall-clock time left: {self.wall_remaining_s() / 3600:.2f} h "
                         f"(the final model must be returned by then)")
        if self.token_cap:
            lines.append(f"LLM tokens: {self.total_tokens():,} / {self.token_cap:,}")
        return "\n".join(lines)
