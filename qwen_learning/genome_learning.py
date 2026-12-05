"""Persistently reuse verified strategy genes in the bounded organism.

The existing strategy learner owns admission, anti-replay and rollback. This
bridge changes only the installed strategy selected by a genome. Mutation and
exploration-rate genes remain experimental controls, with no learned-advantage
claim. It neither executes jobs nor fabricates comparison measurements.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import time

from . import arms
from .learning import StrategyLearner


def _context(job):
    # Use the same pre-solution task descriptors as ordinary checked dispatch.
    # Import lazily so the organism can be used without an import-time cycle.
    from .workflow import task_context
    return task_context(job)


class StrategyGeneMemory:
    """A genome-facing adapter to authenticated, persistent strategy learning."""

    def __init__(self, state_dir):
        self.state_dir = Path(state_dir)
        self.learner = StrategyLearner(self.state_dir)

    def select(self, job):
        """Select one installed strategy gene without changing the job budget."""
        normalized = arms.validate_job(job)
        registry = arms.strategies_for(normalized["kind"])
        context = _context(normalized)
        selected = self.learner.choose(context, list(registry), baseline=registry[0])
        strategy = selected["strategy"]
        return {"strategy": strategy, "strategy_id": registry.index(strategy),
                "context": context, "budget": copy.deepcopy(normalized["budget"]),
                "evidence": {"mode": selected["mode"], "revision": selected["revision"],
                    "distinct_verified_tasks": selected["observations"][strategy],
                    "metric": selected["metrics"][strategy],
                    "utility": selected["utilities"][strategy],
                    "strategy_gene_admitted": selected["mode"] == "learned",
                    "mutation_rate_advantage_established": False,
                    "exploration_rate_advantage_established": False,
                    "native_model_weights_changed": False}}

    def observe(self, job, receipt, *, replay=False, timeout_ms=None):
        """Learn from one original-budget, live, independently checked pair.

        `timeout_ms` caps authentication/recheck time and lock waiting. All
        elapsed time, including durable writes, is reported. Filesystem writes
        are cooperative and may finish after a wall deadline; that overrun is
        explicit rather than reported as free work or a completed timed run.
        """
        started = time.perf_counter()
        if type(replay) is not bool:
            raise ValueError("replay must be boolean")
        if timeout_ms is None:
            timeout_ms = arms.MAX_TIMEOUT_MS
        if (type(timeout_ms) not in (int, float) or not math.isfinite(timeout_ms) or
                not 0 < timeout_ms <= arms.MAX_TIMEOUT_MS):
            raise ValueError(f"timeout_ms must be a finite positive value up to {arms.MAX_TIMEOUT_MS}")
        deadline = started + timeout_ms / 1000
        rechecks = 0

        def finish(result):
            elapsed = (time.perf_counter() - started) * 1000
            result = dict(result)
            result.update(scope="persistent_strategy_gene_only",
                          mutation_rate_advantage_established=False,
                          exploration_rate_advantage_established=False,
                          native_model_weights_changed=False,
                          cost={"total_elapsed_ms": elapsed, "authentication_rechecks": rechecks,
                                "timeout_ms": timeout_ms,
                                "deadline_overrun_ms": max(0.0, elapsed-timeout_ms)})
            return result

        if replay:
            return finish({"updated": False, "reason": "episode_replay_is_not_new_evidence"})
        normalized = arms.validate_job(job)
        if type(receipt) is not dict or receipt.get("job") != normalized:
            return finish({"updated": False, "reason": "original_job_or_budget_mismatch"})
        baseline = receipt.get("baseline")
        if type(baseline) is not dict or baseline.get("status") != "verified":
            return finish({"updated": False, "reason": "verified_matched_baseline_required"})
        cost, base_cost = receipt.get("cost"), baseline.get("cost")
        if type(cost) is not dict or type(base_cost) is not dict or type(baseline.get("reused_candidate")) is not bool:
            return finish({"updated": False, "reason": "charged_baseline_cost_required"})
        required = cost.get("verified_evaluations")
        extra = 0 if baseline["reused_candidate"] else base_cost.get("evaluations")
        charged = cost.get("total_evaluations")
        if (any(type(value) is not int or value < 0 for value in (required, extra, charged)) or
                charged != required + extra):
            return finish({"updated": False, "reason": "charged_baseline_cost_required"})

        def authenticate(value):
            nonlocal rechecks
            remaining = (deadline-time.perf_counter()) * 1000
            if remaining <= 0:
                return False
            rechecks += 1
            valid = arms.verify_receipt(value, timeout_ms=min(arms.MAX_TIMEOUT_MS, remaining))
            return valid is True and time.perf_counter() < deadline

        remaining_seconds = deadline-time.perf_counter()
        if remaining_seconds < 0.01:
            return finish({"updated": False, "reason": "insufficient_observation_budget"})
        # Per-call verifier closure avoids changing shared learner state while
        # another episode is selecting or authenticating a different receipt.
        learner = StrategyLearner(self.state_dir, verifier=authenticate,
                                  lock_timeout=min(5.0, remaining_seconds))
        result = learner.observe(_context(normalized), receipt)
        result["strategy_gene_admitted"] = result.get("eligible", False)
        return finish(result)

    def rollback(self):
        """Restore the preceding strategy policy; audit history stays intact."""
        return self.learner.rollback()
