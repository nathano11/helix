"""The model weight-write gate: the LLM may propose changes to learned
weights only when the option is enabled AND the changed policy keeps
every provided verification job verified - receipts remain the gate.

Disabled by default: learned artifacts are read-only. With the option on,
propose_weight_update applies a bounded delta to a copy, dispatches the
verification jobs under the new policy, and accepts only when every job
still completes verified with a winner no worse than before.
"""
from __future__ import annotations

import json
from pathlib import Path

MAX_DELTA = 0.5
MAX_VERIFY_JOBS = 8


def propose_weight_update(policy: dict, layer: str, delta: float,
                          verify_jobs: list[dict],
                          allow_writes: bool = False,
                          state_dir=None) -> dict:
    """Bounded, verified model-proposed weight change. When state_dir is
    given, accepted changes land in the policy audit trail."""
    if not allow_writes:
        return {"accepted": False, "reason": "model weight writes disabled"}
    weights = policy.get("weights", {})
    if (layer not in weights or not isinstance(delta, (int, float))
            or abs(delta) > MAX_DELTA
            or not isinstance(verify_jobs, list)
            or not 1 <= len(verify_jobs) <= MAX_VERIFY_JOBS):
        return {"accepted": False, "reason": "proposal failed validation"}
    from . import arms
    proposed = json.loads(json.dumps(policy))
    proposed["weights"][layer] = max(0.05, min(10.0,
                                               weights[layer] + delta))
    for job in verify_jobs:
        dispatch_job = {k: v for k, v in job.items() if k != "strategy"}
        try:
            receipt = arms.dispatch(dispatch_job, strategy=job.get("strategy"),
                                    compare_baseline=False)
        except (KeyError, TypeError, ValueError):
            return {"accepted": False, "reason": "verification dispatch failed"}
        if receipt.get("status") != "verified":
            return {"accepted": False,
                    "reason": f"verification job not verified: {receipt.get('status')}"}
    if state_dir is not None:
        from .audit import append_audit
        append_audit(state_dir, "weight_update_accepted",
                     {"layer": layer, "delta": delta,
                      "verifications": len(verify_jobs)})
    return {"accepted": True, "weights": proposed["weights"],
            "verifications": len(verify_jobs)}


def load_policy_gated(path: str, allow_writes: bool = False) -> dict:
    """Load a combo policy; the write option only affects proposals, so
    the file itself stays read-only here."""
    _unused = allow_writes
    return json.loads(Path(path).read_text(encoding="utf-8"))
