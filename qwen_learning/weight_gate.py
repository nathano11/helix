"""The model weight-write gate: bounded, decision-invariant, persisted.

The LLM may propose changes to the learned combo weights only when the
operator has enabled model weight writes (serve
--allow-model-weight-writes / ServiceApp(allow_model_weight_writes=True)).
A proposal is accepted only when:

1. it is a bounded delta to one existing layer (|delta| <= MAX_DELTA) and
   actually moves the weight (a delta clamped away by the bounds is not a
   change),
2. the four layer weights keep every stored per-bucket strategy ordering
   identical - the same decision-invariance contract quantize.py uses for
   the int8 artifact - so no verified preference can silently flip,
3. every verification job the caller supplies is re-run through the normal
   verified dispatch and still verifies (receipts remain the gate).

An accepted change is persisted atomically to the state's
combo-policy.json, the previous file is kept as combo-policy.json.prev,
and rollback_weights() restores it (both directions are audited). Deltas
that would change a decision are rejected outright: this module does not
claim to measure an improvement it cannot measure.

Disabled by default: learned artifacts are read-only unless writes are on.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

MAX_DELTA = 0.5
MAX_VERIFY_JOBS = 8
MAX_HISTORY = 32
POLICY_FILE = "combo-policy.json"
PREVIOUS_FILE = "combo-policy.json.prev"
_GATE_LOCK = threading.Lock()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write(path: Path, payload: dict) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def _dumps(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


def _changed_buckets(policy: dict, weights: dict) -> list[str]:
    """The stored buckets whose induced strategy order changes under
    `weights` (empty = decision-invariant)."""
    from .quantize import decisions_of
    current = {name: float(value)
               for name, value in policy.get("weights", {}).items()}
    before = decisions_of(policy, current)
    after = decisions_of(policy, weights)
    return [bucket for bucket in before if before[bucket] != after.get(bucket)]


def _weights_equal(left, right) -> bool:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    if set(left) != set(right):
        return False
    try:
        return all(abs(float(left[name]) - float(right[name])) < 1e-9
                   for name in left)
    except (TypeError, ValueError):
        return False


def _verification_failure(job) -> str:
    """Run one caller-supplied verification job through the normal verified
    dispatch; return '' on success or the honest rejection reason."""
    if not isinstance(job, dict):
        return "verification job must be an object"
    from . import arms
    dispatch_job = {key: value for key, value in job.items() if key != "strategy"}
    try:
        receipt = arms.dispatch(dispatch_job, strategy=job.get("strategy"),
                                compare_baseline=False)
    except (KeyError, TypeError, ValueError):
        return "verification dispatch failed"
    if receipt.get("status") != "verified":
        return f"verification job not verified: {receipt.get('status')}"
    return ""


def propose_weight_update(policy: dict, layer: str, delta: float,
                          verify_jobs=None, allow_writes: bool = False,
                          state_dir=None) -> dict:
    """Bounded, decision-invariant model-proposed weight change.

    With state_dir the accepted change is persisted to that state's
    combo-policy.json (previous copy kept for rollback) and audited."""
    if not allow_writes:
        return {"accepted": False, "reason": "model weight writes disabled"}
    jobs = [] if verify_jobs is None else verify_jobs
    weights = policy.get("weights") if isinstance(policy, dict) else None
    if (not isinstance(weights, dict) or layer not in weights
            or isinstance(delta, bool) or not isinstance(delta, (int, float))
            or not abs(delta) <= MAX_DELTA
            or not isinstance(jobs, list) or len(jobs) > MAX_VERIFY_JOBS):
        return {"accepted": False, "reason": "proposal failed validation"}
    try:
        current = float(weights[layer])
    except (TypeError, ValueError):
        return {"accepted": False, "reason": "proposal failed validation"}
    proposed = json.loads(json.dumps(policy))
    proposed["weights"][layer] = max(0.05, min(10.0, current + float(delta)))
    if abs(float(proposed["weights"][layer]) - current) < 1e-12:
        return {"accepted": False,
                "reason": "proposal does not change the weight (clamped at a bound)"}
    proposed_weights = {name: float(value)
                        for name, value in proposed["weights"].items()}
    changed = _changed_buckets(policy, proposed_weights)
    if changed:
        return {"accepted": False,
                "reason": "proposal would change verified strategy orderings",
                "changed_buckets": changed[:MAX_VERIFY_JOBS],
                "decision_invariant": False}
    for job in jobs:
        failure = _verification_failure(job)
        if failure:
            return {"accepted": False, "reason": failure}
    result = {"accepted": True, "weights": proposed["weights"],
              "decision_invariant": True, "verify_jobs": len(jobs),
              "persisted": False}
    if state_dir is None:
        return result

    state = Path(state_dir)
    path = state / POLICY_FILE
    previous = state / PREVIOUS_FILE
    with _GATE_LOCK:
        if path.is_file():
            try:
                base_text = path.read_text(encoding="utf-8")
                base = json.loads(base_text)
            except (ValueError, OSError):
                return {"accepted": False, "reason": "combo policy file is unreadable"}
            if not isinstance(base, dict) or not _weights_equal(base.get("weights"), weights):
                return {"accepted": False,
                        "reason": "combo policy changed on disk since the proposal was built"}
            # Enforce decision invariance against the AUTHORITATIVE on-disk layers, never trusting caller-only policy!
            disk_changed = _changed_buckets(base, proposed_weights)
            if disk_changed:
                return {"accepted": False,
                        "reason": "proposal would change verified on-disk strategy orderings",
                        "changed_buckets": disk_changed[:MAX_VERIFY_JOBS],
                        "decision_invariant": False}
            base = json.loads(json.dumps(base))
        else:
            base = json.loads(json.dumps(policy))
            base.setdefault("version", "combo-v2")
            base.setdefault("hits", {})
            base.setdefault("layers", {})
            base_text = _dumps(base)
        history = base.get("weight_history")
        history = list(history) if isinstance(history, list) else []
        history.append({"at": round(time.time()), "layer": layer,
                        "delta": float(delta), "before": current,
                        "after": float(proposed["weights"][layer])})
        base["weights"] = dict(proposed["weights"])
        base["weight_history"] = history[-MAX_HISTORY:]
        old_prev_text = previous.read_text(encoding="utf-8") if previous.is_file() else None
        try:
            _atomic_write_text(previous, base_text)
            try:
                _atomic_write(path, base)
            except OSError:
                if old_prev_text is not None:
                    _atomic_write_text(previous, old_prev_text)
                else:
                    previous.unlink(missing_ok=True)
                raise
        except OSError as exc:
            return {"accepted": False,
                    "reason": "policy could not be persisted: " + str(exc)[:120]}
    try:
        from .audit import append_audit
        append_audit(state, "weight_update_accepted",
                     {"layer": layer, "delta": float(delta),
                      "weights_before": {layer: current},
                      "weights_after": {layer: float(proposed["weights"][layer])},
                      "decision_invariant": True,
                      "verifications": len(jobs)})
    except ImportError:
        pass  # the audit trail is optional for the gate
    result.update({"persisted": True, "path": str(path),
                   "previous": str(previous),
                   "weight_history": len(base["weight_history"])})
    return result


def rollback_weights(state_dir) -> dict:
    """Restore the combo policy saved before the last accepted weight
    write. Swaps the two files so a second call undoes the undo."""
    state = Path(state_dir)
    path = state / POLICY_FILE
    previous = state / PREVIOUS_FILE
    with _GATE_LOCK:
        if not previous.is_file():
            return {"rolled_back": False, "reason": "no previous weight policy"}
        try:
            before = (json.loads(path.read_text(encoding="utf-8"))
                      if path.is_file() else None)
            restored = json.loads(previous.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {"rolled_back": False, "reason": "weight policy files are unreadable"}
        if not isinstance(restored, dict) or not isinstance(restored.get("weights"), dict):
            return {"rolled_back": False,
                    "reason": "previous weight policy failed validation"}
        try:
            # Write primary policy FIRST so rollback snapshot is never destroyed on primary failure
            _atomic_write(path, restored)
            if isinstance(before, dict):
                _atomic_write(previous, before)
            else:
                previous.unlink(missing_ok=True)
        except OSError as exc:
            return {"rolled_back": False,
                    "reason": "rollback could not be persisted: " + str(exc)[:120]}
    try:
        from .audit import append_audit
        append_audit(state, "weight_update_rolled_back",
                     {"weights_before": (before or {}).get("weights"),
                      "weights_after": restored.get("weights")})
    except ImportError:
        pass
    return {"rolled_back": True, "weights": restored.get("weights"),
            "path": str(path), "previous": str(previous)}


def load_policy_gated(path: str, allow_writes: bool = False) -> dict:
    """Load a combo policy; the write option only affects proposals, so
    the file itself stays read-only here."""
    _unused = allow_writes
    return json.loads(Path(path).read_text(encoding="utf-8"))
