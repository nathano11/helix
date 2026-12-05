"""Pinned Reimann grouped-GCD kernel wrapped as full bounded factorization.

The frozen kernel finds one prime divisor (or certifies a prime) for n<=10**6.
This wrapper repeats it on the residual and leaves independent prime/product
verification to arms.py. A matching uniform mechanism is always available;
approved weights do not imply a learned performance advantage.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
import types

SOURCE_SHA256 = "4e760f824af528e5451df21b98a1cc3936f4af68188853c81564968680b27043"
WEIGHTS_SHA256 = "1b6a62b82864bd995cf610dad8556162f8a5f955731da2e68ffb3c57ed2c0503"
MAX_COMPACT_N = 1_000_000
_VENDOR = Path(__file__).resolve().parent / "vendor"
_SOURCE_PATH = _VENDOR / "reimann_group_compact.py"
_WEIGHTS_PATH = _VENDOR / "compact.weights.json"
_LOCK = threading.RLock()
_MODULE = None
_WEIGHT_BYTES = None
_COMPILED = {}
_MODES = {"compact_gcd": "gcd_scan", "compact_uniform": "uniform", "compact_weighted": "weighted",
          "gcd_scan": "gcd_scan", "uniform": "uniform", "weighted": "weighted"}


def _read_verified(path, expected, maximum):
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Frozen Reimann artifact identity mismatch: " + path.name)
    return data


def _load_frozen():
    """Execute only the exact authenticated source bytes, never import pyc."""
    global _MODULE, _WEIGHT_BYTES
    if _MODULE is not None:
        return _MODULE
    raw = _read_verified(_SOURCE_PATH, SOURCE_SHA256, 16229)
    weights = _read_verified(_WEIGHTS_PATH, WEIGHTS_SHA256, 915)
    module = types.ModuleType("qwen_learning.vendor.reimann_group_compact")
    module.__file__ = str(_SOURCE_PATH)
    module.__package__ = "qwen_learning.vendor"
    # The checked static implementation contains standard-library arithmetic
    # only. Its offline exporter is never called. No user text reaches compile.
    exec(compile(raw, str(_SOURCE_PATH), "exec"), module.__dict__)
    if module.SOURCE_SHA256 != SOURCE_SHA256:
        raise ValueError("Frozen engine changed during source verification")
    artifact = json.loads(weights)
    module.validate(artifact, artifact["sha256"])
    _MODULE, _WEIGHT_BYTES = module, weights
    return module


def _telemetry(budget, mode):
    if not hasattr(budget, "compact"):
        budget.compact = {
            "mode": mode, "source_sha256": SOURCE_SHA256,
            "weights_file_sha256": WEIGHTS_SHA256 if mode == "weighted" else None,
            "source_verified": False, "initialization_count": 0,
            "initialization_elapsed_ms": 0.0, "compile_work": {},
            "kernel_calls": 0, "allocation_tokens": 0, "gcd_calls": 0,
            "remainder_checks": 0, "spf_lookups": 0,
            "used_learning_calls": 0, "fallback_used": False,
            "work_scope": "GCD, remainder and SPF tokens are unequal-cost operations; initialization is separate and included in elapsed time",
        }
    return budget.compact


def _get_compiled(mode, budget, telemetry):
    # Cache only immutable Compiled objects. Initialization is charged to the
    # first request for each mode, including hash validation/import overhead.
    budget.check()
    with _LOCK:
        budget.check()
        if mode in _COMPILED:
            telemetry["source_verified"] = True
            return _MODULE, _COMPILED[mode]
        started = time.perf_counter()
        telemetry["initialization_count"] += 1
        try:
            module = _load_frozen()
            if mode == "weighted":
                artifact = json.loads(_WEIGHT_BYTES)
                compiled = module.compile_artifact(artifact, mode, artifact["sha256"])
            else:
                compiled = module.compile_artifact(None, mode)
            telemetry["compile_work"] = compiled.compile_work
            telemetry["source_verified"] = True
        finally:
            telemetry["initialization_elapsed_ms"] += (time.perf_counter() - started) * 1000
        budget.check()
        _COMPILED[mode] = compiled
        return module, compiled


def _exhaust(budget):
    # Dispatcher budget owns the exception class; don't introduce a cycle.
    if budget.evaluations >= budget.maximum:
        budget.tick()
    from .arms import BudgetExhausted
    raise BudgetExhausted("Compact factor search did not resolve within its bounded kernel allocation")


def _fallback(n, budget, fallback, telemetry):
    telemetry["fallback_used"] = True
    budget.check()
    if not callable(fallback):
        raise ValueError("A registered fallback is required outside compact bounds")
    result = fallback(n, budget)
    budget.check()
    factors = result.get("factors") if type(result) is dict else result
    if type(factors) is not list or not factors or any(type(p) is not int or p < 2 for p in factors):
        raise ValueError("Registered fallback returned invalid factors")
    return factors


def factor_compact(n, mode, budget, fallback):
    """Return {'factors': [...]} under the caller's shared deadline/work cap.

    max_evaluations caps kernel allocation tokens; compilation has separate
    exact counters and is included in the same elapsed deadline. Compiled
    products/SPF/tree are cached, never per-input answers. The callback fallback
    is supplied by the local allowlist and never by model-generated code.
    Inputs of any size are accepted; above the compact domain the exact
    wheel fallback resolves the input under the same shared budget.
    """
    if type(n) is not int or n < 2:
        raise ValueError("Compact wrapper requires an integer >= 2")
    if type(mode) is not str or mode not in _MODES:
        raise ValueError("Unsupported compact mode")
    mode = _MODES[mode]
    telemetry = _telemetry(budget, mode)
    budget.check()
    if budget.evaluations >= budget.maximum:
        _exhaust(budget)
    if n > MAX_COMPACT_N:
        return {"factors": sorted(_fallback(n, budget, fallback, telemetry))}
    module, compiled = _get_compiled(mode, budget, telemetry)
    factors, remaining = [], n
    while remaining > 1:
        budget.check()
        available = budget.maximum - budget.evaluations
        if available <= 0:
            _exhaust(budget)
        limit = min(available, 168)
        result = module.find_factor(remaining, max_checks=limit, compiled=compiled)
        work = result["work"]
        used = work["used"]
        if type(used) is not int or not 1 <= used <= limit:
            raise ValueError("Frozen kernel returned invalid measured work")
        if used != work["gcd_calls"] + work["remainder_checks"] + work["spf_lookups"]:
            raise ValueError("Frozen kernel work counters do not reconcile")
        # These bounded operations already ran. Charge them before checking the
        # post-kernel deadline so even an expired call reports actual work.
        budget.evaluations += used
        telemetry["kernel_calls"] += 1
        telemetry["allocation_tokens"] += used
        for key in ("gcd_calls", "remainder_checks", "spf_lookups"):
            telemetry[key] += work[key]
        telemetry["used_learning_calls"] += result["used_learning"] is True
        budget.check()
        if result["status"] == "prime":
            factors.append(remaining)
            break
        if result["status"] == "factor":
            divisor, cofactor = result["divisor"], result["cofactor"]
            if type(divisor) is not int or type(cofactor) is not int or not 1 < divisor <= remaining or not 1 <= cofactor < remaining:
                raise ValueError("Frozen kernel returned an invalid factor boundary")
            factors.append(divisor)
            remaining = cofactor
        elif result["status"] == "unresolved":
            if budget.evaluations >= budget.maximum:
                _exhaust(budget)
            factors.extend(_fallback(remaining, budget, fallback, telemetry))
            break
        else:
            raise ValueError("Frozen kernel returned an unsupported status")
    return {"factors": sorted(factors)}
