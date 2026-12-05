"""Exact packed-residue Fermat experiment with fully charged setup.

For an integer factor pair n=(a-b)(a+b), a*a-n=b*b. Consequently
``a*a-n modulo m`` must belong to the quadratic residues modulo m. This is
a necessary condition only: a surviving bit still needs an exact square test.
Intersect views on their least common multiple, not on a product of supposedly
independent moduli. Every supported combined period is at most 192 bits.

This experiment uses only n and public modular arithmetic. It does not recover
the hidden factor angles described in Reimann's factorization/GEOMETRY.md, nor
instantiate arithmetic hypotheses of its DyadicShapeBridge Lean theorems.
Executable tests below are not Lean proofs or a claim of faster general factoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import copy
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
from typing import Any

try:
    import gmpy2 as _gmpy
    _GMPY = True
except ImportError:
    _gmpy = None
    _GMPY = False

VERSION = "1.3.0"
MODULI = (8, 16, 24, 32, 48, 64, 96)
MAX_PERIOD = 192
MAX_WORK = 4_000_000
MAX_POSITIONS = 16_384
MAX_TIMEOUT_MS = 600_000
_VIEWS = {"plain": (), **{"mod" + str(m): (m,) for m in MODULI},
          "mod16_24": (16, 24), "mod64_96": (64, 96), "all": MODULI}
_KEY = secrets.token_bytes(32)
_MASK_CACHE: OrderedDict[tuple, ResidueMask] = OrderedDict()
_MASK_LOCK = threading.RLock()
MAX_CACHE_ENTRIES = 256


def fixed_views() -> dict[str, tuple[int, ...]]:
    return dict(_VIEWS)


def clear_mask_cache() -> int:
    """Explicit experimental cold control; return the number of removed entries."""
    with _MASK_LOCK:
        removed = len(_MASK_CACHE)
        _MASK_CACHE.clear()
        return removed


def mask_cache_info() -> dict:
    with _MASK_LOCK:
        return {"entries": len(_MASK_CACHE), "max_entries": MAX_CACHE_ENTRIES,
                "key": "n modulo combined period and canonical modulus tuple"}


class ExperimentBudgetExhausted(RuntimeError):
    pass


class WorkBudget:
    """Counts separately named bounded operations; counts are not equal FLOPs."""
    def __init__(self, maximum: int, deadline: float):
        self.maximum = maximum
        self.deadline = deadline
        self.evaluations = 0
        self.work: dict[str, int] = {}
        self.started = time.perf_counter()

    def check(self) -> None:
        if time.perf_counter() >= self.deadline:
            raise ExperimentBudgetExhausted("experiment deadline exceeded")

    def tick(self, kind: str) -> None:
        # The wall deadline is sampled every 64 steps and always on the
        # first; the step count itself remains exact on every tick.
        if self.evaluations & 63 == 0:
            self.check()
        if self.evaluations >= self.maximum:
            raise ExperimentBudgetExhausted("bounded primitive work exhausted")
        self.evaluations += 1
        self.work[kind] = self.work.get(kind, 0) + 1

    def cost(self) -> dict:
        return {"evaluations": self.evaluations, "work": dict(self.work),
                "elapsed_ms": max(0.0, (time.perf_counter() - self.started) * 1000),
                "work_unit": "heterogeneous_bounded_operations"}


@dataclass(frozen=True)
class ResidueMask:
    period: int
    bits: int
    moduli: tuple[int, ...]
    component_masks: tuple[tuple[int, int], ...]

    def permits(self, a: int) -> bool:
        return bool(self.bits & (1 << (a % self.period)))


def _moduli(values: Any) -> tuple[int, ...]:
    if type(values) not in (tuple, list) or not 1 <= len(values) <= len(MODULI):
        raise ValueError("moduli must be a nonempty bounded list of registered moduli")
    if any(type(m) is not int or m not in MODULI for m in values):
        raise ValueError("only moduli 8,16,24,32,48,64,96 are supported")
    if len(set(values)) != len(values):
        raise ValueError("duplicate views are not independent evidence")
    result = tuple(sorted(values))
    if math.lcm(*result) > MAX_PERIOD:
        raise ValueError("combined period exceeds the packed-mask bound")
    return result


def build_mask(n: int, moduli: tuple[int, ...] | list[int], budget: WorkBudget | None = None,
               *, use_cache: bool = False) -> ResidueMask:
    """Build all QR tables, n sensors and lifted bit masks in this call.

    No table/cache startup is omitted. Cached views have a charged residue-key
    sensor, lookup and hit; cold builds charge every table/mask operation.
    """
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative integer")
    selected = _moduli(moduli)
    if type(use_cache) is not bool:
        raise ValueError("use_cache must be boolean")
    if budget is None:
        budget = WorkBudget(MAX_WORK, time.perf_counter() + MAX_TIMEOUT_MS / 1000)
    budget.check()
    period = math.lcm(*selected)
    cache_key = None
    if use_cache:
        budget.tick("cache_residue_sensor")
        cache_key = (n % period, selected)
        budget.tick("mask_cache_lookup")
        with _MASK_LOCK:
            cached = _MASK_CACHE.get(cache_key)
            if cached is not None:
                budget.tick("mask_cache_hit")
                _MASK_CACHE.move_to_end(cache_key)
                return cached
    combined = (1 << period) - 1
    components = []
    for modulus in selected:
        quadratic = 0
        for root in range(modulus):
            budget.tick("quadratic_residue_build")
            quadratic |= 1 << ((root * root) % modulus)
        budget.tick("input_residue_sensor")
        n_residue = n % modulus
        allowed = 0
        for a in range(modulus):
            budget.tick("allowed_residue_test")
            if quadratic & (1 << ((a * a - n_residue) % modulus)):
                allowed |= 1 << a
        lifted = 0
        for offset in range(0, period, modulus):
            budget.tick("mask_lift")
            lifted |= allowed << offset
        budget.tick("mask_intersection")
        combined &= lifted
        components.append((modulus, allowed))
    result = ResidueMask(period, combined, selected, tuple(components))
    if use_cache:
        budget.tick("mask_cache_store")
        with _MASK_LOCK:
            _MASK_CACHE[cache_key] = result
            _MASK_CACHE.move_to_end(cache_key)
            if len(_MASK_CACHE) > MAX_CACHE_ENTRIES:
                _MASK_CACHE.popitem(last=False)
    return result


def _ceil_sqrt(n: int) -> int:
    root = math.isqrt(n)
    return root if root * root == n else root + 1


def _search(n: int, span: int, mask: ResidueMask | None, budget: WorkBudget) -> tuple[int | None, dict]:
    start = _ceil_sqrt(n)
    stop = start + span
    record = {"n": n, "start": start, "stop_exclusive": stop,
              "authorized_positions": span, "period": mask.period if mask else 1,
              "allowed_residues": mask.bits.bit_count() if mask else 1,
              "square_tests": 0, "covered_positions": 0, "skipped_positions": 0,
              "found_a": None, "found_divisor": None,
              "mask_bits_hex": hex(mask.bits) if mask else "0x1",
              "component_masks": [{"modulus": m, "bits_hex": hex(bits), "allowed_residues": bits.bit_count()}
                                  for m, bits in mask.component_masks] if mask else []}

    def check(a: int) -> tuple[int | None, bool]:
        budget.tick("exact_square_probe")
        record["square_tests"] += 1
        record["covered_positions"] = a - start + 1
        delta = a * a - n
        b = math.isqrt(delta)
        if b * b != delta:
            return None, False
        divisor = a - b
        if 1 < divisor < n:
            record["found_a"], record["found_divisor"] = a, divisor
            return divisor, True
        # The pair 1*n is the last possible positive factor pair. No larger a
        # can yield a proper positive factor; fallback still certifies primes.
        return None, divisor == 1

    result = None
    done = False
    if mask is None:
        for a in range(start, stop):
            result, done = check(a)
            if done:
                break
    else:
        period = mask.period
        for base in range(start - start % period, stop, period):
            budget.tick("packed_window")
            lower, upper = max(0, start - base), min(period, stop - base)
            allowed = mask.bits & ((1 << upper) - 1) & ~((1 << lower) - 1)
            while allowed:
                budget.tick("packed_candidate_extract")
                bit = allowed & -allowed
                a = base + bit.bit_length() - 1
                allowed ^= bit
                result, done = check(a)
                if done:
                    break
            if done:
                break
    if not done:
        record["covered_positions"] = span
    record["skipped_positions"] = record["covered_positions"] - record["square_tests"]
    return result, record


def _wheel(n: int, budget: WorkBudget) -> list[int]:
    """Exact wheel fallback: gcd strip of small primes, then a 6k±1 wheel
    with a square root recomputed only on each split. An optional GMP
    backend accelerates the modulo work; results are identical without it.
    """
    factors: list[int] = []
    remaining = n
    while True:
        shared = math.gcd(remaining, 2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23)
        if shared == 1:
            break
        budget.tick("fallback_divisibility_test")
        for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23):
            while shared % prime == 0:
                budget.tick("fallback_divisibility_test")
                factors.append(prime)
                remaining //= prime
                shared //= prime
    if remaining == 1:
        return sorted(factors)
    divisor = 25
    limit = math.isqrt(remaining)
    fast = _gmpy.mpz(remaining) if _GMPY else None
    while divisor <= limit:
        budget.tick("fallback_divisibility_test")
        if fast is not None:
            if fast % divisor == 0:
                fast //= divisor
                factors.append(divisor)
                limit = math.isqrt(int(fast))
                continue
        elif remaining % divisor == 0:
            remaining //= divisor
            factors.append(divisor)
            limit = math.isqrt(remaining)
            continue
        divisor += 2 if divisor % 6 == 5 else 4
    if fast is not None:
        remaining = int(fast)
    if remaining > 1:
        factors.append(remaining)
    return sorted(factors)


def _factor(n: int, view: str, span: int, budget: WorkBudget, telemetry: dict,
            *, use_cache: bool = False, fallback=None) -> dict:
    budget.check()
    pending, factors = [n], []
    while pending:
        remaining = pending.pop()
        while remaining > 1:
            budget.tick("even_divisibility_test")
            if remaining % 2:
                break
            factors.append(2)
            remaining //= 2
        if remaining == 1:
            continue
        build_start = time.perf_counter()
        try:
            mask = build_mask(remaining, _VIEWS[view], budget, use_cache=use_cache) if view != "plain" else None
        finally:
            telemetry["build_elapsed_ms"] += (time.perf_counter() - build_start) * 1000
        search_start = time.perf_counter()
        try:
            divisor, record = _search(remaining, span, mask, budget)
        finally:
            telemetry["search_elapsed_ms"] += (time.perf_counter() - search_start) * 1000
        telemetry["searches"].append(record)
        if divisor is None:
            fallback_start = time.perf_counter()
            try:
                result = (fallback or _wheel)(remaining, budget)
                result = result.get("factors") if type(result) is dict else result
                if type(result) is not list or not result or any(type(p) is not int or p < 2 for p in result):
                    raise ValueError("registered fallback returned invalid factors")
                factors.extend(result)
            finally:
                telemetry["fallback_elapsed_ms"] += (time.perf_counter() - fallback_start) * 1000
                telemetry["fallback_calls"] += 1
        else:
            pending.extend((divisor, remaining // divisor))
    return {"factors": sorted(factors)}


def _verify(n: int, candidate: Any, budget: WorkBudget) -> bool:
    budget.check()
    if type(candidate) is not dict or set(candidate) != {"factors"}:
        return False
    factors = candidate["factors"]
    # Every factor is at least 2, so n.bit_length() bounds the factor count.
    if type(factors) is not list or not 1 <= len(factors) <= max(31, n.bit_length() + 1):
        return False
    if any(type(p) is not int or not 2 <= p <= n for p in factors) or factors != sorted(factors):
        return False
    product = 1
    for p in factors:
        budget.tick("verification_product")
        product *= p
    if product != n:
        return False
    # Independent exhaustive primality check covers every integer divisor via
    # 2, 3 and 6k±1; no masks, Fermat search, wheel solver or shared prime table.
    for p in set(factors):
        if p % 2 == 0:
            if p != 2:
                return False
            continue
        if p % 3 == 0:
            if p != 3:
                return False
            continue
        probe = _gmpy.mpz(p) if _GMPY and p.bit_length() > 64 else p
        divisor, step = 5, 2
        while divisor * divisor <= p:
            budget.tick("verification_divisibility_test")
            if probe % divisor == 0:
                return False
            divisor += step
            step = 6 - step
    budget.check()
    return True


def _job(n: Any, view: Any, span: Any, maximum: Any, timeout: Any, cache_mode: Any = "off",
         split: Any = "evaluation") -> dict:
    for value, lo, hi, label in ((n, 2, None, "n"), (span, 1, MAX_POSITIONS, "max_positions"),
                                 (maximum, 1, MAX_WORK, "max_evaluations"),
                                 (timeout, 1, MAX_TIMEOUT_MS, "timeout_ms")):
        if type(value) is not int or value < lo or (hi is not None and value > hi):
            bound = f" in [{lo}, {hi}]" if hi is not None else f" >= {lo}"
            raise ValueError(f"{label} must be an integer{bound}")
    if type(view) is not str or view not in _VIEWS:
        raise ValueError("unregistered residue view")
    if type(cache_mode) is not str or cache_mode not in ("off", "cold", "warm"):
        raise ValueError("cache_mode must be off, cold, or warm")
    if type(split) is not str or split not in ("training", "evaluation", "exploration"):
        raise ValueError("split must be training, evaluation, or exploration")
    return {"n": n, "view": view, "max_positions": span,
            "max_evaluations": maximum, "timeout_ms": timeout, "cache_mode": cache_mode, "split": split}


def _bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _seal(receipt: dict) -> dict:
    receipt["authentication"] = {"scope": "current_process",
                                 "mac": hmac.new(_KEY, _bytes(receipt), hashlib.sha256).hexdigest()}
    return receipt


def _run(job: dict, view: str, deadline: float) -> tuple[dict | None, str, dict, list[str]]:
    budget = WorkBudget(job["max_evaluations"], deadline)
    telemetry = {"view": view, "moduli": list(_VIEWS[view]), "max_period": MAX_PERIOD,
                 "build_elapsed_ms": 0.0, "search_elapsed_ms": 0.0,
                 "fallback_elapsed_ms": 0.0, "fallback_calls": 0, "searches": [],
                 "cache_used": False, "cache_enabled": job["cache_mode"] != "off",
                 "cache_mode": job["cache_mode"], "cache_clear_entries": 0,
                 "cache_clear_elapsed_ms": 0.0}
    candidate, status, errors = None, "completed", []
    try:
        if view != "plain" and job["cache_mode"] == "cold":
            budget.tick("cache_control")
            clear_start = time.perf_counter()
            telemetry["cache_clear_entries"] = clear_mask_cache()
            telemetry["cache_clear_elapsed_ms"] = (time.perf_counter() - clear_start) * 1000
        candidate = _factor(job["n"], view, job["max_positions"], budget, telemetry,
                            use_cache=job["cache_mode"] != "off")
    except ExperimentBudgetExhausted as exc:
        status, errors = "budget_exhausted", [str(exc)]
    cost = budget.cost()
    telemetry["cache_used"] = budget.work.get("mask_cache_hit", 0) > 0
    telemetry["cache_state"] = mask_cache_info()
    cost["residue"] = telemetry
    return candidate, status, cost, errors


def run_experiment(n: int, *, view: str = "mod16_24", max_positions: int = 4096,
                   max_evaluations: int = MAX_WORK, timeout_ms: int = MAX_TIMEOUT_MS,
                   compare_baseline: bool = True, cache_mode: str = "off", split: str = "evaluation") -> dict:
    """Factor under a fixed view and compare to the identical plain Fermat window.

    Candidate and baseline have equal primitive-work caps and share one total
    deadline. Their operation types differ, so only measured complete timings
    support speed comparisons. Verification is measured once and reused in the
    baseline cost only after the complete factor lists match exactly.
    """
    started = time.perf_counter()
    receipt = {"schema_version": 1, "version": VERSION, "n": None, "view": None,
               "job": None, "job_id": None, "status": "rejected", "candidate": None,
               "baseline": None, "cost": {}, "errors": [],
               "verification": {"passed": False, "independent": True,
                                "checker": "independent_integer_trial_prime_product", "cost": {}}}
    try:
        job = _job(n, view, max_positions, max_evaluations, timeout_ms, cache_mode, split)
        if type(compare_baseline) is not bool:
            raise ValueError("compare_baseline must be boolean")
    except ValueError as exc:
        receipt["errors"] = [str(exc)]
        return _seal(receipt)
    receipt.update(n=n, view=view, job=job, job_id=hashlib.sha256(_bytes(job)).hexdigest())
    deadline = started + timeout_ms / 1000
    candidate, status, cost, errors = _run(job, view, deadline)
    receipt.update(candidate=candidate, status=status, cost=cost, errors=errors)
    verification = WorkBudget(MAX_WORK, deadline)
    if candidate is not None:
        try:
            passed = _verify(n, candidate, verification)
            receipt["verification"]["passed"] = passed
            receipt["status"] = "verified" if passed else "rejected"
        except ExperimentBudgetExhausted as exc:
            receipt["status"] = "budget_exhausted"
            receipt["errors"].append(str(exc))
    receipt["verification"]["cost"] = verification.cost()
    verify_ms = receipt["verification"]["cost"]["elapsed_ms"]
    receipt["cost"]["verification_ms"] = verify_ms
    receipt["cost"]["verified_elapsed_ms"] = cost["elapsed_ms"] + verify_ms
    if compare_baseline and receipt["status"] == "verified":
        if view == "plain":
            base = {"candidate": copy.deepcopy(candidate), "status": "verified",
                    "cost": copy.deepcopy(receipt["cost"]), "reused_candidate": True, "view": "plain"}
        else:
            b_candidate, b_status, b_cost, b_errors = _run(job, "plain", deadline)
            if b_status == "completed":
                b_status = "verified" if b_candidate == candidate else "rejected"
            b_cost["verification_ms"] = verify_ms
            b_cost["verified_elapsed_ms"] = b_cost["elapsed_ms"] + verify_ms
            base = {"candidate": b_candidate, "status": b_status, "cost": b_cost,
                    "errors": b_errors, "reused_candidate": False, "view": "plain",
                    "verification_cost_reused": True}
        receipt["baseline"] = base
    receipt["cost"]["total_elapsed_ms"] = (time.perf_counter() - started) * 1000
    receipt["cost"]["timing_scope"] = "includes setup, search, fallback, verification and optional baseline; excludes receipt signing"
    return _seal(receipt)


def verify_experiment_receipt(receipt: Any, *, timeout_ms: int | float | None = None) -> bool:
    """Authenticate locally measured costs and independently recheck factors."""
    try:
        started = time.perf_counter()
        if timeout_ms is None:
            timeout_ms = MAX_TIMEOUT_MS
        if type(timeout_ms) not in (int, float) or not math.isfinite(timeout_ms) or not 0 < timeout_ms <= MAX_TIMEOUT_MS:
            return False
        if type(receipt) is not dict:
            return False
        payload = copy.deepcopy(receipt)
        auth = payload.pop("authentication")
        expected = hmac.new(_KEY, _bytes(payload), hashlib.sha256).hexdigest()
        if auth.get("scope") != "current_process" or not hmac.compare_digest(auth.get("mac", ""), expected):
            return False
        # Authentication and every subsequent read use the same detached
        # snapshot. A caller mutating its dictionary cannot switch the checked
        # job/candidate after this MAC comparison.
        if payload["status"] != "verified" or not payload["verification"]["passed"]:
            return False
        raw = payload["job"]
        if type(raw) is not dict or set(raw) != {"n", "view", "max_positions", "max_evaluations", "timeout_ms", "cache_mode", "split"}:
            return False
        job = _job(raw["n"], raw["view"], raw["max_positions"], raw["max_evaluations"], raw["timeout_ms"], raw["cache_mode"], raw["split"])
        if hashlib.sha256(_bytes(job)).hexdigest() != payload["job_id"]:
            return False
        budget = WorkBudget(MAX_WORK, started + timeout_ms / 1000)
        passed = _verify(job["n"], payload["candidate"], budget)
        budget.check()
        return passed
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError, ExperimentBudgetExhausted):
        return False


def factor_residue(n: int, budget, fallback, *, view: str = "mod16_24", max_positions: int = 64) -> dict:
    """Registered-arm adapter: fixed 64-position view by default, shared budget.

    Native dispatch enables the bounded residue-mask cache, never an answer
    cache. The supplied fallback is an installed function, not model input.
    The outer dispatcher independently certifies the complete factorization.
    """
    _job(n, view, max_positions, MAX_WORK, MAX_TIMEOUT_MS, "warm")
    if not callable(fallback):
        raise ValueError("registered fallback is required")
    telemetry = {"view": view, "moduli": list(_VIEWS[view]), "max_positions": max_positions,
                 "max_period": MAX_PERIOD, "build_elapsed_ms": 0.0, "search_elapsed_ms": 0.0,
                 "fallback_elapsed_ms": 0.0, "fallback_calls": 0, "searches": [],
                 "cache_enabled": True, "cache_used": False, "work": {}}
    budget.residue = telemetry

    class Adapter:
        def check(self):
            budget.check()

        def tick(self, kind="fallback_divisibility_test"):
            budget.tick()
            telemetry["work"][kind] = telemetry["work"].get(kind, 0) + 1

    try:
        return _factor(n, view, max_positions, Adapter(), telemetry, use_cache=True, fallback=fallback)
    finally:
        telemetry["cache_used"] = telemetry["work"].get("mask_cache_hit", 0) > 0
        telemetry["cache_state"] = mask_cache_info()
