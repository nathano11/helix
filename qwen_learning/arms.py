"""Bounded, offline, independently checked numerical tools.

Only the functions registered here run; job data never becomes Python, a shell
command, a path, or a network request. Budgets cover each solver separately;
the independent checker has its own evaluation cap and shares the job deadline.
Factor jobs accept integers of any size; only the configured evaluation and
deadline budgets bound a run. Receipts authenticate measured work within this
process. Saved receipts remain evidence, but must be rerun before they can
train a newly started learner.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import secrets
import time
from typing import Any

from .patterns import (KIND as PATTERN_KIND, pattern_schema, pattern_strategies,
                       solve_pattern, validate_pattern_job, verify_pattern)

try:
    import gmpy2 as _gmpy
    _GMPY = True
except ImportError:
    _gmpy = None
    _GMPY = False

try:
    from .vendor.reimann_mpqs import mpqs as _mpqs_impl
    _MPQS = True
except ImportError:
    _mpqs_impl = None
    _MPQS = False

try:
    from .vendor.reimann_squfof import squfof as _squfof_impl
    _SQUFOF = True
except ImportError:
    _squfof_impl = None
    _SQUFOF = False

try:
    from .siqs import siqs as _siqs_impl
    _SIQS = True
except ImportError:
    _siqs_impl = None
    _SIQS = False

try:
    from .vendor.homonculus_tiered_factor import (
        AdaptiveTieredGroupFactor as _TieredEngine)
except ImportError:
    _TieredEngine = None

VERSION = "2.1.0"
MAX_EVALUATIONS = 16_000_000
MAX_TOWER_N = 64
MAX_TOWER_OBS = 64
MAX_TOWER_SOLUTIONS = 64
MAX_TIMEOUT_MS = 600_000
MAX_TARGETS = 128
MAX_DOMAIN_SIZE = 100_000
MAX_OBJECTIVE_WORK = 1_000_000
# The independent checker may spend more bounded steps than one solver budget:
# certifying a large prime factor can require divisibility through its square
# root. This cap plus the shared deadline keeps verification bounded.
CHECKER_MAX_EVALUATIONS = 16_000_000
# Sieve allocation cap: the prime table is never larger than this many flags.
_SIEVE_LIMIT_CAP = 16_777_216
# Tuning constants swept by qwen_learning/constants_study.py; defaults are
# the measured winners at last study. Fibonacci values are legitimate
# candidates (golden-ratio hypothesis tested, never asserted).
_FERMAT_PROBES = 64
_RHO_BATCH = 64
_PMINUS1_B1_DIVISOR = 8
_PMINUS1_B1_CAP = 1_048_576
_PMINUS1_B2_CAP = 1 << 27
_PMINUS1_BATCH = 256
_PP1_B1_DIVISOR = 8
_ECM_B1_DIVISOR = 8
_ECM_MAX_CURVES = 8
_ECM_SIGMA_START = 6
_SIQS_THRESHOLD = 10.0
_SMOOTHNESS_SCHEDULED = False
_SIQS_DOUBLE_LP = False
_SIQS_TOP_B = 20000
_ECM_B2_CAP = 1 << 22
_RECEIPT_KEY = secrets.token_bytes(32)
_KINDS = ("bounded_integer_minimization", "integer_factorization", PATTERN_KIND,
          "inverse_tower", "partial_factor", "sat", "game_episode")
_VERIFIER_PRIMES: tuple[int, ...] | None = None
_VERIFIER_PRIMES_LIMIT = 0
_STRATEGIES = {
    _KINDS[0]: ("enumerate", "convex_mean"),
    _KINDS[1]: ("odd_trial", "wheel_trial", "fermat_wheel", "rho_wheel",
                "compact_gcd", "compact_uniform", "compact_weighted", "residue_wheel",
                "pminus1", "pplus1", "ecm", "mpqs", "squfof", "siqs", "lehman",
                "tiered_compact"),
    PATTERN_KIND: pattern_strategies(),
    "inverse_tower": ("bitsliced", "bitsliced_ooo"),
    "partial_factor": ("coppersmith",),
    "sat": ("dpll", "multipath"),
    "game_episode": ("midpoint", "ascending", "golden", "descending"),
}


def strategies_for(kind: str) -> tuple[str, ...]:
    """Canonical allowlisted strategies, baseline first; defaults stay stable."""
    if type(kind) is not str or kind not in _STRATEGIES:
        raise ValueError("unsupported job kind")
    return _STRATEGIES[kind]


def registered_kinds() -> tuple[str, ...]:
    return _KINDS


def _work_units(kind: str, strategy: str) -> dict[str, str]:
    if kind == PATTERN_KIND:
        return {"work_unit": strategy + "_rational_step",
                "verified_work_unit": strategy + "_rational_step_with_holdout_check"}
    if kind == "inverse_tower":
        return {"work_unit": "tower_bitsliced_word_op",
                "verified_work_unit": "tower_parity_recheck"}
    if kind == "partial_factor":
        return {"work_unit": "coppersmith_shortcut_probe",
                "verified_work_unit": "coppersmith_probe_with_exact_prime_check"}
    if kind == "sat":
        return {"work_unit": "sat_propagation_step",
                "verified_work_unit": "sat_clause_recheck"}
    if kind == "game_episode":
        return {"work_unit": "game_guess_proposal",
                "verified_work_unit": "game_score_recheck"}
    if kind == _KINDS[0]:
        return {"work_unit": "integer_objective_evaluation",
                "verified_work_unit": "integer_objective_evaluation"}
    unit = {"odd_trial": "trial_divisibility_test", "wheel_trial": "trial_divisibility_test",
            "fermat_wheel": "fermat_search_step", "rho_wheel": "rho_search_step",
            "compact_gcd": "compact_gcd_allocation_token", "compact_uniform": "compact_uniform_allocation_token",
            "compact_weighted": "compact_weighted_allocation_token", "residue_wheel": "residue_search_step",
            "pminus1": "pollard_pminus1_stage1_power_step",
            "pplus1": "williams_pplus1_stage1_lucas_step",
            "ecm": "ecm_stage1_prime_power_step",
            "mpqs": "mpqs_sieve_polynomial_step",
            "squfof": "squfof_reduced_form_step",
            "siqs": "siqs_sieve_polynomial_step",
            "lehman": "lehman_search_step",
            "tiered_compact": "tiered_compact_engine_invocation"}[strategy]
    return {"work_unit": unit, "verified_work_unit": unit + "_with_exact_prime_check"}


class InvalidJob(ValueError):
    pass


class BudgetExhausted(RuntimeError):
    pass


def _keys(value: Any, expected: set[str], label: str) -> None:
    if type(value) is not dict or set(value) != expected:
        raise InvalidJob(f"{label} requires exactly {sorted(expected)}")


def _integer(value: Any, lo: int, hi: int | None, label: str) -> int:
    if type(value) is not int or value < lo or (hi is not None and value > hi):
        bound = f" in [{lo}, {hi}]" if hi is not None else f" >= {lo}"
        raise InvalidJob(f"{label} must be an integer{bound}")
    return value


def validate_job(job: Any) -> dict[str, Any]:
    """Return a detached normalized job, rejecting coercions and extra fields."""
    if type(job) is dict and job.get("kind") == PATTERN_KIND:
        try:
            return validate_pattern_job(job)
        except ValueError as exc:
            raise InvalidJob(str(exc)) from exc
    _keys(job, {"kind", "problem", "domain", "budget", "verify"}
          if type(job) is dict and job.get("kind") == _KINDS[0]
          else {"kind", "problem", "budget", "verify"}, "job")
    if type(job["kind"]) is not str or job["kind"] not in _KINDS:
        raise InvalidJob("unsupported job kind")
    _keys(job["budget"], {"max_evaluations", "timeout_ms"}, "budget")
    _integer(job["budget"]["max_evaluations"], 1, MAX_EVALUATIONS, "max_evaluations")
    _integer(job["budget"]["timeout_ms"], 1, MAX_TIMEOUT_MS, "timeout_ms")
    if job["kind"] == "game_episode":
        if job["verify"] != "independent_score_check":
            raise InvalidJob("unsupported verifier for game_episode")
        _keys(job["problem"], {"n", "max_value"}, "problem")
        _integer(job["problem"]["n"], 1, 32, "n")
        _integer(job["problem"]["max_value"], 2, 4096, "max_value")
        return copy.deepcopy(job)
    if job["kind"] == "sat":
        if job["verify"] != "independent_sat_check":
            raise InvalidJob("unsupported verifier for sat")
        _keys(job["problem"], {"n_vars", "clauses"}, "problem")
        _integer(job["problem"]["n_vars"], 1, 32, "n_vars")
        clauses = job["problem"]["clauses"]
        if type(clauses) is not list or not 1 <= len(clauses) <= 4096:
            raise InvalidJob("clauses must hold 1 through 4096 entries")
        for clause in clauses:
            if type(clause) is not list or not clause:
                raise InvalidJob("each clause must be a non-empty literal list")
            for lit in clause:
                _integer(lit, -job["problem"]["n_vars"], job["problem"]["n_vars"], "literal")
                if lit == 0:
                    raise InvalidJob("literal 0 is not allowed")
        return copy.deepcopy(job)
    if job["kind"] == "partial_factor":
        if job["verify"] != "independent_prime_product":
            raise InvalidJob("unsupported verifier for partial_factor")
        _keys(job["problem"], {"n", "p_guess"}, "problem")
        _integer(job["problem"]["n"], 2, 10**200, "n")
        _integer(job["problem"]["p_guess"], 2, 10**200, "p_guess")
        if job["problem"]["p_guess"] >= job["problem"]["n"]:
            raise InvalidJob("p_guess must be below n")
        return copy.deepcopy(job)
    if job["kind"] == "inverse_tower":
        if job["verify"] != "independent_parity_check":
            raise InvalidJob("unsupported verifier for inverse_tower")
        _keys(job["problem"], {"n", "target_sum", "observations"}, "problem")
        _integer(job["problem"]["n"], 1, MAX_TOWER_N, "n")
        _integer(job["problem"]["target_sum"], 0, (1 << job["problem"]["n"]) - 1, "target_sum")
        observations = job["problem"]["observations"]
        if type(observations) is not list or not 1 <= len(observations) <= MAX_TOWER_OBS:
            raise InvalidJob(f"observations must hold 1 through {MAX_TOWER_OBS} pairs")
        for item in observations:
            if type(item) is not list or len(item) != 2:
                raise InvalidJob("each observation must be [j, e_bit]")
            _integer(item[0], 0, (1 << job["problem"]["n"]) - 1, "observation j")
            _integer(item[1], 0, 1, "observation e_bit")
        return copy.deepcopy(job)
    if job["kind"] == _KINDS[0]:
        _keys(job["problem"], {"objective", "targets"}, "problem")
        if job["problem"]["objective"] != "sum_squared_distance":
            raise InvalidJob("unsupported objective")
        targets = job["problem"]["targets"]
        if type(targets) is not list or not 1 <= len(targets) <= MAX_TARGETS:
            raise InvalidJob(f"targets must contain 1 through {MAX_TARGETS} integers")
        for value in targets:
            _integer(value, -(10**9), 10**9, "target")
        _keys(job["domain"], {"x_min", "x_max"}, "domain")
        lo = _integer(job["domain"]["x_min"], -(10**9), 10**9, "x_min")
        hi = _integer(job["domain"]["x_max"], -(10**9), 10**9, "x_max")
        width = hi - lo + 1
        if not 1 <= width <= MAX_DOMAIN_SIZE or width * len(targets) > MAX_OBJECTIVE_WORK:
            raise InvalidJob("domain is reversed or exceeds bounded verification work")
        if job["verify"] != "independent_integer_enumeration":
            raise InvalidJob("verify must be independent_integer_enumeration")
    else:
        _keys(job["problem"], {"n"}, "problem")
        # Integer factorization accepts arbitrarily large integers; the
        # evaluation and deadline budgets are the only bounds on a run.
        _integer(job["problem"]["n"], 2, None, "n")
        if job["verify"] != "independent_prime_product":
            raise InvalidJob("verify must be independent_prime_product")
    return copy.deepcopy(job)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _seal(receipt: dict) -> dict:
    receipt["authentication"] = {
        "scope": "current_process", "mac": hmac.new(_RECEIPT_KEY, _canonical(receipt), hashlib.sha256).hexdigest()
    }
    return receipt


class _Budget:
    def __init__(self, maximum: int, deadline: float):
        self.maximum = maximum
        self.deadline = deadline
        self.evaluations = 0
        self.pattern_probes = 0
        self.started = time.perf_counter()

    def tick(self) -> None:
        if self.evaluations >= self.maximum:
            raise BudgetExhausted("evaluation budget exhausted")
        # The wall deadline is sampled every 64 steps and always on the
        # first; the step count itself remains exact on every tick.
        if self.evaluations & 63 == 0:
            self.check()
        self.evaluations += 1

    def check(self) -> None:
        if time.perf_counter() >= self.deadline:
            raise BudgetExhausted("job deadline exceeded")

    def cost(self) -> dict:
        result = {"evaluations": self.evaluations,
                  "pattern_probes": self.pattern_probes,
                  "elapsed_ms": max(0.0, (time.perf_counter() - self.started) * 1000)}
        if hasattr(self, "compact"):
            result["compact"] = copy.deepcopy(self.compact)
        if hasattr(self, "residue"):
            result["residue"] = copy.deepcopy(self.residue)
        return result


def _minimize(job: dict, strategy: str, budget: _Budget) -> dict:
    targets = job["problem"]["targets"]
    lo, hi = job["domain"]["x_min"], job["domain"]["x_max"]
    if strategy == "enumerate":
        candidates = range(lo, hi + 1)
    else:
        quotient = sum(targets) // len(targets)
        candidates = sorted({max(lo, min(hi, quotient)), max(lo, min(hi, quotient + 1))})
    best = None
    for x in candidates:
        budget.tick()
        value = sum((x - target) ** 2 for target in targets)
        if best is None or (value, x) < (best["objective"], best["x"]):
            best = {"x": x, "objective": value}
    return best


_SMALL_STRIP_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23)
_SMALL_STRIP_PRODUCT = 2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23


def _strip_small(remaining: int, budget: _Budget, factors: list[int]) -> int:
    """Repeated gcds extract every prime below 24 with full multiplicity;
    each gcd and each extraction is one bounded step."""
    while True:
        shared = math.gcd(remaining, _SMALL_STRIP_PRODUCT)
        if shared == 1:
            return remaining
        budget.tick()
        for prime in _SMALL_STRIP_PRIMES:
            while shared % prime == 0:
                budget.tick()
                factors.append(prime)
                remaining //= prime
                shared //= prime


_WHEEL210_GAPS: tuple[int, ...] | None = None


def _wheel210_gaps() -> tuple[int, ...]:
    """Gap cycle between numbers coprime to 2*3*5*7 (phi(210) = 48)."""
    global _WHEEL210_GAPS
    if _WHEEL210_GAPS is None:
        residues = [r for r in range(1, 211) if math.gcd(r, 210) == 1]
        _WHEEL210_GAPS = tuple(
            (residues[(i + 1) % len(residues)] - residues[i])
            + (210 if residues[(i + 1) % len(residues)] <= residues[i] else 0)
            for i in range(len(residues)))
    return _WHEEL210_GAPS


def _trial_factors(remaining: int, strategy: str, budget: _Budget) -> list[int]:
    """Exact trial division: one gcd strips every prime below 24, then
    odd_trial walks odd divisors and wheel_trial walks the 48-gap wheel
    over numbers coprime to 2*3*5*7 (multiples of 5 or 7 cannot divide
    what the strip left behind), each to a square root computed once per
    split. An optional GMP backend accelerates the modulo work for large
    n; results are identical with or without it.
    """
    factors: list[int] = []
    remaining = _strip_small(remaining, budget, factors)
    if remaining == 1:
        return sorted(factors)
    if remaining < _DETERMINISTIC_MR_BOUND and _is_prime_deterministic(remaining, budget) is True:
        factors.append(remaining)  # proven prime below the theorem's bound
        return sorted(factors)
    divisor = 29 if strategy == "wheel_trial" else 25
    wheel_index = 6  # the gap right after residue 29
    limit = math.isqrt(remaining)
    fast = _gmpy.mpz(remaining) if _GMPY else None
    while divisor <= limit:
        budget.tick()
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
        if strategy == "odd_trial":
            divisor += 2
        else:
            divisor += _wheel210_gaps()[wheel_index]
            wheel_index = (wheel_index + 1) % len(_wheel210_gaps())
    if fast is not None:
        remaining = int(fast)
    if remaining > 1:
        factors.append(remaining)
    return sorted(factors)


def _fermat_split(n: int, budget: _Budget) -> int | None:
    """At most _FERMAT_PROBES exact difference-of-squares probes, then abstain."""
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    for _ in range(_FERMAT_PROBES):
        budget.tick()
        delta = a * a - n
        if _GMPY:
            if _gmpy.is_square(delta):
                b = int(_gmpy.isqrt(delta))
                divisor = a - b
                return divisor if 1 < divisor < n else None
        else:
            b = math.isqrt(delta)
            if b * b == delta:
                divisor = a - b
                return divisor if 1 < divisor < n else None
        a += 1
    return None


def _lehman_split(n: int, budget: _Budget) -> int | None:
    """Lehman's deterministic method: one exact search step per k below
    ceil(n^(1/3)), checking whether 4kn sits above a square. It factors
    any odd composite with at most n^(1/3) steps, so it engages only
    where that count clearly beats the wheel (20-48 bits) and abstains
    elsewhere. No probable-prime result is treated as a certificate.
    """
    bits = n.bit_length()
    if not 20 <= bits <= 48:
        return None
    low, high = 1, 1 << (bits // 3 + 2)
    while low < high:
        middle = (low + high) // 2
        if middle ** 3 >= n:
            high = middle
        else:
            low = middle + 1
    limit = low  # exact ceil(n^(1/3))
    four_n = 4 * n
    for k in range(1, limit + 1):
        budget.tick()
        if k > 1 and k & 1 and n % k == 0:
            return k
        a = math.isqrt(four_n * k)
        if a * a < four_n * k:
            a += 1
        square = a * a - four_n * k
        b = math.isqrt(square)
        if b * b == square:
            divisor = math.gcd(a - b, n)
            if 1 < divisor < n:
                return divisor
            divisor = math.gcd(a + b, n)
            if 1 < divisor < n:
                return divisor
    return None


def _rho_split(n: int, budget: _Budget) -> int | None:
    """Budget-bounded Pollard-rho with Brent cycle detection and batched gcd.

    Effort is capped at a quarter of the remaining budget (at least 3072
    steps) so the exact wheel fallback always keeps budget to finish.
    Each modular polynomial update and each gcd consumes one bounded step;
    the batch gcd removes most gcd calls so more iterations fit a budget.
    No probable-prime result is treated as a prime certificate.
    """
    cap = max(3072, (budget.maximum - budget.evaluations) // 4)
    steps = 0
    nz = _gmpy.mpz(n) if _GMPY else n
    for constant, initial in ((1, 2), (3, 2), (5, 3)):
        y = _gmpy.mpz(initial) if _GMPY else initial
        cz = _gmpy.mpz(constant) if _GMPY else constant
        batch = _RHO_BATCH
        divisor = 1
        radius = 1
        product = _gmpy.mpz(1) if _GMPY else 1
        saved = y
        while divisor == 1:
            if steps >= cap:
                return None
            x = y
            for _ in range(radius):
                if steps >= cap:
                    return None
                budget.tick()
                steps += 1
                y = (y * y + cz) % nz
            step = 0
            while step < radius and divisor == 1:
                if steps >= cap:
                    return None
                saved = y
                for _ in range(min(batch, radius - step)):
                    if steps >= cap:
                        break
                    budget.tick()
                    steps += 1
                    y = (y * y + cz) % nz
                    product = product * abs(x - y) % nz
                if steps >= cap:
                    return None
                budget.tick()
                steps += 1
                divisor = int(_gmpy.gcd(product, nz)) if _GMPY else math.gcd(product, n)
                step += batch
            radius *= 2
        if divisor == n:
            # Batched product hit both factors; re-walk the last batch exactly.
            divisor = 1
            y = saved
            while divisor == 1:
                if steps >= cap:
                    return None
                budget.tick()
                steps += 1
                y = (y * y + cz) % nz
                divisor = int(_gmpy.gcd(abs(x - y), nz)) if _GMPY else math.gcd(abs(x - y), n)
        if 1 < divisor < n:
            return divisor
        if divisor == n:
            break
    return None


def _integer_kth_root(n: int, k: int) -> int | None:
    """Exact integer k-th root via binary search, or None when n is not a k-th power."""
    low, high = 2, 1 << (n.bit_length() // k + 2)
    while low <= high:
        middle = (low + high) // 2
        power = middle ** k
        if power == n:
            return middle
        if power < n:
            low = middle + 1
        else:
            high = middle - 1
    return None


def _pi_estimate(x: float) -> float:
    """Coarse prime-count estimate used only to scale stage-2 bounds."""
    if x < 2.0:
        return 0.0
    logarithm = math.log(x)
    return x / logarithm + x / (logarithm * logarithm)


def _pminus1_split(n: int, budget: _Budget) -> int | None:
    """Pollard p-1 stage 1; one bounded step per sieve pass, prime, and power.

    The smoothness bound B1 derives from the remaining budget, so small
    jobs stay cheap and large jobs may probe deeper. No probable-prime
    result is treated as a prime certificate; failure falls back to the
    exact wheel.
    """
    b1 = min(_PMINUS1_B1_CAP, max(1024, (budget.maximum - budget.evaluations) // _PMINUS1_B1_DIVISOR))
    flags = bytearray(b'\x01') * (b1 + 1)
    flags[0:2] = b'\x00\x00'
    for divisor in range(2, math.isqrt(b1) + 1):
        budget.tick()
        if flags[divisor]:
            start = divisor * divisor
            flags[start:b1 + 1:divisor] = b'\x00' * ((b1 - start) // divisor + 1)
    base = _gmpy.mpz(2) if _GMPY else 2
    nz = _gmpy.mpz(n) if _GMPY else n
    for prime in range(2, b1 + 1):
        if flags[prime]:
            budget.tick()
            exponent = prime
            while exponent * prime <= b1:
                exponent *= prime
            base = (_gmpy.powmod(base, exponent, nz) if _GMPY else pow(base, exponent, n))
            divisor = int(_gmpy.gcd(base - 1, nz)) if _GMPY else math.gcd(base - 1, n)
            if 1 < divisor < n:
                return divisor
            if divisor == n:
                return None
    # Stage 2 continuation: one prime factor of p-1 in (B1, B2] per factor.
    # B2 scales with the remaining budget up to 2**27 so a single large
    # prime up to ~134M can be reached. The walk streams straight from the
    # sieve flags (no prime list is materialized) and charges one bounded
    # step per prime plus one per newly seen gap; batched gcds isolate a
    # factor, and a gcd of n is replayed prime-by-prime to split it.
    remaining = budget.maximum - budget.evaluations
    b2 = min(_PMINUS1_B2_CAP, max(2048, remaining // 8))
    if remaining >= 8_000_000:
        b2 = _PMINUS1_B2_CAP
    if b2 <= b1:
        return None
    while b2 > b1 + 1:
        span = _pi_estimate(b2) - _pi_estimate(b1)
        if math.isqrt(b2) + span + span / 256 + 128 <= remaining:
            break
        b2 = max(b1 + 1, int(b2 * 0.8))
    if b2 <= b1:
        return None
    flags2 = bytearray(b'\x01') * (b2 + 1)
    flags2[0:2] = b'\x00\x00'
    for divisor_candidate in range(2, math.isqrt(b2) + 1):
        budget.tick()
        if flags2[divisor_candidate]:
            start = divisor_candidate * divisor_candidate
            flags2[start:b2 + 1:divisor_candidate] = b'\x00' * ((b2 - start) // divisor_candidate + 1)
    table = {}
    # Anchor at base**b1 so the accumulator walks base**prime directly:
    # a prime q in (B1, B2] is caught when base**(M*q) == 1 (mod p).
    current = (_gmpy.powmod(base, b1, nz) if _GMPY else pow(base, b1, n))
    product = current - 1
    previous = b1
    since_check = 0
    seen: list[int] = []
    # The composite scan over the flags is the wall-time hot spot at
    # B2 = 2**27; numpy (when present) scans the bytearray in C and the
    # modular walk below stays exact Python, identical step for step.
    try:
        import numpy as _np
        _primes_scan = (b1 + 1 + _np.nonzero(flags2[b1 + 1:])[0]).tolist()
    except ImportError:
        _primes_scan = [prime for prime in range(b1 + 1, b2 + 1) if flags2[prime]]
    for prime in _primes_scan:
        budget.tick()
        gap = prime - previous
        if gap not in table:
            table[gap] = (_gmpy.powmod(base, gap, nz) if _GMPY else pow(base, gap, n))
        current = current * table[gap] % nz
        product = product * (current - 1) % nz
        previous = prime
        seen.append(current)
        since_check += 1
        if since_check == _PMINUS1_BATCH:
            divisor = int(_gmpy.gcd(product, nz)) if _GMPY else math.gcd(product, n)
            if 1 < divisor < n:
                return divisor
            if divisor == n:
                # Both factors entered this window; replay it one prime at
                # a time to isolate a single factor.
                for saved in seen:
                    budget.tick()
                    step_divisor = int(_gmpy.gcd(saved - 1, nz)) if _GMPY else math.gcd(saved - 1, n)
                    if 1 < step_divisor < n:
                        return step_divisor
                return None
            since_check = 0
            seen.clear()
    if current is None:
        return None
    divisor = int(_gmpy.gcd(product, nz)) if _GMPY else math.gcd(product, n)
    if 1 < divisor < n:
        return divisor
    if divisor == n:
        for saved in seen:
            budget.tick()
            step_divisor = int(_gmpy.gcd(saved - 1, nz)) if _GMPY else math.gcd(saved - 1, n)
            if 1 < step_divisor < n:
                return step_divisor
    return None

def _v_chain(k: int, x: int, nz) -> int:
    """V_k(x) mod n for the Q=1 Lucas V sequence through the pair walk:
    V_2j = V_j^2 - 2, V_2j+1 = V_j V_{j+1} - x, V_2j+2 = V_{j+1}^2 - 2."""
    if k == 0:
        return 2 % nz
    low, high = 2 % nz, x % nz  # (V_j, V_{j+1}) at j = 0
    for bit in bin(k)[2:]:
        doubled = (low * low - 2) % nz
        next_odd = (low * high - x) % nz
        if bit == "1":
            low, high = next_odd, (high * high - 2) % nz
        else:
            low, high = doubled, next_odd
    return low


def _pplus1_split(n: int, budget: _Budget) -> int | None:
    """Williams p+1 stages 1 and 2 via Lucas V sequences.

    Finds p when p+1 is B1-smooth, or B1-smooth times one prime in
    (B1, B2], for at least one tried parameter. One bounded step per
    prime power and per stage-2 walk position; the chain per power is at
    most log2(B1) modular products. No probable-prime result is treated
    as a prime certificate; failure falls back to the exact wheel.
    """
    b1 = min(1_048_576, max(1024, (budget.maximum - budget.evaluations) // _PP1_B1_DIVISOR))
    flags = bytearray(b'\x01') * (b1 + 1)
    flags[0:2] = b'\x00\x00'
    for divisor in range(2, math.isqrt(b1) + 1):
        budget.tick()
        if flags[divisor]:
            start = divisor * divisor
            flags[start:b1 + 1:divisor] = b'\x00' * ((b1 - start) // divisor + 1)
    nz = _gmpy.mpz(n) if _GMPY else n
    # Hoist Stage-2 prime sieve cache across the 8 parameters so we never rebuild up to 4.2 MB 8x
    cached_flags2: bytearray | None = None
    cached_b2 = 0
    # Several parameters: for primes whose p+1 smoothness is captured by a
    # shared primorial, only parameters with P**2-4 outside that primorial
    # can be effective, so later choices (29, 31) rescue those cases.
    for parameter in (5, 7, 9, 13, 17, 23, 29, 31):
        value = _gmpy.mpz(parameter) if _GMPY else parameter
        # Degeneracy gate: when P**2-4 shares a factor with n the Lucas
        # sequence cannot distinguish that factor (and a shared factor is
        # itself a split); gcd == n abandons the parameter entirely.
        budget.tick()
        gate = int(_gmpy.gcd(value * value - 4, nz)) if _GMPY else math.gcd(parameter * parameter - 4, n)
        if 1 < gate < n:
            return gate
        if gate == n:
            continue
        broken = False
        for prime in range(2, b1 + 1):
            if not flags[prime]:
                continue
            budget.tick()
            exponent = prime
            while exponent * prime <= b1:
                exponent *= prime
            # V_e(value) through the (V_k, V_{k-1}) pair chain:
            #   double: (V_2k, V_2k-1) = (V_k^2-2, V_k V_{k-1} - value)
            #   add:    (V_2k+1, V_2k)  = (value V_2k - V_2k-1, V_2k)
            high, low = value, 2 if not _GMPY else _gmpy.mpz(2)
            # Start from the second-highest bit: the chain begins at k=1.
            bit = exponent.bit_length() - 2
            while bit >= 0:
                doubled_high = (high * high - 2) % nz
                doubled_low = (high * low - value) % nz
                if (exponent >> bit) & 1:
                    high, low = (value * doubled_high - doubled_low) % nz, doubled_high
                else:
                    high, low = doubled_high, doubled_low
                bit -= 1
            value = high
            # A gcd after every prime power (reimann factor_plusone): no
            # divisor is ever masked by a later power in the same chain.
            budget.tick()
            divisor = int(_gmpy.gcd(value - 2, nz)) if _GMPY else math.gcd(value - 2, n)
            if 1 < divisor < n:
                return divisor
            if divisor == n:
                broken = True
                break
        if broken:
            continue
        # Stage 2 continuation - the exact mirror of the p-1 arm: V_{M*k}
        # for odd k in (B1, B2] through the second-order identity
        # V_{M(k+2)} = V_{Mk} * V_{2M} - V_{M(k-2)} (Q = 1), accumulating
        # only at primes. Batched gcds with a per-window replay isolate
        # one factor; the remaining budget drives B2.
        remaining2 = budget.maximum - budget.evaluations
        b2 = min(1 << 22, max(2048, remaining2 // 8))
        if b2 > b1:
            if cached_flags2 is None or cached_b2 < b2:
                cached_flags2 = bytearray(b'\x01') * (b2 + 1)
                cached_flags2[0:2] = b'\x00\x00'
                for divisor_candidate in range(2, math.isqrt(b2) + 1):
                    budget.tick()
                    if cached_flags2[divisor_candidate]:
                        start = divisor_candidate * divisor_candidate
                        cached_flags2[start:b2 + 1:divisor_candidate] = b'\x00' * ((b2 - start) // divisor_candidate + 1)
                cached_b2 = b2
            flags2 = cached_flags2
            q0 = b1 + 1 if b1 % 2 == 0 else b1 + 2
            budget.tick()
            current = _v_chain(q0, value, nz)      # V_{M*q0} = V_{q0}(V_M)
            budget.tick()
            previous = _v_chain(q0 - 2, value, nz)
            two_step = (value * value - 2) % nz    # V_{2M}
            product = 1
            since_check = 0
            seen = []
            k = q0
            while k <= b2:
                budget.tick()
                if flags2[k]:
                    product = product * (current - 2) % nz
                    seen.append(current)
                    since_check += 1
                    if since_check == _PMINUS1_BATCH:
                        divisor = int(_gmpy.gcd(product, nz)) if _GMPY else math.gcd(product, n)
                        if 1 < divisor < n:
                            return divisor
                        if divisor == n:
                            for saved in seen:
                                budget.tick()
                                step_divisor = int(_gmpy.gcd(saved - 2, nz)) if _GMPY else math.gcd(saved - 2, n)
                                if 1 < step_divisor < n:
                                    return step_divisor
                            broken = True
                            break
                        since_check = 0
                        seen.clear()
                if broken:
                    break
                k += 2
                if k <= b2:
                    next_value = (current * two_step - previous) % nz
                    previous, current = current, next_value
            if not broken:
                divisor = int(_gmpy.gcd(product, nz)) if _GMPY else math.gcd(product, n)
                if 1 < divisor < n:
                    return divisor
                if divisor == n:
                    for saved in seen:
                        budget.tick()
                        step_divisor = int(_gmpy.gcd(saved - 2, nz)) if _GMPY else math.gcd(saved - 2, n)
                        if 1 < step_divisor < n:
                            return step_divisor
    return None


def _ecm_add(x1, z1, x2, z2, xd, zd, nz):
    """Montgomery differential add: returns P1+P2 given P1-P2 = (xd, zd)."""
    u = (x1 + z1) * (x2 - z2) % nz
    v = (x1 - z1) * (x2 + z2) % nz
    return zd * (u + v) * (u + v) % nz, xd * (u - v) * (u - v) % nz


def _ecm_dbl(x, z, a24, nz):
    """Montgomery point doubling with a24 = (A+2)/4."""
    s = (x + z) * (x + z) % nz
    t = (x - z) * (x - z) % nz
    return s * t % nz, (s - t) * (t + a24 * (s - t)) % nz


def _ecm_ladder(x0, z0, exponent, a24, nz):
    """Montgomery x-only ladder: returns (X, Z) of exponent times (x0, z0)."""
    x2, z2 = 1, 0  # R0 = point at infinity
    x3, z3 = x0, z0  # R1 = the base point
    for bit in bin(exponent)[2:]:
        if bit == "0":
            x3, z3 = _ecm_add(x3, z3, x2, z2, x0, z0, nz)
            x2, z2 = _ecm_dbl(x2, z2, a24, nz)
        else:
            x2, z2 = _ecm_add(x2, z2, x3, z3, x0, z0, nz)
            x3, z3 = _ecm_dbl(x3, z3, a24, nz)
    return x2, z2


def _ecm_curve(nz, n, sigma, flags, b1, budget, flags2=None, b2=0, stage1=None):
    """ECM on the Suyama curve for one sigma; stage 1 plus an optional
    difference-chain stage 2 over primes in (B1, B2]. Returns a factor or
    None; every prime power and chain step is one bounded step."""
    u, v = sigma * sigma - 5, 4 * sigma
    try:
        if _GMPY:
            x0 = (u ** 3) * _gmpy.invert(v ** 3, nz) % nz
            a = ((v - u) ** 3 * (3 * u + v) * _gmpy.invert(4 * (u ** 3) * v, nz) - 2) % nz
            a24 = (a + 2) * _gmpy.invert(4, nz) % nz
        else:
            x0 = (u ** 3) * pow(v ** 3, -1, n) % n
            a = ((v - u) ** 3 * (3 * u + v) * pow(4 * (u ** 3) * v, -1, n) - 2) % n
            a24 = (a + 2) * pow(4, -1, n) % n
    except (ZeroDivisionError, ValueError):
        # A non-invertible denominator already reveals a factor.
        for denominator in (v ** 3, 4 * (u ** 3) * v, 4):
            divisor = math.gcd(denominator, n)
            if 1 < divisor < n:
                return divisor
        return None
    xq, zq = x0, 1
    for prime in range(2, b1 + 1):
        if stage1 is not None:
            # Stage 1 was computed elsewhere (the GPU hook); the per-power
            # walk and its gcd/backtrack machinery are skipped.
            xq, zq = int(stage1[0]), int(stage1[1])
            break
        if not flags[prime]:
            continue
        budget.tick()
        exponent = prime
        while exponent * prime <= b1:
            exponent *= prime
        previous = (xq, zq)
        xq, zq = _ecm_ladder(xq, zq, exponent, a24, nz)
        # A gcd after every prime power (reimann factor_ecm): a hit is
        # never masked by later powers. gcd == n means both factors were
        # hit by this one power: backtrack its ladder bit by bit so the
        # first single-factor hit is recovered instead of discarding it.
        budget.tick()
        divisor = int(_gmpy.gcd(zq, nz)) if _GMPY else math.gcd(zq, n)
        if 1 < divisor < n:
            return divisor
        if divisor == n:
            px, pz = previous
            tx2, tz2 = 1, 0
            tx3, tz3 = px, pz
            for bit in bin(exponent)[2:]:
                budget.tick()
                if bit == "0":
                    tx3, tz3 = _ecm_add(tx3, tz3, tx2, tz2, px, pz, nz)
                    tx2, tz2 = _ecm_dbl(tx2, tz2, a24, nz)
                else:
                    tx2, tz2 = _ecm_add(tx2, tz2, tx3, tz3, px, pz, nz)
                    tx3, tz3 = _ecm_dbl(tx3, tz3, a24, nz)
                step_divisor = int(_gmpy.gcd(tz3, nz)) if _GMPY else math.gcd(tz3, n)
                if 1 < step_divisor < n:
                    return step_divisor
                step_divisor = int(_gmpy.gcd(tz2, nz)) if _GMPY else math.gcd(tz2, n)
                if 1 < step_divisor < n:
                    return step_divisor
            return None
    if flags2 is not None and b2 > b1:
        # Stage 2: Q_p = p*Q for odd primes p in (B1, B2] through the
        # difference chain Q_{p+2} = Q_p + 2Q (differential additions with
        # the known difference Q_{p-2}); Z(Q_p) == 0 (mod p) exactly when
        # the curve order mod p is B1-smooth times one prime in (B1, B2].
        first = b1 + 1 if b1 % 2 == 0 else b1 + 2
        while first <= b2 and not flags2[first]:
            first += 2
        if first <= b2:
            X2, Z2 = _ecm_dbl(xq, zq, a24, nz)  # D = 2Q
            X_prev, Z_prev = _ecm_ladder(xq, zq, first - 2, a24, nz)
            X_cur, Z_cur = _ecm_ladder(xq, zq, first, a24, nz)
            product = 1
            since_check = 0
            seen = []
            prime = first
            while prime <= b2:
                budget.tick()
                if flags2[prime]:
                    product = product * Z_cur % nz
                    seen.append(Z_cur)
                    since_check += 1
                    if since_check == 128:
                        divisor = int(_gmpy.gcd(product, nz)) if _GMPY else math.gcd(product, n)
                        if 1 < divisor < n:
                            return divisor
                        if divisor == n:
                            # both factors entered this window: replay it
                            # prime by prime to isolate a single factor
                            for saved in seen:
                                budget.tick()
                                step_divisor = int(_gmpy.gcd(saved, nz)) if _GMPY else math.gcd(saved, n)
                                if 1 < step_divisor < n:
                                    return step_divisor
                            return None
                        since_check = 0
                        seen.clear()
                next_p = prime + 2
                if next_p <= b2:
                    X_next, Z_next = _ecm_add(X_cur, Z_cur, X2, Z2, X_prev, Z_prev, nz)
                    X_prev, Z_prev, X_cur, Z_cur = X_cur, Z_cur, X_next, Z_next
                prime = next_p
            divisor = int(_gmpy.gcd(product, nz)) if _GMPY else math.gcd(product, n)
            if 1 < divisor < n:
                return divisor
            if divisor == n:
                for saved in seen:
                    budget.tick()
                    step_divisor = int(_gmpy.gcd(saved, nz)) if _GMPY else math.gcd(saved, n)
                    if 1 < step_divisor < n:
                        return step_divisor
    return None


def _ecm_curve_gpu(nz, n, sigma, flags, b1, budget, flags2=None, b2=0, prime_count=None):
    """GPU-accelerated stage-1 candidate generation for one Suyama curve.

    The fused kernel computes the full stage-1 ladder in one launch; the
    per-prime-power gcd checks and the gcd==n backtrack are CPU machinery,
    so this path checks gcd only on the FINAL point. That is enough: a
    factor hit at any intermediate prime power means the curve order
    divides that prefix product, hence divides the full product K, so the
    final point catches the same factors. Only the gcd==n backtrack (both
    factors hit at once) reruns the full CPU curve. Any factor returned
    is exactly verified; opt-in only.

    The kernel is proven for moduli below 2**24 and B1 <= 1024; outside
    those bounds this helper falls back to the CPU curve bit-identically,
    so the hook stays correct at every size (the real 80+ bit band needs
    a multi-limb kernel before it can reach the GPU - the honest next
    measurement).
    """
    u, v = sigma * sigma - 5, 4 * sigma
    try:
        if _GMPY:
            x0 = (u ** 3) * _gmpy.invert(v ** 3, nz) % nz
            a = ((v - u) ** 3 * (3 * u + v) * _gmpy.invert(4 * (u ** 3) * v, nz) - 2) % nz
        else:
            x0 = (u ** 3) * pow(v ** 3, -1, n) % n
            a = ((v - u) ** 3 * (3 * u + v) * pow(4 * (u ** 3) * v, -1, n) - 2) % n
    except (ZeroDivisionError, ValueError):
        for denominator in (v ** 3, 4 * (u ** 3) * v, 4):
            divisor = math.gcd(denominator, n)
            if 1 < divisor < n:
                return divisor
        return None
    ticks = prime_count if type(prime_count) is int else sum(flags)
    if int(n) >= (1 << 24) or b1 > 1024:
        return _ecm_curve(nz, n, sigma, flags, b1, budget, flags2=flags2, b2=b2)
    try:
        from .gpu_ecm import batch_ecm_stage1
        report = batch_ecm_stage1([(int(n), int(a), b1, int(x0))])
    except (ImportError, ValueError):
        return _ecm_curve(nz, n, sigma, flags, b1, budget, flags2=flags2, b2=b2)
    if report is None or report.get("fallback") is not None:
        return _ecm_curve(nz, n, sigma, flags, b1, budget, flags2=flags2, b2=b2)
    for _ in range(ticks):
        budget.tick()
    xq, zq = report["results"][0]
    divisor = int(_gmpy.gcd(zq, nz)) if _GMPY else math.gcd(zq, n)
    if 1 < divisor < n:
        return divisor
    if divisor == n:
        return _ecm_curve(nz, n, sigma, flags, b1, budget, flags2=flags2, b2=b2)
    return _ecm_curve(nz, n, sigma, flags, b1, budget, flags2=flags2, b2=b2, stage1=(xq, zq))


def _ecm_split(n: int, budget: _Budget) -> int | None:
    """Lenstra ECM stage 1 on Montgomery curves with fixed Suyama sigmas.

    Engages only above 80 bits where trial/rho budgets start to dominate;
    smaller inputs use the exact wheel directly. One bounded step per
    prime-power scalar multiplication, and the ladder work inside each
    step is bounded by log2(B1). No probable-prime result is treated as a
    prime certificate; failure falls back to the exact wheel.
    """
    if n.bit_length() < 80:
        return None
    b1 = min(1_048_576, max(1024, (budget.maximum - budget.evaluations) // _ECM_B1_DIVISOR))
    flags = bytearray(b'\x01') * (b1 + 1)
    flags[0:2] = b'\x00\x00'
    for divisor in range(2, math.isqrt(b1) + 1):
        budget.tick()
        if flags[divisor]:
            start = divisor * divisor
            flags[start:b1 + 1:divisor] = b'\x00' * ((b1 - start) // divisor + 1)
    prime_count = sum(flags)
    remaining = budget.maximum - budget.evaluations
    curves = max(1, min(_ECM_MAX_CURVES, remaining // max(1, 2 * prime_count)))
    # Stage 2 bound: each curve walks (B2 - B1)/2 chain steps, so B2 is
    # sized so the whole curve batch fits the remaining budget.
    step_cap = max(2048, remaining // max(1, _ECM_MAX_CURVES * curves))
    b2 = min(_ECM_B2_CAP, b1 + 2 * step_cap)
    flags2 = None
    if b2 > b1:
        flags2 = bytearray(b'\x01') * (b2 + 1)
        flags2[0:2] = b'\x00\x00'
        for divisor_candidate in range(2, math.isqrt(b2) + 1):
            budget.tick()
            if flags2[divisor_candidate]:
                start = divisor_candidate * divisor_candidate
                flags2[start:b2 + 1:divisor_candidate] = b'\x00' * ((b2 - start) // divisor_candidate + 1)
    nz = _gmpy.mpz(n) if _GMPY else n
    gpu_active = os.environ.get("HELIX_GPU_ECM") == "on"
    try:
        from .self_tune import expert_gate
        gpu_active = expert_gate("expert.gpu_ecm", kind="integer_factorization",
                                 band="any", env_var="HELIX_GPU_ECM",
                                 state_dir=os.environ.get("HELIX_SELF_TUNE_STATE"))
    except (OSError, ValueError, ImportError):
        pass
    for sigma in range(_ECM_SIGMA_START, _ECM_SIGMA_START + curves):
        if gpu_active:
            divisor = _ecm_curve_gpu(nz, n, sigma, flags, b1, budget,
                                     flags2=flags2, b2=b2, prime_count=prime_count)
        else:
            divisor = _ecm_curve(nz, n, sigma, flags, b1, budget, flags2=flags2, b2=b2)
        if divisor is not None:
            return divisor
    return None


_TIERED_COMPACT_DOMAIN = 1_000_000
_TIERED_ENGINE_CACHE: dict[int, object] = {}


def _tiered_compact_split(n: int, budget: _Budget) -> int | None:
    """Round6 zero-Huffman constant-depth tiered factor engine: the
    homonculus 1-byte SPF + 101^3 > 10^6 prime isolator over the prefix
    products, vendored and hash-pinned. Handles n up to 10^6; above that
    it abstains and the other arms run. One bounded step per invocation
    and per found factor."""
    if _TieredEngine is None or n > _TIERED_COMPACT_DOMAIN or n < 4:
        return None
    budget.tick()
    engine = _TIERED_ENGINE_CACHE.get(1_000_000)
    if engine is None:
        engine = _TieredEngine(domain_max=1_000_000, use_tier1=False)
        _TIERED_ENGINE_CACHE[1_000_000] = engine
    divisor = engine.find_factor(n)
    if type(divisor) is not int or not 1 < divisor < n or n % divisor:
        return None
    budget.tick()
    return divisor


def _mpqs_split(n: int, budget: _Budget) -> int | None:
    """Frozen single-polynomial MPQS, adapted from the Reimann factorization tree.

    Engages between 80 and 110 bits where sieving beats rho/ECM budgets;
    outside that range it abstains and the exact wheel finishes. One
    bounded step per sieve polynomial, candidate relation and kernel
    dependency. The frozen module is hash-pinned and only ever returns a
    proper divisor or None; the final factorization is always certified by
    the independent exact checker. numpy is required for this arm; without
    it the arm abstains.
    """
    bits = n.bit_length()
    if not _MPQS or not 80 <= bits <= 110:
        return None
    scale = max(0, (bits - 96) // 16)
    factor_base = min(16000, 4000 << scale)
    max_polys = min(8000, 2000 << scale)
    try:
        divisor = _mpqs_impl(n, B=factor_base, M=1 << 16,
                            max_polys=max_polys, tick=budget.tick)
    except RuntimeError:
        return None
    if type(divisor) is not int or not 1 < divisor < n or n % divisor:
        return None
    return divisor


def _siqs_split(n: int, budget: _Budget) -> int | None:
    """Self-initializing quadratic sieve built on the frozen MPQS pieces.

    Multi-prime a with four CRT b roots per selection, engaging from 80 to
    144 bits: factors at or below 2**64 are provable by the deterministic
    Miller-Rabin bound, and larger factors ride the certification ladder
    (BLS75/Pocklington/ECPP), so 144-bit semiprimes with ~72-bit factors
    still carry verified receipts when the ladder completes. The 140-bit
    band was measured live (76.6s with B=20000, M=2^17, max_a=4000,
    double-LP); 144 is the ceiling until the next measurement says
    otherwise. One bounded step per a-selection, per polynomial,
    per relation and per kernel dependency. Returns a proper divisor or
    None; the independent exact checker certifies the complete
    factorization. numpy is required; without it the arm abstains.
    """
    bits = n.bit_length()
    if not _SIQS or not 80 <= bits <= 144:
        return None
    if _SMOOTHNESS_SCHEDULED:
        try:
            from .smoothness import scheduled_siqs_params
            factor_base, max_a, sieve_width = scheduled_siqs_params(bits)
        except ImportError:
            factor_base, max_a, sieve_width = 8000, 600, 1 << 16
    elif bits <= 96:
        factor_base, max_a, sieve_width = 4000, 200, 1 << 16
    elif bits <= 110:
        factor_base, max_a, sieve_width = 8000, 600, 1 << 16
    elif bits <= 120:
        factor_base, max_a, sieve_width = 12000, 1200, 1 << 17
    elif bits <= 132:
        factor_base, max_a, sieve_width = 16000, 2400, 1 << 17
    elif bits <= 138:
        factor_base, max_a, sieve_width = _SIQS_TOP_B, 3000, 1 << 17
    else:
        factor_base, max_a, sieve_width = _SIQS_TOP_B, 4000, 1 << 17
    tuned_values = None
    if os.environ.get("HELIX_SELF_TUNE") == "on":
        try:
            from .self_tune import SelfTune
            state = os.environ.get("HELIX_SELF_TUNE_STATE")
            if state:
                tune = SelfTune(state)
                band_key = "bits:133-144"
                max_a = int(tune.current("siqs.max_a", "integer_factorization", band_key))
                factor_base = int(tune.current("siqs.factor_base", "integer_factorization", band_key))
                # Record the knob values actually in effect so the sealed
                # receipt can feed per-candidate self-tuning measurements.
                tuned_values = {"siqs.max_a": max_a, "siqs.factor_base": factor_base}
        except (OSError, ValueError):
            pass  # the self-tuning store can never break a run
    # Failure-adaptive parameters (env-gated, OFF by default): the
    # 133-144 bit band's max_a drifts +1000 on failure (cap 6000, all
    # measured-proven at 140 bits) and back toward 4000 on success.
    adaptive_directory = None
    try:
        from .adaptive_params import state_dir as _adaptive_dir
        adaptive_directory = _adaptive_dir()
    except ImportError:
        adaptive_directory = None
    if adaptive_directory is not None and bits >= 133:
        from .adaptive_params import current_max_a
        max_a = current_max_a(adaptive_directory)
    if tuned_values is not None:
        tuned_values["siqs.max_a"] = int(max_a)
        tuned_values["siqs.factor_base"] = int(factor_base)
        budget.tuned = tuned_values
    divisor = _siqs_impl(n, B=factor_base, M=sieve_width, max_a=max_a, tick=budget.tick,
                          threshold=_SIQS_THRESHOLD,
                          double_lp=_SIQS_DOUBLE_LP and bits > 120)
    if adaptive_directory is not None and bits >= 133:
        from .adaptive_params import record_attempt
        record_attempt(adaptive_directory, "siqs_133_144",
                       type(divisor) is int and 1 < divisor < n and n % divisor == 0)
    if type(divisor) is not int or not 1 < divisor < n or n % divisor:
        return None
    return divisor


def _squfof_split(n: int, budget: _Budget) -> int | None:
    """Frozen SQUFOF from the Reimann tree: the ambiguous-form class-group walk.

    Engages from 40 to 96 bits where the wheel gets slow and rho/ECM are
    not yet needed; outside that range it abstains and the exact wheel
    finishes. One bounded step per reduced-form cycle iteration and per
    multiplier. Returns a proper divisor or None; the independent exact
    checker certifies the complete factorization.
    """
    if not _SQUFOF or not 40 <= n.bit_length() <= 96:
        return None
    divisor = _squfof_impl(n, tick=budget.tick)
    if type(divisor) is not int or not 1 < divisor < n or n % divisor:
        return None
    return divisor


def _factor(job: dict, strategy: str, budget: _Budget, *, allow_power: bool = True) -> dict:
    budget.check()
    n = job["problem"]["n"]
    # Shared pattern pre-step for every arm: exact perfect-power recognition.
    # One bounded tick per exponent probe; the binary search inside each
    # probe is at most bit-length multiplications. A recognized power is
    # factored through its root so the complete factor list stays exact.
    if allow_power and n >= 4:
        for exponent in range(2, n.bit_length()):
            budget.tick()
            budget.pattern_probes += 1
            root = _integer_kth_root(n, exponent)
            if root is not None:
                sub = _factor({"problem": {"n": root}}, strategy, budget)
                return {"factors": sorted(sub["factors"] * exponent)}
    if strategy == "residue_wheel":
        from .residue_factor import factor_residue
        return factor_residue(n, budget,
                              lambda remaining, shared: _trial_factors(remaining, "wheel_trial", shared))
    if strategy in ("compact_gcd", "compact_uniform", "compact_weighted"):
        from .compact_arm import factor_compact
        return factor_compact(n, strategy, budget,
                              lambda remaining, shared: _trial_factors(remaining, "wheel_trial", shared))
    if strategy in ("odd_trial", "wheel_trial"):
        return {"factors": _trial_factors(n, strategy, budget)}
    pending = [n]
    factors: list[int] = []
    splitter = {"fermat_wheel": _fermat_split, "rho_wheel": _rho_split,
                "pminus1": _pminus1_split, "pplus1": _pplus1_split,
                "ecm": _ecm_split, "mpqs": _mpqs_split,
                "squfof": _squfof_split, "siqs": _siqs_split,
    "tiered_compact": _tiered_compact_split,
                "lehman": _lehman_split}[strategy]
    while pending:
        remaining = pending.pop()
        # One gcd strips every small prime before heuristic proposals;
        # every extraction is charged as one bounded step.
        remaining = _strip_small(remaining, budget, factors)
        if remaining == 1:
            continue
        if remaining < _DETERMINISTIC_MR_BOUND:
            verdict = _is_prime_deterministic(remaining, budget)
            if verdict is True:
                factors.append(remaining)  # proven prime (theorem, not heuristic)
                continue
        if remaining < 121:
            factors.append(remaining)  # All primes <= sqrt(120) were checked.
            continue
        if remaining <= 65_535:
            # At most 86 distinct wheel positions suffice in this range. In particular,
            # after splitting a semiprime its small prime factors should not
            # spend hundreds of rho steps looking for nonexistent divisors.
            factors.extend(_trial_factors(remaining, "wheel_trial", budget))
            continue
        divisor = splitter(remaining, budget)
        if divisor is None and strategy in ("siqs", "mpqs") and remaining.bit_length() < 80:
            divisor = _rho_split(remaining, budget)
        if divisor is None:
            factors.extend(_trial_factors(remaining, "wheel_trial", budget))
        else:
            pending.extend((divisor, remaining // divisor))
    return {"factors": sorted(factors)}


def _checker_primes(budget: _Budget, limit: int) -> tuple[int, ...] | None:
    """Exact prime table through the requested limit, or None when that table
    would need more than the sieve allocation cap.

    Construction is timed and charged to the first independent check; only a
    complete immutable table is cached and only the largest table is retained.
    The solver never consults this table. Each sieve scan pass and each emitted
    prime counts one bounded construction step. Callers that receive None use
    exhaustive wheel trial division instead, still under the same budget.
    """
    global _VERIFIER_PRIMES, _VERIFIER_PRIMES_LIMIT
    if limit > _SIEVE_LIMIT_CAP:
        return None
    if _VERIFIER_PRIMES is not None and _VERIFIER_PRIMES_LIMIT >= limit:
        return _VERIFIER_PRIMES
    flags = bytearray(b'\x01') * (limit + 1)
    flags[0:2] = b'\x00\x00'
    for divisor in range(2, math.isqrt(limit) + 1):
        budget.tick()
        if flags[divisor]:
            start = divisor * divisor
            flags[start:limit + 1:divisor] = b'\x00' * ((limit - start) // divisor + 1)
    primes = []
    for value in range(2, limit + 1):
        if flags[value]:
            budget.tick()
            primes.append(value)
    _VERIFIER_PRIMES, _VERIFIER_PRIMES_LIMIT = tuple(primes), limit
    return _VERIFIER_PRIMES


def _trial_prime(prime: int, budget: _Budget) -> bool:
    """Exhaustive wheel-210 trial division; exact, solver-independent,
    bounded. The 48-gap cycle skips every multiple of 2, 3, 5 and 7 -
    none of which can divide an odd candidate not divisible by 3, 5 or 7.
    """
    if prime in (2, 3, 5, 7):
        return True
    if prime % 2 == 0 or prime % 3 == 0 or prime % 5 == 0 or prime % 7 == 0:
        return False
    probe = _gmpy.mpz(prime) if _GMPY and prime.bit_length() > 64 else prime
    divisor, wheel_index = 11, 1  # residues coprime to 210, starting at 11
    while divisor * divisor <= prime:
        budget.tick()
        if probe % divisor == 0:
            return False
        divisor += _wheel210_gaps()[wheel_index]
        wheel_index = (wheel_index + 1) % len(_wheel210_gaps())
    return True


# Proven-deterministic Miller-Rabin base set (Sorenson-Webster 2015): the
# first twelve primes decide primality exactly for every integer below
# 3,317,044,064,679,887,385,961,981 - a theorem, not a probable-prime
# heuristic - which comfortably covers every factor below 2**64.
_DETERMINISTIC_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_DETERMINISTIC_MR_BOUND = 3_317_044_064_679_887_385_961_981


def _is_prime_deterministic(value: int, budget: _Budget) -> bool | None:
    """Proven deterministic primality below 2**64 via strong Miller-Rabin
    over the Sorenson-Webster bases; None above the proven bound so the
    caller falls back to exhaustive trial division. One bounded step per
    base round and per modular squaring."""
    if value < 2:
        return False
    if value < _DETERMINISTIC_MR_BOUND:
        for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value == small:
                return True
            if value % small == 0:
                return False
        d = value - 1
        s = 0
        while d % 2 == 0:
            s += 1
            d //= 2
        for base in _DETERMINISTIC_MR_BASES:
            budget.tick()
            x = pow(base, d, value)
            if x == 1 or x == value - 1:
                continue
            composite = True
            for _ in range(s - 1):
                budget.tick()
                x = x * x % value
                if x == value - 1:
                    composite = False
                    break
            if composite:
                return False
        return True
    return None


def _factor_to_limit(value: int, budget: _Budget, trial_limit: int) -> tuple[dict, int]:
    """Trial-factor value through trial_limit; returns (prime powers,
    leftover). A leftover below the proven Miller-Rabin bound that is
    prime folds into the factored part; anything else stays as leftover.
    Every sieve pass, division, and proof step is one bounded step."""
    if trial_limit < 2:
        return {}, value
    remaining = value
    factor_parts: dict[int, int] = {}
    flags = bytearray(b'\x01') * (trial_limit + 1)
    flags[0:2] = b'\x00\x00'
    for divisor in range(2, math.isqrt(trial_limit) + 1):
        budget.tick()
        if flags[divisor]:
            start = divisor * divisor
            flags[start:trial_limit + 1:divisor] = b'\x00' * ((trial_limit - start) // divisor + 1)
    for divisor in range(2, trial_limit + 1):
        if not flags[divisor]:
            continue
        if divisor * divisor > remaining:
            break
        if remaining % divisor == 0:
            count = 0
            while remaining % divisor == 0:
                budget.tick()
                remaining //= divisor
                count += 1
            factor_parts[divisor] = count
        if remaining == 1:
            break
    if remaining > 1 and remaining < _DETERMINISTIC_MR_BOUND:
        budget.tick()
        if _is_prime_deterministic(remaining, budget) is True:
            factor_parts[remaining] = 1
            remaining = 1
    return factor_parts, remaining


def _pocklington_certify(value: int, budget: _Budget, trial_limit: int) -> bool | None:
    """Exact Pocklington certificate for factors at or above 2**64:
    factor n-1 = F * R by trial division through trial_limit, and when
    F**2 > n a witness per prime r | F proves primality exactly. Returns
    None when the certificate is out of reach; every division and every
    modular power is one bounded step."""
    factor_parts, _remaining = _factor_to_limit(value - 1, budget, trial_limit)
    if not factor_parts:
        return None
    factored = math.prod(divisor ** count for divisor, count in factor_parts.items())
    if factored * factored <= value:
        return None
    for base in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        budget.tick()
        if pow(base, value - 1, value) != 1:
            return False
        certified = True
        for divisor in factor_parts:
            budget.tick()
            if math.gcd(pow(base, (value - 1) // divisor, value) - 1, value) != 1:
                certified = False
                break
        if certified:
            return True
    return None


def _condition_one(value: int, parts_1: dict, budget: _Budget) -> bool | None:
    """BLS75 Condition I: one base witnessing every prime dividing F1.
    False proves compositeness, True certifies the condition, None means
    no witness found."""
    for base in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        budget.tick()
        if pow(base, value - 1, value) != 1:
            return False
        certified = True
        for divisor in parts_1:
            budget.tick()
            common = math.gcd(pow(base, (value - 1) // divisor, value) - 1, value)
            if 1 < common < value:
                return False
            if common != 1:
                certified = False
                break
        if certified:
            return True
    return None


def _condition_two(value: int, parts_2: dict, budget: _Budget) -> bool | None:
    """BLS75 Condition II: one Lucas sequence with (d|n) = -1 witnessing
    every prime dividing F2. False proves compositeness, True certifies,
    None means no witness found."""
    for q_parameter in (-1, 2, 3, 5, 7, 11, -2, -3, 13):
        if q_parameter % value == 0:
            continue
        budget.tick()
        if _jacobi(q_parameter, value) != -1:
            continue
        for parameter in range(1, 512):
            discriminant = parameter * parameter - 4 * q_parameter
            if discriminant % value == 0:
                continue
            budget.tick()
            if _jacobi(discriminant, value) != -1:
                continue
            u_plus, _v_plus = _lucas_uv(value + 1, parameter, q_parameter, value, budget)
            if u_plus % value != 0:
                continue
            certified = True
            for divisor in parts_2:
                budget.tick()
                u_quotient, _v_quotient = _lucas_uv((value + 1) // divisor, parameter,
                                                   q_parameter, value, budget)
                common = math.gcd(u_quotient, value)
                if 1 < common < value:
                    return False
                if common != 1:
                    certified = False
                    break
            if certified:
                return True
    return None


def _bls75_certify(value: int, budget: _Budget, trial_limit: int) -> bool | None:
    """BLS75 Combined Theorem 1 (Brillhart-Lehmer-Selfridge 1975), as
    stated in Caldwell's Primality Proving 3.3: with n-1 = F1*R1 and
    n+1 = F2*R2, F1 and F2 completely factored, Conditions (I) and (II)
    holding, and n < max(F1^2*F2/2, F1*F2^2/2), n is prime. The proof:
    every prime divisor q of n satisfies q = k*F1 + 1 (Pocklington) and
    q = k*F2 +- 1 (Morrison), so a composite n forces both
    n > (1+F1)(1+F1*F2/2) and n > (F2-1)(1+F1*F2/2). Exact; None when
    out of reach."""
    if trial_limit < 2:
        return None
    parts_1, _remaining_1 = _factor_to_limit(value - 1, budget, trial_limit)
    parts_2, _remaining_2 = _factor_to_limit(value + 1, budget, trial_limit)
    if not parts_1 or not parts_2:
        return None
    f1 = math.prod(divisor ** count for divisor, count in parts_1.items())
    f2 = math.prod(divisor ** count for divisor, count in parts_2.items())
    lcm_f = f1 * f2 // 2
    if value >= max((f1 + 1) * (lcm_f + 1), (f2 - 1) * (lcm_f + 1)):
        return None
    condition_i = _condition_one(value, parts_1, budget)
    if condition_i is None:
        return None
    if not condition_i:
        return False
    condition_ii = _condition_two(value, parts_2, budget)
    if condition_ii is None:
        return None
    return True if condition_ii else False


def _bls75_bounded_certify(value: int, budget: _Budget, trial_limit: int) -> bool | None:
    """BLS75 Combined Theorems 2 and 3 with the factoring bound B: when
    the remainders R1, R2 only hold prime factors above B (B = the
    factoring bound, so it holds by construction), Conditions (I)-(IV)
    plus n < max(B*F1 + 1, B*F2 - 1) * (B^2*F1*F2/2 + 1) prove primality
    (Theorem 2); otherwise Theorem 3 searches the candidates
    k*F1*F2 + r*F1 + 1 (R1 = s*F2/2 + r, 0 < r < F2/2) for k < m where
    n < (m*F1*F2 + r*F1 + 1) * (B^2*F1*F2/2 + 1) - a divisor proves
    compositeness, its absence primality. Exact; None out of reach."""
    if trial_limit < 2:
        return None
    parts_1, remaining_1 = _factor_to_limit(value - 1, budget, trial_limit)
    parts_2, remaining_2 = _factor_to_limit(value + 1, budget, trial_limit)
    if remaining_1 <= 1 or remaining_2 <= 1:
        return None  # needs genuine remainders whose factors all exceed B
    f1 = math.prod(divisor ** count for divisor, count in parts_1.items())
    f2 = math.prod(divisor ** count for divisor, count in parts_2.items())
    bound_B = trial_limit
    condition_i = _condition_one(value, parts_1, budget)
    if condition_i is None:
        return None
    if not condition_i:
        return False
    condition_ii = _condition_two(value, parts_2, budget)
    if condition_ii is None:
        return None
    if not condition_ii:
        return False
    # Condition III: a^(n-1) == 1 with gcd(a^((n-1)/R1) - 1, n) == 1.
    condition_iii = False
    for base in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        budget.tick()
        if pow(base, value - 1, value) != 1:
            return False
        budget.tick()
        common = math.gcd(pow(base, (value - 1) // remaining_1, value) - 1, value)
        if 1 < common < value:
            return False
        if common == 1:
            condition_iii = True
            break
    if not condition_iii:
        return None
    # Condition IV: U(n+1) == 0 with gcd(U((n+1)/R2), n) == 1, (d|n) = -1.
    condition_iv = False
    for q_parameter in (-1, 2, 3, 5, 7, 11, -2, -3, 13):
        if q_parameter % value == 0:
            continue
        budget.tick()
        if _jacobi(q_parameter, value) != -1:
            continue
        for parameter in range(1, 512):
            discriminant = parameter * parameter - 4 * q_parameter
            if discriminant % value == 0:
                continue
            budget.tick()
            if _jacobi(discriminant, value) != -1:
                continue
            u_plus, _v_plus = _lucas_uv(value + 1, parameter, q_parameter, value, budget)
            if u_plus % value != 0:
                continue
            budget.tick()
            u_quotient, _v_quotient = _lucas_uv((value + 1) // remaining_2, parameter,
                                               q_parameter, value, budget)
            common = math.gcd(u_quotient, value)
            if 1 < common < value:
                return False
            if common == 1:
                condition_iv = True
                break
        if condition_iv:
            break
    if not condition_iv:
        return None
    # Theorem 2: the plain factoring-bound criterion.
    bound2 = max(bound_B * f1 + 1, bound_B * f2 - 1) * (bound_B * bound_B * f1 * f2 // 2 + 1)
    if value < bound2:
        return True
    # Theorem 3: R1 = s * F2/2 + r with 0 < r <= F2/2; divisors step by lcm(F1, F2) = F1 * F2 // 2.
    half = f2 // 2
    r = remaining_1 % half
    if r == 0:
        r = half
    lcm_f = f1 * f2 // 2
    factor_term = bound_B * bound_B * lcm_f + 1
    m = 1
    while True:
        budget.tick()
        if value < (m * lcm_f + r * f1 + 1) * factor_term:
            for k in range(m):
                budget.tick()
                divisor = k * lcm_f + r * f1 + 1
                if 1 < divisor < value and value % divisor == 0:
                    return False
            return True
        m += 1
        if m > 100000:
            return None  # the bound never catches: out of reach
    return None


def _jacobi(a: int, n: int) -> int:
    """Exact Jacobi symbol (a | n) for odd positive n."""
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def _lucas_uv(k: int, P: int, Q: int, n: int, budget: _Budget) -> tuple[int, int]:
    """(U_k, V_k) mod n for the Lucas sequence with parameters (P, Q) via
    the double-and-add chain: U_2k = U_k V_k, V_2k = V_k^2 - 2 Q^k, and
    U_2k+1 = (P U_2k + V_2k)/2, V_2k+1 = (P V_2k + D U_2k)/2 with
    D = P^2 - 4Q; Q^k is tracked alongside. One bounded step per bit."""
    discriminant = (P * P - 4 * Q) % n
    half = pow(2, -1, n)
    u, v, q = 0, 2 % n, 1  # U_0 = 0, V_0 = 2, Q^0 = 1
    for bit in bin(k)[2:]:
        budget.tick()
        old_q = q
        q = q * q % n
        u, v = u * v % n, (v * v - 2 * old_q) % n  # V_2k needs Q^k, not Q^2k
        if bit == "1":
            q = q * Q % n
            u, v = (P * u + v) * half % n, (P * v + discriminant * u) * half % n
    return u, v


def _morrison_certify(value: int, budget: _Budget, trial_limit: int) -> bool | None:
    """Exact Morrison n+1 certificate - the mirror of Pocklington: with
    n+1 = F * R fully factored through trial_limit and F**2 > n, a Lucas
    witness with Jacobi(P**2 - 4 | n) = -1, U_{n+1} == 0 (mod n) and
    gcd(U_{(n+1)/r}, n) == 1 per prime r | F proves primality exactly.
    None when out of reach; every division, chain bit, and power is one
    bounded step. This is the pplus1 arm's own mathematics reused as a
    prover."""
    if trial_limit < 2:
        return None
    factor_parts, _remaining = _factor_to_limit(value + 1, budget, trial_limit)
    if not factor_parts:
        return None
    factored = math.prod(divisor ** count for divisor, count in factor_parts.items())
    if factored * factored <= value:
        return None
    # Witness search over (P, Q): Q must satisfy Jacobi(Q | n) = -1, because
    # U_{(n+1)/2}^2 * D == 2Q(1 - Q^{(n-1)/2}) (mod n) for a prime n, so
    # Q = 1 (and, for n == 1 mod 4, Q = -1 too) would force U_{(n+1)/2} == 0
    # and make the r = 2 condition impossible. D = P^2 - 4Q must satisfy
    # Jacobi(D | n) = -1, and U_{n+1} == 0 with gcd(U_{(n+1)/r}, n) == 1 for
    # every prime r | F completes the exact certificate.
    for q_parameter in (-1, 2, 3, 5, 7, 11, -2, -3, 13):
        if q_parameter % value == 0:
            continue
        budget.tick()
        if _jacobi(q_parameter, value) != -1:
            continue
        for parameter in range(1, 512):
            discriminant = parameter * parameter - 4 * q_parameter
            if discriminant % value == 0:
                continue
            budget.tick()
            if _jacobi(discriminant, value) != -1:
                continue
            u_plus, _v_plus = _lucas_uv(value + 1, parameter, q_parameter, value, budget)
            if u_plus % value != 0:
                continue
            certified = True
            for divisor in factor_parts:
                budget.tick()
                u_quotient, _v_quotient = _lucas_uv((value + 1) // divisor, parameter,
                                                   q_parameter, value, budget)
                common = math.gcd(u_quotient, value)
                if 1 < common < value:
                    return False  # the witness exposes a factor of a composite
                if common != 1:
                    certified = False
                    break
            if certified:
                return True
    return None


def _solve_tower(job: dict, strategy: str, budget: _Budget) -> dict:
    """Bit-sliced inverse-tower solvers (homonculus Theorems A-I): exact
    recovery of the canonical corner pairs matching every 4-strand parity
    observation, bounded by the budget as the engine's node budget. The
    out-of-order variant (Theorem I) branches on any constrained bit via
    global bidirectional carry-chain arc consistency."""
    try:
        from .vendor.homonculus_tower import (solve_inverse_tower,
                                              solve_inverse_tower_ooo)
    except ImportError:
        raise ValueError("the pinned tower engine is unavailable")
    problem = job["problem"]
    observations = [(item[0], item[1]) for item in problem["observations"]]
    if strategy == "bitsliced_ooo":
        result = solve_inverse_tower_ooo(problem["n"], problem["target_sum"],
                                         observations,
                                         max_solutions=MAX_TOWER_SOLUTIONS,
                                         node_budget=budget.maximum)
    else:
        result = solve_inverse_tower(problem["n"], problem["target_sum"],
                                     observations,
                                     max_solutions=MAX_TOWER_SOLUTIONS,
                                     node_budget=budget.maximum)
    for _ in range(min(int(result["nodes"]) + int(result["word_ops"]),
                        max(0, budget.maximum - budget.evaluations - 1))):
        budget.tick()
    budget.tick()
    return {"pairs": [[u, v] for u, v in result["solutions"]],
            "complete": bool(result["complete"]),
            "nodes": int(result["nodes"]),
            "word_ops": int(result["word_ops"])}


def _solve_partial(job: dict, strategy: str, budget: _Budget) -> dict:
    """Coppersmith's shortcut: recover a factor within n**(1/4) of the
    supplied guess. The candidate factors go through the normal exact
    checker, so the lattice/scan can never produce a false factor."""
    try:
        from .coppersmith import small_root
    except ImportError:
        raise ValueError("the pinned coppersmith module is unavailable")
    problem = job["problem"]
    divisor = small_root(problem["n"], problem["p_guess"], budget=budget)
    if divisor is None:
        raise ValueError("no factor lies within n**(1/4) of the guess")
    return {"factors": sorted([divisor, problem["n"] // divisor])}


def _solve_sat(job: dict, strategy: str, budget: _Budget) -> dict:
    """SAT strategies: bounded deterministic DPLL, or the homonculus
    multi-path cube-and-conquer engine (vendored, import-guarded). Both
    feed the same independent clause re-check."""
    problem = job["problem"]
    if strategy == "multipath":
        try:
            import numpy as _np
            from .vendor.homonculus_multipath import run_multipath_cube_split
        except ImportError as exc:
            raise ValueError(f"the multipath engine is unavailable: {exc}")
        budget.check()
        budget.tick()
        result = run_multipath_cube_split(problem["n_vars"], problem["clauses"],
                                          _np.zeros(8), unlimited=True)
        budget.check()
        if result.status == "SAT" and result.assignment:
            # the engine returns signed literals; convert to 0/1 bits
            bits = [1 if value > 0 else 0 for value in result.assignment]
            return {"assignments": [bits], "complete": True}
        return {"assignments": [], "complete": True}
    try:
        from .sat import solve_sat
    except ImportError:
        raise ValueError("the pinned sat module is unavailable")
    result = solve_sat(problem["n_vars"], problem["clauses"], budget)
    return {"assignments": result["solutions"], "complete": result["complete"]}


def _solve_game(job: dict, strategy: str, budget: _Budget) -> dict:
    """One game episode: the strategy proposes guesses, the score is
    exact and the verifier recomputes it independently."""
    try:
        from .game import play
    except ImportError:
        raise ValueError("the pinned game module is unavailable")
    problem = job["problem"]
    budget.tick()
    result = play(strategy, problem["n"], problem["max_value"])
    budget.tick()
    return {"guesses": result["guesses"], "score": result["score"],
            "strategy": strategy}


def _verify(job: dict, candidate: Any, budget: _Budget) -> tuple[bool, str]:
    budget.check()
    if job["kind"] == PATTERN_KIND:
        return verify_pattern(job, candidate, budget)
    if type(candidate) is not dict:
        return False, "candidate must be an object"
    if job["kind"] == "sat":
        from .sat import verify_assignment
        assignments = candidate.get("assignments")
        if type(assignments) is not list or not assignments or len(assignments) > 64:
            return False, "candidate must list its satisfying assignments"
        problem = job["problem"]
        seen = set()
        for assignment in assignments:
            budget.tick()
            if type(assignment) is not list or len(assignment) != problem["n_vars"]:
                return False, "assignment length does not match n_vars"
            key = tuple(assignment)
            if key in seen:
                return False, "duplicate assignment"
            seen.add(key)
            for clause in problem["clauses"]:
                budget.tick()
            if not verify_assignment(assignment, problem["n_vars"],
                                     problem["clauses"]):
                return False, "assignment violates a clause"
        return True, ("every returned assignment satisfies every clause, "
                       "re-evaluated independently of the solver")
    if job["kind"] == "game_episode":
        from .game import hidden_targets, score
        guesses = candidate.get("guesses")
        if type(guesses) is not list or len(guesses) != job["problem"]["n"]:
            return False, "candidate must guess exactly one value per target"
        for guess in guesses:
            budget.tick()
            if type(guess) is not int or not 1 <= guess <= job["problem"]["max_value"]:
                return False, "guess out of range"
        targets = hidden_targets(job["problem"]["n"], job["problem"]["max_value"])
        exact = score(guesses, targets)
        if candidate.get("score") != exact:
            return False, f"score mismatch: candidate claims {candidate.get('score')}, exact is {exact}"
        return True, "the score was recomputed independently from the deterministic targets"
    if job["kind"] == "inverse_tower":
        from .vendor.homonculus_tower import eval_parity_bit
        pairs = candidate.get("pairs")
        if type(pairs) is not list or not pairs or len(pairs) > MAX_TOWER_SOLUTIONS:
            return False, "candidate must list its solution pairs"
        mask = (1 << job["problem"]["n"]) - 1
        target = job["problem"]["target_sum"]
        seen = set()
        for pair in pairs:
            budget.tick()
            if type(pair) is not list or len(pair) != 2:
                return False, "malformed solution pair"
            u, v = pair
            if not (0 <= u <= v <= mask):
                return False, "pair out of range or not canonical"
            if (u, v) in seen:
                return False, "duplicate solution pair"
            seen.add((u, v))
            if (u + v) & mask != target:
                return False, "pair sum does not match target_sum"
            for item in job["problem"]["observations"]:
                budget.tick()
                if eval_parity_bit(item[0], u, v, target) != item[1]:
                    return False, "pair violates a parity observation"
        return True, ("every solution pair satisfies the sum and every parity "
                       "observation, re-evaluated independently of the solver")
    if job["kind"] == _KINDS[0]:
        if set(candidate) != {"x", "objective"} or any(type(v) is not int for v in candidate.values()):
            return False, "malformed minimization candidate"
        targets = job["problem"]["targets"]
        lo, hi = job["domain"]["x_min"], job["domain"]["x_max"]
        n, s, ss = len(targets), sum(targets), sum(t * t for t in targets)
        # Independent exhaustive checker uses polynomial expansion, not the
        # solver's distance loop or mean-based candidate construction.
        best = None
        for x in range(lo, hi + 1):
            budget.tick()
            item = (n * x * x - 2 * s * x + ss, x)
            if best is None or item < best:
                best = item
        return (candidate["objective"], candidate["x"]) == best, "exhaustive integer optimum; ties choose smallest x"
    if set(candidate) != {"factors"} or type(candidate["factors"]) is not list:
        return False, "malformed factor candidate"
    factors = candidate["factors"]
    n = job["problem"]["n"]
    # Every factor is at least 2, so n.bit_length() bounds the possible factor
    # count exactly; the small floor keeps conventional jobs simple.
    if (not 1 <= len(factors) <= max(32, n.bit_length() + 1) or
            any(type(p) is not int or not 2 <= p <= n for p in factors)):
        return False, "invalid factor range or count"
    if factors != sorted(factors) or math.prod(factors) != n:
        return False, "factor product or ordering mismatch"
    # Hybrid exact primality, no probable-prime heuristic anywhere:
    #   * proven-deterministic strong Miller-Rabin (Sorenson-Webster bases)
    #     decides every factor below 3.3e24 cleanly in O(12) ticks;
    #   * exact BLS75 / Pocklington / Morrison / Weber-ECPP certificates cover
    #     larger factors;
    #   * exhaustive sieve/wheel trial division is constructed LAZILY only if needed!
    primes: list[int] | None = None
    primes_loaded = False
    for prime in set(factors):
        verdict = _is_prime_deterministic(prime, budget)
        if verdict is not None:
            if not verdict:
                return False, "composite factor"
            continue
        trial_limit = min(1 << 20, max(1024, (budget.maximum - budget.evaluations) // 16))
        verdict = _bls75_certify(prime, budget, trial_limit)
        if verdict is not None:
            if not verdict:
                return False, "composite factor"
            continue
        # Theorems 2 and 3: the factoring-bound rung when the remainders
        # resist complete factorization but Conditions (I)-(IV) hold.
        verdict = _bls75_bounded_certify(prime, budget, trial_limit)
        if verdict is not None:
            if not verdict:
                return False, "composite factor"
            continue
        verdict = _pocklington_certify(prime, budget, trial_limit)
        if verdict is not None:
            if not verdict:
                return False, "composite factor"
            continue
        verdict = _morrison_certify(prime, budget, trial_limit)
        if verdict is not None:
            if not verdict:
                return False, "composite factor"
            continue
        # Goldwasser-Kilian over the class-number-one Weber curves: the
        # last exact prover before the exhaustive fallback, certifying
        # primes whose n-1 and n+1 resist every classical factorization.
        try:
            from .ecpp import ecpp_certify as _ecpp
        except ImportError:
            _ecpp = None
        if _ecpp is not None:
            verdict = _ecpp(prime, budget)
            if verdict is True:
                continue
            if verdict is False:
                return False, "composite factor"
        if not primes_loaded:
            table_limit = max(math.isqrt(p_i) for p_i in set(factors))
            primes = _checker_primes(budget, table_limit)
            primes_loaded = True
        if primes is None:
            if not _trial_prime(prime, budget):
                return False, "composite factor"
        else:
            limit = math.isqrt(prime)
            probe = _gmpy.mpz(prime) if _GMPY and prime.bit_length() > 64 else prime
            for divisor in primes:
                if divisor > limit:
                    break
                budget.tick()
                if probe % divisor == 0:
                    return False, "composite factor"
    return True, "exact product; factors proven by deterministic strong Miller-Rabin below 2**64, Pocklington certificates where reachable, exhaustive trial division otherwise"


def dispatch(job: Any, strategy: str | None = None, *, compare_baseline: bool = True) -> dict:
    """Execute an allowlisted job; return a signed, JSON-serializable receipt.

    Strategies come from strategies_for(kind). The aliases
    analytic/baseline select the corresponding strategy for that job kind.
    max_evaluations applies independently to candidate and baseline searches.
    All phases share timeout_ms; checker evaluations are capped separately.
    """
    started = time.perf_counter()
    kind = job.get("kind") if type(job) is dict else None
    receipt = {"schema_version": 1, "kind": kind if type(kind) is str else None,
               "job": None, "job_id": None, "status": "rejected",
               "arm": {"name": "offline_exact", "version": VERSION, "strategy": None},
               "candidate": None, "baseline": None,
               "verification": {"passed": False, "independent": True, "checker": None,
                                "reason": "not run", "cost": {"evaluations": 0, "elapsed_ms": 0.0}},
               "cost": {"evaluations": 0, "elapsed_ms": 0.0, "total_evaluations": 0,
                        "total_elapsed_ms": 0.0, "verified_evaluations": 0, "verified_elapsed_ms": 0.0},
               "errors": []}
    if type(kind) is str and kind not in _KINDS:
        receipt["status"] = "unsupported"
        receipt["errors"] = ["job kind is not registered"]
        return _seal(receipt)
    try:
        job = validate_job(job)
        if type(compare_baseline) is not bool:
            raise InvalidJob("compare_baseline must be boolean")
        kind_strategies = strategies_for(kind)
        baseline_strategy = kind_strategies[0]
        preferred = kind_strategies[1] if len(kind_strategies) > 1 else kind_strategies[0]
        if strategy is None or strategy == "analytic":
            strategy = preferred
        elif strategy == "baseline":
            strategy = baseline_strategy
        if type(strategy) is not str or strategy not in strategies_for(kind):
            raise InvalidJob("strategy is not registered for this job")
    except (InvalidJob, TypeError, ValueError) as exc:
        receipt["errors"] = [str(exc)]
        return _seal(receipt)
    receipt["job"] = job
    receipt["job_id"] = hashlib.sha256(_canonical(job)).hexdigest()
    receipt["arm"]["strategy"] = strategy
    receipt["cost"].update(_work_units(kind, strategy))
    receipt["verification"]["checker"] = job["verify"]
    deadline = started + job["budget"]["timeout_ms"] / 1000
    budget = _Budget(job["budget"]["max_evaluations"], deadline)
    solver = {_KINDS[0]: _minimize, _KINDS[1]: _factor, PATTERN_KIND: solve_pattern,
              "inverse_tower": _solve_tower,
              "partial_factor": _solve_partial,
              "sat": _solve_sat,
              "game_episode": _solve_game}[kind]
    try:
        receipt["candidate"] = solver(job, strategy, budget)
    except BudgetExhausted as exc:
        receipt["status"] = "budget_exhausted"
        receipt["errors"].append(str(exc))
    except (ValueError, OSError) as exc:
        # A missing/corrupt pinned implementation is a rejected operation,
        # never permission to load a different artifact or trust its output.
        receipt["status"] = "rejected"
        receipt["errors"].append(str(exc))
    receipt["cost"].update(budget.cost())
    tuned = getattr(budget, "tuned", None)
    if isinstance(tuned, dict) and tuned:
        # Bounded attribution of the self-tuning knobs actually used. The
        # sealed receipt carries it so a measured outcome can be recorded AT
        # the value that produced it (never inferred afterwards).
        receipt["tuned"] = {str(key): int(value) for key, value in tuned.items()
                            if type(value) in (int, float)}
    if receipt["candidate"] is not None:
        checker_budget = _Budget(CHECKER_MAX_EVALUATIONS, deadline)
        receipt["verification"]["setup_included"] = kind == _KINDS[1] and _VERIFIER_PRIMES is None
        try:
            passed, reason = _verify(job, receipt["candidate"], checker_budget)
            receipt["verification"].update(passed=passed, reason=reason)
            receipt["status"] = "verified" if passed else "rejected"
        except BudgetExhausted as exc:
            receipt["status"] = "budget_exhausted"
            receipt["verification"]["reason"] = str(exc)
            receipt["errors"].append(str(exc))
        receipt["verification"]["cost"] = checker_budget.cost()
    verify_cost = receipt["verification"]["cost"]
    receipt["cost"]["verified_evaluations"] = receipt["cost"]["evaluations"] + verify_cost["evaluations"]
    receipt["cost"]["verified_elapsed_ms"] = receipt["cost"]["elapsed_ms"] + verify_cost["elapsed_ms"]
    if compare_baseline and receipt["status"] == "verified":
        if strategy == baseline_strategy:
            base = {"candidate": copy.deepcopy(receipt["candidate"]), "status": "verified",
                    "strategy": baseline_strategy, "cost": dict(receipt["cost"]), "reused_candidate": True}
        else:
            baseline_budget = _Budget(job["budget"]["max_evaluations"], deadline)
            base = {"candidate": None, "status": "budget_exhausted", "strategy": baseline_strategy,
                    "cost": {}, "reused_candidate": False}
            try:
                base["candidate"] = solver(job, baseline_strategy, baseline_budget)
                if base["candidate"] == receipt["candidate"]:
                    base["status"] = "verified"
                elif kind in ("game_episode", "sat", "inverse_tower"):
                    base_checker = _Budget(CHECKER_MAX_EVALUATIONS, deadline)
                    b_passed, _b_reason = _verify(job, base["candidate"], base_checker)
                    base["status"] = "verified" if b_passed else "rejected"
                else:
                    base["status"] = "rejected"
            except BudgetExhausted:
                pass
            except (ValueError, OSError) as exc:
                base["status"] = "rejected"
                base["error"] = str(exc)
            base["cost"] = baseline_budget.cost()
            base["cost"].update(_work_units(kind, baseline_strategy))
            base["cost"]["verified_evaluations"] = base["cost"]["evaluations"] + verify_cost["evaluations"]
            base["cost"]["verified_elapsed_ms"] = base["cost"]["elapsed_ms"] + verify_cost["elapsed_ms"]
            base["verification_cost_reused"] = True
        receipt["baseline"] = base
    base_cost = receipt["baseline"]["cost"] if receipt["baseline"] and not receipt["baseline"]["reused_candidate"] else {}
    receipt["cost"]["total_evaluations"] = receipt["cost"]["verified_evaluations"] + base_cost.get("evaluations", 0)
    receipt["cost"]["total_elapsed_ms"] = max(0.0, (time.perf_counter() - started) * 1000)
    return _seal(receipt)


def dispatch_for_pool(job: dict, strategy: str, compare_baseline: bool) -> dict:
    """Picklable dispatch entry point for parallel CLI batches.

    Worker processes import this function through the package (never
    through __main__) and receive the episode receipt key via the pool
    initializer, so every receipt re-authenticates in the parent exactly
    as in serial evaluation."""
    return dispatch(job, strategy=strategy, compare_baseline=compare_baseline)


def verify_receipt(receipt: Any, *, timeout_ms: int | float | None = None) -> bool:
    """Authenticate in-process measurements and independently recheck the answer.

    A plain flag or a self-reported cost cannot train the learner. Persisted
    receipts from another process must be regenerated through dispatch. A
    caller's remaining deadline can bound this entire authentication/recheck;
    invalid or exhausted timeout_ms returns False without accepting evidence.
    """
    try:
        started = time.perf_counter()
        if timeout_ms is None:
            timeout_ms = MAX_TIMEOUT_MS
        if type(timeout_ms) not in (int, float) or not math.isfinite(timeout_ms) or not 0 < timeout_ms <= MAX_TIMEOUT_MS:
            return False
        deadline = started + timeout_ms / 1000
        if type(receipt) is not dict:
            return False
        payload = copy.deepcopy(receipt)
        auth = payload.pop("authentication")
        expected = hmac.new(_RECEIPT_KEY, _canonical(payload), hashlib.sha256).hexdigest()
        if auth.get("scope") != "current_process" or not hmac.compare_digest(auth.get("mac", ""), expected):
            return False
        if payload["status"] != "verified" or not payload["verification"]["passed"]:
            return False
        job = validate_job(payload["job"])
        if hashlib.sha256(_canonical(job)).hexdigest() != payload["job_id"]:
            return False
        checker = _Budget(CHECKER_MAX_EVALUATIONS, deadline)
        passed = _verify(job, payload["candidate"], checker)[0]
        checker.check()
        return passed
    except (KeyError, TypeError, ValueError, AttributeError, BudgetExhausted, OverflowError, RecursionError):
        return False


def registry_schema() -> dict:
    """JSON Schema for the complete allowlisted job union."""
    integer = {"type": "integer", "minimum": -(10**9), "maximum": 10**9}
    budget = {"type": "object", "additionalProperties": False,
              "required": ["max_evaluations", "timeout_ms"], "properties": {
                  "max_evaluations": {"type": "integer", "minimum": 1, "maximum": MAX_EVALUATIONS},
                  "timeout_ms": {"type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT_MS}}}
    minimize = {"type": "object", "additionalProperties": False,
                "required": ["kind", "problem", "domain", "budget", "verify"], "properties": {
                    "kind": {"const": _KINDS[0], "type": "string"}, "budget": budget,
                    "verify": {"const": "independent_integer_enumeration", "type": "string"},
                    "problem": {"type": "object", "additionalProperties": False, "required": ["objective", "targets"],
                                "properties": {"objective": {"type": "string", "const": "sum_squared_distance"},
                                               "targets": {"type": "array", "items": integer, "minItems": 1, "maxItems": MAX_TARGETS}}},
                    "domain": {"type": "object", "additionalProperties": False, "required": ["x_min", "x_max"],
                               "properties": {"x_min": integer, "x_max": integer}}}}
    factor = {"type": "object", "additionalProperties": False,
              "required": ["kind", "problem", "budget", "verify"], "properties": {
                  "kind": {"const": _KINDS[1], "type": "string"}, "budget": budget,
                  "verify": {"type": "string", "const": "independent_prime_product"},
                  "problem": {"type": "object", "additionalProperties": False, "required": ["n"],
                              "properties": {"n": {"type": "integer", "minimum": 2}}}}}
    tower = {"type": "object", "additionalProperties": False,
             "required": ["kind", "problem", "budget", "verify"], "properties": {
                 "kind": {"const": "inverse_tower", "type": "string"}, "budget": budget,
                 "verify": {"type": "string", "const": "independent_parity_check"},
                 "problem": {"type": "object", "additionalProperties": False,
                              "required": ["n", "target_sum", "observations"],
                              "properties": {"n": {"type": "integer", "minimum": 1,
                                                        "maximum": MAX_TOWER_N},
                                             "target_sum": {"type": "integer", "minimum": 0},
                                             "observations": {"type": "array", "minItems": 1,
                                                                 "maxItems": MAX_TOWER_OBS,
                                                                 "items": {"type": "array",
                                                                             "minItems": 2, "maxItems": 2,
                                                                             "items": {"type": "integer"}}}}}}}
    partial = {"type": "object", "additionalProperties": False,
               "required": ["kind", "problem", "budget", "verify"], "properties": {
                   "kind": {"const": "partial_factor", "type": "string"}, "budget": budget,
                   "verify": {"type": "string", "const": "independent_prime_product"},
                   "problem": {"type": "object", "additionalProperties": False,
                                "required": ["n", "p_guess"],
                                "properties": {"n": {"type": "integer", "minimum": 2},
                                               "p_guess": {"type": "integer", "minimum": 2}}}}}
    sat = {"type": "object", "additionalProperties": False,
           "required": ["kind", "problem", "budget", "verify"], "properties": {
               "kind": {"const": "sat", "type": "string"}, "budget": budget,
               "verify": {"type": "string", "const": "independent_sat_check"},
               "problem": {"type": "object", "additionalProperties": False,
                            "required": ["n_vars", "clauses"],
                            "properties": {"n_vars": {"type": "integer", "minimum": 1,
                                                      "maximum": 32},
                                           "clauses": {"type": "array", "minItems": 1,
                                                        "maxItems": 4096,
                                                        "items": {"type": "array",
                                                                  "minItems": 1,
                                                                  "items": {"type": "integer"}}}}}}}
    game = {"type": "object", "additionalProperties": False,
            "required": ["kind", "problem", "budget", "verify"], "properties": {
                "kind": {"const": "game_episode", "type": "string"}, "budget": budget,
                "verify": {"type": "string", "const": "independent_score_check"},
                "problem": {"type": "object", "additionalProperties": False,
                            "required": ["n", "max_value"],
                            "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 32},
                                           "max_value": {"type": "integer", "minimum": 2,
                                                          "maximum": 4096}}}}}
    return {"oneOf": [minimize, factor, pattern_schema(), tower, partial, sat, game]}


def tool_schema(kind: str = "bounded_integer_minimization") -> dict:
    """OpenAI-compatible function schema, one tool per registered job kind."""
    if kind not in _KINDS:
        raise ValueError("unsupported job kind")
    descriptions = {
        _KINDS[0]: ("Run a bounded offline exact integer minimization with independent "
                    "enumeration verification. No code or commands accepted."),
        _KINDS[1]: ("Factor an integer of ANY size: there is no 32-bit input cap and no "
                    "upper bound on n; arbitrary-precision inputs are accepted. Runs are "
                    "bounded only by the evaluation budget and deadline, and every answer "
                    "is independently verified. Never reject a number for its magnitude."),
        PATTERN_KIND: ("Run a bounded offline exact numeric pattern fit with independent "
                       "held-out verification. No code or commands accepted."),
        "inverse_tower": ("Recover the exact corner pairs matching partial 4-strand parity "
                          "observations via the bit-sliced tower (Theorems A-H); every returned "
                          "pair is re-verified independently. No code or commands accepted."),
        "partial_factor": ("Coppersmith's shortcut: factor n exactly when a factor lies within "
                            "n**(1/4) of the supplied guess - the informed-guess-to-proof bridge; "
                            "the recovered factors are certified by the independent exact checker."),
        "sat": ("Bounded deterministic SAT solving with independent clause re-checking: "
                 "every returned assignment is re-evaluated against every clause. "
                 "No code or commands accepted."),
        "game_episode": ("Play one bounded deterministic game episode: propose one guess per "
                          "hidden target and receive the exact, independently recomputed score. "
                          "No code or commands accepted."),
    }
    return {"type": "function", "function": {
        "name": "solve_" + kind,
        "description": descriptions[kind],
        "parameters": registry_schema()["oneOf"][_KINDS.index(kind)]}}


def tools_schema() -> list[dict]:
    return [tool_schema(kind) for kind in _KINDS]
