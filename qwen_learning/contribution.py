"""Contribution study: measure when each registered factor strategy wins.

Runs every registered strategy through the normal verified dispatch on a
deterministic corpus of composites bucketed by runtime-detectable features
(bit length rounded to 8, perfect-power form, Fermat closeness) and by
construction label (small factors, p-1/p+1 smoothness, semiprime). Every
winner is a verified receipt: the arm's answer passed the independent
prime-product checker. The summary attributes wins per bucket and per
strategy; an optional report file maps each bucket to its winning strategy
so the organism can prefer it for unseen strategies. Priors are ordering
hints only: they never bypass receipts, budgets, or the exact checker.
The corpus is generated with deterministic primality (sympy's exact
test below 2**64 when available, pure trial division otherwise); arm
outputs are always verified by exact division, never by the generator.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from . import arms

VERSION = "contribution-v1"
STUDY_STRATEGIES = ("odd_trial", "wheel_trial", "fermat_wheel", "rho_wheel", "tiered_compact",
                    "compact_gcd", "compact_uniform", "compact_weighted",
                    "residue_wheel", "pminus1", "pplus1", "ecm", "mpqs",
                    "squfof", "siqs", "lehman")


try:
    from sympy import isprime as _sympy_isprime
    from sympy import nextprime as _sympy_nextprime
    _SYMPY = True
except ImportError:
    _sympy_isprime = None
    _sympy_nextprime = None
    _SYMPY = False


def _is_prime_trial(value: int) -> bool:
    """Exact deterministic primality by 6k+-1 wheel trial division."""
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    if value % 3 == 0:
        return value == 3
    divisor = 5
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
        if value % divisor == 0:
            return False
        divisor += 4
    return True


def _is_prime_casegen(value: int) -> bool:
    """Deterministic primality for corpus construction only: sympy's
    exact test below 2**64 when available, otherwise trial division."""
    if _SYMPY and value < 1 << 64:
        return bool(_sympy_isprime(value))
    return _is_prime_trial(value)


def _next_prime(value: int) -> int:
    if _SYMPY:
        return int(_sympy_nextprime(value))
    candidate = value + 2 if value % 2 == 0 else value + 1
    if candidate % 2 == 0:
        candidate += 1
    while not _is_prime_trial(candidate):
        candidate += 2
    return candidate


def detect_features(n: int) -> dict:
    """Runtime-detectable features an honest router may use."""
    bits = max(2, n.bit_length())
    bit8 = ((bits + 7) // 8) * 8
    power = False
    for k in range(2, bits + 1):
        if arms._integer_kth_root(n, k) is not None:
            power = True
            break
    s = math.isqrt(n)
    if s * s < n:
        s += 1
    delta = s * s - n
    root = math.isqrt(delta)
    fermat = delta > 0 and root * root == delta and delta <= max(1, n >> 24)
    return {"bit8": bit8, "power": power, "fermat": fermat}


def bucket_key(features: dict) -> str:
    return f"{features['bit8']}|p{1 if features['power'] else 0}|f{1 if features['fermat'] else 0}"


def _fermat_case(rng: random.Random, bits_a: int, bits_b: int) -> int:
    """n = a^2 - b^2 with prime a-b and a+b (a odd prime, b a multiple
    of 6): for odd a and even b exactly one of a+-b is divisible by 3
    unless 3 | b, so b = 6k keeps both factors semiprime-grade while b
    stays tiny and known."""
    for _attempt in range(4096):
        a = _next_prime(rng.randrange(1 << (bits_a - 1), 1 << bits_a))
        b = 6 * rng.randrange(1, 1 << (bits_b - 2))
        if b < a and _is_prime_casegen(a - b) and _is_prime_casegen(a + b):
            return a * a - b * b
    raise RuntimeError("fermat case generation failed after 4096 attempts")


def study_cases(count: int = 32, seed: int = 0):
    """Deterministic composite corpus: (n, construction label).

    Generation stops as soon as `count` cases exist, so a small study
    never pays for the larger corpus. Case factors use deterministic
    primality (sympy below 2**64, trial division otherwise); arm outputs
    are always verified by exact division, never by the generator.
    """
    rng = random.Random(seed)
    cases: list[tuple[int, str]] = []
    # (1) products of medium primes: rho/trial territory (gcd strip misses them)
    pools = ([29, 31, 37, 41], [43, 47, 53, 59], [61, 67, 71, 73], [29, 53, 79, 97],
             [101, 103, 107, 109], [127, 131, 137, 139])
    for pool in pools:
        n = 1
        for p in pool:
            n *= p
        cases.append((n, "small_factors"))
        if len(cases) >= count:
            return cases[:count]
    # (2) exact powers: the shared pre-step should win instantly
    for base in (6, 10, 14, 30):
        cases.append((base ** 7, "perfect_power"))
        if len(cases) >= count:
            return cases[:count]
    # (3) Fermat-close semiprimes (a-b, a+b prime, b small enough for the
    # 64-probe Fermat arm, plus one larger-b contrast it must abstain on)
    for bits_a, bits_b in ((20, 5), (24, 5), (28, 5), (40, 16)):
        cases.append((_fermat_case(rng, bits_a, bits_b), "fermat_close"))
        if len(cases) >= count:
            return cases[:count]
    # (4) p-1 with a single large prime in stage-2 range
    for q_bits in (14, 17, 20):
        small = 2 * 3 * 5 * 7 * 11 * 13
        q = _next_prime(rng.randrange(1 << (q_bits - 1), 1 << q_bits))
        p = small * q + 1
        while not _is_prime_casegen(p):
            q = _next_prime(q)
            p = small * q + 1
        r = _next_prime(rng.randrange(1 << (q_bits + 3), 1 << (q_bits + 4)))
        cases.append((p * r, "pminus1_large_prime"))
        if len(cases) >= count:
            return cases[:count]
    # (5) p+1 smooth: p+1 = 2 * 3 * 5 * 7 * 11 * 13 * q
    for q_bits in (14, 17, 20):
        small = 2 * 3 * 5 * 7 * 11 * 13
        q = _next_prime(rng.randrange(1 << (q_bits - 1), 1 << q_bits))
        p = small * q - 1
        while not _is_prime_casegen(p):
            q = _next_prime(q)
            p = small * q - 1
        r = _next_prime(rng.randrange(1 << (q_bits + 3), 1 << (q_bits + 4)))
        cases.append((p * r, "pplus1_smooth"))
        if len(cases) >= count:
            return cases[:count]
    # (6) generic semiprimes across sizes
    for bits in (16, 24, 32, 40, 48, 56, 64):
        half = bits // 2
        p = _next_prime(rng.randrange(1 << (half - 1), 1 << half))
        q = _next_prime(rng.randrange(1 << (bits - half - 1), 1 << (bits - half)))
        cases.append((p * q, "semiprime"))
        if len(cases) >= count:
            return cases[:count]
    # (7) 64-bit semiprimes where mpqs/siqs/squfof/ecm compete
    cases.append((_next_prime(rng.randrange(1 << 31, 1 << 32)) *
                  _next_prime(rng.randrange(1 << 31, 1 << 32)), "semiprime"))
    return cases[:count]


def _study_case(args):
    """Picklable one-case study worker: all fifteen dispatches for one n."""
    n, label, max_evaluations, timeout_ms = args
    from . import arms
    features = detect_features(n)
    key = bucket_key(features)
    job = {"kind": "integer_factorization", "problem": {"n": n},
           "budget": {"max_evaluations": max_evaluations, "timeout_ms": timeout_ms},
           "verify": "independent_prime_product"}
    attempts = []
    for strategy in STUDY_STRATEGIES:
        receipt = arms.dispatch(job, strategy=strategy, compare_baseline=False)
        cost = receipt.get("cost", {})
        attempts.append({"strategy": strategy, "status": receipt["status"],
                         "evaluations": cost.get("evaluations"),
                         "elapsed_ms": cost.get("elapsed_ms")})
    verified = [a for a in attempts if a["status"] == "verified"]
    winner = min(verified, key=lambda a: a["evaluations"]) if verified else None
    return {"n": n, "label": label, "bucket": key, "features": features,
            "attempts": attempts, "winner": winner["strategy"] if winner else None,
            "winner_evaluations": winner["evaluations"] if winner else None}


def run_study(cases: int = 32, seed: int = 0, max_evaluations: int = 4_000_000,
              timeout_ms: int = 60_000, output: str | None = None,
              workers: int = 1) -> dict:
    """Dispatch every strategy on every case; attribute verified wins."""
    if type(cases) is not int or not 1 <= cases <= 128:
        raise ValueError("cases must be from 1 through 128")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= arms.MAX_EVALUATIONS:
        raise ValueError("max_evaluations out of range")
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= arms.MAX_TIMEOUT_MS:
        raise ValueError("timeout_ms out of range")
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("workers must be from 1 through 32")
    started = time.perf_counter()
    corpus = study_cases(cases, seed)
    tasks = [(n, label, max_evaluations, timeout_ms) for n, label in corpus]
    rows = None
    if workers > 1 and len(tasks) >= 2:
        import concurrent.futures
        try:
            from .organism import _pool_initializer
            with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(workers, len(tasks)),
                    initializer=_pool_initializer, initargs=(arms._RECEIPT_KEY,)) as pool:
                rows = list(pool.map(_study_case, tasks))
        except (concurrent.futures.process.BrokenProcessPool, OSError,
                RuntimeError, ValueError, ImportError):
            rows = None  # confined runtime: identical serial fallback
    if rows is None:
        rows = [_study_case(task) for task in tasks]
    report = summarize(rows)
    report["study"] = {"version": VERSION, "arm_version": arms.VERSION,
                        "cases": len(rows), "seed": seed,
                        "max_evaluations": max_evaluations, "timeout_ms": timeout_ms,
                        "elapsed_ms": (time.perf_counter() - started) * 1000}
    if output:
        Path(output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["written_to"] = str(Path(output).resolve())
    return report


def summarize(rows: list) -> dict:
    """Per-bucket winners and per-strategy contribution from study rows."""
    buckets: dict = {}
    totals: dict = {}
    for row in rows:
        bucket = buckets.setdefault(row["bucket"], {"cases": 0, "wins": {}})
        bucket["cases"] += 1
        winner = row["winner"]
        if winner:
            entry = bucket["wins"].setdefault(winner, {"wins": 0, "evals": []})
            entry["wins"] += 1
            entry["evals"].append(row["winner_evaluations"])
        for attempt in row["attempts"]:
            stat = totals.setdefault(attempt["strategy"], {"runs": 0, "wins": 0,
                                    "winning_evals": [], "exhausted": 0})
            stat["runs"] += 1
            if attempt["status"] == "budget_exhausted":
                stat["exhausted"] += 1
            if attempt["strategy"] == winner:
                stat["wins"] += 1
                stat["winning_evals"].append(row["winner_evaluations"])
    bucket_table = {}
    for key, bucket in buckets.items():
        wins = {name: {"wins": v["wins"],
                       "avg_winning_evaluations": round(sum(v["evals"]) / len(v["evals"]), 1)}
                for name, v in bucket["wins"].items()}
        bucket_table[key] = {"cases": bucket["cases"], "winners": wins,
                             "prior": (max(wins.items(), key=lambda kv: kv[1]["wins"])[0]
                                        if wins else None)}
    contribution = {}
    for name, stat in totals.items():
        contribution[name] = {"runs": stat["runs"], "wins": stat["wins"],
                              "win_share": round(stat["wins"] / stat["runs"], 4),
                              "avg_winning_evaluations":
                              round(sum(stat["winning_evals"]) / len(stat["winning_evals"]), 1)
                              if stat["winning_evals"] else None,
                              "budget_exhausted_runs": stat["exhausted"]}
    return {"buckets": bucket_table, "contribution": contribution, "rows": rows}


def load_priors(path: str) -> dict:
    """Bucket -> winning strategy map from a saved study report."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("study", {}).get("version") != VERSION:
        raise ValueError("unsupported study report version")
    return {key: value["prior"] for key, value in report.get("buckets", {}).items()
            if value.get("prior")}