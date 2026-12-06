"""Constants study: measure candidate values for every sweepable tuning
constant, Fibonacci/golden-ratio candidates included, and report the
measured winners. A default only changes when a candidate wins with a
margin; the hash-pinned vendor constants are excluded by contract and
the golden-ratio hypothesis is tested here, never asserted.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from . import arms

VERSION = "constants-study-v1"


def _bench_cases() -> dict:
    """Deterministic corpora keyed by constant name."""
    from .contribution import _fermat_case, _next_prime, _is_prime_casegen
    rng = random.Random(20261205)
    cases = {}
    # fermat probes: close pairs whose gap exceeds several probe caps
    fermat = []
    for b in (40, 60, 80, 100, 120, 160, 200, 250):
        a = _next_prime(rng.randrange(1 << 23, 1 << 24))
        bb = 6 * ((b // 6) + 1)
        while not (_is_prime_casegen(a - bb) and _is_prime_casegen(a + bb)):
            a = _next_prime(a + 2)
        fermat.append(a * a - bb * bb)
    cases["fermat_probes"] = fermat
    # rho batch: three-prime composites in rho territory
    rho = []
    for _ in range(8):
        parts = [_next_prime(rng.randrange(1 << 14, 1 << 15)) for _ in range(3)]
        rho.append(parts[0] * parts[1] * parts[2])
    cases["rho_batch"] = rho
    # p-1 stage-2 window: p-1 = 30030 * q with q ~ 2^17 in (B1, B2]
    small = 2 * 3 * 5 * 7 * 11 * 13
    q = _next_prime(1 << 17)
    p = small * q + 1
    while not _is_prime_casegen(p):
        q = _next_prime(q + 2)
        p = small * q + 1
    r = _next_prime(rng.randrange(1 << 16, 1 << 17))
    cases["pminus1_batch"] = [p * r]
    # p-1 stage-1 divisor: generic semiprimes where B1 depth trades off
    semis = []
    for bits in (32, 40, 48, 56, 60, 64):
        half = bits // 2
        left = _next_prime(rng.randrange(1 << (half - 1), 1 << half))
        right = _next_prime(rng.randrange(1 << (bits - half - 1), 1 << (bits - half)))
        semis.append(left * right)
    cases["pminus1_b1_divisor"] = semis
    # ecm curve count: an 80-bit case inside ecm's engagement band
    cases["ecm_max_curves"] = [_fermat_case(rng, 40, 16)]
    cases["ecm_b1_divisor"] = cases["ecm_max_curves"]
    # siqs top-band B: the 128-bit receipt winner measures the top band
    cases["siqs_top_b"] = [18446744073709551557 * 18374686479671623681]
    cases["ecm_sigma_start"] = cases["ecm_max_curves"]
    # siqs threshold: the 97-bit receipt winner inside the siqs band
    cases["siqs_threshold"] = [281474976710677 * 281474993487889]
    cases["smoothness_scheduled"] = cases["siqs_threshold"]
    return cases


SWEEPS = (
    {"name": "fermat_probes", "strategy": "fermat_wheel",
     "constant": "_FERMAT_PROBES", "candidates": (64, 89, 144, 233),
     "budget": 200_000, "timeout_ms": 20_000},
    {"name": "rho_batch", "strategy": "rho_wheel",
     "constant": "_RHO_BATCH", "candidates": (64, 128, 233, 377),
     "budget": 2_000_000, "timeout_ms": 30_000},
    {"name": "pminus1_batch", "strategy": "pminus1",
     "constant": "_PMINUS1_BATCH", "candidates": (128, 144, 233, 256, 512),
     "budget": 16_000_000, "timeout_ms": 240_000},
    {"name": "pminus1_b1_divisor", "strategy": "pminus1",
     "constant": "_PMINUS1_B1_DIVISOR", "candidates": (2, 4, 8),
     "budget": 2_000_000, "timeout_ms": 30_000},
    {"name": "ecm_max_curves", "strategy": "ecm",
     "constant": "_ECM_MAX_CURVES", "candidates": (5, 8, 13),
     "budget": 4_000_000, "timeout_ms": 90_000},
    {"name": "ecm_sigma_start", "strategy": "ecm",
     "constant": "_ECM_SIGMA_START", "candidates": (1, 6, 13),
     "budget": 4_000_000, "timeout_ms": 90_000},
    {"name": "siqs_threshold", "strategy": "siqs",
     "constant": "_SIQS_THRESHOLD", "candidates": (8.0, 10.0, 12.0),
     "budget": 16_000_000, "timeout_ms": 180_000},
    {"name": "smoothness_scheduled", "strategy": "siqs",
     "constant": "_SMOOTHNESS_SCHEDULED", "candidates": (False, True),
     "budget": 16_000_000, "timeout_ms": 180_000},
    {"name": "ecm_b1_divisor", "strategy": "ecm",
     "constant": "_ECM_B1_DIVISOR", "candidates": (8, 16, 32),
     "budget": 4_000_000, "timeout_ms": 90_000},
    {"name": "siqs_top_b", "strategy": "siqs",
     "constant": "_SIQS_TOP_B", "candidates": (16000, 20000, 24000),
     "budget": 16_000_000, "timeout_ms": 300_000},
)


def run_constants_study(output: str | None = None) -> dict:
    """Sweep every registered constant across its deterministic corpus."""
    started = time.perf_counter()
    cases = _bench_cases()
    report = {"version": VERSION, "arm_version": arms.VERSION, "constants": {}}
    for sweep in SWEEPS:
        name = sweep["name"]
        entries = {}
        default = getattr(arms, sweep["constant"])
        for candidate in sweep["candidates"]:
            setattr(arms, sweep["constant"], candidate)
            wins = 0
            winning_evals = []
            exhausted = 0
            total_evals = 0
            for n in cases[name]:
                job = {"kind": "integer_factorization", "problem": {"n": n},
                       "budget": {"max_evaluations": sweep["budget"],
                                  "timeout_ms": sweep["timeout_ms"]},
                       "verify": "independent_prime_product"}
                receipt = arms.dispatch(job, strategy=sweep["strategy"],
                                        compare_baseline=False)
                cost = receipt.get("cost", {})
                total_evals += cost.get("evaluations", 0)
                if receipt["status"] == "verified":
                    wins += 1
                    winning_evals.append(cost.get("evaluations", 0))
                elif receipt["status"] == "budget_exhausted":
                    exhausted += 1
            entries[candidate] = {"wins": wins, "exhausted": exhausted,
                                 "total_evaluations": total_evals,
                                 "winning_evaluations": winning_evals}
        setattr(arms, sweep["constant"], default)  # always restore
        best = max(sweep["candidates"],
                   key=lambda v: (entries[v]["wins"], -sum(entries[v]["winning_evaluations"])))
        report["constants"][name] = {"default": default, "candidates": entries,
                                     "measured_best": best}
    report["elapsed_ms"] = (time.perf_counter() - started) * 1000
    if output:
        Path(output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["written_to"] = str(Path(output).resolve())
    return report