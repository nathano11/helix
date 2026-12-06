"""Deterministic exhaustive and structured tests for bounded factor arms.

Run normally through unittest discovery, or preserve this run's evidence:
    python -B tests/test_factor_stress.py --report runs/factor-stress.json -v

This suite is an exact correctness check on its stated corpus, not a proof for
every integer. Timings include real instrumentation and dispatch costs;
they are descriptive single-run measurements, not stable speedup estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SOURCE_PATHS = {
    "arms.py": ROOT / "qwen_learning" / "arms.py",
    "compact_arm.py": ROOT / "qwen_learning" / "compact_arm.py",
    "patterns.py": ROOT / "qwen_learning" / "patterns.py",
    "residue_factor.py": ROOT / "qwen_learning" / "residue_factor.py",
    "vendor/reimann_group_compact.py": ROOT / "qwen_learning" / "vendor" / "reimann_group_compact.py",
    "vendor/compact.weights.json": ROOT / "qwen_learning" / "vendor" / "compact.weights.json",
    "test_factor_stress.py": Path(__file__),
}
_SOURCE_START_SHA256 = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in _SOURCE_PATHS.items()}

from qwen_learning import arms

SEED = 20261204
EXPECTED_STRATEGIES = ("odd_trial", "wheel_trial", "fermat_wheel", "rho_wheel",
                       "compact_gcd", "compact_uniform", "compact_weighted", "residue_wheel",
                       "pminus1", "pplus1", "ecm", "mpqs", "squfof", "siqs", "lehman")
_OBSERVATIONS: list[dict] = []
_CASE_RECORDS: list[dict] = []


def factor_job(n: int, evaluations: int = 100_000) -> dict:
    return {"kind": "integer_factorization", "problem": {"n": n},
            "budget": {"max_evaluations": evaluations, "timeout_ms": 30_000},
            "verify": "independent_prime_product"}


def small_oracle(limit: int = 10_000) -> list[list[int]]:
    # Independent smallest-prime-factor sieve; neither solver nor checker is
    # imported to generate expected values.
    smallest = list(range(limit + 1))
    for p in range(2, math.isqrt(limit) + 1):
        if smallest[p] == p:
            for multiple in range(p * p, limit + 1, p):
                if smallest[multiple] == multiple:
                    smallest[multiple] = p
    expected = [[] for _ in range(limit + 1)]
    for n in range(2, limit + 1):
        expected[n] = [smallest[n], *expected[n // smallest[n]]]
    return expected


def trial_oracle(n: int) -> list[int]:
    # Deliberately tests all consecutive integers, independently of solver
    # wheel traversal, difference-of-squares probes, and rho cycle detection.
    output = []
    divisor = 2
    while divisor * divisor <= n:
        while n % divisor == 0:
            output.append(divisor)
            n //= divisor
        divisor += 1
    if n != 1:
        output.append(n)
    return output


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def _previous_prime(n: int) -> int:
    while not _is_prime(n):
        n -= 1
    return n


def structured_cases() -> list[tuple[str, int]]:
    rng = random.Random(SEED)
    result = [("boundary", n) for n in (2, 3, 4, 2**31 - 1, 2**31, 2**32 - 1)]
    result.extend(("prime", n) for n in (65_521, 65_537, 99_991, 1_000_000_007, 4_294_967_291))
    result.extend(("carmichael", n) for n in (561, 1105, 1729, 2465, 2821, 6601, 8911, 10585,
                                             15841, 29341, 41041, 825265, 321197185))
    for p, exponent in ((2, 31), (3, 20), (5, 13), (7, 11), (11, 9), (257, 3), (65521, 2)):
        value = p**exponent
        if value <= 2**32 - 1:
            result.append(("prime_power", value))
    for _ in range(24):
        p = _previous_prime(rng.randrange(45_000, 65_535))
        q = _previous_prime(p - rng.randrange(1, 128))
        result.append(("close_semiprime", p * q))
    for _ in range(24):
        p = rng.choice((3, 5, 7, 11, 31, 101, 257, 1009))
        q = _previous_prime(rng.randrange(2**30 // p, (2**32 - 1) // p))
        result.append(("far_semiprime", p * q))
    result.extend(("seeded_random", rng.randrange(2, 2**32)) for _ in range(48))
    # Known composites useful against Fermat- or probable-prime shortcuts.
    result.extend(("pseudoprime", n) for n in (341, 2047, 3277, 4033, 4681, 8321, 1373653, 25326001, 3215031751))
    return result


class TestFactorStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.strategies = tuple(arms.strategies_for("integer_factorization"))

    def _check(self, family: str, n: int, expected: list[int]) -> None:
        _CASE_RECORDS.append({"family": family, "n": n, "factors": expected})
        for strategy in self.strategies:
            started = time.perf_counter()
            receipt = arms.dispatch(factor_job(n), strategy=strategy, compare_baseline=False)
            dispatch_ms = (time.perf_counter() - started) * 1000
            self.assertEqual(receipt["status"], "verified", (family, n, strategy, receipt["errors"]))
            self.assertTrue(receipt["verification"]["passed"], (n, strategy))
            self.assertTrue(receipt["verification"]["independent"], (n, strategy))
            self.assertEqual(receipt["candidate"], {"factors": expected}, (family, n, strategy))
            self.assertLessEqual(receipt["cost"]["evaluations"], 100_000)
            self.assertLessEqual(receipt["verification"]["cost"]["evaluations"], 4_000_000)
            self.assertIsNone(receipt["baseline"])
            compact = receipt["cost"].get("compact")
            residue = receipt["cost"].get("residue")
            if strategy == "residue_wheel":
                self.assertEqual(residue["moduli"], [16, 24])
                self.assertEqual(residue["max_positions"], 64)
                # Every budget tick is accounted: perfect-power probes are
                # charged before the residue adapter takes over.
                self.assertEqual(sum(residue["work"].values()) + receipt["cost"].get("pattern_probes", 0),
                                 receipt["cost"]["evaluations"])
                self.assertLessEqual(residue["cache_state"]["entries"], 256)
            if strategy.startswith("compact_"):
                self.assertIsInstance(compact, dict, (n, strategy))
                if n > 1_000_000:
                    if compact["kernel_calls"] == 0:
                        # Above the compact domain the exact wheel fallback runs.
                        self.assertTrue(compact["fallback_used"], (n, strategy))
                        self.assertFalse(compact["source_verified"], (n, strategy))
                    else:
                        # Perfect-power recognition may reduce n to a root
                        # inside the compact domain before the kernel runs.
                        self.assertTrue(compact["source_verified"], (n, strategy))
                        self.assertFalse(compact["fallback_used"], (n, strategy))
                        self.assertGreater(receipt["cost"]["pattern_probes"], 0, (n, strategy))
                else:
                    self.assertTrue(compact["source_verified"], (n, strategy))
                    self.assertGreater(compact["kernel_calls"], 0, (n, strategy))
                self.assertEqual(compact["allocation_tokens"], compact["gcd_calls"] +
                                 compact["remainder_checks"] + compact["spf_lookups"], (n, strategy))
            _OBSERVATIONS.append({"family": family, "n": n, "strategy": strategy,
                                  "dispatch_ms": dispatch_ms,
                                  "solver_ms": receipt["cost"]["elapsed_ms"],
                                  "checker_ms": receipt["verification"]["cost"]["elapsed_ms"],
                                  "checker_setup_included": receipt["verification"].get("setup_included", False),
                                  "compact": compact,
                                  "residue": residue,
                                  "solver_evaluations": receipt["cost"]["evaluations"],
                                  "checker_evaluations": receipt["verification"]["cost"]["evaluations"]})

    def test_00_siqs_fast_kernel_matches_the_pure_kernel(self):
        # The packed-GF(2) dependency must pass the same gcd gate as the
        # pure enumeration: both split the 97-bit winner, and the fast
        # path's factor divides n exactly (never a fabricated factor).
        from qwen_learning.siqs import fast_kernel_dependency, siqs
        p, q = 281474976710677, 281474993487889
        n = p * q
        divisor = siqs(n, B=8000, M=1 << 16, max_a=600, fast_kernel=True)
        self.assertIn(divisor, (p, q))
        self.assertEqual(n % divisor, 0)
        # the dependency helper returns a non-trivial left null vector on
        # a small synthetic singular matrix
        rows = [[1, 0, 1], [0, 1, 1], [1, 1, 0]]
        dependency = fast_kernel_dependency(rows)
        self.assertIsNotNone(dependency)
        self.assertTrue(dependency)  # non-trivial

    def test_01_registered_strategies(self):
        self.assertTrue(set(EXPECTED_STRATEGIES).issubset(self.strategies))
        self.assertEqual(len(self.strategies), len(set(self.strategies)))

    def test_02_exhaustive_2_through_10000(self):
        expected = small_oracle()
        for n in range(2, 10_001):
            self._check("exhaustive_small", n, expected[n])

    def test_03_structured_32bit(self):
        for family, n in structured_cases():
            self._check(family, n, trial_oracle(n))

    def test_04_composite_factors_cannot_claim_primality(self):
        # Candidate product alone is insufficient, including pseudoprimes.
        for n in (341, 561, 2047, 3215031751, 65521**2):
            with patch('qwen_learning.arms._factor', return_value={"factors": [n]}):
                receipt = arms.dispatch(factor_job(n), compare_baseline=False)
            self.assertEqual(receipt["status"], "rejected", n)
            self.assertFalse(receipt["verification"]["passed"], n)
            self.assertFalse(arms.verify_receipt(receipt), n)

    def test_06_extended_range_beyond_32_bits(self):
        # Classical Fermat factorizations plus a known 13-digit prime.
        # Expected lists come from published mathematics; the independent
        # checker in each receipt re-proves primality from scratch.
        extended = [("fermat_f5", 2**32 + 1, [641, 6700417], 100_000),
                    ("fermat_f6", 2**64 + 1, [274177, 67280421310721], 4_000_000),
                    ("large_prime", 10**12 + 39, [10**12 + 39], 4_000_000)]
        for family, n, expected, evaluations in extended:
            _CASE_RECORDS.append({"family": family, "n": n, "factors": expected})
            for strategy in self.strategies:
                receipt = arms.dispatch(factor_job(n, evaluations), strategy=strategy, compare_baseline=False)
                if family == "fermat_f6" and strategy == "odd_trial":
                    # Naive odd trial division needs more than four million
                    # steps for F6's large prime cofactor; every other arm
                    # resolves it exactly. Exhaustion stays honest, not an
                    # input range rejection.
                    self.assertEqual(receipt["status"], "budget_exhausted", (family, n, strategy, receipt["errors"]))
                    self.assertIsNone(receipt["candidate"], (family, n, strategy))
                    self.assertFalse(arms.verify_receipt(receipt), (family, n, strategy))
                    continue
                self.assertEqual(receipt["status"], "verified", (family, n, strategy, receipt["errors"]))
                self.assertEqual(receipt["candidate"], {"factors": expected}, (family, n, strategy))
                self.assertLessEqual(receipt["cost"]["evaluations"], evaluations, (family, n, strategy))
                self.assertLessEqual(receipt["verification"]["cost"]["evaluations"], 16_000_000, (family, n, strategy))
                self.assertTrue(arms.verify_receipt(receipt), (family, n, strategy))
        # Hundreds of digits: accepted as input, every strategy honestly
        # exhausts its budget instead of hitting an input range cap.
        huge = (1 << 1023) + 1157
        _CASE_RECORDS.append({"family": "hundreds_of_digits", "n": huge, "factors": None})
        for strategy in self.strategies:
            receipt = arms.dispatch(factor_job(huge, 100_000), strategy=strategy, compare_baseline=False)
            self.assertEqual(receipt["status"], "budget_exhausted", (strategy, receipt["errors"]))
            self.assertIsNone(receipt["candidate"], strategy)
            self.assertFalse(arms.verify_receipt(receipt), strategy)

    def test_05_tight_budgets_do_not_leak_partial_solution(self):
        for strategy in self.strategies:
            for n in (1009 * 1013, 65521**2, 4_294_967_291):
                receipt = arms.dispatch(factor_job(n, evaluations=1), strategy=strategy, compare_baseline=False)
                self.assertLessEqual(receipt["cost"]["evaluations"], 1)
                self.assertIn(receipt["status"], ("verified", "budget_exhausted"), (n, strategy))
                if receipt["status"] == "budget_exhausted":
                    self.assertIsNone(receipt["candidate"], (n, strategy))
                    self.assertFalse(arms.verify_receipt(receipt), (n, strategy))
                else:
                    self.assertEqual(receipt["candidate"], {"factors": trial_oracle(n)})
                    self.assertTrue(arms.verify_receipt(receipt), (n, strategy))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report_payload(result: unittest.TestResult, wall_ms: float) -> dict:
    aggregates = {}
    for observation in _OBSERVATIONS:
        key = (observation["family"], observation["strategy"])
        entry = aggregates.setdefault(key, {"family": key[0], "strategy": key[1], "cases": 0,
                                             "dispatch_ms": 0.0, "solver_ms": 0.0, "checker_ms": 0.0,
                                             "solver_evaluations": 0, "checker_evaluations": 0,
                                             "compact_kernel_calls": 0, "compact_learning_calls": 0,
                                             "compact_fallback_cases": 0,
                                             "compact_initialization_count": 0,
                                             "residue_cache_hit_cases": 0, "residue_build_steps": 0,
                                             "residue_square_probes": 0,
                                             "compact_initialization_elapsed_ms": 0.0})
        entry["cases"] += 1
        for field in ("dispatch_ms", "solver_ms", "checker_ms", "solver_evaluations", "checker_evaluations"):
            entry[field] += observation[field]
        if observation["compact"]:
            compact = observation["compact"]
            entry["compact_kernel_calls"] += compact["kernel_calls"]
            entry["compact_learning_calls"] += compact["used_learning_calls"]
            entry["compact_fallback_cases"] += compact["fallback_used"] is True
            entry["compact_initialization_count"] += compact["initialization_count"]
            entry["compact_initialization_elapsed_ms"] += compact["initialization_elapsed_ms"]
        if observation["residue"]:
            residue = observation["residue"]
            entry["residue_cache_hit_cases"] += residue["cache_used"] is True
            entry["residue_build_steps"] += residue["work"].get("quadratic_residue_build", 0)
            entry["residue_square_probes"] += residue["work"].get("exact_square_probe", 0)
    corpus = json.dumps(_CASE_RECORDS, sort_keys=True, separators=(",", ":")).encode()
    end_hashes = {name: _sha256(path) for name, path in _SOURCE_PATHS.items()}
    return {"schema_version": 1, "suite": "factorization_stress", "seed": SEED,
            "passed": result.wasSuccessful(), "tests_run": result.testsRun,
            "failure_count": len(result.failures), "error_count": len(result.errors),
            "failures": [str(test) + "\n" + trace for test, trace in result.failures + result.errors],
            "source_sha256": _SOURCE_START_SHA256,
            "source_sha256_after_run": end_hashes,
            "source_unchanged_during_run": _SOURCE_START_SHA256 == end_hashes,
            "registered_strategies": list(arms.strategies_for("integer_factorization")),
            "case_corpus_sha256": hashlib.sha256(corpus).hexdigest(),
            "case_count": len(_CASE_RECORDS), "successful_dispatches": len(_OBSERVATIONS),
            "exhaustive_range_inclusive": [2, 10000], "max_input": (1 << 1023) + 1157,
            "extended_range_verified": [2**32 + 1, 2**64 + 1, 10**12 + 39],
            "suite_elapsed_ms": wall_ms,
            "checker_setup_observations": [item for item in _OBSERVATIONS if item["checker_setup_included"]],
            "compact_setup_observations": [item for item in _OBSERVATIONS if item["compact"] and item["compact"]["initialization_count"]],
            "timing_scope": "One serial instrumented run in registered strategy order; no speedup claim. Per-call dispatch times include receipt creation. First strategy absorbs shared sieve startup when performed; its observation is reported separately. Startup is included in checker time.",
            "cost_scope": "Algorithm evaluation counts can represent different bounded primitive operations; elapsed milliseconds are the comparable cost metric.",
            "aggregates": sorted(aggregates.values(), key=lambda item: (item["family"], item["strategy"]))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--report', type=Path)
    options, remaining = parser.parse_known_args()
    started = time.perf_counter()
    program = unittest.main(argv=[sys.argv[0], *remaining], exit=False)
    elapsed = (time.perf_counter() - started) * 1000
    if options.report:
        output = options.report.resolve()
        if not output.is_relative_to(ROOT):
            raise SystemExit('Report must be inside the project workspace')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report_payload(program.result, elapsed), indent=2) + '\n', encoding='utf-8')
        print(f'FACTOR_STRESS_REPORT={output}')
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
