import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning import compact_arm as c


class Exhausted(RuntimeError):
    pass


class Budget:
    def __init__(self, maximum=10000):
        self.maximum, self.evaluations = maximum, 0
        self.expired = False

    def check(self):
        if self.expired:
            raise Exhausted("deadline")

    def tick(self):
        if self.evaluations >= self.maximum:
            raise Exhausted("work cap")
        self.check()
        self.evaluations += 1


def oracle(n):
    result = []
    divisor = 2
    while divisor * divisor <= n:
        while n % divisor == 0:
            result.append(divisor)
            n //= divisor
        divisor += 1
    if n > 1:
        result.append(n)
    return result


def fallback(n, budget):
    budget.tick()
    return oracle(n)


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.module = patch.object(c, "_MODULE", None)
        self.weights = patch.object(c, "_WEIGHT_BYTES", None)
        self.cache = patch.object(c, "_COMPILED", {})
        self.module.start()
        self.weights.start()
        self.cache.start()
        self.addCleanup(self.module.stop)
        self.addCleanup(self.weights.stop)
        self.addCleanup(self.cache.stop)

    def test_exact_frozen_source_and_weight_bytes(self):
        self.assertEqual(hashlib.sha256(c._SOURCE_PATH.read_bytes()).hexdigest(), c.SOURCE_SHA256)
        self.assertEqual(hashlib.sha256(c._WEIGHTS_PATH.read_bytes()).hexdigest(), c.WEIGHTS_SHA256)
        self.assertEqual(c._WEIGHTS_PATH.stat().st_size, 915)

    def test_complete_factorizations_against_independent_oracle(self):
        # Mechanics/correctness coverage only; not a replay of historical timing cases.
        values = list(range(2, 257)) + [3**12, 2**19, 991**2, 997 * 991, 999983, 1_000_000]
        for mode in ("gcd_scan", "uniform", "weighted"):
            for n in values:
                with self.subTest(mode=mode, n=n):
                    budget = Budget()
                    self.assertEqual(c.factor_compact(n, mode, budget, fallback), {"factors": oracle(n)})
                    self.assertEqual(budget.evaluations, budget.compact["allocation_tokens"])
                    self.assertEqual(budget.evaluations, sum(budget.compact[key] for key in ("gcd_calls", "remainder_checks", "spf_lookups")))
                    self.assertFalse(budget.compact["fallback_used"])

    def test_first_compilation_separate_cached_objects_immutable(self):
        for mode in ("gcd_scan", "uniform", "weighted"):
            first, second = Budget(), Budget()
            c.factor_compact(77, mode, first, fallback)
            compiled = c._COMPILED[mode]
            c.factor_compact(121, mode, second, fallback)
            self.assertIs(c._COMPILED[mode], compiled)
            self.assertEqual(first.compact["initialization_count"], 1)
            self.assertGreater(first.compact["initialization_elapsed_ms"], 0)
            self.assertGreater(first.compact["compile_work"]["product_muls"], 0)
            self.assertEqual(second.compact["initialization_count"], 0)
            self.assertEqual(second.compact["initialization_elapsed_ms"], 0)
            self.assertEqual(second.compact["compile_work"], {})
            with self.assertRaises(AttributeError):
                compiled.mode = "weighted"
            if mode in ("uniform", "weighted"):
                self.assertEqual(first.compact["compile_work"]["spf_table_bytes"], 2002)
                self.assertEqual(first.compact["compile_work"]["node_count"], 335)

    def test_tampered_source_and_weights_rejected_before_import(self):
        for target in ("_SOURCE_PATH", "_WEIGHTS_PATH"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "corrupt"
                path.write_bytes(getattr(c, target).read_bytes() + b" ")
                with patch.object(c, target, path), self.assertRaisesRegex(ValueError, "identity mismatch"):
                    c.factor_compact(77, "weighted", Budget(), fallback)
                self.assertIsNone(c._MODULE)
                self.assertFalse(c._COMPILED)

    def test_no_budget_does_not_compile(self):
        with self.assertRaises(Exhausted):
            c.factor_compact(2, "uniform", Budget(0), fallback)
        self.assertIsNone(c._MODULE)
        self.assertFalse(c._COMPILED)

    def test_budget_work_cap_and_remaining_allocation_passed_to_kernel(self):
        warm = Budget()
        c.factor_compact(77, "weighted", warm, fallback)
        module = c._MODULE
        original = module.find_factor
        limits = []
        def tracked(n, **kwargs):
            limits.append(kwargs["max_checks"])
            return original(n, **kwargs)
        with patch.object(module, "find_factor", side_effect=tracked):
            budget = Budget(1)
            self.assertEqual(c.factor_compact(997, "weighted", budget, fallback), {"factors": [997]})
            self.assertEqual(limits, [1])
            limits.clear()
            c.factor_compact(999983, "weighted", Budget(10000), fallback)
            self.assertEqual(limits, [168])
            budget = Budget(2)
            with self.assertRaises(Exhausted):
                c.factor_compact(30, "weighted", budget, fallback)
            self.assertEqual(budget.evaluations, 2)

    def test_post_kernel_timeout_retains_actual_performed_work(self):
        c.factor_compact(77, "uniform", Budget(), fallback)
        budget = Budget()
        original = c._MODULE.find_factor
        def expire_after(n, **kwargs):
            result = original(n, **kwargs)
            budget.expired = True
            return result
        with patch.object(c._MODULE, "find_factor", side_effect=expire_after), self.assertRaises(Exhausted):
            c.factor_compact(77, "uniform", budget, fallback)
        self.assertGreater(budget.evaluations, 0)
        self.assertEqual(budget.evaluations, budget.compact["allocation_tokens"])
        self.assertEqual(budget.compact["kernel_calls"], 1)

    def test_large_inputs_use_registered_fallback_without_compiling(self):
        budget = Budget()
        n = 1009 * 1013
        self.assertEqual(c.factor_compact(n, "compact_weighted", budget, fallback), {"factors": [1009, 1013]})
        self.assertTrue(budget.compact["fallback_used"])
        self.assertFalse(budget.compact["source_verified"])
        self.assertEqual(budget.compact["kernel_calls"], 0)
        self.assertIsNone(c._MODULE)

    def test_invalid_domains_modes_and_fallback_rejected(self):
        for n in (True, 1, -2, 3.5):
            with self.assertRaises(ValueError):
                c.factor_compact(n, "weighted", Budget(), fallback)
        with self.assertRaises(ValueError):
            c.factor_compact(77, "unregistered", Budget(), fallback)
        with self.assertRaises(ValueError):
            c.factor_compact(1_000_003, "weighted", Budget(), None)


if __name__ == "__main__":
    unittest.main()
