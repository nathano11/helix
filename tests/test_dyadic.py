import itertools
import math
import unittest
from unittest.mock import patch

from qwen_learning.dyadic import (ALPHABET, DyadicPoint, crossover, decode, encode,
                                  lift, run_dyadic_factor, truncate)


class DyadicCodecTests(unittest.TestCase):
    def test_exhaustive_strands_through_depth_four(self):
        for depth in range(5):
            points = set()
            for letters in itertools.product(ALPHABET, repeat=depth):
                strand = "".join(letters)
                point = encode(strand)
                self.assertEqual(decode(point), strand)
                self.assertEqual(point.depth, depth)
                points.add((point.x, point.y))
                for letter in ALPHABET:
                    child = lift(point, letter)
                    self.assertEqual(truncate(child, depth), point)
                    self.assertEqual(decode(child), strand + letter)
            self.assertEqual(points, set(itertools.product(range(1 << depth), repeat=2)))

    def test_blueprint_gc_children_and_trailing_a(self):
        parent = encode("GC")
        self.assertEqual(parent, DyadicPoint(1, 2, 2))
        expected = {"A": (1, 2), "C": (1, 6), "G": (5, 2), "T": (5, 6)}
        for letter, (x, y) in expected.items():
            self.assertEqual(lift(parent, letter), DyadicPoint(x, y, 3))
        self.assertNotEqual(parent, encode("GCA"))
        self.assertEqual(decode(DyadicPoint(1, 2, 4)), "GCAA")
        self.assertEqual(decode(DyadicPoint(0, 0, 0)), "")

    def test_exhaustive_crossover_at_small_depth(self):
        strands = ["".join(chars) for chars in itertools.product(ALPHABET, repeat=3)]
        for low in strands:
            for high in strands:
                for cut in range(4):
                    self.assertEqual(decode(crossover(encode(low), encode(high), cut)), low[:cut] + high[cut:])

    def test_codec_invalid_inputs_fail(self):
        for strand in ("a", "AX", None, True, "A"*65):
            with self.subTest(strand=strand), self.assertRaises(ValueError):
                encode(strand)
        for point in ((True, 0, 1), (0, 0, True), (2, 0, 1), (0, -1, 1), (0, 0, -1)):
            with self.subTest(point=point), self.assertRaises(ValueError):
                DyadicPoint(*point)
        with self.assertRaises(ValueError):
            truncate(encode("GC"), 3)
        with self.assertRaises(ValueError):
            crossover(encode("G"), encode("GC"), 1)
        with self.assertRaises(ValueError):
            lift(encode("GC"), "AA")
        with self.assertRaises(ValueError):
            decode((1, 2, 2))


class DyadicFactorTests(unittest.TestCase):
    @staticmethod
    def oracle(n):
        return next((x for x in range(2, math.isqrt(n) + 1) if n % x == 0), None)

    def test_exhaustive_n_2_through_256_against_direct_oracle(self):
        for n in range(2, 257):
            result = run_dyadic_factor(n, timeout_ms=10000)
            divisor = self.oracle(n)
            with self.subTest(n=n):
                self.assertEqual(result["status"], "prime" if divisor is None else "factored")
                if divisor is None:
                    self.assertTrue(result["verification"]["exhaustive_completion"])
                    self.assertIsNone(result["pair"])
                else:
                    x, y = result["pair"]
                    self.assertTrue(2 <= x <= math.isqrt(n) and x <= y <= n//2)
                    self.assertEqual(x*y, n)
                self.assertLessEqual(result["trace"]["max_depth_reached"], n.bit_length())
                self.assertEqual(result["trace"]["evaluations"], result["trace"]["generated_children"] + 1)

    def test_every_child_permutation_keeps_exactness(self):
        for order in itertools.permutations(ALPHABET):
            for n in (2, 3, 9, 15, 49, 97, 143, 256):
                result = run_dyadic_factor(n, child_order=order, timeout_ms=10000)
                with self.subTest(order=order, n=n):
                    self.assertEqual(result["status"], "prime" if self.oracle(n) is None else "factored")
                    if result["pair"]:
                        self.assertEqual(math.prod(result["pair"]), n)

    def test_budget_exhaustion_never_claims_prime_and_rejected_nodes_are_charged(self):
        zero = run_dyadic_factor(15, max_evaluations=0)
        self.assertEqual(zero["status"], "budget_exhausted")
        self.assertEqual(zero["trace"]["evaluations"], 0)
        self.assertFalse(zero["verification"]["passed"])
        two = run_dyadic_factor(15, max_evaluations=2)
        self.assertEqual(two["status"], "budget_exhausted")
        self.assertEqual(two["trace"]["evaluations"], 2)
        self.assertEqual(two["trace"]["pruned_congruence"], 1)
        self.assertEqual(two["trace"]["generated_children"], 1)
        self.assertIsNone(two["pair"])
        self.assertFalse(two["verification"]["exhaustive_completion"])

    def test_timeout_is_bounded_and_does_not_create_prime_claim(self):
        now = [0.]
        def clock():
            now[0] += .0006
            return now[0]
        with patch("qwen_learning.dyadic.time.perf_counter", side_effect=clock):
            result = run_dyadic_factor(143, timeout_ms=1)
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["reason"], "timeout_ms reached")
        self.assertFalse(result["verification"]["passed"])
        self.assertIsNone(result["pair"])
        self.assertEqual(run_dyadic_factor(2, timeout_ms=0)["status"], "budget_exhausted")

    def test_prime_requires_the_last_exhaustive_node(self):
        complete = run_dyadic_factor(97)
        count = complete["trace"]["evaluations"]
        self.assertEqual(complete["status"], "prime")
        for budget in (1, count//2, count-1):
            result = run_dyadic_factor(97, max_evaluations=budget)
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertEqual(result["trace"]["evaluations"], budget)
            self.assertFalse(result["verification"]["exhaustive_completion"])
        self.assertEqual(run_dyadic_factor(97, max_evaluations=count)["status"], "prime")

    def test_boundary_inputs_and_large_small_examples(self):
        for n in (4093, 4095, 65521, 65535, 251*251):
            result = run_dyadic_factor(n, timeout_ms=10000)
            self.assertEqual(result["status"], "prime" if self.oracle(n) is None else "factored", (n, result))
            if result["pair"]:
                self.assertEqual(math.prod(result["pair"]), n)
        for n in (1, 0, -1, 65536, True, 3.0, "15", None):
            self.assertEqual(run_dyadic_factor(n)["status"], "rejected")
        for kwargs in ({"max_evaluations": True}, {"max_evaluations": -1}, {"max_evaluations": 1000001},
                       {"timeout_ms": True}, {"timeout_ms": float("nan")}, {"timeout_ms": float("inf")},
                       {"child_order": ("A", "C", "G")}, {"child_order": ("A", "C", "G", "G")},
                       {"child_order": lambda: ALPHABET}):
            self.assertEqual(run_dyadic_factor(15, **kwargs)["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
