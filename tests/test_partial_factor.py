"""The partial_factor shortcut kind: Coppersmith with exact verification."""
import unittest

from sympy import nextprime

from qwen_learning.arms import dispatch, verify_receipt


class PartialFactorTests(unittest.TestCase):
    def test_guess_within_quarter_root_recovers_factor(self):
        p = nextprime(1 << 40)
        q = nextprime((1 << 40) + (1 << 30))
        n = p * q
        job = {"kind": "partial_factor",
               "problem": {"n": n, "p_guess": p - 12345},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 120_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="coppersmith", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"]["factors"], sorted([p, q]))
        self.assertTrue(verify_receipt(receipt))

    def test_wrong_guess_is_rejected_not_fabricated(self):
        p = nextprime(1 << 40)
        q = nextprime((1 << 40) + (1 << 30))
        n = p * q
        # a guess far from any factor (parity mismatch ensures no factor
        # within the quarter-root window)
        job = {"kind": "partial_factor",
               "problem": {"n": n, "p_guess": n // 3},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 120_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="coppersmith", compare_baseline=False)
        self.assertEqual(receipt["status"], "rejected")
        self.assertTrue(receipt["errors"])

    def test_guess_must_stay_below_n(self):
        job = {"kind": "partial_factor",
               "problem": {"n": 10007 * 10009, "p_guess": 10007 * 10009 + 1},
               "budget": {"max_evaluations": 100_000, "timeout_ms": 10_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="coppersmith", compare_baseline=False)
        self.assertEqual(receipt["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
