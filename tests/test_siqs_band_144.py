"""One real frontier measurement: the 144-bit SIQS band must produce a
verified receipt with the exact factors. A few minutes on a desktop CPU;
this is the honest successor of the 136-bit frontier test."""
import unittest

from sympy import nextprime

from qwen_learning import arms


def _job(n):
    return {"kind": "integer_factorization", "problem": {"n": n},
            "budget": {"max_evaluations": 10_000_000, "timeout_ms": 600_000},
            "verify": "independent_prime_product"}


class SiqsBand144Tests(unittest.TestCase):
    def test_144_bit_semiprime_splits_with_verified_receipt(self):
        p = int(nextprime(3 * 2**70))
        q = int(nextprime(5 * 2**70))
        n = p * q
        self.assertEqual(n.bit_length(), 144, n.bit_length())
        receipt = arms.dispatch(_job(n), strategy="siqs", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt)
        self.assertEqual(sorted(receipt["candidate"]["factors"]), sorted([p, q]))
        verification = receipt["verification"]
        self.assertTrue(verification["passed"])
        self.assertTrue(verification["independent"])


if __name__ == "__main__":
    unittest.main()
