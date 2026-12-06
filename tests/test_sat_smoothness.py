"""The sat tool kind: bounded DPLL with independent clause verification,
and the smoothness scheduler's rho table."""
import unittest

from qwen_learning.arms import dispatch, verify_receipt
from qwen_learning.smoothness import (rho, scheduled_siqs_params,
                                      smooth_probability)

SAT_JOB = {"kind": "sat",
           "problem": {"n_vars": 3,
                       "clauses": [[1, 2], [-1, 3], [-2, -3], [1, -2]]},
           "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
           "verify": "independent_sat_check"}


class SatKindTests(unittest.TestCase):
    def test_sat_verified_assignments(self):
        receipt = dispatch(SAT_JOB, strategy="dpll", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        assignments = receipt["candidate"]["assignments"]
        self.assertTrue(assignments)
        self.assertTrue(receipt["candidate"]["complete"])
        self.assertTrue(verify_receipt(receipt))
        # (1,0,1) satisfies: [1,2] via 1; [-1,3] via 3; [-2,-3] via -2; [1,-2] via 1
        self.assertIn([1, 0, 1], assignments)

    def test_unsatisfiable_returns_no_assignments(self):
        job = {"kind": "sat",
               "problem": {"n_vars": 2, "clauses": [[1], [-1], [2], [-2]]},
               "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
               "verify": "independent_sat_check"}
        receipt = dispatch(job, strategy="dpll", compare_baseline=False)
        # No satisfying assignment exists; the solver honestly reports none.
        self.assertEqual(receipt["status"], "rejected")

    def test_multipath_strategy_matches_dpll(self):
        import importlib.util
        if importlib.util.find_spec("pycosat") is None:
            self.skipTest("pycosat unavailable; the multipath engine abstains honestly")
        receipt = dispatch(SAT_JOB, strategy="multipath", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertIn([1, 0, 1], receipt["candidate"]["assignments"])
        self.assertTrue(verify_receipt(receipt))
        dpll = dispatch(SAT_JOB, strategy="dpll", compare_baseline=False)
        self.assertEqual(receipt["candidate"]["assignments"],
                         dpll["candidate"]["assignments"])

    def test_bad_clause_rejected(self):
        job = {"kind": "sat",
               "problem": {"n_vars": 2, "clauses": [[1], [0]]},
               "budget": {"max_evaluations": 100_000, "timeout_ms": 10_000},
               "verify": "independent_sat_check"}
        receipt = dispatch(job, strategy="dpll", compare_baseline=False)
        self.assertEqual(receipt["status"], "rejected")


class SmoothnessTests(unittest.TestCase):
    def test_rho_matches_known_values(self):
        self.assertAlmostEqual(rho(1.0), 1.0)
        # The trapezoid table is a numerical approximation: 4 places.
        self.assertAlmostEqual(rho(2.0), 0.306853, places=4)
        self.assertAlmostEqual(rho(3.0), 0.048608, places=4)

    def test_smoothness_probability_monotone_in_B(self):
        self.assertGreater(smooth_probability(60, 4000),
                           smooth_probability(60, 2000))

    def test_scheduled_params_stay_in_band_caps(self):
        for bits in (97, 113, 121, 128):
            B, max_a, width = scheduled_siqs_params(bits)
            self.assertLessEqual(B, 24000)
            self.assertLessEqual(max_a, 2400)
            self.assertIn(width, (1 << 16, 1 << 17))


if __name__ == "__main__":
    unittest.main()
