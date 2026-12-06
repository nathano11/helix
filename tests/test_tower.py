"""The inverse-tower tool kind: bit-sliced Theorems A-H with independent
parity verification."""
import unittest

from qwen_learning.arms import (dispatch, registry_schema, strategies_for,
                                verify_receipt)
from qwen_learning.vendor.homonculus_tower import eval_parity_bit

N, S, U, V = 8, 100, 37, 63
OBS = [[j, eval_parity_bit(j, U, V, S)] for j in range(1, 16)]
JOB = {"kind": "inverse_tower",
       "problem": {"n": N, "target_sum": S, "observations": OBS},
       "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
       "verify": "independent_parity_check"}


class TowerKindTests(unittest.TestCase):
    def test_strategies_and_schema_registered(self):
        self.assertEqual(strategies_for("inverse_tower"),
                         ("bitsliced", "bitsliced_ooo"))
        schema = registry_schema()
        kinds = [entry["properties"]["kind"]["const"] for entry in schema["oneOf"]]
        self.assertIn("inverse_tower", kinds)

    def test_small_tower_verified_and_contains_answer(self):
        receipt = dispatch(JOB, strategy="bitsliced", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        pairs = [tuple(pair) for pair in receipt["candidate"]["pairs"]]
        self.assertIn((U, V), pairs)
        self.assertTrue(receipt["candidate"]["complete"])
        self.assertTrue(verify_receipt(receipt))

    def test_64_bit_tower_verified_in_milliseconds(self):
        u64, v64 = (1 << 63) | 0x123456789, (1 << 63) | 0x987654321
        s64 = (u64 + v64) & ((1 << 64) - 1)
        obs64 = [[1 << k, eval_parity_bit(1 << k, u64, v64, s64)]
                 for k in range(64)]
        job = {"kind": "inverse_tower",
               "problem": {"n": 64, "target_sum": s64, "observations": obs64},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 120_000},
               "verify": "independent_parity_check"}
        receipt = dispatch(job, strategy="bitsliced", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(len(receipt["candidate"]["pairs"]), 64)  # the cap
        self.assertTrue(verify_receipt(receipt))

    def test_out_of_order_strategy_verifies(self):
        from qwen_learning.vendor.homonculus_tower import eval_parity_bit
        u64, v64 = (1 << 10) | 37, (1 << 10) | 63
        s64 = (u64 + v64) & ((1 << 11) - 1)
        obs = [[1 << k, eval_parity_bit(1 << k, u64, v64, s64)] for k in range(11)]
        job = {"kind": "inverse_tower",
               "problem": {"n": 11, "target_sum": s64, "observations": obs},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 60_000},
               "verify": "independent_parity_check"}
        receipt = dispatch(job, strategy="bitsliced_ooo", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertTrue(verify_receipt(receipt))

    def test_bad_observations_rejected(self):
        job = {"kind": "inverse_tower",
               "problem": {"n": 8, "target_sum": 100,
                           "observations": [[1, 0], [2, 2]]},
               "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
               "verify": "independent_parity_check"}
        receipt = dispatch(job, strategy="bitsliced", compare_baseline=False)
        self.assertEqual(receipt["status"], "rejected")
        self.assertTrue(receipt["errors"])

    def test_wrong_pair_never_verifies(self):
        job = {"kind": "inverse_tower",
               "problem": {"n": N, "target_sum": S, "observations": OBS},
               "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
               "verify": "independent_parity_check"}
        receipt = dispatch(job, strategy="bitsliced", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified")
        tampered = dict(receipt)
        tampered["candidate"] = {"pairs": [[0, S]], "complete": True}
        self.assertFalse(verify_receipt(tampered))


if __name__ == "__main__":
    unittest.main()
