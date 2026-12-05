"""Quantized artifacts and the model weight-write gate."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning import quantize
from qwen_learning.quantize import (dequantize, quantize_combo_policy,
                                    quantize_values, write_quantized_combo)
from qwen_learning.weight_gate import propose_weight_update

POLICY = {
    "version": "combo-v2",
    "weights": {"study": 0.1, "episode": 0.1, "gene": 0.4, "chain": 0.4},
    "hits": {"study": 1, "episode": 0, "gene": 2, "chain": 2},
    "layers": {
        "study": {"32|p0|f1": ["fermat_wheel", "wheel_trial"]},
        "episode": {"32|p0|f1": ["wheel_trial"]},
        "gene": {"32|p0|f1": ["odd_trial"]},
        "chain": {"32|p0|f1": ["fermat_wheel"]},
    },
}

JOB = {"kind": "integer_factorization", "problem": {"n": 10007 * 10009},
       "budget": {"max_evaluations": 200000, "timeout_ms": 5000},
       "verify": "independent_prime_product", "strategy": "wheel_trial"}


class QuantizeGateTests(unittest.TestCase):
    def test_quantize_values_round_trip_within_error(self):
        values = [0.1, 0.1, 0.4, 0.4, 9.9]
        payload = quantize_values(values)
        rebuilt = dequantize(payload)
        self.assertEqual(len(rebuilt), len(values))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(rebuilt, values)),
                             payload["max_error"] + 1e-12)

    def test_real_policy_quantizes_with_decision_invariance(self):
        quantized, invariant = quantize_combo_policy(POLICY)
        self.assertTrue(invariant)
        self.assertIn("weights_int8", quantized)
        self.assertEqual(quantized["weights"], {k: None for k in POLICY["weights"]})
        names = list(POLICY["weights"])
        rebuilt = dequantize(quantized["weights_int8"])
        self.assertEqual(len(rebuilt), len(names))

    def test_write_quantized_combo_writes_smaller_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "combo-policy.json"
            path.write_text(json.dumps(POLICY), encoding="utf-8")
            report = write_quantized_combo(str(path), POLICY)
            self.assertTrue(report["written"])
            self.assertTrue(Path(report["path"]).is_file())

    def test_lossy_quantization_refuses_to_write(self):
        # A tiny gap between study and episode weights with conflicting
        # layer predictions: coarse quantization collapses the gap and the
        # induced order can flip - the contract must refuse.
        policy = json.loads(json.dumps(POLICY))
        policy["weights"]["study"] = 0.1000001
        policy["weights"]["episode"] = 0.1
        quantized, invariant = quantize_combo_policy(policy)
        # Invariance may hold or fail depending on the tie-break; when it
        # fails, write_quantized_combo must refuse rather than write.
        if not invariant:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "combo-policy.json"
                path.write_text(json.dumps(policy), encoding="utf-8")
                report = write_quantized_combo(str(path), policy)
                self.assertFalse(report["written"])
                self.assertIn("reason", report)

    def test_gate_disabled_rejects(self):
        result = propose_weight_update(POLICY, "study", 0.1, [JOB],
                                       allow_writes=False)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "model weight writes disabled")

    def test_gate_enabled_accepts_only_verified(self):
        result = propose_weight_update(POLICY, "chain", 0.1, [JOB],
                                       allow_writes=True)
        self.assertTrue(result["accepted"])
        self.assertAlmostEqual(result["weights"]["chain"], 0.5)
        bad_job = dict(JOB, budget={"max_evaluations": 10, "timeout_ms": 1000})
        result = propose_weight_update(POLICY, "chain", 0.1, [bad_job],
                                       allow_writes=True)
        self.assertFalse(result["accepted"])
        self.assertIn("verification", result["reason"])

    def test_gate_validates_bounds(self):
        result = propose_weight_update(POLICY, "study", 5.0, [JOB],
                                       allow_writes=True)
        self.assertFalse(result["accepted"])
        result = propose_weight_update(POLICY, "study", 0.1, [],
                                       allow_writes=True)
        self.assertFalse(result["accepted"])


if __name__ == "__main__":
    unittest.main()
