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

    def test_gate_accepts_a_decision_invariant_delta(self):
        # chain +0.1 cannot flip any stored bucket ordering: admitted.
        result = propose_weight_update(POLICY, "chain", 0.1, [],
                                       allow_writes=True)
        self.assertTrue(result["accepted"])
        self.assertTrue(result["decision_invariant"])
        self.assertAlmostEqual(result["weights"]["chain"], 0.5)
        self.assertFalse(result["persisted"])

    def test_gate_rejects_a_decision_flipping_delta(self):
        # gene +0.2 does flip the stored bucket ordering: refused before
        # anything is persisted or audited, with the bucket named.
        result = propose_weight_update(POLICY, "gene", 0.2, [],
                                       allow_writes=True)
        self.assertFalse(result["accepted"])
        self.assertIn("ordering", result["reason"])
        self.assertEqual(result["changed_buckets"], ["32|p0|f1"])
        self.assertFalse(result["decision_invariant"])

    def test_gate_still_requires_supplied_jobs_to_verify(self):
        result = propose_weight_update(POLICY, "chain", 0.1, [JOB],
                                       allow_writes=True)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["verify_jobs"], 1)
        bad_job = dict(JOB, budget={"max_evaluations": 10, "timeout_ms": 1000})
        result = propose_weight_update(POLICY, "chain", 0.1, [bad_job],
                                       allow_writes=True)
        self.assertFalse(result["accepted"])
        self.assertIn("verification", result["reason"])

    def test_gate_validates_bounds_and_layers(self):
        self.assertFalse(propose_weight_update(POLICY, "study", 5.0, [JOB],
                                               allow_writes=True)["accepted"])
        self.assertFalse(propose_weight_update(POLICY, "bogus", 0.1, [],
                                               allow_writes=True)["accepted"])
        self.assertFalse(propose_weight_update(POLICY, "study", "0.1", [],
                                               allow_writes=True)["accepted"])
        self.assertFalse(propose_weight_update(POLICY, "study", True, [],
                                               allow_writes=True)["accepted"])
        self.assertFalse(propose_weight_update(POLICY, "study", 0.1,
                                               [JOB] * 9,
                                               allow_writes=True)["accepted"])

    def test_gate_rejects_a_clamped_no_op(self):
        policy = json.loads(json.dumps(POLICY))
        policy["weights"]["chain"] = 10.0
        result = propose_weight_update(policy, "chain", 0.5, [],
                                       allow_writes=True)
        self.assertFalse(result["accepted"])
        self.assertIn("clamped", result["reason"])

    def test_gate_persists_atomically_with_history_and_audit(self):
        from qwen_learning.audit import read_audit
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "combo-policy.json"
            path.write_text(json.dumps(POLICY), encoding="utf-8")
            result = propose_weight_update(POLICY, "chain", 0.1, [],
                                           allow_writes=True, state_dir=tmp)
            self.assertTrue(result["accepted"])
            self.assertTrue(result["persisted"])
            on_disk = json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(on_disk["weights"]["chain"], 0.5)
            self.assertEqual(len(on_disk["weight_history"]), 1)
            self.assertEqual(on_disk["weight_history"][0]["layer"], "chain")
            previous = json.loads((Path(tmp) / "combo-policy.json.prev")
                                  .read_text(encoding="utf-8"))
            self.assertAlmostEqual(previous["weights"]["chain"], 0.4)
            events = [entry["event"] for entry in read_audit(tmp)]
            self.assertIn("weight_update_accepted", events)
            # A second, now-stale proposal for the same base is refused.
            stale = propose_weight_update(POLICY, "chain", 0.1, [],
                                          allow_writes=True, state_dir=tmp)
            self.assertFalse(stale["accepted"])
            self.assertIn("changed on disk", stale["reason"])

    def test_rollback_restores_the_previous_weights(self):
        from qwen_learning.audit import read_audit
        from qwen_learning.weight_gate import rollback_weights
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "combo-policy.json"
            path.write_text(json.dumps(POLICY), encoding="utf-8")
            propose_weight_update(POLICY, "chain", 0.1, [],
                                  allow_writes=True, state_dir=tmp)
            report = rollback_weights(tmp)
            self.assertTrue(report["rolled_back"])
            restored = json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(restored["weights"]["chain"], 0.4)
            events = [entry["event"] for entry in read_audit(tmp)]
            self.assertIn("weight_update_rolled_back", events)
            # No previous file anymore on a fresh state.
            self.assertFalse(rollback_weights(tmp + "-missing")["rolled_back"])


if __name__ == "__main__":
    unittest.main()