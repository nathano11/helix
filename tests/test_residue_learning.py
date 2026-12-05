import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning import residue_factor as r
from qwen_learning.residue_learning import ResiduePolicy, features


def synthetic(n, view="mod8", candidate_ms=5.0, baseline_ms=10.0, cache_mode="off"):
    # Trusted-verifier substitution only in policy-arithmetic unit tests below.
    # These objects are deliberately not valid authenticated runtime receipts.
    return {"n": n, "view": view, "version": "unit-v1", "status": "verified",
            "job": {"n": n, "view": view, "max_positions": 64, "max_evaluations": 100000,
                    "timeout_ms": 1000, "split": "training", "cache_mode": cache_mode},
            "cost": {"verified_elapsed_ms": candidate_ms, "total_elapsed_ms": candidate_ms + baseline_ms},
            "baseline": {"status": "verified", "view": "plain", "cost": {"verified_elapsed_ms": baseline_ms}}}


class ResidueLearningTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.policy = ResiduePolicy(Path(self.directory.name) / "policy")

    def test_snapshot_and_choice_leave_nonexistent_state_nonexistent(self):
        self.assertFalse(self.policy.directory.exists())
        self.assertEqual(self.policy.snapshot()["revision"], 0)
        self.assertFalse(self.policy.directory.exists())
        self.assertEqual(self.policy.choose(1001)["view"], "plain")
        self.assertFalse(self.policy.directory.exists())
        self.assertEqual(self.policy.fixed_best()["view"], "plain")
        self.assertFalse(self.policy.directory.exists())

    def test_real_runtime_receipt_updates_exact_integer_weights_and_counts_cost(self):
        measured = r.run_experiment(8051, view="mod8", max_positions=64, split="training")
        self.assertEqual(measured["status"], "verified")
        result = self.policy.observe(measured)
        self.assertTrue(result["updated"])
        self.assertGreater(result["training_elapsed_ms"], 0)
        self.assertGreater(result["measurement_cost_ms"], 0)
        self.assertFalse(result["native_model_weights_changed"])
        self.assertTrue(all(type(value) is int and -32768 <= value <= 32767 for value in result["weights"].values()))
        actual_bits = sum(((result["weights_before"].get(key, 0) & 0xffff) ^ (value & 0xffff)).bit_count() for key, value in result["weights"].items())
        self.assertEqual(result["changed_bitcount"], actual_bits)
        packed_bits = sum((x ^ y).bit_count() for x, y in zip(bytes.fromhex(result["packed_weights_before"]), bytes.fromhex(result["packed_weights_after"])))
        self.assertEqual(packed_bits, actual_bits)
        self.assertEqual(result["measurement_cost_ms"], measured["cost"]["total_elapsed_ms"])
        self.assertEqual(ResiduePolicy(self.policy.directory).snapshot()["revision"], result["revision"])

    def test_forged_and_tampered_timings_cannot_train(self):
        self.assertFalse(self.policy.observe(synthetic(8051))["updated"])
        measured = r.run_experiment(8051, view="mod8", max_positions=64, split="training")
        tampered = copy.deepcopy(measured)
        tampered["cost"]["verified_elapsed_ms"] = 0.0001
        self.assertFalse(self.policy.observe(tampered)["updated"])
        self.assertEqual(self.policy.snapshot()["revision"], 0)

    def test_caller_mutation_after_authentication_cannot_change_observed_costs(self):
        measured = r.run_experiment(8051, view="mod8", max_positions=64, split="training")
        measured_cost = measured["cost"]["verified_elapsed_ms"]
        original_verifier = r.verify_experiment_receipt
        def verify_then_mutate_caller(private_receipt, **kwargs):
            checked = original_verifier(private_receipt, **kwargs)
            measured["cost"]["verified_elapsed_ms"] = 0.000001
            measured["baseline"]["cost"]["verified_elapsed_ms"] = 1000
            return checked
        with patch.object(r, "verify_experiment_receipt", side_effect=verify_then_mutate_caller):
            result = self.policy.observe(measured)
        self.assertTrue(result["updated"])
        self.assertEqual(result["candidate_verified_ms"], measured_cost)
        self.assertNotEqual(result["baseline_verified_ms"], 1000)

    def test_evaluation_binding_and_input_reservations_both_prevent_leakage(self):
        self.policy.reserve_evaluation([8999])
        evaluated = r.run_experiment(8051, view="mod8", max_positions=64, split="evaluation")
        self.assertEqual(self.policy.observe(evaluated)["reason"], "signed_measurement_is_not_training")
        reserved = r.run_experiment(8999, view="mod8", max_positions=64, split="training")
        self.assertEqual(self.policy.observe(reserved)["reason"], "reserved_evaluation_input")
        self.assertEqual(self.policy.observe(reserved, split="evaluation")["reason"], "evaluation_feedback_cannot_train")
        self.assertEqual(self.policy.snapshot()["training_inputs"], [])

    def test_three_distinct_observations_required_and_selection_is_frozen_read(self):
        with patch.object(r, "verify_experiment_receipt", return_value=True):
            for n in (1001, 1025):
                self.assertTrue(self.policy.observe(synthetic(n))["updated"])
            self.assertEqual(self.policy.choose(1049)["view"], "plain")
            self.assertTrue(self.policy.observe(synthetic(1049))["updated"])
        before = self.policy.snapshot()
        choice = self.policy.choose(1073, r.fixed_views())
        self.assertEqual(choice["view"], "mod8")
        self.assertEqual(choice["mode"], "learned_integer_policy")
        self.assertGreater(choice["selection_elapsed_ms"], 0)
        self.assertFalse(choice["task_budget_modified"])
        self.assertEqual(self.policy.snapshot(), before)
        self.assertEqual(self.policy.fixed_best()["view"], "mod8")

    def test_real_duplicate_job_cannot_amplify_updates(self):
        one = r.run_experiment(8051, view="mod8", max_positions=64, split="training")
        again = r.run_experiment(8051, view="mod8", max_positions=64, split="training")
        self.assertTrue(self.policy.observe(one)["updated"])
        self.assertEqual(self.policy.observe(again)["reason"], "duplicate_input_view")
        self.assertEqual(self.policy.snapshot()["views"]["mod8"]["observations"], 1)

    def test_context_features_use_only_public_input_and_exploration_is_explicit(self):
        self.assertEqual(features(1001), ("bias", "bits:2", "mod8:1", "mod3:2"))
        first = self.policy.choose(1001, ["plain", "mod8", "mod16"], explore=True)
        self.assertEqual(first["view"], "plain")
        with patch.object(r, "verify_experiment_receipt", return_value=True):
            self.policy.observe(synthetic(1001, view="plain", candidate_ms=10))
        self.assertEqual(self.policy.choose(1025, ["plain", "mod8", "mod16"], explore=True)["view"], "mod8")
        with self.assertRaises(ValueError):
            self.policy.choose(True)
        with self.assertRaises(ValueError):
            self.policy.choose(1001, ["mod8"])

    def test_noise_floor_and_regression_preserve_plain_baseline(self):
        with patch.object(r, "verify_experiment_receipt", return_value=True):
            for n in (1001, 1025, 1049):
                result = self.policy.observe(synthetic(n, candidate_ms=0.001, baseline_ms=0.002))
                self.assertFalse(result["timing_informative"])
                self.assertEqual(result["changed_bitcount"], 0)
            for n in (1073, 1097, 1121):
                self.policy.observe(synthetic(n, candidate_ms=20, baseline_ms=10))
        self.assertEqual(self.policy.choose(1145)["view"], "plain")
        self.assertEqual(self.policy.fixed_best()["view"], "plain")

    def test_version_and_cache_budget_controls_cannot_be_pooled(self):
        with patch.object(r, "verify_experiment_receipt", return_value=True):
            self.policy.observe(synthetic(1001))
            altered = synthetic(1025)
            altered["version"] = "different"
            self.assertEqual(self.policy.observe(altered)["reason"], "measurement_version_or_budget_changed")
            self.assertEqual(self.policy.observe(synthetic(1049, cache_mode="warm"))["reason"], "measurement_version_or_budget_changed")
            altered = synthetic(1073)
            altered["job"]["max_positions"] = 4096
            self.assertEqual(self.policy.observe(altered)["reason"], "measurement_version_or_budget_changed")
            altered = synthetic(1097)
            altered["job"]["timeout_ms"] = 30000
            self.assertEqual(self.policy.observe(altered)["reason"], "measurement_version_or_budget_changed")

    def test_rollback_restores_weights_but_retains_replay_and_holdout_exclusions(self):
        self.policy.reserve_evaluation([9991])
        with patch.object(r, "verify_experiment_receipt", return_value=True):
            self.policy.observe(synthetic(1001))
            earlier = self.policy.snapshot()["views"]
            self.policy.observe(synthetic(1025))
            self.assertTrue(self.policy.rollback()["rolled_back"])
            self.assertEqual(self.policy.snapshot()["views"], earlier)
            self.assertEqual(self.policy.observe(synthetic(1025))["reason"], "duplicate_input_view")
            self.assertEqual(self.policy.observe(synthetic(9991))["reason"], "reserved_evaluation_input")
        with self.assertRaises(ValueError):
            self.policy.reserve_evaluation([1001])

    def test_checksum_failure_rejects_changed_persistent_weights(self):
        self.policy.reserve_evaluation([9991])
        state = json.loads(self.policy.path.read_text())
        state["revision"] = 999
        self.policy.path.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.policy.choose(1001)


if __name__ == "__main__":
    unittest.main()
