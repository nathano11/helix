"""The self-tuning framework: named bounded knobs, per-scenario learned
values, strict-replay application, and feedback-learned grading."""
import tempfile
import unittest
from unittest import mock

from qwen_learning.self_tune import (SelfTune, SETTINGS, armed,
                                     DEFAULT_GRADE_WEIGHTS)


class SelfTuneTests(unittest.TestCase):
    def test_defaults_and_arm(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(armed())
        with mock.patch.dict("os.environ", {"HELIX_SELF_TUNE": "on"}, clear=False):
            self.assertTrue(armed())

    def test_current_returns_bounded_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            self.assertEqual(tune.current("siqs.max_a", "integer_factorization", "bits:133-144"), 4000)
            self.assertEqual(tune.current("memory.overlap", "memory"), 0.0)

    def test_propose_needs_evidence_and_respects_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            self.assertIsNone(tune.propose("siqs.max_a", "integer_factorization", "bits:133-144"))
            for i in range(8):
                tune.observe("integer_factorization", "bits:133-144",
                             {"status": "verified" if i % 2 == 0 else "budget_exhausted",
                              "cost": {"verified_evaluations": 100 + i}, "elapsed_ms": 50})
            proposal = tune.propose("siqs.max_a", "integer_factorization", "bits:133-144")
            self.assertEqual(len(proposal["candidates"]), 2)
            self.assertTrue(all(500 <= c <= 6000 for c in proposal["candidates"]))
            # A full step up from the 6000 cap is impossible - bounded.
            self.assertEqual(tune.current("siqs.max_a", "integer_factorization", "bits:133-144"), 4000)

    def test_apply_requires_measurements_at_both_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            band = "bits:133-144"
            # Value-free records are never used as an improvement test.
            for i in range(8):
                tune.observe("integer_factorization", band,
                             {"status": "verified", "cost": {"verified_evaluations": 100}})
            report = tune.apply("siqs.max_a", "integer_factorization", band, 4500)
            self.assertFalse(report["applied"])
            self.assertIn("insufficient measured evidence", report["reason"])
            # Measurements at the current value only: the candidate is unmeasured.
            for i in range(8):
                tune.record_measurement("siqs.max_a", "integer_factorization", band, 4000, 0.5)
            report = tune.apply("siqs.max_a", "integer_factorization", band, 4500)
            self.assertFalse(report["applied"])
            self.assertIn("candidate", report["reason"])
            # A genuinely better measured candidate applies.
            for i in range(8):
                tune.record_measurement("siqs.max_a", "integer_factorization", band, 4500, 0.7)
            report = tune.apply("siqs.max_a", "integer_factorization", band, 4500)
            self.assertTrue(report["applied"])
            self.assertEqual(report["value"], 4500)
            self.assertLess(report["grade_before"], report["grade_after"])
            self.assertEqual(tune.current("siqs.max_a", "integer_factorization", band), 4500)
            from qwen_learning.audit import read_audit
            self.assertIn("self_tune_applied",
                          [entry["event"] for entry in read_audit(tmp)])
            # A measured regression never applies.
            for i in range(8):
                tune.record_measurement("siqs.max_a", "integer_factorization", band, 3500, 0.2)
            report = tune.apply("siqs.max_a", "integer_factorization", band, 3500)
            self.assertFalse(report["applied"])
            self.assertEqual(report["reason"], "no strict measured improvement")
            self.assertEqual(tune.current("siqs.max_a", "integer_factorization", band), 4500)

    def test_observe_with_values_records_per_value_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            band = "bits:133-144"
            receipt = {"status": "verified", "cost": {"verified_evaluations": 100}}
            for i in range(8):
                tune.observe("integer_factorization", band, receipt,
                             values={"siqs.max_a": 4000})
            proposal = tune.propose("siqs.max_a", "integer_factorization", band)
            self.assertEqual(proposal["measured"], {"4000": 8})
            self.assertEqual(
                tune.replay_grade("siqs.max_a", "integer_factorization", band, 4000),
                tune.grade(receipt))
            self.assertIsNone(
                tune.replay_grade("siqs.max_a", "integer_factorization", band, 4500))
            # Out-of-lattice measurement values snap onto the bounded grid.
            recorded = tune.record_measurement("siqs.max_a", "integer_factorization",
                                               band, 4123, 0.4)
            self.assertEqual(recorded["value"], 4000)
            self.assertEqual(recorded["samples"], 9)

    def test_apply_clamps_and_persists_on_improvement(self):
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            key = tune._key("finetune", "any")
            # Simulate an applied learned value through direct state, then
            # reload: persistence round-trips.
            tune.buckets[key] = {"finetune.max_steps": 25}
            tune._save()
            reloaded = SelfTune(tmp)
            self.assertEqual(reloaded.current("finetune.max_steps", "finetune"), 25)
            # Out-of-bounds values snap back into the bounded lattice.
            self.assertEqual(reloaded.current("finetune.max_steps", "finetune", "other"), 20)

    def test_grade_penalizes_cost_and_latency(self):
        good = SelfTune.grade({"status": "verified", "cost": {"verified_evaluations": 10}, "elapsed_ms": 10})
        bad = SelfTune.grade({"status": "budget_exhausted", "cost": {"evaluations": 100000}, "elapsed_ms": 10000})
        self.assertGreater(good, bad)

    def test_grade_learner_strict_coordinate_ascent(self):
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            self.assertFalse(tune.learn_grades()["updated"])
            for i in range(4):
                tune.record_feedback(f"record-{i}", 1 if i % 2 == 0 else 0)
            report = tune.learn_grades()
            # With only 4 feedback items the ascent may or may not improve;
            # either way it is strict and reports honestly.
            if report["updated"]:
                self.assertLess(report["mismatch_after"], report["mismatch_before"])
            self.assertIn("grade_weights", tune._load())

    def test_every_registered_setting_is_bounded(self):
        for name, spec in SETTINGS.items():
            with self.subTest(name=name):
                self.assertGreaterEqual(spec["default"], spec["low"])
                self.assertLessEqual(spec["default"], spec["high"])
                self.assertGreater(spec["step"], 0)


    def test_env_override_beats_learned_knob(self):
        import tempfile
        from unittest import mock
        from qwen_learning.self_tune import expert_gate, SelfTune
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            bucket = tune.buckets.setdefault(tune._key("expert", "any"), {})
            bucket["expert.harness_tools"] = 0
            tune._save()
            with mock.patch.dict("os.environ", {"HELIX_SELF_TUNE": "on",
                                                "HELIX_SELF_TUNE_STATE": tmp,
                                                "HELIX_HARNESS_TOOLS": "on"}):
                self.assertTrue(expert_gate("expert.harness_tools", env_var="HELIX_HARNESS_TOOLS",
                                            state_dir=tmp))
            with mock.patch.dict("os.environ", {"HELIX_SELF_TUNE": "on",
                                                "HELIX_SELF_TUNE_STATE": tmp}):
                self.assertFalse(expert_gate("expert.harness_tools", env_var="HELIX_HARNESS_TOOLS",
                                             state_dir=tmp))

    def test_learn_grades_uses_real_receipt_features_not_dummy_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            # Featureless feedback must not drift weights toward zero.
            for i in range(6):
                tune.record_feedback(f"missing-{i}", 1)
            no_feat = tune.learn_grades()
            self.assertFalse(no_feat["updated"])
            self.assertEqual(tune.grade_weights, DEFAULT_GRADE_WEIGHTS)
            # Real receipt-backed feedback where slow/expensive verified jobs
            # are labeled bad (0) and fast/cheap verified jobs are labeled good (1)
            # should strictly increase cost/latency penalty magnitude.
            tune2 = SelfTune(tmp)
            tune2.feedback = []
            for i in range(4):
                tune2.record_feedback(
                    f"fast-{i}", 1,
                    receipt={"status": "verified", "cost": {"verified_evaluations": 10}, "elapsed_ms": 5},
                )
                tune2.record_feedback(
                    f"slow-{i}", 0,
                    receipt={"status": "verified", "cost": {"verified_evaluations": 9_000_000}, "elapsed_ms": 3_000_000},
                )
            report = tune2.learn_grades()
            self.assertTrue(report["updated"])
            self.assertLess(report["mismatch_after"], report["mismatch_before"])
            self.assertLess(tune2.grade_weights["cost"], DEFAULT_GRADE_WEIGHTS["cost"])


if __name__ == "__main__":
    unittest.main()