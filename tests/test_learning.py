import concurrent.futures
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning.learning import PromotionGate, StrategyLearner


def receipt(index=0, *, work=4, baseline=20, strategy="convex_mean"):
    return {"schema_version": 1, "kind": "bounded_integer_minimization", "status": "verified",
            "job_id": sha256(str(index).encode()).hexdigest(),
            "arm": {"strategy": strategy}, "verification": {"passed": True, "independent": True},
            "cost": {"verified_evaluations": work, "verified_elapsed_ms": 1.0,
                     "work_unit": "integer_objective_evaluation", "verified_work_unit": "integer_objective_evaluation"},
            "baseline": {"status": "verified", "cost": {
                "verified_evaluations": baseline, "verified_elapsed_ms": 2.0,
                "work_unit": "integer_objective_evaluation", "verified_work_unit": "integer_objective_evaluation"}}}


def factor_receipt(index, *, strategy="rho_wheel", elapsed=0.5, baseline_elapsed=1.0,
                   work=1000, baseline_work=10):
    result = receipt(index, strategy=strategy, work=work, baseline=baseline_work)
    result["kind"] = "integer_factorization"
    result["cost"].update(verified_elapsed_ms=elapsed, work_unit="rho_search_step",
                          verified_work_unit="rho_with_prime_check")
    result["baseline"]["cost"].update(verified_elapsed_ms=baseline_elapsed,
                                      work_unit="trial_divisibility_test",
                                      verified_work_unit="trial_divisibility_with_exact_prime_check")
    return result


def row(key, passed=True, quality=1.0, costs=(10, 11, 9)):
    return {"id": key, "passed": passed, "quality": quality, "costs": list(costs)}


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.learner = StrategyLearner(self.temp.name, verifier=lambda _: True)

    def test_persists_bounded_weights_and_requires_evidence(self):
        choices = ["enumerate", "convex_mean"]
        for i in range(2):
            self.assertTrue(self.learner.observe("math", receipt(i))["updated"])
            self.assertEqual(self.learner.choose("math", choices, baseline="enumerate")["strategy"], "enumerate")
        self.learner.observe("math", receipt(2))
        reopened = StrategyLearner(self.temp.name, verifier=lambda _: True)
        selection = reopened.choose("math", choices, baseline="enumerate")
        self.assertEqual(selection["strategy"], "convex_mean")
        self.assertEqual(selection["mode"], "learned")
        self.assertGreater(selection["weights"]["convex_mean"], 1)
        self.assertLess(selection["weights"]["convex_mean"], 7.4)
        self.assertEqual(reopened.choose("other", choices, baseline="enumerate")["strategy"], "enumerate")

    def test_rejects_failure_forgery_and_context_mismatch(self):
        failed = receipt()
        failed["status"] = "rejected"
        self.assertFalse(self.learner.observe("math", failed)["updated"])
        learner = StrategyLearner(self.temp.name, verifier=lambda _: False)
        self.assertFalse(learner.observe("math", receipt())["updated"])
        self.assertFalse(self.learner.observe({"kind": "factorization"}, receipt())["updated"])
        self.assertEqual(self.learner.snapshot()["revision"], 0)

    def test_duplicate_and_rollback_preserve_replay_protection(self):
        self.learner.observe("math", receipt(0))
        self.learner.observe("math", receipt(1))
        report = self.learner.rollback()
        self.assertTrue(report["rolled_back"])
        self.assertEqual(report["restored_revision"], 1)
        state = self.learner.snapshot()
        self.assertEqual(state["contexts"]["math"]["convex_mean"]["observations"], 1)
        self.assertEqual(len(state["seen"]), 2)
        self.assertFalse(self.learner.observe("math", receipt(1))["updated"])

    def test_concurrent_observations_are_not_lost(self):
        def update(i):
            learner = StrategyLearner(self.temp.name, verifier=lambda _: True)
            return learner.observe("math", receipt(i))
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            reports = list(pool.map(update, range(20)))
        self.assertTrue(all(x["updated"] for x in reports))
        state = self.learner.snapshot()
        self.assertEqual(state["revision"], 20)
        self.assertEqual(state["contexts"]["math"]["convex_mean"]["observations"], 20)

    def test_lock_timeout_does_not_remove_another_writers_lock(self):
        lock = Path(self.temp.name) / ".strategy.lock"
        lock.write_text('{"token":"another"}', encoding="ascii")
        learner = StrategyLearner(self.temp.name, verifier=lambda _: True, lock_timeout=0.02)
        with self.assertRaises(TimeoutError):
            learner.observe("math", receipt())
        self.assertTrue(lock.exists())

    def test_tampered_state_fails_closed(self):
        self.learner.observe("math", receipt())
        path = Path(self.temp.name) / "strategy-state.json"
        state = json.loads(path.read_text())
        state["contexts"]["math"]["convex_mean"]["weight"] = 900
        path.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.learner.snapshot()

    def test_baseline_always_required_and_exploration_explicit(self):
        with self.assertRaises(ValueError):
            self.learner.choose("math", ["convex_mean"], baseline="enumerate")
        self.learner.observe("math", receipt(strategy="enumerate"))
        choice = self.learner.choose("math", ["enumerate", "convex_mean"], baseline="enumerate", explore=True)
        self.assertEqual(choice["strategy"], "convex_mean")
        self.assertEqual(choice["mode"], "explicit_experiment")

    def test_malformed_cost_does_not_update(self):
        for value in [True, float("nan"), -1, float("inf")]:
            invalid = receipt()
            invalid["cost"]["verified_evaluations"] = value
            self.assertFalse(self.learner.observe("math", invalid)["updated"])

    def test_real_arm_receipts_drive_choice_and_tampering_is_rejected(self):
        from qwen_learning.arms import dispatch
        learner = StrategyLearner(self.temp.name)
        for offset in range(3):
            job = {"kind": "bounded_integer_minimization",
                   "problem": {"objective": "sum_squared_distance", "targets": [2 + offset, 7, 8]},
                   "domain": {"x_min": 0, "x_max": 20},
                   "budget": {"max_evaluations": 21, "timeout_ms": 1000},
                   "verify": "independent_integer_enumeration"}
            actual = dispatch(job, strategy="convex_mean")
            self.assertTrue(learner.observe("math", actual)["updated"])
        selected = learner.choose("math", ["enumerate", "convex_mean"], baseline="enumerate")
        self.assertEqual(selected["strategy"], "convex_mean")
        actual["cost"]["verified_evaluations"] = 0
        self.assertEqual(learner.observe("math", actual)["reason"], "receipt_authentication_or_recheck_failed")

    def test_heterogeneous_factor_counts_never_drive_utility(self):
        for index in range(3):
            # More algorithm steps, less measured time: count-based choice
            # would reject the faster candidate, timing admits it.
            result = self.learner.observe("factors", factor_receipt(index))
            self.assertEqual(result["metric"], "repeated_verified_elapsed_ms")
        chosen = self.learner.choose("factors", ["odd_trial", "rho_wheel"], baseline="odd_trial")
        self.assertEqual(chosen["strategy"], "rho_wheel")
        # A tiny count with slower wall time must not get selected.
        for index in range(3, 6):
            result = self.learner.observe("other", factor_receipt(index, elapsed=2, work=1))
            self.assertLess(result["utility"], 0)
        chosen = self.learner.choose("other", ["odd_trial", "rho_wheel"], baseline="odd_trial")
        self.assertEqual(chosen["strategy"], "odd_trial")

    def test_equal_factor_units_still_use_time_and_noisy_samples_do_not_admit(self):
        for index, elapsed in enumerate([2.0, .01, 2.0]):
            value = factor_receipt(index, elapsed=elapsed, work=1)
            value["cost"]["work_unit"] = value["baseline"]["cost"]["work_unit"]
            value["cost"]["verified_work_unit"] = value["baseline"]["cost"]["verified_work_unit"]
            result = self.learner.observe("factors", value)
            self.assertEqual(result["metric"], "repeated_verified_elapsed_ms")
        self.assertFalse(result["eligible"])
        self.assertEqual(self.learner.choose("factors", ["odd_trial", "rho_wheel"], baseline="odd_trial")["strategy"], "odd_trial")

    def test_timing_floor_and_missing_units_fail_to_admit(self):
        for index in range(3):
            result = self.learner.observe("tiny", factor_receipt(index, elapsed=.0001, baseline_elapsed=.001))
        self.assertEqual(result["timing_observations"], 0)
        self.assertFalse(result["eligible"])
        missing = receipt(10)
        missing["cost"].pop("work_unit")
        self.assertFalse(self.learner.observe("math", missing)["updated"])

    def test_timing_drift_removes_admission_and_rollback_restores_previous_policy(self):
        for index in range(3):
            self.learner.observe("factors", factor_receipt(index, elapsed=.5))
        choices = ["odd_trial", "rho_wheel"]
        self.assertEqual(self.learner.choose("factors", choices, baseline="odd_trial")["strategy"], "rho_wheel")
        first_loss = self.learner.observe("factors", factor_receipt(3, elapsed=4))
        self.assertFalse(first_loss["eligible"])
        self.assertTrue(self.learner.rollback()["rolled_back"])
        self.assertEqual(self.learner.choose("factors", choices, baseline="odd_trial")["strategy"], "rho_wheel")
        self.assertFalse(self.learner.observe("factors", factor_receipt(3, elapsed=4))["updated"])
        for index in range(4, 10):
            self.learner.observe("factors", factor_receipt(index, elapsed=4))
        self.assertEqual(self.learner.choose("factors", choices, baseline="odd_trial")["strategy"], "odd_trial")

    def test_timing_ranks_elites_by_common_recent_median(self):
        for index in range(3):
            self.learner.observe("factors", factor_receipt(index, strategy="wheel_trial", elapsed=.8))
            self.learner.observe("factors", factor_receipt(index, strategy="rho_wheel", elapsed=.4))
        choices = ["odd_trial", "wheel_trial", "rho_wheel"]
        self.assertEqual(self.learner.choose("factors", choices, baseline="odd_trial")["strategy"], "rho_wheel")

    def test_persisted_schedule_and_failed_challenger_rotation(self):
        strategies = ["odd_trial", "wheel_trial", "fermat_wheel", "rho_wheel"]
        self.assertTrue(self.learner.schedule_task("factors", interval=3)["audit_due"])
        first = self.learner.suggest_challenger("factors", strategies, baseline="odd_trial", exclude=["odd_trial"])
        self.assertEqual(first["strategy"], "wheel_trial")
        # No observation: a failed arm must not be retried forever.
        reopened = StrategyLearner(self.temp.name, verifier=lambda _: True)
        restart = reopened.schedule_task("factors", interval=3)
        self.assertTrue(restart["audit_due"])
        self.assertEqual(restart["request_count"], 4)
        self.assertEqual(restart["counter_scope"], "reserved_request_slot")
        second = reopened.suggest_challenger("factors", strategies, baseline="odd_trial", exclude=["odd_trial"])
        self.assertEqual(second["strategy"], "fermat_wheel")
        self.assertFalse(reopened.schedule_task("factors", interval=3)["audit_due"])
        third = reopened.suggest_challenger("factors", strategies, baseline="odd_trial", exclude=["odd_trial"])
        self.assertEqual(third["strategy"], "rho_wheel")
        self.assertEqual(reopened.snapshot()["revision"], 0)
        self.assertIsNone(reopened.suggest_challenger("math", ["enumerate", "convex_mean"],
                                                    baseline="enumerate", exclude=["convex_mean"])["strategy"])

    def test_cached_choice_and_leased_schedule_do_not_take_writer_lock(self):
        choices = ["enumerate", "convex_mean"]
        for index in range(3):
            self.learner.observe("math", receipt(index))
        self.assertEqual(self.learner.choose("math", choices, baseline="enumerate")["strategy"], "convex_mean")
        first = self.learner.schedule_task("math")
        self.assertTrue(first["audit_due"])
        self.assertEqual(first["reserved_through"], 16)
        with patch.object(self.learner, "_lock", side_effect=AssertionError("unexpected filesystem lock")):
            for _ in range(15):
                self.assertEqual(self.learner.choose("math", choices, baseline="enumerate")["strategy"], "convex_mean")
                self.assertFalse(self.learner.schedule_task("math")["audit_due"])
        next_block = self.learner.schedule_task("math")
        self.assertTrue(next_block["audit_due"])
        self.assertEqual(next_block["request_count"], 17)

    def test_cached_choice_detects_external_updates_and_rollback(self):
        from qwen_learning import learning
        choices = ["enumerate", "convex_mean"]
        for index in range(3):
            self.learner.observe("math", receipt(index))
        self.assertEqual(self.learner.choose("math", choices, baseline="enumerate")["strategy"], "convex_mean")
        other = StrategyLearner(self.temp.name, verifier=lambda _: True)
        for index in range(3, 6):
            other.observe("math", receipt(index, work=100))
        with patch("qwen_learning.learning._read", wraps=learning._read) as reader:
            self.assertEqual(self.learner.choose("math", choices, baseline="enumerate")["strategy"], "enumerate")
            self.assertEqual(reader.call_count, 1)
            self.learner.choose("math", choices, baseline="enumerate")
            self.assertEqual(reader.call_count, 1)
        revision = self.learner.choose("math", choices, baseline="enumerate")["revision"]
        self.learner.rollback()
        self.assertGreater(self.learner.choose("math", choices, baseline="enumerate")["revision"], revision)

    def test_concurrent_audit_leases_reserve_once_per_block(self):
        from qwen_learning import learning
        with patch("qwen_learning.learning._atomic", wraps=learning._atomic) as writer:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                reports = list(pool.map(lambda _: self.learner.schedule_task("math"), range(64)))
            self.assertEqual(writer.call_count, 4)
        self.assertEqual({r["request_count"] for r in reports}, set(range(1, 65)))
        self.assertEqual(sorted(r["request_count"] for r in reports if r["audit_due"]), [1, 17, 33, 49])
        schedule = json.loads((Path(self.temp.name) / "strategy-schedule.json").read_text())
        self.assertEqual(schedule["contexts"]["math"]["reserved_requests"], 64)
        self.assertNotIn("requests", schedule["contexts"]["math"])

    def test_legacy_schedule_migrates_without_skipping_restart_audit(self):
        from qwen_learning.learning import _seal
        old = _seal({"schema_version": 1, "contexts": {
            "math": {"requests": 7, "challenger_attempts": {"convex_mean": 2}}}})
        (Path(self.temp.name) / "strategy-schedule.json").write_text(json.dumps(old))
        report = self.learner.schedule_task("math")
        self.assertTrue(report["audit_due"])
        self.assertEqual(report["request_count"], 8)
        self.assertEqual(report["reserved_through"], 23)
        state = json.loads((Path(self.temp.name) / "strategy-schedule.json").read_text())
        self.assertEqual(state["schema_version"], 2)
        self.assertEqual(state["contexts"]["math"]["challenger_attempts"]["convex_mean"], 2)

    def test_count_metric_drift_reverts_to_baseline(self):
        for index in range(3):
            self.learner.observe("math", receipt(index))
        for index in range(3, 7):
            self.learner.observe("math", receipt(index, work=100))
        self.assertEqual(self.learner.choose("math", ["enumerate", "convex_mean"], baseline="enumerate")["strategy"], "enumerate")


class PromotionTests(unittest.TestCase):
    def evaluate(self, before, after, **kwargs):
        return PromotionGate().evaluate(before, after, protected_ids=["protected"], frozen_ids=["frozen"], **kwargs)

    def test_repeatable_speedup_passes_and_protected_failure_blocks(self):
        before = [row("protected"), row("frozen")]
        after = [row("protected", costs=[8, 8, 8]), row("frozen", costs=[8, 8, 8])]
        self.assertTrue(self.evaluate(before, after)["promote"])
        after[0]["passed"] = False
        report = self.evaluate(before, after)
        self.assertFalse(report["promote"])
        self.assertEqual(report["protected_regressions"], ["protected"])

    def test_no_gain_and_noisy_freeze_costs_reject(self):
        before = [row("protected"), row("frozen")]
        self.assertFalse(self.evaluate(before, before)["promote"])
        after = [row("protected", costs=[1, 1, 1]), row("frozen", costs=[11, 12, 1])]
        self.assertFalse(self.evaluate(before, after)["promote"])

    def test_quality_gain_allowed_without_speed_claim(self):
        before = [row("protected"), row("frozen", passed=False, quality=0)]
        after = [row("protected"), row("frozen", passed=True, quality=1)]
        report = self.evaluate(before, after)
        self.assertTrue(report["promote"])
        self.assertFalse(report["repeatable_cost_gain"])

    def test_holdout_contamination_mismatched_ids_and_thin_repeats_reject(self):
        before = [row("protected"), row("frozen")]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.evaluate(before, before, training_ids=["frozen"])
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            self.evaluate(before, [row("protected")])
        bad = [row("protected"), row("frozen", costs=[1, 2])]
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.evaluate(before, bad)

    def test_cost_or_quality_regression_blocks_gain_elsewhere(self):
        before = [row("protected"), row("frozen")]
        after = [row("protected", costs=[12, 12, 12]), row("frozen", costs=[1, 1, 1])]
        self.assertFalse(self.evaluate(before, after)["promote"])
        after = [row("protected", quality=.9, costs=[1, 1, 1]), row("frozen", costs=[1, 1, 1])]
        self.assertFalse(self.evaluate(before, after)["promote"])


if __name__ == "__main__":
    unittest.main()
