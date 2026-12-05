import copy
import tempfile
import time
import unittest
from unittest.mock import patch

from qwen_learning import arms
from qwen_learning.genome_learning import StrategyGeneMemory


def job(offset=0):
    return {"kind": "bounded_integer_minimization",
            "problem": {"objective": "sum_squared_distance", "targets": [2+offset, 7, 8]},
            "domain": {"x_min": 0, "x_max": 20},
            "budget": {"max_evaluations": 21, "timeout_ms": 1000},
            "verify": "independent_integer_enumeration"}


class GenomeLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.memory = StrategyGeneMemory(self.temp.name)

    def test_authenticated_distinct_tasks_change_persistent_strategy_gene(self):
        initial = self.memory.select(job())
        self.assertEqual(initial["strategy"], "enumerate")
        self.assertFalse(initial["evidence"]["strategy_gene_admitted"])
        for index in range(3):
            original = job(index)
            report = self.memory.observe(original, arms.dispatch(original, strategy="convex_mean"))
            self.assertTrue(report["updated"])
            self.assertEqual(report["cost"]["authentication_rechecks"], 1)
            if index < 2:
                self.assertFalse(report["strategy_gene_admitted"])
        inherited = StrategyGeneMemory(self.temp.name).select(job(4))
        self.assertEqual(inherited["strategy"], "convex_mean")
        self.assertEqual(inherited["strategy_id"], arms.strategies_for(original["kind"]).index("convex_mean"))
        self.assertTrue(inherited["evidence"]["strategy_gene_admitted"])
        self.assertEqual(inherited["evidence"]["distinct_verified_tasks"], 3)
        self.assertFalse(inherited["evidence"]["mutation_rate_advantage_established"])
        self.assertFalse(inherited["evidence"]["exploration_rate_advantage_established"])
        self.assertEqual(inherited["budget"], job(4)["budget"])

    def test_shortened_budget_and_changed_problem_are_not_original_job_evidence(self):
        original = job()
        for mutation in ["timeout", "evaluations", "targets"]:
            altered = copy.deepcopy(original)
            if mutation == "timeout":
                altered["budget"]["timeout_ms"] = 500
            elif mutation == "evaluations":
                altered["budget"]["max_evaluations"] = 50
            else:
                altered["problem"]["targets"][0] += 1
            receipt = arms.dispatch(altered, strategy="convex_mean")
            report = self.memory.observe(original, receipt)
            self.assertFalse(report["updated"])
            self.assertEqual(report["reason"], "original_job_or_budget_mismatch")

    def test_replay_and_duplicate_tasks_do_not_supply_extra_evidence(self):
        original = job()
        receipt = arms.dispatch(original, strategy="convex_mean")
        report = self.memory.observe(original, receipt, replay=True)
        self.assertFalse(report["updated"])
        self.assertEqual(report["cost"]["authentication_rechecks"], 0)
        self.assertTrue(self.memory.observe(original, receipt)["updated"])
        regenerated = arms.dispatch(original, strategy="convex_mean")
        self.assertEqual(self.memory.observe(original, regenerated)["reason"], "duplicate_job_strategy")

    def test_baseline_cost_and_authentication_are_required(self):
        original = job()
        unpaired = arms.dispatch(original, strategy="convex_mean", compare_baseline=False)
        self.assertEqual(self.memory.observe(original, unpaired)["reason"], "verified_matched_baseline_required")
        good = arms.dispatch(original, strategy="convex_mean")
        free_baseline = copy.deepcopy(good)
        free_baseline["cost"]["total_evaluations"] = free_baseline["cost"]["verified_evaluations"]
        self.assertEqual(self.memory.observe(original, free_baseline)["reason"], "charged_baseline_cost_required")
        forged = copy.deepcopy(good)
        forged["cost"]["verified_elapsed_ms"] = 0.001
        self.assertFalse(self.memory.observe(original, forged)["updated"])
        self.assertFalse(self.memory.select(original)["evidence"]["strategy_gene_admitted"])

    def test_baseline_strategy_has_no_invented_advantage(self):
        original = job()
        report = self.memory.observe(original, arms.dispatch(original, strategy="enumerate"))
        self.assertTrue(report["updated"])
        self.assertEqual(report["utility"], 0)
        self.assertFalse(report["strategy_gene_admitted"])

    def test_observation_budget_refuses_to_start_unbounded_work(self):
        original = job()
        receipt = arms.dispatch(original, strategy="convex_mean")
        with patch("qwen_learning.genome_learning.arms.verify_receipt") as verifier:
            result = self.memory.observe(original, receipt, timeout_ms=0.01)
            verifier.assert_not_called()
        self.assertFalse(result["updated"])
        self.assertEqual(result["reason"], "insufficient_observation_budget")
        for invalid in [True, 0, -1, float("nan"), float("inf"), 600_001]:
            with self.assertRaises(ValueError):
                self.memory.observe(original, receipt, timeout_ms=invalid)

    def test_late_authentication_does_not_update_weights(self):
        original = job()
        receipt = arms.dispatch(original, strategy="convex_mean")
        def late(_receipt, *, timeout_ms):
            time.sleep(.02)
            return True
        with patch("qwen_learning.genome_learning.arms.verify_receipt", side_effect=late):
            result = self.memory.observe(original, receipt, timeout_ms=15)
        self.assertFalse(result["updated"])
        self.assertGreater(result["cost"]["deadline_overrun_ms"], 0)

    def test_rollback_changes_next_inherited_strategy_without_replaying_task(self):
        for index in range(3):
            original = job(index)
            self.memory.observe(original, arms.dispatch(original, strategy="convex_mean"))
        self.assertEqual(self.memory.select(job())["strategy"], "convex_mean")
        self.assertTrue(self.memory.rollback()["rolled_back"])
        self.assertEqual(self.memory.select(job())["strategy"], "enumerate")
        original = job(2)
        report = self.memory.observe(original, arms.dispatch(original, strategy="convex_mean"))
        self.assertFalse(report["updated"])


if __name__ == "__main__":
    unittest.main()
