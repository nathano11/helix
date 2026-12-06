"""Portfolio meta-learner: trained-only splits, exploration floors, and a
factual replay gate built on measured shadow-scout outcomes."""
import tempfile
import unittest

from qwen_learning.meta_router import MetaRouter, MIN_TRIALS
from qwen_learning.portfolio import suggest_split, replay_gate


def _receipt(status="verified", evals=100):
    return {"status": status, "cost": {"verified_evaluations": evals, "evaluations": evals}}


class PortfolioTests(unittest.TestCase):
    def _trained_router(self, tmp):
        router = MetaRouter(tmp)
        for _ in range(MIN_TRIALS):
            router.observe("fact:small", "cheap", _receipt("verified", 50))
            router.observe("fact:small", "pricey", _receipt("verified", 400))
        return router

    def test_split_refuses_untrained_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = self._trained_router(tmp)
            self.assertIsNone(suggest_split(router, "fact:small",
                                            ["cheap", "pricey", "newbie"], 10000))

    def test_split_prefers_measured_efficiency_and_respects_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = self._trained_router(tmp)
            report = suggest_split(router, "fact:small", ["cheap", "pricey"], 10000)
            self.assertIsNotNone(report)
            self.assertIn("estimate", report["model"])
            self.assertEqual(sum(report["shares"].values()), 10000)
            self.assertGreater(report["shares"]["cheap"], report["shares"]["pricey"])
            # Exploration floor: nobody starves.
            self.assertGreaterEqual(report["shares"]["pricey"], 1000)

    def test_replay_gate_counts_measured_outcomes_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = self._trained_router(tmp)
            # Challenger caught 4 jobs the chosen strategy missed; chosen
            # caught only 1 that the challenger missed.
            replay = [{"chosen": "a", "chosen_verified": False,
                       "challenger": "b", "challenger_verified": True}] * 4
            replay += [{"chosen": "a", "chosen_verified": True,
                        "challenger": "b", "challenger_verified": False}] * 1
            replay += [{"chosen": "a", "chosen_verified": True,
                        "challenger": "b", "challenger_verified": True}] * 4
            report = replay_gate(router, replay)
            self.assertTrue(report["switch"])
            self.assertEqual(report["chosen_missed"], 4)
            self.assertEqual(report["challenger_missed"], 1)

    def test_replay_gate_never_switches_on_ties_or_thin_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = self._trained_router(tmp)
            tied = [{"chosen": "a", "chosen_verified": False,
                     "challenger": "b", "challenger_verified": True}] * 2
            tied += [{"chosen": "a", "chosen_verified": True,
                      "challenger": "b", "challenger_verified": False}] * 2
            self.assertFalse(replay_gate(router, tied)["switch"])
            thin = [{"chosen": "a", "chosen_verified": False,
                     "challenger": "b", "challenger_verified": True}]
            self.assertFalse(replay_gate(router, thin)["switch"])
            self.assertIn("insufficient", replay_gate(router, thin)["reason"])

    def test_split_validates_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = self._trained_router(tmp)
            with self.assertRaises(ValueError):
                suggest_split(router, "fact:small", ["cheap", "pricey"], 0)


    def test_workflow_portfolio_execution_is_env_gated(self):
        import os
        from unittest import mock
        from pathlib import Path
        from qwen_learning.demo import make_job
        from qwen_learning.arms import strategies_for, validate_job
        from qwen_learning.workflow import Workflow, task_context
        from qwen_learning.meta_router import MetaRouter
        with tempfile.TemporaryDirectory() as tmp:
            meta_dir = Path(tmp) / "meta"
            router = MetaRouter(str(meta_dir))
            job = validate_job(make_job([2, 7, 8]))
            context = task_context(job)
            choices = list(strategies_for(job["kind"]))
            self.assertGreaterEqual(len(choices), 2)
            first, second = choices[0], choices[1]
            for _ in range(MIN_TRIALS):
                router.observe(context, first, _receipt("verified", 50))
                router.observe(context, second, _receipt("verified", 400))
            with mock.patch.dict(os.environ, {"HELIX_META_ROUTER_STATE": str(meta_dir)}):
                work = Workflow(tmp)
                result = work.run_job(make_job([2, 7, 8]))
            self.assertIsNotNone(result.get("portfolio"))
            self.assertTrue(result["portfolio"]["active"])
            self.assertGreaterEqual(len(result["portfolio"]["attempts"]), 1)
            self.assertTrue(result["portfolio"]["won"])
            self.assertEqual(result["receipt"]["status"], "verified")
            for attempt in result["portfolio"]["attempts"]:
                self.assertGreater(attempt["share"], 0)
        # No env: no portfolio, classic path only.
        with tempfile.TemporaryDirectory() as tmp2:
            os.environ.pop("HELIX_META_ROUTER_STATE", None)
            work2 = Workflow(tmp2)
            result2 = work2.run_job(make_job([2, 7, 8]))
            self.assertIsNone(result2.get("portfolio"))

if __name__ == "__main__":
    unittest.main()
