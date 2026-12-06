"""The meta-router experiment: verified-receipts-only observation, a
min-trials guardrail, and a strict replay gate that never flips on ties."""
import json
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from qwen_learning.meta_router import MetaRouter, MIN_TRIALS


def _receipt(status="verified", evals=100):
    return {"status": status, "cost": {"verified_evaluations": evals, "evaluations": evals}}


class MetaRouterTests(unittest.TestCase):
    def test_observe_counts_only_verified_successes(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = MetaRouter(tmp)
            for _ in range(MIN_TRIALS):
                router.observe("fact:small", "a", _receipt("verified", 100))
                router.observe("fact:small", "a", _receipt("rejected", 100))
                router.observe("fact:small", "a", _receipt("budget_exhausted", 100))
            stats = router.stats("fact:small")["a"]
            self.assertEqual(stats["trials"], 3 * MIN_TRIALS)
            self.assertEqual(stats["wins"], MIN_TRIALS)
            self.assertGreater(stats["eval_mean"], 0)

    def test_recommend_refuses_until_every_candidate_is_trained(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = MetaRouter(tmp)
            for _ in range(MIN_TRIALS):
                router.observe("c", "fast", _receipt("verified", 50))
            self.assertIsNone(router.recommend("c", ["fast", "slow"]))
            for _ in range(MIN_TRIALS):
                router.observe("c", "slow", _receipt("verified", 900))
            ordering = router.recommend("c", ["fast", "slow"])
            self.assertEqual(ordering, ["fast", "slow"])  # win-rate + cost penalty

    def test_recommend_prefers_measured_wins_then_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = MetaRouter(tmp)
            for _ in range(MIN_TRIALS):
                router.observe("c", "winner", _receipt("verified", 80))
                router.observe("c", "loser", _receipt("rejected", 1))
            ordering = router.recommend("c", ["loser", "winner"])
            self.assertEqual(ordering[0], "winner")

    def test_suggest_switch_is_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = MetaRouter(tmp)
            for _ in range(MIN_TRIALS):
                router.observe("c", "base", _receipt("verified", 400))
                router.observe("c", "alt", _receipt("verified", 100))
            replay = [{"context": "c", "chosen": "alt", "candidates": ["base", "alt"]},
                      {"context": "c", "chosen": "alt", "candidates": ["base", "alt"]}]
            report = router.suggest_switch(replay)
            self.assertTrue(report["switch"])
            self.assertEqual(report["meta_wins"], 2)
            # A tie never flips.
            replay_tie = [{"context": "c", "chosen": "base", "candidates": ["base", "alt"]},
                          {"context": "c", "chosen": "alt", "candidates": ["base", "alt"]}]
            self.assertFalse(router.suggest_switch(replay_tie)["switch"])
            # Not enough replay evidence refuses honestly.
            self.assertFalse(router.suggest_switch([])["switch"])

    def test_state_round_trips_and_stays_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = MetaRouter(tmp)
            for index in range(300):
                router.observe(f"bucket-{index}", "s", _receipt("verified", 10 + index))
            self.assertLessEqual(len(router.buckets), 256)
            reloaded = MetaRouter(tmp)
            self.assertGreater(len(reloaded.buckets), 0)

    def test_workflow_observation_is_env_gated(self):
        from qwen_learning.demo import make_job
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as tmp:
            meta_dir = str(Path(tmp) / "meta")
            with mock.patch.dict(os.environ, {"HELIX_META_ROUTER_STATE": meta_dir}):
                work = Workflow(tmp)
                work.run_job(make_job([2, 7, 8]))
            self.assertTrue((Path(meta_dir) / "meta-router.json").is_file())
        with tempfile.TemporaryDirectory() as tmp2:
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("HELIX_META_ROUTER_STATE", None)
                work2 = Workflow(tmp2)
                work2.run_job(make_job([2, 7, 8]))
            self.assertFalse((Path(tmp2) / "meta-router.json").exists())


if __name__ == "__main__":
    unittest.main()
