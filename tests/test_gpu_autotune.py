"""Tests for the autonomous GPU autotuner (pure helpers + honest abstention)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from qwen_learning.gpu_autotune import CONFIGS, _observe, choose_configs, run_autotune


class TestGPURunAutotune(unittest.TestCase):
    def test_only_correct_uncontended_wins_qualify(self) -> None:
        row = {}
        _observe(row, 100.0, False, True)
        _observe(row, 80.0, True, False)
        _observe(row, 1.2, True, True)
        self.assertEqual(row["wins"], 1)
        self.assertEqual(row["count"], 1)
        self.assertEqual(row["mean_speedup"], 1.2)
        _observe(row, 1.3, True, True)
        self.assertEqual(row["wins"], 2)
        _observe(row, 0.9, True, True)
        self.assertEqual(row["wins"], 0)

    def test_choose_configs_explores_then_exploits(self) -> None:
        first = choose_configs({}, explore=2, exploit=2)
        self.assertEqual(len(first), 2)
        self.assertTrue(set(first).issubset(set(CONFIGS)))
        arms = {
            "tf32": {"count": 2, "mean_speedup": 1.30, "correct": True},
            "bf16": {"count": 2, "mean_speedup": 0.80, "correct": True},
            "compile_default": {"count": 1, "mean_speedup": 0.95, "correct": True},
        }
        chosen = choose_configs(arms, explore=1, exploit=1)
        self.assertIn("tf32", chosen)
        self.assertGreaterEqual(len(chosen), 1)

    def test_autotune_abstains_honestly_without_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            receipt = run_autotune(budget_s=1, state_dir=Path(td), max_util=1,
                                   wait_idle_s=0, repeats=1)
            self.assertEqual(receipt["tool"], "helix-gpu-autotune")
            if not receipt.get("ok"):
                self.assertTrue(receipt.get("reason"))
            else:
                self.assertIn("results", receipt)


if __name__ == "__main__":
    unittest.main()
