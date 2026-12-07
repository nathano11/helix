"""Tests for the GPU/torch tuning lab (honest, skip-safe without CUDA)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from qwen_learning.gpu_tuner import run_suite, torch_status


class TestGPUTuner(unittest.TestCase):
    def test_torch_status_is_honest(self) -> None:
        status = torch_status()
        self.assertIsInstance(status["available"], bool)
        if not status["available"]:
            self.assertTrue(status.get("reason"))
            return
        self.assertIn("cuda_available", status)
        self.assertIn("container", status)

    def test_suite_writes_receipt_or_abstains_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            receipt = run_suite(suite="small", repeats=1, state_dir=Path(td))
            self.assertEqual(receipt["tool"], "helix-gpu-tuner")
            self.assertEqual(receipt["suite"], "small")
            self.assertTrue((Path(td) / "gpu-tuning" / "history.jsonl").exists())
            if not receipt.get("ok"):
                self.assertTrue(receipt.get("reason"))
            else:
                self.assertIn("results", receipt)
                self.assertGreaterEqual(receipt["best_speedup"], 0.0)


if __name__ == "__main__":
    unittest.main()
