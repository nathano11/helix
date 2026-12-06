"""torch_bench: guarded, honest, skip-without-torch."""
import importlib.util
import unittest

from qwen_learning import torch_bench
from qwen_learning.self_tune import SelfTune, SETTINGS


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
class TorchBenchTests(unittest.TestCase):
    def test_cpu_bench_is_measured(self):
        report = torch_bench.bench_matmul(device="cpu", seconds=0.1)
        self.assertIsNotNone(report)
        self.assertEqual(report["model"], "measured matmul throughput (TFLOPS)")
        self.assertGreater(len(report["results"]), 0)
        best = torch_bench.best_config(report)
        self.assertIn("reason", best if best["winner"] is None else {"winner": True})

    def test_absent_torch_is_honest(self):
        import sys
        from unittest import mock
        with mock.patch.dict(sys.modules, {"torch": None}):
            self.assertIsNone(torch_bench._torch())


class TorchKnobTests(unittest.TestCase):
    def test_torch_cuda_knobs_are_registered_and_bounded(self):
        for name in ("torch.threads", "cuda.matmul_precision", "cuda.cudnn_benchmark",
                     "finetune.grad_accum", "finetune.seq_len"):
            with self.subTest(name=name):
                spec = SETTINGS[name]
                self.assertGreaterEqual(spec["default"], spec["low"])
                self.assertLessEqual(spec["default"], spec["high"])
                self.assertGreater(spec["step"], 0)

    def test_knob_defaults_flow_through_self_tune(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tune = SelfTune(tmp)
            self.assertEqual(tune.current("torch.threads", "torch"), 8)
            self.assertEqual(tune.current("cuda.cudnn_benchmark", "torch"), 0)


class MeasuredWinnerTests(unittest.TestCase):
    FAKE = {"device": "cuda", "cuda_available": True,
            "model": "measured matmul throughput (TFLOPS)",
            "results": {"1024xfloat32:eager": 10.0, "2048xfloat32:eager": 11.0,
                        "1024xbfloat16:eager": 12.0, "2048xbfloat16:eager": 13.0,
                        "1024xbfloat16:compiled": 20.0, "2048xbfloat16:compiled": 22.0}}

    def test_measured_winner_maps_and_applies(self):
        import tempfile
        from qwen_learning.torch_bench import knob_winners, apply_measured_winner
        from qwen_learning.self_tune import SelfTune
        winners = knob_winners(self.FAKE)
        self.assertEqual(winners["cuda.matmul_precision"], 2)
        self.assertEqual(winners["torch.compile"], 1)
        self.assertEqual(winners["basis"], "measured matmul benchmark winner")
        with tempfile.TemporaryDirectory() as tmp:
            report = apply_measured_winner(tmp, self.FAKE)
            self.assertTrue(report["applied"])
            tune = SelfTune(tmp)
            self.assertEqual(tune.current("cuda.matmul_precision", "torch"), 2)
            self.assertEqual(tune.current("torch.compile", "torch"), 1)

    def test_no_winner_no_apply(self):
        import tempfile
        from qwen_learning.torch_bench import apply_measured_winner
        empty = {"results": {}}
        report = apply_measured_winner(tempfile.mkdtemp(), empty)
        self.assertFalse(report.get("applied", False))


if __name__ == "__main__":
    unittest.main()
