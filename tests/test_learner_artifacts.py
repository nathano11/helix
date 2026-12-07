"""Tests for portable learner artifacts (int2 quantizer + rolling artifact guard)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qwen_learning.learner_artifacts import (
    RollingArtifactGuard,
    dequantize_int2,
    quantize_int2,
)


class TestLearnerArtifacts(unittest.TestCase):
    def test_int2_quantization_is_compact_and_honest(self) -> None:
        rng = np.random.default_rng(3)
        values = rng.normal(size=1000)
        payload = quantize_int2(values)
        self.assertTrue(payload["lossy"])
        self.assertFalse(payload["decision_invariant"])
        self.assertEqual(payload["weight_bytes"], 250)
        self.assertGreater(payload["compression_vs_f64"], 30.0)
        self.assertLess(payload["nmse"], 0.2)
        self.assertGreater(payload["r2"], 0.8)
        restored = dequantize_int2(payload)
        self.assertEqual(restored.shape, (1000,))
        self.assertLess(float(np.max(np.abs(restored - values))), 4.0)

    def test_empty_artifact_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            quantize_int2([])

    def test_guard_roundtrip_and_tamper_rejection(self) -> None:
        state = {"artifact": [1.5, 2.5, 3.5], "meta": {"name": "demo", "count": 3}}
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "state.json")
            guard = RollingArtifactGuard(path)
            info = guard.save(state)
            self.assertEqual(info["crc32"], guard.checksum(state))
            loaded = guard.load()
            self.assertEqual(loaded, state)
            self.assertTrue(guard.verify())
            Path(path).write_text(Path(path).read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                guard.load()
            self.assertFalse(guard.verify())


if __name__ == "__main__":
    unittest.main()
