"""Tests for portable learner artifacts (int2 quantizer + rolling artifact guard)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec

import numpy as np

from qwen_learning.learner_artifacts import (
    RollingArtifactGuard,
    dequantize_int2,
    quantize_int2,
)


class TestLearnerArtifacts(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_byte_lookup_all_byte_values_padding_and_device_parity(self) -> None:
        import torch
        from qwen_learning.torch_int2 import decode_int2

        levels = np.array([-3.5, -0.25, 1.5, 5.0])
        raw = np.arange(256, dtype=np.uint8).reshape(4, 64).T
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            packed = torch.tensor(raw, device=device)
            table = torch.tensor(levels, device=device)
            for count in (13, 14, 15, 16):
                expected = [[levels[(int(row[i // 4]) >> ((i % 4) * 2)) & 3]
                             for i in range(count)] for row in raw]
                actual = decode_int2(packed, table, count)
                np.testing.assert_array_equal(actual.cpu().numpy(), expected)
            with self.assertRaises(ValueError):
                decode_int2(packed, table, 17)
            sample = quantize_int2(np.linspace(-4, 3, 13))
            np.testing.assert_array_equal(dequantize_int2(sample, device=device).cpu().numpy(),
                                          dequantize_int2(sample))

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
