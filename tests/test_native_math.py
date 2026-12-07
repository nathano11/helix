"""Native HELIX math/learner tests: exact Mersenne LL, packed int2 MLP, weight guard."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qwen_learning.learner_artifacts import RollingWeightGuard
from qwen_learning.mersenne_ll import engine_capabilities, lucas_lehmer, prove_mersenne
from qwen_learning.packed_int2 import (
    dequantize_mlp_2bit,
    predict_tanh_mlp,
    quantize_mlp_weights_int2,
)


class TestNativeMersenneLL(unittest.TestCase):
    def test_small_mersenne_and_composites(self) -> None:
        out = prove_mersenne(2281)
        self.assertTrue(out["mersenne_prime"])
        self.assertTrue(out["verified"])
        self.assertEqual(out["digits"], 687)
        self.assertFalse(lucas_lehmer(1277)["mersenne_prime"])
        self.assertFalse(lucas_lehmer(15)["mersenne_prime"])

    def test_ibdwt_dual_radix_m44497(self) -> None:
        out = prove_mersenne(44497)
        self.assertTrue(out["mersenne_prime"])
        self.assertTrue(out["verified"])
        self.assertEqual(out["method"], "helix_mersenne_ibdwt")
        self.assertIsInstance(out["fft_len"], int)
        self.assertGreater(out["verify_alt_fft_len"], out["fft_len"])
        self.assertLess(out["max_round_err"], 0.20)
        self.assertEqual(out["digits"], 13395)
        caps = engine_capabilities()
        self.assertTrue(caps["native"])
        self.assertTrue(caps["dual_radix_verification"])


class TestPackedInt2MLP(unittest.TestCase):
    def test_61_byte_export_and_dequantization(self) -> None:
        rng = np.random.default_rng(9)
        weights = {
            "encoder": rng.normal(0, 0.4, (6, 24)),
            "bias": rng.normal(0, 0.1, 24),
            "head": rng.normal(0, 0.3, (24, 3)),
            "offset": rng.normal(0, 0.1, 3),
        }
        x = rng.uniform(-1, 1, (192, 6))
        y = np.tanh(x[:, :3] * 1.1)
        out = quantize_mlp_weights_int2(weights, x, y)
        self.assertEqual(out["weight_bytes_int2"], 61)
        self.assertGreater(out["compression_vs_f64"], 30.0)
        self.assertTrue(out["lossy"])
        self.assertFalse(out["decision_invariant"])
        self.assertGreater(out["calibration_r2"], 0.80)
        restored = dequantize_mlp_2bit(out["payload"])
        self.assertEqual(restored["encoder"].shape, (6, 24))
        pred = predict_tanh_mlp(restored, x[:4])
        self.assertEqual(pred.shape, (4, 3))


class TestRollingWeightGuard(unittest.TestCase):
    def test_roundtrip_and_tamper_rejection(self) -> None:
        rng = np.random.default_rng(2)
        state = {"encoder": rng.normal(size=(6, 24)), "offset": rng.normal(size=3)}
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "weights.npz")
            guard = RollingWeightGuard(path)
            info = guard.save(state)
            self.assertGreaterEqual(info["tensors"], 2)
            loaded = guard.load()
            for key in state:
                self.assertTrue(np.array_equal(loaded[key], state[key]))
            meta = json.loads(Path(path + ".meta.json").read_text(encoding="utf-8"))
            meta["crc32"] = int(meta["crc32"]) ^ 1
            Path(path + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                guard.load()


if __name__ == "__main__":
    unittest.main()
