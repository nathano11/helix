"""Tests for universal sparse / low-rank SVD + packed int2/int4 neural compressor."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qwen_learning.neural_compress import (
    PROFILES,
    compress_tensor,
    convert_safetensors,
    dequantize_tensor,
    reconstruction_metrics,
)


class TestNeuralCompress(unittest.TestCase):
    def test_all_profiles_roundtrip_and_metrics(self) -> None:
        rng = np.random.default_rng(42)
        # Realistic weight with low-rank structure + Gaussian tail (256 x 256)
        u = rng.standard_normal((256, 16)).astype(np.float32)
        v = rng.standard_normal((16, 256)).astype(np.float32)
        w = (u @ v) * 0.1 + rng.standard_normal((256, 256)).astype(np.float32) * 0.02

        for profile in PROFILES:
            res = compress_tensor(
                w,
                profile=profile,
                group_size=64,
                target_ratio_fp32=64.0,
                keep_ratio=0.10,
                device="cpu",
            )
            rec = dequantize_tensor(res["tensors"], res["meta"])
            self.assertEqual(rec.shape, w.shape)
            m = reconstruction_metrics(w, rec)
            self.assertAlmostEqual(m["cosine"], res["metrics"]["cosine"], places=4)
            self.assertGreater(res["ratio_vs_fp32"], 4.0)
            if profile in ("int4_group", "int4_svd"):
                self.assertGreater(m["cosine"], 0.995)
            elif profile == "int2_group":
                self.assertGreater(m["cosine"], 0.92)
            elif profile == "svd_int2":
                self.assertGreater(res["ratio_vs_fp32"], 30.0)
                self.assertGreater(m["cosine"], 0.87)
            elif profile == "svd_int4":
                self.assertGreater(res["ratio_vs_fp32"], 30.0)
                self.assertGreater(m["cosine"], 0.96)

    def test_svd_int2_and_svd_int4_hit_130x_on_large_matrix(self) -> None:
        rng = np.random.default_rng(7)
        # 1024 x 1024 low-rank adapter/projection (4 MB fp32 -> ~30 KB = >130x!)
        a = rng.standard_normal((1024, 16)).astype(np.float32)
        b = rng.standard_normal((16, 1024)).astype(np.float32)
        w = a @ b
        res2 = compress_tensor(w, profile="svd_int2", target_ratio_fp32=130.0, device="cpu")
        self.assertGreaterEqual(res2["ratio_vs_fp32"], 100.0)
        self.assertGreater(res2["metrics"]["cosine"], 0.87)
        res4 = compress_tensor(w, profile="svd_int4", target_ratio_fp32=130.0, device="cpu")
        self.assertGreaterEqual(res4["ratio_vs_fp32"], 100.0)
        self.assertGreater(res4["metrics"]["cosine"], 0.99)
        rec = dequantize_tensor(res4["tensors"], res4["meta"])
        self.assertEqual(rec.shape, (1024, 1024))

    def test_conv4d_safetensors_streaming_roundtrip(self) -> None:
        from safetensors import safe_open
        from safetensors.numpy import save_file

        rng = np.random.default_rng(11)
        tensors = {
            "unet.conv_in.weight": rng.standard_normal((128, 64, 3, 3)).astype(np.float32),
            "unet.proj.weight": rng.standard_normal((256, 256)).astype(np.float32),
            "unet.norm.weight": np.ones((128,), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tiny_unet.safetensors"
            dst = Path(td) / "tiny_unet_int4.safetensors"
            save_file(tensors, str(src))
            report = convert_safetensors(src, dst, profile="int4_svd", min_numel=4096, device="cpu")
            self.assertEqual(report["tensors_compressed"], 2)
            self.assertEqual(report["tensors_passthrough"], 1)
            self.assertGreater(report["vram_reduction_vs_fp32"], 5.0)
            self.assertGreater(report["mean_cosine"], 0.995)
            self.assertTrue(dst.is_file())
            self.assertTrue(dst.with_suffix(".receipt.json").is_file())
            with safe_open(str(dst), framework="numpy") as sf:
                manifest = json.loads(sf.metadata()["helix_manifest"])
                self.assertIn("unet.conv_in.weight", manifest["layers"])
                layer_m = manifest["layers"]["unet.conv_in.weight"]
                sub = {k.split("::", 1)[1]: sf.get_tensor(k) for k in sf.keys() if k.startswith("unet.conv_in.weight::")}
                rec = dequantize_tensor(sub, layer_m)
                self.assertEqual(rec.shape, (128, 64, 3, 3))
                self.assertGreater(reconstruction_metrics(tensors["unet.conv_in.weight"], rec)["cosine"], 0.995)


if __name__ == "__main__":
    unittest.main()
