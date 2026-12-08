"""Tests for standalone model release, decontamination, LoRA merge, and AWQ/imatrix compression."""
from __future__ import annotations

import unittest

import numpy as np

from qwen_learning.model_release import (
    build_release_model_card,
    check_decontamination,
    merge_lora_weights_numpy,
)
from qwen_learning.neural_compress import compress_tensor, dequantize_tensor, reconstruction_metrics


class TestModelRelease(unittest.TestCase):
    def test_decontamination_detects_exact_and_ngram_overlap(self) -> None:
        train = [
            "Factor the 64-bit semiprime modulus n=12345678901234567 using SIQS parameters cleanly.",
            "Select optimal skew and special-q range for GNFS lattice sieving on balanced targets.",
        ]
        clean_eval = [
            "Compute the prime decomposition of a completely unseen benchmark problem here today.",
        ]
        dirty_eval = [
            "Prefix added: Factor the 64-bit semiprime modulus n=12345678901234567 using SIQS parameters cleanly.",
        ]
        r_clean = check_decontamination(train, clean_eval, ngram_size=6)
        self.assertTrue(r_clean["clean"])
        self.assertEqual(r_clean["exact_hits"], 0)
        self.assertEqual(r_clean["ngram_hits"], 0)

        r_dirty = check_decontamination(train, dirty_eval, ngram_size=6)
        self.assertFalse(r_dirty["clean"])
        self.assertGreater(r_dirty["ngram_hits"], 0)

    def test_lora_merge_exact_math(self) -> None:
        rng = np.random.default_rng(5)
        w0 = rng.standard_normal((32, 64)).astype(np.float32)
        a = rng.standard_normal((4, 64)).astype(np.float32) * 0.1
        b = rng.standard_normal((32, 4)).astype(np.float32) * 0.1
        merged, info = merge_lora_weights_numpy(
            {"model.layers.0.self_attn.q_proj.weight": w0},
            {"layers.0.self_attn.q_proj.lora_A": a, "layers.0.self_attn.q_proj.lora_B": b},
            alpha=8.0,
            rank=4,
        )
        self.assertEqual(info["merged_layers"], 1)
        expected = w0 + 2.0 * (b @ a)
        np.testing.assert_allclose(merged["model.layers.0.self_attn.q_proj.weight"], expected, rtol=1e-5, atol=1e-5)

    def test_awq_imatrix_improves_activation_weighted_error(self) -> None:
        rng = np.random.default_rng(42)
        m, n = 128, 256
        w = rng.standard_normal((m, n)).astype(np.float32) * 0.1
        # Realistic LLM outlier input channels (4 salient channels 25x larger than rest!)
        act_scales = np.ones(n, dtype=np.float32)
        act_scales[[3, 19, 77, 140]] = 25.0

        plain = compress_tensor(w, profile="int4_group", group_size=64, device="cpu")
        rec_plain = dequantize_tensor(plain["tensors"], plain["meta"])
        err_plain = reconstruction_metrics(w * act_scales[None, :], rec_plain * act_scales[None, :])["rel_l2"]

        awq = compress_tensor(w, profile="int4_group", group_size=64, act_scales=act_scales, awq_alpha=0.6, device="cpu")
        rec_awq = dequantize_tensor(awq["tensors"], awq["meta"])
        err_awq = reconstruction_metrics(w * act_scales[None, :], rec_awq * act_scales[None, :])["rel_l2"]

        self.assertLess(err_awq, err_plain)
        self.assertTrue(awq["meta"]["has_awq_scales"])

    def test_model_card_separates_standalone_from_harness(self) -> None:
        card = build_release_model_card(
            model_name="Qwen4-35B-A3B-HELIX-Test",
            base_model="Qwen/Qwen4-35B-A3B",
            license_id="Apache-2.0",
            training_summary={"steps": 36},
            standalone_benchmarks=[{
                "variant": "merged-int4-imatrix",
                "vram_mb": 820.0,
                "ratio_vs_fp32": 7.5,
                "val_loss": 0.92,
                "val_ppl": 2.51,
                "frozen_loss": 0.95,
                "frozen_ppl": 2.59,
                "json_valid_rate": 1.0,
            }],
            decontamination={"clean": True, "train_count": 64, "eval_count": 16, "ngram_size": 8, "exact_hits": 0, "ngram_hits": 0},
        )
        self.assertIn("Standalone (Weights-Only) Track", card)
        self.assertIn("ZERO external tools", card)
        self.assertIn("merged-int4-imatrix", card)


if __name__ == "__main__":
    unittest.main()
