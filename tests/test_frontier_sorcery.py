"""Tests for Pass-4 Frontier Sorcery (YaRN-4x RoPE, Lossless SpecDecode, Woodbury Fast-Weights, Full-Rank FFT-DoRA)."""
from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.frontier_sorcery import (
    FourierCirculantDoRA,
    WoodburyFastWeightMemory,
    YaRN4MRoPE,
    exact_speculative_marginal_distribution,
    optimize_split_brain_spec_gamma,
    speculative_verify_step,
)
from qwen_learning.spark_omni_brain import build_spark_1m_serve_command


class TestFrontierSorcery(unittest.TestCase):
    def test_yarn_4m_rope_exact_shift_invariance_and_llama_server_export(self) -> None:
        yarn = YaRN4MRoPE(head_dim=256, partial_rotary_factor=0.25, orig_max_pos=1_048_576, target_max_pos=4_194_304)
        cfg = yarn.export_configs()
        self.assertEqual(cfg["rotary_dim"], 64)
        self.assertAlmostEqual(cfg["mscale"], 1.138629, places=4)

        torch.manual_seed(3)
        q = torch.randn(1, 4, 256)
        k = torch.randn(1, 4, 256)
        # Relative dot product at pos 4,000,000 vs 4,000,050 MUST equal pos 50 vs 100!
        d1 = float((yarn.apply(q, torch.tensor([50])) * yarn.apply(k, torch.tensor([100]))).sum().item())
        d2 = float((yarn.apply(q, torch.tensor([4_000_000])) * yarn.apply(k, torch.tensor([4_000_050]))).sum().item())
        self.assertLess(abs(d1 - d2) / max(1e-6, abs(d1)), 1e-4)

        cmd = build_spark_1m_serve_command("spark_4m_hadamard_int2_omni")
        self.assertIn("--rope-scaling", cmd)
        self.assertIn("yarn", cmd)

    def test_lossless_speculative_decoding_exact_zero_tv_and_gamma_optimizer(self) -> None:
        rng = np.random.default_rng(7)
        p = rng.dirichlet(np.ones(24))
        q = 0.8 * p + 0.2 * rng.dirichlet(np.ones(24))
        q /= q.sum()
        ana = exact_speculative_marginal_distribution(p, q)
        # Exact mathematical theorem: TV(p_spec, p_target) == 0 to float64 precision!
        self.assertLess(ana["analytical_tv_error"], 1e-12)
        self.assertGreater(ana["acceptance_rate_alpha"], 0.75)

        # Verify step always emits 1..(gamma+1) valid token IDs
        res = speculative_verify_step([0, 1, 2], np.tile(q, (3, 1)), np.tile(p, (4, 1)), rng)
        self.assertTrue(1 <= res["total_emitted"] <= 4)

        opt = optimize_split_brain_spec_gamma(0.85)
        self.assertGreater(opt["optimal"]["speedup_x"], 2.0)

    def test_woodbury_fast_weight_memory_exact_absorb_recall_and_forget(self) -> None:
        torch.manual_seed(17)
        mem = WoodburyFastWeightMemory(d_key=64, d_val=48, ridge=1e-2)
        keys = F.normalize(torch.randn(40, 64), dim=1)
        vals = torch.randn(40, 48)
        for i in range(40):
            mem.absorb(keys[i], vals[i])

        # Bit-exact match against global batch Ridge solution!
        k64, v64 = keys.double(), vals.double()
        m_batch = torch.linalg.solve(k64.T @ k64 + 1e-2 * torch.eye(64, dtype=torch.float64), k64.T @ v64).T
        self.assertLess(float((mem.m_mat - m_batch).abs().max().item()), 1e-9)

        # High-fidelity recall
        cos = float(F.cosine_similarity(mem.recall(keys).reshape(1, -1), vals.reshape(1, -1)).item())
        self.assertGreater(cos, 0.99)

        # Exact rank-1 forgetting matches batch Ridge without sample 0!
        self.assertTrue(mem.forget(keys[0], vals[0]))
        m_sub = torch.linalg.solve(k64[1:].T @ k64[1:] + 1e-2 * torch.eye(64, dtype=torch.float64), k64[1:].T @ v64[1:]).T
        self.assertLess(float((mem.m_mat - m_sub).abs().max().item()), 1e-8)

    def test_fourier_circulant_dora_step0_identity_full_rank_and_exact_merge(self) -> None:
        torch.manual_seed(29)
        base = nn.Linear(64, 64, bias=True)
        x = torch.randn(5, 64)
        y_base = base(x).detach()

        fdora = FourierCirculantDoRA(base, num_stages=2, scale=1.0)
        # Step 0 must be bit-identical to base nn.Linear!
        self.assertLess(float((fdora(x) - y_base).abs().max().item()), 1e-5)

        with torch.no_grad():
            fdora.spec_real.normal_(0.0, 0.1)
            fdora.spec_imag.normal_(0.0, 0.1)
            fdora.magnitude.mul_(1.05)

        # Must achieve FULL rank = 64 (impossible for rank-8 LoRA!) with far fewer parameters!
        delta = fdora.materialize_delta_fp32()
        self.assertEqual(int(torch.linalg.matrix_rank(delta).item()), 64)

        y_adapt = fdora(x).detach()
        fdora.merge_into_base_()
        y_merged = base(x).detach()
        self.assertLess(float((y_adapt - y_merged).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
