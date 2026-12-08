"""Tests for HELIX Matrix Shortcuts (Hadamard-int2, 4M KV Cache, Woodbury Natural Grad, RandSVD, GF(2))."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from qwen_learning.matrix_shortcuts import (
    GF2ParityInvariantSolver,
    HadamardInt2KVCache,
    deterministic_rademacher_signs,
    fwht_normalized,
    fwht_orthogonal_apply,
    matmul_hadamard_int2_lut,
    quantize_matrix_hadamard_int2,
    randomized_svd_fast,
    woodbury_natural_gradient_step,
)
from qwen_learning.spark_omni_brain import compute_spark_1m_budget


class TestMatrixShortcuts(unittest.TestCase):
    def test_fwht_exact_orthogonality_and_dot_product_invariance(self) -> None:
        torch.manual_seed(1)
        x = torch.randn(7, 256)
        y = torch.randn(7, 256)
        # Self-inverse exactness: FWHT(FWHT(x)) == x
        self.assertLess(float((fwht_normalized(fwht_normalized(x)) - x).abs().max().item()), 1e-5)
        # Randomized orthogonal H preserves inner products exactly: (Hx)^T (Hy) == x^T y!
        signs = deterministic_rademacher_signs(256, seed=99)
        hx = fwht_orthogonal_apply(x, signs, inverse=False)
        hy = fwht_orthogonal_apply(y, signs, inverse=False)
        dots_orig = (x * y).sum(dim=-1)
        dots_rot = (hx * hy).sum(dim=-1)
        self.assertLess(float((dots_orig - dots_rot).abs().max().item()), 1e-4)
        self.assertLess(float((fwht_orthogonal_apply(hx, signs, inverse=True) - x).abs().max().item()), 1e-5)

    def test_hadamard_int2_crushes_heavy_tailed_transformer_outliers(self) -> None:
        torch.manual_seed(7)
        w = torch.randn(128, 256) * 0.05
        w[:, [3, 19, 77, 144]] *= 20.0  # extreme 20x outlier channels!
        x = torch.randn(16, 256)
        y_true = x @ w.T

        q_plain = quantize_matrix_hadamard_int2(w, group_size=64, use_hadamard=False)
        q_had = quantize_matrix_hadamard_int2(w, group_size=64, use_hadamard=True, calib_inputs=x)

        # Kurtosis must drop dramatically after FWHT incoherence!
        self.assertLess(q_had["kurtosis_after"], q_had["kurtosis_before"] * 0.25)
        y_plain = matmul_hadamard_int2_lut(x, q_plain)
        y_had = matmul_hadamard_int2_lut(x, q_had)
        mse_plain = float(torch.mean((y_plain - y_true) ** 2).item())
        mse_had = float(torch.mean((y_had - y_true) ** 2).item())
        self.assertLess(mse_had, mse_plain * 0.5)
        self.assertGreater(q_had["cosine"], 0.90)

    def test_hadamard_int2_kv_cache_and_4m_spark_profile(self) -> None:
        torch.manual_seed(13)
        q = torch.randn(2, 16, 256)
        k = torch.randn(64, 2, 256)
        v = torch.randn(64, 2, 256)
        k[:, :, [0, 1, 128, 129]] *= 10.0  # RoPE outliers

        k_rep = k.repeat_interleave(8, dim=1)
        v_rep = v.repeat_interleave(8, dim=1)
        ref = torch.einsum("hqt,thd->qhd", torch.softmax(torch.einsum("qhd,thd->hqt", q, k_rep) / math.sqrt(256), dim=-1), v_rep)

        cache = HadamardInt2KVCache(head_dim=256, group_size=32)
        cache.append(k, v)
        out = cache.attend(q)
        cos = float(torch.nn.functional.cosine_similarity(out.reshape(1, -1), ref.reshape(1, -1)).item())
        self.assertGreater(cos, 0.93)

        # Verify 4,194,304-token (4M!) Spark Omni profile fits comfortably in 128 GB!
        b4m = compute_spark_1m_budget("spark_4m_hadamard_int2_omni", spark_ram_gb=128.0)
        self.assertTrue(b4m["fits_spark_128gb"])
        self.assertLess(b4m["total_resident_gb"], 75.0)

    def test_woodbury_natural_gradient_matches_exact_dense_fisher_inverse(self) -> None:
        torch.manual_seed(23)
        grads = [torch.randn(192) for _ in range(10)]
        nat, info = woodbury_natural_gradient_step(grads, damping=0.05, kl_trust_radius=None)

        g_mat = torch.stack(grads, dim=0)
        f_mat = (g_mat.T @ g_mat) / 10.0 + 0.05 * torch.eye(192)
        exact = torch.linalg.solve(f_mat, g_mat.mean(dim=0))
        self.assertLess(float((nat - exact).abs().max().item()), 1e-4)

        # Trust-region scaling must strictly obey sqrt(dtheta^T F dtheta) <= delta!
        nat_tr, tr_info = woodbury_natural_gradient_step(grads, damping=0.05, kl_trust_radius=0.02)
        g_step = g_mat @ nat_tr
        actual_kl = math.sqrt(float(torch.dot(g_step, g_step).item() / 10.0))
        self.assertLessEqual(actual_kl, 0.02 + 1e-5)

    def test_randomized_svd_fast_and_gf2_exact_solver(self) -> None:
        torch.manual_seed(29)
        a = torch.randn(256, 256)
        a = torch.randn(256, 16) @ torch.randn(16, 256) + 0.02 * a
        _, s_ex, _ = torch.linalg.svd(a, full_matrices=False)
        _, s_rd, _ = randomized_svd_fast(a, rank=16, oversample=8, n_iter=2)
        self.assertLess(float((s_ex[:16] - s_rd).abs().max().item() / float(s_ex[0].item())), 1e-3)

        rng = np.random.default_rng(77)
        a_bits = rng.integers(0, 2, size=(120, 128), dtype=np.uint8)
        x_true = rng.integers(0, 2, size=(128,), dtype=np.uint8)
        b_bits = (a_bits @ x_true) & 1
        res = GF2ParityInvariantSolver.solve_linear_gf2(a_bits, b_bits)
        self.assertTrue(res["consistent"])
        self.assertTrue(res["verified_exact"])
        # Every nullspace basis vector v must satisfy A v == 0 (mod 2)!
        for v in res["nullspace_basis"]:
            self.assertTrue(np.all(((a_bits @ v) & 1) == 0))


if __name__ == "__main__":
    unittest.main()
