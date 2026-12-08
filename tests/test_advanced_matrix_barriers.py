"""Tests for Pass-3 Matrix Barrier Smashers (Residual Hadamard-int2, 1-Bit XNOR 4M Indexer, Nullspace DoRA, Hungarian MoE)."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.advanced_matrix_barriers import (
    OrthogonalNullspaceProjector,
    XNORPopcnt4MIndexer,
    matmul_hadamard_int2_plus_residual,
    quantize_hadamard_int2_plus_residual,
    spectral_merge_redundant_moe_experts,
)
from qwen_learning.ultimate_adapters import DoRArsLoRALinear


class TestAdvancedMatrixBarriers(unittest.TestCase):
    def test_hadamard_int2_plus_svd_residual_beats_gaussian_2bit_floor(self) -> None:
        torch.manual_seed(7)
        w = (torch.randn(192, 256) @ torch.randn(256, 256)) * 0.0  # placeholder
        w = (torch.randn(192, 16) @ torch.randn(16, 256)) * 0.05 + torch.randn(192, 256) * 0.02
        w[:, [5, 41, 128]] *= 15.0
        x = torch.randn(12, 256)
        y_true = x @ w.T

        q = quantize_hadamard_int2_plus_residual(w, residual_rank=16, group_size=64, calib_inputs=x)
        self.assertGreater(q["residual_cosine"], q["base_cosine"] + 0.02)
        self.assertGreater(q["residual_cosine"], 0.97)
        y_q = matmul_hadamard_int2_plus_residual(x, q)
        self.assertGreater(float(F.cosine_similarity(y_q.reshape(1, -1), y_true.reshape(1, -1)).item()), 0.97)

    def test_xnor_popcnt_4m_indexer_recalls_needle_and_matches_dense_attention(self) -> None:
        torch.manual_seed(19)
        t_len, h_q, h_kv, d = 1024, 4, 2, 256
        k = torch.randn(t_len, h_kv, d)
        v = torch.randn(t_len, h_kv, d)
        q = torch.randn(1, h_q, d)
        pos = 617
        k[pos, 0] = q[0, 0] * 4.0
        k[pos, 1] = q[0, 2] * 4.0
        v[pos] = torch.ones(h_kv, d) * 6.0

        idx = XNORPopcnt4MIndexer(head_dim=256)
        idx.append(k, v)
        out_sp, pre = idx.attend_sparse(q, budget_k=32)
        self.assertIn(pos, pre["indices"][0, 0].tolist())
        self.assertIn(pos, pre["indices"][0, 2].tolist())
        self.assertEqual(pre["bandwidth_reduction_x"], 32.0)

        k_rep = k.repeat_interleave(2, dim=1)
        v_rep = v.repeat_interleave(2, dim=1)
        ref = torch.einsum("hqt,thd->qhd", torch.softmax(torch.einsum("qhd,thd->hqt", q, k_rep) / math.sqrt(d), dim=-1), v_rep)
        # On the selective needle heads (head 0 and head 2), 2-bit Value retrieval hits near the 2-bit Lloyd-Max bound (~0.93-0.94)!
        cos_h0 = float(F.cosine_similarity(out_sp[0, 0].unsqueeze(0), ref[0, 0].unsqueeze(0)).item())
        cos_h2 = float(F.cosine_similarity(out_sp[0, 2].unsqueeze(0), ref[0, 2].unsqueeze(0)).item())
        self.assertGreater(cos_h0, 0.92)
        self.assertGreater(cos_h2, 0.92)

        b4m = XNORPopcnt4MIndexer.qwen4_4m_sketch_budget_mb(4_194_304)
        self.assertLess(b4m["sketch_index_gb"], 3.0)
        self.assertGreater(b4m["scan_bandwidth_reduction_x"], 14.0)

    def test_orthogonal_nullspace_projector_achieves_zero_forgetting_drift(self) -> None:
        torch.manual_seed(41)
        d_in, d_out = 64, 32
        lin = nn.Linear(d_in, d_out, bias=False)
        dora = DoRArsLoRALinear(lin, rank=4, alpha=8.0, dropout=0.0)
        q_orth, _ = torch.linalg.qr(torch.randn(d_in, 24))
        x_a = torch.randn(20, 12) @ q_orth[:, :12].T
        x_b = torch.randn(20, 12) @ q_orth[:, 12:].T
        target_b = x_b @ (torch.randn(d_out, d_in) * 0.25).T

        proj = OrthogonalNullspaceProjector(max_basis_rank=24, energy_threshold=0.9999)
        proj.record_task_activations("m0", x_a)
        proj.project_weight_init_("m0", dora.lora_A)
        opt = torch.optim.SGD([dora.lora_A, dora.lora_B], lr=0.2)
        for _ in range(25):
            opt.zero_grad()
            loss = F.mse_loss(dora(x_b), target_b)
            loss.backward()
            proj.project_gradient_("m0", dora.lora_A.grad)
            opt.step()

        with torch.no_grad():
            # Exact algebraic guarantee: Delta_W_new @ x_a == 0!
            drift_a = float(F.linear(F.linear(x_a, dora.lora_A), dora.lora_B).abs().max().item())
        self.assertLess(drift_a, 1e-5)

    def test_spectral_hungarian_moe_merger_beats_naive_and_protects_heroes(self) -> None:
        torch.manual_seed(55)
        n_exp, d, d_ff = 32, 32, 24
        gw = torch.randn(n_exp, d)
        up = torch.randn(n_exp, d_ff, d) * 0.1
        dn = torch.randn(n_exp, d, d_ff) * 0.1
        for i in range(8):
            perm = torch.randperm(d_ff)
            gw[i + 8] = gw[i] + torch.randn(d) * 0.01
            up[i + 8] = up[i][perm]
            dn[i + 8] = dn[i][:, perm]

        heroes = list(range(24, 32))
        aligned = spectral_merge_redundant_moe_experts(gw, up, dn, target_num_experts=24, protected_experts=heroes, align_permutations=True)
        naive = spectral_merge_redundant_moe_experts(gw, up, dn, target_num_experts=24, protected_experts=heroes, align_permutations=False)
        self.assertTrue(aligned["protected_preserved"])
        self.assertEqual(aligned["final_experts"], 24)

        x = torch.randn(32, d)
        def _run(g, u3, d3):
            p = F.softmax(x @ g.T, dim=-1)
            tw, ti = torch.topk(p, k=4, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)
            out = torch.zeros_like(x)
            for t in range(x.shape[0]):
                for k in range(4):
                    e = int(ti[t, k])
                    out[t] += tw[t, k] * (d3[e] @ F.silu(u3[e] @ x[t]))
            return out

        y0 = _run(gw, up, dn)
        y_al = _run(aligned["gate_weight"], aligned["expert_up_3d"], aligned["expert_down_3d"])
        y_nv = _run(naive["gate_weight"], naive["expert_up_3d"], naive["expert_down_3d"])
        cos_al = float(F.cosine_similarity(y_al.reshape(1, -1), y0.reshape(1, -1)).item())
        cos_nv = float(F.cosine_similarity(y_nv.reshape(1, -1), y0.reshape(1, -1)).item())
        self.assertGreater(cos_al, 0.98)
        self.assertGreater(cos_al, cos_nv)


if __name__ == "__main__":
    unittest.main()
