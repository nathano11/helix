#!/usr/bin/env python3
"""Live Quantitative Proof of All 5 HELIX Matrix Shortcuts (CPU-safe, 0% GPU contention!)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.matrix_shortcuts import (
    GF2ParityInvariantSolver,
    HadamardInt2KVCache,
    matmul_hadamard_int2_lut,
    quantize_matrix_hadamard_int2,
    randomized_svd_fast,
    woodbury_natural_gradient_step,
)
from qwen_learning.spark_omni_brain import compute_spark_1m_budget


def main() -> int:
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    results: dict = {}

    # -------------------------------------------------------------------------
    # 1. BARRIER SMASH 1: Hadamard-Incoherent int2 vs Plain int2 on Outlier Weights!
    # -------------------------------------------------------------------------
    m, n = 512, 1024
    w = torch.randn(m, n) * 0.05
    # Inject realistic transformer outlier channels (18x RMS spikes in 1.5% of columns!)
    outlier_cols = rng.choice(n, size=16, replace=False)
    w[:, outlier_cols] *= 18.0
    x_calib = torch.randn(24, n)
    x_test = torch.randn(16, n)
    y_true = x_test @ w.T

    q_plain = quantize_matrix_hadamard_int2(w, group_size=64, use_hadamard=False, calib_inputs=None)
    q_had = quantize_matrix_hadamard_int2(w, group_size=64, use_hadamard=True, calib_inputs=x_calib)
    y_plain = matmul_hadamard_int2_lut(x_test, q_plain)
    y_had = matmul_hadamard_int2_lut(x_test, q_had)

    out_mse_plain = float(torch.mean((y_plain - y_true) ** 2).item())
    out_mse_had = float(torch.mean((y_had - y_true) ** 2).item())
    out_cos_plain = float(torch.nn.functional.cosine_similarity(y_plain.reshape(1, -1), y_true.reshape(1, -1)).item())
    out_cos_had = float(torch.nn.functional.cosine_similarity(y_had.reshape(1, -1), y_true.reshape(1, -1)).item())
    results["1_hadamard_int2_outliers"] = {
        "shape": [m, n],
        "kurtosis_before": q_had["kurtosis_before"],
        "kurtosis_after_fwht": q_had["kurtosis_after"],
        "plain_int2_weight_cos": q_plain["cosine"],
        "hadamard_int2_weight_cos": q_had["cosine"],
        "plain_int2_output_cos": round(out_cos_plain, 5),
        "hadamard_int2_output_cos": round(out_cos_had, 5),
        "output_mse_reduction_x": round(out_mse_plain / max(1e-12, out_mse_had), 2),
        "compression_vs_bf16": q_had["compression_vs_bf16"],
    }

    # -------------------------------------------------------------------------
    # 2. BARRIER SMASH 2: HadamardInt2KVCache (Qwen4 head_dim=256, 2.81 GiB/1M -> 4M Spark!)
    # -------------------------------------------------------------------------
    t_len, h_q, h_kv, head_dim = 256, 16, 2, 256
    q_att = torch.randn(4, h_q, head_dim)
    k_att = torch.randn(t_len, h_kv, head_dim)
    v_att = torch.randn(t_len, h_kv, head_dim)
    # Inject RoPE channel outliers on Keys (classic 2-bit KV failure mode!)
    k_att[:, :, [0, 1, 64, 65, 128, 129]] *= 12.0

    # Exact FP32 reference GQA attention
    k_rep = k_att.repeat_interleave(h_q // h_kv, dim=1)
    v_rep = v_att.repeat_interleave(h_q // h_kv, dim=1)
    ref_scores = torch.einsum("qhd,thd->hqt", q_att, k_rep) / math.sqrt(head_dim)
    ref_out = torch.einsum("hqt,thd->qhd", torch.softmax(ref_scores, dim=-1), v_rep)

    kv_cache = HadamardInt2KVCache(head_dim=256, group_size=32)
    kv_cache.append(k_att, v_att)
    had_out = kv_cache.attend(q_att)
    kv_cos = float(torch.nn.functional.cosine_similarity(had_out.reshape(1, -1), ref_out.reshape(1, -1)).item())

    spark_4m = compute_spark_1m_budget("spark_4m_hadamard_int2_omni")
    results["2_hadamard_int2_4m_kv_cache"] = {
        "qwen4_head_dim": 256,
        "rope_outlier_attention_cosine": round(kv_cos, 5),
        "qwen4_1m_kv_gib": HadamardInt2KVCache.qwen4_context_gib(1_048_576),
        "qwen4_4m_kv_gib": HadamardInt2KVCache.qwen4_context_gib(4_194_304),
        "spark_4m_omni_profile": {
            "total_resident_gb": spark_4m["total_resident_gb"],
            "free_headroom_gb": spark_4m["free_headroom_gb"],
            "fits_128gb": spark_4m["fits_spark_128gb"],
            "compression_vs_uncompressed": spark_4m["overall_compression_ratio"],
        },
    }

    # -------------------------------------------------------------------------
    # 3. BARRIER SMASH 3: Exact Matrix-Free Woodbury Natural Gradient (P=262,144, B=16!)
    # -------------------------------------------------------------------------
    p_dim, b_sz = 262_144, 16
    micro_g = [torch.randn(p_dim) * 0.01 for _ in range(b_sz)]
    t0 = time.perf_counter()
    nat_step, nat_info = woodbury_natural_gradient_step(micro_g, damping=1e-2, kl_trust_radius=0.05)
    t_nat_ms = (time.perf_counter() - t0) * 1000.0
    # Verify exact algebraic equality against dense Woodbury residual on P=256!
    small_g = [torch.randn(256) for _ in range(12)]
    s_nat, _ = woodbury_natural_gradient_step(small_g, damping=0.1, kl_trust_radius=None)
    g_m = torch.stack(small_g, dim=0)
    f_dense = (g_m.T @ g_m) / 12.0 + 0.1 * torch.eye(256)
    s_exact = torch.linalg.solve(f_dense, g_m.mean(dim=0))
    exact_err = float((s_nat - s_exact).abs().max().item())
    results["3_woodbury_natural_gradient"] = {
        **nat_info,
        "solve_ms_for_262k_params": round(t_nat_ms, 2),
        "exact_max_diff_vs_dense_fisher_inv": round(exact_err, 8),
    }

    # -------------------------------------------------------------------------
    # 4. BARRIER SMASH 4: Randomized Subspace SVD Speedup on (1024 x 1024)
    # -------------------------------------------------------------------------
    big_w = torch.randn(1024, 1024)
    # Low-rank + noise spectrum realistic for weight deltas / router updates
    u_gt = torch.randn(1024, 32)
    v_gt = torch.randn(32, 1024)
    big_w = u_gt @ v_gt + 0.05 * big_w
    t0 = time.perf_counter()
    u_ex, s_ex, vh_ex = torch.linalg.svd(big_w, full_matrices=False)
    t_exact_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    u_rd, s_rd, vh_rd = randomized_svd_fast(big_w, rank=32, oversample=8, n_iter=2)
    t_rand_ms = (time.perf_counter() - t0) * 1000.0
    rel_s_err = float((s_ex[:32] - s_rd).abs().max().item() / float(s_ex[0].item()))
    results["4_randomized_subspace_svd"] = {
        "shape": [1024, 1024],
        "rank": 32,
        "exact_svd_ms": round(t_exact_ms, 2),
        "rand_svd_ms": round(t_rand_ms, 2),
        "speedup_x": round(t_exact_ms / max(1e-3, t_rand_ms), 2),
        "max_rel_singular_val_err": round(rel_s_err, 6),
    }

    # -------------------------------------------------------------------------
    # 5. BARRIER SMASH 5: Word-Parallel Exact GF(2) 256-Variable XOR-SAT Solver
    # -------------------------------------------------------------------------
    n_vars = 256
    a_bits = rng.integers(0, 2, size=(240, n_vars), dtype=np.uint8)
    x_true = rng.integers(0, 2, size=(n_vars,), dtype=np.uint8)
    b_bits = (a_bits @ x_true) & 1
    t0 = time.perf_counter()
    gf2_res = GF2ParityInvariantSolver.solve_linear_gf2(a_bits, b_bits)
    t_gf2_ms = (time.perf_counter() - t0) * 1000.0
    results["5_gf2_parity_solver"] = {
        "vars": n_vars,
        "clauses": 240,
        "consistent": gf2_res["consistent"],
        "verified_exact": gf2_res["verified_exact"],
        "rank": gf2_res["rank"],
        "nullspace_dim": gf2_res["nullspace_dim"],
        "solve_ms": round(t_gf2_ms, 3),
    }

    out_p = Path("state/spark-omni/matrix_shortcuts_receipt.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
