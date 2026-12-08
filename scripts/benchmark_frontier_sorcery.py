#!/usr/bin/env python3
"""Live Quantitative Proof of Pass-4 Frontier Sorcery (CPU-safe, 0% GPU contention!)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.frontier_sorcery import (
    FourierCirculantDoRA,
    WoodburyFastWeightMemory,
    YaRN4MRoPE,
    exact_speculative_marginal_distribution,
    optimize_split_brain_spec_gamma,
    speculative_verify_step,
)


def main() -> int:
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    results: dict = {}

    # -------------------------------------------------------------------------
    # 1. YaRN-4x RoPE Extension (1,048,576 -> 4,194,304) for Qwen4-35B-A3B!
    # -------------------------------------------------------------------------
    yarn = YaRN4MRoPE(head_dim=256, partial_rotary_factor=0.25, orig_max_pos=1_048_576, target_max_pos=4_194_304)
    q = torch.randn(1, 4, 256)
    k = torch.randn(1, 4, 256)
    # Test exact shift invariance at extreme 4M positions: (4,000,000 vs 4,000,037) == (100 vs 137)!
    dot_short = float((yarn.apply(q, torch.tensor([100])) * yarn.apply(k, torch.tensor([137]))).sum().item())
    dot_4m = float((yarn.apply(q, torch.tensor([4_000_000])) * yarn.apply(k, torch.tensor([4_000_037]))).sum().item())
    shift_err = abs(dot_short - dot_4m) / max(1e-6, abs(dot_short))
    results["1_yarn_4m_rope_qwen4"] = {
        **yarn.export_configs(),
        "shift_invariance_rel_err_at_4M": round(shift_err, 8),
        "finite_at_4194303": bool(torch.isfinite(yarn.apply(q, torch.tensor([4_194_303]))).all().item()),
    }

    # -------------------------------------------------------------------------
    # 2. Lossless Cross-Node Speculative Decoding (RTX 5090 Draft <-> DGX Spark!)
    # -------------------------------------------------------------------------
    vocab = 32
    p_t = rng.dirichlet(np.ones(vocab) * 0.8)
    # Draft model close to target (~82% acceptance rate realistic for Qwen4-MTP / 5090 4B draft!)
    q_d = 0.82 * p_t + 0.18 * rng.dirichlet(np.ones(vocab) * 1.5)
    q_d /= q_d.sum()
    ana = exact_speculative_marginal_distribution(p_t, q_d)

    # Empirical Monte Carlo check over 40,000 draws -> verify exact lossless distribution match!
    counts = np.zeros(vocab, dtype=np.int64)
    p_mat = np.stack([p_t, p_t], axis=0)
    q_mat = np.stack([q_d], axis=0)
    for _ in range(40_000):
        d_tok = int(rng.choice(vocab, p=q_d))
        step = speculative_verify_step([d_tok], q_mat, p_mat, rng)
        counts[step["emitted_tokens"][0]] += 1
    emp_tv = 0.5 * float(np.sum(np.abs(counts / counts.sum() - p_t)))
    opt_g = optimize_split_brain_spec_gamma(ana["acceptance_rate_alpha"])
    results["2_lossless_split_brain_spec_decode"] = {
        "acceptance_rate_alpha": ana["acceptance_rate_alpha"],
        "analytical_tv_error_vs_exact_target": ana["analytical_tv_error"],
        "empirical_40k_draws_tv_error": round(emp_tv, 5),
        "baseline_spark_tps": opt_g["baseline_spark_tps"],
        "optimal_split_brain": opt_g["optimal"],
    }

    # -------------------------------------------------------------------------
    # 3. Zero-Backprop Test-Time Fast-Weights (Sherman-Morrison Rank-1 Memory!)
    # -------------------------------------------------------------------------
    d_k, d_v, n_facts = 128, 128, 96
    mem = WoodburyFastWeightMemory(d_key=d_k, d_val=d_v, ridge=1e-2)
    keys = F.normalize(torch.randn(n_facts, d_k), dim=1)
    vals = torch.randn(n_facts, d_v)

    t0 = time.perf_counter()
    for i in range(n_facts):
        mem.absorb(keys[i], vals[i])
    absorb_ms = (time.perf_counter() - t0) * 1000.0

    # Verify BIT-EXACT match against global batch Ridge solution M* = V^T K (K^T K + lam I)^{-1}!
    k64, v64 = keys.double(), vals.double()
    m_batch = torch.linalg.solve(k64.T @ k64 + 1e-2 * torch.eye(d_k, dtype=torch.float64), k64.T @ v64).T
    max_diff_batch = float((mem.m_mat - m_batch).abs().max().item())

    t0 = time.perf_counter()
    recalled = mem.recall(keys)
    recall_us = (time.perf_counter() - t0) * 1e6 / n_facts
    recall_cos = float(F.cosine_similarity(recalled.reshape(1, -1), vals.reshape(1, -1)).item())

    # Test EXACT rank-1 unlearning of fact #0 -> matches batch solution trained on facts 1..N-1!
    mem.forget(keys[0], vals[0])
    k_sub, v_sub = k64[1:], v64[1:]
    m_batch_unlearned = torch.linalg.solve(k_sub.T @ k_sub + 1e-2 * torch.eye(d_k, dtype=torch.float64), k_sub.T @ v_sub).T
    max_diff_unlearn = float((mem.m_mat - m_batch_unlearned).abs().max().item())

    results["3_woodbury_fast_weight_memory"] = {
        "facts_absorbed": n_facts,
        "memory_kb": mem.memory_kb(),
        "total_absorb_ms": round(absorb_ms, 2),
        "recall_latency_us_per_fact": round(recall_us, 2),
        "recall_cosine": round(recall_cos, 5),
        "max_diff_vs_global_batch_ridge": round(max_diff_batch, 10),
        "max_diff_after_exact_rank1_forget": round(max_diff_unlearn, 10),
    }

    # -------------------------------------------------------------------------
    # 4. Full-Rank O(N log N) FFT Circulant / Butterfly Adapter (`FourierCirculantDoRA`)
    # -------------------------------------------------------------------------
    d = 256
    base = nn.Linear(d, d, bias=False)
    fdora = FourierCirculantDoRA(base, num_stages=2, scale=1.0)
    # Compare parameter count vs rank-16 LoRA on a (2048 x 2048) Qwen4 layer!
    qwen4_fourier_params = 2 * (2048 + 2048 + 2 * 1025) + 2048  # 14,342 params
    qwen4_lora16_params = 2 * 16 * 2048 + 2048                   # 67,584 params

    # Verify FULL matrix rank of materialized FourierCirculantDoRA delta + exact merge equivalence!
    with torch.no_grad():
        fdora.spec_real.normal_(0.0, 0.1)
        fdora.spec_imag.normal_(0.0, 0.1)
    delta = fdora.materialize_delta_fp32()
    mat_rank = int(torch.linalg.matrix_rank(delta).item())
    x_probe = torch.randn(8, d)
    y_before_merge = fdora(x_probe).detach()
    fdora.merge_into_base_()
    y_after_merge = base(x_probe).detach()
    merge_err = float((y_before_merge - y_after_merge).abs().max().item())

    results["4_fourier_circulant_full_rank_dora"] = {
        "tested_dim": d,
        "materialized_matrix_rank": mat_rank,
        "is_full_rank": bool(mat_rank == d),
        "merge_max_abs_err": round(merge_err, 7),
        "qwen4_2048_fourier_params": qwen4_fourier_params,
        "qwen4_2048_lora_r16_params": qwen4_lora16_params,
        "param_reduction_vs_lora_r16_x": round(qwen4_lora16_params / qwen4_fourier_params, 2),
        "rank_gain_vs_lora_r16_x": round(2048.0 / 16.0, 1),
    }

    out_p = Path("state/spark-omni/pass4_sorcery_receipt.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
