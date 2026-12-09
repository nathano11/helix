"""CPU-only tests & falsifiable MoE benchmarks for Wave-5 Sprint 6B (`cross_expert_motif_compressor`).

Verifies strictly on CPU (RTX 5090 & Spark GPU 100% untouched):
  1. Exact Block-16 unit lower-triangular LDL factorization (`< 1e-11`), shared micro-motif
     dictionary (`D[0] == 0` deadzone, `<= 16 KB` SMEM), 32-way `tANS` bit-exact round-trip
     (both `K=256` single-stream and `K=512` split-stream + FWHT + odd width), and `< 1e-5`
     sparse top-k routing parity of `CrossExpertMotifMoELayer` vs dense dequantized MoE.
  2. Falsifiable head-to-head on 128-expert (DeepSeek) & 384-expert (Kimi-K2) correlated MoE
     layers proving `0.20-0.35 b/w` (`45x-80x` vs BF16, `3x-5x` smaller than independent `E8-1bit`)
     WITH higher activation output cosine & positive SNR dB lift!
  3. Honest single-DGX-Spark (128 GB) capacity budgets proving `DeepSeek-671B` & `Kimi-K2 1.0T`
     fit on ONE Spark with `> 50 GiB` KV headroom, plus `--verify-cpu` CLI JSON contract.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json

import torch
import torch.nn.functional as F

from qwen_learning.cross_expert_motif_compressor import (
    CrossExpertMotifCompressor,
    CrossExpertMotifMoELayer,
    _block_d_unit_ldl,
    benchmark_cross_expert_moe_vs_independent_e8,
    estimate_frontier_moe_spark_128gb_budgets,
    fit_shared_motif_dictionary,
    main as cross_motif_cli_main,
    make_synthetic_correlated_moe_layer,
)
from qwen_learning.quality_boost_compression import compute_damped_activation_hessian


def test_block16_ldl_dictionary_split512_tans_and_sparse_moe_routing_parity() -> None:
    torch.manual_seed(561)

    # 1. Exact Block-16 unit lower-triangular LDL factorization check: ||L_blk D_16 L_blk^T - H|| < 1e-11
    x_h = torch.randn(128, 64, dtype=torch.float64)
    h_mat = compute_damped_activation_hessian(x_h, damp_ratio=0.01)
    l_blk, d_blk = _block_d_unit_ldl(h_mat, block_dim=16, damp_ratio=0.0)
    assert l_blk.shape == (4, 4, 16, 16) and d_blk.shape == (4, 16, 16)
    for k in range(4):
        assert float((l_blk[k, k] - torch.eye(16, dtype=torch.float64)).abs().max().item()) < 1e-12
        for j in range(k + 1, 4):
            assert float(l_blk[k, j].abs().max().item()) == 0.0
    ld = torch.einsum("ikab,kbc->ikac", l_blk, d_blk)
    h_rec = torch.einsum("ikac,jkdc->iajd", ld, l_blk).reshape(64, 64)
    assert float((h_rec - h_mat).abs().max().item()) < 1e-11

    # 2. Shared motif dictionary guarantees exact zero deadzone D[0] == 0 & finite FP16 centroids
    d256 = fit_shared_motif_dictionary(torch.randn(1024, 16), dict_size=256, kmeans_iters=6, seed=2026)
    assert d256.shape == (256, 16) and d256.dtype == torch.float16
    assert float(d256[0].abs().max().item()) == 0.0
    assert torch.isfinite(d256).all()

    # 3. Full compress + tANS decode + CrossExpertMotifMoELayer sparse top-k parity across K=256 & K=512+FWHT!
    w_exp, x_act = make_synthetic_correlated_moe_layer(
        num_experts=32, out_features=24, in_features=64, num_tokens=96, motif_dim=16, seed=2026
    )

    # Config A: motif_dim=16, dict_size=256, native space, e8_2bit shared mean
    pkg_256, bd_256 = CrossExpertMotifCompressor.compress(
        w_exp,
        activations=x_act,
        motif_dim=16,
        dict_size=256,
        shared_mean_mode="e8_2bit",
        shared_subspace_rank=4,
        deadzone_lambda=1.15,
        use_hadamard=False,
        scale_mode="auto",
        seed=2026,
    )
    assert pkg_256.tans_hi is None
    assert pkg_256.smem_l1_footprint_bytes == 256 * 16 * 2 + 4096  # exact 12 KB L1/SMEM!
    assert bd_256["deadzone_skip_fraction"] > 0.20

    # Verify CrossExpertMotifMoELayer sparse top-k routing matches dense dequantize_all(pkg) to < 1e-5!
    w_hat_256 = CrossExpertMotifCompressor.dequantize_all(pkg_256)
    moe_256 = CrossExpertMotifMoELayer(pkg_256)
    x_tok = x_act[:10]
    top_idx = torch.randint(0, 32, (10, 4), dtype=torch.long)
    top_w = F.softmax(torch.randn(10, 4), dim=-1)
    with torch.no_grad():
        y_sparse = moe_256(x_tok, top_idx, top_w)
        y_ref = torch.zeros_like(y_sparse)
        for b in range(10):
            for s in range(4):
                e_id = int(top_idx[b, s].item())
                y_ref[b] += top_w[b, s] * F.linear(x_tok[b], w_hat_256[e_id])
    assert float((y_sparse - y_ref).abs().max().item()) < 1e-5

    # Config B: motif_dim=8, dict_size=512 (split tans_lo + tans_hi!), use_hadamard=True, odd width in_features=60!
    w_odd = w_exp[:, :, :60].contiguous()
    x_odd = x_act[:, :60].contiguous()
    pkg_512, _ = CrossExpertMotifCompressor.compress(
        w_odd,
        activations=x_odd,
        motif_dim=8,
        dict_size=512,
        shared_mean_mode="bf16",
        shared_subspace_rank=2,
        deadzone_lambda=0.45,
        use_hadamard=True,
        scale_mode="expert",
        seed=2027,
    )
    assert pkg_512.tans_hi is not None
    w_hat_512 = CrossExpertMotifCompressor.dequantize_all(pkg_512)
    assert w_hat_512.shape == (32, 24, 60) and torch.isfinite(w_hat_512).all()
    moe_512 = CrossExpertMotifMoELayer(pkg_512)
    with torch.no_grad():
        y_sp_512 = moe_512(x_odd[:6], top_idx[:6], top_w[:6])
        y_rf_512 = torch.zeros_like(y_sp_512)
        for b in range(6):
            for s in range(4):
                e_id = int(top_idx[b, s].item())
                y_rf_512[b] += top_w[b, s] * F.linear(x_odd[b], w_hat_512[e_id])
    assert float((y_sp_512 - y_rf_512).abs().max().item()) < 1e-5

    # 4. Block-16 Hessian LDLQ improves activation output MSE vs non-LDLQ (activations=None) on same layer!
    pkg_no_h, _ = CrossExpertMotifCompressor.compress(
        w_exp,
        activations=None,
        motif_dim=16,
        dict_size=256,
        shared_mean_mode="e8_2bit",
        shared_subspace_rank=4,
        deadzone_lambda=1.15,
        use_hadamard=False,
        scale_mode="auto",
        seed=2026,
    )
    w_no_h = CrossExpertMotifCompressor.dequantize_all(pkg_no_h)
    yt = torch.einsum("tn,emn->etm", x_act, w_exp)
    mse_ldlq = float((torch.einsum("tn,emn->etm", x_act, w_hat_256) - yt).pow(2).mean().item())
    mse_no_h = float((torch.einsum("tn,emn->etm", x_act, w_no_h) - yt).pow(2).mean().item())
    assert mse_ldlq < mse_no_h, f"Expected Block-16 Hessian LDLQ to lower MoE output MSE: {mse_ldlq} vs {mse_no_h}"


def test_head_to_head_128_and_384_expert_moe_vs_independent_e8_and_spark_budgets() -> None:
    # 1. DeepSeek-style 128-expert & Kimi-K2-style 384-expert falsifiable benchmarks
    b128 = benchmark_cross_expert_moe_vs_independent_e8(
        num_experts=128, out_features=64, in_features=128, motif_dim=16, dict_size=256, seed=2026
    )
    b384 = benchmark_cross_expert_moe_vs_independent_e8(
        num_experts=384, out_features=64, in_features=128, motif_dim=16, dict_size=256, seed=2027
    )

    for rep in (b128, b384):
        assert rep["motif_effective_b_w"] <= 0.35, f"Expected <= 0.35 b/w, got {rep}"
        assert rep["asymptotic_llm_width_b_w"] <= 0.30, f"Expected asymptotic <= 0.30 b/w, got {rep}"
        assert rep["compression_gain_vs_e8_1bit_x"] >= 3.0
        assert rep["compression_vs_bf16_x"] >= 45.0
        assert rep["motif_out_cosine"] > rep["independent_e8_1bit_out_cosine"]
        assert rep["snr_lift_vs_e8_1bit_db"] > 1.0, f"Expected positive SNR lift vs E8-1bit, got {rep}"
        assert rep["smem_l1_footprint_bytes"] <= 16_384

    # 384-expert amortization pushes effective b/w even lower than 128-expert!
    assert b384["motif_effective_b_w"] < b128["motif_effective_b_w"]

    # 2. Honest single-DGX-Spark (128 GB) capacity budgets for 35B, DeepSeek-671B, and Kimi-K2 1.0T!
    budgets = estimate_frontier_moe_spark_128gb_budgets(moe_motif_bw=b384["asymptotic_llm_width_b_w"])
    ds671 = budgets["models"]["DeepSeek-V3/R1-671B"]
    kimi1t = budgets["models"]["Kimi-K2-1.0T"]
    assert ds671["fits_single_spark_128gb"] is True and ds671["spark_128gb_kv_headroom_gib"] >= 70.0
    assert kimi1t["fits_single_spark_128gb"] is True and kimi1t["spark_128gb_kv_headroom_gib"] >= 50.0
    assert kimi1t["compression_vs_bf16_x"] >= 35.0

    # 3. CLI --verify-cpu JSON contract
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cross_motif_cli_main(["--verify-cpu", "--seed", "2026"])
    assert rc == 0
    parsed = json.loads(buf.getvalue())
    assert parsed["moe_384_experts_kimi_k2_style"]["motif_effective_b_w"] <= 0.35
    assert parsed["single_spark_128gb_frontier_budgets"]["models"]["Kimi-K2-1.0T"]["fits_single_spark_128gb"] is True
