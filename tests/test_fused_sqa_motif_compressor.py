"""Wave 11D CPU tests for `FusedSQAMotifCompressor` (Motif -> SQA -> Riemannian Spin(8) -> Haar Wavelet)."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.cross_expert_motif_compressor import (
    CrossExpertMotifCompressor,
    make_synthetic_correlated_moe_layer,
)
from qwen_learning.fused_sqa_motif_compressor import (
    FusedSQAMotifCompressor,
    FusedSQAMotifConfig,
    FusedSQAMotifMoELayer,
    benchmark_fused_sqa_motif_pipeline,
    estimate_fused_sqa_motif_model_projections,
)


def _make_smooth_correlated_activations(num_tokens: int, dim: int, seed: int = 77) -> torch.Tensor:
    """Piecewise-smooth correlated activations where Haar wavelet compacts >95% energy into <25% channels."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    t = torch.linspace(0.0, 2.0 * math.pi, dim, dtype=torch.float32)
    basis = torch.stack(
        [
            torch.ones(dim),
            torch.sin(t),
            torch.cos(t),
            torch.sin(2.0 * t),
            torch.cos(2.0 * t),
            torch.sign(torch.sin(t)),
        ],
        dim=0,
    )  # (6, D)
    coeffs = torch.randn((num_tokens, basis.shape[0]), generator=gen, dtype=torch.float32)
    return (coeffs @ basis) + 0.01 * torch.randn((num_tokens, dim), generator=gen, dtype=torch.float32)


def test_fused_sqa_motif_strict_monotone_and_under_0p30_bpw() -> None:
    """Prove Motif -> +SQA -> +Riemannian Spin(8) strictly improves SNR & cosine at <= 0.30 b/w."""
    w_exp, x_act = make_synthetic_correlated_moe_layer(
        num_experts=128,
        out_features=64,
        in_features=128,
        num_tokens=128,
        shared_rank=6,
        motif_dim=16,
        seed=2026,
    )
    eval_ids = list(range(0, 128, 16))  # 8 evenly spaced experts

    cfg = FusedSQAMotifConfig(
        motif_dim=16,
        dict_size=128,
        shared_mean_mode="e8_2bit",
        shared_subspace_rank=4,
        deadzone_lambda=1.35,
        use_hadamard=False,
        scale_mode="expert",
        sqa_n_replicas=4,
        sqa_n_sweeps=4,
        sqa_top_frustrated_pairs=12,
        sqa_pair_candidate_k=10,
        sqa_quench_passes=2,
        sqa_preserve_deadzone_rate=True,
        enable_riemannian_healing=True,
        max_adapter_bpw=0.05,
        heal_steps=30,
        heal_rotor_group_size=4,
        heal_enable_spin8_out=True,
        heal_enable_spin8_in=True,
        seed=2026,
    )

    pkg, rep = FusedSQAMotifCompressor.compress(
        w_exp,
        activations=x_act,
        config=cfg,
        heal_expert_ids=eval_ids,
        eval_expert_ids=eval_ids,
    )

    s1 = pkg.stage_metrics["stage1_cross_expert_motif"]
    s2 = pkg.stage_metrics["stage2_sqa_annealed"]
    s3 = pkg.stage_metrics["stage3_riemannian_healed"]

    # 1. Strict monotone never-worse guarantee at every stage
    assert pkg.monotone_verified is True
    assert rep["monotone_verified"] is True
    assert s2.out_snr_db >= s1.out_snr_db
    assert s2.out_cosine >= s1.out_cosine
    assert s3.out_snr_db >= s2.out_snr_db
    assert s3.out_cosine >= s2.out_cosine

    # 2. Strictly higher SNR & output cosine than raw CrossExpertMotif alone!
    assert s3.out_snr_db > s1.out_snr_db, f"Expected Stage 3 SNR ({s3.out_snr_db}) > Stage 1 ({s1.out_snr_db})"
    assert s3.out_cosine > s1.out_cosine, f"Expected Stage 3 cos ({s3.out_cosine}) > Stage 1 ({s1.out_cosine})"
    assert s2.out_snr_db > s1.out_snr_db, f"Expected Stage 2 SQA SNR ({s2.out_snr_db}) > Stage 1 ({s1.out_snr_db})"

    # 3. Exact byte accounting & <= 0.30 b/w total (and <= 0.05 b/w healing adapters!)
    bd = pkg.byte_breakdown()
    assert bd["byte_accounting_exact"] is True
    assert bd["exact_component_sum_bytes"] == pkg.total_bytes
    assert pkg.motif_base_bytes + pkg.healing_adapter_bytes == pkg.total_bytes
    assert pkg.healing_adapter_bpw <= 0.05
    assert pkg.effective_bits_per_weight <= 0.30, f"Effective b/w {pkg.effective_bits_per_weight} > 0.30"
    assert rep["sqa_telemetry"]["extra_adapter_bytes"] == 0
    assert rep["sqa_telemetry"]["monotone_per_expert_verified"] is True
    assert rep["healing_telemetry"]["accepted_count"] >= 1


def test_sqa_stage_alone_beats_cross_expert_motif_at_zero_extra_adapter_bits() -> None:
    """Prove Stage 2 SQA coupled-pair annealing alone beats raw CrossExpertMotif with 0 extra adapter bytes."""
    w_exp, x_act = make_synthetic_correlated_moe_layer(
        num_experts=32,
        out_features=32,
        in_features=128,
        num_tokens=96,
        shared_rank=4,
        motif_dim=16,
        seed=1337,
    )
    cfg = FusedSQAMotifConfig(
        motif_dim=16,
        dict_size=128,
        shared_mean_mode="e8_2bit",
        shared_subspace_rank=4,
        deadzone_lambda=1.25,
        scale_mode="expert",
        enable_sqa=True,
        sqa_n_replicas=4,
        sqa_n_sweeps=4,
        sqa_top_frustrated_pairs=10,
        sqa_quench_passes=2,
        enable_riemannian_healing=False,
        seed=1337,
    )
    pkg, rep = FusedSQAMotifCompressor.compress(w_exp, activations=x_act, config=cfg)

    s1 = pkg.stage_metrics["stage1_cross_expert_motif"]
    s2 = pkg.stage_metrics["stage2_sqa_annealed"]
    assert pkg.healing_adapter_bytes == 0
    assert pkg.monotone_verified is True
    assert s2.out_snr_db > s1.out_snr_db
    assert s2.out_cosine > s1.out_cosine
    assert s2.deadzone_skip_fraction >= s1.deadzone_skip_fraction - 1e-6
    assert rep["sqa_telemetry"]["experts_improved"] > 0
    assert rep["sqa_telemetry"]["extra_adapter_bytes"] == 0


def test_fused_moe_layer_dense_parity_and_haar_wavelet_sparse_forward() -> None:
    """Verify FusedSQAMotifMoELayer exact dense routing + Stage-4 Haar Wavelet sparsity & white-noise guard."""
    w_exp, x_calib = make_synthetic_correlated_moe_layer(
        num_experts=16,
        out_features=32,
        in_features=128,
        num_tokens=64,
        shared_rank=4,
        motif_dim=16,
        seed=9001,
    )
    cfg = FusedSQAMotifConfig(
        motif_dim=16,
        dict_size=128,
        shared_mean_mode="e8_2bit",
        shared_subspace_rank=2,
        deadzone_lambda=1.2,
        scale_mode="expert",
        sqa_n_replicas=2,
        sqa_n_sweeps=2,
        sqa_top_frustrated_pairs=6,
        sqa_quench_passes=1,
        enable_riemannian_healing=True,
        max_adapter_bpw=0.05,
        heal_steps=20,
        heal_rotor_group_size=4,
        seed=9001,
    )
    pkg, _ = FusedSQAMotifCompressor.compress(
        w_exp,
        activations=x_calib,
        config=cfg,
        heal_expert_ids=[0, 1, 2, 3],
        eval_expert_ids=[0, 1, 2, 3],
    )
    layer = FusedSQAMotifMoELayer(pkg, tans_backend="cpu")

    # 1. Exact dense sparse-routed forward parity vs manual per-expert evaluation
    x_smooth = _make_smooth_correlated_activations(12, 128, seed=42)
    e_idx = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]] * 3, dtype=torch.long)
    e_wt = torch.tensor([[0.65, 0.35]] * 12, dtype=torch.float32)

    y_dense, tel_dense = layer(x_smooth, e_idx, e_wt, use_wavelet_sparse=False, return_telemetry=True)
    assert tel_dense["use_wavelet_sparse"] is False
    assert tel_dense["mac_reduction_x"] == 1.0

    w_base = CrossExpertMotifCompressor.dequantize_all(pkg.motif_pkg, tans_backend="cpu")
    y_ref = torch.zeros_like(y_dense)
    for b_i in range(x_smooth.shape[0]):
        for k_i in range(2):
            eid = int(e_idx[b_i, k_i].item())
            ad = pkg.adapters.get(eid)
            if ad is not None and ad.accepted:
                ye = ad.apply_to_output_and_input(x_smooth[b_i : b_i + 1], w_base[eid])
            else:
                ye = F.linear(x_smooth[b_i : b_i + 1], w_base[eid])
            y_ref[b_i : b_i + 1] += ye * e_wt[b_i, k_i]
    assert float((y_dense - y_ref).abs().max().item()) < 1e-4

    # 2. Haar Wavelet sparse forward on smooth correlated activations: >= 50% sparsity & >= 0.990 cosine!
    y_sparse, tel_sparse = layer(
        x_smooth,
        e_idx,
        e_wt,
        use_wavelet_sparse=True,
        target_energy_retention=0.985,
        min_sparsity_gate=0.50,
        return_telemetry=True,
    )
    cos_sparse = float(F.cosine_similarity(y_dense.reshape(-1), y_sparse.reshape(-1), dim=0).item())
    assert tel_sparse["pruning_enabled"] is True
    assert tel_sparse["mean_effective_sparsity"] >= 0.50
    assert tel_sparse["mac_reduction_x"] >= 2.0
    assert cos_sparse >= 0.990, f"Haar sparse cosine {cos_sparse} < 0.990"

    # 3. Mandatory white-noise negative-control safety gate: disables pruning & preserves ~1.0000 cosine!
    gen_wn = torch.Generator(device="cpu").manual_seed(999)
    x_white = torch.randn((12, 128), generator=gen_wn, dtype=torch.float32)
    y_wn_dense = layer(x_white, e_idx, e_wt, use_wavelet_sparse=False)
    y_wn_sparse, tel_wn = layer(
        x_white,
        e_idx,
        e_wt,
        use_wavelet_sparse=True,
        target_energy_retention=0.985,
        min_sparsity_gate=0.50,
        return_telemetry=True,
    )
    cos_wn = float(F.cosine_similarity(y_wn_dense.reshape(-1), y_wn_sparse.reshape(-1), dim=0).item())
    assert tel_wn["pruning_enabled"] is False
    assert "sparsity_below_gate_white_noise_guard" in tel_wn["fallback_reasons"]
    assert cos_wn >= 0.9999


def test_full_model_projections_qwen4_35b_and_kimi_k3p1_pro_2p94t() -> None:
    """Verify full-model projections for Qwen4-35B-A3B and Kimi-K3.1-Pro (2.94T)."""
    proj = estimate_fused_sqa_motif_model_projections(moe_fused_bw=0.24, dense_e8_bw=1.50, embed_head_bw=4.50)
    models = proj["models"]
    assert "Qwen4-35B-A3B" in models
    assert "Kimi-K3.1-Pro-2.94T" in models

    q35 = models["Qwen4-35B-A3B"]
    assert q35["total_params_b"] == 35.0
    assert q35["total_weights_gib"] < 3.0
    assert q35["fits_single_rtx_5090_32gb"] is True
    assert q35["fits_single_spark_128gb"] is True
    assert q35["compression_vs_bf16_x"] > 25.0

    k294 = models["Kimi-K3.1-Pro-2.94T"]
    assert k294["total_params_b"] == 2940.0
    assert k294["routed_moe_params_b"] == 2800.0
    assert k294["moe_weights_gib"] < 85.0
    assert k294["fits_single_spark_128gb"] is True
    assert k294["fits_dual_spark_256gb"] is True
    assert k294["compression_vs_bf16_x"] > 45.0


def test_config_validation_and_benchmark_entrypoint() -> None:
    """Verify config validation errors and benchmark_fused_sqa_motif_pipeline helper."""
    with pytest.raises(ValueError, match="motif_dim"):
        FusedSQAMotifConfig(motif_dim=12)
    with pytest.raises(ValueError, match="max_adapter_bpw"):
        FusedSQAMotifConfig(max_adapter_bpw=0.50)

    out = benchmark_fused_sqa_motif_pipeline(num_experts=128, out_features=64, in_features=128, dict_size=128, eval_experts=4, seed=2026)
    rep = out["report"]
    assert rep["monotone_verified"] is True
    assert rep["byte_breakdown"]["byte_accounting_exact"] is True
    assert rep["byte_breakdown"]["effective_bits_per_weight"] <= 0.30
    assert rep["total_snr_gain_vs_stage1_db"] > 0.0
    assert rep["total_cosine_gain_vs_stage1"] > 0.0
