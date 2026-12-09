"""Rigorous CPU tests for Wave 9B: Unified Compressed-Native `O(1)`-Activation Omni Super-Trainer."""
from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
from qwen_learning.omni_super_trainer import (
    CompressedReversibleOmniBackbone,
    DenseDequantForbiddenError,
    ForbidDenseDequantContext,
    OmniSuperTrainerConfig,
    ZeroDequantHealableE8Linear,
    ZeroDequantLiveSpin8PlasticLayer,
    benchmark_omni_super_trainer,
    estimate_qwen4_35b_omni_rtx5090_vram_budget,
)


def test_forbid_dense_dequant_guard_zero_dequant_wrappers_and_chunked_ce_parity() -> None:
    """Verify ForbidDenseDequantContext traps dequantize, zero-dequant wrappers match E8 base, and chunked CE is exact."""
    torch.manual_seed(9201)
    w = torch.randn(64, 128) * 0.15
    b = torch.randn(64) * 0.02
    x = torch.randn(12, 128)
    pkg = ActivationWeightedE8Compressor.compress(w, mode="e8_2bit", tower_rank=4, use_hadamard=True, seed=9201)

    # Baseline output measured OUTSIDE forbidden context
    y_ref = ActivationWeightedE8Compressor.linear_forward(x, pkg, bias=b, backend="pytorch")

    # 1. Negative control: direct dequantize MUST raise DenseDequantForbiddenError & restore cleanly on exit
    guard_trap = ForbidDenseDequantContext(reason="unit-test-trap")
    with pytest.raises(DenseDequantForbiddenError):
        with guard_trap:
            ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")
    assert guard_trap.attempted_calls == 1
    # Verify dequantize was cleanly restored after exception
    assert ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch").shape == (64, 128)

    # 2. ZeroDequantHealableE8Linear & ZeroDequantLiveSpin8PlasticLayer run 100% with 0 dequantize calls!
    with ForbidDenseDequantContext(reason="zero-dequant-wrappers") as g:
        heal_lin = ZeroDequantHealableE8Linear(pkg, bias=b, lorc_rank=2, lorc_bits=4, backend="pytorch", seed=9201)
        assert heal_lin._w_base_frozen.numel() == 0
        y_h = heal_lin(x)
        assert float((y_h - y_ref).abs().max().item()) < 1e-4
        y_h.pow(2).mean().backward()
        assert heal_lin.lorc_u is not None and heal_lin.lorc_u.grad is not None

        plastic_lin = ZeroDequantLiveSpin8PlasticLayer(pkg, bias=b, backend="pytorch")
        assert plastic_lin._w_base_cache.numel() == 0
        y_p = plastic_lin(x)
        assert float((y_p - y_ref).abs().max().item()) < 1e-4
    assert g.attempted_calls == 0

    # 3. CompressedReversibleOmniBackbone chunked CE matches explicit full-logit CE to < 1e-5 with 0 dequantize calls!
    cfg = OmniSuperTrainerConfig(
        num_layers=2,
        d_model=32,
        num_heads=4,
        num_experts=2,
        top_k=1,
        vocab_size=64,
        hyperbolic_experts=8,
        hyperbolic_dim=6,
        chunk_size=8,
        vocab_tile_size=32,
        seed=9201,
    )
    backbone = CompressedReversibleOmniBackbone(cfg)
    assert backbone.count_compressed_layers() >= 6
    ids = torch.randint(0, 64, (2, 10), dtype=torch.long)
    tgt = torch.roll(ids, shifts=-1, dims=1)
    with ForbidDenseDequantContext(reason="chunked-ce-parity") as g_ce:
        loss_chunked, _ = backbone.forward_chunked_loss(ids, tgt, reversible=False, step_seed=111)
        h_ref = backbone.forward_hidden(ids, reversible=False, step_seed=111)
        assert backbone.transformer.lm_head is not None
        logits_full = backbone.transformer.lm_head(h_ref)
        loss_full = F.cross_entropy(logits_full.reshape(-1, 64), tgt.reshape(-1))
        assert abs(float(loss_chunked.item()) - float(loss_full.item())) < 1e-5
    assert g_ce.attempted_calls == 0


def test_compound_wave9b_benchmark_zero_dequant_o1_mem_healing_1shot_and_rtx5090_budget() -> None:
    """Verify ALL 6 Wave 9B compound gates end-to-end strictly on CPU with zero dense dequantizations!"""
    rep = benchmark_omni_super_trainer(seed=202902)

    # Strictly finite JSON serialization check
    raw = json.dumps(rep, allow_nan=False)
    assert len(raw) > 250

    assert rep["wave9b_gates_passed"] is True, f"Wave 9B compound gates failed: {rep}"
    assert rep["total_dense_dequant_calls"] == 0
    assert rep["dequant_trap_negative_control_ok"] is True
    assert rep["compressed_e8_layers"] >= 12

    # Reversibility & O(1) activation scaling
    assert rep["reversibility_audit"]["reversible"] is True
    assert rep["reversibility_audit"]["exact_int_ulp_diff"] == 0
    assert rep["o1_activation_scaling"]["reversible_depth_ratio"] <= 1.10
    assert rep["o1_activation_scaling"]["standard_depth_ratio"] >= 4.0

    # Compressed-native Riemannian training convergence & invariants
    ts = rep["training_summary"]
    assert ts["monotonic_windows_ok"] is True
    assert ts["loss_drop_ratio"] >= 0.45
    assert ts["manifold_diagnostics"]["max_s7_unit_norm_drift"] < 1e-6
    assert ts["manifold_diagnostics"]["max_poincare_radius_fraction"] < 1.0

    # Zero-dequant self-distillation QAT healing
    hr = rep["zero_dequant_healing_receipt"]
    assert hr["accepted"] is True
    assert hr["adapter_overhead_bpw"] <= 0.05
    assert hr["kl_reduction_ratio"] >= 0.50
    assert hr["out_cosine_after"] >= 0.990

    # Zero-dequant <50 ms 1-shot plasticity + <=0.5% forgetting + bit-exact poison rollback
    pl = rep["zero_dequant_1shot_plasticity"]
    assert pl["absorb_receipt"]["accepted"] is True
    assert pl["absorb_receipt"]["elapsed_ms"] < 50.0
    assert pl["absorb_receipt"]["anchor_relative_l2_drift"] <= 0.005
    assert pl["absorb_receipt"]["skill_acc_gain"] >= 0.30
    assert pl["poison_receipt"]["accepted"] is False
    assert pl["poison_receipt"]["rollback_bit_exact"] is True
    assert pl["poison_rollback_max_diff"] == 0.0

    # Single-32GB RTX 5090 budget
    vb = rep["qwen4_35b_omni_rtx5090_vram_budget"]
    assert vb["helix_e8_2bit_uniform"]["fits_single_rtx5090"] is True
    assert vb["helix_ultra_0p39bw_moe"]["fits_single_rtx5090"] is True


def test_qwen4_35b_omni_rtx5090_vram_budget_math_and_monotonic_scaling() -> None:
    """Verify exact byte-level VRAM accounting for training Qwen4-35B-A3B Omni on a single 32 GB RTX 5090."""
    b_4k = estimate_qwen4_35b_omni_rtx5090_vram_budget(batch_size=2, seq_len=4096)
    b_8k = estimate_qwen4_35b_omni_rtx5090_vram_budget(batch_size=2, seq_len=8192)

    assert b_4k["baselines_gib"]["dense_bf16_full_finetune"] > 500.0
    assert b_4k["baselines_gib"]["bf16_frozen_lora_uncheckpointed"] > 80.0
    assert b_4k["activation_reduction_x"] >= 15.0
    assert b_4k["logit_vram_reduction_x"] >= 30.0

    # Both E8-2bit uniform and 0.39 b/w ultra MoE fit comfortably on ONE 32 GB RTX 5090!
    assert b_4k["helix_e8_2bit_uniform"]["fits_single_rtx5090"] is True
    assert b_4k["helix_e8_2bit_uniform"]["headroom_gib"] >= 10.0
    assert b_4k["helix_e8_2bit_uniform"]["vram_savings_vs_dense_bf16_x"] >= 25.0

    assert b_4k["helix_ultra_0p39bw_moe"]["fits_single_rtx5090"] is True
    assert b_4k["helix_ultra_0p39bw_moe"]["total_vram_gib"] < b_4k["helix_e8_2bit_uniform"]["total_vram_gib"]
    assert b_4k["helix_ultra_0p39bw_moe"]["vram_savings_vs_dense_bf16_x"] >= 40.0

    # Even at 8K sequence length, both profiles still fit on ONE 32 GB RTX 5090!
    assert b_8k["helix_e8_2bit_uniform"]["fits_single_rtx5090"] is True
    assert b_8k["helix_ultra_0p39bw_moe"]["fits_single_rtx5090"] is True
    assert b_8k["helix_e8_2bit_uniform"]["total_vram_gib"] > b_4k["helix_e8_2bit_uniform"]["total_vram_gib"]
