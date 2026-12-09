"""Rigorous CPU tests for Wave 8B: Self-Distilling Riemannian `Spin(8)` QAT Healer."""
from __future__ import annotations

from dataclasses import asdict
import json
import math

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.cross_expert_motif_compressor import CrossExpertMotifCompressor
from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
from qwen_learning.self_distilling_qat_healer import (
    HealableCompressedLinear,
    SelfDistillingRiemannianHealer,
    benchmark_self_distilling_healer,
)
from qwen_learning.tans_lattice_codec import (
    compress_e8_weight_with_tans,
    fit_rd_e8_256_orbit_radii,
)


def test_step0_exact_identity_orbit_basis_parity_export_and_honest_bpw_accounting() -> None:
    """Verify exact step-0 identity, 3-orbit basis parity, 0-bit export, deadzone lock, and all-bytes b/w."""
    torch.manual_seed(8201)
    m_rows, n_cols = 256, 512
    w = torch.randn(m_rows, n_cols) * 0.15
    b = torch.randn(m_rows) * 0.02
    x = torch.randn(16, n_cols)

    # 1. E8-1bit with phi-shell orbit radii
    pkg_e8 = ActivationWeightedE8Compressor.compress(
        w, mode="e8_1bit", tower_rank=0, use_hadamard=True, orbit_radii="auto", seed=8201
    )
    layer = HealableCompressedLinear.from_e8_package(
        pkg_e8,
        bias=b,
        enable_spin8_out=True,
        enable_spin8_in=True,
        rotor_group_size=4,  # 8 out groups + 16 in groups = 24 * 16 = 384 B
        enable_orbit_radii=True,
        enable_row_scales=True,
        lorc_rank=2,         # 2*(256+512)*4/8 + 2*2*2 = 768 + 8 = 776 B
        lorc_bits=4,
        seed=8201,
    )
    y_live = layer(x)
    y_base = ActivationWeightedE8Compressor.linear_forward(x, pkg_e8, bias=b, backend="pytorch")
    assert float((y_live - y_base).abs().max().item()) < 1e-4

    # Exact hand-checked all-bytes adapter accounting!
    assert layer.adapter_overhead_bytes() == (8 + 16) * 16 + (2 * (256 + 512) // 2 + 8)
    expected_bpw = round(8.0 * layer.adapter_overhead_bytes() / float(m_rows * n_cols), 5)
    assert abs(layer.adapter_overhead_bpw() - expected_bpw) < 1e-6

    # Perturb orbit & row log scales, export to PackedE8Weight at 0 extra bytes, verify reconstruction parity!
    with torch.no_grad():
        layer.orbit_log_scales.copy_(torch.tensor([0.12, -0.08, 0.05]))
        layer.row_log_scales.copy_(torch.linspace(-0.1, 0.1, m_rows))
        w_eff_base = layer.effective_base_weight().detach()
        exported = layer.export_healed_e8_package()
        assert exported is not None
        assert exported.total_bytes == pkg_e8.total_bytes
        w_exp = ActivationWeightedE8Compressor.dequantize(exported, backend="pytorch")
        assert float((w_eff_base - w_exp).abs().max().item()) < 2e-3

    # 2. Deadzone tANS lock: r_axis == 0.0 MUST stay strictly 0.0 after export!
    dz_radii, _ = fit_rd_e8_256_orbit_radii(w, target_bpw=0.45, mode="deadzone", iters=2)
    pkg_dz = ActivationWeightedE8Compressor.compress(
        w, mode="e8_1bit", tower_rank=0, use_hadamard=False, orbit_radii=dz_radii, seed=8201
    )
    tans_dz = compress_e8_weight_with_tans(pkg_dz)
    layer_dz = HealableCompressedLinear.from_tans_e8_package(tans_dz, lorc_rank=1, lorc_bits=4)
    with torch.no_grad():
        layer_dz.orbit_log_scales.fill_(0.5)
        exp_dz = layer_dz.export_healed_e8_package()
        assert exp_dz is not None and exp_dz.shell_radii is not None
        assert exp_dz.shell_radii[2] == 0.0

    # 3. Fail-closed constructor validation
    with pytest.raises(ValueError):
        HealableCompressedLinear(base_weight=w, base_total_bytes=1024, lorc_bits=3)
    with pytest.raises(ValueError):
        HealableCompressedLinear(base_weight=w, base_total_bytes=1024, lorc_rank=-1)
    with pytest.raises(ValueError):
        SelfDistillingRiemannianHealer(temperature=0.0)


def test_wave8b_full_benchmark_e8_1bit_deadzone_tans_riemannian_vs_adamw_and_poison_guard() -> None:
    """Verify all Wave 8B gates: E8-1bit & deadzone<=0.45 b/w >=50% KL drop & >=0.990 cos at <=0.05 b/w, Riemannian > AdamW, poison rollback."""
    rep = benchmark_self_distilling_healer(seed=202802)

    # Strict finite JSON serialization check (zero NaN/Inf!)
    raw = json.dumps(rep, allow_nan=False)
    assert len(raw) > 200

    assert rep["wave8b_gates_passed"] is True, f"Wave 8B gates failed: {rep}"

    # Regime A: E8-1bit (<= 1.05 b/w) + <= 0.05 b/w adapters
    ra = rep["e8_1bit_healing"]
    assert ra["accepted"] is True and ra["rolled_back"] is False
    assert ra["base_bpw"] <= 1.05
    assert ra["adapter_overhead_bpw"] <= 0.05
    assert ra["kl_reduction_ratio"] >= 0.50
    assert ra["out_cosine_after"] >= 0.990
    assert ra["max_s7_norm_drift"] < 1e-6

    # Regime B: Deadzone tANS (<= 0.45 b/w) + <= 0.05 b/w adapters
    rb = rep["deadzone_tans_healing"]
    assert rb["accepted"] is True and rb["rolled_back"] is False
    assert rb["base_bpw"] <= 0.45
    assert rb["adapter_overhead_bpw"] <= 0.05
    assert rb["kl_reduction_ratio"] >= 0.50
    assert rb["out_cosine_after"] >= 0.990
    assert rb["max_s7_norm_drift"] < 1e-6

    # Regime C: RiemannianProductAdamW heals faster & deeper than LR-tuned Projected Euclidean AdamW!
    assert rep["riemannian_beats_adamw"] is True
    assert rep["riemannian_total_kl_after"] < rep["adamw_best_total_kl_after"]
    assert rep["moe_ablation_riemannian"]["router_kl_after"] < rep["moe_ablation_adamw_best"]["router_kl_after"]

    # Regime D: Fail-closed poisoned-teacher regression guard -> bit-exact 0.0 rollback!
    rp = rep["poison_regression_guard"]
    assert rp["accepted"] is False
    assert rp["rolled_back"] is True
    assert rp["rollback_bit_exact"] is True
    assert rp["kl_after"] == rp["kl_before"]
    assert rep["poison_rollback_max_diff"] == 0.0


def test_cross_expert_motif_layer_healing_and_nan_teacher_fail_closed_rollback() -> None:
    """Verify CrossExpertMotif expert healing + bit-exact rollback and finite JSON on NaN teacher injection."""
    torch.manual_seed(8203)
    num_experts, m_rows, n_cols, vocab_dim = 16, 128, 256, 32
    # Realistic correlated activation manifold + shared-subspace + specialist MoE expert bank
    basis_x, _ = torch.linalg.qr(torch.randn(n_cols, n_cols))
    spec_x = torch.cat([2.2 * torch.arange(1, 13, dtype=torch.float32).pow(-0.7), torch.full((n_cols - 12,), 0.05)])
    x_tr = (torch.randn(64, n_cols) * spec_x.unsqueeze(0)) @ basis_x.t()
    x_va = (torch.randn(48, n_cols) * spec_x.unsqueeze(0)) @ basis_x.t()

    u_sh, _ = torch.linalg.qr(torch.randn(m_rows, 8))
    v_sh = basis_x[:, :8]
    w_shared = (u_sh * torch.linspace(2.2, 0.7, 8).unsqueeze(0)) @ v_sh.t()
    w_experts = torch.stack(
        [
            w_shared + (torch.randn(m_rows, 2) @ basis_x[:, :2].t()) * 0.45 + torch.randn(m_rows, n_cols) * 0.015
            for _ in range(num_experts)
        ],
        dim=0,
    )
    head = torch.randn(vocab_dim, m_rows) * (1.8 / math.sqrt(float(m_rows)))

    motif_pkg, _ = CrossExpertMotifCompressor.compress(
        w_experts,
        activations=x_tr,
        motif_dim=16,
        dict_size=64,
        shared_subspace_rank=4,
        deadzone_lambda=1.1,
        seed=8203,
    )
    layer = HealableCompressedLinear.from_cross_expert_motif(
        motif_pkg,
        expert_idx=0,
        enable_spin8_out=True,
        enable_spin8_in=False,
        rotor_group_size=4,
        enable_row_scales=True,
        lorc_rank=2,
        lorc_bits=4,
        seed=8203,
    )
    with torch.no_grad():
        w0 = w_experts[0]
        y_tr = F.linear(x_tr, w0)
        z_tr = F.linear(y_tr, head)
        y_va = F.linear(x_va, w0)
        z_va = F.linear(y_va, head)

    healer = SelfDistillingRiemannianHealer(lr_spin8=2.0e-2, lr_euclidean=1.2e-2)
    rec = healer.heal(
        layer,
        train_x=x_tr,
        teacher_train_out=y_tr,
        teacher_train_logits=z_tr,
        val_x=x_va,
        teacher_val_out=y_va,
        teacher_val_logits=z_va,
        logit_head_weight=head,
        steps=35,
        optimizer_kind="riemannian",
    )
    assert rec.accepted is True
    assert rec.kl_reduction_ratio >= 0.50
    assert rec.out_cosine_after > rec.out_cosine_before
    assert rec.max_s7_norm_drift < 1e-6

    # NaN teacher injection MUST roll back bit-exact 0.0 diff AND emit strictly finite JSON receipt!
    y_pre_nan = layer(x_va).detach().clone()
    bad_logits = z_tr.clone()
    bad_logits[0, 0] = float("nan")
    rec_nan = healer.heal(
        layer,
        train_x=x_tr,
        teacher_train_out=y_tr,
        teacher_train_logits=bad_logits,
        val_x=x_va,
        teacher_val_out=y_va,
        teacher_val_logits=z_va,
        logit_head_weight=head,
        steps=10,
        optimizer_kind="riemannian",
        warm_start_lorc=False,
    )
    assert rec_nan.accepted is False
    assert rec_nan.rolled_back is True
    assert rec_nan.rollback_bit_exact is True
    assert "non_finite_during_healing" in rec_nan.rejection_reasons
    assert float((layer(x_va).detach() - y_pre_nan).abs().max().item()) == 0.0
    assert len(json.dumps(asdict(rec_nan), allow_nan=False)) > 50
