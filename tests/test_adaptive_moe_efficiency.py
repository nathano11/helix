"""Wave 5 Sprint 1 tests: Entropy-Adaptive MoE Router & Streaming Zero-Loss MoE Compressor."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwen_learning import adaptive_moe_efficiency as ame
from qwen_learning.blackwell_final_horizons import BlackwellNVFP4Microscaler
from qwen_learning.pass10_impossible_shatter import HadamardTernaryBitNet158


def _make_mixed_entropy_batch(
    *,
    e_cnt: int = 32,
    d_model: int = 64,
    h_inter: int = 128,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((96, d_model), generator=g)
    logits = torch.zeros((96, e_cnt))
    # 48 low-entropy easy tokens (sharp Top-2), 24 medium (Top-4), 24 high-entropy hard tokens (flat Top-8)
    for t in range(48):
        logits[t] = torch.randn((e_cnt,), generator=g) * 0.2 - 6.0
        logits[t, t % e_cnt] = 8.0
        logits[t, (t + 1) % e_cnt] = 6.0
    for t in range(48, 72):
        logits[t] = torch.randn((e_cnt,), generator=g) * 0.3 - 4.0
        for j in range(4):
            logits[t, (t + j) % e_cnt] = 5.0 - 0.3 * j
    for t in range(72, 96):
        logits[t] = torch.randn((e_cnt,), generator=g) * 0.4
    e_up = torch.randn((e_cnt, h_inter, d_model), generator=g) * 0.08
    e_dn = torch.randn((e_cnt, d_model, h_inter), generator=g) * 0.08
    e_gt = torch.randn((e_cnt, h_inter, d_model), generator=g) * 0.08
    return x, logits, e_up, e_dn, e_gt


def test_1_entropy_adaptive_moe_router_tiers_renorm_and_low_drift() -> None:
    x, logits, e_up, e_dn, e_gt = _make_mixed_entropy_batch()
    router = ame.EntropyAdaptiveMoERouter(
        tiers=(2, 4, 8), entropy_thresholds=(0.45, 0.78), min_mass_floor=0.95,
    )
    rt = router.route(logits)
    assert rt.topk_indices.shape == (96, 8)
    assert rt.topk_weights.shape == (96, 8)
    # Every token's active weights sum to 1.0 and inactive slots are strictly 0.0
    assert torch.allclose(rt.topk_weights.sum(dim=-1), torch.ones(96), atol=1e-5)
    for t in range(96):
        k_t = int(rt.active_k[t].item())
        assert k_t in (2, 4, 8)
        if k_t < 8:
            assert float(rt.topk_weights[t, k_t:].abs().max().item()) == 0.0
    # Easy tokens drop to Top-2, hard tokens stay at Top-8
    assert rt.tier_counts[2] >= 40
    assert rt.tier_counts[8] >= 20
    assert rt.active_expert_reduction_x >= 1.5

    # Benchmark vs static Top-8 on both SiLU and SwiGLU experts
    rep = router.benchmark_vs_static(
        x, logits, e_up, e_dn, experts_gate=e_gt, max_relative_drift=0.005, min_output_cosine=0.995,
    )
    assert rep["passed_drift_gate"] is True, rep
    assert rep["active_expert_reduction_x"] >= 1.5
    assert rep["relative_l2_drift"] < 0.005
    assert rep["output_cosine"] >= 0.995

    # Non-finite router logits MUST raise ValueError
    bad_logits = logits.clone()
    bad_logits[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        router.route(bad_logits)


def test_2_entropy_router_auto_calibration_and_fail_closed_fallback() -> None:
    x, logits, e_up, e_dn, _ = _make_mixed_entropy_batch()
    cal_router, cal_rep = ame.EntropyAdaptiveMoERouter.calibrate_thresholds(
        x, logits, e_up, e_dn, tiers=(2, 4, 8), max_relative_drift=0.005, min_output_cosine=0.995,
    )
    assert cal_rep["passed_drift_gate"] is True
    assert cal_rep["active_expert_reduction_x"] >= 1.5
    assert cal_rep["relative_l2_drift"] <= 0.005

    # All-hard uniform high-entropy batch MUST fail closed to full Top-8 with 0.0 drift
    flat_logits = torch.zeros((32, 32))
    safe_router, safe_rep = ame.EntropyAdaptiveMoERouter.calibrate_thresholds(
        x[:32], flat_logits, e_up, e_dn, tiers=(2, 4, 8), max_relative_drift=0.005, min_output_cosine=0.995,
    )
    assert safe_rep["passed_drift_gate"] is True
    assert safe_rep["mean_active_k"] == 8.0
    assert safe_rep["relative_l2_drift"] == 0.0
    assert safe_router.k_max == 8


def test_3_activation_weighted_hessian_svd_tower_hits_0999_and_beats_plain_nvfp4() -> None:
    g = torch.Generator().manual_seed(1234)
    m, n = 256, 256
    x_act = torch.randn((64, n), generator=g)
    x_act[:, :8] *= 12.0  # 12x activation outlier channels
    w = (torch.randn((m, 16), generator=g) @ torch.randn((16, n), generator=g)) * 0.15 + torch.randn((m, n), generator=g) * 0.04
    w[:, :8] *= 8.0

    # Diagonal RMS activation-weighted Hessian SVD tower
    pkg_diag = ame.ActivationWeightedHessianSVDTower.compress(
        w, activations=x_act, svd_rank=16, use_full_hessian=False, seed=2026,
    )
    assert pkg_diag.activation_output_cosine >= 0.9990, pkg_diag
    assert pkg_diag.used_full_hessian is False

    # Full Cholesky Hessian SVD tower
    pkg_full = ame.ActivationWeightedHessianSVDTower.compress(
        w, activations=x_act, svd_rank=16, use_full_hessian=True, seed=2026,
    )
    assert pkg_full.activation_output_cosine >= 0.9990, pkg_full
    assert pkg_full.used_full_hessian is True

    # Must strictly beat plain unweighted NVFP4 on activation-weighted output MSE
    plain_rec = BlackwellNVFP4Microscaler.unpack_nvfp4(BlackwellNVFP4Microscaler.pack_nvfp4(w, block_size=16, use_hadamard=True))
    tower_rec = ame.ActivationWeightedHessianSVDTower.reconstruct(pkg_full)
    y_ref = x_act @ w.T
    mse_plain = float(F.mse_loss(x_act @ plain_rec.T, y_ref).item())
    mse_tower = float(F.mse_loss(x_act @ tower_rec.T, y_ref).item())
    assert mse_tower < mse_plain * 0.25

    # Non-16-aligned width & exact zero matrix both work cleanly without NaN
    w_odd = torch.randn((48, 50), generator=g) * 0.1
    pkg_odd = ame.ActivationWeightedHessianSVDTower.compress(w_odd, svd_rank=8)
    rec_odd = ame.ActivationWeightedHessianSVDTower.reconstruct(pkg_odd)
    assert rec_odd.shape == (48, 50) and torch.isfinite(rec_odd).all()

    w_zero = torch.zeros((32, 32))
    pkg_zero = ame.ActivationWeightedHessianSVDTower.compress(w_zero, svd_rank=4)
    assert pkg_zero.activation_output_cosine == 1.0


def test_4_cross_expert_shared_basis_cold_moe_compression_and_tucker_mode() -> None:
    g = torch.Generator().manual_seed(77)
    n_cold, m, n, r_true = 32, 128, 128, 12
    w_mean = torch.randn((m, n), generator=g) * 0.10
    u_true, _ = torch.linalg.qr(torch.randn((m, r_true), generator=g))
    v_true, _ = torch.linalg.qr(torch.randn((n, r_true), generator=g))
    # Zero-mean signed coefficients across experts test sign-cancellation immunity!
    experts = []
    for _ in range(n_cold):
        c = torch.randn((r_true,), generator=g) * 0.8
        w_e = w_mean + (u_true * c.unsqueeze(0)) @ v_true.T + torch.randn((m, n), generator=g) * 0.03
        experts.append(w_e)

    # Diagonal core mode: W_e = W_mean + U diag(c_e) V^T + Q_1.58b(Delta_e)
    diag_grp = ame.CrossExpertSharedBasisCompressor.compress_experts(
        list(range(n_cold)), lambda i: experts[i], shared_rank=r_true, core_mode="diagonal", seed=2026,
    )
    assert 1.6 <= diag_grp.effective_bits_per_weight <= 2.4, diag_grp.effective_bits_per_weight
    assert diag_grp.compression_vs_bf16_x >= 6.5
    assert diag_grp.mean_weight_cosine >= 0.98
    assert diag_grp.min_weight_cosine >= 0.96

    # Must strictly beat standalone BitNet-1.58b on the same expert bank
    standalone_cos = []
    for i in range(8):
        p = HadamardTernaryBitNet158.quantize_pack(experts[i], use_hadamard=True, seed=2026 + i)
        rec_plain = HadamardTernaryBitNet158.dequantize(p)
        standalone_cos.append(float(F.cosine_similarity(rec_plain.reshape(-1), experts[i].reshape(-1), dim=0).item()))
    assert diag_grp.mean_weight_cosine > sum(standalone_cos) / len(standalone_cos) + 0.05

    # Reconstructed expert matches stored cosine
    rec0 = ame.CrossExpertSharedBasisCompressor.reconstruct_expert(diag_grp, 0)
    assert rec0.shape == (m, n)
    assert float(F.cosine_similarity(rec0.reshape(-1), experts[0].reshape(-1), dim=0).item()) >= 0.96

    # Tucker core mode also works cleanly within <= 2.4 b/w
    tucker_grp = ame.CrossExpertSharedBasisCompressor.compress_experts(
        list(range(n_cold)), lambda i: experts[i], shared_rank=8, core_mode="tucker", seed=2026,
    )
    assert tucker_grp.effective_bits_per_weight <= 2.4
    assert tucker_grp.mean_weight_cosine >= 0.95


def _make_synthetic_moe_layers(
    n_layers: int = 2,
    *,
    e_cnt: int = 32,
    d_model: int = 64,
    h_inter: int = 128,
    seed: int = 999,
) -> tuple[list[ame.MoELayerInput], torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x_cal = torch.randn((16, d_model), generator=g)
    lm_head = torch.randn((64, d_model), generator=g) * 0.15
    targets = torch.randint(0, 64, (16,), generator=g)
    layers: list[ame.MoELayerInput] = []
    for l_idx in range(n_layers):
        base_up = torch.randn((h_inter, d_model), generator=g) * 0.08
        base_dn = torch.randn((d_model, h_inter), generator=g) * 0.08
        u_e, _ = torch.linalg.qr(torch.randn((h_inter, 8), generator=g))
        v_e, _ = torch.linalg.qr(torch.randn((d_model, 8), generator=g))
        ups = torch.stack([
            base_up + (u_e * (torch.randn((8,), generator=g) * 0.25).unsqueeze(0)) @ v_e.T + torch.randn((h_inter, d_model), generator=g) * 0.015
            for _ in range(e_cnt)
        ])
        dns = torch.stack([
            base_dn + (v_e * (torch.randn((8,), generator=g) * 0.25).unsqueeze(0)) @ u_e.T + torch.randn((d_model, h_inter), generator=g) * 0.015
            for _ in range(e_cnt)
        ])
        layers.append(ame.MoELayerInput(
            layer_idx=l_idx,
            router_gate=torch.randn((e_cnt, d_model), generator=g) * 0.3,
            experts_up=ups,
            experts_down=dns,
            backbone_weights={"q_proj": (torch.randn((d_model, 12), generator=g) @ torch.randn((12, d_model), generator=g)) * 0.1 + torch.randn((d_model, d_model), generator=g) * 0.02},
            calibration_hidden=x_cal,
        ))
    return layers, lm_head, targets


def test_5_streaming_zero_loss_moe_compressor_end_to_end_with_ppl_and_receipt(tmp_path: Path) -> None:
    layers, lm_head, targets = _make_synthetic_moe_layers(n_layers=2)
    yielded_count = 0

    def lazy_stream():
        nonlocal yielded_count
        for lyr in layers:
            yielded_count += 1
            yield lyr

    comp = ame.StreamingZeroLossMoECompressor(
        top_m_hero=4,
        hero_svd_rank=16,
        cold_shared_rank=8,
        min_hero_cosine=0.9990,
        min_cold_cosine=0.90,
        min_layer_output_cosine=0.990,
        max_ppl_ratio=1.02,
        max_ram_gib=10.0,
        auto_escalate=True,
        fail_closed=True,
    )
    out = comp.compress_stream(
        lazy_stream(),
        top_k=8,
        lm_head=lm_head,
        target_ids=targets,
        retain_layers=True,
        state_dir=tmp_path,
        run_id="../Spark-Run-01!",
    )
    assert yielded_count == 2
    rec = out["receipt"]
    assert rec["schema"] == ame.RECEIPT_SCHEMA
    assert rec["gate_passed"] is True
    assert rec["activated"] is False
    assert rec["min_hero_cosine"] >= 0.9990
    assert rec["min_layer_output_cosine"] >= 0.990
    assert rec["max_ppl_ratio_observed"] is not None and rec["max_ppl_ratio_observed"] <= 1.02
    assert rec["peak_ram_gib"] < 10.0
    assert rec["peak_tensor_working_set_gib"] > 0.0
    assert rec["layers"][0]["cold_bits_per_weight"] <= 2.4
    assert len(rec["receipt_sha256"]) == 64

    # Safe slug confinement & atomic persistence verified
    saved = Path(rec["saved_receipt"])
    assert saved.is_file()
    assert saved.parent.parent == tmp_path / "moe-compression"
    assert saved.parent.name == "spark-run-01"
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["receipt_sha256"] == rec["receipt_sha256"]

    # End-to-end execution of CompressedMoELayer WITH EntropyAdaptiveMoERouter
    router = ame.EntropyAdaptiveMoERouter(tiers=(2, 4, 8), entropy_thresholds=(0.45, 0.78), min_mass_floor=0.90)
    y_cmp, meta = out["layers"][0].forward_moe(layers[0].calibration_hidden, router=router)
    assert y_cmp.shape == layers[0].calibration_hidden.shape
    assert torch.isfinite(y_cmp).all()
    assert meta["adaptive"] is True


def test_6_fail_closed_gate_rejects_cosine_and_ppl_violations_without_persisting(tmp_path: Path) -> None:
    layers, lm_head, targets = _make_synthetic_moe_layers(n_layers=1)

    # A. Impossible Hero cosine threshold with auto_escalate=False MUST raise CompressionGateError
    strict_cos = ame.StreamingZeroLossMoECompressor(
        top_m_hero=2,
        hero_svd_rank=2,
        cold_shared_rank=4,
        min_hero_cosine=0.9999999,
        auto_escalate=False,
        fail_closed=True,
    )
    with pytest.raises(ame.CompressionGateError, match="hero_cosine"):
        strict_cos.compress_stream(
            iter(layers), top_k=8, state_dir=tmp_path, run_id="should-not-save",
        )
    # Fail-closed: zero receipt written on disk!
    assert not (tmp_path / "moe-compression" / "should-not-save" / "receipt.json").exists()

    # B. Strict ΔPPL gate breach MUST fail closed:
    # Use realistic non-saturated LM logits (ppl_ref ~5.7) where the MoE residual carries
    # real predictive signal so compression error causes a measurable ~3.4% ΔPPL breach (> 1.01)
    # while passing all cosine gates.
    lyr0 = layers[0]
    assert lyr0.calibration_hidden is not None
    lyr_ppl = ame.MoELayerInput(
        layer_idx=0,
        router_gate=lyr0.router_gate,
        experts_up=lyr0.experts_up * 3.0,
        experts_down=lyr0.experts_down * 3.0,
        backbone_weights=lyr0.backbone_weights,
        calibration_hidden=lyr0.calibration_hidden * 0.2,
    )
    x_cal = lyr_ppl.calibration_hidden
    assert x_cal is not None
    r_logits = F.linear(x_cal.float(), lyr_ppl.router_gate.float())
    probs = F.softmax(r_logits, dim=-1)
    s_vals, s_idx = torch.topk(probs, k=8, dim=-1, sorted=True)
    s_w = s_vals / s_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    y_ref = ame.EntropyAdaptiveMoERouter.execute_dense_moe(
        x_cal, s_idx, s_w, lyr_ppl.experts_up, lyr_ppl.experts_down,
    )
    lm_mod = lm_head * 2.0
    ref_targets = torch.argmax(F.linear(x_cal.float() + y_ref.float(), lm_mod.float()), dim=-1)

    strict_ppl = ame.StreamingZeroLossMoECompressor(
        top_m_hero=2,
        hero_svd_rank=8,
        cold_shared_rank=4,
        min_hero_cosine=0.90,
        min_cold_cosine=0.50,
        min_layer_output_cosine=0.50,
        max_ppl_ratio=1.01,
        auto_escalate=False,
        fail_closed=True,
    )
    with pytest.raises(ame.CompressionGateError, match="ppl_ratio"):
        strict_ppl.compress_stream(
            iter([lyr_ppl]), top_k=8, lm_head=lm_mod, target_ids=ref_targets,
            state_dir=tmp_path, run_id="should-not-save-ppl",
        )
    assert not (tmp_path / "moe-compression" / "should-not-save-ppl" / "receipt.json").exists()

    # C. Peak RAM budget breach MUST fail closed without persisting
    strict_ram = ame.StreamingZeroLossMoECompressor(
        top_m_hero=2,
        hero_svd_rank=8,
        cold_shared_rank=4,
        min_hero_cosine=0.90,
        min_cold_cosine=0.50,
        min_layer_output_cosine=0.50,
        max_ram_gib=1e-6,
        auto_escalate=False,
        fail_closed=True,
    )
    with pytest.raises(ame.CompressionGateError, match="peak_ram_gib"):
        strict_ram.compress_stream(
            iter(layers), top_k=8, state_dir=tmp_path, run_id="should-not-save-ram",
        )
    assert not (tmp_path / "moe-compression" / "should-not-save-ram" / "receipt.json").exists()

    # D. Providing only one of (lm_head, target_ids) MUST fail fast instead of silently skipping PPL
    with pytest.raises(ValueError, match="both be provided"):
        strict_ppl.compress_stream(iter(layers), top_k=8, lm_head=lm_mod)


def test_7_analytical_qwen4_spark_gb10_projection() -> None:
    proj = ame.estimate_qwen4_spark_compression(
        top_m_hero=16, hero_svd_rank=16, cold_shared_rank=16, mean_adaptive_k=4.2,
    )
    assert proj["model"] == "Qwen4-35B-A3B"
    assert 1.8 <= proj["blended_bits_per_weight"] <= 2.4
    assert 6.0 <= proj["compression_vs_bf16_x"] <= 9.0
    assert proj["spark_free_headroom_gib"] > 110.0
    assert proj["active_expert_reduction_x"] > 1.5
    assert proj["active_decode_bw_reduction_x"] > 4.0


def test_8_fused_blackwell_triton_moe_dispatch_and_e8_cold_residual_codecs(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(533)
    n_cold, m, n, r_true = 24, 96, 128, 8
    w_mean = torch.randn((m, n), generator=g) * 0.10
    u_true, _ = torch.linalg.qr(torch.randn((m, r_true), generator=g))
    v_true, _ = torch.linalg.qr(torch.randn((n, r_true), generator=g))
    experts = [
        w_mean + (u_true * (torch.randn((r_true,), generator=g) * 0.7).unsqueeze(0)) @ v_true.T
        + torch.randn((m, n), generator=g) * 0.03
        for _ in range(n_cold)
    ]
    x_probe = torch.randn((6, n), generator=g)

    # 1. CrossExpertSharedBasisCompressor with residual_codec="bitnet158", "e8_1bit", "e8_1p6bit"
    grp_bn = ame.CrossExpertSharedBasisCompressor.compress_experts(
        list(range(n_cold)), lambda i: experts[i], shared_rank=r_true, core_mode="diagonal", residual_codec="bitnet158", seed=2026
    )
    grp_e8_1b = ame.CrossExpertSharedBasisCompressor.compress_experts(
        list(range(n_cold)), lambda i: experts[i], shared_rank=r_true, core_mode="diagonal", residual_codec="e8_1bit", seed=2026
    )
    grp_e8_16 = ame.CrossExpertSharedBasisCompressor.compress_experts(
        list(range(n_cold)), lambda i: experts[i], shared_rank=r_true, core_mode="tucker", residual_codec="e8_1p6bit", seed=2026
    )

    assert grp_e8_1b.residual_codec == "e8_1bit"
    assert grp_e8_16.residual_codec == "e8_1p6bit"
    assert grp_e8_1b.effective_bits_per_weight < grp_bn.effective_bits_per_weight
    assert grp_e8_1b.effective_bits_per_weight <= 1.8
    assert grp_e8_1b.mean_weight_cosine >= 0.96
    assert grp_e8_16.effective_bits_per_weight <= 2.4
    assert grp_e8_16.mean_weight_cosine >= 0.97

    # Exact matmul_expert parity vs dense reconstruct_expert across all 3 residual codecs (diagonal + tucker!)
    for grp in (grp_bn, grp_e8_1b, grp_e8_16):
        y_fused = ame.CrossExpertSharedBasisCompressor.matmul_expert(grp, 0, x_probe, force_torch=True)
        y_dense = F.linear(x_probe, ame.CrossExpertSharedBasisCompressor.reconstruct_expert(grp, 0))
        assert float((y_fused - y_dense).abs().max().item()) < 1e-4

    # 2. CompressedMoELayer.forward_moe stacked with EntropyAdaptiveMoERouter across BitNet & E8 cold codecs
    layers, lm_head, targets = _make_synthetic_moe_layers(n_layers=1, e_cnt=16, d_model=64, h_inter=128, seed=534)
    # Add SwiGLU gate projection to test all 3 projections (up, gate, down) through fused dispatch!
    layers[0].experts_gate = layers[0].experts_up * 0.9 + 0.01
    router = ame.EntropyAdaptiveMoERouter(tiers=(2, 4, 8), entropy_thresholds=(0.45, 0.78), min_mass_floor=0.90)

    for codec, expected_key in (("bitnet158", "bitnet158_lut243"), ("e8_1p6bit", "e8_lattice"), ("e8_1bit", "e8_lattice")):
        comp = ame.StreamingZeroLossMoECompressor(
            top_m_hero=4,
            hero_svd_rank=12,
            cold_shared_rank=8,
            cold_residual_codec=codec,
            min_hero_cosine=0.9990,
            min_cold_cosine=0.90,
            min_layer_output_cosine=0.990,
            max_ppl_ratio=1.02,
            max_ram_gib=10.0,
            auto_escalate=True,
            fail_closed=True,
        )
        res = comp.compress_stream(
            iter(layers), top_k=8, lm_head=lm_head, target_ids=targets, retain_layers=True,
            state_dir=tmp_path, run_id=f"sprint3-{codec}",
        )
        assert res["receipt"]["config"]["cold_residual_codec"] == codec
        assert res["receipt"]["gate_passed"] is True
        cmp_layer = res["layers"][0]

        y_fused, meta_f = cmp_layer.forward_moe(
            layers[0].calibration_hidden, router=router, use_fused_kernels=True, force_torch=True
        )
        y_dense, meta_d = cmp_layer.forward_moe(
            layers[0].calibration_hidden, router=router, use_fused_kernels=False, force_torch=True
        )
        assert float((y_fused - y_dense).abs().max().item()) < 1e-4
        assert meta_f["adaptive"] is True
        assert meta_f["kernel_dispatch"]["fused_kernels_used"] is True
        assert meta_f["kernel_dispatch"]["nvfp4_lorc"] > 0
        assert meta_f["kernel_dispatch"][expected_key] > 0
        assert meta_d["kernel_dispatch"]["fused_kernels_used"] is False


def test_9_sprint4_b1_persistent_megakernel_and_e8_spin8_zero_skip_moe(tmp_path: Path) -> None:
    torch.manual_seed(549)
    # 1. EntropyAdaptiveMoERouter.execute_dense_moe B=1 megakernel exact parity (SwiGLU & SiLU, 2D & 3D)
    e_cnt, d_model, h_inter = 16, 64, 128
    router = ame.EntropyAdaptiveMoERouter(tiers=(2, 4, 8), entropy_thresholds=(0.45, 0.78), min_mass_floor=0.90)
    x_b1 = torch.randn((1, d_model), dtype=torch.float32)
    logits_b1 = torch.randn((1, e_cnt), dtype=torch.float32) * 0.3
    rt = router.route(logits_b1)
    e_up = torch.randn((e_cnt, h_inter, d_model), dtype=torch.float32) * 0.06
    e_dn = torch.randn((e_cnt, d_model, h_inter), dtype=torch.float32) * 0.06
    e_gt = torch.randn((e_cnt, h_inter, d_model), dtype=torch.float32) * 0.06

    for gate in (e_gt, None):
        y_mk = ame.EntropyAdaptiveMoERouter.execute_dense_moe(
            x_b1, rt.topk_indices, rt.topk_weights, e_up, e_dn,
            experts_gate=gate, use_megakernel=True, prefer_1launch=True, force_torch=True,
        )
        y_ref = ame.EntropyAdaptiveMoERouter.execute_dense_moe(
            x_b1, rt.topk_indices, rt.topk_weights, e_up, e_dn,
            experts_gate=gate, use_megakernel=False, force_torch=True,
        )
        assert float((y_mk - y_ref).abs().max().item()) < 1e-4

    # 2. CrossExpertSharedBasisCompressor with e8_1bit + Spin(8) octonion rotors + 1-bit zero-tile skip!
    g = torch.Generator().manual_seed(550)
    n_cold, m, n, r_true = 24, 128, 256, 8
    w_mean = torch.randn((m, n), generator=g) * 0.08
    u_true, _ = torch.linalg.qr(torch.randn((m, r_true), generator=g))
    v_true, _ = torch.linalg.qr(torch.randn((n, r_true), generator=g))
    experts = [
        w_mean + (u_true * (torch.randn((r_true,), generator=g) * 0.6).unsqueeze(0)) @ v_true.T
        + torch.randn((m, n), generator=g) * 0.025
        for _ in range(n_cold)
    ]
    grp_plain = ame.CrossExpertSharedBasisCompressor.compress_experts(
        list(range(n_cold)), lambda i: experts[i], shared_rank=r_true, residual_codec="e8_1bit", seed=2026
    )
    grp_s4 = ame.CrossExpertSharedBasisCompressor.compress_experts(
        list(range(n_cold)),
        lambda i: experts[i],
        shared_rank=r_true,
        residual_codec="e8_1bit",
        e8_use_spin8_rotors=True,
        e8_spin8_row_group_size=32,
        e8_zero_tile_skip_ratio=0.25,
        seed=2026,
    )
    assert grp_s4.effective_bits_per_weight < grp_plain.effective_bits_per_weight
    assert grp_s4.effective_bits_per_weight <= 1.45, grp_s4.effective_bits_per_weight
    assert grp_s4.mean_weight_cosine >= 0.96
    x_probe = torch.randn((4, n), generator=g)
    y_fused = ame.CrossExpertSharedBasisCompressor.matmul_expert(grp_s4, 0, x_probe, force_torch=True)
    y_dense = F.linear(x_probe, ame.CrossExpertSharedBasisCompressor.reconstruct_expert(grp_s4, 0))
    assert float((y_fused - y_dense).abs().max().item()) < 1e-4

    # 3. End-to-end StreamingZeroLossMoECompressor + CompressedMoELayer.forward_moe B=1 1-launch & 2-launch megakernel!
    layers, lm_head, targets = _make_synthetic_moe_layers(n_layers=1, e_cnt=16, d_model=64, h_inter=128, seed=551)
    layers[0].experts_gate = layers[0].experts_up * 0.85 + 0.01
    comp = ame.StreamingZeroLossMoECompressor(
        top_m_hero=4,
        hero_svd_rank=12,
        cold_shared_rank=8,
        cold_residual_codec="e8_1bit",
        e8_use_spin8_rotors=True,
        e8_zero_tile_skip_ratio=0.20,
        min_hero_cosine=0.9990,
        min_cold_cosine=0.90,
        min_layer_output_cosine=0.990,
        max_ppl_ratio=1.02,
        max_ram_gib=10.0,
        auto_escalate=True,
        fail_closed=True,
    )
    res = comp.compress_stream(
        iter(layers), top_k=8, lm_head=lm_head, target_ids=targets, retain_layers=True,
        state_dir=tmp_path, run_id="sprint4-b1-megakernel",
    )
    assert res["receipt"]["gate_passed"] is True
    assert res["receipt"]["config"]["e8_use_spin8_rotors"] is True
    assert res["receipt"]["config"]["e8_zero_tile_skip_ratio"] == 0.20
    cmp_layer = res["layers"][0]

    assert layers[0].calibration_hidden is not None
    x_tok = layers[0].calibration_hidden[:1]  # B=1 single-token interactive decode!
    y_1l, meta_1l = cmp_layer.forward_moe(
        x_tok, router=router, use_fused_kernels=True, use_megakernel=True, prefer_1launch=True, force_torch=True
    )
    y_2l, meta_2l = cmp_layer.forward_moe(
        x_tok, router=router, use_fused_kernels=True, use_megakernel=True, prefer_1launch=False, force_torch=True
    )
    y_nomk, meta_nomk = cmp_layer.forward_moe(
        x_tok, router=router, use_fused_kernels=True, use_megakernel=False, force_torch=True
    )
    y_dense, _ = cmp_layer.forward_moe(
        x_tok, router=router, use_fused_kernels=False, force_torch=True
    )

    assert float((y_1l - y_dense).abs().max().item()) < 1e-4
    assert float((y_2l - y_dense).abs().max().item()) < 1e-4
    assert float((y_nomk - y_dense).abs().max().item()) < 1e-4
    assert meta_1l["kernel_dispatch"]["megakernel_used"] is True
    assert meta_1l["kernel_dispatch"]["launch_count"] == 1
    assert meta_1l["kernel_dispatch"]["smem_inter_bytes"] == 128 * 4
    assert meta_1l["kernel_dispatch"]["naive_launches_saved"] > 0
    assert meta_2l["kernel_dispatch"]["megakernel_used"] is True
    assert meta_2l["kernel_dispatch"]["launch_count"] == 2
    assert meta_nomk["kernel_dispatch"]["megakernel_used"] is False
