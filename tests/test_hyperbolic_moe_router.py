"""Rigorous CPU tests for Wave 5 Sprint 5C: Hyperbolic Poincare-Ball (B^d) MoE Expert Routing."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.adaptive_moe_efficiency import AdaptiveRoutingResult, EntropyAdaptiveMoERouter
from qwen_learning.hyperbolic_moe_router import (
    HyperbolicPoincareMoERouter,
    benchmark_hyperbolic_vs_euclidean_moe,
    conformal_factor,
    embed_hierarchy_in_poincare_ball,
    exp_map_zero,
    hyperbolic_pairwise_distances,
    log_map_zero,
    mobius_add,
    poincare_distance,
    poincare_distance_mobius,
    project_to_poincare_ball,
    riemannian_grad_scale,
)


def test_poincare_ball_riemannian_axioms_mobius_parity_and_euclidean_limit() -> None:
    """Verify exp/log inverse, Mobius parity, metric axioms, Euclidean limit, and boundary safety."""
    torch.manual_seed(5501)

    for kappa in (0.05, 0.5, 1.0, 2.5):
        v = torch.randn(64, 12, dtype=torch.float64) * 0.45
        u = exp_map_zero(v, kappa)
        # Strict interior of B^d_kappa: kappa * ||u||^2 < 1
        assert bool((kappa * (u * u).sum(dim=-1) < 1.0).all().item())
        v_rec = log_map_zero(u, kappa)
        assert float((v_rec - v).abs().max().item()) < 1e-6

        # Tiny & exact-zero tangent vectors stay smooth with exact finite gradients
        v_small = torch.tensor([[0.0] * 12, [1e-7] * 12, [5e-5] * 12], dtype=torch.float64, requires_grad=True)
        u_small = exp_map_zero(v_small, kappa)
        u_small.pow(2).sum().backward()
        assert torch.isfinite(u_small).all() and torch.isfinite(v_small.grad).all()
        assert float(u_small[0].abs().max().item()) == 0.0

        # Extreme norm projection stays strictly inside the ball
        huge = torch.randn(16, 12, dtype=torch.float64) * 1e6
        u_proj = project_to_poincare_ball(huge, kappa, eps=1e-5)
        assert bool((kappa * (u_proj * u_proj).sum(dim=-1) < 1.0).all().item())

        # Exact Mobius inverse: (-u) (+)_kappa u == 0
        zero_mob = mobius_add(-u, u, kappa)
        assert float(zero_mob.abs().max().item()) < 1e-6

        # Exact parity between fast asinh geodesic distance and direct Mobius formula!
        w = exp_map_zero(torch.randn(64, 12, dtype=torch.float64) * 0.45, kappa)
        z = exp_map_zero(torch.randn(64, 12, dtype=torch.float64) * 0.45, kappa)
        d_asinh = poincare_distance(u, w, kappa)
        d_mob = poincare_distance_mobius(u, w, kappa)
        assert float((d_asinh - d_mob).abs().max().item()) < 1e-6

        # Metric axioms: self-zero, symmetry, non-negativity, strict triangle inequality
        assert float(poincare_distance(u, u, kappa).abs().max().item()) < 1e-9
        assert float((poincare_distance(u, w, kappa) - poincare_distance(w, u, kappa)).abs().max().item()) < 1e-9
        assert bool((d_asinh >= 0.0).all().item())
        d_uw = poincare_distance(u, w, kappa)
        d_wz = poincare_distance(w, z, kappa)
        d_uz = poincare_distance(u, z, kappa)
        assert bool((d_uz <= d_uw + d_wz + 1e-6).all().item())

        # Pairwise GEMM distance matches elementwise poincare_distance to < 1e-6
        pw = hyperbolic_pairwise_distances(u[:8], w[:16], kappa)
        pw_ref = torch.stack([poincare_distance(u[i : i + 1].expand(16, -1), w[:16], kappa) for i in range(8)], dim=0)
        assert float((pw - pw_ref).abs().max().item()) < 1e-6

        # Conformal factor & Riemannian gradient scaling exact identity: r_grad == grad / lambda^2
        g_euc = torch.randn_like(u)
        lam = conformal_factor(u, kappa)
        g_riem = riemannian_grad_scale(u, g_euc, kappa)
        assert float((g_riem - g_euc / (lam * lam)).abs().max().item()) < 1e-9

    # Smooth Euclidean limit as kappa -> 0+: d_kappa(exp_0(x), exp_0(y)) -> 2 * ||x - y||_2
    x_e = torch.randn(32, 12, dtype=torch.float64) * 0.5
    y_e = torch.randn(32, 12, dtype=torch.float64) * 0.5
    k_tiny = 1e-6
    d_lim = poincare_distance(exp_map_zero(x_e, k_tiny), exp_map_zero(y_e, k_tiny), k_tiny)
    d_euc = 2.0 * torch.linalg.vector_norm(x_e - y_e, dim=-1)
    assert float((d_lim - d_euc).abs().max().item()) < 1e-4

    # Fail-closed invalid curvature / eps guards
    with pytest.raises(ValueError, match="kappa"):
        exp_map_zero(torch.zeros(2, 4), 0.0)
    with pytest.raises(ValueError, match="kappa"):
        poincare_distance(torch.zeros(2, 4), torch.zeros(2, 4), -1.0)
    with pytest.raises(ValueError, match="eps"):
        project_to_poincare_ball(torch.zeros(2, 4), 1.0, eps=0.8)


def test_hyperbolic_poincare_router_dropin_entropy_adaptive_gradients_and_svd_init() -> None:
    """Verify drop-in EntropyAdaptiveMoERouter compatibility, gradients, curvature annealing, and SVD init."""
    torch.manual_seed(5502)

    # 1. Qwen4-35B-A3B scale parameter & MAC reduction check (d_in=2048, E=256, d=16)
    qwen4_hyp = HyperbolicPoincareMoERouter(d_in=2048, num_experts=256, hyperbolic_dim=16, encoder_hidden_dim=64)
    eff = qwen4_hyp.parameter_count_vs_euclidean()
    assert eff["param_reduction_x"] > 3.5
    assert eff["router_mac_reduction_x"] > 3.5

    qwen4_lin = HyperbolicPoincareMoERouter(d_in=2048, num_experts=256, hyperbolic_dim=16, encoder_hidden_dim=0)
    eff_lin = qwen4_lin.parameter_count_vs_euclidean()
    assert eff_lin["param_reduction_x"] > 12.0
    assert eff_lin["router_mac_reduction_x"] > 12.0

    # 2. Drop-in EntropyAdaptiveMoERouter compatibility & linked gradients for BOTH kernels
    d_in, n_exp, d_hyp = 48, 128, 12
    x = torch.randn(16, d_in)
    targets = torch.randint(0, n_exp, (16,))

    for kernel in ("riemannian_gaussian", "geodesic"):
        router = HyperbolicPoincareMoERouter(
            d_in=d_in,
            num_experts=n_exp,
            hyperbolic_dim=d_hyp,
            encoder_hidden_dim=48,
            kappa_init=0.5,
            learnable_kappa=True,
            kernel=kernel,
            tiers=(2, 4, 8),
        )
        # Curvature annealing moves kappa smoothly and lowers effective_temperature
        k0 = router.anneal_curvature(0, 10, kappa_start=0.2, kappa_end=1.8)
        t0 = float(router.effective_temperature().item())
        k1 = router.anneal_curvature(10, 10, kappa_start=0.2, kappa_end=1.8)
        t1 = float(router.effective_temperature().item())
        assert abs(k0 - 0.2) < 1e-4 and abs(k1 - 1.8) < 1e-4
        assert t1 < t0

        router.zero_grad(set_to_none=True)
        out = router(x)
        assert out["logits"].shape == (16, n_exp)
        assert isinstance(out["routing"], AdaptiveRoutingResult)
        assert out["routing"].topk_indices.shape == (16, 8)
        assert float((out["routing"].topk_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert bool((out["query_radii"] < (1.0 / math.sqrt(float(out["kappa"].item())))).all().item())

        # Exact drop-in route() on BOTH hidden states and precomputed logits
        r_from_h = router.route(x)
        r_from_lg = router.route(out["logits"], is_logits=True)
        assert torch.equal(r_from_h.topk_indices, r_from_lg.topk_indices)
        assert torch.allclose(r_from_h.topk_weights, r_from_lg.topk_weights, atol=1e-6)

        loss = F.cross_entropy(out["logits"], targets)
        loss.backward()
        for pname, param in router.named_parameters():
            assert param.grad is not None, f"{kernel}: missing grad for {pname}"
            assert torch.isfinite(param.grad).all(), f"{kernel}: non-finite grad for {pname}"
        assert float(router.proto_tangent.grad.abs().max().item()) > 0.0
        assert float(router.kappa_logit.grad.abs().max().item()) > 0.0

    # 3. Zero-training SVD drop-in from pretrained Euclidean gate + calibrate_adaptive_router + execute_dense_moe
    w_gate = torch.randn(n_exp, d_in) * 0.25
    svd_router = HyperbolicPoincareMoERouter.from_euclidean_gate(w_gate, hyperbolic_dim=12, kappa_init=1.0)
    exp_up = torch.randn(n_exp, 16, d_in) * 0.1
    exp_dn = torch.randn(n_exp, d_in, 16) * 0.1
    cal_rep = svd_router.calibrate_adaptive_router(
        x, exp_up, exp_dn, tiers=(2, 4, 8), max_relative_drift=0.001, min_output_cosine=0.995
    )
    assert cal_rep["passed_drift_gate"] is True
    assert cal_rep["relative_l2_drift"] <= 0.001
    r_svd = svd_router.route(x)
    y_moe = EntropyAdaptiveMoERouter.execute_dense_moe(x, r_svd.topk_indices, r_svd.topk_weights, exp_up, exp_dn)
    assert y_moe.shape == x.shape and torch.isfinite(y_moe).all()

    # Hierarchy embedding helper sanity check
    p_tan, h_meta = embed_hierarchy_in_poincare_ball(num_experts=256, hyperbolic_dim=14, kappa=1.0)
    assert p_tan.shape == (256, 14) and h_meta["max_prototype_radius"] < 1.0


def test_falsifiable_ablation_128_and_256_experts_and_isotropic_negative_control() -> None:
    """Falsifiable head-to-head: Hyperbolic B^d beats Flat Euclidean on 128 & 256 hierarchies; no fake gain on noise!"""
    # 1. 128-expert hierarchical workload
    rep_128 = benchmark_hyperbolic_vs_euclidean_moe(
        num_experts=128,
        d_in=64,
        h_inter=24,
        hyperbolic_dim=12,
        encoder_hidden_dim=72,
        train_steps=260,
        max_relative_drift=0.001,
        min_output_cosine=0.995,
        seed=202655,
    )
    cmp_128 = rep_128["comparison"]
    hyp_128 = rep_128["hyperbolic"]
    hyp_128_05 = hyp_128["ledger_0p5_drift_regime"]
    assert cmp_128["router_efficiency"]["param_reduction_x"] > 1.0
    assert cmp_128["entropy_drop_vs_euclidean"] > 0.015
    assert cmp_128["specialist_top2_mass_gain"] > 0.01
    assert cmp_128["kl_improvement_vs_euclidean"] > 0.01
    assert hyp_128["specialist_top2_mass"] > 0.995
    assert hyp_128["top1_primary_accuracy"] >= 0.85
    assert hyp_128["top8_primary_recall"] >= 0.96
    # Emergent unsupervised hyperbolic radial hierarchy: confident specialists closer to boundary!
    assert rep_128["specialist_mean_radius"] > rep_128["ambiguous_mean_radius"]
    # Strict <0.1% drift gate beats Euclidean significantly
    assert hyp_128["passed_drift_gate"] is True
    assert hyp_128["relative_l2_drift"] <= 0.001
    assert hyp_128["output_cosine"] >= 0.999
    assert cmp_128["active_skip_multiplier_vs_euclidean_strict_x"] >= 1.4
    # Sprint 5C Ledger Gate: mean_active_k <= 3.2 (>= 2.5x skip) at <= 0.5% drift & >= 0.995 cosine!
    assert cmp_128["sprint5c_ledger_gate_passed"] is True
    assert hyp_128_05["mean_active_k"] <= 3.2
    assert hyp_128_05["active_expert_reduction_x"] >= 2.5
    assert cmp_128["active_skip_multiplier_vs_euclidean_0p5_x"] >= 1.6

    # 2. 256-expert Qwen4-scale hierarchical workload (even larger parameter & skip advantage!)
    rep_256 = benchmark_hyperbolic_vs_euclidean_moe(
        num_experts=256,
        d_in=64,
        h_inter=24,
        hyperbolic_dim=14,
        encoder_hidden_dim=96,
        train_steps=280,
        max_relative_drift=0.001,
        min_output_cosine=0.995,
        seed=202656,
    )
    cmp_256 = rep_256["comparison"]
    hyp_256 = rep_256["hyperbolic"]
    hyp_256_05 = hyp_256["ledger_0p5_drift_regime"]
    assert cmp_256["router_efficiency"]["param_reduction_x"] > 1.3
    assert cmp_256["entropy_drop_vs_euclidean"] > 0.025
    assert cmp_256["specialist_top2_mass_gain"] > 0.02
    assert cmp_256["kl_improvement_vs_euclidean"] > 0.02
    assert hyp_256["specialist_top2_mass"] > 0.995
    assert hyp_256["top1_primary_accuracy"] >= 0.85
    assert rep_256["specialist_mean_radius"] > rep_256["ambiguous_mean_radius"]
    assert hyp_256["passed_drift_gate"] is True
    assert hyp_256["relative_l2_drift"] <= 0.001
    assert cmp_256["active_skip_multiplier_vs_euclidean_strict_x"] >= 1.5
    assert cmp_256["sprint5c_ledger_gate_passed"] is True
    assert hyp_256_05["mean_active_k"] <= 3.2
    assert hyp_256_05["active_expert_reduction_x"] >= 2.5
    assert cmp_256["active_skip_multiplier_vs_euclidean_0p5_x"] >= 1.8

    # 3. Anti-Goodharting Isotropic Flat-Noise Negative Control: MUST NOT fabricate fake pruning!
    rep_iso = benchmark_hyperbolic_vs_euclidean_moe(
        num_experts=128,
        d_in=64,
        h_inter=24,
        hyperbolic_dim=12,
        encoder_hidden_dim=72,
        train_steps=120,
        max_relative_drift=0.001,
        min_output_cosine=0.995,
        isotropic_noise_mode=True,
        seed=202657,
    )
    assert rep_iso["ambiguous_mean_radius"] < 0.15  # Collapses pure noise cleanly toward Poincare origin!
    assert rep_iso["hyperbolic"]["mean_active_k"] >= 7.8
    assert rep_iso["hyperbolic"]["active_expert_reduction_x"] <= 1.05
    assert rep_iso["hyperbolic"]["relative_l2_drift"] <= 0.001
    assert rep_iso["comparison"]["sprint5c_ledger_gate_passed"] is False
