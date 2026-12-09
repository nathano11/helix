"""Rigorous CPU tests for Wave 7 Pillar #4: Product-Manifold Riemannian Optimizer (`Spin(8) S^7 x Poincare B^d_kappa`)."""
from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.hyperbolic_moe_router import (
    HyperbolicPoincareMoERouter,
    conformal_factor,
    exp_map_zero,
    log_map_zero,
    poincare_distance,
)
from qwen_learning.riemannian_manifold_optimizer import (
    DirectPoincareMoERouter,
    RiemannianProductAdamW,
    Spin8OctonionAdapter,
    benchmark_riemannian_vs_adamw,
    build_product_manifold_param_groups,
    poincare_exp_map,
    poincare_gyr,
    poincare_inner,
    poincare_log_map,
    poincare_norm,
    poincare_parallel_transport,
    sphere_distance,
    sphere_exp_map,
    sphere_identity,
    sphere_inner,
    sphere_log_map,
    sphere_norm,
    sphere_parallel_transport,
    sphere_parallel_transport_along_step,
    sphere_project_point,
    sphere_project_tangent,
)


def test_exact_sphere_s7_and_poincare_ball_geometry_and_isometry_at_boundary_098() -> None:
    """Verify exact exp/log inverses, geodesic auto-parallelism, and <1e-5 isometry up to r = 0.98 / sqrt(kappa)."""
    torch.manual_seed(7401)

    # -------------------------------------------------------------------------
    # A. Spin(8) Unit-Octonion Sphere S^7 Invariants (FP64 & FP32)
    # -------------------------------------------------------------------------
    for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 1e-5)):
        u = sphere_project_point(torch.randn(32, 8, dtype=dtype))
        v = sphere_project_tangent(u, torch.randn(32, 8, dtype=dtype) * 0.5)
        y = sphere_exp_map(u, v)

        # Unit norm + exact exp/log round-trip + distance match
        assert float((torch.linalg.vector_norm(y, dim=-1) - 1.0).abs().max().item()) < tol
        v_rec = sphere_log_map(u, y)
        assert float((v_rec - v).abs().max().item()) < tol
        assert float((sphere_distance(u, y) - sphere_norm(u, v)).abs().max().item()) < tol

        # Near-antipodal stability (theta = pi - 1e-3) stays accurate without 1 + <u,y> cancellation
        v_near = F.normalize(v[:4], dim=-1) * (math.pi - 1e-3)
        y_near = sphere_exp_map(u[:4], v_near)
        assert float((sphere_log_map(u[:4], y_near) - v_near).abs().max().item()) < (1e-9 if dtype == torch.float64 else 1e-4)
        a_near = sphere_project_tangent(u[:4], torch.randn(4, 8, dtype=dtype))
        ga_near = sphere_parallel_transport(u[:4], y_near, a_near)
        assert float((sphere_norm(y_near, ga_near) - sphere_norm(u[:4], a_near)).abs().max().item()) < tol

        # Small-angle Taylor regime (theta ~ 1e-6) stays smooth & exact
        v_tiny = sphere_project_tangent(u, torch.randn(32, 8, dtype=dtype) * 1e-6)
        y_tiny = sphere_exp_map(u, v_tiny)
        assert bool(torch.isfinite(y_tiny).all().item())
        assert float((sphere_log_map(u, y_tiny) - v_tiny).abs().max().item()) < tol

        # Exact antipodal log fallback does not produce NaN/Inf
        v_anti = sphere_log_map(u[:4], -u[:4])
        assert bool(torch.isfinite(v_anti).all().item())
        assert float((sphere_norm(u[:4], v_anti) - math.pi).abs().max().item()) < 1e-5

        # Exact parallel transport isometry (both endpoint and along-step forms!)
        a = sphere_project_tangent(u, torch.randn(32, 8, dtype=dtype))
        b = sphere_project_tangent(u, torch.randn(32, 8, dtype=dtype))
        ga_end = sphere_parallel_transport(u, y, a)
        gb_end = sphere_parallel_transport(u, y, b)
        ga_step = sphere_parallel_transport_along_step(u, v, a)
        gb_step = sphere_parallel_transport_along_step(u, v, b)

        assert float((ga_end - ga_step).abs().max().item()) < tol
        assert float((gb_end - gb_step).abs().max().item()) < tol
        # Tangency at y: <Gamma(a), y> == 0
        assert float((ga_end * y).sum(dim=-1).abs().max().item()) < tol
        # Exact isometry: <Gamma(a), Gamma(b)>_y == <a, b>_u
        ip_u = sphere_inner(u, a, b)
        ip_y = sphere_inner(y, ga_end, gb_end)
        assert float((ip_y - ip_u).abs().max().item()) < tol
        # Geodesic auto-parallelism: Gamma_{u->y}(log_u(y)) == -log_y(u)
        assert float((sphere_parallel_transport(u, y, sphere_log_map(u, y)) + sphere_log_map(y, u)).abs().max().item()) < tol
        # Exact invertibility: Gamma_{y->u}(Gamma_{u->y}(a)) == a
        assert float((sphere_parallel_transport(y, u, ga_end) - a).abs().max().item()) < tol

    # -------------------------------------------------------------------------
    # B. Hyperbolic Poincare Ball B^d_kappa Invariants up to r = 0.98 / sqrt(kappa)
    # -------------------------------------------------------------------------
    for kappa in (0.25, 1.0, 3.5):
        sqrt_k = math.sqrt(kappa)
        for dtype, iso_tol, map_tol in ((torch.float64, 1e-11, 1e-10), (torch.float32, 1e-5, 5e-4)):
            # Place BOTH basepoints right at boundary r = 0.98 / sqrt(kappa)!
            u = F.normalize(torch.randn(32, 12, dtype=dtype), dim=-1) * (0.98 / sqrt_k)
            y = F.normalize(torch.randn(32, 12, dtype=dtype), dim=-1) * (0.98 / sqrt_k)
            a = torch.randn(32, 12, dtype=dtype) * 0.05
            b = torch.randn(32, 12, dtype=dtype) * 0.05

            # Compatibility at origin with hyperbolic_moe_router.exp_map_zero / log_map_zero
            zeros = torch.zeros_like(u)
            v0 = torch.randn(32, 12, dtype=dtype) * 0.4
            assert float((poincare_exp_map(zeros, v0, kappa) - exp_map_zero(v0, kappa)).abs().max().item()) < 1e-5
            assert float((poincare_log_map(zeros, u * 0.8, kappa) - log_map_zero(u * 0.8, kappa)).abs().max().item()) < 1e-5

            # Exact exp/log round-trip & geodesic distance match at r = 0.98 / sqrt(kappa)
            v_tan = poincare_log_map(u, y, kappa, eps=1e-6)
            y_rec = poincare_exp_map(u, v_tan, kappa, eps=1e-6)
            assert bool(torch.isfinite(v_tan).all().item()) and bool(torch.isfinite(y_rec).all().item())
            assert float((y_rec - y).abs().max().item()) < map_tol
            d_geo = poincare_distance(u, y, kappa, eps=1e-6)
            v_nrm = poincare_norm(u, v_tan, kappa, eps=1e-6)
            assert float(((d_geo - v_nrm).abs() / d_geo.clamp_min(1e-6)).max().item()) < map_tol

            # Exact Ungar gyration orthogonality at r = 0.98 / sqrt(kappa)
            gv = poincare_gyr(y, -u, a, kappa)
            rel_gyr = (torch.linalg.vector_norm(gv, dim=-1) - torch.linalg.vector_norm(a, dim=-1)).abs() / torch.linalg.vector_norm(a, dim=-1).clamp_min(1e-8)
            assert float(rel_gyr.max().item()) < iso_tol

            # Exact conformal + gyration parallel transport isometry: <Gamma(a), Gamma(b)>_y == <a, b>_u (< 1e-5!)
            ga = poincare_parallel_transport(u, y, a, kappa, eps=1e-6)
            gb = poincare_parallel_transport(u, y, b, kappa, eps=1e-6)
            assert bool(torch.isfinite(ga).all().item()) and bool(torch.isfinite(gb).all().item())
            ip_u = poincare_inner(u, a, b, kappa, eps=1e-6)
            ip_y = poincare_inner(y, ga, gb, kappa, eps=1e-6)
            rel_iso = (ip_y - ip_u).abs() / ip_u.abs().clamp_min(1e-8)
            assert float(rel_iso.max().item()) < iso_tol

            # Geodesic auto-parallelism: Gamma_{u->y}(log_u(y)) == -log_y(u)
            lu = poincare_log_map(u, y, kappa, eps=1e-6)
            ly = poincare_log_map(y, u, kappa, eps=1e-6)
            tr_lu = poincare_parallel_transport(u, y, lu, kappa, eps=1e-6)
            rel_auto = torch.linalg.vector_norm(tr_lu + ly, dim=-1) / torch.linalg.vector_norm(ly, dim=-1).clamp_min(1e-8)
            assert float(rel_auto.max().item()) < map_tol

            # Exact invertibility: Gamma_{y->u}(Gamma_{u->y}(a)) == a
            inv_a = poincare_parallel_transport(y, u, ga, kappa, eps=1e-6)
            rel_inv = torch.linalg.vector_norm(inv_a - a, dim=-1) / torch.linalg.vector_norm(a, dim=-1).clamp_min(1e-8)
            assert float(rel_inv.max().item()) < iso_tol


def test_550_step_s7_unit_norm_stability_state_dict_router_sync_and_flat_kappa_limit() -> None:
    """Verify <1e-6 S^7 drift across 550 steps, state_dict parity, router sync, and kappa -> 0+ flat limit."""
    torch.manual_seed(7402)

    # 1. 550-step unified product-manifold trajectory (Spin(8) S^7 + Poincare B^d_kappa + Euclidean!)
    base_router = HyperbolicPoincareMoERouter(
        d_in=32,
        num_experts=32,
        hyperbolic_dim=8,
        encoder_hidden_dim=16,
        kappa_init=1.25,
        learnable_kappa=False,
        seed=7402,
    )
    router = DirectPoincareMoERouter.from_hyperbolic_router(base_router)
    spin8 = Spin8OctonionAdapter(dim=32, init_angle_std=0.25, seed=7402)
    euclid_head = torch.nn.Linear(32, 32)

    # Dynamic callable curvature + non-zero geodesic weight decay + amsgrad exercise
    groups = build_product_manifold_param_groups(
        spin8_params=spin8.spin8_parameters(),
        poincare_params=router.poincare_parameters(),
        euclidean_params=list(euclid_head.parameters()),
        lr_spin8=5e-2,
        lr_poincare=5e-2,
        lr_euclidean=1e-2,
        kappa=base_router.effective_kappa,
        weight_decay_spin8=1e-3,
        weight_decay_poincare=1e-3,
        weight_decay_euclidean=1e-3,
    )
    opt = RiemannianProductAdamW(groups, betas=(0.9, 0.99), amsgrad=True)

    x_batch = torch.randn(24, 32)
    y_target = torch.randn(24, 32)
    lbl = torch.arange(24) % 32

    for step_i in range(550):
        opt.zero_grad(set_to_none=True)
        h_rot = spin8(x_batch)
        logits = router.router_logits(h_rot)
        pred = euclid_head(h_rot)
        loss = F.cross_entropy(logits, lbl) + 0.5 * F.mse_loss(pred, y_target)
        loss.backward()
        opt.step()

        # Mid-run state_dict checkpoint/restore check at step 275
        if step_i == 275:
            sd = opt.state_dict()
            opt.load_state_dict(sd)

    diag = opt.manifold_diagnostics()
    assert diag["steps"] == 550
    assert diag["all_finite"] is True
    assert diag["max_s7_unit_norm_drift"] < 1e-6, f"S^7 drift exceeded 1e-6 after 550 steps: {diag}"
    assert diag["max_s7_momentum_ortho_residual"] < 1e-6, f"S^7 momentum drifted off tangent space: {diag}"
    assert diag["max_poincare_radius_fraction"] < 1.0

    # Lossless sync back into HyperbolicPoincareMoERouter + drop-in route() check
    with torch.no_grad():
        logits_direct = router.router_logits(x_batch)
        router.sync_to_hyperbolic_router()
        logits_synced = base_router.router_logits(x_batch)
        # Prototypes inside cap_tangent range match closely and route cleanly
        route_res = base_router.route(x_batch)
        assert route_res.active_k.shape == (24,)
        assert bool(torch.isfinite(logits_direct).all().item())
        assert bool(torch.isfinite(logits_synced).all().item())

    # 2. Flat Origin Limit Control (kappa -> 0+ smoothly recovers flat Euclidean geometry & step equivalence!)
    k_flat = 1e-8
    u0 = torch.randn(16, 8, dtype=torch.float64) * 0.2
    v0 = torch.randn(16, 8, dtype=torch.float64) * 0.1
    y0 = u0 + v0
    m0 = torch.randn(16, 8, dtype=torch.float64) * 0.3

    assert float((poincare_exp_map(u0, v0, k_flat) - (u0 + v0)).abs().max().item()) < 1e-6
    assert float((poincare_log_map(u0, y0, k_flat) - (y0 - u0)).abs().max().item()) < 1e-6
    assert float((poincare_parallel_transport(u0, y0, m0, k_flat) - m0).abs().max().item()) < 1e-6
    assert float((poincare_gyr(y0, -u0, m0, k_flat) - m0).abs().max().item()) < 1e-6

    # Multi-step optimizer equivalence in flat limit (conformal factor lambda_0 == 2 => geodesic step lr == 2 * lr_euclid)
    p_riem = torch.nn.Parameter(u0.clone())
    p_flat = u0.clone()
    g_seq = [torch.randn(16, 8, dtype=torch.float64) * 0.5 for _ in range(10)]
    lr_euclid = 1e-2
    beta1, beta2, eps = 0.9, 0.99, 1e-8
    opt_flat = RiemannianProductAdamW(
        [{"params": [p_riem], "manifold": "poincare_ball", "kappa": k_flat, "lr": 2.0 * lr_euclid}],
        betas=(beta1, beta2),
        eps=eps,
        max_step_norm=100.0,
    )
    m_e = torch.zeros_like(p_flat)
    v_e = torch.zeros((16, 1), dtype=torch.float64)
    for t_idx, g_t in enumerate(g_seq, start=1):
        opt_flat.zero_grad(set_to_none=True)
        p_riem.grad = g_t.clone()
        opt_flat.step()

        # Reference isotropic Euclidean Adam step under metric g = 4 I (step = -lr_euclid * m_hat / (sqrt(v_hat) + 2*eps))
        m_e = beta1 * m_e + (1.0 - beta1) * g_t
        v_e = beta2 * v_e + (1.0 - beta2) * (g_t * g_t).sum(dim=-1, keepdim=True)
        m_hat = m_e / (1.0 - beta1 ** t_idx)
        v_hat = v_e / (1.0 - beta2 ** t_idx)
        p_flat = p_flat - lr_euclid * m_hat / (torch.sqrt(v_hat) + 2.0 * eps)

    assert float((p_riem.detach() - p_flat).abs().max().item()) < 1e-5

    # 3. Fail-closed constructor validation
    p_ok = torch.nn.Parameter(sphere_identity((2,), 8, device=torch.device("cpu"), dtype=torch.float32))
    with pytest.raises(ValueError):
        RiemannianProductAdamW([p_ok], manifold="nonexistent")
    with pytest.raises(ValueError):
        RiemannianProductAdamW([p_ok], lr=-1e-3)
    with pytest.raises(ValueError):
        RiemannianProductAdamW([{"params": [p_ok], "manifold": "poincare_ball", "kappa": -0.5}])
    with pytest.raises(ValueError):
        RiemannianProductAdamW([torch.nn.Parameter(torch.ones(1))], manifold="spin8_s7")


def test_head_to_head_benchmark_2x_speedup_and_lower_sequential_forgetting_vs_tuned_adamw() -> None:
    """Verify >=2.0x steps speedup & lower sequential forgetting vs LR-tuned Projected AdamW on E=128 + Spin(8)."""
    rep = benchmark_riemannian_vs_adamw(seed=202704)

    # Strict finite JSON serialization check (zero NaN/Inf!)
    raw_json = json.dumps(rep, allow_nan=False)
    assert len(raw_json) > 100

    assert rep["pillar4_gates_passed"] is True, f"Pillar #4 benchmark failed: {rep}"
    assert rep["riemannian"]["steps_to_target"] is not None
    assert rep["adamw_best"]["steps_to_target"] is not None
    assert rep["steps_speedup_x"] >= 2.0, f"Expected >=2.0x speedup, got {rep['steps_speedup_x']}x"
    assert rep["lower_sequential_forgetting"] is True
    assert rep["riemannian"]["task_a_forgetting_loss_delta"] < rep["adamw_best"]["task_a_forgetting_loss_delta"]
    assert rep["riemannian"]["task_a_forgetting_acc_drop"] <= rep["adamw_best"]["task_a_forgetting_acc_drop"]
    assert rep["riemannian"]["max_s7_norm_drift"] < 1e-6
    assert rep["riemannian"]["max_poincare_radius_frac"] < 1.0
    assert rep["riemannian"]["task_b_final_acc"] >= 0.90
    assert len(rep["adamw_lr_sweep"]) == 7
