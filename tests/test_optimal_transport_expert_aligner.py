"""Tests & Empirical Proofs for Wave 31A: Optimal-Transport Expert Neuron Alignment (W / S_{d_ff})."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qwen_learning.optimal_transport_expert_aligner import (
    AlignmentResult,
    VERSION,
    align_cross_layer_attention_heads,
    align_cross_layer_ffn_layers,
    align_diagonal_rescaling_symmetry,
    align_moe_4d_cube,
    align_moe_experts_hungarian,
    align_moe_experts_sinkhorn,
    align_moe_layer_inplace,
    apply_swiglu_symmetry,
    compose_permutations,
    evaluate_alignment_compression_impact,
    fit_moe_expert_permutations_streaming,
    invert_permutation,
    make_synthetic_permuted_cross_layer_attention,
    make_synthetic_permuted_cross_layer_ffn,
    make_synthetic_permuted_swiglu_moe,
    moe_swiglu_forward,
    project_transport_to_permutation,
    sinkhorn_knopp_ot,
    swiglu_forward,
    validate_permutation,
    verify_swiglu_functional_invariance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "optimal_transport_expert_aligner.py"
TEST_PATH = REPO_ROOT / "tests" / "test_optimal_transport_expert_aligner.py"


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply exact NeoX-style Rotary Position Embeddings (RoPE) to `(B, H, T, head_dim)`."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    pos = torch.arange(seq_len, dtype=x.dtype, device=x.device).unsqueeze(1)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=x.dtype, device=x.device) / float(half)))
    angles = pos * inv_freq.unsqueeze(0)  # (T, half)
    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _causal_gqa_rope_forward(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    b_q: torch.Tensor | None = None,
    b_k: torch.Tensor | None = None,
    b_v: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact causal Grouped-Query Attention with sinusoidal RoPE."""
    bsz, seq_len, d_model = x.shape
    head_dim = w_q.shape[0] // num_q_heads
    g_size = num_q_heads // num_kv_heads

    q = F.linear(x, w_q, b_q).reshape(bsz, seq_len, num_q_heads, head_dim).transpose(1, 2)
    k = F.linear(x, w_k, b_k).reshape(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = F.linear(x, w_v, b_v).reshape(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

    q = _apply_rope(q)
    k = _apply_rope(k)

    if g_size > 1:
        k = k.repeat_interleave(g_size, dim=1)
        v = v.repeat_interleave(g_size, dim=1)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(head_dim))
    causal_mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1)
    scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    attn = F.softmax(scores, dim=-1)
    ctx = torch.matmul(attn, v)  # (B, H_q, T, head_dim)
    ctx_cat = ctx.transpose(1, 2).reshape(bsz, seq_len, num_q_heads * head_dim)
    return F.linear(ctx_cat, w_o)


def test_lazy_torch_and_scipy_imports_and_pure_numpy_helpers() -> None:
    """Importing the aligner & running pure-NumPy group helpers must NOT import torch or scipy."""
    code = (
        "import sys, numpy as np; "
        "import qwen_learning.optimal_transport_expert_aligner as m; "
        "p = m.validate_permutation([2, 0, 3, 1], 4); "
        "inv = m.invert_permutation(p); "
        "assert np.array_equal(m.compose_permutations(inv, p), np.arange(4)); "
        "rng = np.random.default_rng(7); "
        "wg = rng.standard_normal((4, 6)); wu = rng.standard_normal((4, 6)); wd = rng.standard_normal((6, 4)); "
        "g2, u2, d2 = m.apply_swiglu_symmetry_numpy(wg, wu, wd, p, signs=[1, -1, 1, -1], up_down_scales=[0.5, 2.0, 1.5, 0.8]); "
        "x = rng.standard_normal((5, 6)); "
        "silu = lambda z: z / (1.0 + np.exp(-z)); "
        "y0 = (silu(x @ wg.T) * (x @ wu.T)) @ wd.T; "
        "y1 = (silu(x @ g2.T) * (x @ u2.T)) @ d2.T; "
        "assert np.max(np.abs(y0 - y1)) < 1e-13; "
        "st = m.compute_cross_expert_stats_numpy(np.stack([wg, g2]), np.stack([wu, u2]), np.stack([wd, d2])); "
        "assert st['residual_var'] >= 0.0; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'; "
        "print(m.VERSION)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert VERSION in proc.stdout


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Both deliverable files must use strict LF (zero CR) and contain zero unregistered env tokens."""
    env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
    for path in (MODULE_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert env_pat.findall(text) == [], f"Unregistered env tokens found in {path}"


def test_exact_swiglu_moe_functional_invariance_hungarian_sinkhorn_and_inplace() -> None:
    """Prove exact 0.0 functional error (< 1e-6 FP32, < 1e-13 FP64) on real routed SwiGLU MoE blocks."""
    syn = make_synthetic_permuted_swiglu_moe(
        num_experts=8,
        d_ff=64,
        d_model=48,
        specialization_std=0.20,
        random_signs=True,
        random_gauge_range=(0.5, 2.0),
        seed=101,
    )
    g0, u0, d0, router = syn["gate_stack"], syn["up_stack"], syn["down_stack"], syn["router_weight"]
    gen = torch.Generator(device="cpu").manual_seed(555)
    x_eval = torch.randn((4, 12, 48), generator=gen, dtype=torch.float32)
    y_moe_ref = moe_swiglu_forward(x_eval, g0, u0, d0, router, top_k=2, activation="silu")

    # 1. Exact Hungarian (pure permutation)
    (gh, uh, dh), res_h = align_moe_experts_hungarian(g0, u0, d0, verify_invariance=True)
    y_moe_h = moe_swiglu_forward(x_eval, gh, uh, dh, router, top_k=2, activation="silu")
    assert float((y_moe_h - y_moe_ref).abs().max().item()) < 1e-6
    assert res_h.max_functional_err is not None and res_h.max_functional_err < 1e-6
    assert res_h.extra_storage_bytes == 0 and res_h.extra_runtime_ops == 0
    assert res_h.gate_up_scales is None

    # 2. Exact Hungarian with signed diagonal (W_u, W_d) gauge on SwiGLU (W_g untouched!)
    (ghs, uhs, dhs), res_hs = align_moe_experts_hungarian(
        g0, u0, d0, sign_symmetry=True, diagonal_rescale=True, activation="silu", verify_invariance=True
    )
    y_moe_hs = moe_swiglu_forward(x_eval, ghs, uhs, dhs, router, top_k=2, activation="silu")
    assert float((y_moe_hs - y_moe_ref).abs().max().item()) < 1e-6
    assert res_hs.max_functional_err is not None and res_hs.max_functional_err < 1e-6
    assert res_hs.gate_up_scales is None  # SiLU is non-homogeneous -> never scales W_g!
    assert res_hs.signs is not None and res_hs.up_down_scales is not None

    # 3. Sinkhorn-Knopp across all 3 exact permutation rounding modes
    for rounding in ("hybrid", "hungarian", "greedy"):
        (gs, us, ds), res_s = align_moe_experts_sinkhorn(
            g0, u0, d0, reg=0.05, sinkhorn_iters=35, rounding=rounding, sign_symmetry=True, verify_invariance=True
        )
        y_moe_s = moe_swiglu_forward(x_eval, gs, us, ds, router, top_k=2, activation="silu")
        assert float((y_moe_s - y_moe_ref).abs().max().item()) < 1e-6
        assert res_s.max_functional_err is not None and res_s.max_functional_err < 1e-6
        assert res_s.sinkhorn_max_marginal_err is not None and res_s.sinkhorn_max_marginal_err < 1e-2

    # 4. FP64 machine-precision invariance (< 1e-13)
    (g64, u64, d64), _ = align_moe_experts_hungarian(
        g0.double(), u0.double(), d0.double(), sign_symmetry=True, diagonal_rescale=True
    )
    inv64 = verify_swiglu_functional_invariance(
        (g0.double(), u0.double(), d0.double()), (g64, u64, d64), activation="silu"
    )
    assert inv64["max_abs_err"] < 1e-13

    # 5. Exact (D_e W_g, D_e^{-1} W_u) diagonal gauge symmetry on homogeneous ReGLU & Bilinear
    for act in ("reglu", "bilinear"):
        (ga, ua, da), info_a = align_diagonal_rescaling_symmetry(g0, u0, d0, activation=act, allow_sign=True)
        assert info_a["gate_up_scales"] is not None
        inv_a = verify_swiglu_functional_invariance((g0, u0, d0), (ga, ua, da), activation=act)
        assert inv_a["max_abs_err"] < 1e-6, f"activation={act} err={inv_a['max_abs_err']}"

    # 6. Production in-place API preserves FP32 and BF16 dtype/shape with exact invariance
    g_ip, u_ip, d_ip = g0.clone(), u0.clone(), d0.clone()
    res_ip = align_moe_layer_inplace(g_ip, u_ip, d_ip, sign_symmetry=True, verify_invariance=True)
    y_moe_ip = moe_swiglu_forward(x_eval, g_ip, u_ip, d_ip, router, top_k=2, activation="silu")
    assert float((y_moe_ip - y_moe_ref).abs().max().item()) < 1e-6
    assert res_ip.extra_storage_bytes == 0 and res_ip.extra_runtime_ops == 0
    manifest_json = json.dumps(res_ip.to_manifest_dict())
    assert "variance_reduction_ratio" in manifest_json

    g_bf, u_bf, d_bf = g0.to(torch.bfloat16), u0.to(torch.bfloat16), d0.to(torch.bfloat16)
    align_moe_layer_inplace(g_bf, u_bf, d_bf, method="hungarian")
    assert g_bf.dtype == torch.bfloat16 and u_bf.dtype == torch.bfloat16 and d_bf.dtype == torch.bfloat16


def test_hungarian_monotone_convergence_and_sign_gauge_advantage() -> None:
    """Prove monotone Frechet objective descent & dramatic gain from sign + diagonal gauge symmetry."""
    syn = make_synthetic_permuted_swiglu_moe(
        num_experts=12,
        d_ff=64,
        d_model=64,
        specialization_std=0.18,
        random_signs=True,
        random_gauge_range=(0.45, 2.2),
        seed=202,
    )
    g0, u0, d0 = syn["gate_stack"], syn["up_stack"], syn["down_stack"]

    _, res_perm = align_moe_experts_hungarian(g0, u0, d0, sign_symmetry=False, diagonal_rescale=False)
    _, res_sign = align_moe_experts_hungarian(g0, u0, d0, sign_symmetry=True, diagonal_rescale=False)
    _, res_full = align_moe_experts_hungarian(g0, u0, d0, sign_symmetry=True, diagonal_rescale=True)

    # Strictly non-increasing objective history in exact Hungarian coordinate descent
    for res in (res_perm, res_sign, res_full):
        hist = res.objective_history
        assert len(hist) >= 2
        for a, b in zip(hist, hist[1:]):
            assert b <= a + 1e-5, f"Non-monotone objective history: {hist}"
        for e in range(res.num_experts):
            validate_permutation(res.permutations[e], n=res.d_ff)

    # Adding exact sign symmetry & diagonal gauge strictly lowers residual variance even further!
    assert res_sign.residual_var_after < res_perm.residual_var_after * 0.75
    assert res_full.residual_var_after < res_sign.residual_var_after * 0.85
    assert res_full.variance_reduction_ratio > 0.85
    assert res_full.mean_expert_cosine_after > 0.90


def test_sinkhorn_doubly_stochastic_tiled_parity_and_large_dff() -> None:
    """Verify doubly stochastic Sinkhorn plans, dense vs tiled parity, and large d_ff=1536 scaling."""
    # 1. Exact doubly stochastic transport plan check
    gen = torch.Generator(device="cpu").manual_seed(303)
    cost = torch.rand((48, 48), generator=gen, dtype=torch.float32)
    plan, marg_err = sinkhorn_knopp_ot(cost, reg=0.05, max_iters=60, tol=1e-5)
    assert marg_err < 1e-3
    assert float(plan.min().item()) >= 0.0
    for mode in ("hungarian", "hybrid", "greedy"):
        perm = project_transport_to_permutation(plan, rounding=mode, cost=cost)
        validate_permutation(perm, n=48)

    # 2. Dense vs Tiled Sinkhorn parity on same MoE layer
    syn = make_synthetic_permuted_swiglu_moe(num_experts=6, d_ff=96, d_model=64, specialization_std=0.18, seed=304)
    g0, u0, d0 = syn["gate_stack"], syn["up_stack"], syn["down_stack"]
    (_, _, _), res_dense = align_moe_experts_sinkhorn(
        g0, u0, d0, reg=0.04, sinkhorn_iters=35, rounding="hybrid", max_dense_dim=1024, verify_invariance=True
    )
    (_, _, _), res_tiled = align_moe_experts_sinkhorn(
        g0,
        u0,
        d0,
        reg=0.04,
        sinkhorn_iters=35,
        rounding="hybrid",
        max_dense_dim=32,
        chunk_size=32,
        verify_invariance=True,
    )
    assert res_dense.max_functional_err is not None and res_dense.max_functional_err < 1e-6
    assert res_tiled.max_functional_err is not None and res_tiled.max_functional_err < 1e-6
    assert abs(res_dense.variance_reduction_ratio - res_tiled.variance_reduction_ratio) < 0.02
    assert res_tiled.variance_reduction_ratio > 0.80

    # 3. Large d_ff = 1536 tiled Sinkhorn test (memory-bounded O(chunk_size * d_ff) scratch!)
    syn_big = make_synthetic_permuted_swiglu_moe(
        num_experts=3, d_ff=1536, d_model=32, specialization_std=0.15, low_rank_spec=2, seed=305
    )
    (gb, ub, db), res_big = align_moe_experts_sinkhorn(
        syn_big["gate_stack"],
        syn_big["up_stack"],
        syn_big["down_stack"],
        reg=0.04,
        sinkhorn_iters=20,
        max_iters=2,
        rounding="greedy",
        max_dense_dim=512,
        chunk_size=256,
        verify_invariance=True,
    )
    assert res_big.d_ff == 1536
    assert res_big.max_functional_err is not None and res_big.max_functional_err < 1e-5
    assert res_big.variance_reduction_ratio > 0.65
    for e in range(3):
        validate_permutation(res_big.permutations[e], n=1536)


def test_activation_weighted_fisher_alignment_beats_unweighted_on_anisotropic_inputs() -> None:
    """Prove activation-weighted Fisher features beat unweighted alignment in active input subspace."""
    gen = torch.Generator(device="cpu").manual_seed(404)
    rng = np.random.default_rng(404)
    n_exp, d_ff, d_model = 8, 48, 64
    active_dim = 8

    # Anisotropic input distribution: first 8 channels carry ~99% of input activation variance
    std_vec = torch.full((d_model,), 0.05, dtype=torch.float32)
    std_vec[:active_dim] = 3.0
    x_cal = torch.randn((128, d_model), generator=gen) * std_vec.unsqueeze(0)
    x_oos = torch.randn((128, d_model), generator=gen) * std_vec.unsqueeze(0)
    h_in_diag = x_cal.pow(2).mean(dim=0)

    # Experts share identical active-subspace neurons, while dead/quiet channels have huge i.i.d. decoy noise
    base_g = torch.randn((d_ff, d_model), generator=gen) * 0.2
    base_u = torch.randn((d_ff, d_model), generator=gen) * 0.2
    base_d = torch.randn((d_model, d_ff), generator=gen) * 0.2

    gates = torch.empty((n_exp, d_ff, d_model))
    ups = torch.empty((n_exp, d_ff, d_model))
    downs = torch.empty((n_exp, d_model, d_ff))
    for e in range(n_exp):
        wg = base_g.clone()
        wu = base_u.clone()
        wd = base_d.clone()
        # Small specialization in active subspace, HUGE confounding noise in inactive channels
        wg[:, :active_dim] += torch.randn((d_ff, active_dim), generator=gen) * 0.02
        wu[:, :active_dim] += torch.randn((d_ff, active_dim), generator=gen) * 0.02
        wg[:, active_dim:] = torch.randn((d_ff, d_model - active_dim), generator=gen) * 0.8
        wu[:, active_dim:] = torch.randn((d_ff, d_model - active_dim), generator=gen) * 0.8
        wd = torch.randn((d_model, d_ff), generator=gen) * 0.5
        perm = rng.permutation(d_ff).astype(np.int64) if e > 0 else np.arange(d_ff, dtype=np.int64)
        gates[e], ups[e], downs[e] = apply_swiglu_symmetry(wg, wu, wd, perm)

    (g_eu, u_eu, _), _ = align_moe_experts_hungarian(gates, ups, downs, proj_weights=(1.0, 1.0, 0.2))
    (g_act, u_act, _), _ = align_moe_experts_hungarian(
        gates, ups, downs, activations=x_cal, fisher_damp=0.01, proj_weights=(1.0, 1.0, 0.05)
    )
    (g_fdiag, u_fdiag, _), _ = align_moe_experts_hungarian(
        gates, ups, downs, fisher_in=h_in_diag, fisher_damp=0.01, proj_weights=(1.0, 1.0, 0.05)
    )

    def _oos_preact_variance(gs: torch.Tensor, us: torch.Tensor) -> float:
        # Cross-expert variance of actual pre-activations X_oos W^T on unseen held-out probes
        pg = torch.einsum("nd,efd->enf", x_oos, gs)
        pu = torch.einsum("nd,efd->enf", x_oos, us)
        vg = (pg - pg.mean(dim=0, keepdim=True)).pow(2).mean().item()
        vu = (pu - pu.mean(dim=0, keepdim=True)).pow(2).mean().item()
        return float(vg + vu)

    var_eu = _oos_preact_variance(g_eu, u_eu)
    var_act = _oos_preact_variance(g_act, u_act)
    var_fdiag = _oos_preact_variance(g_fdiag, u_fdiag)
    assert var_act < var_eu * 0.25, f"Full activation Fisher failed to beat Euclidean: {var_act} vs {var_eu}"
    assert var_fdiag < var_eu * 0.25, f"Diagonal Fisher failed to beat Euclidean: {var_fdiag} vs {var_eu}"


def test_dramatic_variance_entropy_tucker_and_e8_swiglu_oos_cosine_at_equal_bit_budget() -> None:
    """Prove sharply lower residual norm, entropy, Tucker SVD error, & higher e8_1p6bit/e8_2bit OOS cosine!"""
    syn = make_synthetic_permuted_swiglu_moe(
        num_experts=12,
        d_ff=96,
        d_model=96,
        specialization_std=0.22,
        low_rank_spec=4,
        seed=505,
    )
    report = evaluate_alignment_compression_impact(
        syn["gate_stack"],
        syn["up_stack"],
        syn["down_stack"],
        method="hungarian",
        tucker_rank=8,
        e8_modes=("e8_1p6bit", "e8_2bit"),
        eval_tokens=64,
        seed=505,
    )
    aln = report["alignment"]
    before = report["before"]
    after = report["after"]

    # 1. Exact functional invariance & zero overhead
    assert aln["max_functional_err"] < 1e-6
    assert aln["extra_storage_bytes"] == 0
    assert aln["extra_runtime_ops"] == 0

    # 2. Dramatic cross-expert residual variance, Frobenius norm, cosine, & Shannon entropy collapse
    assert aln["variance_reduction_ratio"] > 0.80
    assert aln["residual_norm_reduction_pct"] > 55.0
    assert aln["mean_expert_cosine_after"] > aln["mean_expert_cosine_before"] + 0.70
    assert aln["residual_entropy_bits_after"] < aln["residual_entropy_bits_before"] - 1.0

    # 3. Sharp collapse in rank-8 Tucker Shared-Basis SVD relative error
    assert after["tucker_mean_rel_err"] < before["tucker_mean_rel_err"] * 0.45

    # 4. Higher real e8_1p6bit AND e8_2bit SwiGLU held-out OOS cosine at the EXACT SAME bit budget!
    for mode in ("e8_1p6bit", "e8_2bit"):
        b_m = before["e8"][mode]
        a_m = after["e8"][mode]
        assert a_m["e8_residual_bytes"] == b_m["e8_residual_bytes"]  # EXACT SAME bit budget!
        assert a_m["mean_swiglu_oos_cosine"] > b_m["mean_swiglu_oos_cosine"] + 0.10
        assert a_m["min_swiglu_oos_cosine"] > b_m["min_swiglu_oos_cosine"] + 0.10
        assert a_m["mean_swiglu_oos_mse"] < b_m["mean_swiglu_oos_mse"] * 0.10

    # 5. Also verify Sinkhorn-Knopp achieves equivalent E8 SwiGLU OOS cosine leap at equal bit budget
    rep_sink = evaluate_alignment_compression_impact(
        syn["gate_stack"],
        syn["up_stack"],
        syn["down_stack"],
        method="sinkhorn",
        tucker_rank=8,
        e8_modes=("e8_1p6bit", "e8_2bit"),
        eval_tokens=64,
        seed=505,
    )
    assert rep_sink["alignment"]["max_functional_err"] < 1e-6
    assert rep_sink["alignment"]["variance_reduction_ratio"] > 0.80
    assert rep_sink["after"]["e8"]["e8_1p6bit"]["mean_swiglu_oos_cosine"] > 0.98
    assert rep_sink["after"]["e8"]["e8_2bit"]["mean_swiglu_oos_cosine"] > 0.99


def test_fractal_3d_cube_and_e8_tans_compressed_bits_collapse() -> None:
    """Prove OT alignment slashes REAL Wave 19A Fractal 3D Cube AND E8+tANS compressed bits/weight!"""
    from qwen_learning.cross_layer_lie_transport_compressor import compress_independent_e8_tans_stack
    from qwen_learning.fractal_3d_cube_compressor import Fractal3DConfig, Fractal3DCubeCompressor

    gen = torch.Generator(device="cpu").manual_seed(606)
    rng = np.random.default_rng(606)
    n_l, n_e, d_ff, d_model = 4, 8, 64, 64

    # Construct spatially structured 8x8 tile motifs shared across layers & experts, then randomly permute neurons!
    base_g = torch.randn((8, 8), generator=gen).repeat(d_ff // 8, d_model // 8) * 0.06
    base_g = base_g + torch.randn((d_ff, d_model), generator=gen) * 0.008
    base_u = torch.randn((8, 8), generator=gen).repeat(d_ff // 8, d_model // 8) * 0.06
    base_u = base_u + torch.randn((d_ff, d_model), generator=gen) * 0.008
    base_d = torch.randn((8, 8), generator=gen).repeat(d_model // 8, d_ff // 8) * 0.06
    base_d = base_d + torch.randn((d_model, d_ff), generator=gen) * 0.008

    g_cube = torch.empty((n_l, n_e, d_ff, d_model))
    u_cube = torch.empty((n_l, n_e, d_ff, d_model))
    d_cube = torch.empty((n_l, n_e, d_model, d_ff))
    for l in range(n_l):
        for e in range(n_e):
            wg = base_g * (1.0 + 0.04 * l) + torch.randn((d_ff, d_model), generator=gen) * 0.006
            wu = base_u * (1.0 + 0.04 * l) + torch.randn((d_ff, d_model), generator=gen) * 0.006
            wd = base_d * (1.0 + 0.04 * l) + torch.randn((d_model, d_ff), generator=gen) * 0.006
            perm = np.arange(d_ff, dtype=np.int64) if (l == 0 and e == 0) else rng.permutation(d_ff).astype(np.int64)
            g_cube[l, e], u_cube[l, e], d_cube[l, e] = apply_swiglu_symmetry(wg, wu, wd, perm)

    (g_aln, u_aln, d_aln), summary = align_moe_4d_cube(g_cube, u_cube, d_cube, method="hungarian")
    assert summary["extra_storage_bytes"] == 0
    assert summary["variance_reduction_ratio"] > 0.85

    # Exact functional invariance on every (layer, expert)
    inv = verify_swiglu_functional_invariance(
        (g_cube.reshape(-1, d_ff, d_model), u_cube.reshape(-1, d_ff, d_model), d_cube.reshape(-1, d_model, d_ff)),
        (g_aln.reshape(-1, d_ff, d_model), u_aln.reshape(-1, d_ff, d_model), d_aln.reshape(-1, d_model, d_ff)),
    )
    assert inv["max_abs_err"] < 1e-6

    # 1. Real Wave 19A Fractal 3D Cube compression BEFORE vs AFTER OT alignment
    cfg = Fractal3DConfig(atlas_size=16, target_cosine=0.985, min_atlas_match_cosine=0.80, backend="cpu", seed=606)
    pkg_before, _ = Fractal3DCubeCompressor.compress(u_cube, config=cfg)
    pkg_after, _ = Fractal3DCubeCompressor.compress(u_aln, config=cfg)
    u_after_rec = Fractal3DCubeCompressor.decompress(pkg_after)
    cos_after = float(F.cosine_similarity(u_aln.reshape(1, -1), u_after_rec.reshape(1, -1)).item())

    assert pkg_before.fractal_used is False
    assert pkg_after.fractal_used is True
    assert cos_after >= 0.980
    assert pkg_after.mean_atlas_match_cosine > pkg_before.mean_atlas_match_cosine + 0.20
    assert pkg_after.effective_bits_per_weight < pkg_before.effective_bits_per_weight * 0.10  # >10x b/w collapse!
    assert pkg_after.tile_stream_bits_per_weight < 0.15

    # 2. Real E8+tANS residual bitstream compression at equal total reconstruction accuracy (Layer 0)
    u0_raw = u_cube[0]  # (E, 64, 64)
    u0_aln = u_aln[0]   # (E, 64, 64)
    mean_raw = u0_raw.mean(dim=0, keepdim=True)
    mean_aln = u0_aln.mean(dim=0, keepdim=True)
    # Absolute tolerance = 5% of total expert norm -> target relative residual tolerance scales with residual norm!
    raw_res_list = [u0_raw[e] - mean_raw[0] for e in range(n_e)]
    aln_res_list = [u0_aln[e] - mean_aln[0] for e in range(n_e)]
    tol_abs = 0.08 * float(u0_raw[0].norm().item())
    # Target cosine per residual needed to stay within the SAME absolute error tol_abs
    raw_rel = min(0.95, tol_abs / max(float(raw_res_list[0].norm().item()), 1e-8))
    aln_rel = min(0.95, tol_abs / max(float(aln_res_list[0].norm().item()), 1e-8))
    raw_e8_pkg = compress_independent_e8_tans_stack(
        raw_res_list, target_cosine=max(0.50, math.sqrt(max(0.0, 1.0 - raw_rel * raw_rel))), backend="cpu", seed=606
    )
    aln_e8_pkg = compress_independent_e8_tans_stack(
        aln_res_list, target_cosine=max(0.50, math.sqrt(max(0.0, 1.0 - aln_rel * aln_rel))), backend="cpu", seed=606
    )
    assert aln_e8_pkg.effective_bits_per_weight < raw_e8_pkg.effective_bits_per_weight * 0.50


def test_cross_layer_ffn_alignment_unlocks_wave14a_lie_transport() -> None:
    """Prove cross-layer FFN alignment has 0.0 error & unlocks Wave 14A SO(8) Lie-Transport!"""
    from qwen_learning.cross_layer_lie_transport_compressor import fit_cross_layer_lie_transport

    syn = make_synthetic_permuted_cross_layer_ffn(num_layers=6, d_ff=64, d_model=64, drift_std=0.10, seed=707)
    gates, ups, downs = syn["gates"], syn["ups"], syn["downs"]

    (g_chain, u_chain, d_chain), res_chain = align_cross_layer_ffn_layers(gates, ups, downs, reference="chain")
    (g_cons, u_cons, d_cons), res_cons = align_cross_layer_ffn_layers(gates, ups, downs, reference="consensus")

    # Exact 0.0 functional invariance on every layer for both chain and consensus modes
    x_probe = torch.randn((16, 64), generator=torch.Generator().manual_seed(708))
    for l in range(6):
        y_ref = swiglu_forward(x_probe, gates[l], ups[l], downs[l])
        y_ch = swiglu_forward(x_probe, g_chain[l], u_chain[l], d_chain[l])
        y_co = swiglu_forward(x_probe, g_cons[l], u_cons[l], d_cons[l])
        assert float((y_ch - y_ref).abs().max().item()) < 1e-6
        assert float((y_co - y_ref).abs().max().item()) < 1e-6

    assert res_chain.adjacent_cosine_after > res_chain.adjacent_cosine_before + 0.70
    assert res_chain.adjacent_diff_norm_after < res_chain.adjacent_diff_norm_before * 0.40
    assert res_cons.cross_layer_var_after < res_cons.cross_layer_var_before * 0.30

    # Real Wave 14A Cross-Layer Lie-Transport compression BEFORE vs AFTER alignment!
    pkg_before = fit_cross_layer_lie_transport(ups, mode="auto", target_cosine=0.985, backend="cpu", seed=707)
    pkg_after = fit_cross_layer_lie_transport(u_chain, mode="auto", target_cosine=0.985, backend="cpu", seed=707)

    assert pkg_before.transport_used is False  # Permuted layers kill depth correlation -> fallback!
    assert pkg_after.transport_used is True    # Aligned layers unlock SO(8) Lie-Transport!
    assert pkg_after.rho_depth > pkg_before.rho_depth + 0.50
    assert pkg_after.effective_bits_per_weight < pkg_before.effective_bits_per_weight


def test_cross_layer_attention_head_gqa_mha_rope_exact_invariance() -> None:
    """Prove exact < 1e-6 RoPE causal GQA & MHA invariance + head/V-O alignment across layers."""
    gen = torch.Generator(device="cpu").manual_seed(808)
    for num_q, num_kv, scramble_vo, ref_mode in (
        (8, 2, True, "chain"),
        (8, 2, True, "consensus"),
        (4, 4, True, "chain"),
    ):
        syn = make_synthetic_permuted_cross_layer_attention(
            num_layers=5,
            num_q_heads=num_q,
            num_kv_heads=num_kv,
            head_dim=16,
            drift_std=0.10,
            scramble_vo_channels=scramble_vo,
            seed=808 + num_kv,
        )
        qs, ks, vs, os_ = syn["q_weights"], syn["k_weights"], syn["v_weights"], syn["o_weights"]
        q_biases = [torch.randn((num_q * 16,), generator=gen) * 0.05 for _ in range(5)]
        k_biases = [torch.randn((num_kv * 16,), generator=gen) * 0.05 for _ in range(5)]
        v_biases = [torch.randn((num_kv * 16,), generator=gen) * 0.05 for _ in range(5)]

        aligned, res = align_cross_layer_attention_heads(
            qs,
            ks,
            vs,
            os_,
            num_q_heads=num_q,
            num_kv_heads=num_kv,
            q_biases=q_biases,
            k_biases=k_biases,
            v_biases=v_biases,
            reference=ref_mode,
            align_vo_channels=True,
        )
        assert res.extra_storage_bytes == 0 and res.extra_runtime_ops == 0
        assert res.adjacent_cosine_after > res.adjacent_cosine_before + 0.50
        assert res.adjacent_diff_norm_after < res.adjacent_diff_norm_before * 0.50

        # Exact causal GQA + RoPE forward invariance on EVERY layer
        x_seq = torch.randn((2, 10, num_q * 16), generator=gen, dtype=torch.float32)
        for l in range(5):
            y_ref = _causal_gqa_rope_forward(
                x_seq,
                qs[l],
                ks[l],
                vs[l],
                os_[l],
                num_q_heads=num_q,
                num_kv_heads=num_kv,
                b_q=q_biases[l],
                b_k=k_biases[l],
                b_v=v_biases[l],
            )
            y_aln = _causal_gqa_rope_forward(
                x_seq,
                aligned["q_weights"][l],
                aligned["k_weights"][l],
                aligned["v_weights"][l],
                aligned["o_weights"][l],
                num_q_heads=num_q,
                num_kv_heads=num_kv,
                b_q=aligned["q_biases"][l],
                b_k=aligned["k_biases"][l],
                b_v=aligned["v_biases"][l],
            )
            err = float((y_aln - y_ref).abs().max().item())
            assert err < 1e-6, f"GQA({num_q},{num_kv},{ref_mode}) layer {l} RoPE err={err}"


def test_streaming_o1_parity_edge_cases_and_iid_negative_control() -> None:
    """Verify O(1)-expert streaming parity, edge cases (E=1, 2-layer MLP), & i.i.d. negative control."""
    syn = make_synthetic_permuted_swiglu_moe(num_experts=8, d_ff=48, d_model=48, specialization_std=0.20, seed=909)
    g0, u0, d0 = syn["gate_stack"], syn["up_stack"], syn["down_stack"]

    _, res_batch = align_moe_experts_hungarian(g0, u0, d0, max_iters=5)
    res_stream = fit_moe_expert_permutations_streaming(
        list(range(8)),
        lambda eid: (g0[eid], u0[eid], d0[eid]),
        method="hungarian",
        max_iters=5,
    )
    assert np.array_equal(res_batch.permutations, res_stream.permutations)
    assert abs(res_batch.residual_var_after - res_stream.residual_var_after) < 1e-7

    # Edge case: E=1 no-op
    res_one = align_moe_layer_inplace(g0[:1].clone(), u0[:1].clone(), d0[:1].clone())
    assert res_one.iterations == 0 and res_one.variance_reduction_ratio == 0.0

    # Edge case: 2-layer non-gated MLP (gate_stack=None) with ReLU exact invariance
    u_mlp = u0.clone()
    d_mlp = d0.clone()
    res_mlp = align_moe_layer_inplace(None, u_mlp, d_mlp, activation="relu", verify_invariance=True)
    assert res_mlp.max_functional_err is not None and res_mlp.max_functional_err < 1e-6
    assert res_mlp.residual_var_after <= res_mlp.residual_var_before

    # Validation error checks
    with pytest.raises(ValueError):
        validate_permutation([0, 1, 1, 3], n=4)
    with pytest.raises(ValueError):
        align_moe_layer_inplace(g0, u0, d0[:, :10, :])

    # Honest negative control: pure i.i.d. white-noise experts (zero shared structure!)
    gen = torch.Generator(device="cpu").manual_seed(910)
    g_iid = torch.randn((8, 48, 48), generator=gen) * 0.1
    u_iid = torch.randn((8, 48, 48), generator=gen) * 0.1
    d_iid = torch.randn((8, 48, 48), generator=gen) * 0.1
    (gi_a, ui_a, di_a), res_iid = align_moe_experts_hungarian(g_iid, u_iid, d_iid, verify_invariance=True)
    assert res_iid.max_functional_err is not None and res_iid.max_functional_err < 1e-6
    assert res_iid.residual_var_after <= res_iid.residual_var_before + 1e-10
    # Honest: random white noise cannot collapse like structured experts (< 30% chance reduction)
    assert res_iid.variance_reduction_ratio < 0.30
