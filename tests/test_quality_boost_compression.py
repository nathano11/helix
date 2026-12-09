"""CPU-only unit & empirical quality tests for Wave-5 Sprint 5B (`quality_boost_compression`).

Verifies all 3 quality-boosting compression mechanisms strictly on CPU (RTX 5090 untouched):
  1. Block-8 Hessian LDLQ Error-Feedback `E8` Quantizer (`ldlq_e8_quantize`): exact Block-8 LDL
     factorization, 0.0 extra weight bits, substantial activation output MSE/SNR gain across
     `e8_1bit`, `e8_1p6bit`, and `e8_2bit` (including non-multiple-of-8 width & `SO(8)` + tower).
  2. Attention `GL(d_head)` Gauge-Canonical Whitening (`whiten_qk_vo_gauge`): exact `< 1e-5`
     pre-quantization functional invariance across non-RoPE/MLA, split-half RoPE, interleaved RoPE,
     GQA, and biases, AND strictly lower post-`E8` attention logit & output MSE at 0 extra bits!
  3. Progressive Anytime Dual-Lattice (`ProgressiveDualLatticeLinear`): exact `L_1` skip-`L_2`
     gating, dynamic `token_entropy` / threshold / `refine_ratio` routing, monotone Pareto frontier
     from `~1.01 b/w` to `~2.02 b/w` (`65,536` centroids), and `--verify-cpu` CLI JSON contract.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import ast
import io
import json
import math
from pathlib import Path
import re

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    E8LatticeLinear,
    _VORONOI_SHIFT_VAL,
    _e8_generator_matrices,
    _voronoi_decode_e8,
)
import qwen_learning.quality_boost_compression as qbc
from qwen_learning.quality_boost_compression import (
    LDLQHessianContext,
    ProgressiveDualLatticeLinear,
    _block8_unit_ldl_from_hessian,
    _get_voronoi_coset_lut,
    _voronoi_snap_single_block_fixed_scale,
    benchmark_progressive_dual_lattice_frontier,
    compute_damped_activation_hessian,
    ldlq_e8_quantize,
    ldlq_e8_quantize_batch,
    main as quality_boost_cli_main,
    prepare_ldlq_hessian_context,
    whiten_qk_vo_gauge,
)


def _apply_rope(x: torch.Tensor, rope_dims: int, *, style: str) -> torch.Tensor:
    """Apply deterministic multi-position RoPE to `(T, H, D)` tensor on leading `rope_dims` dims."""
    if rope_dims <= 0:
        return x
    t_len, _, _ = x.shape
    half = rope_dims // 2
    pos = torch.arange(t_len, dtype=x.dtype, device=x.device).unsqueeze(-1)
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=x.dtype, device=x.device) / float(half))
    angles = pos * freqs.unsqueeze(0)  # (T, half)
    c = torch.cos(angles).unsqueeze(1)
    s = torch.sin(angles).unsqueeze(1)
    out = x.clone()
    if style == "half":
        x1 = x[:, :, :half]
        x2 = x[:, :, half:rope_dims]
        out[:, :, :half] = x1 * c - x2 * s
        out[:, :, half:rope_dims] = x1 * s + x2 * c
    elif style == "interleaved":
        x1 = x[:, :, 0:rope_dims:2]
        x2 = x[:, :, 1:rope_dims:2]
        out[:, :, 0:rope_dims:2] = x1 * c - x2 * s
        out[:, :, 1:rope_dims:2] = x1 * s + x2 * c
    else:
        raise ValueError(style)
    return out


def _run_gqa_attention(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    *,
    hq: int,
    hkv: int,
    rope_dims: int,
    rope_style: str,
    b_q: torch.Tensor | None = None,
    b_k: torch.Tensor | None = None,
    b_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact GQA multi-head attention returning `(logits [H_q, T, T], out [T, D_out])`."""
    t_len = int(x.shape[0])
    d_qk = int(w_q.shape[0]) // hq
    d_v = int(w_v.shape[0]) // hkv
    gqa = hq // hkv

    q = F.linear(x, w_q, b_q).view(t_len, hq, d_qk)
    k = F.linear(x, w_k, b_k).view(t_len, hkv, d_qk)
    v = F.linear(x, w_v, b_v).view(t_len, hkv, d_v)

    q = _apply_rope(q, rope_dims, style=rope_style)
    k = _apply_rope(k, rope_dims, style=rope_style)
    k_rep = k.repeat_interleave(gqa, dim=1)  # (T, hq, d_qk)
    v_rep = v.repeat_interleave(gqa, dim=1)  # (T, hq, d_v)

    # (hq, T, d_qk) @ (hq, d_qk, T) -> (hq, T, T)
    logits = torch.einsum("thd,shd->hts", q, k_rep) * (1.0 / math.sqrt(float(d_qk)))
    probs = torch.softmax(logits, dim=-1)
    ctx = torch.einsum("hts,shd->thd", probs, v_rep).reshape(t_len, hq * d_v)
    out = F.linear(ctx, w_o, None)
    return logits, out


def test_block8_unit_ldl_factorization_and_ldlq_e8_quality_boost() -> None:
    torch.manual_seed(551)

    # 1. Exact Block-8 unit lower-triangular LDL factorization check: ||L_blk D_8 L_blk^T - H|| < 1e-11
    x_h = torch.randn(128, 64, dtype=torch.float64)
    h_mat = compute_damped_activation_hessian(x_h, damp_ratio=0.01)
    l_blk, d_blk = _block8_unit_ldl_from_hessian(h_mat, damp_ratio=0.0)
    b_cnt = 8
    for k in range(b_cnt):
        assert float((l_blk[k, k] - torch.eye(8, dtype=torch.float64)).abs().max().item()) < 1e-12
        for j in range(k + 1, b_cnt):
            assert float(l_blk[k, j].abs().max().item()) == 0.0
    # Reconstruct H_rec[i, j] = sum_k L[i, k] D[k] L[j, k]^T
    ld = torch.einsum("ikab,kbc->ikac", l_blk, d_blk)
    h_rec = torch.einsum("ikac,jkdc->iajd", ld, l_blk).reshape(64, 64)
    assert float((h_rec - h_mat).abs().max().item()) < 1e-11

    # 2. Correlated Transformer-like activations: LDLQ slashes output MSE at EXACT 0 extra bits!
    m_rows, n_cols, n_tok = 64, 128, 320
    latent = torch.randn(n_tok, 16)
    basis = torch.randn(16, n_cols)
    x_corr = (latent @ basis) * 0.65 + torch.randn(n_tok, n_cols) * 0.12
    w = torch.randn(m_rows, n_cols) * 0.1

    for mode in ("e8_1bit", "e8_1p6bit", "e8_2bit"):
        pkg, rep = ldlq_e8_quantize(w, activations=x_corr, mode=mode, seed=2026)
        assert rep["ldlq_accepted"] is True
        assert rep["extra_bits_per_weight"] == 0.0
        assert rep["ldlq_out_mse"] < rep["baseline_out_mse"]
        assert rep["mse_reduction_pct"] > 20.0, f"Expected >20% MSE cut for {mode}, got {rep}"
        assert rep["snr_gain_db"] > 1.0, f"Expected >1.0 dB SNR gain for {mode}, got {rep}"
        assert rep["ldlq_out_cosine"] > rep["baseline_out_cosine"]

        # Verify bit-exact compatibility with E8LatticeLinear & ActivationWeightedE8Compressor.dequantize
        w_hat = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")
        lin_e8 = E8LatticeLinear(pkg)
        with torch.no_grad():
            y_e8 = lin_e8(x_corr[:8])
            y_ref = F.linear(x_corr[:8], w_hat)
        assert float((y_e8 - y_ref).abs().max().item()) < 1e-5

    # 3. Non-multiple-of-8 width + Kabsch SO(8) + residual tower + cubic companding + precomputed Hessian
    w_odd = torch.randn(36, 61) * 0.1
    x_odd = (torch.randn(128, 10) @ torch.randn(10, 61)) * 0.6 + torch.randn(128, 61) * 0.15
    h_odd = compute_damped_activation_hessian(x_odd, damp_ratio=0.01)
    pkg_odd, rep_odd = ldlq_e8_quantize(
        w_odd,
        hessian=h_odd,
        mode="e8_1p6bit",
        tower_rank=2,
        use_so8_alignment=True,
        cubic_gamma=0.03,
        seed=2026,
    )
    assert pkg_odd.orig_shape == (36, 61)
    assert rep_odd["extra_bits_per_weight"] == 0.0
    assert rep_odd["ldlq_out_mse"] <= rep_odd["baseline_out_mse"]

    # 4. Zero weight row stays finite (no NaN divide-by-zero)
    w_zero = w.clone()
    w_zero[0].zero_()
    pkg_z, _ = ldlq_e8_quantize(w_zero, activations=x_corr, mode="e8_1bit", seed=2026)
    w_z_hat = ActivationWeightedE8Compressor.dequantize(pkg_z, backend="pytorch")
    assert torch.isfinite(w_z_hat).all()


def test_attention_gl_gauge_whitening_exact_invariance_and_post_e8_gain() -> None:
    torch.manual_seed(552)
    hq, hkv, d_h, d_in, t_len = 4, 2, 32, 64, 24

    # Construct realistic trained-Transformer attention heads: skewed spectrum + cross-dim Q/K correlation + skewed V/O!
    u_qk, _ = torch.linalg.qr(torch.randn(d_h, d_h))
    skew_qk_q = torch.logspace(-1.2, 1.2, d_h)
    skew_qk_k = torch.logspace(-1.0, 1.0, d_h)  # non-uniform Q·K singular spectrum (common in real heads!)
    skew_vo = torch.logspace(-1.3, 1.3, d_h)
    wq_base = torch.randn(hq, d_h, d_in) * skew_qk_q.view(1, d_h, 1) * 0.08
    wk_base = torch.randn(hkv, d_h, d_in) * skew_qk_k.view(1, d_h, 1) * 0.08
    # Rotate non-RoPE / full QK subspace into correlated coordinates (and keep RoPE planes cleanly skewed!)
    wq = torch.einsum("ij,hjd->hid", u_qk, wq_base).reshape(hq * d_h, d_in)
    wk = torch.einsum("ij,hjd->hid", u_qk, wk_base).reshape(hkv * d_h, d_in)
    wv = (torch.randn(hkv, d_h, d_in) * skew_vo.view(1, d_h, 1)).reshape(hkv * d_h, d_in) * 0.08
    wo = (torch.randn(d_in, hq, d_h) / skew_vo.view(1, 1, d_h)).reshape(d_in, hq * d_h) * 0.08
    bq = torch.randn(hq * d_h) * 0.05
    bk = torch.randn(hkv * d_h) * 0.05
    bv = torch.randn(hkv * d_h) * 0.05
    x = torch.randn(t_len, d_in)

    # Test ALL 3 attention geometries: full non-RoPE/MLA (0), partial split-half RoPE (16), partial interleaved RoPE (16)
    for rope_dims, rope_style in ((0, "half"), (16, "half"), (16, "interleaved")):
        # Exact functional invariance BEFORE quantization (< 1e-5 on BOTH logits AND final attention outputs!)
        logits_orig, out_orig = _run_gqa_attention(
            x, wq, wk, wv, wo, hq=hq, hkv=hkv, rope_dims=rope_dims, rope_style=rope_style, b_q=bq, b_k=bk, b_v=bv
        )
        res = whiten_qk_vo_gauge(
            wq,
            wk,
            wv,
            wo,
            num_q_heads=hq,
            num_kv_heads=hkv,
            rope_dims=rope_dims,
            rope_style=rope_style,
            activations=x,
            b_q=bq,
            b_k=bk,
            b_v=bv,
        )
        logits_wh, out_wh = _run_gqa_attention(
            x,
            res["w_q"],
            res["w_k"],
            res["w_v"],
            res["w_o"],
            hq=hq,
            hkv=hkv,
            rope_dims=rope_dims,
            rope_style=rope_style,
            b_q=res["b_q"],
            b_k=res["b_k"],
            b_v=res["b_v"],
        )
        assert res["metrics"]["extra_bits_per_weight"] == 0.0
        assert res["metrics"]["max_qk_gauge_inv_err"] < 1e-11
        assert res["metrics"]["max_vo_gauge_inv_err"] < 1e-11
        assert float((logits_wh - logits_orig).abs().max().item()) < 2e-5
        assert float((out_wh - out_orig).abs().max().item()) < 2e-5
        assert res["metrics"]["vo_mean_cond_sum_after"] < res["metrics"]["vo_mean_cond_sum_before"]

        # Post-E8 quantization quality boost at EXACT 0 extra bits!
        def _q_deq(mat: torch.Tensor) -> torch.Tensor:
            pkg = ActivationWeightedE8Compressor.compress(mat, mode="e8_1p6bit", seed=2026)
            return ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")

        logits_q_raw, out_q_raw = _run_gqa_attention(
            x, _q_deq(wq), _q_deq(wk), _q_deq(wv), _q_deq(wo),
            hq=hq, hkv=hkv, rope_dims=rope_dims, rope_style=rope_style, b_q=bq, b_k=bk, b_v=bv,
        )
        logits_q_wh, out_q_wh = _run_gqa_attention(
            x, _q_deq(res["w_q"]), _q_deq(res["w_k"]), _q_deq(res["w_v"]), _q_deq(res["w_o"]),
            hq=hq, hkv=hkv, rope_dims=rope_dims, rope_style=rope_style, b_q=res["b_q"], b_k=res["b_k"], b_v=res["b_v"],
        )
        logit_mse_raw = float((logits_q_raw - logits_orig).pow(2).mean().item())
        logit_mse_wh = float((logits_q_wh - logits_orig).pow(2).mean().item())
        out_mse_raw = float((out_q_raw - out_orig).pow(2).mean().item())
        out_mse_wh = float((out_q_wh - out_orig).pow(2).mean().item())

        assert logit_mse_wh < logit_mse_raw, f"Expected lower logit MSE ({rope_dims}/{rope_style}): {logit_mse_wh} vs {logit_mse_raw}"
        assert out_mse_wh < out_mse_raw, f"Expected lower output MSE ({rope_dims}/{rope_style}): {out_mse_wh} vs {out_mse_raw}"


def test_progressive_dual_lattice_anytime_routing_pareto_frontier_and_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(553)
    lin = nn.Linear(64, 48, bias=True)
    # Mixed-impact batch: 16 high-energy/high-entropy tokens + 48 low-energy easy tokens
    x_mix = torch.randn(64, 64) * 0.35
    x_mix[:16] *= 4.5
    entropy = torch.linspace(0.1, 0.4, 64)
    entropy[:16] = torch.linspace(2.0, 4.0, 16)

    prog = ProgressiveDualLatticeLinear.from_linear(
        lin,
        l1_mode="e8_1bit",
        l2_mode="e8_1bit",
        activations=x_mix,
        use_ldlq_l1=True,
        orbit_radii="auto",
        default_refine_ratio=0.25,
        seed=2026,
    )

    # Spy on ActivationWeightedE8Compressor.linear_forward to prove Stage-2 L2 ONLY executes on selected tokens!
    orig_lin_fwd = ActivationWeightedE8Compressor.linear_forward
    l2_rows_seen: list[int] = []

    def _spy_lin_fwd(cls: type, x_in: torch.Tensor, pkg: object, bias: object = None, *, backend: str = "auto") -> torch.Tensor:
        if pkg is prog.pkg_l2:
            l2_rows_seen.append(int(x_in.shape[0]))
        return orig_lin_fwd(x_in, pkg, bias=bias, backend=backend)

    monkeypatch.setattr(ActivationWeightedE8Compressor, "linear_forward", classmethod(_spy_lin_fwd))

    with torch.no_grad():
        # 1. Pure L1 fast path (~1.01 b/w): ZERO calls to L2!
        prog.reset_telemetry()
        y_l1 = prog(x_mix, force_stage="l1")
        assert len(l2_rows_seen) == 0
        assert prog.last_telemetry is not None and prog.last_telemetry.refined_tokens == 0
        assert prog.effective_avg_bits_per_weight() == prog.l1_bits_per_weight

        # 2. Explicit entropy threshold gating: ONLY the 16 high-entropy tokens hit L2!
        prog.reset_telemetry()
        y_thr = prog(x_mix, token_entropy=entropy, entropy_threshold=1.0)
        assert l2_rows_seen == [16]
        assert prog.last_telemetry is not None and prog.last_telemetry.refined_tokens == 16
        # Low-entropy tokens [16:] must be bit-identical to y_l1!
        assert float((y_thr[16:] - y_l1[16:]).abs().max().item()) == 0.0

        # 3. Full L1+L2 peak path (~2.02 b/w, 65,536 centroids): matches exact dual dequantize!
        y_full = prog(x_mix, force_stage="l1_l2")
        assert l2_rows_seen[-1] == 64
        # High-entropy tokens [:16] in y_thr must match y_full bit-identically!
        assert float((y_thr[:16] - y_full[:16]).abs().max().item()) < 1e-5

    monkeypatch.undo()

    # 4. Full Pareto frontier: monotone cosine & SNR climb, with 25% refinement capturing >60% of MSE gain!
    frontier = benchmark_progressive_dual_lattice_frontier(
        lin, x_mix, token_entropy=entropy, ratios=(0.0, 0.25, 0.50, 1.0), use_ldlq_l1=True, seed=2026
    )
    assert len(frontier) == 4
    assert frontier[0]["effective_avg_bits_per_weight"] < frontier[1]["effective_avg_bits_per_weight"] < frontier[3]["effective_avg_bits_per_weight"]
    assert frontier[0]["out_cosine"] < frontier[1]["out_cosine"] <= frontier[2]["out_cosine"] <= frontier[3]["out_cosine"]
    assert frontier[3]["out_snr_db"] > frontier[0]["out_snr_db"] + 1.5
    total_mse_gain = frontier[0]["out_mse"] - frontier[3]["out_mse"]
    gain_at_25pct = frontier[0]["out_mse"] - frontier[1]["out_mse"]
    assert gain_at_25pct > 0.60 * total_mse_gain

    # 5. CLI --verify-cpu JSON contract
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = quality_boost_cli_main(["--verify-cpu", "--seed", "2026"])
    assert rc == 0
    rep = json.loads(buf.getvalue())
    assert rep["ldlq_e8_1bit"]["ldlq_accepted"] is True
    assert rep["ldlq_e8_1p6bit"]["ldlq_accepted"] is True
    assert rep["attention_gauge_whitening"]["extra_bits_per_weight"] == 0.0
    assert len(rep["progressive_dual_lattice_frontier"]) == 4


def _cpu_mirror_triton_voronoi_snap(
    w_target: torch.Tensor,
    w_orig: torch.Tensor,
    s_cur: torch.Tensor,
    s_safe: torch.Tensor,
    *,
    modulus: int,
    max_pullback: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of `_triton_voronoi_snap_e8_block_impl` (closed-form G^-1 + LUT + 0-sync pullback)."""
    lut, _ = _get_voronoi_coset_lut(modulus, torch.device("cpu"), torch.float32)

    def _d8(xs: list[torch.Tensor]) -> list[torch.Tensor]:
        fs = [torch.floor(x + 0.5) for x in xs]
        p_sum = sum(f.to(torch.int32) for f in fs)
        odd = (p_sum & 1) != 0
        ds = [xs[i] - fs[i] for i in range(8)]
        as_ = [d.abs() for d in ds]
        best_a = as_[0].clone()
        best_i = torch.zeros_like(p_sum)
        for i in range(1, 8):
            cond = as_[i] > best_a
            best_a = torch.where(cond, as_[i], best_a)
            best_i = torch.where(cond, torch.full_like(best_i, i), best_i)
        return [
            torch.where(odd & (best_i == i), fs[i] + torch.where(ds[i] >= 0.0, 1.0, -1.0), fs[i])
            for i in range(8)
        ]

    def _e8(xs: list[torch.Tensor]) -> list[torch.Tensor]:
        a = _d8(xs)
        b = [v + 0.5 for v in _d8([x - 0.5 for x in xs])]
        da = sum((xs[i] - a[i]) ** 2 for i in range(8))
        db = sum((xs[i] - b[i]) ** 2 for i in range(8))
        pick_a = da <= db
        return [torch.where(pick_a, a[i], b[i]) for i in range(8)]

    inv_s = 1.0 / s_safe.float()
    u = [(w_target[:, i].float() * inv_s - _VORONOI_SHIFT_VAL).clamp(-1e5, 1e5) for i in range(8)]
    m_rows = int(w_target.shape[0])
    need_snap = torch.ones((m_rows,), dtype=torch.bool)
    km = [torch.zeros((m_rows,), dtype=torch.int32) for _ in range(8)]
    cr = [torch.zeros((m_rows,), dtype=torch.float32) for _ in range(8)]

    for _ in range(max_pullback + 1):
        q = _e8(u)
        k7 = torch.floor(2.0 * q[7] + 0.5).to(torch.int32)
        k6 = torch.floor((q[6] - q[7]) + 0.5).to(torch.int32)
        k5 = torch.floor((q[5] - q[7]) + 0.5).to(torch.int32) + k6
        k4 = torch.floor((q[4] - q[7]) + 0.5).to(torch.int32) + k5
        k3 = torch.floor((q[3] - q[7]) + 0.5).to(torch.int32) + k4
        k2 = torch.floor((q[2] - q[7]) + 0.5).to(torch.int32) + k3
        k1 = torch.floor((q[1] - q[7]) + 0.5).to(torch.int32) + k2
        k0 = torch.floor(0.5 * (q[0] - q[7] + k1.float()) + 0.5).to(torch.int32)
        ks = [k0, k1, k2, k3, k4, k5, k6, k7]
        ms = [((k % modulus) + modulus) % modulus for k in ks]
        lut_idx = ms[7]
        for i in range(6, -1, -1):
            lut_idx = ms[i] + modulus * lut_idx
        lv = lut[lut_idx.to(torch.int64)]
        max_diff = torch.stack([(lv[:, i] - q[i]).abs() for i in range(8)], dim=-1).amax(dim=-1)
        ok = need_snap & (max_diff <= 0.1)
        for i in range(8):
            km[i] = torch.where(ok, ms[i], km[i])
            cr[i] = torch.where(ok, lv[:, i], cr[i])
        still_out = need_snap & (max_diff > 0.1)
        u = [torch.where(still_out, u[i] * 0.92, u[i]) for i in range(8)]
        need_snap = still_out

    km_out = torch.stack(km, dim=-1).to(torch.uint8)
    c_out = torch.stack([cr[i] + _VORONOI_SHIFT_VAL for i in range(8)], dim=-1)
    err_out = c_out * s_cur.float().unsqueeze(-1) - w_orig.float()
    return km_out, c_out, err_out


def test_ldlq_cached_hessian_fp32_batched_triton_mirror_and_ast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reusable LDLQHessianContext, FP32 fast parity, bit-exact multi-expert batching, Triton mirror & AST."""
    torch.manual_seed(554)
    n_cols, n_tok = 96, 256
    x_corr = (torch.randn(n_tok, 12) @ torch.randn(12, n_cols)) * 0.65 + torch.randn(n_tok, n_cols) * 0.12
    experts = [torch.randn(32, n_cols) * 0.1 for _ in range(4)]
    experts[2][0].zero_()  # exact zero-row guard inside a batched expert

    # 1. Precompute LDLQHessianContext ONCE and prove ZERO redundant Block-8 LDL calls across all experts!
    ldl_calls = 0
    orig_ldl = qbc._block8_unit_ldl_from_hessian

    def _spy_ldl(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal ldl_calls
        ldl_calls += 1
        return orig_ldl(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(qbc, "_block8_unit_ldl_from_hessian", _spy_ldl)

    ctx_f32 = prepare_ldlq_hessian_context(
        n_cols=n_cols, activations=x_corr, use_hadamard=True, seed=2026, compute_dtype=torch.float32
    )
    assert isinstance(ctx_f32, LDLQHessianContext)
    assert ctx_f32.work_dtype == torch.float32
    assert ldl_calls == 1

    # 2. Bit-exact multi-expert batching equivalence across all 3 modes (plus zero shared storage pointers!)
    for mode in ("e8_1bit", "e8_1p6bit", "e8_2bit"):
        pkgs_batch, recs_batch, ctx_ret = ldlq_e8_quantize_batch(
            experts, hessian_ctx=ctx_f32, mode=mode, use_hadamard=True, seed=2026, return_reconstructed=True
        )
        assert ctx_ret is ctx_f32
        assert ldl_calls == 1, f"Expected 0 extra LDL calls in batched {mode}, got {ldl_calls}"
        assert recs_batch is not None and len(pkgs_batch) == 4 and len(recs_batch) == 4

        # Distinct storage pointers (safetensors.save_file safety!)
        assert len({p.packed_codes.data_ptr() for p in pkgs_batch}) == 4
        assert len({p.row_scales.data_ptr() for p in pkgs_batch}) == 4
        assert len({p.col_scales_fp16.data_ptr() for p in pkgs_batch if p.col_scales_fp16 is not None}) == 4

        for ei, w_e in enumerate(experts):
            pkg_single, rep_single = ldlq_e8_quantize(
                w_e, hessian_ctx=ctx_f32, mode=mode, use_hadamard=True, seed=2026, skip_baseline_eval=True
            )
            assert rep_single["skip_baseline_eval"] is True
            assert rep_single["compute_dtype"] == "float32"
            assert torch.equal(pkgs_batch[ei].packed_codes, pkg_single.packed_codes), f"{mode} expert {ei} code drift"
            assert torch.equal(pkgs_batch[ei].row_scales, pkg_single.row_scales), f"{mode} expert {ei} scale drift"

            # Fast zero-FP64-decode reconstruction matches ActivationWeightedE8Compressor.dequantize cleanly!
            w_deq = ActivationWeightedE8Compressor.dequantize(pkgs_batch[ei], backend="pytorch")
            assert torch.isfinite(recs_batch[ei]).all()
            assert float((recs_batch[ei] - w_deq).abs().max().item()) < 5e-5
    assert ldl_calls == 1
    monkeypatch.undo()

    # 3. FP32 fast sweep vs FP64 quality parity (correlated activations, all 3 modes!)
    for mode in ("e8_1bit", "e8_1p6bit", "e8_2bit"):
        _, rep_64 = ldlq_e8_quantize(experts[0], activations=x_corr, mode=mode, seed=2026, compute_dtype=torch.float64)
        _, rep_32 = ldlq_e8_quantize(experts[0], activations=x_corr, mode=mode, seed=2026, compute_dtype=torch.float32)
        assert rep_64["compute_dtype"] == "float64" and rep_32["compute_dtype"] == "float32"
        assert rep_32["ldlq_accepted"] is True
        assert rep_32["mse_reduction_pct"] > 20.0
        assert rep_32["snr_gain_db"] > 1.0
        assert abs(rep_32["ldlq_out_cosine"] - rep_64["ldlq_out_cosine"]) < 0.002

    # 4. Non-multiple-of-8 width batching + error guards
    w_odd_list = [torch.randn(16, 61) * 0.1, torch.randn(20, 61) * 0.1]
    x_odd = torch.randn(64, 61)
    pkgs_odd, recs_odd, _ = ldlq_e8_quantize_batch(
        w_odd_list, activations=x_odd, mode="e8_1p6bit", compute_dtype=torch.float32, return_reconstructed=True
    )
    assert recs_odd is not None and pkgs_odd[0].orig_shape == (16, 61) and pkgs_odd[1].orig_shape == (20, 61)
    assert float((recs_odd[1] - ActivationWeightedE8Compressor.dequantize(pkgs_odd[1], backend="pytorch")).abs().max().item()) < 5e-5

    with pytest.raises(ValueError):
        prepare_ldlq_hessian_context(n_cols=64)
    with pytest.raises(ValueError):
        ldlq_e8_quantize_batch([], activations=x_corr)
    with pytest.raises(ValueError):
        ldlq_e8_quantize(experts[0], hessian_ctx=ctx_f32, use_hadamard=False, skip_baseline_eval=True)

    # Device normalization guard: implicit `cuda` (index=None) matches concrete `cuda:0`!
    assert qbc._devices_match(torch.device("cuda"), torch.device("cuda:0")) is True
    assert qbc._devices_match(torch.device("cuda:0"), torch.device("cuda")) is True
    assert qbc._devices_match(torch.device("cuda:0"), torch.device("cuda:1")) is False
    assert qbc._devices_match(torch.device("cuda"), torch.device("cpu")) is False
    assert qbc._devices_match(torch.device("cpu"), torch.device("cpu:0")) is True
    assert qbc._normalize_device(torch.device("cuda")).index == 0
    # Concrete tensor device stored in ctx & rejects mismatched cuda ctx on CPU weight
    assert ctx_f32.device == ctx_f32.l_blk_gemm_work.device
    ctx_fake_cuda = LDLQHessianContext(**{**ctx_f32.__dict__, "device": torch.device("cuda")})
    with pytest.raises(ValueError, match="device"):
        ldlq_e8_quantize_batch([experts[0]], hessian_ctx=ctx_fake_cuda, mode="e8_1p6bit")

    # 5. Exact CPU mirror of fused `@triton.jit` Voronoi coset-snap + pullback kernel (bulk + tail + 1e4 outliers!)
    w_probe = torch.randn(256, 8, dtype=torch.float32) * 1.4
    w_probe[:8] *= 12.0   # radial pullback required
    w_probe[8:12] = 1e4   # extreme outlier fallback -> (km=0, c_raw=0.0)
    w_orig = torch.randn(256, 8, dtype=torch.float32)
    s_cur = torch.rand(256, dtype=torch.float32) * 0.5 + 0.1
    s_cur[12] = 0.0
    s_safe = torch.where(s_cur.abs() < 1e-12, torch.ones_like(s_cur), s_cur)

    for mod_int in (3, 4):
        _, g_inv32 = _e8_generator_matrices(torch.device("cpu"), dtype=torch.float32)
        km_ref, c_ref = _voronoi_snap_single_block_fixed_scale(
            w_probe, s_safe, modulus=mod_int, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=0.0, g_inv=g_inv32
        )
        km_sim, c_sim, err_sim = _cpu_mirror_triton_voronoi_snap(w_probe, w_orig, s_cur, s_safe, modulus=mod_int)
        assert torch.equal(km_sim.to(torch.int64), km_ref), f"Triton mirror km mismatch for M={mod_int}"
        assert float((c_sim - c_ref).abs().max().item()) == 0.0, f"Triton mirror c mismatch for M={mod_int}"
        assert float((err_sim - (c_ref * s_cur.unsqueeze(-1) - w_orig)).abs().max().item()) < 1e-6
        # Verify LUT-decoded centroids match canonical FP64 `_voronoi_decode_e8`!
        c_fp64_dec = _voronoi_decode_e8(
            km_sim.to(torch.int64).unsqueeze(1), torch.ones(256, dtype=torch.float32), modulus=mod_int
        ).squeeze(1)
        assert float((c_sim - c_fp64_dec).abs().max().item()) == 0.0

    # 6. Static AST audit of `@triton.jit` kernel + strict LF & zero unregistered HELIX_* tokens
    src_path = Path(__file__).resolve().parents[1] / "qwen_learning" / "quality_boost_compression.py"
    test_path = Path(__file__).resolve()
    for p in (src_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{p.name} contains CRLF"
        assert raw.endswith(b"\n"), f"{p.name} missing trailing LF"
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", raw.decode("utf-8"))
        assert tokens == [], f"{p.name} contains unregistered HELIX_* tokens: {tokens}"

    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    fns = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "_triton_voronoi_snap_e8_block_impl" in fns
    ksrc = ast.get_source_segment(src_text, fns["_triton_voronoi_snap_e8_block_impl"]) or ""
    assert "tl.int64" in ksrc
    assert "tl.zeros((), dtype=tl.int64)" in ksrc
    assert "MODULUS: tl.constexpr" in ksrc
    assert "MAX_PULLBACK: tl.constexpr" in ksrc
    assert "BLOCK_M: tl.constexpr" in ksrc
    assert "hasattr(" not in ksrc
