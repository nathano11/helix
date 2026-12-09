"""HELIX Wave-5 Sprint 1: Fused Blackwell Triton Training Kernels (`blackwell_triton_train_kernels`).

Two fused Blackwell (`sm_121` DGX Spark GB10 / `sm_120` RTX 5090, `triton 3.6.0`) training
kernels paired with mathematically exact PyTorch CPU/CUDA references for Windows & cross-host CI:

  1. `triton_exact_adjoint_wy_deltanet` (`TritonExactAdjointWYDeltaNet`):
       - Fused chunkwise (`C=64`) Compact-WY GatedDeltaNet forward & analytical reverse-mode
         adjoint backward keeping the recurrent head state `S` (`D x D`, e.g. `128x128`) AND
         adjoint state `dS` 100% resident in Blackwell SRAM across chunks!
       - Uses the exact Compact-WY split `U_eff = U_wy - W_wy @ S_0` where `T_inv = (I + M)^{-1}`
         is solved in registers inside a parallel prep kernel, eliminating all triangular solves
         and all HBM state traffic inside both forward and backward recurrent loops.
       - Matches `serial_deltanet_reference` to `< 1e-12` (fp64) / `< 1e-5` (fp32) across ALL
         inputs `(Q, K, V, alpha, beta, S0)` for arbitrary sequence lengths `T` (including
         non-multiples of `C`) and multi-head batches `(B, H, T, D)`.

  2. `triton_chunked_vocab_ce` (`TritonChunkedVocabCrossEntropy`):
       - Liger-style fused single-pass online-logsumexp + in-place `dlogits` chunk kernel for
         `248,320`-vocab (`Qwen4-35B-A3B`) and `151,936`-vocab Omni training.
       - Streams vocab tiles (`BLOCK_V=4096`) in SRAM with exact online `(m_i, d_i)` logsumexp,
         overwrites ONLY a tiny reusable `(C, V)` chunk scratch buffer in-place with `dlogits`,
         accumulates `(grad_hidden, grad_weight, grad_bias)` immediately (zero `(N, V)` logit
         allocation AND zero redundant `lm_head` recomputation in `.backward()`!), and scales
         cleanly by arbitrary scalar `grad_output` in `.backward()`.
       - Supports `label_smoothing`, `z_loss_weight`, `ignore_index`, `shift_labels`, frozen
         `lm_head` short-circuit, and `torch.no_grad()` inference.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    _TRITON_AVAILABLE = True
    _TRITON_VERSION: str | None = str(getattr(triton, "__version__", "unknown"))
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_VERSION = None


def detect_triton_train_capabilities() -> dict[str, Any]:
    """Report Triton 3.x / CUDA / Blackwell `sm_12x` readiness without touching CUDA if absent."""
    cuda = bool(torch.cuda.is_available())
    cap = tuple(torch.cuda.get_device_capability(0)) if cuda else (0, 0)
    dev_name = str(torch.cuda.get_device_name(0)) if cuda else "CPU"
    return {
        "torch_version": torch.__version__,
        "triton_available": _TRITON_AVAILABLE,
        "triton_version": _TRITON_VERSION,
        "cuda_available": cuda,
        "device_name": dev_name,
        "compute_capability": list(cap) if cuda else None,
        "is_blackwell_sm12x": bool(cuda and cap[0] >= 12),
        "triton_kernels_active": bool(_TRITON_AVAILABLE and cuda),
    }


def is_triton_ce_eligible(hidden: torch.Tensor) -> bool:
    """Return True when `triton_chunked_vocab_ce` can launch its fused Blackwell Triton kernel."""
    return bool(_TRITON_AVAILABLE and hidden.is_cuda and hidden.dtype != torch.float64)


def is_triton_deltanet_eligible(q: torch.Tensor, *, chunk_size: int = 64) -> bool:
    """Return True when `triton_exact_adjoint_wy_deltanet` can launch its SRAM-resident Triton kernels."""
    if q.ndim not in (2, 4):
        return False
    d = int(q.shape[-1])
    return bool(
        _TRITON_AVAILABLE
        and q.is_cuda
        and q.dtype != torch.float64
        and int(chunk_size) in (16, 32, 64)
        and 1 <= d <= 128
    )


def is_triton_rmsnorm_fwht_so8_eligible(x: torch.Tensor, *, fwht_block_size: int = 256) -> bool:
    """Return True when `_triton_rmsnorm_fwht_so8_fwd_kernel` can execute in single-pass SRAM."""
    bh = int(fwht_block_size)
    return bool(
        _TRITON_AVAILABLE
        and x.is_cuda
        and x.dtype != torch.float64
        and bh >= 8
        and bh <= 512
        and (bh & (bh - 1)) == 0
    )


def is_triton_e8_bwd_eligible(grad_y: torch.Tensor, pkg: Any) -> bool:
    """Return True when `triton_e8_transpose_gemv_bwd` can launch its coalesced Blackwell Triton kernels."""
    mode = str(getattr(pkg, "mode", ""))
    codes = getattr(pkg, "packed_codes", None)
    scales = getattr(pkg, "row_scales", None)
    return bool(
        _TRITON_AVAILABLE
        and grad_y.is_cuda
        and grad_y.dtype != torch.float64
        and isinstance(codes, torch.Tensor)
        and isinstance(scales, torch.Tensor)
        and codes.is_cuda
        and scales.is_cuda
        and mode in ("e8_2bit", "e8_1p6bit", "e8_1bit")
    )


# =============================================================================
# 1. Triton 3.6.0 Blackwell `@triton.jit` Kernels (Active on Spark GB10 / CUDA)
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_wy_prep_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        ALPHA_ptr,
        BETA_ptr,
        T_INV_ptr,
        W_WY_ptr,
        U_WY_ptr,
        A_INTRA_ptr,
        G_PREV_ptr,
        W_END_ptr,
        A_END_ptr,
        stride_q_bh,
        stride_q_t,
        stride_q_d,
        stride_ab_bh,
        stride_ab_t,
        stride_cc_bh,
        stride_cc_c,
        stride_cc_r,
        stride_cc_k,
        stride_wy_bh,
        stride_wy_t,
        stride_wy_d,
        stride_ce_bh,
        stride_ce_c,
        T_len,
        D_dim,
        BLOCK_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_TF32: tl.constexpr,
    ):
        """Stage 1 (Parallel across B*H*N_chunks): exact register-only T=(I+M)^{-1}, W_wy, U_wy, A_intra."""
        bh = tl.program_id(0).to(tl.int64)
        cid = tl.program_id(1).to(tl.int64)
        t_start = cid * BLOCK_C
        offs_c = tl.arange(0, BLOCK_C)
        offs_d = tl.arange(0, BLOCK_D)
        t_idx = t_start + offs_c
        t_mask = t_idx < T_len
        d_mask = offs_d < D_dim
        td_mask = t_mask[:, None] & d_mask[None, :]

        # Load padded chunk inputs: pad alpha=1.0 (log_a=0), pad q/k/v/beta=0.0 for exact partial chunks!
        ab_base = bh * stride_ab_bh
        b_alpha = tl.load(ALPHA_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, mask=t_mask, other=1.0).to(tl.float32)
        b_beta = tl.load(BETA_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, mask=t_mask, other=0.0).to(tl.float32)
        b_alpha = tl.maximum(b_alpha, 1e-7)

        q_base = bh * stride_q_bh
        ptrs_td = t_idx.to(tl.int64)[:, None] * stride_q_t + offs_d.to(tl.int64)[None, :] * stride_q_d
        b_q = tl.load(Q_ptr + q_base + ptrs_td, mask=td_mask, other=0.0).to(tl.float32)
        b_k = tl.load(K_ptr + q_base + ptrs_td, mask=td_mask, other=0.0).to(tl.float32)
        b_v = tl.load(V_ptr + q_base + ptrs_td, mask=td_mask, other=0.0).to(tl.float32)

        # Cumulative log-decays g and causal decay matrix Gamma[i, j] = exp(g_i - g_j) for i >= j
        log_a = tl.log(b_alpha)
        g = tl.cumsum(log_a, axis=0)
        g_clamped = tl.minimum(tl.maximum(g, -60.0), 60.0)
        g_prev = tl.exp(g_clamped)
        g_last = tl.sum(tl.where(offs_c == (BLOCK_C - 1), g, 0.0), axis=0)
        a_end = tl.exp(tl.minimum(tl.maximum(g_last, -60.0), 60.0))
        w_end = tl.exp(tl.minimum(tl.maximum(g_last - g, -60.0), 60.0))

        tril_mask = offs_c[:, None] >= offs_c[None, :]
        strict_mask = offs_c[:, None] > offs_c[None, :]
        g_diff = tl.minimum(tl.maximum(g[:, None] - g[None, :], -60.0), 60.0)
        gamma = tl.where(tril_mask, tl.exp(g_diff), 0.0)

        # Strictly lower-triangular M = strict_tril(beta[:, None] * Gamma * (K @ K^T))
        kk = tl.dot(b_k, tl.trans(b_k), allow_tf32=USE_TF32)
        b_m = tl.where(strict_mask, b_beta[:, None] * gamma * kk, 0.0)

        # Exact register-only unit lower-triangular inverse T = (I + M)^{-1} (zero HBM traffic!)
        b_t = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)
        for i in range(1, BLOCK_C):
            row_mask = offs_c[:, None] == i
            m_row = tl.sum(tl.where(row_mask, b_m, 0.0), axis=0)
            t_row = tl.where(offs_c == i, 1.0, 0.0) - tl.sum(m_row[:, None] * b_t, axis=0)
            b_t = tl.where(row_mask, t_row[None, :], b_t)

        # Compact-WY pre-projected factors W_wy, U_wy and intra-chunk attention A_intra
        b_w_wy = tl.dot(b_t, (b_beta * g_prev)[:, None] * b_k, allow_tf32=USE_TF32)
        b_u_wy = tl.dot(b_t, b_beta[:, None] * b_v, allow_tf32=USE_TF32)
        b_a_intra = tl.dot(b_q, tl.trans(b_k), allow_tf32=USE_TF32) * gamma

        # Store chunk intermediates
        cc_base = bh * stride_cc_bh + cid * stride_cc_c
        cc_ptrs = offs_c.to(tl.int64)[:, None] * stride_cc_r + offs_c.to(tl.int64)[None, :] * stride_cc_k
        tl.store(T_INV_ptr + cc_base + cc_ptrs, b_t)
        tl.store(A_INTRA_ptr + cc_base + cc_ptrs, b_a_intra)

        wy_base = bh * stride_wy_bh
        wy_ptrs = t_idx.to(tl.int64)[:, None] * stride_wy_t + offs_d.to(tl.int64)[None, :] * stride_wy_d
        tl.store(W_WY_ptr + wy_base + wy_ptrs, b_w_wy, mask=td_mask)
        tl.store(U_WY_ptr + wy_base + wy_ptrs, b_u_wy, mask=td_mask)

        tl.store(G_PREV_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, g_prev, mask=t_mask)
        tl.store(W_END_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, w_end, mask=t_mask)
        tl.store(A_END_ptr + bh * stride_ce_bh + cid * stride_ce_c, a_end)

    @triton.jit
    def _triton_wy_state_o_fwd_kernel(
        Q_ptr,
        K_ptr,
        W_WY_ptr,
        U_WY_ptr,
        A_INTRA_ptr,
        G_PREV_ptr,
        W_END_ptr,
        A_END_ptr,
        S0_ptr,
        O_ptr,
        S_FINAL_ptr,
        H_CKPT_ptr,
        stride_q_bh,
        stride_q_t,
        stride_q_d,
        stride_ab_bh,
        stride_ab_t,
        stride_cc_bh,
        stride_cc_c,
        stride_cc_r,
        stride_cc_k,
        stride_ce_bh,
        stride_ce_c,
        stride_s_bh,
        stride_s_r,
        stride_s_c,
        stride_ck_bh,
        stride_ck_c,
        stride_ck_r,
        stride_ck_k,
        T_len,
        D_dim,
        N_chunks,
        BLOCK_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_TF32: tl.constexpr,
    ):
        """Stage 2 (1 program per B*H): loops all chunks keeping S (BLOCK_D x BLOCK_D) resident in SRAM!"""
        bh = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D_dim
        dd_mask = d_mask[:, None] & d_mask[None, :]

        s_ptrs = bh * stride_s_bh + offs_d.to(tl.int64)[:, None] * stride_s_r + offs_d.to(tl.int64)[None, :] * stride_s_c
        b_s = tl.load(S0_ptr + s_ptrs, mask=dd_mask, other=0.0).to(tl.float32)

        q_base = bh * stride_q_bh
        ab_base = bh * stride_ab_bh
        cc_base_bh = bh * stride_cc_bh
        ck_base_bh = bh * stride_ck_bh
        ce_base_bh = bh * stride_ce_bh
        cc_ptrs = offs_c.to(tl.int64)[:, None] * stride_cc_r + offs_c.to(tl.int64)[None, :] * stride_cc_k
        dd_ck_ptrs = offs_d.to(tl.int64)[:, None] * stride_ck_r + offs_d.to(tl.int64)[None, :] * stride_ck_k

        for cid in range(0, N_chunks):
            cid64 = cid + tl.zeros((), dtype=tl.int64)
            # Save chunk-start state checkpoint (1 per C=64 tokens -> 64x less VRAM than per-token!)
            tl.store(H_CKPT_ptr + ck_base_bh + cid64 * stride_ck_c + dd_ck_ptrs, b_s, mask=dd_mask)

            t_idx = cid64 * BLOCK_C + offs_c
            t_mask = t_idx < T_len
            td_mask = t_mask[:, None] & d_mask[None, :]
            td_ptrs = t_idx.to(tl.int64)[:, None] * stride_q_t + offs_d.to(tl.int64)[None, :] * stride_q_d

            b_q = tl.load(Q_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_k = tl.load(K_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_w_wy = tl.load(W_WY_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_u_wy = tl.load(U_WY_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_a_intra = tl.load(A_INTRA_ptr + cc_base_bh + cid64 * stride_cc_c + cc_ptrs).to(tl.float32)
            b_gp = tl.load(G_PREV_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, mask=t_mask, other=0.0).to(tl.float32)
            b_w_end = tl.load(W_END_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, mask=t_mask, other=0.0).to(tl.float32)
            a_end = tl.load(A_END_ptr + ce_base_bh + cid64 * stride_ce_c).to(tl.float32)

            # Pure SRAM Tensor-Core Compact-WY step (ZERO triangular solves, ZERO HBM state reads!)
            b_u_eff = b_u_wy - tl.dot(b_w_wy, b_s, allow_tf32=USE_TF32)
            b_o = b_gp[:, None] * tl.dot(b_q, b_s, allow_tf32=USE_TF32) + tl.dot(b_a_intra, b_u_eff, allow_tf32=USE_TF32)
            tl.store(O_ptr + q_base + td_ptrs, b_o, mask=td_mask)

            # Advance S strictly in Blackwell SRAM registers!
            b_s = a_end * b_s + tl.dot(tl.trans(b_k), b_w_end[:, None] * b_u_eff, allow_tf32=USE_TF32)

        tl.store(S_FINAL_ptr + s_ptrs, b_s, mask=dd_mask)

    @triton.jit
    def _triton_wy_state_bwd_kernel(
        Q_ptr,
        K_ptr,
        W_WY_ptr,
        U_WY_ptr,
        A_INTRA_ptr,
        G_PREV_ptr,
        W_END_ptr,
        A_END_ptr,
        H_CKPT_ptr,
        DO_ptr,
        DS_FINAL_ptr,
        DU_EFF_ptr,
        DQ_ST_ptr,
        DK_ST_ptr,
        DA_END_ptr,
        DW_END_ptr,
        DG_PREV_O_ptr,
        DS0_ptr,
        stride_q_bh,
        stride_q_t,
        stride_q_d,
        stride_ab_bh,
        stride_ab_t,
        stride_cc_bh,
        stride_cc_c,
        stride_cc_r,
        stride_cc_k,
        stride_ce_bh,
        stride_ce_c,
        stride_s_bh,
        stride_s_r,
        stride_s_c,
        stride_ck_bh,
        stride_ck_c,
        stride_ck_r,
        stride_ck_k,
        T_len,
        D_dim,
        N_chunks,
        BLOCK_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_TF32: tl.constexpr,
    ):
        """Stage 3A (1 program per B*H): backward chunk loop keeping dS (BLOCK_D x BLOCK_D) resident in SRAM!"""
        bh = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D_dim
        dd_mask = d_mask[:, None] & d_mask[None, :]

        s_ptrs = bh * stride_s_bh + offs_d.to(tl.int64)[:, None] * stride_s_r + offs_d.to(tl.int64)[None, :] * stride_s_c
        b_ds = tl.load(DS_FINAL_ptr + s_ptrs, mask=dd_mask, other=0.0).to(tl.float32)

        q_base = bh * stride_q_bh
        ab_base = bh * stride_ab_bh
        cc_base_bh = bh * stride_cc_bh
        ck_base_bh = bh * stride_ck_bh
        ce_base_bh = bh * stride_ce_bh
        cc_ptrs = offs_c.to(tl.int64)[:, None] * stride_cc_r + offs_c.to(tl.int64)[None, :] * stride_cc_k
        dd_ck_ptrs = offs_d.to(tl.int64)[:, None] * stride_ck_r + offs_d.to(tl.int64)[None, :] * stride_ck_k

        for rev_step in range(0, N_chunks):
            cid64 = (N_chunks - 1 - rev_step) + tl.zeros((), dtype=tl.int64)
            b_s0 = tl.load(H_CKPT_ptr + ck_base_bh + cid64 * stride_ck_c + dd_ck_ptrs, mask=dd_mask, other=0.0).to(tl.float32)

            t_idx = cid64 * BLOCK_C + offs_c
            t_mask = t_idx < T_len
            td_mask = t_mask[:, None] & d_mask[None, :]
            td_ptrs = t_idx.to(tl.int64)[:, None] * stride_q_t + offs_d.to(tl.int64)[None, :] * stride_q_d

            b_q = tl.load(Q_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_k = tl.load(K_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_w_wy = tl.load(W_WY_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_u_wy = tl.load(U_WY_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_do = tl.load(DO_ptr + q_base + td_ptrs, mask=td_mask, other=0.0).to(tl.float32)
            b_a_intra = tl.load(A_INTRA_ptr + cc_base_bh + cid64 * stride_cc_c + cc_ptrs).to(tl.float32)
            b_gp = tl.load(G_PREV_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, mask=t_mask, other=0.0).to(tl.float32)
            b_w_end = tl.load(W_END_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, mask=t_mask, other=0.0).to(tl.float32)
            a_end = tl.load(A_END_ptr + ce_base_bh + cid64 * stride_ce_c).to(tl.float32)

            # Recompute U_eff in registers (zero HBM storage of U_eff!)
            b_u_eff = b_u_wy - tl.dot(b_w_wy, b_s0, allow_tf32=USE_TF32)

            # Exact reverse-mode adjoint terms coupled to S_0 and dS_end
            da_end = tl.sum(b_ds * b_s0)
            dw_u = tl.dot(b_k, b_ds, allow_tf32=USE_TF32)
            dk_st = tl.dot(b_w_end[:, None] * b_u_eff, tl.trans(b_ds), allow_tf32=USE_TF32)
            dw_end = tl.sum(dw_u * b_u_eff, axis=1)
            b_du_eff = b_w_end[:, None] * dw_u + tl.dot(tl.trans(b_a_intra), b_do, allow_tf32=USE_TF32)

            p_mat = tl.dot(b_q, b_s0, allow_tf32=USE_TF32)
            dg_prev_o = tl.sum(b_do * p_mat, axis=1)
            dp = b_gp[:, None] * b_do
            dq_st = tl.dot(dp, tl.trans(b_s0), allow_tf32=USE_TF32)

            # Store per-chunk adjoint bridge outputs for parallel intra-chunk completion
            tl.store(DU_EFF_ptr + q_base + td_ptrs, b_du_eff, mask=td_mask)
            tl.store(DQ_ST_ptr + q_base + td_ptrs, dq_st, mask=td_mask)
            tl.store(DK_ST_ptr + q_base + td_ptrs, dk_st, mask=td_mask)
            tl.store(DW_END_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, dw_end, mask=t_mask)
            tl.store(DG_PREV_O_ptr + ab_base + t_idx.to(tl.int64) * stride_ab_t, dg_prev_o, mask=t_mask)
            tl.store(DA_END_ptr + ce_base_bh + cid64 * stride_ce_c, da_end)

            # Exact SRAM-resident adjoint state advance: dS_{c-1} = a_end*dS_c + Q^T(g_prev*dO) - W_wy^T dU_eff
            b_ds = (
                a_end * b_ds
                + tl.dot(tl.trans(b_q), dp, allow_tf32=USE_TF32)
                - tl.dot(tl.trans(b_w_wy), b_du_eff, allow_tf32=USE_TF32)
            )

        tl.store(DS0_ptr + s_ptrs, b_ds, mask=dd_mask)

    @triton.jit
    def _triton_liger_online_ce_inplace_kernel(
        LOGITS_ptr,
        TARGETS_ptr,
        LOSS_OUT_ptr,
        stride_m,
        V_size,
        inv_v,
        inv_denom,
        label_smoothing,
        z_loss_weight,
        HAS_Z_LOSS: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Liger-style fused online-logsumexp + in-place dlogits kernel for 248,320-vocab CE!

        Pass 1 streams vocab tiles of size `BLOCK_V` (4096) through SRAM computing exact online
        `(m_i, d_i)`, `sum_logits`, and `target_logit` without ever allocating a second `(C, V)`
        buffer. Pass 2 overwrites `LOGITS_ptr[row, :]` in-place with exact `dlogits`!
        """
        row = tl.program_id(0).to(tl.int64)
        y_i = tl.load(TARGETS_ptr + row).to(tl.int64)
        row_base = row * stride_m

        m_i = tl.full((), -1e38, tl.float32)
        d_i = tl.full((), 0.0, tl.float32)
        sum_x = tl.full((), 0.0, tl.float32)
        target_x = tl.full((), 0.0, tl.float32)

        # Pass 1: exact online logsumexp across V in BLOCK_V SRAM tiles
        for v_start in range(0, V_size, BLOCK_V):
            offs_v = v_start + tl.arange(0, BLOCK_V)
            v_mask = offs_v < V_size
            x = tl.load(LOGITS_ptr + row_base + offs_v.to(tl.int64), mask=v_mask, other=-1e38).to(tl.float32)
            x_zero = tl.where(v_mask, x, 0.0)
            sum_x += tl.sum(x_zero, axis=0)
            target_x += tl.sum(tl.where(v_mask & (offs_v.to(tl.int64) == y_i), x_zero, 0.0), axis=0)

            tile_max = tl.max(x, axis=0)
            m_new = tl.maximum(m_i, tile_max)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.where(v_mask, tl.exp(x - m_new), 0.0), axis=0)
            m_i = m_new

        lse = m_i + tl.log(tl.maximum(d_i, 1e-38))
        nll = lse - target_x
        mean_log_p = (sum_x * inv_v) - lse
        row_loss = (1.0 - label_smoothing) * nll - label_smoothing * mean_log_p
        if HAS_Z_LOSS:
            row_loss = row_loss + z_loss_weight * (lse * lse)
        tl.store(LOSS_OUT_ptr + row, row_loss)

        # Pass 2: fused in-place dlogits overwrite (zero extra (C, V) allocation!)
        if COMPUTE_GRAD:
            ls_over_v = label_smoothing * inv_v
            z_mult = 1.0 + 2.0 * z_loss_weight * lse if HAS_Z_LOSS else 1.0
            one_minus_ls = 1.0 - label_smoothing
            for v_start in range(0, V_size, BLOCK_V):
                offs_v = v_start + tl.arange(0, BLOCK_V)
                v_mask = offs_v < V_size
                ptrs = LOGITS_ptr + row_base + offs_v.to(tl.int64)
                x = tl.load(ptrs, mask=v_mask, other=-1e38).to(tl.float32)
                probs = tl.exp(x - lse)
                grad = probs * z_mult - ls_over_v
                grad = tl.where(offs_v.to(tl.int64) == y_i, grad - one_minus_ls, grad)
                grad = grad * inv_denom
                tl.store(ptrs, grad, mask=v_mask)

    @triton.jit
    def _triton_rmsnorm_fwht_so8_fwd_kernel(
        x_ptr,              # (B, N)
        gamma_ptr,          # (N,) dummy if not HAS_GAMMA
        col_inv_ptr,        # (N,) dummy if not HAS_COL_INV
        signs_ptr,          # (N_pad,) dummy if not HAS_SIGNS
        so8_ptr,            # (8, 8) dummy if not HAS_SO8
        out_ptr,            # (B, N_pad) float32
        rstd_ptr,           # (B,) float32 (dummy if not DO_RMSNORM)
        N,
        n_blocks,           # N_pad // BLOCK_H
        inv_n,              # 1.0 / float(N)
        eps,
        stride_xb,
        stride_ob,
        DO_RMSNORM: tl.constexpr,
        HAS_GAMMA: tl.constexpr,
        HAS_COL_INV: tl.constexpr,
        HAS_SIGNS: tl.constexpr,
        HAS_SO8: tl.constexpr,
        DO_FWHT: tl.constexpr,
        N_BLK_ONE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        LOG2_B: tl.constexpr,
        INV_SQRT_B: tl.constexpr,
    ):
        """Single-pass SRAM fused `RMSNorm -> Precond -> Blocked Signed FWHT -> SO(8)` (3x fewer HBM trips!)."""
        pid_b = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        offs_8 = tl.arange(0, 8)

        if HAS_SO8:
            q_mat = tl.load(so8_ptr + offs_8[:, None] * 8 + offs_8[None, :]).to(tl.float32)

        if N_BLK_ONE:
            col = offs.to(tl.int64)
            m_n = col < N
            v = tl.load(x_ptr + pid_b * stride_xb + col, mask=m_n, other=0.0).to(tl.float32)
            if DO_RMSNORM:
                ss = tl.sum(v * v, axis=0)
                inv_rms = tl.rsqrt(ss * inv_n + eps)
                tl.store(rstd_ptr + pid_b, inv_rms)
                v = v * inv_rms
            if HAS_GAMMA:
                v = v * tl.load(gamma_ptr + col, mask=m_n, other=0.0).to(tl.float32)
            if HAS_COL_INV:
                v = v * tl.load(col_inv_ptr + col, mask=m_n, other=0.0).to(tl.float32)
            if HAS_SIGNS:
                v = v * tl.load(signs_ptr + col).to(tl.float32)
            if DO_FWHT:
                for _ in tl.static_range(0, LOG2_B):
                    v2 = tl.reshape(v, (BLOCK_H // 2, 2))
                    a, b = tl.split(v2)
                    v = tl.reshape(tl.trans(tl.join(a + b, a - b)), (BLOCK_H,))
                v = v * INV_SQRT_B
            if HAS_SO8:
                v8 = tl.reshape(v, (BLOCK_H // 8, 8))
                v8 = tl.sum(v8[:, :, None] * q_mat[None, :, :], axis=1)
                v = tl.reshape(v8, (BLOCK_H,))
            tl.store(out_ptr + pid_b * stride_ob + col, v)
        else:
            inv_rms = tl.zeros((), dtype=tl.float32) + 1.0
            if DO_RMSNORM:
                ss = tl.zeros((), dtype=tl.float32)
                for blk in range(0, n_blocks):
                    blk_i64 = blk + tl.zeros((), dtype=tl.int64)
                    col = blk_i64 * BLOCK_H + offs.to(tl.int64)
                    m_n = col < N
                    vx = tl.load(x_ptr + pid_b * stride_xb + col, mask=m_n, other=0.0).to(tl.float32)
                    ss += tl.sum(vx * vx, axis=0)
                inv_rms = tl.rsqrt(ss * inv_n + eps)
                tl.store(rstd_ptr + pid_b, inv_rms)

            for blk in range(0, n_blocks):
                blk_i64 = blk + tl.zeros((), dtype=tl.int64)
                col = blk_i64 * BLOCK_H + offs.to(tl.int64)
                m_n = col < N
                v = tl.load(x_ptr + pid_b * stride_xb + col, mask=m_n, other=0.0).to(tl.float32)
                if DO_RMSNORM:
                    v = v * inv_rms
                if HAS_GAMMA:
                    v = v * tl.load(gamma_ptr + col, mask=m_n, other=0.0).to(tl.float32)
                if HAS_COL_INV:
                    v = v * tl.load(col_inv_ptr + col, mask=m_n, other=0.0).to(tl.float32)
                if HAS_SIGNS:
                    v = v * tl.load(signs_ptr + col).to(tl.float32)
                if DO_FWHT:
                    for _ in tl.static_range(0, LOG2_B):
                        v2 = tl.reshape(v, (BLOCK_H // 2, 2))
                        a, b = tl.split(v2)
                        v = tl.reshape(tl.trans(tl.join(a + b, a - b)), (BLOCK_H,))
                    v = v * INV_SQRT_B
                if HAS_SO8:
                    v8 = tl.reshape(v, (BLOCK_H // 8, 8))
                    v8 = tl.sum(v8[:, :, None] * q_mat[None, :, :], axis=1)
                    v = tl.reshape(v8, (BLOCK_H,))
                tl.store(out_ptr + pid_b * stride_ob + col, v)

    @triton.jit
    def _triton_train_e8_d8_snap(x, offs_8):
        """Exact Conway-Sloane O(1) D8 nearest-point snap on a `(BLOCK_K8, 8)` register tile."""
        f = tl.floor(x + 0.5)
        diff = x - f
        parity = (tl.sum(f.to(tl.int32), axis=1) & 1) != 0
        worst_idx = tl.argmax(tl.abs(diff), axis=1)
        is_worst = offs_8[None, :] == worst_idx[:, None]
        step = tl.where(diff >= 0.0, 1.0, -1.0)
        return tl.where(parity[:, None] & is_worst, f + step, f)

    @triton.jit
    def _triton_train_e8_voronoi_snap_inline(z, offs_8, INV_MOD: tl.constexpr, MOD_F: tl.constexpr):
        """Exact prime-tie-broken Conway-Sloane Voronoi projection `z - M * Phi_E8((z + eps) / M)`."""
        eps = tl.where(
            offs_8 == 0, 1.1e-5,
            tl.where(offs_8 == 1, 2.3e-5,
            tl.where(offs_8 == 2, 3.7e-5,
            tl.where(offs_8 == 3, 5.3e-5,
            tl.where(offs_8 == 4, 7.1e-5,
            tl.where(offs_8 == 5, 8.9e-5,
            tl.where(offs_8 == 6, 10.7e-5, 13.1e-5))))))
        )[None, :]
        q_in = (z + eps) * INV_MOD
        c0 = _triton_train_e8_d8_snap(q_in, offs_8)
        c1 = _triton_train_e8_d8_snap(q_in - 0.5, offs_8) + 0.5
        d0 = tl.sum((q_in - c0) * (q_in - c0), axis=1)
        d1 = tl.sum((q_in - c1) * (q_in - c1), axis=1)
        q_e8 = tl.where((d0 <= d1)[:, None], c0, c1)
        return z - MOD_F * q_e8

    @triton.jit
    def _triton_e8_2bit_transpose_gemv_bwd_kernel(
        codes_ptr,          # (M, B_per_row) uint16
        g_scaled_ptr,       # (B, M) float32 = grad_y * row_scales
        gx_aligned_ptr,     # (B, N_pad) float32
        B_rows,
        M_rows,
        b_per_row,
        N_pad,
        shift_val,
        cubic_gamma,
        stride_cm,
        stride_gb,
        stride_gxb,
        BLOCK_K8: tl.constexpr,
        BLOCK_B: tl.constexpr,
        HAS_CUBIC: tl.constexpr,
    ):
        """Zero-dense-HBM transpose backward `grad_x_aligned = g_scaled @ C_e8_2bit` (coalesced along N//8)."""
        pid_v = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_K8 + tl.arange(0, BLOCK_K8).to(tl.int64)
        mask_v = offs_v < b_per_row
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        mask_b = offs_b < B_rows
        offs_8 = tl.arange(0, 8)
        acc = tl.zeros((BLOCK_B, BLOCK_K8 * 8), dtype=tl.float32)

        for m in range(0, M_rows):
            m_i64 = m + tl.zeros((), dtype=tl.int64)
            code16 = tl.load(
                codes_ptr + m_i64 * stride_cm + offs_v,
                mask=mask_v,
                other=0,
            ).to(tl.int32) & 0xFFFF
            k_cur = ((code16[:, None] >> (2 * offs_8[None, :])) & 3).to(tl.float32)
            k_next = ((code16[:, None] >> (2 * tl.minimum(offs_8[None, :] + 1, 7))) & 3).to(tl.float32)
            k7 = ((code16 >> 14) & 3).to(tl.float32)[:, None]

            z = tl.where(
                offs_8[None, :] == 0,
                2.0 * k_cur - k_next,
                tl.where(offs_8[None, :] < 6, k_cur - k_next, tl.where(offs_8[None, :] == 6, k_cur, 0.0)),
            ) + 0.5 * k7
            c_vor = _triton_train_e8_voronoi_snap_inline(z, offs_8, 0.25, 4.0) + shift_val
            if HAS_CUBIC:
                c_vor = c_vor * (1.0 + cubic_gamma * c_vor * c_vor)
            c_flat = tl.reshape(c_vor, (BLOCK_K8 * 8,))
            g_bm = tl.load(g_scaled_ptr + offs_b * stride_gb + m_i64, mask=mask_b, other=0.0).to(tl.float32)
            acc += g_bm[:, None] * c_flat[None, :]

        offs_col = pid_v * (BLOCK_K8 * 8) + tl.arange(0, BLOCK_K8 * 8).to(tl.int64)
        mask_col = offs_col < N_pad
        tl.store(
            gx_aligned_ptr + offs_b[:, None] * stride_gxb + offs_col[None, :],
            acc,
            mask=mask_b[:, None] & mask_col[None, :],
        )

    @triton.jit
    def _triton_e8_1p6bit_transpose_gemv_bwd_kernel(
        packed_b3_ptr,      # flat uint8 stream (5 trits/byte across M * B_per_row * 8 trits)
        g_scaled_ptr,       # (B, M) float32 = grad_y * row_scales
        gx_aligned_ptr,     # (B, N_pad) float32
        B_rows,
        M_rows,
        b_per_row,
        N_pad,
        shift_val,
        cubic_gamma,
        stride_gb,
        stride_gxb,
        BLOCK_K8: tl.constexpr,
        BLOCK_B: tl.constexpr,
        HAS_CUBIC: tl.constexpr,
    ):
        """Zero-dense-HBM transpose backward `grad_x_aligned = g_scaled @ C_e8_1p6bit` (5 trits/byte)."""
        pid_v = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_K8 + tl.arange(0, BLOCK_K8).to(tl.int64)
        mask_v = offs_v < b_per_row
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        mask_b = offs_b < B_rows
        offs_8 = tl.arange(0, 8)
        offs_next = tl.minimum(offs_8 + 1, 7)
        acc = tl.zeros((BLOCK_B, BLOCK_K8 * 8), dtype=tl.float32)

        for m in range(0, M_rows):
            m_i64 = m + tl.zeros((), dtype=tl.int64)
            base_t = (m_i64 * b_per_row + offs_v) * 8

            t_cur = base_t[:, None] + offs_8[None, :]
            b_cur = t_cur // 5
            s_cur = (t_cur - b_cur * 5).to(tl.int32)
            p_cur = tl.where(s_cur == 0, 1, tl.where(s_cur == 1, 3, tl.where(s_cur == 2, 9, tl.where(s_cur == 3, 27, 81))))
            k_cur = ((tl.load(packed_b3_ptr + b_cur, mask=mask_v[:, None], other=0).to(tl.int32) // p_cur) % 3).to(tl.float32)

            t_nxt = base_t[:, None] + offs_next[None, :]
            b_nxt = t_nxt // 5
            s_nxt = (t_nxt - b_nxt * 5).to(tl.int32)
            p_nxt = tl.where(s_nxt == 0, 1, tl.where(s_nxt == 1, 3, tl.where(s_nxt == 2, 9, tl.where(s_nxt == 3, 27, 81))))
            k_next = ((tl.load(packed_b3_ptr + b_nxt, mask=mask_v[:, None], other=0).to(tl.int32) // p_nxt) % 3).to(tl.float32)

            t_k7 = base_t + 7
            b_k7 = t_k7 // 5
            s_k7 = (t_k7 - b_k7 * 5).to(tl.int32)
            p_k7 = tl.where(s_k7 == 0, 1, tl.where(s_k7 == 1, 3, tl.where(s_k7 == 2, 9, tl.where(s_k7 == 3, 27, 81))))
            k7 = ((tl.load(packed_b3_ptr + b_k7, mask=mask_v, other=0).to(tl.int32) // p_k7) % 3).to(tl.float32)[:, None]

            z = tl.where(
                offs_8[None, :] == 0,
                2.0 * k_cur - k_next,
                tl.where(offs_8[None, :] < 6, k_cur - k_next, tl.where(offs_8[None, :] == 6, k_cur, 0.0)),
            ) + 0.5 * k7
            c_vor = _triton_train_e8_voronoi_snap_inline(z, offs_8, 1.0 / 3.0, 3.0) + shift_val
            if HAS_CUBIC:
                c_vor = c_vor * (1.0 + cubic_gamma * c_vor * c_vor)
            c_flat = tl.reshape(c_vor, (BLOCK_K8 * 8,))
            g_bm = tl.load(g_scaled_ptr + offs_b * stride_gb + m_i64, mask=mask_b, other=0.0).to(tl.float32)
            acc += g_bm[:, None] * c_flat[None, :]

        offs_col = pid_v * (BLOCK_K8 * 8) + tl.arange(0, BLOCK_K8 * 8).to(tl.int64)
        mask_col = offs_col < N_pad
        tl.store(
            gx_aligned_ptr + offs_b[:, None] * stride_gxb + offs_col[None, :],
            acc,
            mask=mask_b[:, None] & mask_col[None, :],
        )

    @triton.jit
    def _triton_e8_1bit_transpose_gemv_bwd_kernel(
        codes_u8_ptr,       # (M, B_per_row) uint8
        codebook_ptr,       # (256, 8) float32 (orbit radii + cubic baked in)
        g_scaled_ptr,       # (B, M) float32 = grad_y * row_scales
        gx_aligned_ptr,     # (B, N_pad) float32
        B_rows,
        M_rows,
        b_per_row,
        N_pad,
        stride_cm,
        stride_gb,
        stride_gxb,
        BLOCK_K8: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Zero-dense-HBM transpose backward `grad_x_aligned = g_scaled @ C_e8_1bit` (256-entry L1 LUT)."""
        pid_v = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_K8 + tl.arange(0, BLOCK_K8).to(tl.int64)
        mask_v = offs_v < b_per_row
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        mask_b = offs_b < B_rows
        offs_8 = tl.arange(0, 8)
        acc = tl.zeros((BLOCK_B, BLOCK_K8 * 8), dtype=tl.float32)

        for m in range(0, M_rows):
            m_i64 = m + tl.zeros((), dtype=tl.int64)
            code = tl.load(codes_u8_ptr + m_i64 * stride_cm + offs_v, mask=mask_v, other=0).to(tl.int32)
            c_vec = tl.load(
                codebook_ptr + code[:, None] * 8 + offs_8[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            c_flat = tl.reshape(c_vec, (BLOCK_K8 * 8,))
            g_bm = tl.load(g_scaled_ptr + offs_b * stride_gb + m_i64, mask=mask_b, other=0.0).to(tl.float32)
            acc += g_bm[:, None] * c_flat[None, :]

        offs_col = pid_v * (BLOCK_K8 * 8) + tl.arange(0, BLOCK_K8 * 8).to(tl.int64)
        mask_col = offs_col < N_pad
        tl.store(
            gx_aligned_ptr + offs_b[:, None] * stride_gxb + offs_col[None, :],
            acc,
            mask=mask_b[:, None] & mask_col[None, :],
        )


# =============================================================================
# 2. Kernel 1 Public API: `triton_exact_adjoint_wy_deltanet`
# =============================================================================


def _normalize_deltanet_shapes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    s0: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Normalize `(T, D)` or `(B, H, T, D)` GatedDeltaNet inputs to `(N_bh, T, D)` cleanly."""
    if q.ndim == 2:
        t_len, d = int(q.shape[0]), int(q.shape[1])
        if k.shape != (t_len, d) or v.shape != (t_len, d):
            raise ValueError("q, k, v shapes must match (T, D)")
        if alpha.shape != (t_len,) or beta.shape != (t_len,):
            raise ValueError("alpha, beta shapes must match (T,)")
        s_init = torch.zeros((1, d, d), dtype=q.dtype, device=q.device) if s0 is None else s0.unsqueeze(0)
        if s_init.shape != (1, d, d):
            raise ValueError(f"s0 shape must match (D, D), got {tuple(s0.shape) if s0 is not None else None}")
        return q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), alpha.unsqueeze(0), beta.unsqueeze(0), s_init, ()
    if q.ndim == 4:
        b, h, t_len, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        if k.shape != (b, h, t_len, d) or v.shape != (b, h, t_len, d):
            raise ValueError("q, k, v shapes must match (B, H, T, D)")
        if alpha.shape != (b, h, t_len) or beta.shape != (b, h, t_len):
            raise ValueError("alpha, beta shapes must match (B, H, T)")
        n_bh = b * h
        s_init = (
            torch.zeros((n_bh, d, d), dtype=q.dtype, device=q.device)
            if s0 is None
            else s0.reshape(n_bh, d, d)
        )
        if s0 is not None and s0.shape != (b, h, d, d):
            raise ValueError(f"s0 shape must match (B, H, D, D), got {tuple(s0.shape)}")
        return (
            q.reshape(n_bh, t_len, d),
            k.reshape(n_bh, t_len, d),
            v.reshape(n_bh, t_len, d),
            alpha.reshape(n_bh, t_len),
            beta.reshape(n_bh, t_len),
            s_init,
            (b, h),
        )
    raise ValueError(f"Expected 2D (T, D) or 4D (B, H, T, D) tensors, got shape {tuple(q.shape)}")


def serial_deltanet_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    s0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable token-by-token GatedDeltaNet reference (`(T, D)` or `(B, H, T, D)`).

    Recurrence (`S_t` shaped `(..., D_k, D_v)`):
      S_t = alpha_t * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T
      o_t = q_t @ S_t
    """
    qb, kb, vb, ab, bb, sb, lead = _normalize_deltanet_shapes(q, k, v, alpha, beta, s0)
    t_len = int(qb.shape[1])
    state = sb
    outs = []
    for t in range(t_len):
        kt = kb[:, t, :]              # (N_bh, D)
        vt = vb[:, t, :]              # (N_bh, D)
        qt = qb[:, t, :]              # (N_bh, D)
        at = ab[:, t].clamp_min(1e-7).view(-1, 1, 1)
        bt = bb[:, t].view(-1, 1, 1)
        ks = torch.bmm(kt.unsqueeze(1), state).squeeze(1)  # (N_bh, D)
        state = at * (state - bt * (kt.unsqueeze(2) * ks.unsqueeze(1))) + bt * (kt.unsqueeze(2) * vt.unsqueeze(1))
        outs.append(torch.bmm(qt.unsqueeze(1), state).squeeze(1))
    o_all = torch.stack(outs, dim=1)
    if not lead:
        return o_all[0], state[0]
    b, h = lead
    return o_all.view(b, h, t_len, -1), state.view(b, h, state.shape[-2], state.shape[-1])


def _invert_unit_lower_batched(m_mat: torch.Tensor) -> torch.Tensor:
    """Exact unit lower-triangular inverse `(I + M)^{-1}` batched over `(..., C, C)`."""
    c = int(m_mat.shape[-1])
    eye = torch.eye(c, dtype=m_mat.dtype, device=m_mat.device).expand_as(m_mat)
    return torch.linalg.solve_triangular(eye + m_mat, eye, upper=False, unitriangular=True)


def _pad_chunk_batch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Pad `(N_bh, T, D)` to exact multiple of `chunk_size` (`alpha_pad=1.0`, others `0.0`)."""
    n_bh, t_len, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    n_chunks = (t_len + chunk_size - 1) // chunk_size
    t_pad = n_chunks * chunk_size
    pad_n = t_pad - t_len
    if pad_n > 0:
        q = F.pad(q, (0, 0, 0, pad_n))
        k = F.pad(k, (0, 0, 0, pad_n))
        v = F.pad(v, (0, 0, 0, pad_n))
        alpha = F.pad(alpha, (0, pad_n), value=1.0)
        beta = F.pad(beta, (0, pad_n), value=0.0)
    return q, k, v, alpha, beta, n_chunks, t_pad


def _wy_batched_prep_pytorch(
    q_c: torch.Tensor,      # (N_bh, N_c, C, D)
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    a_c: torch.Tensor,      # (N_bh, N_c, C)
    b_c: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """100% parallel batched Compact-WY chunk prep matching `_triton_wy_prep_fwd_kernel`."""
    c = int(q_c.shape[-2])
    dev = q_c.device
    dt = q_c.dtype
    a_safe = a_c.clamp_min(1e-7)
    log_a = torch.log(a_safe)
    g = torch.cumsum(log_a, dim=-1)
    g_prev = torch.exp(g.clamp(-60.0, 60.0))
    g_last = g[..., -1:]
    a_end = torch.exp(g_last.squeeze(-1).clamp(-60.0, 60.0))        # (N_bh, N_c)
    w_end = torch.exp((g_last - g).clamp(-60.0, 60.0))              # (N_bh, N_c, C)

    tril = torch.tril(torch.ones((c, c), dtype=torch.bool, device=dev))
    strict = torch.tril(torch.ones((c, c), dtype=torch.bool, device=dev), diagonal=-1)
    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(-60.0, 60.0)
    gamma = torch.where(tril, torch.exp(g_diff), torch.zeros_like(g_diff))

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    m_mat = torch.where(strict, b_c.unsqueeze(-1) * gamma * kk, torch.zeros_like(kk))
    t_inv = _invert_unit_lower_batched(m_mat)
    w_wy = torch.matmul(t_inv, (b_c * g_prev).unsqueeze(-1) * k_c)
    u_wy = torch.matmul(t_inv, b_c.unsqueeze(-1) * v_c)
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))
    a_intra = qk * gamma

    return {
        "a_safe": a_safe,
        "g_prev": g_prev,
        "a_end": a_end,
        "w_end": w_end,
        "gamma": gamma,
        "tril": tril,
        "strict": strict,
        "kk": kk,
        "t_inv": t_inv,
        "w_wy": w_wy,
        "u_wy": u_wy,
        "qk": qk,
        "a_intra": a_intra,
    }


def _wy_intra_chunk_adjoint_finish(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    a_c: torch.Tensor,
    b_c: torch.Tensor,
    do_c: torch.Tensor,
    s_starts: torch.Tensor,    # (N_bh, N_c, D, D)
    du_eff: torch.Tensor,      # (N_bh, N_c, C, D)
    dq_st: torch.Tensor,
    dk_st: torch.Tensor,
    da_end: torch.Tensor,      # (N_bh, N_c)
    dw_end: torch.Tensor,      # (N_bh, N_c, C)
    dg_prev_o: torch.Tensor,   # (N_bh, N_c, C)
    t_inv: torch.Tensor,       # (N_bh, N_c, C, C)
    w_wy: torch.Tensor,
    u_wy: torch.Tensor,
    g_prev: torch.Tensor,
    w_end: torch.Tensor,
    a_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% parallel batched intra-chunk adjoint completion across ALL (N_bh, N_c) chunks!"""
    c = int(q_c.shape[-2])
    dev = q_c.device
    dt = q_c.dtype
    a_safe = a_c.clamp_min(1e-7)
    log_a = torch.log(a_safe)
    g = torch.cumsum(log_a, dim=-1)
    tril = torch.tril(torch.ones((c, c), dtype=torch.bool, device=dev))
    strict = torch.tril(torch.ones((c, c), dtype=torch.bool, device=dev), diagonal=-1)
    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(-60.0, 60.0)
    gamma = torch.where(tril, torch.exp(g_diff), torch.zeros_like(g_diff))
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))

    u_eff = u_wy - torch.matmul(w_wy, s_starts)
    da_mat = torch.matmul(do_c, u_eff.transpose(-1, -2)) * tril.to(dt)
    ca = da_mat * gamma
    dq = dq_st + torch.matmul(ca, k_c)
    dk = dk_st + torch.matmul(ca.transpose(-1, -2), q_c)
    dgamma = da_mat * qk

    db = torch.matmul(t_inv.transpose(-1, -2), du_eff)
    dm = -torch.matmul(db, u_eff.transpose(-1, -2)) * strict.to(dt)
    dbeta = (dm * gamma * kk).sum(dim=-1)
    dgamma = dgamma + dm * (b_c.unsqueeze(-1) * kk)
    cm = dm * (b_c.unsqueeze(-1) * gamma)
    dk = dk + torch.matmul(cm + cm.transpose(-1, -2), k_c)

    h_mat = torch.matmul(k_c, s_starts)
    dv = b_c.unsqueeze(-1) * db
    dbeta = dbeta + (db * (v_c - g_prev.unsqueeze(-1) * h_mat)).sum(dim=-1)
    dg_prev = dg_prev_o - b_c * (db * h_mat).sum(dim=-1)
    dh = -(b_c * g_prev).unsqueeze(-1) * db
    dk = dk + torch.matmul(dh, s_starts.transpose(-1, -2))

    dg = dg_prev * g_prev
    tw = dw_end * w_end
    dg = dg - tw
    dg = dg.clone()
    dg[..., -1] = dg[..., -1] + tw.sum(dim=-1) + da_end * a_end
    e_mat = dgamma * gamma
    dg = dg + e_mat.sum(dim=-1) - e_mat.sum(dim=-2)
    dlog_a = torch.flip(torch.cumsum(torch.flip(dg, dims=[-1]), dim=-1), dims=[-1])
    dalpha = dlog_a / a_safe
    return dq, dk, dv, dalpha, dbeta


def _can_use_triton_deltanet(q_bh: torch.Tensor, chunk_size: int, backend: str) -> bool:
    if backend == "pytorch":
        return False
    d = int(q_bh.shape[-1])
    c_ok = chunk_size in (16, 32, 64)
    d_ok = 1 <= d <= 128
    hw_ok = bool(_TRITON_AVAILABLE and q_bh.is_cuda and q_bh.dtype != torch.float64 and c_ok and d_ok)
    if backend == "triton" and not hw_ok:
        raise RuntimeError(
            f"backend='triton' requested for DeltaNet, but unavailable/unsupported "
            f"(triton={_TRITON_AVAILABLE}, cuda={q_bh.is_cuda}, dtype={q_bh.dtype}, C={chunk_size}, D={d})"
        )
    return hw_ok


class _TritonExactAdjointWYDeltaNetFn(torch.autograd.Function):
    """Differentiable Chunkwise Compact-WY GatedDeltaNet backed by SRAM-resident Blackwell Triton kernels."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q_bh: torch.Tensor,     # (N_bh, T, D)
        k_bh: torch.Tensor,
        v_bh: torch.Tensor,
        a_bh: torch.Tensor,     # (N_bh, T)
        b_bh: torch.Tensor,
        s0_bh: torch.Tensor,    # (N_bh, D, D)
        chunk_size: int,
        backend: str,
        allow_tf32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_bh, t_len, d = int(q_bh.shape[0]), int(q_bh.shape[1]), int(q_bh.shape[2])
        c_cfg = max(1, int(chunk_size))
        orig_dtype = q_bh.dtype
        use_triton = _can_use_triton_deltanet(q_bh, c_cfg, backend)
        work_dtype = torch.float64 if (orig_dtype == torch.float64 and not use_triton) else torch.float32

        with torch.amp.autocast(device_type=q_bh.device.type, enabled=False):
            qw = q_bh.detach().to(work_dtype).contiguous()
            kw = k_bh.detach().to(work_dtype).contiguous()
            vw = v_bh.detach().to(work_dtype).contiguous()
            aw = a_bh.detach().to(work_dtype).contiguous()
            bw = b_bh.detach().to(work_dtype).contiguous()
            s0w = s0_bh.detach().to(work_dtype).contiguous()
            qp, kp, vp, ap, bp, n_chunks, t_pad = _pad_chunk_batch(qw, kw, vw, aw, bw, c_cfg)

            if use_triton:
                block_d = max(16, 1 << (d - 1).bit_length())
                t_inv = torch.empty((n_bh, n_chunks, c_cfg, c_cfg), dtype=torch.float32, device=qw.device)
                a_intra = torch.empty((n_bh, n_chunks, c_cfg, c_cfg), dtype=torch.float32, device=qw.device)
                w_wy = torch.empty((n_bh, t_pad, d), dtype=torch.float32, device=qw.device)
                u_wy = torch.empty((n_bh, t_pad, d), dtype=torch.float32, device=qw.device)
                g_prev = torch.empty((n_bh, t_pad), dtype=torch.float32, device=qw.device)
                w_end = torch.empty((n_bh, t_pad), dtype=torch.float32, device=qw.device)
                a_end = torch.empty((n_bh, n_chunks), dtype=torch.float32, device=qw.device)

                _triton_wy_prep_fwd_kernel[(n_bh, n_chunks)](
                    qp, kp, vp, ap, bp,
                    t_inv, w_wy, u_wy, a_intra, g_prev, w_end, a_end,
                    qp.stride(0), qp.stride(1), qp.stride(2),
                    ap.stride(0), ap.stride(1),
                    t_inv.stride(0), t_inv.stride(1), t_inv.stride(2), t_inv.stride(3),
                    w_wy.stride(0), w_wy.stride(1), w_wy.stride(2),
                    a_end.stride(0), a_end.stride(1),
                    t_pad, d,
                    BLOCK_C=c_cfg, BLOCK_D=block_d, USE_TF32=bool(allow_tf32),
                )

                o_pad = torch.empty((n_bh, t_pad, d), dtype=torch.float32, device=qw.device)
                s_final = torch.empty((n_bh, d, d), dtype=torch.float32, device=qw.device)
                h_ckpt = torch.empty((n_bh, n_chunks, d, d), dtype=torch.float32, device=qw.device)

                _triton_wy_state_o_fwd_kernel[(n_bh,)](
                    qp, kp, w_wy, u_wy, a_intra, g_prev, w_end, a_end, s0w,
                    o_pad, s_final, h_ckpt,
                    qp.stride(0), qp.stride(1), qp.stride(2),
                    g_prev.stride(0), g_prev.stride(1),
                    a_intra.stride(0), a_intra.stride(1), a_intra.stride(2), a_intra.stride(3),
                    a_end.stride(0), a_end.stride(1),
                    s0w.stride(0), s0w.stride(1), s0w.stride(2),
                    h_ckpt.stride(0), h_ckpt.stride(1), h_ckpt.stride(2), h_ckpt.stride(3),
                    t_pad, d, n_chunks,
                    BLOCK_C=c_cfg, BLOCK_D=block_d, USE_TF32=bool(allow_tf32),
                )
                outs = o_pad[:, :t_len, :]
            else:
                q_c = qp.view(n_bh, n_chunks, c_cfg, d)
                k_c = kp.view(n_bh, n_chunks, c_cfg, d)
                v_c = vp.view(n_bh, n_chunks, c_cfg, d)
                a_c = ap.view(n_bh, n_chunks, c_cfg)
                b_c = bp.view(n_bh, n_chunks, c_cfg)

                prep = _wy_batched_prep_pytorch(q_c, k_c, v_c, a_c, b_c)
                t_inv = prep["t_inv"]
                w_wy = prep["w_wy"].reshape(n_bh, t_pad, d)
                u_wy = prep["u_wy"].reshape(n_bh, t_pad, d)
                a_intra = prep["a_intra"]
                g_prev = prep["g_prev"].reshape(n_bh, t_pad)
                w_end = prep["w_end"].reshape(n_bh, t_pad)
                a_end = prep["a_end"]

                h_ckpt = torch.empty((n_bh, n_chunks, d, d), dtype=work_dtype, device=qw.device)
                o_chunks = torch.empty((n_bh, n_chunks, c_cfg, d), dtype=work_dtype, device=qw.device)
                s_cur = s0w.clone()
                for cid in range(n_chunks):
                    h_ckpt[:, cid] = s_cur
                    u_eff = prep["u_wy"][:, cid] - torch.bmm(prep["w_wy"][:, cid], s_cur)
                    o_chunks[:, cid] = (
                        prep["g_prev"][:, cid].unsqueeze(-1) * torch.bmm(q_c[:, cid], s_cur)
                        + torch.bmm(a_intra[:, cid], u_eff)
                    )
                    s_cur = (
                        a_end[:, cid].view(n_bh, 1, 1) * s_cur
                        + torch.bmm(k_c[:, cid].transpose(1, 2), prep["w_end"][:, cid].unsqueeze(-1) * u_eff)
                    )
                s_final = s_cur
                outs = o_chunks.reshape(n_bh, t_pad, d)[:, :t_len, :]

        ctx.save_for_backward(qp, kp, vp, ap, bp, t_inv, w_wy, u_wy, a_intra, g_prev, w_end, a_end, h_ckpt)
        ctx.meta = (t_len, t_pad, n_chunks, c_cfg, orig_dtype, use_triton, bool(allow_tf32))
        return outs.to(orig_dtype), s_final.to(orig_dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: torch.Tensor | None,
        grad_s_final: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        qp, kp, vp, ap, bp, t_inv, w_wy, u_wy, a_intra, g_prev, w_end, a_end, h_ckpt = ctx.saved_tensors
        t_len, t_pad, n_chunks, c_cfg, orig_dtype, use_triton, allow_tf32 = ctx.meta
        n_bh, d = int(qp.shape[0]), int(qp.shape[2])
        work_dtype = qp.dtype

        with torch.amp.autocast(device_type=qp.device.type, enabled=False):
            do_pad = torch.zeros((n_bh, t_pad, d), dtype=work_dtype, device=qp.device)
            if grad_out is not None:
                do_pad[:, :t_len, :] = grad_out.detach().to(work_dtype)
            ds_final = (
                torch.zeros((n_bh, d, d), dtype=work_dtype, device=qp.device)
                if grad_s_final is None
                else grad_s_final.detach().to(work_dtype).contiguous()
            )

            if use_triton:
                block_d = max(16, 1 << (d - 1).bit_length())
                du_eff = torch.empty((n_bh, t_pad, d), dtype=torch.float32, device=qp.device)
                dq_st = torch.empty((n_bh, t_pad, d), dtype=torch.float32, device=qp.device)
                dk_st = torch.empty((n_bh, t_pad, d), dtype=torch.float32, device=qp.device)
                da_end = torch.empty((n_bh, n_chunks), dtype=torch.float32, device=qp.device)
                dw_end = torch.empty((n_bh, t_pad), dtype=torch.float32, device=qp.device)
                dg_prev_o = torch.empty((n_bh, t_pad), dtype=torch.float32, device=qp.device)
                ds0 = torch.empty((n_bh, d, d), dtype=torch.float32, device=qp.device)

                _triton_wy_state_bwd_kernel[(n_bh,)](
                    qp, kp, w_wy, u_wy, a_intra, g_prev, w_end, a_end, h_ckpt,
                    do_pad, ds_final,
                    du_eff, dq_st, dk_st, da_end, dw_end, dg_prev_o, ds0,
                    qp.stride(0), qp.stride(1), qp.stride(2),
                    g_prev.stride(0), g_prev.stride(1),
                    a_intra.stride(0), a_intra.stride(1), a_intra.stride(2), a_intra.stride(3),
                    a_end.stride(0), a_end.stride(1),
                    ds_final.stride(0), ds_final.stride(1), ds_final.stride(2),
                    h_ckpt.stride(0), h_ckpt.stride(1), h_ckpt.stride(2), h_ckpt.stride(3),
                    t_pad, d, n_chunks,
                    BLOCK_C=c_cfg, BLOCK_D=block_d, USE_TF32=allow_tf32,
                )
            else:
                q_c = qp.view(n_bh, n_chunks, c_cfg, d)
                k_c = kp.view(n_bh, n_chunks, c_cfg, d)
                w_wy_c = w_wy.view(n_bh, n_chunks, c_cfg, d)
                u_wy_c = u_wy.view(n_bh, n_chunks, c_cfg, d)
                do_c = do_pad.view(n_bh, n_chunks, c_cfg, d)
                gp_c = g_prev.view(n_bh, n_chunks, c_cfg)
                we_c = w_end.view(n_bh, n_chunks, c_cfg)

                du_eff_c = torch.empty_like(q_c)
                dq_st_c = torch.empty_like(q_c)
                dk_st_c = torch.empty_like(q_c)
                da_end = torch.empty((n_bh, n_chunks), dtype=work_dtype, device=qp.device)
                dw_end_c = torch.empty((n_bh, n_chunks, c_cfg), dtype=work_dtype, device=qp.device)
                dg_prev_o_c = torch.empty((n_bh, n_chunks, c_cfg), dtype=work_dtype, device=qp.device)

                ds_cur = ds_final.clone()
                for cid in range(n_chunks - 1, -1, -1):
                    s0_c = h_ckpt[:, cid]
                    u_eff_c = u_wy_c[:, cid] - torch.bmm(w_wy_c[:, cid], s0_c)
                    da_end[:, cid] = (ds_cur * s0_c).sum(dim=(1, 2))
                    dw_u = torch.bmm(k_c[:, cid], ds_cur)
                    dk_st_c[:, cid] = torch.bmm(we_c[:, cid].unsqueeze(-1) * u_eff_c, ds_cur.transpose(1, 2))
                    dw_end_c[:, cid] = (dw_u * u_eff_c).sum(dim=-1)
                    du_c = we_c[:, cid].unsqueeze(-1) * dw_u + torch.bmm(a_intra[:, cid].transpose(1, 2), do_c[:, cid])
                    p_mat = torch.bmm(q_c[:, cid], s0_c)
                    dg_prev_o_c[:, cid] = (do_c[:, cid] * p_mat).sum(dim=-1)
                    dp = gp_c[:, cid].unsqueeze(-1) * do_c[:, cid]
                    dq_st_c[:, cid] = torch.bmm(dp, s0_c.transpose(1, 2))
                    du_eff_c[:, cid] = du_c
                    ds_cur = (
                        a_end[:, cid].view(n_bh, 1, 1) * ds_cur
                        + torch.bmm(q_c[:, cid].transpose(1, 2), dp)
                        - torch.bmm(w_wy_c[:, cid].transpose(1, 2), du_c)
                    )
                ds0 = ds_cur
                du_eff = du_eff_c.reshape(n_bh, t_pad, d)
                dq_st = dq_st_c.reshape(n_bh, t_pad, d)
                dk_st = dk_st_c.reshape(n_bh, t_pad, d)
                dw_end = dw_end_c.reshape(n_bh, t_pad)
                dg_prev_o = dg_prev_o_c.reshape(n_bh, t_pad)

            # 100% parallel batched intra-chunk adjoint completion
            dq_c, dk_c, dv_c, da_c, db_c = _wy_intra_chunk_adjoint_finish(
                qp.view(n_bh, n_chunks, c_cfg, d),
                kp.view(n_bh, n_chunks, c_cfg, d),
                vp.view(n_bh, n_chunks, c_cfg, d),
                ap.view(n_bh, n_chunks, c_cfg),
                bp.view(n_bh, n_chunks, c_cfg),
                do_pad.view(n_bh, n_chunks, c_cfg, d),
                h_ckpt,
                du_eff.view(n_bh, n_chunks, c_cfg, d),
                dq_st.view(n_bh, n_chunks, c_cfg, d),
                dk_st.view(n_bh, n_chunks, c_cfg, d),
                da_end,
                dw_end.view(n_bh, n_chunks, c_cfg),
                dg_prev_o.view(n_bh, n_chunks, c_cfg),
                t_inv,
                w_wy.view(n_bh, n_chunks, c_cfg, d),
                u_wy.view(n_bh, n_chunks, c_cfg, d),
                g_prev.view(n_bh, n_chunks, c_cfg),
                w_end.view(n_bh, n_chunks, c_cfg),
                a_end,
            )

            dq = dq_c.reshape(n_bh, t_pad, d)[:, :t_len, :].to(orig_dtype)
            dk = dk_c.reshape(n_bh, t_pad, d)[:, :t_len, :].to(orig_dtype)
            dv = dv_c.reshape(n_bh, t_pad, d)[:, :t_len, :].to(orig_dtype)
            da = da_c.reshape(n_bh, t_pad)[:, :t_len].to(orig_dtype)
            db = db_c.reshape(n_bh, t_pad)[:, :t_len].to(orig_dtype)
            ds0_out = ds0.to(orig_dtype)

        return dq, dk, dv, da, db, ds0_out, None, None, None


def triton_exact_adjoint_wy_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    s0: torch.Tensor | None = None,
    *,
    chunk_size: int = 64,
    backend: str = "auto",
    allow_tf32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused chunkwise Compact-WY GatedDeltaNet forward & analytical reverse-mode adjoint backward.

    Accepts `(T, D)` or `(B, H, T, D)` inputs and dispatches to Blackwell SRAM-resident Triton
    kernels on CUDA when `triton` is installed (keeping `S` and `dS` in SRAM across chunks!),
    with an algebraically identical PyTorch batched backend on CPU/Windows.
    """
    if backend not in ("auto", "triton", "pytorch"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'triton', or 'pytorch'")
    qb, kb, vb, ab, bb, sb, lead = _normalize_deltanet_shapes(q, k, v, alpha, beta, s0)
    o_bh, s_bh = _TritonExactAdjointWYDeltaNetFn.apply(
        qb, kb, vb, ab, bb, sb, int(chunk_size), str(backend), bool(allow_tf32)
    )
    if not lead:
        return o_bh[0], s_bh[0]
    b, h = lead
    return o_bh.view(b, h, int(q.shape[2]), int(q.shape[3])), s_bh.view(b, h, int(q.shape[3]), int(q.shape[3]))


class TritonExactAdjointWYDeltaNet(nn.Module):
    """nn.Module wrapper around `triton_exact_adjoint_wy_deltanet`."""

    def __init__(self, *, chunk_size: int = 64, backend: str = "auto", allow_tf32: bool = False) -> None:
        super().__init__()
        if int(chunk_size) <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = int(chunk_size)
        self.backend = str(backend)
        self.allow_tf32 = bool(allow_tf32)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        s0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return triton_exact_adjoint_wy_deltanet(
            q,
            k,
            v,
            alpha,
            beta,
            s0,
            chunk_size=self.chunk_size,
            backend=self.backend,
            allow_tf32=self.allow_tf32,
        )


# =============================================================================
# 3. Kernel 2 Public API: Liger-Style `triton_chunked_vocab_ce` (248,320 Vocab)
# =============================================================================


def _streaming_online_ce_inplace_pytorch(
    logits_c: torch.Tensor,     # (C, V) float32/float64 scratch buffer (modified in-place when compute_grad=True)
    y_c: torch.Tensor,          # (C,) long
    *,
    vocab_tile_size: int,
    inv_denom: float,
    label_smoothing: float,
    z_loss_weight: float,
    compute_grad: bool,
) -> torch.Tensor:
    """Exact streaming online-logsumexp + in-place dlogits matching `_triton_liger_online_ce_inplace_kernel`."""
    c_rows, v_size = int(logits_c.shape[0]), int(logits_c.shape[1])
    dt = logits_c.dtype
    dev = logits_c.device
    tile_v = max(1, int(vocab_tile_size))

    m_i = torch.full((c_rows,), float("-inf"), dtype=dt, device=dev)
    d_i = torch.zeros((c_rows,), dtype=dt, device=dev)
    sum_x = torch.zeros((c_rows,), dtype=dt, device=dev)
    target_x = torch.zeros((c_rows,), dtype=dt, device=dev)
    row_arange = torch.arange(c_rows, device=dev)

    # Pass 1: streaming online logsumexp across V in tile_v slices
    for v0 in range(0, v_size, tile_v):
        v1 = min(v_size, v0 + tile_v)
        x_tile = logits_c[:, v0:v1]
        sum_x = sum_x + x_tile.sum(dim=-1)
        in_tile = (y_c >= v0) & (y_c < v1)
        if bool(in_tile.any().item()):
            rows_hit = row_arange[in_tile]
            cols_hit = y_c[in_tile] - v0
            target_x[rows_hit] = x_tile[rows_hit, cols_hit]

        t_max = x_tile.amax(dim=-1)
        m_new = torch.maximum(m_i, t_max)
        prev_scaled = torch.where(d_i > 0.0, d_i * torch.exp(m_i - m_new), torch.zeros_like(d_i))
        d_i = prev_scaled + torch.exp(x_tile - m_new.unsqueeze(-1)).sum(dim=-1)
        m_i = m_new

    lse = m_i + torch.log(d_i.clamp_min(1e-38))
    nll = lse - target_x
    if label_smoothing > 0.0:
        mean_log_p = (sum_x / float(v_size)) - lse
        row_loss = (1.0 - label_smoothing) * nll - label_smoothing * mean_log_p
    else:
        row_loss = nll
    if z_loss_weight > 0.0:
        row_loss = row_loss + z_loss_weight * (lse * lse)

    # Pass 2: fused in-place dlogits overwrite on the SAME scratch buffer!
    if compute_grad:
        ls_over_v = label_smoothing / float(v_size)
        z_mult = (1.0 + 2.0 * z_loss_weight * lse).unsqueeze(-1)
        one_minus_ls = 1.0 - label_smoothing
        for v0 in range(0, v_size, tile_v):
            v1 = min(v_size, v0 + tile_v)
            x_tile = logits_c[:, v0:v1]
            grad_tile = torch.exp(x_tile - lse.unsqueeze(-1)) * z_mult
            if label_smoothing > 0.0:
                grad_tile = grad_tile - ls_over_v
            in_tile = (y_c >= v0) & (y_c < v1)
            if bool(in_tile.any().item()):
                rows_hit = row_arange[in_tile]
                cols_hit = y_c[in_tile] - v0
                grad_tile[rows_hit, cols_hit] -= one_minus_ls
            grad_tile.mul_(inv_denom)
            logits_c[:, v0:v1] = grad_tile

    return row_loss


class _TritonLigerChunkedCEFn(torch.autograd.Function):
    """Liger-style single-pass chunked CE: zero (N, V) allocation & zero backward lm_head recomputation!"""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden_2d: torch.Tensor,         # (N_total, D)
        weight: torch.Tensor,            # (V, D)
        bias: torch.Tensor | None,       # (V,) or None
        targets_1d: torch.Tensor,        # (N_total,) long
        chunk_size: int,
        vocab_tile_size: int,
        ignore_index: int,
        label_smoothing: float,
        z_loss_weight: float,
        reduction: str,
        backend: str,
        grad_enabled: bool,
    ) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if vocab_tile_size <= 0:
            raise ValueError(f"vocab_tile_size must be positive, got {vocab_tile_size}")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        if z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be >= 0, got {z_loss_weight}")
        if reduction not in ("mean", "sum"):
            raise ValueError(f"Unsupported reduction {reduction!r}; expected 'mean' or 'sum'")
        if backend not in ("auto", "triton", "pytorch"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'triton', or 'pytorch'")

        n_total, d_in = int(hidden_2d.shape[0]), int(hidden_2d.shape[1])
        vocab_size = int(weight.shape[0])
        if weight.ndim != 2 or int(weight.shape[1]) != d_in:
            raise ValueError(f"weight shape {tuple(weight.shape)} incompatible with hidden dim {d_in}")
        if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != vocab_size):
            raise ValueError(f"bias shape {tuple(bias.shape)} incompatible with vocab {vocab_size}")
        if targets_1d.ndim != 1 or int(targets_1d.shape[0]) != n_total:
            raise ValueError(f"targets shape {tuple(targets_1d.shape)} incompatible with hidden rows {n_total}")

        use_triton = bool(
            backend != "pytorch"
            and _TRITON_AVAILABLE
            and hidden_2d.is_cuda
            and hidden_2d.dtype != torch.float64
        )
        if backend == "triton" and not use_triton:
            raise RuntimeError(
                f"backend='triton' requested for chunked CE, but unavailable/unsupported "
                f"(triton={_TRITON_AVAILABLE}, cuda={hidden_2d.is_cuda}, dtype={hidden_2d.dtype})"
            )

        acc_dtype = torch.float64 if (hidden_2d.dtype == torch.float64 and not use_triton) else torch.float32
        valid_mask = targets_1d != int(ignore_index)
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        n_valid = int(valid_indices.numel())

        need_h = bool(grad_enabled and hidden_2d.requires_grad)
        need_w = bool(grad_enabled and weight.requires_grad)
        need_b = bool(grad_enabled and bias is not None and bias.requires_grad)
        compute_grad = need_h or need_w or need_b

        if n_valid == 0:
            zero_h = torch.zeros_like(hidden_2d) if need_h else torch.empty(0, device=hidden_2d.device)
            zero_w = torch.zeros_like(weight) if need_w else torch.empty(0, device=weight.device)
            zero_b = torch.zeros_like(bias) if (need_b and bias is not None) else torch.empty(0, device=weight.device)
            ctx.save_for_backward(zero_h, zero_w, zero_b)
            ctx.grad_flags = (need_h, need_w, need_b)
            return torch.zeros((), dtype=acc_dtype, device=hidden_2d.device)

        valid_targets = targets_1d.index_select(0, valid_indices)
        if int(valid_targets.min().item()) < 0 or int(valid_targets.max().item()) >= vocab_size:
            raise ValueError(f"target id out of vocab range [0, {vocab_size})")

        inv_denom = (1.0 / float(n_valid)) if reduction == "mean" else 1.0

        grad_h_acc = torch.zeros_like(hidden_2d, dtype=acc_dtype) if need_h else None
        grad_w_acc = torch.zeros_like(weight, dtype=acc_dtype) if need_w else None
        grad_b_acc = torch.zeros_like(bias, dtype=acc_dtype) if (need_b and bias is not None) else None
        total_loss = torch.zeros((), dtype=acc_dtype, device=hidden_2d.device)

        # Single reusable (C_max, V) chunk scratch buffer -> ZERO (N, V) allocation!
        c_max = min(n_valid, int(chunk_size))
        scratch_logits = torch.empty((c_max, vocab_size), dtype=acc_dtype, device=hidden_2d.device)
        row_losses = torch.empty((c_max,), dtype=acc_dtype, device=hidden_2d.device)
        block_v_triton = max(128, min(4096, 1 << (min(vocab_tile_size, vocab_size) - 1).bit_length()))

        with torch.amp.autocast(device_type=hidden_2d.device.type, enabled=False):
            w_f = weight.detach().to(dtype=acc_dtype)
            b_f = bias.detach().to(dtype=acc_dtype) if bias is not None else None

            for start in range(0, n_valid, c_max):
                end = min(n_valid, start + c_max)
                c_cur = end - start
                idx_c = valid_indices[start:end]
                h_c = hidden_2d.detach().index_select(0, idx_c).to(dtype=acc_dtype)
                y_c = targets_1d.index_select(0, idx_c).contiguous()

                # Project chunk logits directly into reusable scratch buffer
                buf_c = scratch_logits[:c_cur]
                torch.mm(h_c, w_f.t(), out=buf_c)
                if b_f is not None:
                    buf_c.add_(b_f.unsqueeze(0))

                if use_triton:
                    loss_c = row_losses[:c_cur]
                    _triton_liger_online_ce_inplace_kernel[(c_cur,)](
                        buf_c,
                        y_c,
                        loss_c,
                        buf_c.stride(0),
                        vocab_size,
                        float(1.0 / float(vocab_size)),
                        float(inv_denom),
                        float(label_smoothing),
                        float(z_loss_weight),
                        HAS_Z_LOSS=(z_loss_weight > 0.0),
                        COMPUTE_GRAD=compute_grad,
                        BLOCK_V=block_v_triton,
                    )
                    total_loss = total_loss + loss_c.sum()
                else:
                    loss_c = _streaming_online_ce_inplace_pytorch(
                        buf_c,
                        y_c,
                        vocab_tile_size=vocab_tile_size,
                        inv_denom=inv_denom,
                        label_smoothing=label_smoothing,
                        z_loss_weight=z_loss_weight,
                        compute_grad=compute_grad,
                    )
                    total_loss = total_loss + loss_c.sum()

                # buf_c now holds exact dlogits IN-PLACE — accumulate grads immediately!
                if need_h and grad_h_acc is not None:
                    grad_h_acc.index_copy_(0, idx_c, torch.mm(buf_c, w_f))
                if need_w and grad_w_acc is not None:
                    grad_w_acc.addmm_(buf_c.t(), h_c)
                if need_b and grad_b_acc is not None:
                    grad_b_acc.add_(buf_c.sum(dim=0))

        if reduction == "mean":
            total_loss = total_loss / float(n_valid)

        saved_h = grad_h_acc.to(dtype=hidden_2d.dtype) if grad_h_acc is not None else torch.empty(0, device=hidden_2d.device)
        saved_w = grad_w_acc.to(dtype=weight.dtype) if grad_w_acc is not None else torch.empty(0, device=weight.device)
        saved_b = (
            grad_b_acc.to(dtype=bias.dtype)
            if (grad_b_acc is not None and bias is not None)
            else torch.empty(0, device=weight.device)
        )
        ctx.save_for_backward(saved_h, saved_w, saved_b)
        ctx.grad_flags = (need_h, need_w, need_b)
        return total_loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        saved_h, saved_w, saved_b = ctx.saved_tensors
        need_h, need_w, need_b = ctx.grad_flags
        g_h = saved_h * grad_output.to(dtype=saved_h.dtype) if need_h else None
        g_w = saved_w * grad_output.to(dtype=saved_w.dtype) if need_w else None
        g_b = saved_b * grad_output.to(dtype=saved_b.dtype) if need_b else None
        return g_h, g_w, g_b, None, None, None, None, None, None, None, None, None


def triton_chunked_vocab_ce(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = 128,
    vocab_tile_size: int = 4096,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss_weight: float = 0.0,
    reduction: str = "mean",
    shift_labels: bool = False,
    backend: str = "auto",
) -> torch.Tensor:
    """Liger-style fused online-logsumexp + in-place `dlogits` chunked CE for 248,320-vocab training."""
    if shift_labels:
        if hidden.ndim != 3 or targets.ndim != 2:
            raise ValueError("shift_labels=True requires 3D hidden (B, T, D) and 2D targets (B, T)")
        hidden_use = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        targets_use = targets[:, 1:].reshape(-1)
    else:
        if hidden.ndim == 3:
            hidden_use = hidden.reshape(-1, hidden.shape[-1])
            targets_use = targets.reshape(-1)
        elif hidden.ndim == 2:
            hidden_use = hidden
            targets_use = targets.reshape(-1)
        else:
            raise ValueError(f"Expected 2D or 3D hidden tensor, got shape {tuple(hidden.shape)}")

    return _TritonLigerChunkedCEFn.apply(
        hidden_use,
        lm_head_weight,
        lm_head_bias,
        targets_use.to(dtype=torch.long),
        int(chunk_size),
        int(vocab_tile_size),
        int(ignore_index),
        float(label_smoothing),
        float(z_loss_weight),
        str(reduction),
        str(backend),
        bool(torch.is_grad_enabled()),
    )


class TritonChunkedVocabCrossEntropy(nn.Module):
    """Drop-in `nn.Module` wrapper for Liger-style fused 248,320-vocab chunked cross-entropy."""

    def __init__(
        self,
        *,
        chunk_size: int = 128,
        vocab_tile_size: int = 4096,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        z_loss_weight: float = 0.0,
        reduction: str = "mean",
        shift_labels: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if int(chunk_size) <= 0:
            raise ValueError("chunk_size must be positive")
        if int(vocab_tile_size) <= 0:
            raise ValueError("vocab_tile_size must be positive")
        self.chunk_size = int(chunk_size)
        self.vocab_tile_size = int(vocab_tile_size)
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        self.z_loss_weight = float(z_loss_weight)
        self.reduction = str(reduction)
        self.shift_labels = bool(shift_labels)
        self.backend = str(backend)

    def forward(
        self,
        hidden: torch.Tensor,
        lm_head: nn.Linear | torch.Tensor,
        targets: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(lm_head, nn.Linear):
            w, b = lm_head.weight, lm_head.bias
        else:
            w, b = lm_head, bias
        return triton_chunked_vocab_ce(
            hidden,
            w,
            targets,
            lm_head_bias=b,
            chunk_size=self.chunk_size,
            vocab_tile_size=self.vocab_tile_size,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            z_loss_weight=self.z_loss_weight,
            reduction=self.reduction,
            shift_labels=self.shift_labels,
            backend=self.backend,
        )


def estimate_liger_ce_memory(
    *,
    batch_size: int = 12,
    seq_len: int = 512,
    vocab_size: int = 248_320,
    chunk_size: int = 128,
    bytes_per_float: int = 4,
) -> dict[str, Any]:
    """Analytical peak logit scratch comparison: dense PyTorch CE vs in-place Liger chunked CE."""
    n_tok = max(1, int(batch_size) * int(seq_len))
    c_eff = max(1, min(n_tok, int(chunk_size)))
    # Dense PyTorch CE holds full (N, V) logits + (N, V) grad_logits; Liger holds ONE in-place (C, V) scratch!
    dense_bytes = 2 * n_tok * int(vocab_size) * int(bytes_per_float)
    liger_bytes = c_eff * int(vocab_size) * int(bytes_per_float)
    return {
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "vocab_size": int(vocab_size),
        "chunk_size": c_eff,
        "dense_logit_peak_mib": round(dense_bytes / (1024.0 ** 2), 2),
        "liger_single_scratch_mib": round(liger_bytes / (1024.0 ** 2), 2),
        "vram_reduction_x": round(dense_bytes / max(1, liger_bytes), 2),
        "backward_lm_head_recomputes": 0,
    }


# =============================================================================
# 4. Kernel 3 Public API: Fused `RMSNorm -> Blocked-FWHT -> SO(8)` Autograd
# =============================================================================


def _fwht_orthonormal_exact(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal Walsh-Hadamard transform along trailing power-of-2 dim (preserves fp32/fp64)."""
    n = int(x.shape[-1])
    if n <= 1:
        return x
    if (n & (n - 1)) != 0:
        raise ValueError(f"FWHT block size must be a power of 2, got {n}")
    y = x
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h *= 2
    return y * (1.0 / math.sqrt(float(n)))


def _blocked_signed_fwht_exact(
    x_pad: torch.Tensor,
    *,
    block_h: int,
    signs: torch.Tensor | None = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact orthogonal blocked signed FWHT matching `e8_lattice_compressor._blocked_fwht` in fp32 or fp64."""
    b_rows, n_pad = int(x_pad.shape[0]), int(x_pad.shape[1])
    s = signs.to(device=x_pad.device, dtype=x_pad.dtype) if signs is not None else None
    if not inverse:
        y = x_pad * s.unsqueeze(0) if s is not None else x_pad
        y = _fwht_orthonormal_exact(y.view(b_rows, n_pad // block_h, block_h)).reshape(b_rows, n_pad)
        return y
    y = _fwht_orthonormal_exact(x_pad.view(b_rows, n_pad // block_h, block_h)).reshape(b_rows, n_pad)
    if s is not None:
        y = y * s.unsqueeze(0)
    return y


def _resolve_fwht_block_and_pad(n_cols: int, fwht_block_size: int | None, padded_in_features: int | None) -> tuple[int, int]:
    """Resolve power-of-2 `block_h` (>= 8) and padded width `n_pad` (>= n_cols, multiple of block_h)."""
    if fwht_block_size is not None:
        bh = int(fwht_block_size)
        if bh < 8 or (bh & (bh - 1)) != 0:
            raise ValueError(f"fwht_block_size must be a power of 2 >= 8, got {bh}")
    else:
        bh = 8
        for cand in (256, 128, 64, 32, 16, 8):
            if n_cols >= cand and (n_cols % cand == 0):
                bh = cand
                break
        else:
            bh = 64 if n_cols >= 64 else 8
    n_pad = int(padded_in_features) if padded_in_features is not None else ((n_cols + bh - 1) // bh) * bh
    if n_pad < n_cols or (n_pad % bh) != 0 or (n_pad % 8) != 0:
        raise ValueError(f"Invalid padded_in_features={n_pad} for n_cols={n_cols}, fwht_block_size={bh}")
    return bh, n_pad


class _FusedRMSNormFWHTSO8Function(torch.autograd.Function):
    """Differentiable single-pass SRAM `RMSNorm -> Precond -> Blocked-FWHT -> SO(8)` autograd op."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_2d: torch.Tensor,
        norm_weight: torch.Tensor | None,
        col_inv_scale: torch.Tensor | None,
        signs: torch.Tensor | None,
        so8_q: torch.Tensor | None,
        eps: float,
        apply_rmsnorm: bool,
        use_hadamard: bool,
        fwht_block_size: int,
        n_pad: int,
        backend: str,
    ) -> torch.Tensor:
        b_rows, n_cols = int(x_2d.shape[0]), int(x_2d.shape[1])
        dev = x_2d.device
        out_dtype = x_2d.dtype
        work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        n_blocks = n_pad // fwht_block_size

        want_triton = bool(
            backend != "pytorch"
            and is_triton_rmsnorm_fwht_so8_eligible(x_2d, fwht_block_size=fwht_block_size)
        )
        if backend == "triton" and not want_triton:
            raise RuntimeError(
                "backend='triton' requested for triton_rmsnorm_fwht_so8, but CUDA+Triton or block constraints are unmet"
            )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if want_triton:
                xc = x_2d.contiguous()
                out_f32 = torch.empty((b_rows, n_pad), dtype=torch.float32, device=dev)
                rstd = torch.empty((b_rows,), dtype=torch.float32, device=dev) if apply_rmsnorm else out_f32
                dummy = xc
                gamma_c = norm_weight.contiguous() if norm_weight is not None else dummy
                col_c = col_inv_scale.contiguous() if col_inv_scale is not None else dummy
                signs_c = signs.contiguous() if (use_hadamard and signs is not None) else dummy
                so8_c = so8_q.contiguous().to(torch.float32) if so8_q is not None else dummy
                log2_b = int(round(math.log2(fwht_block_size)))
                _triton_rmsnorm_fwht_so8_fwd_kernel[(b_rows,)](
                    xc,
                    gamma_c,
                    col_c,
                    signs_c,
                    so8_c,
                    out_f32,
                    rstd,
                    n_cols,
                    n_blocks,
                    1.0 / float(max(1, n_cols)),
                    float(eps),
                    xc.stride(0),
                    out_f32.stride(0),
                    DO_RMSNORM=bool(apply_rmsnorm),
                    HAS_GAMMA=norm_weight is not None,
                    HAS_COL_INV=col_inv_scale is not None,
                    HAS_SIGNS=bool(use_hadamard and signs is not None),
                    HAS_SO8=so8_q is not None,
                    DO_FWHT=bool(use_hadamard),
                    N_BLK_ONE=(n_blocks == 1),
                    BLOCK_H=fwht_block_size,
                    LOG2_B=log2_b,
                    INV_SQRT_B=1.0 / math.sqrt(float(fwht_block_size)),
                    num_warps=4,
                )
                rstd_saved = rstd if apply_rmsnorm else None
                out = out_f32.to(dtype=out_dtype)
            else:
                xf = x_2d.to(work_dtype)
                if apply_rmsnorm:
                    rstd_saved = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=False) + float(eps))
                    v = xf * rstd_saved.unsqueeze(-1)
                else:
                    rstd_saved = None
                    v = xf
                if norm_weight is not None:
                    v = v * norm_weight.to(device=dev, dtype=work_dtype).unsqueeze(0)
                if col_inv_scale is not None:
                    v = v * col_inv_scale.to(device=dev, dtype=work_dtype).unsqueeze(0)
                if n_pad > n_cols:
                    v = F.pad(v, (0, n_pad - n_cols), value=0.0)
                if use_hadamard:
                    v = _blocked_signed_fwht_exact(v, block_h=fwht_block_size, signs=signs, inverse=False)
                if so8_q is not None:
                    q8 = so8_q.to(device=dev, dtype=work_dtype)
                    v = (v.view(b_rows, n_pad // 8, 8) @ q8).reshape(b_rows, n_pad)
                out = v.to(dtype=out_dtype)

        ctx.save_for_backward(x_2d, norm_weight, col_inv_scale, signs, so8_q, rstd_saved)
        ctx.eps = float(eps)
        ctx.apply_rmsnorm = bool(apply_rmsnorm)
        ctx.use_hadamard = bool(use_hadamard)
        ctx.fwht_block_size = int(fwht_block_size)
        ctx.n_pad = int(n_pad)
        ctx.n_cols = int(n_cols)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        x_2d, norm_weight, col_inv_scale, signs, so8_q, rstd_saved = ctx.saved_tensors
        need_x, need_gamma, need_col, _, need_so8 = ctx.needs_input_grad[:5]
        b_rows = int(x_2d.shape[0])
        n_cols = int(ctx.n_cols)
        n_pad = int(ctx.n_pad)
        block_h = int(ctx.fwht_block_size)
        dev = x_2d.device
        work_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32

        grad_x = None
        grad_gamma = None
        grad_col = None
        grad_so8 = None

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            gy = grad_out.to(work_dtype)
            xf = x_2d.to(work_dtype)
            rstd_col = rstd_saved.to(work_dtype).unsqueeze(-1) if rstd_saved is not None else None
            x_hat = xf * rstd_col if (ctx.apply_rmsnorm and rstd_col is not None) else xf

            # 1. Adjoint of SO(8) rotation `y = x_fwht_8 @ so8_q`
            if so8_q is not None:
                q8 = so8_q.to(device=dev, dtype=work_dtype)
                gy_8 = gy.view(b_rows, n_pad // 8, 8)
                if need_so8:
                    # Recompute pre-SO(8) x_fwht in work_dtype (exact even for arbitrary non-orthogonal matrices!)
                    v_pre = x_hat
                    if norm_weight is not None:
                        v_pre = v_pre * norm_weight.to(device=dev, dtype=work_dtype).unsqueeze(0)
                    if col_inv_scale is not None:
                        v_pre = v_pre * col_inv_scale.to(device=dev, dtype=work_dtype).unsqueeze(0)
                    if n_pad > n_cols:
                        v_pre = F.pad(v_pre, (0, n_pad - n_cols), value=0.0)
                    if ctx.use_hadamard:
                        v_pre = _blocked_signed_fwht_exact(v_pre, block_h=block_h, signs=signs, inverse=False)
                    x_fwht_8 = v_pre.view(b_rows, n_pad // 8, 8)
                    grad_so8 = torch.einsum("bvd,bve->de", x_fwht_8, gy_8).to(dtype=so8_q.dtype)
                g_fwht = (gy_8 @ q8.t()).reshape(b_rows, n_pad)
            else:
                g_fwht = gy

            # 2. Adjoint of Blocked Signed FWHT (`inverse=True` is exact transpose!)
            if ctx.use_hadamard:
                g_pad = _blocked_signed_fwht_exact(g_fwht, block_h=block_h, signs=signs, inverse=True)
            else:
                g_pad = g_fwht
            g_pre = g_pad[:, :n_cols]

            # 3. Adjoint of diagonal Hessian preconditioner `col_inv_scale`
            if col_inv_scale is not None:
                c_f = col_inv_scale.to(device=dev, dtype=work_dtype)
                if need_col:
                    x_after_gamma = (
                        x_hat * norm_weight.to(device=dev, dtype=work_dtype).unsqueeze(0)
                        if norm_weight is not None
                        else x_hat
                    )
                    grad_col = (g_pre * x_after_gamma).sum(dim=0).to(dtype=col_inv_scale.dtype)
                g_norm = g_pre * c_f.unsqueeze(0)
            else:
                g_norm = g_pre

            # 4. Adjoint of RMSNorm gamma & normalization
            if norm_weight is not None and need_gamma:
                grad_gamma = (g_norm * x_hat).sum(dim=0).to(dtype=norm_weight.dtype)

            if need_x:
                u = (
                    g_norm * norm_weight.to(device=dev, dtype=work_dtype).unsqueeze(0)
                    if norm_weight is not None
                    else g_norm
                )
                if ctx.apply_rmsnorm and rstd_col is not None:
                    dot = (u * x_hat).mean(dim=-1, keepdim=True)
                    gx_f = rstd_col * (u - x_hat * dot)
                else:
                    gx_f = u
                grad_x = gx_f.to(dtype=x_2d.dtype)

        return (grad_x, grad_gamma, grad_col, None, grad_so8, None, None, None, None, None, None)


def triton_rmsnorm_fwht_so8(
    x: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    apply_rmsnorm: bool = True,
    col_inv_scale: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    use_hadamard: bool = True,
    fwht_block_size: int | None = None,
    padded_in_features: int | None = None,
    so8_q: torch.Tensor | None = None,
    backend: str = "auto",
) -> torch.Tensor:
    """Single-pass SRAM fused `RMSNorm -> Precond -> Blocked-FWHT -> SO(8)` with exact autograd!

    Eliminates 2 intermediate `(B, N)` HBM read/write round-trips per layer (`3x` lower token traffic)
    while preserving exact `< 1e-12` (fp64) / `< 1e-5` (fp32) forward & backward parity.
    """
    if backend not in ("auto", "triton", "pytorch"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'triton', or 'pytorch'")
    if x.ndim < 1:
        raise ValueError(f"Expected x with ndim >= 1, got shape {tuple(x.shape)}")
    squeeze_1d = x.ndim == 1
    orig_prefix = x.shape[:-1]
    n_cols = int(x.shape[-1])
    x_2d = x.reshape(-1, n_cols)
    block_h, n_pad = _resolve_fwht_block_and_pad(n_cols, fwht_block_size, padded_in_features)
    if norm_weight is not None and norm_weight.shape != (n_cols,):
        raise ValueError(f"norm_weight shape {tuple(norm_weight.shape)} != ({n_cols},)")
    if col_inv_scale is not None and col_inv_scale.shape != (n_cols,):
        raise ValueError(f"col_inv_scale shape {tuple(col_inv_scale.shape)} != ({n_cols},)")
    if signs is not None and signs.shape != (n_pad,):
        raise ValueError(f"signs shape {tuple(signs.shape)} != ({n_pad},)")
    if so8_q is not None and so8_q.shape != (8, 8):
        raise ValueError(f"so8_q shape {tuple(so8_q.shape)} != (8, 8)")

    out_2d = _FusedRMSNormFWHTSO8Function.apply(
        x_2d,
        norm_weight,
        col_inv_scale,
        signs,
        so8_q,
        float(eps),
        bool(apply_rmsnorm),
        bool(use_hadamard),
        int(block_h),
        int(n_pad),
        str(backend),
    )
    if squeeze_1d:
        return out_2d.squeeze(0)
    return out_2d.reshape(*orig_prefix, n_pad)


class TritonFusedRMSNormFWHTSO8(nn.Module):
    """Drop-in trainable `RMSNorm + Blocked-FWHT + SO(8)` Cayley preprocessor (step-0 `R_8 == I_8`)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        eps: float = 1e-6,
        use_hadamard: bool = True,
        hadamard_seed: int = 2026,
        fwht_block_size: int | None = None,
        use_local_so8: bool = True,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        from .e8_lattice_compressor import _fwht_sign_vector  # noqa: PLC0415

        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.use_hadamard = bool(use_hadamard)
        self.backend = str(backend)
        self.fwht_block_size, self.padded_in_features = _resolve_fwht_block_and_pad(
            self.hidden_size, fwht_block_size, None
        )
        self.weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        if self.use_hadamard:
            self.register_buffer(
                "signs",
                _fwht_sign_vector(self.padded_in_features, seed=int(hadamard_seed), device=torch.device("cpu")),
            )
        else:
            self.signs = None
        if use_local_so8:
            self.so8_raw: nn.Parameter | None = nn.Parameter(torch.zeros((8, 8), dtype=torch.float32))
        else:
            self.register_parameter("so8_raw", None)

    def local_so8_matrix(self) -> torch.Tensor:
        dev = self.weight.device
        eye8 = torch.eye(8, dtype=torch.float32, device=dev)
        if self.so8_raw is None:
            return eye8
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s8 = 0.5 * (self.so8_raw.float() - self.so8_raw.float().T)
            return torch.linalg.solve(eye8 - s8, eye8 + s8)

    def forward(self, x: torch.Tensor, *, col_inv_scale: torch.Tensor | None = None) -> torch.Tensor:
        q8 = self.local_so8_matrix() if self.so8_raw is not None else None
        return triton_rmsnorm_fwht_so8(
            x,
            norm_weight=self.weight,
            eps=self.eps,
            apply_rmsnorm=True,
            col_inv_scale=col_inv_scale,
            signs=self.signs,
            use_hadamard=self.use_hadamard,
            fwht_block_size=self.fwht_block_size,
            padded_in_features=self.padded_in_features,
            so8_q=q8,
            backend=self.backend,
        )


# =============================================================================
# 5. Kernel 4 Public API: Zero-Dense-HBM `E8` Forward/Backward & Compressed Matmul
# =============================================================================


def _make_stage_only_e8_view(pkg: Any) -> Any:
    """Zero-copy `PackedE8Weight` view with only the raw packed `E8` stage (no FWHT/SO8/tower/dual)."""
    from .e8_lattice_compressor import PackedE8Weight  # noqa: PLC0415

    m_rows = int(pkg.orig_shape[0])
    n_pad = int(pkg.padded_in_features)
    return PackedE8Weight(
        mode=str(pkg.mode),
        orig_shape=(m_rows, n_pad),
        padded_in_features=n_pad,
        fwht_block_size=int(pkg.fwht_block_size),
        packed_codes=pkg.packed_codes,
        packed_trit_count=int(pkg.packed_trit_count),
        row_scales=pkg.row_scales,
        use_hadamard=False,
        hadamard_seed=int(pkg.hadamard_seed),
        shift_val=float(pkg.shift_val),
        tower_rank=0,
        u_tower_bf16=None,
        v_tower_bf16=None,
        col_scales_fp16=None,
        so8_rot_q=None,
        cubic_gamma=float(getattr(pkg, "cubic_gamma", 0.0) or 0.0),
        shell_radii=getattr(pkg, "shell_radii", None),
        dual_pkg=None,
    )


def _decode_e8_chunk_no_scale(
    pkg: Any,
    r0: int,
    r1: int,
    *,
    dev: torch.device,
    work_dtype: torch.dtype,
    cb_1bit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode ONLY rows `[r0:r1)` of `pkg` into `(r1 - r0, b_per_row, 8)` unscaled `E8` codewords (zero `(M, N)` HBM!)."""
    from .e8_lattice_compressor import (  # noqa: PLC0415
        _unpack_trits_base3_u8,
        _unpack_u16_to_u2_8,
        _voronoi_decode_e8,
        cubic_compand_forward,
    )

    m_rows = int(pkg.orig_shape[0])
    b_per_row = int(pkg.padded_in_features) // 8
    n_c = r1 - r0
    mode = str(pkg.mode)
    cubic_gamma = float(getattr(pkg, "cubic_gamma", 0.0) or 0.0)
    codes_dev = pkg.packed_codes.to(device=dev)

    if mode == "e8_2bit":
        c_slice = codes_dev.view(m_rows, b_per_row)[r0:r1].reshape(-1)
        k_mod = _unpack_u16_to_u2_8(c_slice).view(n_c, b_per_row, 8)
        ones = torch.ones((n_c,), device=dev, dtype=torch.float32)
        c_dec = _voronoi_decode_e8(k_mod, ones, modulus=4, shift_val=float(pkg.shift_val), cubic_gamma=0.0).to(work_dtype)
        if cubic_gamma != 0.0:
            c_dec = cubic_compand_forward(c_dec, cubic_gamma)
        return c_dec
    if mode == "e8_1p6bit":
        t0 = r0 * b_per_row * 8
        t1 = r1 * b_per_row * 8
        b_start = t0 // 5
        b_end = (t1 + 4) // 5
        off = t0 - b_start * 5
        trits_chunk = _unpack_trits_base3_u8(codes_dev[b_start:b_end], off + (t1 - t0))[off:]
        k_mod = trits_chunk.view(n_c, b_per_row, 8)
        ones = torch.ones((n_c,), device=dev, dtype=torch.float32)
        c_dec = _voronoi_decode_e8(k_mod, ones, modulus=3, shift_val=float(pkg.shift_val), cubic_gamma=0.0).to(work_dtype)
        if cubic_gamma != 0.0:
            c_dec = cubic_compand_forward(c_dec, cubic_gamma)
        return c_dec
    if mode == "e8_1bit":
        assert cb_1bit is not None
        c_slice = codes_dev.view(m_rows, b_per_row)[r0:r1].to(torch.long)
        return cb_1bit[c_slice]
    raise ValueError(f"Unsupported E8 mode {mode!r}")


def triton_e8_stage_fwd_zero_hbm(
    x_aligned_2d: torch.Tensor,
    pkg: Any,
    *,
    backend: str = "auto",
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Zero-`(M, N)`-HBM forward `y = x_aligned @ (diag(row_scales) * C_e8)^T` for one raw `E8` stage."""
    from .e8_lattice_compressor import ActivationWeightedE8Compressor, build_e8_shell_256_codebook  # noqa: PLC0415

    if backend not in ("auto", "triton", "pytorch"):
        raise ValueError(f"Unsupported backend {backend!r}")
    b_rows = int(x_aligned_2d.shape[0])
    m_rows = int(pkg.orig_shape[0])
    n_pad = int(pkg.padded_in_features)
    b_per_row = n_pad // 8
    dev = x_aligned_2d.device
    out_dtype = x_aligned_2d.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    use_triton = bool(backend != "pytorch" and is_triton_e8_bwd_eligible(x_aligned_2d, pkg))
    if backend == "triton" and not use_triton:
        raise RuntimeError("backend='triton' requested for triton_e8_stage_fwd_zero_hbm, but CUDA+Triton is unavailable")

    if use_triton:
        stage_view = _make_stage_only_e8_view(pkg)
        return ActivationWeightedE8Compressor.linear_forward(
            x_aligned_2d.contiguous(), stage_view, bias=None, backend="triton" if backend == "triton" else "auto"
        )

    # Zero-(M, N)-HBM chunked PyTorch exact path (preserves full fp64 precision when x is fp64!)
    x_v8 = x_aligned_2d.to(work_dtype).view(b_rows, b_per_row, 8)
    y_out = torch.empty((b_rows, m_rows), dtype=work_dtype, device=dev)
    scales = pkg.row_scales.to(device=dev, dtype=work_dtype)
    cb_1bit = (
        build_e8_shell_256_codebook(
            device=dev,
            dtype=work_dtype,
            shell_radii=getattr(pkg, "shell_radii", None),
            cubic_gamma=float(getattr(pkg, "cubic_gamma", 0.0) or 0.0),
        )
        if str(pkg.mode) == "e8_1bit"
        else None
    )
    step = max(1, int(chunk_rows))
    for r0 in range(0, m_rows, step):
        r1 = min(m_rows, r0 + step)
        c_blk = _decode_e8_chunk_no_scale(pkg, r0, r1, dev=dev, work_dtype=work_dtype, cb_1bit=cb_1bit)
        c_scaled = c_blk * scales[r0:r1].view(r1 - r0, 1, 1)
        y_out[:, r0:r1] = torch.einsum("bvd,cvd->bc", x_v8, c_scaled)
    return y_out.to(dtype=out_dtype)


def triton_e8_stage_bwd_zero_hbm(
    grad_y_2d: torch.Tensor,
    pkg: Any,
    *,
    backend: str = "auto",
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Zero-`(M, N)`-HBM transpose backward `grad_x_aligned = (grad_y * row_scales) @ C_e8` for one raw `E8` stage."""
    from .e8_lattice_compressor import build_e8_shell_256_codebook  # noqa: PLC0415

    if backend not in ("auto", "triton", "pytorch"):
        raise ValueError(f"Unsupported backend {backend!r}")
    b_rows = int(grad_y_2d.shape[0])
    m_rows = int(pkg.orig_shape[0])
    n_pad = int(pkg.padded_in_features)
    b_per_row = n_pad // 8
    dev = grad_y_2d.device
    out_dtype = grad_y_2d.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    mode = str(pkg.mode)
    cubic_gamma = float(getattr(pkg, "cubic_gamma", 0.0) or 0.0)

    use_triton = bool(backend != "pytorch" and is_triton_e8_bwd_eligible(grad_y_2d, pkg))
    if backend == "triton" and not use_triton:
        raise RuntimeError("backend='triton' requested for triton_e8_stage_bwd_zero_hbm, but CUDA+Triton is unavailable")

    scales = pkg.row_scales.to(device=dev, dtype=work_dtype)
    g_scaled = (grad_y_2d.to(work_dtype) * scales.unsqueeze(0)).contiguous()

    if use_triton:
        gx_aligned = torch.empty((b_rows, n_pad), dtype=torch.float32, device=dev)
        block_k8 = 16
        block_b = 16 if b_rows > 1 else 1
        grid = (triton.cdiv(b_per_row, block_k8), triton.cdiv(b_rows, block_b))
        has_cubic = cubic_gamma != 0.0

        if mode == "e8_2bit":
            codes_2d = pkg.packed_codes.contiguous().view(m_rows, b_per_row)
            _triton_e8_2bit_transpose_gemv_bwd_kernel[grid](
                codes_2d,
                g_scaled,
                gx_aligned,
                b_rows,
                m_rows,
                b_per_row,
                n_pad,
                float(pkg.shift_val),
                cubic_gamma,
                codes_2d.stride(0),
                g_scaled.stride(0),
                gx_aligned.stride(0),
                BLOCK_K8=block_k8,
                BLOCK_B=block_b,
                HAS_CUBIC=has_cubic,
                num_warps=4,
            )
            return gx_aligned.to(dtype=out_dtype)
        if mode == "e8_1p6bit":
            codes_flat = pkg.packed_codes.contiguous().reshape(-1)
            _triton_e8_1p6bit_transpose_gemv_bwd_kernel[grid](
                codes_flat,
                g_scaled,
                gx_aligned,
                b_rows,
                m_rows,
                b_per_row,
                n_pad,
                float(pkg.shift_val),
                cubic_gamma,
                g_scaled.stride(0),
                gx_aligned.stride(0),
                BLOCK_K8=block_k8,
                BLOCK_B=block_b,
                HAS_CUBIC=has_cubic,
                num_warps=4,
            )
            return gx_aligned.to(dtype=out_dtype)
        if mode == "e8_1bit":
            codes_2d = pkg.packed_codes.contiguous().view(m_rows, b_per_row)
            cb_eff = build_e8_shell_256_codebook(
                device=dev,
                dtype=torch.float32,
                shell_radii=getattr(pkg, "shell_radii", None),
                cubic_gamma=cubic_gamma,
            ).contiguous()
            _triton_e8_1bit_transpose_gemv_bwd_kernel[grid](
                codes_2d,
                cb_eff,
                g_scaled,
                gx_aligned,
                b_rows,
                m_rows,
                b_per_row,
                n_pad,
                codes_2d.stride(0),
                g_scaled.stride(0),
                gx_aligned.stride(0),
                BLOCK_K8=block_k8,
                BLOCK_B=block_b,
                num_warps=4,
            )
            return gx_aligned.to(dtype=out_dtype)
        raise ValueError(f"Unsupported E8 mode {mode!r}")

    # Zero-(M, N)-HBM chunked PyTorch exact transpose reduction (never materializes full (M, N)!)
    gx_v8 = torch.zeros((b_rows, b_per_row, 8), dtype=work_dtype, device=dev)
    cb_1bit = (
        build_e8_shell_256_codebook(
            device=dev,
            dtype=work_dtype,
            shell_radii=getattr(pkg, "shell_radii", None),
            cubic_gamma=cubic_gamma,
        )
        if mode == "e8_1bit"
        else None
    )
    step = max(1, int(chunk_rows))
    for r0 in range(0, m_rows, step):
        r1 = min(m_rows, r0 + step)
        c_blk = _decode_e8_chunk_no_scale(pkg, r0, r1, dev=dev, work_dtype=work_dtype, cb_1bit=cb_1bit)
        gx_v8 = gx_v8 + torch.einsum("bc,cvd->bvd", g_scaled[:, r0:r1], c_blk)
    return gx_v8.reshape(b_rows, n_pad).to(dtype=out_dtype)


def triton_e8_transpose_gemv_bwd(
    grad_y: torch.Tensor,
    pkg: Any,
    *,
    include_tower: bool = True,
    backend: str = "auto",
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Zero-dense-HBM transpose backward `grad_x = grad_y @ W_e8` directly from `PackedE8Weight`!

    Tiles across contiguous `N//8` bytes, pre-scales `row_scales[m] * grad_y[b, m]` before summing,
    and applies inverse `SO(8)` (`Q^T`) + inverse Blocked-FWHT + `1 / col_scales` ONCE at the end.
    Allocates ZERO `(M, N)` dense BF16/FP32 weight tensors in HBM!
    """
    from .e8_lattice_compressor import _fwht_sign_vector  # noqa: PLC0415

    m_rows, n_cols = int(pkg.orig_shape[0]), int(pkg.orig_shape[1])
    n_pad = int(pkg.padded_in_features)
    b_per_row = n_pad // 8
    squeeze_1d = grad_y.ndim == 1
    if int(grad_y.shape[-1]) != m_rows:
        raise ValueError(f"grad_y last dim {grad_y.shape[-1]} != E8 weight out_features {m_rows}")
    orig_prefix = grad_y.shape[:-1]
    out_dtype = grad_y.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    dev = grad_y.device
    gy_2d = grad_y.reshape(-1, m_rows)
    b_rows = int(gy_2d.shape[0])

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        gy_w = gy_2d.to(work_dtype)
        # 1. Primary E8 stage backward + inverse SO(8) ONCE
        gx_aligned = triton_e8_stage_bwd_zero_hbm(gy_w, pkg, backend=backend, chunk_rows=chunk_rows)
        so8_q = getattr(pkg, "so8_rot_q", None)
        if so8_q is not None:
            q_t = so8_q.to(device=dev, dtype=work_dtype).t()
            gx_rot = (gx_aligned.view(b_rows, b_per_row, 8) @ q_t).reshape(b_rows, n_pad)
        else:
            gx_rot = gx_aligned

        # 2. Optional Golden-Angle Dual-Lattice residual stage backward
        dual_pkg = getattr(pkg, "dual_pkg", None)
        if dual_pkg is not None:
            gx_dual = triton_e8_stage_bwd_zero_hbm(gy_w, dual_pkg, backend=backend, chunk_rows=chunk_rows)
            dual_q = getattr(dual_pkg, "so8_rot_q", None)
            if dual_q is not None:
                gx_dual = (
                    gx_dual.view(b_rows, b_per_row, 8) @ dual_q.to(device=dev, dtype=work_dtype).t()
                ).reshape(b_rows, n_pad)
            gx_rot = gx_rot + gx_dual

        # 3. Inverse Blocked Signed FWHT ONCE at the end
        if pkg.use_hadamard:
            signs = _fwht_sign_vector(n_pad, seed=int(pkg.hadamard_seed), device=dev)
            gx_pad = _blocked_signed_fwht_exact(
                gx_rot, block_h=int(pkg.fwht_block_size), signs=signs, inverse=True
            )
        else:
            gx_pad = gx_rot

        # 4. Slice & diagonal Hessian preconditioner `1 / col_scales_fp16`
        gx = gx_pad[:, :n_cols]
        if pkg.col_scales_fp16 is not None:
            gx = gx / pkg.col_scales_fp16.to(device=dev, dtype=work_dtype).unsqueeze(0).clamp_min(1e-6)

        # 5. Optional frozen BF16 residual tower contribution `grad_y @ (U @ V) = (grad_y @ U) @ V`
        if include_tower and pkg.u_tower_bf16 is not None and pkg.v_tower_bf16 is not None:
            u_f = pkg.u_tower_bf16.to(device=dev, dtype=work_dtype)
            v_f = pkg.v_tower_bf16.to(device=dev, dtype=work_dtype)
            gx = gx + (gy_w @ u_f) @ v_f

    if squeeze_1d:
        return gx.squeeze(0).to(dtype=out_dtype)
    return gx.reshape(*orig_prefix, n_cols).to(dtype=out_dtype)


class _TritonE8RawStageFunction(torch.autograd.Function):
    """Pure zero-`(M, N)`-HBM autograd op for ONE frozen packed `E8` stage (`x_aligned -> y_stage`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_aligned_2d: torch.Tensor,
        pkg: Any,
        backend: str,
    ) -> torch.Tensor:
        ctx.pkg = pkg
        ctx.backend = str(backend)
        with torch.amp.autocast(device_type=x_aligned_2d.device.type, enabled=False):
            return triton_e8_stage_fwd_zero_hbm(x_aligned_2d, pkg, backend=str(backend))

    @staticmethod
    def backward(ctx: Any, grad_y_2d: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        if not ctx.needs_input_grad[0]:
            return (None, None, None)
        with torch.amp.autocast(device_type=grad_y_2d.device.type, enabled=False):
            gx_aligned = triton_e8_stage_bwd_zero_hbm(grad_y_2d, ctx.pkg, backend=ctx.backend)
        return (gx_aligned, None, None)


def triton_e8_compressed_matmul(
    x: torch.Tensor,
    pkg: Any,
    *,
    bias: torch.Tensor | None = None,
    include_tower: bool = True,
    so8_adapt_q: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    apply_rmsnorm: bool = False,
    rms_eps: float = 1e-6,
    backend: str = "auto",
) -> torch.Tensor:
    """Full differentiable zero-`(M, N)`-HBM `E8` linear forward + backward combining all Sprint 4 kernels!

    Forward:  single-pass `triton_rmsnorm_fwht_so8` -> zero-HBM `E8` stage (+ optional dual & tower).
    Backward: zero-HBM `triton_e8_stage_bwd_zero_hbm` -> exact gradients for `x`, `norm_weight`,
              `so8_adapt_q`, and `bias` with ZERO `(M, N)` dense BF16/FP32 weight allocations!
    """
    from .e8_lattice_compressor import _fwht_sign_vector  # noqa: PLC0415

    m_rows, n_cols = int(pkg.orig_shape[0]), int(pkg.orig_shape[1])
    n_pad = int(pkg.padded_in_features)
    squeeze_1d = x.ndim == 1
    if int(x.shape[-1]) != n_cols:
        raise ValueError(f"Activation last dim {x.shape[-1]} != E8 weight in_features {n_cols}")
    orig_prefix = x.shape[:-1]
    out_dtype = x.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    dev = x.device
    x_2d = x.reshape(-1, n_cols)
    b_rows = int(x_2d.shape[0])

    col_inv = (
        (1.0 / pkg.col_scales_fp16.to(device=dev, dtype=work_dtype).clamp_min(1e-6))
        if pkg.col_scales_fp16 is not None
        else None
    )
    signs = _fwht_sign_vector(n_pad, seed=int(pkg.hadamard_seed), device=dev) if pkg.use_hadamard else None
    pkg_q = getattr(pkg, "so8_rot_q", None)
    dual_pkg = getattr(pkg, "dual_pkg", None)

    # Fuse RMSNorm + Precond + Blocked-FWHT (+ combined SO(8) when single-stage!) in ONE SRAM pass!
    if dual_pkg is None:
        eff_q: torch.Tensor | None = None
        if so8_adapt_q is not None and pkg_q is not None:
            eff_q = so8_adapt_q.to(device=dev, dtype=work_dtype) @ pkg_q.to(device=dev, dtype=work_dtype)
        elif so8_adapt_q is not None:
            eff_q = so8_adapt_q.to(device=dev, dtype=work_dtype)
        elif pkg_q is not None:
            eff_q = pkg_q.to(device=dev, dtype=work_dtype)

        x_aligned = triton_rmsnorm_fwht_so8(
            x_2d,
            norm_weight=norm_weight,
            eps=rms_eps,
            apply_rmsnorm=apply_rmsnorm,
            col_inv_scale=col_inv,
            signs=signs,
            use_hadamard=bool(pkg.use_hadamard),
            fwht_block_size=int(pkg.fwht_block_size),
            padded_in_features=n_pad,
            so8_q=eff_q,
            backend=backend,
        )
        y = _TritonE8RawStageFunction.apply(x_aligned, pkg, str(backend))
    else:
        # Dual-lattice path: fuse RMSNorm + Precond + FWHT + trainable so8_adapt_q ONCE, then branch to L1 & L2
        x_rot = triton_rmsnorm_fwht_so8(
            x_2d,
            norm_weight=norm_weight,
            eps=rms_eps,
            apply_rmsnorm=apply_rmsnorm,
            col_inv_scale=col_inv,
            signs=signs,
            use_hadamard=bool(pkg.use_hadamard),
            fwht_block_size=int(pkg.fwht_block_size),
            padded_in_features=n_pad,
            so8_q=so8_adapt_q.to(device=dev, dtype=work_dtype) if so8_adapt_q is not None else None,
            backend=backend,
        )
        b_per_row = n_pad // 8
        if pkg_q is not None:
            x_a1 = (x_rot.view(b_rows, b_per_row, 8) @ pkg_q.to(device=dev, dtype=x_rot.dtype)).reshape(b_rows, n_pad)
        else:
            x_a1 = x_rot
        y = _TritonE8RawStageFunction.apply(x_a1, pkg, str(backend))
        dual_q = getattr(dual_pkg, "so8_rot_q", None)
        if dual_q is not None:
            x_a2 = (x_rot.view(b_rows, b_per_row, 8) @ dual_q.to(device=dev, dtype=x_rot.dtype)).reshape(b_rows, n_pad)
        else:
            x_a2 = x_rot
        y = y + _TritonE8RawStageFunction.apply(x_a2, dual_pkg, str(backend))

    # Optional frozen BF16 tower on (post-RMSNorm if enabled) x_2d
    if include_tower and pkg.u_tower_bf16 is not None and pkg.v_tower_bf16 is not None:
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xt = x_2d.to(work_dtype)
            if apply_rmsnorm:
                xt = xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + float(rms_eps))
            if norm_weight is not None:
                xt = xt * norm_weight.to(device=dev, dtype=work_dtype).unsqueeze(0)
            u_f = pkg.u_tower_bf16.to(device=dev, dtype=work_dtype)
            v_f = pkg.v_tower_bf16.to(device=dev, dtype=work_dtype)
            y = (y.to(work_dtype) + (xt @ v_f.t()) @ u_f.t()).to(dtype=out_dtype)

    if bias is not None:
        y = y + bias.to(device=dev, dtype=y.dtype).unsqueeze(0)

    if squeeze_1d:
        return y.squeeze(0).to(dtype=out_dtype)
    return y.reshape(*orig_prefix, m_rows).to(dtype=out_dtype)


# =============================================================================
# 6. Self-Verify & Benchmark CLI (`--verify-cpu` | `--bench-gpu`)
# =============================================================================


def run_triton_train_verification(
    *,
    device: str = "cpu",
    seq_len: int = 256,
    head_dim: int = 64,
    num_heads: int = 2,
    vocab_size: int = 4096,
    chunk_size: int = 64,
    ce_chunk_size: int = 64,
    backend: str = "auto",
) -> dict[str, Any]:
    """Verify exact numerical parity and speed of both Wave 5 Sprint 1 fused training kernels."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for --bench-gpu but torch.cuda.is_available() is False")

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(dev)

    torch.manual_seed(20265)
    # 1. Exact parity & speed: triton_exact_adjoint_wy_deltanet vs serial_deltanet_reference
    q0 = torch.randn(1, num_heads, seq_len, head_dim, device=dev)
    k0 = F.normalize(torch.randn(1, num_heads, seq_len, head_dim, device=dev), dim=-1)
    v0 = torch.randn(1, num_heads, seq_len, head_dim, device=dev)
    a0 = torch.empty(1, num_heads, seq_len, device=dev).uniform_(0.80, 0.99)
    b0 = torch.empty(1, num_heads, seq_len, device=dev).uniform_(0.05, 0.45)
    s0 = torch.randn(1, num_heads, head_dim, head_dim, device=dev) * 0.1
    go = torch.randn_like(q0)
    gs = torch.randn_like(s0)

    # Warmup
    _ = triton_exact_adjoint_wy_deltanet(q0, k0, v0, a0, b0, s0, chunk_size=chunk_size, backend=backend)
    _sync()

    # Timed serial reference (forward + backward)
    q_s, k_s, v_s, a_s, b_s, s_s = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)]
    t0 = time.perf_counter()
    o_ref, sf_ref = serial_deltanet_reference(q_s, k_s, v_s, a_s, b_s, s_s)
    ((o_ref * go).mean() + (sf_ref * gs).mean()).backward()
    _sync()
    serial_ms = (time.perf_counter() - t0) * 1000.0

    # Timed fused Compact-WY adjoint (forward + backward)
    q_w, k_w, v_w, a_w, b_w, s_w = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)]
    t1 = time.perf_counter()
    o_wy, sf_wy = triton_exact_adjoint_wy_deltanet(
        q_w, k_w, v_w, a_w, b_w, s_w, chunk_size=chunk_size, backend=backend
    )
    ((o_wy * go).mean() + (sf_wy * gs).mean()).backward()
    _sync()
    wy_ms = (time.perf_counter() - t1) * 1000.0

    dn_pairs = (
        (o_wy, o_ref),
        (sf_wy, sf_ref),
        (q_w.grad, q_s.grad),
        (k_w.grad, k_s.grad),
        (v_w.grad, v_s.grad),
        (a_w.grad, a_s.grad),
        (b_w.grad, b_s.grad),
        (s_w.grad, s_s.grad),
    )
    deltanet_max_err = max(float((a - b).abs().max().item()) for a, b in dn_pairs)
    deltanet_max_rel_err = max(
        float((a - b).abs().max().item()) / max(1e-12, float(b.abs().max().item())) for a, b in dn_pairs
    )

    # 2. Exact parity & memory: triton_chunked_vocab_ce vs dense F.cross_entropy
    h_ce = torch.randn(2, seq_len // 2, head_dim, device=dev)
    w_ce = torch.randn(vocab_size, head_dim, device=dev) * 0.05
    b_ce = torch.randn(vocab_size, device=dev) * 0.01
    y_ce = torch.randint(0, vocab_size, (2, seq_len // 2), device=dev)
    y_ce[:, :4] = -100

    h1, w1, b1 = [t.detach().clone().requires_grad_(True) for t in (h_ce, w_ce, b_ce)]
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    _sync()
    t2 = time.perf_counter()
    lg_ref = F.linear(h1[:, :-1, :].float(), w1.float(), b1.float())
    loss_ref = F.cross_entropy(lg_ref.reshape(-1, vocab_size), y_ce[:, 1:].reshape(-1), ignore_index=-100)
    loss_ref.backward()
    _sync()
    ce_ref_ms = (time.perf_counter() - t2) * 1000.0
    ce_ref_vram = round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2), 2) if is_cuda else None

    h2, w2, b2 = [t.detach().clone().requires_grad_(True) for t in (h_ce, w_ce, b_ce)]
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    _sync()
    t3 = time.perf_counter()
    loss_tr = triton_chunked_vocab_ce(
        h2,
        w2,
        y_ce,
        lm_head_bias=b2,
        chunk_size=ce_chunk_size,
        vocab_tile_size=1024,
        shift_labels=True,
        backend=backend,
    )
    loss_tr.backward()
    _sync()
    ce_tr_ms = (time.perf_counter() - t3) * 1000.0
    ce_tr_vram = round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2), 2) if is_cuda else None

    ce_max_err = max(
        abs(float(loss_tr.item()) - float(loss_ref.item())),
        float((h2.grad - h1.grad).abs().max().item()),
        float((w2.grad - w1.grad).abs().max().item()),
        float((b2.grad - b1.grad).abs().max().item()),
    )

    return {
        "device": str(dev),
        "backend": backend,
        "capabilities": detect_triton_train_capabilities(),
        "deltanet": {
            "seq_len": seq_len,
            "head_dim": head_dim,
            "num_heads": num_heads,
            "chunk_size": chunk_size,
            "serial_ms": round(serial_ms, 3),
            "wy_adjoint_ms": round(wy_ms, 3),
            "speedup_x": round(serial_ms / max(1e-6, wy_ms), 2),
            "max_fwd_bwd_err": deltanet_max_err,
            "max_rel_err": deltanet_max_rel_err,
            "parity_ok": deltanet_max_err < 1e-5 and deltanet_max_rel_err < 1e-5,
        },
        "chunked_vocab_ce": {
            "vocab_size": vocab_size,
            "ce_chunk_size": ce_chunk_size,
            "dense_ms": round(ce_ref_ms, 3),
            "liger_chunked_ms": round(ce_tr_ms, 3),
            "dense_peak_vram_mib": ce_ref_vram,
            "liger_peak_vram_mib": ce_tr_vram,
            "max_fwd_bwd_err": ce_max_err,
            "parity_ok": ce_max_err < 1e-4,
            "analytical_248k_budget": estimate_liger_ce_memory(
                batch_size=12, seq_len=512, vocab_size=248_320, chunk_size=128
            ),
        },
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HELIX Wave-5 Fused Blackwell Triton Training Kernels CLI")
    p.add_argument("--verify-cpu", action="store_true", help="Run GPU-free CPU parity & speedup verification")
    p.add_argument("--bench-gpu", action="store_true", help="Run live CUDA/Blackwell Triton 3.6.0 benchmark")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=2)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--ce-chunk-size", type=int, default=64)
    p.add_argument("--output", type=str, default="", help="Optional JSON output path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.bench_gpu:
        rep = run_triton_train_verification(
            device="cuda",
            seq_len=args.seq_len,
            head_dim=args.head_dim,
            num_heads=args.num_heads,
            vocab_size=args.vocab_size,
            chunk_size=args.chunk_size,
            ce_chunk_size=args.ce_chunk_size,
            backend="auto",
        )
    elif args.verify_cpu:
        rep = run_triton_train_verification(
            device="cpu",
            seq_len=args.seq_len,
            head_dim=args.head_dim,
            num_heads=args.num_heads,
            vocab_size=args.vocab_size,
            chunk_size=args.chunk_size,
            ce_chunk_size=args.ce_chunk_size,
            backend="pytorch",
        )
    else:
        rep = {
            "capabilities": detect_triton_train_capabilities(),
            "analytical_248k_budget": estimate_liger_ce_memory(
                batch_size=12, seq_len=512, vocab_size=248_320, chunk_size=128
            ),
            "hint": "Pass --verify-cpu (GPU-free) or --bench-gpu (Spark GB10 Triton 3.6.0).",
        }
    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


__all__ = [
    "TritonChunkedVocabCrossEntropy",
    "TritonExactAdjointWYDeltaNet",
    "TritonFusedRMSNormFWHTSO8",
    "detect_triton_train_capabilities",
    "estimate_liger_ce_memory",
    "is_triton_ce_eligible",
    "is_triton_deltanet_eligible",
    "is_triton_e8_bwd_eligible",
    "is_triton_rmsnorm_fwht_so8_eligible",
    "run_triton_train_verification",
    "serial_deltanet_reference",
    "triton_chunked_vocab_ce",
    "triton_e8_compressed_matmul",
    "triton_e8_stage_bwd_zero_hbm",
    "triton_e8_stage_fwd_zero_hbm",
    "triton_e8_transpose_gemv_bwd",
    "triton_exact_adjoint_wy_deltanet",
    "triton_rmsnorm_fwht_so8",
]


if __name__ == "__main__":
    raise SystemExit(main())
