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
# 4. Self-Verify & Benchmark CLI (`--verify-cpu` | `--bench-gpu`)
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
    "detect_triton_train_capabilities",
    "estimate_liger_ce_memory",
    "is_triton_ce_eligible",
    "is_triton_deltanet_eligible",
    "run_triton_train_verification",
    "serial_deltanet_reference",
    "triton_chunked_vocab_ce",
    "triton_exact_adjoint_wy_deltanet",
]


if __name__ == "__main__":
    raise SystemExit(main())
