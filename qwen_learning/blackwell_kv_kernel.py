"""Blackwell-Ready Fused Hadamard K4/V2 + 1-Bit XNOR-POPCNT + YaRN-4x 4M-Context GQA Attention Engine.

Productionizes HELIX's Pass-2/3/4 4,194,304-token (4M) memory-barrier breakthroughs into a single
PyTorch-native, torch.compile-compatible, Blackwell-ready GQA attention cache for Qwen4-35B-A3B's
10 full-attention layers (16 Q heads, 2 KV heads -> 8:1 GQA, head_dim=256, partial_rotary_dim=64):

  1. Exact Algebraic Hadamard-Domain Attention (2,048x Fewer Transforms, ZERO Extra Error):
     Because the normalized Walsh-Hadamard matrix H satisfies H^T H = I:
       - Key inner products:  (H q)^T (H k) = q^T k     (ZERO inverse FWHT on retrieved K!)
       - Value aggregation :  sum_j a_j v_j = H^T (sum_j a_j (H v_j))
                                                        (ZERO inverse FWHT on retrieved V!)
     Instead of running 2*(S + W + B) inverse FWHTs per decode step (e.g. 4,096 transforms/head),
     this engine runs EXACTLY 2 FWHTs per head: 1 forward FWHT on q, 1 inverse FWHT on the final
     aggregated output!

  2. Asymmetric Packed K4/V2 Storage + Packed uint64 1-Bit XNOR-POPCNT Index:
     - Keys K_rot  : symmetric per-group-32 int4 (2 values/byte nibble-packed) + fp16 scale
                     -> 0.5625 B/elem (exact match to SparkOmniBrain hadamard_int4!).
     - Values V_rot: asymmetric 4-level optimal Gaussian Lloyd-Max int2 (4 values/byte crumb-packed)
                     + fp16 scale -> 0.3125 B/elem (exact match to hadamard_int2!).
     - Coarse Index: 1-bit sign(H k) packed into uint64 words (4 x uint64 = 32 B/token/KV-head!),
                     searched via exact 64-bit SWAR POPCNT on CPU/PyTorch OR fused Triton `tl.popc`
                     kernel on NVIDIA Blackwell / Ampere+ CUDA GPUs!

  3. StreamingLLM Stability + Needle-in-4M Recall:
     - Always retains first `n_sinks` attention sink tokens + last `local_window` tokens verbatim,
       plus Top-B distant tokens ranked by 1-bit XNOR-POPCNT Hamming similarity!
     - Integrates exact Qwen4 YaRN-4x RoPE (head_dim=256, rotary_dim=64, 1M -> 4M, mscale=1.138629).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .frontier_sorcery import YaRN4MRoPE

# Optimal 4-level Lloyd-Max centroids for standard normal N(0, 1) (after FWHT Gaussianization!)
_GAUSS_INT2_CENTROIDS = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
_GAUSS_INT2_THRESHOLDS = (-0.9815988, 0.0, 0.9815988)

# Optional Blackwell Triton fused kernels (auto-activated on CUDA + triton!)
_TRITON_AVAILABLE = False
_triton_xnor_popcnt_kernel: Any = None
_triton_e8_kv_flash_decode_kernel: Any = None
try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _triton_xnor_hamming_kernel(
        q_ptr,          # (H_q, W) int64 (viewed from uint64 bit pattern)
        k_ptr,          # (H_kv, N, W) int64
        out_ptr,        # (H_q, N) int32 -> exact match count (D - popcnt(q ^ k))
        n_tokens,       # runtime int32 -> ZERO per-token Triton re-JIT!
        n_words: tl.constexpr,
        gqa_group: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_h = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        kv_h = pid_h // gqa_group
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_tok64 = n_tokens + tl.zeros((), dtype=tl.int64)
        mask_n = offs_n < n_tok64

        hamming = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for w in tl.static_range(0, n_words):
            qw = tl.load(q_ptr + pid_h * n_words + w)
            kw = tl.load(k_ptr + (kv_h * n_tok64 + offs_n) * n_words + w, mask=mask_n, other=0)
            x = qw ^ kw
            # Split 64-bit XOR into two 32-bit halves for Triton hardware popc
            lo = (x & 0xFFFFFFFF).to(tl.uint32)
            hi = ((x >> 32) & 0xFFFFFFFF).to(tl.uint32)
            hamming += tl.inline_asm_elementwise(
                "popc.b32 $0, $1;", "=r,r", [lo], dtype=tl.int32, is_pure=True, pack=1
            )
            hamming += tl.inline_asm_elementwise(
                "popc.b32 $0, $1;", "=r,r", [hi], dtype=tl.int32, is_pure=True, pack=1
            )
        matches = head_dim - hamming
        tl.store(out_ptr + pid_h * n_tok64 + offs_n, matches, mask=mask_n)

    @triton.jit
    def _triton_kv_d8_snap_inline(x, offs_8):
        """Exact Conway-Sloane O(1) D8 nearest-point snap on a `(BLOCK_M, 8)` register tile."""
        f = tl.floor(x + 0.5)
        diff = x - f
        parity = (tl.sum(f.to(tl.int32), axis=1) & 1) != 0
        worst_idx = tl.argmax(tl.abs(diff), axis=1)
        is_worst = offs_8[None, :] == worst_idx[:, None]
        step = tl.where(diff >= 0.0, 1.0, -1.0)
        return tl.where(parity[:, None] & is_worst, f + step, f)

    @triton.jit
    def _triton_e8_kv_flash_decode_impl(
        q_rot_ptr,      # (H_q, D) float32 (already rotated by 1 forward FWHT!)
        sel_idx_ptr,    # (H_q, M) int64 selected token indices
        k_trits_ptr,    # (H_kv, N, K_BYTES) uint8 (5 trits/byte E8/(3*E8) Voronoi!)
        k_scales_ptr,   # (H_kv, N) float16
        v_codes_ptr,    # (H_kv, N, N_BLK8) uint8 (phi-Shell E8-256!)
        v_scales_ptr,   # (H_kv, N) float16
        v_cb_ptr,       # (256, 8) float32 (2 KB L1/SMEM phi-Shell E8-256 codebook!)
        out_rot_ptr,    # (H_q, D) float32 (followed by 1 inverse FWHT!)
        n_tokens,       # runtime int64 total cached sequence length (up to 16M+!)
        m_attended,     # runtime int32 attended token count
        inv_sqrt_d,     # float32 1 / sqrt(D)
        k_shift_val,    # float32 Voronoi shift (0.25)
        gqa_group: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        N_BLK8: tl.constexpr,
        K_BYTES: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused Blackwell Triton `E8-KV` Online-Softmax Flash-Decode Kernel (Zero-LUT K + 2KB LUT V).

        Decodes `E8-1.6bit` (`E8/(3*E8)`) Keys directly in registers (zero LUT, zero HBM write!)
        and `phi`-Shell `E8-1bit` (`E8-256`) Values from L1/SMEM, running Milakov-Gimelshein
        online softmax in ONE single pass over `M` attended tokens with `int64` 16M-safe strides!
        """
        pid_h = tl.program_id(0).to(tl.int64)
        kv_h = pid_h // gqa_group
        n_tok64 = n_tokens + tl.zeros((), dtype=tl.int64)
        m_att64 = m_attended + tl.zeros((), dtype=tl.int64)

        offs_d = tl.arange(0, HEAD_DIM)
        offs_8 = tl.arange(0, 8)
        blk_of_d = offs_d // 8
        lane_of_d = offs_d % 8

        # Prime-spaced tie-break eps bit-identical to `e8_lattice_compressor._VORONOI_TIE_EPS`
        eps = tl.where(
            offs_8 == 0, 1.1e-5,
            tl.where(offs_8 == 1, 2.3e-5,
            tl.where(offs_8 == 2, 3.7e-5,
            tl.where(offs_8 == 3, 5.3e-5,
            tl.where(offs_8 == 4, 7.1e-5,
            tl.where(offs_8 == 5, 8.9e-5,
            tl.where(offs_8 == 6, 10.7e-5, 13.1e-5))))))
        )[None, :]

        m_run = -1.0e30
        l_run = 0.0
        o_acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        n_tiles = (m_attended + BLOCK_M - 1) // BLOCK_M
        for tile_i in range(0, n_tiles):
            offs_m = (tile_i * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
            mask_m = offs_m < m_att64
            tok_ids = tl.load(sel_idx_ptr + pid_h * m_att64 + offs_m, mask=mask_m, other=0).to(tl.int64)

            kv_row = kv_h * n_tok64 + tok_ids
            k_scale = tl.load(k_scales_ptr + kv_row, mask=mask_m, other=0.0).to(tl.float32)
            v_scale = tl.load(v_scales_ptr + kv_row, mask=mask_m, other=0.0).to(tl.float32)

            # 1. Zero-LUT register decode of E8-1.6bit (E8 / 3*E8) Keys -> dot(q_rot, k_rot)
            dot_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            k_trit_base = kv_row * K_BYTES
            for b in tl.static_range(0, N_BLK8):
                q_b = tl.load(q_rot_ptr + pid_h * HEAD_DIM + b * 8 + offs_8).to(tl.float32)
                t_idx = b * 8 + offs_8
                b_off = (t_idx // 5).to(tl.int64)
                rem = t_idx % 5
                div3 = tl.where(
                    rem == 0, 1,
                    tl.where(rem == 1, 3,
                    tl.where(rem == 2, 9,
                    tl.where(rem == 3, 27, 81)))
                )
                packed_b = tl.load(
                    k_trits_ptr + k_trit_base[:, None] + b_off[None, :],
                    mask=mask_m[:, None],
                    other=0,
                ).to(tl.int32)
                k_cur = ((packed_b // div3[None, :]) % 3).to(tl.float32)

                # Load shifted neighbor k_{i+1} and k_7 for 4-op sparse z = k @ G
                t_next = b * 8 + tl.minimum(offs_8 + 1, 7)
                bn_off = (t_next // 5).to(tl.int64)
                rn = t_next % 5
                dn3 = tl.where(
                    rn == 0, 1,
                    tl.where(rn == 1, 3,
                    tl.where(rn == 2, 9,
                    tl.where(rn == 3, 27, 81)))
                )
                packed_n = tl.load(
                    k_trits_ptr + k_trit_base[:, None] + bn_off[None, :],
                    mask=mask_m[:, None],
                    other=0,
                ).to(tl.int32)
                k_next = ((packed_n // dn3[None, :]) % 3).to(tl.float32)

                t7 = b * 8 + 7
                b7_off = t7 // 5
                r7 = t7 % 5
                d7_3 = 1 if r7 == 0 else (3 if r7 == 1 else (9 if r7 == 2 else (27 if r7 == 3 else 81)))
                packed_7 = tl.load(k_trits_ptr + k_trit_base + b7_off, mask=mask_m, other=0).to(tl.int32)
                k7 = ((packed_7 // d7_3) % 3).to(tl.float32)[:, None]

                z = tl.where(
                    offs_8[None, :] == 0,
                    2.0 * k_cur - k_next,
                    tl.where(offs_8[None, :] < 6, k_cur - k_next, tl.where(offs_8[None, :] == 6, k_cur, 0.0)),
                ) + 0.5 * k7

                q_in = (z + eps) * (1.0 / 3.0)
                c0 = _triton_kv_d8_snap_inline(q_in, offs_8)
                c1 = _triton_kv_d8_snap_inline(q_in - 0.5, offs_8) + 0.5
                d0 = tl.sum((q_in - c0) * (q_in - c0), axis=1)
                d1 = tl.sum((q_in - c1) * (q_in - c1), axis=1)
                q_e8 = tl.where((d0 <= d1)[:, None], c0, c1)
                k_vec = z - 3.0 * q_e8 + k_shift_val
                dot_acc += tl.sum(k_vec * q_b[None, :], axis=1)

            s_tile = tl.where(mask_m, dot_acc * k_scale * inv_sqrt_d, -1.0e30)

            # 2. Exact Milakov-Gimelshein Online Softmax update
            m_tile = tl.max(s_tile, axis=0)
            m_new = tl.maximum(m_run, m_tile)
            exp_old = tl.exp(tl.maximum(m_run - m_new, -80.0))
            p_tile = tl.where(mask_m, tl.exp(tl.maximum(s_tile - m_new, -80.0)), 0.0)
            l_new = l_run * exp_old + tl.sum(p_tile, axis=0)

            # 3. 2 KB L1/SMEM phi-Shell E8-1bit Value decode & Hadamard-domain aggregation
            pw = p_tile * v_scale
            v_codes = tl.load(
                v_codes_ptr + kv_row[:, None] * N_BLK8 + blk_of_d.to(tl.int64)[None, :],
                mask=mask_m[:, None],
                other=0,
            ).to(tl.int64)
            v_vals = tl.load(
                v_cb_ptr + v_codes * 8 + lane_of_d.to(tl.int64)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            o_acc = o_acc * exp_old + tl.sum(pw[:, None] * v_vals, axis=0)
            m_run = m_new
            l_run = l_new

        out_vec = o_acc / tl.maximum(l_run, 1.0e-12)
        tl.store(out_rot_ptr + pid_h * HEAD_DIM + offs_d, out_vec)

    _triton_xnor_popcnt_kernel = _triton_xnor_hamming_kernel
    _triton_e8_kv_flash_decode_kernel = _triton_e8_kv_flash_decode_impl
    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


def fwht_torch(x: torch.Tensor) -> torch.Tensor:
    """Canonical normalized orthogonal Fast Walsh-Hadamard Transform along the last dim (power-of-2).

    Preserves exact float64 precision when input is float64 (used by compressed-sensing OMP!) and
    runs in fast float32 on CPU/CUDA otherwise. Exact self-inverse: fwht_torch(fwht_torch(x)) == x.
    """
    d = int(x.shape[-1])
    if d < 1 or (d & (d - 1)) != 0:
        raise ValueError(f"fwht_torch requires power-of-2 last dim, got {d}")
    orig_shape = x.shape
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = x.reshape(-1, d).to(work_dtype)
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        h *= 2
    y = y * (1.0 / math.sqrt(float(d)))
    return y.reshape(orig_shape).to(dtype=x.dtype)


_BIT_WEIGHTS_CACHE: dict[torch.device, torch.Tensor] = {}


def _byte_popcnt_lut(device: torch.device) -> torch.Tensor:
    """256-entry uint8 popcount lookup table for exact branchless PyTorch bit counting."""
    lut = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int16, device=device)
    return lut


def pack_sign_bits_u8(x: torch.Tensor) -> torch.Tensor:
    """Pack sign(x >= 0) along last dim (multiple of 8) into uint8 bytes (D // 8 bytes/vector)."""
    d = int(x.shape[-1])
    if (d % 8) != 0:
        raise ValueError(f"Last dim must be a multiple of 8, got {d}")
    bits = (x >= 0).to(torch.uint8).reshape(*x.shape[:-1], d // 8, 8)
    weights = _BIT_WEIGHTS_CACHE.get(x.device)
    if weights is None:
        weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=x.device)
        _BIT_WEIGHTS_CACHE[x.device] = weights
    return (bits * weights).sum(dim=-1, dtype=torch.uint8)


def pack_k_int4_groups(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group-32 int4 nibble packing: 2 values per uint8 byte + fp16 scale.

    Maps [-7, +7] -> unsigned nibble [0, 14] stored 2-per-byte -> exact 0.5625 B/element!
    """
    d = int(x.shape[-1])
    if (d % group_size) != 0 or (group_size % 2) != 0:
        raise ValueError(f"dim {d} must be divisible by even group_size {group_size}")
    n_groups = d // group_size
    xf = x.to(torch.float32).reshape(*x.shape[:-1], n_groups, group_size)
    max_abs = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    scale = (max_abs / 7.0).squeeze(-1).to(torch.float16)  # (..., n_groups)
    q = torch.round(xf / (scale.to(torch.float32).unsqueeze(-1).clamp_min(1e-7))).clamp(-7.0, 7.0)
    u = (q + 7.0).to(torch.uint8).reshape(*x.shape[:-1], d // 2, 2)
    packed = (u[..., 0] & 0x0F) | ((u[..., 1] & 0x0F) << 4)
    return packed, scale


def unpack_k_int4_groups(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Unpack nibble-packed int4 keys back to float32 inside the Hadamard domain."""
    lo = (packed & 0x0F).to(torch.float32) - 7.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 7.0
    full = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    n_groups = scale.shape[-1]
    full = full.reshape(*packed.shape[:-1], n_groups, group_size)
    return (full * scale.to(torch.float32).unsqueeze(-1)).reshape(*packed.shape[:-1], n_groups * group_size)


def pack_v_int2_groups(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal Gaussian Lloyd-Max 2-bit crumb packing: 4 values per uint8 byte + fp16 RMS scale.

    After FWHT, values follow N(0, sigma^2); quantizing x/sigma to {-1.5104, -0.4528, +0.4528, +1.5104}
    minimizes L2 distortion at exact 0.3125 B/element!
    """
    d = int(x.shape[-1])
    if (d % group_size) != 0 or (group_size % 4) != 0:
        raise ValueError(f"dim {d} must be divisible by group_size {group_size} (multiple of 4)")
    n_groups = d // group_size
    xf = x.to(torch.float32).reshape(*x.shape[:-1], n_groups, group_size)
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True).clamp_min(1e-12))
    scale = rms.squeeze(-1).to(torch.float16)
    xn = xf / scale.to(torch.float32).unsqueeze(-1).clamp_min(1e-7)
    t0, t1, t2 = _GAUSS_INT2_THRESHOLDS
    codes = (
        (xn >= t0).to(torch.uint8)
        + (xn >= t1).to(torch.uint8)
        + (xn >= t2).to(torch.uint8)
    ).reshape(*x.shape[:-1], d // 4, 4)
    packed = (
        (codes[..., 0] & 0x03)
        | ((codes[..., 1] & 0x03) << 2)
        | ((codes[..., 2] & 0x03) << 4)
        | ((codes[..., 3] & 0x03) << 6)
    )
    return packed, scale


def unpack_v_int2_groups(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Unpack 2-bit Lloyd-Max crumbs back to float32 inside the Hadamard domain."""
    lut = torch.tensor(_GAUSS_INT2_CENTROIDS, dtype=torch.float32, device=packed.device)
    c0 = packed & 0x03
    c1 = (packed >> 2) & 0x03
    c2 = (packed >> 4) & 0x03
    c3 = (packed >> 6) & 0x03
    codes = torch.stack((c0, c1, c2, c3), dim=-1).long()
    vals = lut[codes].reshape(*packed.shape[:-1], packed.shape[-1] * 4)
    n_groups = scale.shape[-1]
    vals = vals.reshape(*packed.shape[:-1], n_groups, group_size)
    return (vals * scale.to(torch.float32).unsqueeze(-1)).reshape(*packed.shape[:-1], n_groups * group_size)


# =============================================================================
# Wave 5 Sprint 4 Barrier #3: `E8-KV` (E8-1.6bit K + phi-Shell E8-1bit V)
# =============================================================================

_E8_KV_K_ALPHA = 1.35
_E8_KV_K_SHIFT = 0.25


def _pack_trits_per_row_u8(k_mod_2d: torch.Tensor) -> torch.Tensor:
    """Pack `(R, D)` base-3 digits `{0,1,2}` per row at 5 trits/byte -> `(R, ceil(D/5))` uint8."""
    r, d = int(k_mod_2d.shape[0]), int(k_mod_2d.shape[1])
    pad = (5 - (d % 5)) % 5
    t = k_mod_2d.to(torch.int32)
    if pad:
        t = F.pad(t, (0, pad), value=0)
    t5 = t.view(r, -1, 5)
    weights = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=t.device)
    return (t5 * weights).sum(dim=-1).to(torch.uint8).contiguous()


def _unpack_trits_per_row_u8(packed_u8: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Unpack `(..., ceil(D/5))` uint8 -> `(..., head_dim)` base-3 digits `{0,1,2}`."""
    p = packed_u8.to(torch.int32)
    divs = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=p.device)
    t5 = (p.unsqueeze(-1) // divs) % 3
    return t5.reshape(*packed_u8.shape[:-1], -1)[..., :head_dim].to(torch.int64)


def pack_k_e8_1p6bit(
    x_rot: torch.Tensor,
    *,
    alpha: float = _E8_KV_K_ALPHA,
    shift_val: float = _E8_KV_K_SHIFT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Hadamard-domain Keys `(..., D)` into `E8 / (3*E8)` Voronoi 5-trits/byte + fp16 scale.

    At `D = 256`: `ceil(256/5) = 52 B` payload + `2 B` fp16 scale = `54 B/head/tok` (`1.6875 b/elem`,
    `~1.6625 b/elem` asymptotically — `2.67x` smaller than per-group-32 `INT4` keys!).
    """
    from .e8_lattice_compressor import _voronoi_encode_e8

    d = int(x_rot.shape[-1])
    if d < 8 or (d % 8) != 0:
        raise ValueError(f"pack_k_e8_1p6bit requires head_dim divisible by 8, got {d}")
    lead_shape = x_rot.shape[:-1]
    x_blk = x_rot.detach().to(torch.float32).reshape(-1, d // 8, 8)
    k_mod, row_scales = _voronoi_encode_e8(x_blk, modulus=3, alpha=float(alpha), shift_val=float(shift_val))
    packed = _pack_trits_per_row_u8(k_mod.reshape(-1, d))
    k_bytes = int(packed.shape[-1])
    return (
        packed.reshape(*lead_shape, k_bytes),
        row_scales.to(torch.float16).reshape(*lead_shape, 1),
    )


def unpack_k_e8_1p6bit(
    packed_u8: torch.Tensor,
    scales_fp16: torch.Tensor,
    head_dim: int,
    *,
    shift_val: float = _E8_KV_K_SHIFT,
) -> torch.Tensor:
    """Decode `E8-1.6bit` Keys `(..., ceil(D/5))` + `(..., 1)` fp16 scale -> `(..., D)` float32."""
    from .e8_lattice_compressor import _voronoi_decode_e8

    d = int(head_dim)
    if d < 8 or (d % 8) != 0:
        raise ValueError(f"unpack_k_e8_1p6bit requires head_dim divisible by 8, got {d}")
    lead_shape = packed_u8.shape[:-1]
    k_mod = _unpack_trits_per_row_u8(packed_u8, d).reshape(-1, d // 8, 8)
    sc = scales_fp16.reshape(-1)
    dec = _voronoi_decode_e8(k_mod, sc, modulus=3, shift_val=float(shift_val))
    return dec.reshape(*lead_shape, d)


def pack_v_e8_phi_shell(
    x_rot: torch.Tensor,
    *,
    codebook: torch.Tensor | None = None,
    orbit_mode: str = "auto",
    shell_radii: tuple[float, float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float, float]]:
    """Pack Hadamard-domain Values `(..., D)` into `phi`-Shell `E8-Shell-256` (`uint8`) + fp16 scale.

    At `D = 256`: `32 B` uint8 payload + `2 B` fp16 scale = `34 B/head/tok` (`1.0625 b/elem` —
    `2.35x` smaller than per-group-32 `INT2` values!). Combined K+V = `88 B` vs `224 B` (`2.55x`!).
    """
    from .e8_lattice_compressor import build_e8_shell_256_codebook, fit_e8_256_orbit_radii

    d = int(x_rot.shape[-1])
    if d < 8 or (d % 8) != 0:
        raise ValueError(f"pack_v_e8_phi_shell requires head_dim divisible by 8, got {d}")
    lead_shape = x_rot.shape[:-1]
    dev = x_rot.device
    v_blk = x_rot.detach().to(torch.float32).reshape(-1, d // 8, 8)
    n_rows = int(v_blk.shape[0])

    if codebook is not None:
        cb = codebook.to(device=dev, dtype=torch.float32)
        used_radii = shell_radii if shell_radii is not None else (0.0, 0.0, 0.0)
    else:
        if shell_radii is not None:
            used_radii = (float(shell_radii[0]), float(shell_radii[1]), float(shell_radii[2]))
        else:
            mode_use = "phi" if n_rows < 4 else str(orbit_mode)
            used_radii = fit_e8_256_orbit_radii(v_blk, mode=mode_use)
        cb = build_e8_shell_256_codebook(device=dev, dtype=torch.float32, shell_radii=used_radii)

    row_std = v_blk.reshape(n_rows, d).std(dim=-1, keepdim=True).clamp_min(1e-7)
    v_norm = (v_blk / row_std.unsqueeze(-1)).reshape(-1, 8)
    cb_n2 = cb.pow(2).sum(dim=-1).unsqueeze(0)  # (1, 256)
    idx_chunks: list[torch.Tensor] = []
    for s0 in range(0, int(v_norm.shape[0]), 4096):
        vc = v_norm[s0 : s0 + 4096]
        idx_chunks.append((cb_n2 - 2.0 * (vc @ cb.t())).argmin(dim=-1).to(torch.uint8))
    codes = torch.cat(idx_chunks, dim=0).reshape(n_rows, d // 8)

    c_sel = cb[codes.to(torch.long)].to(torch.float64)
    vd = v_blk.to(torch.float64)
    scales = ((vd * c_sel).sum(dim=(1, 2)) / c_sel.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).to(torch.float16)
    return (
        codes.reshape(*lead_shape, d // 8).contiguous(),
        scales.reshape(*lead_shape, 1).contiguous(),
        cb.contiguous(),
        used_radii,
    )


def unpack_v_e8_phi_shell(
    codes_u8: torch.Tensor,
    scales_fp16: torch.Tensor,
    codebook: torch.Tensor,
) -> torch.Tensor:
    """Decode `phi`-Shell `E8-1bit` Values `(..., D//8)` + `(..., 1)` fp16 scale -> `(..., D)` float32."""
    cb = codebook.to(device=codes_u8.device, dtype=torch.float32)
    c_sel = cb[codes_u8.to(torch.long)]  # (..., D//8, 8)
    vals = c_sel.reshape(*codes_u8.shape[:-1], -1)
    return vals * scales_fp16.to(device=codes_u8.device, dtype=torch.float32)


def triton_e8_kv_flash_decode(
    q_rot: torch.Tensor,          # (H_q, D) float32
    sel_indices: torch.Tensor,    # (H_q, M) int64
    k_trits: torch.Tensor,        # (H_kv, N, K_BYTES) uint8
    k_scales: torch.Tensor,       # (H_kv, N, 1) or (H_kv, N) fp16
    v_codes: torch.Tensor,        # (H_kv, N, D//8) uint8
    v_scales: torch.Tensor,       # (H_kv, N, 1) or (H_kv, N) fp16
    v_codebook: torch.Tensor,     # (256, 8) float32
    *,
    gqa_group: int,
    head_dim: int,
    tile_size: int = 64,
    force_torch: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Fused `E8-KV` Online-Softmax Flash-Decode inside the Hadamard domain (Triton CUDA or PyTorch CPU).

    Performs zero FWHTs internally — caller runs 1 forward FWHT on `q` before calling and
    1 inverse FWHT on the returned `out_rot` `(H_q, D)` afterward!
    """
    h_q, d = int(q_rot.shape[0]), int(head_dim)
    m_att = int(sel_indices.shape[1])
    if m_att <= 0:
        raise ValueError(f"sel_indices must select at least 1 token, got shape {tuple(sel_indices.shape)}")
    n_tok = int(k_trits.shape[1])
    k_bytes = int(k_trits.shape[-1])
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    dev = q_rot.device

    use_triton = bool(
        not force_torch
        and _TRITON_AVAILABLE
        and _triton_e8_kv_flash_decode_kernel is not None
        and q_rot.is_cuda
        and k_trits.is_cuda
        and (d & (d - 1)) == 0
        and d >= 16
    )
    if use_triton:
        out_rot = torch.empty((h_q, d), dtype=torch.float32, device=dev)
        block_m = 32 if m_att >= 32 else 16
        k_sc_2d = k_scales.reshape(int(k_trits.shape[0]), n_tok).contiguous()
        v_sc_2d = v_scales.reshape(int(v_codes.shape[0]), n_tok).contiguous()
        _triton_e8_kv_flash_decode_kernel[(h_q,)](
            q_rot.contiguous().to(torch.float32),
            sel_indices.contiguous().to(torch.int64),
            k_trits.contiguous(),
            k_sc_2d,
            v_codes.contiguous(),
            v_sc_2d,
            v_codebook.contiguous().to(device=dev, dtype=torch.float32),
            out_rot,
            n_tok,
            m_att,
            float(inv_sqrt_d),
            float(_E8_KV_K_SHIFT),
            gqa_group=int(gqa_group),
            HEAD_DIM=d,
            N_BLK8=d // 8,
            K_BYTES=k_bytes,
            BLOCK_M=block_m,
        )
        return out_rot, {
            "backend": "triton_cuda",
            "flash_tiles": (m_att + block_m - 1) // block_m,
        }

    # Exact Milakov-Gimelshein Online-Softmax Tiled PyTorch Fallback (O(tile_size) SRAM!)
    ts = max(1, int(tile_size))
    kv_head_base = torch.arange(h_q, device=dev, dtype=torch.long) // int(gqa_group)
    k_sc_3d = k_scales.reshape(int(k_trits.shape[0]), n_tok, 1)
    v_sc_3d = v_scales.reshape(int(v_codes.shape[0]), n_tok, 1)
    cb = v_codebook.to(device=dev, dtype=torch.float32)

    m_run = torch.full((h_q,), -float("inf"), dtype=torch.float32, device=dev)
    l_run = torch.zeros((h_q,), dtype=torch.float32, device=dev)
    o_run = torch.zeros((h_q, d), dtype=torch.float32, device=dev)
    n_tiles = 0
    qf = q_rot.to(torch.float32)
    for t_start in range(0, m_att, ts):
        t_end = min(m_att, t_start + ts)
        n_tiles += 1
        idx_t = sel_indices[:, t_start:t_end]
        kvh_t = kv_head_base.unsqueeze(1).expand(h_q, t_end - t_start)
        k_tile = unpack_k_e8_1p6bit(k_trits[kvh_t, idx_t], k_sc_3d[kvh_t, idx_t], d)
        v_tile = unpack_v_e8_phi_shell(v_codes[kvh_t, idx_t], v_sc_3d[kvh_t, idx_t], cb)
        s_tile = torch.einsum("hd,hbd->hb", qf, k_tile) * inv_sqrt_d
        m_tile = s_tile.amax(dim=-1)
        m_new = torch.maximum(m_run, m_tile)
        exp_old = torch.exp((m_run - m_new).clamp(-80.0, 0.0))
        p_tile = torch.exp((s_tile - m_new.unsqueeze(-1)).clamp(-80.0, 0.0))
        l_new = l_run * exp_old + p_tile.sum(dim=-1)
        o_run = o_run * exp_old.unsqueeze(-1) + torch.einsum("hb,hbd->hd", p_tile, v_tile)
        m_run = m_new
        l_run = l_new
    out_rot = o_run / l_run.clamp_min(1e-12).unsqueeze(-1)
    return out_rot, {
        "backend": "pytorch_tiled_online_softmax",
        "flash_tiles": n_tiles,
    }


def estimate_e8_kv_context_budgets(
    *,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    full_attn_layers: int = 10,
    group_size: int = 32,
    spark_kv_budget_gib: float = 40.0,
) -> dict[str, Any]:
    """Exact byte-level KV capacity comparison: FP16 vs K4/V2 vs `phi`-Shell `E8-KV` (1M..16M context)."""
    h_kv = int(num_kv_heads)
    d = int(head_dim)
    layers = int(full_attn_layers)
    gib = 1024.0 ** 3

    fp16_kv_per_head = 2 * d * 2
    k4_per_head = (d // 2) + (d // group_size) * 2
    v2_per_head = (d // 4) + (d // group_size) * 2
    k4v2_kv_per_head = k4_per_head + v2_per_head

    e8_k_bytes = ((d + 4) // 5) + 2     # 52 + 2 = 54 B at D=256 (1.6875 b/elem)
    e8_v_bytes = (d // 8) + 2           # 32 + 2 = 34 B at D=256 (1.0625 b/elem)
    e8_kv_per_head = e8_k_bytes + e8_v_bytes  # 88 B at D=256 (2.75 b/elem)
    xnor_per_head = d // 8              # 32 B at D=256

    def _proj(per_head_bytes: int, n_tok: int) -> float:
        return round(per_head_bytes * h_kv * layers * n_tok / gib, 3)

    max_tok_e8_kv_only = int((float(spark_kv_budget_gib) * gib) / max(1, e8_kv_per_head * h_kv * layers))
    max_tok_e8_incl_xnor = int((float(spark_kv_budget_gib) * gib) / max(1, (e8_kv_per_head + xnor_per_head) * h_kv * layers))

    return {
        "num_kv_heads": h_kv,
        "head_dim": d,
        "full_attn_layers": layers,
        "fp16_kv_bytes_per_head_tok": fp16_kv_per_head,
        "k4v2_kv_bytes_per_head_tok": k4v2_kv_per_head,
        "e8_kv_bytes_per_head_tok": e8_kv_per_head,
        "e8_k_bits_per_elem": round(8.0 * e8_k_bytes / float(d), 4),
        "e8_v_bits_per_elem": round(8.0 * e8_v_bytes / float(d), 4),
        "e8_kv_bits_per_elem": round(8.0 * e8_kv_per_head / float(d), 4),
        "k4v2_kv_bits_per_elem": round(8.0 * k4v2_kv_per_head / float(d), 4),
        "e8_kv_vs_k4v2_ratio_x": round(k4v2_kv_per_head / float(e8_kv_per_head), 3),
        "e8_kv_vs_fp16_ratio_x": round(fp16_kv_per_head / float(e8_kv_per_head), 3),
        "projected_4m_gib": {
            "fp16": _proj(fp16_kv_per_head, 4_194_304),
            "k4v2_kv_only": _proj(k4v2_kv_per_head, 4_194_304),
            "k4v2_incl_xnor": _proj(k4v2_kv_per_head + xnor_per_head, 4_194_304),
            "e8_kv_only": _proj(e8_kv_per_head, 4_194_304),
            "e8_kv_incl_xnor": _proj(e8_kv_per_head + xnor_per_head, 4_194_304),
        },
        "projected_8m_gib": {
            "fp16": _proj(fp16_kv_per_head, 8_388_608),
            "k4v2_kv_only": _proj(k4v2_kv_per_head, 8_388_608),
            "k4v2_incl_xnor": _proj(k4v2_kv_per_head + xnor_per_head, 8_388_608),
            "e8_kv_only": _proj(e8_kv_per_head, 8_388_608),
            "e8_kv_incl_xnor": _proj(e8_kv_per_head + xnor_per_head, 8_388_608),
        },
        "projected_16m_gib": {
            "fp16": _proj(fp16_kv_per_head, 16_777_216),
            "k4v2_kv_only": _proj(k4v2_kv_per_head, 16_777_216),
            "k4v2_incl_xnor": _proj(k4v2_kv_per_head + xnor_per_head, 16_777_216),
            "e8_kv_only": _proj(e8_kv_per_head, 16_777_216),
            "e8_kv_incl_xnor": _proj(e8_kv_per_head + xnor_per_head, 16_777_216),
        },
        "spark_kv_budget_gib": float(spark_kv_budget_gib),
        "max_context_tokens_e8_kv_only": max_tok_e8_kv_only,
        "max_context_tokens_e8_kv_incl_xnor": max_tok_e8_incl_xnor,
    }


@dataclass
class Blackwell4MConfig:
    """Exact Qwen4-35B-A3B full-attention GQA + YaRN-4x + Hadamard K4/V2 or `E8-KV` (8M-16M) configuration."""
    num_q_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    group_size: int = 32
    orig_max_pos: int = 1_048_576
    target_max_pos: int = 4_194_304
    rope_theta: float = 10_000_000.0
    n_sinks: int = 4
    local_window: int = 64
    top_b_distant: int = 128
    use_yarn_rope: bool = True
    kv_mode: str = "k4v2"              # "k4v2" (7.00 b/elem) | "e8_kv" (2.75 b/elem -> 2.55x smaller, 8M-16M!)
    e8_v_orbit_mode: str = "auto"      # "auto" (phi-init Lloyd-Max) | "phi" (closed-form golden-ratio shells)
    e8_center_mean: bool = True        # Shift-invariant per-head mean centering (0 extra b/elem!)
    e8_randomized_hadamard: bool = True  # Orthogonal H*diag(s) kills Walsh DC spikes (0 extra b/elem!)
    e8_seed: int = 2026


class Blackwell4MHadamardCache:
    """Drop-in single-layer 4M-16M context GQA cache fusing YaRN + XNOR-POPCNT + Hadamard K4/V2 or `E8-KV`.

    Modes:
      - `kv_mode="k4v2"` (default):
          k_packed (D/2 uint8) + k_scales (D/G fp16) + v_packed (D/4 uint8) + v_scales (D/G fp16)
          = 224 B/head/tok (7.00 b/elem at D=256) + k_signs (32 B).
      - `kv_mode="e8_kv"` (Wave 5 Sprint 4 Barrier #3 — 8M-16M context!):
          k_packed (ceil(D/5) uint8 E8/(3*E8) Voronoi) + k_scales (1 fp16) = 54 B (1.6875 b/elem)
          v_packed (D/8 uint8 phi-Shell E8-256) + v_scales (1 fp16)        = 34 B (1.0625 b/elem)
          = 88 B/head/tok (2.75 b/elem, 2.545x smaller K+V than K4/V2, 11.64x vs FP16!) + k_signs (32 B).
    """

    def __init__(self, cfg: Blackwell4MConfig | None = None, *, device: str | torch.device = "cpu") -> None:
        self.cfg = cfg or Blackwell4MConfig()
        if (self.cfg.num_q_heads % self.cfg.num_kv_heads) != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if self.cfg.kv_mode not in ("k4v2", "e8_kv"):
            raise ValueError(f"kv_mode must be 'k4v2' or 'e8_kv', got {self.cfg.kv_mode!r}")
        if self.cfg.kv_mode == "e8_kv" and (self.cfg.head_dim % 8) != 0:
            raise ValueError(f"e8_kv mode requires head_dim divisible by 8, got {self.cfg.head_dim}")
        self.gqa_group = self.cfg.num_q_heads // self.cfg.num_kv_heads
        self.device = torch.device(device)
        self.seq_len = 0

        self.yarn = YaRN4MRoPE(
            head_dim=self.cfg.head_dim,
            partial_rotary_factor=self.cfg.partial_rotary_factor,
            orig_max_pos=self.cfg.orig_max_pos,
            target_max_pos=self.cfg.target_max_pos,
            rope_theta=self.cfg.rope_theta,
        )
        self._popcnt_lut = _byte_popcnt_lut(self.device)

        # E8-KV orthogonal randomized Hadamard signs + per-layer anchored mean & phi-Shell codebook (0 extra b/elem!)
        self._e8_sign_k: torch.Tensor | None = None
        self._e8_sign_v: torch.Tensor | None = None
        if self.cfg.kv_mode == "e8_kv" and self.cfg.e8_randomized_hadamard:
            gk = torch.Generator(device="cpu").manual_seed(int(self.cfg.e8_seed))
            gv = torch.Generator(device="cpu").manual_seed(int(self.cfg.e8_seed) + 1)
            self._e8_sign_k = (torch.randint(0, 2, (self.cfg.head_dim,), generator=gk, dtype=torch.int8).float() * 2.0 - 1.0).to(self.device)
            self._e8_sign_v = (torch.randint(0, 2, (self.cfg.head_dim,), generator=gv, dtype=torch.int8).float() * 2.0 - 1.0).to(self.device)
        self._k_mean: torch.Tensor | None = None
        self._v_mean: torch.Tensor | None = None
        self._e8_v_codebook: torch.Tensor | None = None
        self._e8_v_shell_radii: tuple[float, float, float] | None = None

        # Pre-allocated geometrically growing backing buffers -> O(1) amortized append (NO O(N^2) torch.cat!)
        self._cap = 0
        self._buf_k_packed: torch.Tensor | None = None
        self._buf_k_scales: torch.Tensor | None = None
        self._buf_v_packed: torch.Tensor | None = None
        self._buf_v_scales: torch.Tensor | None = None
        self._buf_k_signs: torch.Tensor | None = None
        self._flat_dirty = False
        self._k_packed: torch.Tensor | None = None
        self._k_scales: torch.Tensor | None = None
        self._v_packed: torch.Tensor | None = None
        self._v_scales: torch.Tensor | None = None
        self._k_signs: torch.Tensor | None = None

    def _ensure_capacity(self, needed: int, kp: torch.Tensor, ks: torch.Tensor, vp: torch.Tensor, vs: torch.Tensor, ksign: torch.Tensor) -> None:
        if needed <= self._cap and self._buf_k_packed is not None:
            return
        new_cap = max(needed, max(256, self._cap * 2))
        h_kv = self.cfg.num_kv_heads
        nb_kp = torch.empty((h_kv, new_cap, kp.shape[-1]), dtype=kp.dtype, device=self.device)
        nb_ks = torch.empty((h_kv, new_cap, ks.shape[-1]), dtype=ks.dtype, device=self.device)
        nb_vp = torch.empty((h_kv, new_cap, vp.shape[-1]), dtype=vp.dtype, device=self.device)
        nb_vs = torch.empty((h_kv, new_cap, vs.shape[-1]), dtype=vs.dtype, device=self.device)
        nb_sn = torch.empty((h_kv, new_cap, ksign.shape[-1]), dtype=ksign.dtype, device=self.device)
        if self.seq_len > 0 and self._buf_k_packed is not None:
            nb_kp[:, : self.seq_len, :] = self._buf_k_packed[:, : self.seq_len, :]
            nb_ks[:, : self.seq_len, :] = self._buf_k_scales[:, : self.seq_len, :]
            nb_vp[:, : self.seq_len, :] = self._buf_v_packed[:, : self.seq_len, :]
            nb_vs[:, : self.seq_len, :] = self._buf_v_scales[:, : self.seq_len, :]
            nb_sn[:, : self.seq_len, :] = self._buf_k_signs[:, : self.seq_len, :]
        self._buf_k_packed, self._buf_k_scales = nb_kp, nb_ks
        self._buf_v_packed, self._buf_v_scales = nb_vp, nb_vs
        self._buf_k_signs = nb_sn
        self._cap = new_cap

    def _apply_yarn_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply exact float64-phase partial-rotary YaRN-4x RoPE to (H, T, D) tensor on device."""
        if not self.cfg.use_yarn_rope:
            return x
        return self.yarn.apply(x, positions.unsqueeze(0))

    @torch.no_grad()
    def append(self, k: torch.Tensor, v: torch.Tensor, *, start_pos: int | None = None) -> int:
        """Rotate new keys/values via YaRN + FWHT, pack to K4/V2 or E8-KV + 1-bit XNOR index, and append in O(T)."""
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
            raise ValueError(f"Expected k, v of shape (H_kv, T, D), got {tuple(k.shape)} vs {tuple(v.shape)}")
        h_kv, t_new, d = k.shape
        if h_kv != self.cfg.num_kv_heads or d != self.cfg.head_dim:
            raise ValueError(f"Shape mismatch: expected ({self.cfg.num_kv_heads}, T, {self.cfg.head_dim}), got {tuple(k.shape)}")

        pos0 = self.seq_len if start_pos is None else int(start_pos)
        positions = torch.arange(pos0, pos0 + t_new, device=self.device, dtype=torch.long)
        k_dev = k.to(device=self.device, dtype=torch.float32)
        v_dev = v.to(device=self.device, dtype=torch.float32)

        k_rope = self._apply_yarn_rope(k_dev, positions)
        if self.cfg.kv_mode == "e8_kv":
            if self.seq_len == 0 and self.cfg.e8_center_mean and int(t_new) >= 4:
                self._k_mean = k_rope.mean(dim=1, keepdim=True).contiguous()
                self._v_mean = v_dev.mean(dim=1, keepdim=True).contiguous()
            dk = (k_rope - self._k_mean) if self._k_mean is not None else k_rope
            dv = (v_dev - self._v_mean) if self._v_mean is not None else v_dev
            k_rot = fwht_torch(dk * self._e8_sign_k) if self._e8_sign_k is not None else fwht_torch(dk)
            v_rot = fwht_torch(dv * self._e8_sign_v) if self._e8_sign_v is not None else fwht_torch(dv)

            kp, ks = pack_k_e8_1p6bit(k_rot)
            vp, vs, cb, rads = pack_v_e8_phi_shell(
                v_rot,
                codebook=self._e8_v_codebook,
                orbit_mode=self.cfg.e8_v_orbit_mode,
                shell_radii=self._e8_v_shell_radii,
            )
            if self._e8_v_codebook is None:
                self._e8_v_codebook = cb
                self._e8_v_shell_radii = rads
            ksign = pack_sign_bits_u8(k_rot)
        else:
            k_rot = fwht_torch(k_rope)
            v_rot = fwht_torch(v_dev)
            kp, ks = pack_k_int4_groups(k_rot, self.cfg.group_size)
            vp, vs = pack_v_int2_groups(v_rot, self.cfg.group_size)
            ksign = pack_sign_bits_u8(k_rot)

        end = self.seq_len + int(t_new)
        self._ensure_capacity(end, kp, ks, vp, vs, ksign)
        assert self._buf_k_packed is not None and self._buf_k_scales is not None
        assert self._buf_v_packed is not None and self._buf_v_scales is not None
        assert self._buf_k_signs is not None
        self._buf_k_packed[:, self.seq_len : end, :] = kp
        self._buf_k_scales[:, self.seq_len : end, :] = ks
        self._buf_v_packed[:, self.seq_len : end, :] = vp
        self._buf_v_scales[:, self.seq_len : end, :] = vs
        self._buf_k_signs[:, self.seq_len : end, :] = ksign
        self.seq_len = end
        self._flat_dirty = True
        return self.seq_len

    def _materialize(self) -> None:
        if not self._flat_dirty and self._k_packed is not None:
            return
        assert self._buf_k_packed is not None and self._buf_k_scales is not None
        assert self._buf_v_packed is not None and self._buf_v_scales is not None
        assert self._buf_k_signs is not None
        # Zero-copy slice views into pre-allocated geometric backing buffer!
        self._k_packed = self._buf_k_packed[:, : self.seq_len, :]
        self._k_scales = self._buf_k_scales[:, : self.seq_len, :]
        self._v_packed = self._buf_v_packed[:, : self.seq_len, :]
        self._v_scales = self._buf_v_scales[:, : self.seq_len, :]
        self._k_signs = self._buf_k_signs[:, : self.seq_len, :]
        self._flat_dirty = False

    def _xnor_match_scores(self, q_signs_u8: torch.Tensor) -> torch.Tensor:
        """Compute exact 1-bit XNOR-POPCNT match counts in [0, D] between q_signs (H_q, D/8) & cached k_signs.

        Auto-dispatches to fused Blackwell Triton `popc.b32` kernel on CUDA when Triton is available;
        uses exact branchless 256-byte LUT POPCNT on CPU / non-Triton PyTorch (bit-for-bit identical!).
        """
        assert self._k_signs is not None
        h_q = q_signs_u8.shape[0]
        n_tok = self._k_signs.shape[1]
        d = self.cfg.head_dim

        if _TRITON_AVAILABLE and q_signs_u8.is_cuda and self._k_signs.is_cuda and (d % 64) == 0:
            n_words = d // 64
            q_i64 = q_signs_u8.contiguous().view(torch.int64).reshape(h_q, n_words)
            k_i64 = self._k_signs.contiguous().view(torch.int64).reshape(self.cfg.num_kv_heads, n_tok, n_words)
            out = torch.empty((h_q, n_tok), dtype=torch.int32, device=q_signs_u8.device)
            block_n = 256
            grid = (h_q, (n_tok + block_n - 1) // block_n)
            _triton_xnor_popcnt_kernel[grid](
                q_i64, k_i64, out,
                n_tokens=n_tok,
                n_words=n_words,
                gqa_group=self.gqa_group,
                head_dim=d,
                BLOCK_N=block_n,
            )
            return out

        # Bit-exact PyTorch fallback (broadcasted across GQA group without duplicating k_signs!)
        d_bytes = q_signs_u8.shape[-1]
        q_grp = q_signs_u8.view(self.cfg.num_kv_heads, self.gqa_group, 1, d_bytes)
        xor_bytes = torch.bitwise_xor(q_grp, self._k_signs.unsqueeze(1)).to(torch.int32)
        hamming = self._popcnt_lut.to(q_signs_u8.device)[xor_bytes].sum(dim=-1, dtype=torch.int32)
        return (d - hamming).reshape(h_q, n_tok)

    @torch.no_grad()
    def truncate(self, new_len: int) -> int:
        """O(1) zero-copy KV cache truncation for speculative decoding / MCTS backtracking."""
        target = max(0, min(int(new_len), self.seq_len))
        if target == self.seq_len:
            return self.seq_len
        self.seq_len = target
        if target == 0:
            self._k_mean = None
            self._v_mean = None
            self._e8_v_codebook = None
            self._e8_v_shell_radii = None
        self._flat_dirty = True
        if self._buf_k_packed is not None:
            self._materialize()
        return self.seq_len

    @torch.no_grad()
    def attend(
        self,
        q: torch.Tensor,
        *,
        position: int | None = None,
        exact_full_scan: bool = False,
        tile_size: int | None = None,
        force_torch: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run single-step decode GQA attention over up to 4M-16M tokens using ONLY 2 FWHTs per head!

        Args:
            q: (H_q, 1, D) or (H_q, D)
            position: absolute position index of q (defaults to seq_len - 1)
            exact_full_scan: if True, attends over all cached tokens (for accuracy verification);
                             if False, uses Sinks + Local Window + Top-B XNOR-POPCNT selection!
            tile_size: online-softmax tile size (O(tile_size) peak SRAM)
            force_torch: force exact PyTorch fallback even when CUDA Triton is available

        Returns:
            output: (H_q, D) float32 attention output
            telemetry: dict with transform savings, attended tokens, backend, and timing
        """
        if self.seq_len == 0:
            raise RuntimeError("Cache is empty; call append() before attend()")
        self._materialize()
        assert self._k_packed is not None and self._k_scales is not None
        assert self._v_packed is not None and self._v_scales is not None

        t0 = time.perf_counter()
        squeeze = q.ndim == 2
        q_3d = q.unsqueeze(1) if squeeze else q
        if q_3d.shape != (self.cfg.num_q_heads, 1, self.cfg.head_dim):
            raise ValueError(f"Expected q shape ({self.cfg.num_q_heads}, 1, {self.cfg.head_dim}), got {tuple(q_3d.shape)}")

        pos_val = (self.seq_len - 1) if position is None else int(position)
        pos_t = torch.tensor([pos_val], device=self.device, dtype=torch.long)
        q_dev = q_3d.to(device=self.device, dtype=torch.float32)

        # Transform #1 (ONLY forward FWHT on q!):
        q_rope = self._apply_yarn_rope(q_dev, pos_t)  # (H_q, 1, D)
        if self.cfg.kv_mode == "e8_kv" and self._e8_sign_k is not None:
            q_rot = fwht_torch(q_rope * self._e8_sign_k).squeeze(1)
        else:
            q_rot = fwht_torch(q_rope).squeeze(1)     # (H_q, D)

        n_tok = self.seq_len
        h_q = self.cfg.num_q_heads
        d = self.cfg.head_dim
        inv_sqrt_d = 1.0 / math.sqrt(float(d))

        if exact_full_scan or n_tok <= (self.cfg.n_sinks + self.cfg.local_window + self.cfg.top_b_distant):
            # Attend over all tokens directly in Hadamard domain (still ZERO inverse FWHT on K or V!)
            sel_indices = torch.arange(n_tok, device=self.device, dtype=torch.long).unsqueeze(0).expand(h_q, n_tok)
            xnor_used = False
        else:
            xnor_used = True
            q_signs = pack_sign_bits_u8(q_rot)                 # (H_q, D/8)
            matches = self._xnor_match_scores(q_signs)         # (H_q, N)
            n_sinks = min(self.cfg.n_sinks, n_tok)
            local_start = max(n_sinks, n_tok - self.cfg.local_window)
            # Exclude sinks & local window from distant Top-B competition so slots aren't duplicated
            dist_scores = matches.clone()
            dist_scores[:, :n_sinks] = -1
            dist_scores[:, local_start:] = -1
            b_k = min(self.cfg.top_b_distant, max(0, local_start - n_sinks))
            parts = []
            if n_sinks > 0:
                parts.append(torch.arange(0, n_sinks, device=self.device).unsqueeze(0).expand(h_q, -1))
            if b_k > 0:
                _, top_idx = torch.topk(dist_scores, k=b_k, dim=-1, largest=True, sorted=False)
                parts.append(top_idx)
            if local_start < n_tok:
                parts.append(torch.arange(local_start, n_tok, device=self.device).unsqueeze(0).expand(h_q, -1))
            sel_indices = torch.cat(parts, dim=-1)  # (H_q, M_attended)

        m_att = int(sel_indices.shape[1])
        kv_head_base = torch.arange(h_q, device=self.device) // self.gqa_group
        e8_backend: str | None = None

        if self.cfg.kv_mode == "e8_kv":
            assert self._e8_v_codebook is not None
            out_rot, e8_meta = triton_e8_kv_flash_decode(
                q_rot,
                sel_indices,
                self._k_packed,
                self._k_scales,
                self._v_packed,
                self._v_scales,
                self._e8_v_codebook,
                gqa_group=self.gqa_group,
                head_dim=d,
                tile_size=int(tile_size) if (tile_size is not None and int(tile_size) > 0) else 64,
                force_torch=force_torch,
            )
            flash_tiles_used = int(e8_meta["flash_tiles"])
            e8_backend = str(e8_meta["backend"])
            # Transform #2 (ONLY inverse FWHT on the single output vector per head!):
            out = fwht_torch(out_rot)
            if self._e8_sign_v is not None:
                out = out * self._e8_sign_v
            if self._v_mean is not None:
                out = out + self._v_mean.squeeze(1).repeat_interleave(self.gqa_group, dim=0)
        elif tile_size is not None and int(tile_size) > 0 and m_att > int(tile_size):
            # Exact FlashAttention-3 / Milakov-Gimelshein Online-Softmax Tiling inside Hadamard domain!
            # Peak dequantized K/V SRAM is O(tile_size) regardless of how large M_attended is!
            ts = int(tile_size)
            m_run = torch.full((h_q,), -float("inf"), dtype=torch.float32, device=self.device)
            l_run = torch.zeros((h_q,), dtype=torch.float32, device=self.device)
            o_run = torch.zeros((h_q, d), dtype=torch.float32, device=self.device)
            n_tiles = 0
            for t_start in range(0, m_att, ts):
                t_end = min(m_att, t_start + ts)
                n_tiles += 1
                idx_t = sel_indices[:, t_start:t_end]                        # (H_q, B_t)
                kvh_t = kv_head_base.unsqueeze(1).expand(h_q, t_end - t_start)
                k_tile = unpack_k_int4_groups(self._k_packed[kvh_t, idx_t], self._k_scales[kvh_t, idx_t], self.cfg.group_size)
                v_tile = unpack_v_int2_groups(self._v_packed[kvh_t, idx_t], self._v_scales[kvh_t, idx_t], self.cfg.group_size)
                s_tile = torch.einsum("hd,hbd->hb", q_rot, k_tile) * inv_sqrt_d
                m_tile = s_tile.amax(dim=-1)
                m_new = torch.maximum(m_run, m_tile)
                exp_old = torch.exp((m_run - m_new).clamp(-80.0, 0.0))
                p_tile = torch.exp((s_tile - m_new.unsqueeze(-1)).clamp(-80.0, 0.0))
                l_new = l_run * exp_old + p_tile.sum(dim=-1)
                o_run = o_run * exp_old.unsqueeze(-1) + torch.einsum("hb,hbd->hd", p_tile, v_tile)
                m_run = m_new
                l_run = l_new
            out_rot = o_run / l_run.clamp_min(1e-12).unsqueeze(-1)
            flash_tiles_used = n_tiles
            out = fwht_torch(out_rot)
        else:
            # Gather ONLY the M_attended packed K4/V2 rows per query head (H_q, M, ...)
            kv_head_ids = kv_head_base.unsqueeze(1).expand(h_q, m_att)
            kp_sel = self._k_packed[kv_head_ids, sel_indices]  # (H_q, M, D/2)
            ks_sel = self._k_scales[kv_head_ids, sel_indices]  # (H_q, M, D/G)
            vp_sel = self._v_packed[kv_head_ids, sel_indices]  # (H_q, M, D/4)
            vs_sel = self._v_scales[kv_head_ids, sel_indices]  # (H_q, M, D/G)

            # Dequantize inside Hadamard domain — ZERO inverse FWHT on K or V!
            k_rot_sel = unpack_k_int4_groups(kp_sel, ks_sel, self.cfg.group_size)  # (H_q, M, D)
            v_rot_sel = unpack_v_int2_groups(vp_sel, vs_sel, self.cfg.group_size)  # (H_q, M, D)

            # Exact orthogonal inner product: (H q)^T (H k) == q^T k!
            logits = torch.einsum("hd,hmd->hm", q_rot, k_rot_sel) * inv_sqrt_d
            attn = F.softmax(logits, dim=-1)
            # Exact linear aggregation in Hadamard domain: sum_j a_j (H v_j)
            out_rot = torch.einsum("hm,hmd->hd", attn, v_rot_sel)
            flash_tiles_used = 1
            out = fwht_torch(out_rot)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        naive_fwhts_per_head = 2 * m_att
        actual_fwhts_per_head = 2
        telemetry = {
            "kv_mode": self.cfg.kv_mode,
            "e8_kv_active": self.cfg.kv_mode == "e8_kv",
            "e8_v_shell_radii": self._e8_v_shell_radii,
            "e8_flash_decode_backend": e8_backend,
            "seq_len": n_tok,
            "attended_tokens": m_att,
            "flash_online_softmax_tiles": flash_tiles_used,
            "xnor_prefilter_used": xnor_used,
            "triton_cuda_active": bool(_TRITON_AVAILABLE and self.device.type == "cuda" and not force_torch),
            "fwhts_per_head_actual": actual_fwhts_per_head,
            "fwhts_per_head_naive": naive_fwhts_per_head,
            "fwht_compute_reduction_x": round(naive_fwhts_per_head / float(actual_fwhts_per_head), 1),
            "elapsed_ms": round(elapsed_ms, 3),
            "selected_indices_head0_sample": sel_indices[0, :8].tolist(),
        }
        return (out if squeeze else out.unsqueeze(1)), telemetry

    def memory_report(self, *, full_attn_layers: int = 10) -> dict[str, Any]:
        """Exact byte accounting for current cache and linear extrapolation to 1M, 4M, 8M & 16M tokens."""
        if self.seq_len == 0:
            raise RuntimeError("Cache is empty; call append() before memory_report()")
        self._materialize()
        assert self._k_packed is not None and self._k_scales is not None
        assert self._v_packed is not None and self._v_scales is not None
        assert self._k_signs is not None
        k_bytes = (
            self._k_packed.numel() * self._k_packed.element_size()
            + self._k_scales.numel() * self._k_scales.element_size()
        )
        v_bytes = (
            self._v_packed.numel() * self._v_packed.element_size()
            + self._v_scales.numel() * self._v_scales.element_size()
        )
        sign_bytes = self._k_signs.numel() * self._k_signs.element_size()
        kv_only_bytes = k_bytes + v_bytes
        layer_bytes = kv_only_bytes + sign_bytes

        n_tok = max(1, self.seq_len)
        bytes_per_tok_per_layer = layer_bytes / n_tok
        kv_only_per_tok_per_layer = kv_only_bytes / n_tok
        elems_per_tok_per_layer = self.cfg.num_kv_heads * self.cfg.head_dim
        fp16_bytes_per_tok_per_layer = 2 * elems_per_tok_per_layer * 2
        k4v2_kv_per_head = (self.cfg.head_dim // 2) + (self.cfg.head_dim // 4) + 2 * (self.cfg.head_dim // self.cfg.group_size) * 2
        k4v2_kv_per_tok_per_layer = k4v2_kv_per_head * self.cfg.num_kv_heads
        gib = 1024.0 ** 3
        return {
            "kv_mode": self.cfg.kv_mode,
            "seq_len": self.seq_len,
            "layer_bytes_actual": int(layer_bytes),
            "kv_vectors_bytes_actual": int(kv_only_bytes),
            "bytes_per_tok_per_layer": round(bytes_per_tok_per_layer, 2),
            "kv_vectors_bytes_per_tok_per_layer": round(kv_only_per_tok_per_layer, 2),
            "k_bits_per_elem": round(8.0 * (k_bytes / n_tok) / float(elems_per_tok_per_layer), 4),
            "v_bits_per_elem": round(8.0 * (v_bytes / n_tok) / float(elems_per_tok_per_layer), 4),
            "kv_vectors_bits_per_elem": round(8.0 * kv_only_per_tok_per_layer / float(elems_per_tok_per_layer), 4),
            "fp16_bytes_per_tok_per_layer": fp16_bytes_per_tok_per_layer,
            "compression_vs_fp16_incl_xnor_index": round(
                fp16_bytes_per_tok_per_layer / max(1.0, bytes_per_tok_per_layer), 3
            ),
            "kv_vectors_compression_vs_fp16_x": round(
                fp16_bytes_per_tok_per_layer / max(1.0, kv_only_per_tok_per_layer), 3
            ),
            "kv_vectors_compression_vs_k4v2_x": round(
                k4v2_kv_per_tok_per_layer / max(1.0, kv_only_per_tok_per_layer), 3
            ),
            "projected_1m_10layers_gib": round(
                bytes_per_tok_per_layer * 1_048_576 * full_attn_layers / gib, 3
            ),
            "projected_4m_10layers_gib": round(
                bytes_per_tok_per_layer * 4_194_304 * full_attn_layers / gib, 3
            ),
            "projected_4m_kv_only_10layers_gib": round(
                kv_only_per_tok_per_layer * 4_194_304 * full_attn_layers / gib, 3
            ),
            "projected_8m_10layers_gib": round(
                bytes_per_tok_per_layer * 8_388_608 * full_attn_layers / gib, 3
            ),
            "projected_8m_kv_only_10layers_gib": round(
                kv_only_per_tok_per_layer * 8_388_608 * full_attn_layers / gib, 3
            ),
            "projected_16m_10layers_gib": round(
                bytes_per_tok_per_layer * 16_777_216 * full_attn_layers / gib, 3
            ),
            "projected_16m_kv_only_10layers_gib": round(
                kv_only_per_tok_per_layer * 16_777_216 * full_attn_layers / gib, 3
            ),
            "xnor_index_only_4m_10layers_gib": round(
                (self.cfg.num_kv_heads * (self.cfg.head_dim // 8)) * 4_194_304 * full_attn_layers / gib, 3
            ),
        }
