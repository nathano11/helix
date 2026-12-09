"""Wave 21B: Exact Native `Qwen4MoeForCausalLM` Compressed Blackwell Runtime.

Executes compressed `Qwen4-35B-A3B-E8` checkpoints (`helix.adaptive_moe_hybrid.v1`,
30 GatedDeltaNet `linear_attention` layers + 10 QSA `indexed_attention`/`full_attention`
layers + 256 experts/layer + `shared_expert` + `hc_count=4` hyper-connections +
128-shard Per-Layer N-Gram Embedding PLE + partial interleaved mRoPE `0.25` +
`248,320` vocab via offline `tiktoken.model`) directly inside HuggingFace's exact
native `transformers.models.qwen4_moe.Qwen4MoeForCausalLM` architecture on NVIDIA
Blackwell (`sm_120a` RTX 5090 / `sm_121a` DGX Spark GB10):

  1. `Qwen4CompressedE8Experts(nn.Module)`:
     Exact drop-in replacement for `Qwen4MoeTextExperts` (`layer.mlp.experts`) backed
     by `HybridE8CompressedMoELayer`:
       - Top-M Hero (`NVFP4 + Hessian SVD`): `ActivationWeightedHessianSVDTower.matmul`
         (`triton_fwht_nvfp4_lorc_gemv` with native `F8_E4M3` micro-scales).
       - Middle Warm (`E8-2bit` / `E8-1.6bit` / `E8-1bit` or `NVFP4`):
         `triton_fwht_e8_gemv` (zero-LUT Blackwell register GEMV).
       - Cold (`PackedColdTANSE8MoEGroup`, `e8_tans_ldlq` / `e8_1p6bit` / `e8_1bit`):
         100% GPU-resident 32-way warp-parallel Triton `tANS` decode
         (`tans_decode_e8_codes(..., backend="triton")`) -> `triton_fwht_e8_gemv`
         (or Zero-HBM `triton_fused_tans_e8_gemv` for `e8_1bit`), with pre-unpacked
         shared `W_mean` and per-token deduplicated `(W_mean, V_shared)` projections
         and ZERO CPU<->GPU bounce!
  2. `Qwen4CompressedPLEModule(nn.Module)`:
     Exact drop-in replacement for Qwen4's 128-shard `ngram_embedding` PLE lookup table
     (`160,003,584 x 128`, ~38.15 GiB BF16 -> ~1.55 GiB compressed on CPU RAM) using
     `O(1)` random-access chunk decode (`lookup_cold_rows_e8_tans`) and transferring
     ONLY the fetched rows (`~4 KiB/token`) to GPU.
  3. `load_native_qwen4_e8_model(model_dir, device="cuda:0", kv_tier="10b")`:
     Instantiates `Qwen4MoeForCausalLM` on `meta` device (`0 B` peak init), stream-loads
     all compressed layers & global shards, verifies 0 missing critical backbone keys
     and 0 lingering `meta` tensors, frees cached CUDA blocks (`< 24 GiB` VRAM on
     RTX 5090), and exposes `.generate_chat(messages, ...)` via offline pure `tiktoken`.
"""
from __future__ import annotations

import base64
import bisect
from collections import OrderedDict
import copy
import dataclasses
from dataclasses import dataclass, field
import gc
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any, Iterator, Sequence
import weakref

if TYPE_CHECKING:
    import torch
    from torch import nn

logger = logging.getLogger(__name__)

VERSION: str = "wave21b-qwen4-e8-native-v2"
VALID_KV_TIERS: tuple[str, ...] = ("10b", "1b", "100m", "dynamic")
KV_TIER_INFO: dict[str, tuple[str, int]] = {
    "10b": ("HelixTenBillionMemoryEngine+DynamicCache", 10_000_000_000),
    "1b": ("BillionTokenKVPyramid+DynamicCache", 1_000_000_000),
    "100m": ("FractalKV100M+DynamicCache", 100_000_000),
    "dynamic": ("Qwen4DynamicCache", 1_048_576),
}

_AUX_SKIP_PREFIXES: tuple[str, ...] = (
    "visual.",
    "model.visual.",
    "mtp.",
    "model.mtp.",
    "audio.",
    "model.audio.",
    "vision_encoder.",
    "vision_tower.",
    "model.vision_encoder.",
    "model.vision_tower.",
    "omni_cortex.",
    "wild_cortex.",
    "voice_identity.",
)

_PLE_SHARD_RE = re.compile(
    r"^(?P<base>.+?\.ngram_embedding)\.shard_(?P<idx>\d+)\.weight$"
)

# =============================================================================
# Lazy Imports (zero heavy imports at module load time)
# =============================================================================
_TORCH: Any = None
_NN_CLASSES_CACHE: dict[str, type] = {}
_FAST_TRITON_KERNELS: dict[str, Any] = {}
_BASE3_LUT_CACHE: dict[str, Any] = {}
_E8_256_CB_CACHE: dict[str, Any] = {}


def _get_base3_lut(device: Any) -> Any:
    """Return cached 256-entry GPU LUT mapping byte `b in [0, 242]` -> 5 packed 2-bit trits (10 bits)."""
    key = str(device)
    cached = _BASE3_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    torch = _get_torch()
    lut = torch.zeros((256,), dtype=torch.int32, device="cpu")
    for b in range(243):
        v = b
        packed = 0
        for j in range(5):
            packed |= (v % 3) << (2 * j)
            v //= 3
        lut[b] = packed
    lut_dev = lut.to(device=device).contiguous()
    _BASE3_LUT_CACHE[key] = lut_dev
    return lut_dev


def _build_fast_triton_kernels() -> dict[str, Any]:
    """Lazily compile & cache Wave 22D Blackwell decode kernels (zero top-level torch/triton import!)."""
    if _FAST_TRITON_KERNELS:
        return _FAST_TRITON_KERNELS
    if not _get_triton_available():
        return _FAST_TRITON_KERNELS

    try:
        import triton  # type: ignore[import-not-found]
        import triton.language as tl  # type: ignore[import-not-found]
        from .blackwell_triton_kernels import _triton_e8_voronoi_snap_inline
    except Exception:
        return _FAST_TRITON_KERNELS

    @triton.jit
    def _triton_fast_vec_e8_1p6bit_gemv_kernel(
        packed_b3_ptr,
        lut_ptr,
        row_scales_ptr,
        x_rot_ptr,
        u_ptr,
        z_ptr,
        bias_ptr,
        y_ptr,
        M,
        b_per_row,
        num_bytes,
        R,
        shift_val,
        stride_xb,
        stride_um,
        stride_zb,
        stride_yb,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_TOWER: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Vectorized BLOCK_V E8-1.6bit GEMV with 243-entry L1 base-3 LUT & zero 64-bit divisions."""
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        row_base_t = offs_m.to(tl.int64) * (b_per_row * 8)
        nb64 = num_bytes.to(tl.int64)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            base_t = row_base_t[:, None] + (v_idx[None, :].to(tl.int64) * 8)
            b0 = ((base_t * 0xCCCCCCCD) >> 34).to(tl.int64)
            rem = (base_t - b0 * 5).to(tl.int32)

            mv_mask = mask_m[:, None] & mask_v[None, :]
            raw0 = tl.load(packed_b3_ptr + b0, mask=mv_mask & (b0 < nb64), other=0).to(tl.int32)
            raw1 = tl.load(packed_b3_ptr + b0 + 1, mask=mv_mask & ((b0 + 1) < nb64), other=0).to(tl.int32)
            raw2 = tl.load(packed_b3_ptr + b0 + 2, mask=mv_mask & ((b0 + 2) < nb64), other=0).to(tl.int32)

            p0 = tl.load(lut_ptr + raw0)
            p1 = tl.load(lut_ptr + raw1)
            p2 = tl.load(lut_ptr + raw2)
            trits15 = p0 | (p1 << 10) | (p2 << 20)
            code16_1d = tl.reshape((trits15 >> (2 * rem)) & 0xFFFF, (BLOCK_M * BLOCK_V,))

            k_cur = ((code16_1d[:, None] >> (2 * o8)) & 3).to(tl.float32)
            k_next = ((code16_1d[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            k7 = ((code16_1d >> 14) & 3).to(tl.float32)[:, None]

            z = tl.where(
                o8 == 0,
                2.0 * k_cur - k_next,
                tl.where(o8 < 6, k_cur - k_next, tl.where(o8 == 6, k_cur, 0.0)),
            ) + 0.5 * k7
            c_vor_2d = _triton_e8_voronoi_snap_inline(z, offs_8, 1.0 / 3.0, 3.0) + shift_val
            c_vor = tl.reshape(c_vor_2d, (BLOCK_M, BLOCK_V, 8))

            x_tile = tl.load(
                x_rot_ptr + pid_b * stride_xb + v_idx[:, None] * 8 + offs_8[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(mask_v[None, :, None], c_vor * x_tile[None, :, :], 0.0)
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)

        r_scale = tl.load(row_scales_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * r_scale
        if HAS_TOWER:
            offs_r = tl.arange(0, BLOCK_R)
            mask_r = offs_r < R
            z_vec = tl.load(z_ptr + pid_b * stride_zb + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            u_tile = tl.load(
                u_ptr + offs_m[:, None] * stride_um + offs_r[None, :],
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(u_tile * z_vec[None, :], axis=1)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_b * stride_yb + offs_m, acc, mask=mask_m)

    @triton.jit
    def _triton_fast_vec_e8_2bit_gemv_kernel(
        codes_ptr,
        row_scales_ptr,
        x_rot_ptr,
        u_ptr,
        z_ptr,
        bias_ptr,
        y_ptr,
        M,
        b_per_row,
        R,
        shift_val,
        stride_cm,
        stride_xb,
        stride_um,
        stride_zb,
        stride_yb,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_TOWER: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Vectorized BLOCK_V E8-2bit GEMV processing BLOCK_V E8 blocks in parallel per loop step."""
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            code16 = tl.load(
                codes_ptr + offs_m[:, None] * stride_cm + v_idx[None, :],
                mask=mask_m[:, None] & mask_v[None, :],
                other=0,
            ).to(tl.int32) & 0xFFFF
            code16_1d = tl.reshape(code16, (BLOCK_M * BLOCK_V,))

            k_cur = ((code16_1d[:, None] >> (2 * o8)) & 3).to(tl.float32)
            k_next = ((code16_1d[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            k7 = ((code16_1d >> 14) & 3).to(tl.float32)[:, None]

            z = tl.where(
                o8 == 0,
                2.0 * k_cur - k_next,
                tl.where(o8 < 6, k_cur - k_next, tl.where(o8 == 6, k_cur, 0.0)),
            ) + 0.5 * k7
            c_vor_2d = _triton_e8_voronoi_snap_inline(z, offs_8, 0.25, 4.0) + shift_val
            c_vor = tl.reshape(c_vor_2d, (BLOCK_M, BLOCK_V, 8))

            x_tile = tl.load(
                x_rot_ptr + pid_b * stride_xb + v_idx[:, None] * 8 + offs_8[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(mask_v[None, :, None], c_vor * x_tile[None, :, :], 0.0)
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)

        r_scale = tl.load(row_scales_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * r_scale
        if HAS_TOWER:
            offs_r = tl.arange(0, BLOCK_R)
            mask_r = offs_r < R
            z_vec = tl.load(z_ptr + pid_b * stride_zb + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            u_tile = tl.load(
                u_ptr + offs_m[:, None] * stride_um + offs_r[None, :],
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(u_tile * z_vec[None, :], axis=1)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_b * stride_yb + offs_m, acc, mask=mask_m)

    @triton.jit
    def _triton_ple_selected_chunks_decode_kernel(
        all_tables_ptr,     # (NUM_SHARDS, TABLE_SIZE) int32 GPU-resident once (~2 MiB total!)
        shard_ids_ptr,      # (C,) int64 shard id for each selected chunk
        bitstream_ptr,      # flat packed int32 words for all C selected chunks (+ 2 zero guard words)
        bs_word_offs_ptr,   # (C,) int64 word start offset in bitstream_ptr for each chunk
        init_states_ptr,    # (C, 32) int32
        rel_bit_offs_ptr,   # (C, 32) int64
        lane_counts_ptr,    # (C, 32) int32
        stop_steps_ptr,     # (C,) int32 (early-stop step for this chunk!)
        out_buf_ptr,        # (C, max_out_len) uint8
        max_out_len,        # runtime int64 stride (0 recompilations!)
        TABLE_SIZE: tl.constexpr,
        NUM_LANES: tl.constexpr,
    ):
        """32-lane warp-parallel GPU tANS selected-chunk decoder for CPU-resident PLE shards."""
        cid = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, NUM_LANES).to(tl.int64)
        sid = tl.load(shard_ids_ptr + cid).to(tl.int64)
        tbl_base = sid * TABLE_SIZE
        bs_base = tl.load(bs_word_offs_ptr + cid).to(tl.int64)
        out_base = cid * max_out_len.to(tl.int64)

        state = tl.load(init_states_ptr + cid * NUM_LANES + lane).to(tl.int64)
        bit_pos = tl.load(rel_bit_offs_ptr + cid * NUM_LANES + lane).to(tl.int64)
        sym_cnt = tl.load(lane_counts_ptr + cid * NUM_LANES + lane).to(tl.int32)
        n_steps = tl.load(stop_steps_ptr + cid).to(tl.int32)

        for step in range(0, n_steps):
            active = step < sym_cnt
            entry = tl.load(all_tables_ptr + tbl_base + state, mask=active, other=0).to(tl.uint32)
            sym = (entry & 0xFF).to(tl.uint8)
            nb = ((entry >> 8) & 0x0F).to(tl.uint64)
            new_base = ((entry >> 12) & 0xFFF).to(tl.int64)

            w_idx = bs_base + (bit_pos >> 5)
            b_off = (bit_pos & 31).to(tl.uint64)
            w0 = tl.load(bitstream_ptr + w_idx, mask=active, other=0).to(tl.uint32).to(tl.uint64)
            w1 = tl.load(bitstream_ptr + w_idx + 1, mask=active, other=0).to(tl.uint32).to(tl.uint64)
            raw64 = w0 | (w1 << 32)
            mask_bits = (tl.full((), 1, dtype=tl.uint64) << nb) - 1
            bits = ((raw64 >> b_off) & mask_bits).to(tl.int64)

            tl.store(out_buf_ptr + out_base + step * NUM_LANES + lane, sym, mask=active)
            state = tl.where(active, new_base + bits, state)
            bit_pos = tl.where(active, bit_pos + nb.to(tl.int64), bit_pos)

    @triton.jit
    def _triton_causal_conv1d_update_k4_kernel(
        x_ptr,      # (B, C)
        state_ptr,  # (B, C, 4) updated in-place!
        w_ptr,      # (C, 4)
        out_ptr,    # (B, C)
        B,
        C,
        APPLY_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused in-place 4-tap depthwise causal conv1d update + SiLU for Gated-DeltaNet decode."""
        pid_c = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        bc = pid_b * C + offs_c
        s_base = bc * 4
        w_base = offs_c * 4

        s1 = tl.load(state_ptr + s_base + 1, mask=mask_c, other=0.0).to(tl.float32)
        s2 = tl.load(state_ptr + s_base + 2, mask=mask_c, other=0.0).to(tl.float32)
        s3 = tl.load(state_ptr + s_base + 3, mask=mask_c, other=0.0).to(tl.float32)
        x_new = tl.load(x_ptr + bc, mask=mask_c, other=0.0).to(tl.float32)

        tl.store(state_ptr + s_base + 0, s1, mask=mask_c)
        tl.store(state_ptr + s_base + 1, s2, mask=mask_c)
        tl.store(state_ptr + s_base + 2, s3, mask=mask_c)
        tl.store(state_ptr + s_base + 3, x_new, mask=mask_c)

        w0 = tl.load(w_ptr + w_base + 0, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + w_base + 1, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + w_base + 2, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + w_base + 3, mask=mask_c, other=0.0).to(tl.float32)

        acc = s1 * w0 + s2 * w1 + s3 * w2 + x_new * w3
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + bc, acc, mask=mask_c)

    @triton.jit
    def _triton_batched_blocked_fwht_kernel(
        x_ptr,          # (1, N) if X_SHARED else (K, N)
        eff_signs_ptr,  # (N_EXP, N) float32
        cidx_ptr,       # (K,) int32
        out_ptr,        # (K, N) float32
        N,
        n_blocks,
        X_SHARED: tl.constexpr,
        BLOCK_H: tl.constexpr,
        LOG2_B: tl.constexpr,
        INV_SQRT_B: tl.constexpr,
    ):
        """Batched K-expert blocked signed FWHT (`grid=(K, N // BLOCK_H)`)."""
        pid_k = tl.program_id(0)
        pid_blk = tl.program_id(1)
        cidx = tl.load(cidx_ptr + pid_k)
        offs = tl.arange(0, BLOCK_H)
        col_offs = pid_blk * BLOCK_H + offs

        x_row = 0 if X_SHARED else pid_k
        x = tl.load(x_ptr + x_row * N + col_offs).to(tl.float32)
        s = tl.load(eff_signs_ptr + cidx * N + col_offs).to(tl.float32)
        v = x * s

        for stage in tl.static_range(0, LOG2_B):
            stride = 1 << stage
            partner = offs ^ stride
            v_p = tl.gather(v, partner, axis=0)
            is_hi = (offs & stride) != 0
            v = tl.where(is_hi, v_p - v, v + v_p)

        v = v * INV_SQRT_B
        tl.store(out_ptr + pid_k * N + col_offs, v)

    @triton.jit
    def _triton_batched_e8_1p6bit_gemv_kernel(
        code_pool_ptr,   # (SLOTS, slot_stride) uint8
        lut_ptr,         # (256,) int32
        rscales_ptr,     # (N_EXP, M) fp16/fp32
        shifts_ptr,      # (N_EXP,) float32
        cores_ptr,       # (N_EXP, R) float32
        u_shared_ptr,    # (M, R) bf16/fp32
        v_proj_ptr,      # (1, R) if V_SHARED else (K, R) float32
        bias_ptr,        # (1, M) if V_SHARED else (K, M) float32
        x_rot_ptr,       # (K, N_pad) float32
        cidx_ptr,        # (K,) int32
        slot_ptr,        # (K,) int32
        y_ptr,           # (K, M) float32
        M,
        b_per_row,
        slot_stride,
        num_bytes,
        R,
        N_pad,
        V_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Batched K-expert Cold E8-1.6bit GEMV + fused shared basis `(v_proj * core) @ U^T + bias`."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        slot = tl.load(slot_ptr + pid_k).to(tl.int64)
        code_base = slot * slot_stride.to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_val = tl.load(shifts_ptr + cidx).to(tl.float32)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        row_base_t = offs_m.to(tl.int64) * (b_per_row * 8)
        nb64 = num_bytes.to(tl.int64)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            base_t = row_base_t[:, None] + (v_idx[None, :].to(tl.int64) * 8)
            b0 = ((base_t * 0xCCCCCCCD) >> 34).to(tl.int64)
            rem = (base_t - b0 * 5).to(tl.int32)

            mv_mask = mask_m[:, None] & mask_v[None, :]
            raw0 = tl.load(code_pool_ptr + code_base + b0, mask=mv_mask & (b0 < nb64), other=0).to(tl.int32)
            raw1 = tl.load(code_pool_ptr + code_base + b0 + 1, mask=mv_mask & ((b0 + 1) < nb64), other=0).to(tl.int32)
            raw2 = tl.load(code_pool_ptr + code_base + b0 + 2, mask=mv_mask & ((b0 + 2) < nb64), other=0).to(tl.int32)

            p0 = tl.load(lut_ptr + raw0)
            p1 = tl.load(lut_ptr + raw1)
            p2 = tl.load(lut_ptr + raw2)
            trits15 = p0 | (p1 << 10) | (p2 << 20)
            code16_1d = tl.reshape((trits15 >> (2 * rem)) & 0xFFFF, (BLOCK_M * BLOCK_V,))

            k_cur = ((code16_1d[:, None] >> (2 * o8)) & 3).to(tl.float32)
            k_next = ((code16_1d[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            k7 = ((code16_1d >> 14) & 3).to(tl.float32)[:, None]

            z = tl.where(
                o8 == 0,
                2.0 * k_cur - k_next,
                tl.where(o8 < 6, k_cur - k_next, tl.where(o8 == 6, k_cur, 0.0)),
            ) + 0.5 * k7
            c_vor_2d = _triton_e8_voronoi_snap_inline(z, offs_8, 1.0 / 3.0, 3.0) + shift_val
            c_vor = tl.reshape(c_vor_2d, (BLOCK_M, BLOCK_V, 8))

            x_tile = tl.load(
                x_rot_ptr + pid_k * N_pad + v_idx[:, None] * 8 + offs_8[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(mask_v[None, :, None], c_vor * x_tile[None, :, :], 0.0)
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)

        r_scale = tl.load(rscales_ptr + cidx * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * r_scale

        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < R
        v_row = 0 if V_SHARED else pid_k
        vp = tl.load(v_proj_ptr + v_row * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        cr = tl.load(cores_ptr + cidx * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        z_vec = vp * cr
        u_tile = tl.load(
            u_shared_ptr + offs_m[:, None] * R + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(u_tile * z_vec[None, :], axis=1)
        acc += tl.load(bias_ptr + v_row * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_k * M + offs_m, acc, mask=mask_m)

    @triton.jit
    def _triton_batched_e8_2bit_gemv_kernel(
        codes_tbl_ptr,   # (N_EXP, M, b_per_row) uint16
        rscales_ptr,     # (N_EXP, M) fp16/fp32
        shifts_ptr,      # (N_EXP,) float32
        u_tbl_ptr,       # (N_EXP, M, R) bf16/fp32 (dummy if not HAS_TOWER)
        z_ptr,           # (K, R) float32 (dummy if not HAS_TOWER)
        x_rot_ptr,       # (K, N_pad) float32
        cidx_ptr,        # (K,) int32
        y_ptr,           # (K, M) float32
        M,
        b_per_row,
        R,
        N_pad,
        HAS_TOWER: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Batched K-expert Warm E8-2bit GEMV + fused per-expert SVD tower epilogue."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_val = tl.load(shifts_ptr + cidx).to(tl.float32)
        code_base = cidx * (M.to(tl.int64) * b_per_row.to(tl.int64))
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            code16 = tl.load(
                codes_tbl_ptr + code_base + offs_m[:, None].to(tl.int64) * b_per_row + v_idx[None, :].to(tl.int64),
                mask=mask_m[:, None] & mask_v[None, :],
                other=0,
            ).to(tl.int32) & 0xFFFF
            code16_1d = tl.reshape(code16, (BLOCK_M * BLOCK_V,))

            k_cur = ((code16_1d[:, None] >> (2 * o8)) & 3).to(tl.float32)
            k_next = ((code16_1d[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            k7 = ((code16_1d >> 14) & 3).to(tl.float32)[:, None]

            z = tl.where(
                o8 == 0,
                2.0 * k_cur - k_next,
                tl.where(o8 < 6, k_cur - k_next, tl.where(o8 == 6, k_cur, 0.0)),
            ) + 0.5 * k7
            c_vor_2d = _triton_e8_voronoi_snap_inline(z, offs_8, 0.25, 4.0) + shift_val
            c_vor = tl.reshape(c_vor_2d, (BLOCK_M, BLOCK_V, 8))

            x_tile = tl.load(
                x_rot_ptr + pid_k * N_pad + v_idx[:, None] * 8 + offs_8[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(mask_v[None, :, None], c_vor * x_tile[None, :, :], 0.0)
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)

        r_scale = tl.load(rscales_ptr + cidx * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * r_scale

        if HAS_TOWER:
            offs_r = tl.arange(0, BLOCK_R)
            mask_r = offs_r < R
            z_vec = tl.load(z_ptr + pid_k * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            u_base = cidx * (M.to(tl.int64) * R.to(tl.int64))
            u_tile = tl.load(
                u_tbl_ptr + u_base + offs_m[:, None].to(tl.int64) * R + offs_r[None, :].to(tl.int64),
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(u_tile * z_vec[None, :], axis=1)

        tl.store(y_ptr + pid_k * M + offs_m, acc, mask=mask_m)

    _FAST_TRITON_KERNELS["e8_1p6bit_vec_gemv"] = _triton_fast_vec_e8_1p6bit_gemv_kernel
    _FAST_TRITON_KERNELS["e8_2bit_vec_gemv"] = _triton_fast_vec_e8_2bit_gemv_kernel
    _FAST_TRITON_KERNELS["batched_blocked_fwht"] = _triton_batched_blocked_fwht_kernel
    _FAST_TRITON_KERNELS["batched_e8_1p6bit_gemv"] = _triton_batched_e8_1p6bit_gemv_kernel
    _FAST_TRITON_KERNELS["batched_e8_2bit_gemv"] = _triton_batched_e8_2bit_gemv_kernel
    _FAST_TRITON_KERNELS["ple_selected_chunks"] = _triton_ple_selected_chunks_decode_kernel
    _FAST_TRITON_KERNELS["causal_conv1d_k4"] = _triton_causal_conv1d_update_k4_kernel
    return _FAST_TRITON_KERNELS


def _get_torch() -> Any:
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_triton_available() -> bool:
    try:
        from .blackwell_triton_kernels import TRITON_AVAILABLE, get_triton_backend_mode

        return bool(TRITON_AVAILABLE and get_triton_backend_mode() != "unavailable")
    except Exception:
        return False


def is_native_qwen4_available() -> bool:
    """Return True if `transformers.models.qwen4_moe` is installed in the active environment."""
    try:
        import importlib.util

        return importlib.util.find_spec("transformers.models.qwen4_moe") is not None
    except Exception:
        return False


def _is_aux_skip_key(key: str) -> bool:
    return key.startswith(_AUX_SKIP_PREFIXES)


def _normalize_text_key(key: str) -> str:
    """Map `Qwen4MoeForConditionalGeneration` text keys (`model.language_model.*`) to `Qwen4MoeForCausalLM` (`model.*`)."""
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    return key


def _resolve_device(requested: str | Any = "cuda:0") -> Any:
    torch = _get_torch()
    if isinstance(requested, torch.device):
        dev = requested
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {str(dev)!r} requested, but torch.cuda.is_available() is False")
        return dev
    raw = str(requested or "auto").strip().lower()
    if raw == "cpu":
        return torch.device("cpu")
    if raw == "auto":
        return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    if raw == "cuda" or raw.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {requested!r} requested, but torch.cuda.is_available() is False")
        dev = torch.device(raw)
        return torch.device(f"cuda:{dev.index if dev.index is not None else 0}")
    raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<idx>'")


def _resolve_dtype(requested: str | Any, device: Any) -> Any:
    torch = _get_torch()
    if isinstance(requested, torch.dtype):
        return requested
    raw = str(requested or "auto").strip().lower()
    if raw == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if raw not in mapping:
        raise ValueError(f"Unsupported dtype {requested!r}; expected auto|bfloat16|float16|float32")
    return mapping[raw]


def _move_packed_to_device(obj: Any, device: Any, *, drop_fp32_nvfp4_scales: bool = False) -> Any:
    """Recursively move packed compression containers onto `device` (preserving subclass fields)."""
    torch = _get_torch()
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        if t.device != device:
            t = t.to(device=device)
        return t.contiguous()
    if isinstance(obj, dict):
        # Optional VRAM trim: when NVFP4 FP8 E4M3 micro-scales exist on CUDA, `triton_fwht_nvfp4_lorc_gemv`
        # consumes `block_scales_fp8` directly and never reads the 4x-larger `block_scales_f32` copy.
        has_fp8_scales = (
            drop_fp32_nvfp4_scales
            and device.type == "cuda"
            and "block_scales_fp8" in obj
            and isinstance(obj.get("block_scales_fp8"), torch.Tensor)
            and "block_scales_f32" in obj
        )
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            if has_fp8_scales and k == "block_scales_f32":
                out[k] = None
            else:
                out[k] = _move_packed_to_device(v, device, drop_fp32_nvfp4_scales=drop_fp32_nvfp4_scales)
        return out
    if isinstance(obj, list):
        return [_move_packed_to_device(v, device, drop_fp32_nvfp4_scales=drop_fp32_nvfp4_scales) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_packed_to_device(v, device, drop_fp32_nvfp4_scales=drop_fp32_nvfp4_scales) for v in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if hasattr(obj, "__dict__"):
            cloned = copy.copy(obj)
            for attr_name, ov in list(obj.__dict__.items()):
                setattr(
                    cloned,
                    attr_name,
                    _move_packed_to_device(ov, device, drop_fp32_nvfp4_scales=drop_fp32_nvfp4_scales),
                )
            return cloned
        updates: dict[str, Any] = {}
        for f in dataclasses.fields(obj):
            if not f.init:
                continue
            updates[f.name] = _move_packed_to_device(
                getattr(obj, f.name), device, drop_fp32_nvfp4_scales=drop_fp32_nvfp4_scales
            )
        return dataclasses.replace(obj, **updates)
    return obj


def _count_resident_bytes(obj: Any, _seen: set[int] | None = None) -> int:
    torch = _get_torch()
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, torch.Tensor):
        if obj.device.type == "meta":
            return 0
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_count_resident_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_resident_bytes(v, seen) for v in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sum(_count_resident_bytes(getattr(obj, f.name), seen) for f in dataclasses.fields(obj))
    return 0


def get_vram_telemetry(device: Any) -> dict[str, float]:
    """Return exact CUDA VRAM allocated / reserved / peak allocated in MiB and GiB."""
    torch = _get_torch()
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        alloc = float(torch.cuda.memory_allocated(idx))
        resv = float(torch.cuda.memory_reserved(idx))
        peak = float(torch.cuda.max_memory_allocated(idx))
        return {
            "vram_allocated_mb": round(alloc / (1024.0 ** 2), 3),
            "vram_reserved_mb": round(resv / (1024.0 ** 2), 3),
            "vram_peak_allocated_mb": round(peak / (1024.0 ** 2), 3),
            "vram_allocated_gib": round(alloc / (1024.0 ** 3), 4),
            "vram_reserved_gib": round(resv / (1024.0 ** 3), 4),
            "vram_peak_allocated_gib": round(peak / (1024.0 ** 3), 4),
        }
    return {
        "vram_allocated_mb": 0.0,
        "vram_reserved_mb": 0.0,
        "vram_peak_allocated_mb": 0.0,
        "vram_allocated_gib": 0.0,
        "vram_reserved_gib": 0.0,
        "vram_peak_allocated_gib": 0.0,
    }


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    raw = str(rel_path).strip()
    if not raw or Path(raw).is_absolute():
        raise ValueError(f"Shard path must be relative: {rel_path!r}")
    root = base_dir.resolve()
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Shard path escapes checkpoint directory: {rel_path!r}") from exc
    return target


def _set_module_tensor(root_module: Any, full_key: str, tensor: Any) -> None:
    """Assign a materialized tensor onto an existing Parameter or Buffer in `root_module` (even from `meta`)."""
    torch = _get_torch()
    parts = full_key.split(".")
    parent = root_module
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    leaf = parts[-1]

    if leaf in parent._parameters:
        old_p = parent._parameters[leaf]
        if old_p is not None and tuple(old_p.shape) != tuple(tensor.shape):
            raise ValueError(
                f"Shape mismatch loading parameter {full_key!r}: "
                f"checkpoint {tuple(tensor.shape)} != model {tuple(old_p.shape)}"
            )
        parent._parameters[leaf] = torch.nn.Parameter(tensor.detach().contiguous(), requires_grad=False)
    elif leaf in parent._buffers:
        old_b = parent._buffers[leaf]
        if old_b is not None and tuple(old_b.shape) != tuple(tensor.shape):
            raise ValueError(
                f"Shape mismatch loading buffer {full_key!r}: "
                f"checkpoint {tuple(tensor.shape)} != model {tuple(old_b.shape)}"
            )
        parent._buffers[leaf] = tensor.detach().contiguous()
    else:
        raise KeyError(f"Target key {full_key!r} is neither a parameter nor a buffer on {type(parent).__name__}")


def _set_submodule(root_module: Any, dotted_path: str, new_module: Any) -> None:
    parts = dotted_path.split(".")
    parent = root_module
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root_module: Any, dotted_path: str) -> Any:
    cur = root_module
    for attr in dotted_path.split("."):
        cur = getattr(cur, attr)
    return cur


# =============================================================================
# Offline Pure `tiktoken` Tokenizer for Qwen4 (`tiktoken.model` + `tokenizer_config.json`)
# =============================================================================

class Qwen4TiktokenTokenizer:
    """Offline pure-`tiktoken` Qwen4 tokenizer (`tiktoken.model` + `tokenizer_config.json`).

    Requires zero network access and zero HuggingFace `AutoTokenizer` downloads.
    Falls back cleanly to deterministic byte encoding for tiny synthetic test
    checkpoints that do not ship `tiktoken.model`.
    """

    DEFAULT_PAT_STR: str = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, model_dir: str | Path | None, *, vocab_size: int = 248320) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.backend = "byte_fallback"
        self._enc: Any = None
        self.special_tokens: dict[str, int] = {}
        self._special_id_set: set[int] = set()
        self.bos_token_id: int = min(1, self.vocab_size - 1)
        self.eos_token_id: int = min(2, self.vocab_size - 1)
        self.eos_token_ids: list[int] = [self.eos_token_id]
        self.pad_token_id: int = self.eos_token_id

        root = Path(model_dir).resolve() if model_dir is not None else None
        if root is None:
            return

        tc: dict[str, Any] = {}
        tc_path = root / "tokenizer_config.json"
        if tc_path.is_file():
            tc = json.loads(tc_path.read_text(encoding="utf-8"))

        gen_cfg: dict[str, Any] = {}
        gen_path = root / "generation_config.json"
        if gen_path.is_file():
            gen_cfg = json.loads(gen_path.read_text(encoding="utf-8"))

        tiktoken_path = root / "tiktoken.model"
        if tiktoken_path.is_file():
            import tiktoken  # type: ignore[import-untyped]

            mergeable_ranks: dict[bytes, int] = {}
            with tiktoken_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    tok_b64, rank_s = line.split()
                    mergeable_ranks[base64.b64decode(tok_b64)] = int(rank_s)

            specials: dict[str, int] = {}
            for tid_s, info in (tc.get("added_tokens_decoder") or {}).items():
                if isinstance(info, dict) and info.get("content"):
                    specials[str(info["content"])] = int(tid_s)
            pat_str = str(tc.get("pretokenize_regex") or self.DEFAULT_PAT_STR)
            self._enc = tiktoken.Encoding(
                name="qwen4_native_tiktoken",
                pat_str=pat_str,
                mergeable_ranks=mergeable_ranks,
                special_tokens=specials,
            )
            self.special_tokens = specials
            self._special_id_set = set(specials.values())
            self.backend = "tiktoken_qwen4"

            eos_tok = str(tc.get("eos_token") or "<|im_end|>")
            pad_tok = str(tc.get("pad_token") or "<|endoftext|>")
            bos_tok = str(tc.get("bos_token") or "<|endoftext|>")
            eos_id = specials.get(eos_tok) or specials.get("<|im_end|>") or specials.get("<|endoftext|>")
            pad_id = specials.get(pad_tok) or specials.get("<|endoftext|>")
            bos_id = specials.get(bos_tok) or specials.get("<|endoftext|>")
            if eos_id is not None:
                self.eos_token_id = int(eos_id)
            if pad_id is not None:
                self.pad_token_id = int(pad_id)
            if bos_id is not None:
                self.bos_token_id = int(bos_id)

            eos_set: list[int] = []
            gen_eos = gen_cfg.get("eos_token_id")
            if isinstance(gen_eos, list):
                for eid in gen_eos:
                    if isinstance(eid, int) and eid not in eos_set:
                        eos_set.append(int(eid))
            elif isinstance(gen_eos, int):
                eos_set.append(int(gen_eos))
            for cand_tok in ("<|im_end|>", "<|endoftext|>"):
                cid = specials.get(cand_tok)
                if cid is not None and int(cid) not in eos_set:
                    eos_set.append(int(cid))
            if self.eos_token_id not in eos_set:
                eos_set.insert(0, self.eos_token_id)
            self.eos_token_ids = eos_set

    def format_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        """Render OpenAI/ChatML messages into Qwen4 native prompt format."""
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role") or "user").strip() or "user"
            raw = msg.get("content")
            if isinstance(raw, list):
                chunks = [
                    str(item.get("text") or "")
                    for item in raw
                    if isinstance(item, dict) and item.get("type") in ("text", "input_text")
                ]
                content = "\n".join(c for c in chunks if c)
            elif raw is None:
                content = ""
            else:
                content = str(raw)
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def encode(self, text: str) -> list[int]:
        if not text:
            return [self.bos_token_id]
        if self._enc is not None:
            ids = [int(i) for i in self._enc.encode(text, allowed_special="all")]
            return ids or [self.bos_token_id]
        raw = text.encode("utf-8", errors="replace")
        span = max(1, self.vocab_size - 3)
        return [3 + (b % span) for b in raw]

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        if not token_ids:
            return ""
        if self._enc is not None:
            max_tid = int(self._enc.n_vocab)
            if skip_special_tokens:
                clean = [
                    int(i)
                    for i in token_ids
                    if 0 <= int(i) < max_tid and int(i) not in self._special_id_set
                ]
            else:
                clean = [int(i) for i in token_ids if 0 <= int(i) < max_tid]
            return str(self._enc.decode(clean, errors="replace")) if clean else ""
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,-!?\n"
        return "".join(alphabet[int(t) % len(alphabet)] for t in token_ids)


# =============================================================================
# Lazy `nn.Module` Subclasses (`Qwen4CompressedE8Experts`, `Qwen4CompressedPLEModule`)
# =============================================================================

@dataclass
class _ColdBatchedPool:
    """Contiguous GPU slab & stacked metadata enabling 1-launch batched multi-expert Cold E8-1.6bit GEMV."""

    eid_to_cidx: dict[int, int]
    tans_streams: dict[int, Any]
    eff_signs_tbl: Any      # (N_cold, N_pad) float32
    rscales_tbl: Any        # (N_cold, M) fp16/fp32
    cores_tbl: Any          # (N_cold, R) float32
    shifts_tbl: Any         # (N_cold,) float32
    u_shared: Any           # (M, R) bf16/fp32
    m: int
    n_pad: int
    b_per_row: int
    r_rank: int
    blk: int
    n_blks: int
    log2_b: int
    inv_sqrt_b: float
    block_m: int
    block_r: int
    grid_m: int
    num_bytes: int
    max_slots: int
    device: Any
    pool_u8: Any = None     # lazily grown (allocated_slots, num_bytes) uint8
    lru_slots: OrderedDict[int, int] = field(default_factory=OrderedDict)
    next_free_slot: int = 0

    def clear(self) -> None:
        self.lru_slots.clear()
        self.pool_u8 = None
        self.next_free_slot = 0


@dataclass
class _WarmBatchedTable:
    """Stacked zero-copy GPU tables enabling 1-launch batched multi-expert Warm E8-2bit GEMV."""

    eid_to_cidx: dict[int, int]
    codes_tbl: Any          # (N_warm, M, b_per_row) uint16
    rscales_tbl: Any        # (N_warm, M) fp16/fp32
    eff_signs_tbl: Any      # (N_warm, N_pad) float32
    shifts_tbl: Any         # (N_warm,) float32
    u_tbl: Any              # (N_warm, M, R) bf16/fp32 or None
    v_tbl: Any              # (N_warm, R, N_pad) bf16/fp32 or None
    has_tower: bool
    m: int
    n_pad: int
    b_per_row: int
    r_rank: int
    blk: int
    n_blks: int
    log2_b: int
    inv_sqrt_b: float
    block_m: int
    block_r: int
    grid_m: int


@dataclass
class _ColdGroupPrepared:
    """GPU-resident prepared Cold `PackedColdTANSE8MoEGroup` or `PackedColdE8MoEGroup` projection."""

    kind: str                          # "tans_e8" | "e8_group"
    shape: tuple[int, int]             # (out_features, in_features)
    core_mode: str                     # "diagonal" | "tucker"
    e8_mode: str                       # "e8_1p6bit" | "e8_1bit" | "e8_2bit"
    w_mean_bf16: Any                   # (M, N) bfloat16/float32 pre-unpacked on target device!
    u_shared_bf16: Any                 # (M, r) on target device
    v_shared_bf16: Any                 # (N, r) on target device
    experts: dict[int, Any]            # eid -> PackedColdTANSE8Expert | PackedColdE8Expert (all on target device!)
    fast_meta: dict[int, tuple[Any, ...]] = field(default_factory=dict)
    batched_pool: _ColdBatchedPool | None = None


def _build_nn_classes() -> dict[str, type]:
    """Lazily construct real `torch.nn.Module` subclasses on first use (keeps module import torch-free)."""
    if _NN_CLASSES_CACHE:
        return _NN_CLASSES_CACHE

    torch = _get_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    from .adaptive_moe_efficiency import ActivationWeightedHessianSVDTower
    from .blackwell_final_horizons import BlackwellNVFP4Microscaler
    from .blackwell_triton_kernels import (
        _e8_single_stage_gemv,
        get_triton_backend_mode,
        triton_fwht_e8_gemv,
        triton_signed_fwht,
    )
    from .e8_lattice_compressor import PackedE8Weight, _fwht_sign_vector
    from .fp4_blackwell_tcgen05_kernels import triton_fused_tans_e8_gemv
    from .tans_lattice_codec import PackedTANSE8Weight, tans_decode_e8_codes
    from .vocab_ple_compressor import (
        PackedColdE8TANSTable,
        build_deadzone_e8_256_codebook,
        lookup_cold_rows_e8_tans,
    )

    _ACT_MAP = {
        "silu": F.silu,
        "gelu": F.gelu,
        "relu": F.relu,
    }

    def _prepare_cold_group(
        group: Any,
        device: Any,
        mean_dtype: Any,
    ) -> _ColdGroupPrepared | Any:
        """Move a Cold MoE group onto `device` and pre-unpack shared `W_mean` ONCE (0.24 GiB total across 40L!)."""
        if group is None:
            return None
        cls_name = type(group).__name__
        if cls_name in ("PackedColdTANSE8MoEGroup", "PackedColdE8MoEGroup"):
            _, n_in = int(group.shape[0]), int(group.shape[1])
            # Pre-unpack the single shared W_mean (amortized over 208 experts!) onto device
            w_mean_f32 = BlackwellNVFP4Microscaler.unpack_nvfp4(group.w_mean_nvfp4)[:, :n_in]
            w_mean_dev = w_mean_f32.to(device=device, dtype=mean_dtype).contiguous()
            del w_mean_f32
            u_dev = group.u_shared_bf16.detach().to(device=device, dtype=mean_dtype).contiguous()
            v_dev = group.v_shared_bf16.detach().to(device=device, dtype=mean_dtype).contiguous()
            experts_dev = _move_packed_to_device(group.experts, device, drop_fp32_nvfp4_scales=False)
            return _ColdGroupPrepared(
                kind="tans_e8" if cls_name == "PackedColdTANSE8MoEGroup" else "e8_group",
                shape=(int(group.shape[0]), int(group.shape[1])),
                core_mode=str(group.core_mode),
                e8_mode=str(group.e8_mode),
                w_mean_bf16=w_mean_dev,
                u_shared_bf16=u_dev,
                v_shared_bf16=v_dev,
                experts=experts_dev,
            )
        return _move_packed_to_device(group, device, drop_fp32_nvfp4_scales=True)

    class Qwen4CompressedE8Experts(nn.Module):
        """Drop-in replacement for `Qwen4MoeTextExperts` backed by 3-tier Hero/Warm/Cold E8+tANS+NVFP4.

        Matches the exact `Qwen4MoeTextExperts.forward(hidden_states, top_k_index, top_k_weights)`
        contract of `transformers.models.qwen4_moe.modeling_qwen4_moe`, including exact SwiGLU
        ordering (`gate = gate_up[:H]`, `up = gate_up[H:]`, `act_fn(gate) * up`, then `down`),
        with 100% GPU-resident Triton tANS + E8 + NVFP4 dispatch and ZERO CPU<->GPU bounce!
        """

        def __init__(
            self,
            compressed_layer: Any,
            *,
            hidden_act: str = "silu",
            device: Any = None,
            compute_dtype: Any = None,
            force_torch: bool | None = None,
            cold_decode_cache_slots: int = 192,
        ) -> None:
            super().__init__()
            dev = _resolve_device(device) if device is not None else torch.device("cpu")
            c_dtype = _resolve_dtype(compute_dtype or "auto", dev)
            self.device = dev
            self.compute_dtype = c_dtype
            self.layer_idx = int(getattr(compressed_layer, "layer_idx", 0))
            self.num_experts = int(getattr(compressed_layer, "num_experts", 0))
            self.hidden_act = str(hidden_act or "silu")
            self.act_fn = _ACT_MAP.get(self.hidden_act, F.silu)
            self.force_torch = bool(dev.type != "cuda") if force_torch is None else bool(force_torch)
            self._use_triton_tans = bool(dev.type == "cuda" and not self.force_torch and _get_triton_available())
            self._use_fast_native_triton = bool(
                self._use_triton_tans and get_triton_backend_mode() == "native"
            )

            # Infer (hidden_dim, intermediate_dim) from whichever tier is populated
            h_dim, i_dim = 0, 0
            if getattr(compressed_layer, "hero_up", None):
                first_h = next(iter(compressed_layer.hero_up.values()))
                i_dim, h_dim = int(first_h.shape[0]), int(first_h.shape[1])
            elif getattr(compressed_layer, "warm_up", None):
                first_w = next(iter(compressed_layer.warm_up.values()))
                sh = getattr(first_w, "orig_shape", None) or getattr(first_w, "shape")
                i_dim, h_dim = int(sh[0]), int(sh[1])
            elif getattr(compressed_layer, "cold_e8_up", None) is not None:
                cu = compressed_layer.cold_e8_up
                sh = getattr(cu, "shape", None)
                if sh is None and isinstance(cu, dict) and cu:
                    sh = next(iter(cu.values())).orig_shape
                if sh is not None:
                    i_dim, h_dim = int(sh[0]), int(sh[1])
            elif getattr(compressed_layer, "cold_up", None) is not None:
                i_dim, h_dim = int(compressed_layer.cold_up.shape[0]), int(compressed_layer.cold_up.shape[1])
            self.hidden_dim = h_dim
            self.intermediate_dim = i_dim

            # 1. Move Hero NVFP4+SVD experts onto device (dropping redundant fp32 scale mirror on CUDA)
            self.hero_up: dict[int, Any] = _move_packed_to_device(
                dict(getattr(compressed_layer, "hero_up", None) or {}),
                dev,
                drop_fp32_nvfp4_scales=True,
            )
            self.hero_down: dict[int, Any] = _move_packed_to_device(
                dict(getattr(compressed_layer, "hero_down", None) or {}),
                dev,
                drop_fp32_nvfp4_scales=True,
            )
            self.hero_gate: dict[int, Any] = _move_packed_to_device(
                dict(getattr(compressed_layer, "hero_gate", None) or {}),
                dev,
                drop_fp32_nvfp4_scales=True,
            )

            # 2. Move Warm E8 / NVFP4 experts onto device
            self.warm_up: dict[int, Any] = _move_packed_to_device(
                dict(getattr(compressed_layer, "warm_up", None) or {}),
                dev,
                drop_fp32_nvfp4_scales=True,
            )
            self.warm_down: dict[int, Any] = _move_packed_to_device(
                dict(getattr(compressed_layer, "warm_down", None) or {}),
                dev,
                drop_fp32_nvfp4_scales=True,
            )
            self.warm_gate: dict[int, Any] = _move_packed_to_device(
                dict(getattr(compressed_layer, "warm_gate", None) or {}),
                dev,
                drop_fp32_nvfp4_scales=True,
            )

            # 3. Prepare Cold groups on device (pre-unpack shared W_mean ONCE; keep tANS bitstreams on GPU!)
            self.cold_e8_up = _prepare_cold_group(getattr(compressed_layer, "cold_e8_up", None), dev, c_dtype)
            self.cold_e8_down = _prepare_cold_group(getattr(compressed_layer, "cold_e8_down", None), dev, c_dtype)
            self.cold_e8_gate = _prepare_cold_group(getattr(compressed_layer, "cold_e8_gate", None), dev, c_dtype)

            # Legacy BitNet-1.58b fallback support
            self.cold_up = _move_packed_to_device(
                getattr(compressed_layer, "cold_up", None), dev, drop_fp32_nvfp4_scales=True
            )
            self.cold_down = _move_packed_to_device(
                getattr(compressed_layer, "cold_down", None), dev, drop_fp32_nvfp4_scales=True
            )
            self.cold_gate = _move_packed_to_device(
                getattr(compressed_layer, "cold_gate", None), dev, drop_fp32_nvfp4_scales=True
            )

            # Bounded GPU LRU cache of decoded Cold `e8_1p6bit` uint8 code buffers (~205 KiB/entry on Qwen4)
            self.cold_decode_cache_slots = max(0, int(cold_decode_cache_slots))
            self._cold_code_cache: OrderedDict[tuple[str, int], Any] = OrderedDict()
            # Device-resident FWHT sign cache `(n_pad, hadamard_seed) -> tensor` (eliminates per-call CPU->GPU H2D!)
            self._fwht_signs_cache: dict[tuple[int, int], Any] = {}

            # Wave 22D fast native Triton direct-launch metadata & tiny scratch buffers (0 extra allocations/token!)
            self._fast_kernels: dict[str, Any] = {}
            self._base3_lut: Any = None
            self._btk_blocked_fwht: Any = None
            self._btk_signed_fwht: Any = None
            self._btk_nvfp4_gemv: Any = None
            self._hero_fast: dict[tuple[str, int], tuple[Any, ...]] = {}
            self._warm_fast: dict[tuple[str, int], tuple[Any, ...]] = {}
            self._warm_batched: dict[str, _WarmBatchedTable] = {}
            self._scratch_bufs: dict[tuple[str, int], Any] = {}
            self._batch_scratch_bufs: dict[tuple[str, int, int], Any] = {}

            if self._use_fast_native_triton:
                self._init_fast_triton_tables(dev)

            self.dispatch_stats: dict[str, int] = {
                "hero_nvfp4_svd": 0,
                "warm_e8": 0,
                "warm_nvfp4_svd": 0,
                "cold_tans_e8_gpu_decode": 0,
                "cold_tans_e8_cache_hit": 0,
                "cold_tans_e8_fused": 0,
                "cold_e8_group": 0,
                "cold_e8_bank": 0,
                "cold_fallback": 0,
                "total_expert_calls": 0,
            }

        def _init_fast_triton_tables(self, dev: Any) -> None:
            """Precompute fused `eff_signs = signs / col_scales`, FP32 cores, and int64 NVFP4 views ONCE."""
            from .blackwell_triton_kernels import (
                _triton_blocked_signed_fwht_kernel,
                _triton_nvfp4_lorc_gemv_kernel,
                _triton_signed_fwht_kernel,
            )

            fk = _build_fast_triton_kernels()
            if "e8_1p6bit_vec_gemv" not in fk or "e8_2bit_vec_gemv" not in fk:
                self._use_fast_native_triton = False
                return
            self._fast_kernels = fk
            self._base3_lut = _get_base3_lut(dev)
            self._btk_blocked_fwht = _triton_blocked_signed_fwht_kernel
            self._btk_signed_fwht = _triton_signed_fwht_kernel
            self._btk_nvfp4_gemv = _triton_nvfp4_lorc_gemv_kernel

            # Precompute Hero direct-launch descriptors
            for tag, bank in (("up", self.hero_up), ("gate", self.hero_gate), ("down", self.hero_down)):
                for eid, pkg in bank.items():
                    if int(getattr(pkg, "pad_cols", 0) or 0) != 0:
                        continue
                    rn = getattr(pkg, "residual_nvfp4", None)
                    if not isinstance(rn, dict):
                        continue
                    fp8_sc = rn.get("block_scales_fp8")
                    signs = rn.get("signs")
                    packed_u8 = rn.get("packed_u8")
                    lr_a = getattr(pkg, "lr_a_bf16", None)
                    lr_b = getattr(pkg, "lr_b_bf16", None)
                    if (
                        not isinstance(packed_u8, torch.Tensor)
                        or not isinstance(fp8_sc, torch.Tensor)
                        or not isinstance(signs, torch.Tensor)
                        or not bool(rn.get("use_hadamard", True))
                        or not isinstance(lr_a, torch.Tensor)
                        or not isinstance(lr_b, torch.Tensor)
                    ):
                        continue
                    m = int(packed_u8.shape[0])
                    n = int(packed_u8.shape[1]) * 2
                    if (n % 16) != 0 or n < 2 or n > 4096 or (n & (n - 1)) != 0:
                        continue
                    packed_i64 = packed_u8.contiguous().view(torch.int64)
                    sc_c = fp8_sc.contiguous()
                    signs_f32 = signs.to(device=dev, dtype=torch.float32).contiguous()
                    lra_c = lr_a.contiguous()
                    lrb_c = lr_b.contiguous()
                    r_rank = int(lra_c.shape[0])
                    block_r = 1 << max(4, (r_rank - 1).bit_length())
                    block_m = 4 if m <= 12288 else 8
                    n_g16 = n // 16
                    block_g16 = 16 if n_g16 <= 32 else (32 if n_g16 <= 128 else 64)
                    log2_n = int(round(math.log2(n)))
                    inv_sqrt_n = 1.0 / math.sqrt(float(n))
                    self._hero_fast[(tag, eid)] = (
                        packed_i64, sc_c, signs_f32, lra_c, lrb_c,
                        float(rn["global_scale"]), m, n, r_rank,
                        block_m, block_g16, block_r, n_g16, log2_n, inv_sqrt_n,
                        (m + block_m - 1) // block_m,
                    )

            # Precompute Warm E8-2bit direct-launch descriptors with baked `eff_signs = signs / col_scales`
            for tag, bank in (("up", self.warm_up), ("gate", self.warm_gate), ("down", self.warm_down)):
                for eid, pkg in bank.items():
                    if not isinstance(pkg, PackedE8Weight):
                        continue
                    if (
                        str(pkg.mode) != "e8_2bit"
                        or not bool(pkg.use_hadamard)
                        or int(pkg.padded_in_features) != int(pkg.orig_shape[1])
                        or int(pkg.fwht_block_size) < 2
                        or int(pkg.fwht_block_size) > 4096
                        or getattr(pkg, "dual_pkg", None) is not None
                        or getattr(pkg, "so8_rot_q", None) is not None
                        or getattr(pkg, "spin8_u_left_fp8", None) is not None
                        or getattr(pkg, "block_nz_mask_u8", None) is not None
                        or float(getattr(pkg, "cubic_gamma", 0.0) or 0.0) != 0.0
                    ):
                        continue
                    m = int(pkg.orig_shape[0])
                    n_pad = int(pkg.padded_in_features)
                    blk = int(pkg.fwht_block_size)
                    if (n_pad % blk) != 0:
                        continue
                    signs = self._get_cached_fwht_signs(n_pad, int(pkg.hadamard_seed), dev).to(torch.float32)
                    if pkg.col_scales_fp16 is not None:
                        inv_c = 1.0 / pkg.col_scales_fp16.to(device=dev, dtype=torch.float32).clamp_min(1e-6)
                        eff_signs = (signs * inv_c).contiguous()
                    else:
                        eff_signs = signs.contiguous()
                    codes_c = pkg.packed_codes.contiguous()
                    rscales_c = pkg.row_scales.contiguous()
                    u_t = pkg.u_tower_bf16.contiguous() if pkg.u_tower_bf16 is not None else None
                    v_t = pkg.v_tower_bf16.contiguous() if pkg.v_tower_bf16 is not None else None
                    has_tower = u_t is not None and v_t is not None
                    r_rank = int(u_t.shape[1]) if has_tower else 0
                    block_r = (1 << max(4, (r_rank - 1).bit_length())) if has_tower else 16
                    b_per_row = n_pad // 8
                    n_blks = n_pad // blk
                    log2_b = int(round(math.log2(blk)))
                    inv_sqrt_b = 1.0 / math.sqrt(float(blk))
                    block_m = 4
                    self._warm_fast[(tag, eid)] = (
                        codes_c, rscales_c, eff_signs, u_t, v_t, has_tower,
                        m, n_pad, b_per_row, r_rank, float(pkg.shift_val),
                        blk, n_blks, log2_b, inv_sqrt_b, block_m, block_r,
                        (m + block_m - 1) // block_m,
                    )

            # Precompute Cold E8-1.6bit direct-launch descriptors (`eff_signs` + FP32 `core`)
            for grp in (self.cold_e8_up, self.cold_e8_gate, self.cold_e8_down):
                if not isinstance(grp, _ColdGroupPrepared):
                    continue
                if grp.kind != "tans_e8" or grp.core_mode != "diagonal":
                    continue
                u_c = grp.u_shared_bf16.contiguous()
                r_rank = int(u_c.shape[1])
                block_r = 1 << max(4, (r_rank - 1).bit_length())
                for eid, pe in grp.experts.items():
                    tans_pkg: PackedTANSE8Weight = pe.residual_tans_e8
                    e8_t = tans_pkg.e8_template
                    if (
                        tans_pkg.dual_tans is not None
                        or str(e8_t.mode) != "e8_1p6bit"
                        or not bool(e8_t.use_hadamard)
                        or int(e8_t.padded_in_features) != int(e8_t.orig_shape[1])
                        or int(e8_t.fwht_block_size) < 2
                        or int(e8_t.fwht_block_size) > 4096
                        or e8_t.u_tower_bf16 is not None
                        or getattr(e8_t, "so8_rot_q", None) is not None
                        or getattr(e8_t, "spin8_u_left_fp8", None) is not None
                        or getattr(e8_t, "block_nz_mask_u8", None) is not None
                        or float(getattr(e8_t, "cubic_gamma", 0.0) or 0.0) != 0.0
                    ):
                        continue
                    m = int(e8_t.orig_shape[0])
                    n_pad = int(e8_t.padded_in_features)
                    blk = int(e8_t.fwht_block_size)
                    if (n_pad % blk) != 0:
                        continue
                    signs = self._get_cached_fwht_signs(n_pad, int(e8_t.hadamard_seed), dev).to(torch.float32)
                    if e8_t.col_scales_fp16 is not None:
                        inv_c = 1.0 / e8_t.col_scales_fp16.to(device=dev, dtype=torch.float32).clamp_min(1e-6)
                        eff_signs = (signs * inv_c).contiguous()
                    else:
                        eff_signs = signs.contiguous()
                    core_f32 = pe.core_bf16.to(device=dev, dtype=torch.float32).contiguous()
                    rscales_c = e8_t.row_scales.contiguous()
                    b_per_row = n_pad // 8
                    n_blks = n_pad // blk
                    log2_b = int(round(math.log2(blk)))
                    inv_sqrt_b = 1.0 / math.sqrt(float(blk))
                    block_m = 4
                    grp.fast_meta[eid] = (
                        tans_pkg.tans_stream, rscales_c, eff_signs, core_f32, u_c,
                        m, n_pad, b_per_row, r_rank, float(e8_t.shift_val),
                        blk, n_blks, log2_b, inv_sqrt_b, block_m, block_r,
                        (m + block_m - 1) // block_m,
                    )

                # Build 1-launch batched multi-expert Cold pool when all fast_meta experts are uniform!
                if (
                    len(grp.fast_meta) >= 2
                    and self.cold_decode_cache_slots > 0
                    and "batched_blocked_fwht" in self._fast_kernels
                    and "batched_e8_1p6bit_gemv" in self._fast_kernels
                ):
                    eids_sorted = sorted(grp.fast_meta.keys())
                    m0 = grp.fast_meta[eids_sorted[0]]
                    num_bytes0 = int(m0[0].num_symbols)
                    geom0 = (m0[5], m0[6], m0[7], m0[8], m0[10], m0[14], m0[15], num_bytes0)
                    uniform = all(
                        (
                            grp.fast_meta[e][5],
                            grp.fast_meta[e][6],
                            grp.fast_meta[e][7],
                            grp.fast_meta[e][8],
                            grp.fast_meta[e][10],
                            grp.fast_meta[e][14],
                            grp.fast_meta[e][15],
                            int(grp.fast_meta[e][0].num_symbols),
                        )
                        == geom0
                        for e in eids_sorted
                    )
                    if uniform:
                        eid_to_ci = {e: i for i, e in enumerate(eids_sorted)}
                        eff_tbl = torch.stack([grp.fast_meta[e][2] for e in eids_sorted], dim=0).contiguous()
                        rsc_tbl = torch.stack([grp.fast_meta[e][1] for e in eids_sorted], dim=0).contiguous()
                        cor_tbl = torch.stack([grp.fast_meta[e][3] for e in eids_sorted], dim=0).contiguous()
                        shf_tbl = torch.tensor(
                            [grp.fast_meta[e][9] for e in eids_sorted], dtype=torch.float32, device=dev
                        )
                        tstreams = {e: grp.fast_meta[e][0] for e in eids_sorted}
                        cap_per_proj = min(len(eids_sorted), max(1, (self.cold_decode_cache_slots + 2) // 3))
                        grp.batched_pool = _ColdBatchedPool(
                            eid_to_cidx=eid_to_ci,
                            tans_streams=tstreams,
                            eff_signs_tbl=eff_tbl,
                            rscales_tbl=rsc_tbl,
                            cores_tbl=cor_tbl,
                            shifts_tbl=shf_tbl,
                            u_shared=u_c,
                            m=m0[5],
                            n_pad=m0[6],
                            b_per_row=m0[7],
                            r_rank=m0[8],
                            blk=m0[10],
                            n_blks=m0[11],
                            log2_b=m0[12],
                            inv_sqrt_b=m0[13],
                            block_m=m0[14],
                            block_r=m0[15],
                            grid_m=m0[16],
                            num_bytes=num_bytes0,
                            max_slots=cap_per_proj,
                            device=dev,
                        )
                        # Point fast_meta entries to zero-copy views so we never hold duplicate GPU tensors!
                        for i, e in enumerate(eids_sorted):
                            old = grp.fast_meta[e]
                            grp.fast_meta[e] = (
                                old[0], rsc_tbl[i], eff_tbl[i], cor_tbl[i], *old[4:],
                            )

            # Build 1-launch zero-copy batched multi-expert Warm E8-2bit tables!
            if (
                "batched_blocked_fwht" in self._fast_kernels
                and "batched_e8_2bit_gemv" in self._fast_kernels
            ):
                for tag, bank in (("up", self.warm_up), ("gate", self.warm_gate), ("down", self.warm_down)):
                    w_eids = sorted(e for e in bank.keys() if (tag, e) in self._warm_fast)
                    if len(w_eids) < 2:
                        continue
                    w0 = self._warm_fast[(tag, w_eids[0])]
                    geom_w = (w0[5], w0[6], w0[7], w0[8], w0[9], w0[11], w0[15], w0[16])
                    if not all(
                        (
                            self._warm_fast[(tag, e)][5],
                            self._warm_fast[(tag, e)][6],
                            self._warm_fast[(tag, e)][7],
                            self._warm_fast[(tag, e)][8],
                            self._warm_fast[(tag, e)][9],
                            self._warm_fast[(tag, e)][11],
                            self._warm_fast[(tag, e)][15],
                            self._warm_fast[(tag, e)][16],
                        )
                        == geom_w
                        for e in w_eids
                    ):
                        continue
                    has_tw = bool(w0[5])
                    codes_tbl = torch.stack([self._warm_fast[(tag, e)][0] for e in w_eids], dim=0).contiguous()
                    rsc_tbl = torch.stack([self._warm_fast[(tag, e)][1] for e in w_eids], dim=0).contiguous()
                    eff_tbl = torch.stack([self._warm_fast[(tag, e)][2] for e in w_eids], dim=0).contiguous()
                    shf_tbl = torch.tensor(
                        [self._warm_fast[(tag, e)][10] for e in w_eids], dtype=torch.float32, device=dev
                    )
                    u_tbl = (
                        torch.stack([self._warm_fast[(tag, e)][3] for e in w_eids], dim=0).contiguous()
                        if has_tw
                        else None
                    )
                    v_tbl = (
                        torch.stack([self._warm_fast[(tag, e)][4] for e in w_eids], dim=0).contiguous()
                        if has_tw
                        else None
                    )
                    # Replace per-expert tensors with zero-copy slice views -> 0 B extra GPU VRAM!
                    for i, e in enumerate(w_eids):
                        pkg = bank[e]
                        pkg.packed_codes = codes_tbl[i]
                        pkg.row_scales = rsc_tbl[i]
                        if has_tw:
                            pkg.u_tower_bf16 = u_tbl[i]
                            pkg.v_tower_bf16 = v_tbl[i]
                        old = self._warm_fast[(tag, e)]
                        self._warm_fast[(tag, e)] = (
                            codes_tbl[i], rsc_tbl[i], eff_tbl[i],
                            u_tbl[i] if has_tw else None,
                            v_tbl[i] if has_tw else None,
                            *old[5:],
                        )
                    self._warm_batched[tag] = _WarmBatchedTable(
                        eid_to_cidx={e: i for i, e in enumerate(w_eids)},
                        codes_tbl=codes_tbl,
                        rscales_tbl=rsc_tbl,
                        eff_signs_tbl=eff_tbl,
                        shifts_tbl=shf_tbl,
                        u_tbl=u_tbl,
                        v_tbl=v_tbl,
                        has_tower=has_tw,
                        m=w0[6],
                        n_pad=w0[7],
                        b_per_row=w0[8],
                        r_rank=w0[9],
                        blk=w0[11],
                        n_blks=w0[12],
                        log2_b=w0[13],
                        inv_sqrt_b=w0[14],
                        block_m=w0[15],
                        block_r=w0[16],
                        grid_m=w0[17],
                    )

        def _get_scratch(self, name: str, cols: int, dev: Any) -> Any:
            key = (name, int(cols))
            buf = self._scratch_bufs.get(key)
            if buf is None or buf.device != dev:
                buf = torch.empty((1, int(cols)), dtype=torch.float32, device=dev)
                self._scratch_bufs[key] = buf
            return buf

        def _get_batch_scratch(self, name: str, rows: int, cols: int, dev: Any) -> Any:
            key = (name, int(rows), int(cols))
            buf = self._batch_scratch_bufs.get(key)
            if buf is None or buf.device != dev:
                buf = torch.empty((int(rows), int(cols)), dtype=torch.float32, device=dev)
                self._batch_scratch_bufs[key] = buf
            return buf

        def clear_decode_cache(self) -> None:
            self._cold_code_cache.clear()
            for grp in (self.cold_e8_up, self.cold_e8_gate, self.cold_e8_down):
                if isinstance(grp, _ColdGroupPrepared) and grp.batched_pool is not None:
                    grp.batched_pool.clear()

        def reset_stats(self) -> None:
            for k in self.dispatch_stats:
                self.dispatch_stats[k] = 0

        def resident_bytes(self) -> int:
            return (
                _count_resident_bytes(self.hero_up)
                + _count_resident_bytes(self.hero_down)
                + _count_resident_bytes(self.hero_gate)
                + _count_resident_bytes(self.warm_up)
                + _count_resident_bytes(self.warm_down)
                + _count_resident_bytes(self.warm_gate)
                + _count_resident_bytes(self.cold_e8_up)
                + _count_resident_bytes(self.cold_e8_down)
                + _count_resident_bytes(self.cold_e8_gate)
                + _count_resident_bytes(self.cold_up)
                + _count_resident_bytes(self.cold_down)
                + _count_resident_bytes(self.cold_gate)
            )

        def _get_cached_fwht_signs(self, n_pad: int, seed: int, dev: Any) -> Any:
            key = (int(n_pad), int(seed))
            cached = self._fwht_signs_cache.get(key)
            if cached is None or cached.device != dev:
                cached = _fwht_sign_vector(int(n_pad), seed=int(seed), device=dev).contiguous()
                self._fwht_signs_cache[key] = cached
            return cached

        def _e8_gemv_zero_bounce(self, x_f32: Any, pkg: PackedE8Weight) -> Any:
            """Execute `triton_fwht_e8_gemv` with GPU-cached FWHT signs (0 CPU generator / 0 H2D bounce!)."""
            if self.force_torch or x_f32.device.type != "cuda":
                return triton_fwht_e8_gemv(x_f32, pkg, force_torch=self.force_torch)
            n_cols = int(pkg.orig_shape[1])
            n_pad = int(pkg.padded_in_features)
            dev = x_f32.device
            x2d = x_f32.reshape(-1, n_cols)
            if pkg.col_scales_fp16 is not None:
                inv_c = 1.0 / pkg.col_scales_fp16.to(device=dev, dtype=torch.float32).clamp_min(1e-6)
                x_pre = x2d * inv_c.unsqueeze(0)
            else:
                x_pre = x2d
            if n_pad > n_cols:
                x_pre = F.pad(x_pre, (0, n_pad - n_cols), value=0.0)
            if pkg.use_hadamard:
                signs = self._get_cached_fwht_signs(n_pad, int(pkg.hadamard_seed), dev)
                x_rot = triton_signed_fwht(
                    x_pre,
                    signs=signs,
                    block_size=int(pkg.fwht_block_size),
                    inverse=False,
                    force_torch=False,
                )
            else:
                x_rot = x_pre
            y = _e8_single_stage_gemv(
                x_rot,
                pkg,
                x_orig_2d=x2d,
                bias=None,
                include_tower=True,
                force_torch=False,
            )
            dual_pkg = getattr(pkg, "dual_pkg", None)
            if dual_pkg is not None:
                y = y + _e8_single_stage_gemv(
                    x_rot,
                    dual_pkg,
                    x_orig_2d=None,
                    bias=None,
                    include_tower=False,
                    force_torch=False,
                )
            return y

        def _mm_hero_1tok_fast(self, proj_tag: str, eid: int, x_f32: Any, x_bf16: Any, out_name: str) -> Any:
            meta = self._hero_fast.get((proj_tag, eid))
            if meta is None:
                bank = self.hero_up if proj_tag == "up" else (self.hero_gate if proj_tag == "gate" else self.hero_down)
                return self._mm_hero(bank[eid], x_f32)
            self.dispatch_stats["hero_nvfp4_svd"] += 1
            (
                packed_i64, sc_c, signs_f32, lra_c, lrb_c,
                g_scale, m, n, r_rank,
                block_m, block_g16, block_r, n_g16, log2_n, inv_sqrt_n, grid_m,
            ) = meta
            dev = x_f32.device
            x_rot = self._get_scratch("x_rot", n, dev)
            y_out = self._get_scratch(out_name, m, dev)
            self._btk_signed_fwht[(1,)](
                x_f32, signs_f32, x_rot, n, n,
                HAS_SIGNS=True, N=n, LOG2_N=log2_n, INV_SQRT_N=inv_sqrt_n, num_warps=4,
            )
            z_t = F.linear(x_bf16, lra_c).to(torch.float32)
            self._btk_nvfp4_gemv[(grid_m, 1)](
                packed_i64, sc_c, x_rot, lrb_c, z_t, x_rot, y_out,
                m, n, r_rank, g_scale,
                n_g16, n_g16, n, r_rank, r_rank, m,
                BLOCK_M=block_m, BLOCK_G16=block_g16, BLOCK_R=block_r, HAS_LORC=True, HAS_BIAS=False,
                num_warps=4,
            )
            return y_out

        def _mm_warm_1tok_fast(self, proj_tag: str, eid: int, x_f32: Any, x_bf16: Any, out_name: str) -> Any:
            meta = self._warm_fast.get((proj_tag, eid))
            if meta is None:
                bank = self.warm_up if proj_tag == "up" else (self.warm_gate if proj_tag == "gate" else self.warm_down)
                return self._mm_warm(bank[eid], x_f32)
            self.dispatch_stats["warm_e8"] += 1
            (
                codes_c, rscales_c, eff_signs, u_t, v_t, has_tower,
                m, n_pad, b_per_row, r_rank, shift_val,
                blk, n_blks, log2_b, inv_sqrt_b, block_m, block_r, grid_m,
            ) = meta
            dev = x_f32.device
            x_rot = self._get_scratch("x_rot", n_pad, dev)
            y_out = self._get_scratch(out_name, m, dev)
            self._btk_blocked_fwht[(1, n_blks)](
                x_f32, eff_signs, x_rot,
                n_pad, n_pad, n_blks, blk,
                HAS_SIGNS=True, INVERSE=False, BLOCK_H=blk, LOG2_B=log2_b, INV_SQRT_B=inv_sqrt_b,
                num_warps=4,
            )
            if has_tower:
                z_t = F.linear(x_bf16, v_t).to(torch.float32)
                u_ptr = u_t
                stride_um = r_rank
            else:
                z_t = x_rot
                u_ptr = x_rot
                stride_um = 0
            self._fast_kernels["e8_2bit_vec_gemv"][(grid_m, 1)](
                codes_c, rscales_c, x_rot, u_ptr, z_t, x_rot, y_out,
                m, b_per_row, r_rank, shift_val,
                b_per_row, n_pad, stride_um, r_rank, m,
                BLOCK_M=block_m, BLOCK_V=16, BLOCK_R=block_r, HAS_TOWER=has_tower, HAS_BIAS=False,
                num_warps=4,
            )
            return y_out

        def _get_or_decode_cold_codes(self, proj_tag: str, eid: int, tans_stream: Any) -> Any:
            """Return GPU `uint8` codes from bounded LRU cache, decoding via 32-way Triton on miss."""
            cache_key = (proj_tag, eid)
            if self.cold_decode_cache_slots > 0:
                cached = self._cold_code_cache.get(cache_key)
                if cached is not None:
                    self._cold_code_cache.move_to_end(cache_key)
                    self.dispatch_stats["cold_tans_e8_cache_hit"] += 1
                    return cached
                dec_backend = "triton" if self._use_triton_tans else "auto"
                codes = tans_decode_e8_codes(tans_stream, backend=dec_backend)
                self.dispatch_stats["cold_tans_e8_gpu_decode"] += 1
                self._cold_code_cache[cache_key] = codes
                if len(self._cold_code_cache) > self.cold_decode_cache_slots:
                    self._cold_code_cache.popitem(last=False)
                return codes
            dec_backend = "triton" if self._use_triton_tans else "auto"
            self.dispatch_stats["cold_tans_e8_gpu_decode"] += 1
            return tans_decode_e8_codes(tans_stream, backend=dec_backend)

        def _ensure_cold_pool_slots(self, pool: _ColdBatchedPool, eids: Sequence[int]) -> list[int]:
            """Return GPU slab slot indices for all `eids`, decoding misses via Triton into the lazy LRU slab."""
            # First promote all already-resident experts so none in this batch can be evicted by another miss!
            misses: list[int] = []
            for eid in eids:
                if eid in pool.lru_slots:
                    pool.lru_slots.move_to_end(eid)
                    self.dispatch_stats["cold_tans_e8_cache_hit"] += 1
                else:
                    misses.append(eid)

            if misses:
                dec_backend = "triton" if self._use_triton_tans else "auto"
                for eid in misses:
                    if eid in pool.lru_slots:
                        pool.lru_slots.move_to_end(eid)
                        continue
                    if pool.next_free_slot < pool.max_slots:
                        slot = pool.next_free_slot
                        pool.next_free_slot += 1
                        cur_cap = 0 if pool.pool_u8 is None else int(pool.pool_u8.shape[0])
                        if slot >= cur_cap:
                            new_cap = min(pool.max_slots, max(16, cur_cap * 2, slot + 1))
                            new_slab = torch.empty((new_cap, pool.num_bytes), dtype=torch.uint8, device=pool.device)
                            if pool.pool_u8 is not None and cur_cap > 0:
                                new_slab[:cur_cap].copy_(pool.pool_u8)
                            pool.pool_u8 = new_slab
                    else:
                        _, slot = pool.lru_slots.popitem(last=False)
                    codes = tans_decode_e8_codes(pool.tans_streams[eid], backend=dec_backend)
                    pool.pool_u8[slot].copy_(codes.reshape(-1))
                    pool.lru_slots[eid] = slot
                    self.dispatch_stats["cold_tans_e8_gpu_decode"] += 1

            return [pool.lru_slots[eid] for eid in eids]

        def _run_cold_batched_proj(
            self,
            pool: _ColdBatchedPool,
            eids: Sequence[int],
            cidx_t: Any,
            x_f32: Any,
            mean_t: Any,
            vproj_t: Any,
            *,
            x_shared: bool,
            out_name: str,
        ) -> Any:
            k_n = len(eids)
            slots = self._ensure_cold_pool_slots(pool, eids)
            slot_t = torch.tensor(slots, dtype=torch.int32, device=pool.device)
            x_rot = self._get_batch_scratch("cold_xrot", k_n, pool.n_pad, pool.device)
            y_out = self._get_batch_scratch(out_name, k_n, pool.m, pool.device)
            self._fast_kernels["batched_blocked_fwht"][(k_n, pool.n_blks)](
                x_f32, pool.eff_signs_tbl, cidx_t, x_rot,
                pool.n_pad, pool.n_blks,
                X_SHARED=x_shared, BLOCK_H=pool.blk, LOG2_B=pool.log2_b, INV_SQRT_B=pool.inv_sqrt_b,
                num_warps=4,
            )
            self._fast_kernels["batched_e8_1p6bit_gemv"][(pool.grid_m, k_n)](
                pool.pool_u8, self._base3_lut, pool.rscales_tbl, pool.shifts_tbl, pool.cores_tbl,
                pool.u_shared, vproj_t, mean_t, x_rot, cidx_t, slot_t, y_out,
                pool.m, pool.b_per_row, pool.num_bytes, pool.num_bytes, pool.r_rank, pool.n_pad,
                V_SHARED=x_shared, BLOCK_M=pool.block_m, BLOCK_V=16, BLOCK_R=pool.block_r,
                num_warps=4,
            )
            return y_out

        def _run_warm_batched_proj(
            self,
            wtbl: _WarmBatchedTable,
            cidx_t: Any,
            cidx_long: Any,
            x_f32: Any,
            x_bf16: Any,
            *,
            x_shared: bool,
            out_name: str,
        ) -> Any:
            k_n = int(cidx_t.shape[0])
            self.dispatch_stats["warm_e8"] += k_n
            dev = x_f32.device
            x_rot = self._get_batch_scratch("warm_xrot", k_n, wtbl.n_pad, dev)
            y_out = self._get_batch_scratch(out_name, k_n, wtbl.m, dev)
            self._fast_kernels["batched_blocked_fwht"][(k_n, wtbl.n_blks)](
                x_f32, wtbl.eff_signs_tbl, cidx_t, x_rot,
                wtbl.n_pad, wtbl.n_blks,
                X_SHARED=x_shared, BLOCK_H=wtbl.blk, LOG2_B=wtbl.log2_b, INV_SQRT_B=wtbl.inv_sqrt_b,
                num_warps=4,
            )
            if wtbl.has_tower:
                v_sel = wtbl.v_tbl.index_select(0, cidx_long)  # (K, R, N_pad)
                if x_shared:
                    # (K, R, N_pad) @ (N_pad, 1) -> (K, R)
                    z_t = torch.matmul(v_sel, x_bf16[0]).to(torch.float32).contiguous()
                else:
                    # (K, R, N_pad) bmm (K, N_pad, 1) -> (K, R)
                    z_t = torch.bmm(v_sel, x_bf16.unsqueeze(-1)).squeeze(-1).to(torch.float32).contiguous()
                u_ptr = wtbl.u_tbl
            else:
                z_t = x_rot
                u_ptr = x_rot
            self._fast_kernels["batched_e8_2bit_gemv"][(wtbl.grid_m, k_n)](
                wtbl.codes_tbl, wtbl.rscales_tbl, wtbl.shifts_tbl, u_ptr, z_t, x_rot, cidx_t, y_out,
                wtbl.m, wtbl.b_per_row, wtbl.r_rank, wtbl.n_pad,
                HAS_TOWER=wtbl.has_tower, BLOCK_M=wtbl.block_m, BLOCK_V=16, BLOCK_R=wtbl.block_r,
                num_warps=4,
            )
            return y_out

        def _mm_cold_1tok_fast(
            self,
            grp: _ColdGroupPrepared,
            proj_tag: str,
            eid: int,
            x_f32: Any,
            mean_1d: Any,
            v_proj: Any,
            out_name: str,
        ) -> Any:
            meta = grp.fast_meta.get(eid)
            if meta is None:
                return self._mm_cold_prepared(
                    grp, proj_tag, eid, x_f32,
                    precomputed_mean_out=mean_1d.unsqueeze(0),
                    precomputed_v_proj=v_proj,
                )
            (
                tans_stream, rscales_c, eff_signs, core_f32, u_c,
                m, n_pad, b_per_row, r_rank, shift_val,
                blk, n_blks, log2_b, inv_sqrt_b, block_m, block_r, grid_m,
            ) = meta
            codes = self._get_or_decode_cold_codes(proj_tag, eid, tans_stream)
            dev = x_f32.device
            x_rot = self._get_scratch("x_rot", n_pad, dev)
            y_out = self._get_scratch(out_name, m, dev)
            self._btk_blocked_fwht[(1, n_blks)](
                x_f32, eff_signs, x_rot,
                n_pad, n_pad, n_blks, blk,
                HAS_SIGNS=True, INVERSE=False, BLOCK_H=blk, LOG2_B=log2_b, INV_SQRT_B=inv_sqrt_b,
                num_warps=4,
            )
            z_t = v_proj * core_f32
            self._fast_kernels["e8_1p6bit_vec_gemv"][(grid_m, 1)](
                codes, self._base3_lut, rscales_c, x_rot, u_c, z_t, mean_1d, y_out,
                m, b_per_row, int(codes.numel()), r_rank, shift_val,
                n_pad, r_rank, r_rank, m,
                BLOCK_M=block_m, BLOCK_V=16, BLOCK_R=block_r, HAS_TOWER=True, HAS_BIAS=True,
                num_warps=4,
            )
            return y_out

        def _mm_hero(self, pkg: Any, x_f32: Any) -> Any:
            self.dispatch_stats["hero_nvfp4_svd"] += 1
            return ActivationWeightedHessianSVDTower.matmul(pkg, x_f32, force_torch=self.force_torch)

        def _mm_warm(self, pkg: Any, x_f32: Any) -> Any:
            if isinstance(pkg, PackedE8Weight):
                self.dispatch_stats["warm_e8"] += 1
                return self._e8_gemv_zero_bounce(x_f32, pkg)
            self.dispatch_stats["warm_nvfp4_svd"] += 1
            return ActivationWeightedHessianSVDTower.matmul(pkg, x_f32, force_torch=self.force_torch)

        def _decode_tans_to_e8(self, proj_tag: str, eid: int, tans_pkg: PackedTANSE8Weight) -> PackedE8Weight:
            """Decode 32-way tANS codes 100% on-device (Triton GPU when on CUDA, zero CPU<->GPU bounce!)."""
            codes = self._get_or_decode_cold_codes(proj_tag, eid, tans_pkg.tans_stream)
            if tans_pkg.dual_tans is not None:
                dual_e8 = self._decode_tans_to_e8(f"{proj_tag}_dual", eid, tans_pkg.dual_tans)
                return dataclasses.replace(tans_pkg.e8_template, packed_codes=codes, dual_pkg=dual_e8)
            return dataclasses.replace(tans_pkg.e8_template, packed_codes=codes)

        def _mm_cold_prepared(
            self,
            grp: _ColdGroupPrepared,
            proj_tag: str,
            eid: int,
            x_f32: Any,
            *,
            precomputed_mean_out: Any = None,
            precomputed_v_proj: Any = None,
        ) -> Any:
            pe = grp.experts[eid]
            if precomputed_mean_out is not None:
                mean_out = precomputed_mean_out
            else:
                mean_out = F.linear(x_f32.to(grp.w_mean_bf16.dtype), grp.w_mean_bf16).to(torch.float32)

            if precomputed_v_proj is not None:
                v_proj = precomputed_v_proj
            else:
                v_proj = (x_f32.to(grp.v_shared_bf16.dtype) @ grp.v_shared_bf16).to(torch.float32)

            core_f = pe.core_bf16.to(torch.float32)
            u_f = grp.u_shared_bf16.to(torch.float32)
            if grp.core_mode == "diagonal":
                shared_out = (v_proj * core_f.unsqueeze(0)) @ u_f.T
            else:
                shared_out = (v_proj @ core_f.T) @ u_f.T

            if grp.kind == "tans_e8":
                tans_pkg: PackedTANSE8Weight = pe.residual_tans_e8
                if tans_pkg.e8_template.mode == "e8_1bit":
                    self.dispatch_stats["cold_tans_e8_fused"] += 1
                    res_out = triton_fused_tans_e8_gemv(x_f32, tans_pkg, force_torch=self.force_torch)
                else:
                    restored_e8 = self._decode_tans_to_e8(proj_tag, eid, tans_pkg)
                    res_out = self._e8_gemv_zero_bounce(x_f32, restored_e8)
            else:
                self.dispatch_stats["cold_e8_group"] += 1
                res_out = self._e8_gemv_zero_bounce(x_f32, pe.residual_e8)

            return mean_out + shared_out + res_out

        def forward(
            self,
            hidden_states: Any,
            top_k_index: Any,
            top_k_weights: Any,
        ) -> Any:
            orig_shape = hidden_states.shape
            out_dtype = hidden_states.dtype
            x_flat = hidden_states.reshape(-1, orig_shape[-1])
            n_tokens = int(x_flat.shape[0])
            if n_tokens == 0:
                return torch.zeros_like(hidden_states)

            idx_2d = top_k_index.reshape(n_tokens, -1)
            w_2d = top_k_weights.reshape(n_tokens, -1)
            top_k = int(idx_2d.shape[1])

            final_acc = torch.zeros((n_tokens, orig_shape[-1]), dtype=torch.float32, device=x_flat.device)

            # Fast path for single-token interactive decode (B*T == 1, 1 D2H sync + batched multi-expert Triton!)
            if n_tokens == 1:
                x_f32 = x_flat.to(torch.float32).contiguous()
                dev = x_flat.device
                # Combine expert indices & weights into ONE tiny D2H sync (halves CUDA-CPU syncs!)
                if dev.type == "cuda":
                    cat_host = torch.cat((idx_2d[0].to(torch.float32), w_2d[0].to(torch.float32)), dim=0).tolist()
                    eids_list = [int(cat_host[i]) for i in range(top_k)]
                    ws_list = cat_host[top_k:]
                else:
                    eids_list = idx_2d[0].tolist()
                    ws_list = w_2d[0].to(torch.float32).tolist()

                use_fast = bool(self._use_fast_native_triton and dev.type == "cuda")
                x_bf16 = x_flat.to(self.compute_dtype).contiguous() if use_fast else None

                has_cold_up = isinstance(self.cold_e8_up, _ColdGroupPrepared)
                has_cold_gt = isinstance(self.cold_e8_gate, _ColdGroupPrepared)
                has_cold_dn = isinstance(self.cold_e8_down, _ColdGroupPrepared)
                cold_pool_up = self.cold_e8_up.batched_pool if has_cold_up else None
                cold_pool_gt = self.cold_e8_gate.batched_pool if has_cold_gt else None
                cold_pool_dn = self.cold_e8_down.batched_pool if has_cold_dn else None
                can_batch_cold = bool(
                    use_fast
                    and cold_pool_up is not None
                    and cold_pool_gt is not None
                    and cold_pool_dn is not None
                )
                wb_up = self._warm_batched.get("up") if use_fast else None
                wb_gt = self._warm_batched.get("gate") if use_fast else None
                wb_dn = self._warm_batched.get("down") if use_fast else None
                can_batch_warm = bool(wb_up is not None and wb_gt is not None and wb_dn is not None)

                warm_batch_eids: list[int] = []
                warm_batch_ws: list[float] = []
                cold_batch_eids: list[int] = []
                cold_batch_ws: list[float] = []
                up_mean_1 = up_vproj_1 = None
                gt_mean_1 = gt_vproj_1 = None
                cold_down_batch: list[tuple[int, float, Any]] = []

                for slot_i in range(top_k):
                    eid = int(eids_list[slot_i])
                    wt = float(ws_list[slot_i])
                    if eid < 0 or eid >= self.num_experts or wt == 0.0:
                        continue
                    self.dispatch_stats["total_expert_calls"] += 1

                    if eid in self.hero_up:
                        if use_fast:
                            up_out = self._mm_hero_1tok_fast("up", eid, x_f32, x_bf16, "up")
                            if eid in self.hero_gate:
                                gate_out = self._mm_hero_1tok_fast("gate", eid, x_f32, x_bf16, "gate")
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_hero_1tok_fast("down", eid, h_e, h_e.to(self.compute_dtype), "down")
                        else:
                            up_out = self._mm_hero(self.hero_up[eid], x_f32)
                            if eid in self.hero_gate:
                                gate_out = self._mm_hero(self.hero_gate[eid], x_f32)
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_hero(self.hero_down[eid], h_e)
                        final_acc.add_(y_e, alpha=wt)
                    elif eid in self.warm_up:
                        if (
                            can_batch_warm
                            and eid in wb_up.eid_to_cidx
                            and eid in wb_gt.eid_to_cidx
                            and eid in wb_dn.eid_to_cidx
                        ):
                            warm_batch_eids.append(eid)
                            warm_batch_ws.append(wt)
                        elif use_fast:
                            up_out = self._mm_warm_1tok_fast("up", eid, x_f32, x_bf16, "up")
                            if eid in self.warm_gate:
                                gate_out = self._mm_warm_1tok_fast("gate", eid, x_f32, x_bf16, "gate")
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_warm_1tok_fast("down", eid, h_e, h_e.to(self.compute_dtype), "down")
                            final_acc.add_(y_e, alpha=wt)
                        else:
                            up_out = self._mm_warm(self.warm_up[eid], x_f32)
                            if eid in self.warm_gate:
                                gate_out = self._mm_warm(self.warm_gate[eid], x_f32)
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_warm(self.warm_down[eid], h_e)
                            final_acc.add_(y_e, alpha=wt)
                    elif has_cold_up and eid in self.cold_e8_up.experts:
                        if (
                            can_batch_cold
                            and eid in cold_pool_up.eid_to_cidx
                            and eid in cold_pool_gt.eid_to_cidx
                            and eid in cold_pool_dn.eid_to_cidx
                        ):
                            cold_batch_eids.append(eid)
                            cold_batch_ws.append(wt)
                        else:
                            if up_mean_1 is None:
                                g_up = self.cold_e8_up
                                x_c = x_bf16 if (x_bf16 is not None and x_bf16.dtype == g_up.w_mean_bf16.dtype) else x_f32.to(g_up.w_mean_bf16.dtype)
                                up_mean_1 = F.linear(x_c, g_up.w_mean_bf16).to(torch.float32)
                                up_vproj_1 = (x_c @ g_up.v_shared_bf16).to(torch.float32)
                            if use_fast and eid in self.cold_e8_up.fast_meta:
                                up_out = self._mm_cold_1tok_fast(
                                    self.cold_e8_up, "up", eid, x_f32, up_mean_1[0], up_vproj_1, "up",
                                )
                            else:
                                up_out = self._mm_cold_prepared(
                                    self.cold_e8_up, "up", eid, x_f32,
                                    precomputed_mean_out=up_mean_1, precomputed_v_proj=up_vproj_1,
                                )
                            if has_cold_gt and eid in self.cold_e8_gate.experts:
                                if gt_mean_1 is None:
                                    g_gt = self.cold_e8_gate
                                    x_c = x_bf16 if (x_bf16 is not None and x_bf16.dtype == g_gt.w_mean_bf16.dtype) else x_f32.to(g_gt.w_mean_bf16.dtype)
                                    gt_mean_1 = F.linear(x_c, g_gt.w_mean_bf16).to(torch.float32)
                                    gt_vproj_1 = (x_c @ g_gt.v_shared_bf16).to(torch.float32)
                                if use_fast and eid in self.cold_e8_gate.fast_meta:
                                    gate_out = self._mm_cold_1tok_fast(
                                        self.cold_e8_gate, "gate", eid, x_f32, gt_mean_1[0], gt_vproj_1, "gate",
                                    )
                                else:
                                    gate_out = self._mm_cold_prepared(
                                        self.cold_e8_gate, "gate", eid, x_f32,
                                        precomputed_mean_out=gt_mean_1, precomputed_v_proj=gt_vproj_1,
                                    )
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)

                            if use_fast and has_cold_dn and eid in self.cold_e8_down.fast_meta:
                                cold_down_batch.append((eid, wt, h_e))
                            else:
                                y_e = self._mm_cold_prepared(self.cold_e8_down, "down", eid, h_e)
                                final_acc.add_(y_e, alpha=wt)
                    elif isinstance(self.cold_e8_up, dict) and eid in self.cold_e8_up:
                        self.dispatch_stats["cold_e8_bank"] += 1
                        up_out = self._e8_gemv_zero_bounce(x_f32, self.cold_e8_up[eid])
                        if isinstance(self.cold_e8_gate, dict) and eid in self.cold_e8_gate:
                            gate_out = self._e8_gemv_zero_bounce(x_f32, self.cold_e8_gate[eid])
                            h_e = self.act_fn(gate_out) * up_out
                        else:
                            h_e = self.act_fn(up_out)
                        y_e = self._e8_gemv_zero_bounce(h_e, self.cold_e8_down[eid])
                        final_acc.add_(y_e, alpha=wt)
                    else:
                        y_e = self._forward_cold_fallback(eid, x_f32)
                        final_acc.add_(y_e, alpha=wt)

                # Execute ALL active Warm E8-2bit experts in ONE batched pass (6 Triton launches total!)
                if warm_batch_eids:
                    assert wb_up is not None and wb_gt is not None and wb_dn is not None and x_bf16 is not None
                    if len(warm_batch_eids) == 1:
                        eid0, wt0 = warm_batch_eids[0], warm_batch_ws[0]
                        up_out = self._mm_warm_1tok_fast("up", eid0, x_f32, x_bf16, "up")
                        gate_out = self._mm_warm_1tok_fast("gate", eid0, x_f32, x_bf16, "gate")
                        h_e = self.act_fn(gate_out) * up_out
                        y_e = self._mm_warm_1tok_fast("down", eid0, h_e, h_e.to(self.compute_dtype), "down")
                        final_acc.add_(y_e, alpha=wt0)
                    else:
                        wc_up = [wb_up.eid_to_cidx[e] for e in warm_batch_eids]
                        wc_gt = [wb_gt.eid_to_cidx[e] for e in warm_batch_eids]
                        wc_dn = [wb_dn.eid_to_cidx[e] for e in warm_batch_eids]
                        cidx_up_t = torch.tensor(wc_up, dtype=torch.int32, device=dev)
                        cidx_up_l = cidx_up_t.to(torch.long)
                        y_w_up = self._run_warm_batched_proj(
                            wb_up, cidx_up_t, cidx_up_l, x_f32, x_bf16, x_shared=True, out_name="warm_up",
                        )
                        cidx_gt_t = cidx_up_t if wc_gt == wc_up else torch.tensor(wc_gt, dtype=torch.int32, device=dev)
                        cidx_gt_l = cidx_up_l if wc_gt == wc_up else cidx_gt_t.to(torch.long)
                        y_w_gt = self._run_warm_batched_proj(
                            wb_gt, cidx_gt_t, cidx_gt_l, x_f32, x_bf16, x_shared=True, out_name="warm_gt",
                        )
                        h_w = (self.act_fn(y_w_gt) * y_w_up).contiguous()
                        cidx_dn_t = cidx_up_t if wc_dn == wc_up else torch.tensor(wc_dn, dtype=torch.int32, device=dev)
                        cidx_dn_l = cidx_up_l if wc_dn == wc_up else cidx_dn_t.to(torch.long)
                        y_w_dn = self._run_warm_batched_proj(
                            wb_dn, cidx_dn_t, cidx_dn_l, h_w, h_w.to(self.compute_dtype), x_shared=False, out_name="warm_dn",
                        )
                        w_vec = torch.tensor(warm_batch_ws, dtype=torch.float32, device=dev)
                        final_acc.add_(torch.matmul(w_vec.unsqueeze(0), y_w_dn))

                # Execute ALL active Cold E8-1.6bit experts in ONE batched pass (6 Triton launches total!)
                if cold_batch_eids:
                    assert cold_pool_up is not None and cold_pool_gt is not None and cold_pool_dn is not None
                    g_up = self.cold_e8_up
                    g_gt = self.cold_e8_gate
                    g_dn = self.cold_e8_down
                    if up_mean_1 is None:
                        x_c = x_bf16 if (x_bf16 is not None and x_bf16.dtype == g_up.w_mean_bf16.dtype) else x_f32.to(g_up.w_mean_bf16.dtype)
                        up_mean_1 = F.linear(x_c, g_up.w_mean_bf16).to(torch.float32)
                        up_vproj_1 = (x_c @ g_up.v_shared_bf16).to(torch.float32)
                    if gt_mean_1 is None:
                        x_c = x_bf16 if (x_bf16 is not None and x_bf16.dtype == g_gt.w_mean_bf16.dtype) else x_f32.to(g_gt.w_mean_bf16.dtype)
                        gt_mean_1 = F.linear(x_c, g_gt.w_mean_bf16).to(torch.float32)
                        gt_vproj_1 = (x_c @ g_gt.v_shared_bf16).to(torch.float32)

                    max_chunk = min(cold_pool_up.max_slots, cold_pool_gt.max_slots, cold_pool_dn.max_slots)
                    for ch0 in range(0, len(cold_batch_eids), max_chunk):
                        sub_eids = cold_batch_eids[ch0 : ch0 + max_chunk]
                        sub_ws = cold_batch_ws[ch0 : ch0 + max_chunk]
                        cc_up = [cold_pool_up.eid_to_cidx[e] for e in sub_eids]
                        cc_gt = [cold_pool_gt.eid_to_cidx[e] for e in sub_eids]
                        cc_dn = [cold_pool_dn.eid_to_cidx[e] for e in sub_eids]
                        cidx_up_t = torch.tensor(cc_up, dtype=torch.int32, device=dev)
                        y_c_up = self._run_cold_batched_proj(
                            cold_pool_up, sub_eids, cidx_up_t, x_f32, up_mean_1, up_vproj_1,
                            x_shared=True, out_name="cold_up",
                        )
                        cidx_gt_t = cidx_up_t if cc_gt == cc_up else torch.tensor(cc_gt, dtype=torch.int32, device=dev)
                        y_c_gt = self._run_cold_batched_proj(
                            cold_pool_gt, sub_eids, cidx_gt_t, x_f32, gt_mean_1, gt_vproj_1,
                            x_shared=True, out_name="cold_gt",
                        )
                        h_c_f32 = (self.act_fn(y_c_gt) * y_c_up).contiguous()
                        h_c_bf = h_c_f32.to(g_dn.w_mean_bf16.dtype)
                        dn_means = F.linear(h_c_bf, g_dn.w_mean_bf16).to(torch.float32)
                        dn_vprojs = (h_c_bf @ g_dn.v_shared_bf16).to(torch.float32)
                        cidx_dn_t = cidx_up_t if cc_dn == cc_up else torch.tensor(cc_dn, dtype=torch.int32, device=dev)
                        y_c_dn = self._run_cold_batched_proj(
                            cold_pool_dn, sub_eids, cidx_dn_t, h_c_f32, dn_means, dn_vprojs,
                            x_shared=False, out_name="cold_dn",
                        )
                        w_vec = torch.tensor(sub_ws, dtype=torch.float32, device=dev)
                        final_acc.add_(torch.matmul(w_vec.unsqueeze(0), y_c_dn))

                if cold_down_batch:
                    g_dn = self.cold_e8_down
                    h_stack = (
                        cold_down_batch[0][2]
                        if len(cold_down_batch) == 1
                        else torch.cat([item[2] for item in cold_down_batch], dim=0)
                    )
                    h_c = h_stack.to(g_dn.w_mean_bf16.dtype)
                    dn_means = F.linear(h_c, g_dn.w_mean_bf16).to(torch.float32)
                    dn_vprojs = (h_c @ g_dn.v_shared_bf16).to(torch.float32)
                    for j, (eid, wt, h_e) in enumerate(cold_down_batch):
                        y_e = self._mm_cold_1tok_fast(
                            g_dn, "down", eid, h_e, dn_means[j], dn_vprojs[j : j + 1], "down",
                        )
                        final_acc.add_(y_e, alpha=wt)

                return final_acc.reshape(orig_shape).to(dtype=out_dtype)

            # Multi-token prefill / batched path: group routed tokens by unique expert_id!
            flat_eids = idx_2d.reshape(-1)
            flat_ws = w_2d.reshape(-1).to(torch.float32)
            flat_toks = torch.arange(n_tokens, device=x_flat.device, dtype=torch.long).repeat_interleave(top_k)

            valid = (flat_eids >= 0) & (flat_eids < self.num_experts) & (flat_ws != 0.0)
            if not bool(valid.any().item()):
                return final_acc.reshape(orig_shape).to(dtype=out_dtype)

            v_eids = flat_eids[valid]
            v_ws = flat_ws[valid]
            v_toks = flat_toks[valid]
            x_all_f32 = x_flat.to(torch.float32)

            has_cold_up = isinstance(self.cold_e8_up, _ColdGroupPrepared)
            has_cold_gt = isinstance(self.cold_e8_gate, _ColdGroupPrepared)
            all_up_mean = all_up_vproj = None
            all_gt_mean = all_gt_vproj = None

            unique_eids = torch.unique(v_eids).tolist()
            for eid_raw in unique_eids:
                eid = int(eid_raw)
                sel = v_eids == eid
                t_sel = v_toks[sel]
                w_sel = v_ws[sel].unsqueeze(-1)
                x_e = x_all_f32.index_select(0, t_sel)
                self.dispatch_stats["total_expert_calls"] += 1

                if eid in self.hero_up:
                    up_out = self._mm_hero(self.hero_up[eid], x_e)
                    if eid in self.hero_gate:
                        gate_out = self._mm_hero(self.hero_gate[eid], x_e)
                        h_e = self.act_fn(gate_out) * up_out
                    else:
                        h_e = self.act_fn(up_out)
                    y_e = self._mm_hero(self.hero_down[eid], h_e)
                elif eid in self.warm_up:
                    up_out = self._mm_warm(self.warm_up[eid], x_e)
                    if eid in self.warm_gate:
                        gate_out = self._mm_warm(self.warm_gate[eid], x_e)
                        h_e = self.act_fn(gate_out) * up_out
                    else:
                        h_e = self.act_fn(up_out)
                    y_e = self._mm_warm(self.warm_down[eid], h_e)
                elif has_cold_up and eid in self.cold_e8_up.experts:
                    if all_up_mean is None:
                        g_up = self.cold_e8_up
                        x_c = x_all_f32.to(g_up.w_mean_bf16.dtype)
                        all_up_mean = F.linear(x_c, g_up.w_mean_bf16).to(torch.float32)
                        all_up_vproj = (x_c @ g_up.v_shared_bf16).to(torch.float32)
                    up_out = self._mm_cold_prepared(
                        self.cold_e8_up, "up", eid, x_e,
                        precomputed_mean_out=all_up_mean.index_select(0, t_sel),
                        precomputed_v_proj=all_up_vproj.index_select(0, t_sel),
                    )
                    if has_cold_gt and eid in self.cold_e8_gate.experts:
                        if all_gt_mean is None:
                            g_gt = self.cold_e8_gate
                            x_c = x_all_f32.to(g_gt.w_mean_bf16.dtype)
                            all_gt_mean = F.linear(x_c, g_gt.w_mean_bf16).to(torch.float32)
                            all_gt_vproj = (x_c @ g_gt.v_shared_bf16).to(torch.float32)
                        gate_out = self._mm_cold_prepared(
                            self.cold_e8_gate, "gate", eid, x_e,
                            precomputed_mean_out=all_gt_mean.index_select(0, t_sel),
                            precomputed_v_proj=all_gt_vproj.index_select(0, t_sel),
                        )
                        h_e = self.act_fn(gate_out) * up_out
                    else:
                        h_e = self.act_fn(up_out)
                    y_e = self._mm_cold_prepared(self.cold_e8_down, "down", eid, h_e)
                elif isinstance(self.cold_e8_up, dict) and eid in self.cold_e8_up:
                    self.dispatch_stats["cold_e8_bank"] += 1
                    up_out = self._e8_gemv_zero_bounce(x_e, self.cold_e8_up[eid])
                    if isinstance(self.cold_e8_gate, dict) and eid in self.cold_e8_gate:
                        gate_out = self._e8_gemv_zero_bounce(x_e, self.cold_e8_gate[eid])
                        h_e = self.act_fn(gate_out) * up_out
                    else:
                        h_e = self.act_fn(up_out)
                    y_e = self._e8_gemv_zero_bounce(h_e, self.cold_e8_down[eid])
                else:
                    y_e = self._forward_cold_fallback(eid, x_e)

                final_acc.index_add_(0, t_sel, y_e * w_sel)

            return final_acc.reshape(orig_shape).to(dtype=out_dtype)

        def _forward_cold_fallback(self, eid: int, x_e: Any) -> Any:
            """Fallback for BitNet-1.58b / Leech-24 / Cross-Expert Motif cold groups."""
            from .adaptive_moe_efficiency import CrossExpertSharedBasisCompressor

            self.dispatch_stats["cold_fallback"] += 1
            if self.cold_up is not None and eid in self.cold_up.experts:
                up_w = CrossExpertSharedBasisCompressor.reconstruct_expert(self.cold_up, eid).to(x_e.device, torch.float32)
                dn_w = CrossExpertSharedBasisCompressor.reconstruct_expert(self.cold_down, eid).to(x_e.device, torch.float32)
                if self.cold_gate is not None and eid in self.cold_gate.experts:
                    gt_w = CrossExpertSharedBasisCompressor.reconstruct_expert(self.cold_gate, eid).to(x_e.device, torch.float32)
                    h_e = self.act_fn(F.linear(x_e, gt_w)) * F.linear(x_e, up_w)
                else:
                    h_e = self.act_fn(F.linear(x_e, up_w))
                return F.linear(h_e, dn_w)
            raise KeyError(f"expert_id={eid} missing from Qwen4CompressedE8Experts(layer={self.layer_idx})")

        def extra_repr(self) -> str:
            n_hero = len(self.hero_up)
            n_warm = len(self.warm_up)
            if isinstance(self.cold_e8_up, _ColdGroupPrepared):
                n_cold = len(self.cold_e8_up.experts)
                c_tag = f"{self.cold_e8_up.kind}:{self.cold_e8_up.e8_mode}"
            elif isinstance(self.cold_e8_up, dict):
                n_cold = len(self.cold_e8_up)
                c_tag = "e8_bank"
            elif self.cold_up is not None:
                n_cold = len(self.cold_up.experts)
                c_tag = "bitnet158"
            else:
                n_cold = 0
                c_tag = "none"
            return (
                f"layer={self.layer_idx}, num_experts={self.num_experts}, "
                f"hidden={self.hidden_dim}, inter={self.intermediate_dim}, "
                f"hero={n_hero}, warm={n_warm}, cold={n_cold}({c_tag}), "
                f"device={self.device}"
            )

    class Qwen4CompressedPLEModule(nn.Module):
        """Drop-in replacement for Qwen4's 128-shard `ngram_embedding` Per-Layer Embedding table.

        Keeps the compact `~1.55 GiB` compressed `PackedColdE8TANSTable` shards strictly on
        CPU RAM and decodes ONLY the active rows' chunks in `O(1)` — using a 32-way Triton
        GPU selected-chunk decoder (`~0.4 ms/token`, `~2.1 MiB` cached tables on GPU) when
        `decode_device` is CUDA, and exact CPU `lookup_cold_rows_e8_tans` otherwise!

        Exposes a 0-byte CPU `weight` buffer so `Qwen4MoeTextNGramEmbedding.forward`'s
        `self.ngram_embedding.weight.device` check resolves cleanly to `cpu` without any
        monkey-patching of HuggingFace `transformers`.
        """

        def __init__(
            self,
            shards: Sequence[PackedColdE8TANSTable],
            *,
            out_dtype: Any = None,
            row_cache_slots: int = 4096,
            decode_device: Any = None,
        ) -> None:
            super().__init__()
            if not shards:
                raise ValueError("Qwen4CompressedPLEModule requires at least one PackedColdE8TANSTable shard")
            self.shards: list[PackedColdE8TANSTable] = list(shards)
            self.num_shards = len(self.shards)
            self.embedding_dim = int(self.shards[0].dim)
            self.out_dtype = out_dtype if out_dtype is not None else torch.bfloat16
            self._decode_device = _resolve_device(decode_device) if decode_device is not None else torch.device("cpu")

            offsets: list[int] = [0]
            row_counts: list[int] = []
            for s in self.shards:
                if int(s.dim) != self.embedding_dim:
                    raise ValueError(
                        f"Inconsistent PLE shard embedding_dim: expected {self.embedding_dim}, got {s.dim}"
                    )
                rc = int(s.num_rows)
                row_counts.append(rc)
                offsets.append(offsets[-1] + rc)

            self.shard_offsets: list[int] = offsets
            self.num_embeddings: int = offsets[-1]
            self.uniform_shard_rows: int | None = (
                row_counts[0] if all(r == row_counts[0] for r in row_counts) else None
            )
            self.resident_ram_bytes: int = sum(int(s.total_bytes) for s in self.shards)

            # 0-byte CPU marker buffer satisfying `Qwen4MoeTextNGramEmbedding.forward` line 906!
            self.register_buffer("weight", torch.empty((0,), dtype=self.out_dtype, device="cpu"), persistent=False)

            # Optional GPU-accelerated Triton selected-chunk decoder (~2.1 MiB GPU tables -> >300x faster!)
            self._can_gpu_ple: bool = False
            self._ple_kernel: Any = None
            self._gpu_tables: Any = None
            self._gpu_shard_signs: Any = None
            self._gpu_shard_means: Any = None
            self._gpu_cb: Any = None
            self._gpu_table_size: int = 0
            self._gpu_table_log: int = 12
            self._gpu_padded_dim: int = 0
            self._gpu_b_per_row: int = 0
            self._gpu_fwht_blk: int = 0
            self._gpu_use_hadamard: bool = False
            self._init_gpu_ple_tables()

            # Compact LRU row cache (~1 MiB for 4096 rows of dim=128 BF16) for hot n-grams
            self.row_cache_slots = max(0, int(row_cache_slots))
            self._row_cache: OrderedDict[int, Any] = OrderedDict()

            self.lookup_calls: int = 0
            self.rows_fetched: int = 0
            self.rows_cache_hits: int = 0
            self.chunks_decoded: int = 0

        def _init_gpu_ple_tables(self) -> None:
            if self._decode_device.type != "cuda" or not _get_triton_available():
                return
            if get_triton_backend_mode() != "native":
                return
            fk = _build_fast_triton_kernels()
            if "ple_selected_chunks" not in fk:
                return
            s0 = self.shards[0]
            tbl_sz = int(s0.tans_stream.decode_table_i32.numel())
            pad_dim = int(s0.padded_dim)
            fwht_blk = int(s0.fwht_block_size)
            use_had = bool(s0.use_hadamard)
            if tbl_sz <= 0 or (tbl_sz & (tbl_sz - 1)) != 0 or int(s0.tans_stream.num_lanes) != 32:
                return
            if (pad_dim % 8) != 0 or (use_had and (fwht_blk < 2 or fwht_blk > 4096 or (pad_dim % fwht_blk) != 0)):
                return
            for s in self.shards:
                if (
                    int(s.tans_stream.num_lanes) != 32
                    or int(s.tans_stream.decode_table_i32.numel()) != tbl_sz
                    or int(s.padded_dim) != pad_dim
                    or int(s.fwht_block_size) != fwht_blk
                    or bool(s.use_hadamard) != use_had
                ):
                    return
            dev = self._decode_device
            self._ple_kernel = fk["ple_selected_chunks"]
            self._gpu_table_size = tbl_sz
            self._gpu_table_log = int(round(math.log2(tbl_sz)))
            self._gpu_padded_dim = pad_dim
            self._gpu_b_per_row = pad_dim // 8
            self._gpu_fwht_blk = fwht_blk
            self._gpu_use_hadamard = use_had
            self._gpu_tables = torch.stack(
                [s.tans_stream.decode_table_i32.detach().to("cpu", dtype=torch.int32) for s in self.shards], dim=0
            ).to(device=dev).contiguous()
            self._gpu_shard_means = torch.stack(
                [s.mean_bf16.detach().to("cpu", dtype=torch.float32) for s in self.shards], dim=0
            ).to(device=dev).contiguous()
            if use_had:
                self._gpu_shard_signs = torch.stack(
                    [_fwht_sign_vector(pad_dim, seed=int(s.hadamard_seed), device="cpu").to(torch.float32) for s in self.shards],
                    dim=0,
                ).to(device=dev).contiguous()
            cb_key = str(dev)
            cb = _E8_256_CB_CACHE.get(cb_key)
            if cb is None:
                cb = build_deadzone_e8_256_codebook(device=dev, dtype=torch.float32).contiguous()
                _E8_256_CB_CACHE[cb_key] = cb
            self._gpu_cb = cb
            self._can_gpu_ple = True

        def _locate_shard(self, global_row: int) -> tuple[int, int]:
            if global_row < 0 or global_row >= self.num_embeddings:
                raise IndexError(f"PLE global row {global_row} out of bounds [0, {self.num_embeddings})")
            if self.uniform_shard_rows is not None:
                sid = global_row // self.uniform_shard_rows
                return sid, global_row - sid * self.uniform_shard_rows
            sid = bisect.bisect_right(self.shard_offsets, global_row) - 1
            return sid, global_row - self.shard_offsets[sid]

        def clear_cache(self) -> None:
            self._row_cache.clear()

        def telemetry(self) -> dict[str, Any]:
            return {
                "num_shards": self.num_shards,
                "num_embeddings": self.num_embeddings,
                "embedding_dim": self.embedding_dim,
                "resident_ram_mb": round(self.resident_ram_bytes / (1024.0 ** 2), 3),
                "gpu_triton_accelerated": self._can_gpu_ple,
                "lookup_calls": self.lookup_calls,
                "rows_fetched": self.rows_fetched,
                "rows_cache_hits": self.rows_cache_hits,
                "chunks_decoded": self.chunks_decoded,
            }

        def _gpu_decode_misses(
            self,
            misses: list[tuple[int, int, int]],
        ) -> Any:
            """Decode missed `(gid, sid, local_r)` rows on GPU via 32-way Triton selected-chunk kernel."""
            dev = self._decode_device
            b_per_r = self._gpu_b_per_row
            t_log = self._gpu_table_log

            # Group misses by unique `(sid, cid)` so each chunk decodes ONCE up to its max needed row!
            chunk_groups: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
            for miss_idx, (gid, sid, local_r) in enumerate(misses):
                rpc = int(self.shards[sid].rows_per_chunk)
                cid = local_r // rpc
                in_c = local_r - cid * rpc
                chunk_groups.setdefault((sid, cid), []).append((miss_idx, local_r, in_c))

            c_count = len(chunk_groups)
            shard_ids_list: list[int] = []
            bs_slices: list[Any] = []
            bs_word_offs: list[int] = []
            init_list: list[Any] = []
            rel_bit_list: list[Any] = []
            cnt_list: list[Any] = []
            stop_list: list[int] = []
            cur_w = 0

            # Row gather metadata aligned to `misses` order (length K)
            k_count = len(misses)
            row_chunk_idx = [0] * k_count
            row_in_chunk_sym = [0] * k_count
            row_shard_ids = [0] * k_count
            row_scales = [0.0] * k_count

            for c_pos, ((sid, cid), items) in enumerate(chunk_groups.items()):
                pkg = self.shards[sid]
                st = pkg.tans_stream
                max_in_c = max(it[2] for it in items)
                stop_st = ((max_in_c * b_per_r + b_per_r - 1) // 32) + 1
                shard_ids_list.append(sid)
                stop_list.append(stop_st)
                init_list.append(st.init_states_i32[cid])
                l_offs = st.lane_bit_offs_i64[cid]
                l_cnts = st.lane_sym_counts_i32[cid]
                cnt_list.append(l_cnts)

                min_w = int(l_offs.min().item()) >> 5
                max_bit_needed = int(l_offs.max().item()) + stop_st * t_log + 64
                bs_len = int(st.bitstream_i32.numel())
                max_w = min(bs_len, (max_bit_needed >> 5) + 2)
                bs_slices.append(st.bitstream_i32[min_w:max_w])
                bs_word_offs.append(cur_w)
                cur_w += (max_w - min_w)
                rel_bit_list.append(l_offs - (min_w << 5))

                for miss_idx, local_r, in_c in items:
                    row_chunk_idx[miss_idx] = c_pos
                    row_in_chunk_sym[miss_idx] = in_c * b_per_r
                    row_shard_ids[miss_idx] = sid
                    row_scales[miss_idx] = float(pkg.row_scales_fp16[local_r].item())

            # Append 2 zero guard words so `bitstream[w_idx + 1]` is always strictly in-bounds
            bs_slices.append(torch.zeros((2,), dtype=torch.int32))
            max_stop = max(stop_list)
            max_out_len = max_stop * 32

            sids_g = torch.tensor(shard_ids_list, dtype=torch.int64, device=dev)
            bs_g = torch.cat(bs_slices, dim=0).to(device=dev, non_blocking=False)
            bs_offs_g = torch.tensor(bs_word_offs, dtype=torch.int64, device=dev)
            init_g = torch.stack(init_list, dim=0).to(device=dev, non_blocking=False)
            rel_g = torch.stack(rel_bit_list, dim=0).to(device=dev, non_blocking=False)
            cnt_g = torch.stack(cnt_list, dim=0).to(device=dev, non_blocking=False)
            stop_g = torch.tensor(stop_list, dtype=torch.int32, device=dev)
            out_u8 = torch.empty((c_count, max_out_len), dtype=torch.uint8, device=dev)

            self._ple_kernel[(c_count,)](
                self._gpu_tables,
                sids_g,
                bs_g,
                bs_offs_g,
                init_g,
                rel_g,
                cnt_g,
                stop_g,
                out_u8,
                int(max_out_len),
                TABLE_SIZE=self._gpu_table_size,
                NUM_LANES=32,
                num_warps=1,
            )

            # Gather exact `(K, b_per_row)` E8-256 codes and reconstruct on GPU
            r_cidx = torch.tensor(row_chunk_idx, dtype=torch.long, device=dev)
            r_sym0 = torch.tensor(row_in_chunk_sym, dtype=torch.long, device=dev)
            flat_idx = r_cidx * int(max_out_len) + r_sym0
            gather_idx = flat_idx[:, None] + torch.arange(b_per_r, dtype=torch.long, device=dev)[None, :]
            codes_rows = out_u8.reshape(-1)[gather_idx].to(torch.long)  # (K, b_per_r)

            c_sel = self._gpu_cb[codes_rows]  # (K, b_per_r, 8)
            sc_g = torch.tensor(row_scales, dtype=torch.float32, device=dev)
            w_rot = (c_sel * sc_g.view(-1, 1, 1)).reshape(k_count, self._gpu_padded_dim)

            r_sids_g = torch.tensor(row_shard_ids, dtype=torch.long, device=dev)
            if self._gpu_use_hadamard:
                # Inverse blocked FWHT: `signs * FWHT(w_rot)` (each shard has its own deterministic sign vector!)
                w_fwht = triton_signed_fwht(
                    w_rot,
                    signs=None,
                    block_size=self._gpu_fwht_blk,
                    inverse=True,
                    force_torch=False,
                )
                w_pad = w_fwht * self._gpu_shard_signs.index_select(0, r_sids_g)
            else:
                w_pad = w_rot

            means = self._gpu_shard_means.index_select(0, r_sids_g)
            rows_f32 = w_pad[:, : self.embedding_dim] + means
            self.chunks_decoded += c_count
            self.rows_fetched += k_count
            return rows_f32.to(dtype=self.out_dtype)

        def forward(self, input_ids: Any) -> Any:
            target_device = input_ids.device
            orig_shape = tuple(int(d) for d in input_ids.shape)
            flat_cpu = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1)
            n_total = int(flat_cpu.numel())
            self.lookup_calls += 1

            out_dev = self._decode_device if self._can_gpu_ple else target_device
            if n_total == 0:
                return torch.empty((*orig_shape, self.embedding_dim), dtype=self.out_dtype, device=out_dev)

            # Deduplicate global row IDs within this call so repeated n-grams decode ONCE
            ids_list = flat_cpu.tolist()
            unique_to_positions: dict[int, list[int]] = {}
            for pos, gid in enumerate(ids_list):
                unique_to_positions.setdefault(gid, []).append(pos)

            if self._can_gpu_ple:
                out_gpu = torch.empty((n_total, self.embedding_dim), dtype=self.out_dtype, device=self._decode_device)
                misses: list[tuple[int, int, int]] = []
                for gid, positions in unique_to_positions.items():
                    if self.row_cache_slots > 0 and gid in self._row_cache:
                        row_vec = self._row_cache[gid]
                        self._row_cache.move_to_end(gid)
                        self.rows_cache_hits += len(positions)
                        for pos in positions:
                            out_gpu[pos] = row_vec
                    else:
                        sid, local_r = self._locate_shard(gid)
                        misses.append((gid, sid, local_r))

                if misses:
                    decoded_cast = self._gpu_decode_misses(misses)
                    for j, (gid, _, _) in enumerate(misses):
                        row_vec = decoded_cast[j]
                        if self.row_cache_slots > 0:
                            self._row_cache[gid] = row_vec.clone()
                            if len(self._row_cache) > self.row_cache_slots:
                                self._row_cache.popitem(last=False)
                        for pos in unique_to_positions[gid]:
                            out_gpu[pos] = row_vec

                return out_gpu.reshape(*orig_shape, self.embedding_dim)

            out_cpu = torch.empty((n_total, self.embedding_dim), dtype=self.out_dtype, device="cpu")

            # Group cache misses by shard_id for batched per-shard `lookup_cold_rows_e8_tans`
            misses_by_shard: dict[int, list[tuple[int, int]]] = {}
            for gid, positions in unique_to_positions.items():
                if self.row_cache_slots > 0 and gid in self._row_cache:
                    row_vec = self._row_cache[gid]
                    self._row_cache.move_to_end(gid)
                    self.rows_cache_hits += len(positions)
                    for pos in positions:
                        out_cpu[pos] = row_vec
                else:
                    sid, local_r = self._locate_shard(gid)
                    misses_by_shard.setdefault(sid, []).append((gid, local_r))

            for sid, pairs in misses_by_shard.items():
                local_rows_t = torch.tensor([lr for _, lr in pairs], dtype=torch.long, device="cpu")
                decoded_f32, info = lookup_cold_rows_e8_tans(self.shards[sid], local_rows_t)
                decoded_cast = decoded_f32.to(dtype=self.out_dtype)
                self.chunks_decoded += int(info.get("chunks_decoded", 0))
                self.rows_fetched += len(pairs)

                for j, (gid, _) in enumerate(pairs):
                    row_vec = decoded_cast[j]
                    if self.row_cache_slots > 0:
                        self._row_cache[gid] = row_vec.clone()
                        if len(self._row_cache) > self.row_cache_slots:
                            self._row_cache.popitem(last=False)
                    for pos in unique_to_positions[gid]:
                        out_cpu[pos] = row_vec

            out_shaped = out_cpu.reshape(*orig_shape, self.embedding_dim)
            if target_device.type != "cpu":
                return out_shaped.to(device=target_device, non_blocking=False)
            return out_shaped

        def extra_repr(self) -> str:
            return (
                f"shards={self.num_shards}, num_embeddings={self.num_embeddings}, "
                f"embedding_dim={self.embedding_dim}, dtype={self.out_dtype}, "
                f"ram_mb={self.resident_ram_bytes / (1024.0 ** 2):.1f}, "
                f"gpu_triton={self._can_gpu_ple}"
            )

    _NN_CLASSES_CACHE["Qwen4CompressedE8Experts"] = Qwen4CompressedE8Experts
    _NN_CLASSES_CACHE["Qwen4CompressedPLEModule"] = Qwen4CompressedPLEModule
    return _NN_CLASSES_CACHE


def __getattr__(name: str) -> Any:
    if name in ("Qwen4CompressedE8Experts", "Qwen4CompressedPLEModule"):
        return _build_nn_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# =============================================================================
# Helper: Compress Dense Qwen4 Expert Bank (`[E, 2*H, D]`, `[E, D, H]`) for Unit Tests
# =============================================================================

def compress_dense_qwen4_experts(
    gate_up_proj: Any,
    down_proj: Any,
    *,
    layer_idx: int = 0,
    hero_expert_ids: Sequence[int] = (0,),
    warm_expert_ids: Sequence[int] = (1,),
    cold_codec: str = "e8_tans_ldlq",
    cold_e8_mode: str = "e8_1p6bit",
    warm_codec: str = "e8_2bit",
    hero_svd_rank: int = 8,
    warm_tower_rank: int = 8,
    cold_shared_rank: int = 8,
    activations: Any = None,
    device: str | Any = "cpu",
    seed: int = 2026,
) -> Any:
    """Compress dense Qwen4 `[E, 2*H, D]` + `[E, D, H]` experts into a `HybridE8CompressedMoELayer`.

    Preserves exact Qwen4 `gate_up_proj` split (`[:H]` = `gate`, `[H:]` = `up`) so
    `Qwen4CompressedE8Experts` can be round-trip verified directly against dense
    `Qwen4MoeTextExperts` on CPU or GPU!
    """
    torch = _get_torch()
    import torch.nn.functional as F
    from scripts import stream_compress_hf_model as scm
    from .adaptive_moe_efficiency import ActivationWeightedHessianSVDTower
    from .e8_lattice_compressor import ActivationWeightedE8Compressor

    dev = _resolve_device(device)
    gu = gate_up_proj.detach().to(device=dev, dtype=torch.float32)
    dn = down_proj.detach().to(device=dev, dtype=torch.float32)
    if gu.ndim != 3 or dn.ndim != 3:
        raise ValueError(f"Expected 3D expert tensors, got gate_up={tuple(gu.shape)}, down={tuple(dn.shape)}")
    n_exp, two_h, d_model = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])
    if two_h % 2 != 0:
        raise ValueError(f"gate_up_proj dim 1 must be even (2*H), got {two_h}")
    h_inter = two_h // 2
    if tuple(dn.shape) != (n_exp, d_model, h_inter):
        raise ValueError(f"down_proj shape {tuple(dn.shape)} != expected {(n_exp, d_model, h_inter)}")

    hero_ids = [int(i) for i in hero_expert_ids if 0 <= int(i) < n_exp]
    warm_ids = [int(i) for i in warm_expert_ids if 0 <= int(i) < n_exp and int(i) not in hero_ids]
    used = set(hero_ids) | set(warm_ids)
    cold_ids = [i for i in range(n_exp) if i not in used]

    x_cal = activations.detach().to(device=dev, dtype=torch.float32) if activations is not None else None

    hero_up: dict[int, Any] = {}
    hero_gate: dict[int, Any] = {}
    hero_down: dict[int, Any] = {}
    for pos, eid in enumerate(hero_ids):
        w_gt = gu[eid, :h_inter, :].contiguous()
        w_up = gu[eid, h_inter:, :].contiguous()
        w_dn = dn[eid].contiguous()
        hero_gate[eid] = ActivationWeightedHessianSVDTower.compress(
            w_gt, activations=x_cal, svd_rank=hero_svd_rank, seed=seed + pos * 3
        )
        hero_up[eid] = ActivationWeightedHessianSVDTower.compress(
            w_up, activations=x_cal, svd_rank=hero_svd_rank, seed=seed + pos * 3 + 1
        )
        h_act = (F.silu(F.linear(x_cal, w_gt)) * F.linear(x_cal, w_up)) if x_cal is not None else None
        hero_down[eid] = ActivationWeightedHessianSVDTower.compress(
            w_dn, activations=h_act, svd_rank=hero_svd_rank, seed=seed + pos * 3 + 2
        )

    warm_up: dict[int, Any] = {}
    warm_gate: dict[int, Any] = {}
    warm_down: dict[int, Any] = {}
    for pos, eid in enumerate(warm_ids):
        w_gt = gu[eid, :h_inter, :].contiguous()
        w_up = gu[eid, h_inter:, :].contiguous()
        w_dn = dn[eid].contiguous()
        h_act = (F.silu(F.linear(x_cal, w_gt)) * F.linear(x_cal, w_up)) if x_cal is not None else None
        if warm_codec == "nvfp4_lorc":
            warm_gate[eid] = ActivationWeightedHessianSVDTower.compress(
                w_gt, activations=x_cal, svd_rank=warm_tower_rank, seed=seed + 500 + pos * 3
            )
            warm_up[eid] = ActivationWeightedHessianSVDTower.compress(
                w_up, activations=x_cal, svd_rank=warm_tower_rank, seed=seed + 500 + pos * 3 + 1
            )
            warm_down[eid] = ActivationWeightedHessianSVDTower.compress(
                w_dn, activations=h_act, svd_rank=warm_tower_rank, seed=seed + 500 + pos * 3 + 2
            )
        else:
            warm_gate[eid] = ActivationWeightedE8Compressor.compress(
                w_gt, mode=warm_codec, tower_rank=warm_tower_rank, activations=x_cal, seed=seed + 500 + pos * 3
            )
            warm_up[eid] = ActivationWeightedE8Compressor.compress(
                w_up, mode=warm_codec, tower_rank=warm_tower_rank, activations=x_cal, seed=seed + 500 + pos * 3 + 1
            )
            warm_down[eid] = ActivationWeightedE8Compressor.compress(
                w_dn, mode=warm_codec, tower_rank=warm_tower_rank, activations=h_act, seed=seed + 500 + pos * 3 + 2
            )

    cold_e8_up = cold_e8_gate = cold_e8_down = None
    if cold_ids:
        if cold_codec == "e8_tans_ldlq":
            cold_e8_up = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda eid: gu[eid, h_inter:, :].contiguous(),
                e8_mode=cold_e8_mode,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=x_cal,
                device=dev,
                seed=seed + 2000,
            )
            cold_e8_gate = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda eid: gu[eid, :h_inter, :].contiguous(),
                e8_mode=cold_e8_mode,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=x_cal,
                device=dev,
                seed=seed + 2002,
            )
            cold_e8_down = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda eid: dn[eid].contiguous(),
                e8_mode=cold_e8_mode,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=None,
                device=dev,
                seed=seed + 2001,
            )
        else:
            cold_e8_up = scm.StreamingCrossExpertE8Compressor.compress_experts(
                cold_ids,
                lambda eid: gu[eid, h_inter:, :].contiguous(),
                e8_mode=cold_codec,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=x_cal,
                device=dev,
                seed=seed + 2000,
            )
            cold_e8_gate = scm.StreamingCrossExpertE8Compressor.compress_experts(
                cold_ids,
                lambda eid: gu[eid, :h_inter, :].contiguous(),
                e8_mode=cold_codec,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=x_cal,
                device=dev,
                seed=seed + 2002,
            )
            cold_e8_down = scm.StreamingCrossExpertE8Compressor.compress_experts(
                cold_ids,
                lambda eid: dn[eid].contiguous(),
                e8_mode=cold_codec,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=None,
                device=dev,
                seed=seed + 2001,
            )

    return scm.HybridE8CompressedMoELayer(
        layer_idx=int(layer_idx),
        num_experts=n_exp,
        hero_expert_ids=hero_ids,
        warm_expert_ids=warm_ids,
        cold_expert_ids=cold_ids,
        warm_codec=warm_codec,
        cold_codec=cold_codec,
        stack_shared_basis=True,
        router_gate_bf16=torch.zeros((n_exp, d_model), dtype=torch.bfloat16),
        backbone_packed={},
        hero_up=hero_up,
        hero_down=hero_down,
        hero_gate=hero_gate,
        warm_up=warm_up,
        warm_down=warm_down,
        warm_gate=warm_gate,
        cold_e8_up=cold_e8_up,
        cold_e8_down=cold_e8_down,
        cold_e8_gate=cold_e8_gate,
        cold_up=None,
        cold_down=None,
        cold_gate=None,
        layer_report={},
    )


# =============================================================================
# Native `Qwen4MoeForCausalLM` Runtime Wrapper & `.generate_chat(...)`
# =============================================================================

@dataclass
class NativeGenerationResult:
    """Structured telemetry & output returned by `Qwen4E8NativeRuntime.generate_chat`."""

    text: str
    raw_text: str
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    prefill_ms: float
    decode_ms: float
    elapsed_ms: float
    tok_per_s: float
    decode_tok_per_s: float
    kv_tier: str
    kv_engine: str
    vram_telemetry: dict[str, float] = field(default_factory=dict)
    expert_dispatch: dict[str, int] = field(default_factory=dict)
    ple_telemetry: dict[str, Any] = field(default_factory=dict)
    deltanet_fused_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _strip_thinking_block(text: str) -> str:
    """Return user-visible assistant text cleanly when an empty/closed `<think>...</think>` prefix is emitted."""
    s = text
    if "</think>" in s:
        after = s.split("</think>", 1)[1].lstrip("\n")
        if after:
            return after
    return s.strip()


def _sample_next_token(
    logits_1d: Any,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    generator: Any,
) -> int:
    torch = _get_torch()
    import torch.nn.functional as F

    if float(temperature) <= 1e-6:
        return int(logits_1d.argmax(dim=-1).item())

    scaled = logits_1d.to(torch.float32) / float(temperature)
    vocab_n = int(scaled.shape[-1])
    k_eff = max(1, min(int(top_k), vocab_n))
    if k_eff < vocab_n:
        top_vals, top_idx = torch.topk(scaled, k=k_eff, dim=-1)
    else:
        top_vals, top_idx = torch.sort(scaled, descending=True)

    probs = F.softmax(top_vals.to("cpu"), dim=-1)
    if 0.0 < float(top_p) < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        keep = cdf <= float(top_p)
        keep[0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum().clamp_min(1e-12)
    pick_pos = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return int(top_idx[pick_pos].item())


def _install_deltanet_triton_fast_path(model: Any, device: Any) -> dict[str, Any]:
    """Patch `Qwen4MoeTextGatedDeltaNet` layers to use Wave 22A's single-launch Blackwell Triton kernel on `seq_len == 1`.

    Preserves bit-exact parity with HF's `torch_recurrent_gated_delta_rule`:
      - `eps = 1e-3` so `eps^2 = 1e-6` matches HF `l2norm(x, eps=1e-6)`.
      - `z = 0` (`sigmoid(0) = 0.5`) with `scale = 2.0 * (D_k ** -0.5)` gives exact `y = (S @ q) * D_k^-0.5`.
      - When `D_k == D_v` (Qwen4: `128 == 128`), transposes `recurrent_state` ONCE on the first decode step
        and updates it strictly IN-PLACE across all subsequent decode steps (0 transposes, 0 allocations),
        automatically transposing back if a multi-token prefill ever reuses the same `DynamicCache`!
      - Also fuses 4-tap `causal_conv1d_update` + SiLU into a single Triton kernel when applicable.
    """
    info: dict[str, Any] = {
        "enabled": False,
        "layers_patched": 0,
        "fused_steps": 0,
        "conv1d_fused_steps": 0,
    }
    if device.type != "cuda" or not _get_triton_available():
        return info

    try:
        from .blackwell_triton_kernels import get_triton_backend_mode
        from .deltanet_e8_fused_recurrence_kernel import _ensure_triton_kernels, _next_pow2_ge
        from transformers.models.qwen4_moe.modeling_qwen4_moe import causal_conv1d_forward
    except Exception:
        return info

    if get_triton_backend_mode() != "native":
        return info

    dn_kernels = _ensure_triton_kernels()
    fused_dn_kernel = dn_kernels.get("fused_deltanet_decode_step")
    if fused_dn_kernel is None:
        return info

    fast_k = _build_fast_triton_kernels()
    conv1d_k4_kernel = fast_k.get("causal_conv1d_k4")

    torch = _get_torch()
    import torch.nn.functional as F

    # Track per-cache which layer indices currently store recurrent_state in Wave 22A `(B, H_v, D_v, D_k)` layout
    transposed_caches: "weakref.WeakKeyDictionary[Any, set[int]]" = weakref.WeakKeyDictionary()
    zero_z_cache: dict[tuple[int, int, int], Any] = {}
    conv_out_cache: dict[tuple[int, int, Any], Any] = {}
    core_out_cache: dict[tuple[int, int, int, Any], Any] = {}

    def _get_zero_z(b: int, h_v: int, d_v: int, dev: Any) -> Any:
        key = (b, h_v, d_v)
        t = zero_z_cache.get(key)
        if t is None or t.device != dev:
            t = torch.zeros((b, h_v, d_v), dtype=torch.float32, device=dev)
            zero_z_cache[key] = t
        return t

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return info

    patched = 0
    for layer in layers:
        lin_attn = getattr(layer, "linear_attn", None)
        if lin_attn is None or type(lin_attn).__name__ != "Qwen4MoeTextGatedDeltaNet":
            continue
        if getattr(lin_attn, "_helix_wave22a_patched", False):
            patched += 1
            continue

        orig_forward = lin_attn.forward
        layer_idx = int(lin_attn.layer_idx)
        h_k = int(lin_attn.num_k_heads)
        h_v = int(lin_attn.num_v_heads)
        d_k = int(lin_attn.head_k_dim)
        d_v = int(lin_attn.head_v_dim)
        if h_k < 1 or h_v < h_k or (h_v % h_k) != 0 or d_k > 2048:
            continue
        gqa_group = h_v // h_k
        blk_k = _next_pow2_ge(d_k, minimum=16)
        blk_v = _next_pow2_ge(min(32, d_v), minimum=16)
        grid_v = (d_v + blk_v - 1) // blk_v
        q_scale_2x = 2.0 * (float(d_k) ** -0.5)
        eps_sqrt = 1e-3  # eps_sqrt^2 == 1e-6 exact match to HF l2norm(eps=1e-6)!
        is_square_state = d_k == d_v
        # Pre-cache squeezed contiguous conv1d weight (C, 4) if kernel_size == 4 & bias is None
        can_conv_k4 = (
            conv1d_k4_kernel is not None
            and int(lin_attn.conv_kernel_size) == 4
            and lin_attn.conv1d.bias is None
            and str(lin_attn.activation) == "silu"
        )
        conv_w_4 = lin_attn.conv1d.weight.squeeze(1).contiguous() if can_conv_k4 else None
        # Pre-cache `-exp(A_log.float())` once on GPU (avoids float() + exp() + neg every decode step!)
        neg_a_exp = (-lin_attn.A_log.detach().to(torch.float32).exp()).contiguous()
        dt_bias_f32 = lin_attn.dt_bias.detach().to(torch.float32).contiguous()

        def _make_fast_forward(
            mod: Any,
            orig_fn: Any,
            l_idx: int,
            hk: int,
            hv: int,
            gqa: int,
            dk: int,
            dv: int,
            bk: int,
            bv: int,
            gv: int,
            qs2: float,
            sq_state: bool,
            use_ck4: bool,
            cw4: Any,
            na_exp: Any,
            dtb: Any,
        ) -> Any:
            def _fast_forward(
                hidden_states: Any,
                cache: Any = None,
                attention_mask: Any = None,
                **kwargs: Any,
            ) -> Any:
                batch_size, seq_len, _ = hidden_states.shape
                if (
                    seq_len == 1
                    and cache is not None
                    and attention_mask is None
                    and hidden_states.is_cuda
                    and not cache.is_recording_past(l_idx)
                ):
                    recurrent_state = cache.get_recurrent_state(l_idx, state_idx=0)
                    if recurrent_state is not None and recurrent_state.is_cuda and recurrent_state.dtype != torch.float64:
                        mixed_qkv = mod.in_proj_qkv(hidden_states)
                        z = mod.in_proj_z(hidden_states)
                        b_raw = mod.in_proj_b(hidden_states)
                        a_raw = mod.in_proj_a(hidden_states)

                        conv_state = cache.get_conv_state(l_idx, state_idx=0)
                        if use_ck4 and conv_state is not None and conv_state.is_cuda and conv_state.shape[-1] == 4:
                            c_dim = int(mod.conv_dim)
                            cache.increase_count(l_idx, 0)
                            ckey = (batch_size, c_dim, hidden_states.dtype)
                            conv_out = conv_out_cache.get(ckey)
                            if conv_out is None or conv_out.device != hidden_states.device:
                                conv_out = torch.empty((batch_size, c_dim), dtype=hidden_states.dtype, device=hidden_states.device)
                                conv_out_cache[ckey] = conv_out
                            conv1d_k4_kernel[((c_dim + 255) // 256, batch_size)](
                                mixed_qkv[:, 0, :].contiguous(),
                                conv_state,
                                cw4,
                                conv_out,
                                batch_size,
                                c_dim,
                                APPLY_SILU=True,
                                BLOCK_C=256,
                                num_warps=4,
                            )
                            mixed_qkv_2d = conv_out
                            info["conv1d_fused_steps"] += 1
                        else:
                            mixed_t = causal_conv1d_forward(
                                mod.conv1d,
                                mixed_qkv.transpose(1, 2),
                                cache,
                                l_idx,
                                activation=mod.activation,
                                **kwargs,
                            )
                            mixed_qkv_2d = mixed_t[:, :, 0]

                        q_flat, k_flat, v_flat = torch.split(
                            mixed_qkv_2d, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1
                        )
                        q3 = q_flat.reshape(batch_size, hk, dk).contiguous()
                        k3 = k_flat.reshape(batch_size, hk, dk).contiguous()
                        v3 = v_flat.reshape(batch_size, hv, dv).contiguous()

                        beta2 = b_raw[:, 0, :].to(torch.float32).sigmoid().contiguous()
                        g2 = (na_exp * F.softplus(a_raw[:, 0, :].to(torch.float32) + dtb)).contiguous()

                        z_zero = _get_zero_z(batch_size, hv, dv, hidden_states.device)
                        okey = (batch_size, hv, dv, v3.dtype)
                        out3 = core_out_cache.get(okey)
                        if out3 is None or out3.device != hidden_states.device:
                            out3 = torch.empty((batch_size, hv, dv), dtype=v3.dtype, device=hidden_states.device)
                            core_out_cache[okey] = out3

                        if sq_state:
                            tset = transposed_caches.get(cache)
                            if tset is None:
                                tset = set()
                                transposed_caches[cache] = tset
                            if l_idx not in tset:
                                # Transpose ONCE on first decode step into Wave 22A's `(B, H_v, D_v, D_k)` layout!
                                recurrent_state.copy_(recurrent_state.transpose(-1, -2).contiguous())
                                tset.add(l_idx)
                            # Single-launch Wave 22A Triton kernel updates `recurrent_state` IN-PLACE!
                            fused_dn_kernel[(batch_size * hv, gv)](
                                q3, k3, v3, g2, beta2, z_zero,
                                recurrent_state, recurrent_state, out3,
                                eps_sqrt, qs2,
                                H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                                BLOCK_K=bk, BLOCK_V=bv,
                            )
                        else:
                            s_t = recurrent_state.transpose(-1, -2).contiguous()
                            fused_dn_kernel[(batch_size * hv, gv)](
                                q3, k3, v3, g2, beta2, z_zero,
                                s_t, s_t, out3,
                                eps_sqrt, qs2,
                                H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                                BLOCK_K=bk, BLOCK_V=bv,
                            )
                            recurrent_state.copy_(s_t.transpose(-1, -2))

                        info["fused_steps"] += 1
                        core_2d = out3.reshape(-1, dv)
                        z_2d = z.reshape(-1, dv)
                        normed = mod.norm(core_2d, z_2d).reshape(batch_size, 1, -1)
                        return mod.out_proj(normed)

                # Multi-token prefill or non-fast path: restore HF `(B, H_v, D_k, D_v)` layout if transposed!
                if sq_state and cache is not None:
                    tset = transposed_caches.get(cache)
                    if tset is not None and l_idx in tset:
                        rs = cache.get_recurrent_state(l_idx, state_idx=0)
                        if rs is not None:
                            rs.copy_(rs.transpose(-1, -2).contiguous())
                        tset.discard(l_idx)
                return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

            return _fast_forward

        lin_attn.forward = _make_fast_forward(
            lin_attn, orig_forward, layer_idx, h_k, h_v, gqa_group, d_k, d_v,
            blk_k, blk_v, grid_v, q_scale_2x, is_square_state, can_conv_k4,
            conv_w_4, neg_a_exp, dt_bias_f32,
        )
        lin_attn._helix_wave22a_patched = True
        patched += 1

    info["enabled"] = patched > 0
    info["layers_patched"] = patched
    return info


class Qwen4E8NativeRuntime:
    """Executable native `Qwen4MoeForCausalLM` compressed runtime with offline `tiktoken` chat & SSE streaming."""

    def __init__(
        self,
        *,
        model: Any,
        text_config: Any,
        tokenizer: Qwen4TiktokenTokenizer,
        device: Any,
        compute_dtype: Any,
        kv_tier: str,
        model_dir: Path,
        load_report: dict[str, Any],
        expert_modules: list[Any],
        ple_modules: list[Any],
        deltanet_info: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.text_config = text_config
        self.tokenizer = tokenizer
        self.device = device
        self.compute_dtype = compute_dtype
        self.kv_tier = kv_tier
        self.kv_engine, self.max_context_tokens = KV_TIER_INFO[kv_tier]
        self.model_dir = model_dir
        self.load_report = load_report
        self.expert_modules = expert_modules
        self.ple_modules = ple_modules
        self._deltanet_info: dict[str, Any] = deltanet_info or {
            "enabled": False,
            "layers_patched": 0,
            "fused_steps": 0,
            "conv1d_fused_steps": 0,
        }

    def vram_telemetry(self) -> dict[str, float]:
        return get_vram_telemetry(self.device)

    def deltanet_telemetry(self) -> dict[str, Any]:
        return dict(self._deltanet_info)

    def expert_dispatch_summary(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for mod in self.expert_modules:
            for k, v in mod.dispatch_stats.items():
                totals[k] = totals.get(k, 0) + int(v)
        return totals

    def ple_telemetry_summary(self) -> dict[str, Any]:
        if not self.ple_modules:
            return {"num_modules": 0, "num_shards": 0, "resident_ram_mb": 0.0}
        return {
            "num_modules": len(self.ple_modules),
            "num_shards": sum(m.num_shards for m in self.ple_modules),
            "resident_ram_mb": round(sum(m.resident_ram_bytes for m in self.ple_modules) / (1024.0 ** 2), 3),
            "gpu_triton_accelerated": any(getattr(m, "_can_gpu_ple", False) for m in self.ple_modules),
            "lookup_calls": sum(m.lookup_calls for m in self.ple_modules),
            "rows_fetched": sum(m.rows_fetched for m in self.ple_modules),
            "rows_cache_hits": sum(m.rows_cache_hits for m in self.ple_modules),
            "chunks_decoded": sum(m.chunks_decoded for m in self.ple_modules),
        }

    def clear_caches(self) -> None:
        for mod in self.expert_modules:
            mod.clear_decode_cache()
        for pm in self.ple_modules:
            pm.clear_cache()

    def unload(self) -> None:
        """Release model weights & cached GPU buffers cleanly to reclaim CUDA VRAM."""
        torch = _get_torch()
        self.clear_caches()
        self.expert_modules.clear()
        self.ple_modules.clear()
        self.model = None
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def stream_generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        eos_token_ids: Sequence[int] | None = None,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
    ) -> Iterator[dict[str, Any]]:
        """Stream incremental token deltas (`{'type': 'delta', 'text': ..., 'token_id': ...}`) + final `{'type': 'done', 'result': ...}`."""
        torch = _get_torch()
        from transformers.cache_utils import DynamicCache

        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        max_tok = max(1, int(max_new_tokens))
        stop_set = set(int(i) for i in (eos_token_ids if eos_token_ids is not None else self.tokenizer.eos_token_ids))
        stop_seqs = [str(s) for s in (stop or []) if s]
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        for mod in self.expert_modules:
            mod.reset_stats()
        ple_before = self.ple_telemetry_summary()
        dn_before = int(self._deltanet_info.get("fused_steps", 0))

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        cache = DynamicCache(config=self.text_config)
        generated_ids: list[int] = []
        emitted_text = ""
        finish_reason = "length"
        step_id_buf = torch.empty((1, 1), dtype=torch.long, device=self.device)

        t_total_0 = time.perf_counter()
        prefill_ms = 0.0
        decode_ms = 0.0
        decode_steps = 0

        with torch.no_grad():
            # 1. Prefill prompt (computing lm_head logits ONLY for the final prompt position!)
            t_pre_0 = time.perf_counter()
            out = self.model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            prefill_ms = (time.perf_counter() - t_pre_0) * 1000.0

            next_id = _sample_next_token(
                out.logits[0, -1, :],
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                generator=gen,
            )

            # 2. Autoregressive single-token decode yielding incremental UTF-8-safe deltas
            t_dec_0 = time.perf_counter()
            for step in range(max_tok):
                if next_id in stop_set:
                    finish_reason = "stop"
                    break
                generated_ids.append(next_id)

                decoded_so_far = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                # Hold back incomplete multi-byte UTF-8 trailing replacement chars until next token completes them
                safe_text = decoded_so_far
                if safe_text.endswith("\ufffd") and step + 1 < max_tok:
                    safe_text = safe_text.rstrip("\ufffd")

                hit_stop = False
                if stop_seqs:
                    earliest_idx = -1
                    for sseq in stop_seqs:
                        pos = safe_text.find(sseq)
                        if pos != -1 and (earliest_idx == -1 or pos < earliest_idx):
                            earliest_idx = pos
                    if earliest_idx != -1:
                        safe_text = safe_text[:earliest_idx]
                        finish_reason = "stop"
                        hit_stop = True

                if len(safe_text) > len(emitted_text) and safe_text.startswith(emitted_text):
                    delta = safe_text[len(emitted_text) :]
                    emitted_text = safe_text
                    if delta:
                        yield {"type": "delta", "text": delta, "token_id": next_id}
                elif safe_text != emitted_text and not safe_text.startswith(emitted_text):
                    delta = self.tokenizer.decode([next_id], skip_special_tokens=True)
                    if stop_seqs:
                        for sseq in stop_seqs:
                            if sseq in delta:
                                delta = delta.split(sseq, 1)[0]
                    emitted_text = safe_text
                    if delta:
                        yield {"type": "delta", "text": delta, "token_id": next_id}

                if hit_stop or (step + 1 >= max_tok):
                    break

                step_id_buf.fill_(next_id)
                out = self.model(input_ids=step_id_buf, cache=cache, use_cache=True, logits_to_keep=1)
                next_id = _sample_next_token(
                    out.logits[0, -1, :],
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    generator=gen,
                )
                decode_steps += 1

            # Flush any held-back partial UTF-8 bytes at end of generation
            final_decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            if stop_seqs:
                earliest_idx = -1
                for sseq in stop_seqs:
                    pos = final_decoded.find(sseq)
                    if pos != -1 and (earliest_idx == -1 or pos < earliest_idx):
                        earliest_idx = pos
                if earliest_idx != -1:
                    final_decoded = final_decoded[:earliest_idx]
            if len(final_decoded) > len(emitted_text) and final_decoded.startswith(emitted_text):
                tail_delta = final_decoded[len(emitted_text) :]
                emitted_text = final_decoded
                if tail_delta:
                    yield {"type": "delta", "text": tail_delta, "token_id": generated_ids[-1]}

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            decode_ms = (time.perf_counter() - t_dec_0) * 1000.0

        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        n_gen = len(generated_ids)
        tok_per_s = (float(n_gen) / max(1e-6, total_ms / 1000.0)) if n_gen > 0 else 0.0
        decode_tok_per_s = (
            (float(decode_steps) / max(1e-6, decode_ms / 1000.0))
            if decode_steps > 0
            else tok_per_s
        )

        raw_text = emitted_text
        clean_text = _strip_thinking_block(raw_text)
        ple_after = self.ple_telemetry_summary()
        ple_delta = {
            "num_shards": ple_after.get("num_shards", 0),
            "resident_ram_mb": ple_after.get("resident_ram_mb", 0.0),
            "gpu_triton_accelerated": ple_after.get("gpu_triton_accelerated", False),
            "lookup_calls": int(ple_after.get("lookup_calls", 0)) - int(ple_before.get("lookup_calls", 0)),
            "rows_fetched": int(ple_after.get("rows_fetched", 0)) - int(ple_before.get("rows_fetched", 0)),
            "rows_cache_hits": int(ple_after.get("rows_cache_hits", 0)) - int(ple_before.get("rows_cache_hits", 0)),
            "chunks_decoded": int(ple_after.get("chunks_decoded", 0)) - int(ple_before.get("chunks_decoded", 0)),
        }
        dn_delta = int(self._deltanet_info.get("fused_steps", 0)) - dn_before

        result = NativeGenerationResult(
            text=clean_text,
            raw_text=raw_text,
            token_ids=generated_ids,
            prompt_tokens=len(prompt_ids),
            completion_tokens=n_gen,
            finish_reason=finish_reason,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            elapsed_ms=round(total_ms, 2),
            tok_per_s=round(tok_per_s, 3),
            decode_tok_per_s=round(decode_tok_per_s, 3),
            kv_tier=self.kv_tier,
            kv_engine=self.kv_engine,
            vram_telemetry=self.vram_telemetry(),
            expert_dispatch=self.expert_dispatch_summary(),
            ple_telemetry=ple_delta,
            deltanet_fused_steps=dn_delta,
        )
        yield {"type": "done", "result": result}

    def stream_generate_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        enable_thinking: bool = False,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
    ) -> Iterator[dict[str, Any]]:
        """Format chat messages with Qwen4 ChatML + offline `tiktoken` and stream tokens incrementally."""
        prompt = self.tokenizer.format_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompt_ids = self.tokenizer.encode(prompt)
        yield from self.stream_generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
            seed=seed,
        )

    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        eos_token_ids: Sequence[int] | None = None,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
    ) -> NativeGenerationResult:
        """Run exact prefill + cached single-token autoregressive decode on `Qwen4MoeForCausalLM`."""
        final_res: NativeGenerationResult | None = None
        for ev in self.stream_generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_ids=eos_token_ids,
            stop=stop,
            seed=seed,
        ):
            if ev["type"] == "done":
                final_res = ev["result"]
        assert final_res is not None
        return final_res

    def generate_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        enable_thinking: bool = False,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
    ) -> NativeGenerationResult:
        """Format chat messages with Qwen4 ChatML + offline `tiktoken` and generate a reply."""
        prompt = self.tokenizer.format_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompt_ids = self.tokenizer.encode(prompt)
        return self.generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
            seed=seed,
        )


NativeQwen4E8Runtime = Qwen4E8NativeRuntime


# =============================================================================
# Meta-Init Streaming Loader (`load_native_qwen4_e8_model`)
# =============================================================================

def _build_qwen4_text_config(raw_cfg: dict[str, Any], attn_implementation: str = "sdpa") -> Any:
    """Build `Qwen4MoeTextConfig` cleanly from either `Qwen4MoeConfig` or flat `Qwen4MoeTextConfig` dict."""
    from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig

    cfg_copy = copy.deepcopy(raw_cfg)
    if cfg_copy.get("model_type") == "qwen4_moe" or "text_config" in cfg_copy:
        full_cfg = Qwen4MoeConfig.from_dict(cfg_copy)
        text_cfg = full_cfg.text_config
    else:
        text_cfg = Qwen4MoeTextConfig.from_dict(cfg_copy)
    text_cfg._attn_implementation = str(attn_implementation)
    return text_cfg


def _reinit_rotary_buffers(model: Any, text_config: Any, device: Any) -> None:
    """Re-materialize non-persistent `rotary_emb.inv_freq` / `original_inv_freq` off `meta` device."""
    torch = _get_torch()
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    rotary = model.model.rotary_emb
    rope_type = getattr(rotary, "rope_type", "default")
    if rope_type != "default" and rope_type in ROPE_INIT_FUNCTIONS:
        inv_freq, attn_scaling = ROPE_INIT_FUNCTIONS[rope_type](text_config)
    else:
        inv_freq, attn_scaling = rotary.compute_default_rope_parameters(text_config)
    inv_freq_dev = inv_freq.to(device=device, dtype=torch.float32).contiguous()
    rotary.attention_scaling = attn_scaling
    rotary.register_buffer("inv_freq", inv_freq_dev, persistent=False)
    rotary.register_buffer("original_inv_freq", inv_freq_dev.clone(), persistent=False)


def load_native_qwen4_e8_model(
    model_dir: str | Path,
    device: str | Any = "cuda:0",
    kv_tier: str = "10b",
    *,
    dtype: str | Any = "auto",
    attn_implementation: str = "sdpa",
    cold_decode_cache_slots: int | None = None,
    ple_row_cache_slots: int = 4096,
    verify_checkpoint: bool = False,
    verbose: bool = True,
) -> Qwen4E8NativeRuntime:
    """Load a compressed `Qwen4-35B-A3B-E8` checkpoint directly into native `Qwen4MoeForCausalLM`.

    Peak init memory is `0 B` via `with torch.device("meta"):`. Streams all 40 compressed
    layers and global shards one at a time, reconstructs backbone projections into native
    `bfloat16` Tensor-Core parameters, mounts `Qwen4CompressedE8Experts` (100% GPU-resident
    Hero NVFP4+SVD + Warm E8 + Cold tANS+E8) and `Qwen4CompressedPLEModule` (128 CPU-RAM
    E8+tANS PLE shards with `O(1)` chunk decode), verifies **0 missing critical backbone
    keys** and **0 lingering `meta` tensors**, and flushes CUDA cache.
    """
    t0 = time.perf_counter()
    if kv_tier not in VALID_KV_TIERS:
        raise ValueError(f"Unsupported kv_tier {kv_tier!r}; expected one of {VALID_KV_TIERS}")

    torch = _get_torch()
    if not is_native_qwen4_available():
        raise RuntimeError(
            "transformers.models.qwen4_moe is not installed in the active Python environment "
            "(requires transformers >= 5.26 with native Qwen4MoeForCausalLM)."
        )

    from safetensors import safe_open
    from transformers.models.qwen4_moe import Qwen4MoeForCausalLM
    from scripts import stream_compress_hf_model as scm
    from .adaptive_moe_efficiency import ActivationWeightedHessianSVDTower

    nn_classes = _build_nn_classes()
    ExpertsCls = nn_classes["Qwen4CompressedE8Experts"]
    PLECls = nn_classes["Qwen4CompressedPLEModule"]

    root = Path(model_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Compressed checkpoint directory does not exist: {root}")
    cfg_path = root / "config.json"
    manifest_path = root / "helix_compression_manifest.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing helix_compression_manifest.json in {root}")

    if verify_checkpoint:
        vrep = scm.verify_compressed_checkpoint(root)
        if not vrep.get("ok"):
            raise ValueError(f"Compressed checkpoint SHA-256 verification failed: {vrep}")

    dev = _resolve_device(device)
    c_dtype = _resolve_dtype(dtype, dev)
    if cold_decode_cache_slots is None:
        resolved_cold_slots = 192
        if dev.type == "cuda" and torch.cuda.is_available():
            idx = dev.index if dev.index is not None else 0
            total_vram_gib = float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)
            if total_vram_gib >= 28.0:
                resolved_cold_slots = 624
    else:
        resolved_cold_slots = max(0, int(cold_decode_cache_slots))
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    text_cfg = _build_qwen4_text_config(raw_cfg, attn_implementation=attn_implementation)

    # 1. Instantiate exact native `Qwen4MoeForCausalLM` on `meta` device (0 B peak init!)
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)
    model.eval()

    expected_keys = set(model.state_dict().keys())
    loaded_keys: set[str] = set()
    unexpected_keys: list[str] = []
    skipped_aux_keys: list[str] = []
    stripped_manifest_keys = list(manifest.get("stripped_omni_keys") or [])

    shards = manifest.get("shards") or []
    layer_shards = sorted(
        (s for s in shards if str(s.get("kind") or "") == "layer"),
        key=lambda s: int(s["layer_idx"]),
    )
    global_shards = sorted(
        (s for s in shards if str(s.get("kind") or "") == "global"),
        key=lambda s: int(s.get("chunk_idx", 0)),
    )

    expert_modules: list[Any] = []
    ple_modules: list[Any] = []
    ple_shard_buckets: dict[str, dict[int, Any]] = {}  # base_ngram_key -> {shard_idx: PackedColdE8TANSTable}

    # 2. Stream-load all 40 compressed transformer layers one at a time
    for s_rec in layer_shards:
        layer_idx = int(s_rec["layer_idx"])
        shard_path = _safe_resolve_under(root, str(s_rec["shard_file"]))
        comp_layer, passthrough, spec = scm.load_compressed_layer_from_shard(shard_path)

        # 2a. Reconstruct backbone NVFP4+SVD projections directly to native Tensor-Core weights
        for raw_bk in list(comp_layer.backbone_packed.keys()):
            pkg = comp_layer.backbone_packed.pop(raw_bk)
            if _is_aux_skip_key(raw_bk):
                skipped_aux_keys.append(raw_bk)
                del pkg
                continue
            target_k = _normalize_text_key(raw_bk)
            if target_k not in expected_keys:
                unexpected_keys.append(raw_bk)
                del pkg
                continue
            # Reconstruct on target device (fast GPU FWHT unpack!) and immediately free packed pkg
            if dev.type == "cuda":
                pkg = _move_packed_to_device(pkg, dev, drop_fp32_nvfp4_scales=False)
            w_rec = ActivationWeightedHessianSVDTower.reconstruct(pkg).to(device=dev, dtype=c_dtype).contiguous()
            _set_module_tensor(model, target_k, w_rec)
            loaded_keys.add(target_k)
            del pkg, w_rec

        # 2b. Load layer passthrough parameters/buffers (norms, conv1d, A_log, dt_bias, hyper-connections, etc.)
        for raw_pk, t_val in list(passthrough.items()):
            if _is_aux_skip_key(raw_pk):
                skipped_aux_keys.append(raw_pk)
                continue
            target_k = _normalize_text_key(raw_pk)
            if target_k not in expected_keys:
                unexpected_keys.append(raw_pk)
                continue
            t_cast = t_val.to(device=dev, dtype=c_dtype) if t_val.is_floating_point() else t_val.to(device=dev)
            _set_module_tensor(model, target_k, t_cast)
            loaded_keys.add(target_k)
        passthrough.clear()

        # 2c. Load router gate weight
        raw_router_key = str(spec.get("router_key") or "")
        if raw_router_key and int(comp_layer.router_gate_bf16.numel()) > 0:
            target_rk = _normalize_text_key(raw_router_key)
            if target_rk in expected_keys:
                _set_module_tensor(model, target_rk, comp_layer.router_gate_bf16.to(device=dev, dtype=c_dtype))
                loaded_keys.add(target_rk)
            else:
                unexpected_keys.append(raw_router_key)

        # 2d. Mount GPU-resident `Qwen4CompressedE8Experts` directly into `model.model.layers[layer_idx].mlp.experts`
        if int(comp_layer.num_experts) > 0:
            experts_mod = ExpertsCls(
                comp_layer,
                hidden_act=str(getattr(text_cfg, "hidden_act", "silu") or "silu"),
                device=dev,
                compute_dtype=c_dtype,
                cold_decode_cache_slots=resolved_cold_slots,
            )
            model.model.layers[layer_idx].mlp.experts = experts_mod
            expert_modules.append(experts_mod)
            exp_prefix = f"model.layers.{layer_idx}.mlp.experts"
            loaded_keys.add(f"{exp_prefix}.gate_up_proj")
            loaded_keys.add(f"{exp_prefix}.down_proj")

        del comp_layer, passthrough
        if (layer_idx + 1) % 8 == 0:
            gc.collect()
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        if verbose and ((layer_idx + 1) % 10 == 0 or layer_idx == 0 or (layer_idx + 1) == len(layer_shards)):
            v_tel = get_vram_telemetry(dev)
            logger.info(
                "Loaded layer %02d/%02d | vram_alloc=%.2f GiB | elapsed=%.1fs",
                layer_idx + 1,
                len(layer_shards),
                v_tel["vram_allocated_gib"],
                time.perf_counter() - t0,
            )

    # 3. Stream-load all global shards (embed_tokens, lm_head, hyper_connection_mixer, 128 PLE shards, PLE buffers)
    for gs_rec in global_shards:
        g_path = _safe_resolve_under(root, str(gs_rec["shard_file"]))
        with safe_open(str(g_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            gspec = json.loads(meta["helix_global_spec"]) if meta.get("helix_global_spec") else {}
            all_shard_keys = list(sf.keys())

            # 3a. Compressed global entries (128 PLE E8+tANS shards + optional compressed embed/lm_head)
            for orig_key, cmeta in (gspec.get("compressed") or {}).items():
                if _is_aux_skip_key(orig_key):
                    skipped_aux_keys.append(orig_key)
                    continue
                ckind = str(cmeta.get("kind") or "")
                if ckind == "ple_e8_tans":
                    pref = f"{orig_key}.__helix_ple_e8_tans"
                    sub_t = {k: sf.get_tensor(k) for k in all_shard_keys if k.startswith(pref)}
                    ple_pkg = scm._unpack_ple_e8_tans_from_dict(sub_t, pref, cmeta)
                    del sub_t
                    norm_key = _normalize_text_key(orig_key)
                    m_ple = _PLE_SHARD_RE.match(norm_key)
                    if m_ple:
                        base_k = m_ple.group("base")
                        shard_i = int(m_ple.group("idx"))
                        ple_shard_buckets.setdefault(base_k, {})[shard_i] = ple_pkg
                    elif norm_key.endswith(".weight"):
                        ple_shard_buckets.setdefault(norm_key[: -len(".weight")], {})[0] = ple_pkg
                    else:
                        unexpected_keys.append(orig_key)
                elif ckind in ("hessian_svd_nvfp4", "hero_nvfp4_svd") or "svd_rank" in cmeta:
                    pref = f"{orig_key}.__helix_hero"
                    sub_t = {k: sf.get_tensor(k) for k in all_shard_keys if k.startswith(pref)}
                    hero_pkg = scm._unpack_hero_tower_from_dict(sub_t, pref, cmeta)
                    del sub_t
                    target_k = _normalize_text_key(orig_key)
                    if target_k in expected_keys:
                        if dev.type == "cuda":
                            hero_pkg = _move_packed_to_device(hero_pkg, dev, drop_fp32_nvfp4_scales=False)
                        w_rec = ActivationWeightedHessianSVDTower.reconstruct(hero_pkg).to(device=dev, dtype=c_dtype)
                        _set_module_tensor(model, target_k, w_rec)
                        loaded_keys.add(target_k)
                        del w_rec
                    else:
                        unexpected_keys.append(orig_key)
                    del hero_pkg
                else:
                    unexpected_keys.append(orig_key)

            # 3b. Passthrough global tensors (embed_tokens, lm_head, hyper_connection_mixer, PLE int64 buffers)
            pt_keys = gspec.get("passthrough_keys") or [
                k for k in all_shard_keys if ".__helix_" not in k
            ]
            for raw_pk in pt_keys:
                if _is_aux_skip_key(raw_pk):
                    skipped_aux_keys.append(raw_pk)
                    continue
                target_k = _normalize_text_key(raw_pk)
                if target_k not in expected_keys:
                    unexpected_keys.append(raw_pk)
                    continue
                t_val = sf.get_tensor(raw_pk)
                t_cast = t_val.to(device=dev, dtype=c_dtype) if t_val.is_floating_point() else t_val.to(device=dev)
                _set_module_tensor(model, target_k, t_cast)
                loaded_keys.add(target_k)
                del t_val, t_cast

        gc.collect()

    # 4. Mount 128-shard `Qwen4CompressedPLEModule` (strictly numeric shard order 0..N-1 on CPU RAM!)
    for base_mod_path, idx_map in sorted(ple_shard_buckets.items()):
        sorted_indices = sorted(idx_map.keys())
        expected_seq = list(range(len(sorted_indices)))
        if sorted_indices != expected_seq:
            raise ValueError(
                f"Non-contiguous PLE shard indices for {base_mod_path!r}: "
                f"found {len(sorted_indices)} shards (min={sorted_indices[0]}, max={sorted_indices[-1]})"
            )
        ordered_shards = [idx_map[i] for i in sorted_indices]
        ple_mod = PLECls(
            ordered_shards,
            out_dtype=c_dtype,
            row_cache_slots=ple_row_cache_slots,
            decode_device=dev,
        )
        # Validate total row count against the meta nn.Embedding shape before swapping
        old_emb = _get_submodule(model, base_mod_path)
        expected_rows = int(old_emb.weight.shape[0])
        expected_dim = int(old_emb.weight.shape[1])
        if ple_mod.num_embeddings != expected_rows or ple_mod.embedding_dim != expected_dim:
            raise ValueError(
                f"PLE shard dimensions mismatch for {base_mod_path!r}: "
                f"loaded ({ple_mod.num_embeddings}, {ple_mod.embedding_dim}) != "
                f"expected ({expected_rows}, {expected_dim})"
            )
        _set_submodule(model, base_mod_path, ple_mod)
        ple_modules.append(ple_mod)
        loaded_keys.add(f"{base_mod_path}.weight")

    # 5. Re-materialize non-persistent RoPE buffers off `meta` device
    _reinit_rotary_buffers(model, text_cfg, dev)

    # 6. Strict fail-closed verification: 0 missing backbone keys & 0 lingering `meta` tensors!
    missing_keys = sorted(expected_keys - loaded_keys)
    if missing_keys:
        raise RuntimeError(
            f"Fail-closed load check failed: {len(missing_keys)} missing critical Qwen4 backbone keys: "
            f"{missing_keys[:12]}"
        )
    if unexpected_keys:
        raise RuntimeError(
            f"Fail-closed load check failed: {len(unexpected_keys)} unexpected non-aux checkpoint keys: "
            f"{unexpected_keys[:12]}"
        )

    lingering_meta: list[str] = []
    for pname, param in model.named_parameters():
        if param.device.type == "meta":
            lingering_meta.append(f"param:{pname}")
    for bname, buf in model.named_buffers():
        if buf.device.type == "meta":
            lingering_meta.append(f"buffer:{bname}")
    if lingering_meta:
        raise RuntimeError(
            f"Fail-closed load check failed: {len(lingering_meta)} tensors still on meta device: "
            f"{lingering_meta[:12]}"
        )

    # 7. Install Wave 22A fused Blackwell Triton Gated-DeltaNet decode fast path on `linear_attention` layers
    deltanet_info = _install_deltanet_triton_fast_path(model, dev)

    # 8. Final cache flush so VRAM stays tight (< 24 GiB on RTX 5090!)
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    tokenizer = Qwen4TiktokenTokenizer(root, vocab_size=int(text_cfg.vocab_size))
    vram_tel = get_vram_telemetry(dev)
    ple_ram_mb = round(sum(m.resident_ram_bytes for m in ple_modules) / (1024.0 ** 2), 3)
    experts_gpu_mb = round(sum(m.resident_bytes() for m in expert_modules) / (1024.0 ** 2), 3)
    load_elapsed_s = round(time.perf_counter() - t0, 3)

    if skipped_aux_keys or stripped_manifest_keys:
        logger.info(
            "Intentionally skipped auxiliary visual/mtp keys: in_shards=%d, stripped_at_compress=%d",
            len(skipped_aux_keys),
            len(stripped_manifest_keys),
        )

    load_report: dict[str, Any] = {
        "version": VERSION,
        "model_dir": str(root),
        "device": str(dev),
        "compute_dtype": str(c_dtype),
        "kv_tier": kv_tier,
        "kv_engine": KV_TIER_INFO[kv_tier][0],
        "max_context_tokens": KV_TIER_INFO[kv_tier][1],
        "layers_loaded": len(layer_shards),
        "expert_layers_mounted": len(expert_modules),
        "ple_modules_mounted": len(ple_modules),
        "ple_shards_loaded": sum(m.num_shards for m in ple_modules),
        "ple_ram_mb": ple_ram_mb,
        "ple_gpu_triton_enabled": any(getattr(m, "_can_gpu_ple", False) for m in ple_modules),
        "deltanet_fused_layers_patched": int(deltanet_info.get("layers_patched", 0)),
        "experts_resident_mb": experts_gpu_mb,
        "expected_keys": len(expected_keys),
        "loaded_keys": len(loaded_keys),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "skipped_aux_keys": skipped_aux_keys,
        "stripped_aux_keys_count": len(stripped_manifest_keys),
        "tokenizer_backend": tokenizer.backend,
        "load_elapsed_s": load_elapsed_s,
        **vram_tel,
    }

    return Qwen4E8NativeRuntime(
        model=model,
        text_config=text_cfg,
        tokenizer=tokenizer,
        device=dev,
        compute_dtype=c_dtype,
        kv_tier=kv_tier,
        model_dir=root,
        load_report=load_report,
        expert_modules=expert_modules,
        ple_modules=ple_modules,
        deltanet_info=deltanet_info,
    )


__all__ = [
    "KV_TIER_INFO",
    "NativeGenerationResult",
    "NativeQwen4E8Runtime",
    "Qwen4CompressedE8Experts",
    "Qwen4CompressedPLEModule",
    "Qwen4E8NativeRuntime",
    "Qwen4TiktokenTokenizer",
    "VALID_KV_TIERS",
    "VERSION",
    "compress_dense_qwen4_experts",
    "get_vram_telemetry",
    "is_native_qwen4_available",
    "load_native_qwen4_e8_model",
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Wave 21B Native Qwen4-E8 Blackwell Runtime Smoke CLI")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--kv-tier", type=str, default="10b", choices=VALID_KV_TIERS)
    parser.add_argument("--prompt", type=str, action="append", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--cold-cache-slots", type=int, default=192)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    rt = load_native_qwen4_e8_model(
        args.model_dir,
        device=args.device,
        kv_tier=args.kv_tier,
        cold_decode_cache_slots=args.cold_cache_slots,
    )
    print("=== LOAD REPORT ===")
    print(json.dumps(rt.load_report, indent=2))

    prompts = args.prompt or [
        "What is 2 + 2? Answer in one short sentence.",
        "Write a Python function to compute Fibonacci numbers.",
    ]
    for p_text in prompts:
        res = rt.generate_chat(
            [{"role": "user", "content": p_text}],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            enable_thinking=args.enable_thinking,
        )
        print(f"\n=== PROMPT: {p_text} ===")
        print(res.text)
        print(
            f"[STATS] prompt_tok={res.prompt_tokens} gen_tok={res.completion_tokens} "
            f"finish={res.finish_reason} prefill={res.prefill_ms:.1f}ms decode={res.decode_ms:.1f}ms "
            f"tok/s={res.tok_per_s:.2f} decode_tok/s={res.decode_tok_per_s:.2f} "
            f"vram_alloc={res.vram_telemetry['vram_allocated_gib']:.3f}GiB "
            f"vram_peak={res.vram_telemetry['vram_peak_allocated_gib']:.3f}GiB"
        )
        print(f"[DISPATCH] {res.expert_dispatch}")
        print(f"[PLE] {res.ple_telemetry}")
