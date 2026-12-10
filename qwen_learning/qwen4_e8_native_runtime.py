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
import codecs
from collections import OrderedDict
import copy
import dataclasses
from dataclasses import dataclass, field
import gc
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import struct
import threading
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

# Structural tokens that MUST remain visible during generation decode so downstream
# `<think>...</think>` splitters and Qwen4 native `<tool_call>`/`<tool_response>` parsers work!
_STRUCTURAL_PRESERVE_TOKENS: frozenset[str] = frozenset({
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
})

# =============================================================================
# Lazy Imports (zero heavy imports at module load time)
# =============================================================================
_TORCH: Any = None
_NN_CLASSES_CACHE: dict[str, type] = {}
_FAST_TRITON_KERNELS: dict[str, Any] = {}
_BASE3_LUT_CACHE: dict[str, Any] = {}
_E8_256_CB_CACHE: dict[str, Any] = {}
_SHARED_PREFILL_SCRATCH: dict[tuple[str, str, int], Any] = {}
_SHARED_DEQUANT_SCRATCH: dict[tuple[str, int, int], Any] = {}


def _get_shared_prefill_scratch(name: str, rows: int, cols: int, dev: Any) -> Any:
    """Return a contiguous `(rows, cols)` FP32 view from a zero-leak per-device shared scratch slab."""
    torch = _get_torch()
    key = (str(dev), str(name), int(cols))
    buf = _SHARED_PREFILL_SCRATCH.get(key)
    if buf is None or buf.device != dev or int(buf.shape[0]) < int(rows):
        new_rows = max(int(rows), 0 if buf is None else int(buf.shape[0]))
        buf = torch.empty((new_rows, int(cols)), dtype=torch.float32, device=dev)
        _SHARED_PREFILL_SCRATCH[key] = buf
    return buf[: int(rows)]


def _get_shared_dequant_scratch(m_rows: int, n_pad: int, dev: Any) -> Any:
    """Return a single shared `(M, N_pad)` FP32 dequant scratch matrix per device (~9 MB total across 40L!)."""
    torch = _get_torch()
    key = (str(dev), int(m_rows), int(n_pad))
    buf = _SHARED_DEQUANT_SCRATCH.get(key)
    if buf is None or buf.device != dev:
        buf = torch.empty((int(m_rows), int(n_pad)), dtype=torch.float32, device=dev)
        _SHARED_DEQUANT_SCRATCH[key] = buf
    return buf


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
        """Batched K-expert blocked signed FWHT (`grid=(K, N // BLOCK_H)`, `tl.int64` safe)."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_blk = tl.program_id(1).to(tl.int64)
        n64 = N.to(tl.int64)
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        col_offs = pid_blk * BLOCK_H + offs.to(tl.int64)

        x_row = tl.full((), 0, dtype=tl.int64) if X_SHARED else pid_k
        x = tl.load(x_ptr + x_row * n64 + col_offs).to(tl.float32)
        s = tl.load(eff_signs_ptr + cidx * n64 + col_offs).to(tl.float32)
        v = x * s

        for stage in tl.static_range(0, LOG2_B):
            stride = 1 << stage
            partner = offs ^ stride
            v_p = tl.gather(v, partner, axis=0)
            is_hi = (offs & stride) != 0
            v = tl.where(is_hi, v_p - v, v + v_p)

        v = v * INV_SQRT_B
        tl.store(out_ptr + pid_k * n64 + col_offs, v)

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
        """Batched K-expert Cold E8-1.6bit GEMV + fused shared basis `(v_proj * core) @ U^T + bias` (`tl.int64` safe)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        slot = tl.load(slot_ptr + pid_k).to(tl.int64)
        code_base = slot * slot_stride.to(tl.int64)
        m64 = M.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
        r64 = R.to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_val = tl.load(shifts_ptr + cidx).to(tl.float32)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        row_base_t = offs_m * (b_per_row.to(tl.int64) * 8)
        nb64 = num_bytes.to(tl.int64)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            base_t = row_base_t[:, None] + (v_idx[None, :] * 8)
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
                x_rot_ptr + pid_k * npad64 + v_idx[:, None] * 8 + offs_8.to(tl.int64)[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(mask_v[None, :, None], c_vor * x_tile[None, :, :], 0.0)
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)

        r_scale = tl.load(rscales_ptr + cidx * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * r_scale

        offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = offs_r < R
        v_row = tl.full((), 0, dtype=tl.int64) if V_SHARED else pid_k
        vp = tl.load(v_proj_ptr + v_row * r64 + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        cr = tl.load(cores_ptr + cidx * r64 + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        z_vec = vp * cr
        u_tile = tl.load(
            u_shared_ptr + offs_m[:, None] * r64 + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(u_tile * z_vec[None, :], axis=1)
        acc += tl.load(bias_ptr + v_row * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_k * m64 + offs_m, acc, mask=mask_m)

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
        """Batched K-expert Warm E8-2bit GEMV + fused per-expert SVD tower epilogue (`tl.int64` safe)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        m64 = M.to(tl.int64)
        bpr64 = b_per_row.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_val = tl.load(shifts_ptr + cidx).to(tl.float32)
        code_base = cidx * (m64 * bpr64)
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            code16 = tl.load(
                codes_tbl_ptr + code_base + offs_m[:, None] * bpr64 + v_idx[None, :],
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
                x_rot_ptr + pid_k * npad64 + v_idx[:, None] * 8 + offs_8.to(tl.int64)[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(mask_v[None, :, None], c_vor * x_tile[None, :, :], 0.0)
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)

        r_scale = tl.load(rscales_ptr + cidx * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * r_scale

        if HAS_TOWER:
            r64 = R.to(tl.int64)
            offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
            mask_r = offs_r < R
            z_vec = tl.load(z_ptr + pid_k * r64 + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            u_base = cidx * (m64 * r64)
            u_tile = tl.load(
                u_tbl_ptr + u_base + offs_m[:, None] * r64 + offs_r[None, :],
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(u_tile * z_vec[None, :], axis=1)

        tl.store(y_ptr + pid_k * m64 + offs_m, acc, mask=mask_m)

    @triton.jit
    def _triton_fused_batched_e8_1p6bit_cold_gate_up_silu_kernel(
        gate_pool_ptr,    # (SLOTS_G, slot_stride_g) uint8
        up_pool_ptr,      # (SLOTS_U, slot_stride_u) uint8
        lut_ptr,          # (256,) int32 base-3 LUT
        rscales_g_ptr,    # (N_EXP, M) fp16/fp32
        rscales_u_ptr,    # (N_EXP, M) fp16/fp32
        shifts_g_ptr,     # (N_EXP,) float32
        shifts_u_ptr,     # (N_EXP,) float32
        cores_g_ptr,      # (N_EXP, R_g) float32
        cores_u_ptr,      # (N_EXP, R_u) float32
        u_shared_g_ptr,   # (M, R_g) bf16/fp32
        u_shared_u_ptr,   # (M, R_u) bf16/fp32
        v_proj_g_ptr,     # (1, R_g) if V_SHARED else (K, R_g) float32
        v_proj_u_ptr,     # (1, R_u) if V_SHARED else (K, R_u) float32
        bias_g_ptr,       # (1, M) if V_SHARED else (K, M) float32
        bias_u_ptr,       # (1, M) if V_SHARED else (K, M) float32
        x_rot_g_ptr,      # (K, N_pad) float32 (ONE shared FWHT when SHARED_FWHT=True!)
        x_rot_u_ptr,      # (K, N_pad) float32 (aliased to x_rot_g_ptr when SHARED_FWHT=True)
        cidx_g_ptr,       # (K,) int32
        cidx_u_ptr,       # (K,) int32
        slot_g_ptr,       # (K,) int32
        slot_u_ptr,       # (K,) int32
        h_out_ptr,        # (K, M) float32 final SiLU(gate) * up (0 B intermediate gate/up HBM!)
        M,
        b_per_row,
        slot_stride_g,
        slot_stride_u,
        num_bytes_g,
        num_bytes_u,
        R_g,
        R_u,
        N_pad,
        SHARED_FWHT: tl.constexpr,
        V_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R_G: tl.constexpr,
        BLOCK_R_U: tl.constexpr,
    ):
        """Wave 24B single-pass fused Blackwell Cold E8-1.6bit `Gate + Up + SiLU` kernel (`tl.int64` safe!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        cidx_g = tl.load(cidx_g_ptr + pid_k).to(tl.int64)
        cidx_u = tl.load(cidx_u_ptr + pid_k).to(tl.int64)
        slot_g = tl.load(slot_g_ptr + pid_k).to(tl.int64)
        slot_u = tl.load(slot_u_ptr + pid_k).to(tl.int64)
        code_base_g = slot_g * slot_stride_g.to(tl.int64)
        code_base_u = slot_u * slot_stride_u.to(tl.int64)

        m64 = M.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_g = tl.load(shifts_g_ptr + cidx_g).to(tl.float32)
        shift_u = tl.load(shifts_u_ptr + cidx_u).to(tl.float32)

        acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)
        row_base_t = offs_m * (b_per_row.to(tl.int64) * 8)
        nbg64 = num_bytes_g.to(tl.int64)
        nbu64 = num_bytes_u.to(tl.int64)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            base_t = row_base_t[:, None] + (v_idx[None, :] * 8)
            b0 = ((base_t * 0xCCCCCCCD) >> 34).to(tl.int64)
            rem = (base_t - b0 * 5).to(tl.int32)
            mv_mask = mask_m[:, None] & mask_v[None, :]

            x_offs = pid_k * npad64 + v_idx[:, None] * 8 + offs_8.to(tl.int64)[None, :]
            x_tile_g = tl.load(x_rot_g_ptr + x_offs, mask=mask_v[:, None], other=0.0).to(tl.float32)

            # Decode Gate E8-1.6bit tile
            g0 = tl.load(gate_pool_ptr + code_base_g + b0, mask=mv_mask & (b0 < nbg64), other=0).to(tl.int32)
            g1 = tl.load(gate_pool_ptr + code_base_g + b0 + 1, mask=mv_mask & ((b0 + 1) < nbg64), other=0).to(tl.int32)
            g2 = tl.load(gate_pool_ptr + code_base_g + b0 + 2, mask=mv_mask & ((b0 + 2) < nbg64), other=0).to(tl.int32)
            gp = tl.load(lut_ptr + g0) | (tl.load(lut_ptr + g1) << 10) | (tl.load(lut_ptr + g2) << 20)
            gc16 = tl.reshape((gp >> (2 * rem)) & 0xFFFF, (BLOCK_M * BLOCK_V,))
            gk_cur = ((gc16[:, None] >> (2 * o8)) & 3).to(tl.float32)
            gk_next = ((gc16[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            gk7 = ((gc16 >> 14) & 3).to(tl.float32)[:, None]
            gz = tl.where(
                o8 == 0,
                2.0 * gk_cur - gk_next,
                tl.where(o8 < 6, gk_cur - gk_next, tl.where(o8 == 6, gk_cur, 0.0)),
            ) + 0.5 * gk7
            cg_vor = tl.reshape(_triton_e8_voronoi_snap_inline(gz, offs_8, 1.0 / 3.0, 3.0) + shift_g, (BLOCK_M, BLOCK_V, 8))
            acc_g += tl.sum(tl.sum(tl.where(mask_v[None, :, None], cg_vor * x_tile_g[None, :, :], 0.0), axis=2), axis=1)

            # Reuse `x_tile_g` directly from registers when SHARED_FWHT=True!
            if SHARED_FWHT:
                x_tile_u = x_tile_g
            else:
                x_tile_u = tl.load(x_rot_u_ptr + x_offs, mask=mask_v[:, None], other=0.0).to(tl.float32)

            # Decode Up E8-1.6bit tile
            u0 = tl.load(up_pool_ptr + code_base_u + b0, mask=mv_mask & (b0 < nbu64), other=0).to(tl.int32)
            u1 = tl.load(up_pool_ptr + code_base_u + b0 + 1, mask=mv_mask & ((b0 + 1) < nbu64), other=0).to(tl.int32)
            u2 = tl.load(up_pool_ptr + code_base_u + b0 + 2, mask=mv_mask & ((b0 + 2) < nbu64), other=0).to(tl.int32)
            up_p = tl.load(lut_ptr + u0) | (tl.load(lut_ptr + u1) << 10) | (tl.load(lut_ptr + u2) << 20)
            uc16 = tl.reshape((up_p >> (2 * rem)) & 0xFFFF, (BLOCK_M * BLOCK_V,))
            uk_cur = ((uc16[:, None] >> (2 * o8)) & 3).to(tl.float32)
            uk_next = ((uc16[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            uk7 = ((uc16 >> 14) & 3).to(tl.float32)[:, None]
            uz = tl.where(
                o8 == 0,
                2.0 * uk_cur - uk_next,
                tl.where(o8 < 6, uk_cur - uk_next, tl.where(o8 == 6, uk_cur, 0.0)),
            ) + 0.5 * uk7
            cu_vor = tl.reshape(_triton_e8_voronoi_snap_inline(uz, offs_8, 1.0 / 3.0, 3.0) + shift_u, (BLOCK_M, BLOCK_V, 8))
            acc_u += tl.sum(tl.sum(tl.where(mask_v[None, :, None], cu_vor * x_tile_u[None, :, :], 0.0), axis=2), axis=1)

        rs_g = tl.load(rscales_g_ptr + cidx_g * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        rs_u = tl.load(rscales_u_ptr + cidx_u * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc_g = acc_g * rs_g
        acc_u = acc_u * rs_u

        v_row = tl.full((), 0, dtype=tl.int64) if V_SHARED else pid_k
        rg64 = R_g.to(tl.int64)
        offs_rg = tl.arange(0, BLOCK_R_G).to(tl.int64)
        mask_rg = offs_rg < R_g
        vp_g = tl.load(v_proj_g_ptr + v_row * rg64 + offs_rg, mask=mask_rg, other=0.0).to(tl.float32)
        cr_g = tl.load(cores_g_ptr + cidx_g * rg64 + offs_rg, mask=mask_rg, other=0.0).to(tl.float32)
        zg_vec = vp_g * cr_g
        ug_tile = tl.load(
            u_shared_g_ptr + offs_m[:, None] * rg64 + offs_rg[None, :],
            mask=mask_m[:, None] & mask_rg[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_g += tl.sum(ug_tile * zg_vec[None, :], axis=1)
        acc_g += tl.load(bias_g_ptr + v_row * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        ru64 = R_u.to(tl.int64)
        offs_ru = tl.arange(0, BLOCK_R_U).to(tl.int64)
        mask_ru = offs_ru < R_u
        vp_u = tl.load(v_proj_u_ptr + v_row * ru64 + offs_ru, mask=mask_ru, other=0.0).to(tl.float32)
        cr_u = tl.load(cores_u_ptr + cidx_u * ru64 + offs_ru, mask=mask_ru, other=0.0).to(tl.float32)
        zu_vec = vp_u * cr_u
        uu_tile = tl.load(
            u_shared_u_ptr + offs_m[:, None] * ru64 + offs_ru[None, :],
            mask=mask_m[:, None] & mask_ru[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_u += tl.sum(uu_tile * zu_vec[None, :], axis=1)
        acc_u += tl.load(bias_u_ptr + v_row * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        h_act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(h_out_ptr + pid_k * m64 + offs_m, h_act, mask=mask_m)

    @triton.jit
    def _triton_fused_batched_e8_2bit_warm_gate_up_silu_kernel(
        gate_codes_ptr,   # (N_EXP, M, b_per_row) uint16
        up_codes_ptr,     # (N_EXP, M, b_per_row) uint16
        rscales_g_ptr,    # (N_EXP, M) fp16/fp32
        rscales_u_ptr,    # (N_EXP, M) fp16/fp32
        shifts_g_ptr,     # (N_EXP,) float32
        shifts_u_ptr,     # (N_EXP,) float32
        u_tbl_g_ptr,      # (N_EXP, M, R_g) bf16/fp32
        u_tbl_u_ptr,      # (N_EXP, M, R_u) bf16/fp32
        z_g_ptr,          # (K, R_g) float32
        z_u_ptr,          # (K, R_u) float32
        x_rot_g_ptr,      # (K, N_pad) float32
        x_rot_u_ptr,      # (K, N_pad) float32
        cidx_g_ptr,       # (K,) int32
        cidx_u_ptr,       # (K,) int32
        h_out_ptr,        # (K, M) float32 final SiLU(gate) * up (0 B intermediate gate/up HBM!)
        M,
        b_per_row,
        R_g,
        R_u,
        N_pad,
        SHARED_FWHT: tl.constexpr,
        HAS_TOWER_G: tl.constexpr,
        HAS_TOWER_U: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R_G: tl.constexpr,
        BLOCK_R_U: tl.constexpr,
    ):
        """Wave 24B single-pass fused Blackwell Warm E8-2bit `Gate + Up + SiLU` kernel (`tl.int64` safe!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        cidx_g = tl.load(cidx_g_ptr + pid_k).to(tl.int64)
        cidx_u = tl.load(cidx_u_ptr + pid_k).to(tl.int64)
        m64 = M.to(tl.int64)
        bpr64 = b_per_row.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_g = tl.load(shifts_g_ptr + cidx_g).to(tl.float32)
        shift_u = tl.load(shifts_u_ptr + cidx_u).to(tl.float32)
        code_base_g = cidx_g * (m64 * bpr64)
        code_base_u = cidx_u * (m64 * bpr64)

        acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            mv_mask = mask_m[:, None] & mask_v[None, :]
            row_col_off = offs_m[:, None] * bpr64 + v_idx[None, :]

            x_offs = pid_k * npad64 + v_idx[:, None] * 8 + offs_8.to(tl.int64)[None, :]
            x_tile_g = tl.load(x_rot_g_ptr + x_offs, mask=mask_v[:, None], other=0.0).to(tl.float32)

            gc16 = tl.reshape(
                tl.load(gate_codes_ptr + code_base_g + row_col_off, mask=mv_mask, other=0).to(tl.int32) & 0xFFFF,
                (BLOCK_M * BLOCK_V,),
            )
            gk_cur = ((gc16[:, None] >> (2 * o8)) & 3).to(tl.float32)
            gk_next = ((gc16[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            gk7 = ((gc16 >> 14) & 3).to(tl.float32)[:, None]
            gz = tl.where(
                o8 == 0,
                2.0 * gk_cur - gk_next,
                tl.where(o8 < 6, gk_cur - gk_next, tl.where(o8 == 6, gk_cur, 0.0)),
            ) + 0.5 * gk7
            cg_vor = tl.reshape(_triton_e8_voronoi_snap_inline(gz, offs_8, 0.25, 4.0) + shift_g, (BLOCK_M, BLOCK_V, 8))
            acc_g += tl.sum(tl.sum(tl.where(mask_v[None, :, None], cg_vor * x_tile_g[None, :, :], 0.0), axis=2), axis=1)

            if SHARED_FWHT:
                x_tile_u = x_tile_g
            else:
                x_tile_u = tl.load(x_rot_u_ptr + x_offs, mask=mask_v[:, None], other=0.0).to(tl.float32)

            uc16 = tl.reshape(
                tl.load(up_codes_ptr + code_base_u + row_col_off, mask=mv_mask, other=0).to(tl.int32) & 0xFFFF,
                (BLOCK_M * BLOCK_V,),
            )
            uk_cur = ((uc16[:, None] >> (2 * o8)) & 3).to(tl.float32)
            uk_next = ((uc16[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            uk7 = ((uc16 >> 14) & 3).to(tl.float32)[:, None]
            uz = tl.where(
                o8 == 0,
                2.0 * uk_cur - uk_next,
                tl.where(o8 < 6, uk_cur - uk_next, tl.where(o8 == 6, uk_cur, 0.0)),
            ) + 0.5 * uk7
            cu_vor = tl.reshape(_triton_e8_voronoi_snap_inline(uz, offs_8, 0.25, 4.0) + shift_u, (BLOCK_M, BLOCK_V, 8))
            acc_u += tl.sum(tl.sum(tl.where(mask_v[None, :, None], cu_vor * x_tile_u[None, :, :], 0.0), axis=2), axis=1)

        rs_g = tl.load(rscales_g_ptr + cidx_g * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        rs_u = tl.load(rscales_u_ptr + cidx_u * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc_g = acc_g * rs_g
        acc_u = acc_u * rs_u

        if HAS_TOWER_G:
            rg64 = R_g.to(tl.int64)
            offs_rg = tl.arange(0, BLOCK_R_G).to(tl.int64)
            mask_rg = offs_rg < R_g
            zg_vec = tl.load(z_g_ptr + pid_k * rg64 + offs_rg, mask=mask_rg, other=0.0).to(tl.float32)
            ug_base = cidx_g * (m64 * rg64)
            ug_tile = tl.load(
                u_tbl_g_ptr + ug_base + offs_m[:, None] * rg64 + offs_rg[None, :],
                mask=mask_m[:, None] & mask_rg[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_g += tl.sum(ug_tile * zg_vec[None, :], axis=1)

        if HAS_TOWER_U:
            ru64 = R_u.to(tl.int64)
            offs_ru = tl.arange(0, BLOCK_R_U).to(tl.int64)
            mask_ru = offs_ru < R_u
            zu_vec = tl.load(z_u_ptr + pid_k * ru64 + offs_ru, mask=mask_ru, other=0.0).to(tl.float32)
            uu_base = cidx_u * (m64 * ru64)
            uu_tile = tl.load(
                u_tbl_u_ptr + uu_base + offs_m[:, None] * ru64 + offs_ru[None, :],
                mask=mask_m[:, None] & mask_ru[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_u += tl.sum(uu_tile * zu_vec[None, :], axis=1)

        h_act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(h_out_ptr + pid_k * m64 + offs_m, h_act, mask=mask_m)

    @triton.jit
    def _triton_batched_cold_e8_2bit_gemv_kernel(
        code_pool_ptr,   # (SLOTS, M * b_per_row) uint16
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
        R,
        N_pad,
        V_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Batched K-expert Cold E8-2bit GEMV + fused shared basis `(v_proj * core) @ U^T + bias` (`tl.int64` safe)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        slot = tl.load(slot_ptr + pid_k).to(tl.int64)
        code_base = slot * slot_stride.to(tl.int64)
        m64 = M.to(tl.int64)
        bpr64 = b_per_row.to(tl.int64)
        npad64 = N_pad.to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_val = tl.load(shifts_ptr + cidx).to(tl.float32)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            mv_mask = mask_m[:, None] & mask_v[None, :]
            code16 = tl.load(
                code_pool_ptr + code_base + offs_m[:, None] * bpr64 + v_idx[None, :],
                mask=mv_mask,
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
                x_rot_ptr + pid_k * npad64 + v_idx[:, None] * 8 + offs_8.to(tl.int64)[None, :],
                mask=mask_v[:, None],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(mask_v[None, :, None], c_vor * x_tile[None, :, :], 0.0)
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)

        r_scale = tl.load(rscales_ptr + cidx * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * r_scale

        r64 = R.to(tl.int64)
        offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = offs_r < R
        v_row = tl.full((), 0, dtype=tl.int64) if V_SHARED else pid_k
        vp = tl.load(v_proj_ptr + v_row * r64 + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        cr = tl.load(cores_ptr + cidx * r64 + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        z_vec = vp * cr
        u_tile = tl.load(
            u_shared_ptr + offs_m[:, None] * r64 + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(u_tile * z_vec[None, :], axis=1)
        acc += tl.load(bias_ptr + v_row * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_k * m64 + offs_m, acc, mask=mask_m)

    @triton.jit
    def _triton_fused_batched_e8_2bit_cold_gate_up_silu_kernel(
        gate_pool_ptr,    # (SLOTS_G, slot_stride_g) uint16
        up_pool_ptr,      # (SLOTS_U, slot_stride_u) uint16
        rscales_g_ptr,    # (N_EXP, M) fp16/fp32
        rscales_u_ptr,    # (N_EXP, M) fp16/fp32
        shifts_g_ptr,     # (N_EXP,) float32
        shifts_u_ptr,     # (N_EXP,) float32
        cores_g_ptr,      # (N_EXP, R_g) float32
        cores_u_ptr,      # (N_EXP, R_u) float32
        u_shared_g_ptr,   # (M, R_g) bf16/fp32
        u_shared_u_ptr,   # (M, R_u) bf16/fp32
        v_proj_g_ptr,     # (1, R_g) if V_SHARED else (K, R_g) float32
        v_proj_u_ptr,     # (1, R_u) if V_SHARED else (K, R_u) float32
        bias_g_ptr,       # (1, M) if V_SHARED else (K, M) float32
        bias_u_ptr,       # (1, M) if V_SHARED else (K, M) float32
        x_rot_g_ptr,      # (K, N_pad) float32
        x_rot_u_ptr,      # (K, N_pad) float32
        cidx_g_ptr,       # (K,) int32
        cidx_u_ptr,       # (K,) int32
        slot_g_ptr,       # (K,) int32
        slot_u_ptr,       # (K,) int32
        h_out_ptr,        # (K, M) float32 final SiLU(gate) * up
        M,
        b_per_row,
        slot_stride_g,
        slot_stride_u,
        R_g,
        R_u,
        N_pad,
        SHARED_FWHT: tl.constexpr,
        V_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R_G: tl.constexpr,
        BLOCK_R_U: tl.constexpr,
    ):
        """Single-pass fused Blackwell Cold E8-2bit `Gate + Up + SiLU` kernel (`tl.int64` safe, `--iq-hq`)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        cidx_g = tl.load(cidx_g_ptr + pid_k).to(tl.int64)
        cidx_u = tl.load(cidx_u_ptr + pid_k).to(tl.int64)
        slot_g = tl.load(slot_g_ptr + pid_k).to(tl.int64)
        slot_u = tl.load(slot_u_ptr + pid_k).to(tl.int64)
        code_base_g = slot_g * slot_stride_g.to(tl.int64)
        code_base_u = slot_u * slot_stride_u.to(tl.int64)

        m64 = M.to(tl.int64)
        bpr64 = b_per_row.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        offs_v = tl.arange(0, BLOCK_V).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]
        shift_g = tl.load(shifts_g_ptr + cidx_g).to(tl.float32)
        shift_u = tl.load(shifts_u_ptr + cidx_u).to(tl.float32)

        acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for v0 in range(0, b_per_row, BLOCK_V):
            v_idx = v0 + offs_v
            mask_v = v_idx < b_per_row
            mv_mask = mask_m[:, None] & mask_v[None, :]
            row_col_off = offs_m[:, None] * bpr64 + v_idx[None, :]

            x_offs = pid_k * npad64 + v_idx[:, None] * 8 + offs_8.to(tl.int64)[None, :]
            x_tile_g = tl.load(x_rot_g_ptr + x_offs, mask=mask_v[:, None], other=0.0).to(tl.float32)

            gc16 = tl.reshape(
                tl.load(gate_pool_ptr + code_base_g + row_col_off, mask=mv_mask, other=0).to(tl.int32) & 0xFFFF,
                (BLOCK_M * BLOCK_V,),
            )
            gk_cur = ((gc16[:, None] >> (2 * o8)) & 3).to(tl.float32)
            gk_next = ((gc16[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            gk7 = ((gc16 >> 14) & 3).to(tl.float32)[:, None]
            gz = tl.where(
                o8 == 0,
                2.0 * gk_cur - gk_next,
                tl.where(o8 < 6, gk_cur - gk_next, tl.where(o8 == 6, gk_cur, 0.0)),
            ) + 0.5 * gk7
            cg_vor = tl.reshape(_triton_e8_voronoi_snap_inline(gz, offs_8, 0.25, 4.0) + shift_g, (BLOCK_M, BLOCK_V, 8))
            acc_g += tl.sum(tl.sum(tl.where(mask_v[None, :, None], cg_vor * x_tile_g[None, :, :], 0.0), axis=2), axis=1)

            if SHARED_FWHT:
                x_tile_u = x_tile_g
            else:
                x_tile_u = tl.load(x_rot_u_ptr + x_offs, mask=mask_v[:, None], other=0.0).to(tl.float32)

            uc16 = tl.reshape(
                tl.load(up_pool_ptr + code_base_u + row_col_off, mask=mv_mask, other=0).to(tl.int32) & 0xFFFF,
                (BLOCK_M * BLOCK_V,),
            )
            uk_cur = ((uc16[:, None] >> (2 * o8)) & 3).to(tl.float32)
            uk_next = ((uc16[:, None] >> (2 * tl.minimum(o8 + 1, 7))) & 3).to(tl.float32)
            uk7 = ((uc16 >> 14) & 3).to(tl.float32)[:, None]
            uz = tl.where(
                o8 == 0,
                2.0 * uk_cur - uk_next,
                tl.where(o8 < 6, uk_cur - uk_next, tl.where(o8 == 6, uk_cur, 0.0)),
            ) + 0.5 * uk7
            cu_vor = tl.reshape(_triton_e8_voronoi_snap_inline(uz, offs_8, 0.25, 4.0) + shift_u, (BLOCK_M, BLOCK_V, 8))
            acc_u += tl.sum(tl.sum(tl.where(mask_v[None, :, None], cu_vor * x_tile_u[None, :, :], 0.0), axis=2), axis=1)

        rs_g = tl.load(rscales_g_ptr + cidx_g * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        rs_u = tl.load(rscales_u_ptr + cidx_u * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc_g = acc_g * rs_g
        acc_u = acc_u * rs_u

        v_row = tl.full((), 0, dtype=tl.int64) if V_SHARED else pid_k
        rg64 = R_g.to(tl.int64)
        offs_rg = tl.arange(0, BLOCK_R_G).to(tl.int64)
        mask_rg = offs_rg < R_g
        vp_g = tl.load(v_proj_g_ptr + v_row * rg64 + offs_rg, mask=mask_rg, other=0.0).to(tl.float32)
        cr_g = tl.load(cores_g_ptr + cidx_g * rg64 + offs_rg, mask=mask_rg, other=0.0).to(tl.float32)
        zg_vec = vp_g * cr_g
        ug_tile = tl.load(
            u_shared_g_ptr + offs_m[:, None] * rg64 + offs_rg[None, :],
            mask=mask_m[:, None] & mask_rg[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_g += tl.sum(ug_tile * zg_vec[None, :], axis=1)
        acc_g += tl.load(bias_g_ptr + v_row * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        ru64 = R_u.to(tl.int64)
        offs_ru = tl.arange(0, BLOCK_R_U).to(tl.int64)
        mask_ru = offs_ru < R_u
        vp_u = tl.load(v_proj_u_ptr + v_row * ru64 + offs_ru, mask=mask_ru, other=0.0).to(tl.float32)
        cr_u = tl.load(cores_u_ptr + cidx_u * ru64 + offs_ru, mask=mask_ru, other=0.0).to(tl.float32)
        zu_vec = vp_u * cr_u
        uu_tile = tl.load(
            u_shared_u_ptr + offs_m[:, None] * ru64 + offs_ru[None, :],
            mask=mask_m[:, None] & mask_ru[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_u += tl.sum(uu_tile * zu_vec[None, :], axis=1)
        acc_u += tl.load(bias_u_ptr + v_row * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        h_act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(h_out_ptr + pid_k * m64 + offs_m, h_act, mask=mask_m)

    @triton.jit
    def _triton_causal_conv1d_prefill_k4_kernel(
        x_ptr,      # (B, T, C) contiguous (ZERO transpose!)
        state_ptr,  # (B, C, 4) updated in-place!
        w_ptr,      # (C, 4) contiguous
        out_ptr,    # (B, T, C) contiguous
        T,
        C,
        APPLY_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused 4-tap depthwise causal conv1d prefill + SiLU + in-place state update (`tl.int64` safe)."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        c64 = C + z64
        t64_tot = T + z64
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < c64

        s_base = (pid_b * c64 + offs_c) * 4
        w_base = offs_c * 4
        w0 = tl.load(w_ptr + w_base + 0, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + w_base + 1, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + w_base + 2, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + w_base + 3, mask=mask_c, other=0.0).to(tl.float32)

        h0 = tl.load(state_ptr + s_base + 0, mask=mask_c, other=0.0).to(tl.float32)
        h1 = tl.load(state_ptr + s_base + 1, mask=mask_c, other=0.0).to(tl.float32)
        h2 = tl.load(state_ptr + s_base + 2, mask=mask_c, other=0.0).to(tl.float32)
        h3 = tl.load(state_ptr + s_base + 3, mask=mask_c, other=0.0).to(tl.float32)

        x_b_base = pid_b * (t64_tot * c64) + offs_c
        for t in range(0, T):
            t_off = (t + z64) * c64
            x_t = tl.load(x_ptr + x_b_base + t_off, mask=mask_c, other=0.0).to(tl.float32)
            h0 = h1
            h1 = h2
            h2 = h3
            h3 = x_t
            acc = h0 * w0 + h1 * w1 + h2 * w2 + h3 * w3
            if APPLY_SILU:
                acc = acc * tl.sigmoid(acc)
            tl.store(out_ptr + x_b_base + t_off, acc, mask=mask_c)

        tl.store(state_ptr + s_base + 0, h0, mask=mask_c)
        tl.store(state_ptr + s_base + 1, h1, mask=mask_c)
        tl.store(state_ptr + s_base + 2, h2, mask=mask_c)
        tl.store(state_ptr + s_base + 3, h3, mask=mask_c)

    @triton.jit
    def _triton_fused_deltanet_prefill_kernel(
        q_ptr,          # (B, T, H_k, D_k) strided (zero-copy split view!)
        k_ptr,          # (B, T, H_k, D_k) strided
        v_ptr,          # (B, T, H_v, D_v) strided
        g_ptr,          # (B, T, H_v) float32 log-decay <= 0
        beta_ptr,       # (B, T, H_v) float32 step size in [0, 1]
        s_in_ptr,       # (B, H_v, D_v, D_k) float32 (ignored when not HAS_INIT_STATE)
        s_out_ptr,      # (B, H_v, D_v, D_k) float32 updated recurrent state (may alias s_in_ptr)
        out_ptr,        # (B, T, H_v, D_v) output
        T,
        sq_b, sq_t, sq_h,
        sk_b, sk_t, sk_h,
        sv_b, sv_t, sv_h,
        sg_b, sg_t, sg_h,
        sb_b, sb_t, sb_h,
        so_b, so_t, so_h,
        eps_sq,         # float32 (1e-6 exact match to HF l2norm)
        q_scale,        # float32 (D_k ** -0.5)
        H_K: tl.constexpr,
        H_V: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        HAS_INIT_STATE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Register-resident multi-token Gated-DeltaNet prefill kernel (`tl.int64` safe, 0 intermediate HBM state!)."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_vt = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)

        h_v64 = tl.full((), H_V, dtype=tl.int64)
        d_k64 = tl.full((), D_K, dtype=tl.int64)
        d_v64 = tl.full((), D_V, dtype=tl.int64)

        b = pid_bh // h_v64
        h_v = pid_bh % h_v64
        h_k = h_v // GQA_GROUP

        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_k = offs_k < d_k64
        offs_v = pid_vt * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mask_v = offs_v < d_v64

        s_base = pid_bh * (d_v64 * d_k64)
        s_ptrs = s_base + offs_v[:, None] * d_k64 + offs_k[None, :]
        s_mask = mask_v[:, None] & mask_k[None, :]
        if HAS_INIT_STATE:
            s_tile = tl.load(s_in_ptr + s_ptrs, mask=s_mask, other=0.0).to(tl.float32)
        else:
            s_tile = tl.zeros((BLOCK_V, BLOCK_K), dtype=tl.float32)

        q_bh_base = b * (sq_b + z64) + h_k * (sq_h + z64) + offs_k
        k_bh_base = b * (sk_b + z64) + h_k * (sk_h + z64) + offs_k
        v_bh_base = b * (sv_b + z64) + h_v * (sv_h + z64) + offs_v
        g_bh_base = b * (sg_b + z64) + h_v * (sg_h + z64)
        b_bh_base = b * (sb_b + z64) + h_v * (sb_h + z64)
        o_bh_base = b * (so_b + z64) + h_v * (so_h + z64) + offs_v

        sq_t64 = sq_t + z64
        sk_t64 = sk_t + z64
        sv_t64 = sv_t + z64
        sg_t64 = sg_t + z64
        sb_t64 = sb_t + z64
        so_t64 = so_t + z64

        for t in range(0, T):
            t64 = t + z64
            q_raw = tl.load(q_ptr + q_bh_base + t64 * sq_t64, mask=mask_k, other=0.0).to(tl.float32)
            k_raw = tl.load(k_ptr + k_bh_base + t64 * sk_t64, mask=mask_k, other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptr + v_bh_base + t64 * sv_t64, mask=mask_v, other=0.0).to(tl.float32)
            g_val = tl.load(g_ptr + g_bh_base + t64 * sg_t64).to(tl.float32)
            beta_val = tl.load(beta_ptr + b_bh_base + t64 * sb_t64).to(tl.float32)

            q_hat = q_raw * (tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + eps_sq) * q_scale)
            k_hat = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + eps_sq)

            s_tile = s_tile * tl.exp(g_val)
            kv_mem = tl.sum(s_tile * k_hat[None, :], axis=1)
            delta = (v_tile - kv_mem) * beta_val
            s_tile = s_tile + delta[:, None] * k_hat[None, :]
            y_tile = tl.sum(s_tile * q_hat[None, :], axis=1)

            tl.store(out_ptr + o_bh_base + t64 * so_t64, y_tile, mask=mask_v)

        tl.store(s_out_ptr + s_ptrs, s_tile, mask=s_mask)

    @triton.jit
    def _triton_batched_tans_decode_to_pool_kernel(
        all_tables_ptr,          # (N_EXP, TABLE_SIZE) int32
        all_bitstreams_ptr,      # (TOTAL_WORDS + 2,) int32
        bs_word_offs_ptr,        # (N_EXP,) int64
        all_init_states_ptr,     # (N_EXP, num_chunks, 32) int32
        all_lane_bit_offs_ptr,   # (N_EXP, num_chunks, 32) int64
        all_lane_sym_counts_ptr, # (N_EXP, num_chunks, 32) int32
        all_chunk_out_offs_ptr,  # (N_EXP, num_chunks) int64
        miss_cidx_ptr,           # (M_misses,) int32
        miss_slot_ptr,           # (M_misses,) int32
        pool_u8_ptr,             # (SLOTS, out_slot_bytes) uint8
        out_slot_bytes,          # int64 byte stride per pool slot
        num_chunks,              # int32 chunks per expert
        max_steps_per_chunk,     # int32 max symbols/lane
        TABLE_SIZE: tl.constexpr,
        NUM_LANES: tl.constexpr,
    ):
        """1-launch batched multi-expert 32-way GPU tANS decode directly into `pool_u8[slots]` (`tl.int64` safe)."""
        pid = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        nc64 = num_chunks + z64
        miss_i = pid // nc64
        cid = pid % nc64

        cidx = tl.load(miss_cidx_ptr + miss_i).to(tl.int64)
        slot = tl.load(miss_slot_ptr + miss_i).to(tl.int64)
        tbl_base = cidx * TABLE_SIZE
        bs_base = tl.load(bs_word_offs_ptr + cidx).to(tl.int64)

        lanes = tl.arange(0, NUM_LANES).to(tl.int64)
        chunk_flat = cidx * nc64 + cid
        lane_idx = chunk_flat * NUM_LANES + lanes

        state = tl.load(all_init_states_ptr + lane_idx).to(tl.int64)
        bit_pos = tl.load(all_lane_bit_offs_ptr + lane_idx).to(tl.int64)
        lane_len = tl.load(all_lane_sym_counts_ptr + lane_idx).to(tl.int64)
        chunk_base = tl.load(all_chunk_out_offs_ptr + chunk_flat).to(tl.int64)
        out_base = slot * (out_slot_bytes + z64) + chunk_base

        mask_u32 = tl.full((NUM_LANES,), 0xFFFFFFFF, dtype=tl.int64)
        mask_hi24 = tl.full((NUM_LANES,), 0x00FFFFFF, dtype=tl.int64)
        one64 = tl.full((NUM_LANES,), 1, dtype=tl.int64)

        for step in range(0, max_steps_per_chunk):
            step64 = step + z64
            active = step64 < lane_len

            entry = tl.load(all_tables_ptr + tbl_base + state, mask=active, other=0).to(tl.int64) & mask_u32
            sym = (entry & 0xFF).to(tl.uint8)
            nb = (entry >> 8) & 0x0F
            new_base = (entry >> 12) & 0xFFF

            w_idx = bs_base + (bit_pos >> 5)
            b_off = bit_pos & 31
            w0 = tl.load(all_bitstreams_ptr + w_idx, mask=active, other=0).to(tl.int64) & mask_u32
            w1 = tl.load(all_bitstreams_ptr + w_idx + 1, mask=active, other=0).to(tl.int64) & mask_hi24
            raw64 = w0 | (w1 << 32)
            bit_mask = (one64 << nb) - 1
            bits = (raw64 >> b_off) & bit_mask

            tl.store(pool_u8_ptr + out_base + step64 * NUM_LANES + lanes, sym, mask=active)
            state = tl.where(active, new_base + bits, state)
            bit_pos = tl.where(active, bit_pos + nb, bit_pos)

    @triton.jit
    def _triton_dequant_e8_1p6bit_kernel(
        packed_b3_ptr,   # uint8 flat buffer (or pool_u8 with code_base_off)
        lut_ptr,         # (256,) int32 base-3 LUT
        row_scales_ptr,  # (M,) fp16/fp32 (or offset pointer)
        w_out_ptr,       # (M, N_pad) float32 contiguous
        code_base_off,   # int64 element offset into packed_b3_ptr
        M,
        b_per_row,
        num_bytes,
        shift_val,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Pure-FP32 Triton E8-1.6bit matrix dequantizer -> L2-resident cuBLAS prefill GEMM (`tl.int64` safe)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        bpr64 = b_per_row + z64
        nb64 = num_bytes + z64
        n_pad64 = bpr64 * 8
        cbase64 = code_base_off + z64

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        v_idx = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mask_v = v_idx < bpr64
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]

        base_t = offs_m[:, None] * (bpr64 * 8) + v_idx[None, :] * 8
        b0 = ((base_t * 0xCCCCCCCD) >> 34).to(tl.int64)
        rem = (base_t - b0 * 5).to(tl.int32)
        mv_mask = mask_m[:, None] & mask_v[None, :]

        raw0 = tl.load(packed_b3_ptr + cbase64 + b0, mask=mv_mask & (b0 < nb64), other=0).to(tl.int32)
        raw1 = tl.load(packed_b3_ptr + cbase64 + b0 + 1, mask=mv_mask & ((b0 + 1) < nb64), other=0).to(tl.int32)
        raw2 = tl.load(packed_b3_ptr + cbase64 + b0 + 2, mask=mv_mask & ((b0 + 2) < nb64), other=0).to(tl.int32)

        trits15 = tl.load(lut_ptr + raw0) | (tl.load(lut_ptr + raw1) << 10) | (tl.load(lut_ptr + raw2) << 20)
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
        r_scale = tl.load(row_scales_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        w_tile = tl.reshape(c_vor_2d, (BLOCK_M, BLOCK_V * 8)) * r_scale[:, None]

        offs_n = (pid_v * BLOCK_V) * 8 + tl.arange(0, BLOCK_V * 8).to(tl.int64)
        mask_n = offs_n < n_pad64
        tl.store(
            w_out_ptr + offs_m[:, None] * n_pad64 + offs_n[None, :],
            w_tile,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _triton_dequant_e8_2bit_kernel(
        codes_ptr,       # uint16/int16 buffer (M, b_per_row) or stacked with code_base_off
        row_scales_ptr,  # (M,) fp16/fp32
        w_out_ptr,       # (M, N_pad) float32 contiguous
        code_base_off,   # int64 element offset into codes_ptr
        M,
        b_per_row,
        shift_val,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Pure-FP32 Triton E8-2bit matrix dequantizer (ZERO FP64!) -> cuBLAS prefill GEMM (`tl.int64` safe)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        bpr64 = b_per_row + z64
        n_pad64 = bpr64 * 8
        cbase64 = code_base_off + z64

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        v_idx = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mask_v = v_idx < bpr64
        offs_8 = tl.arange(0, 8)
        o8 = offs_8[None, :]

        code16 = tl.load(
            codes_ptr + cbase64 + offs_m[:, None] * bpr64 + v_idx[None, :],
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
        r_scale = tl.load(row_scales_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        w_tile = tl.reshape(c_vor_2d, (BLOCK_M, BLOCK_V * 8)) * r_scale[:, None]

        offs_n = (pid_v * BLOCK_V) * 8 + tl.arange(0, BLOCK_V * 8).to(tl.int64)
        mask_n = offs_n < n_pad64
        tl.store(
            w_out_ptr + offs_m[:, None] * n_pad64 + offs_n[None, :],
            w_tile,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    _FAST_TRITON_KERNELS["e8_1p6bit_vec_gemv"] = _triton_fast_vec_e8_1p6bit_gemv_kernel
    _FAST_TRITON_KERNELS["e8_2bit_vec_gemv"] = _triton_fast_vec_e8_2bit_gemv_kernel
    _FAST_TRITON_KERNELS["batched_blocked_fwht"] = _triton_batched_blocked_fwht_kernel
    _FAST_TRITON_KERNELS["batched_e8_1p6bit_gemv"] = _triton_batched_e8_1p6bit_gemv_kernel
    _FAST_TRITON_KERNELS["batched_cold_e8_2bit_gemv"] = _triton_batched_cold_e8_2bit_gemv_kernel
    _FAST_TRITON_KERNELS["batched_e8_2bit_gemv"] = _triton_batched_e8_2bit_gemv_kernel
    _FAST_TRITON_KERNELS["fused_batched_cold_e8_1p6bit_gate_up_silu"] = (
        _triton_fused_batched_e8_1p6bit_cold_gate_up_silu_kernel
    )
    _FAST_TRITON_KERNELS["fused_batched_cold_e8_2bit_gate_up_silu"] = (
        _triton_fused_batched_e8_2bit_cold_gate_up_silu_kernel
    )
    _FAST_TRITON_KERNELS["fused_batched_warm_e8_2bit_gate_up_silu"] = (
        _triton_fused_batched_e8_2bit_warm_gate_up_silu_kernel
    )
    _FAST_TRITON_KERNELS["ple_selected_chunks"] = _triton_ple_selected_chunks_decode_kernel
    _FAST_TRITON_KERNELS["causal_conv1d_k4"] = _triton_causal_conv1d_update_k4_kernel
    _FAST_TRITON_KERNELS["causal_conv1d_prefill_k4"] = _triton_causal_conv1d_prefill_k4_kernel
    _FAST_TRITON_KERNELS["fused_deltanet_prefill"] = _triton_fused_deltanet_prefill_kernel
    _FAST_TRITON_KERNELS["batched_tans_decode_to_pool"] = _triton_batched_tans_decode_to_pool_kernel
    _FAST_TRITON_KERNELS["dequant_e8_1p6bit"] = _triton_dequant_e8_1p6bit_kernel
    _FAST_TRITON_KERNELS["dequant_e8_2bit"] = _triton_dequant_e8_2bit_kernel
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

def _normalize_reasoning_effort(
    reasoning_effort: str | None = None,
    enable_thinking: bool = False,
) -> tuple[str, bool]:
    """Resolve Qwen4 `(effort_label, thinking_enabled)` cleanly from `reasoning_effort` and `enable_thinking`."""
    if reasoning_effort is not None:
        raw = str(reasoning_effort).strip().lower()
        if raw in ("", "off", "none", "false", "0"):
            return "off", False
        if raw in ("low", "medium", "high", "xhigh"):
            return raw, True
        return "high", True
    if enable_thinking:
        return "high", True
    return "off", False


def _format_qwen4_tool_calls_xml(tool_calls: Sequence[Any]) -> str:
    """Render OpenAI-style `tool_calls` list into official Qwen4 `<tool_call>` XML."""
    blocks: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except Exception:
                parsed = {"input": raw_args} if raw_args.strip() else {}
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            parsed = {}
        param_lines: list[str] = []
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                param_lines.append(f"<parameter={k}>\n{v_str}\n</parameter>")
        inner = "\n".join(param_lines)
        if inner:
            blocks.append(f"<tool_call>\n<function={name}>\n{inner}\n</function>\n</tool_call>")
        else:
            blocks.append(f"<tool_call>\n<function={name}>\n</function>\n</tool_call>")
    return "\n".join(blocks)


class Qwen4TiktokenTokenizer:
    """Offline pure-`tiktoken` Qwen4 tokenizer (`tiktoken.model` + `tokenizer_config.json`).

    Requires zero network access and zero HuggingFace `AutoTokenizer` downloads.
    Preserves Qwen4 structural special tokens (`<think>`, `</think>`, `<tool_call>`,
    `</tool_call>`, `<tool_response>`, `</tool_response>`) and non-special FIM tokens
    during generation decode, aligns `format_chat`/`encode_chat` with official Qwen4
    tight `<think></think>` / `<think>` protocol + `Reasoning effort is set to ...`,
    and tokenizes user/assistant text with `disallowed_special=()`.
    """

    DEFAULT_PAT_STR: str = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
        r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, model_dir: str | Path | None, *, vocab_size: int = 248320) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.backend = "byte_fallback"
        self._enc: Any = None
        self.special_tokens: dict[str, int] = {}
        self._special_id_set: set[int] = set()
        self._structural_preserve_ids: set[int] = set()
        self._skip_on_decode_id_set: set[int] = set()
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
            true_special_ids: set[int] = set()
            structural_ids: set[int] = set()
            skip_ids: set[int] = set()
            used_ids: set[int] = set(mergeable_ranks.values())
            for tid_s, info in (tc.get("added_tokens_decoder") or {}).items():
                if isinstance(info, dict) and info.get("content"):
                    content = str(info["content"])
                    tid = int(tid_s)
                    specials[content] = tid
                    used_ids.add(tid)
                    is_special = bool(info.get("special", True))
                    if is_special:
                        true_special_ids.add(tid)
                        if content in _STRUCTURAL_PRESERVE_TOKENS:
                            structural_ids.add(tid)
                        else:
                            skip_ids.add(tid)

            # Register any reserved special slots up to `vocab_size` (e.g. Qwen4 248044..248319 -> n_vocab=248320)
            if specials:
                start_res = max(max(mergeable_ranks.values(), default=-1) + 1, min(specials.values()))
                for tid in range(start_res, self.vocab_size):
                    if tid not in used_ids:
                        slot_name = f"<|reserved_special_{tid}|>"
                        if slot_name not in specials:
                            specials[slot_name] = tid
                            used_ids.add(tid)
                            true_special_ids.add(tid)
                            skip_ids.add(tid)

            pat_str = str(tc.get("pretokenize_regex") or self.DEFAULT_PAT_STR)
            self._enc = tiktoken.Encoding(
                name="qwen4_native_tiktoken",
                pat_str=pat_str,
                mergeable_ranks=mergeable_ranks,
                special_tokens=specials,
            )
            self.special_tokens = specials
            self._special_id_set = true_special_ids
            self._structural_preserve_ids = structural_ids
            self._skip_on_decode_id_set = skip_ids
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

    @staticmethod
    def _extract_message_text(msg: dict[str, Any]) -> str:
        raw = msg.get("content")
        if isinstance(raw, list):
            chunks = [
                str(item.get("text") or "")
                for item in raw
                if isinstance(item, dict) and item.get("type") in ("text", "input_text")
            ]
            return "\n".join(c for c in chunks if c)
        if raw is None:
            return ""
        return str(raw)

    def _build_chat_segments(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
    ) -> list[tuple[str, str, bool]]:
        """Return tagged chat segments `(text, kind, is_scaffold)` for exact Qwen4 formatting & safe encoding.

        `kind` in `{"system", "msg", "gen_header", "gen_think"}`.
        `is_scaffold=True` tokens are encoded with `allowed_special="all"`; user/assistant
        content segments (`is_scaffold=False`) are encoded with `disallowed_special=()`.
        """
        eff_label, think_on = _normalize_reasoning_effort(reasoning_effort, enable_thinking)
        effort_line = f"Reasoning effort is set to {eff_label}."

        msgs = list(messages)
        segs: list[tuple[str, str, bool]] = []
        has_leading_sys = bool(msgs) and (str(msgs[0].get("role") or "").strip().lower() == "system")

        if has_leading_sys:
            sys_text = self._extract_message_text(msgs[0])
            if "reasoning effort is set to" not in sys_text.lower():
                sys_text = f"{sys_text}\n{effort_line}" if sys_text else effort_line
            segs.append(("<|im_start|>system\n", "system", True))
            if sys_text:
                segs.append((sys_text, "system", False))
            segs.append(("<|im_end|>\n", "system", True))
            start_idx = 1
        else:
            segs.append(("<|im_start|>system\n", "system", True))
            segs.append((effort_line, "system", False))
            segs.append(("<|im_end|>\n", "system", True))
            start_idx = 0

        for msg in msgs[start_idx:]:
            role = str(msg.get("role") or "user").strip() or "user"
            role_low = role.lower()
            content = self._extract_message_text(msg)
            seg_kind = "system" if (role_low == "system" and all(s[1] == "system" for s in segs)) else "msg"

            if role_low == "tool":
                segs.append(("<|im_start|>user\n<tool_response>\n", seg_kind, True))
                if content:
                    segs.append((content, seg_kind, False))
                segs.append(("\n</tool_response><|im_end|>\n", seg_kind, True))
                continue

            segs.append((f"<|im_start|>{role}\n", seg_kind, True))
            if role_low == "assistant":
                reasoning = str(msg.get("reasoning_content") or "")
                if reasoning and "<think>" not in content:
                    segs.append(("<think>", seg_kind, True))
                    segs.append((reasoning, seg_kind, False))
                    segs.append(("</think>", seg_kind, True))
                if content:
                    segs.append((content, seg_kind, False))
                tc_list = msg.get("tool_calls")
                if isinstance(tc_list, list) and tc_list and "<tool_call>" not in content:
                    tc_xml = _format_qwen4_tool_calls_xml(tc_list)
                    if tc_xml:
                        if content:
                            segs.append(("\n", seg_kind, False))
                        segs.append((tc_xml, seg_kind, True))
            else:
                if content:
                    segs.append((content, seg_kind, False))
            segs.append(("<|im_end|>\n", seg_kind, True))

        if add_generation_prompt:
            segs.append(("<|im_start|>assistant\n", "gen_header", True))
            if think_on:
                segs.append(("<think>", "gen_think", True))
            else:
                segs.append(("<think></think>", "gen_think", True))
        return segs

    def format_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
    ) -> str:
        """Render OpenAI/ChatML messages into official Qwen4 native prompt format (tight `<think>` protocol)."""
        segs = self._build_chat_segments(
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        return "".join(text for text, _, _ in segs)

    def encode_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        return_boundaries: bool = False,
    ) -> list[int] | tuple[list[int], list[int]]:
        """Tokenize ChatML messages safely: scaffolding uses `allowed_special="all"`, text uses `disallowed_special=()`.

        When `return_boundaries=True`, also returns exact token-ID checkpoint offsets
        (system/Context-Library end & pre-`<think>` assistant header end) for `HybridPrefixRadixCache`.
        """
        segs = self._build_chat_segments(
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        ids: list[int] = []
        sys_end: int | None = None
        hist_end: int | None = None
        for idx_s, (text, kind, is_scaffold) in enumerate(segs):
            if not text:
                continue
            if self._enc is not None:
                if is_scaffold:
                    toks = [int(i) for i in self._enc.encode(text, allowed_special="all")]
                else:
                    toks = [int(i) for i in self._enc.encode(text, allowed_special=set(), disallowed_special=())]
            else:
                raw = text.encode("utf-8", errors="replace")
                span = max(1, self.vocab_size - 3)
                toks = [3 + (b % span) for b in raw]
            ids.extend(toks)
            next_kind = segs[idx_s + 1][1] if (idx_s + 1) < len(segs) else None
            if kind == "system" and next_kind != "system":
                sys_end = len(ids)
            if kind == "gen_header":
                hist_end = len(ids)

        if not ids:
            ids = [self.bos_token_id]
        if not return_boundaries:
            return ids

        boundaries: list[int] = []
        for pos in (sys_end, hist_end):
            if pos is not None and 1 <= pos < len(ids) and pos not in boundaries:
                boundaries.append(pos)
        return ids, boundaries

    def encode(
        self,
        text: str,
        *,
        allowed_special: Any = "all",
        disallowed_special: Any = (),
    ) -> list[int]:
        if not text:
            return [self.bos_token_id]
        if self._enc is not None:
            ids = [
                int(i)
                for i in self._enc.encode(
                    text,
                    allowed_special=allowed_special,
                    disallowed_special=disallowed_special,
                )
            ]
            return ids or [self.bos_token_id]
        raw = text.encode("utf-8", errors="replace")
        span = max(1, self.vocab_size - 3)
        return [3 + (b % span) for b in raw]

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
        preserve_structural_tokens: bool = True,
    ) -> str:
        if not token_ids:
            return ""
        if self._enc is not None:
            max_tid = int(self._enc.n_vocab)
            if skip_special_tokens:
                skip_set = self._skip_on_decode_id_set if preserve_structural_tokens else self._special_id_set
                clean = [
                    int(i)
                    for i in token_ids
                    if 0 <= int(i) < max_tid and int(i) not in skip_set
                ]
            else:
                clean = [int(i) for i in token_ids if 0 <= int(i) < max_tid]
            return str(self._enc.decode(clean, errors="replace")) if clean else ""
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,-!?\n"
        return "".join(alphabet[int(t) % len(alphabet)] for t in token_ids)

    def create_stream_decoder(
        self,
        *,
        skip_special_tokens: bool = True,
        preserve_structural_tokens: bool = True,
    ) -> "_Qwen4IncrementalStreamDecoder":
        """Return an O(1)-per-token UTF-8-safe incremental stream decoder matching `.decode(...)` bit-for-bit."""
        skip_set = (
            (self._skip_on_decode_id_set if preserve_structural_tokens else self._special_id_set)
            if skip_special_tokens
            else frozenset()
        )
        return _Qwen4IncrementalStreamDecoder(
            self._enc,
            skip_set=skip_set,
            max_tid=(int(self._enc.n_vocab) if self._enc is not None else self.vocab_size),
        )


class _Qwen4IncrementalStreamDecoder:
    """O(1)-per-token UTF-8 incremental decoder eliminating O(N^2) full-sequence re-decodes during streaming."""

    __slots__ = ("_enc", "_skip_set", "_max_tid", "_utf8_dec")

    def __init__(self, enc: Any, *, skip_set: set[int] | frozenset[int], max_tid: int) -> None:
        self._enc = enc
        self._skip_set = skip_set
        self._max_tid = int(max_tid)
        self._utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace") if enc is not None else None

    def push(self, token_id: int) -> str:
        tid = int(token_id)
        if self._enc is not None:
            if tid < 0 or tid >= self._max_tid or tid in self._skip_set:
                return ""
            raw_bytes = self._enc.decode_single_token_bytes(tid)
            return str(self._utf8_dec.decode(raw_bytes, final=False))
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,-!?\n"
        return alphabet[tid % len(alphabet)]

    def finish(self) -> str:
        if self._utf8_dec is not None:
            return str(self._utf8_dec.decode(b"", final=True))
        return ""


# =============================================================================
# Lazy `nn.Module` Subclasses (`Qwen4CompressedE8Experts`, `Qwen4CompressedPLEModule`)
# =============================================================================

@dataclass
class _ColdBatchedPool:
    """Contiguous GPU slab & stacked metadata enabling 1-launch batched multi-expert Cold E8-1.6bit / E8-2bit GEMV."""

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
    num_bytes: int          # number of elements per slot (bytes for e8_1p6bit, u16 elems for e8_2bit)
    max_slots: int
    device: Any
    e8_mode: str = "e8_1p6bit"
    shifts_cpu: tuple[float, ...] = ()
    pool_u8: Any = None     # lazily grown (allocated_slots, num_bytes) uint8 (e8_1p6bit) or uint16/int16 (e8_2bit)
    lru_slots: OrderedDict[int, int] = field(default_factory=OrderedDict)
    next_free_slot: int = 0
    # Zero-copy stacked GPU tANS tables enabling 1-launch batched multi-expert decode into `pool_u8`!
    tans_all_tables: Any = None          # (N_cold, TABLE_SIZE) int32
    tans_all_bitstreams: Any = None      # (TOTAL_WORDS + 2,) int32
    tans_bs_word_offs: Any = None        # (N_cold,) int64
    tans_all_init_states: Any = None     # (N_cold, num_chunks, 32) int32
    tans_all_lane_bit_offs: Any = None   # (N_cold, num_chunks, 32) int64
    tans_all_lane_sym_counts: Any = None # (N_cold, num_chunks, 32) int32
    tans_all_chunk_out_offs: Any = None  # (N_cold, num_chunks) int64
    tans_table_size: int = 0
    tans_num_chunks: int = 0
    tans_max_steps: int = 0
    batched_tans_ready: bool = False

    def clear(self) -> None:
        if not self.tans_streams:
            return
        self.lru_slots.clear()
        self.pool_u8 = None
        self.next_free_slot = 0


@dataclass
class _PackedPLEE82BitShard:
    """HQ CPU-RAM PLE shard (`ple_e8_2bit`, `~2.125 bpw`, `cos >= 0.94`, `0 B` VRAM, O(1) direct row slice!)."""

    num_rows: int
    dim: int
    padded_dim: int
    codes_u16: Any          # (num_rows, padded_dim // 8) uint16 or int16 view on CPU RAM
    row_scales_fp16: Any    # (num_rows,) float16 on CPU RAM
    mean_bf16: Any          # (dim,) bfloat16 on CPU RAM
    signs_i8: Any = None    # optional (padded_dim,) int8 FWHT sign vector
    use_hadamard: bool = False
    fwht_block_size: int = 8
    hadamard_seed: int = 0
    shift_val: float = 0.25

    @property
    def total_bytes(self) -> int:
        tot = (
            int(self.codes_u16.numel() * self.codes_u16.element_size())
            + int(self.row_scales_fp16.numel() * self.row_scales_fp16.element_size())
            + int(self.mean_bf16.numel() * self.mean_bf16.element_size())
        )
        if self.signs_i8 is not None:
            tot += int(self.signs_i8.numel() * self.signs_i8.element_size())
        return tot


@dataclass
class _Qwen4PrefixCacheExtras:
    """Checksum-verified Qwen4 extra cache states (PLE `state_idx>=1` + QSA `DynamicCompressedLayer` indexer)."""

    prefix_len: int
    extra_conv_states: dict[tuple[int, int], tuple[Any, int]]   # (layer_idx, state_idx) -> (cpu_tensor, kernel_size)
    compressed_states: dict[int, dict[str, Any]]                # layer_idx -> {name: cpu_tensor}
    compression_tails: dict[int, dict[str, Any]]                # layer_idx -> {name: cpu_tensor}
    checksum: str = ""

    def compute_checksum(self) -> str:
        torch = _get_torch()
        h = hashlib.sha256()
        h.update(f"q4extras|len={self.prefix_len}|".encode("utf-8"))

        def _upd(lbl: str, ten: Any) -> None:
            ct = ten.detach().to("cpu").contiguous()
            h.update(f"{lbl}:{tuple(int(x) for x in ct.shape)}:{ct.dtype}:".encode("utf-8"))
            if ct.numel() > 0:
                bv = ct.view(torch.uint8).reshape(-1)
                h.update(bytes(bv.tolist()) if bv.numel() <= 4096 else bv.numpy().tobytes())

        for (l_idx, s_idx) in sorted(self.extra_conv_states.keys()):
            ten, ksz = self.extra_conv_states[(l_idx, s_idx)]
            h.update(f"ksz={ksz}|".encode("utf-8"))
            _upd(f"ec_{l_idx}_{s_idx}", ten)
        for l_idx in sorted(self.compressed_states.keys()):
            for name in sorted(self.compressed_states[l_idx].keys()):
                _upd(f"cs_{l_idx}_{name}", self.compressed_states[l_idx][name])
        for l_idx in sorted(self.compression_tails.keys()):
            for name in sorted(self.compression_tails[l_idx].keys()):
                _upd(f"ct_{l_idx}_{name}", self.compression_tails[l_idx][name])
        return h.hexdigest()

    def verify(self, expected_len: int) -> bool:
        torch = _get_torch()
        if int(self.prefix_len) != int(expected_len):
            return False
        try:
            for (_, _), (ten, _) in self.extra_conv_states.items():
                if ten.is_floating_point() and ten.numel() > 0 and not bool(torch.isfinite(ten).all().item()):
                    return False
            for d_map in (self.compressed_states, self.compression_tails):
                for inner in d_map.values():
                    for ten in inner.values():
                        if ten.is_floating_point() and ten.numel() > 0 and not bool(torch.isfinite(ten).all().item()):
                            return False
            return self.compute_checksum() == self.checksum
        except Exception:
            return False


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
    shifts_cpu: tuple[float, ...] = ()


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


@dataclass
class _BatchedE8DownPack:
    """Static-shape stacked E8 `down_proj` table enabling `sync_calls == 0` Zero-Sync uniform tier decode."""

    mode: str                          # "e8_2bit" | "e8_1p6bit" | "e8_1bit"
    num_experts: int
    out_features: int
    in_features: int
    padded_in_features: int
    b_per_row: int
    fwht_block_size: int
    use_hadamard: bool
    codes: Any                         # (N_exp, num_bytes) u8 | (N_exp, M, b_per_row) u16/u8
    row_scales: Any                    # (N_exp, M) float32
    eff_signs: Any                     # (N_exp, N_pad) float32
    shift_val: float = 0.25
    cubic_gamma: float = 0.0
    shell_radii: tuple[float, float, float] | None = None
    # Optional per-expert SVD tower (Warm tier)
    u_tower: Any = None                # (N_exp, M, R) float32
    v_tower: Any = None                # (N_exp, R, N) float32
    # Optional shared-basis Cold MoE (Cold tier)
    w_mean: Any = None                 # (M, N) compute_dtype/float32
    u_shared: Any = None               # (M, R_s) compute_dtype/float32
    v_shared: Any = None               # (N, R_s) compute_dtype/float32
    cores: Any = None                  # (N_exp, R_s) or (N_exp, R_s, R_s) float32
    core_mode: str = "diagonal"


@dataclass
class _ColdFusedGateUpMeta:
    """Lightweight Cold tier fused `Gate+Up+SiLU` metadata (zero eagerly decoded tANS code buffers!)."""

    kind: str                          # "tans_e8" | "e8_group"
    mode: str                          # "e8_1p6bit" | "e8_2bit" | "e8_1bit"
    core_mode: str                     # "diagonal" | "tucker"
    eid_to_cidx: dict[int, int]
    cidx_to_eid: list[int]
    out_features: int
    in_features: int
    padded_in_features: int
    b_per_row: int
    fwht_block_size: int
    use_hadamard: bool
    shared_fwht: bool
    shift_scalar_gate: float
    shift_scalar_up: float
    cubic_gamma: float
    shell_radii: tuple[float, float, float] | None
    gate_row_scales: Any               # (N_cold, M) float32
    up_row_scales: Any                 # (N_cold, M) float32
    gate_eff_signs: Any                # (N_cold, N_pad) float32
    up_eff_signs: Any                  # (N_cold, N_pad) float32
    gate_shifts: Any                   # (N_cold,) float32
    up_shifts: Any                     # (N_cold,) float32
    cores_gate: Any                    # (N_cold, R) or (N_cold, R, R) float32
    cores_up: Any                      # (N_cold, R) or (N_cold, R, R) float32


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
    from .e8_lattice_compressor import (
        PackedE8Weight,
        _blocked_fwht,
        _choose_fwht_block_and_pad,
        _fwht_sign_vector,
        _unpack_u16_to_u2_8,
        _voronoi_decode_e8,
    )
    from .fp4_blackwell_tcgen05_kernels import triton_fused_tans_e8_gemv
    from .live_e8_cuda_graph_speculative_decoder import (
        FusedE8GateUpPack,
        SUPPORTED_E8_FUSED_MODES,
        ZeroSyncMoERouterDispatch,
        _blocked_fwht_batched_device,
        _decode_e8_codes_batched_device,
        _get_base3_lut_gpu,
        triton_fused_batched_e8_gate_up_silu,
    )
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
            use_fused_gate_up_silu: bool = True,
            use_zero_sync_dispatch: bool = True,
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
            self.use_fused_gate_up_silu: bool = bool(use_fused_gate_up_silu)
            self.use_zero_sync_dispatch: bool = bool(use_zero_sync_dispatch)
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

            # Wave 24B: Wave 23A Fused Gate+Up+SiLU & Zero-Sync MoE Router Dispatch state
            self._zero_sync_dispatcher: Any = None
            self._uniform_zero_sync_tier: str | None = None
            self._warm_fused_pack: Any = None
            self._warm_fused_eid_to_cidx: dict[int, int] = {}
            self._warm_down_pack: _BatchedE8DownPack | None = None
            self._warm_batched_shared_fwht: bool = False
            self._cold_fused_meta: _ColdFusedGateUpMeta | None = None
            self._cold_batched_shared_fwht: bool = False
            self._cold_all_cached_ready: bool = False
            self._cold_zero_sync_gate_up_pack: Any = None
            self._cold_zero_sync_down_pack: _BatchedE8DownPack | None = None
            self._cold_zero_sync_eids: list[int] = []
            self._warm_identical_cidx: bool = False
            self._cold_identical_cidx: bool = False

            if self._use_fast_native_triton:
                self._init_fast_triton_tables(dev)

            self.dispatch_stats: dict[str, int] = {
                "hero_nvfp4_svd": 0,
                "warm_e8": 0,
                "warm_nvfp4_svd": 0,
                "cold_tans_e8_gpu_decode": 0,
                "cold_tans_batched_launches": 0,
                "cold_tans_e8_cache_hit": 0,
                "cold_tans_e8_fused": 0,
                "cold_e8_group": 0,
                "cold_e8_bank": 0,
                "cold_fallback": 0,
                "total_expert_calls": 0,
                "fused_gate_up_silu_calls": 0,
                "fused_gate_up_silu_experts": 0,
                "zero_sync_dispatch_calls": 0,
                "gate_up_fwht_calls": 0,
                "fwht_calls": 0,
                "fwht_calls_saved": 0,
                "fwht_kernel_launches": 0,
                "prefill_batched_e8_gemm": 0,
                "prefill_batched_hero_gemm": 0,
                "prefill_triton_batched_warm_pairs": 0,
                "prefill_triton_batched_cold_pairs": 0,
                "prefill_triton_dequant_gemm": 0,
            }

            if self.use_fused_gate_up_silu or self.use_zero_sync_dispatch:
                self._init_wave23a_fast_paths(dev)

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

            # Precompute Cold E8-1.6bit & E8-2bit (`--iq-hq`, both `tans_e8` & `e8_group`) direct-launch descriptors
            for grp in (self.cold_e8_up, self.cold_e8_gate, self.cold_e8_down):
                if not isinstance(grp, _ColdGroupPrepared):
                    continue
                if grp.kind not in ("tans_e8", "e8_group") or grp.core_mode != "diagonal":
                    continue
                u_c = grp.u_shared_bf16.contiguous()
                r_rank = int(u_c.shape[1])
                block_r = 1 << max(4, (r_rank - 1).bit_length())
                cold_modes_seen: set[str] = set()
                for eid, pe in grp.experts.items():
                    if grp.kind == "tans_e8":
                        tans_pkg: PackedTANSE8Weight = pe.residual_tans_e8
                        if tans_pkg.dual_tans is not None:
                            continue
                        e8_t = tans_pkg.e8_template
                        src_payload = tans_pkg.tans_stream
                    else:
                        e8_t = pe.residual_e8
                        if getattr(e8_t, "dual_pkg", None) is not None:
                            continue
                        src_payload = e8_t.packed_codes
                    mode_s = str(e8_t.mode)
                    if (
                        mode_s not in ("e8_1p6bit", "e8_2bit")
                        or (grp.kind == "e8_group" and mode_s != "e8_2bit")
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
                    cold_modes_seen.add(mode_s)
                    grp.fast_meta[eid] = (
                        src_payload, rscales_c, eff_signs, core_f32, u_c,
                        m, n_pad, b_per_row, r_rank, float(e8_t.shift_val),
                        blk, n_blks, log2_b, inv_sqrt_b, block_m, block_r,
                        (m + block_m - 1) // block_m,
                    )

                # Build 1-launch batched multi-expert Cold pool when all fast_meta experts are uniform!
                pool_mode = next(iter(cold_modes_seen)) if len(cold_modes_seen) == 1 else None
                req_k = "batched_e8_1p6bit_gemv" if pool_mode == "e8_1p6bit" else "batched_cold_e8_2bit_gemv"
                can_pool_slots = (grp.kind == "e8_group") or (self.cold_decode_cache_slots > 0)
                if (
                    pool_mode in ("e8_1p6bit", "e8_2bit")
                    and len(grp.fast_meta) >= 1
                    and can_pool_slots
                    and "batched_blocked_fwht" in self._fast_kernels
                    and req_k in self._fast_kernels
                ):
                    eids_sorted = sorted(grp.fast_meta.keys())
                    m0 = grp.fast_meta[eids_sorted[0]]
                    slot_elems0 = int(m0[0].num_symbols) if (grp.kind == "tans_e8" and pool_mode == "e8_1p6bit") else int(m0[5] * m0[7])
                    geom0 = (m0[5], m0[6], m0[7], m0[8], m0[10], m0[14], m0[15], slot_elems0)
                    uniform = all(
                        (
                            grp.fast_meta[e][5],
                            grp.fast_meta[e][6],
                            grp.fast_meta[e][7],
                            grp.fast_meta[e][8],
                            grp.fast_meta[e][10],
                            grp.fast_meta[e][14],
                            grp.fast_meta[e][15],
                            int(grp.fast_meta[e][0].num_symbols) if (grp.kind == "tans_e8" and pool_mode == "e8_1p6bit") else int(grp.fast_meta[e][5] * grp.fast_meta[e][7]),
                        )
                        == geom0
                        for e in eids_sorted
                    )
                    if uniform:
                        eid_to_ci = {e: i for i, e in enumerate(eids_sorted)}
                        eff_tbl = torch.stack([grp.fast_meta[e][2] for e in eids_sorted], dim=0).contiguous()
                        rsc_tbl = torch.stack([grp.fast_meta[e][1] for e in eids_sorted], dim=0).contiguous()
                        cor_tbl = torch.stack([grp.fast_meta[e][3] for e in eids_sorted], dim=0).contiguous()
                        shf_cpu = tuple(float(grp.fast_meta[e][9]) for e in eids_sorted)
                        shf_tbl = torch.tensor(shf_cpu, dtype=torch.float32, device=dev)
                        if grp.kind == "e8_group":
                            # Direct GPU-resident E8-2bit slab: zero tANS decode & zero duplicate memory!
                            static_slab = torch.stack(
                                [
                                    (grp.fast_meta[e][0].view(torch.int16) if grp.fast_meta[e][0].dtype == torch.uint16 else grp.fast_meta[e][0])
                                    .reshape(-1)
                                    .to(device=dev)
                                    for e in eids_sorted
                                ],
                                dim=0,
                            ).contiguous()
                            lru_pre = OrderedDict((e, i) for i, e in enumerate(eids_sorted))
                            grp.batched_pool = _ColdBatchedPool(
                                eid_to_cidx=eid_to_ci,
                                tans_streams={},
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
                                num_bytes=slot_elems0,
                                max_slots=len(eids_sorted),
                                device=dev,
                                e8_mode="e8_2bit",
                                shifts_cpu=shf_cpu,
                                pool_u8=static_slab,
                                lru_slots=lru_pre,
                                next_free_slot=len(eids_sorted),
                            )
                        else:
                            tstreams = {e: grp.fast_meta[e][0] for e in eids_sorted}
                            cap_per_proj = min(len(eids_sorted), max(1, (self.cold_decode_cache_slots + 2) // 3))
                            # Pack all per-expert GPU tANS streams into zero-copy stacked tables (0 B extra VRAM!)
                            # enabling 1-launch batched multi-expert tANS decode directly into `pool_u8`!
                            t_all_tbl = t_all_bs = t_bs_offs = t_all_init = t_all_boffs = t_all_cnts = t_all_coffs = None
                            t_tbl_sz = t_n_chunks = t_max_st = 0
                            t_batched_ok = False
                            if "batched_tans_decode_to_pool" in self._fast_kernels and len(eids_sorted) >= 1:
                                st0 = tstreams[eids_sorted[0]]
                                tbl_sz0 = int(st0.decode_table_i32.numel())
                                n_ch0 = int(st0.num_chunks)
                                can_stack_tans = (
                                    int(st0.num_lanes) == 32
                                    and tbl_sz0 > 0
                                    and (tbl_sz0 & (tbl_sz0 - 1)) == 0
                                    and n_ch0 >= 1
                                    and all(
                                        int(tstreams[e].num_lanes) == 32
                                        and int(tstreams[e].num_chunks) == n_ch0
                                        and int(tstreams[e].decode_table_i32.numel()) == tbl_sz0
                                        and tstreams[e].bitstream_i32.device == dev
                                        for e in eids_sorted
                                    )
                                )
                                if can_stack_tans:
                                    t_all_tbl = torch.stack(
                                        [tstreams[e].decode_table_i32.to(device=dev, dtype=torch.int32) for e in eids_sorted],
                                        dim=0,
                                    ).contiguous()
                                    bs_list: list[Any] = []
                                    bs_offs_list: list[int] = []
                                    bs_lens_list: list[int] = []
                                    cur_w = 0
                                    for e in eids_sorted:
                                        bs_t = tstreams[e].bitstream_i32.to(device=dev, dtype=torch.int32).reshape(-1)
                                        bs_offs_list.append(cur_w)
                                        bs_lens_list.append(int(bs_t.numel()))
                                        bs_list.append(bs_t)
                                        cur_w += int(bs_t.numel())
                                    bs_list.append(torch.zeros((2,), dtype=torch.int32, device=dev))
                                    t_all_bs = torch.cat(bs_list, dim=0).contiguous()
                                    t_bs_offs = torch.tensor(bs_offs_list, dtype=torch.int64, device=dev)
                                    t_all_init = torch.stack(
                                        [tstreams[e].init_states_i32.to(device=dev, dtype=torch.int32) for e in eids_sorted],
                                        dim=0,
                                    ).contiguous()
                                    t_all_boffs = torch.stack(
                                        [tstreams[e].lane_bit_offs_i64.to(device=dev, dtype=torch.int64) for e in eids_sorted],
                                        dim=0,
                                    ).contiguous()
                                    t_all_cnts = torch.stack(
                                        [tstreams[e].lane_sym_counts_i32.to(device=dev, dtype=torch.int32) for e in eids_sorted],
                                        dim=0,
                                    ).contiguous()
                                    t_all_coffs = torch.stack(
                                        [tstreams[e].chunk_out_offs_i64.to(device=dev, dtype=torch.int64) for e in eids_sorted],
                                        dim=0,
                                    ).contiguous()
                                    t_tbl_sz = tbl_sz0
                                    t_n_chunks = n_ch0
                                    t_max_st = max(int(tstreams[e].max_steps_per_chunk) for e in eids_sorted)
                                    # Point per-expert stream fields to zero-copy slice views -> 0 B extra GPU VRAM!
                                    for i, e in enumerate(eids_sorted):
                                        st_e = tstreams[e]
                                        w0 = bs_offs_list[i]
                                        st_e.decode_table_i32 = t_all_tbl[i]
                                        st_e.bitstream_i32 = t_all_bs[w0 : w0 + bs_lens_list[i]]
                                        st_e.init_states_i32 = t_all_init[i]
                                        st_e.lane_bit_offs_i64 = t_all_boffs[i]
                                        st_e.lane_sym_counts_i32 = t_all_cnts[i]
                                        st_e.chunk_out_offs_i64 = t_all_coffs[i]
                                    t_batched_ok = True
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
                                num_bytes=slot_elems0,
                                max_slots=cap_per_proj,
                                device=dev,
                                e8_mode=pool_mode,
                                shifts_cpu=shf_cpu,
                                tans_all_tables=t_all_tbl,
                                tans_all_bitstreams=t_all_bs,
                                tans_bs_word_offs=t_bs_offs,
                                tans_all_init_states=t_all_init,
                                tans_all_lane_bit_offs=t_all_boffs,
                                tans_all_lane_sym_counts=t_all_cnts,
                                tans_all_chunk_out_offs=t_all_coffs,
                                tans_table_size=t_tbl_sz,
                                tans_num_chunks=t_n_chunks,
                                tans_max_steps=t_max_st,
                                batched_tans_ready=t_batched_ok,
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
                    if len(w_eids) < 1:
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
                    shf_cpu_w = tuple(float(self._warm_fast[(tag, e)][10]) for e in w_eids)
                    shf_tbl = torch.tensor(shf_cpu_w, dtype=torch.float32, device=dev)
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
                        shifts_cpu=shf_cpu_w,
                    )

            wb_up = self._warm_batched.get("up")
            wb_gt = self._warm_batched.get("gate")
            wb_dn = self._warm_batched.get("down")
            self._warm_identical_cidx = bool(
                wb_up is not None
                and wb_gt is not None
                and wb_dn is not None
                and wb_up.eid_to_cidx == wb_gt.eid_to_cidx
                and wb_up.eid_to_cidx == wb_dn.eid_to_cidx
            )
            cp_up = self.cold_e8_up.batched_pool if isinstance(self.cold_e8_up, _ColdGroupPrepared) else None
            cp_gt = self.cold_e8_gate.batched_pool if isinstance(self.cold_e8_gate, _ColdGroupPrepared) else None
            cp_dn = self.cold_e8_down.batched_pool if isinstance(self.cold_e8_down, _ColdGroupPrepared) else None
            self._cold_identical_cidx = bool(
                cp_up is not None
                and cp_gt is not None
                and cp_dn is not None
                and cp_up.eid_to_cidx == cp_gt.eid_to_cidx
                and cp_up.eid_to_cidx == cp_dn.eid_to_cidx
            )

        @staticmethod
        def _is_e8_fusable_pkg(pkg: Any) -> bool:
            return (
                isinstance(pkg, PackedE8Weight)
                and str(pkg.mode) in SUPPORTED_E8_FUSED_MODES
                and getattr(pkg, "dual_pkg", None) is None
                and getattr(pkg, "so8_rot_q", None) is None
                and getattr(pkg, "spin8_u_left_fp8", None) is None
                and getattr(pkg, "block_nz_mask_u8", None) is None
            )

        def _build_batched_down_pack_from_e8(
            self,
            pkgs: Sequence[PackedE8Weight],
            dev: Any,
        ) -> _BatchedE8DownPack | None:
            if not pkgs:
                return None
            p0 = pkgs[0]
            if not self._is_e8_fusable_pkg(p0):
                return None
            mode = str(p0.mode)
            m, n_in = int(p0.orig_shape[0]), int(p0.orig_shape[1])
            n_pad = int(p0.padded_in_features)
            blk = int(p0.fwht_block_size)
            use_had = bool(p0.use_hadamard)
            b_per_row = n_pad // 8
            shift_v = float(p0.shift_val)
            gamma_v = float(getattr(p0, "cubic_gamma", 0.0) or 0.0)
            radii_v = getattr(p0, "shell_radii", None)
            has_tower = p0.u_tower_bf16 is not None and p0.v_tower_bf16 is not None
            r_rank = int(p0.u_tower_bf16.shape[1]) if has_tower else 0

            codes_l, rs_l, eff_l, u_l, v_l = [], [], [], [], []
            for p in pkgs:
                if not self._is_e8_fusable_pkg(p):
                    return None
                p_has_t = p.u_tower_bf16 is not None and p.v_tower_bf16 is not None
                if (
                    str(p.mode) != mode
                    or tuple(p.orig_shape) != (m, n_in)
                    or int(p.padded_in_features) != n_pad
                    or int(p.fwht_block_size) != blk
                    or bool(p.use_hadamard) != use_had
                    or float(p.shift_val) != shift_v
                    or float(getattr(p, "cubic_gamma", 0.0) or 0.0) != gamma_v
                    or getattr(p, "shell_radii", None) != radii_v
                    or p_has_t != has_tower
                    or (has_tower and int(p.u_tower_bf16.shape[1]) != r_rank)
                ):
                    return None
                if mode == "e8_1p6bit":
                    codes_l.append(p.packed_codes.detach().to(device=dev, dtype=torch.uint8).reshape(-1))
                elif mode == "e8_2bit":
                    codes_l.append(p.packed_codes.detach().to(device=dev).reshape(m, b_per_row))
                else:
                    codes_l.append(p.packed_codes.detach().to(device=dev, dtype=torch.uint8).reshape(m, b_per_row))
                rs_l.append(p.row_scales.detach().to(device=dev, dtype=torch.float32).reshape(m))
                eff_l.append(FusedE8GateUpPack._build_eff_signs(p, dev))
                if has_tower:
                    u_l.append(p.u_tower_bf16.detach().to(device=dev, dtype=torch.float32))
                    v_l.append(p.v_tower_bf16.detach().to(device=dev, dtype=torch.float32))

            return _BatchedE8DownPack(
                mode=mode,
                num_experts=len(pkgs),
                out_features=m,
                in_features=n_in,
                padded_in_features=n_pad,
                b_per_row=b_per_row,
                fwht_block_size=blk,
                use_hadamard=use_had,
                codes=torch.stack(codes_l, dim=0).contiguous(),
                row_scales=torch.stack(rs_l, dim=0).contiguous(),
                eff_signs=torch.stack(eff_l, dim=0).contiguous(),
                shift_val=shift_v,
                cubic_gamma=gamma_v,
                shell_radii=radii_v,
                u_tower=torch.stack(u_l, dim=0).contiguous() if has_tower else None,
                v_tower=torch.stack(v_l, dim=0).contiguous() if has_tower else None,
            )

        def _init_wave23a_fast_paths(self, dev: Any) -> None:
            """Initialize Wave 23A Fused `Gate+Up+SiLU` packs & `ZeroSyncMoERouterDispatch` tables."""
            can_fuse_silu = bool(self.use_fused_gate_up_silu and self.hidden_act == "silu")

            # 1. Warm tier fused `Gate+Up+SiLU` (both CUDA native Triton & CPU/general FusedE8GateUpPack)
            if can_fuse_silu:
                wb_gt = self._warm_batched.get("gate")
                wb_up = self._warm_batched.get("up")
                if wb_gt is not None and wb_up is not None and wb_gt.eid_to_cidx == wb_up.eid_to_cidx:
                    self._warm_batched_shared_fwht = bool(torch.equal(wb_gt.eff_signs_tbl, wb_up.eff_signs_tbl))

                warm_common = sorted(e for e in self.warm_up.keys() if e in self.warm_gate)
                if warm_common:
                    g0 = self.warm_gate[warm_common[0]]
                    u0 = self.warm_up[warm_common[0]]
                    if self._is_e8_fusable_pkg(g0) and self._is_e8_fusable_pkg(u0) and str(g0.mode) == str(u0.mode):
                        g_has_t = g0.u_tower_bf16 is not None and g0.v_tower_bf16 is not None
                        u_has_t = u0.u_tower_bf16 is not None and u0.v_tower_bf16 is not None
                        g_rank = int(g0.u_tower_bf16.shape[1]) if g_has_t else 0
                        u_rank = int(u0.u_tower_bf16.shape[1]) if u_has_t else 0
                        geom0 = (
                            str(g0.mode),
                            tuple(g0.orig_shape),
                            int(g0.padded_in_features),
                            int(g0.fwht_block_size),
                            bool(g0.use_hadamard),
                            float(g0.shift_val),
                            float(u0.shift_val),
                            float(getattr(g0, "cubic_gamma", 0.0) or 0.0),
                            getattr(g0, "shell_radii", None),
                            g_has_t,
                            u_has_t,
                            g_rank,
                            u_rank,
                        )
                        elig_eids: list[int] = []
                        g_pkgs: list[Any] = []
                        u_pkgs: list[Any] = []
                        for e in warm_common:
                            gp = self.warm_gate[e]
                            up = self.warm_up[e]
                            if not (self._is_e8_fusable_pkg(gp) and self._is_e8_fusable_pkg(up)):
                                continue
                            gt_ok = gp.u_tower_bf16 is not None and gp.v_tower_bf16 is not None
                            ut_ok = up.u_tower_bf16 is not None and up.v_tower_bf16 is not None
                            if gt_ok != ut_ok:
                                continue
                            if (
                                str(gp.mode),
                                tuple(gp.orig_shape),
                                int(gp.padded_in_features),
                                int(gp.fwht_block_size),
                                bool(gp.use_hadamard),
                                float(gp.shift_val),
                                float(up.shift_val),
                                float(getattr(gp, "cubic_gamma", 0.0) or 0.0),
                                getattr(gp, "shell_radii", None),
                                gt_ok,
                                ut_ok,
                                int(gp.u_tower_bf16.shape[1]) if gt_ok else 0,
                                int(up.u_tower_bf16.shape[1]) if ut_ok else 0,
                            ) != geom0:
                                continue
                            if (
                                tuple(up.orig_shape) != tuple(gp.orig_shape)
                                or int(up.padded_in_features) != int(gp.padded_in_features)
                                or int(up.fwht_block_size) != int(gp.fwht_block_size)
                                or bool(up.use_hadamard) != bool(gp.use_hadamard)
                                or float(getattr(up, "cubic_gamma", 0.0) or 0.0) != geom0[7]
                                or getattr(up, "shell_radii", None) != geom0[8]
                            ):
                                continue
                            elig_eids.append(e)
                            g_pkgs.append(gp)
                            u_pkgs.append(up)

                        if elig_eids:
                            # Build FusedE8GateUpPack on CPU or when native Triton batched warm doesn't cover all
                            if not (
                                self._use_fast_native_triton
                                and wb_gt is not None
                                and wb_up is not None
                                and set(elig_eids).issubset(wb_gt.eid_to_cidx.keys())
                                and set(elig_eids).issubset(wb_up.eid_to_cidx.keys())
                            ):
                                pack = FusedE8GateUpPack.from_e8_weights(g_pkgs, u_pkgs, device=dev)
                                self._warm_fused_pack = pack
                                self._warm_fused_eid_to_cidx = {e: i for i, e in enumerate(elig_eids)}

                # 2. Cold tier fused `Gate+Up+SiLU` metadata (zero eagerly decoded tANS bytes!)
                if (
                    isinstance(self.cold_e8_gate, _ColdGroupPrepared)
                    and isinstance(self.cold_e8_up, _ColdGroupPrepared)
                    and self.cold_e8_gate.kind == self.cold_e8_up.kind
                    and self.cold_e8_gate.e8_mode == self.cold_e8_up.e8_mode
                    and self.cold_e8_gate.core_mode == self.cold_e8_up.core_mode
                    and self.cold_e8_gate.shape == self.cold_e8_up.shape
                    and str(self.cold_e8_gate.e8_mode) in SUPPORTED_E8_FUSED_MODES
                ):
                    g_grp = self.cold_e8_gate
                    u_grp = self.cold_e8_up
                    if g_grp.batched_pool is not None and u_grp.batched_pool is not None:
                        if g_grp.batched_pool.eid_to_cidx == u_grp.batched_pool.eid_to_cidx:
                            self._cold_batched_shared_fwht = bool(
                                torch.equal(g_grp.batched_pool.eff_signs_tbl, u_grp.batched_pool.eff_signs_tbl)
                            )
                    cold_common = sorted(e for e in u_grp.experts.keys() if e in g_grp.experts)
                    elig_c: list[int] = []
                    g_rs_l, u_rs_l, g_eff_l, u_eff_l = [], [], [], []
                    g_sh_l, u_sh_l, cg_l, cu_l = [], [], [], []
                    c_geom0 = None
                    for e in cold_common:
                        pe_g = g_grp.experts[e]
                        pe_u = u_grp.experts[e]
                        if g_grp.kind == "tans_e8":
                            if pe_g.residual_tans_e8.dual_tans is not None or pe_u.residual_tans_e8.dual_tans is not None:
                                continue
                            tpl_g = pe_g.residual_tans_e8.e8_template
                            tpl_u = pe_u.residual_tans_e8.e8_template
                        else:
                            tpl_g = pe_g.residual_e8
                            tpl_u = pe_u.residual_e8
                        if not (self._is_e8_fusable_pkg(tpl_g) and self._is_e8_fusable_pkg(tpl_u)):
                            continue
                        if tpl_g.u_tower_bf16 is not None or tpl_u.u_tower_bf16 is not None:
                            continue
                        if (
                            str(tpl_g.mode) != str(tpl_u.mode)
                            or tuple(tpl_g.orig_shape) != tuple(tpl_u.orig_shape)
                            or int(tpl_g.padded_in_features) != int(tpl_u.padded_in_features)
                            or int(tpl_g.fwht_block_size) != int(tpl_u.fwht_block_size)
                            or bool(tpl_g.use_hadamard) != bool(tpl_u.use_hadamard)
                            or float(getattr(tpl_g, "cubic_gamma", 0.0) or 0.0)
                            != float(getattr(tpl_u, "cubic_gamma", 0.0) or 0.0)
                            or getattr(tpl_g, "shell_radii", None) != getattr(tpl_u, "shell_radii", None)
                        ):
                            continue
                        cg_item = (
                            str(tpl_g.mode),
                            tuple(tpl_g.orig_shape),
                            int(tpl_g.padded_in_features),
                            int(tpl_g.fwht_block_size),
                            bool(tpl_g.use_hadamard),
                            float(tpl_g.shift_val),
                            float(tpl_u.shift_val),
                            float(getattr(tpl_g, "cubic_gamma", 0.0) or 0.0),
                            getattr(tpl_g, "shell_radii", None),
                        )
                        if c_geom0 is None:
                            c_geom0 = cg_item
                        elif cg_item != c_geom0:
                            continue
                        elig_c.append(e)
                        m_r = int(tpl_g.orig_shape[0])
                        g_rs_l.append(tpl_g.row_scales.detach().to(device=dev, dtype=torch.float32).reshape(m_r))
                        u_rs_l.append(tpl_u.row_scales.detach().to(device=dev, dtype=torch.float32).reshape(m_r))
                        g_eff_l.append(FusedE8GateUpPack._build_eff_signs(tpl_g, dev))
                        u_eff_l.append(FusedE8GateUpPack._build_eff_signs(tpl_u, dev))
                        g_sh_l.append(float(tpl_g.shift_val))
                        u_sh_l.append(float(tpl_u.shift_val))
                        cg_l.append(pe_g.core_bf16.detach().to(device=dev, dtype=torch.float32))
                        cu_l.append(pe_u.core_bf16.detach().to(device=dev, dtype=torch.float32))

                    if elig_c and c_geom0 is not None:
                        g_eff_t = torch.stack(g_eff_l, dim=0).contiguous()
                        u_eff_t = torch.stack(u_eff_l, dim=0).contiguous()
                        m_out, n_in = c_geom0[1]
                        n_pad = c_geom0[2]
                        self._cold_fused_meta = _ColdFusedGateUpMeta(
                            kind=g_grp.kind,
                            mode=c_geom0[0],
                            core_mode=g_grp.core_mode,
                            eid_to_cidx={e: i for i, e in enumerate(elig_c)},
                            cidx_to_eid=elig_c,
                            out_features=m_out,
                            in_features=n_in,
                            padded_in_features=n_pad,
                            b_per_row=n_pad // 8,
                            fwht_block_size=c_geom0[3],
                            use_hadamard=c_geom0[4],
                            shared_fwht=bool(torch.equal(g_eff_t, u_eff_t)),
                            shift_scalar_gate=c_geom0[5],
                            shift_scalar_up=c_geom0[6],
                            cubic_gamma=c_geom0[7],
                            shell_radii=c_geom0[8],
                            gate_row_scales=torch.stack(g_rs_l, dim=0).contiguous(),
                            up_row_scales=torch.stack(u_rs_l, dim=0).contiguous(),
                            gate_eff_signs=g_eff_t,
                            up_eff_signs=u_eff_t,
                            gate_shifts=torch.tensor(g_sh_l, dtype=torch.float32, device=dev),
                            up_shifts=torch.tensor(u_sh_l, dtype=torch.float32, device=dev),
                            cores_gate=torch.stack(cg_l, dim=0).contiguous(),
                            cores_up=torch.stack(cu_l, dim=0).contiguous(),
                        )

            # 3. Zero-Sync Device-Side MoE Router Dispatcher (`ZeroSyncMoERouterDispatch`)
            if self.use_zero_sync_dispatch and self.num_experts > 0:
                hero_ids = sorted(self.hero_up.keys())
                hero_set = set(hero_ids)
                warm_ids = sorted(e for e in self.warm_up.keys() if e not in hero_set)
                warm_set = set(warm_ids)
                if isinstance(self.cold_e8_up, _ColdGroupPrepared):
                    cold_ids = sorted(
                        e for e in self.cold_e8_up.experts.keys() if e not in hero_set and e not in warm_set
                    )
                elif isinstance(self.cold_e8_up, dict):
                    cold_ids = sorted(
                        e for e in self.cold_e8_up.keys() if e not in hero_set and e not in warm_set
                    )
                elif self.cold_up is not None:
                    cold_ids = sorted(
                        e for e in self.cold_up.experts.keys() if e not in hero_set and e not in warm_set
                    )
                else:
                    cold_ids = []

                self._zero_sync_dispatcher = ZeroSyncMoERouterDispatch(
                    num_experts=self.num_experts,
                    hero_expert_ids=hero_ids,
                    warm_expert_ids=warm_ids,
                    cold_expert_ids=cold_ids,
                    device=dev,
                )

                # Uniform all-Warm E8 layer -> immediately ready for `sync_calls == 0` Zero-Sync B=1 decode!
                if can_fuse_silu and not hero_ids and not cold_ids and warm_ids:
                    wb_gt = self._warm_batched.get("gate")
                    wb_up = self._warm_batched.get("up")
                    wb_dn = self._warm_batched.get("down")
                    triton_warm_uniform = bool(
                        self._use_fast_native_triton
                        and wb_gt is not None
                        and wb_up is not None
                        and wb_dn is not None
                        and list(wb_gt.eid_to_cidx.keys()) == warm_ids
                        and list(wb_up.eid_to_cidx.keys()) == warm_ids
                        and list(wb_dn.eid_to_cidx.keys()) == warm_ids
                    )
                    if triton_warm_uniform:
                        self._uniform_zero_sync_tier = "warm"
                    elif (
                        self._warm_fused_pack is not None
                        and list(self._warm_fused_eid_to_cidx.keys()) == warm_ids
                        and all(e in self.warm_down for e in warm_ids)
                    ):
                        dn_pack = self._build_batched_down_pack_from_e8([self.warm_down[e] for e in warm_ids], dev)
                        if dn_pack is not None:
                            self._warm_down_pack = dn_pack
                            self._uniform_zero_sync_tier = "warm"

                # Uniform all-Cold E8 layer -> immediately ready for `e8_group`, or auto-promotes once all cached!
                elif (
                    can_fuse_silu
                    and not hero_ids
                    and not warm_ids
                    and cold_ids
                    and self._cold_fused_meta is not None
                    and self._cold_fused_meta.cidx_to_eid == cold_ids
                    and isinstance(self.cold_e8_down, _ColdGroupPrepared)
                    and all(e in self.cold_e8_down.experts for e in cold_ids)
                ):
                    self._cold_zero_sync_eids = list(cold_ids)
                    self._uniform_zero_sync_tier = "cold"
                    if self._cold_fused_meta.kind == "e8_group":
                        self._maybe_promote_cold_zero_sync()

                if dev.type == "cuda" and self._uniform_zero_sync_tier is not None:
                    _get_base3_lut_gpu(dev)

        def _build_cold_zero_sync_packs(self) -> bool:
            """Assemble static-shape Cold `FusedE8GateUpPack` + `_BatchedE8DownPack` once all cold codes are cached."""
            meta = self._cold_fused_meta
            if meta is None or not self._cold_zero_sync_eids:
                return False
            g_grp = self.cold_e8_gate
            u_grp = self.cold_e8_up
            d_grp = self.cold_e8_down
            if not (
                isinstance(g_grp, _ColdGroupPrepared)
                and isinstance(u_grp, _ColdGroupPrepared)
                and isinstance(d_grp, _ColdGroupPrepared)
            ):
                return False

            dev = meta.gate_row_scales.device
            eids = self._cold_zero_sync_eids
            m_gu, bpr_gu = meta.out_features, meta.b_per_row
            gc_l, uc_l, dc_l = [], [], []
            d_rs_l, d_eff_l, d_cores_l = [], [], []
            d_geom0 = None

            for eid in eids:
                pe_d = d_grp.experts[eid]
                if meta.kind == "tans_e8":
                    if pe_d.residual_tans_e8.dual_tans is not None:
                        return False
                    gc_raw = self._cold_code_cache.get(("gate", eid))
                    uc_raw = self._cold_code_cache.get(("up", eid))
                    dc_raw = self._cold_code_cache.get(("down", eid))
                    if gc_raw is None or uc_raw is None or dc_raw is None:
                        return False
                    tpl_d = pe_d.residual_tans_e8.e8_template
                else:
                    gc_raw = g_grp.experts[eid].residual_e8.packed_codes
                    uc_raw = u_grp.experts[eid].residual_e8.packed_codes
                    dc_raw = pe_d.residual_e8.packed_codes
                    tpl_d = pe_d.residual_e8

                if not self._is_e8_fusable_pkg(tpl_d) or tpl_d.u_tower_bf16 is not None:
                    return False
                dg = (
                    str(tpl_d.mode),
                    tuple(tpl_d.orig_shape),
                    int(tpl_d.padded_in_features),
                    int(tpl_d.fwht_block_size),
                    bool(tpl_d.use_hadamard),
                    float(tpl_d.shift_val),
                    float(getattr(tpl_d, "cubic_gamma", 0.0) or 0.0),
                    getattr(tpl_d, "shell_radii", None),
                )
                if d_geom0 is None:
                    d_geom0 = dg
                elif dg != d_geom0:
                    return False

                if meta.mode == "e8_1p6bit":
                    gc_l.append(gc_raw.detach().to(device=dev, dtype=torch.uint8).reshape(-1))
                    uc_l.append(uc_raw.detach().to(device=dev, dtype=torch.uint8).reshape(-1))
                elif meta.mode == "e8_2bit":
                    gc_l.append(gc_raw.detach().to(device=dev).reshape(m_gu, bpr_gu))
                    uc_l.append(uc_raw.detach().to(device=dev).reshape(m_gu, bpr_gu))
                else:
                    gc_l.append(gc_raw.detach().to(device=dev, dtype=torch.uint8).reshape(m_gu, bpr_gu))
                    uc_l.append(uc_raw.detach().to(device=dev, dtype=torch.uint8).reshape(m_gu, bpr_gu))

                d_m, d_in = dg[1]
                d_bpr = dg[2] // 8
                if dg[0] == "e8_1p6bit":
                    dc_l.append(dc_raw.detach().to(device=dev, dtype=torch.uint8).reshape(-1))
                elif dg[0] == "e8_2bit":
                    dc_l.append(dc_raw.detach().to(device=dev).reshape(d_m, d_bpr))
                else:
                    dc_l.append(dc_raw.detach().to(device=dev, dtype=torch.uint8).reshape(d_m, d_bpr))
                d_rs_l.append(tpl_d.row_scales.detach().to(device=dev, dtype=torch.float32).reshape(d_m))
                d_eff_l.append(FusedE8GateUpPack._build_eff_signs(tpl_d, dev))
                d_cores_l.append(pe_d.core_bf16.detach().to(device=dev, dtype=torch.float32))

            if d_geom0 is None:
                return False

            self._cold_zero_sync_gate_up_pack = FusedE8GateUpPack(
                mode=meta.mode,
                num_experts=len(eids),
                out_features=meta.out_features,
                in_features=meta.in_features,
                padded_in_features=meta.padded_in_features,
                b_per_row=meta.b_per_row,
                fwht_block_size=meta.fwht_block_size,
                use_hadamard=meta.use_hadamard,
                shared_fwht=meta.shared_fwht,
                gate_codes=torch.stack(gc_l, dim=0).contiguous(),
                up_codes=torch.stack(uc_l, dim=0).contiguous(),
                gate_row_scales=meta.gate_row_scales,
                up_row_scales=meta.up_row_scales,
                gate_eff_signs=meta.gate_eff_signs,
                up_eff_signs=meta.up_eff_signs,
                gate_shifts=meta.gate_shifts,
                up_shifts=meta.up_shifts,
                shift_scalar_gate=meta.shift_scalar_gate,
                shift_scalar_up=meta.shift_scalar_up,
                cubic_gamma=meta.cubic_gamma,
                shell_radii=meta.shell_radii,
                w_mean_gate=g_grp.w_mean_bf16.to(torch.float32).contiguous(),
                w_mean_up=u_grp.w_mean_bf16.to(torch.float32).contiguous(),
                u_shared_gate=g_grp.u_shared_bf16.to(torch.float32).contiguous(),
                v_shared_gate=g_grp.v_shared_bf16.to(torch.float32).contiguous(),
                cores_gate=meta.cores_gate,
                u_shared_up=u_grp.u_shared_bf16.to(torch.float32).contiguous(),
                v_shared_up=u_grp.v_shared_bf16.to(torch.float32).contiguous(),
                cores_up=meta.cores_up,
                core_mode=meta.core_mode,
            )
            d_m, d_in = d_geom0[1]
            d_pad = d_geom0[2]
            self._cold_zero_sync_down_pack = _BatchedE8DownPack(
                mode=d_geom0[0],
                num_experts=len(eids),
                out_features=d_m,
                in_features=d_in,
                padded_in_features=d_pad,
                b_per_row=d_pad // 8,
                fwht_block_size=d_geom0[3],
                use_hadamard=d_geom0[4],
                codes=torch.stack(dc_l, dim=0).contiguous(),
                row_scales=torch.stack(d_rs_l, dim=0).contiguous(),
                eff_signs=torch.stack(d_eff_l, dim=0).contiguous(),
                shift_val=d_geom0[5],
                cubic_gamma=d_geom0[6],
                shell_radii=d_geom0[7],
                w_mean=d_grp.w_mean_bf16,
                u_shared=d_grp.u_shared_bf16,
                v_shared=d_grp.v_shared_bf16,
                cores=torch.stack(d_cores_l, dim=0).contiguous(),
                core_mode=d_grp.core_mode,
            )
            self._cold_all_cached_ready = True
            return True

        def _maybe_promote_cold_zero_sync(self) -> bool:
            """Auto-promote a uniform Cold tier to `sync_calls == 0` once all cold experts reside in cache."""
            if self._cold_all_cached_ready:
                return True
            if self._uniform_zero_sync_tier != "cold" or not self._cold_zero_sync_eids:
                return False
            meta = self._cold_fused_meta
            if meta is None:
                return False
            if meta.kind == "tans_e8":
                n_needed = 3 * len(self._cold_zero_sync_eids)
                if self.cold_decode_cache_slots < n_needed or len(self._cold_code_cache) < n_needed:
                    return False
                for eid in self._cold_zero_sync_eids:
                    if (
                        ("gate", eid) not in self._cold_code_cache
                        or ("up", eid) not in self._cold_code_cache
                        or ("down", eid) not in self._cold_code_cache
                    ):
                        return False
            return self._build_cold_zero_sync_packs()

        def warmup_cold_cache(self) -> bool:
            """Pre-decode all cold experts into the bounded cache (when capacity permits) to unlock Zero-Sync B=1."""
            if self._cold_all_cached_ready:
                return True
            if self._uniform_zero_sync_tier != "cold" or not self._cold_zero_sync_eids:
                return False
            meta = self._cold_fused_meta
            if meta is None:
                return False
            if meta.kind == "tans_e8":
                n_needed = 3 * len(self._cold_zero_sync_eids)
                if self.cold_decode_cache_slots < n_needed:
                    return False
                dec_backend = "triton" if self._use_triton_tans else "auto"
                for tag, grp in (("gate", self.cold_e8_gate), ("up", self.cold_e8_up), ("down", self.cold_e8_down)):
                    assert isinstance(grp, _ColdGroupPrepared)
                    for eid in self._cold_zero_sync_eids:
                        ck = (tag, eid)
                        if ck not in self._cold_code_cache:
                            codes = tans_decode_e8_codes(
                                grp.experts[eid].residual_tans_e8.tans_stream, backend=dec_backend
                            )
                            self._cold_code_cache[ck] = codes
            return self._maybe_promote_cold_zero_sync()

        def expert_telemetry(self) -> dict[str, Any]:
            """Return structured Wave 24B expert dispatch, fused Gate+Up+SiLU, FWHT savings, and Zero-Sync counters."""
            gu_fwht = int(self.dispatch_stats.get("gate_up_fwht_calls", 0))
            saved = int(self.dispatch_stats.get("fwht_calls_saved", 0))
            denom = gu_fwht + saved
            fwht_red_pct = round(100.0 * float(saved) / float(denom), 2) if denom > 0 else 0.0
            warm_fused_ready = bool(
                self._warm_fused_pack is not None
                or (
                    self._use_fast_native_triton
                    and "gate" in self._warm_batched
                    and "up" in self._warm_batched
                )
            )
            warm_shared = bool(
                (self._warm_fused_pack is not None and self._warm_fused_pack.shared_fwht)
                or self._warm_batched_shared_fwht
            )
            cold_fused_ready = bool(self._cold_fused_meta is not None)
            cold_shared = bool(
                (self._cold_fused_meta is not None and self._cold_fused_meta.shared_fwht)
                or self._cold_batched_shared_fwht
            )
            zero_sync_active = bool(
                self.use_zero_sync_dispatch
                and self.use_fused_gate_up_silu
                and self._zero_sync_dispatcher is not None
                and (
                    self._uniform_zero_sync_tier == "warm"
                    or (self._uniform_zero_sync_tier == "cold" and self._cold_all_cached_ready)
                )
            )
            return {
                "layer_idx": self.layer_idx,
                "num_experts": self.num_experts,
                "use_fused_gate_up_silu": self.use_fused_gate_up_silu,
                "use_zero_sync_dispatch": self.use_zero_sync_dispatch,
                "fused_warm_ready": warm_fused_ready,
                "fused_warm_shared_fwht": warm_shared,
                "fused_cold_ready": cold_fused_ready,
                "fused_cold_shared_fwht": cold_shared,
                "zero_sync_router_ready": self._zero_sync_dispatcher is not None,
                "zero_sync_uniform_tier": self._uniform_zero_sync_tier,
                "zero_sync_active": zero_sync_active,
                "fused_gate_up_silu_calls": int(self.dispatch_stats["fused_gate_up_silu_calls"]),
                "fused_gate_up_silu_experts": int(self.dispatch_stats["fused_gate_up_silu_experts"]),
                "zero_sync_dispatch_calls": int(self.dispatch_stats["zero_sync_dispatch_calls"]),
                "gate_up_fwht_calls": gu_fwht,
                "fwht_calls": int(self.dispatch_stats["fwht_calls"]),
                "fwht_calls_saved": saved,
                "fwht_kernel_launches": int(self.dispatch_stats["fwht_kernel_launches"]),
                "gate_up_fwht_reduction_pct": fwht_red_pct,
                "dispatch_stats": dict(self.dispatch_stats),
            }

        def _get_scratch(self, name: str, cols: int, dev: Any) -> Any:
            key = (name, int(cols))
            buf = self._scratch_bufs.get(key)
            if buf is None or buf.device != dev:
                buf = torch.empty((1, int(cols)), dtype=torch.float32, device=dev)
                self._scratch_bufs[key] = buf
            return buf

        def _get_batch_scratch(self, name: str, rows: int, cols: int, dev: Any) -> Any:
            r_i = int(rows)
            c_i = int(cols)
            if r_i > 8:
                return _get_shared_prefill_scratch(name, r_i, c_i, dev)
            key = (name, r_i, c_i)
            buf = self._batch_scratch_bufs.get(key)
            if buf is None or buf.device != dev:
                buf = torch.empty((r_i, c_i), dtype=torch.float32, device=dev)
                self._batch_scratch_bufs[key] = buf
            return buf

        def clear_decode_cache(self) -> None:
            self._cold_code_cache.clear()
            if self._cold_fused_meta is not None and self._cold_fused_meta.kind == "tans_e8":
                self._cold_all_cached_ready = False
                self._cold_zero_sync_gate_up_pack = None
                self._cold_zero_sync_down_pack = None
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
            return self._mm_hero_batched_fast(proj_tag, eid, x_f32, x_bf16, out_name)

        def _mm_hero_batched_fast(self, proj_tag: str, eid: int, x_f32: Any, x_bf16: Any, out_name: str) -> Any:
            """Single-launch Blackwell Triton NVFP4+SVD batched GEMV for ANY `B_e >= 1` (0 `reconstruct` overhead!)."""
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
            b_e = int(x_f32.shape[0])
            dev = x_f32.device
            x_rot = self._get_scratch("x_rot", n, dev) if b_e == 1 else self._get_batch_scratch("hero_xrot", b_e, n, dev)
            y_out = self._get_scratch(out_name, m, dev) if b_e == 1 else self._get_batch_scratch(f"hero_{out_name}", b_e, m, dev)
            self._btk_signed_fwht[(b_e,)](
                x_f32, signs_f32, x_rot, n, n,
                HAS_SIGNS=True, N=n, LOG2_N=log2_n, INV_SQRT_N=inv_sqrt_n, num_warps=4,
            )
            xv = x_bf16 if x_bf16.dtype == lra_c.dtype else x_f32.to(lra_c.dtype)
            z_t = F.linear(xv, lra_c).to(torch.float32).contiguous()
            self._btk_nvfp4_gemv[(grid_m, b_e)](
                packed_i64, sc_c, x_rot, lrb_c, z_t, x_rot, y_out,
                m, n, r_rank, g_scale,
                n_g16, n_g16, n, r_rank, r_rank, m,
                BLOCK_M=block_m, BLOCK_G16=block_g16, BLOCK_R=block_r, HAS_LORC=True, HAS_BIAS=False,
                num_warps=4,
            )
            return y_out

        def _record_unfused_fwht(
            self,
            proj_tag: str,
            use_hadamard: bool,
            *,
            k_n: int = 1,
            launches: int = 1,
        ) -> None:
            if not use_hadamard:
                return
            self.dispatch_stats["fwht_calls"] += int(k_n)
            self.dispatch_stats["fwht_kernel_launches"] += int(launches)
            if proj_tag in ("gate", "up"):
                self.dispatch_stats["gate_up_fwht_calls"] += int(k_n)

        def _record_fused_fwht(
            self,
            use_hadamard: bool,
            shared_fwht: bool,
            *,
            k_n: int = 1,
        ) -> None:
            if not use_hadamard:
                return
            fwht_each = 1 if shared_fwht else 2
            self.dispatch_stats["gate_up_fwht_calls"] += fwht_each * int(k_n)
            self.dispatch_stats["fwht_calls"] += fwht_each * int(k_n)
            self.dispatch_stats["fwht_kernel_launches"] += fwht_each
            if shared_fwht:
                self.dispatch_stats["fwht_calls_saved"] += int(k_n)

        def _mm_warm_1tok_fast(self, proj_tag: str, eid: int, x_f32: Any, x_bf16: Any, out_name: str) -> Any:
            meta = self._warm_fast.get((proj_tag, eid))
            if meta is None:
                bank = self.warm_up if proj_tag == "up" else (self.warm_gate if proj_tag == "gate" else self.warm_down)
                return self._mm_warm(bank[eid], x_f32, proj_tag=proj_tag)
            self.dispatch_stats["warm_e8"] += 1
            self._record_unfused_fwht(proj_tag, True, k_n=1, launches=1)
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

        def _get_or_decode_cold_codes_e8_1bit(self, proj_tag: str, eid: int, tans_stream: Any) -> Any:
            """Return `e8_1bit` `uint8` codes using bounded LRU cache (without skewing `cold_tans_e8_gpu_decode`)."""
            cache_key = (proj_tag, eid)
            if self.cold_decode_cache_slots > 0:
                cached = self._cold_code_cache.get(cache_key)
                if cached is not None:
                    self._cold_code_cache.move_to_end(cache_key)
                    return cached
                dec_backend = "triton" if self._use_triton_tans else "auto"
                codes = tans_decode_e8_codes(tans_stream, backend=dec_backend)
                self._cold_code_cache[cache_key] = codes
                if len(self._cold_code_cache) > self.cold_decode_cache_slots:
                    self._cold_code_cache.popitem(last=False)
                return codes
            dec_backend = "triton" if self._use_triton_tans else "auto"
            return tans_decode_e8_codes(tans_stream, backend=dec_backend)

        def _ensure_cold_pool_slots(self, pool: _ColdBatchedPool, eids: Sequence[int]) -> list[int]:
            """Return GPU slab slot indices for all `eids`, decoding ALL misses in 1 batched Triton tANS launch."""
            # 1. Promote already-resident experts & deduplicate misses so repeated eids in prefill never decode twice!
            misses_unique: list[int] = []
            miss_seen: set[int] = set()
            for eid in eids:
                if eid in pool.lru_slots:
                    pool.lru_slots.move_to_end(eid)
                    self.dispatch_stats["cold_tans_e8_cache_hit"] += 1
                elif eid not in miss_seen:
                    miss_seen.add(eid)
                    misses_unique.append(eid)
                else:
                    self.dispatch_stats["cold_tans_e8_cache_hit"] += 1

            if misses_unique:
                n_miss = len(misses_unique)
                slab_dtype = torch.uint16 if pool.e8_mode == "e8_2bit" else torch.uint8

                # 2. Grow `pool.pool_u8` ONCE for all free slots needed by this batch (0 repeated realloc copies!)
                free_avail = max(0, pool.max_slots - pool.next_free_slot)
                n_new_free = min(n_miss, free_avail)
                cur_cap = 0 if pool.pool_u8 is None else int(pool.pool_u8.shape[0])
                req_cap = pool.next_free_slot + n_new_free
                if req_cap > cur_cap:
                    new_cap = min(pool.max_slots, max(16, cur_cap * 2, req_cap))
                    new_slab = torch.empty((new_cap, pool.num_bytes), dtype=slab_dtype, device=pool.device)
                    if pool.pool_u8 is not None and cur_cap > 0:
                        new_slab[:cur_cap].copy_(pool.pool_u8)
                    pool.pool_u8 = new_slab

                # 3. Assign slab slots (free slots first, then LRU eviction)
                miss_cidx_list: list[int] = []
                miss_slot_list: list[int] = []
                for eid in misses_unique:
                    if pool.next_free_slot < pool.max_slots:
                        slot = pool.next_free_slot
                        pool.next_free_slot += 1
                    else:
                        _, slot = pool.lru_slots.popitem(last=False)
                    pool.lru_slots[eid] = slot
                    miss_cidx_list.append(pool.eid_to_cidx[eid])
                    miss_slot_list.append(slot)

                # 4. 1-launch batched multi-expert GPU tANS decode directly into `pool.pool_u8[slots]`!
                if (
                    pool.batched_tans_ready
                    and self._use_triton_tans
                    and "batched_tans_decode_to_pool" in self._fast_kernels
                ):
                    packed_ms = torch.tensor(
                        miss_cidx_list + miss_slot_list, dtype=torch.int32, device=pool.device
                    )
                    miss_cidx_t = packed_ms[:n_miss]
                    miss_slot_t = packed_ms[n_miss:]
                    pool_bytes_view = (
                        pool.pool_u8.view(torch.uint8)
                        if pool.pool_u8.dtype != torch.uint8
                        else pool.pool_u8
                    )
                    out_slot_bytes = int(pool_bytes_view.shape[1])
                    self._fast_kernels["batched_tans_decode_to_pool"][(n_miss * pool.tans_num_chunks,)](
                        pool.tans_all_tables,
                        pool.tans_all_bitstreams,
                        pool.tans_bs_word_offs,
                        pool.tans_all_init_states,
                        pool.tans_all_lane_bit_offs,
                        pool.tans_all_lane_sym_counts,
                        pool.tans_all_chunk_out_offs,
                        miss_cidx_t,
                        miss_slot_t,
                        pool_bytes_view,
                        out_slot_bytes,
                        pool.tans_num_chunks,
                        pool.tans_max_steps,
                        TABLE_SIZE=pool.tans_table_size,
                        NUM_LANES=32,
                        num_warps=1,
                    )
                    self.dispatch_stats["cold_tans_e8_gpu_decode"] += n_miss
                    self.dispatch_stats["cold_tans_batched_launches"] += 1
                else:
                    dec_backend = "triton" if self._use_triton_tans else "auto"
                    for eid, slot in zip(misses_unique, miss_slot_list):
                        codes = tans_decode_e8_codes(pool.tans_streams[eid], backend=dec_backend)
                        if pool.e8_mode == "e8_2bit":
                            if codes.dtype == torch.uint8:
                                codes = codes.contiguous().view(torch.uint16)
                            pool.pool_u8[slot].copy_(codes.reshape(-1).to(dtype=slab_dtype))
                        else:
                            pool.pool_u8[slot].copy_(codes.reshape(-1))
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
            proj_tag: str = "down",
            precomputed_slot_t: Any = None,
        ) -> Any:
            k_n = len(eids)
            if precomputed_slot_t is not None:
                slot_t = precomputed_slot_t
            else:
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
            self._record_unfused_fwht(proj_tag, True, k_n=k_n, launches=1)
            if pool.e8_mode == "e8_2bit":
                self._fast_kernels["batched_cold_e8_2bit_gemv"][(pool.grid_m, k_n)](
                    pool.pool_u8, pool.rscales_tbl, pool.shifts_tbl, pool.cores_tbl,
                    pool.u_shared, vproj_t, mean_t, x_rot, cidx_t, slot_t, y_out,
                    pool.m, pool.b_per_row, pool.num_bytes, pool.r_rank, pool.n_pad,
                    V_SHARED=x_shared, BLOCK_M=pool.block_m, BLOCK_V=16, BLOCK_R=pool.block_r,
                    num_warps=4,
                )
            else:
                self._fast_kernels["batched_e8_1p6bit_gemv"][(pool.grid_m, k_n)](
                    pool.pool_u8, self._base3_lut, pool.rscales_tbl, pool.shifts_tbl, pool.cores_tbl,
                    pool.u_shared, vproj_t, mean_t, x_rot, cidx_t, slot_t, y_out,
                    pool.m, pool.b_per_row, pool.num_bytes, pool.num_bytes, pool.r_rank, pool.n_pad,
                    V_SHARED=x_shared, BLOCK_M=pool.block_m, BLOCK_V=16, BLOCK_R=pool.block_r,
                    num_warps=4,
                )
            return y_out

        def _run_cold_batched_fused_gate_up_silu_triton(
            self,
            pool_gt: _ColdBatchedPool,
            pool_up: _ColdBatchedPool,
            eids: Sequence[int],
            cidx_gt_t: Any,
            cidx_up_t: Any,
            x_f32: Any,
            mean_gt: Any,
            vproj_gt: Any,
            mean_up: Any,
            vproj_up: Any,
            *,
            x_shared: bool,
            precomputed_slot_gt_t: Any = None,
            precomputed_slot_up_t: Any = None,
        ) -> Any:
            """Wave 24B single-pass Blackwell Triton fused Cold E8-1.6bit / E8-2bit `Gate + Up + SiLU`."""
            k_n = len(eids)
            if precomputed_slot_gt_t is not None and precomputed_slot_up_t is not None:
                slot_gt_t = precomputed_slot_gt_t
                slot_up_t = precomputed_slot_up_t
            else:
                slots_gt = self._ensure_cold_pool_slots(pool_gt, eids)
                slots_up = self._ensure_cold_pool_slots(pool_up, eids)
                packed_s = torch.tensor(slots_gt + slots_up, dtype=torch.int32, device=pool_gt.device)
                slot_gt_t = packed_s[:k_n]
                slot_up_t = packed_s[k_n:]

            shared_fwht = bool(
                self._cold_batched_shared_fwht
                and pool_gt.blk == pool_up.blk
                and pool_gt.n_pad == pool_up.n_pad
                and cidx_gt_t.data_ptr() == cidx_up_t.data_ptr()
            )
            x_rot_g = self._get_batch_scratch("cold_xrot_g", k_n, pool_gt.n_pad, pool_gt.device)
            self._fast_kernels["batched_blocked_fwht"][(k_n, pool_gt.n_blks)](
                x_f32, pool_gt.eff_signs_tbl, cidx_gt_t, x_rot_g,
                pool_gt.n_pad, pool_gt.n_blks,
                X_SHARED=x_shared, BLOCK_H=pool_gt.blk, LOG2_B=pool_gt.log2_b, INV_SQRT_B=pool_gt.inv_sqrt_b,
                num_warps=4,
            )
            if shared_fwht:
                x_rot_u = x_rot_g
            else:
                x_rot_u = self._get_batch_scratch("cold_xrot_u", k_n, pool_up.n_pad, pool_up.device)
                self._fast_kernels["batched_blocked_fwht"][(k_n, pool_up.n_blks)](
                    x_f32, pool_up.eff_signs_tbl, cidx_up_t, x_rot_u,
                    pool_up.n_pad, pool_up.n_blks,
                    X_SHARED=x_shared, BLOCK_H=pool_up.blk, LOG2_B=pool_up.log2_b, INV_SQRT_B=pool_up.inv_sqrt_b,
                    num_warps=4,
                )

            h_out = self._get_batch_scratch("cold_fused_h", k_n, pool_gt.m, pool_gt.device)
            if pool_gt.e8_mode == "e8_2bit" and pool_up.e8_mode == "e8_2bit":
                self._fast_kernels["fused_batched_cold_e8_2bit_gate_up_silu"][(pool_gt.grid_m, k_n)](
                    pool_gt.pool_u8, pool_up.pool_u8,
                    pool_gt.rscales_tbl, pool_up.rscales_tbl,
                    pool_gt.shifts_tbl, pool_up.shifts_tbl,
                    pool_gt.cores_tbl, pool_up.cores_tbl,
                    pool_gt.u_shared, pool_up.u_shared,
                    vproj_gt, vproj_up, mean_gt, mean_up,
                    x_rot_g, x_rot_u,
                    cidx_gt_t, cidx_up_t, slot_gt_t, slot_up_t, h_out,
                    pool_gt.m, pool_gt.b_per_row,
                    pool_gt.num_bytes, pool_up.num_bytes,
                    pool_gt.r_rank, pool_up.r_rank, pool_gt.n_pad,
                    SHARED_FWHT=shared_fwht, V_SHARED=x_shared,
                    BLOCK_M=pool_gt.block_m, BLOCK_V=16,
                    BLOCK_R_G=pool_gt.block_r, BLOCK_R_U=pool_up.block_r,
                    num_warps=4,
                )
            else:
                self._fast_kernels["fused_batched_cold_e8_1p6bit_gate_up_silu"][(pool_gt.grid_m, k_n)](
                    pool_gt.pool_u8, pool_up.pool_u8, self._base3_lut,
                    pool_gt.rscales_tbl, pool_up.rscales_tbl,
                    pool_gt.shifts_tbl, pool_up.shifts_tbl,
                    pool_gt.cores_tbl, pool_up.cores_tbl,
                    pool_gt.u_shared, pool_up.u_shared,
                    vproj_gt, vproj_up, mean_gt, mean_up,
                    x_rot_g, x_rot_u,
                    cidx_gt_t, cidx_up_t, slot_gt_t, slot_up_t, h_out,
                    pool_gt.m, pool_gt.b_per_row,
                    pool_gt.num_bytes, pool_up.num_bytes,
                    pool_gt.num_bytes, pool_up.num_bytes,
                    pool_gt.r_rank, pool_up.r_rank, pool_gt.n_pad,
                    SHARED_FWHT=shared_fwht, V_SHARED=x_shared,
                    BLOCK_M=pool_gt.block_m, BLOCK_V=16,
                    BLOCK_R_G=pool_gt.block_r, BLOCK_R_U=pool_up.block_r,
                    num_warps=4,
                )
            self.dispatch_stats["fused_gate_up_silu_calls"] += 1
            self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
            self._record_fused_fwht(True, shared_fwht, k_n=k_n)
            return h_out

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
            proj_tag: str = "down",
        ) -> Any:
            k_n = int(cidx_t.shape[0])
            self.dispatch_stats["warm_e8"] += k_n
            self._record_unfused_fwht(proj_tag, True, k_n=k_n, launches=1)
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

        def _run_warm_batched_fused_gate_up_silu_triton(
            self,
            wb_gt: _WarmBatchedTable,
            wb_up: _WarmBatchedTable,
            cidx_gt_t: Any,
            cidx_up_t: Any,
            cidx_gt_l: Any,
            cidx_up_l: Any,
            x_f32: Any,
            x_bf16: Any,
            *,
            x_shared: bool,
        ) -> Any:
            """Wave 24B single-pass Blackwell Triton fused Warm E8-2bit `Gate + Up + SiLU`."""
            k_n = int(cidx_gt_t.shape[0])
            dev = x_f32.device
            self.dispatch_stats["warm_e8"] += 2 * k_n

            shared_fwht = bool(
                self._warm_batched_shared_fwht
                and wb_gt.blk == wb_up.blk
                and wb_gt.n_pad == wb_up.n_pad
                and cidx_gt_t.data_ptr() == cidx_up_t.data_ptr()
            )
            x_rot_g = self._get_batch_scratch("warm_xrot_g", k_n, wb_gt.n_pad, dev)
            self._fast_kernels["batched_blocked_fwht"][(k_n, wb_gt.n_blks)](
                x_f32, wb_gt.eff_signs_tbl, cidx_gt_t, x_rot_g,
                wb_gt.n_pad, wb_gt.n_blks,
                X_SHARED=x_shared, BLOCK_H=wb_gt.blk, LOG2_B=wb_gt.log2_b, INV_SQRT_B=wb_gt.inv_sqrt_b,
                num_warps=4,
            )
            if shared_fwht:
                x_rot_u = x_rot_g
            else:
                x_rot_u = self._get_batch_scratch("warm_xrot_u", k_n, wb_up.n_pad, dev)
                self._fast_kernels["batched_blocked_fwht"][(k_n, wb_up.n_blks)](
                    x_f32, wb_up.eff_signs_tbl, cidx_up_t, x_rot_u,
                    wb_up.n_pad, wb_up.n_blks,
                    X_SHARED=x_shared, BLOCK_H=wb_up.blk, LOG2_B=wb_up.log2_b, INV_SQRT_B=wb_up.inv_sqrt_b,
                    num_warps=4,
                )

            if wb_gt.has_tower:
                vg_sel = wb_gt.v_tbl.index_select(0, cidx_gt_l)
                zg_t = (
                    torch.matmul(vg_sel, x_bf16[0]).to(torch.float32).contiguous()
                    if x_shared
                    else torch.bmm(vg_sel, x_bf16.unsqueeze(-1)).squeeze(-1).to(torch.float32).contiguous()
                )
                ug_ptr = wb_gt.u_tbl
            else:
                zg_t = x_rot_g
                ug_ptr = x_rot_g

            if wb_up.has_tower:
                vu_sel = wb_up.v_tbl.index_select(0, cidx_up_l)
                zu_t = (
                    torch.matmul(vu_sel, x_bf16[0]).to(torch.float32).contiguous()
                    if x_shared
                    else torch.bmm(vu_sel, x_bf16.unsqueeze(-1)).squeeze(-1).to(torch.float32).contiguous()
                )
                uu_ptr = wb_up.u_tbl
            else:
                zu_t = x_rot_u
                uu_ptr = x_rot_u

            h_out = self._get_batch_scratch("warm_fused_h", k_n, wb_gt.m, dev)
            self._fast_kernels["fused_batched_warm_e8_2bit_gate_up_silu"][(wb_gt.grid_m, k_n)](
                wb_gt.codes_tbl, wb_up.codes_tbl,
                wb_gt.rscales_tbl, wb_up.rscales_tbl,
                wb_gt.shifts_tbl, wb_up.shifts_tbl,
                ug_ptr, uu_ptr, zg_t, zu_t,
                x_rot_g, x_rot_u, cidx_gt_t, cidx_up_t, h_out,
                wb_gt.m, wb_gt.b_per_row, wb_gt.r_rank, wb_up.r_rank, wb_gt.n_pad,
                SHARED_FWHT=shared_fwht, HAS_TOWER_G=wb_gt.has_tower, HAS_TOWER_U=wb_up.has_tower,
                BLOCK_M=wb_gt.block_m, BLOCK_V=16,
                BLOCK_R_G=wb_gt.block_r, BLOCK_R_U=wb_up.block_r,
                num_warps=4,
            )
            self.dispatch_stats["fused_gate_up_silu_calls"] += 1
            self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
            self._record_fused_fwht(True, shared_fwht, k_n=k_n)
            return h_out

        def _run_warm_fused_gate_up_cpu(
            self,
            x_f32: Any,
            eids: Sequence[int],
            *,
            x_shared: bool,
        ) -> Any:
            """Execute Wave 23A fused `Gate+Up+SiLU` for Warm E8 experts (single shared FWHT when `shared_fwht`)."""
            pack = self._warm_fused_pack
            assert pack is not None
            dev = x_f32.device
            k_n = len(eids)

            if x_shared or int(x_f32.shape[0]) == 1:
                cidx_long = torch.tensor(
                    [self._warm_fused_eid_to_cidx[e] for e in eids], dtype=torch.int64, device=dev
                )
                h_out, _ = triton_fused_batched_e8_gate_up_silu(
                    x_f32,
                    pack,
                    cidx_long,
                    x_shared=x_shared,
                    validate_inputs=False,
                    force_torch=self.force_torch,
                    return_telemetry=True,
                )
                self.dispatch_stats["warm_e8"] += 2 * k_n
                self.dispatch_stats["fused_gate_up_silu_calls"] += 1
                self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
                self._record_fused_fwht(pack.use_hadamard, pack.shared_fwht, k_n=k_n)
                return h_out

            # Multi-token prefill for a single Warm expert (`eids = [eid]`, `x_f32: (B_e, D)`): decode weights ONCE!
            assert k_n == 1
            ci = self._warm_fused_eid_to_cidx[eids[0]]
            b_e = int(x_f32.shape[0])
            cidx_1 = torch.tensor([ci], dtype=torch.int64, device=dev)
            x_pad = (
                F.pad(x_f32, (0, pack.padded_in_features - pack.in_features), value=0.0)
                if pack.padded_in_features > pack.in_features
                else x_f32
            )
            eff_g = pack.gate_eff_signs[ci : ci + 1].expand(b_e, pack.padded_in_features)
            if pack.use_hadamard:
                x_rot_g = _blocked_fwht_batched_device(x_pad, eff_g, block_h=pack.fwht_block_size)
                if pack.shared_fwht:
                    x_rot_u = x_rot_g
                else:
                    eff_u = pack.up_eff_signs[ci : ci + 1].expand(b_e, pack.padded_in_features)
                    x_rot_u = _blocked_fwht_batched_device(x_pad, eff_u, block_h=pack.fwht_block_size)
            else:
                x_rot_g = x_pad * eff_g
                x_rot_u = x_rot_g if pack.shared_fwht else (x_pad * pack.up_eff_signs[ci : ci + 1])

            w_g = _decode_e8_codes_batched_device(
                pack.gate_codes.index_select(0, cidx_1),
                pack.gate_row_scales.index_select(0, cidx_1),
                mode=pack.mode,
                m=pack.out_features,
                b_per_row=pack.b_per_row,
                shift_val=pack.shift_scalar_gate,
                cubic_gamma=pack.cubic_gamma,
                shell_radii=pack.shell_radii,
            )[0]
            w_u = _decode_e8_codes_batched_device(
                pack.up_codes.index_select(0, cidx_1),
                pack.up_row_scales.index_select(0, cidx_1),
                mode=pack.mode,
                m=pack.out_features,
                b_per_row=pack.b_per_row,
                shift_val=pack.shift_scalar_up,
                cubic_gamma=pack.cubic_gamma,
                shell_radii=pack.shell_radii,
            )[0]
            acc_g = F.linear(x_rot_g, w_g)
            acc_u = F.linear(x_rot_u, w_u)
            if pack.u_tower_gate is not None and pack.v_tower_gate is not None:
                acc_g = acc_g + F.linear(F.linear(x_f32, pack.v_tower_gate[ci]), pack.u_tower_gate[ci])
                acc_u = acc_u + F.linear(F.linear(x_f32, pack.v_tower_up[ci]), pack.u_tower_up[ci])
            h_out = F.silu(acc_g) * acc_u
            self.dispatch_stats["warm_e8"] += 2
            self.dispatch_stats["fused_gate_up_silu_calls"] += 1
            self.dispatch_stats["fused_gate_up_silu_experts"] += 1
            self._record_fused_fwht(pack.use_hadamard, pack.shared_fwht, k_n=1)
            return h_out

        def _run_cold_fused_gate_up_cpu(
            self,
            x_f32: Any,
            eids: Sequence[int],
            gt_mean: Any,
            gt_vproj: Any,
            up_mean: Any,
            up_vproj: Any,
            *,
            x_shared: bool,
        ) -> Any:
            """Execute Wave 23A fused `Gate+Up+SiLU` for Cold E8 experts (`e8_1p6bit`, `e8_1bit`, `e8_2bit`)."""
            meta = self._cold_fused_meta
            g_grp = self.cold_e8_gate
            u_grp = self.cold_e8_up
            assert meta is not None and isinstance(g_grp, _ColdGroupPrepared) and isinstance(u_grp, _ColdGroupPrepared)
            dev = x_f32.device
            k_n = len(eids)

            gc_l, uc_l = [], []
            for eid in eids:
                pe_g = g_grp.experts[eid]
                pe_u = u_grp.experts[eid]
                if meta.kind == "tans_e8":
                    if meta.mode == "e8_1bit":
                        gc = self._get_or_decode_cold_codes_e8_1bit("gate", eid, pe_g.residual_tans_e8.tans_stream)
                        uc = self._get_or_decode_cold_codes_e8_1bit("up", eid, pe_u.residual_tans_e8.tans_stream)
                        self.dispatch_stats["cold_tans_e8_fused"] += 2
                    else:
                        gc = self._get_or_decode_cold_codes("gate", eid, pe_g.residual_tans_e8.tans_stream)
                        uc = self._get_or_decode_cold_codes("up", eid, pe_u.residual_tans_e8.tans_stream)
                else:
                    gc = pe_g.residual_e8.packed_codes
                    uc = pe_u.residual_e8.packed_codes
                    self.dispatch_stats["cold_e8_group"] += 2

                if meta.mode == "e8_1p6bit":
                    gc_l.append(gc.to(device=dev, dtype=torch.uint8).reshape(-1))
                    uc_l.append(uc.to(device=dev, dtype=torch.uint8).reshape(-1))
                elif meta.mode == "e8_2bit":
                    gc_l.append(gc.to(device=dev).reshape(meta.out_features, meta.b_per_row))
                    uc_l.append(uc.to(device=dev).reshape(meta.out_features, meta.b_per_row))
                else:
                    gc_l.append(gc.to(device=dev, dtype=torch.uint8).reshape(meta.out_features, meta.b_per_row))
                    uc_l.append(uc.to(device=dev, dtype=torch.uint8).reshape(meta.out_features, meta.b_per_row))

            cidx_meta = torch.tensor([meta.eid_to_cidx[e] for e in eids], dtype=torch.int64, device=dev)
            cg = meta.cores_gate.index_select(0, cidx_meta)
            cu = meta.cores_up.index_select(0, cidx_meta)
            ug_f = g_grp.u_shared_bf16.to(torch.float32)
            uu_f = u_grp.u_shared_bf16.to(torch.float32)

            if x_shared or int(x_f32.shape[0]) == 1:
                if meta.core_mode == "diagonal":
                    sh_g = torch.matmul(gt_vproj * cg, ug_f.t())
                    sh_u = torch.matmul(up_vproj * cu, uu_f.t())
                else:
                    vg_b = gt_vproj.expand(k_n, gt_vproj.shape[-1]) if x_shared else gt_vproj
                    vu_b = up_vproj.expand(k_n, up_vproj.shape[-1]) if x_shared else up_vproj
                    sh_g = torch.matmul(torch.bmm(vg_b.unsqueeze(1), cg.transpose(-1, -2)).squeeze(1), ug_f.t())
                    sh_u = torch.matmul(torch.bmm(vu_b.unsqueeze(1), cu.transpose(-1, -2)).squeeze(1), uu_f.t())
                bias_g = gt_mean + sh_g
                bias_u = up_mean + sh_u

                active_pack = FusedE8GateUpPack(
                    mode=meta.mode,
                    num_experts=k_n,
                    out_features=meta.out_features,
                    in_features=meta.in_features,
                    padded_in_features=meta.padded_in_features,
                    b_per_row=meta.b_per_row,
                    fwht_block_size=meta.fwht_block_size,
                    use_hadamard=meta.use_hadamard,
                    shared_fwht=meta.shared_fwht,
                    gate_codes=torch.stack(gc_l, dim=0).contiguous(),
                    up_codes=torch.stack(uc_l, dim=0).contiguous(),
                    gate_row_scales=meta.gate_row_scales.index_select(0, cidx_meta),
                    up_row_scales=meta.up_row_scales.index_select(0, cidx_meta),
                    gate_eff_signs=meta.gate_eff_signs.index_select(0, cidx_meta),
                    up_eff_signs=meta.up_eff_signs.index_select(0, cidx_meta),
                    gate_shifts=meta.gate_shifts.index_select(0, cidx_meta),
                    up_shifts=meta.up_shifts.index_select(0, cidx_meta),
                    shift_scalar_gate=meta.shift_scalar_gate,
                    shift_scalar_up=meta.shift_scalar_up,
                    cubic_gamma=meta.cubic_gamma,
                    shell_radii=meta.shell_radii,
                    bias_gate=bias_g,
                    bias_up=bias_u,
                )
                local_cidx = torch.arange(k_n, dtype=torch.int64, device=dev)
                h_out, _ = triton_fused_batched_e8_gate_up_silu(
                    x_f32,
                    active_pack,
                    local_cidx,
                    x_shared=x_shared,
                    validate_inputs=False,
                    force_torch=self.force_torch,
                    return_telemetry=True,
                )
                self.dispatch_stats["fused_gate_up_silu_calls"] += 1
                self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
                self._record_fused_fwht(meta.use_hadamard, meta.shared_fwht, k_n=k_n)
                return h_out

            # Multi-token prefill for 1 Cold expert (`eids = [eid]`, `x_f32: (B_e, D)`): decode weights ONCE!
            assert k_n == 1
            b_e = int(x_f32.shape[0])
            ci = meta.eid_to_cidx[eids[0]]
            if meta.core_mode == "diagonal":
                sh_g = torch.matmul(gt_vproj * cg[0].unsqueeze(0), ug_f.t())
                sh_u = torch.matmul(up_vproj * cu[0].unsqueeze(0), uu_f.t())
            else:
                sh_g = torch.matmul(torch.matmul(gt_vproj, cg[0].t()), ug_f.t())
                sh_u = torch.matmul(torch.matmul(up_vproj, cu[0].t()), uu_f.t())
            extra_g = gt_mean + sh_g
            extra_u = up_mean + sh_u

            x_pad = (
                F.pad(x_f32, (0, meta.padded_in_features - meta.in_features), value=0.0)
                if meta.padded_in_features > meta.in_features
                else x_f32
            )
            eff_g = meta.gate_eff_signs[ci : ci + 1].expand(b_e, meta.padded_in_features)
            if meta.use_hadamard:
                x_rot_g = _blocked_fwht_batched_device(x_pad, eff_g, block_h=meta.fwht_block_size)
                if meta.shared_fwht:
                    x_rot_u = x_rot_g
                else:
                    eff_u = meta.up_eff_signs[ci : ci + 1].expand(b_e, meta.padded_in_features)
                    x_rot_u = _blocked_fwht_batched_device(x_pad, eff_u, block_h=meta.fwht_block_size)
            else:
                x_rot_g = x_pad * eff_g
                x_rot_u = x_rot_g if meta.shared_fwht else (x_pad * meta.up_eff_signs[ci : ci + 1])

            w_g = _decode_e8_codes_batched_device(
                gc_l[0].unsqueeze(0),
                meta.gate_row_scales[ci : ci + 1],
                mode=meta.mode,
                m=meta.out_features,
                b_per_row=meta.b_per_row,
                shift_val=meta.shift_scalar_gate,
                cubic_gamma=meta.cubic_gamma,
                shell_radii=meta.shell_radii,
            )[0]
            w_u = _decode_e8_codes_batched_device(
                uc_l[0].unsqueeze(0),
                meta.up_row_scales[ci : ci + 1],
                mode=meta.mode,
                m=meta.out_features,
                b_per_row=meta.b_per_row,
                shift_val=meta.shift_scalar_up,
                cubic_gamma=meta.cubic_gamma,
                shell_radii=meta.shell_radii,
            )[0]
            acc_g = F.linear(x_rot_g, w_g) + extra_g
            acc_u = F.linear(x_rot_u, w_u) + extra_u
            h_out = F.silu(acc_g) * acc_u
            self.dispatch_stats["fused_gate_up_silu_calls"] += 1
            self.dispatch_stats["fused_gate_up_silu_experts"] += 1
            self._record_fused_fwht(meta.use_hadamard, meta.shared_fwht, k_n=1)
            return h_out

        def _run_batched_e8_down_zero_sync(
            self,
            h_sorted: Any,
            d_pack: _BatchedE8DownPack,
            cidx_long: Any,
        ) -> Any:
            """Static-shape batched E8 `down_proj` (`sync_calls == 0`) for uniform Zero-Sync tiers."""
            k_n = int(cidx_long.shape[0])
            h_f32 = h_sorted.to(torch.float32)
            h_pad = (
                F.pad(h_f32, (0, d_pack.padded_in_features - d_pack.in_features), value=0.0)
                if d_pack.padded_in_features > d_pack.in_features
                else h_f32
            )
            eff_d = d_pack.eff_signs.index_select(0, cidx_long)
            if d_pack.use_hadamard:
                h_rot = _blocked_fwht_batched_device(h_pad, eff_d, block_h=d_pack.fwht_block_size)
                self._record_unfused_fwht("down", True, k_n=k_n, launches=1)
            else:
                h_rot = h_pad * eff_d

            w_dn = _decode_e8_codes_batched_device(
                d_pack.codes.index_select(0, cidx_long),
                d_pack.row_scales.index_select(0, cidx_long),
                mode=d_pack.mode,
                m=d_pack.out_features,
                b_per_row=d_pack.b_per_row,
                shift_val=d_pack.shift_val,
                cubic_gamma=d_pack.cubic_gamma,
                shell_radii=d_pack.shell_radii,
            )
            y_sorted = torch.bmm(w_dn, h_rot.unsqueeze(-1)).squeeze(-1)

            if d_pack.u_tower is not None and d_pack.v_tower is not None:
                u_sel = d_pack.u_tower.index_select(0, cidx_long)
                v_sel = d_pack.v_tower.index_select(0, cidx_long)
                z_d = torch.bmm(v_sel, h_f32.unsqueeze(-1)).squeeze(-1)
                y_sorted = y_sorted + torch.bmm(u_sel, z_d.unsqueeze(-1)).squeeze(-1)

            if d_pack.w_mean is not None:
                h_c = h_f32.to(d_pack.w_mean.dtype)
                mean_dn = F.linear(h_c, d_pack.w_mean).to(torch.float32)
                y_sorted = y_sorted + mean_dn
                if d_pack.u_shared is not None and d_pack.v_shared is not None and d_pack.cores is not None:
                    vp_dn = torch.matmul(h_c, d_pack.v_shared).to(torch.float32)
                    c_sel = d_pack.cores.index_select(0, cidx_long)
                    u_f = d_pack.u_shared.to(torch.float32)
                    if d_pack.core_mode == "diagonal":
                        sh_dn = torch.matmul(vp_dn * c_sel, u_f.t())
                    else:
                        sh_dn = torch.matmul(torch.bmm(vp_dn.unsqueeze(1), c_sel.transpose(-1, -2)).squeeze(1), u_f.t())
                    y_sorted = y_sorted + sh_dn

            return y_sorted

        def _can_zero_sync_uniform_b1(self, dev: Any, idx_dev: Any, w_dev: Any) -> bool:
            if not (
                self.use_zero_sync_dispatch
                and self.use_fused_gate_up_silu
                and self.hidden_act == "silu"
                and self._zero_sync_dispatcher is not None
                and self._zero_sync_dispatcher.device == dev
                and idx_dev == dev
                and w_dev == dev
            ):
                return False
            if self._uniform_zero_sync_tier == "warm":
                return bool(
                    self._warm_fused_pack is not None and self._warm_down_pack is not None
                ) or bool(
                    self._use_fast_native_triton
                    and dev.type == "cuda"
                    and "gate" in self._warm_batched
                    and "up" in self._warm_batched
                    and "down" in self._warm_batched
                )
            if self._uniform_zero_sync_tier == "cold":
                return bool(
                    self._cold_all_cached_ready
                    and self._cold_zero_sync_gate_up_pack is not None
                    and self._cold_zero_sync_down_pack is not None
                )
            return False

        def _forward_zero_sync_uniform_b1(self, x_f32: Any, idx_2d: Any, w_2d: Any) -> Any:
            """100% Zero-Sync (`sync_calls == 0`) Wave 23A B=1 decode for uniform/all-cached E8 tiers."""
            plan = self._zero_sync_dispatcher.dispatch(idx_2d, w_2d, validate_finite=False)
            cidx_long = plan.sorted_local_idx
            k_n = int(plan.top_k)
            self.dispatch_stats["zero_sync_dispatch_calls"] += 1
            self.dispatch_stats["total_expert_calls"] += k_n

            if self._uniform_zero_sync_tier == "warm":
                if (
                    self._use_fast_native_triton
                    and x_f32.device.type == "cuda"
                    and "gate" in self._warm_batched
                    and "up" in self._warm_batched
                    and "down" in self._warm_batched
                    and "fused_batched_warm_e8_2bit_gate_up_silu" in self._fast_kernels
                ):
                    wb_gt = self._warm_batched["gate"]
                    wb_up = self._warm_batched["up"]
                    wb_dn = self._warm_batched["down"]
                    cidx_i32 = cidx_long.to(torch.int32).contiguous()
                    x_bf16 = x_f32.to(self.compute_dtype).contiguous()
                    h_sorted = self._run_warm_batched_fused_gate_up_silu_triton(
                        wb_gt, wb_up, cidx_i32, cidx_i32, cidx_long, cidx_long, x_f32, x_bf16, x_shared=True,
                    )
                    y_sorted = self._run_warm_batched_proj(
                        wb_dn, cidx_i32, cidx_long, h_sorted, h_sorted.to(self.compute_dtype),
                        x_shared=False, out_name="warm_dn", proj_tag="down",
                    )
                else:
                    pack = self._warm_fused_pack
                    d_pack = self._warm_down_pack
                    assert pack is not None and d_pack is not None
                    h_sorted, _ = triton_fused_batched_e8_gate_up_silu(
                        x_f32,
                        pack,
                        cidx_long,
                        x_shared=True,
                        validate_inputs=False,
                        force_torch=self.force_torch,
                        return_telemetry=True,
                    )
                    self.dispatch_stats["warm_e8"] += 2 * k_n
                    self.dispatch_stats["fused_gate_up_silu_calls"] += 1
                    self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
                    self._record_fused_fwht(pack.use_hadamard, pack.shared_fwht, k_n=k_n)

                    y_sorted = self._run_batched_e8_down_zero_sync(h_sorted, d_pack, cidx_long)
                    self.dispatch_stats["warm_e8"] += k_n
            else:
                g_pack = self._cold_zero_sync_gate_up_pack
                d_pack = self._cold_zero_sync_down_pack
                meta = self._cold_fused_meta
                assert g_pack is not None and d_pack is not None and meta is not None
                h_sorted, _ = triton_fused_batched_e8_gate_up_silu(
                    x_f32,
                    g_pack,
                    cidx_long,
                    x_shared=True,
                    validate_inputs=False,
                    force_torch=self.force_torch,
                    return_telemetry=True,
                )
                self.dispatch_stats["fused_gate_up_silu_calls"] += 1
                self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
                self._record_fused_fwht(g_pack.use_hadamard, g_pack.shared_fwht, k_n=k_n)

                y_sorted = self._run_batched_e8_down_zero_sync(h_sorted, d_pack, cidx_long)
                if meta.kind == "tans_e8":
                    if meta.mode == "e8_1bit":
                        self.dispatch_stats["cold_tans_e8_fused"] += 3 * k_n
                    else:
                        self.dispatch_stats["cold_tans_e8_cache_hit"] += 3 * k_n
                else:
                    self.dispatch_stats["cold_e8_group"] += 3 * k_n

            return self._zero_sync_dispatcher.scatter_combine_sorted_outputs(plan, y_sorted)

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
            self._record_unfused_fwht(proj_tag, True, k_n=1, launches=1)
            z_t = v_proj * core_f32
            self._fast_kernels["e8_1p6bit_vec_gemv"][(grid_m, 1)](
                codes, self._base3_lut, rscales_c, x_rot, u_c, z_t, mean_1d, y_out,
                m, b_per_row, int(codes.numel()), r_rank, shift_val,
                n_pad, r_rank, r_rank, m,
                BLOCK_M=block_m, BLOCK_V=16, BLOCK_R=block_r, HAS_TOWER=True, HAS_BIAS=True,
                num_warps=4,
            )
            return y_out

        def _dequant_e8_fast_cuda(
            self,
            mode: str,
            codes: Any,
            row_scales_1d: Any,
            m_rows: int,
            b_per_row: int,
            shift_val: float,
            *,
            code_base_off: int = 0,
            num_bytes: int = 0,
        ) -> Any:
            """Pure-FP32 Triton E8 matrix dequant into shared L2-resident scratch (ZERO FP64, ZERO 20 MB temp allocs!)."""
            dev = row_scales_1d.device
            n_pad = int(b_per_row) * 8
            w_out = _get_shared_dequant_scratch(m_rows, n_pad, dev)
            block_m = 8
            block_v = 16
            grid = ((m_rows + block_m - 1) // block_m, (b_per_row + block_v - 1) // block_v)
            if mode == "e8_1p6bit":
                self._fast_kernels["dequant_e8_1p6bit"][grid](
                    codes,
                    self._base3_lut,
                    row_scales_1d,
                    w_out,
                    int(code_base_off),
                    int(m_rows),
                    int(b_per_row),
                    int(num_bytes if num_bytes > 0 else codes.numel()),
                    float(shift_val),
                    BLOCK_M=block_m,
                    BLOCK_V=block_v,
                    num_warps=4,
                )
            else:
                self._fast_kernels["dequant_e8_2bit"][grid](
                    codes,
                    row_scales_1d,
                    w_out,
                    int(code_base_off),
                    int(m_rows),
                    int(b_per_row),
                    float(shift_val),
                    BLOCK_M=block_m,
                    BLOCK_V=block_v,
                    num_warps=4,
                )
            self.dispatch_stats["prefill_triton_dequant_gemm"] += 1
            return w_out

        def _forward_warm_large_batch_cuda(
            self,
            wb_gt: _WarmBatchedTable,
            wb_up: _WarmBatchedTable,
            wb_dn: _WarmBatchedTable,
            eid: int,
            x_e: Any,
            x_e_bf16: Any,
        ) -> Any:
            """Fast CUDA `B_e >= 4` Warm expert prefill: 1 FP32 Triton dequant + cuBLAS GEMM per proj (ZERO FP64!)."""
            b_e = int(x_e.shape[0])
            dev = x_e.device
            ci_g = wb_gt.eid_to_cidx[eid]
            ci_u = wb_up.eid_to_cidx[eid]
            ci_d = wb_dn.eid_to_cidx[eid]
            shared_fwht = bool(self._warm_batched_shared_fwht and ci_g == ci_u and wb_gt.blk == wb_up.blk and wb_gt.n_pad == wb_up.n_pad)

            x_rot_g = self._get_batch_scratch("warm_lg_xrot_g", b_e, wb_gt.n_pad, dev)
            self._btk_blocked_fwht[(b_e, wb_gt.n_blks)](
                x_e, wb_gt.eff_signs_tbl[ci_g], x_rot_g,
                wb_gt.n_pad, wb_gt.n_pad, wb_gt.n_blks, wb_gt.blk,
                HAS_SIGNS=True, INVERSE=False, BLOCK_H=wb_gt.blk, LOG2_B=wb_gt.log2_b, INV_SQRT_B=wb_gt.inv_sqrt_b,
                num_warps=4,
            )
            if shared_fwht:
                x_rot_u = x_rot_g
            else:
                x_rot_u = self._get_batch_scratch("warm_lg_xrot_u", b_e, wb_up.n_pad, dev)
                self._btk_blocked_fwht[(b_e, wb_up.n_blks)](
                    x_e, wb_up.eff_signs_tbl[ci_u], x_rot_u,
                    wb_up.n_pad, wb_up.n_pad, wb_up.n_blks, wb_up.blk,
                    HAS_SIGNS=True, INVERSE=False, BLOCK_H=wb_up.blk, LOG2_B=wb_up.log2_b, INV_SQRT_B=wb_up.inv_sqrt_b,
                    num_warps=4,
                )
            self._record_fused_fwht(True, shared_fwht, k_n=b_e)

            w_g = self._dequant_e8_fast_cuda(
                "e8_2bit",
                wb_gt.codes_tbl,
                wb_gt.rscales_tbl[ci_g],
                wb_gt.m,
                wb_gt.b_per_row,
                wb_gt.shifts_cpu[ci_g],
                code_base_off=ci_g * wb_gt.m * wb_gt.b_per_row,
            )
            acc_g = F.linear(x_rot_g, w_g)
            if wb_gt.has_tower:
                xv_g = x_e_bf16 if x_e_bf16.dtype == wb_gt.v_tbl.dtype else x_e.to(wb_gt.v_tbl.dtype)
                z_g = F.linear(xv_g, wb_gt.v_tbl[ci_g])
                acc_g = acc_g + F.linear(z_g.to(wb_gt.u_tbl.dtype), wb_gt.u_tbl[ci_g]).to(torch.float32)

            w_u = self._dequant_e8_fast_cuda(
                "e8_2bit",
                wb_up.codes_tbl,
                wb_up.rscales_tbl[ci_u],
                wb_up.m,
                wb_up.b_per_row,
                wb_up.shifts_cpu[ci_u],
                code_base_off=ci_u * wb_up.m * wb_up.b_per_row,
            )
            acc_u = F.linear(x_rot_u, w_u)
            if wb_up.has_tower:
                xv_u = x_e_bf16 if x_e_bf16.dtype == wb_up.v_tbl.dtype else x_e.to(wb_up.v_tbl.dtype)
                z_u = F.linear(xv_u, wb_up.v_tbl[ci_u])
                acc_u = acc_u + F.linear(z_u.to(wb_up.u_tbl.dtype), wb_up.u_tbl[ci_u]).to(torch.float32)

            h_e = (self.act_fn(acc_g) * acc_u).contiguous()
            h_rot = self._get_batch_scratch("warm_lg_hrot", b_e, wb_dn.n_pad, dev)
            self._btk_blocked_fwht[(b_e, wb_dn.n_blks)](
                h_e, wb_dn.eff_signs_tbl[ci_d], h_rot,
                wb_dn.n_pad, wb_dn.n_pad, wb_dn.n_blks, wb_dn.blk,
                HAS_SIGNS=True, INVERSE=False, BLOCK_H=wb_dn.blk, LOG2_B=wb_dn.log2_b, INV_SQRT_B=wb_dn.inv_sqrt_b,
                num_warps=4,
            )
            self._record_unfused_fwht("down", True, k_n=b_e, launches=1)
            w_d = self._dequant_e8_fast_cuda(
                "e8_2bit",
                wb_dn.codes_tbl,
                wb_dn.rscales_tbl[ci_d],
                wb_dn.m,
                wb_dn.b_per_row,
                wb_dn.shifts_cpu[ci_d],
                code_base_off=ci_d * wb_dn.m * wb_dn.b_per_row,
            )
            y_e = F.linear(h_rot, w_d)
            if wb_dn.has_tower:
                z_d = F.linear(h_e.to(wb_dn.v_tbl.dtype), wb_dn.v_tbl[ci_d])
                y_e = y_e + F.linear(z_d.to(wb_dn.u_tbl.dtype), wb_dn.u_tbl[ci_d]).to(torch.float32)
            self.dispatch_stats["warm_e8"] += 3
            self.dispatch_stats["prefill_batched_e8_gemm"] += 3
            return y_e

        def _forward_cold_large_batch_cuda(
            self,
            pool_gt: _ColdBatchedPool,
            pool_up: _ColdBatchedPool,
            pool_dn: _ColdBatchedPool,
            g_gt: _ColdGroupPrepared,
            g_up: _ColdGroupPrepared,
            g_dn: _ColdGroupPrepared,
            eid: int,
            slot_gt: int,
            slot_up: int,
            slot_dn: int,
            x_e: Any,
            gt_mean: Any,
            gt_vproj: Any,
            up_mean: Any,
            up_vproj: Any,
        ) -> Any:
            """Fast CUDA `B_e >= 4` Cold expert prefill: FP32 Triton dequant from GPU pool + cuBLAS GEMM!"""
            b_e = int(x_e.shape[0])
            dev = x_e.device
            ci_g = pool_gt.eid_to_cidx[eid]
            ci_u = pool_up.eid_to_cidx[eid]
            ci_d = pool_dn.eid_to_cidx[eid]
            shared_fwht = bool(self._cold_batched_shared_fwht and ci_g == ci_u and pool_gt.blk == pool_up.blk and pool_gt.n_pad == pool_up.n_pad)

            x_rot_g = self._get_batch_scratch("cold_lg_xrot_g", b_e, pool_gt.n_pad, dev)
            self._btk_blocked_fwht[(b_e, pool_gt.n_blks)](
                x_e, pool_gt.eff_signs_tbl[ci_g], x_rot_g,
                pool_gt.n_pad, pool_gt.n_pad, pool_gt.n_blks, pool_gt.blk,
                HAS_SIGNS=True, INVERSE=False, BLOCK_H=pool_gt.blk, LOG2_B=pool_gt.log2_b, INV_SQRT_B=pool_gt.inv_sqrt_b,
                num_warps=4,
            )
            if shared_fwht:
                x_rot_u = x_rot_g
            else:
                x_rot_u = self._get_batch_scratch("cold_lg_xrot_u", b_e, pool_up.n_pad, dev)
                self._btk_blocked_fwht[(b_e, pool_up.n_blks)](
                    x_e, pool_up.eff_signs_tbl[ci_u], x_rot_u,
                    pool_up.n_pad, pool_up.n_pad, pool_up.n_blks, pool_up.blk,
                    HAS_SIGNS=True, INVERSE=False, BLOCK_H=pool_up.blk, LOG2_B=pool_up.log2_b, INV_SQRT_B=pool_up.inv_sqrt_b,
                    num_warps=4,
                )
            self._record_fused_fwht(True, shared_fwht, k_n=b_e)

            w_g = self._dequant_e8_fast_cuda(
                pool_gt.e8_mode,
                pool_gt.pool_u8,
                pool_gt.rscales_tbl[ci_g],
                pool_gt.m,
                pool_gt.b_per_row,
                pool_gt.shifts_cpu[ci_g],
                code_base_off=slot_gt * pool_gt.num_bytes,
                num_bytes=pool_gt.num_bytes,
            )
            acc_g = F.linear(x_rot_g, w_g) + gt_mean
            acc_g = acc_g + F.linear((gt_vproj * pool_gt.cores_tbl[ci_g]).to(pool_gt.u_shared.dtype), pool_gt.u_shared).to(torch.float32)

            w_u = self._dequant_e8_fast_cuda(
                pool_up.e8_mode,
                pool_up.pool_u8,
                pool_up.rscales_tbl[ci_u],
                pool_up.m,
                pool_up.b_per_row,
                pool_up.shifts_cpu[ci_u],
                code_base_off=slot_up * pool_up.num_bytes,
                num_bytes=pool_up.num_bytes,
            )
            acc_u = F.linear(x_rot_u, w_u) + up_mean
            acc_u = acc_u + F.linear((up_vproj * pool_up.cores_tbl[ci_u]).to(pool_up.u_shared.dtype), pool_up.u_shared).to(torch.float32)

            h_e = (self.act_fn(acc_g) * acc_u).contiguous()
            h_bf = h_e.to(g_dn.w_mean_bf16.dtype)
            dn_mean = F.linear(h_bf, g_dn.w_mean_bf16).to(torch.float32)
            dn_vproj = (h_bf @ g_dn.v_shared_bf16).to(torch.float32)

            h_rot = self._get_batch_scratch("cold_lg_hrot", b_e, pool_dn.n_pad, dev)
            self._btk_blocked_fwht[(b_e, pool_dn.n_blks)](
                h_e, pool_dn.eff_signs_tbl[ci_d], h_rot,
                pool_dn.n_pad, pool_dn.n_pad, pool_dn.n_blks, pool_dn.blk,
                HAS_SIGNS=True, INVERSE=False, BLOCK_H=pool_dn.blk, LOG2_B=pool_dn.log2_b, INV_SQRT_B=pool_dn.inv_sqrt_b,
                num_warps=4,
            )
            self._record_unfused_fwht("down", True, k_n=b_e, launches=1)
            w_d = self._dequant_e8_fast_cuda(
                pool_dn.e8_mode,
                pool_dn.pool_u8,
                pool_dn.rscales_tbl[ci_d],
                pool_dn.m,
                pool_dn.b_per_row,
                pool_dn.shifts_cpu[ci_d],
                code_base_off=slot_dn * pool_dn.num_bytes,
                num_bytes=pool_dn.num_bytes,
            )
            y_e = F.linear(h_rot, w_d) + dn_mean
            y_e = y_e + F.linear((dn_vproj * pool_dn.cores_tbl[ci_d]).to(pool_dn.u_shared.dtype), pool_dn.u_shared).to(torch.float32)
            self.dispatch_stats["prefill_batched_e8_gemm"] += 3
            return y_e

        def _mm_e8_prefill_gemm(self, x_f32: Any, pkg: PackedE8Weight) -> Any:
            """Multi-token `B_e >= 2` batched E8 prefill GEMM: decodes weight ONCE and runs 1 GEMM (`< 1e-5` parity!)."""
            b_e = int(x_f32.shape[0])
            mode = str(pkg.mode)
            if (
                b_e < 2
                or mode not in SUPPORTED_E8_FUSED_MODES
                or getattr(pkg, "dual_pkg", None) is not None
                or getattr(pkg, "so8_rot_q", None) is not None
                or getattr(pkg, "spin8_u_left_fp8", None) is not None
                or getattr(pkg, "block_nz_mask_u8", None) is not None
            ):
                return self._e8_gemv_zero_bounce(x_f32, pkg)

            dev = x_f32.device
            m_rows, n_cols = int(pkg.orig_shape[0]), int(pkg.orig_shape[1])
            n_pad = int(pkg.padded_in_features)
            b_per_row = n_pad // 8

            if pkg.col_scales_fp16 is not None:
                inv_c = 1.0 / pkg.col_scales_fp16.to(device=dev, dtype=torch.float32).clamp_min(1e-6)
                x_pre = x_f32 * inv_c.unsqueeze(0)
            else:
                x_pre = x_f32
            if n_pad > n_cols:
                x_pre = F.pad(x_pre, (0, n_pad - n_cols), value=0.0)
            if pkg.use_hadamard:
                signs = self._get_cached_fwht_signs(n_pad, int(pkg.hadamard_seed), dev).to(torch.float32)
                x_rot = _blocked_fwht_batched_device(
                    x_pre, signs.unsqueeze(0).expand(b_e, n_pad), block_h=int(pkg.fwht_block_size)
                )
            else:
                x_rot = x_pre

            codes = pkg.packed_codes.to(device=dev)
            cubic_g = float(getattr(pkg, "cubic_gamma", 0.0) or 0.0)
            if (
                self._use_fast_native_triton
                and dev.type == "cuda"
                and cubic_g == 0.0
                and mode in ("e8_1p6bit", "e8_2bit")
                and f"dequant_{mode}" in self._fast_kernels
            ):
                if mode == "e8_2bit" and codes.dtype == torch.uint8 and int(codes.numel()) == 2 * m_rows * b_per_row:
                    codes = codes.contiguous().view(torch.uint16)
                w_rot = self._dequant_e8_fast_cuda(
                    mode,
                    codes.contiguous(),
                    pkg.row_scales.to(device=dev).reshape(m_rows).contiguous(),
                    m_rows,
                    b_per_row,
                    float(pkg.shift_val),
                    num_bytes=int(codes.numel()),
                )
            else:
                if mode == "e8_1p6bit":
                    codes_b = codes.to(torch.uint8).reshape(1, -1)
                elif mode == "e8_2bit":
                    if codes.dtype == torch.uint8 and int(codes.numel()) == 2 * m_rows * b_per_row:
                        codes = codes.contiguous().view(torch.uint16)
                    codes_b = codes.reshape(1, m_rows, b_per_row)
                else:
                    codes_b = codes.to(torch.uint8).reshape(1, m_rows, b_per_row)

                w_rot = _decode_e8_codes_batched_device(
                    codes_b,
                    pkg.row_scales.to(device=dev, dtype=torch.float32).reshape(1, m_rows),
                    mode=mode,
                    m=m_rows,
                    b_per_row=b_per_row,
                    shift_val=float(pkg.shift_val),
                    cubic_gamma=cubic_g,
                    shell_radii=getattr(pkg, "shell_radii", None),
                )[0]
            y = F.linear(x_rot, w_rot)
            if pkg.u_tower_bf16 is not None and pkg.v_tower_bf16 is not None:
                v_t = pkg.v_tower_bf16.to(device=dev, dtype=torch.float32)
                u_t = pkg.u_tower_bf16.to(device=dev, dtype=torch.float32)
                y = y + F.linear(F.linear(x_f32, v_t), u_t)
            self.dispatch_stats["prefill_batched_e8_gemm"] += 1
            return y

        def _mm_hero(self, pkg: Any, x_f32: Any) -> Any:
            self.dispatch_stats["hero_nvfp4_svd"] += 1
            if int(x_f32.shape[0]) >= 4:
                # Decode Hero NVFP4 + SVD matrix ONCE for the whole prefill batch instead of B_e separate GEMVs!
                w_hat = ActivationWeightedHessianSVDTower.reconstruct(pkg).to(device=x_f32.device, dtype=torch.float32)
                self.dispatch_stats["prefill_batched_hero_gemm"] += 1
                return F.linear(x_f32, w_hat)
            return ActivationWeightedHessianSVDTower.matmul(pkg, x_f32, force_torch=self.force_torch)

        def _mm_warm(self, pkg: Any, x_f32: Any, *, proj_tag: str = "down") -> Any:
            if isinstance(pkg, PackedE8Weight):
                self.dispatch_stats["warm_e8"] += 1
                self._record_unfused_fwht(proj_tag, bool(pkg.use_hadamard), k_n=1, launches=1)
                if int(x_f32.shape[0]) >= 2:
                    return self._mm_e8_prefill_gemm(x_f32, pkg)
                return self._e8_gemv_zero_bounce(x_f32, pkg)
            self.dispatch_stats["warm_nvfp4_svd"] += 1
            if int(x_f32.shape[0]) >= 4:
                w_hat = ActivationWeightedHessianSVDTower.reconstruct(pkg).to(device=x_f32.device, dtype=torch.float32)
                self.dispatch_stats["prefill_batched_hero_gemm"] += 1
                return F.linear(x_f32, w_hat)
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

            b_e = int(x_f32.shape[0])
            if grp.kind == "tans_e8":
                tans_pkg: PackedTANSE8Weight = pe.residual_tans_e8
                self._record_unfused_fwht(proj_tag, bool(tans_pkg.e8_template.use_hadamard), k_n=1, launches=1)
                if tans_pkg.e8_template.mode == "e8_1bit":
                    self.dispatch_stats["cold_tans_e8_fused"] += 1
                    if b_e >= 2 and tans_pkg.dual_tans is None:
                        codes = self._get_or_decode_cold_codes_e8_1bit(proj_tag, eid, tans_pkg.tans_stream)
                        restored_1b = dataclasses.replace(tans_pkg.e8_template, packed_codes=codes)
                        res_out = self._mm_e8_prefill_gemm(x_f32, restored_1b)
                    else:
                        if (
                            self._uniform_zero_sync_tier == "cold"
                            and not self._cold_all_cached_ready
                            and self.cold_decode_cache_slots >= 3 * len(self._cold_zero_sync_eids)
                            and (proj_tag, eid) not in self._cold_code_cache
                        ):
                            self._get_or_decode_cold_codes_e8_1bit(proj_tag, eid, tans_pkg.tans_stream)
                        res_out = triton_fused_tans_e8_gemv(x_f32, tans_pkg, force_torch=self.force_torch)
                else:
                    restored_e8 = self._decode_tans_to_e8(proj_tag, eid, tans_pkg)
                    if b_e >= 2:
                        res_out = self._mm_e8_prefill_gemm(x_f32, restored_e8)
                    else:
                        res_out = self._e8_gemv_zero_bounce(x_f32, restored_e8)
            else:
                self.dispatch_stats["cold_e8_group"] += 1
                self._record_unfused_fwht(proj_tag, bool(pe.residual_e8.use_hadamard), k_n=1, launches=1)
                if b_e >= 2:
                    res_out = self._mm_e8_prefill_gemm(x_f32, pe.residual_e8)
                else:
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

            # Wave 24B Fast Path 1: True Zero-Sync (`sync_calls == 0`) single-token B=1 decode on uniform/all-cached tiers!
            if n_tokens == 1 and self._can_zero_sync_uniform_b1(x_flat.device, idx_2d.device, w_2d.device):
                x_f32 = x_flat.to(torch.float32).contiguous()
                final_acc = self._forward_zero_sync_uniform_b1(x_f32, idx_2d, w_2d)
                return final_acc.reshape(orig_shape).to(dtype=out_dtype)

            final_acc = torch.zeros((n_tokens, orig_shape[-1]), dtype=torch.float32, device=x_flat.device)
            can_fuse_silu = bool(self.use_fused_gate_up_silu and self.hidden_act == "silu")

            # Fast path for single-token interactive decode (B*T == 1, 1 D2H sync + fused batched E8!)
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
                warm_cpu_fused_eids: list[int] = []
                warm_cpu_fused_ws: list[float] = []
                cold_batch_eids: list[int] = []
                cold_batch_ws: list[float] = []
                cold_cpu_fused_eids: list[int] = []
                cold_cpu_fused_ws: list[float] = []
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
                        elif (
                            can_fuse_silu
                            and self._warm_fused_pack is not None
                            and eid in self._warm_fused_eid_to_cidx
                            and eid in self.warm_down
                        ):
                            warm_cpu_fused_eids.append(eid)
                            warm_cpu_fused_ws.append(wt)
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
                            up_out = self._mm_warm(self.warm_up[eid], x_f32, proj_tag="up")
                            if eid in self.warm_gate:
                                gate_out = self._mm_warm(self.warm_gate[eid], x_f32, proj_tag="gate")
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_warm(self.warm_down[eid], h_e, proj_tag="down")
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
                        elif (
                            can_fuse_silu
                            and self._cold_fused_meta is not None
                            and eid in self._cold_fused_meta.eid_to_cidx
                            and has_cold_dn
                            and eid in self.cold_e8_down.experts
                        ):
                            cold_cpu_fused_eids.append(eid)
                            cold_cpu_fused_ws.append(wt)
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
                        self._record_unfused_fwht("up", bool(self.cold_e8_up[eid].use_hadamard))
                        up_out = self._e8_gemv_zero_bounce(x_f32, self.cold_e8_up[eid])
                        if isinstance(self.cold_e8_gate, dict) and eid in self.cold_e8_gate:
                            self._record_unfused_fwht("gate", bool(self.cold_e8_gate[eid].use_hadamard))
                            gate_out = self._e8_gemv_zero_bounce(x_f32, self.cold_e8_gate[eid])
                            h_e = self.act_fn(gate_out) * up_out
                        else:
                            h_e = self.act_fn(up_out)
                        self._record_unfused_fwht("down", bool(self.cold_e8_down[eid].use_hadamard))
                        y_e = self._e8_gemv_zero_bounce(h_e, self.cold_e8_down[eid])
                        final_acc.add_(y_e, alpha=wt)
                    else:
                        y_e = self._forward_cold_fallback(eid, x_f32)
                        final_acc.add_(y_e, alpha=wt)

                # Execute ALL active Warm E8-2bit experts on CUDA via Wave 24B Fused `Gate+Up+SiLU` (or unfused fallback)
                if warm_batch_eids:
                    assert wb_up is not None and wb_gt is not None and wb_dn is not None and x_bf16 is not None
                    use_triton_fused_warm = bool(
                        can_fuse_silu and "fused_batched_warm_e8_2bit_gate_up_silu" in self._fast_kernels
                    )
                    if len(warm_batch_eids) == 1 and not use_triton_fused_warm:
                        eid0, wt0 = warm_batch_eids[0], warm_batch_ws[0]
                        up_out = self._mm_warm_1tok_fast("up", eid0, x_f32, x_bf16, "up")
                        gate_out = self._mm_warm_1tok_fast("gate", eid0, x_f32, x_bf16, "gate")
                        h_e = self.act_fn(gate_out) * up_out
                        y_e = self._mm_warm_1tok_fast("down", eid0, h_e, h_e.to(self.compute_dtype), "down")
                        final_acc.add_(y_e, alpha=wt0)
                    else:
                        wc_up = [wb_up.eid_to_cidx[e] for e in warm_batch_eids]
                        if self._warm_identical_cidx:
                            cidx_up_t = torch.tensor(wc_up, dtype=torch.int32, device=dev)
                            cidx_up_l = cidx_up_t.to(torch.long)
                            cidx_gt_t = cidx_dn_t = cidx_up_t
                            cidx_gt_l = cidx_dn_l = cidx_up_l
                        else:
                            wc_gt = [wb_gt.eid_to_cidx[e] for e in warm_batch_eids]
                            wc_dn = [wb_dn.eid_to_cidx[e] for e in warm_batch_eids]
                            cidx_up_t = torch.tensor(wc_up, dtype=torch.int32, device=dev)
                            cidx_up_l = cidx_up_t.to(torch.long)
                            cidx_gt_t = cidx_up_t if wc_gt == wc_up else torch.tensor(wc_gt, dtype=torch.int32, device=dev)
                            cidx_gt_l = cidx_up_l if wc_gt == wc_up else cidx_gt_t.to(torch.long)
                            cidx_dn_t = cidx_up_t if wc_dn == wc_up else torch.tensor(wc_dn, dtype=torch.int32, device=dev)
                            cidx_dn_l = cidx_up_l if wc_dn == wc_up else cidx_dn_t.to(torch.long)
                        if use_triton_fused_warm:
                            h_w = self._run_warm_batched_fused_gate_up_silu_triton(
                                wb_gt, wb_up, cidx_gt_t, cidx_up_t, cidx_gt_l, cidx_up_l,
                                x_f32, x_bf16, x_shared=True,
                            )
                        else:
                            y_w_up = self._run_warm_batched_proj(
                                wb_up, cidx_up_t, cidx_up_l, x_f32, x_bf16,
                                x_shared=True, out_name="warm_up", proj_tag="up",
                            )
                            y_w_gt = self._run_warm_batched_proj(
                                wb_gt, cidx_gt_t, cidx_gt_l, x_f32, x_bf16,
                                x_shared=True, out_name="warm_gt", proj_tag="gate",
                            )
                            h_w = (self.act_fn(y_w_gt) * y_w_up).contiguous()
                        y_w_dn = self._run_warm_batched_proj(
                            wb_dn, cidx_dn_t, cidx_dn_l, h_w, h_w.to(self.compute_dtype),
                            x_shared=False, out_name="warm_dn", proj_tag="down",
                        )
                        w_vec = torch.tensor(warm_batch_ws, dtype=torch.float32, device=dev)
                        final_acc.add_(torch.matmul(w_vec.unsqueeze(0), y_w_dn))

                # Wave 24B CPU/general fused Warm E8 `Gate+Up+SiLU` batch
                if warm_cpu_fused_eids:
                    h_w = self._run_warm_fused_gate_up_cpu(x_f32, warm_cpu_fused_eids, x_shared=True)
                    for j, (eid, wt) in enumerate(zip(warm_cpu_fused_eids, warm_cpu_fused_ws)):
                        y_e = self._mm_warm(self.warm_down[eid], h_w[j : j + 1], proj_tag="down")
                        final_acc.add_(y_e, alpha=wt)

                # Execute ALL active Cold E8-1.6bit / E8-2bit experts on CUDA via Wave 24B Fused `Gate+Up+SiLU`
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

                    fused_cold_key = (
                        "fused_batched_cold_e8_2bit_gate_up_silu"
                        if (cold_pool_gt.e8_mode == "e8_2bit" and cold_pool_up.e8_mode == "e8_2bit")
                        else "fused_batched_cold_e8_1p6bit_gate_up_silu"
                    )
                    use_triton_fused_cold = bool(
                        can_fuse_silu
                        and cold_pool_gt.e8_mode == cold_pool_up.e8_mode
                        and fused_cold_key in self._fast_kernels
                    )
                    max_chunk = min(cold_pool_up.max_slots, cold_pool_gt.max_slots, cold_pool_dn.max_slots)
                    for ch0 in range(0, len(cold_batch_eids), max_chunk):
                        sub_eids = cold_batch_eids[ch0 : ch0 + max_chunk]
                        sub_ws = cold_batch_ws[ch0 : ch0 + max_chunk]
                        k_sub = len(sub_eids)
                        # Batch-ensure GPU slab slots (1-launch batched GPU tANS decode on multi-misses!)
                        # and pack ALL int32 indices (`cidx` + `slots_gt` + `slots_up` + `slots_dn`) in 1 single H2D!
                        slots_gt = self._ensure_cold_pool_slots(cold_pool_gt, sub_eids)
                        slots_up = self._ensure_cold_pool_slots(cold_pool_up, sub_eids)
                        slots_dn = self._ensure_cold_pool_slots(cold_pool_dn, sub_eids)
                        cc_up = [cold_pool_up.eid_to_cidx[e] for e in sub_eids]
                        if self._cold_identical_cidx:
                            pack_i32 = torch.tensor(
                                cc_up + slots_gt + slots_up + slots_dn, dtype=torch.int32, device=dev
                            )
                            cidx_up_t = cidx_gt_t = cidx_dn_t = pack_i32[:k_sub]
                            slot_gt_t = pack_i32[k_sub : 2 * k_sub]
                            slot_up_t = pack_i32[2 * k_sub : 3 * k_sub]
                            slot_dn_t = pack_i32[3 * k_sub : 4 * k_sub]
                        else:
                            cc_gt = [cold_pool_gt.eid_to_cidx[e] for e in sub_eids]
                            cc_dn = [cold_pool_dn.eid_to_cidx[e] for e in sub_eids]
                            pack_i32 = torch.tensor(
                                cc_up + cc_gt + cc_dn + slots_gt + slots_up + slots_dn,
                                dtype=torch.int32,
                                device=dev,
                            )
                            cidx_up_t = pack_i32[:k_sub]
                            cidx_gt_t = cidx_up_t if cc_gt == cc_up else pack_i32[k_sub : 2 * k_sub]
                            cidx_dn_t = cidx_up_t if cc_dn == cc_up else pack_i32[2 * k_sub : 3 * k_sub]
                            slot_gt_t = pack_i32[3 * k_sub : 4 * k_sub]
                            slot_up_t = pack_i32[4 * k_sub : 5 * k_sub]
                            slot_dn_t = pack_i32[5 * k_sub : 6 * k_sub]

                        if use_triton_fused_cold:
                            h_c_f32 = self._run_cold_batched_fused_gate_up_silu_triton(
                                cold_pool_gt, cold_pool_up, sub_eids, cidx_gt_t, cidx_up_t,
                                x_f32, gt_mean_1, gt_vproj_1, up_mean_1, up_vproj_1,
                                x_shared=True,
                                precomputed_slot_gt_t=slot_gt_t,
                                precomputed_slot_up_t=slot_up_t,
                            )
                        else:
                            y_c_up = self._run_cold_batched_proj(
                                cold_pool_up, sub_eids, cidx_up_t, x_f32, up_mean_1, up_vproj_1,
                                x_shared=True, out_name="cold_up", proj_tag="up",
                                precomputed_slot_t=slot_up_t,
                            )
                            y_c_gt = self._run_cold_batched_proj(
                                cold_pool_gt, sub_eids, cidx_gt_t, x_f32, gt_mean_1, gt_vproj_1,
                                x_shared=True, out_name="cold_gt", proj_tag="gate",
                                precomputed_slot_t=slot_gt_t,
                            )
                            h_c_f32 = (self.act_fn(y_c_gt) * y_c_up).contiguous()
                        h_c_bf = h_c_f32.to(g_dn.w_mean_bf16.dtype)
                        dn_means = F.linear(h_c_bf, g_dn.w_mean_bf16).to(torch.float32)
                        dn_vprojs = (h_c_bf @ g_dn.v_shared_bf16).to(torch.float32)
                        y_c_dn = self._run_cold_batched_proj(
                            cold_pool_dn, sub_eids, cidx_dn_t, h_c_f32, dn_means, dn_vprojs,
                            x_shared=False, out_name="cold_dn", proj_tag="down",
                            precomputed_slot_t=slot_dn_t,
                        )
                        w_vec = torch.tensor(sub_ws, dtype=torch.float32, device=dev)
                        final_acc.add_(torch.matmul(w_vec.unsqueeze(0), y_c_dn))

                # Wave 24B CPU/general fused Cold E8 (`e8_1p6bit` & `e8_1bit` & `e8_2bit`) `Gate+Up+SiLU` batch
                if cold_cpu_fused_eids:
                    g_up = self.cold_e8_up
                    g_gt = self.cold_e8_gate
                    g_dn = self.cold_e8_down
                    assert isinstance(g_up, _ColdGroupPrepared) and isinstance(g_gt, _ColdGroupPrepared) and isinstance(g_dn, _ColdGroupPrepared)
                    if up_mean_1 is None:
                        x_c = x_bf16 if (x_bf16 is not None and x_bf16.dtype == g_up.w_mean_bf16.dtype) else x_f32.to(g_up.w_mean_bf16.dtype)
                        up_mean_1 = F.linear(x_c, g_up.w_mean_bf16).to(torch.float32)
                        up_vproj_1 = (x_c @ g_up.v_shared_bf16).to(torch.float32)
                    if gt_mean_1 is None:
                        x_c = x_bf16 if (x_bf16 is not None and x_bf16.dtype == g_gt.w_mean_bf16.dtype) else x_f32.to(g_gt.w_mean_bf16.dtype)
                        gt_mean_1 = F.linear(x_c, g_gt.w_mean_bf16).to(torch.float32)
                        gt_vproj_1 = (x_c @ g_gt.v_shared_bf16).to(torch.float32)
                    h_c = self._run_cold_fused_gate_up_cpu(
                        x_f32, cold_cpu_fused_eids, gt_mean_1, gt_vproj_1, up_mean_1, up_vproj_1, x_shared=True,
                    )
                    h_c_bf = h_c.to(g_dn.w_mean_bf16.dtype)
                    dn_means = F.linear(h_c_bf, g_dn.w_mean_bf16).to(torch.float32)
                    dn_vprojs = (h_c_bf @ g_dn.v_shared_bf16).to(torch.float32)
                    for j, (eid, wt) in enumerate(zip(cold_cpu_fused_eids, cold_cpu_fused_ws)):
                        y_e = self._mm_cold_prepared(
                            g_dn, "down", eid, h_c[j : j + 1],
                            precomputed_mean_out=dn_means[j : j + 1],
                            precomputed_v_proj=dn_vprojs[j : j + 1],
                        )
                        final_acc.add_(y_e, alpha=wt)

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

                if self._uniform_zero_sync_tier == "cold" and not self._cold_all_cached_ready:
                    self._maybe_promote_cold_zero_sync()

                return final_acc.reshape(orig_shape).to(dtype=out_dtype)

            # Multi-token prefill / batched path:
            dev = x_flat.device
            flat_eids = idx_2d.reshape(-1)
            flat_ws = w_2d.reshape(-1).to(torch.float32)
            flat_toks = torch.arange(n_tokens, device=dev, dtype=torch.long).repeat_interleave(top_k)

            valid = (flat_eids >= 0) & (flat_eids < self.num_experts) & (flat_ws != 0.0)
            if not bool(valid.any().item()):
                return final_acc.reshape(orig_shape).to(dtype=out_dtype)

            v_eids = flat_eids[valid]
            v_ws = flat_ws[valid]
            v_toks = flat_toks[valid]
            x_all_f32 = x_flat.to(torch.float32).contiguous()

            has_cold_up = isinstance(self.cold_e8_up, _ColdGroupPrepared)
            has_cold_gt = isinstance(self.cold_e8_gate, _ColdGroupPrepared)
            has_cold_dn = isinstance(self.cold_e8_down, _ColdGroupPrepared)
            all_up_mean = all_up_vproj = None
            all_gt_mean = all_gt_vproj = None

            use_fast = bool(self._use_fast_native_triton and dev.type == "cuda")
            if use_fast:
                cold_pool_up = self.cold_e8_up.batched_pool if has_cold_up else None
                cold_pool_gt = self.cold_e8_gate.batched_pool if has_cold_gt else None
                cold_pool_dn = self.cold_e8_down.batched_pool if has_cold_dn else None
                can_batch_cold = bool(
                    cold_pool_up is not None and cold_pool_gt is not None and cold_pool_dn is not None
                )
                wb_up = self._warm_batched.get("up")
                wb_gt = self._warm_batched.get("gate")
                wb_dn = self._warm_batched.get("down")
                can_batch_warm = bool(wb_up is not None and wb_gt is not None and wb_dn is not None)
                can_deq_e8_2bit = "dequant_e8_2bit" in self._fast_kernels
                can_deq_e8_1p6 = "dequant_e8_1p6bit" in self._fast_kernels

                # Single tiny D2H sync for active routing pairs (eliminates 100+ GPU `v_eids == eid` mask scans!)
                n_pairs = int(v_eids.numel())
                pair_cat = torch.cat((v_eids.to(torch.int32), v_toks.to(torch.int32)), dim=0).tolist()
                eids_host = pair_cat[:n_pairs]
                toks_host = pair_cat[n_pairs:]

                eid_to_pidxs: dict[int, list[int]] = {}
                eid_to_toks: dict[int, list[int]] = {}
                for p_i in range(n_pairs):
                    e_i = eids_host[p_i]
                    if e_i in eid_to_pidxs:
                        eid_to_pidxs[e_i].append(p_i)
                        eid_to_toks[e_i].append(toks_host[p_i])
                    else:
                        eid_to_pidxs[e_i] = [p_i]
                        eid_to_toks[e_i] = [toks_host[p_i]]

                warm_small_eids: list[int] = []
                warm_small_toks: list[int] = []
                warm_small_pidxs: list[int] = []
                warm_small_unique = 0
                warm_large_eids: list[int] = []
                cold_small_groups: list[tuple[int, list[int], list[int]]] = []
                cold_large_eids: list[int] = []
                hero_eids: list[int] = []
                other_eids: list[int] = []

                for eid, pidxs in eid_to_pidxs.items():
                    toks_e = eid_to_toks[eid]
                    b_e = len(pidxs)
                    if eid in self.hero_up:
                        hero_eids.append(eid)
                    elif (
                        can_batch_warm
                        and eid in wb_up.eid_to_cidx
                        and eid in wb_gt.eid_to_cidx
                        and eid in wb_dn.eid_to_cidx
                    ):
                        if b_e >= 12 and can_deq_e8_2bit:
                            warm_large_eids.append(eid)
                        else:
                            warm_small_unique += 1
                            for ti, pi in zip(toks_e, pidxs):
                                warm_small_eids.append(eid)
                                warm_small_toks.append(ti)
                                warm_small_pidxs.append(pi)
                    elif (
                        can_batch_cold
                        and eid in cold_pool_up.eid_to_cidx
                        and eid in cold_pool_gt.eid_to_cidx
                        and eid in cold_pool_dn.eid_to_cidx
                    ):
                        can_deq_cold = (
                            can_deq_e8_2bit if cold_pool_up.e8_mode == "e8_2bit" else can_deq_e8_1p6
                        ) and (cold_pool_up.e8_mode == cold_pool_gt.e8_mode == cold_pool_dn.e8_mode)
                        if b_e >= 12 and can_deq_cold:
                            cold_large_eids.append(eid)
                        else:
                            cold_small_groups.append((eid, toks_e, pidxs))
                    else:
                        other_eids.append(eid)

                # 1. Batched Small-Batch Warm (`B_e <= 3`): ALL pairs in 1 fused Gate+Up+SiLU + 1 Down launch!
                if warm_small_eids:
                    assert wb_up is not None and wb_gt is not None and wb_dn is not None
                    k_w = len(warm_small_eids)
                    self.dispatch_stats["total_expert_calls"] += warm_small_unique
                    self.dispatch_stats["prefill_triton_batched_warm_pairs"] += k_w
                    wc_up = [wb_up.eid_to_cidx[e] for e in warm_small_eids]
                    if self._warm_identical_cidx:
                        pack_w = torch.tensor(
                            warm_small_toks + warm_small_pidxs + wc_up, dtype=torch.int64, device=dev
                        )
                        w_tok_t = pack_w[:k_w]
                        w_pair_t = pack_w[k_w : 2 * k_w]
                        cidx_up_l = pack_w[2 * k_w : 3 * k_w]
                        cidx_up_t = cidx_up_l.to(torch.int32)
                        cidx_gt_t = cidx_dn_t = cidx_up_t
                        cidx_gt_l = cidx_dn_l = cidx_up_l
                    else:
                        wc_gt = [wb_gt.eid_to_cidx[e] for e in warm_small_eids]
                        wc_dn = [wb_dn.eid_to_cidx[e] for e in warm_small_eids]
                        pack_w = torch.tensor(
                            warm_small_toks + warm_small_pidxs + wc_up + wc_gt + wc_dn,
                            dtype=torch.int64,
                            device=dev,
                        )
                        w_tok_t = pack_w[:k_w]
                        w_pair_t = pack_w[k_w : 2 * k_w]
                        cidx_up_l = pack_w[2 * k_w : 3 * k_w]
                        cidx_gt_l = cidx_up_l if wc_gt == wc_up else pack_w[3 * k_w : 4 * k_w]
                        cidx_dn_l = cidx_up_l if wc_dn == wc_up else pack_w[4 * k_w : 5 * k_w]
                        cidx_up_t = cidx_up_l.to(torch.int32)
                        cidx_gt_t = cidx_up_t if wc_gt == wc_up else cidx_gt_l.to(torch.int32)
                        cidx_dn_t = cidx_up_t if wc_dn == wc_up else cidx_dn_l.to(torch.int32)

                    x_w = x_all_f32.index_select(0, w_tok_t).contiguous()
                    x_w_bf = x_w.to(self.compute_dtype)
                    use_triton_fused_warm = bool(
                        can_fuse_silu and "fused_batched_warm_e8_2bit_gate_up_silu" in self._fast_kernels
                    )
                    if use_triton_fused_warm:
                        h_w = self._run_warm_batched_fused_gate_up_silu_triton(
                            wb_gt, wb_up, cidx_gt_t, cidx_up_t, cidx_gt_l, cidx_up_l,
                            x_w, x_w_bf, x_shared=False,
                        )
                    else:
                        y_w_up = self._run_warm_batched_proj(
                            wb_up, cidx_up_t, cidx_up_l, x_w, x_w_bf,
                            x_shared=False, out_name="warm_up", proj_tag="up",
                        )
                        y_w_gt = self._run_warm_batched_proj(
                            wb_gt, cidx_gt_t, cidx_gt_l, x_w, x_w_bf,
                            x_shared=False, out_name="warm_gt", proj_tag="gate",
                        )
                        h_w = (self.act_fn(y_w_gt) * y_w_up).contiguous()
                    y_w_dn = self._run_warm_batched_proj(
                        wb_dn, cidx_dn_t, cidx_dn_l, h_w, h_w.to(self.compute_dtype),
                        x_shared=False, out_name="warm_dn", proj_tag="down",
                    )
                    final_acc.index_add_(0, w_tok_t, y_w_dn * v_ws.index_select(0, w_pair_t).unsqueeze(-1))

                # 2. Large-Batch Warm (`B_e >= 4`): Pure-FP32 Triton dequant + cuBLAS GEMM (ZERO FP64!)
                if warm_large_eids:
                    assert wb_up is not None and wb_gt is not None and wb_dn is not None
                    wl_toks_flat: list[int] = []
                    wl_pidxs_flat: list[int] = []
                    wl_spans: list[tuple[int, int, int]] = []
                    for eid in warm_large_eids:
                        s0 = len(wl_toks_flat)
                        wl_toks_flat.extend(eid_to_toks[eid])
                        wl_pidxs_flat.extend(eid_to_pidxs[eid])
                        wl_spans.append((eid, s0, len(wl_toks_flat)))
                    tot_wl = len(wl_toks_flat)
                    pack_wl = torch.tensor(wl_toks_flat + wl_pidxs_flat, dtype=torch.long, device=dev)
                    wl_tok_all = pack_wl[:tot_wl]
                    wl_pair_all = pack_wl[tot_wl:]
                    for eid, s0, s1 in wl_spans:
                        self.dispatch_stats["total_expert_calls"] += 1
                        t_sel = wl_tok_all[s0:s1]
                        p_sel = wl_pair_all[s0:s1]
                        x_e = x_all_f32.index_select(0, t_sel).contiguous()
                        y_e = self._forward_warm_large_batch_cuda(
                            wb_gt, wb_up, wb_dn, eid, x_e, x_e.to(self.compute_dtype)
                        )
                        final_acc.index_add_(0, t_sel, y_e * v_ws.index_select(0, p_sel).unsqueeze(-1))

                # 3. Cold Batched (`cold_small` + `cold_large`): 1 batched GPU tANS decode + 1 fused Triton / cuBLAS!
                if cold_small_groups or cold_large_eids:
                    assert cold_pool_up is not None and cold_pool_gt is not None and cold_pool_dn is not None
                    g_up = self.cold_e8_up
                    g_gt = self.cold_e8_gate
                    g_dn = self.cold_e8_down
                    x_c_up = x_all_f32.to(g_up.w_mean_bf16.dtype)
                    all_up_mean = F.linear(x_c_up, g_up.w_mean_bf16).to(torch.float32)
                    all_up_vproj = (x_c_up @ g_up.v_shared_bf16).to(torch.float32)
                    x_c_gt = x_c_up if g_gt.w_mean_bf16.dtype == g_up.w_mean_bf16.dtype else x_all_f32.to(g_gt.w_mean_bf16.dtype)
                    all_gt_mean = F.linear(x_c_gt, g_gt.w_mean_bf16).to(torch.float32)
                    all_gt_vproj = (x_c_gt @ g_gt.v_shared_bf16).to(torch.float32)

                    max_chunk = min(cold_pool_up.max_slots, cold_pool_gt.max_slots, cold_pool_dn.max_slots)
                    fused_cold_key = (
                        "fused_batched_cold_e8_2bit_gate_up_silu"
                        if (cold_pool_gt.e8_mode == "e8_2bit" and cold_pool_up.e8_mode == "e8_2bit")
                        else "fused_batched_cold_e8_1p6bit_gate_up_silu"
                    )
                    use_triton_fused_cold = bool(
                        can_fuse_silu
                        and cold_pool_gt.e8_mode == cold_pool_up.e8_mode
                        and fused_cold_key in self._fast_kernels
                    )

                    # 3a. Cold Small-Batch (`B_e <= 3`): chunk by unique experts <= max_chunk (208 on 5090 = 1 chunk!)
                    for ch0 in range(0, len(cold_small_groups), max_chunk):
                        sub_groups = cold_small_groups[ch0 : ch0 + max_chunk]
                        sub_unique_eids = [g[0] for g in sub_groups]
                        # 1 batched GPU tANS decode launch per projection for ALL misses in this chunk!
                        self._ensure_cold_pool_slots(cold_pool_gt, sub_unique_eids)
                        self._ensure_cold_pool_slots(cold_pool_up, sub_unique_eids)
                        self._ensure_cold_pool_slots(cold_pool_dn, sub_unique_eids)

                        cs_eids: list[int] = []
                        cs_toks: list[int] = []
                        cs_pidxs: list[int] = []
                        cs_sgt: list[int] = []
                        cs_sup: list[int] = []
                        cs_sdn: list[int] = []
                        for eid, toks_e, pidxs_e in sub_groups:
                            s_g = cold_pool_gt.lru_slots[eid]
                            s_u = cold_pool_up.lru_slots[eid]
                            s_d = cold_pool_dn.lru_slots[eid]
                            for ti, pi in zip(toks_e, pidxs_e):
                                cs_eids.append(eid)
                                cs_toks.append(ti)
                                cs_pidxs.append(pi)
                                cs_sgt.append(s_g)
                                cs_sup.append(s_u)
                                cs_sdn.append(s_d)

                        k_c = len(cs_eids)
                        self.dispatch_stats["total_expert_calls"] += len(sub_unique_eids)
                        self.dispatch_stats["prefill_triton_batched_cold_pairs"] += k_c

                        cc_up = [cold_pool_up.eid_to_cidx[e] for e in cs_eids]
                        pack_tp = torch.tensor(cs_toks + cs_pidxs, dtype=torch.long, device=dev)
                        c_tok_t = pack_tp[:k_c]
                        c_pair_t = pack_tp[k_c:]

                        if self._cold_identical_cidx:
                            pack_ci = torch.tensor(
                                cc_up + cs_sgt + cs_sup + cs_sdn, dtype=torch.int32, device=dev
                            )
                            cidx_up_t = cidx_gt_t = cidx_dn_t = pack_ci[:k_c]
                            slot_gt_t = pack_ci[k_c : 2 * k_c]
                            slot_up_t = pack_ci[2 * k_c : 3 * k_c]
                            slot_dn_t = pack_ci[3 * k_c : 4 * k_c]
                        else:
                            cc_gt = [cold_pool_gt.eid_to_cidx[e] for e in cs_eids]
                            cc_dn = [cold_pool_dn.eid_to_cidx[e] for e in cs_eids]
                            pack_ci = torch.tensor(
                                cc_up + cc_gt + cc_dn + cs_sgt + cs_sup + cs_sdn,
                                dtype=torch.int32,
                                device=dev,
                            )
                            cidx_up_t = pack_ci[:k_c]
                            cidx_gt_t = cidx_up_t if cc_gt == cc_up else pack_ci[k_c : 2 * k_c]
                            cidx_dn_t = cidx_up_t if cc_dn == cc_up else pack_ci[2 * k_c : 3 * k_c]
                            slot_gt_t = pack_ci[3 * k_c : 4 * k_c]
                            slot_up_t = pack_ci[4 * k_c : 5 * k_c]
                            slot_dn_t = pack_ci[5 * k_c : 6 * k_c]

                        x_c = x_all_f32.index_select(0, c_tok_t).contiguous()
                        gt_m = all_gt_mean.index_select(0, c_tok_t).contiguous()
                        gt_v = all_gt_vproj.index_select(0, c_tok_t).contiguous()
                        up_m = all_up_mean.index_select(0, c_tok_t).contiguous()
                        up_v = all_up_vproj.index_select(0, c_tok_t).contiguous()

                        if use_triton_fused_cold:
                            h_c_f32 = self._run_cold_batched_fused_gate_up_silu_triton(
                                cold_pool_gt, cold_pool_up, cs_eids, cidx_gt_t, cidx_up_t,
                                x_c, gt_m, gt_v, up_m, up_v,
                                x_shared=False,
                                precomputed_slot_gt_t=slot_gt_t,
                                precomputed_slot_up_t=slot_up_t,
                            )
                        else:
                            y_c_up = self._run_cold_batched_proj(
                                cold_pool_up, cs_eids, cidx_up_t, x_c, up_m, up_v,
                                x_shared=False, out_name="cold_up", proj_tag="up",
                                precomputed_slot_t=slot_up_t,
                            )
                            y_c_gt = self._run_cold_batched_proj(
                                cold_pool_gt, cs_eids, cidx_gt_t, x_c, gt_m, gt_v,
                                x_shared=False, out_name="cold_gt", proj_tag="gate",
                                precomputed_slot_t=slot_gt_t,
                            )
                            h_c_f32 = (self.act_fn(y_c_gt) * y_c_up).contiguous()

                        h_c_bf = h_c_f32.to(g_dn.w_mean_bf16.dtype)
                        dn_means = F.linear(h_c_bf, g_dn.w_mean_bf16).to(torch.float32)
                        dn_vprojs = (h_c_bf @ g_dn.v_shared_bf16).to(torch.float32)
                        y_c_dn = self._run_cold_batched_proj(
                            cold_pool_dn, cs_eids, cidx_dn_t, h_c_f32, dn_means, dn_vprojs,
                            x_shared=False, out_name="cold_dn", proj_tag="down",
                            precomputed_slot_t=slot_dn_t,
                        )
                        final_acc.index_add_(0, c_tok_t, y_c_dn * v_ws.index_select(0, c_pair_t).unsqueeze(-1))

                    # 3b. Cold Large-Batch (`B_e >= 4`): 1 batched tANS decode + FP32 Triton dequant + cuBLAS GEMM!
                    for ch0 in range(0, len(cold_large_eids), max_chunk):
                        sub_lg = cold_large_eids[ch0 : ch0 + max_chunk]
                        slots_gt_l = self._ensure_cold_pool_slots(cold_pool_gt, sub_lg)
                        slots_up_l = self._ensure_cold_pool_slots(cold_pool_up, sub_lg)
                        slots_dn_l = self._ensure_cold_pool_slots(cold_pool_dn, sub_lg)

                        cl_toks_flat: list[int] = []
                        cl_pidxs_flat: list[int] = []
                        cl_spans: list[tuple[int, int, int, int, int, int]] = []
                        for eid, sg, su, sd in zip(sub_lg, slots_gt_l, slots_up_l, slots_dn_l):
                            s0 = len(cl_toks_flat)
                            cl_toks_flat.extend(eid_to_toks[eid])
                            cl_pidxs_flat.extend(eid_to_pidxs[eid])
                            cl_spans.append((eid, sg, su, sd, s0, len(cl_toks_flat)))
                        tot_cl = len(cl_toks_flat)
                        pack_cl = torch.tensor(cl_toks_flat + cl_pidxs_flat, dtype=torch.long, device=dev)
                        cl_tok_all = pack_cl[:tot_cl]
                        cl_pair_all = pack_cl[tot_cl:]
                        for eid, sg, su, sd, s0, s1 in cl_spans:
                            self.dispatch_stats["total_expert_calls"] += 1
                            t_sel = cl_tok_all[s0:s1]
                            p_sel = cl_pair_all[s0:s1]
                            x_e = x_all_f32.index_select(0, t_sel).contiguous()
                            y_e = self._forward_cold_large_batch_cuda(
                                cold_pool_gt, cold_pool_up, cold_pool_dn,
                                g_gt, g_up, g_dn,
                                eid, sg, su, sd, x_e,
                                all_gt_mean.index_select(0, t_sel),
                                all_gt_vproj.index_select(0, t_sel),
                                all_up_mean.index_select(0, t_sel),
                                all_up_vproj.index_select(0, t_sel),
                            )
                            final_acc.index_add_(0, t_sel, y_e * v_ws.index_select(0, p_sel).unsqueeze(-1))

                # 4. Hero Experts (single-launch Blackwell Triton NVFP4+SVD batched GEMV for ANY `B_e >= 1`!)
                if hero_eids:
                    h_toks_flat: list[int] = []
                    h_pidxs_flat: list[int] = []
                    h_spans: list[tuple[int, int, int]] = []
                    for eid in hero_eids:
                        s0 = len(h_toks_flat)
                        h_toks_flat.extend(eid_to_toks[eid])
                        h_pidxs_flat.extend(eid_to_pidxs[eid])
                        h_spans.append((eid, s0, len(h_toks_flat)))
                    tot_h = len(h_toks_flat)
                    pack_h = torch.tensor(h_toks_flat + h_pidxs_flat, dtype=torch.long, device=dev)
                    h_tok_all = pack_h[:tot_h]
                    h_pair_all = pack_h[tot_h:]
                    for eid, s0, s1 in h_spans:
                        self.dispatch_stats["total_expert_calls"] += 1
                        t_sel = h_tok_all[s0:s1]
                        p_sel = h_pair_all[s0:s1]
                        w_sel = v_ws.index_select(0, p_sel).unsqueeze(-1)
                        x_e = x_all_f32.index_select(0, t_sel).contiguous()
                        has_hg = eid in self.hero_gate
                        can_h_fast = (
                            ("up", eid) in self._hero_fast
                            and ("down", eid) in self._hero_fast
                            and (not has_hg or ("gate", eid) in self._hero_fast)
                        )
                        if can_h_fast:
                            x_e_bf = x_e.to(self.compute_dtype)
                            up_out = self._mm_hero_batched_fast("up", eid, x_e, x_e_bf, "up")
                            if has_hg:
                                gate_out = self._mm_hero_batched_fast("gate", eid, x_e, x_e_bf, "gate")
                                h_e = (self.act_fn(gate_out) * up_out).contiguous()
                            else:
                                h_e = self.act_fn(up_out).contiguous()
                            y_e = self._mm_hero_batched_fast("down", eid, h_e, h_e.to(self.compute_dtype), "down")
                            final_acc.index_add_(0, t_sel, y_e * w_sel)
                        else:
                            up_out = self._mm_hero(self.hero_up[eid], x_e)
                            if has_hg:
                                gate_out = self._mm_hero(self.hero_gate[eid], x_e)
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_hero(self.hero_down[eid], h_e)
                            final_acc.index_add_(0, t_sel, y_e * w_sel)

                unique_eids_fallback: list[int] = other_eids
            else:
                unique_eids_fallback = [int(e) for e in torch.unique(v_eids).tolist()]

            for eid in unique_eids_fallback:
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
                    if (
                        can_fuse_silu
                        and self._warm_fused_pack is not None
                        and eid in self._warm_fused_eid_to_cidx
                    ):
                        h_e = self._run_warm_fused_gate_up_cpu(x_e, [eid], x_shared=False)
                    else:
                        up_out = self._mm_warm(self.warm_up[eid], x_e, proj_tag="up")
                        if eid in self.warm_gate:
                            gate_out = self._mm_warm(self.warm_gate[eid], x_e, proj_tag="gate")
                            h_e = self.act_fn(gate_out) * up_out
                        else:
                            h_e = self.act_fn(up_out)
                    y_e = self._mm_warm(self.warm_down[eid], h_e, proj_tag="down")
                elif has_cold_up and eid in self.cold_e8_up.experts:
                    if all_up_mean is None:
                        g_up = self.cold_e8_up
                        x_c = x_all_f32.to(g_up.w_mean_bf16.dtype)
                        all_up_mean = F.linear(x_c, g_up.w_mean_bf16).to(torch.float32)
                        all_up_vproj = (x_c @ g_up.v_shared_bf16).to(torch.float32)
                    if (
                        can_fuse_silu
                        and has_cold_gt
                        and self._cold_fused_meta is not None
                        and eid in self._cold_fused_meta.eid_to_cidx
                    ):
                        if all_gt_mean is None:
                            g_gt = self.cold_e8_gate
                            x_c = x_all_f32.to(g_gt.w_mean_bf16.dtype)
                            all_gt_mean = F.linear(x_c, g_gt.w_mean_bf16).to(torch.float32)
                            all_gt_vproj = (x_c @ g_gt.v_shared_bf16).to(torch.float32)
                        h_e = self._run_cold_fused_gate_up_cpu(
                            x_e,
                            [eid],
                            all_gt_mean.index_select(0, t_sel),
                            all_gt_vproj.index_select(0, t_sel),
                            all_up_mean.index_select(0, t_sel),
                            all_up_vproj.index_select(0, t_sel),
                            x_shared=False,
                        )
                    else:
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
                    self._record_unfused_fwht("up", bool(self.cold_e8_up[eid].use_hadamard))
                    up_out = (
                        self._mm_e8_prefill_gemm(x_e, self.cold_e8_up[eid])
                        if int(x_e.shape[0]) >= 2
                        else self._e8_gemv_zero_bounce(x_e, self.cold_e8_up[eid])
                    )
                    if isinstance(self.cold_e8_gate, dict) and eid in self.cold_e8_gate:
                        self._record_unfused_fwht("gate", bool(self.cold_e8_gate[eid].use_hadamard))
                        gate_out = (
                            self._mm_e8_prefill_gemm(x_e, self.cold_e8_gate[eid])
                            if int(x_e.shape[0]) >= 2
                            else self._e8_gemv_zero_bounce(x_e, self.cold_e8_gate[eid])
                        )
                        h_e = self.act_fn(gate_out) * up_out
                    else:
                        h_e = self.act_fn(up_out)
                    self._record_unfused_fwht("down", bool(self.cold_e8_down[eid].use_hadamard))
                    y_e = (
                        self._mm_e8_prefill_gemm(h_e, self.cold_e8_down[eid])
                        if int(h_e.shape[0]) >= 2
                        else self._e8_gemv_zero_bounce(h_e, self.cold_e8_down[eid])
                    )
                else:
                    y_e = self._forward_cold_fallback(eid, x_e)

                final_acc.index_add_(0, t_sel, y_e * w_sel)

            if self._uniform_zero_sync_tier == "cold" and not self._cold_all_cached_ready:
                self._maybe_promote_cold_zero_sync()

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
                f"fused_silu={self.use_fused_gate_up_silu}, "
                f"zero_sync={self.use_zero_sync_dispatch}, "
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
            if any(isinstance(s, _PackedPLEE82BitShard) for s in self.shards):
                # `ple_e8_2bit` uses O(1) direct row slice (ZERO tANS decode!) -> no GPU tANS tables needed!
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

        def _decode_ple_e8_2bit_rows(self, shard: _PackedPLEE82BitShard, local_rows_t: Any) -> Any:
            """O(1) direct row-slice E8-2bit Voronoi decode for HQ `ple_e8_2bit` shards (`0 B` VRAM, 0 tANS!)."""
            b_per_r = int(shard.padded_dim) // 8
            codes_2d = shard.codes_u16
            if codes_2d.dtype == torch.uint16:
                codes_2d = codes_2d.view(torch.int16)
            codes_2d = codes_2d.reshape(int(shard.num_rows), b_per_r)
            codes_sel = codes_2d.index_select(0, local_rows_t)  # (K, b_per_row) int16 view of uint16
            scales_sel = shard.row_scales_fp16.index_select(0, local_rows_t).to(torch.float32)  # (K,)
            k_n = int(codes_sel.shape[0])
            k_mod = _unpack_u16_to_u2_8(codes_sel.reshape(-1)).reshape(k_n, b_per_r, 8)
            w_rot = _voronoi_decode_e8(
                k_mod,
                scales_sel,
                modulus=4,
                shift_val=float(shard.shift_val),
                cubic_gamma=0.0,
            ).reshape(k_n, int(shard.padded_dim))
            if shard.use_hadamard:
                if shard.signs_i8 is not None:
                    signs = shard.signs_i8.to(device=w_rot.device, dtype=torch.float32)
                else:
                    signs = _fwht_sign_vector(int(shard.padded_dim), seed=int(shard.hadamard_seed), device=w_rot.device)
                w_pad = _blocked_fwht(w_rot, block_h=int(shard.fwht_block_size), signs=signs, inverse=True)
            else:
                w_pad = w_rot
            rows_f32 = w_pad[:, : self.embedding_dim] + shard.mean_bf16.to(device=w_rot.device, dtype=torch.float32).unsqueeze(0)
            return rows_f32

        def forward(self, input_ids: Any) -> Any:
            target_device = input_ids.device
            orig_shape = tuple(int(d) for d in input_ids.shape)
            flat_cpu = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1)
            n_total = int(flat_cpu.numel())
            self.lookup_calls += 1

            out_dev = self._decode_device if self._can_gpu_ple else target_device
            if n_total == 0:
                return torch.empty((*orig_shape, self.embedding_dim), dtype=self.out_dtype, device=out_dev)

            # Fast O(1) zero-alloc path for single-token `B=1` decode PLE cache hit (0 H2D, 0 kernel launches!)
            if n_total == 1 and self.row_cache_slots > 0:
                gid0 = int(flat_cpu.item())
                cached0 = self._row_cache.get(gid0)
                if cached0 is not None:
                    self._row_cache.move_to_end(gid0)
                    self.rows_cache_hits += 1
                    res0 = cached0.reshape(*orig_shape, self.embedding_dim)
                    if not self._can_gpu_ple and target_device.type != "cpu":
                        return res0.to(device=target_device, non_blocking=False)
                    return res0

            # Deduplicate global row IDs within this call so repeated n-grams decode ONCE
            ids_list = flat_cpu.tolist()
            unique_to_positions: dict[int, list[int]] = {}
            for pos, gid in enumerate(ids_list):
                unique_to_positions.setdefault(gid, []).append(pos)

            if self._can_gpu_ple:
                out_gpu = torch.empty((n_total, self.embedding_dim), dtype=self.out_dtype, device=self._decode_device)
                misses: list[tuple[int, int, int]] = []
                hit_rows: list[Any] = []
                hit_pos: list[int] = []
                hit_src_idx: list[int] = []
                for gid, positions in unique_to_positions.items():
                    if self.row_cache_slots > 0 and gid in self._row_cache:
                        row_vec = self._row_cache[gid]
                        self._row_cache.move_to_end(gid)
                        self.rows_cache_hits += len(positions)
                        src_i = len(hit_rows)
                        hit_rows.append(row_vec)
                        for pos in positions:
                            hit_pos.append(pos)
                            hit_src_idx.append(src_i)
                    else:
                        sid, local_r = self._locate_shard(gid)
                        misses.append((gid, sid, local_r))

                if hit_rows:
                    hit_mat = torch.stack(hit_rows, dim=0)
                    pos_t = torch.tensor(hit_pos, dtype=torch.long, device=self._decode_device)
                    if len(hit_pos) == len(hit_rows):
                        out_gpu.index_copy_(0, pos_t, hit_mat)
                    else:
                        src_t = torch.tensor(hit_src_idx, dtype=torch.long, device=self._decode_device)
                        out_gpu.index_copy_(0, pos_t, hit_mat.index_select(0, src_t))

                if misses:
                    decoded_cast = self._gpu_decode_misses(misses)
                    miss_pos: list[int] = []
                    miss_src_idx: list[int] = []
                    for j, (gid, _, _) in enumerate(misses):
                        if self.row_cache_slots > 0:
                            self._row_cache[gid] = decoded_cast[j].clone()
                            if len(self._row_cache) > self.row_cache_slots:
                                self._row_cache.popitem(last=False)
                        for pos in unique_to_positions[gid]:
                            miss_pos.append(pos)
                            miss_src_idx.append(j)
                    m_pos_t = torch.tensor(miss_pos, dtype=torch.long, device=self._decode_device)
                    if len(miss_pos) == len(misses):
                        out_gpu.index_copy_(0, m_pos_t, decoded_cast)
                    else:
                        m_src_t = torch.tensor(miss_src_idx, dtype=torch.long, device=self._decode_device)
                        out_gpu.index_copy_(0, m_pos_t, decoded_cast.index_select(0, m_src_t))

                return out_gpu.reshape(*orig_shape, self.embedding_dim)

            out_cpu = torch.empty((n_total, self.embedding_dim), dtype=self.out_dtype, device="cpu")

            # Group cache misses by shard_id for batched per-shard `lookup_cold_rows_e8_tans` or `ple_e8_2bit`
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
                shard_obj = self.shards[sid]
                if isinstance(shard_obj, _PackedPLEE82BitShard):
                    decoded_f32 = self._decode_ple_e8_2bit_rows(shard_obj, local_rows_t)
                    info = {"chunks_decoded": 0}
                else:
                    decoded_f32, info = lookup_cold_rows_e8_tans(shard_obj, local_rows_t)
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
    shared_gate_up_fwht: bool = True,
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
            warm_gt_seed = seed + 500 + pos * 3
            warm_up_seed = warm_gt_seed if shared_gate_up_fwht else (warm_gt_seed + 1)
            warm_gate[eid] = ActivationWeightedE8Compressor.compress(
                w_gt, mode=warm_codec, tower_rank=warm_tower_rank, activations=x_cal, seed=warm_gt_seed
            )
            warm_up[eid] = ActivationWeightedE8Compressor.compress(
                w_up, mode=warm_codec, tower_rank=warm_tower_rank, activations=x_cal, seed=warm_up_seed
            )
            warm_down[eid] = ActivationWeightedE8Compressor.compress(
                w_dn, mode=warm_codec, tower_rank=warm_tower_rank, activations=h_act, seed=seed + 500 + pos * 3 + 2
            )

    cold_e8_up = cold_e8_gate = cold_e8_down = None
    if cold_ids:
        cold_up_seed = seed + 2000
        cold_gt_seed = cold_up_seed if shared_gate_up_fwht else (seed + 2002)
        if cold_codec == "e8_tans_ldlq":
            cold_e8_up = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda eid: gu[eid, h_inter:, :].contiguous(),
                e8_mode=cold_e8_mode,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=x_cal,
                device=dev,
                seed=cold_up_seed,
            )
            cold_e8_gate = scm.StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                cold_ids,
                lambda eid: gu[eid, :h_inter, :].contiguous(),
                e8_mode=cold_e8_mode,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=x_cal,
                device=dev,
                seed=cold_gt_seed,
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
                seed=cold_up_seed,
            )
            cold_e8_gate = scm.StreamingCrossExpertE8Compressor.compress_experts(
                cold_ids,
                lambda eid: gu[eid, :h_inter, :].contiguous(),
                e8_mode=cold_codec,
                shared_rank=cold_shared_rank,
                core_mode="diagonal",
                activations=x_cal,
                device=dev,
                seed=cold_gt_seed,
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
    prefix_cache_hit: bool = False
    prefix_cache_hit_tokens: int = 0
    prefix_delta_tokens: int = 0
    prefix_cache_tier: str = "none"
    prefix_cache_lookup_ms: float = 0.0
    prefix_cache_restore_ms: float = 0.0
    self_critic_telemetry: dict[str, Any] = field(default_factory=dict)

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
    repetition_penalty: float = 1.0,
    seen_token_ids: Sequence[int] | set[int] | None = None,
    seen_idx_tensor: Any = None,
    logits_f32_buf: Any = None,
) -> int:
    torch = _get_torch()
    import torch.nn.functional as F

    rp = float(repetition_penalty)
    vocab_n = int(logits_1d.shape[-1])
    work_logits = logits_1d
    if math.isfinite(rp) and rp > 0.0 and abs(rp - 1.0) > 1e-6:
        idx_t = None
        if seen_idx_tensor is not None:
            if int(seen_idx_tensor.numel()) > 0:
                idx_t = seen_idx_tensor
        elif seen_token_ids:
            valid_seen = sorted({int(t) for t in seen_token_ids if 0 <= int(t) < vocab_n})
            if valid_seen:
                idx_t = torch.tensor(valid_seen, dtype=torch.long, device=logits_1d.device)
        if idx_t is not None:
            if (
                logits_f32_buf is not None
                and logits_f32_buf.device == logits_1d.device
                and int(logits_f32_buf.numel()) == vocab_n
            ):
                logits_f32_buf.copy_(logits_1d)
                work_logits = logits_f32_buf
            else:
                work_logits = logits_1d.to(torch.float32).clone()
            vals = work_logits.index_select(0, idx_t)
            penalized = torch.where(vals > 0.0, vals / rp, vals * rp)
            work_logits.index_copy_(0, idx_t, penalized)

    if float(temperature) <= 1e-6:
        return int(work_logits.argmax(dim=-1).item())

    if (
        work_logits is logits_1d
        and logits_f32_buf is not None
        and logits_f32_buf.device == logits_1d.device
        and int(logits_f32_buf.numel()) == vocab_n
    ):
        logits_f32_buf.copy_(logits_1d)
        scaled = logits_f32_buf
        scaled.div_(float(temperature))
    else:
        scaled = work_logits.to(torch.float32) / float(temperature)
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
        "prefill_fused_steps": 0,
        "prefill_fused_tokens": 0,
        "conv1d_prefill_fused_steps": 0,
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
    conv1d_prefill_k4_kernel = fast_k.get("causal_conv1d_prefill_k4")
    fused_dn_prefill_kernel = fast_k.get("fused_deltanet_prefill")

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
        blk_v_pre = _next_pow2_ge(min(16, d_v), minimum=16)
        grid_v_pre = (d_v + blk_v_pre - 1) // blk_v_pre
        q_scale_1x = float(d_k) ** -0.5
        q_scale_2x = 2.0 * q_scale_1x
        eps_sqrt = 1e-3  # eps_sqrt^2 == 1e-6 exact match to HF l2norm(eps=1e-6)!
        eps_sq_val = 1e-6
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
            bv_pre: int,
            gv_pre: int,
            qs1: float,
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
                can_fast_base = (
                    cache is not None
                    and attention_mask is None
                    and hidden_states.is_cuda
                    and not cache.is_recording_past(l_idx)
                )
                if seq_len == 1 and can_fast_base:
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

                # Fast Triton Multi-Token Prefill (`T > 1`, or fresh `T == 1` Turn-1 cache):
                # Eliminates HF eager PyTorch `causal_conv1d_fn` + `torch_chunk_gated_delta_rule` + cuSOLVER!
                if (
                    can_fast_base
                    and seq_len >= 1
                    and fused_dn_prefill_kernel is not None
                    and (not hasattr(cache, "get_recurrent_states_to_keep") or int(cache.get_recurrent_states_to_keep(l_idx)) == 0)
                ):
                    recurrent_state = cache.get_recurrent_state(l_idx, state_idx=0)
                    state_ok = (
                        recurrent_state is None
                        or (recurrent_state.is_cuda and recurrent_state.dtype != torch.float64)
                    )
                    if state_ok:
                        mixed_qkv = mod.in_proj_qkv(hidden_states)
                        z = mod.in_proj_z(hidden_states)
                        b_raw = mod.in_proj_b(hidden_states)
                        a_raw = mod.in_proj_a(hidden_states)

                        conv_done = False
                        if (
                            use_ck4
                            and conv1d_prefill_k4_kernel is not None
                            and hasattr(cache, "layers")
                            and l_idx < len(cache.layers)
                        ):
                            lcache = cache.layers[l_idx]
                            if hasattr(lcache, "is_conv_states_initialized") and hasattr(lcache, "cumulative_length_linear"):
                                c_dim = int(mod.conv_dim)
                                conv_state = cache.get_conv_state(l_idx, state_idx=0)
                                if conv_state is None:
                                    lcache.lazy_initialization(
                                        conv_states=torch.empty(
                                            (batch_size, c_dim, 4),
                                            dtype=mixed_qkv.dtype,
                                            device=hidden_states.device,
                                        ),
                                        state_idx=0,
                                        conv_kernel_size=4,
                                    )
                                    conv_state = lcache.conv_states[0]
                                if conv_state is not None and conv_state.is_cuda and conv_state.shape[-1] == 4:
                                    if not lcache.has_previous_state.get(0, False):
                                        lcache.has_previous_state[0] = True
                                    lcache.cumulative_length_linear.add_(seq_len)
                                    mixed_qkv_c = mixed_qkv.contiguous()
                                    conv_out_3d = torch.empty_like(mixed_qkv_c)
                                    conv1d_prefill_k4_kernel[((c_dim + 255) // 256, batch_size)](
                                        mixed_qkv_c,
                                        conv_state,
                                        cw4,
                                        conv_out_3d,
                                        seq_len,
                                        c_dim,
                                        APPLY_SILU=True,
                                        BLOCK_C=256,
                                        num_warps=4,
                                    )
                                    mixed_qkv_3d = conv_out_3d
                                    info["conv1d_prefill_fused_steps"] += 1
                                    conv_done = True

                        if not conv_done:
                            mixed_t = causal_conv1d_forward(
                                mod.conv1d,
                                mixed_qkv.transpose(1, 2),
                                cache,
                                l_idx,
                                activation=mod.activation,
                                **kwargs,
                            )
                            mixed_qkv_3d = mixed_t.transpose(1, 2).contiguous()

                        # Zero-copy strided views directly into `mixed_qkv_3d: (B, T, C)`!
                        q4 = mixed_qkv_3d[:, :, : mod.key_dim].view(batch_size, seq_len, hk, dk)
                        k4 = mixed_qkv_3d[:, :, mod.key_dim : 2 * mod.key_dim].view(batch_size, seq_len, hk, dk)
                        v4 = mixed_qkv_3d[:, :, 2 * mod.key_dim :].view(batch_size, seq_len, hv, dv)

                        beta3 = b_raw.to(torch.float32).sigmoid().contiguous()
                        g3 = (na_exp * F.softplus(a_raw.to(torch.float32) + dtb)).contiguous()
                        out4 = torch.empty((batch_size, seq_len, hv, dv), dtype=v4.dtype, device=hidden_states.device)

                        if recurrent_state is not None:
                            if sq_state:
                                tset = transposed_caches.get(cache)
                                if tset is None:
                                    tset = set()
                                    transposed_caches[cache] = tset
                                if l_idx not in tset:
                                    recurrent_state.copy_(recurrent_state.transpose(-1, -2).contiguous())
                                    tset.add(l_idx)
                                fused_dn_prefill_kernel[(batch_size * hv, gv_pre)](
                                    q4, k4, v4, g3, beta3,
                                    recurrent_state, recurrent_state, out4,
                                    seq_len,
                                    q4.stride(0), q4.stride(1), q4.stride(2),
                                    k4.stride(0), k4.stride(1), k4.stride(2),
                                    v4.stride(0), v4.stride(1), v4.stride(2),
                                    g3.stride(0), g3.stride(1), g3.stride(2),
                                    beta3.stride(0), beta3.stride(1), beta3.stride(2),
                                    out4.stride(0), out4.stride(1), out4.stride(2),
                                    eps_sq_val, qs1,
                                    H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                                    HAS_INIT_STATE=True, BLOCK_K=bk, BLOCK_V=bv_pre,
                                    num_warps=4,
                                )
                            else:
                                s_t = recurrent_state.transpose(-1, -2).contiguous()
                                fused_dn_prefill_kernel[(batch_size * hv, gv_pre)](
                                    q4, k4, v4, g3, beta3,
                                    s_t, s_t, out4,
                                    seq_len,
                                    q4.stride(0), q4.stride(1), q4.stride(2),
                                    k4.stride(0), k4.stride(1), k4.stride(2),
                                    v4.stride(0), v4.stride(1), v4.stride(2),
                                    g3.stride(0), g3.stride(1), g3.stride(2),
                                    beta3.stride(0), beta3.stride(1), beta3.stride(2),
                                    out4.stride(0), out4.stride(1), out4.stride(2),
                                    eps_sq_val, qs1,
                                    H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                                    HAS_INIT_STATE=True, BLOCK_K=bk, BLOCK_V=bv_pre,
                                    num_warps=4,
                                )
                                recurrent_state.copy_(s_t.transpose(-1, -2))
                        else:
                            s_out = torch.empty((batch_size, hv, dv, dk), dtype=torch.float32, device=hidden_states.device)
                            fused_dn_prefill_kernel[(batch_size * hv, gv_pre)](
                                q4, k4, v4, g3, beta3,
                                s_out, s_out, out4,
                                seq_len,
                                q4.stride(0), q4.stride(1), q4.stride(2),
                                k4.stride(0), k4.stride(1), k4.stride(2),
                                v4.stride(0), v4.stride(1), v4.stride(2),
                                g3.stride(0), g3.stride(1), g3.stride(2),
                                beta3.stride(0), beta3.stride(1), beta3.stride(2),
                                out4.stride(0), out4.stride(1), out4.stride(2),
                                eps_sq_val, qs1,
                                H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                                HAS_INIT_STATE=False, BLOCK_K=bk, BLOCK_V=bv_pre,
                                num_warps=4,
                            )
                            if sq_state:
                                cache.update_recurrent_state(s_out, l_idx)
                                tset = transposed_caches.get(cache)
                                if tset is None:
                                    tset = set()
                                    transposed_caches[cache] = tset
                                tset.add(l_idx)
                            else:
                                cache.update_recurrent_state(s_out.transpose(-1, -2).contiguous(), l_idx)

                        info["prefill_fused_steps"] += 1
                        info["prefill_fused_tokens"] += int(seq_len)
                        core_2d = out4.reshape(-1, dv)
                        z_2d = z.reshape(-1, dv)
                        normed = mod.norm(core_2d, z_2d).reshape(batch_size, seq_len, -1)
                        return mod.out_proj(normed)

                # Non-fast fallback: restore HF `(B, H_v, D_k, D_v)` layout if transposed!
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
            blk_k, blk_v, grid_v, blk_v_pre, grid_v_pre, q_scale_1x, q_scale_2x,
            is_square_state, can_conv_k4, conv_w_4, neg_a_exp, dt_bias_f32,
        )
        lin_attn._helix_wave22a_patched = True
        patched += 1

    def _restore_canonical_layout(cache: Any) -> None:
        """Restore any Wave 22A in-place transposed `(B, H_v, D_v, D_k)` states back to HF `(B, H_v, D_k, D_v)`."""
        if cache is None:
            return
        tset = transposed_caches.get(cache)
        if not tset:
            return
        for l_idx in list(tset):
            rs = cache.get_recurrent_state(l_idx, state_idx=0)
            if rs is not None:
                rs.copy_(rs.transpose(-1, -2).contiguous())
            tset.discard(l_idx)

    info["enabled"] = patched > 0
    info["layers_patched"] = patched
    info["restore_canonical_layout"] = _restore_canonical_layout
    return info


def _build_prefix_cache_spec(text_config: Any, model_dir: Path) -> Any:
    """Build immutable `ModelCacheSpec` matching `text_config` for Wave 28A `HybridPrefixRadixCache`."""
    from .prefix_kv_deltanet_cache import ModelCacheSpec

    num_layers = max(1, int(getattr(text_config, "num_hidden_layers", 1)))
    raw_types = getattr(text_config, "layer_types", None)
    if isinstance(raw_types, (list, tuple)) and len(raw_types) == num_layers:
        layer_types = tuple(str(lt) for lt in raw_types)
    else:
        layer_types = ("full_attention",) * num_layers

    num_kv_heads = max(1, int(getattr(text_config, "num_key_value_heads", 2) or 2))
    head_dim = max(1, int(getattr(text_config, "head_dim", 256) or 256))
    dn_v_heads = max(1, int(getattr(text_config, "linear_num_value_heads", 32) or 32))
    dn_k_dim = max(1, int(getattr(text_config, "linear_key_head_dim", 128) or 128))
    dn_v_dim = max(1, int(getattr(text_config, "linear_value_head_dim", 128) or 128))
    dn_conv_k = max(1, int(getattr(text_config, "linear_conv_kernel_dim", 4) or 4))

    fp_payload = json.dumps(
        {
            "model_dir": str(model_dir.name),
            "num_layers": num_layers,
            "hidden_size": int(getattr(text_config, "hidden_size", 0) or 0),
            "vocab_size": int(getattr(text_config, "vocab_size", 0) or 0),
            "layer_types": list(layer_types),
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "dn_v_heads": dn_v_heads,
            "dn_k_dim": dn_k_dim,
            "dn_v_dim": dn_v_dim,
            "dn_conv_k": dn_conv_k,
            "ple_layer_ids": list(getattr(text_config, "ple_layer_ids", None) or []),
        },
        sort_keys=True,
    )
    fp = f"qwen4:{model_dir.name}:{hashlib.sha256(fp_payload.encode('utf-8')).hexdigest()[:16]}"
    return ModelCacheSpec(
        model_fingerprint=fp,
        layer_types=layer_types,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        deltanet_num_v_heads=dn_v_heads,
        deltanet_key_dim=dn_k_dim,
        deltanet_value_dim=dn_v_dim,
        deltanet_conv_kernel=dn_conv_k,
    )


def _extract_qwen4_cache_extras(cache: Any, prefix_len: int) -> _Qwen4PrefixCacheExtras:
    """Snapshot Qwen4-specific extra cache tensors (PLE `state_idx>=1` + QSA `DynamicCompressedLayer`)."""
    extra_conv: dict[tuple[int, int], tuple[Any, int]] = {}
    comp_states: dict[int, dict[str, Any]] = {}
    comp_tails: dict[int, dict[str, Any]] = {}
    layers = getattr(cache, "layers", None) or []
    for l_idx, lobj in enumerate(layers):
        # LinearAttentionLayer extra conv states (state_idx=1 PLE short conv, state_idx=2 PLE ngram context)
        conv_dict = getattr(lobj, "conv_states", None)
        has_prev = getattr(lobj, "has_previous_state", None)
        ksz_dict = getattr(lobj, "conv_kernel_size", None)
        if isinstance(conv_dict, dict) and isinstance(has_prev, dict):
            for s_idx, c_ten in conv_dict.items():
                if int(s_idx) >= 1 and bool(has_prev.get(s_idx, False)) and c_ten is not None:
                    ksz = int(ksz_dict.get(s_idx) or c_ten.shape[-1]) if isinstance(ksz_dict, dict) else int(c_ten.shape[-1])
                    extra_conv[(int(l_idx), int(s_idx))] = (c_ten.detach().to("cpu").clone().contiguous(), ksz)
        # DynamicCompressedLayer QSA indexer states & tails
        cs = getattr(lobj, "compressed_states", None)
        if isinstance(cs, dict) and cs:
            comp_states[int(l_idx)] = {
                str(k): v.detach().to("cpu").clone().contiguous()
                for k, v in cs.items()
                if v is not None
            }
        ct = getattr(lobj, "compression_tails", None)
        if isinstance(ct, dict) and ct:
            comp_tails[int(l_idx)] = {
                str(k): v.detach().to("cpu").clone().contiguous()
                for k, v in ct.items()
                if v is not None
            }
    extras = _Qwen4PrefixCacheExtras(
        prefix_len=int(prefix_len),
        extra_conv_states=extra_conv,
        compressed_states=comp_states,
        compression_tails=comp_tails,
    )
    extras.checksum = extras.compute_checksum()
    return extras


def _restore_qwen4_dynamic_cache(
    restored: Any,
    extras: _Qwen4PrefixCacheExtras | None,
    text_config: Any,
    device: Any,
) -> Any:
    """Reconstruct an exact clone-safe HF `DynamicCache` for `Qwen4MoeForCausalLM` (`< 1e-5` parity!)."""
    torch = _get_torch()
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=text_config)
    layers = cache.layers
    prefix_len = int(restored.prefix_len)

    # 1. Restore Full/Indexed-Attention KV + QSA compressed indexer states
    for l_idx, (k_t, v_t) in restored.full_attn_kv.items():
        lobj = layers[int(l_idx)]
        k_dev = k_t.detach().to(device=device).clone().contiguous()
        v_dev = v_t.detach().to(device=device).clone().contiguous()
        lobj.keys = k_dev
        lobj.values = v_dev
        lobj.device = k_dev.device
        lobj.is_initialized = True
        if hasattr(lobj, "dtype"):
            lobj.dtype = k_dev.dtype
        if extras is not None:
            cs_map = extras.compressed_states.get(int(l_idx))
            if cs_map is not None and hasattr(lobj, "compressed_states"):
                lobj.compressed_states = {
                    k: v.detach().to(device=device).clone().contiguous()
                    for k, v in cs_map.items()
                }
            ct_map = extras.compression_tails.get(int(l_idx))
            if ct_map is not None and hasattr(lobj, "compression_tails"):
                lobj.compression_tails = {
                    k: v.detach().to(device=device).clone().contiguous()
                    for k, v in ct_map.items()
                }

    # 2. Restore DeltaNet (state_idx=0) + PLE (state_idx>=1) LinearAttentionLayer states
    for l_idx in sorted(restored.deltanet_conv_states.keys()):
        lobj = layers[int(l_idx)]
        c0 = restored.deltanet_conv_states[l_idx].detach().to(device=device).clone().contiguous()
        r0 = restored.deltanet_recurrent_states[l_idx].detach().to(device=device).clone().contiguous()
        lobj.dtype = c0.dtype
        lobj.device = c0.device
        if hasattr(lobj, "cumulative_length_linear"):
            lobj.cumulative_length_linear = torch.tensor(prefix_len, dtype=torch.int64, device=c0.device)
        lobj.conv_states[0] = c0
        lobj.recurrent_states[0] = r0
        lobj.conv_kernel_size[0] = int(c0.shape[-1])
        lobj.has_previous_state[0] = True
        lobj.is_conv_states_initialized[0] = True
        lobj.is_recurrent_states_initialized[0] = True

    if extras is not None:
        for (l_idx, s_idx), (c_cpu, ksz) in extras.extra_conv_states.items():
            lobj = layers[int(l_idx)]
            c_dev = c_cpu.detach().to(device=device).clone().contiguous()
            lobj.conv_states[int(s_idx)] = c_dev
            lobj.conv_kernel_size[int(s_idx)] = int(ksz)
            lobj.has_previous_state[int(s_idx)] = True
            lobj.is_conv_states_initialized[int(s_idx)] = True

    return cache


class Qwen4E8NativeRuntime:
    """Executable native `Qwen4MoeForCausalLM` compressed runtime with Wave 28A prefix cache, Wave 27B critic & SSE streaming."""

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
        enable_prefix_cache: bool = True,
        prefix_cache_max_hot: int = 8,
        prefix_cache_max_ram_bytes: int = 2 * 1024 * 1024 * 1024,
        prefix_cache_enable_cold_e8: bool = True,
        prefill_chunk_size: int = 512,
        enable_self_critic: bool = False,
        self_critic_head: Any = None,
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
        self.prefill_chunk_size: int = max(1, int(prefill_chunk_size))

        # Wave 28A: Hybrid Full-Attention KV + 30-Layer DeltaNet Prefix Radix Cache
        self._prefix_lock = threading.RLock()
        self._prefix_cache_enabled: bool = bool(enable_prefix_cache)
        self._prefix_cache: Any = None
        self._prefix_qwen4_extras: "OrderedDict[str, _Qwen4PrefixCacheExtras]" = OrderedDict()
        self._prefix_extras_max: int = max(32, int(prefix_cache_max_hot) * 8)
        self._prefix_requires_extras: bool = bool(
            getattr(text_config, "ple_layer_ids", None)
            or any(str(lt) == "indexed_attention" for lt in (getattr(text_config, "layer_types", None) or ()))
        )
        self._last_prefix_hit_tokens: int = 0
        self._last_prefix_delta_tokens: int = 0
        self._last_prefill_ms: float = 0.0
        self._last_decode_tok_per_s: float = 0.0
        if self._prefix_cache_enabled:
            self._init_prefix_cache(
                max_hot_snapshots=prefix_cache_max_hot,
                max_ram_bytes=prefix_cache_max_ram_bytes,
                enable_cold_e8=prefix_cache_enable_cold_e8,
            )

        # Wave 27B: Optional Lightweight In-Model Self-Critic (`BakedLaggedSelfCriticHead`) Hook
        self._self_critic_head: Any = None
        self._self_critic_hook_handle: Any = None
        self._self_critic_enabled: bool = False
        self._self_critic_phase: str = "idle"  # "idle" | "prefill" | "decode"
        self._self_critic_run_stats: dict[str, Any] = {}
        self._self_critic_totals: dict[str, int] = {
            "steps": 0,
            "steered_steps": 0,
            "rewind_events": 0,
            "rejected_steps": 0,
        }
        if self_critic_head is not None or enable_self_critic:
            self.attach_self_critic(self_critic_head)

    def _init_prefix_cache(
        self,
        *,
        max_hot_snapshots: int = 8,
        max_ram_bytes: int = 2 * 1024 * 1024 * 1024,
        enable_cold_e8: bool = True,
    ) -> None:
        from .prefix_kv_deltanet_cache import HybridPrefixRadixCache

        spec = _build_prefix_cache_spec(self.text_config, self.model_dir)
        self._prefix_cache = HybridPrefixRadixCache(
            spec,
            max_hot_snapshots=max(1, int(max_hot_snapshots)),
            max_ram_bytes=max(1024, int(max_ram_bytes)),
            enable_cold_e8=bool(enable_cold_e8),
        )

    @staticmethod
    def _prefix_tag_for_ids(token_ids: Sequence[int]) -> str:
        raw = struct.pack(f"<{len(token_ids)}q", *(int(t) for t in token_ids))
        return f"q4p:{len(token_ids)}:{hashlib.sha256(raw).hexdigest()[:24]}"

    def _snapshot_and_insert_prefix(self, cache: Any, prefix_ids: Sequence[int]) -> bool:
        """Snapshot canonical Qwen4 `DynamicCache` into Wave 28A `HybridPrefixRadixCache` + verified extras."""
        if not self._prefix_cache_enabled or self._prefix_cache is None or len(prefix_ids) < 1:
            return False
        restore_fn = self._deltanet_info.get("restore_canonical_layout")
        if callable(restore_fn):
            restore_fn(cache)
        tag = self._prefix_tag_for_ids(prefix_ids)
        try:
            extras = _extract_qwen4_cache_extras(cache, len(prefix_ids))
            with self._prefix_lock:
                self._prefix_cache.insert_from_hf_cache(cache, prefix_ids, tag=tag, compress_cold=False)
                self._prefix_qwen4_extras[tag] = extras
                self._prefix_qwen4_extras.move_to_end(tag)
                while len(self._prefix_qwen4_extras) > self._prefix_extras_max:
                    self._prefix_qwen4_extras.popitem(last=False)
            return True
        except Exception as exc:
            logger.debug("Skipping prefix cache snapshot (len=%d): %s", len(prefix_ids), exc)
            return False

    def _match_and_restore_prefix(self, prompt_ids: Sequence[int]) -> tuple[Any | None, int, dict[str, Any]]:
        """Look up longest verified prefix checkpoint and return `(DynamicCache | None, matched_len, match_info)`."""
        empty_info = {
            "hit": False,
            "matched_len": 0,
            "delta_len": len(prompt_ids),
            "tier": "none",
            "lookup_ms": 0.0,
            "restore_ms": 0.0,
            "miss_reason": "disabled",
        }
        if not self._prefix_cache_enabled or self._prefix_cache is None or len(prompt_ids) < 2:
            empty_info["miss_reason"] = "disabled" if not self._prefix_cache_enabled else "prompt_too_short"
            return None, 0, empty_info

        with self._prefix_lock:
            mres = self._prefix_cache.match_prefix(
                prompt_ids,
                min_delta_tokens=1,
                target_device=self.device,
                target_dtype=None,
                verify_checksum=True,
            )
            if not mres.hit or mres.restored_state is None or mres.matched_len <= 0:
                return None, 0, {
                    "hit": False,
                    "matched_len": 0,
                    "delta_len": len(prompt_ids),
                    "tier": "none",
                    "lookup_ms": float(mres.lookup_ms),
                    "restore_ms": 0.0,
                    "miss_reason": mres.miss_reason or "no_matching_prefix",
                }
            extras = self._prefix_qwen4_extras.get(mres.match_tag)
            if extras is not None:
                self._prefix_qwen4_extras.move_to_end(mres.match_tag)

        # Fail closed if Qwen4 PLE/QSA extra state is required and missing/corrupted!
        if self._prefix_requires_extras:
            if extras is None or not extras.verify(mres.matched_len):
                return None, 0, {
                    "hit": False,
                    "matched_len": 0,
                    "delta_len": len(prompt_ids),
                    "tier": "none",
                    "lookup_ms": float(mres.lookup_ms),
                    "restore_ms": 0.0,
                    "miss_reason": "qwen4_extras_integrity_failed",
                }
        elif extras is not None and not extras.verify(mres.matched_len):
            return None, 0, {
                "hit": False,
                "matched_len": 0,
                "delta_len": len(prompt_ids),
                "tier": "none",
                "lookup_ms": float(mres.lookup_ms),
                "restore_ms": 0.0,
                "miss_reason": "qwen4_extras_checksum_mismatch",
            }

        t_r0 = time.perf_counter()
        cache = _restore_qwen4_dynamic_cache(mres.restored_state, extras, self.text_config, self.device)
        restore_ms = round(float(mres.restore_ms) + (time.perf_counter() - t_r0) * 1000.0, 4)
        return cache, int(mres.matched_len), {
            "hit": True,
            "matched_len": int(mres.matched_len),
            "delta_len": len(prompt_ids) - int(mres.matched_len),
            "tier": str(mres.storage_tier),
            "lookup_ms": float(mres.lookup_ms),
            "restore_ms": restore_ms,
            "miss_reason": None,
        }

    def attach_self_critic(self, critic_head: Any = None) -> None:
        """Attach optional Wave 27B `BakedLaggedSelfCriticHead` onto `model.model.hyper_connection_mixer`."""
        self.detach_self_critic()
        if critic_head is None:
            from .baked_lagged_self_critic import BakedLaggedSelfCriticHead, BakedSelfCriticConfig

            d_model = int(getattr(self.text_config, "hidden_size", 2048))
            n_layers = max(1, int(getattr(self.text_config, "num_hidden_layers", 40)))
            cfg = BakedSelfCriticConfig(
                d_model=d_model,
                attach_layer=min(36, n_layers - 1),
            )
            critic_head = BakedLaggedSelfCriticHead(cfg).to(device=self.device).eval()
        else:
            critic_head = critic_head.to(device=self.device).eval()

        hook_target = getattr(getattr(self.model, "model", None), "hyper_connection_mixer", None)
        if hook_target is None:
            hook_target = getattr(getattr(self.model, "model", None), "norm", None)
        if hook_target is None:
            raise RuntimeError("Cannot attach BakedLaggedSelfCriticHead: model has no hyper_connection_mixer or norm")

        def _critic_forward_hook(_mod: Any, _inputs: Any, output: Any) -> Any:
            phase = self._self_critic_phase
            if phase == "idle" or not self._self_critic_enabled or self._self_critic_head is None:
                return output
            if not hasattr(output, "ndim") or int(output.ndim) != 3 or int(output.shape[0]) != 1:
                return output
            if phase == "prefill":
                g_vec = output[0, -1, :]
                self._self_critic_head.set_goal(g_vec, reset_buffer=True, strict=False)
                return output
            if phase == "decode" and int(output.shape[1]) == 1:
                h_in = output[0, 0, :]
                cres = self._self_critic_head(h_in, update_buffer=True)
                self._self_critic_totals["steps"] += 1
                self._self_critic_run_stats["steps"] = int(self._self_critic_run_stats.get("steps", 0)) + 1
                self._self_critic_run_stats["max_drift_score"] = max(
                    float(self._self_critic_run_stats.get("max_drift_score", 0.0)),
                    float(cres.drift_score),
                )
                self._self_critic_run_stats["max_loop_score"] = max(
                    float(self._self_critic_run_stats.get("max_loop_score", 0.0)),
                    float(cres.loop_score),
                )
                self._self_critic_run_stats["max_instability_score"] = max(
                    float(self._self_critic_run_stats.get("max_instability_score", 0.0)),
                    float(cres.instability_score),
                )
                self._self_critic_run_stats["max_severity"] = max(
                    float(self._self_critic_run_stats.get("max_severity", 0.0)),
                    float(cres.severity),
                )
                self._self_critic_run_stats["last_alpha"] = float(cres.alpha)
                if cres.rejected:
                    self._self_critic_totals["rejected_steps"] += 1
                    self._self_critic_run_stats["rejected_steps"] = (
                        int(self._self_critic_run_stats.get("rejected_steps", 0)) + 1
                    )
                if cres.rewind_flag:
                    self._self_critic_totals["rewind_events"] += 1
                    self._self_critic_run_stats["rewind_events"] = (
                        int(self._self_critic_run_stats.get("rewind_events", 0)) + 1
                    )
                if cres.steered and not cres.rejected:
                    self._self_critic_totals["steered_steps"] += 1
                    self._self_critic_run_stats["steered_steps"] = (
                        int(self._self_critic_run_stats.get("steered_steps", 0)) + 1
                    )
                    steered_out = output.clone()
                    steered_out[0, 0, :] = cres.h_steered.to(device=output.device, dtype=output.dtype)
                    return steered_out
            return output

        self._self_critic_head = critic_head
        self._self_critic_enabled = True
        self._self_critic_hook_handle = hook_target.register_forward_hook(_critic_forward_hook)

    def detach_self_critic(self) -> None:
        if self._self_critic_hook_handle is not None:
            try:
                self._self_critic_hook_handle.remove()
            except Exception:
                pass
            self._self_critic_hook_handle = None
        self._self_critic_head = None
        self._self_critic_enabled = False
        self._self_critic_phase = "idle"

    def vram_telemetry(self) -> dict[str, float]:
        return get_vram_telemetry(self.device)

    def deltanet_telemetry(self) -> dict[str, Any]:
        return {k: v for k, v in self._deltanet_info.items() if not callable(v)}

    def prefix_cache_telemetry(self) -> dict[str, Any]:
        """Return live Wave 28A `HybridPrefixRadixCache` telemetry for `/health` & `helix_telemetry`."""
        base: dict[str, Any] = {
            "enabled": bool(self._prefix_cache_enabled and self._prefix_cache is not None),
            "prefill_chunk_size": int(self.prefill_chunk_size),
            "last_prefix_cache_hit_tokens": int(self._last_prefix_hit_tokens),
            "last_prefix_delta_tokens": int(self._last_prefix_delta_tokens),
            "last_prefill_ms": round(float(self._last_prefill_ms), 2),
            "last_decode_tok_per_s": round(float(self._last_decode_tok_per_s), 3),
        }
        if self._prefix_cache is not None:
            with self._prefix_lock:
                st = self._prefix_cache.stats()
                base.update(st)
                base["qwen4_extras_cached"] = len(self._prefix_qwen4_extras)
        else:
            base.update({
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
                "snapshots_total": 0,
                "snapshots_hot": 0,
                "snapshots_cold_e8": 0,
                "total_ram_bytes": 0,
                "total_prefill_tokens_saved": 0,
                "qwen4_extras_cached": 0,
            })
        return base

    def self_critic_telemetry(self) -> dict[str, Any]:
        """Return live Wave 27B `BakedLaggedSelfCriticHead` hook telemetry."""
        return {
            "enabled": bool(self._self_critic_enabled and self._self_critic_head is not None),
            "attached": self._self_critic_head is not None,
            "d_model": int(self._self_critic_head.cfg.d_model) if self._self_critic_head is not None else 0,
            "attach_layer": int(self._self_critic_head.cfg.attach_layer) if self._self_critic_head is not None else -1,
            **dict(self._self_critic_totals),
        }

    def expert_dispatch_summary(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for mod in self.expert_modules:
            for k, v in mod.dispatch_stats.items():
                totals[k] = totals.get(k, 0) + int(v)
        return totals

    def expert_telemetry(self) -> dict[str, Any]:
        """Return aggregated Wave 24B expert telemetry across all mounted layers for `/health` & diagnostics."""
        totals = self.expert_dispatch_summary()
        gu_fwht = int(totals.get("gate_up_fwht_calls", 0))
        saved = int(totals.get("fwht_calls_saved", 0))
        denom = gu_fwht + saved
        fwht_red_pct = round(100.0 * float(saved) / float(denom), 2) if denom > 0 else 0.0
        layer_tels = [mod.expert_telemetry() for mod in self.expert_modules]
        return {
            "num_expert_layers": len(self.expert_modules),
            "use_fused_gate_up_silu": any(bool(t.get("use_fused_gate_up_silu")) for t in layer_tels),
            "use_zero_sync_dispatch": any(bool(t.get("use_zero_sync_dispatch")) for t in layer_tels),
            "fused_warm_layers": sum(1 for t in layer_tels if t.get("fused_warm_ready")),
            "fused_cold_layers": sum(1 for t in layer_tels if t.get("fused_cold_ready")),
            "zero_sync_router_layers": sum(1 for t in layer_tels if t.get("zero_sync_router_ready")),
            "zero_sync_active_layers": sum(1 for t in layer_tels if t.get("zero_sync_active")),
            "fused_gate_up_silu_calls": int(totals.get("fused_gate_up_silu_calls", 0)),
            "fused_gate_up_silu_experts": int(totals.get("fused_gate_up_silu_experts", 0)),
            "zero_sync_dispatch_calls": int(totals.get("zero_sync_dispatch_calls", 0)),
            "prefill_batched_e8_gemm": int(totals.get("prefill_batched_e8_gemm", 0)),
            "prefill_batched_hero_gemm": int(totals.get("prefill_batched_hero_gemm", 0)),
            "prefill_triton_batched_warm_pairs": int(totals.get("prefill_triton_batched_warm_pairs", 0)),
            "prefill_triton_batched_cold_pairs": int(totals.get("prefill_triton_batched_cold_pairs", 0)),
            "prefill_triton_dequant_gemm": int(totals.get("prefill_triton_dequant_gemm", 0)),
            "cold_tans_batched_launches": int(totals.get("cold_tans_batched_launches", 0)),
            "gate_up_fwht_calls": gu_fwht,
            "fwht_calls": int(totals.get("fwht_calls", 0)),
            "fwht_calls_saved": saved,
            "fwht_kernel_launches": int(totals.get("fwht_kernel_launches", 0)),
            "gate_up_fwht_reduction_pct": fwht_red_pct,
            "dispatch_stats": totals,
        }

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

    def clear_prefix_cache(self) -> None:
        with self._prefix_lock:
            self._prefix_qwen4_extras.clear()
            if self._prefix_cache_enabled and self._prefix_cache is not None:
                self._init_prefix_cache(
                    max_hot_snapshots=self._prefix_cache.max_hot_snapshots,
                    max_ram_bytes=self._prefix_cache.max_ram_bytes,
                    enable_cold_e8=self._prefix_cache.enable_cold_e8,
                )

    def clear_caches(self) -> None:
        for mod in self.expert_modules:
            mod.clear_decode_cache()
        for pm in self.ple_modules:
            pm.clear_cache()
        self.clear_prefix_cache()

    def unload(self) -> None:
        """Release model weights & cached GPU buffers cleanly to reclaim CUDA VRAM."""
        torch = _get_torch()
        self.detach_self_critic()
        self.clear_caches()
        self._prefix_cache = None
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
        repetition_penalty: float = 1.0,
        eos_token_ids: Sequence[int] | None = None,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
        use_prefix_cache: bool = True,
        checkpoint_positions: Sequence[int] | None = None,
        prefill_chunk_size: int | None = None,
        enable_self_critic: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream incremental token deltas (`{'type': 'delta', 'text': ..., 'token_id': ...}`) + final `{'type': 'done', 'result': ...}`."""
        torch = _get_torch()
        from transformers.cache_utils import DynamicCache

        prompt_list = [int(t) for t in prompt_ids]
        if not prompt_list:
            raise ValueError("prompt_ids must be non-empty")
        n_prompt = len(prompt_list)
        max_tok = max(1, int(max_new_tokens))
        stop_set = set(int(i) for i in (eos_token_ids if eos_token_ids is not None else self.tokenizer.eos_token_ids))
        stop_seqs = [str(s) for s in (stop or []) if s]
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        rep_pen = float(repetition_penalty)
        chunk_sz = max(1, int(prefill_chunk_size if prefill_chunk_size is not None else self.prefill_chunk_size))

        for mod in self.expert_modules:
            mod.reset_stats()
        ple_before = self.ple_telemetry_summary()
        dn_before = int(self._deltanet_info.get("fused_steps", 0))

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        generated_ids: list[int] = []
        seen_ids: set[int] = set()
        use_rep_pen = bool(math.isfinite(rep_pen) and rep_pen > 0.0 and abs(rep_pen - 1.0) > 1e-6)
        need_logits_scratch = bool(use_rep_pen or float(temperature) > 1e-6)
        seen_idx_buf = torch.empty((max_tok,), dtype=torch.long, device=self.device) if use_rep_pen else None
        seen_count = 0
        logits_f32_buf: Any = None
        stream_dec = (
            self.tokenizer.create_stream_decoder(skip_special_tokens=True, preserve_structural_tokens=True)
            if hasattr(self.tokenizer, "create_stream_decoder")
            else None
        )
        emitted_parts: list[str] = []
        pending_stop_buf = ""
        emitted_text = ""
        hit_stop = False
        finish_reason = "length"
        step_id_buf = torch.empty((1, 1), dtype=torch.long, device=self.device)

        t_total_0 = time.perf_counter()
        prefill_ms = 0.0
        decode_ms = 0.0
        decode_steps = 0

        # 0. Wave 28A Prefix Radix Cache Lookup (reuses BOTH 10 Full/QSA KV + 30 DeltaNet + PLE states!)
        want_prefix_cache = bool(use_prefix_cache and self._prefix_cache_enabled and self._prefix_cache is not None)
        if want_prefix_cache:
            restored_cache, matched_len, match_info = self._match_and_restore_prefix(prompt_list)
        else:
            restored_cache, matched_len = None, 0
            match_info = {
                "hit": False,
                "matched_len": 0,
                "delta_len": n_prompt,
                "tier": "none",
                "lookup_ms": 0.0,
                "restore_ms": 0.0,
                "miss_reason": "bypassed",
            }
        cache = restored_cache if restored_cache is not None else DynamicCache(config=self.text_config)
        delta_len = n_prompt - matched_len

        # Compute clean ordered prefill segments respecting checkpoint_positions & chunk_sz
        req_cps = {int(cp) for cp in (checkpoint_positions or ()) if matched_len < int(cp) < n_prompt}
        cut_targets = sorted(req_cps | {n_prompt})
        segments: list[tuple[int, int, bool]] = []
        cur_pos = matched_len
        for target_end in cut_targets:
            while cur_pos < target_end:
                nxt = min(cur_pos + chunk_sz, target_end)
                is_cp = (nxt in req_cps) or (nxt == n_prompt)
                segments.append((cur_pos, nxt, is_cp))
                cur_pos = nxt

        critic_active = bool(
            self._self_critic_head is not None
            and (self._self_critic_enabled if enable_self_critic is None else bool(enable_self_critic))
        )
        self._self_critic_run_stats = {
            "enabled": critic_active,
            "steps": 0,
            "steered_steps": 0,
            "rewind_events": 0,
            "rejected_steps": 0,
            "max_drift_score": 0.0,
            "max_loop_score": 0.0,
            "max_instability_score": 0.0,
            "max_severity": 0.0,
            "last_alpha": 0.0,
        }

        try:
            with torch.no_grad():
                # 1. Chunked Delta Prefill (computes lm_head logits ONLY for the final position of each chunk!)
                t_pre_0 = time.perf_counter()
                out = None
                for seg_start, seg_end, should_snap in segments:
                    is_final_seg = seg_end == n_prompt
                    self._self_critic_phase = "prefill" if (critic_active and is_final_seg) else "idle"
                    chunk_t = torch.tensor([prompt_list[seg_start:seg_end]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=chunk_t, cache=cache, use_cache=True, logits_to_keep=1)
                    if should_snap and want_prefix_cache:
                        self._snapshot_and_insert_prefix(cache, prompt_list[:seg_end])
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                prefill_ms = (time.perf_counter() - t_pre_0) * 1000.0
                assert out is not None

                first_logits = out.logits[0, -1, :]
                vocab_n = int(first_logits.shape[-1])
                if need_logits_scratch:
                    logits_f32_buf = torch.empty((vocab_n,), dtype=torch.float32, device=first_logits.device)

                next_id = _sample_next_token(
                    first_logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    generator=gen,
                    repetition_penalty=rep_pen,
                    seen_idx_tensor=(seen_idx_buf[:0] if seen_idx_buf is not None else None),
                    logits_f32_buf=logits_f32_buf,
                )

                # 2. Autoregressive single-token decode yielding O(1) incremental UTF-8-safe deltas
                t_dec_0 = time.perf_counter()
                for step in range(max_tok):
                    if next_id in stop_set:
                        finish_reason = "stop"
                        break
                    generated_ids.append(next_id)
                    if use_rep_pen and 0 <= next_id < vocab_n and next_id not in seen_ids:
                        seen_ids.add(next_id)
                        if seen_idx_buf is not None and seen_count < max_tok:
                            seen_idx_buf[seen_count].fill_(next_id)
                            seen_count += 1
                    else:
                        seen_ids.add(next_id)

                    if stream_dec is not None:
                        piece = stream_dec.push(next_id)
                        if not stop_seqs:
                            if piece:
                                emitted_parts.append(piece)
                                yield {"type": "delta", "text": piece, "token_id": next_id}
                        else:
                            if piece:
                                pending_stop_buf += piece
                            earliest_idx = -1
                            for sseq in stop_seqs:
                                pos = pending_stop_buf.find(sseq)
                                if pos != -1 and (earliest_idx == -1 or pos < earliest_idx):
                                    earliest_idx = pos
                            if earliest_idx != -1:
                                flush_txt = pending_stop_buf[:earliest_idx]
                                pending_stop_buf = ""
                                if flush_txt:
                                    emitted_parts.append(flush_txt)
                                    yield {"type": "delta", "text": flush_txt, "token_id": next_id}
                                finish_reason = "stop"
                                hit_stop = True
                            else:
                                hold = 0
                                p_len = len(pending_stop_buf)
                                for sseq in stop_seqs:
                                    lim = min(p_len, len(sseq) - 1)
                                    for k in range(lim, hold, -1):
                                        if pending_stop_buf.endswith(sseq[:k]):
                                            hold = k
                                            break
                                emit_len = p_len - hold
                                if emit_len > 0:
                                    delta = pending_stop_buf[:emit_len]
                                    pending_stop_buf = pending_stop_buf[emit_len:]
                                    emitted_parts.append(delta)
                                    yield {"type": "delta", "text": delta, "token_id": next_id}
                    else:
                        decoded_so_far = self.tokenizer.decode(
                            generated_ids, skip_special_tokens=True, preserve_structural_tokens=True
                        )
                        safe_text = decoded_so_far
                        if safe_text.endswith("\ufffd") and step + 1 < max_tok:
                            safe_text = safe_text.rstrip("\ufffd")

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
                            delta = self.tokenizer.decode(
                                [next_id], skip_special_tokens=True, preserve_structural_tokens=True
                            )
                            if stop_seqs:
                                for sseq in stop_seqs:
                                    if sseq in delta:
                                        delta = delta.split(sseq, 1)[0]
                            emitted_text = safe_text
                            if delta:
                                yield {"type": "delta", "text": delta, "token_id": next_id}

                    if hit_stop or (step + 1 >= max_tok):
                        break

                    self._self_critic_phase = "decode" if critic_active else "idle"
                    step_id_buf.fill_(next_id)
                    out = self.model(input_ids=step_id_buf, cache=cache, use_cache=True, logits_to_keep=1)
                    next_id = _sample_next_token(
                        out.logits[0, -1, :],
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        generator=gen,
                        repetition_penalty=rep_pen,
                        seen_idx_tensor=(seen_idx_buf[:seen_count] if seen_idx_buf is not None else None),
                        logits_f32_buf=logits_f32_buf,
                    )
                    decode_steps += 1

                # Flush any held-back partial UTF-8 bytes or stop-prefix buffer at end of generation
                if stream_dec is not None:
                    tail_piece = stream_dec.finish()
                    if not stop_seqs:
                        if tail_piece and generated_ids:
                            emitted_parts.append(tail_piece)
                            yield {"type": "delta", "text": tail_piece, "token_id": generated_ids[-1]}
                    elif not hit_stop:
                        if tail_piece:
                            pending_stop_buf += tail_piece
                        if pending_stop_buf:
                            earliest_idx = -1
                            for sseq in stop_seqs:
                                pos = pending_stop_buf.find(sseq)
                                if pos != -1 and (earliest_idx == -1 or pos < earliest_idx):
                                    earliest_idx = pos
                            if earliest_idx != -1:
                                pending_stop_buf = pending_stop_buf[:earliest_idx]
                                finish_reason = "stop"
                            if pending_stop_buf and generated_ids:
                                emitted_parts.append(pending_stop_buf)
                                yield {"type": "delta", "text": pending_stop_buf, "token_id": generated_ids[-1]}
                    emitted_text = "".join(emitted_parts)
                else:
                    final_decoded = self.tokenizer.decode(
                        generated_ids, skip_special_tokens=True, preserve_structural_tokens=True
                    )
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
        finally:
            self._self_critic_phase = "idle"

        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        n_gen = len(generated_ids)
        tok_per_s = (float(n_gen) / max(1e-6, total_ms / 1000.0)) if n_gen > 0 else 0.0
        decode_tok_per_s = (
            (float(decode_steps) / max(1e-6, decode_ms / 1000.0))
            if decode_steps > 0
            else tok_per_s
        )
        self._last_prefix_hit_tokens = int(matched_len)
        self._last_prefix_delta_tokens = int(delta_len)
        self._last_prefill_ms = float(prefill_ms)
        self._last_decode_tok_per_s = float(decode_tok_per_s)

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
            prompt_tokens=n_prompt,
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
            prefix_cache_hit=bool(match_info["hit"]),
            prefix_cache_hit_tokens=int(matched_len),
            prefix_delta_tokens=int(delta_len),
            prefix_cache_tier=str(match_info["tier"]),
            prefix_cache_lookup_ms=round(float(match_info["lookup_ms"]), 3),
            prefix_cache_restore_ms=round(float(match_info["restore_ms"]), 3),
            self_critic_telemetry=dict(self._self_critic_run_stats),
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
        repetition_penalty: float = 1.0,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
        use_prefix_cache: bool = True,
        prefill_chunk_size: int | None = None,
        enable_self_critic: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Format chat messages with official Qwen4 ChatML + safe `encode_chat` and stream tokens incrementally."""
        prompt_ids, boundaries = self.tokenizer.encode_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            return_boundaries=True,
        )
        yield from self.stream_generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop=stop,
            seed=seed,
            use_prefix_cache=use_prefix_cache,
            checkpoint_positions=boundaries,
            prefill_chunk_size=prefill_chunk_size,
            enable_self_critic=enable_self_critic,
        )

    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        eos_token_ids: Sequence[int] | None = None,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
        use_prefix_cache: bool = True,
        checkpoint_positions: Sequence[int] | None = None,
        prefill_chunk_size: int | None = None,
        enable_self_critic: bool | None = None,
    ) -> NativeGenerationResult:
        """Run exact prefill + cached single-token autoregressive decode on `Qwen4MoeForCausalLM`."""
        final_res: NativeGenerationResult | None = None
        for ev in self.stream_generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            eos_token_ids=eos_token_ids,
            stop=stop,
            seed=seed,
            use_prefix_cache=use_prefix_cache,
            checkpoint_positions=checkpoint_positions,
            prefill_chunk_size=prefill_chunk_size,
            enable_self_critic=enable_self_critic,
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
        repetition_penalty: float = 1.0,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        stop: Sequence[str] | None = None,
        seed: int = 2026,
        use_prefix_cache: bool = True,
        prefill_chunk_size: int | None = None,
        enable_self_critic: bool | None = None,
    ) -> NativeGenerationResult:
        """Format chat messages with official Qwen4 ChatML + offline `tiktoken` and generate a reply."""
        prompt_ids, boundaries = self.tokenizer.encode_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            return_boundaries=True,
        )
        return self.generate_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop=stop,
            seed=seed,
            use_prefix_cache=use_prefix_cache,
            checkpoint_positions=boundaries,
            prefill_chunk_size=prefill_chunk_size,
            enable_self_critic=enable_self_critic,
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
    use_fused_gate_up_silu: bool = True,
    use_zero_sync_dispatch: bool = True,
    enable_prefix_cache: bool = True,
    prefix_cache_max_hot: int = 8,
    prefix_cache_max_ram_bytes: int = 2 * 1024 * 1024 * 1024,
    prefill_chunk_size: int = 512,
    enable_self_critic: bool = False,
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
        # Preserve FP32 for GatedDeltaNet `A_log` & `dt_bias` (`mamba_ssm_dtype == "float32"`)!
        for raw_pk, t_val in list(passthrough.items()):
            if _is_aux_skip_key(raw_pk):
                skipped_aux_keys.append(raw_pk)
                continue
            target_k = _normalize_text_key(raw_pk)
            if target_k not in expected_keys:
                unexpected_keys.append(raw_pk)
                continue
            keep_fp32 = target_k.endswith(".A_log") or target_k.endswith(".dt_bias")
            if t_val.is_floating_point():
                target_dt = torch.float32 if (keep_fp32 and t_val.dtype == torch.float32) else c_dtype
                t_cast = t_val.to(device=dev, dtype=target_dt)
            else:
                t_cast = t_val.to(device=dev)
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
                use_fused_gate_up_silu=use_fused_gate_up_silu,
                use_zero_sync_dispatch=use_zero_sync_dispatch,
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
                elif ckind == "ple_e8_2bit":
                    pref = f"{orig_key}.__helix_ple_e8_2bit"
                    codes_u16 = sf.get_tensor(f"{pref}.codes_u16").detach().to("cpu").contiguous()
                    row_scales = sf.get_tensor(f"{pref}.row_scales").detach().to("cpu", dtype=torch.float16).contiguous()
                    mean_bf16 = sf.get_tensor(f"{pref}.mean_bf16").detach().to("cpu", dtype=torch.bfloat16).contiguous()
                    signs_k = f"{pref}.signs_i8"
                    signs_i8 = (
                        sf.get_tensor(signs_k).detach().to("cpu", dtype=torch.int8).contiguous()
                        if signs_k in all_shard_keys
                        else None
                    )
                    oshape = cmeta.get("orig_shape")
                    n_rows = int(oshape[0]) if isinstance(oshape, (list, tuple)) and len(oshape) >= 2 else int(codes_u16.shape[0])
                    o_dim = int(oshape[1]) if isinstance(oshape, (list, tuple)) and len(oshape) >= 2 else int(mean_bf16.numel())
                    pad_dim = int(cmeta.get("padded_dim") or (int(codes_u16.shape[1]) * 8))
                    use_had = bool(cmeta.get("use_hadamard", signs_i8 is not None))
                    fwht_blk = int(cmeta.get("fwht_block_size") or pad_dim)
                    ple_pkg_2b = _PackedPLEE82BitShard(
                        num_rows=n_rows,
                        dim=o_dim,
                        padded_dim=pad_dim,
                        codes_u16=codes_u16,
                        row_scales_fp16=row_scales,
                        mean_bf16=mean_bf16,
                        signs_i8=signs_i8,
                        use_hadamard=use_had,
                        fwht_block_size=fwht_blk,
                        hadamard_seed=int(cmeta.get("hadamard_seed", 0)),
                        shift_val=float(cmeta.get("shift_val", 0.25)),
                    )
                    norm_key = _normalize_text_key(orig_key)
                    m_ple = _PLE_SHARD_RE.match(norm_key)
                    if m_ple:
                        base_k = m_ple.group("base")
                        shard_i = int(m_ple.group("idx"))
                        ple_shard_buckets.setdefault(base_k, {})[shard_i] = ple_pkg_2b
                    elif norm_key.endswith(".weight"):
                        ple_shard_buckets.setdefault(norm_key[: -len(".weight")], {})[0] = ple_pkg_2b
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
        "use_fused_gate_up_silu": bool(use_fused_gate_up_silu),
        "use_zero_sync_dispatch": bool(use_zero_sync_dispatch),
        "fused_gate_up_silu_layers": sum(
            1
            for m in expert_modules
            if (m.expert_telemetry()["fused_warm_ready"] or m.expert_telemetry()["fused_cold_ready"])
        ),
        "zero_sync_dispatch_layers": sum(
            1 for m in expert_modules if m._zero_sync_dispatcher is not None
        ),
        "experts_resident_mb": experts_gpu_mb,
        "expected_keys": len(expected_keys),
        "loaded_keys": len(loaded_keys),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "skipped_aux_keys": skipped_aux_keys,
        "stripped_aux_keys_count": len(stripped_manifest_keys),
        "tokenizer_backend": tokenizer.backend,
        "enable_prefix_cache": bool(enable_prefix_cache),
        "prefill_chunk_size": int(prefill_chunk_size),
        "enable_self_critic": bool(enable_self_critic),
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
        enable_prefix_cache=enable_prefix_cache,
        prefix_cache_max_hot=prefix_cache_max_hot,
        prefix_cache_max_ram_bytes=prefix_cache_max_ram_bytes,
        prefill_chunk_size=prefill_chunk_size,
        enable_self_critic=enable_self_critic,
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
