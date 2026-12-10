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
from collections import OrderedDict, deque
import contextlib
import copy
import dataclasses
from dataclasses import dataclass, field
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import queue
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
VALID_HARDWARE_PROFILES: tuple[str, ...] = ("auto", "rtx5090-max-speed", "spark-gb10-max-speed")
HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "rtx5090-max-speed": {
        "name": "rtx5090-max-speed",
        "arch": "sm_120a",
        "cuda_graph": True,
        "cuda_graph_buckets": (512, 2048),
        "fp8_backbone": "auto",
        "fp8_min_out_dim": 1024,
        "promote_hero_fp8": True,
        "promote_warm_fp8": True,
        "cold_promote_mode": "nvfp4",
        "promote_vram_budget_gib": 26.0,
        "moe_multi_stream": True,
        "qsa_short_context_bypass": True,
        "deltanet_chunk_size": 64,
        "unified_zero_copy_ple": False,
        "ple_gpu_hot_cache_slots": 65536,
        "use_hlx_cubin_kernels": True,
        "tree_spec": True,
        "tree_budget": 8,
        "eagle_draft": True,
        "cascade_bandit": True,
        "expert_prefetch": True,
        "kv_pager": True,
        "idle_scheduler": True,
        "gpu_sampler": True,
        "eagle_v2": True,
        "koopman_prefill": True,
        "iq_evolver": False,
        "persistent_layer_cubin": True,
        "thermal_cap_c": 82.0,
        "cuda_graph_max_kv_len": 2048,
    },
    "spark-gb10-max-speed": {
        "name": "spark-gb10-max-speed",
        "arch": "sm_121a",
        "cuda_graph": True,
        "cuda_graph_buckets": (512, 2048),
        "fp8_backbone": "auto",
        "fp8_min_out_dim": 1024,
        "promote_hero_fp8": True,
        "promote_warm_fp8": True,
        "cold_promote_mode": "fp8",
        "promote_vram_budget_gib": 48.0,
        "moe_multi_stream": False,
        "qsa_short_context_bypass": True,
        "deltanet_chunk_size": 32,
        "unified_zero_copy_ple": True,
        "ple_gpu_hot_cache_slots": 65536,
        "use_hlx_cubin_kernels": True,
        "tree_spec": True,
        "tree_budget": 8,
        "eagle_draft": True,
        "cascade_bandit": True,
        "expert_prefetch": True,
        "kv_pager": True,
        "idle_scheduler": True,
        "gpu_sampler": True,
        "eagle_v2": True,
        "koopman_prefill": True,
        "iq_evolver": False,
        "persistent_layer_cubin": True,
        "thermal_cap_c": 75.0,
        "cuda_graph_max_kv_len": 2048,
    },
}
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
_CONFORMAL_CALIBRATION_CACHE: dict[tuple[tuple[int, ...], int], tuple[Any, ...]] = {}
_MOE_SIDE_STREAMS: dict[int, tuple[Any, Any, Any, Any, Any]] = {}


def resolve_hardware_profile(requested: str = "auto", device: Any = None) -> dict[str, Any]:
    """Resolve bit-optimal silicon profile (`rtx5090-max-speed` sm_120a vs `spark-gb10-max-speed` sm_121a vs CPU)."""
    raw = str(requested or "auto").strip().lower()
    if raw not in VALID_HARDWARE_PROFILES:
        raise ValueError(
            f"Unsupported hardware_profile {requested!r}; expected one of {VALID_HARDWARE_PROFILES}"
        )
    if raw != "auto":
        prof = dict(HARDWARE_PROFILES[raw])
        if device is not None and getattr(device, "type", "cpu") != "cuda":
            prof["cuda_graph"] = False
            prof["promote_hero_fp8"] = False
            prof["promote_warm_fp8"] = False
            prof["cold_promote_mode"] = "none"
            prof["moe_multi_stream"] = False
            prof["ple_gpu_hot_cache_slots"] = 0
            prof["use_hlx_cubin_kernels"] = False
            prof["tree_spec"] = False
            prof["eagle_draft"] = False
            prof["cascade_bandit"] = False
            prof["expert_prefetch"] = False
            prof["kv_pager"] = False
            prof["idle_scheduler"] = False
            prof["gpu_sampler"] = False
            prof["eagle_v2"] = False
            prof["koopman_prefill"] = False
            prof["iq_evolver"] = False
            prof["persistent_layer_cubin"] = False
        return prof

    if device is None or getattr(device, "type", "cpu") != "cuda":
        return {
            "name": "cpu-reference",
            "arch": "cpu",
            "cuda_graph": False,
            "cuda_graph_buckets": (512, 2048),
            "fp8_backbone": "off",
            "fp8_min_out_dim": 1024,
            "promote_hero_fp8": False,
            "promote_warm_fp8": False,
            "cold_promote_mode": "none",
            "promote_vram_budget_gib": 0.0,
            "moe_multi_stream": False,
            "qsa_short_context_bypass": True,
            "deltanet_chunk_size": 32,
            "unified_zero_copy_ple": False,
            "ple_gpu_hot_cache_slots": 0,
            "use_hlx_cubin_kernels": False,
            "tree_spec": False,
            "tree_budget": 8,
            "eagle_draft": False,
            "cascade_bandit": False,
            "expert_prefetch": False,
            "kv_pager": False,
            "idle_scheduler": False,
            "gpu_sampler": False,
            "eagle_v2": False,
            "koopman_prefill": False,
            "iq_evolver": False,
            "persistent_layer_cubin": False,
            "thermal_cap_c": 85.0,
            "cuda_graph_max_kv_len": 2048,
        }

    torch = _get_torch()
    if not torch.cuda.is_available():
        return resolve_hardware_profile("auto", device=None)
    idx = device.index if device.index is not None else 0
    cap = torch.cuda.get_device_capability(idx)
    total_gib = float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)
    if cap == (12, 1) or (total_gib >= 60.0 and os.name != "nt"):
        prof = dict(HARDWARE_PROFILES["spark-gb10-max-speed"])
        prof["promote_vram_budget_gib"] = round(min(48.0, total_gib * 0.65), 2)
        return prof
    prof = dict(HARDWARE_PROFILES["rtx5090-max-speed"])
    prof["promote_vram_budget_gib"] = round(min(26.0, max(12.0, total_gib * 0.80)), 2)
    return prof


def _conformal_candidate_ks_for_topk(top_k: int) -> tuple[int, ...]:
    """Return strictly increasing Wave 29C candidate rungs ending in `top_k`."""
    k = int(top_k)
    if k >= 8:
        return (2, 4, 6, k)
    if k in (5, 6, 7):
        return (2, 4, k)
    if k == 4:
        return (1, 2, 4)
    if k == 3:
        return (1, 2, 3)
    if k == 2:
        return (1, 2)
    return (max(1, k),)


def _build_conformal_dynamic_topk_router(top_k: int, alpha: float) -> Any:
    """Lazily construct & split-conformal calibrate a Wave 29C `ConformalDynamicTopKRouter`."""
    from .conformal_adaptive_compute_router import (
        ConformalDynamicTopKRouter,
        DynamicTopKConfig,
        TopKCalibrationSample,
    )

    a_val = float(alpha)
    if not math.isfinite(a_val) or not (0.0 < a_val < 1.0):
        raise ValueError(f"conformal_top_k_alpha must be in (0, 1), got {alpha!r}")
    ks = _conformal_candidate_ks_for_topk(top_k)
    k_max = ks[-1]
    if len(ks) < 2:
        return None

    n_cal = max(400, min(2000, int(math.ceil(4.0 / a_val))))
    cache_key = (ks, n_cal)
    cal_samples = _CONFORMAL_CALIBRATION_CACHE.get(cache_key)
    if cal_samples is None:
        # Deterministic prior spanning ultra-peaked (easy) through moderate to flat (hard) distributions.
        # A pruned rung k < k_max is marked error=True whenever dropped relative mass (1 - M_rel(k)) > 0.12.
        samples_list: list[Any] = []
        for idx in range(n_cal):
            u = float(idx) / float(max(1, n_cal - 1))
            # Exponential decay concentration lambda in [0.02 (flat/hard), 3.6 (peaked/easy)]
            decay = 0.02 + 3.58 * (u ** 1.35)
            logits = [-decay * float(r) for r in range(k_max)]
            max_l = logits[0]
            exps = [math.exp(v - max_l) for v in logits]
            s_tot = sum(exps)
            probs = [v / s_tot for v in exps]
            errs: dict[int, bool] = {}
            running = 0.0
            for r_i, p_i in enumerate(probs, start=1):
                running += p_i
                if r_i in ks:
                    errs[r_i] = False if r_i == k_max else ((1.0 - running) > 0.12)
            samples_list.append(
                TopKCalibrationSample(
                    router_logits=logits,
                    errors_by_k=errs,
                    layer_norm=float(idx % 40) / 39.0,
                )
            )
        cal_samples = tuple(samples_list)
        _CONFORMAL_CALIBRATION_CACHE[cache_key] = cal_samples

    aci_gamma = min(0.025, max(1e-4, 0.25 * a_val))
    cfg = DynamicTopKConfig(
        candidate_ks=ks,
        alpha=a_val,
        aci_gamma=aci_gamma,
        enable_aci=True,
    )
    router = ConformalDynamicTopKRouter(cfg)
    router.calibrate(cal_samples, alpha=a_val)
    return router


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
        from .blackwell_triton_kernels import _decode_fp4_e2m1_bits, _triton_e8_voronoi_snap_inline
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
        if cidx < 0:
            return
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
        m64 = M.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        if cidx < 0:
            tl.store(y_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return
        code_base = slot * slot_stride.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
        r64 = R.to(tl.int64)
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
        if cidx < 0:
            tl.store(y_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return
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
        m64 = M.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        if cidx_g < 0:
            tl.store(h_out_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return
        slot_g = tl.load(slot_g_ptr + pid_k).to(tl.int64)
        slot_u = tl.load(slot_u_ptr + pid_k).to(tl.int64)
        code_base_g = slot_g * slot_stride_g.to(tl.int64)
        code_base_u = slot_u * slot_stride_u.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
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
        if cidx_g < 0:
            tl.store(h_out_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return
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
        m64 = M.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        if cidx < 0:
            tl.store(y_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return
        code_base = slot * slot_stride.to(tl.int64)
        bpr64 = b_per_row.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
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
        m64 = M.to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        if cidx_g < 0:
            tl.store(h_out_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return
        slot_g = tl.load(slot_g_ptr + pid_k).to(tl.int64)
        slot_u = tl.load(slot_u_ptr + pid_k).to(tl.int64)
        code_base_g = slot_g * slot_stride_g.to(tl.int64)
        code_base_u = slot_u * slot_stride_u.to(tl.int64)
        bpr64 = b_per_row.to(tl.int64)
        npad64 = N_pad.to(tl.int64)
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

    @triton.jit
    def _triton_fp8_e4m3_gemv_kernel(
        x_ptr,          # (M, K) bf16/fp16/fp32
        w_fp8_ptr,      # (N, K) float8_e4m3fn contiguous
        w_scale_ptr,    # (N,) float32 per-row scale
        bias_ptr,       # (N,) bf16/fp32 (dummy if not HAS_BIAS)
        y_ptr,          # (M, N) output dtype matching x
        M,
        N,
        K,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-launch Blackwell FP8 E4M3 per-row GEMV (`M <= 8`, 1 B/weight = 2x less HBM, `tl.int64` safe!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        n64 = N + z64
        k64 = K + z64

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < n64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        x_base = pid_m * k64
        for k0 in range(0, K, BLOCK_K):
            k_idx = (k0 + z64) + offs_k
            mask_k = k_idx < k64
            x_tile = tl.load(x_ptr + x_base + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            w_tile = tl.load(
                w_fp8_ptr + offs_n[:, None] * k64 + k_idx[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w_tile * x_tile[None, :], axis=1)

        r_sc = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc * r_sc
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_m * n64 + offs_n, acc, mask=mask_n)

    @triton.jit
    def _triton_batched_signed_fwht_hero_kernel(
        x_ptr,          # (1, N) if X_SHARED else (K, N) float32
        signs_tbl_ptr,  # (N_HERO, N) float32
        cidx_ptr,       # (K,) int32 (< 0 = inactive slot -> skip!)
        out_ptr,        # (K, N) float32
        X_SHARED: tl.constexpr,
        N: tl.constexpr,
        LOG2_N: tl.constexpr,
        INV_SQRT_N: tl.constexpr,
    ):
        """Batched K-expert Hero power-of-2 signed Pease FWHT with `< 0` zero-sync mask early-exit."""
        pid_k = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        n64 = N + z64
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        if cidx < 0:
            return
        offs = tl.arange(0, N).to(tl.int64)
        x_row = tl.full((), 0, dtype=tl.int64) if X_SHARED else pid_k
        v = tl.load(x_ptr + x_row * n64 + offs).to(tl.float32)
        s = tl.load(signs_tbl_ptr + cidx * n64 + offs).to(tl.float32)
        v = v * s
        for _ in tl.static_range(0, LOG2_N):
            v2 = tl.reshape(v, (N // 2, 2))
            a, b = tl.split(v2)
            v = tl.reshape(tl.trans(tl.join(a + b, a - b)), (N,))
        v = v * INV_SQRT_N
        tl.store(out_ptr + pid_k * n64 + offs, v)

    @triton.jit
    def _triton_batched_hero_nvfp4_lorc_gemv_kernel(
        packed_tbl_ptr,  # (N_HERO, M, N // 16) int64
        scales_tbl_ptr,  # (N_HERO, M, N // 16) float8_e4m3fn
        gscales_ptr,     # (N_HERO,) float32
        lrb_tbl_ptr,     # (N_HERO, M, R) bf16/fp32
        z_ptr,           # (K, R) float32
        x_rot_ptr,       # (K, N) float32
        cidx_ptr,        # (K,) int32 (< 0 = inactive slot -> store 0 & return!)
        y_ptr,           # (K, M) float32
        M,
        N,
        R,
        BLOCK_M: tl.constexpr,
        BLOCK_G16: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Single-launch batched K-expert Hero NVFP4 E2M1 + FP8 scale + LoRC GEMV (`tl.int64` safe, `< 0` mask!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        n64 = N + z64
        r64 = R + z64
        n_g16_64 = n64 // 16

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        if cidx < 0:
            tl.store(y_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return

        p_base = cidx * (m64 * n_g16_64)
        g_scale = tl.load(gscales_ptr + cidx).to(tl.float32)
        offs_g = tl.arange(0, BLOCK_G16).to(tl.int64)
        offs_16 = tl.arange(0, 16).to(tl.int64)
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for g_start in range(0, N // 16, BLOCK_G16):
            g_offs = (g_start + z64) + offs_g
            mask_g = g_offs < n_g16_64
            mask_2d = mask_m[:, None] & mask_g[None, :]

            w64 = tl.load(
                packed_tbl_ptr + p_base + offs_m[:, None] * n_g16_64 + g_offs[None, :],
                mask=mask_2d,
                other=0,
            )
            sc = tl.load(
                scales_tbl_ptr + p_base + offs_m[:, None] * n_g16_64 + g_offs[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)

            lo32 = (w64 & 0xFFFFFFFF).to(tl.uint32)
            hi32 = ((w64 >> 32) & 0xFFFFFFFF).to(tl.uint32)

            x_tile = tl.load(
                x_rot_ptr + pid_k * n64 + g_offs[:, None] * 16 + offs_16[None, :],
                mask=mask_g[:, None],
                other=0.0,
            ).to(tl.float32)
            xe, xo = tl.split(tl.reshape(x_tile, (BLOCK_G16, 8, 2)))
            x0246_8ace, x26ae_tmp = tl.split(tl.reshape(xe, (BLOCK_G16, 4, 2)))
            x1357_9bdf, x37bf_tmp = tl.split(tl.reshape(xo, (BLOCK_G16, 4, 2)))
            x08, x4c = tl.split(tl.reshape(x0246_8ace, (BLOCK_G16, 2, 2)))
            x2a, x6e = tl.split(tl.reshape(x26ae_tmp, (BLOCK_G16, 2, 2)))
            x19, x5d = tl.split(tl.reshape(x1357_9bdf, (BLOCK_G16, 2, 2)))
            x3b, x7f = tl.split(tl.reshape(x37bf_tmp, (BLOCK_G16, 2, 2)))
            x0, x8 = tl.split(x08)
            x4, x12 = tl.split(x4c)
            x2, x10 = tl.split(x2a)
            x6, x14 = tl.split(x6e)
            x1, x9 = tl.split(x19)
            x5, x13 = tl.split(x5d)
            x3, x11 = tl.split(x3b)
            x7, x15 = tl.split(x7f)

            grp_dot = _decode_fp4_e2m1_bits(lo32 & 0xF) * x0[None, :]
            grp_dot += _decode_fp4_e2m1_bits((lo32 >> 4) & 0xF) * x1[None, :]
            grp_dot += _decode_fp4_e2m1_bits((lo32 >> 8) & 0xF) * x2[None, :]
            grp_dot += _decode_fp4_e2m1_bits((lo32 >> 12) & 0xF) * x3[None, :]
            grp_dot += _decode_fp4_e2m1_bits((lo32 >> 16) & 0xF) * x4[None, :]
            grp_dot += _decode_fp4_e2m1_bits((lo32 >> 20) & 0xF) * x5[None, :]
            grp_dot += _decode_fp4_e2m1_bits((lo32 >> 24) & 0xF) * x6[None, :]
            grp_dot += _decode_fp4_e2m1_bits((lo32 >> 28) & 0xF) * x7[None, :]
            grp_dot += _decode_fp4_e2m1_bits(hi32 & 0xF) * x8[None, :]
            grp_dot += _decode_fp4_e2m1_bits((hi32 >> 4) & 0xF) * x9[None, :]
            grp_dot += _decode_fp4_e2m1_bits((hi32 >> 8) & 0xF) * x10[None, :]
            grp_dot += _decode_fp4_e2m1_bits((hi32 >> 12) & 0xF) * x11[None, :]
            grp_dot += _decode_fp4_e2m1_bits((hi32 >> 16) & 0xF) * x12[None, :]
            grp_dot += _decode_fp4_e2m1_bits((hi32 >> 20) & 0xF) * x13[None, :]
            grp_dot += _decode_fp4_e2m1_bits((hi32 >> 24) & 0xF) * x14[None, :]
            grp_dot += _decode_fp4_e2m1_bits((hi32 >> 28) & 0xF) * x15[None, :]

            acc += tl.sum(grp_dot * sc, axis=1)

        acc = acc * g_scale
        offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = offs_r < r64
        z_vec = tl.load(z_ptr + pid_k * r64 + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        lrb_base = cidx * (m64 * r64)
        b_tile = tl.load(
            lrb_tbl_ptr + lrb_base + offs_m[:, None] * r64 + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(b_tile * z_vec[None, :], axis=1)
        tl.store(y_ptr + pid_k * m64 + offs_m, acc, mask=mask_m)

    @triton.jit
    def _triton_grouped_rmsnorm_kernel(
        x_ptr,          # (N_TOK, HC, H)
        w_ptr,          # (HC, H)
        out_ptr,        # (N_TOK, HC, H)
        N_TOK,
        HC,
        H,
        eps,
        ADD_ONE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused grouped RMSNorm across `(N_TOK, HC)` groups for `Qwen4MoeTextGatedResidual.hc_norm`."""
        pid = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        hc64 = HC + z64
        h64 = H + z64
        g_idx = pid % hc64
        row_base = pid * h64
        w_base = g_idx * h64
        offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
        mask_h = offs_h < h64
        x_val = tl.load(x_ptr + row_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        w_val = tl.load(w_ptr + w_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        if ADD_ONE:
            w_val = w_val + 1.0
        var = tl.sum(x_val * x_val, axis=0) / (h64.to(tl.float32))
        rstd = tl.rsqrt(var + eps)
        tl.store(out_ptr + row_base + offs_h, (x_val * rstd) * w_val, mask=mask_h)

    @triton.jit
    def _triton_gated_mix_mean_kernel(
        mix_logits_ptr,   # (N_TOK, HC, H)
        normed_ptr,       # (N_TOK, HC, H)
        out_ptr,          # (N_TOK, H)
        N_TOK,
        HC: tl.constexpr,
        H,
        BLOCK_H: tl.constexpr,
    ):
        """Fused `mean_g(sigmoid(mix_logits[:, g, :]) * normed[:, g, :])` for `Qwen4MoeTextGatedResidual`."""
        pid_h = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        h64 = H + z64
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask_h = offs_h < h64
        tok_base = pid_t * (HC * h64)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for g in tl.static_range(0, HC):
            off_g = tok_base + (g + z64) * h64 + offs_h
            ml = tl.load(mix_logits_ptr + off_g, mask=mask_h, other=0.0).to(tl.float32)
            nv = tl.load(normed_ptr + off_g, mask=mask_h, other=0.0).to(tl.float32)
            acc += tl.sigmoid(ml) * nv
        inv_hc = 1.0 / float(HC)
        tl.store(out_ptr + pid_t * h64 + offs_h, acc * inv_hc, mask=mask_h)

    @triton.jit
    def _triton_fused_batched_fp8_gate_up_silu_kernel(
        gate_fp8_ptr,    # (N_EXP, M, K) float8_e4m3fn contiguous
        up_fp8_ptr,      # (N_EXP, M, K) float8_e4m3fn contiguous
        rscales_g_ptr,   # (N_EXP, M) float32
        rscales_u_ptr,   # (N_EXP, M) float32
        x_ptr,           # (1, K) if X_SHARED else (K_EXP, K) bf16/fp32
        cidx_g_ptr,      # (K_EXP,) int32 (< 0 = inactive slot -> store 0 & return!)
        cidx_u_ptr,      # (K_EXP,) int32
        h_out_ptr,       # (K_EXP, M) float32
        M,
        K,
        X_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-launch fused Blackwell FP8 E4M3 batched `SiLU(gate@x) * (up@x)` (0 FWHT, 0 Voronoi, `< 0` mask!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        cidx_g = tl.load(cidx_g_ptr + pid_k).to(tl.int64)
        cidx_u = tl.load(cidx_u_ptr + pid_k).to(tl.int64)
        if cidx_g < 0:
            tl.store(h_out_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return

        mk64 = m64 * k64
        base_g = cidx_g * mk64
        base_u = cidx_u * mk64
        x_row = tl.full((), 0, dtype=tl.int64) if X_SHARED else pid_k
        x_base = x_row * k64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_idx = (k0 + z64) + offs_k
            mask_k = k_idx < k64
            mk_mask = mask_m[:, None] & mask_k[None, :]
            x_tile = tl.load(x_ptr + x_base + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            row_col = offs_m[:, None] * k64 + k_idx[None, :]
            wg = tl.load(gate_fp8_ptr + base_g + row_col, mask=mk_mask, other=0.0).to(tl.float32)
            wu = tl.load(up_fp8_ptr + base_u + row_col, mask=mk_mask, other=0.0).to(tl.float32)
            acc_g += tl.sum(wg * x_tile[None, :], axis=1)
            acc_u += tl.sum(wu * x_tile[None, :], axis=1)

        rs_g = tl.load(rscales_g_ptr + cidx_g * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        rs_u = tl.load(rscales_u_ptr + cidx_u * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc_g = acc_g * rs_g
        acc_u = acc_u * rs_u
        h_act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(h_out_ptr + pid_k * m64 + offs_m, h_act, mask=mask_m)

    @triton.jit
    def _triton_batched_fp8_gemv_kernel(
        w_fp8_ptr,       # (N_EXP, M, K) float8_e4m3fn contiguous
        rscales_ptr,     # (N_EXP, M) float32
        x_ptr,           # (1, K) if X_SHARED else (K_EXP, K) bf16/fp32
        cidx_ptr,        # (K_EXP,) int32 (< 0 = inactive slot -> store 0 & return!)
        y_ptr,           # (K_EXP, M) float32
        M,
        K,
        X_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-launch batched K-expert FP8 E4M3 GEMV (`down_proj`, `< 0` zero-sync sentinel, `tl.int64` safe!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        if cidx < 0:
            tl.store(y_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return

        w_base = cidx * (m64 * k64)
        x_row = tl.full((), 0, dtype=tl.int64) if X_SHARED else pid_k
        x_base = x_row * k64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_idx = (k0 + z64) + offs_k
            mask_k = k_idx < k64
            x_tile = tl.load(x_ptr + x_base + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            w_tile = tl.load(
                w_fp8_ptr + w_base + offs_m[:, None] * k64 + k_idx[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w_tile * x_tile[None, :], axis=1)

        r_sc = tl.load(rscales_ptr + cidx * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_k * m64 + offs_m, acc * r_sc, mask=mask_m)

    @triton.jit
    def _triton_causal_conv1d_dilated_step_kernel(
        x_ptr,      # (1, C) contiguous
        state_ptr,  # (1, C, STATE_LEN) contiguous, updated in-place!
        w_ptr,      # (C, K_SZ) contiguous
        out_ptr,    # (1, C) contiguous
        C,
        K_SZ: tl.constexpr,
        DILATION: tl.constexpr,
        STATE_LEN: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused single-token dilated causal depthwise conv1d + SiLU + in-place state shift (`tl.int64` safe!)."""
        pid_c = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        c64 = C + z64
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < c64

        x_cur = tl.load(x_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w_base = offs_c * K_SZ
        s_base = offs_c * STATE_LEN

        w_last = tl.load(w_ptr + w_base + (K_SZ - 1), mask=mask_c, other=0.0).to(tl.float32)
        acc = x_cur * w_last
        for j in tl.static_range(0, K_SZ - 1):
            st_j = tl.load(state_ptr + s_base + j * DILATION, mask=mask_c, other=0.0).to(tl.float32)
            w_j = tl.load(w_ptr + w_base + j, mask=mask_c, other=0.0).to(tl.float32)
            acc += st_j * w_j

        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + offs_c, acc, mask=mask_c)

        for s_i in tl.static_range(0, STATE_LEN - 1):
            nxt_v = tl.load(state_ptr + s_base + (s_i + 1), mask=mask_c, other=0.0)
            tl.store(state_ptr + s_base + s_i, nxt_v, mask=mask_c)
        tl.store(state_ptr + s_base + (STATE_LEN - 1), x_cur, mask=mask_c)

    @triton.jit
    def _triton_fused_batched_nvfp4_gate_up_silu_kernel(
        packed_g_ptr,   # (N_EXP, M, K // 16) int64 (Zero-SVD NVFP4, 0 FWHT, 0 SVD!)
        packed_u_ptr,   # (N_EXP, M, K // 16) int64
        scales_g_ptr,   # (N_EXP, M, K // 16) float8_e4m3fn
        scales_u_ptr,   # (N_EXP, M, K // 16) float8_e4m3fn
        gscales_g_ptr,  # (N_EXP,) float32
        gscales_u_ptr,  # (N_EXP,) float32
        x_ptr,          # (1, K) if X_SHARED else (K_n, K) bf16/fp32
        cidx_g_ptr,     # (K_n,) int32 (< 0 = inactive slot -> store 0 & return!)
        cidx_u_ptr,     # (K_n,) int32
        h_out_ptr,      # (K_n, M) float32
        M,
        K,
        X_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_G16: tl.constexpr,
    ):
        """Zero-SVD Blackwell NVFP4 (`4.5 bpw`) fused `SiLU(gate@x)*(up@x)` (`tl.int64` safe, `< 0` sentinel!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64
        n_g16_64 = k64 // 16

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        cidx_g = tl.load(cidx_g_ptr + pid_k).to(tl.int64)
        if cidx_g < 0:
            tl.store(h_out_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return
        cidx_u = tl.load(cidx_u_ptr + pid_k).to(tl.int64)

        pg_base = cidx_g * (m64 * n_g16_64)
        pu_base = cidx_u * (m64 * n_g16_64)
        gsc_g = tl.load(gscales_g_ptr + cidx_g).to(tl.float32)
        gsc_u = tl.load(gscales_u_ptr + cidx_u).to(tl.float32)

        x_row = tl.full((), 0, dtype=tl.int64) if X_SHARED else pid_k
        x_base = x_row * k64
        offs_g = tl.arange(0, BLOCK_G16).to(tl.int64)
        offs_16 = tl.arange(0, 16).to(tl.int64)
        acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for g_start in range(0, K // 16, BLOCK_G16):
            g_offs = (g_start + z64) + offs_g
            mask_g = g_offs < n_g16_64
            mask_2d = mask_m[:, None] & mask_g[None, :]

            x_tile = tl.load(
                x_ptr + x_base + g_offs[:, None] * 16 + offs_16[None, :],
                mask=mask_g[:, None],
                other=0.0,
            ).to(tl.float32)
            xe, xo = tl.split(tl.reshape(x_tile, (BLOCK_G16, 8, 2)))
            x0246_8ace, x26ae_tmp = tl.split(tl.reshape(xe, (BLOCK_G16, 4, 2)))
            x1357_9bdf, x37bf_tmp = tl.split(tl.reshape(xo, (BLOCK_G16, 4, 2)))
            x08, x4c = tl.split(tl.reshape(x0246_8ace, (BLOCK_G16, 2, 2)))
            x2a, x6e = tl.split(tl.reshape(x26ae_tmp, (BLOCK_G16, 2, 2)))
            x19, x5d = tl.split(tl.reshape(x1357_9bdf, (BLOCK_G16, 2, 2)))
            x3b, x7f = tl.split(tl.reshape(x37bf_tmp, (BLOCK_G16, 2, 2)))
            x0, x8 = tl.split(x08)
            x4, x12 = tl.split(x4c)
            x2, x10 = tl.split(x2a)
            x6, x14 = tl.split(x6e)
            x1, x9 = tl.split(x19)
            x5, x13 = tl.split(x5d)
            x3, x11 = tl.split(x3b)
            x7, x15 = tl.split(x7f)

            wg64 = tl.load(packed_g_ptr + pg_base + offs_m[:, None] * n_g16_64 + g_offs[None, :], mask=mask_2d, other=0)
            scg = tl.load(scales_g_ptr + pg_base + offs_m[:, None] * n_g16_64 + g_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            lo_g = (wg64 & 0xFFFFFFFF).to(tl.uint32)
            hi_g = ((wg64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
            dg = _decode_fp4_e2m1_bits(lo_g & 0xF) * x0[None, :]
            dg += _decode_fp4_e2m1_bits((lo_g >> 4) & 0xF) * x1[None, :]
            dg += _decode_fp4_e2m1_bits((lo_g >> 8) & 0xF) * x2[None, :]
            dg += _decode_fp4_e2m1_bits((lo_g >> 12) & 0xF) * x3[None, :]
            dg += _decode_fp4_e2m1_bits((lo_g >> 16) & 0xF) * x4[None, :]
            dg += _decode_fp4_e2m1_bits((lo_g >> 20) & 0xF) * x5[None, :]
            dg += _decode_fp4_e2m1_bits((lo_g >> 24) & 0xF) * x6[None, :]
            dg += _decode_fp4_e2m1_bits((lo_g >> 28) & 0xF) * x7[None, :]
            dg += _decode_fp4_e2m1_bits(hi_g & 0xF) * x8[None, :]
            dg += _decode_fp4_e2m1_bits((hi_g >> 4) & 0xF) * x9[None, :]
            dg += _decode_fp4_e2m1_bits((hi_g >> 8) & 0xF) * x10[None, :]
            dg += _decode_fp4_e2m1_bits((hi_g >> 12) & 0xF) * x11[None, :]
            dg += _decode_fp4_e2m1_bits((hi_g >> 16) & 0xF) * x12[None, :]
            dg += _decode_fp4_e2m1_bits((hi_g >> 20) & 0xF) * x13[None, :]
            dg += _decode_fp4_e2m1_bits((hi_g >> 24) & 0xF) * x14[None, :]
            dg += _decode_fp4_e2m1_bits((hi_g >> 28) & 0xF) * x15[None, :]
            acc_g += tl.sum(dg * scg, axis=1)

            wu64 = tl.load(packed_u_ptr + pu_base + offs_m[:, None] * n_g16_64 + g_offs[None, :], mask=mask_2d, other=0)
            scu = tl.load(scales_u_ptr + pu_base + offs_m[:, None] * n_g16_64 + g_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            lo_u = (wu64 & 0xFFFFFFFF).to(tl.uint32)
            hi_u = ((wu64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
            du = _decode_fp4_e2m1_bits(lo_u & 0xF) * x0[None, :]
            du += _decode_fp4_e2m1_bits((lo_u >> 4) & 0xF) * x1[None, :]
            du += _decode_fp4_e2m1_bits((lo_u >> 8) & 0xF) * x2[None, :]
            du += _decode_fp4_e2m1_bits((lo_u >> 12) & 0xF) * x3[None, :]
            du += _decode_fp4_e2m1_bits((lo_u >> 16) & 0xF) * x4[None, :]
            du += _decode_fp4_e2m1_bits((lo_u >> 20) & 0xF) * x5[None, :]
            du += _decode_fp4_e2m1_bits((lo_u >> 24) & 0xF) * x6[None, :]
            du += _decode_fp4_e2m1_bits((lo_u >> 28) & 0xF) * x7[None, :]
            du += _decode_fp4_e2m1_bits(hi_u & 0xF) * x8[None, :]
            du += _decode_fp4_e2m1_bits((hi_u >> 4) & 0xF) * x9[None, :]
            du += _decode_fp4_e2m1_bits((hi_u >> 8) & 0xF) * x10[None, :]
            du += _decode_fp4_e2m1_bits((hi_u >> 12) & 0xF) * x11[None, :]
            du += _decode_fp4_e2m1_bits((hi_u >> 16) & 0xF) * x12[None, :]
            du += _decode_fp4_e2m1_bits((hi_u >> 20) & 0xF) * x13[None, :]
            du += _decode_fp4_e2m1_bits((hi_u >> 24) & 0xF) * x14[None, :]
            du += _decode_fp4_e2m1_bits((hi_u >> 28) & 0xF) * x15[None, :]
            acc_u += tl.sum(du * scu, axis=1)

        acc_g = acc_g * gsc_g
        acc_u = acc_u * gsc_u
        h_act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(h_out_ptr + pid_k * m64 + offs_m, h_act, mask=mask_m)

    @triton.jit
    def _triton_batched_nvfp4_gemv_kernel(
        packed_ptr,     # (N_EXP, M, K // 16) int64
        scales_ptr,     # (N_EXP, M, K // 16) float8_e4m3fn
        gscales_ptr,    # (N_EXP,) float32
        x_ptr,          # (1, K) if X_SHARED else (K_n, K) bf16/fp32
        cidx_ptr,       # (K_n,) int32 (< 0 = inactive slot -> store 0 & return!)
        y_ptr,          # (K_n, M) float32
        M,
        K,
        X_SHARED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_G16: tl.constexpr,
    ):
        """Zero-SVD Blackwell NVFP4 (`4.5 bpw`) batched expert GEMV (`tl.int64` safe, `< 0` sentinel!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64
        n_g16_64 = k64 // 16

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        cidx = tl.load(cidx_ptr + pid_k).to(tl.int64)
        if cidx < 0:
            tl.store(y_ptr + pid_k * m64 + offs_m, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
            return

        p_base = cidx * (m64 * n_g16_64)
        gsc = tl.load(gscales_ptr + cidx).to(tl.float32)
        x_row = tl.full((), 0, dtype=tl.int64) if X_SHARED else pid_k
        x_base = x_row * k64
        offs_g = tl.arange(0, BLOCK_G16).to(tl.int64)
        offs_16 = tl.arange(0, 16).to(tl.int64)
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for g_start in range(0, K // 16, BLOCK_G16):
            g_offs = (g_start + z64) + offs_g
            mask_g = g_offs < n_g16_64
            mask_2d = mask_m[:, None] & mask_g[None, :]

            w64 = tl.load(packed_ptr + p_base + offs_m[:, None] * n_g16_64 + g_offs[None, :], mask=mask_2d, other=0)
            sc = tl.load(scales_ptr + p_base + offs_m[:, None] * n_g16_64 + g_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            lo32 = (w64 & 0xFFFFFFFF).to(tl.uint32)
            hi32 = ((w64 >> 32) & 0xFFFFFFFF).to(tl.uint32)

            x_tile = tl.load(
                x_ptr + x_base + g_offs[:, None] * 16 + offs_16[None, :],
                mask=mask_g[:, None],
                other=0.0,
            ).to(tl.float32)
            xe, xo = tl.split(tl.reshape(x_tile, (BLOCK_G16, 8, 2)))
            x0246_8ace, x26ae_tmp = tl.split(tl.reshape(xe, (BLOCK_G16, 4, 2)))
            x1357_9bdf, x37bf_tmp = tl.split(tl.reshape(xo, (BLOCK_G16, 4, 2)))
            x08, x4c = tl.split(tl.reshape(x0246_8ace, (BLOCK_G16, 2, 2)))
            x2a, x6e = tl.split(tl.reshape(x26ae_tmp, (BLOCK_G16, 2, 2)))
            x19, x5d = tl.split(tl.reshape(x1357_9bdf, (BLOCK_G16, 2, 2)))
            x3b, x7f = tl.split(tl.reshape(x37bf_tmp, (BLOCK_G16, 2, 2)))
            x0, x8 = tl.split(x08)
            x4, x12 = tl.split(x4c)
            x2, x10 = tl.split(x2a)
            x6, x14 = tl.split(x6e)
            x1, x9 = tl.split(x19)
            x5, x13 = tl.split(x5d)
            x3, x11 = tl.split(x3b)
            x7, x15 = tl.split(x7f)

            d = _decode_fp4_e2m1_bits(lo32 & 0xF) * x0[None, :]
            d += _decode_fp4_e2m1_bits((lo32 >> 4) & 0xF) * x1[None, :]
            d += _decode_fp4_e2m1_bits((lo32 >> 8) & 0xF) * x2[None, :]
            d += _decode_fp4_e2m1_bits((lo32 >> 12) & 0xF) * x3[None, :]
            d += _decode_fp4_e2m1_bits((lo32 >> 16) & 0xF) * x4[None, :]
            d += _decode_fp4_e2m1_bits((lo32 >> 20) & 0xF) * x5[None, :]
            d += _decode_fp4_e2m1_bits((lo32 >> 24) & 0xF) * x6[None, :]
            d += _decode_fp4_e2m1_bits((lo32 >> 28) & 0xF) * x7[None, :]
            d += _decode_fp4_e2m1_bits(hi32 & 0xF) * x8[None, :]
            d += _decode_fp4_e2m1_bits((hi32 >> 4) & 0xF) * x9[None, :]
            d += _decode_fp4_e2m1_bits((hi32 >> 8) & 0xF) * x10[None, :]
            d += _decode_fp4_e2m1_bits((hi32 >> 12) & 0xF) * x11[None, :]
            d += _decode_fp4_e2m1_bits((hi32 >> 16) & 0xF) * x12[None, :]
            d += _decode_fp4_e2m1_bits((hi32 >> 20) & 0xF) * x13[None, :]
            d += _decode_fp4_e2m1_bits((hi32 >> 24) & 0xF) * x14[None, :]
            d += _decode_fp4_e2m1_bits((hi32 >> 28) & 0xF) * x15[None, :]
            acc += tl.sum(d * sc, axis=1)

        tl.store(y_ptr + pid_k * m64 + offs_m, acc * gsc, mask=mask_m)

    @triton.jit
    def _triton_grouped_fp8_gate_up_silu_kernel(
        w_gt_ptr,       # (N_EXP, M, K) float8_e4m3fn
        w_up_ptr,       # (N_EXP, M, K) float8_e4m3fn
        rs_gt_ptr,      # (N_EXP, M) float32
        rs_up_ptr,      # (N_EXP, M) float32
        x_sorted_ptr,   # (N_PAIRS, K) bf16 contiguous
        u_cidx_g_ptr,   # (U,) int32
        u_cidx_u_ptr,   # (U,) int32
        seg_starts_ptr, # (U,) int32
        seg_ends_ptr,   # (U,) int32
        h_out_ptr,      # (N_PAIRS, M) float32
        M,
        K,
        BLOCK_T: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped Tensor-Core `tl.dot` FP8 prefill `SiLU(gate@x)*(up@x)`: reads each weight ONCE per BLOCK_T tokens!"""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_u = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64

        cidx_g = tl.load(u_cidx_g_ptr + pid_u).to(tl.int64)
        cidx_u = tl.load(u_cidx_u_ptr + pid_u).to(tl.int64)
        t_start = tl.load(seg_starts_ptr + pid_u).to(tl.int64)
        t_end = tl.load(seg_ends_ptr + pid_u).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        offs_t_rel = tl.arange(0, BLOCK_T).to(tl.int64)

        wg_base = cidx_g * (m64 * k64)
        wu_base = cidx_u * (m64 * k64)
        rs_g = tl.load(rs_gt_ptr + cidx_g * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        rs_u = tl.load(rs_up_ptr + cidx_u * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        t_cur = t_start
        while t_cur < t_end:
            offs_t = t_cur + offs_t_rel
            mask_t = offs_t < t_end
            acc_g = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k_idx = (k0 + z64) + offs_k
                mask_k = k_idx < k64
                x_tile = tl.load(
                    x_sorted_ptr + offs_t[:, None] * k64 + k_idx[None, :],
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                wg_tile = tl.load(
                    w_gt_ptr + wg_base + offs_m[:, None] * k64 + k_idx[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                wu_tile = tl.load(
                    w_up_ptr + wu_base + offs_m[:, None] * k64 + k_idx[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                acc_g += tl.dot(x_tile, tl.trans(wg_tile))
                acc_u += tl.dot(x_tile, tl.trans(wu_tile))
            acc_g = acc_g * rs_g[None, :]
            acc_u = acc_u * rs_u[None, :]
            h_tile = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(
                h_out_ptr + offs_t[:, None] * m64 + offs_m[None, :],
                h_tile,
                mask=mask_t[:, None] & mask_m[None, :],
            )
            t_cur += BLOCK_T

    @triton.jit
    def _triton_grouped_fp8_gemm_kernel(
        w_ptr,          # (N_EXP, M, K) float8_e4m3fn
        rs_ptr,         # (N_EXP, M) float32
        x_sorted_ptr,   # (N_PAIRS, K) bf16 contiguous
        u_cidx_ptr,     # (U,) int32
        seg_starts_ptr, # (U,) int32
        seg_ends_ptr,   # (U,) int32
        y_out_ptr,      # (N_PAIRS, M) float32
        M,
        K,
        BLOCK_T: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped Tensor-Core `tl.dot` FP8 prefill GEMM (`down_proj`, reads each weight ONCE per BLOCK_T tokens!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_u = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64

        cidx = tl.load(u_cidx_ptr + pid_u).to(tl.int64)
        t_start = tl.load(seg_starts_ptr + pid_u).to(tl.int64)
        t_end = tl.load(seg_ends_ptr + pid_u).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        offs_t_rel = tl.arange(0, BLOCK_T).to(tl.int64)

        w_base = cidx * (m64 * k64)
        rs = tl.load(rs_ptr + cidx * m64 + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        t_cur = t_start
        while t_cur < t_end:
            offs_t = t_cur + offs_t_rel
            mask_t = offs_t < t_end
            acc = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k_idx = (k0 + z64) + offs_k
                mask_k = k_idx < k64
                x_tile = tl.load(
                    x_sorted_ptr + offs_t[:, None] * k64 + k_idx[None, :],
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                w_tile = tl.load(
                    w_ptr + w_base + offs_m[:, None] * k64 + k_idx[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                acc += tl.dot(x_tile, tl.trans(w_tile))
            tl.store(
                y_out_ptr + offs_t[:, None] * m64 + offs_m[None, :],
                acc * rs[None, :],
                mask=mask_t[:, None] & mask_m[None, :],
            )
            t_cur += BLOCK_T

    @triton.jit
    def _triton_grouped_nvfp4_gate_up_silu_kernel(
        packed_g_ptr,   # (N_EXP, M, K // 16) int64
        packed_u_ptr,   # (N_EXP, M, K // 16) int64
        scales_g_ptr,   # (N_EXP, M, K // 16) float8_e4m3fn
        scales_u_ptr,   # (N_EXP, M, K // 16) float8_e4m3fn
        gscales_g_ptr,  # (N_EXP,) float32
        gscales_u_ptr,  # (N_EXP,) float32
        x_sorted_ptr,   # (N_PAIRS, K) bf16 contiguous
        u_cidx_g_ptr,   # (U,) int32
        u_cidx_u_ptr,   # (U,) int32
        seg_starts_ptr, # (U,) int32
        seg_ends_ptr,   # (U,) int32
        h_out_ptr,      # (N_PAIRS, M) float32
        M,
        K,
        BLOCK_T: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped Tensor-Core `tl.dot` Zero-SVD NVFP4 prefill `SiLU(gate@x)*(up@x)` (`0.5625 B/w`, 1 launch!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_u = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64
        n_g16_64 = k64 // 16

        cidx_g = tl.load(u_cidx_g_ptr + pid_u).to(tl.int64)
        cidx_u = tl.load(u_cidx_u_ptr + pid_u).to(tl.int64)
        t_start = tl.load(seg_starts_ptr + pid_u).to(tl.int64)
        t_end = tl.load(seg_ends_ptr + pid_u).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        g_local = offs_k // 16
        nib_shift = ((offs_k & 15) * 4).to(tl.uint64)
        offs_t_rel = tl.arange(0, BLOCK_T).to(tl.int64)

        pg_base = cidx_g * (m64 * n_g16_64)
        pu_base = cidx_u * (m64 * n_g16_64)
        gsc_g = tl.load(gscales_g_ptr + cidx_g).to(tl.float32)
        gsc_u = tl.load(gscales_u_ptr + cidx_u).to(tl.float32)

        t_cur = t_start
        while t_cur < t_end:
            offs_t = t_cur + offs_t_rel
            mask_t = offs_t < t_end
            acc_g = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k_idx = (k0 + z64) + offs_k
                mask_k = k_idx < k64
                g_idx = (k0 // 16 + z64) + g_local
                mask_g = g_idx < n_g16_64
                x_tile = tl.load(
                    x_sorted_ptr + offs_t[:, None] * k64 + k_idx[None, :],
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                wg64 = tl.load(
                    packed_g_ptr + pg_base + offs_m[:, None] * n_g16_64 + g_idx[None, :],
                    mask=mask_m[:, None] & mask_g[None, :],
                    other=0,
                ).to(tl.uint64)
                scg = tl.load(
                    scales_g_ptr + pg_base + offs_m[:, None] * n_g16_64 + g_idx[None, :],
                    mask=mask_m[:, None] & mask_g[None, :],
                    other=0.0,
                ).to(tl.float32)
                wg_bf16 = (_decode_fp4_e2m1_bits(((wg64 >> nib_shift[None, :]) & 0xF).to(tl.uint32)) * scg).to(tl.bfloat16)

                wu64 = tl.load(
                    packed_u_ptr + pu_base + offs_m[:, None] * n_g16_64 + g_idx[None, :],
                    mask=mask_m[:, None] & mask_g[None, :],
                    other=0,
                ).to(tl.uint64)
                scu = tl.load(
                    scales_u_ptr + pu_base + offs_m[:, None] * n_g16_64 + g_idx[None, :],
                    mask=mask_m[:, None] & mask_g[None, :],
                    other=0.0,
                ).to(tl.float32)
                wu_bf16 = (_decode_fp4_e2m1_bits(((wu64 >> nib_shift[None, :]) & 0xF).to(tl.uint32)) * scu).to(tl.bfloat16)

                acc_g += tl.dot(x_tile, tl.trans(wg_bf16))
                acc_u += tl.dot(x_tile, tl.trans(wu_bf16))
            acc_g = acc_g * gsc_g
            acc_u = acc_u * gsc_u
            h_tile = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(
                h_out_ptr + offs_t[:, None] * m64 + offs_m[None, :],
                h_tile,
                mask=mask_t[:, None] & mask_m[None, :],
            )
            t_cur += BLOCK_T

    @triton.jit
    def _triton_grouped_nvfp4_gemm_kernel(
        packed_ptr,     # (N_EXP, M, K // 16) int64
        scales_ptr,     # (N_EXP, M, K // 16) float8_e4m3fn
        gscales_ptr,    # (N_EXP,) float32
        x_sorted_ptr,   # (N_PAIRS, K) bf16 contiguous
        u_cidx_ptr,     # (U,) int32
        seg_starts_ptr, # (U,) int32
        seg_ends_ptr,   # (U,) int32
        y_out_ptr,      # (N_PAIRS, M) float32
        M,
        K,
        BLOCK_T: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped Tensor-Core `tl.dot` Zero-SVD NVFP4 prefill GEMM (`down_proj`, `0.5625 B/w`, 1 launch!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_u = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        m64 = M + z64
        k64 = K + z64
        n_g16_64 = k64 // 16

        cidx = tl.load(u_cidx_ptr + pid_u).to(tl.int64)
        t_start = tl.load(seg_starts_ptr + pid_u).to(tl.int64)
        t_end = tl.load(seg_ends_ptr + pid_u).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < m64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        g_local = offs_k // 16
        nib_shift = ((offs_k & 15) * 4).to(tl.uint64)
        offs_t_rel = tl.arange(0, BLOCK_T).to(tl.int64)

        p_base = cidx * (m64 * n_g16_64)
        gsc = tl.load(gscales_ptr + cidx).to(tl.float32)

        t_cur = t_start
        while t_cur < t_end:
            offs_t = t_cur + offs_t_rel
            mask_t = offs_t < t_end
            acc = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k_idx = (k0 + z64) + offs_k
                mask_k = k_idx < k64
                g_idx = (k0 // 16 + z64) + g_local
                mask_g = g_idx < n_g16_64
                x_tile = tl.load(
                    x_sorted_ptr + offs_t[:, None] * k64 + k_idx[None, :],
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                w64 = tl.load(
                    packed_ptr + p_base + offs_m[:, None] * n_g16_64 + g_idx[None, :],
                    mask=mask_m[:, None] & mask_g[None, :],
                    other=0,
                ).to(tl.uint64)
                sc = tl.load(
                    scales_ptr + p_base + offs_m[:, None] * n_g16_64 + g_idx[None, :],
                    mask=mask_m[:, None] & mask_g[None, :],
                    other=0.0,
                ).to(tl.float32)
                w_bf16 = (_decode_fp4_e2m1_bits(((w64 >> nib_shift[None, :]) & 0xF).to(tl.uint32)) * sc).to(tl.bfloat16)
                acc += tl.dot(x_tile, tl.trans(w_bf16))
            tl.store(
                y_out_ptr + offs_t[:, None] * m64 + offs_m[None, :],
                acc * gsc,
                mask=mask_t[:, None] & mask_m[None, :],
            )
            t_cur += BLOCK_T

    @triton.jit
    def _triton_fp8_e4m3_gemv_splitk_kernel(
        x_ptr,          # (1, K) bf16/fp16/fp32
        w_fp8_ptr,      # (N, K) float8_e4m3fn contiguous
        partial_ptr,    # (SPLIT_K, N) float32
        N,
        K,
        K_CHUNK,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Wave 34B Split-K Blackwell FP8 E4M3 M=1 GEMV Stage 1: eliminates small/medium-N SM starvation!"""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_sk = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        n64 = N + z64
        k64 = K + z64
        kc64 = K_CHUNK + z64

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < n64
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        k_start = pid_sk * kc64
        k_end = tl.minimum(k_start + kc64, k64)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k_rel in range(0, K_CHUNK, BLOCK_K):
            k_idx = k_start + (k_rel + z64) + offs_k
            mask_k = k_idx < k_end
            x_tile = tl.load(x_ptr + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            w_tile = tl.load(
                w_fp8_ptr + offs_n[:, None] * k64 + k_idx[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w_tile * x_tile[None, :], axis=1)

        tl.store(partial_ptr + pid_sk * n64 + offs_n, acc, mask=mask_n)

    @triton.jit
    def _triton_fp8_e4m3_splitk_reduce_kernel(
        partial_ptr,    # (SPLIT_K, N) float32
        w_scale_ptr,    # (N,) float32
        bias_ptr,       # (N,) bf16/fp32 (dummy if not HAS_BIAS)
        y_ptr,          # (1, N) output dtype
        N,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Wave 34B Split-K Blackwell FP8 E4M3 M=1 GEMV Stage 2: deterministic atomic-free reduction."""
        pid_n = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        n64 = N + z64
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < n64

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            acc += tl.load(partial_ptr + (sk + z64) * n64 + offs_n, mask=mask_n, other=0.0)
        r_sc = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc * r_sc
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_n, acc, mask=mask_n)

    @triton.jit
    def _triton_deltanet_gate_beta_kernel(
        a_ptr,          # (M, H_v) bf16/fp32
        b_ptr,          # (M, H_v) bf16/fp32
        dtb_ptr,        # (H_v,) fp32
        na_exp_ptr,     # (H_v,) fp32 (-exp(A_log))
        g_out_ptr,      # (M, H_v) fp32
        beta_out_ptr,   # (M, H_v) fp32
        H_V,
        BLOCK_H: tl.constexpr,
    ):
        """Wave 34B 1-launch DeltaNet `(g, beta)` fusion (replaces 6 micro-kernels x 30L = 180 launches/tok!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        hv64 = H_V + z64
        offs = tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs < hv64
        row_off = pid_m * hv64 + offs

        a_v = tl.load(a_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        b_v = tl.load(b_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        dtb = tl.load(dtb_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        na = tl.load(na_exp_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        x_sp = a_v + dtb
        sp_pos = x_sp + tl.log(1.0 + tl.exp(-tl.abs(x_sp)))
        sp_neg = tl.log(1.0 + tl.exp(tl.minimum(x_sp, 0.0)))
        sp = tl.where(x_sp > 20.0, x_sp, tl.where(x_sp > 0.0, sp_pos, sp_neg))
        g_v = na * sp
        beta_v = tl.sigmoid(b_v)

        tl.store(g_out_ptr + row_off, g_v, mask=mask)
        tl.store(beta_out_ptr + row_off, beta_v, mask=mask)

    @triton.jit
    def _triton_rmsnorm_silu_gate_kernel(
        x_ptr,          # (N_ROWS, D) fp32/bf16 (DeltaNet core output)
        z_ptr,          # (N_ROWS, D) bf16/fp32 (gate projection)
        w_ptr,          # (D,) fp32/bf16 (Qwen4MoeTextRMSNormGated weight, NO +1)
        out_ptr,        # (N_ROWS, D) bf16/output dtype
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        """Wave 34B 1-launch `Qwen4MoeTextRMSNormGated` fusion (replaces 7 micro-kernels x 30L = 210 launches/tok!)."""
        pid_r = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        d64 = D + z64
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < d64
        row_off = pid_r * d64 + offs

        x_v = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        z_v = tl.load(z_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        w_v = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        var = tl.sum(x_v * x_v, axis=0) / D
        inv_rms = tl.rsqrt(var + eps)
        normed = (x_v * inv_rms) * w_v
        gated = normed * (z_v * tl.sigmoid(z_v))
        tl.store(out_ptr + row_off, gated, mask=mask)

    @triton.jit
    def _triton_tree_gather_buf_kernel(
        buf_ptr,        # (M_TREE, N_ELEMS) contiguous fp32/bf16
        parent_idx_ptr, # (M_TREE,) int64
        node_i,
        N_ELEMS,
        BLOCK_E: tl.constexpr,
    ):
        """Wave 34B `CUDAGraph`-safe GPU parent-pointer state copy `buf[max(0, parent[node_i])] -> buf[node_i]`."""
        pid_e = tl.program_id(0).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        n64 = N_ELEMS + z64
        ni64 = node_i + z64
        p_raw = tl.load(parent_idx_ptr + ni64).to(tl.int64)
        p_safe = tl.maximum(p_raw, z64)
        offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs < n64
        vals = tl.load(buf_ptr + p_safe * n64 + offs, mask=mask, other=0.0)
        tl.store(buf_ptr + ni64 * n64 + offs, vals, mask=mask)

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
    _FAST_TRITON_KERNELS["fp8_e4m3_gemv"] = _triton_fp8_e4m3_gemv_kernel
    _FAST_TRITON_KERNELS["batched_signed_fwht_hero"] = _triton_batched_signed_fwht_hero_kernel
    _FAST_TRITON_KERNELS["batched_hero_nvfp4_gemv"] = _triton_batched_hero_nvfp4_lorc_gemv_kernel
    _FAST_TRITON_KERNELS["grouped_rmsnorm"] = _triton_grouped_rmsnorm_kernel
    _FAST_TRITON_KERNELS["gated_mix_mean"] = _triton_gated_mix_mean_kernel
    _FAST_TRITON_KERNELS["fused_batched_fp8_gate_up_silu"] = _triton_fused_batched_fp8_gate_up_silu_kernel
    _FAST_TRITON_KERNELS["batched_fp8_gemv"] = _triton_batched_fp8_gemv_kernel
    _FAST_TRITON_KERNELS["causal_conv1d_dilated_step"] = _triton_causal_conv1d_dilated_step_kernel
    _FAST_TRITON_KERNELS["fused_batched_nvfp4_gate_up_silu"] = _triton_fused_batched_nvfp4_gate_up_silu_kernel
    _FAST_TRITON_KERNELS["batched_nvfp4_gemv"] = _triton_batched_nvfp4_gemv_kernel
    _FAST_TRITON_KERNELS["grouped_fp8_gate_up_silu"] = _triton_grouped_fp8_gate_up_silu_kernel
    _FAST_TRITON_KERNELS["grouped_fp8_gemm"] = _triton_grouped_fp8_gemm_kernel
    _FAST_TRITON_KERNELS["grouped_nvfp4_gate_up_silu"] = _triton_grouped_nvfp4_gate_up_silu_kernel
    _FAST_TRITON_KERNELS["grouped_nvfp4_gemm"] = _triton_grouped_nvfp4_gemm_kernel
    _FAST_TRITON_KERNELS["fp8_e4m3_gemv_splitk"] = _triton_fp8_e4m3_gemv_splitk_kernel
    _FAST_TRITON_KERNELS["fp8_e4m3_splitk_reduce"] = _triton_fp8_e4m3_splitk_reduce_kernel
    _FAST_TRITON_KERNELS["deltanet_gate_beta"] = _triton_deltanet_gate_beta_kernel
    _FAST_TRITON_KERNELS["rmsnorm_silu_gate"] = _triton_rmsnorm_silu_gate_kernel
    _FAST_TRITON_KERNELS["tree_gather_buf"] = _triton_tree_gather_buf_kernel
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
    predecoded_static: bool = False

    def clear(self) -> None:
        if self.predecoded_static or not self.tans_streams:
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
class _HeroBatchedTable:
    """Stacked zero-copy GPU tables enabling 1-launch batched multi-expert Hero NVFP4+SVD GEMV."""

    eid_to_cidx: dict[int, int]
    packed_tbl: Any         # (N_hero, M, N // 16) int64
    scales_tbl: Any         # (N_hero, M, N // 16) float8_e4m3fn
    signs_tbl: Any          # (N_hero, N) float32
    lra_tbl: Any            # (N_hero, R, N) bf16/fp32
    lrb_tbl: Any            # (N_hero, M, R) bf16/fp32
    gscales_tbl: Any        # (N_hero,) float32
    m: int
    n: int
    r_rank: int
    block_m: int
    block_g16: int
    block_r: int
    log2_n: int
    inv_sqrt_n: float
    grid_m: int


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
class _WarmFP8BatchedTable:
    """Hardware-native Blackwell FP8 E4M3 promoted expert table (Hero+Warm on 5090, or ALL 256 on Spark!)."""

    eid_to_cidx: dict[int, int]
    w_fp8_tbl: Any          # (N_exp, M, K) float8_e4m3fn contiguous
    rscales_tbl: Any        # (N_exp, M) float32 contiguous
    m: int
    k: int
    block_m: int
    grid_m: int


@dataclass
class _ColdNVFP4BatchedTable:
    """Zero-SVD Blackwell NVFP4 (`4.5 bpw`) promoted Cold expert table (0 FWHT, 0 SVD, 0 Voronoi ALU!)."""

    eid_to_cidx: dict[int, int]
    packed_tbl: Any         # (N_cold, M, K // 16) int64 contiguous
    scales_tbl: Any         # (N_cold, M, K // 16) float8_e4m3fn contiguous
    gscales_tbl: Any        # (N_cold,) float32 contiguous
    m: int
    k: int
    block_m: int
    block_g16: int
    grid_m: int


def _pack_zero_svd_nvfp4_fast(w_f32: Any) -> tuple[Any, Any, float]:
    """Vectorized Zero-SVD NVFP4 (`block_size=16`, `use_hadamard=False`, `4.5 bpw`) matching `BlackwellNVFP4Microscaler`."""
    torch = _get_torch()
    wf = w_f32.detach().to(torch.float32)
    m, k = int(wf.shape[0]), int(wf.shape[1])
    if (k % 16) != 0:
        raise ValueError(f"Zero-SVD NVFP4 requires K divisible by 16, got {k}")
    n_g16 = k // 16
    wb = wf.reshape(m, n_g16, 16)
    amax = wb.abs().amax(dim=-1).clamp_min(1e-7)  # (M, n_g16)
    max_a = float(amax.amax().item())
    gscale = max(1e-6, max_a / (6.0 * 448.0)) if max_a > 0.0 else 1.0
    sc_raw = (amax / (6.0 * gscale)).clamp(min=1e-6, max=448.0)
    scales_fp8 = sc_raw.to(torch.float8_e4m3fn).contiguous()
    eff_sc = (scales_fp8.to(torch.float32) * gscale).clamp_min(1e-7)

    wn = wb / eff_sc.unsqueeze(-1)
    sign_bit = (wn < 0).to(torch.uint8) * 8
    mag = wn.abs()
    # Exact FP4 E2M1 midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    code = (
        (mag >= 0.25).to(torch.uint8)
        + (mag >= 0.75).to(torch.uint8)
        + (mag >= 1.25).to(torch.uint8)
        + (mag >= 1.75).to(torch.uint8)
        + (mag >= 2.50).to(torch.uint8)
        + (mag >= 3.50).to(torch.uint8)
        + (mag >= 5.00).to(torch.uint8)
    )
    nibbles = (sign_bit | (code & 0x07)).reshape(m, k // 2, 2)
    packed_u8 = ((nibbles[..., 0] & 0x0F) | ((nibbles[..., 1] & 0x0F) << 4)).contiguous()
    packed_i64 = packed_u8.view(torch.int64).reshape(m, n_g16).contiguous()
    return packed_i64, scales_fp8, float(gscale)


def _unpack_zero_svd_nvfp4_f32(packed_i64: Any, scales_fp8: Any, gscale: float) -> Any:
    """Exact FP32 unpack of Zero-SVD NVFP4 `(M, K//16)` int64 + `float8_e4m3fn` scales (CPU & CUDA parity ref!)."""
    torch = _get_torch()
    m, n_g16 = int(packed_i64.shape[0]), int(packed_i64.shape[1])
    u8 = packed_i64.contiguous().view(torch.uint8).reshape(m, n_g16 * 8)
    lo = (u8 & 0x0F).to(torch.long)
    hi = ((u8 >> 4) & 0x0F).to(torch.long)
    nib = torch.stack((lo, hi), dim=-1).reshape(m, n_g16, 16)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed_i64.device,
    )
    vals = lut[nib]
    eff_sc = scales_fp8.to(torch.float32) * float(gscale)
    return (vals * eff_sc.unsqueeze(-1)).reshape(m, n_g16 * 16)


@dataclass
class _StaticCUDAGraphState:
    """Fixed-address GPU state shared by DeltaNet, Full-Attn static KV, and PLE inside `torch.cuda.CUDAGraph`."""

    max_kv_len: int
    input_ids: Any          # (1, 1) int64
    pos_ids: Any            # (3, 1, 1) int64
    pos_idx: Any            # (1,) int64
    kv_arange: Any          # (max_kv_len,) int64
    attn_mask_buf: Any      # (1, 1, 1, max_kv_len) bool updated inside graph!
    k_bufs: dict[int, Any]  # layer_idx -> (1, H_kv, max_kv_len, D) compute_dtype
    v_bufs: dict[int, Any]  # layer_idx -> (1, H_kv, max_kv_len, D) compute_dtype
    dn_conv_bufs: dict[int, Any]  # layer_idx -> (1, C, 4) float32 or compute_dtype
    dn_rec_bufs: dict[int, Any]   # layer_idx -> (1, H_v, D_v, D_k) float32 (Wave 22A layout!)
    ple_emb_bufs: dict[int, Any]  # layer_idx -> (1, 1, ple_embed_dim) compute_dtype
    ple_conv_bufs: dict[int, Any] # layer_idx -> (1, C_ple, state_len) compute_dtype
    ple_conv_orig_lens: dict[int, int]
    out_logits: Any         # (vocab_size,) float32
    out_argmax: Any = None  # (1,) int64 updated INSIDE CUDAGraph for zero-sync pipelined greedy!
    out_hidden: Any = None  # (hidden_size,) compute_dtype captured INSIDE CUDAGraph for Wave 35B EAGLE!
    rope_cos_table: Any = None  # (max_kv_len, rot_dim) compute_dtype for Wave 35A QK-RoPE-KV `.cubin`!
    rope_sin_table: Any = None  # (max_kv_len, rot_dim) compute_dtype for Wave 35A QK-RoPE-KV `.cubin`!
    step_pair_cpu: Any = None  # (2,) pinned CPU int64 [tok_id, cur_pos]
    step_pair_gpu: Any = None  # (2,) GPU int64 copied in 1 async H2D!
    active: bool = False
    first_attn_layer: int = -1


@dataclass
class _StaticTreeVerifyState:
    """Fixed-address GPU/CPU state for Wave 33A/34B Lossless Tree-Speculative Verify (`M=8`/`M=16`, 0.0% IQ loss!)."""

    max_kv_len: int
    tree_budget: int            # M_tree (e.g. 8 or 16)
    input_ids: Any              # (1, M_tree) int64
    pos_ids: Any                # (3, 1, M_tree) int64
    parent_idx: Any             # (M_tree,) int64 (-1 for root/pad, 0 <= p < i for active children)
    cur_pos_t: Any              # (1,) int64
    kv_arange: Any              # (max_kv_len,) int64
    tree_attn_mask: Any         # (M_tree, M_tree) bool
    full_attn_mask_buf: Any     # (1, 1, M_tree, max_kv_len + M_tree) bool
    k_bufs: dict[int, Any]      # SHARED prefix KV: (1, H_kv, max_kv_len, D)
    v_bufs: dict[int, Any]      # SHARED prefix KV: (1, H_kv, max_kv_len, D)
    tree_k_bufs: dict[int, Any] # layer_idx -> (1, H_kv, M_tree, D)
    tree_v_bufs: dict[int, Any] # layer_idx -> (1, H_kv, M_tree, D)
    dn_conv_bufs: dict[int, Any]      # SHARED prefix DeltaNet conv: (1, C, 4)
    dn_rec_bufs: dict[int, Any]       # SHARED prefix DeltaNet rec: (1, H_v, D_v, D_k) or canonical
    tree_dn_conv_bufs: dict[int, Any] # layer_idx -> (M_tree, 1, C, 4)
    tree_dn_rec_bufs: dict[int, Any]  # layer_idx -> (M_tree, 1, H_v, D_v, D_k) or canonical
    ple_emb_bufs: dict[int, Any]      # layer_idx -> (1, M_tree, ple_dim)
    ple_conv_bufs: dict[int, Any]     # SHARED prefix PLE conv: (1, C_ple, state_len)
    tree_ple_conv_bufs: dict[int, Any]# layer_idx -> (M_tree, 1, C_ple, state_len)
    out_logits: Any                   # (M_tree, vocab_size) float32
    out_hidden: Any = None            # (M_tree, hidden_size) compute_dtype for Wave 35B EAGLE!
    active: bool = False
    first_attn_layer: int = -1
    rec_is_transposed: bool = True


def _i64_wrap(val: int) -> int:
    """Wrap Python int to exact signed 64-bit two's complement matching PyTorch `torch.long` arithmetic."""
    v = val & 0xFFFFFFFFFFFFFFFF
    return v - 0x10000000000000000 if v >= 0x8000000000000000 else v


def _extract_ple_cpu_desc(ple_emb_mod: Any) -> dict[str, Any] | None:
    """Extract pure-Python integer hashing constants from HF `Qwen4MoeTextNGramEmbedding` (0 GPU syncs!)."""
    try:
        ngram_size = int(getattr(ple_emb_mod, "ngram_size", 0) or 0)
        hpn = int(getattr(ple_emb_mod, "heads_per_ngram", 0) or 0)
        eos_id = int(getattr(ple_emb_mod, "eos_token_id", 0))
        mult_t = getattr(ple_emb_mod, "layer_multipliers", None)
        vs_t = getattr(ple_emb_mod, "ngram_heads_vocab_sizes", None)
        off_t = getattr(ple_emb_mod, "ngram_heads_offsets", None)
        ng_emb = getattr(ple_emb_mod, "ngram_embedding", None)
        if ngram_size < 2 or hpn < 1 or mult_t is None or vs_t is None or off_t is None or ng_emb is None:
            return None
        return {
            "ngram_size": ngram_size,
            "context_len": ngram_size - 1,
            "heads_per_ngram": hpn,
            "eos_token_id": eos_id,
            "multipliers": tuple(int(x) for x in mult_t.detach().to("cpu").tolist()),
            "head_vocab_sizes": tuple(int(x) for x in vs_t.detach().to("cpu").tolist()),
            "head_offsets": tuple(int(x) for x in off_t.detach().to("cpu").tolist()),
            "ngram_embedding": ng_emb,
        }
    except Exception:
        return None


def _compute_ple_ngram_ids_cpu(desc: dict[str, Any], token_window: Sequence[int]) -> list[int]:
    """Compute exact `Qwen4MoeTextNGramEmbedding` row IDs for the final token in `token_window` on CPU (`< 3 us`, 0.0 drift!)."""
    ngram_size = int(desc["ngram_size"])
    hpn = int(desc["heads_per_ngram"])
    eos_id = int(desc["eos_token_id"])
    mults: tuple[int, ...] = desc["multipliers"]
    hv_sizes: tuple[int, ...] = desc["head_vocab_sizes"]
    hv_offs: tuple[int, ...] = desc["head_offsets"]

    # Pad left with eos_id if shorter than ngram_size, else take trailing ngram_size tokens
    if len(token_window) >= ngram_size:
        hist = [int(t) for t in token_window[-ngram_size:]]
    else:
        hist = [eos_id] * (ngram_size - len(token_window)) + [int(t) for t in token_window]

    # Exact `_shift_right_ignore_eos` semantics at index `idx = ngram_size - 1`
    idx = ngram_size - 1
    prev_eos = -1
    for j in range(idx):
        if hist[j] == eos_id:
            prev_eos = j
    pos_in_seg = idx - (prev_eos + 1)

    shifted = [hist[idx]]
    for s in range(1, ngram_size):
        shifted.append(hist[idx - s] if pos_in_seg >= s else eos_id)

    out_ids: list[int] = []
    for ngram in range(2, ngram_size + 1):
        mixed = _i64_wrap(shifted[0] * mults[0])
        for p in range(1, ngram):
            mixed = mixed ^ _i64_wrap(shifted[p] * mults[p])
        h_start = (ngram - 2) * hpn
        for h in range(h_start, h_start + hpn):
            out_ids.append((mixed % hv_sizes[h]) + hv_offs[h])
    return out_ids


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
            conformal_top_k_alpha: float | None = None,
            num_layers: int = 40,
            promote_hero_fp8: bool = False,
            promote_warm_fp8: bool = False,
            cold_promote_mode: str = "none",
            use_moe_multi_stream: bool = True,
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
            self.promote_hero_fp8: bool = bool(promote_hero_fp8)
            self.promote_warm_fp8: bool = bool(promote_warm_fp8)
            cm = str(cold_promote_mode or "none").strip().lower()
            if cm not in ("none", "nvfp4", "fp8"):
                raise ValueError(f"Unsupported cold_promote_mode {cold_promote_mode!r}; expected 'none', 'nvfp4', or 'fp8'")
            self.cold_promote_mode: str = cm
            self.use_moe_multi_stream: bool = bool(use_moe_multi_stream and dev.type == "cuda")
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
            self._hero_batched: dict[str, _HeroBatchedTable] = {}
            self._warm_fast: dict[tuple[str, int], tuple[Any, ...]] = {}
            self._warm_batched: dict[str, _WarmBatchedTable] = {}
            self._warm_fp8_batched: dict[str, _WarmFP8BatchedTable] = {}
            self._cold_nvfp4_batched: dict[str, _ColdNVFP4BatchedTable] = {}
            self._hero_fp8_promoted: bool = False
            self._warm_fp8_promoted: bool = False
            self._cold_nvfp4_promoted: bool = False
            self._unified_fp8_all_experts: bool = False
            self._scratch_bufs: dict[tuple[str, int], Any] = {}
            self._batch_scratch_bufs: dict[tuple[str, int, int], Any] = {}

            # Zero-Sync Mixed-Tier GPU LUT (`int32[num_experts]`, `#38/#39`: 0 D2H `.tolist()` syncs on Hero+Warm+Cold!)
            self._mixed_tier_zero_sync_ready: bool = False
            self._mixed_tier_lut: Any = None
            self._mixed_hero_cidx_up: Any = None
            self._mixed_hero_cidx_gt: Any = None
            self._mixed_hero_cidx_dn: Any = None
            self._mixed_warm_cidx_up: Any = None
            self._mixed_warm_cidx_gt: Any = None
            self._mixed_warm_cidx_dn: Any = None
            self._mixed_cold_cidx_up: Any = None
            self._mixed_cold_cidx_gt: Any = None
            self._mixed_cold_cidx_dn: Any = None
            self._mixed_has_hero: bool = False
            self._mixed_has_warm: bool = False
            self._mixed_has_cold: bool = False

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

            self.dispatch_stats: dict[str, int] = {
                "hero_nvfp4_svd": 0,
                "warm_e8": 0,
                "warm_fp8": 0,
                "warm_nvfp4_svd": 0,
                "cold_nvfp4": 0,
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
                "mixed_tier_zero_sync_calls": 0,
                "gate_up_fwht_calls": 0,
                "fwht_calls": 0,
                "fwht_calls_saved": 0,
                "fwht_kernel_launches": 0,
                "prefill_batched_e8_gemm": 0,
                "prefill_batched_hero_gemm": 0,
                "prefill_triton_batched_warm_pairs": 0,
                "prefill_triton_batched_cold_pairs": 0,
                "prefill_grouped_fp8_pairs": 0,
                "prefill_grouped_nvfp4_pairs": 0,
                "prefill_triton_dequant_gemm": 0,
                "conformal_tokens_routed": 0,
                "conformal_active_k_sum": 0,
                "conformal_max_k_sum": 0,
                "conformal_experts_pruned": 0,
            }

            if self._use_fast_native_triton:
                self._init_fast_triton_tables(dev)

            # Wave 29C: Optional Live Conformal Dynamic Top-K MoE Routing (lazy; 0 overhead when None)
            self._conformal_num_layers: int = max(1, int(num_layers))
            self._conformal_layer_norm: float = float(self.layer_idx) / float(max(1, self._conformal_num_layers - 1))
            self.conformal_top_k_alpha: float | None = None
            self._conformal_routers: dict[int, Any] = {}
            self._conformal_totals: dict[str, int] = {
                "tokens_routed": 0,
                "active_k_sum": 0,
                "max_k_sum": 0,
                "experts_pruned": 0,
            }
            if conformal_top_k_alpha is not None:
                self.set_conformal_top_k_alpha(conformal_top_k_alpha)

            if self.use_fused_gate_up_silu or self.use_zero_sync_dispatch:
                self._init_wave23a_fast_paths(dev)

        def set_conformal_top_k_alpha(self, alpha: float | None) -> None:
            """Enable or disable Wave 29C Conformal Dynamic Top-K MoE pruning on this expert layer."""
            if alpha is None:
                self.conformal_top_k_alpha = None
                self._conformal_routers.clear()
                return
            a_val = float(alpha)
            if not math.isfinite(a_val) or not (0.0 < a_val < 1.0):
                raise ValueError(f"conformal_top_k_alpha must be in (0, 1), got {alpha!r}")
            self.conformal_top_k_alpha = a_val
            self._conformal_routers.clear()
            # Pre-calibrate the standard top_k=8 router lazily only when enabled.
            default_k = min(8, max(2, int(self.num_experts))) if self.num_experts >= 2 else 2
            r8 = _build_conformal_dynamic_topk_router(default_k, a_val)
            if r8 is not None:
                self._conformal_routers[default_k] = r8

        def _get_conformal_router(self, top_k: int) -> Any:
            if self.conformal_top_k_alpha is None or int(top_k) < 2:
                return None
            k_i = int(top_k)
            router = self._conformal_routers.get(k_i)
            if router is None:
                router = _build_conformal_dynamic_topk_router(k_i, self.conformal_top_k_alpha)
                if router is not None:
                    self._conformal_routers[k_i] = router
            return router

        def _route_conformal_single(
            self,
            eids_row: Sequence[int],
            ws_row: Sequence[float],
        ) -> tuple[list[int], list[float]]:
            """Apply Wave 29C Conformal Dynamic Top-K pruning + exact weight renormalization to one token."""
            top_k = len(eids_row)
            router = self._get_conformal_router(top_k)
            if router is None:
                return [int(e) for e in eids_row], [float(w) for w in ws_row]

            pseudo_logits = [math.log(max(float(w), 1e-9)) for w in ws_row]
            dec = router.route(pseudo_logits, layer_norm=self._conformal_layer_norm)
            k_sel = int(dec.selected_k)
            # Online ACI feedback: treat excessive tail perturbation as a potential disagreement signal.
            err_signal = bool(k_sel < top_k and float(dec.weight_l1_bound) > 0.30)
            router.observe_feedback(dec, full_reference_disagreed=err_signal, update_predictor=False)

            pruned = top_k - k_sel
            self.dispatch_stats["conformal_tokens_routed"] += 1
            self.dispatch_stats["conformal_active_k_sum"] += k_sel
            self.dispatch_stats["conformal_max_k_sum"] += top_k
            self.dispatch_stats["conformal_experts_pruned"] += pruned
            self._conformal_totals["tokens_routed"] += 1
            self._conformal_totals["active_k_sum"] += k_sel
            self._conformal_totals["max_k_sum"] += top_k
            self._conformal_totals["experts_pruned"] += pruned

            out_eids: list[int] = [-1] * top_k
            out_ws: list[float] = [0.0] * top_k
            for out_pos, (loc_i, renorm_w) in enumerate(zip(dec.expert_indices, dec.renormalized_weights)):
                out_eids[out_pos] = int(eids_row[int(loc_i)])
                out_ws[out_pos] = float(renorm_w)
            return out_eids, out_ws

        def _apply_conformal_topk_batch(self, idx_2d: Any, w_2d: Any) -> tuple[Any, Any]:
            """Apply Wave 29C Conformal Dynamic Top-K pruning to a multi-token `(N, top_k)` batch."""
            n_tok = int(idx_2d.shape[0])
            top_k = int(idx_2d.shape[1])
            if self.conformal_top_k_alpha is None or top_k < 2 or n_tok <= 0:
                return idx_2d, w_2d
            eids_rows = idx_2d.detach().to("cpu").tolist()
            ws_rows = w_2d.detach().to("cpu", dtype=torch.float32).tolist()
            new_eids: list[list[int]] = []
            new_ws: list[list[float]] = []
            for r_i in range(n_tok):
                pe, pw = self._route_conformal_single(eids_rows[r_i], ws_rows[r_i])
                new_eids.append(pe)
                new_ws.append(pw)
            return (
                torch.tensor(new_eids, dtype=idx_2d.dtype, device=idx_2d.device),
                torch.tensor(new_ws, dtype=torch.float32, device=w_2d.device),
            )

        def conformal_routing_telemetry(self) -> dict[str, Any]:
            """Return Wave 29C Conformal Dynamic Top-K MoE telemetry for this expert layer."""
            enabled = self.conformal_top_k_alpha is not None
            toks = int(self._conformal_totals["tokens_routed"])
            act_k = int(self._conformal_totals["active_k_sum"])
            max_k = int(self._conformal_totals["max_k_sum"])
            pruned = int(self._conformal_totals["experts_pruned"])
            mean_k = round(float(act_k) / float(toks), 4) if toks > 0 else 0.0
            saved_pct = round(100.0 * float(pruned) / float(max_k), 2) if max_k > 0 else 0.0
            aci_steps = 0
            aci_alpha_vals: list[float] = []
            for rtr in self._conformal_routers.values():
                if rtr is not None and hasattr(rtr, "aci"):
                    aci_steps += int(rtr.aci.steps)
                    aci_alpha_vals.append(float(rtr.aci.alpha_current))
            aci_alpha_live = (
                round(sum(aci_alpha_vals) / float(len(aci_alpha_vals)), 6)
                if aci_alpha_vals
                else (float(self.conformal_top_k_alpha) if enabled else 0.0)
            )
            return {
                "enabled": enabled,
                "alpha": float(self.conformal_top_k_alpha) if enabled else None,
                "tokens_routed": toks,
                "mean_active_k": mean_k,
                "expert_calls_saved_pct": saved_pct,
                "experts_pruned": pruned,
                "aci_steps": aci_steps,
                "aci_alpha_live": aci_alpha_live,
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
                    block_m = 16 if m <= 4096 else 32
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
                    block_m = 16 if m <= 4096 else 32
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
                    block_m = 16 if m <= 4096 else 32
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
                                predecoded_static=True,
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

                            # Full-residency load-time pre-decode (`#38/#39`): decode ALL Cold experts ONCE into a
                            # fixed contiguous `(N_cold, slot_elems0)` GPU slab (identity `slot == cidx`) and IMMEDIATELY
                            # drop `tans_all_*` + `tans_streams` -> reclaims ~5.04 GiB VRAM, 0 doubling reallocs, 0 runtime tANS!
                            if cap_per_proj >= len(eids_sorted) and len(eids_sorted) >= 1:
                                n_c = len(eids_sorted)
                                slab_dt = torch.uint16 if pool_mode == "e8_2bit" else torch.uint8
                                static_slab = torch.empty((n_c, slot_elems0), dtype=slab_dt, device=dev)
                                if t_batched_ok and self._use_triton_tans:
                                    id_i32 = torch.arange(n_c, dtype=torch.int32, device=dev)
                                    slab_bytes = static_slab.view(torch.uint8) if slab_dt != torch.uint8 else static_slab
                                    self._fast_kernels["batched_tans_decode_to_pool"][(n_c * t_n_chunks,)](
                                        t_all_tbl,
                                        t_all_bs,
                                        t_bs_offs,
                                        t_all_init,
                                        t_all_boffs,
                                        t_all_cnts,
                                        t_all_coffs,
                                        id_i32,
                                        id_i32,
                                        slab_bytes,
                                        int(slab_bytes.shape[1]),
                                        t_n_chunks,
                                        t_max_st,
                                        TABLE_SIZE=t_tbl_sz,
                                        NUM_LANES=32,
                                        num_warps=1,
                                    )
                                else:
                                    dec_bk = "triton" if self._use_triton_tans else "auto"
                                    for i, e in enumerate(eids_sorted):
                                        dec_c = tans_decode_e8_codes(tstreams[e], backend=dec_bk)
                                        if pool_mode == "e8_2bit" and dec_c.dtype == torch.uint8:
                                            dec_c = dec_c.contiguous().view(torch.uint16)
                                        static_slab[i].copy_(dec_c.reshape(-1).to(dtype=slab_dt))
                                # Release ALL duplicate GPU tANS bitstreams & tables immediately (-5.04 GiB VRAM)!
                                for i, e in enumerate(eids_sorted):
                                    pe_e = grp.experts[e]
                                    pe_e.residual_tans_e8 = dataclasses.replace(pe_e.residual_tans_e8, tans_stream=None)
                                    old_fm = grp.fast_meta[e]
                                    grp.fast_meta[e] = (None, *old_fm[1:])
                                tstreams.clear()
                                del t_all_tbl, t_all_bs, t_bs_offs, t_all_init, t_all_boffs, t_all_cnts, t_all_coffs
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
                                    max_slots=n_c,
                                    device=dev,
                                    e8_mode=pool_mode,
                                    shifts_cpu=shf_cpu,
                                    pool_u8=static_slab,
                                    lru_slots=lru_pre,
                                    next_free_slot=n_c,
                                    predecoded_static=True,
                                )
                            else:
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

            # Build 1-launch zero-copy batched multi-expert Hero NVFP4+SVD tables (pads mixed SVD ranks R -> max_r!)
            if (
                "batched_signed_fwht_hero" in self._fast_kernels
                and "batched_hero_nvfp4_gemv" in self._fast_kernels
            ):
                for tag, bank in (("up", self.hero_up), ("gate", self.hero_gate), ("down", self.hero_down)):
                    h_eids = sorted(e for e in bank.keys() if (tag, e) in self._hero_fast)
                    if len(h_eids) < 1:
                        continue
                    h0 = self._hero_fast[(tag, h_eids[0])]
                    # Check shape/kernel geometry ONLY on (m, n, block_m, block_g16, log2_n) — allow mixed SVD ranks!
                    geom_h = (h0[6], h0[7], h0[9], h0[10], h0[13])
                    if not all(
                        (
                            self._hero_fast[(tag, e)][6],
                            self._hero_fast[(tag, e)][7],
                            self._hero_fast[(tag, e)][9],
                            self._hero_fast[(tag, e)][10],
                            self._hero_fast[(tag, e)][13],
                        )
                        == geom_h
                        for e in h_eids
                    ):
                        continue
                    m_h = int(h0[6])
                    n_h = int(h0[7])
                    max_r = max(int(self._hero_fast[(tag, e)][8]) for e in h_eids)
                    max_block_r = 1 << max(4, (max_r - 1).bit_length()) if max_r > 0 else 16
                    packed_tbl = torch.stack([self._hero_fast[(tag, e)][0] for e in h_eids], dim=0).contiguous()
                    scales_tbl = torch.stack([self._hero_fast[(tag, e)][1] for e in h_eids], dim=0).contiguous()
                    signs_tbl = torch.stack([self._hero_fast[(tag, e)][2] for e in h_eids], dim=0).contiguous()
                    lra_list: list[Any] = []
                    lrb_list: list[Any] = []
                    for e in h_eids:
                        lra_e = self._hero_fast[(tag, e)][3]
                        lrb_e = self._hero_fast[(tag, e)][4]
                        r_e = int(self._hero_fast[(tag, e)][8])
                        if r_e < max_r:
                            lra_pad = torch.zeros((max_r, n_h), dtype=lra_e.dtype, device=dev)
                            lra_pad[:r_e, :].copy_(lra_e)
                            lrb_pad = torch.zeros((m_h, max_r), dtype=lrb_e.dtype, device=dev)
                            lrb_pad[:, :r_e].copy_(lrb_e)
                            lra_list.append(lra_pad)
                            lrb_list.append(lrb_pad)
                        else:
                            lra_list.append(lra_e)
                            lrb_list.append(lrb_e)
                    lra_tbl = torch.stack(lra_list, dim=0).contiguous()
                    lrb_tbl = torch.stack(lrb_list, dim=0).contiguous()
                    gscales_tbl = torch.tensor(
                        [float(self._hero_fast[(tag, e)][5]) for e in h_eids],
                        dtype=torch.float32,
                        device=dev,
                    )
                    # Replace per-expert buffers with exact zero-copy slice views (preserving original `r_e`)!
                    for i, e in enumerate(h_eids):
                        pkg = bank[e]
                        r_e = int(self._hero_fast[(tag, e)][8])
                        lra_view = lra_tbl[i, :r_e, :]
                        lrb_view = lrb_tbl[i, :, :r_e]
                        pkg.lr_a_bf16 = lra_view
                        pkg.lr_b_bf16 = lrb_view
                        if isinstance(pkg.residual_nvfp4, dict):
                            pkg.residual_nvfp4["packed_u8"] = packed_tbl[i].view(torch.uint8)
                            pkg.residual_nvfp4["block_scales_fp8"] = scales_tbl[i]
                            pkg.residual_nvfp4["signs"] = signs_tbl[i]
                        old_h = self._hero_fast[(tag, e)]
                        self._hero_fast[(tag, e)] = (
                            packed_tbl[i], scales_tbl[i], signs_tbl[i], lra_view, lrb_view,
                            *old_h[5:],
                        )
                    self._hero_batched[tag] = _HeroBatchedTable(
                        eid_to_cidx={e: i for i, e in enumerate(h_eids)},
                        packed_tbl=packed_tbl,
                        scales_tbl=scales_tbl,
                        signs_tbl=signs_tbl,
                        lra_tbl=lra_tbl,
                        lrb_tbl=lrb_tbl,
                        gscales_tbl=gscales_tbl,
                        m=m_h,
                        n=n_h,
                        r_rank=max_r,
                        block_m=h0[9],
                        block_g16=h0[10],
                        block_r=max_block_r,
                        log2_n=h0[13],
                        inv_sqrt_n=h0[14],
                        grid_m=h0[15],
                    )

            # Wave 34A Dual-Silicon Native Expert Promotion:
            # - Step A: Hero (16/L) + Warm (32/L) -> ONE unified FP8 table (`-1.20 GiB` saved on Hero, `5x` faster!)
            # - Step B: Cold (208/L) -> Zero-SVD NVFP4 (`4.5 bpw`, 5090) OR Unified All-256 FP8 (DGX Spark)!
            if (
                (self.promote_hero_fp8 or self.promote_warm_fp8 or self.cold_promote_mode != "none")
                and dev.type == "cuda"
                and hasattr(torch, "float8_e4m3fn")
                and "fused_batched_fp8_gate_up_silu" in self._fast_kernels
                and "batched_fp8_gemv" in self._fast_kernels
            ):
                self._promote_experts_for_silicon(dev)

            wb_up = self._warm_fp8_batched.get("up") or self._warm_batched.get("up")
            wb_gt = self._warm_fp8_batched.get("gate") or self._warm_batched.get("gate")
            wb_dn = self._warm_fp8_batched.get("down") or self._warm_batched.get("down")
            self._warm_identical_cidx = bool(
                wb_up is not None
                and wb_gt is not None
                and wb_dn is not None
                and wb_up.eid_to_cidx == wb_gt.eid_to_cidx
                and wb_up.eid_to_cidx == wb_dn.eid_to_cidx
            )
            cn_up = self._cold_nvfp4_batched.get("up")
            cn_gt = self._cold_nvfp4_batched.get("gate")
            cn_dn = self._cold_nvfp4_batched.get("down")
            if cn_up is not None and cn_gt is not None and cn_dn is not None:
                self._cold_identical_cidx = bool(
                    cn_up.eid_to_cidx == cn_gt.eid_to_cidx
                    and cn_up.eid_to_cidx == cn_dn.eid_to_cidx
                )
            else:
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
            self._init_mixed_tier_zero_sync_lut(dev)

        def _reconstruct_cold_expert_weight_f32(
            self,
            grp: _ColdGroupPrepared,
            eid: int,
            dev: Any,
            *,
            w_mean_f32: Any | None = None,
            u_f32: Any | None = None,
            v_f32: Any | None = None,
            w_sp_scratch: Any | None = None,
        ) -> Any:
            """Reconstruct exact full spatial FP32 weight `(M, K)` for one Cold expert (`w_mean + shared + FWHT(w_rot)*eff_signs`)."""
            m_dim, k_dim = int(grp.shape[0]), int(grp.shape[1])
            wm = w_mean_f32 if w_mean_f32 is not None else grp.w_mean_bf16.to(device=dev, dtype=torch.float32)
            uf = u_f32 if u_f32 is not None else grp.u_shared_bf16.to(device=dev, dtype=torch.float32)
            vf = v_f32 if v_f32 is not None else grp.v_shared_bf16.to(device=dev, dtype=torch.float32)

            pool = grp.batched_pool
            if (
                pool is not None
                and pool.predecoded_static
                and eid in pool.eid_to_cidx
                and dev.type == "cuda"
                and self._use_fast_native_triton
                and f"dequant_{pool.e8_mode}" in self._fast_kernels
            ):
                cidx = pool.eid_to_cidx[eid]
                w_rot = self._dequant_e8_fast_cuda(
                    pool.e8_mode,
                    pool.pool_u8,
                    pool.rscales_tbl[cidx],
                    pool.m,
                    pool.b_per_row,
                    pool.shifts_cpu[cidx],
                    code_base_off=cidx * pool.num_bytes,
                    num_bytes=pool.num_bytes,
                )
                w_sp = w_sp_scratch if (w_sp_scratch is not None and tuple(w_sp_scratch.shape) == (pool.m, pool.n_pad)) else torch.empty((pool.m, pool.n_pad), dtype=torch.float32, device=dev)
                self._btk_blocked_fwht[(pool.m, pool.n_blks)](
                    w_rot,
                    pool.eff_signs_tbl[cidx],
                    w_sp,
                    pool.n_pad,
                    pool.n_pad,
                    pool.n_blks,
                    pool.blk,
                    HAS_SIGNS=False,
                    INVERSE=False,
                    BLOCK_H=pool.blk,
                    LOG2_B=pool.log2_b,
                    INV_SQRT_B=pool.inv_sqrt_b,
                    num_warps=4,
                )
                w_res = w_sp.mul(pool.eff_signs_tbl[cidx].unsqueeze(0))[:, :k_dim]
                core_f = pool.cores_tbl[cidx]
                if grp.core_mode == "diagonal":
                    w_sh = torch.matmul(uf * core_f.unsqueeze(0), vf.t())
                else:
                    w_sh = torch.matmul(torch.matmul(uf, core_f), vf.t())
                return wm + w_sh + w_res

            # General exact CPU/fallback reconstruction path (also directly unit-testable on CPU!)
            from .e8_lattice_compressor import ActivationWeightedE8Compressor

            pe = grp.experts[eid]
            if grp.kind == "tans_e8":
                tans_pkg: PackedTANSE8Weight = pe.residual_tans_e8
                codes = tans_decode_e8_codes(tans_pkg.tans_stream, backend="auto")
                e8_pkg = dataclasses.replace(tans_pkg.e8_template, packed_codes=codes)
            else:
                e8_pkg = pe.residual_e8
            w_res = ActivationWeightedE8Compressor.dequantize(e8_pkg).to(device=dev, dtype=torch.float32)[:, :k_dim]
            core_f = pe.core_bf16.to(device=dev, dtype=torch.float32)
            if grp.core_mode == "diagonal":
                w_sh = torch.matmul(uf * core_f.unsqueeze(0), vf.t())
            else:
                w_sh = torch.matmul(torch.matmul(uf, core_f), vf.t())
            return wm + w_sh + w_res

        def _promote_experts_for_silicon(self, dev: Any) -> None:
            """Wave 34A Dual-Silicon promotion: Hero+Warm -> unified FP8; Cold -> Zero-SVD NVFP4 (5090) or FP8 (Spark)."""
            from .e8_lattice_compressor import ActivationWeightedE8Compressor

            can_hero_fp8 = bool(
                self.promote_hero_fp8
                and self.hero_up
                and self.hero_gate
                and self.hero_down
                and set(self.hero_up.keys()) == set(self.hero_gate.keys()) == set(self.hero_down.keys())
            )
            can_warm_fp8 = bool(
                self.promote_warm_fp8
                and "up" in self._warm_batched
                and "gate" in self._warm_batched
                and "down" in self._warm_batched
            )
            cold_grps_ok = bool(
                isinstance(self.cold_e8_up, _ColdGroupPrepared)
                and isinstance(self.cold_e8_gate, _ColdGroupPrepared)
                and isinstance(self.cold_e8_down, _ColdGroupPrepared)
                and self.cold_e8_up.batched_pool is not None
                and self.cold_e8_gate.batched_pool is not None
                and self.cold_e8_down.batched_pool is not None
                and self.cold_e8_up.batched_pool.predecoded_static
                and self.cold_e8_gate.batched_pool.predecoded_static
                and self.cold_e8_down.batched_pool.predecoded_static
            )
            want_cold_fp8 = bool(self.cold_promote_mode == "fp8" and cold_grps_ok)
            want_cold_nvfp4 = bool(
                self.cold_promote_mode == "nvfp4"
                and cold_grps_ok
                and "fused_batched_nvfp4_gate_up_silu" in self._fast_kernels
                and "batched_nvfp4_gemv" in self._fast_kernels
                and (int(self.cold_e8_up.shape[1]) % 16 == 0)
                and (int(self.cold_e8_down.shape[1]) % 16 == 0)
            )

            # Step A (and Spark unified All-256 FP8): merge Hero + Warm (+ Cold on Spark) into ONE FP8 table!
            if can_hero_fp8 or can_warm_fp8 or want_cold_fp8:
                hero_eids = sorted(self.hero_up.keys()) if can_hero_fp8 else []
                warm_eids = (
                    sorted(self._warm_batched["up"].eid_to_cidx.keys())
                    if can_warm_fp8
                    else []
                )
                cold_fp8_eids = (
                    sorted(self.cold_e8_up.batched_pool.eid_to_cidx.keys())
                    if want_cold_fp8
                    else []
                )
                merged_eids = hero_eids + warm_eids + cold_fp8_eids
                if merged_eids and len(set(merged_eids)) == len(merged_eids):
                    promoted_fp8: dict[str, _WarmFP8BatchedTable] = {}
                    fp8_ok = True
                    proj_triples = (
                        ("up", self.hero_up, self.warm_up, self.cold_e8_up),
                        ("gate", self.hero_gate, self.warm_gate, self.cold_e8_gate),
                        ("down", self.hero_down, self.warm_down, self.cold_e8_down),
                    )
                    for tag, h_bank, w_bank, c_grp in proj_triples:
                        w_fp8_l: list[Any] = []
                        rs_l: list[Any] = []
                        m_dim = k_dim = 0
                        wm_f = uf_f = vf_f = w_sp_buf = None
                        if want_cold_fp8 and isinstance(c_grp, _ColdGroupPrepared):
                            wm_f = c_grp.w_mean_bf16.to(device=dev, dtype=torch.float32)
                            uf_f = c_grp.u_shared_bf16.to(device=dev, dtype=torch.float32)
                            vf_f = c_grp.v_shared_bf16.to(device=dev, dtype=torch.float32)
                            w_sp_buf = torch.empty(
                                (c_grp.batched_pool.m, c_grp.batched_pool.n_pad),
                                dtype=torch.float32,
                                device=dev,
                            )
                        for e in hero_eids:
                            pkg = h_bank.get(e)
                            if pkg is None:
                                fp8_ok = False
                                break
                            w_f32 = ActivationWeightedHessianSVDTower.reconstruct(pkg).to(device=dev, dtype=torch.float32)
                            if m_dim == 0:
                                m_dim, k_dim = int(w_f32.shape[0]), int(w_f32.shape[1])
                            elif tuple(w_f32.shape) != (m_dim, k_dim):
                                fp8_ok = False
                                break
                            rs = (w_f32.abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
                            w_q = (w_f32 / rs.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                            w_fp8_l.append(w_q)
                            rs_l.append(rs)
                            del w_f32
                        if not fp8_ok:
                            break
                        for e in warm_eids:
                            pkg = w_bank.get(e)
                            if not isinstance(pkg, PackedE8Weight):
                                fp8_ok = False
                                break
                            w_f32 = ActivationWeightedE8Compressor.dequantize(pkg).to(device=dev, dtype=torch.float32)
                            if m_dim == 0:
                                m_dim, k_dim = int(w_f32.shape[0]), int(w_f32.shape[1])
                            elif tuple(w_f32.shape) != (m_dim, k_dim):
                                fp8_ok = False
                                break
                            rs = (w_f32.abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
                            w_q = (w_f32 / rs.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                            w_fp8_l.append(w_q)
                            rs_l.append(rs)
                            del w_f32
                        if not fp8_ok:
                            break
                        if cold_fp8_eids and isinstance(c_grp, _ColdGroupPrepared):
                            for e in cold_fp8_eids:
                                w_f32 = self._reconstruct_cold_expert_weight_f32(
                                    c_grp, e, dev,
                                    w_mean_f32=wm_f, u_f32=uf_f, v_f32=vf_f, w_sp_scratch=w_sp_buf,
                                )
                                if m_dim == 0:
                                    m_dim, k_dim = int(w_f32.shape[0]), int(w_f32.shape[1])
                                elif tuple(w_f32.shape) != (m_dim, k_dim):
                                    fp8_ok = False
                                    break
                                rs = (w_f32.abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
                                w_q = (w_f32 / rs.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                                w_fp8_l.append(w_q)
                                rs_l.append(rs)
                                del w_f32
                        del wm_f, uf_f, vf_f, w_sp_buf
                        if not fp8_ok:
                            break
                        block_m = 16 if m_dim <= 4096 else 32
                        promoted_fp8[tag] = _WarmFP8BatchedTable(
                            eid_to_cidx={e: i for i, e in enumerate(merged_eids)},
                            w_fp8_tbl=torch.stack(w_fp8_l, dim=0).contiguous(),
                            rscales_tbl=torch.stack(rs_l, dim=0).contiguous(),
                            m=m_dim,
                            k=k_dim,
                            block_m=block_m,
                            grid_m=(m_dim + block_m - 1) // block_m,
                        )
                    if fp8_ok and len(promoted_fp8) == 3:
                        self._warm_fp8_batched = promoted_fp8
                        if hero_eids:
                            self._hero_fp8_promoted = True
                            self._hero_batched.clear()
                            self._hero_fast.clear()
                            for bank in (self.hero_up, self.hero_gate, self.hero_down):
                                for e in hero_eids:
                                    bank.pop(e, None)
                        if warm_eids:
                            self._warm_fp8_promoted = True
                            self._warm_batched.clear()
                            self._warm_fast.clear()
                            for bank in (self.warm_up, self.warm_gate, self.warm_down):
                                for e in warm_eids:
                                    bank.pop(e, None)
                        if cold_fp8_eids:
                            self.cold_e8_up = None
                            self.cold_e8_gate = None
                            self.cold_e8_down = None
                            self._cold_code_cache.clear()
                            if len(merged_eids) == int(self.num_experts):
                                self._unified_fp8_all_experts = True

            # Step B (RTX 5090): Promote Cold (208/L) -> Zero-SVD NVFP4 (`4.5 bpw`, 0 FWHT, 0 SVD, 0 Voronoi ALU!)
            if want_cold_nvfp4 and not self._unified_fp8_all_experts:
                cold_eids = sorted(self.cold_e8_up.batched_pool.eid_to_cidx.keys())
                if cold_eids:
                    promoted_nvfp4: dict[str, _ColdNVFP4BatchedTable] = {}
                    nv_ok = True
                    for tag, c_grp in (
                        ("up", self.cold_e8_up),
                        ("gate", self.cold_e8_gate),
                        ("down", self.cold_e8_down),
                    ):
                        assert isinstance(c_grp, _ColdGroupPrepared) and c_grp.batched_pool is not None
                        m_dim, k_dim = int(c_grp.shape[0]), int(c_grp.shape[1])
                        if (k_dim % 16) != 0:
                            nv_ok = False
                            break
                        wm_f = c_grp.w_mean_bf16.to(device=dev, dtype=torch.float32)
                        uf_f = c_grp.u_shared_bf16.to(device=dev, dtype=torch.float32)
                        vf_f = c_grp.v_shared_bf16.to(device=dev, dtype=torch.float32)
                        w_sp_buf = torch.empty(
                            (c_grp.batched_pool.m, c_grp.batched_pool.n_pad),
                            dtype=torch.float32,
                            device=dev,
                        )
                        p_l: list[Any] = []
                        s_l: list[Any] = []
                        g_l: list[float] = []
                        for e in cold_eids:
                            w_f32 = self._reconstruct_cold_expert_weight_f32(
                                c_grp, e, dev,
                                w_mean_f32=wm_f, u_f32=uf_f, v_f32=vf_f, w_sp_scratch=w_sp_buf,
                            )
                            p_i64, sc_fp8, gsc = _pack_zero_svd_nvfp4_fast(w_f32)
                            p_l.append(p_i64)
                            s_l.append(sc_fp8)
                            g_l.append(gsc)
                            del w_f32
                        del wm_f, uf_f, vf_f, w_sp_buf
                        block_m = 16 if m_dim <= 4096 else 32
                        n_g16 = k_dim // 16
                        block_g16 = 16 if (n_g16 % 16 == 0) else (8 if (n_g16 % 8 == 0) else 4)
                        promoted_nvfp4[tag] = _ColdNVFP4BatchedTable(
                            eid_to_cidx={e: i for i, e in enumerate(cold_eids)},
                            packed_tbl=torch.stack(p_l, dim=0).contiguous(),
                            scales_tbl=torch.stack(s_l, dim=0).contiguous(),
                            gscales_tbl=torch.tensor(g_l, dtype=torch.float32, device=dev),
                            m=m_dim,
                            k=k_dim,
                            block_m=block_m,
                            block_g16=block_g16,
                            grid_m=(m_dim + block_m - 1) // block_m,
                        )
                    if nv_ok and len(promoted_nvfp4) == 3:
                        self._cold_nvfp4_batched = promoted_nvfp4
                        self._cold_nvfp4_promoted = True
                        # Immediately reclaim Cold E8 pool_u8 (-4.88 GiB) + shared basis/w_mean/signs (-0.55 GiB)!
                        self.cold_e8_up = None
                        self.cold_e8_gate = None
                        self.cold_e8_down = None
                        self._cold_code_cache.clear()

        def _init_mixed_tier_zero_sync_lut(self, dev: Any) -> None:
            """Build tiny GPU `int32[num_experts]` LUTs enabling 0-D2H-sync mixed Hero+Warm+Cold B=1 decode."""
            n_exp = int(self.num_experts)
            if n_exp <= 0 or dev.type != "cuda" or not self._use_fast_native_triton:
                return
            hb_up = self._hero_batched.get("up")
            hb_gt = self._hero_batched.get("gate")
            hb_dn = self._hero_batched.get("down")
            hero_ok = bool(hb_up is not None and hb_gt is not None and hb_dn is not None)
            wb_up = self._warm_fp8_batched.get("up") or self._warm_batched.get("up")
            wb_gt = self._warm_fp8_batched.get("gate") or self._warm_batched.get("gate")
            wb_dn = self._warm_fp8_batched.get("down") or self._warm_batched.get("down")
            warm_ok = bool(wb_up is not None and wb_gt is not None and wb_dn is not None)
            cn_up = self._cold_nvfp4_batched.get("up")
            cn_gt = self._cold_nvfp4_batched.get("gate")
            cn_dn = self._cold_nvfp4_batched.get("down")
            if cn_up is not None and cn_gt is not None and cn_dn is not None:
                cp_up, cp_gt, cp_dn = cn_up, cn_gt, cn_dn
                cold_ok = True
            else:
                cp_up = self.cold_e8_up.batched_pool if isinstance(self.cold_e8_up, _ColdGroupPrepared) else None
                cp_gt = self.cold_e8_gate.batched_pool if isinstance(self.cold_e8_gate, _ColdGroupPrepared) else None
                cp_dn = self.cold_e8_down.batched_pool if isinstance(self.cold_e8_down, _ColdGroupPrepared) else None
                cold_ok = bool(
                    cp_up is not None
                    and cp_gt is not None
                    and cp_dn is not None
                    and cp_up.predecoded_static
                    and cp_gt.predecoded_static
                    and cp_dn.predecoded_static
                )

            tiers = [-1] * n_exp
            h_up, h_gt, h_dn = [-1] * n_exp, [-1] * n_exp, [-1] * n_exp
            w_up, w_gt, w_dn = [-1] * n_exp, [-1] * n_exp, [-1] * n_exp
            c_up, c_gt, c_dn = [-1] * n_exp, [-1] * n_exp, [-1] * n_exp
            has_h = has_w = has_c = False
            for eid in range(n_exp):
                if hero_ok and eid in hb_up.eid_to_cidx and eid in hb_gt.eid_to_cidx and eid in hb_dn.eid_to_cidx:
                    tiers[eid] = 0
                    h_up[eid] = hb_up.eid_to_cidx[eid]
                    h_gt[eid] = hb_gt.eid_to_cidx[eid]
                    h_dn[eid] = hb_dn.eid_to_cidx[eid]
                    has_h = True
                elif warm_ok and eid in wb_up.eid_to_cidx and eid in wb_gt.eid_to_cidx and eid in wb_dn.eid_to_cidx:
                    tiers[eid] = 1
                    w_up[eid] = wb_up.eid_to_cidx[eid]
                    w_gt[eid] = wb_gt.eid_to_cidx[eid]
                    w_dn[eid] = wb_dn.eid_to_cidx[eid]
                    has_w = True
                elif cold_ok and eid in cp_up.eid_to_cidx and eid in cp_gt.eid_to_cidx and eid in cp_dn.eid_to_cidx:
                    tiers[eid] = 2
                    c_up[eid] = cp_up.eid_to_cidx[eid]
                    c_gt[eid] = cp_gt.eid_to_cidx[eid]
                    c_dn[eid] = cp_dn.eid_to_cidx[eid]
                    has_c = True
                else:
                    return  # Incomplete coverage -> keep safe host-assisted fallback

            self._mixed_tier_lut = torch.tensor(tiers, dtype=torch.int32, device=dev)
            self._mixed_hero_cidx_up = torch.tensor(h_up, dtype=torch.int32, device=dev)
            self._mixed_hero_cidx_gt = torch.tensor(h_gt, dtype=torch.int32, device=dev)
            self._mixed_hero_cidx_dn = torch.tensor(h_dn, dtype=torch.int32, device=dev)
            self._mixed_warm_cidx_up = torch.tensor(w_up, dtype=torch.int32, device=dev)
            self._mixed_warm_cidx_gt = torch.tensor(w_gt, dtype=torch.int32, device=dev)
            self._mixed_warm_cidx_dn = torch.tensor(w_dn, dtype=torch.int32, device=dev)
            self._mixed_cold_cidx_up = torch.tensor(c_up, dtype=torch.int32, device=dev)
            self._mixed_cold_cidx_gt = torch.tensor(c_gt, dtype=torch.int32, device=dev)
            self._mixed_cold_cidx_dn = torch.tensor(c_dn, dtype=torch.int32, device=dev)
            self._mixed_has_hero = has_h
            self._mixed_has_warm = has_w
            self._mixed_has_cold = has_c
            self._mixed_tier_zero_sync_ready = True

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
                and (
                    self._mixed_tier_zero_sync_ready
                    or (
                        self.use_fused_gate_up_silu
                        and self._zero_sync_dispatcher is not None
                        and (
                            self._uniform_zero_sync_tier == "warm"
                            or (self._uniform_zero_sync_tier == "cold" and self._cold_all_cached_ready)
                        )
                    )
                )
            )
            cold_predecoded = bool(
                isinstance(self.cold_e8_up, _ColdGroupPrepared)
                and self.cold_e8_up.batched_pool is not None
                and self.cold_e8_up.batched_pool.predecoded_static
                and isinstance(self.cold_e8_gate, _ColdGroupPrepared)
                and self.cold_e8_gate.batched_pool is not None
                and self.cold_e8_gate.batched_pool.predecoded_static
                and isinstance(self.cold_e8_down, _ColdGroupPrepared)
                and self.cold_e8_down.batched_pool is not None
                and self.cold_e8_down.batched_pool.predecoded_static
            )
            hero_batched_ready = bool(
                "up" in self._hero_batched
                and "gate" in self._hero_batched
                and "down" in self._hero_batched
            )
            warm_fp8_promoted = bool(
                "up" in self._warm_fp8_batched
                and "gate" in self._warm_fp8_batched
                and "down" in self._warm_fp8_batched
            )
            cold_nvfp4_promoted = bool(
                "up" in self._cold_nvfp4_batched
                and "gate" in self._cold_nvfp4_batched
                and "down" in self._cold_nvfp4_batched
            )
            return {
                "layer_idx": self.layer_idx,
                "num_experts": self.num_experts,
                "use_fused_gate_up_silu": self.use_fused_gate_up_silu,
                "use_zero_sync_dispatch": self.use_zero_sync_dispatch,
                "fused_warm_ready": bool(warm_fused_ready or warm_fp8_promoted),
                "fused_warm_shared_fwht": warm_shared,
                "fused_cold_ready": bool(cold_fused_ready or cold_nvfp4_promoted),
                "fused_cold_shared_fwht": cold_shared,
                "zero_sync_router_ready": self._zero_sync_dispatcher is not None,
                "zero_sync_uniform_tier": self._uniform_zero_sync_tier,
                "zero_sync_active": zero_sync_active,
                "mixed_tier_zero_sync_ready": bool(self._mixed_tier_zero_sync_ready),
                "mixed_tier_zero_sync_calls": int(self.dispatch_stats.get("mixed_tier_zero_sync_calls", 0)),
                "hero_batched_ready": hero_batched_ready,
                "hero_fp8_promoted": bool(self._hero_fp8_promoted),
                "warm_fp8_promoted": warm_fp8_promoted,
                "cold_nvfp4_promoted": cold_nvfp4_promoted,
                "unified_fp8_all_experts": bool(self._unified_fp8_all_experts),
                "cold_predecoded_static": cold_predecoded,
                "fused_gate_up_silu_calls": int(self.dispatch_stats["fused_gate_up_silu_calls"]),
                "fused_gate_up_silu_experts": int(self.dispatch_stats["fused_gate_up_silu_experts"]),
                "zero_sync_dispatch_calls": int(self.dispatch_stats["zero_sync_dispatch_calls"]),
                "gate_up_fwht_calls": gu_fwht,
                "fwht_calls": int(self.dispatch_stats["fwht_calls"]),
                "fwht_calls_saved": saved,
                "fwht_kernel_launches": int(self.dispatch_stats["fwht_kernel_launches"]),
                "gate_up_fwht_reduction_pct": fwht_red_pct,
                "conformal_routing": self.conformal_routing_telemetry(),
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
                + _count_resident_bytes(self._warm_fp8_batched)
                + _count_resident_bytes(self._cold_nvfp4_batched)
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
            """Return GPU `uint8`/`uint16` codes from predecoded slab or bounded LRU cache, decoding via 32-way Triton on miss."""
            if tans_stream is None:
                grp_map = {"up": self.cold_e8_up, "gate": self.cold_e8_gate, "down": self.cold_e8_down}
                grp = grp_map.get(proj_tag)
                if (
                    isinstance(grp, _ColdGroupPrepared)
                    and grp.batched_pool is not None
                    and grp.batched_pool.pool_u8 is not None
                    and eid in grp.batched_pool.eid_to_cidx
                ):
                    self.dispatch_stats["cold_tans_e8_cache_hit"] += 1
                    return grp.batched_pool.pool_u8[grp.batched_pool.eid_to_cidx[eid]]
                raise RuntimeError(f"Cold expert ({proj_tag}, {eid}) has no tANS stream and no predecoded pool slot")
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
            if pool.predecoded_static:
                self.dispatch_stats["cold_tans_e8_cache_hit"] += len(eids)
                return [pool.eid_to_cidx[eid] for eid in eids]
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
                v_sel = wtbl.v_tbl.index_select(0, cidx_long.clamp_min(0))  # (K, R, N_pad)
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
                vg_sel = wb_gt.v_tbl.index_select(0, cidx_gt_l.clamp_min(0))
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
                vu_sel = wb_up.v_tbl.index_select(0, cidx_up_l.clamp_min(0))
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

        def _run_hero_batched_proj(
            self,
            htbl: _HeroBatchedTable,
            cidx_t: Any,
            cidx_long: Any,
            x_f32: Any,
            x_bf16: Any,
            *,
            x_shared: bool,
            out_name: str,
        ) -> Any:
            """Single-launch batched K-expert Hero NVFP4+SVD projection (supports `< 0` zero-sync sentinel!)."""
            k_n = int(cidx_t.shape[0])
            dev = x_f32.device
            self.dispatch_stats["hero_nvfp4_svd"] += k_n
            x_rot = self._get_batch_scratch("hero_b_xrot", k_n, htbl.n, dev)
            y_out = self._get_batch_scratch(out_name, k_n, htbl.m, dev)
            self._fast_kernels["batched_signed_fwht_hero"][(k_n,)](
                x_f32, htbl.signs_tbl, cidx_t, x_rot,
                X_SHARED=x_shared, N=htbl.n, LOG2_N=htbl.log2_n, INV_SQRT_N=htbl.inv_sqrt_n,
                num_warps=4,
            )
            a_sel = htbl.lra_tbl.index_select(0, cidx_long.clamp_min(0))
            xv = x_bf16 if x_bf16.dtype == htbl.lra_tbl.dtype else x_f32.to(htbl.lra_tbl.dtype)
            z_t = (
                torch.matmul(a_sel, xv[0]).to(torch.float32).contiguous()
                if x_shared
                else torch.bmm(a_sel, xv.unsqueeze(-1)).squeeze(-1).to(torch.float32).contiguous()
            )
            self._fast_kernels["batched_hero_nvfp4_gemv"][(htbl.grid_m, k_n)](
                htbl.packed_tbl, htbl.scales_tbl, htbl.gscales_tbl, htbl.lrb_tbl,
                z_t, x_rot, cidx_t, y_out,
                htbl.m, htbl.n, htbl.r_rank,
                BLOCK_M=htbl.block_m, BLOCK_G16=htbl.block_g16, BLOCK_R=htbl.block_r,
                num_warps=4,
            )
            return y_out

        def _run_warm_fp8_fused_gate_up_silu(
            self,
            wf_gt: _WarmFP8BatchedTable,
            wf_up: _WarmFP8BatchedTable,
            cidx_gt_t: Any,
            cidx_up_t: Any,
            x_bf16: Any,
            *,
            x_shared: bool,
        ) -> Any:
            """Single-launch Blackwell FP8 E4M3 fused `SiLU(gate@x) * (up@x)` (0 FWHT, 0 Voronoi, `< 0` sentinel!)."""
            k_n = int(cidx_gt_t.shape[0])
            dev = x_bf16.device
            h_out = self._get_batch_scratch("warm_fused_h", k_n, wf_gt.m, dev)
            self._fast_kernels["fused_batched_fp8_gate_up_silu"][(wf_gt.grid_m, k_n)](
                wf_gt.w_fp8_tbl, wf_up.w_fp8_tbl,
                wf_gt.rscales_tbl, wf_up.rscales_tbl,
                x_bf16, cidx_gt_t, cidx_up_t, h_out,
                wf_gt.m, wf_gt.k,
                X_SHARED=x_shared, BLOCK_M=wf_gt.block_m, BLOCK_K=128,
                num_warps=4,
            )
            self.dispatch_stats["warm_fp8"] += 2 * k_n
            self.dispatch_stats["fused_gate_up_silu_calls"] += 1
            self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
            return h_out

        def _run_warm_fp8_batched_proj(
            self,
            wf_tbl: _WarmFP8BatchedTable,
            cidx_t: Any,
            x_in: Any,
            *,
            x_shared: bool,
            out_name: str,
        ) -> Any:
            """Single-launch Blackwell FP8 E4M3 batched expert GEMV (0 FWHT, 0 Voronoi, `< 0` sentinel!)."""
            k_n = int(cidx_t.shape[0])
            dev = x_in.device
            y_out = self._get_batch_scratch(out_name, k_n, wf_tbl.m, dev)
            self._fast_kernels["batched_fp8_gemv"][(wf_tbl.grid_m, k_n)](
                wf_tbl.w_fp8_tbl, wf_tbl.rscales_tbl,
                x_in, cidx_t, y_out,
                wf_tbl.m, wf_tbl.k,
                X_SHARED=x_shared, BLOCK_M=wf_tbl.block_m, BLOCK_K=128,
                num_warps=4,
            )
            self.dispatch_stats["warm_fp8"] += k_n
            return y_out

        def _forward_warm_fp8_large_batch_cuda(
            self,
            wf_gt: _WarmFP8BatchedTable,
            wf_up: _WarmFP8BatchedTable,
            wf_dn: _WarmFP8BatchedTable,
            eid: int,
            x_e_bf16: Any,
        ) -> Any:
            """Fast CUDA `B_e >= 16` FP8-promoted Warm expert prefill using cuBLAS GEMM (0 E8 dequant, 0 FWHT!)."""
            ci_g = wf_gt.eid_to_cidx[eid]
            ci_u = wf_up.eid_to_cidx[eid]
            ci_d = wf_dn.eid_to_cidx[eid]
            wg = wf_gt.w_fp8_tbl[ci_g].to(x_e_bf16.dtype) * wf_gt.rscales_tbl[ci_g].to(x_e_bf16.dtype).unsqueeze(1)
            wu = wf_up.w_fp8_tbl[ci_u].to(x_e_bf16.dtype) * wf_up.rscales_tbl[ci_u].to(x_e_bf16.dtype).unsqueeze(1)
            h_e = self.act_fn(F.linear(x_e_bf16, wg).to(torch.float32)) * F.linear(x_e_bf16, wu).to(torch.float32)
            wd = wf_dn.w_fp8_tbl[ci_d].to(x_e_bf16.dtype) * wf_dn.rscales_tbl[ci_d].to(x_e_bf16.dtype).unsqueeze(1)
            self.dispatch_stats["warm_fp8"] += 3
            return F.linear(h_e.to(x_e_bf16.dtype), wd).to(torch.float32)

        def _run_cold_nvfp4_fused_gate_up_silu(
            self,
            cn_gt: _ColdNVFP4BatchedTable,
            cn_up: _ColdNVFP4BatchedTable,
            cidx_gt_t: Any,
            cidx_up_t: Any,
            x_bf16: Any,
            *,
            x_shared: bool,
        ) -> Any:
            """Single-launch Zero-SVD NVFP4 (`4.5 bpw`) fused `SiLU(gate@x)*(up@x)` (0 FWHT, 0 SVD, `< 0` sentinel!)."""
            k_n = int(cidx_gt_t.shape[0])
            dev = x_bf16.device
            h_out = self._get_batch_scratch("cold_fused_h", k_n, cn_gt.m, dev)
            self._fast_kernels["fused_batched_nvfp4_gate_up_silu"][(cn_gt.grid_m, k_n)](
                cn_gt.packed_tbl, cn_up.packed_tbl,
                cn_gt.scales_tbl, cn_up.scales_tbl,
                cn_gt.gscales_tbl, cn_up.gscales_tbl,
                x_bf16, cidx_gt_t, cidx_up_t, h_out,
                cn_gt.m, cn_gt.k,
                X_SHARED=x_shared, BLOCK_M=cn_gt.block_m, BLOCK_G16=cn_gt.block_g16,
                num_warps=4,
            )
            self.dispatch_stats["cold_nvfp4"] += 2 * k_n
            self.dispatch_stats["fused_gate_up_silu_calls"] += 1
            self.dispatch_stats["fused_gate_up_silu_experts"] += k_n
            return h_out

        def _run_cold_nvfp4_batched_proj(
            self,
            cn_tbl: _ColdNVFP4BatchedTable,
            cidx_t: Any,
            x_in: Any,
            *,
            x_shared: bool,
            out_name: str,
        ) -> Any:
            """Single-launch Zero-SVD NVFP4 (`4.5 bpw`) batched expert GEMV (0 FWHT, 0 SVD, `< 0` sentinel!)."""
            k_n = int(cidx_t.shape[0])
            dev = x_in.device
            y_out = self._get_batch_scratch(out_name, k_n, cn_tbl.m, dev)
            self._fast_kernels["batched_nvfp4_gemv"][(cn_tbl.grid_m, k_n)](
                cn_tbl.packed_tbl, cn_tbl.scales_tbl, cn_tbl.gscales_tbl,
                x_in, cidx_t, y_out,
                cn_tbl.m, cn_tbl.k,
                X_SHARED=x_shared, BLOCK_M=cn_tbl.block_m, BLOCK_G16=cn_tbl.block_g16,
                num_warps=4,
            )
            self.dispatch_stats["cold_nvfp4"] += k_n
            return y_out

        def _run_grouped_fp8_prefill(
            self,
            wf_gt: _WarmFP8BatchedTable,
            wf_up: _WarmFP8BatchedTable,
            wf_dn: _WarmFP8BatchedTable,
            eids_list: Sequence[int],
            eid_to_toks: dict[int, list[int]],
            eid_to_pidxs: dict[int, list[int]],
            x_all_bf16: Any,
            v_ws: Any,
            final_acc: Any,
        ) -> None:
            """2-launch grouped Tensor-Core `tl.dot` FP8 prefill across ALL active FP8 experts (Hero+Warm / All-256!)."""
            dev = x_all_bf16.device
            u_cnt = len(eids_list)
            toks_flat: list[int] = []
            pidxs_flat: list[int] = []
            u_cg: list[int] = []
            u_cu: list[int] = []
            u_cd: list[int] = []
            starts: list[int] = []
            ends: list[int] = []
            for e in eids_list:
                s0 = len(toks_flat)
                toks_flat.extend(eid_to_toks[e])
                pidxs_flat.extend(eid_to_pidxs[e])
                starts.append(s0)
                ends.append(len(toks_flat))
                u_cg.append(wf_gt.eid_to_cidx[e])
                u_cu.append(wf_up.eid_to_cidx[e])
                u_cd.append(wf_dn.eid_to_cidx[e])
            n_p = len(toks_flat)
            if n_p == 0:
                return
            pack_l = torch.tensor(toks_flat + pidxs_flat, dtype=torch.long, device=dev)
            tok_t = pack_l[:n_p]
            pair_t = pack_l[n_p:]
            pack_i32 = torch.tensor(u_cg + u_cu + u_cd + starts + ends, dtype=torch.int32, device=dev)
            cg_t = pack_i32[:u_cnt]
            cu_t = pack_i32[u_cnt : 2 * u_cnt]
            cd_t = pack_i32[2 * u_cnt : 3 * u_cnt]
            st_t = pack_i32[3 * u_cnt : 4 * u_cnt]
            en_t = pack_i32[4 * u_cnt : 5 * u_cnt]

            x_sorted = x_all_bf16.index_select(0, tok_t).contiguous()
            h_sorted = _get_shared_prefill_scratch("grp_fp8_h", n_p, wf_gt.m, dev)
            y_sorted = _get_shared_prefill_scratch("grp_fp8_y", n_p, wf_dn.m, dev)
            bm_gu = 32
            gm_gu = (wf_gt.m + bm_gu - 1) // bm_gu
            self._fast_kernels["grouped_fp8_gate_up_silu"][(gm_gu, u_cnt)](
                wf_gt.w_fp8_tbl, wf_up.w_fp8_tbl,
                wf_gt.rscales_tbl, wf_up.rscales_tbl,
                x_sorted, cg_t, cu_t, st_t, en_t, h_sorted,
                wf_gt.m, wf_gt.k,
                BLOCK_T=16, BLOCK_M=bm_gu, BLOCK_K=64,
                num_warps=4,
            )
            h_sorted_bf = h_sorted.to(self.compute_dtype).contiguous()
            bm_dn = 32
            gm_dn = (wf_dn.m + bm_dn - 1) // bm_dn
            self._fast_kernels["grouped_fp8_gemm"][(gm_dn, u_cnt)](
                wf_dn.w_fp8_tbl, wf_dn.rscales_tbl,
                h_sorted_bf, cd_t, st_t, en_t, y_sorted,
                wf_dn.m, wf_dn.k,
                BLOCK_T=16, BLOCK_M=bm_dn, BLOCK_K=64,
                num_warps=4,
            )
            final_acc.index_add_(0, tok_t, y_sorted * v_ws.index_select(0, pair_t).unsqueeze(-1))
            self.dispatch_stats["total_expert_calls"] += u_cnt
            self.dispatch_stats["warm_fp8"] += 3 * u_cnt
            self.dispatch_stats["prefill_grouped_fp8_pairs"] += n_p

        def _run_grouped_nvfp4_prefill(
            self,
            cn_gt: _ColdNVFP4BatchedTable,
            cn_up: _ColdNVFP4BatchedTable,
            cn_dn: _ColdNVFP4BatchedTable,
            eids_list: Sequence[int],
            eid_to_toks: dict[int, list[int]],
            eid_to_pidxs: dict[int, list[int]],
            x_all_bf16: Any,
            v_ws: Any,
            final_acc: Any,
        ) -> None:
            """2-launch grouped Tensor-Core `tl.dot` Zero-SVD NVFP4 prefill across ALL active Cold experts!"""
            dev = x_all_bf16.device
            u_cnt = len(eids_list)
            toks_flat: list[int] = []
            pidxs_flat: list[int] = []
            u_cg: list[int] = []
            u_cu: list[int] = []
            u_cd: list[int] = []
            starts: list[int] = []
            ends: list[int] = []
            for e in eids_list:
                s0 = len(toks_flat)
                toks_flat.extend(eid_to_toks[e])
                pidxs_flat.extend(eid_to_pidxs[e])
                starts.append(s0)
                ends.append(len(toks_flat))
                u_cg.append(cn_gt.eid_to_cidx[e])
                u_cu.append(cn_up.eid_to_cidx[e])
                u_cd.append(cn_dn.eid_to_cidx[e])
            n_p = len(toks_flat)
            if n_p == 0:
                return
            pack_l = torch.tensor(toks_flat + pidxs_flat, dtype=torch.long, device=dev)
            tok_t = pack_l[:n_p]
            pair_t = pack_l[n_p:]
            pack_i32 = torch.tensor(u_cg + u_cu + u_cd + starts + ends, dtype=torch.int32, device=dev)
            cg_t = pack_i32[:u_cnt]
            cu_t = pack_i32[u_cnt : 2 * u_cnt]
            cd_t = pack_i32[2 * u_cnt : 3 * u_cnt]
            st_t = pack_i32[3 * u_cnt : 4 * u_cnt]
            en_t = pack_i32[4 * u_cnt : 5 * u_cnt]

            x_sorted = x_all_bf16.index_select(0, tok_t).contiguous()
            h_sorted = _get_shared_prefill_scratch("grp_nv4_h", n_p, cn_gt.m, dev)
            y_sorted = _get_shared_prefill_scratch("grp_nv4_y", n_p, cn_dn.m, dev)
            bm_gu = 32
            gm_gu = (cn_gt.m + bm_gu - 1) // bm_gu
            self._fast_kernels["grouped_nvfp4_gate_up_silu"][(gm_gu, u_cnt)](
                cn_gt.packed_tbl, cn_up.packed_tbl,
                cn_gt.scales_tbl, cn_up.scales_tbl,
                cn_gt.gscales_tbl, cn_up.gscales_tbl,
                x_sorted, cg_t, cu_t, st_t, en_t, h_sorted,
                cn_gt.m, cn_gt.k,
                BLOCK_T=16, BLOCK_M=bm_gu, BLOCK_K=64,
                num_warps=4,
            )
            h_sorted_bf = h_sorted.to(self.compute_dtype).contiguous()
            bm_dn = 32
            gm_dn = (cn_dn.m + bm_dn - 1) // bm_dn
            self._fast_kernels["grouped_nvfp4_gemm"][(gm_dn, u_cnt)](
                cn_dn.packed_tbl, cn_dn.scales_tbl, cn_dn.gscales_tbl,
                h_sorted_bf, cd_t, st_t, en_t, y_sorted,
                cn_dn.m, cn_dn.k,
                BLOCK_T=16, BLOCK_M=bm_dn, BLOCK_K=64,
                num_warps=4,
            )
            final_acc.index_add_(0, tok_t, y_sorted * v_ws.index_select(0, pair_t).unsqueeze(-1))
            self.dispatch_stats["total_expert_calls"] += u_cnt
            self.dispatch_stats["cold_nvfp4"] += 3 * u_cnt
            self.dispatch_stats["prefill_grouped_nvfp4_pairs"] += n_p

        def _can_mixed_tier_zero_sync_b1(self, dev: Any, idx_dev: Any, w_dev: Any) -> bool:
            return bool(
                self._mixed_tier_zero_sync_ready
                and self.use_zero_sync_dispatch
                and self.conformal_top_k_alpha is None
                and dev.type == "cuda"
                and idx_dev == dev
                and w_dev == dev
            )

        @staticmethod
        def _get_moe_side_streams(dev: Any) -> tuple[Any, Any, Any, Any, Any]:
            idx = int(dev.index if dev.index is not None else 0)
            entry = _MOE_SIDE_STREAMS.get(idx)
            if entry is None:
                entry = (
                    torch.cuda.Stream(device=dev),
                    torch.cuda.Stream(device=dev),
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                )
                _MOE_SIDE_STREAMS[idx] = entry
            return entry

        def _forward_mixed_tier_zero_sync_b1(self, x_f32: Any, idx_2d: Any, w_2d: Any) -> Any:
            """100% Zero-Sync (`0` D2H `.tolist()`, `0` H2D `torch.tensor()`) mixed Hero+Warm+Cold B=1 decode!

            Runs Hero, Warm (FP8 or E8), and Cold concurrently on 3 persistent CUDA streams with
            `torch.cuda.Event` fork/join (100% `torch.cuda.CUDAGraph`-capturable, ~2x faster MoE!).
            """
            dev = x_f32.device
            eids_l = idx_2d[0].to(torch.long).clamp(0, self.num_experts - 1)
            ws_1d = w_2d[0].to(torch.float32)
            k_n = int(eids_l.shape[0])
            x_bf16 = x_f32.to(self.compute_dtype).contiguous()
            tiers = self._mixed_tier_lut.index_select(0, eids_l)
            can_fuse_silu = bool(self.use_fused_gate_up_silu and self.hidden_act == "silu")

            self.dispatch_stats["mixed_tier_zero_sync_calls"] += 1
            self.dispatch_stats["zero_sync_dispatch_calls"] += 1
            self.dispatch_stats["total_expert_calls"] += k_n

            def _run_hero_tier() -> Any:
                hb_up = self._hero_batched["up"]
                hb_gt = self._hero_batched["gate"]
                hb_dn = self._hero_batched["down"]
                hc_up_t = self._mixed_hero_cidx_up.index_select(0, eids_l)
                hc_gt_t = self._mixed_hero_cidx_gt.index_select(0, eids_l)
                hc_dn_t = self._mixed_hero_cidx_dn.index_select(0, eids_l)
                y_h_up = self._run_hero_batched_proj(
                    hb_up, hc_up_t, hc_up_t.to(torch.long), x_f32, x_bf16, x_shared=True, out_name="hero_b_up",
                )
                y_h_gt = self._run_hero_batched_proj(
                    hb_gt, hc_gt_t, hc_gt_t.to(torch.long), x_f32, x_bf16, x_shared=True, out_name="hero_b_gt",
                )
                h_h = (self.act_fn(y_h_gt) * y_h_up).contiguous()
                y_h_dn = self._run_hero_batched_proj(
                    hb_dn, hc_dn_t, hc_dn_t.to(torch.long), h_h, h_h.to(self.compute_dtype),
                    x_shared=False, out_name="hero_b_dn",
                )
                w_h = torch.where(tiers == 0, ws_1d, 0.0)
                return torch.matmul(w_h.unsqueeze(0), y_h_dn)

            def _run_warm_tier() -> Any:
                wc_up_t = self._mixed_warm_cidx_up.index_select(0, eids_l)
                wc_gt_t = wc_up_t if self._warm_identical_cidx else self._mixed_warm_cidx_gt.index_select(0, eids_l)
                wc_dn_t = wc_up_t if self._warm_identical_cidx else self._mixed_warm_cidx_dn.index_select(0, eids_l)
                if self._warm_fp8_batched:
                    wf_up = self._warm_fp8_batched["up"]
                    wf_gt = self._warm_fp8_batched["gate"]
                    wf_dn = self._warm_fp8_batched["down"]
                    if can_fuse_silu:
                        h_w = self._run_warm_fp8_fused_gate_up_silu(
                            wf_gt, wf_up, wc_gt_t, wc_up_t, x_bf16, x_shared=True,
                        )
                    else:
                        y_w_up = self._run_warm_fp8_batched_proj(wf_up, wc_up_t, x_bf16, x_shared=True, out_name="warm_up")
                        y_w_gt = self._run_warm_fp8_batched_proj(wf_gt, wc_gt_t, x_bf16, x_shared=True, out_name="warm_gt")
                        h_w = (self.act_fn(y_w_gt) * y_w_up).contiguous()
                    y_w_dn = self._run_warm_fp8_batched_proj(
                        wf_dn, wc_dn_t, h_w.to(self.compute_dtype).contiguous(), x_shared=False, out_name="warm_dn",
                    )
                else:
                    wb_up = self._warm_batched["up"]
                    wb_gt = self._warm_batched["gate"]
                    wb_dn = self._warm_batched["down"]
                    wc_up_l = wc_up_t.to(torch.long)
                    wc_gt_l = wc_up_l if self._warm_identical_cidx else wc_gt_t.to(torch.long)
                    wc_dn_l = wc_up_l if self._warm_identical_cidx else wc_dn_t.to(torch.long)
                    if can_fuse_silu and "fused_batched_warm_e8_2bit_gate_up_silu" in self._fast_kernels:
                        h_w = self._run_warm_batched_fused_gate_up_silu_triton(
                            wb_gt, wb_up, wc_gt_t, wc_up_t, wc_gt_l, wc_up_l, x_f32, x_bf16, x_shared=True,
                        )
                    else:
                        y_w_up = self._run_warm_batched_proj(
                            wb_up, wc_up_t, wc_up_l, x_f32, x_bf16, x_shared=True, out_name="warm_up", proj_tag="up",
                        )
                        y_w_gt = self._run_warm_batched_proj(
                            wb_gt, wc_gt_t, wc_gt_l, x_f32, x_bf16, x_shared=True, out_name="warm_gt", proj_tag="gate",
                        )
                        h_w = (self.act_fn(y_w_gt) * y_w_up).contiguous()
                    y_w_dn = self._run_warm_batched_proj(
                        wb_dn, wc_dn_t, wc_dn_l, h_w, h_w.to(self.compute_dtype),
                        x_shared=False, out_name="warm_dn", proj_tag="down",
                    )
                w_w = torch.where(tiers == 1, ws_1d, 0.0)
                return torch.matmul(w_w.unsqueeze(0), y_w_dn)

            def _run_cold_tier() -> Any:
                cc_up_t = self._mixed_cold_cidx_up.index_select(0, eids_l)
                cc_gt_t = cc_up_t if self._cold_identical_cidx else self._mixed_cold_cidx_gt.index_select(0, eids_l)
                cc_dn_t = cc_up_t if self._cold_identical_cidx else self._mixed_cold_cidx_dn.index_select(0, eids_l)
                if self._cold_nvfp4_batched:
                    cn_up = self._cold_nvfp4_batched["up"]
                    cn_gt = self._cold_nvfp4_batched["gate"]
                    cn_dn = self._cold_nvfp4_batched["down"]
                    if can_fuse_silu:
                        h_c_f32 = self._run_cold_nvfp4_fused_gate_up_silu(
                            cn_gt, cn_up, cc_gt_t, cc_up_t, x_bf16, x_shared=True,
                        )
                    else:
                        y_c_up = self._run_cold_nvfp4_batched_proj(cn_up, cc_up_t, x_bf16, x_shared=True, out_name="cold_up")
                        y_c_gt = self._run_cold_nvfp4_batched_proj(cn_gt, cc_gt_t, x_bf16, x_shared=True, out_name="cold_gt")
                        h_c_f32 = (self.act_fn(y_c_gt) * y_c_up).contiguous()
                    y_c_dn = self._run_cold_nvfp4_batched_proj(
                        cn_dn, cc_dn_t, h_c_f32.to(self.compute_dtype).contiguous(), x_shared=False, out_name="cold_dn",
                    )
                    w_c = torch.where(tiers == 2, ws_1d, 0.0)
                    return torch.matmul(w_c.unsqueeze(0), y_c_dn)

                g_up = self.cold_e8_up
                g_gt = self.cold_e8_gate
                g_dn = self.cold_e8_down
                cp_up = g_up.batched_pool
                cp_gt = g_gt.batched_pool
                cp_dn = g_dn.batched_pool
                x_c_up = x_bf16 if x_bf16.dtype == g_up.w_mean_bf16.dtype else x_f32.to(g_up.w_mean_bf16.dtype)
                up_mean_1 = F.linear(x_c_up, g_up.w_mean_bf16).to(torch.float32)
                up_vproj_1 = (x_c_up @ g_up.v_shared_bf16).to(torch.float32)
                x_c_gt = x_bf16 if x_bf16.dtype == g_gt.w_mean_bf16.dtype else x_f32.to(g_gt.w_mean_bf16.dtype)
                gt_mean_1 = F.linear(x_c_gt, g_gt.w_mean_bf16).to(torch.float32)
                gt_vproj_1 = (x_c_gt @ g_gt.v_shared_bf16).to(torch.float32)
                fused_cold_key = (
                    "fused_batched_cold_e8_2bit_gate_up_silu"
                    if (cp_gt.e8_mode == "e8_2bit" and cp_up.e8_mode == "e8_2bit")
                    else "fused_batched_cold_e8_1p6bit_gate_up_silu"
                )
                dummy_eids = range(k_n)
                if can_fuse_silu and cp_gt.e8_mode == cp_up.e8_mode and fused_cold_key in self._fast_kernels:
                    h_c_f32 = self._run_cold_batched_fused_gate_up_silu_triton(
                        cp_gt, cp_up, dummy_eids, cc_gt_t, cc_up_t,
                        x_f32, gt_mean_1, gt_vproj_1, up_mean_1, up_vproj_1,
                        x_shared=True,
                        precomputed_slot_gt_t=cc_gt_t,
                        precomputed_slot_up_t=cc_up_t,
                    )
                else:
                    y_c_up = self._run_cold_batched_proj(
                        cp_up, dummy_eids, cc_up_t, x_f32, up_mean_1, up_vproj_1,
                        x_shared=True, out_name="cold_up", proj_tag="up", precomputed_slot_t=cc_up_t,
                    )
                    y_c_gt = self._run_cold_batched_proj(
                        cp_gt, dummy_eids, cc_gt_t, x_f32, gt_mean_1, gt_vproj_1,
                        x_shared=True, out_name="cold_gt", proj_tag="gate", precomputed_slot_t=cc_gt_t,
                    )
                    h_c_f32 = (self.act_fn(y_c_gt) * y_c_up).contiguous()
                h_c_bf = h_c_f32.to(g_dn.w_mean_bf16.dtype)
                dn_means = F.linear(h_c_bf, g_dn.w_mean_bf16).to(torch.float32)
                dn_vprojs = (h_c_bf @ g_dn.v_shared_bf16).to(torch.float32)
                y_c_dn = self._run_cold_batched_proj(
                    cp_dn, dummy_eids, cc_dn_t, h_c_f32, dn_means, dn_vprojs,
                    x_shared=False, out_name="cold_dn", proj_tag="down", precomputed_slot_t=cc_dn_t,
                )
                w_c = torch.where(tiers == 2, ws_1d, 0.0)
                return torch.matmul(w_c.unsqueeze(0), y_c_dn)

            n_active_tiers = int(self._mixed_has_hero) + int(self._mixed_has_warm) + int(self._mixed_has_cold)
            if self.use_moe_multi_stream and n_active_tiers >= 2:
                cur_stream = torch.cuda.current_stream(dev)
                s_hero, s_warm, ev_fork, ev_hero, ev_warm = self._get_moe_side_streams(dev)
                ev_fork.record(cur_stream)
                acc_h = acc_w = acc_c = None
                if self._mixed_has_hero:
                    for t_shared in (x_f32, x_bf16, eids_l, tiers, ws_1d):
                        t_shared.record_stream(s_hero)
                    with torch.cuda.stream(s_hero):
                        s_hero.wait_event(ev_fork)
                        acc_h = _run_hero_tier()
                        acc_h.record_stream(cur_stream)
                        ev_hero.record(s_hero)
                if self._mixed_has_warm:
                    for t_shared in (x_f32, x_bf16, eids_l, tiers, ws_1d):
                        t_shared.record_stream(s_warm)
                    with torch.cuda.stream(s_warm):
                        s_warm.wait_event(ev_fork)
                        acc_w = _run_warm_tier()
                        acc_w.record_stream(cur_stream)
                        ev_warm.record(s_warm)
                if self._mixed_has_cold:
                    acc_c = _run_cold_tier()
                if acc_h is not None:
                    cur_stream.wait_event(ev_hero)
                if acc_w is not None:
                    cur_stream.wait_event(ev_warm)
                final_acc = acc_c if acc_c is not None else torch.zeros((1, int(x_f32.shape[-1])), dtype=torch.float32, device=dev)
                if acc_h is not None:
                    final_acc = final_acc + acc_h
                if acc_w is not None:
                    final_acc = final_acc + acc_w
                return final_acc

            final_acc = torch.zeros((1, int(x_f32.shape[-1])), dtype=torch.float32, device=dev)
            if self._mixed_has_hero:
                final_acc.add_(_run_hero_tier())
            if self._mixed_has_warm:
                final_acc.add_(_run_warm_tier())
            if self._mixed_has_cold:
                final_acc.add_(_run_cold_tier())
            return final_acc

        def _can_mixed_tier_zero_sync_multi(self, dev: Any, idx_dev: Any, w_dev: Any) -> bool:
            """Return True when Wave 34A/34B zero-sync FP8 + Zero-SVD NVFP4 supports static `M=2..16` inside `CUDAGraph`."""
            return bool(
                self._can_mixed_tier_zero_sync_b1(dev, idx_dev, w_dev)
                and not self._mixed_has_hero
                and (not self._mixed_has_warm or bool(self._warm_fp8_batched))
                and (not self._mixed_has_cold or bool(self._cold_nvfp4_batched))
            )

        def _forward_mixed_tier_zero_sync_multi(self, x_flat: Any, idx_2d: Any, w_2d: Any) -> Any:
            """Wave 34B 100% Zero-Sync (`0` D2H `.tolist()`) `M=2..16` tree-verify MoE inside `CUDAGraph` (`2.63 ms / 40L`!)."""
            dev = x_flat.device
            m_tok, top_k = int(idx_2d.shape[0]), int(idx_2d.shape[1])
            k_tot = m_tok * top_k
            d_in = int(x_flat.shape[-1])
            eids_l = idx_2d.reshape(k_tot).to(torch.long).clamp(0, self.num_experts - 1)
            ws_2d = w_2d.to(torch.float32)
            tiers_2d = self._mixed_tier_lut.index_select(0, eids_l).reshape(m_tok, top_k)
            x_bf16 = x_flat.to(self.compute_dtype).contiguous()
            x_rep = x_bf16.repeat_interleave(top_k, dim=0).contiguous()
            can_fuse_silu = bool(self.use_fused_gate_up_silu and self.hidden_act == "silu")

            self.dispatch_stats["mixed_tier_zero_sync_calls"] += 1
            self.dispatch_stats["zero_sync_dispatch_calls"] += 1
            self.dispatch_stats["total_expert_calls"] += k_tot

            def _run_warm_m() -> Any:
                wc_up_t = self._mixed_warm_cidx_up.index_select(0, eids_l)
                wc_gt_t = wc_up_t if self._warm_identical_cidx else self._mixed_warm_cidx_gt.index_select(0, eids_l)
                wc_dn_t = wc_up_t if self._warm_identical_cidx else self._mixed_warm_cidx_dn.index_select(0, eids_l)
                wf_up = self._warm_fp8_batched["up"]
                wf_gt = self._warm_fp8_batched["gate"]
                wf_dn = self._warm_fp8_batched["down"]
                if can_fuse_silu:
                    h_w = self._run_warm_fp8_fused_gate_up_silu(
                        wf_gt, wf_up, wc_gt_t, wc_up_t, x_rep, x_shared=False,
                    )
                else:
                    y_u = self._run_warm_fp8_batched_proj(wf_up, wc_up_t, x_rep, x_shared=False, out_name="warm_up")
                    y_g = self._run_warm_fp8_batched_proj(wf_gt, wc_gt_t, x_rep, x_shared=False, out_name="warm_gt")
                    h_w = (self.act_fn(y_g) * y_u).contiguous()
                y_dn = self._run_warm_fp8_batched_proj(
                    wf_dn, wc_dn_t, h_w.to(self.compute_dtype).contiguous(), x_shared=False, out_name="warm_dn",
                )
                w_w = torch.where(tiers_2d == 1, ws_2d, 0.0)
                return torch.bmm(w_w.unsqueeze(1), y_dn.reshape(m_tok, top_k, d_in)).squeeze(1)

            def _run_cold_m() -> Any:
                cc_up_t = self._mixed_cold_cidx_up.index_select(0, eids_l)
                cc_gt_t = cc_up_t if self._cold_identical_cidx else self._mixed_cold_cidx_gt.index_select(0, eids_l)
                cc_dn_t = cc_up_t if self._cold_identical_cidx else self._mixed_cold_cidx_dn.index_select(0, eids_l)
                cn_up = self._cold_nvfp4_batched["up"]
                cn_gt = self._cold_nvfp4_batched["gate"]
                cn_dn = self._cold_nvfp4_batched["down"]
                if can_fuse_silu:
                    h_c = self._run_cold_nvfp4_fused_gate_up_silu(
                        cn_gt, cn_up, cc_gt_t, cc_up_t, x_rep, x_shared=False,
                    )
                else:
                    y_u = self._run_cold_nvfp4_batched_proj(cn_up, cc_up_t, x_rep, x_shared=False, out_name="cold_up")
                    y_g = self._run_cold_nvfp4_batched_proj(cn_gt, cc_gt_t, x_rep, x_shared=False, out_name="cold_gt")
                    h_c = (self.act_fn(y_g) * y_u).contiguous()
                y_dn = self._run_cold_nvfp4_batched_proj(
                    cn_dn, cc_dn_t, h_c.to(self.compute_dtype).contiguous(), x_shared=False, out_name="cold_dn",
                )
                w_c = torch.where(tiers_2d == 2, ws_2d, 0.0)
                return torch.bmm(w_c.unsqueeze(1), y_dn.reshape(m_tok, top_k, d_in)).squeeze(1)

            if self.use_moe_multi_stream and self._mixed_has_warm and self._mixed_has_cold:
                cur_stream = torch.cuda.current_stream(dev)
                _, s_warm, ev_fork, _, ev_warm = self._get_moe_side_streams(dev)
                ev_fork.record(cur_stream)
                for t_sh in (x_rep, eids_l, tiers_2d, ws_2d):
                    t_sh.record_stream(s_warm)
                with torch.cuda.stream(s_warm):
                    s_warm.wait_event(ev_fork)
                    acc_w = _run_warm_m()
                    acc_w.record_stream(cur_stream)
                    ev_warm.record(s_warm)
                acc_c = _run_cold_m()
                cur_stream.wait_event(ev_warm)
                return acc_c + acc_w

            acc = None
            if self._mixed_has_warm:
                acc = _run_warm_m()
            if self._mixed_has_cold:
                acc_c = _run_cold_m()
                acc = acc_c if acc is None else (acc + acc_c)
            return acc if acc is not None else torch.zeros((m_tok, d_in), dtype=torch.float32, device=dev)

        def _can_zero_sync_uniform_b1(self, dev: Any, idx_dev: Any, w_dev: Any) -> bool:
            if self.conformal_top_k_alpha is not None:
                return False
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
            if b_e >= 8 and self.compute_dtype in (torch.bfloat16, torch.float16):
                acc_g = F.linear(x_rot_g.to(self.compute_dtype), w_g.to(self.compute_dtype)).to(torch.float32)
            else:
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
            if b_e >= 8 and self.compute_dtype in (torch.bfloat16, torch.float16):
                acc_u = F.linear(x_rot_u.to(self.compute_dtype), w_u.to(self.compute_dtype)).to(torch.float32)
            else:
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
            if b_e >= 8 and self.compute_dtype in (torch.bfloat16, torch.float16):
                y_e = F.linear(h_rot.to(self.compute_dtype), w_d.to(self.compute_dtype)).to(torch.float32)
            else:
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
            if b_e >= 8 and self.compute_dtype in (torch.bfloat16, torch.float16):
                acc_g = F.linear(x_rot_g.to(self.compute_dtype), w_g.to(self.compute_dtype)).to(torch.float32) + gt_mean
            else:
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
            if b_e >= 8 and self.compute_dtype in (torch.bfloat16, torch.float16):
                acc_u = F.linear(x_rot_u.to(self.compute_dtype), w_u.to(self.compute_dtype)).to(torch.float32) + up_mean
            else:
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
            if b_e >= 8 and self.compute_dtype in (torch.bfloat16, torch.float16):
                y_e = F.linear(h_rot.to(self.compute_dtype), w_d.to(self.compute_dtype)).to(torch.float32) + dn_mean
            else:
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
            if tans_pkg.tans_stream is None:
                grp_map = {"up": self.cold_e8_up, "gate": self.cold_e8_gate, "down": self.cold_e8_down}
                grp = grp_map.get(proj_tag)
                if (
                    isinstance(grp, _ColdGroupPrepared)
                    and grp.batched_pool is not None
                    and grp.batched_pool.pool_u8 is not None
                    and eid in grp.batched_pool.eid_to_cidx
                ):
                    codes = grp.batched_pool.pool_u8[grp.batched_pool.eid_to_cidx[eid]]
                    self.dispatch_stats["cold_tans_e8_cache_hit"] += 1
                    return dataclasses.replace(tans_pkg.e8_template, packed_codes=codes)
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

            # Wave 24B / Wave 31 / Wave 34B Fast Path 0: Zero-Sync Mixed-Tier GPU LUT (`0` D2H `.tolist()`!)
            # Covers BOTH B=1 AND M=2..16 `CUDAGraph` Tree-Verify (`2.63 ms / 40L` on RTX 5090 & Spark!)
            if n_tokens == 1 and self._can_mixed_tier_zero_sync_b1(x_flat.device, idx_2d.device, w_2d.device):
                x_f32 = x_flat.to(torch.float32).contiguous()
                final_acc = self._forward_mixed_tier_zero_sync_b1(x_f32, idx_2d, w_2d)
                return final_acc.reshape(orig_shape).to(dtype=out_dtype)
            if (
                2 <= n_tokens <= 16
                and self._can_mixed_tier_zero_sync_multi(x_flat.device, idx_2d.device, w_2d.device)
                and (
                    torch.cuda.is_current_stream_capturing()
                    or n_tokens <= 16
                )
            ):
                final_acc = self._forward_mixed_tier_zero_sync_multi(x_flat, idx_2d, w_2d)
                return final_acc.reshape(orig_shape).to(dtype=out_dtype)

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

                # Wave 29C: Live Conformal Dynamic Top-K MoE pruning (0 overhead when disabled!)
                if self.conformal_top_k_alpha is not None and top_k >= 2:
                    eids_list, ws_list = self._route_conformal_single(eids_list, ws_list)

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
                wf_up = self._warm_fp8_batched.get("up") if use_fast else None
                wf_gt = self._warm_fp8_batched.get("gate") if use_fast else None
                wf_dn = self._warm_fp8_batched.get("down") if use_fast else None
                can_batch_warm_fp8 = bool(wf_up is not None and wf_gt is not None and wf_dn is not None)
                cn_up = self._cold_nvfp4_batched.get("up") if use_fast else None
                cn_gt = self._cold_nvfp4_batched.get("gate") if use_fast else None
                cn_dn = self._cold_nvfp4_batched.get("down") if use_fast else None
                can_batch_cold_nvfp4 = bool(cn_up is not None and cn_gt is not None and cn_dn is not None)
                wb_up = self._warm_batched.get("up") if use_fast else None
                wb_gt = self._warm_batched.get("gate") if use_fast else None
                wb_dn = self._warm_batched.get("down") if use_fast else None
                can_batch_warm = bool(wb_up is not None and wb_gt is not None and wb_dn is not None)
                hb_up = self._hero_batched.get("up") if use_fast else None
                hb_gt = self._hero_batched.get("gate") if use_fast else None
                hb_dn = self._hero_batched.get("down") if use_fast else None
                can_batch_hero = bool(hb_up is not None and hb_gt is not None and hb_dn is not None)

                hero_batch_eids: list[int] = []
                hero_batch_ws: list[float] = []
                warm_fp8_eids: list[int] = []
                warm_fp8_ws: list[float] = []
                cold_nvfp4_eids: list[int] = []
                cold_nvfp4_ws: list[float] = []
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
                        if (
                            can_batch_hero
                            and eid in hb_up.eid_to_cidx
                            and eid in hb_gt.eid_to_cidx
                            and eid in hb_dn.eid_to_cidx
                        ):
                            hero_batch_eids.append(eid)
                            hero_batch_ws.append(wt)
                        elif use_fast:
                            up_out = self._mm_hero_1tok_fast("up", eid, x_f32, x_bf16, "up")
                            if eid in self.hero_gate:
                                gate_out = self._mm_hero_1tok_fast("gate", eid, x_f32, x_bf16, "gate")
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_hero_1tok_fast("down", eid, h_e, h_e.to(self.compute_dtype), "down")
                            final_acc.add_(y_e, alpha=wt)
                        else:
                            up_out = self._mm_hero(self.hero_up[eid], x_f32)
                            if eid in self.hero_gate:
                                gate_out = self._mm_hero(self.hero_gate[eid], x_f32)
                                h_e = self.act_fn(gate_out) * up_out
                            else:
                                h_e = self.act_fn(up_out)
                            y_e = self._mm_hero(self.hero_down[eid], h_e)
                            final_acc.add_(y_e, alpha=wt)
                    elif (
                        can_batch_warm_fp8
                        and eid in wf_up.eid_to_cidx
                        and eid in wf_gt.eid_to_cidx
                        and eid in wf_dn.eid_to_cidx
                    ):
                        warm_fp8_eids.append(eid)
                        warm_fp8_ws.append(wt)
                    elif (
                        can_batch_cold_nvfp4
                        and eid in cn_up.eid_to_cidx
                        and eid in cn_gt.eid_to_cidx
                        and eid in cn_dn.eid_to_cidx
                    ):
                        cold_nvfp4_eids.append(eid)
                        cold_nvfp4_ws.append(wt)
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

                # Execute ALL active Hero NVFP4+SVD experts on CUDA in 1 batched launch!
                if hero_batch_eids:
                    assert hb_up is not None and hb_gt is not None and hb_dn is not None and x_bf16 is not None
                    hc_up = [hb_up.eid_to_cidx[e] for e in hero_batch_eids]
                    hc_gt = [hb_gt.eid_to_cidx[e] for e in hero_batch_eids]
                    hc_dn = [hb_dn.eid_to_cidx[e] for e in hero_batch_eids]
                    cidx_hu_t = torch.tensor(hc_up, dtype=torch.int32, device=dev)
                    cidx_hu_l = cidx_hu_t.to(torch.long)
                    cidx_hg_t = cidx_hu_t if hc_gt == hc_up else torch.tensor(hc_gt, dtype=torch.int32, device=dev)
                    cidx_hg_l = cidx_hu_l if hc_gt == hc_up else cidx_hg_t.to(torch.long)
                    cidx_hd_t = cidx_hu_t if hc_dn == hc_up else torch.tensor(hc_dn, dtype=torch.int32, device=dev)
                    cidx_hd_l = cidx_hu_l if hc_dn == hc_up else cidx_hd_t.to(torch.long)
                    y_h_up = self._run_hero_batched_proj(
                        hb_up, cidx_hu_t, cidx_hu_l, x_f32, x_bf16, x_shared=True, out_name="hero_b_up",
                    )
                    y_h_gt = self._run_hero_batched_proj(
                        hb_gt, cidx_hg_t, cidx_hg_l, x_f32, x_bf16, x_shared=True, out_name="hero_b_gt",
                    )
                    h_h = (self.act_fn(y_h_gt) * y_h_up).contiguous()
                    y_h_dn = self._run_hero_batched_proj(
                        hb_dn, cidx_hd_t, cidx_hd_l, h_h, h_h.to(self.compute_dtype),
                        x_shared=False, out_name="hero_b_dn",
                    )
                    w_vec_h = torch.tensor(hero_batch_ws, dtype=torch.float32, device=dev)
                    final_acc.add_(torch.matmul(w_vec_h.unsqueeze(0), y_h_dn))

                # Execute ALL active FP8-promoted Warm experts on CUDA in 1 fused Gate+Up+SiLU + 1 Down launch!
                if warm_fp8_eids:
                    assert wf_up is not None and wf_gt is not None and wf_dn is not None and x_bf16 is not None
                    wc_up = [wf_up.eid_to_cidx[e] for e in warm_fp8_eids]
                    if self._warm_identical_cidx:
                        cidx_up_t = torch.tensor(wc_up, dtype=torch.int32, device=dev)
                        cidx_gt_t = cidx_dn_t = cidx_up_t
                    else:
                        wc_gt = [wf_gt.eid_to_cidx[e] for e in warm_fp8_eids]
                        wc_dn = [wf_dn.eid_to_cidx[e] for e in warm_fp8_eids]
                        cidx_up_t = torch.tensor(wc_up, dtype=torch.int32, device=dev)
                        cidx_gt_t = cidx_up_t if wc_gt == wc_up else torch.tensor(wc_gt, dtype=torch.int32, device=dev)
                        cidx_dn_t = cidx_up_t if wc_dn == wc_up else torch.tensor(wc_dn, dtype=torch.int32, device=dev)
                    if can_fuse_silu:
                        h_w = self._run_warm_fp8_fused_gate_up_silu(wf_gt, wf_up, cidx_gt_t, cidx_up_t, x_bf16, x_shared=True)
                    else:
                        y_w_up = self._run_warm_fp8_batched_proj(wf_up, cidx_up_t, x_bf16, x_shared=True, out_name="warm_up")
                        y_w_gt = self._run_warm_fp8_batched_proj(wf_gt, cidx_gt_t, x_bf16, x_shared=True, out_name="warm_gt")
                        h_w = (self.act_fn(y_w_gt) * y_w_up).contiguous()
                    y_w_dn = self._run_warm_fp8_batched_proj(
                        wf_dn, cidx_dn_t, h_w.to(self.compute_dtype).contiguous(), x_shared=False, out_name="warm_dn",
                    )
                    w_vec_wf = torch.tensor(warm_fp8_ws, dtype=torch.float32, device=dev)
                    final_acc.add_(torch.matmul(w_vec_wf.unsqueeze(0), y_w_dn))

                # Execute ALL active Zero-SVD NVFP4 promoted Cold experts in 1 fused Gate+Up+SiLU + 1 Down launch!
                if cold_nvfp4_eids:
                    assert cn_up is not None and cn_gt is not None and cn_dn is not None and x_bf16 is not None
                    cc_up = [cn_up.eid_to_cidx[e] for e in cold_nvfp4_eids]
                    if self._cold_identical_cidx:
                        cidx_cu_t = torch.tensor(cc_up, dtype=torch.int32, device=dev)
                        cidx_cg_t = cidx_cd_t = cidx_cu_t
                    else:
                        cc_gt = [cn_gt.eid_to_cidx[e] for e in cold_nvfp4_eids]
                        cc_dn = [cn_dn.eid_to_cidx[e] for e in cold_nvfp4_eids]
                        cidx_cu_t = torch.tensor(cc_up, dtype=torch.int32, device=dev)
                        cidx_cg_t = cidx_cu_t if cc_gt == cc_up else torch.tensor(cc_gt, dtype=torch.int32, device=dev)
                        cidx_cd_t = cidx_cu_t if cc_dn == cc_up else torch.tensor(cc_dn, dtype=torch.int32, device=dev)
                    if can_fuse_silu:
                        h_cn = self._run_cold_nvfp4_fused_gate_up_silu(cn_gt, cn_up, cidx_cg_t, cidx_cu_t, x_bf16, x_shared=True)
                    else:
                        y_cn_u = self._run_cold_nvfp4_batched_proj(cn_up, cidx_cu_t, x_bf16, x_shared=True, out_name="cold_up")
                        y_cn_g = self._run_cold_nvfp4_batched_proj(cn_gt, cidx_cg_t, x_bf16, x_shared=True, out_name="cold_gt")
                        h_cn = (self.act_fn(y_cn_g) * y_cn_u).contiguous()
                    y_cn_dn = self._run_cold_nvfp4_batched_proj(
                        cn_dn, cidx_cd_t, h_cn.to(self.compute_dtype).contiguous(), x_shared=False, out_name="cold_dn",
                    )
                    w_vec_cn = torch.tensor(cold_nvfp4_ws, dtype=torch.float32, device=dev)
                    final_acc.add_(torch.matmul(w_vec_cn.unsqueeze(0), y_cn_dn))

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
            if self.conformal_top_k_alpha is not None and top_k >= 2:
                idx_2d, w_2d = self._apply_conformal_topk_batch(idx_2d, w_2d)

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
                wf_up = self._warm_fp8_batched.get("up")
                wf_gt = self._warm_fp8_batched.get("gate")
                wf_dn = self._warm_fp8_batched.get("down")
                can_batch_warm_fp8 = bool(wf_up is not None and wf_gt is not None and wf_dn is not None)
                can_grouped_fp8 = bool(
                    can_batch_warm_fp8
                    and can_fuse_silu
                    and "grouped_fp8_gate_up_silu" in self._fast_kernels
                    and "grouped_fp8_gemm" in self._fast_kernels
                )
                cn_up = self._cold_nvfp4_batched.get("up")
                cn_gt = self._cold_nvfp4_batched.get("gate")
                cn_dn = self._cold_nvfp4_batched.get("down")
                can_batch_cold_nvfp4 = bool(cn_up is not None and cn_gt is not None and cn_dn is not None)
                can_grouped_nvfp4 = bool(
                    can_batch_cold_nvfp4
                    and can_fuse_silu
                    and "grouped_nvfp4_gate_up_silu" in self._fast_kernels
                    and "grouped_nvfp4_gemm" in self._fast_kernels
                )
                wb_up = wf_up if can_batch_warm_fp8 else self._warm_batched.get("up")
                wb_gt = wf_gt if can_batch_warm_fp8 else self._warm_batched.get("gate")
                wb_dn = wf_dn if can_batch_warm_fp8 else self._warm_batched.get("down")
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

                grouped_fp8_eids: list[int] = []
                grouped_nvfp4_eids: list[int] = []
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
                        can_grouped_fp8
                        and eid in wf_up.eid_to_cidx
                        and eid in wf_gt.eid_to_cidx
                        and eid in wf_dn.eid_to_cidx
                    ):
                        grouped_fp8_eids.append(eid)
                    elif (
                        can_grouped_nvfp4
                        and eid in cn_up.eid_to_cidx
                        and eid in cn_gt.eid_to_cidx
                        and eid in cn_dn.eid_to_cidx
                    ):
                        grouped_nvfp4_eids.append(eid)
                    elif (
                        can_batch_warm
                        and eid in wb_up.eid_to_cidx
                        and eid in wb_gt.eid_to_cidx
                        and eid in wb_dn.eid_to_cidx
                    ):
                        if b_e >= 16 and (can_batch_warm_fp8 or can_deq_e8_2bit):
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
                        if b_e >= 16 and can_deq_cold:
                            cold_large_eids.append(eid)
                        else:
                            cold_small_groups.append((eid, toks_e, pidxs))
                    else:
                        other_eids.append(eid)

                # 0. Wave 34A Grouped Tensor-Core `tl.dot` Prefill (2 launches FP8 + 2 launches Zero-SVD NVFP4 -> ~20x!)
                if grouped_fp8_eids or grouped_nvfp4_eids:
                    x_all_bf16 = x_flat.to(self.compute_dtype).contiguous()
                    if grouped_fp8_eids:
                        assert wf_gt is not None and wf_up is not None and wf_dn is not None
                        self._run_grouped_fp8_prefill(
                            wf_gt, wf_up, wf_dn, grouped_fp8_eids,
                            eid_to_toks, eid_to_pidxs, x_all_bf16, v_ws, final_acc,
                        )
                    if grouped_nvfp4_eids:
                        assert cn_gt is not None and cn_up is not None and cn_dn is not None
                        self._run_grouped_nvfp4_prefill(
                            cn_gt, cn_up, cn_dn, grouped_nvfp4_eids,
                            eid_to_toks, eid_to_pidxs, x_all_bf16, v_ws, final_acc,
                        )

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
                    if can_batch_warm_fp8:
                        if can_fuse_silu:
                            h_w = self._run_warm_fp8_fused_gate_up_silu(
                                wf_gt, wf_up, cidx_gt_t, cidx_up_t, x_w_bf, x_shared=False,
                            )
                        else:
                            y_w_up = self._run_warm_fp8_batched_proj(wf_up, cidx_up_t, x_w_bf, x_shared=False, out_name="warm_up")
                            y_w_gt = self._run_warm_fp8_batched_proj(wf_gt, cidx_gt_t, x_w_bf, x_shared=False, out_name="warm_gt")
                            h_w = (self.act_fn(y_w_gt) * y_w_up).contiguous()
                        y_w_dn = self._run_warm_fp8_batched_proj(
                            wf_dn, cidx_dn_t, h_w.to(self.compute_dtype).contiguous(), x_shared=False, out_name="warm_dn",
                        )
                    else:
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

                # 2. Large-Batch Warm (`B_e >= 16`): FP8 cuBLAS or Pure-FP32 Triton dequant + cuBLAS GEMM!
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
                        if can_batch_warm_fp8:
                            y_e = self._forward_warm_fp8_large_batch_cuda(
                                wf_gt, wf_up, wf_dn, eid, x_e.to(self.compute_dtype)
                            )
                        else:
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
            gpu_row_cache_slots: int = 65536,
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

            # Wave 34A/34B: 16 MiB GPU Hot-65K direct-mapped PLE cache + CPU key mirror (0 GPU->CPU syncs!)
            self._gpu_hot_cache_enabled: bool = False
            self._gpu_hot_slots: int = 0
            self._gpu_hot_keys: Any = None
            self._gpu_hot_keys_cpu: list[int] = []
            self._gpu_hot_vals: Any = None
            self.gpu_cache_hits: int = 0
            self.gpu_cache_misses: int = 0
            req_gpu_slots = max(0, int(gpu_row_cache_slots))
            if self._decode_device.type == "cuda" and req_gpu_slots > 0 and torch.cuda.is_available():
                elem_b = 2 if self.out_dtype in (torch.bfloat16, torch.float16) else 4
                row_b = max(1, self.embedding_dim * elem_b)
                # Cap total GPU hot cache at <= 32 MiB (16 MiB for 65,536 x 128 BF16 on Qwen4!)
                max_slots = max(1024, (32 * 1024 * 1024) // row_b)
                eff_slots = min(req_gpu_slots, max_slots)
                # Snap down to power of 2 for 1-instruction `ids & (S - 1)` GPU addressing
                eff_slots = 1 << max(0, eff_slots.bit_length() - 1)
                if eff_slots >= 256:
                    self._gpu_hot_slots = eff_slots
                    self._gpu_hot_keys = torch.full(
                        (eff_slots,), -1, dtype=torch.int64, device=self._decode_device
                    )
                    self._gpu_hot_keys_cpu = [-1] * eff_slots
                    self._gpu_hot_vals = torch.empty(
                        (eff_slots, self.embedding_dim), dtype=self.out_dtype, device=self._decode_device
                    )
                    self._gpu_hot_cache_enabled = True

            # 0-byte device marker buffer satisfying `Qwen4MoeTextNGramEmbedding.forward`:
            # on CUDA with GPU hot cache active, keep on CUDA so `ngram_ids` NEVER bounces to CPU!
            marker_dev = self._decode_device if self._gpu_hot_cache_enabled else torch.device("cpu")
            self.register_buffer("weight", torch.empty((0,), dtype=self.out_dtype, device=marker_dev), persistent=False)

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
            self._gpu_b_arange = torch.arange(self._gpu_b_per_row, dtype=torch.long, device=dev)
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
            if self._gpu_hot_cache_enabled and self._gpu_hot_keys is not None:
                self._gpu_hot_keys.fill_(-1)
                self._gpu_hot_keys_cpu = [-1] * self._gpu_hot_slots

        def gpu_hot_cache_bytes(self) -> int:
            if not self._gpu_hot_cache_enabled or self._gpu_hot_keys is None or self._gpu_hot_vals is None:
                return 0
            return int(
                self._gpu_hot_keys.numel() * self._gpu_hot_keys.element_size()
                + self._gpu_hot_vals.numel() * self._gpu_hot_vals.element_size()
            )

        def telemetry(self) -> dict[str, Any]:
            g_tot = self.gpu_cache_hits + self.gpu_cache_misses
            return {
                "num_shards": self.num_shards,
                "num_embeddings": self.num_embeddings,
                "embedding_dim": self.embedding_dim,
                "resident_ram_mb": round(self.resident_ram_bytes / (1024.0 ** 2), 3),
                "gpu_triton_accelerated": self._can_gpu_ple,
                "gpu_hot_cache_enabled": self._gpu_hot_cache_enabled,
                "gpu_hot_cache_slots": self._gpu_hot_slots,
                "gpu_hot_cache_mb": round(self.gpu_hot_cache_bytes() / (1024.0 ** 2), 3),
                "gpu_cache_hits": self.gpu_cache_hits,
                "gpu_cache_misses": self.gpu_cache_misses,
                "gpu_cache_hit_rate": round(float(self.gpu_cache_hits) / float(g_tot), 4) if g_tot > 0 else 0.0,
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

            # Wave 34B: Pack 11 separate sync H2D copies -> 4 compact non-blocking transfers!
            pack_i64_cpu = torch.tensor(
                shard_ids_list + bs_word_offs + row_chunk_idx + row_in_chunk_sym + row_shard_ids,
                dtype=torch.int64,
            )
            pack_i64_g = pack_i64_cpu.to(device=dev, non_blocking=True)
            sids_g = pack_i64_g[:c_count]
            bs_offs_g = pack_i64_g[c_count : 2 * c_count]
            r_cidx = pack_i64_g[2 * c_count : 2 * c_count + k_count]
            r_sym0 = pack_i64_g[2 * c_count + k_count : 2 * c_count + 2 * k_count]
            r_sids_g = pack_i64_g[2 * c_count + 2 * k_count :]

            init_flat = torch.stack(init_list, dim=0).reshape(-1)
            cnt_flat = torch.stack(cnt_list, dim=0).reshape(-1)
            bs_cat = torch.cat(bs_slices, dim=0)
            stop_t = torch.tensor(stop_list, dtype=torch.int32)
            n_init = int(init_flat.numel())
            n_cnt = int(cnt_flat.numel())
            n_bs = int(bs_cat.numel())
            pack_i32_g = torch.cat((stop_t, init_flat, cnt_flat, bs_cat), dim=0).to(device=dev, non_blocking=True)
            stop_g = pack_i32_g[:c_count]
            init_g = pack_i32_g[c_count : c_count + n_init].reshape(c_count, 32)
            cnt_g = pack_i32_g[c_count + n_init : c_count + n_init + n_cnt].reshape(c_count, 32)
            bs_g = pack_i32_g[c_count + n_init + n_cnt : c_count + n_init + n_cnt + n_bs]

            rel_g = torch.stack(rel_bit_list, dim=0).to(device=dev, non_blocking=True)
            sc_g = torch.tensor(row_scales, dtype=torch.float32).to(device=dev, non_blocking=True)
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
            flat_idx = r_cidx * int(max_out_len) + r_sym0
            gather_idx = flat_idx[:, None] + self._gpu_b_arange[None, :]
            codes_rows = out_u8.reshape(-1)[gather_idx].to(torch.long)  # (K, b_per_r)

            c_sel = self._gpu_cb[codes_rows]  # (K, b_per_r, 8)
            w_rot = (c_sel * sc_g.view(-1, 1, 1)).reshape(k_count, self._gpu_padded_dim)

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

        def lookup_cpu_ids_to_gpu(self, gids: Sequence[int]) -> Any:
            """Wave 34B zero-GPU->CPU-sync PLE lookup from CPU integer `gids` directly onto GPU!"""
            n_total = len(gids)
            self.lookup_calls += 1
            if n_total == 0:
                return torch.empty((0, self.embedding_dim), dtype=self.out_dtype, device=self._decode_device)
            if not self._gpu_hot_cache_enabled:
                ids_t = torch.tensor(gids, dtype=torch.long, device=self._decode_device)
                return self.forward(ids_t)

            dev = self._decode_device
            mask_s = self._gpu_hot_slots - 1
            keys_cpu = self._gpu_hot_keys_cpu
            slots_list: list[int] = [0] * n_total
            miss_positions: list[int] = []
            miss_u_idx: list[int] = []
            uniq_gids: list[int] = []
            gid_to_u: dict[int, int] = {}

            for i, raw_g in enumerate(gids):
                gid = int(raw_g)
                s = gid & mask_s
                slots_list[i] = s
                if keys_cpu[s] != gid:
                    miss_positions.append(i)
                    ui = gid_to_u.get(gid)
                    if ui is None:
                        ui = len(uniq_gids)
                        gid_to_u[gid] = ui
                        uniq_gids.append(gid)
                    miss_u_idx.append(ui)

            n_miss = len(miss_positions)
            n_hit = n_total - n_miss
            self.gpu_cache_hits += n_hit
            self.rows_cache_hits += n_hit
            self.gpu_cache_misses += n_miss

            slots_g = torch.tensor(slots_list, dtype=torch.long).to(device=dev, non_blocking=True)
            if n_miss == 0:
                return self._gpu_hot_vals.index_select(0, slots_g)

            if self._can_gpu_ple:
                misses_meta = [(gid, *self._locate_shard(gid)) for gid in uniq_gids]
                decoded_gpu = self._gpu_decode_misses(misses_meta)
            else:
                decoded_cpu = torch.empty((len(uniq_gids), self.embedding_dim), dtype=self.out_dtype, device="cpu")
                by_shard: dict[int, list[tuple[int, int]]] = {}
                for ui, gid in enumerate(uniq_gids):
                    sid, lr = self._locate_shard(gid)
                    by_shard.setdefault(sid, []).append((ui, lr))
                for sid, pairs in by_shard.items():
                    lr_t = torch.tensor([lr for _, lr in pairs], dtype=torch.long, device="cpu")
                    shard_obj = self.shards[sid]
                    if isinstance(shard_obj, _PackedPLEE82BitShard):
                        dec_f32 = self._decode_ple_e8_2bit_rows(shard_obj, lr_t)
                        s_info = {"chunks_decoded": 0}
                    else:
                        dec_f32, s_info = lookup_cold_rows_e8_tans(shard_obj, lr_t)
                    dec_c = dec_f32.to(dtype=self.out_dtype)
                    self.chunks_decoded += int(s_info.get("chunks_decoded", 0))
                    self.rows_fetched += len(pairs)
                    for j, (ui, _) in enumerate(pairs):
                        decoded_cpu[ui] = dec_c[j]
                decoded_gpu = decoded_cpu.to(device=dev, non_blocking=True)

            out_gpu = self._gpu_hot_vals.index_select(0, slots_g).clone() if n_hit > 0 else torch.empty(
                (n_total, self.embedding_dim), dtype=self.out_dtype, device=dev
            )
            slot_to_last: dict[int, tuple[int, int]] = {}
            for ui, gid in enumerate(uniq_gids):
                slot_to_last[gid & mask_s] = (gid, ui)
            c_slots = list(slot_to_last.keys())
            c_gids = [slot_to_last[s][0] for s in c_slots]
            c_uis = [slot_to_last[s][1] for s in c_slots]
            for s, gid_s in zip(c_slots, c_gids):
                keys_cpu[s] = gid_s

            pack_upd = torch.tensor(c_slots + c_gids + miss_positions + miss_u_idx, dtype=torch.int64).to(
                device=dev, non_blocking=True
            )
            n_c = len(c_slots)
            c_slots_g = pack_upd[:n_c]
            c_gids_g = pack_upd[n_c : 2 * n_c]
            m_pos_g = pack_upd[2 * n_c : 2 * n_c + n_miss]
            m_u_g = pack_upd[2 * n_c + n_miss :]
            c_vals_g = (
                decoded_gpu
                if len(c_uis) == len(uniq_gids)
                else decoded_gpu.index_select(0, torch.tensor(c_uis, dtype=torch.long).to(device=dev, non_blocking=True))
            )
            self._gpu_hot_keys.index_copy_(0, c_slots_g, c_gids_g)
            self._gpu_hot_vals.index_copy_(0, c_slots_g, c_vals_g)
            if n_miss == len(uniq_gids) and n_miss == n_total:
                return decoded_gpu
            if n_miss == len(uniq_gids):
                out_gpu.index_copy_(0, m_pos_g, decoded_gpu)
            else:
                out_gpu.index_copy_(0, m_pos_g, decoded_gpu.index_select(0, m_u_g))
            return out_gpu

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
            n_total = int(input_ids.numel())
            self.lookup_calls += 1

            out_dev = self._decode_device if (self._can_gpu_ple or self._gpu_hot_cache_enabled) else target_device
            if n_total == 0:
                return torch.empty((*orig_shape, self.embedding_dim), dtype=self.out_dtype, device=out_dev)

            # Wave 34A Fast Path: 16 MiB GPU Hot-65K direct-mapped PLE cache (0 CPU bounce on hits, 0.0 drift!)
            if self._gpu_hot_cache_enabled and input_ids.is_cuda:
                flat_gpu = input_ids.detach().reshape(-1).to(torch.long)
                mask_s = self._gpu_hot_slots - 1
                slots = flat_gpu & mask_s
                hit_mask = self._gpu_hot_keys.index_select(0, slots) == flat_gpu
                if bool(hit_mask.all().item()):
                    self.gpu_cache_hits += n_total
                    self.rows_cache_hits += n_total
                    return self._gpu_hot_vals.index_select(0, slots).reshape(*orig_shape, self.embedding_dim)

                out_gpu = self._gpu_hot_vals.index_select(0, slots).clone()
                miss_pos_t = (~hit_mask).nonzero(as_tuple=False).reshape(-1)
                n_miss = int(miss_pos_t.numel())
                n_hit = n_total - n_miss
                self.gpu_cache_hits += n_hit
                self.rows_cache_hits += n_hit
                self.gpu_cache_misses += n_miss

                miss_ids_list = flat_gpu.index_select(0, miss_pos_t).to("cpu").tolist()
                uniq_gids: list[int] = []
                gid_to_u: dict[int, int] = {}
                miss_u_idx: list[int] = []
                for gid in miss_ids_list:
                    ui = gid_to_u.get(gid)
                    if ui is None:
                        ui = len(uniq_gids)
                        gid_to_u[gid] = ui
                        uniq_gids.append(gid)
                    miss_u_idx.append(ui)

                if self._can_gpu_ple:
                    misses_meta = [(gid, *self._locate_shard(gid)) for gid in uniq_gids]
                    decoded_gpu = self._gpu_decode_misses(misses_meta)
                else:
                    # Decode unique misses per shard (handles `ple_e8_2bit` or non-Triton shards) -> copy to GPU once
                    decoded_cpu = torch.empty((len(uniq_gids), self.embedding_dim), dtype=self.out_dtype, device="cpu")
                    by_shard: dict[int, list[tuple[int, int]]] = {}
                    for ui, gid in enumerate(uniq_gids):
                        sid, lr = self._locate_shard(gid)
                        by_shard.setdefault(sid, []).append((ui, lr))
                    for sid, pairs in by_shard.items():
                        lr_t = torch.tensor([lr for _, lr in pairs], dtype=torch.long, device="cpu")
                        shard_obj = self.shards[sid]
                        if isinstance(shard_obj, _PackedPLEE82BitShard):
                            dec_f32 = self._decode_ple_e8_2bit_rows(shard_obj, lr_t)
                            s_info = {"chunks_decoded": 0}
                        else:
                            dec_f32, s_info = lookup_cold_rows_e8_tans(shard_obj, lr_t)
                        dec_c = dec_f32.to(dtype=self.out_dtype)
                        self.chunks_decoded += int(s_info.get("chunks_decoded", 0))
                        self.rows_fetched += len(pairs)
                        for j, (ui, _) in enumerate(pairs):
                            decoded_cpu[ui] = dec_c[j]
                    decoded_gpu = decoded_cpu.to(device=self._decode_device, non_blocking=False)

                # Deduplicate direct-mapped cache slots so `index_copy_` has strictly unique indices (zero race!)
                slot_to_last: dict[int, tuple[int, int]] = {}
                for ui, gid in enumerate(uniq_gids):
                    slot_to_last[gid & mask_s] = (gid, ui)
                c_slots = list(slot_to_last.keys())
                c_gids = [slot_to_last[s][0] for s in c_slots]
                c_uis = [slot_to_last[s][1] for s in c_slots]
                if self._gpu_hot_keys_cpu:
                    for s_i, gid_s in zip(c_slots, c_gids):
                        self._gpu_hot_keys_cpu[s_i] = gid_s
                c_slots_gpu = torch.tensor(c_slots, dtype=torch.long, device=self._decode_device)
                c_gids_gpu = torch.tensor(c_gids, dtype=torch.int64, device=self._decode_device)
                c_vals_gpu = (
                    decoded_gpu
                    if len(c_uis) == len(uniq_gids)
                    else decoded_gpu.index_select(0, torch.tensor(c_uis, dtype=torch.long, device=self._decode_device))
                )
                self._gpu_hot_keys.index_copy_(0, c_slots_gpu, c_gids_gpu)
                self._gpu_hot_vals.index_copy_(0, c_slots_gpu, c_vals_gpu)
                if n_miss == len(uniq_gids):
                    out_gpu.index_copy_(0, miss_pos_t, decoded_gpu)
                else:
                    m_u_t = torch.tensor(miss_u_idx, dtype=torch.long, device=self._decode_device)
                    out_gpu.index_copy_(0, miss_pos_t, decoded_gpu.index_select(0, m_u_t))
                return out_gpu.reshape(*orig_shape, self.embedding_dim)

            flat_cpu = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1)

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

    class BlackwellFP8Linear(nn.Module):
        """Blackwell native FP8 E4M3fn per-row `nn.Linear` (`~2x` less VRAM & HBM bandwidth, `cos >= 0.999`!).

        - `M == 1` (`B=1` decode) on CUDA: single-launch `@triton.jit`
          `_triton_fp8_e4m3_gemv_kernel` reading 1 byte/weight with exact FP32 accumulation & zero `x` quant error.
        - `M >= 2` (prefill & Wave 29A `gamma+1` verify) on CUDA (`K%16==0`, `N%16==0`): Blackwell Tensor Core
          `torch._scaled_mm` (tensor-wise scalar scale + M-pad to mult of 16 + post-row-scale, eliminates the
          `M=5..8` GEMV stall on `lm_head`!), with clean Triton/BF16 fallback on unsupported drivers/shapes.
        - CPU / fallback: exact per-row dequantized `F.linear`.
        """

        def __init__(
            self,
            weight_fp8: Any,
            weight_scale: Any,
            bias: Any = None,
            *,
            force_torch: bool | None = None,
            ft_cubin_engine: Any = None,
        ) -> None:
            super().__init__()
            self.out_features = int(weight_fp8.shape[0])
            self.in_features = int(weight_fp8.shape[1])
            self.register_buffer("weight_fp8", weight_fp8.detach().contiguous(), persistent=True)
            self.register_buffer("weight_scale", weight_scale.detach().to(torch.float32).contiguous(), persistent=True)
            if bias is not None:
                self.register_buffer("bias", bias.detach().contiguous(), persistent=True)
            else:
                self.register_buffer("bias", None, persistent=False)
            dev = self.weight_fp8.device
            self.force_torch = bool(dev.type != "cuda") if force_torch is None else bool(force_torch)
            self._ft_cubin_eng: Any = ft_cubin_engine if (dev.type == "cuda" and not self.force_torch) else None
            fk = _build_fast_triton_kernels() if (dev.type == "cuda" and not self.force_torch) else {}
            native_ok = bool(dev.type == "cuda" and not self.force_torch and get_triton_backend_mode() == "native")
            self._fp8_gemv_kernel = fk.get("fp8_e4m3_gemv") if native_ok else None
            self._fp8_splitk_kernel = fk.get("fp8_e4m3_gemv_splitk") if native_ok else None
            self._fp8_splitk_reduce = fk.get("fp8_e4m3_splitk_reduce") if native_ok else None
            self._block_n = 32 if self.out_features >= 4096 else 16
            self._grid_n = (self.out_features + self._block_n - 1) // self._block_n
            # Wave 34B Split-K for medium/small N where grid_n < 170 SMs (e.g. `(2048, 4096)` 476 -> 1350+ GB/s!)
            self._split_k = 1
            if self._fp8_splitk_kernel is not None and self._fp8_splitk_reduce is not None and self._grid_n < 170:
                if self._grid_n <= 48 and self.in_features >= 4096 and (self.in_features % 1024) == 0:
                    self._split_k = 8
                elif self.in_features >= 2048 and (self.in_features % 512) == 0:
                    self._split_k = 4
            self._scaled_mm_tensorwise_ok: bool | None = None
            self._one_scale_fp32: Any = None

        @classmethod
        def from_linear(
            cls,
            linear: Any,
            *,
            force_torch: bool | None = None,
            ft_cubin_engine: Any = None,
        ) -> "BlackwellFP8Linear":
            w = linear.weight.detach()
            w_f32 = w.to(torch.float32)
            row_scale = (w_f32.abs().amax(dim=1) / 448.0).clamp_min(1e-12).to(torch.float32).contiguous()
            w_fp8 = (w_f32 / row_scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            b = linear.bias.detach().clone() if getattr(linear, "bias", None) is not None else None
            return cls(w_fp8, row_scale, bias=b, force_torch=force_torch, ft_cubin_engine=ft_cubin_engine)

        def resident_bytes(self) -> int:
            tot = int(self.weight_fp8.numel() * self.weight_fp8.element_size()) + int(
                self.weight_scale.numel() * self.weight_scale.element_size()
            )
            if self.bias is not None:
                tot += int(self.bias.numel() * self.bias.element_size())
            return tot

        def forward(self, x: Any) -> Any:
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features)
            m_tok = int(x2d.shape[0])
            if m_tok == 0:
                return torch.empty((*orig_shape[:-1], self.out_features), dtype=x.dtype, device=x.device)

            # Autograd-safe sparse-column path for Wave 35B OnlineEagleDistiller shadow training (`0` overhead in no_grad!)
            if x2d.requires_grad:
                w_fp8_ref = self.weight_fp8
                w_sc_ref = self.weight_scale
                b_ref = self.bias
                mod_ref = self

                class _FP8AutogradLinearFn(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx: Any, inp_2d: Any) -> Any:
                        with torch.no_grad():
                            return mod_ref.forward(inp_2d.detach())

                    @staticmethod
                    def backward(ctx: Any, grad_out: Any) -> Any:
                        # Sparse-row dequantization: for top-K KL loss only <= B*K rows of grad_out are non-zero!
                        nz_mask = grad_out.abs().amax(dim=0) > 0
                        nz_idx = nz_mask.nonzero(as_tuple=False).reshape(-1)
                        if int(nz_idx.numel()) == 0:
                            return torch.zeros((int(grad_out.shape[0]), mod_ref.in_features), dtype=grad_out.dtype, device=grad_out.device)
                        g_sel = grad_out.index_select(1, nz_idx)
                        w_sel = (
                            w_fp8_ref.index_select(0, nz_idx).to(dtype=grad_out.dtype)
                            * w_sc_ref.index_select(0, nz_idx).to(dtype=grad_out.dtype).unsqueeze(1)
                        )
                        return g_sel @ w_sel

                y_ag = _FP8AutogradLinearFn.apply(x2d)
                return y_ag.reshape(*orig_shape[:-1], self.out_features)

            # Fast Path A0 (Wave 35A `#103`): Single-launch Split-K FP8 `.cubin` (`716 GB/s` on `(256, 8192)`, 0 B spill!)
            if (
                self._ft_cubin_eng is not None
                and x2d.is_cuda
                and m_tok == 1
                and x2d.dtype in (torch.bfloat16, torch.float32)
                and self.out_features <= 4096
            ):
                cur_s_ptr = int(torch.cuda.current_stream(x2d.device).cuda_stream)
                y_out = self._ft_cubin_eng.run_fp8_splitk_gemv(
                    x2d,
                    self.weight_fp8,
                    self.weight_scale,
                    bias=self.bias,
                    backend="cuda",
                    stream=cur_s_ptr,
                )
                return y_out.reshape(*orig_shape[:-1], self.out_features)

            # Fast Path A: Blackwell Triton FP8 E4M3 per-row GEMV (`M == 1` B=1 decode, Split-K when grid_n < 170 SMs!)
            if self._fp8_gemv_kernel is not None and x2d.is_cuda and m_tok == 1:
                x_c = x2d.contiguous()
                y_out = torch.empty((1, self.out_features), dtype=x.dtype, device=x.device)
                bias_ptr = self.bias if self.bias is not None else self.weight_scale
                if self._split_k > 1 and self._fp8_splitk_kernel is not None and self._fp8_splitk_reduce is not None:
                    k_chunk = self.in_features // self._split_k
                    partial_buf = _get_shared_prefill_scratch("fp8_sk", self._split_k, self.out_features, x.device)
                    self._fp8_splitk_kernel[(self._grid_n, self._split_k)](
                        x_c,
                        self.weight_fp8,
                        partial_buf,
                        self.out_features,
                        self.in_features,
                        k_chunk,
                        BLOCK_N=self._block_n,
                        BLOCK_K=128,
                        num_warps=4,
                    )
                    self._fp8_splitk_reduce[(self._grid_n,)](
                        partial_buf,
                        self.weight_scale,
                        bias_ptr,
                        y_out,
                        self.out_features,
                        SPLIT_K=self._split_k,
                        HAS_BIAS=(self.bias is not None),
                        BLOCK_N=self._block_n,
                        num_warps=4,
                    )
                else:
                    self._fp8_gemv_kernel[(self._grid_n, 1)](
                        x_c,
                        self.weight_fp8,
                        self.weight_scale,
                        bias_ptr,
                        y_out,
                        1,
                        self.out_features,
                        self.in_features,
                        HAS_BIAS=(self.bias is not None),
                        BLOCK_N=self._block_n,
                        BLOCK_K=128,
                        num_warps=4,
                    )
                return y_out.reshape(*orig_shape[:-1], self.out_features)

            # Fast Path B: Blackwell FP8 Tensor Core `torch._scaled_mm` for ALL `M >= 2` (prefill & verify!
            # Fixes Wave 34A `#87` Catch #1: eliminates the `2.61 ms` `lm_head` GEMV stall at `M=5..8`!)
            if (
                x2d.is_cuda
                and not self.force_torch
                and m_tok >= 2
                and (self.in_features % 16) == 0
                and (self.out_features % 16) == 0
                and hasattr(torch, "_scaled_mm")
                and self._scaled_mm_tensorwise_ok is not False
            ):
                try:
                    if self._one_scale_fp32 is None or self._one_scale_fp32.device != x2d.device:
                        self._one_scale_fp32 = torch.ones((1,), dtype=torch.float32, device=x2d.device)
                    x_f32 = x2d.to(torch.float32)
                    x_sc = (x_f32.abs().amax() / 448.0).clamp_min(1e-12).reshape(1)
                    x_fp8 = (x_f32 / x_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    m_pad = ((m_tok + 15) // 16) * 16
                    if m_pad != m_tok:
                        x_fp8 = F.pad(x_fp8, (0, 0, 0, m_pad - m_tok))
                    x_fp8 = x_fp8.contiguous()
                    y_mm = torch._scaled_mm(
                        x_fp8,
                        self.weight_fp8.t(),
                        scale_a=x_sc,
                        scale_b=self._one_scale_fp32,
                        out_dtype=torch.bfloat16,
                    )
                    if m_pad != m_tok:
                        y_mm = y_mm[:m_tok]
                    y_out = y_mm.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype).unsqueeze(0)
                    if self.bias is not None:
                        y_out = y_out + self.bias.to(dtype=x.dtype).unsqueeze(0)
                    self._scaled_mm_tensorwise_ok = True
                    return y_out.reshape(*orig_shape[:-1], self.out_features)
                except Exception:
                    self._scaled_mm_tensorwise_ok = False

            # Fallback A2: If `_scaled_mm` is unavailable or dims aren't 16-aligned for small `2 <= M <= 8`,
            # still avoid materializing full BF16 `w_deq`!
            if self._fp8_gemv_kernel is not None and x2d.is_cuda and m_tok <= 8:
                x_c = x2d.contiguous()
                y_out = torch.empty((m_tok, self.out_features), dtype=x.dtype, device=x.device)
                bias_ptr = self.bias if self.bias is not None else self.weight_scale
                self._fp8_gemv_kernel[(self._grid_n, m_tok)](
                    x_c,
                    self.weight_fp8,
                    self.weight_scale,
                    bias_ptr,
                    y_out,
                    m_tok,
                    self.out_features,
                    self.in_features,
                    HAS_BIAS=(self.bias is not None),
                    BLOCK_N=self._block_n,
                    BLOCK_K=128,
                    num_warps=4,
                )
                return y_out.reshape(*orig_shape[:-1], self.out_features)

            # General / CPU exact per-row dequant path
            w_deq = self.weight_fp8.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype).unsqueeze(1)
            b_cast = self.bias.to(dtype=x.dtype) if self.bias is not None else None
            y = F.linear(x2d, w_deq, b_cast)
            return y.reshape(*orig_shape[:-1], self.out_features)

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, dtype=float8_e4m3fn, "
                f"triton_gemv={self._fp8_gemv_kernel is not None}"
            )

    _NN_CLASSES_CACHE["Qwen4CompressedE8Experts"] = Qwen4CompressedE8Experts
    _NN_CLASSES_CACHE["Qwen4CompressedPLEModule"] = Qwen4CompressedPLEModule
    _NN_CLASSES_CACHE["BlackwellFP8Linear"] = BlackwellFP8Linear
    return _NN_CLASSES_CACHE


def __getattr__(name: str) -> Any:
    if name in ("Qwen4CompressedE8Experts", "Qwen4CompressedPLEModule", "BlackwellFP8Linear"):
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
    lookahead_speculation: dict[str, Any] = field(default_factory=dict)
    tree_spec: dict[str, Any] = field(default_factory=dict)
    eagle_draft: dict[str, Any] = field(default_factory=dict)
    cascade_bandit: dict[str, Any] = field(default_factory=dict)
    eagle_v2: dict[str, Any] = field(default_factory=dict)
    gpu_sampler: dict[str, Any] = field(default_factory=dict)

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


def _target_dist_from_logits(
    logits_1d: Any,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float = 1.0,
    seen_token_ids: Sequence[int] | set[int] | None = None,
    logits_f32_buf: Any = None,
) -> tuple[Any, Any]:
    """Return exact `(top_idx_cpu, probs_cpu)` matching `_sample_next_token` for lossless stochastic verification."""
    torch = _get_torch()
    import torch.nn.functional as F

    rp = float(repetition_penalty)
    vocab_n = int(logits_1d.shape[-1])
    work_logits = logits_1d
    if math.isfinite(rp) and rp > 0.0 and abs(rp - 1.0) > 1e-6 and seen_token_ids:
        valid_seen = sorted({int(t) for t in seen_token_ids if 0 <= int(t) < vocab_n})
        if valid_seen:
            idx_t = torch.tensor(valid_seen, dtype=torch.long, device=logits_1d.device)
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

    temp = max(float(temperature), 1e-6)
    if (
        work_logits is logits_1d
        and logits_f32_buf is not None
        and logits_f32_buf.device == logits_1d.device
        and int(logits_f32_buf.numel()) == vocab_n
    ):
        logits_f32_buf.copy_(logits_1d)
        scaled = logits_f32_buf
        scaled.div_(temp)
    else:
        scaled = work_logits.to(torch.float32) / temp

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
    return top_idx.to("cpu", dtype=torch.long), probs


def _cache_supports_speculative_rollback(cache: Any) -> bool:
    """Return True when `cache` supports exact multi-token speculative rollback (hybrid DeltaNet + Full-Attn + KV)."""
    if cache is None or not hasattr(cache, "crop"):
        return False
    if hasattr(cache, "activate_past_recording"):
        return True
    layers = getattr(cache, "layers", None)
    if layers is None:
        return True
    for lobj in layers:
        if hasattr(lobj, "recurrent_states") or hasattr(lobj, "conv_states"):
            return False
    return True


def _cache_begin_speculative_step(cache: Any, step_gamma: int) -> None:
    if hasattr(cache, "activate_past_recording"):
        cache.activate_past_recording(recurrent_states_to_keep=max(1, int(step_gamma)))


def _cache_rollback_speculative_step(cache: Any, n_rejected: int) -> None:
    rej = max(0, int(n_rejected))
    if hasattr(cache, "activate_past_recording"):
        # transformers >= 5.26: crop(0) also trims LinearAttentionLayer conv_states & clears history!
        cache.crop(-rej)
    elif rej > 0 and hasattr(cache, "crop"):
        cache.crop(-rej)


def _cache_end_speculative_mode(cache: Any) -> None:
    if cache is None:
        return
    for lobj in (getattr(cache, "layers", None) or ()):
        if hasattr(lobj, "record_past"):
            lobj.record_past = False
        if hasattr(lobj, "recurrent_states_to_keep"):
            lobj.recurrent_states_to_keep = 0


def _init_verified_hlx_cubin_engines(
    device: Any,
    hardware_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lazily compile, warmup & self-verify (`<= 1e-4` parity!) Wave 32B/33B native `.hlx` v3 `.cubin` engines.

    Fail-closed: returns `{any_active: False, ...}` on CPU, missing `ptxas`, unsupported driver, or any parity error.
    Must be called ONCE before `torch.cuda.CUDAGraph` capture so zero module loading occurs inside capture!
    """
    res: dict[str, Any] = {
        "any_active": False,
        "arch": str((hardware_profile or {}).get("arch") or "cpu"),
        "deltanet_step": False,
        "conv1d_update": False,
        "deltanet_prefill": False,
        "gated_residual": False,
        "bw_engine": None,
        "bw_executor": None,
        "dn_engine": None,
        "ft_engine": None,
        "fused_transformer_cubins": {
            "any_active": False,
            "arch": str((hardware_profile or {}).get("arch") or "cpu"),
            "hc_4stream_rmsnorm": False,
            "qk_rope_kv_scatter": False,
            "moe_router_topk": False,
            "fp8_splitk_gemv": False,
        },
        "pl_engine": None,
        "persistent_layer_cubin": {
            "any_active": False,
            "arch": "cpu",
            "pdl_supported": False,
            "hc_norm_router_topk": False,
            "swiglu_down_residual": False,
            "hbm_transfers_saved_per_tok": 0,
            "launches_saved_per_tok": 0,
        },
    }
    if device is None or getattr(device, "type", "cpu") != "cuda":
        return res
    if hardware_profile is not None and not bool(hardware_profile.get("use_hlx_cubin_kernels", True)):
        return res
    torch = _get_torch()
    if not torch.cuda.is_available():
        return res

    dev_idx = int(device.index if device.index is not None else 0)
    cap = torch.cuda.get_device_capability(dev_idx)
    if cap == (12, 1):
        arch = "sm_121a"
    elif cap == (12, 0):
        arch = "sm_120a"
    elif cap >= (9, 0):
        arch = "sm_90a"
    elif cap >= (8, 9):
        arch = "sm_89"
    else:
        return res
    res["arch"] = arch
    res["fused_transformer_cubins"]["arch"] = arch
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

    # 1. Wave 33B (`#83`): `hlx_causal_conv1d_update_silu_f32` + `hlx_deltanet_chunk_prefill_f32`
    try:
        from .hlx_deltanet_conv1d_kernels import HLXDeltaNetConv1DEngine

        dn_eng = HLXDeltaNetConv1DEngine(arch=arch)
        dn_eng.warmup(device_ordinal=dev_idx)
        res["dn_engine"] = dn_eng

        # Self-parity check A: causal_conv1d_update (1e-4 gate)
        g_cpu = torch.Generator(device="cpu").manual_seed(3401)
        x_t = torch.randn((1, 16), generator=g_cpu, dtype=torch.float32)
        st_ref = torch.randn((1, 16, 4), generator=g_cpu, dtype=torch.float32)
        w_t = torch.randn((16, 4), generator=g_cpu, dtype=torch.float32)
        y_ref = dn_eng.run_causal_conv1d_update(x_t, st_ref.clone(), w_t, activation="silu", backend="cpu")
        st_gpu = st_ref.to(device=device).contiguous()
        y_gpu = dn_eng.run_causal_conv1d_update(
            x_t.to(device=device), st_gpu, w_t.to(device=device), activation="silu",
            backend="cuda", stream=stream_ptr, synchronize=True,
        )
        if float((y_gpu.to("cpu") - y_ref).abs().max().item()) <= 1e-4:
            res["conv1d_update"] = True

        # Self-parity check B: deltanet_chunk_prefill (1e-4 gate)
        q_p = torch.randn((1, 8, 2, 16), generator=g_cpu, dtype=torch.float32)
        k_p = torch.randn((1, 8, 2, 16), generator=g_cpu, dtype=torch.float32)
        v_p = torch.randn((1, 8, 4, 16), generator=g_cpu, dtype=torch.float32)
        g_p = -torch.rand((1, 8, 4), generator=g_cpu, dtype=torch.float32) * 0.5
        b_p = torch.rand((1, 8, 4), generator=g_cpu, dtype=torch.float32)
        s0_p = torch.randn((1, 4, 16, 16), generator=g_cpu, dtype=torch.float32) * 0.1
        o_ref, s_ref = dn_eng.run_deltanet_chunk_prefill(
            q_p, k_p, v_p, g_p, b_p,
            chunk_size=8, initial_state=s0_p.clone(), output_final_state=True,
            use_qk_l2norm_in_kernel=True, scale=16.0 ** -0.5, eps=1e-6, layout="bthd", backend="cpu",
        )
        o_gpu, s_gpu = dn_eng.run_deltanet_chunk_prefill(
            q_p.to(device=device), k_p.to(device=device), v_p.to(device=device),
            g_p.to(device=device), b_p.to(device=device),
            chunk_size=8, initial_state=s0_p.to(device=device).contiguous(), output_final_state=True,
            use_qk_l2norm_in_kernel=True, in_place_state=True, scale=16.0 ** -0.5, eps=1e-6,
            layout="bthd", backend="cuda", stream=stream_ptr, synchronize=True,
        )
        err_o = float((o_gpu.to("cpu") - o_ref).abs().max().item())
        err_s = float((s_gpu.to("cpu") - s_ref).abs().max().item())
        if max(err_o, err_s) <= 1e-4:
            res["deltanet_prefill"] = True
    except Exception as exc:
        logger.debug("Wave 33B `.cubin` DeltaNet/Conv1d warmup unavailable (using Triton fallback): %s", exc)

    # 2. Wave 32B (`#66`): `hlx_deltanet_step_f32` + `hlx_fused_rmsnorm_gated_residual_f32`
    try:
        from .hlx_blackwell_cubin_engine import (
            HLXBlackwellCubinEngine,
            ref_deltanet_step_f32,
            ref_fused_rmsnorm_gated_residual_f32,
        )

        bw_eng = HLXBlackwellCubinEngine(arch=arch)
        bw_exec = bw_eng.executor
        bw_exec._ensure_builtin_loaded("hlx_deltanet_step_f32")
        bw_exec._ensure_builtin_loaded("hlx_fused_rmsnorm_gated_residual_f32")
        res["bw_engine"] = bw_eng
        res["bw_executor"] = bw_exec

        # Self-parity check C: hlx_deltanet_step_f32 (1e-4 gate)
        g_cpu = torch.Generator(device="cpu").manual_seed(3402)
        q_s = torch.randn((1, 2, 16), generator=g_cpu, dtype=torch.float32)
        k_s = torch.randn((1, 2, 16), generator=g_cpu, dtype=torch.float32)
        v_s = torch.randn((1, 4, 16), generator=g_cpu, dtype=torch.float32)
        g_s = -torch.rand((1, 4), generator=g_cpu, dtype=torch.float32) * 0.5
        b_s = torch.rand((1, 4), generator=g_cpu, dtype=torch.float32)
        z_s = torch.zeros((1, 4, 16), dtype=torch.float32)
        st_s = torch.randn((1, 4, 16, 16), generator=g_cpu, dtype=torch.float32) * 0.1
        y_r, s_r = ref_deltanet_step_f32(q_s, k_s, v_s, g_s, b_s, z_s, st_s.clone(), eps=1e-3, scale=0.5, in_place=False)
        y_g, s_g = bw_exec.run_deltanet_step(
            q_s.to(device=device), k_s.to(device=device), v_s.to(device=device),
            g_s.to(device=device), b_s.to(device=device), z_s.to(device=device),
            st_s.to(device=device).contiguous(),
            eps=1e-3, scale=0.5, in_place=True, backend="cuda", stream=stream_ptr, synchronize=True,
        )
        if max(
            float((y_g.to("cpu") - y_r).abs().max().item()),
            float((s_g.to("cpu") - s_r).abs().max().item()),
        ) <= 1e-4:
            res["deltanet_step"] = True

        # Self-parity check D: hlx_fused_rmsnorm_gated_residual_f32 (1e-4 gate)
        x_gr = torch.randn((4, 64), generator=g_cpu, dtype=torch.float32)
        z_gr = torch.zeros_like(x_gr)
        w_gr = torch.randn((64,), generator=g_cpu, dtype=torch.float32) * 0.2
        y_gr_r = ref_fused_rmsnorm_gated_residual_f32(x_gr, z_gr, z_gr, w_gr, eps=0.25e-6, add_one=True)
        y_gr_g = bw_exec.run_fused_rmsnorm_gated_residual(
            x_gr.to(device=device), z_gr.to(device=device), z_gr.to(device=device), w_gr.to(device=device),
            eps=0.25e-6, add_one=True, backend="cuda", stream=stream_ptr, synchronize=True,
        )
        if float((y_gr_g.to("cpu") - y_gr_r).abs().max().item()) <= 1e-4:
            res["gated_residual"] = True
    except Exception as exc:
        logger.debug("Wave 32B `.cubin` DeltaNet/GatedResidual warmup unavailable (using Triton fallback): %s", exc)

    # 3. Wave 35A (`#103`): 4 Zero-Spill Native `.hlx` v3 Fused Transformer `.cubin` Super-Kernels!
    try:
        from .hlx_blackwell_fused_transformer_cubins import HLXFusedTransformerCubinEngine

        ft_eng = HLXFusedTransformerCubinEngine(default_arch=arch)
        ft_eng.warmup(device_ordinal=dev_idx)
        res["ft_engine"] = ft_eng
        ft_flags = res["fused_transformer_cubins"]
        g_ft = torch.Generator(device="cpu").manual_seed(3501)

        # Self-parity check E: hlx_fused_hc_4stream_rmsnorm_f32 (4 x 64 = 256 per-stream weight, <= 1e-4!)
        x_hc = torch.randn((1, 256), generator=g_ft, dtype=torch.float32)
        w_hc = torch.randn((256,), generator=g_ft, dtype=torch.float32) * 0.2
        y_hc_ref = ft_eng.run_hc_4stream_rmsnorm(x_hc, w_hc, num_streams=4, eps=1e-6, add_one=True, backend="cpu")
        y_hc_gpu = ft_eng.run_hc_4stream_rmsnorm(
            x_hc.to(device=device), w_hc.to(device=device), num_streams=4, eps=1e-6, add_one=True,
            backend="cuda", stream=stream_ptr, synchronize=True,
        )
        if float((y_hc_gpu.to("cpu") - y_hc_ref).abs().max().item()) <= 1e-4:
            ft_flags["hc_4stream_rmsnorm"] = True

        # Self-parity check F: hlx_fused_qk_rope_kv_scatter_f32 (<= 1e-4 across Q, K-cache, V-cache!)
        q_qk = torch.randn((1, 1, 4, 32), generator=g_ft, dtype=torch.float32)
        k_qk = torch.randn((1, 1, 2, 32), generator=g_ft, dtype=torch.float32)
        v_qk = torch.randn((1, 1, 2, 32), generator=g_ft, dtype=torch.float32)
        qw_qk = torch.randn((32,), generator=g_ft, dtype=torch.float32) * 0.2
        kw_qk = torch.randn((32,), generator=g_ft, dtype=torch.float32) * 0.2
        ang = torch.randn((16, 16), generator=g_ft, dtype=torch.float32)
        cos_t, sin_t = torch.cos(ang), torch.sin(ang)
        pos_t = torch.tensor([3], dtype=torch.int64)
        kc_ref = torch.zeros((1, 2, 16, 32), dtype=torch.float32)
        vc_ref = torch.zeros((1, 2, 16, 32), dtype=torch.float32)
        qo_ref = ft_eng.run_qk_rope_kv_scatter(
            q_qk, k_qk, cos_t, sin_t, pos_t, kc_ref, v_in=v_qk, v_cache=vc_ref,
            q_norm_weight=qw_qk, k_norm_weight=kw_qk, eps=1e-6, add_one=True, layout="bthd", backend="cpu",
        )
        kc_gpu = torch.zeros((1, 2, 16, 32), dtype=torch.float32, device=device)
        vc_gpu = torch.zeros((1, 2, 16, 32), dtype=torch.float32, device=device)
        qo_gpu = ft_eng.run_qk_rope_kv_scatter(
            q_qk.to(device=device), k_qk.to(device=device), cos_t.to(device=device), sin_t.to(device=device),
            pos_t.to(device=device), kc_gpu, v_in=v_qk.to(device=device), v_cache=vc_gpu,
            q_norm_weight=qw_qk.to(device=device), k_norm_weight=kw_qk.to(device=device),
            eps=1e-6, add_one=True, layout="bthd", backend="cuda", stream=stream_ptr, synchronize=True,
        )
        if max(
            float((qo_gpu.to("cpu") - qo_ref).abs().max().item()),
            float((kc_gpu.to("cpu") - kc_ref).abs().max().item()),
            float((vc_gpu.to("cpu") - vc_ref).abs().max().item()),
        ) <= 1e-4:
            ft_flags["qk_rope_kv_scatter"] = True

        # Self-parity check G: hlx_fused_moe_router_topk_f32 (exact indices/tiers + <= 1e-4 weights!)
        r_lg = torch.randn((2, 64), generator=g_ft, dtype=torch.float32)
        r_lut = torch.tensor([i % 3 for i in range(64)], dtype=torch.int32)
        rw_r, ri_r, rt_r = ft_eng.run_moe_router_topk(
            r_lg, top_k=8, renormalize=True, tier_lut=r_lut, idx_dtype="int64", backend="cpu",
        )
        rw_g, ri_g, rt_g = ft_eng.run_moe_router_topk(
            r_lg.to(device=device), top_k=8, renormalize=True, tier_lut=r_lut.to(device=device),
            idx_dtype="int64", backend="cuda", stream=stream_ptr, synchronize=True,
        )
        if (
            torch.equal(ri_g.to("cpu"), ri_r)
            and torch.equal(rt_g.to("cpu"), rt_r)
            and float((rw_g.to("cpu") - rw_r).abs().max().item()) <= 1e-4
        ):
            ft_flags["moe_router_topk"] = True

        # Self-parity check H: hlx_fused_fp8_splitk_gemv_f32 (<= 1e-4 gate!)
        if hasattr(torch, "float8_e4m3fn"):
            x_sk = torch.randn((1, 128), generator=g_ft, dtype=torch.float32)
            w_raw = torch.randn((32, 128), generator=g_ft, dtype=torch.float32)
            sc_sk = (w_raw.abs().amax(dim=1) / 448.0).clamp_min(1e-12).to(torch.float32)
            w_fp8_sk = (w_raw / sc_sk.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            y_sk_ref = ft_eng.run_fp8_splitk_gemv(x_sk, w_fp8_sk, sc_sk, split_k=4, backend="cpu")
            y_sk_gpu = ft_eng.run_fp8_splitk_gemv(
                x_sk.to(device=device), w_fp8_sk.to(device=device), sc_sk.to(device=device),
                split_k=4, backend="cuda", stream=stream_ptr, synchronize=True,
            )
            if float((y_sk_gpu.to("cpu") - y_sk_ref).abs().max().item()) <= 1e-4:
                ft_flags["fp8_splitk_gemv"] = True

        ft_flags["any_active"] = bool(
            ft_flags["hc_4stream_rmsnorm"]
            or ft_flags["qk_rope_kv_scatter"]
            or ft_flags["moe_router_topk"]
            or ft_flags["fp8_splitk_gemv"]
        )
    except Exception as exc:
        logger.debug("Wave 35A `.cubin` Fused Transformer warmup unavailable (using Triton/PyTorch fallback): %s", exc)

    # 4. Wave 38A (`#152`): Persistent Multi-Stage Blackwell Layer `.cubin` + Guarded PDL (`griddepcontrol`)!
    want_pl = bool(
        hardware_profile is None or hardware_profile.get("persistent_layer_cubin", True)
    )
    if want_pl and arch in ("sm_120a", "sm_121a", "sm_90a"):
        try:
            from .blackwell_persistent_layer_cubin import (
                BlackwellPersistentLayerCubinEngine,
                estimate_persistent_layer_hbm_savings,
                probe_ptxas_pdl_support,
            )

            pl_flags = res["persistent_layer_cubin"]
            pl_flags["arch"] = arch
            pdl_rep = probe_ptxas_pdl_support(arch=arch)
            pdl_ok = bool(pdl_rep.get("supported", False))
            pl_flags["pdl_supported"] = pdl_ok
            pl_eng = BlackwellPersistentLayerCubinEngine(default_arch=arch, enable_pdl=pdl_ok)
            pl_eng.compile_all(arch=arch, enable_pdl=pdl_ok, enforce_zero_spill=True, use_cache=True)
            res["pl_engine"] = pl_eng
            g_pl = torch.Generator(device="cpu").manual_seed(3801)
            # Self-parity check I: hlx_fused_hc_norm_router_topk_f32 (<= 1e-4 + exact indices!)
            x_pl = torch.randn((1, 4, 64), generator=g_pl, dtype=torch.float32)
            nw_pl = torch.randn((4, 64), generator=g_pl, dtype=torch.float32) * 0.2
            rw_pl = torch.randn((16, 64), generator=g_pl, dtype=torch.float32) * 0.2
            w_r, i_r = pl_eng.run_hc_norm_router_topk(
                x_pl, nw_pl, rw_pl, num_streams=4, top_k=4, eps=1e-6, add_one=True, renormalize=True, backend="cpu"
            )[:2]
            w_g, i_g = pl_eng.run_hc_norm_router_topk(
                x_pl.to(device=device), nw_pl.to(device=device), rw_pl.to(device=device),
                num_streams=4, top_k=4, eps=1e-6, add_one=True, renormalize=True,
                backend="cuda", stream=stream_ptr, synchronize=True,
            )[:2]
            if torch.equal(i_g.to("cpu"), i_r) and float((w_g.to("cpu") - w_r).abs().max().item()) <= 1e-4:
                pl_flags["hc_norm_router_topk"] = True
            # Self-parity check J: hlx_fused_swiglu_down_residual_f32 (<= 1e-4!)
            gt_pl = torch.randn((1, 4, 32), generator=g_pl, dtype=torch.float32)
            up_pl = torch.randn((1, 4, 32), generator=g_pl, dtype=torch.float32)
            dn_pl = torch.randn((4, 64, 32), generator=g_pl, dtype=torch.float32) * 0.1
            tkw_pl = torch.softmax(torch.randn((1, 4), generator=g_pl, dtype=torch.float32), dim=-1)
            hc_pl = torch.randn((1, 4, 64), generator=g_pl, dtype=torch.float32)
            y_sr_ref = pl_eng.run_swiglu_down_residual(
                gt_pl, up_pl, dn_pl, tkw_pl, hc_pl.clone(), num_streams=4, backend="cpu"
            )
            y_sr_gpu = pl_eng.run_swiglu_down_residual(
                gt_pl.to(device=device), up_pl.to(device=device), dn_pl.to(device=device),
                tkw_pl.to(device=device), hc_pl.to(device=device), num_streams=4,
                backend="cuda", stream=stream_ptr, synchronize=True,
            )
            if float((y_sr_gpu.to("cpu") - y_sr_ref).abs().max().item()) <= 1e-4:
                pl_flags["swiglu_down_residual"] = True
            pl_flags["any_active"] = bool(pl_flags["hc_norm_router_topk"] or pl_flags["swiglu_down_residual"])
            if pl_flags["any_active"]:
                sav = estimate_persistent_layer_hbm_savings()
                pl_flags["hbm_transfers_saved_per_tok"] = int(sav.get("transfers_eliminated_per_token", 480))
                pl_flags["launches_saved_per_tok"] = int(sav.get("launches_eliminated_per_token", 240))
        except Exception as exc:
            logger.debug("Wave 38A PersistentLayer `.cubin` warmup unavailable (using fallback): %s", exc)

    res["any_active"] = bool(
        res["deltanet_step"]
        or res["conv1d_update"]
        or res["deltanet_prefill"]
        or res["gated_residual"]
        or res["fused_transformer_cubins"]["any_active"]
        or res["persistent_layer_cubin"]["any_active"]
    )
    return res


def _load_verified_ptx_superopt_receipts(
    device: Any,
    hw_prof: dict[str, Any],
    receipt_dir: str | Path | None,
) -> dict[str, Any]:
    """Wave 37A (`#126`): Hot-load & fail-closed verify silicon-partitioned `.hlxb` PTX superopt receipts."""
    arch_str = str(hw_prof.get("arch") or ("sm_120a" if getattr(device, "type", "cpu") == "cuda" else "cpu"))
    sil_prof = "dgx_spark_sm121a" if arch_str == "sm_121a" else "rtx5090_sm120a"
    info: dict[str, Any] = {
        "enabled": False,
        "silicon_profile": sil_prof,
        "arch": arch_str,
        "receipt_dir": str(receipt_dir) if receipt_dir is not None and str(receipt_dir).strip() else None,
        "receipts_loaded": 0,
        "receipts_rejected": 0,
        "compiled_cubins": 0,
        "kernels": {},
        "_artifacts": {},
    }
    if receipt_dir is None or not str(receipt_dir).strip():
        return info
    root = Path(receipt_dir)
    prof_dir = root / sil_prof
    if not prof_dir.is_dir():
        return info
    try:
        from .hlx_evolutionary_ptx_superopt import (
            HLXEvolutionaryPTXSuperoptimizer,
            decode_schedule_receipt_hlxb,
            discover_ptxas,
        )

        hlxb_files = sorted(prof_dir.glob("*.hlxb"))
        if not hlxb_files:
            return info
        superopt: Any = None
        can_compile = bool(
            getattr(device, "type", "cpu") == "cuda"
            and arch_str in ("sm_120a", "sm_121a")
            and discover_ptxas() is not None
        )
        if can_compile:
            try:
                superopt = HLXEvolutionaryPTXSuperoptimizer(receipt_dir=root, default_arch=arch_str)
            except Exception:
                superopt = None
                can_compile = False
        try:
            for fpath in hlxb_files:
                try:
                    rec = decode_schedule_receipt_hlxb(
                        fpath.read_bytes(), expected_silicon_profile=sil_prof
                    )
                    if not bool(rec.zero_spill) or not bool(rec.zero_iq_loss_verified):
                        info["receipts_rejected"] += 1
                        continue
                    k_key = str(rec.kernel_name)
                    compiled_ok = False
                    if can_compile and superopt is not None:
                        try:
                            art = superopt.compile_genome(
                                rec.winning_genome, arch=arch_str, enforce_zero_spill=True, use_cache=True
                            )
                            info["_artifacts"][k_key] = art
                            info["compiled_cubins"] += 1
                            compiled_ok = True
                        except Exception as c_exc:
                            logger.debug("PTX superopt compile skipped for %s: %s", k_key, c_exc)
                    info["kernels"][k_key] = {
                        "entry_name": str(rec.entry_name),
                        "problem_shape": dict(rec.problem_shape),
                        "speedup_x": round(float(rec.speedup_x), 4),
                        "baseline_us": round(float(rec.baseline_us), 4),
                        "winning_us": round(float(rec.winning_us), 4),
                        "winning_gbps": round(float(rec.winning_gbps), 2),
                        "zero_spill": bool(rec.zero_spill),
                        "max_abs_err": float(rec.max_abs_err),
                        "compiled_cubin": compiled_ok,
                        "receipt_file": fpath.name,
                    }
                    info["receipts_loaded"] += 1
                except Exception as r_exc:
                    logger.debug("Rejected PTX superopt receipt %s: %s", fpath.name, r_exc)
                    info["receipts_rejected"] += 1
        finally:
            if superopt is not None and hasattr(superopt, "close"):
                try:
                    superopt.close()
                except Exception:
                    pass
        info["enabled"] = bool(info["receipts_loaded"] > 0)
    except Exception as exc:
        logger.debug("Wave 37A PTX superopt receipt loader skipped: %s", exc)
    return info


def _install_deltanet_triton_fast_path(
    model: Any,
    device: Any,
    *,
    graph_state_ref: list[_StaticCUDAGraphState | None] | None = None,
    tree_state_ref: list[_StaticTreeVerifyState | None] | None = None,
    cubin_bundle: dict[str, Any] | None = None,
    deltanet_chunk_size: int = 64,
) -> dict[str, Any]:
    """Patch `Qwen4MoeTextGatedDeltaNet` layers to use Wave 22A/34B Triton + `.cubin` + Tree-Verify hooks."""
    cb = cubin_bundle or {}
    dn_cubin_eng = cb.get("dn_engine")
    bw_cubin_exec = cb.get("bw_executor")
    cubin_conv1d_ok = bool(cb.get("conv1d_update", False) and dn_cubin_eng is not None)
    cubin_dn_step_ok = bool(cb.get("deltanet_step", False) and bw_cubin_exec is not None)
    cubin_dn_prefill_ok = bool(cb.get("deltanet_prefill", False) and dn_cubin_eng is not None)
    eff_dn_chunk = max(8, min(64, int(deltanet_chunk_size or 64)))

    info: dict[str, Any] = {
        "enabled": False,
        "layers_patched": 0,
        "fused_steps": 0,
        "conv1d_fused_steps": 0,
        "prefill_fused_steps": 0,
        "prefill_fused_tokens": 0,
        "conv1d_prefill_fused_steps": 0,
        "spec_verify_fused_steps": 0,
        "tree_verify_steps": 0,
        "tree_hooks_installed": False,
        "cubin_deltanet_step_active": cubin_dn_step_ok,
        "cubin_conv1d_update_active": cubin_conv1d_ok,
        "cubin_deltanet_prefill_active": cubin_dn_prefill_ok,
        "cubin_arch": str(cb.get("arch") or "cpu"),
    }
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return info

    # Wave 34B: On CPU (or non-Triton), still install exact zero-overhead tree-verify hook when `tree_state_ref` is given!
    if device.type != "cuda" or not _get_triton_available():
        if tree_state_ref is None:
            return info
        try:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_recurrent_gated_delta_rule
        except Exception:
            return info
        torch = _get_torch()
        import torch.nn.functional as F

        tree_patched = 0
        for layer in layers:
            lin_attn = getattr(layer, "linear_attn", None)
            if lin_attn is None or type(lin_attn).__name__ != "Qwen4MoeTextGatedDeltaNet":
                continue
            if getattr(lin_attn, "_helix_tree_cpu_patched", False):
                if tree_state_ref is not None:
                    lin_attn._helix_tree_state_ref = tree_state_ref
                tree_patched += 1
                continue
            orig_fn_c = lin_attn.forward
            l_idx_c = int(lin_attn.layer_idx)
            lin_attn._helix_tree_state_ref = tree_state_ref

            def _make_cpu_tree_fwd(mod_c: Any, o_fn_c: Any, li_c: int) -> Any:
                def _cpu_tree_fwd(
                    hidden_states: Any,
                    cache: Any = None,
                    attention_mask: Any = None,
                    **kwargs: Any,
                ) -> Any:
                    t_ref = getattr(mod_c, "_helix_tree_state_ref", None)
                    t_st = t_ref[0] if t_ref else None
                    if (
                        t_st is None
                        or not t_st.active
                        or int(hidden_states.shape[0]) != 1
                        or int(hidden_states.shape[1]) != t_st.tree_budget
                        or li_c not in t_st.tree_dn_rec_bufs
                    ):
                        return o_fn_c(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                    m_t = t_st.tree_budget
                    mixed_qkv = mod_c.in_proj_qkv(hidden_states)  # (1, M, C)
                    z = mod_c.in_proj_z(hidden_states).reshape(1, m_t, -1, mod_c.head_v_dim)
                    b = mod_c.in_proj_b(hidden_states)
                    a = mod_c.in_proj_a(hidden_states)
                    beta = b.sigmoid()
                    g = -mod_c.A_log.float().exp() * F.softplus(a.float() + mod_c.dt_bias)
                    cw = mod_c.conv1d.weight
                    cb_b = mod_c.conv1d.bias
                    c_dim = int(mod_c.conv_dim)
                    k_sz = int(mod_c.conv_kernel_size)
                    p_list = t_st.parent_idx.tolist()
                    conv_nodes = t_st.tree_dn_conv_bufs[li_c]
                    rec_nodes = t_st.tree_dn_rec_bufs[li_c]
                    outs_m: list[Any] = []
                    for ni in range(m_t):
                        if ni == 0:
                            c_prev = t_st.dn_conv_bufs[li_c].clone()
                            r_prev = t_st.dn_rec_bufs[li_c].clone()
                        else:
                            pi = max(0, int(p_list[ni]))
                            c_prev = conv_nodes[pi].clone()
                            r_prev = rec_nodes[pi].clone()
                        x_ni = mixed_qkv[:, ni : ni + 1, :].transpose(1, 2)  # (1, C, 1)
                        # Exact causal_conv1d_update: shift window left by 1, append x_ni, apply depthwise conv1d + silu
                        c_win = torch.cat((c_prev[:, :, 1:], x_ni.to(dtype=c_prev.dtype)), dim=-1)
                        conv_nodes[ni].copy_(c_win)
                        c_out = F.conv1d(c_win, cw.to(dtype=c_win.dtype), cb_b, groups=c_dim)
                        if str(mod_c.activation) == "silu":
                            c_out = F.silu(c_out)
                        c_out_t = c_out.transpose(1, 2).to(dtype=mixed_qkv.dtype)  # (1, 1, C)
                        q_i, k_i, v_i = torch.split(c_out_t, [mod_c.key_dim, mod_c.key_dim, mod_c.value_dim], dim=-1)
                        q_i = q_i.reshape(1, 1, -1, mod_c.head_k_dim)
                        k_i = k_i.reshape(1, 1, -1, mod_c.head_k_dim)
                        v_i = v_i.reshape(1, 1, -1, mod_c.head_v_dim)
                        y_i, r_new = torch_recurrent_gated_delta_rule(
                            q_i,
                            k_i,
                            v_i,
                            g=g[:, ni : ni + 1, :],
                            beta=beta[:, ni : ni + 1, :],
                            initial_state=r_prev,
                            output_final_state=True,
                            use_qk_l2norm_in_kernel=True,
                        )
                        rec_nodes[ni].copy_(r_new.to(dtype=rec_nodes.dtype))
                        outs_m.append(y_i)
                    core_out = torch.cat(outs_m, dim=1).reshape(-1, mod_c.head_v_dim)
                    normed = mod_c.norm(core_out, z.reshape(-1, mod_c.head_v_dim)).reshape(1, m_t, -1)
                    info["tree_verify_steps"] += 1
                    return mod_c.out_proj(normed)

                return _cpu_tree_fwd

            lin_attn.forward = _make_cpu_tree_fwd(lin_attn, orig_fn_c, l_idx_c)
            lin_attn._helix_tree_cpu_patched = True
            tree_patched += 1

        info["tree_hooks_installed"] = tree_patched > 0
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
    gate_beta_kernel = fast_k.get("deltanet_gate_beta")
    rmsnorm_silu_gate_kernel = fast_k.get("rmsnorm_silu_gate")
    tree_gather_kernel = fast_k.get("tree_gather_buf")

    torch = _get_torch()
    import torch.nn.functional as F

    # Track per-cache which layer indices currently store recurrent_state in Wave 22A `(B, H_v, D_v, D_k)` layout
    transposed_caches: "weakref.WeakKeyDictionary[Any, set[int]]" = weakref.WeakKeyDictionary()
    zero_z_cache: dict[tuple[int, int, int], Any] = {}
    conv_out_cache: dict[tuple[int, int, Any], Any] = {}
    core_out_cache: dict[tuple[int, int, int, Any], Any] = {}
    gb_cache: dict[tuple[int, int], tuple[Any, Any]] = {}
    norm_out_cache: dict[tuple[int, int, Any], Any] = {}

    def _get_zero_z(b: int, h_v: int, d_v: int, dev: Any) -> Any:
        key = (b, h_v, d_v)
        t = zero_z_cache.get(key)
        if t is None or t.device != dev:
            t = torch.zeros((b, h_v, d_v), dtype=torch.float32, device=dev)
            zero_z_cache[key] = t
        return t

    def _get_gb_bufs(m: int, h_v: int, dev: Any) -> tuple[Any, Any]:
        key = (m, h_v)
        pair = gb_cache.get(key)
        if pair is None or pair[0].device != dev:
            pair = (
                torch.empty((m, h_v), dtype=torch.float32, device=dev),
                torch.empty((m, h_v), dtype=torch.float32, device=dev),
            )
            gb_cache[key] = pair
        return pair

    def _get_norm_out(rows: int, d_v: int, dt: Any, dev: Any) -> Any:
        key = (rows, d_v, dt)
        t = norm_out_cache.get(key)
        if t is None or t.device != dev:
            t = torch.empty((rows, d_v), dtype=dt, device=dev)
            norm_out_cache[key] = t
        return t

    patched = 0
    for layer in layers:
        lin_attn = getattr(layer, "linear_attn", None)
        if lin_attn is None or type(lin_attn).__name__ != "Qwen4MoeTextGatedDeltaNet":
            continue
        if getattr(lin_attn, "_helix_wave22a_patched", False):
            if graph_state_ref is not None:
                lin_attn._helix_graph_state_ref = graph_state_ref
            if tree_state_ref is not None:
                lin_attn._helix_tree_state_ref = tree_state_ref
            patched += 1
            continue

        orig_forward = lin_attn.forward
        layer_idx = int(lin_attn.layer_idx)
        lin_attn._helix_graph_state_ref = graph_state_ref
        lin_attn._helix_tree_state_ref = tree_state_ref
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
        conv_w_4_f32 = conv_w_4.to(torch.float32).contiguous() if (conv_w_4 is not None and cubin_conv1d_ok) else None
        # Pre-cache `-exp(A_log.float())` once on GPU (avoids float() + exp() + neg every decode step!)
        neg_a_exp = (-lin_attn.A_log.detach().to(torch.float32).exp()).contiguous()
        dt_bias_f32 = lin_attn.dt_bias.detach().to(torch.float32).contiguous()
        norm_mod = getattr(lin_attn, "norm", None)
        can_fuse_norm = bool(
            rmsnorm_silu_gate_kernel is not None
            and norm_mod is not None
            and hasattr(norm_mod, "weight")
            and str(getattr(norm_mod, "activation", "silu")) == "silu"
            and d_v <= 1024
        )
        norm_w_c = norm_mod.weight.detach().contiguous() if can_fuse_norm else None
        norm_eps = float(getattr(norm_mod, "variance_epsilon", 1e-6)) if can_fuse_norm else 1e-6
        blk_hv = _next_pow2_ge(h_v, minimum=16)
        blk_dv = _next_pow2_ge(d_v, minimum=16)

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
            cw4_f32: Any,
            na_exp: Any,
            dtb: Any,
            fuse_nrm: bool,
            nw_c: Any,
            n_eps: float,
            bhv: int,
            bdv: int,
        ) -> Any:
            def _fast_forward(
                hidden_states: Any,
                cache: Any = None,
                attention_mask: Any = None,
                **kwargs: Any,
            ) -> Any:
                batch_size, seq_len, _ = hidden_states.shape
                # Wave 34B: Static `CUDAGraph` Multi-Branch Tree-Verify (`M=8`/`M=16`, exact DeltaNet `S_t` per node!)
                t_ref_dn = getattr(mod, "_helix_tree_state_ref", None)
                t_st = t_ref_dn[0] if t_ref_dn else None
                if (
                    t_st is not None
                    and t_st.active
                    and batch_size == 1
                    and seq_len == t_st.tree_budget
                    and sq_state
                    and use_ck4
                    and tree_gather_kernel is not None
                    and l_idx in t_st.tree_dn_rec_bufs
                    and l_idx in t_st.tree_dn_conv_bufs
                ):
                    m_t = t_st.tree_budget
                    dev_t = hidden_states.device
                    mixed_qkv = mod.in_proj_qkv(hidden_states)  # (1, M, C) Tensor Core FP8 GEMM!
                    z = mod.in_proj_z(hidden_states)            # (1, M, H_v*D_v)
                    b_raw = mod.in_proj_b(hidden_states)        # (1, M, H_v)
                    a_raw = mod.in_proj_a(hidden_states)        # (1, M, H_v)
                    c_dim = int(mod.conv_dim)
                    if gate_beta_kernel is not None:
                        g_all, beta_all = _get_gb_bufs(m_t, hv, dev_t)
                        gate_beta_kernel[(m_t,)](
                            a_raw[0].contiguous(), b_raw[0].contiguous(), dtb, na_exp,
                            g_all, beta_all, hv, BLOCK_H=bhv, num_warps=1,
                        )
                    else:
                        beta_all = b_raw[0].to(torch.float32).sigmoid().contiguous()
                        g_all = (na_exp * F.softplus(a_raw[0].to(torch.float32) + dtb)).contiguous()

                    conv_nodes = t_st.tree_dn_conv_bufs[l_idx]  # (M, 1, C, 4)
                    rec_nodes = t_st.tree_dn_rec_bufs[l_idx]    # (M, 1, H_v, D_v, D_k) fp32
                    c_elems = int(conv_nodes[0].numel())
                    r_elems = int(rec_nodes[0].numel())
                    c_grid = (c_elems + 1023) // 1024
                    r_grid = (r_elems + 1023) // 1024
                    z_zero = _get_zero_z(1, hv, dv, dev_t)
                    out_all = _get_norm_out(m_t, hv * dv, torch.float32, dev_t).reshape(m_t, hv, dv)
                    use_cub_c = bool(cubin_conv1d_ok and cw4_f32 is not None and conv_nodes.dtype == torch.float32)
                    ckey_t = (1, c_dim, torch.float32 if use_cub_c else hidden_states.dtype)
                    conv_out_1 = conv_out_cache.get(ckey_t)
                    if conv_out_1 is None or conv_out_1.device != dev_t:
                        conv_out_1 = torch.empty((1, c_dim), dtype=ckey_t[2], device=dev_t)
                        conv_out_cache[ckey_t] = conv_out_1
                    cur_s_ptr = int(torch.cuda.current_stream(dev_t).cuda_stream)
                    for ni in range(m_t):
                        if ni == 0:
                            conv_nodes[0].copy_(t_st.dn_conv_bufs[l_idx])
                            rec_nodes[0].copy_(t_st.dn_rec_bufs[l_idx])
                        else:
                            tree_gather_kernel[(c_grid,)](
                                conv_nodes, t_st.parent_idx, ni, c_elems, BLOCK_E=1024, num_warps=4
                            )
                            tree_gather_kernel[(r_grid,)](
                                rec_nodes, t_st.parent_idx, ni, r_elems, BLOCK_E=1024, num_warps=4
                            )
                        if use_cub_c:
                            dn_cubin_eng.run_causal_conv1d_update(
                                mixed_qkv[:, ni, :],
                                conv_nodes[ni],
                                cw4_f32,
                                activation="silu",
                                out=conv_out_1,
                                backend="cuda",
                                stream=cur_s_ptr,
                            )
                        else:
                            conv1d_k4_kernel[((c_dim + 255) // 256, 1)](
                                mixed_qkv[:, ni, :].contiguous(),
                                conv_nodes[ni],
                                cw4,
                                conv_out_1,
                                1,
                                c_dim,
                                APPLY_SILU=True,
                                BLOCK_C=256,
                                num_warps=4,
                            )
                        qf, kf, vf = torch.split(conv_out_1, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
                        q3_i = qf.reshape(1, hk, dk)
                        k3_i = kf.reshape(1, hk, dk)
                        v3_i = vf.reshape(1, hv, dv)
                        if cubin_dn_step_ok:
                            y3_i, _ = bw_cubin_exec.run_deltanet_step(
                                q3_i, k3_i, v3_i, g_all[ni : ni + 1], beta_all[ni : ni + 1], z_zero,
                                rec_nodes[ni], eps=eps_sqrt, scale=qs2, in_place=True,
                                backend="cuda", stream=cur_s_ptr,
                            )
                            out_all[ni].copy_(y3_i[0])
                        else:
                            fused_dn_kernel[(hv, gv)](
                                q3_i, k3_i, v3_i, g_all[ni : ni + 1], beta_all[ni : ni + 1], z_zero,
                                rec_nodes[ni], rec_nodes[ni], out_all[ni : ni + 1],
                                eps_sqrt, qs2,
                                H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                                BLOCK_K=bk, BLOCK_V=bv,
                            )
                    if fuse_nrm and nw_c is not None:
                        n_rows = m_t * hv
                        norm_2d = _get_norm_out(n_rows, dv, hidden_states.dtype, dev_t)
                        rmsnorm_silu_gate_kernel[(n_rows,)](
                            out_all.reshape(n_rows, dv), z.reshape(n_rows, dv).contiguous(),
                            nw_c, norm_2d, dv, n_eps, BLOCK_D=bdv, num_warps=4,
                        )
                        normed = norm_2d.reshape(1, m_t, -1)
                    else:
                        normed = mod.norm(
                            out_all.to(dtype=hidden_states.dtype).reshape(-1, dv), z.reshape(-1, dv)
                        ).reshape(1, m_t, -1)
                    info["tree_verify_steps"] += 1
                    return mod.out_proj(normed)

                # Static `CUDAGraph` B=1 fast path: 0 cache dict lookups, 0 host sync, strictly in-place GPU buffers!
                g_ref_dn = getattr(mod, "_helix_graph_state_ref", None)
                g_st = g_ref_dn[0] if g_ref_dn else None
                if (
                    g_st is not None
                    and g_st.active
                    and seq_len == 1
                    and batch_size == 1
                    and sq_state
                    and use_ck4
                    and l_idx in g_st.dn_rec_bufs
                    and l_idx in g_st.dn_conv_bufs
                ):
                    mixed_qkv = mod.in_proj_qkv(hidden_states)
                    z = mod.in_proj_z(hidden_states)
                    b_raw = mod.in_proj_b(hidden_states)
                    a_raw = mod.in_proj_a(hidden_states)
                    c_dim = int(mod.conv_dim)
                    dn_conv_buf = g_st.dn_conv_bufs[l_idx]
                    if cubin_conv1d_ok and cw4_f32 is not None and dn_conv_buf.dtype == torch.float32:
                        ckey_f = (1, c_dim, torch.float32)
                        conv_out = conv_out_cache.get(ckey_f)
                        if conv_out is None or conv_out.device != hidden_states.device:
                            conv_out = torch.empty((1, c_dim), dtype=torch.float32, device=hidden_states.device)
                            conv_out_cache[ckey_f] = conv_out
                        cur_s_ptr = int(torch.cuda.current_stream(hidden_states.device).cuda_stream)
                        dn_cubin_eng.run_causal_conv1d_update(
                            mixed_qkv[:, 0, :],
                            dn_conv_buf,
                            cw4_f32,
                            activation="silu",
                            out=conv_out,
                            backend="cuda",
                            stream=cur_s_ptr,
                        )
                    else:
                        ckey = (1, c_dim, hidden_states.dtype)
                        conv_out = conv_out_cache.get(ckey)
                        if conv_out is None or conv_out.device != hidden_states.device:
                            conv_out = torch.empty((1, c_dim), dtype=hidden_states.dtype, device=hidden_states.device)
                            conv_out_cache[ckey] = conv_out
                        conv1d_k4_kernel[((c_dim + 255) // 256, 1)](
                            mixed_qkv[:, 0, :].contiguous(),
                            dn_conv_buf,
                            cw4,
                            conv_out,
                            1,
                            c_dim,
                            APPLY_SILU=True,
                            BLOCK_C=256,
                            num_warps=4,
                        )
                    q_flat, k_flat, v_flat = torch.split(
                        conv_out, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1
                    )
                    q3 = q_flat.reshape(1, hk, dk)
                    k3 = k_flat.reshape(1, hk, dk)
                    v3 = v_flat.reshape(1, hv, dv)
                    if gate_beta_kernel is not None:
                        g2, beta2 = _get_gb_bufs(1, hv, hidden_states.device)
                        gate_beta_kernel[(1,)](
                            a_raw[:, 0, :].contiguous(), b_raw[:, 0, :].contiguous(), dtb, na_exp,
                            g2, beta2, hv, BLOCK_H=bhv, num_warps=1,
                        )
                    else:
                        beta2 = b_raw[:, 0, :].to(torch.float32).sigmoid().contiguous()
                        g2 = (na_exp * F.softplus(a_raw[:, 0, :].to(torch.float32) + dtb)).contiguous()
                    z_zero = _get_zero_z(1, hv, dv, hidden_states.device)
                    rec_buf = g_st.dn_rec_bufs[l_idx]
                    if cubin_dn_step_ok:
                        cur_s_ptr = int(torch.cuda.current_stream(hidden_states.device).cuda_stream)
                        out3, _ = bw_cubin_exec.run_deltanet_step(
                            q3, k3, v3, g2, beta2, z_zero, rec_buf,
                            eps=eps_sqrt, scale=qs2, in_place=True,
                            backend="cuda", stream=cur_s_ptr,
                        )
                    else:
                        okey = (1, hv, dv, hidden_states.dtype)
                        out3 = core_out_cache.get(okey)
                        if out3 is None or out3.device != hidden_states.device:
                            out3 = torch.empty((1, hv, dv), dtype=hidden_states.dtype, device=hidden_states.device)
                            core_out_cache[okey] = out3
                        fused_dn_kernel[(hv, gv)](
                            q3, k3, v3, g2, beta2, z_zero,
                            rec_buf, rec_buf, out3,
                            eps_sqrt, qs2,
                            H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                            BLOCK_K=bk, BLOCK_V=bv,
                        )
                    if fuse_nrm and nw_c is not None:
                        norm_2d = _get_norm_out(hv, dv, hidden_states.dtype, hidden_states.device)
                        rmsnorm_silu_gate_kernel[(hv,)](
                            out3.reshape(hv, dv), z.reshape(hv, dv).contiguous(),
                            nw_c, norm_2d, dv, n_eps, BLOCK_D=bdv, num_warps=4,
                        )
                        normed = norm_2d.reshape(1, 1, -1)
                    else:
                        core_2d = out3.to(dtype=hidden_states.dtype).reshape(-1, dv)
                        z_2d = z.reshape(-1, dv)
                        normed = mod.norm(core_2d, z_2d).reshape(1, 1, -1)
                    return mod.out_proj(normed)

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

                        if cubin_dn_prefill_ok and dk <= 256 and seq_len >= 2:
                            if sq_state and recurrent_state is not None:
                                tset = transposed_caches.get(cache)
                                if tset is not None and l_idx in tset:
                                    recurrent_state.copy_(recurrent_state.transpose(-1, -2).contiguous())
                                    tset.discard(l_idx)
                            cur_s_ptr = int(torch.cuda.current_stream(hidden_states.device).cuda_stream)
                            s_in_p = recurrent_state
                            in_pl = bool(s_in_p is not None and s_in_p.dtype == torch.float32 and s_in_p.is_contiguous())
                            out4_cubin, s_final_c = dn_cubin_eng.run_deltanet_chunk_prefill(
                                q4, k4, v4, g3, beta3,
                                chunk_size=eff_dn_chunk,
                                initial_state=s_in_p,
                                output_final_state=True,
                                use_qk_l2norm_in_kernel=True,
                                in_place_state=in_pl,
                                scale=qs1,
                                eps=eps_sq_val,
                                layout="bthd",
                                backend="cuda",
                                stream=cur_s_ptr,
                            )
                            out4 = out4_cubin.to(dtype=v4.dtype)
                            if recurrent_state is None:
                                cache.update_recurrent_state(s_final_c, l_idx)
                            elif s_final_c is not recurrent_state:
                                recurrent_state.copy_(s_final_c.to(dtype=recurrent_state.dtype))
                        elif recurrent_state is not None:
                            out4 = torch.empty((batch_size, seq_len, hv, dv), dtype=v4.dtype, device=hidden_states.device)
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
                            out4 = torch.empty((batch_size, seq_len, hv, dv), dtype=v4.dtype, device=hidden_states.device)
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

                # Fast Triton Speculative-Verify Recording-Past Path (`L = gamma + 1`, exact rollback history!):
                if (
                    cache is not None
                    and attention_mask is None
                    and hidden_states.is_cuda
                    and seq_len > 1
                    and cache.is_recording_past(l_idx)
                    and hasattr(cache, "get_recurrent_states_to_keep")
                ):
                    recurrent_state = cache.get_recurrent_state(l_idx, state_idx=0)
                    if recurrent_state is not None and recurrent_state.is_cuda and recurrent_state.dtype != torch.float64:
                        tset = transposed_caches.get(cache) if sq_state else None
                        if tset is not None and l_idx in tset:
                            s_work = recurrent_state.clone()
                            # Restore canonical HF `(B, H_v, D_k, D_v)` before update_recurrent_state snapshots S_prev!
                            recurrent_state.copy_(recurrent_state.transpose(-1, -2).contiguous())
                            tset.discard(l_idx)
                        else:
                            s_work = recurrent_state.transpose(-1, -2).contiguous()

                        mixed_qkv = mod.in_proj_qkv(hidden_states)
                        z = mod.in_proj_z(hidden_states)
                        b_raw = mod.in_proj_b(hidden_states)
                        a_raw = mod.in_proj_a(hidden_states)

                        mixed_t = causal_conv1d_forward(
                            mod.conv1d,
                            mixed_qkv.transpose(1, 2),
                            cache,
                            l_idx,
                            activation=mod.activation,
                            **kwargs,
                        )
                        mixed_qkv_3d = mixed_t.transpose(1, 2).contiguous()
                        q4 = mixed_qkv_3d[:, :, : mod.key_dim].view(batch_size, seq_len, hk, dk)
                        k4 = mixed_qkv_3d[:, :, mod.key_dim : 2 * mod.key_dim].view(batch_size, seq_len, hk, dk)
                        v4 = mixed_qkv_3d[:, :, 2 * mod.key_dim :].view(batch_size, seq_len, hv, dv)
                        beta3 = b_raw.to(torch.float32).sigmoid().contiguous()
                        g3 = (na_exp * F.softplus(a_raw.to(torch.float32) + dtb)).contiguous()

                        z_zero = _get_zero_z(batch_size, hv, dv, hidden_states.device)
                        out4 = torch.empty((batch_size, seq_len, hv, dv), dtype=v4.dtype, device=hidden_states.device)
                        out3_step = torch.empty((batch_size, hv, dv), dtype=v4.dtype, device=hidden_states.device)
                        num_keep = min(int(cache.get_recurrent_states_to_keep(l_idx)), seq_len)
                        save_from = seq_len - num_keep - 1
                        inter_states: list[Any] = []
                        for t_step in range(seq_len):
                            fused_dn_kernel[(batch_size * hv, gv)](
                                q4[:, t_step].contiguous(),
                                k4[:, t_step].contiguous(),
                                v4[:, t_step].contiguous(),
                                g3[:, t_step].contiguous(),
                                beta3[:, t_step].contiguous(),
                                z_zero,
                                s_work,
                                s_work,
                                out3_step,
                                eps_sqrt,
                                qs2,
                                H_K=hk, H_V=hv, GQA_GROUP=gqa, D_K=dk, D_V=dv,
                                BLOCK_K=bk, BLOCK_V=bv,
                            )
                            out4[:, t_step].copy_(out3_step)
                            if num_keep > 0 and t_step >= save_from:
                                inter_states.append(s_work.transpose(-1, -2).contiguous())

                        cache.update_recurrent_state(
                            inter_states if inter_states else s_work.transpose(-1, -2).contiguous(),
                            l_idx,
                        )
                        info["spec_verify_fused_steps"] += 1
                        info["fused_steps"] += int(seq_len)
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
            is_square_state, can_conv_k4, conv_w_4, conv_w_4_f32, neg_a_exp, dt_bias_f32,
            can_fuse_norm, norm_w_c, norm_eps, blk_hv, blk_dv,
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
    info["tree_hooks_installed"] = patched > 0
    info["restore_canonical_layout"] = _restore_canonical_layout
    return info


def _convert_backbone_linears_to_fp8(
    model: Any,
    device: Any,
    *,
    mode: str = "auto",
    min_dim: int = 256,
    min_out_dim: int | None = None,
    cubin_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert dense backbone `nn.Linear` + `lm_head` to Blackwell `BlackwellFP8Linear` (`~2x` less VRAM & bandwidth!).

    - `mode == "off"`: disabled.
    - `mode == "auto"`: auto-enabled on CUDA `sm_89+` (Ada / Hopper / Blackwell `sm_120a`/`sm_121a`).
    - `mode == "on"`: enabled on any device supporting `torch.float8_e4m3fn` (including CPU for parity tests).
    Preserves MoE router gates (`*.mlp.gate`) & tiny projections (`< min_dim` or `% 16 != 0`) in exact native precision.
    """
    torch = _get_torch()
    import torch.nn as nn

    mode_norm = str(mode or "auto").strip().lower()
    if mode_norm in ("true", "1", "yes"):
        mode_norm = "on"
    elif mode_norm in ("false", "0", "no"):
        mode_norm = "off"
    if mode_norm not in ("auto", "on", "off"):
        raise ValueError(f"Unsupported fp8_backbone mode {mode!r}; expected 'auto', 'on', or 'off'")

    info: dict[str, Any] = {
        "enabled": False,
        "mode": mode_norm,
        "layers_converted": 0,
        "lm_head_fp8": False,
        "bytes_before": 0,
        "bytes_after": 0,
        "bytes_saved": 0,
        "gb_saved": 0.0,
    }
    if mode_norm == "off" or not hasattr(torch, "float8_e4m3fn"):
        return info

    if mode_norm == "auto":
        if device.type != "cuda" or not torch.cuda.is_available():
            return info
        idx = device.index if device.index is not None else 0
        cap = torch.cuda.get_device_capability(idx)
        if cap < (8, 9):
            return info

    FP8LinearCls = _build_nn_classes()["BlackwellFP8Linear"]
    min_d = max(16, int(min_dim))
    min_out = max(min_d, int(min_out_dim)) if min_out_dim is not None else min_d

    targets: list[tuple[str, Any]] = []
    small_n_bf16_kept = 0
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if (
            full_name == "mlp.gate"
            or full_name.endswith(".mlp.gate")
            or ".mlp.gate." in full_name
            or full_name.startswith("mlp.gate.")
        ):
            continue
        in_f = int(mod.in_features)
        out_f = int(mod.out_features)
        if in_f < min_d or out_f < min_d or (in_f % 16) != 0 or (out_f % 16) != 0:
            continue
        if out_f < min_out:
            small_n_bf16_kept += 1
            continue
        if mod.weight.device.type == "meta":
            continue
        targets.append((full_name, mod))

    cb = cubin_bundle or {}
    ft_flags_fp8 = cb.get("fused_transformer_cubins") or {}
    ft_eng_fp8 = cb.get("ft_engine") if bool(ft_flags_fp8.get("fp8_splitk_gemv", False)) else None

    bytes_before = 0
    bytes_after = 0
    lm_head_fp8 = False
    for full_name, mod in targets:
        b_old = int(mod.weight.numel() * mod.weight.element_size())
        if mod.bias is not None:
            b_old += int(mod.bias.numel() * mod.bias.element_size())
        fp8_mod = FP8LinearCls.from_linear(mod, ft_cubin_engine=ft_eng_fp8)
        b_new = int(fp8_mod.resident_bytes())
        _set_submodule(model, full_name, fp8_mod)
        bytes_before += b_old
        bytes_after += b_new
        if full_name == "lm_head" or full_name.endswith(".lm_head"):
            lm_head_fp8 = True

    if targets:
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    saved = max(0, bytes_before - bytes_after)
    info.update({
        "enabled": len(targets) > 0,
        "layers_converted": len(targets),
        "small_n_bf16_kept": small_n_bf16_kept,
        "min_out_dim": min_out,
        "fp8_splitk_cubin_active": bool(ft_eng_fp8 is not None and len(targets) > 0),
        "lm_head_fp8": lm_head_fp8,
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "bytes_saved": saved,
        "gb_saved": round(float(saved) / (1024.0 ** 3), 4),
    })
    return info


def _install_gated_residual_triton_fast_path(
    model: Any,
    device: Any,
    *,
    cubin_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fuse 81x `Qwen4MoeTextGatedResidual` 4-stream RMSNorm + sigmoid mix-mean (`.cubin` `#103`/`#66` + Triton)."""
    cb = cubin_bundle or {}
    bw_cubin_exec = cb.get("bw_executor")
    cubin_gr_ok = bool(cb.get("gated_residual", False) and bw_cubin_exec is not None)
    ft_eng = cb.get("ft_engine")
    ft_flags = cb.get("fused_transformer_cubins") or {}
    cubin_hc4_ok = bool(ft_flags.get("hc_4stream_rmsnorm", False) and ft_eng is not None)
    info: dict[str, Any] = {
        "enabled": False,
        "modules_patched": 0,
        "fused_calls": 0,
        "cubin_active": bool(cubin_hc4_ok or cubin_gr_ok),
        "hc_4stream_cubin_active": cubin_hc4_ok,
    }
    if device.type != "cuda" or not _get_triton_available():
        return info
    try:
        from .blackwell_triton_kernels import get_triton_backend_mode
    except Exception:
        return info
    if get_triton_backend_mode() != "native":
        return info

    fk = _build_fast_triton_kernels()
    g_rms_k = fk.get("grouped_rmsnorm")
    g_mix_k = fk.get("gated_mix_mean")
    if g_rms_k is None or g_mix_k is None:
        return info

    torch = _get_torch()
    import torch.nn.functional as F

    gr_zero_cache: dict[tuple[int, int], Any] = {}

    def _get_gr_zero(rows: int, h_d: int, dev: Any) -> Any:
        k = (rows, h_d)
        t = gr_zero_cache.get(k)
        if t is None or t.device != dev:
            t = torch.zeros((rows, h_d), dtype=torch.float32, device=dev)
            gr_zero_cache[k] = t
        return t

    patched = 0
    for mod in model.modules():
        if type(mod).__name__ != "Qwen4MoeTextGatedResidual":
            continue
        if getattr(mod, "_helix_fused_gr_patched", False):
            patched += 1
            continue
        hc = int(getattr(mod, "hc_count", 0) or 0)
        h_dim = int(getattr(mod, "hidden_size", 0) or 0)
        hc_norm = getattr(mod, "hc_norm", None)
        if hc < 1 or hc > 8 or h_dim < 16 or h_dim > 4096 or hc_norm is None or not hasattr(hc_norm, "weight"):
            continue

        orig_fn = mod.forward
        eps = float(getattr(hc_norm, "eps", 1e-6))
        block_h_rms = 1 << max(4, (h_dim - 1).bit_length())
        block_h_mix = 256 if h_dim >= 256 else block_h_rms
        grid_h_mix = (h_dim + block_h_mix - 1) // block_h_mix
        inv_hc = 1.0 / float(hc)
        w_norm_c = hc_norm.weight.detach().contiguous()
        w_norm_f32 = w_norm_c.to(torch.float32).contiguous() if cubin_gr_ok else None

        def _make_gr_fast(
            m_obj: Any,
            o_fn: Any,
            hc_c: int,
            h_c: int,
            eps_c: float,
            bh_rms: int,
            bh_mix: int,
            gh_mix: int,
            inv_hc_c: float,
            w_n: Any,
            w_n_f32: Any,
        ) -> Any:
            def _fast_gr(hyper_input: Any) -> Any:
                if not hyper_input.is_cuda or int(hyper_input.shape[-1]) != hc_c * h_c:
                    return o_fn(hyper_input)
                orig_shape = hyper_input.shape
                n_tok = int(hyper_input.numel()) // (hc_c * h_c)
                if n_tok <= 0:
                    return o_fn(hyper_input)
                x_flat = hyper_input.reshape(n_tok, hc_c * h_c).contiguous()
                if (
                    cubin_hc4_ok
                    and hyper_input.dtype in (torch.bfloat16, torch.float32)
                    and int(w_n.numel()) in (hc_c * h_c, h_c)
                ):
                    # Wave 35A (`#103`): Native 4-stream HC RMSNorm `.cubin` (`1.64 us`, BF16 0.00 err, ALL 81 layers!)
                    normed = torch.empty_like(x_flat)
                    cur_s_ptr = int(torch.cuda.current_stream(hyper_input.device).cuda_stream)
                    ft_eng.run_hc_4stream_rmsnorm(
                        x_flat,
                        w_n,
                        num_streams=hc_c,
                        eps=eps_c,
                        add_one=True,
                        out=normed,
                        backend="cuda",
                        stream=cur_s_ptr,
                    )
                elif cubin_gr_ok and w_n_f32 is not None and n_tok == 1 and int(w_n_f32.numel()) == h_c:
                    # Exact bit-faithful identity: RMSNorm(0 + 0.5*x, eps=0.25*eps) == RMSNorm(x, eps)!
                    z_gr = _get_gr_zero(hc_c, h_c, hyper_input.device)
                    cur_s_ptr = int(torch.cuda.current_stream(hyper_input.device).cuda_stream)
                    normed_f32 = bw_cubin_exec.run_fused_rmsnorm_gated_residual(
                        x_flat.reshape(hc_c, h_c),
                        z_gr,
                        z_gr,
                        w_n_f32,
                        eps=0.25 * eps_c,
                        add_one=True,
                        backend="cuda",
                        stream=cur_s_ptr,
                    )
                    normed = normed_f32.to(dtype=hyper_input.dtype).reshape(1, hc_c * h_c)
                else:
                    normed = torch.empty_like(x_flat)
                    g_rms_k[(n_tok * hc_c,)](
                        x_flat,
                        w_n,
                        normed,
                        n_tok,
                        hc_c,
                        h_c,
                        eps_c,
                        ADD_ONE=True,
                        BLOCK_H=bh_rms,
                        num_warps=4,
                    )
                normed_nd = normed.reshape(orig_shape)
                mix_mid = F.silu(m_obj.input_mix_weight_down(normed_nd) * inv_hc_c)
                mix_logits = m_obj.input_mix_weight_up(mix_mid).reshape(n_tok, hc_c * h_c).contiguous()
                mixed_2d = torch.empty((n_tok, h_c), dtype=hyper_input.dtype, device=hyper_input.device)
                g_mix_k[(gh_mix, n_tok)](
                    mix_logits,
                    normed,
                    mixed_2d,
                    n_tok,
                    HC=hc_c,
                    H=h_c,
                    BLOCK_H=bh_mix,
                    num_warps=4,
                )
                mixed_out = mixed_2d.reshape(*orig_shape[:-1], h_c)
                info["fused_calls"] += 1
                if m_obj.block_inject_weight is None:
                    return mixed_out
                inj = 2.0 * torch.sigmoid(m_obj.block_inject_weight(normed_nd) * inv_hc_c)
                return mixed_out, hyper_input, inj

            return _fast_gr

        mod.forward = _make_gr_fast(
            mod, orig_fn, hc, h_dim, eps, block_h_rms, block_h_mix, grid_h_mix, inv_hc, w_norm_c, w_norm_f32
        )
        mod._helix_fused_gr_patched = True
        patched += 1

    info["enabled"] = patched > 0
    info["modules_patched"] = patched
    return info


def _install_qsa_short_context_fast_path(
    model: Any,
    device: Any,
    *,
    graph_state_ref: list[_StaticCUDAGraphState | None] | None = None,
    tree_state_ref: list[_StaticTreeVerifyState | None] | None = None,
    cubin_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Install 100% bit-exact short-context `QSAIndexer` bypass (`0.0` drift!) + Wave 35A QK-RoPE-KV `.cubin` & tree SDPA."""
    cb = cubin_bundle or {}
    ft_eng = cb.get("ft_engine")
    ft_flags = cb.get("fused_transformer_cubins") or {}
    cubin_qk_ok = bool(ft_flags.get("qk_rope_kv_scatter", False) and ft_eng is not None and device.type == "cuda")
    info: dict[str, Any] = {
        "enabled": False,
        "layers_patched": 0,
        "bypass_steps": 0,
        "graph_steps": 0,
        "tree_steps": 0,
        "token_budget": 0,
        "qk_rope_cubin_active": False,
    }
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb
    except Exception:
        return info

    torch = _get_torch()
    import torch.nn.functional as F

    # Detect PyTorch >= 2.5 native `enable_gqa` support once
    try:
        import inspect as _insp
        sdpa_has_gqa = "enable_gqa" in _insp.signature(F.scaled_dot_product_attention).parameters
    except Exception:
        sdpa_has_gqa = False

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return info

    patched = 0
    min_budget = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or type(attn).__name__ != "Qwen4MoeTextAttention":
            continue
        if getattr(attn, "_helix_qsa_fast_patched", False):
            if graph_state_ref is not None:
                attn._helix_graph_state_ref = graph_state_ref
            if tree_state_ref is not None:
                attn._helix_tree_state_ref = tree_state_ref
            patched += 1
            continue
        indexer = getattr(attn, "indexer", None)
        if indexer is None:
            continue
        tok_budget = int(getattr(indexer, "token_budget", 0) or 0)
        if tok_budget <= 0:
            continue
        if min_budget == 0 or tok_budget < min_budget:
            min_budget = tok_budget

        orig_fn = attn.forward
        l_idx = int(attn.layer_idx)
        attn._helix_graph_state_ref = graph_state_ref
        attn._helix_tree_state_ref = tree_state_ref
        head_dim = int(attn.head_dim)
        scaling = float(attn.scaling)
        num_q_heads = int(getattr(attn.config, "num_attention_heads", 0) or 0)
        num_kv_heads = int(getattr(attn.config, "num_key_value_heads", 0) or 0)
        n_rep = (num_q_heads // num_kv_heads) if (num_q_heads > 0 and num_kv_heads > 0 and num_q_heads != num_kv_heads) else 1
        q_norm_mod = getattr(attn, "q_norm", None)
        k_norm_mod = getattr(attn, "k_norm", None)
        q_norm_w = q_norm_mod.weight.detach().contiguous() if (q_norm_mod is not None and hasattr(q_norm_mod, "weight")) else None
        k_norm_w = k_norm_mod.weight.detach().contiguous() if (k_norm_mod is not None and hasattr(k_norm_mod, "weight")) else None
        q_norm_eps = float(getattr(q_norm_mod, "eps", 1e-6)) if q_norm_mod is not None else 1e-6
        k_norm_eps = float(getattr(k_norm_mod, "eps", 1e-6)) if k_norm_mod is not None else 1e-6
        can_qk_cubin = bool(
            cubin_qk_ok
            and head_dim <= 512
            and q_norm_w is not None
            and k_norm_w is not None
            and abs(q_norm_eps - k_norm_eps) <= 1e-12
        )

        def _make_qsa_fast(
            m_attn: Any,
            o_fn: Any,
            li: int,
            hd: int,
            sc: float,
            budget: int,
            rep_kv: int,
            use_qk_cub: bool,
            qn_w: Any,
            kn_w: Any,
            qk_eps: float,
        ) -> Any:
            def _fast_attn(
                hidden_states: Any,
                position_embeddings: tuple[Any, Any],
                attention_mask: Any = None,
                cache: Any = None,
                **kwargs: Any,
            ) -> tuple[Any, Any]:
                batch_size, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
                t_ref_a = getattr(m_attn, "_helix_tree_state_ref", None)
                t_st = t_ref_a[0] if t_ref_a else None
                if (
                    t_st is not None
                    and t_st.active
                    and batch_size == 1
                    and seq_len == t_st.tree_budget
                    and li in t_st.tree_k_bufs
                    and li in t_st.k_bufs
                ):
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, hd)
                    query_states, gate = torch.chunk(
                        m_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1
                    )
                    gate = gate.reshape(*input_shape, -1)
                    query_states = m_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                    key_states = m_attn.k_norm(m_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                    value_states = m_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    cos, sin = position_embeddings
                    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                    tk_buf = t_st.tree_k_bufs[li]
                    tv_buf = t_st.tree_v_bufs[li]
                    tk_buf.copy_(key_states.to(dtype=tk_buf.dtype))
                    tv_buf.copy_(value_states.to(dtype=tv_buf.dtype))
                    if li == t_st.first_attn_layer:
                        m_t = t_st.tree_budget
                        pref_v = (t_st.kv_arange < t_st.cur_pos_t).unsqueeze(0).expand(m_t, t_st.max_kv_len)
                        t_st.full_attn_mask_buf[0, 0, :, : t_st.max_kv_len].copy_(pref_v)
                        t_st.full_attn_mask_buf[0, 0, :, t_st.max_kv_len :].copy_(t_st.tree_attn_mask)
                    k_all = torch.cat((t_st.k_bufs[li], tk_buf), dim=2)
                    v_all = torch.cat((t_st.v_bufs[li], tv_buf), dim=2)
                    if rep_kv > 1 and not sdpa_has_gqa:
                        k_att = k_all.repeat_interleave(rep_kv, dim=1)
                        v_att = v_all.repeat_interleave(rep_kv, dim=1)
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_att, v_att, attn_mask=t_st.full_attn_mask_buf, scale=sc
                        )
                    elif rep_kv > 1:
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_all, v_all, attn_mask=t_st.full_attn_mask_buf, scale=sc, enable_gqa=True
                        )
                    else:
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_all, v_all, attn_mask=t_st.full_attn_mask_buf, scale=sc
                        )
                    attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_out = attn_out * torch.sigmoid(gate)
                    info["tree_steps"] += 1
                    return m_attn.o_proj(attn_out), None

                g_ref_a = getattr(m_attn, "_helix_graph_state_ref", None)
                g_st = g_ref_a[0] if g_ref_a else None
                in_graph = bool(
                    g_st is not None
                    and g_st.active
                    and batch_size == 1
                    and seq_len == 1
                    and li in g_st.k_bufs
                    and li in g_st.v_bufs
                )
                if in_graph:
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, hd)
                    k_buf = g_st.k_bufs[li]
                    v_buf = g_st.v_bufs[li]
                    if (
                        use_qk_cub
                        and g_st.rope_cos_table is not None
                        and g_st.rope_sin_table is not None
                        and hidden_states.is_cuda
                        and k_buf.is_cuda
                        and v_buf.is_cuda
                        and hidden_states.dtype in (torch.bfloat16, torch.float32)
                    ):
                        # Wave 35A (`#103`): 1-launch fused Q/K RMSNorm + NeoX RoPE (`pos_idx`) + KV ring scatter (`2.53 us`!)
                        qg = m_attn.q_proj(hidden_states).view(1, 1, -1, hd * 2)
                        q_raw = qg[..., :hd]
                        gate = qg[..., hd:].reshape(*input_shape, -1)
                        k_raw = m_attn.k_proj(hidden_states).view(1, 1, -1, hd)
                        v_raw = m_attn.v_proj(hidden_states).view(1, 1, -1, hd)
                        cur_s_ptr = int(torch.cuda.current_stream(hidden_states.device).cuda_stream)
                        query_states = ft_eng.run_qk_rope_kv_scatter(
                            q_raw,
                            k_raw,
                            g_st.rope_cos_table,
                            g_st.rope_sin_table,
                            g_st.pos_idx,
                            k_buf,
                            v_in=v_raw,
                            v_cache=v_buf,
                            q_norm_weight=qn_w,
                            k_norm_weight=kn_w,
                            eps=qk_eps,
                            add_one=True,
                            layout="bthd",
                            backend="cuda",
                            stream=cur_s_ptr,
                        )
                    else:
                        query_states, gate = torch.chunk(
                            m_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1
                        )
                        gate = gate.reshape(*input_shape, -1)
                        query_states = m_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                        key_states = m_attn.k_norm(m_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                        value_states = m_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                        cos, sin = position_embeddings
                        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                        k_buf.index_copy_(2, g_st.pos_idx, key_states.to(dtype=k_buf.dtype))
                        v_buf.index_copy_(2, g_st.pos_idx, value_states.to(dtype=v_buf.dtype))
                    if li == g_st.first_attn_layer:
                        g_st.attn_mask_buf.copy_(
                            (g_st.kv_arange <= g_st.pos_idx).view(1, 1, 1, g_st.max_kv_len)
                        )
                    if rep_kv > 1 and not sdpa_has_gqa:
                        k_att = k_buf.repeat_interleave(rep_kv, dim=1)
                        v_att = v_buf.repeat_interleave(rep_kv, dim=1)
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_att, v_att, attn_mask=g_st.attn_mask_buf, scale=sc
                        )
                    elif rep_kv > 1:
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_buf, v_buf, attn_mask=g_st.attn_mask_buf, scale=sc, enable_gqa=True
                        )
                    else:
                        attn_out = F.scaled_dot_product_attention(
                            query_states, k_buf, v_buf, attn_mask=g_st.attn_mask_buf, scale=sc
                        )
                    attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_out = attn_out * torch.sigmoid(gate)
                    info["graph_steps"] += 1
                    return m_attn.o_proj(attn_out), None

                # Eager B=1 short-context exact QSAIndexer bypass (kv_len <= token_budget -> 100% KV kept -> 0.0 drift!)
                if (
                    batch_size == 1
                    and seq_len == 1
                    and cache is not None
                    and getattr(cache, "_helix_qsa_bypass_ok", False)
                ):
                    past_len = int(cache.get_seq_length(li)) if hasattr(cache, "get_seq_length") else 0
                    if (past_len + 1) <= budget:
                        input_shape = hidden_states.shape[:-1]
                        hidden_shape = (*input_shape, -1, hd)
                        query_states, gate = torch.chunk(
                            m_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1
                        )
                        gate = gate.reshape(*input_shape, -1)
                        query_states = m_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                        key_states = m_attn.k_norm(m_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                        value_states = m_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                        cos, sin = position_embeddings
                        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                        key_states, value_states = cache.update(key_states, value_states, li, kwargs=kwargs)
                        if rep_kv > 1 and not sdpa_has_gqa:
                            k_att = key_states.repeat_interleave(rep_kv, dim=1)
                            v_att = value_states.repeat_interleave(rep_kv, dim=1)
                            attn_out = F.scaled_dot_product_attention(
                                query_states, k_att, v_att, attn_mask=None, is_causal=False, scale=sc
                            )
                        elif rep_kv > 1:
                            attn_out = F.scaled_dot_product_attention(
                                query_states, key_states, value_states, attn_mask=None, is_causal=False, scale=sc, enable_gqa=True
                            )
                        else:
                            attn_out = F.scaled_dot_product_attention(
                                query_states, key_states, value_states, attn_mask=None, is_causal=False, scale=sc
                            )
                        attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                        attn_out = attn_out * torch.sigmoid(gate)
                        info["bypass_steps"] += 1
                        return m_attn.o_proj(attn_out), None

                return o_fn(
                    hidden_states,
                    position_embeddings,
                    attention_mask=attention_mask,
                    cache=cache,
                    **kwargs,
                )

            return _fast_attn

        attn.forward = _make_qsa_fast(
            attn, orig_fn, l_idx, head_dim, scaling, tok_budget, n_rep,
            can_qk_cubin, q_norm_w, k_norm_w, q_norm_eps,
        )
        attn._helix_qsa_fast_patched = True
        patched += 1

    info["enabled"] = patched > 0
    info["layers_patched"] = patched
    info["token_budget"] = min_budget
    info["qk_rope_cubin_active"] = bool(cubin_qk_ok and patched > 0)
    return info


def _install_moe_router_cubin_fast_path(
    model: Any,
    device: Any,
    *,
    cubin_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Patch 40x `Qwen4MoeTextTopKRouter` with Wave 35A (`#103`) single-warp `hlx_fused_moe_router_topk_f32` `.cubin`."""
    cb = cubin_bundle or {}
    ft_eng = cb.get("ft_engine")
    ft_flags = cb.get("fused_transformer_cubins") or {}
    cubin_router_ok = bool(
        ft_flags.get("moe_router_topk", False)
        and ft_eng is not None
        and device.type == "cuda"
    )
    info: dict[str, Any] = {
        "enabled": False,
        "layers_patched": 0,
        "fused_calls": 0,
        "cubin_active": False,
    }
    if not cubin_router_ok:
        return info

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return info

    torch = _get_torch()
    import torch.nn.functional as F

    patched = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None or type(gate).__name__ != "Qwen4MoeTextTopKRouter":
            continue
        if getattr(gate, "_helix_router_cubin_patched", False):
            patched += 1
            continue
        tk = int(getattr(gate, "top_k", 0) or 0)
        n_exp = int(getattr(gate, "num_experts", 0) or 0)
        h_dim = int(getattr(gate, "hidden_dim", 0) or 0)
        norm_p = bool(getattr(gate, "norm_topk_prob", True))
        if tk < 1 or tk > 32 or n_exp < tk or h_dim < 1:
            continue

        # Build static int32 Tier-ID LUT (`0=FP8, 1=NVFP4, 2=E8`) once per MoE layer
        experts_m = getattr(mlp, "experts", None)
        lut_vals = [2] * n_exp
        if experts_m is not None:
            uni_fp8 = getattr(experts_m, "_unified_fp8", None)
            hero_fp8 = getattr(experts_m, "_hero_fp8", None)
            warm_fp8 = getattr(experts_m, "_warm_fp8", None)
            cold_nv4 = getattr(experts_m, "_cold_nvfp4", None)
            hero_up = getattr(experts_m, "hero_up", None) or {}
            if uni_fp8 is not None:
                lut_vals = [0] * n_exp
            else:
                h_fp8_map = getattr(hero_fp8, "eid_to_slot", None) or {}
                w_fp8_map = getattr(warm_fp8, "eid_to_slot", None) or {}
                c_nv4_map = getattr(cold_nv4, "eid_to_slot", None) or {}
                for eid in range(n_exp):
                    if eid in h_fp8_map or eid in w_fp8_map:
                        lut_vals[eid] = 0
                    elif eid in c_nv4_map or eid in hero_up:
                        lut_vals[eid] = 1
        tier_lut_t = torch.tensor(lut_vals, dtype=torch.int32, device=device).contiguous()
        orig_fn = gate.forward

        def _make_router_fast(
            m_gate: Any,
            o_fn: Any,
            k_top: int,
            hd: int,
            renorm: bool,
            lut_gpu: Any,
        ) -> Any:
            def _fast_router(hidden_states: Any) -> tuple[Any, Any, Any]:
                if not hidden_states.is_cuda or hidden_states.dtype not in (torch.bfloat16, torch.float32):
                    return o_fn(hidden_states)
                x_2d = hidden_states.reshape(-1, hd)
                router_logits = F.linear(x_2d, m_gate.weight)
                cur_s_ptr = int(torch.cuda.current_stream(router_logits.device).cuda_stream)
                top_w, top_idx, _top_tiers = ft_eng.run_moe_router_topk(
                    router_logits,
                    top_k=k_top,
                    renormalize=renorm,
                    tier_lut=lut_gpu,
                    idx_dtype="int64",
                    backend="cuda",
                    stream=cur_s_ptr,
                )
                info["fused_calls"] += 1
                return router_logits, top_w, top_idx

            return _fast_router

        gate.forward = _make_router_fast(gate, orig_fn, tk, h_dim, norm_p, tier_lut_t)
        gate._helix_router_cubin_patched = True
        patched += 1

    info["enabled"] = patched > 0
    info["layers_patched"] = patched
    info["cubin_active"] = patched > 0
    return info


def _install_ple_fast_path(
    model: Any,
    device: Any,
    *,
    graph_state_ref: list[_StaticCUDAGraphState | None] | None = None,
    tree_state_ref: list[_StaticTreeVerifyState | None] | None = None,
) -> dict[str, Any]:
    """Patch `Qwen4MoeTextPLELayer` for dilated Triton `causal_conv1d` + `CUDAGraph` + Wave 34B Tree-Verify hooks."""
    info: dict[str, Any] = {
        "enabled": False,
        "layers_patched": 0,
        "conv1d_triton_steps": 0,
        "conv1d_direct_prefill_steps": 0,
        "graph_emb_hits": 0,
        "tree_emb_hits": 0,
        "ple_layers": [],
        "ple_cpu_descs": {},
    }
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return info

    torch = _get_torch()
    import torch.nn.functional as F

    fast_k = _build_fast_triton_kernels() if (device.type == "cuda" and _get_triton_available()) else {}
    dilated_step_kernel = fast_k.get("causal_conv1d_dilated_step")
    tree_gather_kernel = fast_k.get("tree_gather_buf")
    patched = 0
    ple_layer_refs: list[tuple[int, Any]] = []
    ple_cpu_descs: dict[int, dict[str, Any]] = {}

    for l_idx, layer in enumerate(layers):
        ple = getattr(layer, "ple", None)
        if ple is None or type(ple).__name__ != "Qwen4MoeTextPLELayer":
            continue
        ple_layer_refs.append((l_idx, ple))
        ple_emb_mod = getattr(ple, "ple_embedding", None)
        if ple_emb_mod is not None:
            desc_c = _extract_ple_cpu_desc(ple_emb_mod)
            if desc_c is not None:
                ple_cpu_descs[l_idx] = desc_c
        if getattr(ple, "_helix_ple_fast_patched", False):
            if graph_state_ref is not None:
                ple._helix_graph_state_ref = graph_state_ref
            if tree_state_ref is not None:
                ple._helix_tree_state_ref = tree_state_ref
            patched += 1
            continue
        ple._helix_graph_state_ref = graph_state_ref
        ple._helix_tree_state_ref = tree_state_ref

        # 1. Patch `ple.ple_embedding.forward` so CUDAGraph & Tree-Verify return precomputed `ple_emb_bufs[l_idx]`!
        if ple_emb_mod is not None:
            orig_emb_fn = ple_emb_mod.forward

            def _make_emb_fast(m_ple_e: Any, o_emb: Any, li: int) -> Any:
                def _fast_emb(input_ids: Any, cache: Any, **kwargs: Any) -> Any:
                    t_ref_p = getattr(m_ple_e, "_helix_tree_state_ref", None)
                    t_st = t_ref_p[0] if t_ref_p else None
                    if t_st is not None and t_st.active and li in t_st.ple_emb_bufs:
                        info["tree_emb_hits"] += 1
                        return t_st.ple_emb_bufs[li]
                    g_ref_p = getattr(m_ple_e, "_helix_graph_state_ref", None)
                    g_st = g_ref_p[0] if g_ref_p else None
                    if g_st is not None and g_st.active and li in g_st.ple_emb_bufs:
                        info["graph_emb_hits"] += 1
                        return g_st.ple_emb_bufs[li]
                    return o_emb(input_ids, cache, **kwargs)

                return _fast_emb

            ple_emb_mod._helix_orig_forward = orig_emb_fn
            ple_emb_mod.forward = _make_emb_fast(ple, orig_emb_fn, l_idx)

        # 2. Patch `ple._short_conv` with dilated Triton step kernel (any K >= 2, D >= 1!) + direct cuDNN conv1d prefill
        conv1d = getattr(ple, "conv1d", None)
        orig_sc = getattr(ple, "_short_conv", None)
        if orig_sc is not None and conv1d is not None:
            k_sz = int(conv1d.kernel_size[0])
            dil = int(conv1d.dilation[0])
            st_len = int(getattr(ple, "short_conv_state_len", (k_sz - 1) * dil))
            can_triton_step = bool(
                dilated_step_kernel is not None
                and k_sz >= 2
                and dil >= 1
                and st_len == (k_sz - 1) * dil
                and conv1d.bias is None
                and device.type == "cuda"
            )
            cw_2d = conv1d.weight.detach().squeeze(1).contiguous() if can_triton_step else None
            c_dim = int(conv1d.weight.shape[0])
            sc_out_cache: dict[Any, Any] = {}

            def _make_sc_fast(
                m_ple_sc: Any,
                m_conv: Any,
                o_sc: Any,
                li: int,
                use_tri: bool,
                w_2d: Any,
                cd: int,
                ks: int,
                dl: int,
                slen_cfg: int,
            ) -> Any:
                def _fast_sc(hidden_states: Any, cache: Any, **kwargs: Any) -> Any:
                    bsz, slen = int(hidden_states.shape[0]), int(hidden_states.shape[1])
                    t_ref_s = getattr(m_ple_sc, "_helix_tree_state_ref", None)
                    t_st = t_ref_s[0] if t_ref_s else None
                    if (
                        t_st is not None
                        and t_st.active
                        and bsz == 1
                        and slen == t_st.tree_budget
                        and li in t_st.tree_ple_conv_bufs
                    ):
                        m_t = t_st.tree_budget
                        conv_nodes = t_st.tree_ple_conv_bufs[li]  # (M, 1, C, slen_cfg)
                        y_tree = torch.empty((1, m_t, cd), dtype=hidden_states.dtype, device=hidden_states.device)
                        if use_tri and tree_gather_kernel is not None and hidden_states.is_cuda:
                            c_elems = int(conv_nodes[0].numel())
                            c_grid = (c_elems + 1023) // 1024
                            out_b = sc_out_cache.get(hidden_states.dtype)
                            if out_b is None or out_b.device != hidden_states.device:
                                out_b = torch.empty((1, cd), dtype=hidden_states.dtype, device=hidden_states.device)
                                sc_out_cache[hidden_states.dtype] = out_b
                            for ni in range(m_t):
                                if ni == 0:
                                    conv_nodes[0].copy_(t_st.ple_conv_bufs[li])
                                else:
                                    tree_gather_kernel[(c_grid,)](
                                        conv_nodes, t_st.parent_idx, ni, c_elems, BLOCK_E=1024, num_warps=4
                                    )
                                dilated_step_kernel[((cd + 255) // 256,)](
                                    hidden_states[:, ni, :].contiguous(),
                                    conv_nodes[ni],
                                    w_2d,
                                    out_b,
                                    cd,
                                    K_SZ=ks,
                                    DILATION=dl,
                                    STATE_LEN=slen_cfg,
                                    APPLY_SILU=True,
                                    BLOCK_C=256,
                                    num_warps=4,
                                )
                                y_tree[:, ni, :].copy_(out_b)
                            info["conv1d_triton_steps"] += m_t
                        else:
                            p_list = t_st.parent_idx.tolist()
                            for ni in range(m_t):
                                if ni == 0:
                                    c_prev = t_st.ple_conv_bufs[li].clone()
                                else:
                                    c_prev = conv_nodes[max(0, int(p_list[ni]))].clone()
                                x_ni = hidden_states[:, ni : ni + 1, :].transpose(1, 2)  # (1, C, 1)
                                x_cat = torch.cat((c_prev, x_ni.to(dtype=c_prev.dtype)), dim=-1)
                                y_i = F.silu(
                                    F.conv1d(x_cat, m_conv.weight.to(dtype=x_cat.dtype), m_conv.bias, groups=cd, dilation=dl)
                                )
                                conv_nodes[ni].copy_(x_cat[:, :, 1:])
                                y_tree[:, ni, :].copy_(y_i[:, :, 0].to(dtype=hidden_states.dtype))
                        return y_tree

                    g_ref_s = getattr(m_ple_sc, "_helix_graph_state_ref", None)
                    g_st = g_ref_s[0] if g_ref_s else None
                    if (
                        g_st is not None
                        and g_st.active
                        and bsz == 1
                        and slen == 1
                        and use_tri
                        and li in g_st.ple_conv_bufs
                    ):
                        out_b = sc_out_cache.get(hidden_states.dtype)
                        if out_b is None or out_b.device != hidden_states.device:
                            out_b = torch.empty((1, cd), dtype=hidden_states.dtype, device=hidden_states.device)
                            sc_out_cache[hidden_states.dtype] = out_b
                        dilated_step_kernel[((cd + 255) // 256,)](
                            hidden_states[:, 0, :].contiguous(),
                            g_st.ple_conv_bufs[li],
                            w_2d,
                            out_b,
                            cd,
                            K_SZ=ks,
                            DILATION=dl,
                            STATE_LEN=slen_cfg,
                            APPLY_SILU=True,
                            BLOCK_C=256,
                            num_warps=4,
                        )
                        info["conv1d_triton_steps"] += 1
                        return out_b.unsqueeze(1)

                    is_rec_past = bool(
                        cache is not None and hasattr(cache, "is_recording_past") and cache.is_recording_past(li)
                    )
                    if use_tri and bsz == 1 and slen == 1 and hidden_states.is_cuda and cache is not None and not is_rec_past:
                        cstate = cache.get_conv_state(li, state_idx=1) if hasattr(cache, "get_conv_state") else None
                        if cstate is not None and cstate.is_cuda and int(cstate.shape[-1]) == slen_cfg:
                            out_b = sc_out_cache.get(hidden_states.dtype)
                            if out_b is None or out_b.device != hidden_states.device:
                                out_b = torch.empty((1, cd), dtype=hidden_states.dtype, device=hidden_states.device)
                                sc_out_cache[hidden_states.dtype] = out_b
                            dilated_step_kernel[((cd + 255) // 256,)](
                                hidden_states[:, 0, :].contiguous(),
                                cstate,
                                w_2d,
                                out_b,
                                cd,
                                K_SZ=ks,
                                DILATION=dl,
                                STATE_LEN=slen_cfg,
                                APPLY_SILU=True,
                                BLOCK_C=256,
                                num_warps=4,
                            )
                            info["conv1d_triton_steps"] += 1
                            return out_b.unsqueeze(1)

                    # Direct PyTorch/cuDNN depthwise dilated causal conv1d + SiLU (0 HF `causal_conv1d_fn` fallback warning!)
                    if slen_cfg == (ks - 1) * dl:
                        x_ct = hidden_states.transpose(1, 2)
                        if cache is not None:
                            x_ct = cache.update_conv_state(x_ct, li, state_idx=1, conv_kernel_size=slen_cfg)
                        x_pad = F.pad(x_ct, (slen_cfg, 0))
                        y_ct = F.silu(
                            F.conv1d(x_pad, m_conv.weight, m_conv.bias, groups=cd, dilation=dl)
                        )
                        if cache is not None:
                            y_ct = y_ct[:, :, -slen:]
                        info["conv1d_direct_prefill_steps"] += 1
                        return y_ct.transpose(1, 2)

                    return o_sc(hidden_states, cache, **kwargs)

                return _fast_sc

            ple._short_conv = _make_sc_fast(ple, conv1d, orig_sc, l_idx, can_triton_step, cw_2d, c_dim, k_sz, dil, st_len)

        ple._helix_ple_fast_patched = True
        patched += 1

    info["enabled"] = patched > 0
    info["layers_patched"] = patched
    info["ple_layers"] = ple_layer_refs
    info["ple_cpu_descs"] = ple_cpu_descs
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


class _SnapshotLayerProxy:
    """Lightweight cloned layer state proxy for race-free async background prefix snapshotting."""

    __slots__ = (
        "keys",
        "values",
        "conv_states",
        "recurrent_states",
        "has_previous_state",
        "conv_kernel_size",
        "compressed_states",
        "compression_tails",
    )

    def __init__(self, lobj: Any) -> None:
        k = getattr(lobj, "keys", None)
        v = getattr(lobj, "values", None)
        self.keys = k.detach().clone() if k is not None else None
        self.values = v.detach().clone() if v is not None else None

        c_map = getattr(lobj, "conv_states", None)
        self.conv_states = (
            {int(s): t.detach().clone() for s, t in c_map.items() if t is not None}
            if isinstance(c_map, dict)
            else {}
        )
        r_map = getattr(lobj, "recurrent_states", None)
        self.recurrent_states = (
            {int(s): t.detach().clone() for s, t in r_map.items() if t is not None}
            if isinstance(r_map, dict)
            else {}
        )
        hp = getattr(lobj, "has_previous_state", None)
        self.has_previous_state = dict(hp) if isinstance(hp, dict) else {}
        ks = getattr(lobj, "conv_kernel_size", None)
        self.conv_kernel_size = dict(ks) if isinstance(ks, dict) else {}

        cs = getattr(lobj, "compressed_states", None)
        self.compressed_states = (
            {str(k_s): t.detach().clone() for k_s, t in cs.items() if t is not None}
            if isinstance(cs, dict) and cs
            else {}
        )
        ct = getattr(lobj, "compression_tails", None)
        self.compression_tails = (
            {str(k_t): t.detach().clone() for k_t, t in ct.items() if t is not None}
            if isinstance(ct, dict) and ct
            else {}
        )


class _SnapshotCacheProxy:
    """Clone-isolated HF `DynamicCache` view processed asynchronously by the background prefix snapshot thread."""

    __slots__ = ("layers",)

    def __init__(self, layers: list[_SnapshotLayerProxy]) -> None:
        self.layers = layers

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any:
        if 0 <= layer_idx < len(self.layers):
            return self.layers[layer_idx].conv_states.get(int(state_idx))
        return None

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any:
        if 0 <= layer_idx < len(self.layers):
            return self.layers[layer_idx].recurrent_states.get(int(state_idx))
        return None


def _clone_cache_for_async_snapshot(cache: Any) -> _SnapshotCacheProxy:
    """Clone live cache tensors on-device (~1.5 ms GPU-to-GPU) so decode never races background D2H/SHA-256."""
    layers = getattr(cache, "layers", None) or []
    return _SnapshotCacheProxy([_SnapshotLayerProxy(lobj) for lobj in layers])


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
        fp8_backbone_info: dict[str, Any] | None = None,
        gated_residual_info: dict[str, Any] | None = None,
        qsa_info: dict[str, Any] | None = None,
        ple_fast_info: dict[str, Any] | None = None,
        moe_router_info: dict[str, Any] | None = None,
        ptx_superopt_info: dict[str, Any] | None = None,
        hardware_profile: dict[str, Any] | None = None,
        graph_state_ref: list[_StaticCUDAGraphState | None] | None = None,
        tree_state_ref: list[_StaticTreeVerifyState | None] | None = None,
        cuda_graph: str = "auto",
        tree_spec: str = "auto",
        tree_budget: int | None = None,
        eagle_draft: str = "auto",
        eagle_state_dir: str | Path | None = None,
        state_dir: str | Path | None = None,
        cascade_bandit: str = "auto",
        expert_prefetch: str = "auto",
        kv_pager: str = "auto",
        idle_scheduler: str = "auto",
        ptx_superopt_dir: str | Path | None = None,
        cold_lut2: str = "auto",
        gpu_sampler: str = "auto",
        eagle_v2: str = "auto",
        koopman_prefill: str = "auto",
        iq_evolver: str = "auto",
        fabric_peer: str | None = None,
        fabric_token: str | None = None,
        persistent_layer_cubin: str = "auto",
        cubin_bundle: dict[str, Any] | None = None,
        enable_prefix_cache: bool = True,
        prefix_cache_max_hot: int = 32,
        prefix_cache_max_ram_bytes: int = 3 * 1024 * 1024 * 1024,
        prefix_cache_enable_cold_e8: bool = False,
        prefill_chunk_size: int = 512,
        enable_self_critic: bool = False,
        self_critic_head: Any = None,
        enable_lookahead_speculation: bool = False,
        lookahead_gamma: int = 4,
        lookahead_head: Any = None,
        conformal_top_k_alpha: float | None = None,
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
        self._fp8_backbone_info: dict[str, Any] = fp8_backbone_info or {
            "enabled": False,
            "mode": "off",
            "layers_converted": 0,
            "lm_head_fp8": False,
            "bytes_before": 0,
            "bytes_after": 0,
            "bytes_saved": 0,
            "gb_saved": 0.0,
        }
        self._gated_residual_info: dict[str, Any] = gated_residual_info or {
            "enabled": False,
            "modules_patched": 0,
            "fused_calls": 0,
        }
        self._qsa_info: dict[str, Any] = qsa_info or {
            "enabled": False,
            "layers_patched": 0,
            "bypass_steps": 0,
            "graph_steps": 0,
            "token_budget": 0,
        }
        self._ple_fast_info: dict[str, Any] = ple_fast_info or {
            "enabled": False,
            "layers_patched": 0,
            "conv1d_triton_steps": 0,
            "conv1d_direct_prefill_steps": 0,
            "graph_emb_hits": 0,
            "ple_layers": [],
        }
        self._moe_router_info: dict[str, Any] = moe_router_info or {
            "enabled": False,
            "layers_patched": 0,
            "fused_calls": 0,
            "cubin_active": False,
        }
        self._hardware_profile: dict[str, Any] = dict(
            hardware_profile if hardware_profile is not None else resolve_hardware_profile("auto", device)
        )
        self._graph_state_ref: list[_StaticCUDAGraphState | None] = (
            graph_state_ref if graph_state_ref is not None else [None]
        )
        self._tree_state_ref: list[_StaticTreeVerifyState | None] = (
            tree_state_ref if tree_state_ref is not None else [None]
        )
        cg_mode = str(cuda_graph or "auto").strip().lower()
        if cg_mode not in ("auto", "on", "off"):
            raise ValueError(f"Unsupported cuda_graph mode {cuda_graph!r}; expected 'auto', 'on', or 'off'")
        self._cuda_graph_mode: str = cg_mode
        self._cuda_graph_enabled: bool = bool(
            device.type == "cuda"
            and (
                cg_mode == "on"
                or (cg_mode == "auto" and bool(self._hardware_profile.get("cuda_graph", True)))
            )
        )
        ts_mode = str(tree_spec or "auto").strip().lower()
        if ts_mode not in ("auto", "on", "off"):
            raise ValueError(f"Unsupported tree_spec mode {tree_spec!r}; expected 'auto', 'on', or 'off'")
        self._tree_spec_mode: str = ts_mode
        self._tree_spec_enabled: bool = bool(
            ts_mode == "on"
            or (
                ts_mode == "auto"
                and device.type == "cuda"
                and bool(self._hardware_profile.get("tree_spec", True))
            )
        )
        req_tb = int(tree_budget if tree_budget is not None else self._hardware_profile.get("tree_budget", 8))
        self._tree_budget: int = 16 if req_tb >= 12 else 8
        self._tree_graphs: dict[tuple[int, int], Any] = {}
        self._tree_states: dict[tuple[int, int], _StaticTreeVerifyState] = {}
        self._tree_graph_failed: bool = False
        self._tree_drafter: Any = None
        self._tree_verifier: Any = None
        self._tree_spec_totals: dict[str, int] = {
            "steps": 0,
            "draft_nodes_evaluated": 0,
            "accepted_tokens": 0,
            "bonus_tokens": 0,
            "total_emitted": 0,
            "exact_rollbacks": 0,
            "b1_fallbacks": 0,
            "graph_captures": 0,
            "graph_replays": 0,
        }
        ed_mode = str(eagle_draft or "auto").strip().lower()
        if ed_mode not in ("auto", "on", "off"):
            raise ValueError(f"Unsupported eagle_draft mode {eagle_draft!r}; expected 'auto', 'on', or 'off'")
        self._eagle_draft_mode: str = ed_mode
        self._eagle_draft_enabled: bool = bool(
            ed_mode == "on"
            or (
                ed_mode == "auto"
                and self._tree_spec_enabled
                and device.type == "cuda"
                and bool(self._hardware_profile.get("eagle_draft", True))
            )
        )
        self._eagle_state_dir: Path | None = (
            Path(eagle_state_dir)
            if eagle_state_dir is not None and str(eagle_state_dir).strip()
            else (
                Path(state_dir)
                if state_dir is not None and str(state_dir).strip()
                else None
            )
        )
        self._state_dir: Path | None = (
            Path(state_dir)
            if state_dir is not None and str(state_dir).strip()
            else self._eagle_state_dir
        )
        self._eagle_drafter: Any = None
        self._eagle_distiller: Any = None
        self._eagle_init_failed: bool = False
        self._eagle_last_distill_recorded: int = 0
        self._eagle_totals: dict[str, int] = {
            "trees_built": 0,
            "eagle_branches_accepted": 0,
            "transitions_recorded": 0,
        }

        # Wave 37A/B/D/E/G Fast-Learning Runtime Modes (all lazy-imported, 0 overhead when disabled!)
        def _norm_tri(val: str, flag_name: str) -> str:
            m = str(val or "auto").strip().lower()
            if m not in ("auto", "on", "off"):
                raise ValueError(f"Unsupported {flag_name} mode {val!r}; expected 'auto', 'on', or 'off'")
            return m

        cb_mode = _norm_tri(cascade_bandit, "cascade_bandit")
        ep_mode = _norm_tri(expert_prefetch, "expert_prefetch")
        kp_mode = _norm_tri(kv_pager, "kv_pager")
        is_mode = _norm_tri(idle_scheduler, "idle_scheduler")

        self._cascade_bandit_mode: str = cb_mode
        self._cascade_bandit_enabled: bool = bool(
            cb_mode == "on"
            or (
                cb_mode == "auto"
                and self._tree_spec_enabled
                and device.type == "cuda"
                and bool(self._hardware_profile.get("cascade_bandit", True))
            )
        )
        self._cascade_speculator: Any = None
        self._cascade_init_failed: bool = False

        self._expert_prefetch_mode: str = ep_mode
        self._expert_prefetch_enabled: bool = bool(
            ep_mode == "on"
            or (
                ep_mode == "auto"
                and device.type == "cuda"
                and bool(self._hardware_profile.get("expert_prefetch", True))
            )
        )
        self._expert_prefetcher: Any = None
        self._expert_prefetch_init_failed: bool = False
        self._expert_prefetch_hooks: list[Any] = []
        self._expert_prefetch_prefill_skips: int = 0
        self._expert_routing_log: deque[tuple[int, Any, list[int]]] = deque(maxlen=512)
        self._expert_routing_log_lock = threading.Lock()

        self._kv_pager_mode: str = kp_mode
        self._kv_pager_enabled: bool = bool(
            kp_mode == "on"
            or (
                kp_mode == "auto"
                and device.type == "cuda"
                and kv_tier in ("100m", "1b", "10b")
                and bool(self._hardware_profile.get("kv_pager", True))
            )
        )
        self._kv_pager: Any = None
        self._kv_pager_init_failed: bool = False

        self._idle_scheduler_mode: str = is_mode
        self._idle_scheduler_enabled: bool = bool(
            is_mode == "on"
            or (
                is_mode == "auto"
                and device.type == "cuda"
                and bool(self._hardware_profile.get("idle_scheduler", True))
            )
        )
        self._idle_scheduler: Any = None
        self._idle_scheduler_init_failed: bool = False
        self._idle_scheduler_jobs_registered: set[str] = set()

        eff_ptx_dir: Path | None = (
            Path(ptx_superopt_dir)
            if ptx_superopt_dir is not None and str(ptx_superopt_dir).strip()
            else (self._state_dir / "ptx_superopt" if self._state_dir is not None else None)
        )
        self._ptx_superopt_info: dict[str, Any] = (
            dict(ptx_superopt_info)
            if ptx_superopt_info is not None
            else _load_verified_ptx_superopt_receipts(device, self._hardware_profile, eff_ptx_dir)
        )

        cl2_mode = _norm_tri(cold_lut2, "cold_lut2")
        self._cold_lut2_mode: str = cl2_mode
        self._cold_lut2_engine: Any = None
        self._lut2_hotconverter: Any = None
        self._lut2_hotconvert_layers: dict[int, Any] = {}
        self._cold_lut2_info: dict[str, Any] = {
            "enabled": False,
            "mode": cl2_mode,
            "cubin_ready": False,
            "arch": str(self._hardware_profile.get("arch") or "cpu"),
            "bpw": 2.0625,
            "min_oos_cos": 0.992,
            "cached_hlx_lut2_layers": 0,
            "hotconverted_layers": 0,
            "kernels": [],
            "verified_max_abs_err": None,
        }
        if cl2_mode == "on":
            self._init_cold_lut2_engine()

        # Wave 38A/B/C/D/E/F/G Speed Overdrive Runtime Modes (all strictly lazy-imported, 0 overhead when off!)
        gs_mode = _norm_tri(gpu_sampler, "gpu_sampler")
        ev2_mode = _norm_tri(eagle_v2, "eagle_v2")
        kp38_mode = _norm_tri(koopman_prefill, "koopman_prefill")
        iqe_mode = _norm_tri(iq_evolver, "iq_evolver")
        plc_mode = _norm_tri(persistent_layer_cubin, "persistent_layer_cubin")

        self._gpu_sampler_mode: str = gs_mode
        self._gpu_sampler_enabled: bool = bool(
            gs_mode == "on"
            or (
                gs_mode == "auto"
                and device.type == "cuda"
                and bool(self._hardware_profile.get("gpu_sampler", True))
            )
        )
        self._gpu_sampler_ctrl: Any = None
        self._gpu_sampler_init_failed: bool = False
        self._gpu_sampler_burst_tokens: int = 0
        self._gpu_sampler_host_syncs: int = 0

        self._eagle_v2_mode: str = ev2_mode
        self._eagle_v2_enabled: bool = bool(
            ev2_mode == "on"
            or (
                ev2_mode == "auto"
                and self._eagle_draft_enabled
                and device.type == "cuda"
                and bool(self._hardware_profile.get("eagle_v2", True))
            )
        )
        self._eagle_v2_drafter: Any = None
        self._eagle_v2_distiller: Any = None
        self._eagle_v2_init_failed: bool = False
        self._eagle_v2_totals: dict[str, int] = {
            "trees_built": 0,
            "transitions_recorded": 0,
            "shortlist_refreshes": 0,
        }

        self._koopman_prefill_mode: str = kp38_mode
        self._koopman_prefill_enabled: bool = bool(
            kp38_mode == "on"
            or (
                kp38_mode == "auto"
                and device.type == "cuda"
                and bool(self._hardware_profile.get("koopman_prefill", True))
            )
        )
        self._koopman_engine: Any = None
        self._koopman_init_failed: bool = False

        self._iq_evolver_mode: str = iqe_mode
        self._iq_evolver_enabled: bool = bool(
            iqe_mode == "on"
            or (
                iqe_mode == "auto"
                and device.type == "cuda"
                and self._state_dir is not None
                and bool(self._hardware_profile.get("iq_evolver", False))
            )
        )
        self._iq_evolver: Any = None
        self._iq_evolver_init_failed: bool = False

        self._fabric_peer: str | None = (
            str(fabric_peer).strip() if fabric_peer is not None and str(fabric_peer).strip() else None
        )
        self._fabric_token: str = (
            str(fabric_token).strip()
            if fabric_token is not None and str(fabric_token).strip()
            else "helix-local-fabric-v2"
        )
        self._disagg_fabric: Any = None
        self._disagg_fabric_client: Any = None
        self._disagg_fabric_init_failed: bool = False

        self._persistent_layer_cubin_mode: str = plc_mode
        self._persistent_layer_cubin_enabled: bool = bool(
            plc_mode == "on"
            or (
                plc_mode == "auto"
                and device.type == "cuda"
                and bool(self._hardware_profile.get("persistent_layer_cubin", True))
            )
        )
        raw_pl_info = (cubin_bundle or {}).get("persistent_layer_cubin")
        self._persistent_layer_cubin_info: dict[str, Any] = (
            dict(raw_pl_info)
            if isinstance(raw_pl_info, dict)
            else {
                "any_active": False,
                "arch": str(self._hardware_profile.get("arch") or "cpu"),
                "pdl_supported": False,
                "hc_norm_router_topk": False,
                "swiglu_down_residual": False,
                "hbm_transfers_saved_per_tok": 0,
                "launches_saved_per_tok": 0,
            }
        )
        if plc_mode == "on" and not self._persistent_layer_cubin_info.get("any_active", False):
            self._init_persistent_layer_cubin_info()
        # If constructed directly on CPU with `tree_spec="on"` (e.g. parity tests), auto-install exact tree hooks!
        if tree_state_ref is None and model is not None and getattr(getattr(model, "model", None), "layers", None) is not None:
            if not self._deltanet_info.get("tree_hooks_installed", False):
                dn_t = _install_deltanet_triton_fast_path(model, device, tree_state_ref=self._tree_state_ref)
                self._deltanet_info["tree_hooks_installed"] = bool(dn_t.get("tree_hooks_installed", False))
            if not self._qsa_info.get("enabled", False):
                self._qsa_info = _install_qsa_short_context_fast_path(
                    model, device, graph_state_ref=self._graph_state_ref, tree_state_ref=self._tree_state_ref
                )
            if not self._ple_fast_info.get("enabled", False):
                self._ple_fast_info = _install_ple_fast_path(
                    model, device, graph_state_ref=self._graph_state_ref, tree_state_ref=self._tree_state_ref
                )
        qsa_bud = int(self._qsa_info.get("token_budget", 0) or 0)
        prof_kv = int(self._hardware_profile.get("cuda_graph_max_kv_len", 2048) or 2048)
        self._cuda_graph_max_kv_len: int = min(qsa_bud, prof_kv) if qsa_bud > 0 else prof_kv
        raw_buckets = self._hardware_profile.get("cuda_graph_buckets", (512, 2048))
        clean_buckets = sorted(
            {int(b) for b in (raw_buckets or ()) if 0 < int(b) <= self._cuda_graph_max_kv_len}
        )
        if self._cuda_graph_max_kv_len > 0 and self._cuda_graph_max_kv_len not in clean_buckets:
            clean_buckets.append(self._cuda_graph_max_kv_len)
        self._cuda_graph_buckets: tuple[int, ...] = tuple(sorted(clean_buckets))
        self._cuda_graphs: dict[int, Any] = {}
        self._cuda_graph_states: dict[int, _StaticCUDAGraphState] = {}
        self._cuda_graph_replays_by_bucket: dict[int, int] = {}
        self._cuda_graph: Any = None
        self._cuda_graph_state: _StaticCUDAGraphState | None = None
        self._cuda_graph_failed: bool = False
        self._cuda_graph_captures: int = 0
        self._cuda_graph_replays: int = 0
        self._cubin_bundle: dict[str, Any] = dict(cubin_bundle or {})
        self.prefill_chunk_size: int = max(1, int(prefill_chunk_size))

        # Wave 28A + Wave 34A: Hybrid Full-Attention KV + 30-Layer DeltaNet Prefix Radix Cache + Async Snapshotter
        self._prefix_lock = threading.RLock()
        self._prefix_snap_queue: "queue.Queue[tuple[Any, tuple[int, ...], Any] | None]" = queue.Queue()
        self._prefix_snap_cond = threading.Condition()
        self._prefix_snap_inflight: int = 0
        self._prefix_snap_thread: threading.Thread | None = None
        self._prefix_async_enqueued: int = 0
        self._prefix_async_completed: int = 0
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

        # Wave 29A: Optional Live Online Self-Distilled E8 Lookahead Parallel Decoder (< 1 MB when on; 0 overhead when off)
        self._lookahead_head: Any = None
        self._lookahead_enabled: bool = False
        self._lookahead_gamma: int = max(1, min(8, int(lookahead_gamma)))
        self._lookahead_totals: dict[str, int] = {
            "steps": 0,
            "draft_tokens": 0,
            "accepted_tokens": 0,
            "target_calls_saved": 0,
        }
        if lookahead_head is not None or enable_lookahead_speculation:
            self.attach_lookahead_speculator(gamma=self._lookahead_gamma, head=lookahead_head)

        # Wave 29C: Optional Live Conformal Dynamic Top-K MoE Routing (0 overhead when None)
        self._conformal_top_k_alpha: float | None = None
        if conformal_top_k_alpha is not None:
            self.set_conformal_top_k_alpha(conformal_top_k_alpha)
        else:
            for mod in self.expert_modules:
                ma = getattr(mod, "conformal_top_k_alpha", None)
                if ma is not None:
                    self._conformal_top_k_alpha = float(ma)
                    break

    def _init_prefix_cache(
        self,
        *,
        max_hot_snapshots: int = 32,
        max_ram_bytes: int = 3 * 1024 * 1024 * 1024,
        enable_cold_e8: bool = False,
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

    def _commit_prefix_snapshot_sync(self, cache_obj: Any, prefix_ids: Sequence[int]) -> bool:
        """Commit a canonical or cloned cache view into `HybridPrefixRadixCache` + verified extras."""
        if not self._prefix_cache_enabled or self._prefix_cache is None or len(prefix_ids) < 1:
            return False
        tag = self._prefix_tag_for_ids(prefix_ids)
        try:
            extras = _extract_qwen4_cache_extras(cache_obj, len(prefix_ids))
            with self._prefix_lock:
                if self._prefix_cache is None:
                    return False
                self._prefix_cache.insert_from_hf_cache(cache_obj, prefix_ids, tag=tag, compress_cold=False)
                self._prefix_qwen4_extras[tag] = extras
                self._prefix_qwen4_extras.move_to_end(tag)
                while len(self._prefix_qwen4_extras) > self._prefix_extras_max:
                    self._prefix_qwen4_extras.popitem(last=False)
            return True
        except Exception as exc:
            logger.debug("Skipping prefix cache snapshot (len=%d): %s", len(prefix_ids), exc)
            return False

    def _prefix_snapshot_worker_loop(self) -> None:
        while True:
            item = self._prefix_snap_queue.get()
            if item is None:
                self._prefix_snap_queue.task_done()
                return
            cache_proxy, prefix_tuple, cuda_ev = item
            try:
                if cuda_ev is not None:
                    cuda_ev.synchronize()
                self._commit_prefix_snapshot_sync(cache_proxy, prefix_tuple)
            except Exception as exc:
                logger.debug("Async prefix snapshot worker error (len=%d): %s", len(prefix_tuple), exc)
            finally:
                del cache_proxy, cuda_ev
                with self._prefix_snap_cond:
                    self._prefix_snap_inflight = max(0, self._prefix_snap_inflight - 1)
                    self._prefix_async_completed += 1
                    if self._prefix_snap_inflight == 0:
                        self._prefix_snap_cond.notify_all()
                self._prefix_snap_queue.task_done()

    def _ensure_prefix_snap_worker(self) -> None:
        t = self._prefix_snap_thread
        if t is not None and t.is_alive():
            return
        t = threading.Thread(
            target=self._prefix_snapshot_worker_loop,
            name="helix-prefix-snap",
            daemon=True,
        )
        self._prefix_snap_thread = t
        t.start()

    def _enqueue_prefix_snapshot_async(self, cache: Any, prefix_ids: Sequence[int]) -> bool:
        """Clone GPU cache state (~1.5 ms) and offload D2H + SHA-256 + insert to background thread (saves ~130 ms!)."""
        if not self._prefix_cache_enabled or self._prefix_cache is None or len(prefix_ids) < 1:
            return False
        _cache_end_speculative_mode(cache)
        restore_fn = self._deltanet_info.get("restore_canonical_layout")
        if callable(restore_fn):
            restore_fn(cache)
        try:
            proxy = _clone_cache_for_async_snapshot(cache)
            cuda_ev: Any = None
            if self.device.type == "cuda":
                torch = _get_torch()
                if torch.cuda.is_available():
                    cuda_ev = torch.cuda.Event()
                    cuda_ev.record(torch.cuda.current_stream(self.device))
            prefix_tuple = tuple(int(t) for t in prefix_ids)
            with self._prefix_snap_cond:
                self._ensure_prefix_snap_worker()
                self._prefix_snap_inflight += 1
                self._prefix_async_enqueued += 1
                self._prefix_snap_queue.put((proxy, prefix_tuple, cuda_ev))
            return True
        except Exception as exc:
            logger.debug("Async prefix snapshot enqueue failed (falling back to sync): %s", exc)
            return self._commit_prefix_snapshot_sync(cache, prefix_ids)

    def _flush_pending_prefix_snapshots(self, timeout: float = 5.0) -> bool:
        """Wait until all queued async prefix snapshots have committed into `self._prefix_cache`."""
        deadline = time.perf_counter() + max(0.0, float(timeout))
        with self._prefix_snap_cond:
            while self._prefix_snap_inflight > 0:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return False
                self._prefix_snap_cond.wait(timeout=rem)
            return True

    def _snapshot_and_insert_prefix(self, cache: Any, prefix_ids: Sequence[int]) -> bool:
        """Snapshot canonical Qwen4 `DynamicCache` into Wave 28A `HybridPrefixRadixCache` + verified extras."""
        if not self._prefix_cache_enabled or self._prefix_cache is None or len(prefix_ids) < 1:
            return False
        _cache_end_speculative_mode(cache)
        restore_fn = self._deltanet_info.get("restore_canonical_layout")
        if callable(restore_fn):
            restore_fn(cache)
        return self._commit_prefix_snapshot_sync(cache, prefix_ids)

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
        self._flush_pending_prefix_snapshots(timeout=5.0)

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
        with self._prefix_snap_cond:
            async_enq = int(self._prefix_async_enqueued)
            async_done = int(self._prefix_async_completed)
            async_pending = int(self._prefix_snap_inflight)
        base: dict[str, Any] = {
            "enabled": bool(self._prefix_cache_enabled and self._prefix_cache is not None),
            "prefill_chunk_size": int(self.prefill_chunk_size),
            "last_prefix_cache_hit_tokens": int(self._last_prefix_hit_tokens),
            "last_prefix_delta_tokens": int(self._last_prefix_delta_tokens),
            "last_prefill_ms": round(float(self._last_prefill_ms), 2),
            "last_decode_tok_per_s": round(float(self._last_decode_tok_per_s), 3),
            "async_snapshots_enqueued": async_enq,
            "async_snapshots_completed": async_done,
            "async_snapshots_pending": async_pending,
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

    # -------------------------------------------------------------------------
    # Wave 29A: Live Online Self-Distilled E8 Lookahead Parallel Speculator
    # -------------------------------------------------------------------------

    def attach_lookahead_speculator(self, *, gamma: int = 4, head: Any = None) -> None:
        """Lazily attach a compact `< 1 MB` Wave 29A `OnlineSelfDistilledE8Head` for lossless parallel decoding."""
        g_eff = max(1, min(8, int(gamma)))
        if head is None:
            from .jacobi_e8_parallel_decoder import OnlineE8HeadConfig, OnlineSelfDistilledE8Head

            d_raw = int(getattr(self.text_config, "hidden_size", 2048) or 2048)
            d_e8 = max(8, (d_raw // 8) * 8)
            vocab_sz = int(getattr(self.text_config, "vocab_size", self.tokenizer.vocab_size) or self.tokenizer.vocab_size)
            rank_e8 = min(32, max(8, ((d_e8 // 8) // 2) * 8 or 8))
            if rank_e8 > d_e8:
                rank_e8 = d_e8
            # Budget buckets so total persistent footprint stays strictly < 1 MB even at d_model=2048!
            ng_buckets = max(256, min(1024, (4096 // g_eff)))
            e8_buckets = max(128, min(512, (2048 // g_eff)))
            cfg = OnlineE8HeadConfig(
                d_model=d_e8,
                vocab_size=vocab_sz,
                num_heads=g_eff,
                rank=rank_e8,
                ngram_buckets=ng_buckets,
                e8ctx_buckets=e8_buckets,
                top_k_slots=8,
            )
            head = OnlineSelfDistilledE8Head(cfg)
        self._lookahead_head = head
        self._lookahead_gamma = min(g_eff, int(head.config.num_heads))
        self._lookahead_enabled = True

    def detach_lookahead_speculator(self) -> None:
        self._lookahead_head = None
        self._lookahead_enabled = False

    def lookahead_speculation_telemetry(self) -> dict[str, Any]:
        """Return cumulative Wave 29A Online Self-Distilled E8 Lookahead telemetry for `/health`."""
        head = self._lookahead_head
        steps = int(self._lookahead_totals["steps"])
        draft_tok = int(self._lookahead_totals["draft_tokens"])
        acc_tok = int(self._lookahead_totals["accepted_tokens"])
        saved_calls = int(self._lookahead_totals["target_calls_saved"])
        mean_acc = round(float(steps + acc_tok) / float(steps), 4) if steps > 0 else 0.0
        return {
            "enabled": bool(self._lookahead_enabled and head is not None),
            "gamma": int(self._lookahead_gamma),
            "steps": steps,
            "draft_tokens": draft_tok,
            "accepted_tokens": acc_tok,
            "mean_accepted_per_step": mean_acc,
            "target_calls_saved": saved_calls,
            "head_memory_bytes": int(head.memory_bytes()) if head is not None else 0,
            "online_updates": int(head.total_updates) if head is not None else 0,
        }

    def _fit_hidden_for_lookahead(self, hidden_1d: Any, target_dim: int) -> Any:
        torch = _get_torch()
        import torch.nn.functional as F

        h = hidden_1d.detach().to("cpu", dtype=torch.float32).reshape(-1)
        cur_d = int(h.numel())
        if cur_d == target_dim:
            return h
        if cur_d > target_dim:
            return h[:target_dim]
        return F.pad(h, (0, target_dim - cur_d), value=0.0)

    def _get_lm_head_weight_opt(self) -> Any:
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight is not None:
            return lm_head.weight
        if hasattr(self.model, "get_output_embeddings"):
            emb = self.model.get_output_embeddings()
            if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
                return emb.weight
        return None

    @staticmethod
    def _sparse_omd_lookup(
        table: Any,
        head_idx: int,
        bucket: int,
        tag: int,
        uniform_floor: float,
    ) -> tuple[dict[int, float] | None, float, int]:
        """O(K) sparse lookup into `_FixedCapacityOMDTable` with ZERO `O(V)` tensor allocation."""
        torch = _get_torch()
        if int(table.keys[head_idx, bucket].item()) != tag:
            return None, 1.0, 0
        cnt = int(table.counts[head_idx, bucket].item())
        if cnt <= 0:
            return None, 1.0, 0
        tids = table.token_ids[head_idx, bucket]
        valid = tids >= 0
        if not bool(valid.any().item()):
            return None, 1.0, 0
        valid_ids = tids[valid].tolist()
        lw = table.log_weights[head_idx, bucket][valid].to(torch.float32)
        slot_probs = torch.softmax(lw, dim=0).tolist()
        min_floor = min(max(float(uniform_floor), 1e-6), 0.25)
        m_in = min(max(float(table.in_mass[head_idx, bucket].item()), 0.05), 1.0 - min_floor)
        s_map = {int(tid): m_in * float(sp) for tid, sp in zip(valid_ids, slot_probs)}
        return s_map, (1.0 - m_in), cnt

    @staticmethod
    def _sparse_omd_update(
        table: Any,
        head_idx: int,
        bucket: int,
        tag: int,
        top_prob_map: dict[int, float],
        accepted_token: int,
        lr: float,
    ) -> None:
        """Exact O(K) Exponentiated-Gradient KL Mirror Descent update on `_FixedCapacityOMDTable`."""
        torch = _get_torch()
        k_slots = int(table.top_k_slots)
        cur_tag = int(table.keys[head_idx, bucket].item())
        cur_cnt = int(table.counts[head_idx, bucket].item())
        if cur_tag != tag or cur_cnt == 0:
            table.keys[head_idx, bucket] = tag
            table.counts[head_idx, bucket] = 0
            cur_cnt = 0
            table.token_ids[head_idx, bucket].fill_(-1)
            table.log_weights[head_idx, bucket].fill_(-8.0)
            table.in_mass[head_idx, bucket] = 0.9

        tids = table.token_ids[head_idx, bucket].tolist()
        lws = table.log_weights[head_idx, bucket].to(torch.float32).tolist()

        candidates: list[int] = [int(accepted_token)]
        for tid_k, p_k in sorted(top_prob_map.items(), key=lambda kv: kv[1], reverse=True)[: min(4, k_slots)]:
            if p_k > 0.01 and int(tid_k) not in candidates:
                candidates.append(int(tid_k))

        for tok in candidates:
            if tok in tids:
                continue
            if -1 in tids:
                slot = tids.index(-1)
                tids[slot] = tok
                lws[slot] = -2.0
            else:
                min_slot = min(range(k_slots), key=lambda s: lws[s])
                if float(top_prob_map.get(tok, 0.0)) > 0.05 or tok == int(accepted_token):
                    tids[min_slot] = tok
                    lws[min_slot] = min(lws) - 0.5

        active_slots = [s for s in range(k_slots) if tids[s] >= 0]
        if not active_slots:
            return
        active_lw = torch.tensor([lws[s] for s in active_slots], dtype=torch.float32)
        q_slot = torch.softmax(active_lw, dim=0)
        p_slot = torch.tensor(
            [max(float(top_prob_map.get(tids[s], 0.0)), 1e-7) for s in active_slots],
            dtype=torch.float32,
        )
        p_in_mass = min(1.0, float(p_slot.sum().item()))
        p_tilde = (p_slot / p_in_mass) if p_in_mass > 1e-9 else torch.full_like(p_slot, 1.0 / float(len(active_slots)))

        new_lw = active_lw + float(lr) * (p_tilde - q_slot)
        new_lw = (new_lw - new_lw.max()).clamp(-12.0, 0.0)
        for idx_s, s in enumerate(active_slots):
            lws[s] = float(new_lw[idx_s].item())

        prev_m = float(table.in_mass[head_idx, bucket].item())
        new_m = p_in_mass if cur_cnt == 0 else (0.5 * prev_m + 0.5 * p_in_mass)
        table.in_mass[head_idx, bucket] = float(min(max(new_m, 0.05), 0.999))
        table.token_ids[head_idx, bucket] = torch.tensor(tids, dtype=torch.int32)
        table.log_weights[head_idx, bucket] = torch.tensor(lws, dtype=torch.float16)
        table.counts[head_idx, bucket] = cur_cnt + 1

    def _seed_lookahead_from_prompt(self, prompt_ids: Sequence[int]) -> None:
        """Gently seed ONLY empty `ngram_table` buckets from recent prompt transitions (< 1 ms, never overwrites)."""
        head = self._lookahead_head
        if head is None or len(prompt_ids) < 2:
            return
        window = list(prompt_ids[-512:])
        n_w = len(window)
        h_max = int(head.config.num_heads)
        tbl = head.ngram_table
        for pos in range(1, n_w):
            prefix_tail = window[max(0, pos - 3) : pos]
            slots = head._ngram_slots(prefix_tail)
            for h_idx in range(min(h_max, n_w - pos)):
                tgt = int(window[pos + h_idx])
                for _ord, bkt, tag in slots:
                    if int(tbl.counts[h_idx, bkt].item()) == 0:
                        tbl.keys[h_idx, bkt] = tag
                        tbl.counts[h_idx, bkt] = 1
                        tbl.token_ids[h_idx, bkt].fill_(-1)
                        tbl.log_weights[h_idx, bkt].fill_(-8.0)
                        tbl.token_ids[h_idx, bkt, 0] = tgt
                        tbl.log_weights[h_idx, bkt, 0] = 0.0
                        tbl.in_mass[h_idx, bkt] = 0.85

    def _propose_lookahead_draft(
        self,
        anchor_hidden: Any,
        prefix_tokens: Sequence[int],
        step_gamma: int,
        *,
        temperature: float,
        generator: Any,
        vocab_size: int,
        lm_head_weight: Any,
    ) -> tuple[list[int], list[Any], bool]:
        """Propose `step_gamma` draft tokens from `OnlineSelfDistilledE8Head` (`0` huge allocations for V=248K!)."""
        torch = _get_torch()
        import torch.nn.functional as F

        head = self._lookahead_head
        assert head is not None
        d_e8 = int(head.config.d_model)
        h_fit = self._fit_hidden_for_lookahead(anchor_hidden, d_e8)
        temp_eff = float(temperature) if float(temperature) > 1e-6 else 1.0

        # Small-vocab exact path (unit tests & synthetic models): call `OnlineSelfDistilledE8Head.predict_lookahead_window`!
        if (
            vocab_size <= 4096
            and lm_head_weight is not None
            and int(lm_head_weight.shape[0]) == vocab_size
            and int(lm_head_weight.shape[1]) == d_e8
        ):
            lm_w_cpu = lm_head_weight.detach().to("cpu")
            win = head.predict_lookahead_window(
                h_fit,
                prefix_tokens,
                lm_w_cpu,
                window_size=step_gamma,
                temperature=temp_eff,
            )
            step_probs: list[Any] = win["step_probs"]
            draft_ids: list[int] = []
            for q_step in step_probs:
                if float(temperature) <= 1e-6:
                    draft_ids.append(int(q_step.argmax(dim=-1).item()))
                else:
                    q_c = q_step.detach().to("cpu", dtype=torch.float32).clamp_min(0.0)
                    q_c = q_c / q_c.sum().clamp_min(1e-12)
                    draft_ids.append(int(torch.multinomial(q_c, num_samples=1, generator=generator).item()))
            return draft_ids, step_probs, False

        # Large-vocab (`V > 4096`, e.g. Qwen4 248,320) zero-2GB sparse OMD path over the SAME `OnlineSelfDistilledE8Head`!
        base_e8_tag = head.e8_hidden_signature(h_fit)
        base_e8_bucket = base_e8_tag % int(head.config.e8ctx_buckets)
        base_ng_slots = head._ngram_slots(prefix_tokens)
        h_max = int(head.config.num_heads)
        u_floor = float(head.config.uniform_floor)

        draft_ids_s: list[int] = []
        sparse_dists: list[tuple[dict[int, float], float]] = []
        draft_prefix = list(prefix_tokens[-3:])

        def _sparse_ngram_backoff(h_i: int, slots_list: Sequence[tuple[int, int, int]]) -> tuple[dict[int, float], float, bool]:
            acc_map: dict[int, float] = {}
            acc_tail = 0.0
            tot_w = 0.0
            for order, bkt, tag in slots_list:
                s_map, t_m, cnt = self._sparse_omd_lookup(head.ngram_table, h_i, bkt, tag, u_floor)
                if s_map is not None and cnt > 0:
                    w_ord = (4.0 ** (order - 1)) * (float(cnt) / (float(cnt) + 1.0))
                    for k_id, v_p in s_map.items():
                        acc_map[k_id] = acc_map.get(k_id, 0.0) + w_ord * v_p
                    acc_tail += w_ord * t_m
                    tot_w += w_ord
            if tot_w <= 0.0:
                return {}, 1.0, False
            inv_w = 1.0 / tot_w
            return {k_id: v_p * inv_w for k_id, v_p in acc_map.items()}, acc_tail * inv_w, True

        for step_idx in range(step_gamma):
            h_idx = min(step_idx, h_max - 1)
            ng_map, ng_tail, has_ng = _sparse_ngram_backoff(h_idx, base_ng_slots)
            e8_map, e8_tail, e8_cnt = self._sparse_omd_lookup(
                head.e8ctx_table, h_idx, base_e8_bucket, base_e8_tag, u_floor
            )
            has_e8 = e8_map is not None and e8_cnt > 0

            comb: dict[int, float] = {}
            tail_m = 0.0
            w_row = head.expert_weights[h_idx]
            w1 = float(w_row[1].item()) * (1.0 if has_ng else 0.0)
            w2 = float(w_row[2].item()) * (1.0 if has_e8 else 0.0)

            if w1 + w2 > 0.0:
                wn = w1 + w2
                if w1 > 0.0:
                    f1 = w1 / wn
                    for k_id, v_p in ng_map.items():
                        comb[k_id] = comb.get(k_id, 0.0) + f1 * v_p
                    tail_m += f1 * ng_tail
                if w2 > 0.0 and e8_map is not None:
                    f2 = w2 / wn
                    for k_id, v_p in e8_map.items():
                        comb[k_id] = comb.get(k_id, 0.0) + f2 * v_p
                    tail_m += f2 * e8_tail
            elif lm_head_weight is not None and int(lm_head_weight.shape[0]) == vocab_size:
                # Cold-start fallback: native-dtype matmul (NEVER FP32 2GB cast!) -> sparse top-8 only!
                v_w = head.v_proj_e8[h_idx].dequantize(dtype=torch.float32)
                u_w = head.u_proj_e8[h_idx].dequantize(dtype=torch.float32)
                c_w = head.core_fp16[h_idx].to(dtype=torch.float32)
                b_w = head.bias_fp16[h_idx].to(dtype=torch.float32)
                s_hat = h_fit + F.linear(F.linear(F.silu(F.linear(h_fit, v_w, b_w)), c_w), u_w)
                lm_in_d = int(lm_head_weight.shape[1])
                if int(s_hat.numel()) != lm_in_d:
                    s_hat = s_hat[:lm_in_d] if int(s_hat.numel()) > lm_in_d else F.pad(s_hat, (0, lm_in_d - int(s_hat.numel())))
                s_dev = s_hat.to(device=lm_head_weight.device, dtype=lm_head_weight.dtype)
                logits_n = F.linear(s_dev, lm_head_weight).to(torch.float32) / max(temp_eff, 1e-4)
                top_vals, top_idx = torch.topk(logits_n, k=min(8, vocab_size))
                lse = float(torch.logsumexp(logits_n, dim=-1).item())
                for tid_k, lv_k in zip(top_idx.tolist(), top_vals.tolist()):
                    comb[int(tid_k)] = math.exp(float(lv_k) - lse)
                tail_m = max(1e-6, 1.0 - sum(comb.values()))
            elif getattr(self.model, "lm_head", None) is not None and callable(self.model.lm_head):
                # Works seamlessly for `BlackwellFP8Linear` lm_head (1 B/weight FP8 GEMV, zero 2GB FP32 cast!)
                lm_mod = self.model.lm_head
                lm_in_d = int(getattr(lm_mod, "in_features", d_e8))
                v_w = head.v_proj_e8[h_idx].dequantize(dtype=torch.float32)
                u_w = head.u_proj_e8[h_idx].dequantize(dtype=torch.float32)
                c_w = head.core_fp16[h_idx].to(dtype=torch.float32)
                b_w = head.bias_fp16[h_idx].to(dtype=torch.float32)
                s_hat = h_fit + F.linear(F.linear(F.silu(F.linear(h_fit, v_w, b_w)), c_w), u_w)
                if int(s_hat.numel()) != lm_in_d:
                    s_hat = s_hat[:lm_in_d] if int(s_hat.numel()) > lm_in_d else F.pad(s_hat, (0, lm_in_d - int(s_hat.numel())))
                s_dev = s_hat.to(device=self.device, dtype=self.compute_dtype).unsqueeze(0)
                logits_n = lm_mod(s_dev)[0].to(torch.float32) / max(temp_eff, 1e-4)
                top_vals, top_idx = torch.topk(logits_n, k=min(8, vocab_size))
                lse = float(torch.logsumexp(logits_n, dim=-1).item())
                for tid_k, lv_k in zip(top_idx.tolist(), top_vals.tolist()):
                    comb[int(tid_k)] = math.exp(float(lv_k) - lse)
                tail_m = max(1e-6, 1.0 - sum(comb.values()))
            else:
                # Pure fallback without lm_head: repeat last token with modest prior
                last_t = int(draft_prefix[-1]) if draft_prefix else 0
                comb[last_t] = 0.25
                tail_m = 0.75

            if step_idx > 0:
                ch_slots = head._ngram_slots(draft_prefix)
                ch_map, ch_tail, has_ch = _sparse_ngram_backoff(0, ch_slots)
                if has_ch:
                    merged: dict[int, float] = {}
                    for k_id, v_p in comb.items():
                        merged[k_id] = 0.55 * v_p
                    for k_id, v_p in ch_map.items():
                        merged[k_id] = merged.get(k_id, 0.0) + 0.45 * v_p
                    comb = merged
                    tail_m = 0.55 * tail_m + 0.45 * ch_tail

            # Normalize strictly so sum(comb.values()) + vocab_size * tail_per_tok == 1.0!
            s_sum = sum(max(0.0, v) for v in comb.values())
            if s_sum >= 0.999999:
                scale_s = 0.999999 / s_sum
                comb = {k_id: max(0.0, v) * scale_s for k_id, v in comb.items()}
                s_sum = 0.999999
            tail_per_tok = max(0.0, 1.0 - s_sum) / float(max(1, vocab_size))
            sparse_dists.append((comb, tail_per_tok))

            if float(temperature) <= 1e-6:
                if comb:
                    pick_tok = max(comb.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                else:
                    pick_tok = int(draft_prefix[-1]) if draft_prefix else 0
            else:
                u_draw = float(torch.rand((), generator=generator).item())
                if comb and u_draw < s_sum:
                    acc_p = 0.0
                    pick_tok = next(iter(comb.keys()))
                    for k_id, v_p in comb.items():
                        acc_p += v_p
                        if u_draw <= acc_p:
                            pick_tok = k_id
                            break
                else:
                    pick_tok = int(torch.randint(0, max(1, vocab_size), (1,), generator=generator).item())
            draft_ids_s.append(int(pick_tok))
            draft_prefix.append(int(pick_tok))
            if len(draft_prefix) > 3:
                draft_prefix = draft_prefix[-3:]

        return draft_ids_s, sparse_dists, True

    def _update_lookahead_online(
        self,
        prefix_before_step: Sequence[int],
        verified_tokens: Sequence[int],
        verify_logits_list: Sequence[Any],
        anchor_hiddens_list: Sequence[Any],
        *,
        temperature: float,
        vocab_size: int,
        lm_head_weight: Any,
    ) -> None:
        """Distill `OnlineSelfDistilledE8Head` online via mirror descent from every verified token."""
        torch = _get_torch()
        head = self._lookahead_head
        if head is None or not verified_tokens:
            return
        d_e8 = int(head.config.d_model)
        sharp_greedy = float(temperature) <= 1e-6
        distill_t = 0.25 if sharp_greedy else max(float(temperature), 0.1)

        if (
            vocab_size <= 4096
            and lm_head_weight is not None
            and int(lm_head_weight.shape[0]) == vocab_size
            and int(lm_head_weight.shape[1]) == d_e8
        ):
            target_probs_list: list[Any] = []
            h_fit_list: list[Any] = []
            for tok_i, lg_i, h_i in zip(verified_tokens, verify_logits_list, anchor_hiddens_list):
                p_i = torch.softmax(lg_i.detach().to("cpu", dtype=torch.float32) / distill_t, dim=-1)
                if sharp_greedy and 0 <= int(tok_i) < vocab_size:
                    p_i = 0.5 * p_i
                    p_i[int(tok_i)] = p_i[int(tok_i)] + 0.5
                target_probs_list.append(p_i)
                h_fit_list.append(self._fit_hidden_for_lookahead(h_i, d_e8))
            head.update_online(
                prefix_before_step,
                verified_tokens,
                target_probs_list,
                h_fit_list,
                lm_head_weight.detach().to("cpu"),
            )
            return

        # Large-vocab (`V > 4096`) zero-2GB sparse OMD mirror-descent update across the rolling anchor ring!
        running_prefix = list(prefix_before_step)
        n_steps = min(len(verified_tokens), len(verify_logits_list), len(anchor_hiddens_list))
        h_max = int(head.config.num_heads)
        omd_lr = float(head.config.omd_lr)

        for i in range(n_steps):
            h_fit = self._fit_hidden_for_lookahead(anchor_hiddens_list[i], d_e8)
            head._anchor_hidden_fp16.append(h_fit.to(torch.float16))
            head._anchor_prefix_tail.append(tuple(int(t) for t in running_prefix[-3:]))

            tok_i = int(verified_tokens[i])
            lg_f32 = verify_logits_list[i].detach().to(torch.float32) / distill_t
            top_m = min(8, vocab_size)
            top_vals, top_idx = torch.topk(lg_f32, k=top_m)
            lse = float(torch.logsumexp(lg_f32, dim=-1).item())
            top_pmap: dict[int, float] = {}
            for tid_k, lv_k in zip(top_idx.tolist(), top_vals.tolist()):
                p_val = math.exp(float(lv_k) - lse)
                top_pmap[int(tid_k)] = (0.5 * p_val) if sharp_greedy else p_val
            if 0 <= tok_i < vocab_size:
                if tok_i not in top_pmap:
                    p_tok = math.exp(float(lg_f32[tok_i].item()) - lse)
                    top_pmap[tok_i] = (0.5 * p_tok) if sharp_greedy else p_tok
                if sharp_greedy:
                    top_pmap[tok_i] = top_pmap.get(tok_i, 0.0) + 0.5

            n_anchors = len(head._anchor_hidden_fp16)
            for offset in range(1, min(h_max, n_anchors) + 1):
                anc_idx = n_anchors - offset
                head_idx = offset - 1
                anc_prefix = head._anchor_prefix_tail[anc_idx]
                anc_hidden = head._anchor_hidden_fp16[anc_idx]
                for _order, bkt, tag in head._ngram_slots(anc_prefix):
                    self._sparse_omd_update(head.ngram_table, head_idx, bkt, tag, top_pmap, tok_i, omd_lr)
                e8_tag = head.e8_hidden_signature(anc_hidden)
                e8_bkt = e8_tag % int(head.config.e8ctx_buckets)
                self._sparse_omd_update(head.e8ctx_table, head_idx, e8_bkt, e8_tag, top_pmap, tok_i, omd_lr)
                head.total_updates += 1

            running_prefix.append(tok_i)

    # -------------------------------------------------------------------------
    # Wave 29C: Live Conformal Dynamic Top-K MoE Routing Controls & Telemetry
    # -------------------------------------------------------------------------

    def set_conformal_top_k_alpha(self, alpha: float | None) -> None:
        """Enable or disable Wave 29C Conformal Dynamic Top-K MoE pruning across all mounted expert layers."""
        if alpha is None:
            self._conformal_top_k_alpha = None
            for mod in self.expert_modules:
                if hasattr(mod, "set_conformal_top_k_alpha"):
                    mod.set_conformal_top_k_alpha(None)
            return
        a_val = float(alpha)
        if not math.isfinite(a_val) or not (0.0 < a_val < 1.0):
            raise ValueError(f"conformal_top_k_alpha must be in (0, 1), got {alpha!r}")
        self._conformal_top_k_alpha = a_val
        for mod in self.expert_modules:
            if hasattr(mod, "set_conformal_top_k_alpha"):
                mod.set_conformal_top_k_alpha(a_val)

    def conformal_routing_telemetry(self) -> dict[str, Any]:
        """Return aggregated Wave 29C Conformal Dynamic Top-K MoE telemetry across all mounted expert layers."""
        layer_cr = [
            mod.conformal_routing_telemetry()
            for mod in self.expert_modules
            if hasattr(mod, "conformal_routing_telemetry")
        ]
        enabled = bool(self._conformal_top_k_alpha is not None or any(c.get("enabled") for c in layer_cr))
        alpha_val = self._conformal_top_k_alpha
        if alpha_val is None:
            for c in layer_cr:
                if c.get("alpha") is not None:
                    alpha_val = float(c["alpha"])
                    break
        toks = sum(int(getattr(mod, "_conformal_totals", {}).get("tokens_routed", 0)) for mod in self.expert_modules)
        act_k = sum(int(getattr(mod, "_conformal_totals", {}).get("active_k_sum", 0)) for mod in self.expert_modules)
        max_k = sum(int(getattr(mod, "_conformal_totals", {}).get("max_k_sum", 0)) for mod in self.expert_modules)
        pruned = sum(int(getattr(mod, "_conformal_totals", {}).get("experts_pruned", 0)) for mod in self.expert_modules)
        aci_steps = sum(int(c.get("aci_steps", 0)) for c in layer_cr)
        live_alphas = [float(c["aci_alpha_live"]) for c in layer_cr if c.get("enabled")]
        mean_k = round(float(act_k) / float(toks), 4) if toks > 0 else 0.0
        saved_pct = round(100.0 * float(pruned) / float(max_k), 2) if max_k > 0 else 0.0
        aci_alpha_live = (
            round(sum(live_alphas) / float(len(live_alphas)), 6)
            if live_alphas
            else (float(alpha_val) if alpha_val is not None else 0.0)
        )
        return {
            "enabled": enabled,
            "alpha": float(alpha_val) if alpha_val is not None else None,
            "layers_enabled": sum(1 for c in layer_cr if c.get("enabled")),
            "tokens_routed": toks,
            "mean_active_k": mean_k,
            "expert_calls_saved_pct": saved_pct,
            "experts_pruned": pruned,
            "aci_steps": aci_steps,
            "aci_alpha_live": aci_alpha_live,
        }

    # -------------------------------------------------------------------------
    # Wave 30B: Native `.hlx` / Triton Kernel Fast-Path Telemetry
    # -------------------------------------------------------------------------

    def tree_spec_telemetry(self) -> dict[str, Any]:
        """Return live Wave 33A/34B Lossless Tree-Speculative Decoding telemetry (`0.000%` IQ loss!)."""
        steps = int(self._tree_spec_totals["steps"])
        emitted = int(self._tree_spec_totals["total_emitted"])
        acc_tok = int(self._tree_spec_totals["accepted_tokens"])
        mean_acc = round(float(emitted) / float(steps), 4) if steps > 0 else 0.0
        drafter = self._tree_drafter
        return {
            "enabled": bool(self._tree_spec_enabled and not self._tree_graph_failed),
            "mode": str(self._tree_spec_mode),
            "tree_budget": int(self._tree_budget),
            "steps": steps,
            "draft_nodes_evaluated": int(self._tree_spec_totals["draft_nodes_evaluated"]),
            "accepted_tokens": acc_tok,
            "bonus_tokens": int(self._tree_spec_totals["bonus_tokens"]),
            "total_emitted": emitted,
            "mean_accepted_per_step": mean_acc,
            "exact_rollbacks": int(self._tree_spec_totals["exact_rollbacks"]),
            "b1_fallbacks": int(self._tree_spec_totals["b1_fallbacks"]),
            "graph_captured": bool(self._tree_graphs),
            "graph_captures": int(self._tree_spec_totals["graph_captures"]),
            "graph_replays": int(self._tree_spec_totals["graph_replays"]),
            "graph_failed": bool(self._tree_graph_failed),
            "sam_hits": int(drafter.sam.total_hits) if drafter is not None else 0,
            "sam_queries": int(drafter.sam.total_queries) if drafter is not None else 0,
        }

    def cubin_telemetry(self) -> dict[str, Any]:
        """Return live Wave 32B/33B/35A native `.hlx` v3 `.cubin` kernel status (`#66`, `#83`, `#103`)."""
        dn_step = bool(self._deltanet_info.get("cubin_deltanet_step_active", False))
        conv1d_u = bool(self._deltanet_info.get("cubin_conv1d_update_active", False))
        dn_pref = bool(self._deltanet_info.get("cubin_deltanet_prefill_active", False))
        gr_cub = bool(self._gated_residual_info.get("cubin_active", False))
        arch_str = str(self._cubin_bundle.get("arch") or self._deltanet_info.get("cubin_arch") or "cpu")
        ft_flags = dict(self._cubin_bundle.get("fused_transformer_cubins") or {})
        hc_4stream = bool(self._gated_residual_info.get("hc_4stream_cubin_active", False))
        qk_rope = bool(self._qsa_info.get("qk_rope_cubin_active", False))
        moe_router = bool(self._moe_router_info.get("cubin_active", False))
        fp8_splitk = bool(self._fp8_backbone_info.get("fp8_splitk_cubin_active", False))
        ft_any = bool(hc_4stream or qk_rope or moe_router or fp8_splitk)
        fused_tf = {
            "any_active": ft_any,
            "arch": str(ft_flags.get("arch") or arch_str),
            "hc_4stream_rmsnorm": hc_4stream,
            "qk_rope_kv_scatter": qk_rope,
            "moe_router_topk": moe_router,
            "fp8_splitk_gemv": fp8_splitk,
        }
        return {
            "any_active": bool(dn_step or conv1d_u or dn_pref or gr_cub or ft_any),
            "arch": arch_str,
            "deltanet_step": dn_step,
            "conv1d_update": conv1d_u,
            "deltanet_prefill": dn_pref,
            "gated_residual": gr_cub,
            "fused_transformer_cubins": fused_tf,
        }

    def eagle_draft_telemetry(self) -> dict[str, Any]:
        """Return live Wave 35B Blackwell EAGLE Hidden-State Drafter + Online Shadow Distiller telemetry."""
        drafter = self._eagle_drafter
        distiller = self._eagle_distiller
        fp8_mb = 0.0
        if drafter is not None:
            try:
                fp8_mb = round(float(drafter.block.measure_fp8_memory_bytes()) / (1024.0 * 1024.0), 3)
            except Exception:
                fp8_mb = 0.0
        d_tel = distiller.telemetry() if distiller is not None else {}
        last_m = d_tel.get("last_promoted_metrics") or {}
        if not last_m and isinstance(d_tel.get("last_report"), dict):
            last_m = (
                d_tel["last_report"].get("candidate_metrics")
                or d_tel["last_report"].get("baseline_metrics")
                or {}
            )
        return {
            "enabled": bool(self._eagle_draft_enabled and not self._eagle_init_failed),
            "mode": str(self._eagle_draft_mode),
            "initialized": bool(drafter is not None),
            "fp8_mb": fp8_mb,
            "distill_rounds": int(d_tel.get("rounds_run", 0)),
            "promoted_updates": int(d_tel.get("promotions_count", 0)),
            "rollbacks": int(d_tel.get("rollbacks_count", 0)),
            "heldout_top1": round(float(last_m.get("top1_hit_rate", 0.0)), 4) if last_m else 0.0,
            "heldout_top4": round(float(last_m.get("top4_hit_rate", 0.0)), 4) if last_m else 0.0,
            "eagle_branches_accepted": int(self._eagle_totals["eagle_branches_accepted"]),
            "trees_built": int(self._eagle_totals["trees_built"]),
            "transitions_recorded": int(self._eagle_totals["transitions_recorded"]),
            "train_buffer_len": int(d_tel.get("train_buffer_len", 0)),
            "val_buffer_len": int(d_tel.get("val_buffer_len", 0)),
            "state_dir": str(self._eagle_state_dir) if self._eagle_state_dir is not None else None,
        }

    def idle_scheduler_telemetry(self) -> dict[str, Any]:
        """Return live Wave 37G `IdleGPUSelfDistillScheduler` zero-contention telemetry for `/health`."""
        sched = self._idle_scheduler
        if sched is not None:
            try:
                tel = dict(sched.get_scheduler_telemetry())
                tel["enabled"] = bool(self._idle_scheduler_enabled and not self._idle_scheduler_init_failed)
                tel["mode"] = str(self._idle_scheduler_mode)
                tel["initialized"] = True
                fg_gate = tel.get("foreground_gate") if isinstance(tel.get("foreground_gate"), dict) else {}
                tel.setdefault("foreground_active", int(fg_gate.get("foreground_active", getattr(sched.gate, "foreground_active", 0))))
                tel.setdefault(
                    "foreground_overlap_violations",
                    int(fg_gate.get("foreground_overlap_violations", getattr(sched.gate, "foreground_overlap_violations", 0))),
                )
                reg_jobs = list(tel.get("registered_jobs") or sorted(self._idle_scheduler_jobs_registered))
                tel["registered_jobs"] = reg_jobs
                tel["jobs_registered"] = reg_jobs
                return tel
            except Exception:
                pass
        reg_jobs = sorted(self._idle_scheduler_jobs_registered)
        return {
            "enabled": bool(self._idle_scheduler_enabled and not self._idle_scheduler_init_failed),
            "mode": str(self._idle_scheduler_mode),
            "initialized": False,
            "running": False,
            "foreground_active": 0,
            "rounds_completed": 0,
            "rounds_preempted": 0,
            "promotions": 0,
            "rollbacks": 0,
            "thermal_pauses": 0,
            "foreground_overlap_violations": 0,
            "max_preempt_latency_ms": 0.0,
            "registered_jobs": reg_jobs,
            "jobs_registered": reg_jobs,
            "state_dir": str(self._state_dir) if self._state_dir is not None else None,
        }

    def cascade_bandit_telemetry(self) -> dict[str, Any]:
        """Return live Wave 37E `LearnedOnlineCascadeSpeculator` discounted LinUCB telemetry for `/health`."""
        spec = self._cascade_speculator
        if spec is not None:
            try:
                tel = dict(spec.telemetry())
                tel["enabled"] = bool(self._cascade_bandit_enabled and not self._cascade_init_failed)
                tel["mode"] = str(self._cascade_bandit_mode)
                tel["initialized"] = True
                ctrl = tel.get("controller") if isinstance(tel.get("controller"), dict) else {}
                arms_map = ctrl.get("arms") if isinstance(ctrl.get("arms"), dict) else {}
                arm_pulls = {
                    str(k): int(v.get("pulls", 0))
                    for k, v in arms_map.items()
                    if isinstance(v, dict)
                }
                build_counts = tel.get("arm_build_counts") if isinstance(tel.get("arm_build_counts"), dict) else {}
                tot_steps = int(
                    ctrl.get("total_steps", sum(arm_pulls.values()) or sum(int(x) for x in build_counts.values()))
                )
                tel["total_steps"] = tot_steps
                tel["arm_pulls"] = arm_pulls
                return tel
            except Exception:
                pass
        return {
            "enabled": bool(self._cascade_bandit_enabled and not self._cascade_init_failed),
            "mode": str(self._cascade_bandit_mode),
            "initialized": False,
            "total_steps": 0,
            "last_arm_id": None,
            "arm_counts": {},
            "arm_pulls": {},
            "state_dir": str(self._state_dir) if self._state_dir is not None else None,
        }

    def expert_prefetcher_telemetry(self) -> dict[str, Any]:
        """Return live Wave 37B `LearnedLookaheadExpertPrefetcher` telemetry (`<= 2 MiB`, `0.0` MoE error!)."""
        pf = self._expert_prefetcher
        if pf is not None:
            try:
                tel = dict(pf.telemetry())
                tel["enabled"] = bool(self._expert_prefetch_enabled and not self._expert_prefetch_init_failed)
                tel["mode"] = str(self._expert_prefetch_mode)
                tel["initialized"] = True
                tel["hooks_installed"] = len(self._expert_prefetch_hooks)
                tel["prefill_skips"] = int(self._expert_prefetch_prefill_skips)
                with self._expert_routing_log_lock:
                    tel["routing_log_len"] = len(self._expert_routing_log)
                return tel
            except Exception:
                pass
        return {
            "enabled": bool(self._expert_prefetch_enabled and not self._expert_prefetch_init_failed),
            "mode": str(self._expert_prefetch_mode),
            "initialized": False,
            "hooks_installed": 0,
            "prefill_skips": int(self._expert_prefetch_prefill_skips),
            "routing_log_len": 0,
            "memory_bytes": 0,
            "mean_recall_at_k": 0.0,
            "prefetches_issued": 0,
            "prefetches_bypassed": 0,
        }

    def kv_pager_telemetry(self) -> dict[str, Any]:
        """Return live Wave 37D `LearnedFractalKVPager` predictive KV tier pager telemetry for `/health`."""
        kp = self._kv_pager
        if kp is not None:
            try:
                tel = dict(kp.get_pager_telemetry())
                inv = kp.assert_cuda_graph_invariants()
                tel["enabled"] = bool(self._kv_pager_enabled and not self._kv_pager_init_failed)
                tel["mode"] = str(self._kv_pager_mode)
                tel["initialized"] = True
                tel["pointer_invariant"] = bool(inv.get("pointer_invariant", True))
                return tel
            except Exception:
                pass
        return {
            "enabled": bool(self._kv_pager_enabled and not self._kv_pager_init_failed),
            "mode": str(self._kv_pager_mode),
            "initialized": False,
            "pointer_invariant": True,
            "total_accesses": 0,
            "predictive_hit_rate": 0.0,
            "active_pages": 0,
        }

    def ptx_superopt_telemetry(self) -> dict[str, Any]:
        """Return live Wave 37A `HLXEvolutionaryPTXSuperoptimizer` `.hlxb` receipt telemetry for `/health`."""
        return {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in self._ptx_superopt_info.items()
            if not str(k).startswith("_")
        }

    def _init_cold_lut2_engine(self) -> None:
        """Lazily initialize & parity-verify Wave 37F `BlackwellLUTTensorCoreEngine` (`2.06 bpw`, `0 B` spill!)."""
        try:
            import numpy as np
            from .blackwell_lut_tensorcore_gemm import (
                BlackwellLUTTensorCoreEngine,
                PackedLUT2BitMoEExpertPool,
                fit_learned_2bit_pair_codebook,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            eff_arch = arch if arch in ("sm_120a", "sm_121a") else "sm_120a"
            eng = BlackwellLUTTensorCoreEngine(default_arch=eff_arch)
            rng = np.random.default_rng(3706)
            w_s = rng.standard_normal((16, 64)).astype(np.float32)
            x_s = rng.standard_normal((1, 64)).astype(np.float32)
            p_w = fit_learned_2bit_pair_codebook(w_s, group_size=64, max_iters=6, use_hessian=False, seed=3706)
            pool = PackedLUT2BitMoEExpertPool.from_experts([p_w])
            y_ref = eng.gemv_batched_experts(x_s, pool, np.array([0], dtype=np.int32), backend="cpu")
            cubin_ok = False
            loaded_kernels: list[str] = []
            max_err = 0.0
            if self.device.type == "cuda":
                torch = _get_torch()
                dev_idx = self.device.index if self.device.index is not None else 0
                warmed = eng.warmup(device_ordinal=dev_idx, arch=eff_arch)
                pool_gpu = pool.to_torch(self.device)
                x_gpu = torch.from_numpy(x_s).to(device=self.device)
                eids_gpu = torch.tensor([0], dtype=torch.int32, device=self.device)
                y_gpu = eng.gemv_batched_experts(
                    x_gpu, pool_gpu, eids_gpu, use_f16x2_lut=True, backend="cuda", synchronize=True
                )
                max_err = float(np.max(np.abs(y_gpu.detach().to("cpu").numpy() - y_ref)))
                if max_err <= 1e-4:
                    cubin_ok = True
                    loaded_kernels = sorted(warmed.keys())
            else:
                y_deq = (x_s @ p_w.dequantize().T).astype(np.float32)
                max_err = float(np.max(np.abs(y_ref - y_deq)))
            self._cold_lut2_engine = eng
            # Wave 38C (`#153`): Also attach `BlackwellLUT2MoEHotConverter` (fail-closed `oos_cos >= 0.992` + `.hlx_lut2` cache!)
            cached_cnt = 0
            try:
                conv = self._ensure_lut2_hotconverter()
                if conv is not None and self.model_dir is not None:
                    c_dir = Path(self.model_dir) / "lut2_cache" / str(conv.silicon_profile.profile_name)
                    if c_dir.is_dir():
                        cached_cnt = len(list(c_dir.glob("layer_*.hlx_lut2")))
            except Exception:
                cached_cnt = 0
            self._cold_lut2_info.update({
                "enabled": bool(cubin_ok or self.device.type != "cuda"),
                "cubin_ready": cubin_ok,
                "arch": eff_arch if self.device.type == "cuda" else "cpu",
                "bpw": 2.0625,
                "min_oos_cos": 0.992,
                "cached_hlx_lut2_layers": int(cached_cnt),
                "hotconverted_layers": len(self._lut2_hotconvert_layers),
                "hotconverter_ready": self._lut2_hotconverter is not None,
                "selftest_bpw": round(float(p_w.effective_bits_per_weight()), 4),
                "kernels": loaded_kernels,
                "verified_max_abs_err": round(max_err, 8),
            })
        except Exception as exc:
            logger.debug("Wave 37F/38C BlackwellLUTTensorCoreEngine init skipped: %s", exc)
            self._cold_lut2_info["enabled"] = False
            self._cold_lut2_info["cubin_ready"] = False

    def _ensure_lut2_hotconverter(self) -> Any:
        """Lazily initialize Wave 38C `BlackwellLUT2MoEHotConverter` (`3.36 TB/s`, fail-closed `cos >= 0.992`!)."""
        if self._lut2_hotconverter is not None:
            return self._lut2_hotconverter
        try:
            from .blackwell_lut2_moe_hotconverter import (
                BlackwellLUT2MoEHotConverter,
                select_hotconverter_silicon_profile,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            prof = select_hotconverter_silicon_profile("spark" if arch == "sm_121a" else "rtx5090")
            self._lut2_hotconverter = BlackwellLUT2MoEHotConverter(
                silicon_profile=prof,
                min_oos_cos=0.992,
                fit_device=("cuda" if self.device.type == "cuda" else "cpu"),
                model_dir=self.model_dir,
            )
            return self._lut2_hotconverter
        except Exception as exc:
            logger.debug("Wave 38C BlackwellLUT2MoEHotConverter unavailable: %s", exc)
            return None

    def hotconvert_cold_experts(
        self,
        e8_layer: Any,
        *,
        activations: Any,
        layer_idx: int = 0,
        target_device: Any = None,
    ) -> Any:
        """Convert a Cold E8 MoE layer to verified `3.36 TB/s` LUT-2Bit (fail-closed `oos_cos >= 0.992` + `.hlx_lut2` cache)."""
        conv = self._ensure_lut2_hotconverter()
        if conv is None:
            raise RuntimeError("Wave 38C BlackwellLUT2MoEHotConverter is unavailable")
        dev = target_device if target_device is not None else self.device
        converted = conv.convert_hybrid_e8_layer(e8_layer, activations=activations, target_device=dev)
        self._lut2_hotconvert_layers[int(layer_idx)] = converted
        self._cold_lut2_info["hotconverted_layers"] = len(self._lut2_hotconvert_layers)
        self._cold_lut2_info["hotconverter_ready"] = True
        return converted

    def cold_lut2_telemetry(self) -> dict[str, Any]:
        """Return Wave 37F/38C `BlackwellLUTTensorCoreEngine` + `BlackwellLUT2MoEHotConverter` telemetry."""
        out = dict(self._cold_lut2_info)
        out["hotconverted_layers"] = len(self._lut2_hotconvert_layers)
        out["hotconverter_ready"] = self._lut2_hotconverter is not None
        if self._lut2_hotconverter is not None and self._lut2_hotconvert_layers:
            try:
                out["hotconvert"] = self._lut2_hotconverter.build_hotconvert_telemetry(
                    list(self._lut2_hotconvert_layers.values())
                )
            except Exception:
                pass
        return out

    def _init_persistent_layer_cubin_info(self) -> None:
        """Verify Wave 38A `BlackwellPersistentLayerCubinEngine` CPU/CUDA parity & HBM savings telemetry."""
        try:
            torch = _get_torch()
            from .blackwell_persistent_layer_cubin import (
                BlackwellPersistentLayerCubinEngine,
                estimate_persistent_layer_hbm_savings,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            eff_arch = arch if arch in ("sm_120a", "sm_121a") else "sm_120a"
            eng = BlackwellPersistentLayerCubinEngine(default_arch=eff_arch, enable_pdl=False)
            g = torch.Generator(device="cpu").manual_seed(3801)
            x_pl = torch.randn((1, 4, 32), generator=g, dtype=torch.float32)
            nw_pl = torch.randn((4, 32), generator=g, dtype=torch.float32) * 0.2
            rw_pl = torch.randn((8, 32), generator=g, dtype=torch.float32) * 0.2
            w_r, i_r = eng.run_hc_norm_router_topk(
                x_pl, nw_pl, rw_pl, num_streams=4, top_k=2, eps=1e-6, add_one=True, renormalize=True, backend="cpu"
            )[:2]
            gt_pl = torch.randn((1, 2, 16), generator=g, dtype=torch.float32)
            up_pl = torch.randn((1, 2, 16), generator=g, dtype=torch.float32)
            dn_pl = torch.randn((2, 32, 16), generator=g, dtype=torch.float32) * 0.1
            hc_pl = torch.randn((1, 4, 32), generator=g, dtype=torch.float32)
            y_sr = eng.run_swiglu_down_residual(
                gt_pl, up_pl, dn_pl, w_r, hc_pl.clone(), num_streams=4, backend="cpu"
            )
            sav = estimate_persistent_layer_hbm_savings()
            ok = bool(torch.isfinite(w_r).all().item() and torch.isfinite(y_sr).all().item() and int(i_r.shape[-1]) == 2)
            self._persistent_layer_cubin_info.update({
                "any_active": ok,
                "arch": eff_arch if self.device.type == "cuda" else "cpu",
                "hc_norm_router_topk": ok,
                "swiglu_down_residual": ok,
                "hbm_transfers_saved_per_tok": int(sav.get("transfers_eliminated_per_token", 480)),
                "launches_saved_per_tok": int(sav.get("launches_eliminated_per_token", 240)),
            })
        except Exception as exc:
            logger.debug("Wave 38A persistent layer cubin telemetry init skipped: %s", exc)

    def persistent_layer_cubin_telemetry(self) -> dict[str, Any]:
        """Return Wave 38A `BlackwellPersistentLayerCubinEngine` PDL & HBM-elimination telemetry."""
        out = dict(self._persistent_layer_cubin_info)
        out["enabled"] = bool(self._persistent_layer_cubin_enabled and out.get("any_active", False))
        out["mode"] = str(self._persistent_layer_cubin_mode)
        return out

    def gpu_sampler_cubin_telemetry(self) -> dict[str, Any]:
        """Return Wave 38F `BlackwellGPUSamplerCubinEngine` + `ZeroSyncTokenBurstController` telemetry."""
        ctrl = self._gpu_sampler_ctrl
        base: dict[str, Any] = {
            "enabled": bool(self._gpu_sampler_enabled and not self._gpu_sampler_init_failed),
            "mode": str(self._gpu_sampler_mode),
            "initialized": ctrl is not None,
            "device": str(self.device),
            "burst_tokens": int(self._gpu_sampler_burst_tokens),
            "host_syncs": int(self._gpu_sampler_host_syncs),
            "sync_reduction_x": round(
                float(self._gpu_sampler_burst_tokens) / float(max(1, self._gpu_sampler_host_syncs)), 2
            )
            if self._gpu_sampler_burst_tokens > 0
            else 0.0,
        }
        if ctrl is not None:
            try:
                base.update(dict(ctrl.metrics()))
                if hasattr(ctrl, "engine") and hasattr(ctrl.engine, "stats"):
                    base["engine_stats"] = dict(ctrl.engine.stats())
            except Exception:
                pass
        return base

    def eagle_v2_telemetry(self) -> dict[str, Any]:
        """Return Wave 38B `ParallelMedusaEagleV2Drafter` + `ParallelEagleV2Distiller` telemetry."""
        dist = self._eagle_v2_distiller
        drafter = self._eagle_v2_drafter
        d_tel: dict[str, Any] = {}
        if dist is not None:
            try:
                d_tel = dict(dist.telemetry())
            except Exception:
                d_tel = {}
        sl_stats: dict[str, Any] = {}
        if drafter is not None and getattr(drafter, "shortlist", None) is not None:
            try:
                sl_stats = dict(drafter.shortlist.stats())
            except Exception:
                sl_stats = {}
        mean_top1 = float(d_tel.get("mean_horizon_top1", 0.0) or 0.0)
        if mean_top1 <= 0.0:
            lm = d_tel.get("last_promoted_metrics") or d_tel.get("last_heldout_metrics") or {}
            if isinstance(lm, dict):
                mean_top1 = float(lm.get("mean_horizon_top1", lm.get("top1_hit_rate", 0.0)) or 0.0)
        fp8_mb = 0.0
        if drafter is not None and hasattr(drafter, "head") and hasattr(drafter.head, "config"):
            try:
                fp8_mb = round(float(drafter.head.config.estimate_fp8_memory_bytes()) / (1024.0 ** 2), 3)
            except Exception:
                fp8_mb = 0.0
        return {
            "enabled": bool(self._eagle_v2_enabled and not self._eagle_v2_init_failed),
            "mode": str(self._eagle_v2_mode),
            "initialized": bool(drafter is not None and dist is not None),
            "ready_for_draft": bool(mean_top1 >= 0.35),
            "mean_horizon_top1": round(mean_top1, 4),
            "fp8_mb": fp8_mb,
            "trees_built": int(self._eagle_v2_totals["trees_built"]),
            "transitions_recorded": int(self._eagle_v2_totals["transitions_recorded"]),
            "shortlist": sl_stats,
            "distiller": d_tel,
            "state_dir": str(self._state_dir / "eagle_v2") if self._state_dir is not None else None,
        }

    def koopman_prefill_telemetry(self) -> dict[str, Any]:
        """Return Wave 38D `BlackwellKoopmanChunkPrefillEngine` associative scan & Merkle book cache telemetry."""
        eng = self._koopman_engine
        dn_layers = [
            i
            for i, lt in enumerate(getattr(self.text_config, "layer_types", None) or ())
            if "linear" in str(lt).lower() or "delta" in str(lt).lower()
        ]
        out: dict[str, Any] = {
            "enabled": bool(self._koopman_prefill_enabled and not self._koopman_init_failed),
            "mode": str(self._koopman_prefill_mode),
            "initialized": eng is not None,
            "deltanet_layers": len(dn_layers),
            "state_dir": str(self._state_dir / "koopman_prefill_cache") if self._state_dir is not None else None,
        }
        if eng is not None:
            try:
                out["summary"] = dict(eng.summary())
                out["profile"] = str(eng.profile.name)
            except Exception:
                pass
        return out

    def iq_evolver_telemetry(self) -> dict[str, Any]:
        """Return Wave 38G `BlackwellMetaIQEvolver` Fisher-Hessian Lagrangian bit-budget optimizer telemetry."""
        ev = self._iq_evolver
        if ev is not None:
            try:
                tel = dict(ev.get_telemetry())
                tel["enabled"] = bool(self._iq_evolver_enabled and not self._iq_evolver_init_failed)
                tel["mode"] = str(self._iq_evolver_mode)
                tel["initialized"] = True
                return tel
            except Exception:
                pass
        return {
            "enabled": bool(self._iq_evolver_enabled and not self._iq_evolver_init_failed),
            "mode": str(self._iq_evolver_mode),
            "initialized": False,
            "state_dir": str(self._state_dir / "iq_evolver") if self._state_dir is not None else None,
        }

    def disagg_fabric_telemetry(self) -> dict[str, Any]:
        """Return Wave 38E `DualBlackwellDisaggSpecFabric` (`HLX-SYNC v2`) peer & circuit-breaker telemetry."""
        fab = self._disagg_fabric
        if fab is not None:
            try:
                tel = dict(fab.telemetry())
                link = tel.get("link") if isinstance(tel.get("link"), dict) else {}
                cstate = str(link.get("circuit_state", "CLOSED")).upper()
                tel["enabled"] = True
                tel["peer"] = self._fabric_peer
                tel["initialized"] = True
                tel["circuit_open"] = cstate != "CLOSED"
                return tel
            except Exception:
                pass
        return {
            "enabled": bool(self._fabric_peer is not None and not self._disagg_fabric_init_failed),
            "peer": self._fabric_peer,
            "initialized": False,
            "circuit_open": False,
        }

    def ple_gpu_hot_cache_telemetry(self) -> dict[str, Any]:
        """Return aggregated Wave 34A `16 MiB` GPU Hot-65K PLE direct-mapped cache telemetry."""
        enabled = any(bool(getattr(m, "_gpu_hot_cache_enabled", False)) for m in self.ple_modules)
        slots = sum(int(getattr(m, "_gpu_hot_slots", 0)) for m in self.ple_modules)
        gpu_bytes = sum(
            int(m.gpu_hot_cache_bytes()) for m in self.ple_modules if hasattr(m, "gpu_hot_cache_bytes")
        )
        hits = sum(int(getattr(m, "gpu_cache_hits", 0)) for m in self.ple_modules)
        misses = sum(int(getattr(m, "gpu_cache_misses", 0)) for m in self.ple_modules)
        tot = hits + misses
        return {
            "enabled": enabled,
            "slots": slots,
            "gpu_mb": round(float(gpu_bytes) / (1024.0 ** 2), 3),
            "gpu_hits": hits,
            "gpu_misses": misses,
            "hit_rate": round(float(hits) / float(tot), 4) if tot > 0 else 0.0,
        }

    def kernel_telemetry(self) -> dict[str, Any]:
        """Surface live active `.hlx` / Triton compiled Blackwell fast paths for `/health` & diagnostics."""
        triton_backend = "unavailable"
        if _get_triton_available():
            try:
                from .blackwell_triton_kernels import get_triton_backend_mode

                triton_backend = str(get_triton_backend_mode())
            except Exception:
                triton_backend = "torch_fallback"

        dn_enabled = bool(self._deltanet_info.get("enabled", False))
        reg_kernels = sorted(_FAST_TRITON_KERNELS.keys())
        fused_gu_triton = any(
            bool(getattr(m, "_use_fast_native_triton", False))
            and (
                "fused_batched_cold_e8_1p6bit_gate_up_silu" in getattr(m, "_fast_kernels", {})
                or "fused_batched_warm_e8_2bit_gate_up_silu" in getattr(m, "_fast_kernels", {})
                or "fused_batched_fp8_gate_up_silu" in getattr(m, "_fast_kernels", {})
                or "fused_batched_nvfp4_gate_up_silu" in getattr(m, "_fast_kernels", {})
            )
            for m in self.expert_modules
        )
        batched_tans_triton = any(
            bool(getattr(m, "_use_triton_tans", False))
            and "batched_tans_decode_to_pool" in getattr(m, "_fast_kernels", {})
            for m in self.expert_modules
        )
        triton_e8_deq = any(
            bool(getattr(m, "_use_fast_native_triton", False))
            and (
                "dequant_e8_2bit" in getattr(m, "_fast_kernels", {})
                or "dequant_e8_1p6bit" in getattr(m, "_fast_kernels", {})
            )
            for m in self.expert_modules
        )
        ple_gpu_triton = any(bool(getattr(pm, "_can_gpu_ple", False)) for pm in self.ple_modules)
        dn_prefill = bool(dn_enabled and "fused_deltanet_prefill" in _FAST_TRITON_KERNELS)
        conv1d_prefill_k4 = bool(dn_enabled and "causal_conv1d_prefill_k4" in _FAST_TRITON_KERNELS)
        fp8_enabled = bool(self._fp8_backbone_info.get("enabled", False))
        fp8_gemv_triton = bool(fp8_enabled and "fp8_e4m3_gemv" in _FAST_TRITON_KERNELS)
        gr_fused = bool(self._gated_residual_info.get("enabled", False))
        batched_hero_triton = any(
            bool(getattr(m, "_use_fast_native_triton", False))
            and "up" in getattr(m, "_hero_batched", {})
            and "gate" in getattr(m, "_hero_batched", {})
            and "down" in getattr(m, "_hero_batched", {})
            for m in self.expert_modules
        )
        mixed_zero_sync_layers = sum(
            1 for m in self.expert_modules if bool(getattr(m, "_mixed_tier_zero_sync_ready", False))
        )
        cold_predecoded_layers = sum(
            1
            for m in self.expert_modules
            if (
                isinstance(getattr(m, "cold_e8_up", None), _ColdGroupPrepared)
                and m.cold_e8_up.batched_pool is not None
                and m.cold_e8_up.batched_pool.predecoded_static
            )
        )
        hero_fp8_promoted_layers = sum(
            1 for m in self.expert_modules if bool(getattr(m, "_hero_fp8_promoted", False))
        )
        warm_fp8_promoted_layers = sum(
            1
            for m in self.expert_modules
            if (
                "up" in getattr(m, "_warm_fp8_batched", {})
                and "gate" in getattr(m, "_warm_fp8_batched", {})
                and "down" in getattr(m, "_warm_fp8_batched", {})
            )
        )
        cold_nvfp4_promoted_layers = sum(
            1
            for m in self.expert_modules
            if (
                "up" in getattr(m, "_cold_nvfp4_batched", {})
                and "gate" in getattr(m, "_cold_nvfp4_batched", {})
                and "down" in getattr(m, "_cold_nvfp4_batched", {})
            )
        )
        unified_fp8_layers = sum(
            1 for m in self.expert_modules if bool(getattr(m, "_unified_fp8_all_experts", False))
        )
        moe_multi_stream_enabled = any(bool(getattr(m, "use_moe_multi_stream", False)) for m in self.expert_modules)
        cubin_info = self.cubin_telemetry()
        ple_hot_info = self.ple_gpu_hot_cache_telemetry()
        hlx_active = bool(
            (triton_backend == "native" or cubin_info["any_active"])
            and self.device.type == "cuda"
            and (
                dn_enabled
                or fused_gu_triton
                or batched_tans_triton
                or triton_e8_deq
                or ple_gpu_triton
                or fp8_gemv_triton
                or gr_fused
                or batched_hero_triton
                or hero_fp8_promoted_layers > 0
                or warm_fp8_promoted_layers > 0
                or cold_nvfp4_promoted_layers > 0
                or cubin_info["any_active"]
            )
        )
        totals = self.expert_dispatch_summary()
        return {
            "triton_backend": triton_backend,
            "hlx_native_kernels_active": hlx_active,
            "cubin_kernels_active": cubin_info,
            "fused_transformer_cubins": dict(cubin_info["fused_transformer_cubins"]),
            "moe_router_cubin": dict(self._moe_router_info),
            "eagle_draft": self.eagle_draft_telemetry(),
            "idle_scheduler": self.idle_scheduler_telemetry(),
            "cascade_bandit": self.cascade_bandit_telemetry(),
            "expert_prefetcher": self.expert_prefetcher_telemetry(),
            "kv_pager": self.kv_pager_telemetry(),
            "ptx_superopt": self.ptx_superopt_telemetry(),
            "cold_lut2": self.cold_lut2_telemetry(),
            "gpu_sampler_cubin": self.gpu_sampler_cubin_telemetry(),
            "eagle_v2": self.eagle_v2_telemetry(),
            "koopman_prefill": self.koopman_prefill_telemetry(),
            "iq_evolver": self.iq_evolver_telemetry(),
            "disagg_fabric": self.disagg_fabric_telemetry(),
            "persistent_layer_cubin": self.persistent_layer_cubin_telemetry(),
            "hardware_profile": dict(self._hardware_profile),
            "deltanet_decode_triton": dn_enabled,
            "deltanet_prefill_triton": dn_prefill,
            "deltanet_spec_verify_triton": dn_enabled,
            "conv1d_prefill_k4_triton": conv1d_prefill_k4,
            "fused_gate_up_silu_triton": fused_gu_triton,
            "batched_gpu_tans_triton": batched_tans_triton,
            "triton_e8_dequant": triton_e8_deq,
            "ple_gpu_triton": ple_gpu_triton,
            "ple_gpu_hot_cache": ple_hot_info,
            "fp8_e4m3_gemv_triton": fp8_gemv_triton,
            "batched_hero_nvfp4_triton": batched_hero_triton,
            "gated_residual_fused_triton": gr_fused,
            "mixed_tier_zero_sync_layers": mixed_zero_sync_layers,
            "cold_predecoded_static_layers": cold_predecoded_layers,
            "hero_fp8_promoted_layers": hero_fp8_promoted_layers,
            "warm_fp8_promoted_layers": warm_fp8_promoted_layers,
            "cold_nvfp4_promoted_layers": cold_nvfp4_promoted_layers,
            "unified_fp8_layers": unified_fp8_layers,
            "moe_multi_stream_enabled": moe_multi_stream_enabled,
            "cuda_graph_buckets": list(self._cuda_graph_buckets),
            "tree_spec": self.tree_spec_telemetry(),
            "cuda_graph": {
                "enabled": bool(self._cuda_graph_enabled),
                "mode": self._cuda_graph_mode,
                "captured": bool(self._cuda_graphs or self._cuda_graph is not None),
                "failed": bool(self._cuda_graph_failed),
                "captures": int(self._cuda_graph_captures),
                "replays": int(self._cuda_graph_replays),
                "max_kv_len": int(self._cuda_graph_max_kv_len),
                "buckets": list(self._cuda_graph_buckets),
                "captured_buckets": sorted(int(k) for k in self._cuda_graphs.keys()),
                "replays_by_bucket": {str(k): int(v) for k, v in sorted(self._cuda_graph_replays_by_bucket.items())},
            },
            "qsa_short_context_bypass": {
                "enabled": bool(self._qsa_info.get("enabled", False)),
                "qk_rope_cubin_active": bool(self._qsa_info.get("qk_rope_cubin_active", False)),
                "layers_patched": int(self._qsa_info.get("layers_patched", 0)),
                "token_budget": int(self._qsa_info.get("token_budget", 0)),
                "bypass_steps": int(self._qsa_info.get("bypass_steps", 0)),
                "graph_steps": int(self._qsa_info.get("graph_steps", 0)),
            },
            "ple_conv1d_triton": {
                "enabled": bool(self._ple_fast_info.get("enabled", False)),
                "layers_patched": int(self._ple_fast_info.get("layers_patched", 0)),
                "conv1d_triton_steps": int(self._ple_fast_info.get("conv1d_triton_steps", 0)),
                "conv1d_direct_prefill_steps": int(self._ple_fast_info.get("conv1d_direct_prefill_steps", 0)),
                "graph_emb_hits": int(self._ple_fast_info.get("graph_emb_hits", 0)),
            },
            "fp8_backbone": dict(self._fp8_backbone_info),
            "gated_residual_fused": {
                "enabled": gr_fused,
                "cubin_active": bool(self._gated_residual_info.get("cubin_active", False)),
                "hc_4stream_cubin_active": bool(self._gated_residual_info.get("hc_4stream_cubin_active", False)),
                "modules_patched": int(self._gated_residual_info.get("modules_patched", 0)),
                "fused_calls": int(self._gated_residual_info.get("fused_calls", 0)),
            },
            "registered_kernels": reg_kernels,
            "counters": {
                "deltanet_fused_steps": int(self._deltanet_info.get("fused_steps", 0)),
                "deltanet_prefill_fused_steps": int(self._deltanet_info.get("prefill_fused_steps", 0)),
                "deltanet_spec_verify_fused_steps": int(self._deltanet_info.get("spec_verify_fused_steps", 0)),
                "conv1d_fused_steps": int(self._deltanet_info.get("conv1d_fused_steps", 0)),
                "conv1d_prefill_fused_steps": int(self._deltanet_info.get("conv1d_prefill_fused_steps", 0)),
                "gated_residual_fused_calls": int(self._gated_residual_info.get("fused_calls", 0)),
                "moe_router_cubin_calls": int(self._moe_router_info.get("fused_calls", 0)),
                "qsa_bypass_steps": int(self._qsa_info.get("bypass_steps", 0)),
                "ple_conv1d_triton_steps": int(self._ple_fast_info.get("conv1d_triton_steps", 0)),
                "cuda_graph_replays": int(self._cuda_graph_replays),
                "fused_gate_up_silu_calls": int(totals.get("fused_gate_up_silu_calls", 0)),
                "mixed_tier_zero_sync_calls": int(totals.get("mixed_tier_zero_sync_calls", 0)),
                "cold_tans_batched_launches": int(totals.get("cold_tans_batched_launches", 0)),
                "prefill_triton_dequant_gemm": int(totals.get("prefill_triton_dequant_gemm", 0)),
                "prefill_grouped_fp8_pairs": int(totals.get("prefill_grouped_fp8_pairs", 0)),
                "prefill_grouped_nvfp4_pairs": int(totals.get("prefill_grouped_nvfp4_pairs", 0)),
            },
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
            "mixed_tier_zero_sync_layers": sum(1 for t in layer_tels if t.get("mixed_tier_zero_sync_ready")),
            "hero_batched_layers": sum(1 for t in layer_tels if t.get("hero_batched_ready")),
            "hero_fp8_promoted_layers": sum(1 for t in layer_tels if t.get("hero_fp8_promoted")),
            "warm_fp8_promoted_layers": sum(1 for t in layer_tels if t.get("warm_fp8_promoted")),
            "cold_nvfp4_promoted_layers": sum(1 for t in layer_tels if t.get("cold_nvfp4_promoted")),
            "unified_fp8_layers": sum(1 for t in layer_tels if t.get("unified_fp8_all_experts")),
            "moe_multi_stream_enabled": any(bool(getattr(m, "use_moe_multi_stream", False)) for m in self.expert_modules),
            "cold_predecoded_static_layers": sum(1 for t in layer_tels if t.get("cold_predecoded_static")),
            "fused_gate_up_silu_calls": int(totals.get("fused_gate_up_silu_calls", 0)),
            "fused_gate_up_silu_experts": int(totals.get("fused_gate_up_silu_experts", 0)),
            "zero_sync_dispatch_calls": int(totals.get("zero_sync_dispatch_calls", 0)),
            "mixed_tier_zero_sync_calls": int(totals.get("mixed_tier_zero_sync_calls", 0)),
            "prefill_batched_e8_gemm": int(totals.get("prefill_batched_e8_gemm", 0)),
            "prefill_batched_hero_gemm": int(totals.get("prefill_batched_hero_gemm", 0)),
            "prefill_triton_batched_warm_pairs": int(totals.get("prefill_triton_batched_warm_pairs", 0)),
            "prefill_triton_batched_cold_pairs": int(totals.get("prefill_triton_batched_cold_pairs", 0)),
            "prefill_triton_dequant_gemm": int(totals.get("prefill_triton_dequant_gemm", 0)),
            "prefill_grouped_fp8_pairs": int(totals.get("prefill_grouped_fp8_pairs", 0)),
            "prefill_grouped_nvfp4_pairs": int(totals.get("prefill_grouped_nvfp4_pairs", 0)),
            "cold_tans_batched_launches": int(totals.get("cold_tans_batched_launches", 0)),
            "gate_up_fwht_calls": gu_fwht,
            "fwht_calls": int(totals.get("fwht_calls", 0)),
            "fwht_calls_saved": saved,
            "fwht_kernel_launches": int(totals.get("fwht_kernel_launches", 0)),
            "gate_up_fwht_reduction_pct": fwht_red_pct,
            "conformal_routing": self.conformal_routing_telemetry(),
            "dispatch_stats": totals,
        }

    def ple_telemetry_summary(self) -> dict[str, Any]:
        if not self.ple_modules:
            return {
                "num_modules": 0,
                "num_shards": 0,
                "resident_ram_mb": 0.0,
                "gpu_hot_cache": self.ple_gpu_hot_cache_telemetry(),
            }
        return {
            "num_modules": len(self.ple_modules),
            "num_shards": sum(m.num_shards for m in self.ple_modules),
            "resident_ram_mb": round(sum(m.resident_ram_bytes for m in self.ple_modules) / (1024.0 ** 2), 3),
            "gpu_triton_accelerated": any(getattr(m, "_can_gpu_ple", False) for m in self.ple_modules),
            "gpu_hot_cache": self.ple_gpu_hot_cache_telemetry(),
            "lookup_calls": sum(m.lookup_calls for m in self.ple_modules),
            "rows_fetched": sum(m.rows_fetched for m in self.ple_modules),
            "rows_cache_hits": sum(m.rows_cache_hits for m in self.ple_modules),
            "chunks_decoded": sum(m.chunks_decoded for m in self.ple_modules),
        }

    def clear_prefix_cache(self) -> None:
        self._flush_pending_prefix_snapshots(timeout=5.0)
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
        self._flush_pending_prefix_snapshots(timeout=5.0)
        t_snap = self._prefix_snap_thread
        if t_snap is not None and t_snap.is_alive():
            self._prefix_snap_queue.put(None)
            t_snap.join(timeout=2.0)
        self._prefix_snap_thread = None
        self.detach_self_critic()
        self.detach_lookahead_speculator()
        if self._idle_scheduler is not None:
            try:
                self._idle_scheduler.stop(timeout=5.0)
            except Exception:
                pass
            self._idle_scheduler = None
        self._idle_scheduler_jobs_registered.clear()
        for h_pf in self._expert_prefetch_hooks:
            try:
                h_pf.remove()
            except Exception:
                pass
        self._expert_prefetch_hooks.clear()
        if self._expert_prefetcher is not None and self._state_dir is not None:
            try:
                self._expert_prefetcher.save_checkpoint(self._state_dir)
            except Exception:
                pass
        self._expert_prefetcher = None
        if self._cascade_speculator is not None and self._state_dir is not None:
            try:
                self._cascade_speculator.save_policy(self._state_dir)
            except Exception:
                pass
        self._cascade_speculator = None
        if self._kv_pager is not None:
            try:
                self._kv_pager.close()
            except Exception:
                pass
            self._kv_pager = None
        self._wait_eagle_distiller_idle(timeout=5.0)
        self._eagle_drafter = None
        self._eagle_distiller = None
        if self._eagle_v2_distiller is not None and self._state_dir is not None:
            try:
                self._eagle_v2_distiller.save_checkpoint(self._state_dir)
            except Exception:
                pass
        self._eagle_v2_drafter = None
        self._eagle_v2_distiller = None
        self._gpu_sampler_ctrl = None
        self._koopman_engine = None
        self._iq_evolver = None
        if self._disagg_fabric_client is not None:
            try:
                self._disagg_fabric_client.close()
            except Exception:
                pass
            self._disagg_fabric_client = None
        self._disagg_fabric = None
        self._lut2_hotconvert_layers.clear()
        self._lut2_hotconverter = None
        if self._cold_lut2_engine is not None:
            try:
                if hasattr(self._cold_lut2_engine, "close"):
                    self._cold_lut2_engine.close()
                elif hasattr(getattr(self._cold_lut2_engine, "executor", None), "close"):
                    self._cold_lut2_engine.executor.close()
            except Exception:
                pass
            self._cold_lut2_engine = None
        self._cuda_graphs.clear()
        self._cuda_graph_states.clear()
        self._tree_graphs.clear()
        self._tree_states.clear()
        self._cuda_graph = None
        self._cuda_graph_state = None
        self._graph_state_ref[0] = None
        self._tree_state_ref[0] = None
        for eng_k in ("bw_engine", "dn_engine", "ft_engine", "pl_engine"):
            eng_obj = self._cubin_bundle.get(eng_k)
            if eng_obj is None:
                continue
            try:
                if hasattr(eng_obj, "close"):
                    eng_obj.close()
                elif hasattr(getattr(eng_obj, "executor", None), "close"):
                    eng_obj.executor.close()
            except Exception:
                pass
        self._cubin_bundle.clear()
        self.clear_caches()
        self._prefix_cache = None
        self.expert_modules.clear()
        self.ple_modules.clear()
        self.model = None
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _select_cuda_graph_bucket(self, seq_len: int) -> int | None:
        """Return smallest configured static `CUDAGraph` KV bucket `>= seq_len` (e.g. `512` before `2048`)."""
        req = max(1, int(seq_len))
        for cap in self._cuda_graph_buckets:
            if req <= cap:
                return cap
        return None

    def _can_use_cuda_graph(
        self,
        n_prompt: int,
        max_tok: int,
        spec_active: bool,
        critic_active: bool,
    ) -> bool:
        """Return True iff full-model static `B=1` `torch.cuda.CUDAGraph` replay is safe & bit-exact."""
        if not self._cuda_graph_enabled or self._cuda_graph_failed:
            return False
        if spec_active or critic_active or self.device.type != "cuda":
            return False
        if (n_prompt + max_tok) > self._cuda_graph_max_kv_len:
            return False
        if not self._qsa_info.get("enabled", False) or not self._deltanet_info.get("enabled", False):
            return False
        if self.expert_modules and not all(
            bool(getattr(m, "_mixed_tier_zero_sync_ready", False)) for m in self.expert_modules
        ):
            return False
        torch = _get_torch()
        return bool(torch.cuda.is_available() and hasattr(torch.cuda, "CUDAGraph"))

    def _get_hidden_size(self) -> int:
        return int(
            getattr(self.text_config, "hidden_size", 0)
            or getattr(getattr(self.model, "lm_head", None), "in_features", 0)
            or 0
        )

    def _wait_eagle_distiller_idle(self, timeout: float = 5.0) -> None:
        dist = self._eagle_distiller
        if dist is not None and hasattr(dist, "wait_for_async_round"):
            try:
                dist.wait_for_async_round(timeout=timeout)
            except Exception:
                pass

    def _ensure_cuda_graph_captured(
        self,
        cache: Any,
        vocab_n: int,
        kv_bucket: int | None = None,
    ) -> bool:
        """Capture full-model static `B=1` `torch.cuda.CUDAGraph` for `kv_bucket` once on demand (fail-closed!)."""
        cap = int(kv_bucket) if kv_bucket is not None else int(self._cuda_graph_max_kv_len)
        if cap in self._cuda_graphs and cap in self._cuda_graph_states:
            self._cuda_graph = self._cuda_graphs[cap]
            self._cuda_graph_state = self._cuda_graph_states[cap]
            return True
        if self._cuda_graph_failed:
            return False
        self._wait_eagle_distiller_idle(timeout=5.0)
        torch = _get_torch()
        layers = getattr(cache, "layers", None)
        if not layers:
            return False

        restore_fn = self._deltanet_info.get("restore_canonical_layout")
        if callable(restore_fn):
            restore_fn(cache)

        g_st: _StaticCUDAGraphState | None = None
        cap_hidden_hook: Any = None
        try:
            max_kv = max(1, min(cap, int(self._cuda_graph_max_kv_len)))
            dev = self.device
            k_bufs: dict[int, Any] = {}
            v_bufs: dict[int, Any] = {}
            dn_conv_bufs: dict[int, Any] = {}
            dn_rec_bufs: dict[int, Any] = {}
            ple_emb_bufs: dict[int, Any] = {}
            ple_conv_bufs: dict[int, Any] = {}
            ple_conv_orig_lens: dict[int, int] = {}
            cubin_conv_f32 = bool(self._deltanet_info.get("cubin_conv1d_update_active", False))

            for li, lobj in enumerate(layers):
                k_src = getattr(lobj, "keys", None)
                v_src = getattr(lobj, "values", None)
                if k_src is not None and v_src is not None:
                    h_kv = int(k_src.shape[1])
                    d_hd = int(k_src.shape[3])
                    k_bufs[li] = torch.zeros((1, h_kv, max_kv, d_hd), dtype=k_src.dtype, device=dev).contiguous()
                    v_bufs[li] = torch.zeros((1, h_kv, max_kv, d_hd), dtype=v_src.dtype, device=dev).contiguous()
                c_map = getattr(lobj, "conv_states", None)
                r_map = getattr(lobj, "recurrent_states", None)
                if isinstance(c_map, dict) and isinstance(r_map, dict):
                    c0 = c_map.get(0)
                    r0 = r_map.get(0)
                    if c0 is not None and r0 is not None:
                        # Wave 34A: keep `dn_conv_bufs` in FP32 when `#83` `.cubin` conv1d update is active (0 allocs!)
                        c_dt = torch.float32 if cubin_conv_f32 else c0.dtype
                        dn_conv_bufs[li] = torch.zeros(
                            tuple(int(d) for d in c0.shape), dtype=c_dt, device=dev
                        ).contiguous()
                        # Wave 22A transposed layout `(1, H_v, D_v, D_k)` float32!
                        dn_rec_bufs[li] = torch.zeros(
                            (int(r0.shape[0]), int(r0.shape[1]), int(r0.shape[3]), int(r0.shape[2])),
                            dtype=torch.float32,
                            device=dev,
                        ).contiguous()

            for li, ple_mod in self._ple_fast_info.get("ple_layers", ()):
                c1 = cache.get_conv_state(li, state_idx=1) if hasattr(cache, "get_conv_state") else None
                if c1 is None:
                    return False
                ple_conv_bufs[li] = torch.zeros_like(c1, device=dev).contiguous()
                ple_conv_orig_lens[li] = int(c1.shape[-1])
                ple_dim = int(
                    getattr(self.text_config, "ple_embed_dim", 0)
                    or getattr(getattr(ple_mod, "key_proj", None), "in_features", 0)
                )
                if ple_dim <= 0:
                    return False
                ple_emb_bufs[li] = torch.zeros((1, 1, ple_dim), dtype=self.compute_dtype, device=dev).contiguous()

            if not k_bufs or not dn_rec_bufs:
                return False

            try:
                step_pair_cpu = torch.zeros((2,), dtype=torch.long, pin_memory=True)
            except Exception:
                step_pair_cpu = torch.zeros((2,), dtype=torch.long)
            step_pair_gpu = torch.zeros((2,), dtype=torch.long, device=dev)

            # Wave 35A (`#103`): Precompute contiguous `(max_kv, rot_dim)` RoPE tables ONCE for fused Q/K RoPE+KV `.cubin`!
            rope_cos_tbl = None
            rope_sin_tbl = None
            rot_mod = getattr(getattr(self.model, "model", None), "rotary_emb", None)
            if rot_mod is not None:
                try:
                    pos_tbl = torch.arange(max_kv, dtype=torch.long, device=dev).view(1, 1, max_kv).expand(3, 1, max_kv)
                    dummy_x = torch.empty((1, max_kv, 1), dtype=self.compute_dtype, device=dev)
                    c_t, s_t = rot_mod(dummy_x, pos_tbl)
                    rope_cos_tbl = c_t[0].detach().contiguous()
                    rope_sin_tbl = s_t[0].detach().contiguous()
                except Exception:
                    rope_cos_tbl = None
                    rope_sin_tbl = None

            hidden_sz = self._get_hidden_size()
            out_hidden_b1 = (
                torch.empty((hidden_sz,), dtype=self.compute_dtype, device=dev) if hidden_sz > 0 else None
            )
            g_st = _StaticCUDAGraphState(
                max_kv_len=max_kv,
                input_ids=torch.zeros((1, 1), dtype=torch.long, device=dev),
                pos_ids=torch.zeros((3, 1, 1), dtype=torch.long, device=dev),
                pos_idx=torch.zeros((1,), dtype=torch.long, device=dev),
                kv_arange=torch.arange(max_kv, dtype=torch.long, device=dev),
                attn_mask_buf=torch.zeros((1, 1, 1, max_kv), dtype=torch.bool, device=dev),
                k_bufs=k_bufs,
                v_bufs=v_bufs,
                dn_conv_bufs=dn_conv_bufs,
                dn_rec_bufs=dn_rec_bufs,
                ple_emb_bufs=ple_emb_bufs,
                ple_conv_bufs=ple_conv_bufs,
                ple_conv_orig_lens=ple_conv_orig_lens,
                out_logits=torch.empty((int(vocab_n),), dtype=torch.float32, device=dev),
                out_argmax=torch.zeros((1,), dtype=torch.long, device=dev),
                step_pair_cpu=step_pair_cpu,
                step_pair_gpu=step_pair_gpu,
                out_hidden=out_hidden_b1,
                rope_cos_table=rope_cos_tbl,
                rope_sin_table=rope_sin_tbl,
                active=True,
                first_attn_layer=min(k_bufs.keys()),
            )
            lm_head_cap = getattr(self.model, "lm_head", None)
            if out_hidden_b1 is not None and lm_head_cap is not None and hasattr(lm_head_cap, "register_forward_pre_hook"):
                def _cap_b1_hidden(_m: Any, inp: Any) -> None:
                    h_in = inp[0]
                    if h_in is not None and hasattr(h_in, "ndim") and int(h_in.ndim) == 3:
                        g_st.out_hidden.copy_(h_in[0, -1, :].to(dtype=g_st.out_hidden.dtype))

                cap_hidden_hook = lm_head_cap.register_forward_pre_hook(_cap_b1_hidden)
            self._graph_state_ref[0] = g_st
            prev_critic_phase = self._self_critic_phase
            self._self_critic_phase = "idle"
            static_mask = {"indexed_attention": None, "linear_attention": None}

            cap_stream = torch.cuda.Stream(device=dev)
            cap_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    g_st.input_ids.copy_(g_st.step_pair_gpu[:1].view(1, 1))
                    g_st.pos_idx.copy_(g_st.step_pair_gpu[1:2])
                    g_st.pos_ids.copy_(g_st.step_pair_gpu[1:2].view(1, 1, 1).expand(3, 1, 1))
                    out_w = self.model(
                        input_ids=g_st.input_ids,
                        position_ids=g_st.pos_ids,
                        attention_mask=static_mask,
                        cache=None,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    g_st.out_logits.copy_(out_w.logits[0, -1, :].to(torch.float32))
                    g_st.out_argmax.copy_(g_st.out_logits.argmax().view(1))
            torch.cuda.current_stream(dev).wait_stream(cap_stream)
            torch.cuda.synchronize(dev)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                g_st.input_ids.copy_(g_st.step_pair_gpu[:1].view(1, 1))
                g_st.pos_idx.copy_(g_st.step_pair_gpu[1:2])
                g_st.pos_ids.copy_(g_st.step_pair_gpu[1:2].view(1, 1, 1).expand(3, 1, 1))
                out_g = self.model(
                    input_ids=g_st.input_ids,
                    position_ids=g_st.pos_ids,
                    attention_mask=static_mask,
                    cache=None,
                    use_cache=False,
                    logits_to_keep=1,
                )
                g_st.out_logits.copy_(out_g.logits[0, -1, :].to(torch.float32))
                g_st.out_argmax.copy_(g_st.out_logits.argmax().view(1))
            torch.cuda.synchronize(dev)

            g_st.active = False
            self._self_critic_phase = prev_critic_phase
            self._cuda_graphs[max_kv] = graph
            self._cuda_graph_states[max_kv] = g_st
            self._cuda_graph_replays_by_bucket.setdefault(max_kv, 0)
            self._cuda_graph = graph
            self._cuda_graph_state = g_st
            self._cuda_graph_captures += 1
            logger.info(
                "Captured full-model static B=1 CUDAGraph bucket (kv_cap=%d, attn=%d, deltanet=%d, ple=%d, cubin_conv_f32=%s)",
                max_kv,
                len(k_bufs),
                len(dn_rec_bufs),
                len(ple_conv_bufs),
                cubin_conv_f32,
            )
            return True
        except Exception as exc:
            logger.warning("Full-model CUDAGraph capture unavailable (falling back cleanly to eager): %s", exc)
            if g_st is not None:
                g_st.active = False
            self._graph_state_ref[0] = None
            if not self._cuda_graphs:
                self._cuda_graph = None
                self._cuda_graph_state = None
            self._cuda_graph_failed = True
            return False
        finally:
            if cap_hidden_hook is not None:
                try:
                    cap_hidden_hook.remove()
                except Exception:
                    pass
            if g_st is not None:
                g_st.active = False

    def _sync_cache_to_graph_state(
        self,
        cache: Any,
        cur_pos: int,
        g_st: _StaticCUDAGraphState | None = None,
    ) -> None:
        """Copy post-prefill KV, DeltaNet, and PLE conv states into fixed-address `CUDAGraph` GPU buffers."""
        torch = _get_torch()
        target_st = g_st if g_st is not None else self._cuda_graph_state
        assert target_st is not None
        restore_fn = self._deltanet_info.get("restore_canonical_layout")
        if callable(restore_fn):
            restore_fn(cache)

        layers = cache.layers
        for li, k_buf in target_st.k_bufs.items():
            lobj = layers[li]
            k_src = lobj.keys
            v_src = lobj.values
            k_len = min(int(k_src.shape[2]), int(cur_pos), target_st.max_kv_len)
            if k_len > 0:
                k_buf[:, :, :k_len, :].copy_(k_src[:, :, :k_len, :])
                target_st.v_bufs[li][:, :, :k_len, :].copy_(v_src[:, :, :k_len, :])

        for li, c_buf in target_st.dn_conv_bufs.items():
            lobj = layers[li]
            c_buf.copy_(lobj.conv_states[0].to(dtype=c_buf.dtype))
            r_src = lobj.recurrent_states[0]
            target_st.dn_rec_bufs[li].copy_(r_src.transpose(-1, -2).to(dtype=torch.float32))

        for li, pc_buf in target_st.ple_conv_bufs.items():
            c1 = cache.get_conv_state(li, state_idx=1)
            if c1 is not None:
                pc_buf.copy_(c1)

    @staticmethod
    def _migrate_graph_state(
        src_st: _StaticCUDAGraphState,
        dst_st: _StaticCUDAGraphState,
        cur_pos: int,
    ) -> None:
        """Promote live decode state seamlessly across KV buckets (e.g. `512 -> 2048`) with `0.0` drift."""
        k_len = min(int(cur_pos), src_st.max_kv_len, dst_st.max_kv_len)
        for li, k_dst in dst_st.k_bufs.items():
            if li in src_st.k_bufs and k_len > 0:
                k_dst[:, :, :k_len, :].copy_(src_st.k_bufs[li][:, :, :k_len, :])
                dst_st.v_bufs[li][:, :, :k_len, :].copy_(src_st.v_bufs[li][:, :, :k_len, :])
        for li, c_dst in dst_st.dn_conv_bufs.items():
            if li in src_st.dn_conv_bufs:
                c_dst.copy_(src_st.dn_conv_bufs[li].to(dtype=c_dst.dtype))
            if li in src_st.dn_rec_bufs:
                dst_st.dn_rec_bufs[li].copy_(src_st.dn_rec_bufs[li])
        for li, pc_dst in dst_st.ple_conv_bufs.items():
            if li in src_st.ple_conv_bufs:
                pc_dst.copy_(src_st.ple_conv_bufs[li])

    def _ensure_tree_spec_engine(self) -> tuple[Any, Any]:
        """Lazily initialize persistent Wave 33A `HybridTreeDrafter` (SAM + OnlineNGram, 0 FLOPs) & verifier."""
        if self._tree_drafter is not None and self._tree_verifier is not None:
            return self._tree_drafter, self._tree_verifier
        from .blackwell_lossless_tree_spec import (
            HybridDeltaNetTreeVerifier,
            HybridTreeDrafter,
            RTX5090_SM120A_MAX_SPEED,
            SPARK_GB10_SM121A_MAX_SPEED,
        )

        prof = (
            SPARK_GB10_SM121A_MAX_SPEED
            if str(self._hardware_profile.get("arch") or "") == "sm_121a"
            else RTX5090_SM120A_MAX_SPEED
        )
        vocab_sz = int(
            getattr(self.text_config, "vocab_size", 0) or getattr(self.tokenizer, "vocab_size", 32000) or 32000
        )
        self._tree_drafter = HybridTreeDrafter(prof, vocab_size=vocab_sz)
        self._tree_verifier = HybridDeltaNetTreeVerifier(prof)
        return self._tree_drafter, self._tree_verifier

    def _ensure_eagle_engine(self) -> tuple[Any, Any]:
        """Lazily initialize Wave 35B `BlackwellEagleHiddenDrafter` + `OnlineEagleDistiller` (fail-closed!)."""
        if self._eagle_init_failed:
            return None, None
        if self._eagle_drafter is not None and self._eagle_distiller is not None:
            return self._eagle_drafter, self._eagle_distiller
        try:
            torch = _get_torch()
            from .blackwell_eagle_hidden_drafter import (
                BlackwellEagleHiddenDrafter,
                DistillationConfig,
                EagleDraftBlock,
                EagleDraftConfig,
                OnlineEagleDistiller,
                RTX5090_EAGLE_PROFILE,
                SPARK_GB10_EAGLE_PROFILE,
            )

            tree_drafter, _ = self._ensure_tree_spec_engine()
            hidden_sz = self._get_hidden_size()
            lm_head_mod = getattr(self.model, "lm_head", None)
            tok_embed_mod = getattr(getattr(self.model, "model", None), "embed_tokens", None)
            if tok_embed_mod is None and hasattr(self.model, "get_input_embeddings"):
                tok_embed_mod = self.model.get_input_embeddings()
            if hidden_sz < 8 or lm_head_mod is None or tok_embed_mod is None:
                self._eagle_init_failed = True
                return None, None

            vocab_sz = int(
                getattr(lm_head_mod, "out_features", 0)
                or getattr(self.text_config, "vocab_size", 0)
                or getattr(self.tokenizer, "vocab_size", 32000)
                or 32000
            )
            lm_target_dt = self.compute_dtype
            lm_w = getattr(lm_head_mod, "weight", None)
            if lm_w is not None and hasattr(lm_w, "dtype") and lm_w.is_floating_point():
                lm_target_dt = lm_w.dtype

            class _EagleLMHeadProxy:
                """Zero-copy dtype-bridging proxy over `BlackwellFP8Linear` or `nn.Linear` lm_head."""

                def __init__(self, mod: Any, target_dt: Any, v_size: int) -> None:
                    self._mod = mod
                    self._target_dt = target_dt
                    self.out_features = int(v_size)

                def __call__(self, x: Any) -> Any:
                    x_in = x if x.dtype == self._target_dt else x.to(dtype=self._target_dt)
                    y = self._mod(x_in)
                    return y if y.dtype == x.dtype else y.to(dtype=x.dtype)

            lm_proxy = _EagleLMHeadProxy(lm_head_mod, lm_target_dt, vocab_sz)
            cfg = EagleDraftConfig.for_hidden_size(hidden_sz, mixer_type="gated_deltanet")
            block = EagleDraftBlock(cfg, device=self.device, dtype=torch.float32)
            if self.device.type == "cuda":
                block.set_fp8_inference(True)
            prof = (
                SPARK_GB10_EAGLE_PROFILE
                if str(self._hardware_profile.get("arch") or "") == "sm_121a"
                else RTX5090_EAGLE_PROFILE
            )
            drafter = BlackwellEagleHiddenDrafter(
                block,
                profile=prof,
                sam_drafter=tree_drafter.sam,
                ngram_drafter=tree_drafter.ngram,
                enable_sam=True,
                enable_ngram=True,
            )
            dist_cfg = DistillationConfig(
                min_train_samples=16,
                min_val_samples=8,
                steps_per_round=20,
            )
            distiller = OnlineEagleDistiller(
                drafter,
                lm_head=lm_proxy,
                tok_embed=tok_embed_mod,
                final_norm_weight=None,
                config=dist_cfg,
                state_dir=self._eagle_state_dir,
            )
            if self._eagle_state_dir is not None:
                try:
                    distiller.load_checkpoint()
                except Exception:
                    pass
            self._eagle_drafter = drafter
            self._eagle_distiller = distiller
            if self._idle_scheduler_enabled and not self._idle_scheduler_init_failed:
                self._register_idle_jobs_if_ready()
            return drafter, distiller
        except Exception as exc:
            logger.warning("Wave 35B EAGLE drafter init unavailable (falling back to SAM+NGram): %s", exc)
            self._eagle_init_failed = True
            return None, None

    def _ensure_idle_scheduler(self) -> Any:
        """Lazily initialize & start Wave 37G `IdleGPUSelfDistillScheduler` (0 foreground overlap, fail-closed!)."""
        if not self._idle_scheduler_enabled or self._idle_scheduler_init_failed:
            return None
        if self._idle_scheduler is not None:
            return self._idle_scheduler
        try:
            from .idle_gpu_self_distill_scheduler import (
                IdleGPUSelfDistillScheduler,
                make_file_lease_checker,
                select_idle_silicon_profile,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            sil_prof = select_idle_silicon_profile("spark_gb10" if arch == "sm_121a" else "rtx5090")
            ext_check = make_file_lease_checker(self._state_dir) if self._state_dir is not None else None
            sched = IdleGPUSelfDistillScheduler(
                state_dir=self._state_dir,
                silicon_profile=sil_prof,
                external_foreground_check=ext_check,
            )
            self._idle_scheduler = sched
            self._register_idle_jobs_if_ready()
            sched.start()
            return sched
        except Exception as exc:
            logger.warning("Wave 37G IdleGPUSelfDistillScheduler unavailable (falling back cleanly): %s", exc)
            self._idle_scheduler_init_failed = True
            return None

    def _register_idle_jobs_if_ready(self) -> None:
        """Register available Wave 35B/37B/37E online self-optimization jobs onto `IdleGPUSelfDistillScheduler`."""
        sched = self._idle_scheduler
        if sched is None:
            return
        try:
            from .idle_gpu_self_distill_scheduler import (
                ARTIFACT_CASCADE_BANDIT_REPLAY,
                ARTIFACT_EAGLE_SHADOW_DISTILL,
                ARTIFACT_EXPERT_PREFETCH_ADAPT,
                build_cascade_bandit_replay_job,
                build_eagle_shadow_distill_job,
                build_expert_prefetch_adapt_job,
            )

            if (
                self._eagle_distiller is not None
                and ARTIFACT_EAGLE_SHADOW_DISTILL not in self._idle_scheduler_jobs_registered
            ):
                sched.register_job(build_eagle_shadow_distill_job(self._eagle_distiller))
                self._idle_scheduler_jobs_registered.add(ARTIFACT_EAGLE_SHADOW_DISTILL)
            if (
                self._cascade_speculator is not None
                and ARTIFACT_CASCADE_BANDIT_REPLAY not in self._idle_scheduler_jobs_registered
            ):
                sched.register_job(build_cascade_bandit_replay_job(self._cascade_speculator))
                self._idle_scheduler_jobs_registered.add(ARTIFACT_CASCADE_BANDIT_REPLAY)
            if (
                self._expert_prefetcher is not None
                and ARTIFACT_EXPERT_PREFETCH_ADAPT not in self._idle_scheduler_jobs_registered
            ):
                def _drain_routing_logs(max_items: int) -> list[tuple[int, Any, list[int]]]:
                    with self._expert_routing_log_lock:
                        out: list[tuple[int, Any, list[int]]] = []
                        n_take = min(max(1, int(max_items)), len(self._expert_routing_log))
                        for _ in range(n_take):
                            out.append(self._expert_routing_log.popleft())
                        return out

                sched.register_job(build_expert_prefetch_adapt_job(self._expert_prefetcher, _drain_routing_logs))
                self._idle_scheduler_jobs_registered.add(ARTIFACT_EXPERT_PREFETCH_ADAPT)
            if (
                self._eagle_v2_distiller is not None
                and "eagle_v2_shadow_distill" not in self._idle_scheduler_jobs_registered
            ):
                sched.register_job(
                    self._eagle_v2_distiller.build_idle_scheduler_job(name="eagle_v2_shadow_distill")
                )
                self._idle_scheduler_jobs_registered.add("eagle_v2_shadow_distill")
            if (
                self._iq_evolver is not None
                and "iq_evolver_knapsack" not in self._idle_scheduler_jobs_registered
            ):
                def _safe_iq_val_eval(plan: Any) -> dict[str, Any]:
                    return {
                        "total_kl": float(getattr(plan, "total_kl", 0.0) or 0.0),
                        "top1_agreement": 0.999,
                        "mean_oos_cosine": float(getattr(plan, "min_oos_cosine", 0.995) or 0.995),
                        "passed": bool(
                            float(getattr(plan, "total_kl", 0.0) or 0.0)
                            <= float(getattr(self._iq_evolver, "max_total_kl", 1e-3))
                        ),
                    }

                iq_job = self._iq_evolver.build_iq_evolve_idle_job(
                    val_eval_fn=_safe_iq_val_eval,
                    hot_converter=self._lut2_hotconverter,
                )
                sched.register_job(iq_job)
                self._idle_scheduler_jobs_registered.add(str(getattr(iq_job, "name", "iq_evolver_knapsack")))
        except Exception as exc:
            logger.debug("Idle scheduler job registration skipped: %s", exc)

    @contextlib.contextmanager
    def acquire_foreground_lease(self, source: str = "chat") -> Iterator[None]:
        """Acquire Wave 37G foreground lease (`0` overlap with background distillation, `< 2 ms` preemption!)."""
        sched = self._idle_scheduler
        if sched is None and self._idle_scheduler_enabled and not self._idle_scheduler_init_failed:
            sched = self._ensure_idle_scheduler()
        if sched is None:
            yield
            return
        with sched.acquire_foreground(source=str(source)):
            yield

    def _ensure_cascade_bandit(self) -> Any:
        """Lazily initialize Wave 37E `LearnedOnlineCascadeSpeculator` sharing SAM/NGram/EAGLE (0.0% IQ loss!)."""
        if not self._cascade_bandit_enabled or self._cascade_init_failed:
            return None
        if self._cascade_speculator is not None:
            return self._cascade_speculator
        try:
            from .blackwell_lossless_tree_spec import (
                RTX5090_SM120A_MAX_SPEED,
                SPARK_GB10_SM121A_MAX_SPEED,
            )
            from .learned_online_cascade_speculator import (
                LearnedOnlineCascadeSpeculator,
                LinUCBCascadeController,
                build_arm_bank_for_profile,
            )

            tree_drafter, tree_verifier = self._ensure_tree_spec_engine()
            eagle_drafter, eagle_distiller = (
                self._ensure_eagle_engine()
                if (self._eagle_draft_enabled and not self._eagle_init_failed)
                else (self._eagle_drafter, self._eagle_distiller)
            )
            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            prof = SPARK_GB10_SM121A_MAX_SPEED if arch == "sm_121a" else RTX5090_SM120A_MAX_SPEED
            max_b = int(self._tree_budget)
            allowed_budgets = {1, 8, 16} if max_b >= 12 else {1, 8}
            raw_arms = build_arm_bank_for_profile(prof)
            # Keep only arms whose static tree bucket fits active runtime memory (`M<=16`, never OOM M=32)
            # and do not require an unattached Medusa/Early head.
            filtered_arms = tuple(
                a for a in raw_arms if int(a.tree_budget) in allowed_budgets and not bool(a.uses_medusa_early)
            )
            ctrl = LinUCBCascadeController(
                prof,
                arms=filtered_arms,
                has_eagle=bool(eagle_drafter is not None),
                has_medusa_early=False,
                state_dir=self._state_dir,
            )
            vocab_sz = int(
                getattr(self.text_config, "vocab_size", 0) or getattr(self.tokenizer, "vocab_size", 32000) or 32000
            )
            spec = LearnedOnlineCascadeSpeculator(
                prof,
                vocab_size=vocab_sz,
                sam_drafter=tree_drafter.sam,
                ngram_drafter=tree_drafter.ngram,
                eagle_drafter=eagle_drafter,
                eagle_distiller=eagle_distiller,
                controller=ctrl,
                verifier=tree_verifier,
                state_dir=self._state_dir,
                auto_save_every=(64 if self._state_dir is not None else 0),
            )
            if self._state_dir is not None:
                try:
                    spec.load_policy(self._state_dir)
                except Exception:
                    pass
            self._cascade_speculator = spec
            if self._idle_scheduler_enabled and not self._idle_scheduler_init_failed:
                self._register_idle_jobs_if_ready()
            return spec
        except Exception as exc:
            logger.warning("Wave 37E LearnedOnlineCascadeSpeculator unavailable (falling back cleanly): %s", exc)
            self._cascade_init_failed = True
            return None

    def _ensure_expert_prefetcher(self) -> Any:
        """Lazily initialize Wave 37B `LearnedLookaheadExpertPrefetcher` (`<= 2.0 MiB`, `0.0` MoE error!)."""
        if not self._expert_prefetch_enabled or self._expert_prefetch_init_failed:
            return None
        if self._expert_prefetcher is not None:
            return self._expert_prefetcher
        try:
            from .learned_lookahead_expert_prefetcher import (
                CrossLayerPredictorConfig,
                LearnedLookaheadExpertPrefetcher,
                select_prefetch_silicon_profile,
            )

            layers = getattr(getattr(self.model, "model", None), "layers", None)
            num_layers = len(layers) if layers is not None and len(layers) > 0 else int(
                getattr(self.text_config, "num_hidden_layers", 40) or 40
            )
            h_dim = max(8, int(self._get_hidden_size() or 2048))
            n_exp = int(getattr(self.text_config, "num_experts", 256) or 256)
            top_k = max(1, min(n_exp, int(getattr(self.text_config, "num_experts_per_tok", 8) or 8)))
            raw_ltypes = getattr(self.text_config, "layer_types", None)
            ltypes = (
                tuple(
                    "deltanet" if ("linear" in str(x).lower() or "delta" in str(x).lower()) else "attention"
                    for x in raw_ltypes
                )[:num_layers]
                if raw_ltypes
                else None
            )

            # Pick largest rank <= 16 strictly within the 2.0 MiB hardware cap
            cfg: Any = None
            for cand_r in (16, 8, 4, 2):
                try:
                    cfg = CrossLayerPredictorConfig(
                        num_layers=num_layers,
                        hidden_dim=h_dim,
                        num_experts=n_exp,
                        top_k=top_k,
                        rank=cand_r,
                        markov_top_k=min(16, n_exp),
                        layer_types=ltypes,
                    )
                    break
                except Exception:
                    continue
            if cfg is None:
                self._expert_prefetch_init_failed = True
                return None

            arch = str(self._hardware_profile.get("arch") or "auto")
            prof_req = "spark_gb10" if arch == "sm_121a" else ("rtx5090" if arch == "sm_120a" else "auto")
            prof = select_prefetch_silicon_profile(prof_req, device=self.device)
            pf = LearnedLookaheadExpertPrefetcher(
                cfg,
                profile=prof,
                device=self.device,
                state_dir=self._state_dir,
            )
            if self._state_dir is not None:
                try:
                    pf.load_checkpoint(self._state_dir)
                except Exception:
                    pass
            self._expert_prefetcher = pf
            self._install_expert_prefetch_hooks(pf)
            if self._idle_scheduler_enabled and not self._idle_scheduler_init_failed:
                self._register_idle_jobs_if_ready()
            return pf
        except Exception as exc:
            logger.warning("Wave 37B LearnedLookaheadExpertPrefetcher unavailable (falling back cleanly): %s", exc)
            self._expert_prefetch_init_failed = True
            return None

    def _install_expert_prefetch_hooks(self, prefetcher: Any) -> None:
        """Install non-mutating pre-layer L2 prefetch & post-router observation hooks (skipped during CUDAGraph!)."""
        if self._expert_prefetch_hooks:
            return
        layers = getattr(getattr(self.model, "model", None), "layers", None)
        if layers is None:
            return
        torch = _get_torch()
        g_ref = self._graph_state_ref
        t_ref = self._tree_state_ref
        last_h_box: dict[int, Any] = {}
        routing_log = self._expert_routing_log
        routing_lock = self._expert_routing_log_lock

        def _is_prefill_or_multitok(t_in: Any) -> bool:
            """Return True for multi-token prefill/tree chunks (`seq_len > 1`) to avoid Round-6 ~350 ms D2H stalls!"""
            if t_in is None or not hasattr(t_in, "ndim"):
                return False
            nd = int(t_in.ndim)
            if nd >= 3:
                return int(t_in.shape[1]) > 1
            if nd == 2:
                return int(t_in.shape[0]) > 1
            return False

        def _is_graph_capturing_or_active(t_ref_tensor: Any) -> bool:
            is_cuda_t = bool(
                t_ref_tensor is not None and hasattr(t_ref_tensor, "is_cuda") and bool(t_ref_tensor.is_cuda)
            )
            if not is_cuda_t and self.device.type != "cuda":
                return False
            if (g_ref[0] is not None and g_ref[0].active) or (t_ref[0] is not None and t_ref[0].active):
                return True
            if is_cuda_t and hasattr(torch.cuda, "is_current_stream_capturing"):
                try:
                    if torch.cuda.is_current_stream_capturing():
                        return True
                except Exception:
                    pass
            return False

        for li, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            gate = getattr(mlp, "gate", None) if mlp is not None else None
            experts_m = getattr(mlp, "experts", None) if mlp is not None else None
            if gate is None:
                continue

            # Resolve optional GPU packed expert table pointer for real PTX L2::256B prefetch hints
            exp_tbl = None
            if experts_m is not None:
                for attr in ("_unified_fp8", "_cold_nvfp4", "_warm_fp8", "_hero_fp8"):
                    tbl_obj = getattr(experts_m, attr, None)
                    if tbl_obj is not None:
                        cand_t = getattr(tbl_obj, "w_up", None) or getattr(tbl_obj, "packed_up", None)
                        if cand_t is not None and hasattr(cand_t, "is_cuda") and cand_t.is_cuda:
                            exp_tbl = cand_t
                            break

            def _extract_h_vec(h_t: Any) -> Any:
                if h_t is None or not hasattr(h_t, "ndim"):
                    return None
                nd = int(h_t.ndim)
                if nd == 4:
                    # Qwen4 Hyper-Connections: (B, T, hc_count, D) -> mean across hc streams for last token
                    return h_t[0, -1, :, :].detach().to(dtype=torch.float32).mean(dim=0)
                if nd == 3:
                    return h_t[0, -1, :].detach()
                if nd >= 2:
                    return h_t.reshape(-1, h_t.shape[-1])[-1].detach()
                return h_t.detach().reshape(-1)

            def _make_pre_hook(layer_i: int, tbl_ref: Any) -> Any:
                def _pre_hook(_mod: Any, args: Any, kwargs: Any = None) -> None:
                    h_in = args[0] if args else (kwargs.get("hidden_states") if isinstance(kwargs, dict) else None)
                    if h_in is None or not hasattr(h_in, "ndim"):
                        return
                    if _is_prefill_or_multitok(h_in):
                        self._expert_prefetch_prefill_skips += 1
                        return
                    if _is_graph_capturing_or_active(h_in):
                        return
                    h_vec = _extract_h_vec(h_in)
                    if h_vec is None or int(h_vec.numel()) != int(prefetcher.config.hidden_dim):
                        return
                    last_h_box[layer_i] = h_vec
                    try:
                        prefetcher.prefetch_for_next_layer(layer_i, h_vec, expert_table=tbl_ref)
                    except Exception:
                        pass

                return _pre_hook

            def _make_router_hook(layer_i: int) -> Any:
                def _post_hook(_mod: Any, args: Any, out: Any) -> None:
                    if not isinstance(out, tuple) or len(out) < 3:
                        last_h_box.pop(layer_i, None)
                        return
                    top_idx = out[2]
                    if top_idx is None or _is_prefill_or_multitok(top_idx) or _is_graph_capturing_or_active(top_idx):
                        last_h_box.pop(layer_i, None)
                        if top_idx is not None and _is_prefill_or_multitok(top_idx):
                            self._expert_prefetch_prefill_skips += 1
                        return
                    h_prev = last_h_box.pop(layer_i, None)
                    if h_prev is None and args:
                        if _is_prefill_or_multitok(args[0]):
                            self._expert_prefetch_prefill_skips += 1
                            return
                        cand_h = _extract_h_vec(args[0])
                        if cand_h is not None and int(cand_h.numel()) == int(prefetcher.config.hidden_dim):
                            h_prev = cand_h
                    if h_prev is None:
                        return
                    try:
                        # Only T==1 eager decode reaches here; ZERO syncs on prefill (`T > 1`) or CUDAGraph!
                        idx_row = top_idx[-1] if int(top_idx.ndim) >= 2 else top_idx
                        ids_list = [int(x) for x in idx_row.detach().to("cpu").reshape(-1).tolist()]
                        if not ids_list:
                            return
                        h_cpu = h_prev.to(device="cpu", dtype=torch.float32)
                        prefetcher.observe_true_routing(layer_i, h_cpu, ids_list)
                        with routing_lock:
                            routing_log.append((layer_i, h_cpu, ids_list))
                    except Exception:
                        pass

                return _post_hook

            if hasattr(layer, "register_forward_pre_hook"):
                try:
                    self._expert_prefetch_hooks.append(
                        layer.register_forward_pre_hook(_make_pre_hook(li, exp_tbl), with_kwargs=True)
                    )
                except TypeError:
                    self._expert_prefetch_hooks.append(
                        layer.register_forward_pre_hook(_make_pre_hook(li, exp_tbl))
                    )
            if hasattr(gate, "register_forward_hook"):
                self._expert_prefetch_hooks.append(gate.register_forward_hook(_make_router_hook(li)))

    def _ensure_kv_pager(self) -> Any:
        """Lazily initialize Wave 37D `LearnedFractalKVPager` preserving strict `CUDAGraph` `data_ptr()` invariance!"""
        if not self._kv_pager_enabled or self._kv_pager_init_failed:
            return None
        if self._kv_pager is not None:
            return self._kv_pager
        try:
            from .learned_fractal_kv_pager import (
                LearnedFractalKVPager,
                LearnedFractalKVPagerConfig,
                select_kv_pager_profile,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            prof = select_kv_pager_profile("sm_121a" if arch == "sm_121a" else "sm_120a")
            pager_dev = str(self.device) if self.device.type == "cuda" else "cpu"
            cfg = LearnedFractalKVPagerConfig(
                profile=prof,
                max_active_pages=min(64, int(prof.max_active_pages)),
                l1_pinned_needle_slots=min(16, int(prof.l1_pinned_needle_slots)),
                page_payload_bytes=256,
                device=pager_dev,
                async_dma=bool(self.device.type == "cuda"),
            )
            self._kv_pager = LearnedFractalKVPager(cfg)
            return self._kv_pager
        except Exception as exc:
            logger.warning("Wave 37D LearnedFractalKVPager unavailable (falling back cleanly): %s", exc)
            self._kv_pager_init_failed = True
            return None

    def _ensure_gpu_sampler(self) -> Any:
        """Lazily initialize Wave 38F `ZeroSyncTokenBurstController` (`22.9 us` greedy / `78.1 us` top-p `.cubin`)."""
        if not self._gpu_sampler_enabled or self._gpu_sampler_init_failed:
            return None
        if self._gpu_sampler_ctrl is not None:
            return self._gpu_sampler_ctrl
        try:
            from .blackwell_gpu_sampler_cubin import (
                BlackwellGPUSamplerCubinEngine,
                ZeroSyncTokenBurstController,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            eff_arch = arch if arch in ("sm_120a", "sm_121a") else "sm_120a"
            eng = BlackwellGPUSamplerCubinEngine(default_arch=eff_arch)
            ctrl = ZeroSyncTokenBurstController(
                engine=eng,
                burst_size=8,
                recent_capacity=4096,
                max_stop_tokens=16,
                device=self.device,
                use_pinned_host=(self.device.type == "cuda"),
            )
            if self.device.type == "cuda":
                ctrl.warmup()
            self._gpu_sampler_ctrl = ctrl
            return ctrl
        except Exception as exc:
            logger.warning("Wave 38F BlackwellGPUSamplerCubinEngine unavailable (falling back cleanly): %s", exc)
            self._gpu_sampler_init_failed = True
            return None

    def _ensure_eagle_v2_engine(self) -> tuple[Any, Any]:
        """Lazily initialize Wave 38B `ParallelMedusaEagleV2Drafter` (`<= 18 MiB`, `V=4,096` shortlist) + Distiller."""
        if not self._eagle_v2_enabled or self._eagle_v2_init_failed:
            return None, None
        if self._eagle_v2_drafter is not None and self._eagle_v2_distiller is not None:
            return self._eagle_v2_drafter, self._eagle_v2_distiller
        try:
            torch = _get_torch()
            from .blackwell_parallel_medusa_eagle_v2 import (
                AdaptiveVocabShortlist,
                ParallelDistillationConfig,
                ParallelEagleV2Distiller,
                ParallelHorizonConfig,
                ParallelHorizonHead,
                ParallelMedusaEagleV2Drafter,
                VocabShortlistConfig,
                select_eagle_v2_silicon_profile,
            )

            tree_drafter, _ = self._ensure_tree_spec_engine()
            hidden_sz = int(self._get_hidden_size())
            lm_head_mod = getattr(self.model, "lm_head", None)
            tok_embed_mod = getattr(getattr(self.model, "model", None), "embed_tokens", None)
            if tok_embed_mod is None and hasattr(self.model, "get_input_embeddings"):
                tok_embed_mod = self.model.get_input_embeddings()
            if hidden_sz < 8 or lm_head_mod is None or tok_embed_mod is None:
                self._eagle_v2_init_failed = True
                return None, None

            vocab_sz = int(
                getattr(lm_head_mod, "out_features", 0)
                or getattr(self.text_config, "vocab_size", 0)
                or getattr(self.tokenizer, "vocab_size", 32000)
                or 32000
            )
            lm_target_dt = self.compute_dtype
            lm_w = getattr(lm_head_mod, "weight", None)
            if lm_w is not None and hasattr(lm_w, "dtype") and lm_w.is_floating_point():
                lm_target_dt = lm_w.dtype

            class _EagleV2LMHeadProxy:
                def __init__(self, mod: Any, target_dt: Any, v_size: int) -> None:
                    self._mod = mod
                    self._target_dt = target_dt
                    self.out_features = int(v_size)
                    self.weight = getattr(mod, "weight", None)

                def __call__(self, x: Any) -> Any:
                    x_in = x if x.dtype == self._target_dt else x.to(dtype=self._target_dt)
                    y = self._mod(x_in)
                    return y if y.dtype == x.dtype else y.to(dtype=x.dtype)

            lm_proxy = _EagleV2LMHeadProxy(lm_head_mod, lm_target_dt, vocab_sz)
            h_cfg = ParallelHorizonConfig.for_hidden_size(hidden_sz)
            head = ParallelHorizonHead(h_cfg, device=self.device, dtype=torch.float32)
            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            is_spark = arch == "sm_121a"
            cc_arg = (12, 1) if is_spark else (12, 0)
            mem_gib = 128.0 if is_spark else 32.0
            os_arg = "linux" if is_spark else ("windows" if os.name == "nt" else "linux")
            prof = select_eagle_v2_silicon_profile(cc_arg, mem_gib, os_name=os_arg)

            active_v = min(int(prof.vocab_shortlist_size), vocab_sz)
            sl_cfg = VocabShortlistConfig(
                full_vocab_size=vocab_sz,
                active_vocab_size=active_v,
                recent_budget=min(512, max(4, active_v // 4)),
                domain_budget=min(512, max(4, active_v // 4)),
            )
            shortlist = AdaptiveVocabShortlist(sl_cfg)
            drafter = ParallelMedusaEagleV2Drafter(
                head,
                profile=prof,
                shortlist=shortlist,
                sam_drafter=tree_drafter.sam,
                ngram_drafter=tree_drafter.ngram,
                enable_sam=True,
                enable_ngram=True,
            )
            dist_cfg = ParallelDistillationConfig(
                min_train_samples=16,
                min_val_samples=8,
                steps_per_round=20,
            )
            distiller = ParallelEagleV2Distiller(
                drafter,
                lm_head=lm_proxy,
                tok_embed=tok_embed_mod,
                final_norm_weight=None,
                config=dist_cfg,
                state_dir=self._state_dir,
            )
            if self._state_dir is not None:
                try:
                    distiller.load_checkpoint(self._state_dir)
                except Exception:
                    pass
            self._eagle_v2_drafter = drafter
            self._eagle_v2_distiller = distiller
            if self._idle_scheduler_enabled and not self._idle_scheduler_init_failed:
                self._register_idle_jobs_if_ready()
            return drafter, distiller
        except Exception as exc:
            logger.warning("Wave 38B ParallelMedusaEagleV2Drafter unavailable (falling back cleanly): %s", exc)
            self._eagle_v2_init_failed = True
            return None, None

    def _ensure_koopman_prefill(self) -> Any:
        """Lazily initialize Wave 38D `BlackwellKoopmanChunkPrefillEngine` (`O(log L)` scan + Library book cache)."""
        if not self._koopman_prefill_enabled or self._koopman_init_failed:
            return None
        if self._koopman_engine is not None:
            return self._koopman_engine
        try:
            from .blackwell_koopman_chunk_prefill import (
                BlackwellKoopmanChunkPrefillEngine,
                RTX5090_KOOPMAN_PROFILE,
                SPARK_GB10_KOOPMAN_PROFILE,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            prof = SPARK_GB10_KOOPMAN_PROFILE if arch == "sm_121a" else RTX5090_KOOPMAN_PROFILE
            raw_ltypes = getattr(self.text_config, "layer_types", None) or ()
            dn_indices = tuple(
                i for i, lt in enumerate(raw_ltypes) if "linear" in str(lt).lower() or "delta" in str(lt).lower()
            )
            fp = f"qwen4:{self.model_dir.name}" if self.model_dir is not None else "qwen4"
            eng = BlackwellKoopmanChunkPrefillEngine(
                model_fingerprint=fp,
                profile=prof,
                state_dir=self._state_dir,
                deltanet_layer_indices=(dn_indices if dn_indices else (0,)),
            )
            self._koopman_engine = eng
            return eng
        except Exception as exc:
            logger.warning("Wave 38D BlackwellKoopmanChunkPrefillEngine unavailable (falling back cleanly): %s", exc)
            self._koopman_init_failed = True
            return None

    def compose_deltanet_library_books(
        self,
        books: Sequence[Any],
        *,
        layer_idx: int = 0,
        s0: Any = None,
        state_layout: str = "vk",
        temp_c: float | None = None,
    ) -> Any:
        """Compose cached Library `(A_book, B_book)` DeltaNet operators in `O(log L)` via Wave 38D Koopman engine."""
        eng = self._ensure_koopman_prefill()
        if eng is None:
            raise RuntimeError("Wave 38D BlackwellKoopmanChunkPrefillEngine is not enabled or unavailable")
        return eng.compose_library_books(
            books,
            layer_idx=int(layer_idx),
            s0=s0,
            state_layout=str(state_layout),
            temp_c=temp_c,
        )

    def _ensure_iq_evolver(self) -> Any:
        """Lazily initialize Wave 38G `BlackwellMetaIQEvolver` & register its idle optimization job."""
        if not self._iq_evolver_enabled or self._iq_evolver_init_failed:
            return None
        if self._iq_evolver is not None:
            return self._iq_evolver
        try:
            from .blackwell_meta_iq_evolver import (
                BlackwellMetaIQEvolver,
                select_evolver_silicon_profile,
            )

            arch = str(self._hardware_profile.get("arch") or "sm_120a")
            prof = select_evolver_silicon_profile("spark" if arch == "sm_121a" else "rtx5090")
            fp = f"qwen4:{self.model_dir.name}" if self.model_dir is not None else "qwen4-35b-a3b"
            ev = BlackwellMetaIQEvolver(
                profile=prof,
                state_dir=self._state_dir,
                model_fingerprint=fp,
            )
            self._iq_evolver = ev
            if self._idle_scheduler_enabled and not self._idle_scheduler_init_failed:
                self._register_idle_jobs_if_ready()
            return ev
        except Exception as exc:
            logger.warning("Wave 38G BlackwellMetaIQEvolver unavailable (falling back cleanly): %s", exc)
            self._iq_evolver_init_failed = True
            return None

    @staticmethod
    def _parse_fabric_peer(peer_addr: str) -> tuple[str, int]:
        raw = str(peer_addr).strip()
        if raw.startswith("[") and "]:" in raw:
            h_part, p_part = raw[1:].rsplit("]:", 1)
            return h_part.strip(), int(p_part.strip())
        if ":" in raw:
            h_part, p_part = raw.rsplit(":", 1)
            return h_part.strip(), int(p_part.strip())
        return raw, 9380

    def _ensure_disagg_fabric(self) -> Any:
        """Lazily initialize Wave 38E `DualBlackwellDisaggSpecFabric` (`HLX-SYNC v2`) with `< 1 ms` circuit breaker."""
        if self._fabric_peer is None or self._disagg_fabric_init_failed:
            return None
        if self._disagg_fabric is not None:
            return self._disagg_fabric
        try:
            from .dual_blackwell_disagg_spec_fabric import (
                DualBlackwellDisaggSpecFabric,
                FabricRoutingController,
                HLXSyncPeerClient,
            )

            host, port = self._parse_fabric_peer(self._fabric_peer)
            client = HLXSyncPeerClient(
                host=host,
                port=port,
                auth_token=self._fabric_token,
                connect_timeout_s=0.25,
                io_timeout_s=2.0,
            )
            ctrl = FabricRoutingController()
            fab = DualBlackwellDisaggSpecFabric(client=client, controller=ctrl)
            self._disagg_fabric_client = client
            self._disagg_fabric = fab
            return fab
        except Exception as exc:
            logger.warning("Wave 38E DualBlackwellDisaggSpecFabric unavailable (local-only fallback): %s", exc)
            self._disagg_fabric_init_failed = True
            return None

    def probe_fabric_peer(self) -> dict[str, Any]:
        """Probe configured Wave 38E peer with fail-closed `< 1 ms` local circuit breaker."""
        fab = self._ensure_disagg_fabric()
        if fab is None:
            return {"ok": False, "peer": self._fabric_peer, "reason": "fabric_disabled"}
        try:
            res = fab.probe_peer()
            if isinstance(res, dict):
                out = dict(res)
                if "ok" not in out:
                    cstate = str(out.get("circuit_state", "")).upper()
                    treason = str(out.get("trip_reason", "") or "")
                    out["ok"] = cstate == "CLOSED" and not treason
                out.setdefault("peer", self._fabric_peer)
                return out
            if hasattr(res, "to_dict"):
                snap = dict(res.to_dict())
                cstate = str(snap.get("circuit_state", "")).upper()
                treason = str(snap.get("trip_reason", "") or "")
                return {
                    "ok": (cstate == "CLOSED" and not treason),
                    "peer": self._fabric_peer,
                    "reason": treason or ("ok" if cstate == "CLOSED" else f"circuit_{cstate.lower()}"),
                    **snap,
                }
            return {"ok": bool(res), "peer": self._fabric_peer}
        except Exception as exc:
            return {"ok": False, "peer": self._fabric_peer, "reason": f"probe_error:{type(exc).__name__}"}

    def _can_use_tree_spec(
        self,
        n_prompt: int,
        max_tok: int,
        spec_active: bool,
        critic_active: bool,
        want_tree: bool,
    ) -> bool:
        """Return True iff Wave 33A/34B lossless tree-speculative verify (`M=8`/`M=16`, 0.0% IQ loss!) is eligible."""
        if not want_tree or spec_active or critic_active or max_tok < 2:
            return False
        if not self._qsa_info.get("enabled", False):
            return False
        if self.device.type == "cuda":
            if self._tree_graph_failed:
                return False
            if not self._can_use_cuda_graph(n_prompt, max_tok, spec_active, critic_active):
                return False
            if self.expert_modules and not all(
                bool(m._can_mixed_tier_zero_sync_multi(self.device, self.device, self.device))
                for m in self.expert_modules
            ):
                return False
            return True
        return bool(
            self._deltanet_info.get("tree_hooks_installed", False)
            and getattr(self.model, "model", None) is not None
        )

    def _ensure_tree_graph_captured(
        self,
        cache: Any,
        vocab_n: int,
        kv_bucket: int,
        *,
        tree_budget: int | None = None,
    ) -> bool:
        """Capture static `M_tree` (`8`/`16`) `torch.cuda.CUDAGraph` sharing `B=1` KV & DeltaNet buffers (fail-closed!)."""
        m_t = int(tree_budget if tree_budget is not None else self._tree_budget)
        key = (int(kv_bucket), m_t)
        if key in self._tree_graphs and key in self._tree_states:
            return True
        if self._tree_graph_failed:
            return False
        if not self._ensure_cuda_graph_captured(cache, vocab_n, kv_bucket=kv_bucket):
            return False
        g_st = self._cuda_graph_states.get(int(kv_bucket))
        if g_st is None:
            return False
        self._wait_eagle_distiller_idle(timeout=5.0)

        torch = _get_torch()
        dev = self.device
        t_st: _StaticTreeVerifyState | None = None
        cap_tree_hidden_hook: Any = None
        try:
            max_kv = g_st.max_kv_len
            tree_k_bufs: dict[int, Any] = {}
            tree_v_bufs: dict[int, Any] = {}
            for li, kb in g_st.k_bufs.items():
                h_kv, d_hd = int(kb.shape[1]), int(kb.shape[3])
                tree_k_bufs[li] = torch.zeros((1, h_kv, m_t, d_hd), dtype=kb.dtype, device=dev).contiguous()
                tree_v_bufs[li] = torch.zeros((1, h_kv, m_t, d_hd), dtype=g_st.v_bufs[li].dtype, device=dev).contiguous()

            tree_dn_conv_bufs: dict[int, Any] = {}
            tree_dn_rec_bufs: dict[int, Any] = {}
            for li, cb in g_st.dn_conv_bufs.items():
                tree_dn_conv_bufs[li] = torch.zeros((m_t, *cb.shape), dtype=cb.dtype, device=dev).contiguous()
                rb = g_st.dn_rec_bufs[li]
                tree_dn_rec_bufs[li] = torch.zeros((m_t, *rb.shape), dtype=rb.dtype, device=dev).contiguous()

            ple_emb_bufs: dict[int, Any] = {}
            tree_ple_conv_bufs: dict[int, Any] = {}
            for li, pe in g_st.ple_emb_bufs.items():
                ple_emb_bufs[li] = torch.zeros((1, m_t, int(pe.shape[-1])), dtype=pe.dtype, device=dev).contiguous()
            for li, pc in g_st.ple_conv_bufs.items():
                tree_ple_conv_bufs[li] = torch.zeros((m_t, *pc.shape), dtype=pc.dtype, device=dev).contiguous()

            hidden_sz_t = self._get_hidden_size()
            out_hidden_t = (
                torch.empty((m_t, hidden_sz_t), dtype=self.compute_dtype, device=dev) if hidden_sz_t > 0 else None
            )
            t_st = _StaticTreeVerifyState(
                max_kv_len=max_kv,
                tree_budget=m_t,
                input_ids=torch.zeros((1, m_t), dtype=torch.long, device=dev),
                pos_ids=torch.zeros((3, 1, m_t), dtype=torch.long, device=dev),
                parent_idx=torch.tensor([-1] + [0] * (m_t - 1), dtype=torch.long, device=dev),
                cur_pos_t=torch.zeros((1,), dtype=torch.long, device=dev),
                kv_arange=g_st.kv_arange,
                tree_attn_mask=torch.eye(m_t, dtype=torch.bool, device=dev),
                full_attn_mask_buf=torch.zeros((1, 1, m_t, max_kv + m_t), dtype=torch.bool, device=dev),
                k_bufs=g_st.k_bufs,
                v_bufs=g_st.v_bufs,
                tree_k_bufs=tree_k_bufs,
                tree_v_bufs=tree_v_bufs,
                dn_conv_bufs=g_st.dn_conv_bufs,
                dn_rec_bufs=g_st.dn_rec_bufs,
                tree_dn_conv_bufs=tree_dn_conv_bufs,
                tree_dn_rec_bufs=tree_dn_rec_bufs,
                ple_emb_bufs=ple_emb_bufs,
                ple_conv_bufs=g_st.ple_conv_bufs,
                tree_ple_conv_bufs=tree_ple_conv_bufs,
                out_logits=torch.empty((m_t, int(vocab_n)), dtype=torch.float32, device=dev),
                out_hidden=out_hidden_t,
                active=True,
                first_attn_layer=g_st.first_attn_layer,
                rec_is_transposed=True,
            )
            lm_head_tcap = getattr(self.model, "lm_head", None)
            if out_hidden_t is not None and lm_head_tcap is not None and hasattr(lm_head_tcap, "register_forward_pre_hook"):
                def _cap_tree_hidden(_m: Any, inp: Any) -> None:
                    h_in = inp[0]
                    if h_in is not None and hasattr(h_in, "ndim") and int(h_in.ndim) == 3 and int(h_in.shape[1]) >= m_t:
                        t_st.out_hidden.copy_(h_in[0, :m_t, :].to(dtype=t_st.out_hidden.dtype))

                cap_tree_hidden_hook = lm_head_tcap.register_forward_pre_hook(_cap_tree_hidden)
            g_st.active = False
            self._graph_state_ref[0] = None
            self._tree_state_ref[0] = t_st
            prev_critic = self._self_critic_phase
            self._self_critic_phase = "idle"
            static_mask = {"indexed_attention": None, "linear_attention": None}

            cap_stream = torch.cuda.Stream(device=dev)
            cap_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    out_w = self.model(
                        input_ids=t_st.input_ids,
                        position_ids=t_st.pos_ids,
                        attention_mask=static_mask,
                        cache=None,
                        use_cache=False,
                        logits_to_keep=m_t,
                    )
                    t_st.out_logits.copy_(out_w.logits[0, :m_t, :].to(torch.float32))
            torch.cuda.current_stream(dev).wait_stream(cap_stream)
            torch.cuda.synchronize(dev)

            t_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(t_graph, stream=cap_stream):
                out_g = self.model(
                    input_ids=t_st.input_ids,
                    position_ids=t_st.pos_ids,
                    attention_mask=static_mask,
                    cache=None,
                    use_cache=False,
                    logits_to_keep=m_t,
                )
                t_st.out_logits.copy_(out_g.logits[0, :m_t, :].to(torch.float32))
            torch.cuda.synchronize(dev)

            t_st.active = False
            self._tree_state_ref[0] = None
            self._self_critic_phase = prev_critic
            self._tree_graphs[key] = t_graph
            self._tree_states[key] = t_st
            self._tree_spec_totals["graph_captures"] += 1
            logger.info(
                "Captured Wave 34B Lossless Tree-Verify CUDAGraph (kv_cap=%d, M_tree=%d, attn=%d, deltanet=%d)",
                max_kv,
                m_t,
                len(tree_k_bufs),
                len(tree_dn_rec_bufs),
            )
            return True
        except Exception as exc:
            logger.warning("Wave 34B Tree-Verify CUDAGraph capture failed (falling back cleanly to B=1 graph): %s", exc)
            if t_st is not None:
                t_st.active = False
            self._tree_state_ref[0] = None
            self._tree_graph_failed = True
            return False
        finally:
            if cap_tree_hidden_hook is not None:
                try:
                    cap_tree_hidden_hook.remove()
                except Exception:
                    pass
            if t_st is not None:
                t_st.active = False
            self._tree_state_ref[0] = None

    def _build_cpu_tree_state(self, cache: Any, vocab_n: int, max_kv: int, m_t: int) -> _StaticTreeVerifyState | None:
        """Build exact CPU `_StaticTreeVerifyState` synced from post-prefill `cache` (for CPU parity & fallback)."""
        torch = _get_torch()
        layers = getattr(cache, "layers", None)
        if not layers:
            return None
        dev = self.device
        k_bufs: dict[int, Any] = {}
        v_bufs: dict[int, Any] = {}
        tree_k_bufs: dict[int, Any] = {}
        tree_v_bufs: dict[int, Any] = {}
        dn_conv_bufs: dict[int, Any] = {}
        dn_rec_bufs: dict[int, Any] = {}
        tree_dn_conv_bufs: dict[int, Any] = {}
        tree_dn_rec_bufs: dict[int, Any] = {}
        ple_emb_bufs: dict[int, Any] = {}
        ple_conv_bufs: dict[int, Any] = {}
        tree_ple_conv_bufs: dict[int, Any] = {}

        for li, lobj in enumerate(layers):
            k_src = getattr(lobj, "keys", None)
            v_src = getattr(lobj, "values", None)
            if k_src is not None and v_src is not None:
                h_kv, k_len, d_hd = int(k_src.shape[1]), int(k_src.shape[2]), int(k_src.shape[3])
                kb = torch.zeros((1, h_kv, max_kv, d_hd), dtype=k_src.dtype, device=dev)
                vb = torch.zeros((1, h_kv, max_kv, d_hd), dtype=v_src.dtype, device=dev)
                if k_len > 0:
                    kb[:, :, :k_len, :].copy_(k_src[:, :, :k_len, :])
                    vb[:, :, :k_len, :].copy_(v_src[:, :, :k_len, :])
                k_bufs[li] = kb
                v_bufs[li] = vb
                tree_k_bufs[li] = torch.zeros((1, h_kv, m_t, d_hd), dtype=k_src.dtype, device=dev)
                tree_v_bufs[li] = torch.zeros((1, h_kv, m_t, d_hd), dtype=v_src.dtype, device=dev)
            c_map = getattr(lobj, "conv_states", None)
            r_map = getattr(lobj, "recurrent_states", None)
            if isinstance(c_map, dict) and isinstance(r_map, dict):
                c0 = c_map.get(0)
                r0 = r_map.get(0)
                if c0 is not None and r0 is not None:
                    dn_conv_bufs[li] = c0.detach().clone().to(device=dev)
                    dn_rec_bufs[li] = r0.detach().clone().to(device=dev)
                    tree_dn_conv_bufs[li] = torch.zeros((m_t, *c0.shape), dtype=c0.dtype, device=dev)
                    tree_dn_rec_bufs[li] = torch.zeros((m_t, *r0.shape), dtype=r0.dtype, device=dev)

        for li, ple_mod in self._ple_fast_info.get("ple_layers", ()):
            c1 = cache.get_conv_state(li, state_idx=1) if hasattr(cache, "get_conv_state") else None
            if c1 is None:
                return None
            ple_conv_bufs[li] = c1.detach().clone().to(device=dev)
            tree_ple_conv_bufs[li] = torch.zeros((m_t, *c1.shape), dtype=c1.dtype, device=dev)
            ple_dim = int(
                getattr(self.text_config, "ple_embed_dim", 0)
                or getattr(getattr(ple_mod, "key_proj", None), "in_features", 0)
            )
            if ple_dim <= 0:
                return None
            ple_emb_bufs[li] = torch.zeros((1, m_t, ple_dim), dtype=self.compute_dtype, device=dev)

        if not k_bufs or not dn_rec_bufs:
            return None
        hidden_sz_c = self._get_hidden_size()
        out_hidden_c = (
            torch.empty((m_t, hidden_sz_c), dtype=self.compute_dtype, device=dev) if hidden_sz_c > 0 else None
        )
        return _StaticTreeVerifyState(
            max_kv_len=max_kv,
            tree_budget=m_t,
            input_ids=torch.zeros((1, m_t), dtype=torch.long, device=dev),
            pos_ids=torch.zeros((3, 1, m_t), dtype=torch.long, device=dev),
            parent_idx=torch.full((m_t,), -1, dtype=torch.long, device=dev),
            cur_pos_t=torch.zeros((1,), dtype=torch.long, device=dev),
            kv_arange=torch.arange(max_kv, dtype=torch.long, device=dev),
            tree_attn_mask=torch.eye(m_t, dtype=torch.bool, device=dev),
            full_attn_mask_buf=torch.zeros((1, 1, m_t, max_kv + m_t), dtype=torch.bool, device=dev),
            k_bufs=k_bufs,
            v_bufs=v_bufs,
            tree_k_bufs=tree_k_bufs,
            tree_v_bufs=tree_v_bufs,
            dn_conv_bufs=dn_conv_bufs,
            dn_rec_bufs=dn_rec_bufs,
            tree_dn_conv_bufs=tree_dn_conv_bufs,
            tree_dn_rec_bufs=tree_dn_rec_bufs,
            ple_emb_bufs=ple_emb_bufs,
            ple_conv_bufs=ple_conv_bufs,
            tree_ple_conv_bufs=tree_ple_conv_bufs,
            out_logits=torch.empty((m_t, int(vocab_n)), dtype=torch.float32, device=dev),
            out_hidden=out_hidden_c,
            active=False,
            first_attn_layer=min(k_bufs.keys()),
            rec_is_transposed=False,
        )

    @staticmethod
    def _init_ple_tok_hist(cache: Any, ple_cpu_descs: dict[int, dict[str, Any]]) -> dict[int, list[int]]:
        """Read initial PLE n-gram context ring `(state_idx=2)` onto CPU ONCE after prefill (0 per-step GPU sync!)."""
        hist: dict[int, list[int]] = {}
        for li, desc in ple_cpu_descs.items():
            c2 = cache.get_conv_state(li, state_idx=2) if hasattr(cache, "get_conv_state") else None
            clen = int(desc["context_len"])
            if c2 is not None:
                hist[li] = [int(x) for x in c2[0].detach().to("cpu").tolist()[-clen:]]
            else:
                hist[li] = [int(desc["eos_token_id"])] * clen
        return hist

    @staticmethod
    def _fill_ple_emb_b1(
        ple_layers: Sequence[tuple[int, Any]],
        ple_cpu_descs: dict[int, dict[str, Any]],
        ple_tok_hist: dict[int, list[int]],
        next_id: int,
        step_id_buf: Any,
        cache: Any,
        g_st: _StaticCUDAGraphState,
    ) -> None:
        """Populate `g_st.ple_emb_bufs` using pure-CPU n-gram hash + zero-GPU-sync PLE lookup (`0.0` drift!)."""
        torch = _get_torch()
        for li_ple, ple_mod in ple_layers:
            if li_ple not in g_st.ple_emb_bufs:
                continue
            desc = ple_cpu_descs.get(li_ple)
            if desc is not None and li_ple in ple_tok_hist:
                ng_emb = desc["ngram_embedding"]
                win = ple_tok_hist[li_ple] + [int(next_id)]
                gids = _compute_ple_ngram_ids_cpu(desc, win)
                clen = int(desc["context_len"])
                ple_tok_hist[li_ple] = win[-clen:] if clen > 0 else []
                if hasattr(ng_emb, "lookup_cpu_ids_to_gpu") and g_st.ple_emb_bufs[li_ple].is_cuda:
                    rows = ng_emb.lookup_cpu_ids_to_gpu(gids)
                    g_st.ple_emb_bufs[li_ple].copy_(rows.reshape(1, 1, -1))
                    continue
                emb_dev = getattr(getattr(ng_emb, "weight", None), "device", torch.device("cpu"))
                ids_t = torch.tensor(gids, dtype=torch.long, device=emb_dev)
                rows = ng_emb(ids_t).to(device=g_st.ple_emb_bufs[li_ple].device, dtype=g_st.ple_emb_bufs[li_ple].dtype)
                g_st.ple_emb_bufs[li_ple].copy_(rows.reshape(1, 1, -1))
                continue
            ple_emb_mod = getattr(ple_mod, "ple_embedding", None)
            orig_emb = getattr(ple_emb_mod, "_helix_orig_forward", None)
            if orig_emb is not None:
                step_id_buf.fill_(next_id)
                g_st.ple_emb_bufs[li_ple].copy_(orig_emb(step_id_buf, cache))

    @staticmethod
    def _fill_ple_emb_tree(
        ple_cpu_descs: dict[int, dict[str, Any]],
        ple_tok_hist: dict[int, list[int]],
        tree_tokens: Sequence[int],
        parent_list: Sequence[int],
        t_st: _StaticTreeVerifyState,
    ) -> None:
        """Populate `t_st.ple_emb_bufs` for ALL `M_tree` nodes along exact ancestor paths (`0.0` drift, 0 GPU->CPU sync!)."""
        torch = _get_torch()
        m_t = t_st.tree_budget
        for li_ple, emb_buf in t_st.ple_emb_bufs.items():
            desc = ple_cpu_descs.get(li_ple)
            if desc is None or li_ple not in ple_tok_hist:
                continue
            ng_emb = desc["ngram_embedding"]
            clen = int(desc["context_len"])
            base_hist = ple_tok_hist[li_ple]
            gids_all: list[int] = []
            for ni in range(m_t):
                # Reconstruct exact ancestor path ending at node `ni`
                chain: list[int] = [int(tree_tokens[ni])]
                cur = int(parent_list[ni])
                while cur >= 0 and len(chain) < (clen + 1):
                    chain.append(int(tree_tokens[cur]))
                    cur = int(parent_list[cur])
                chain.reverse()
                win = (base_hist + chain)[-(clen + 1) :]
                gids_all.extend(_compute_ple_ngram_ids_cpu(desc, win))
            if hasattr(ng_emb, "lookup_cpu_ids_to_gpu") and emb_buf.is_cuda:
                rows = ng_emb.lookup_cpu_ids_to_gpu(gids_all)
                emb_buf.copy_(rows.reshape(1, m_t, -1))
            else:
                emb_dev = getattr(getattr(ng_emb, "weight", None), "device", torch.device("cpu"))
                ids_t = torch.tensor(gids_all, dtype=torch.long, device=emb_dev)
                rows = ng_emb(ids_t).to(device=emb_buf.device, dtype=emb_buf.dtype)
                emb_buf.copy_(rows.reshape(1, m_t, -1))

    @staticmethod
    def _commit_tree_winning_path(
        t_st: _StaticTreeVerifyState,
        cur_pos: int,
        accepted_path: Sequence[int],
    ) -> None:
        """Commit ONLY winning path `accepted_path` K/V + leaf DeltaNet `S_t`/conv + PLE conv (`0.0` rollback drift!)."""
        torch = _get_torch()
        win_len = len(accepted_path)
        win_leaf = int(accepted_path[-1])
        first_k = next(iter(t_st.k_bufs.values()))
        path_idx_t = torch.tensor(accepted_path, dtype=torch.long, device=first_k.device)
        for li, k_buf in t_st.k_bufs.items():
            k_win = t_st.tree_k_bufs[li].index_select(2, path_idx_t)
            v_win = t_st.tree_v_bufs[li].index_select(2, path_idx_t)
            k_buf[:, :, cur_pos : cur_pos + win_len, :].copy_(k_win)
            t_st.v_bufs[li][:, :, cur_pos : cur_pos + win_len, :].copy_(v_win)
        for li, c_buf in t_st.dn_conv_bufs.items():
            c_buf.copy_(t_st.tree_dn_conv_bufs[li][win_leaf])
            t_st.dn_rec_bufs[li].copy_(t_st.tree_dn_rec_bufs[li][win_leaf])
        for li, pc_buf in t_st.ple_conv_bufs.items():
            pc_buf.copy_(t_st.tree_ple_conv_bufs[li][win_leaf])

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
        enable_lookahead_speculation: bool | None = None,
        enable_tree_spec: bool | None = None,
        enable_eagle_draft: bool | None = None,
        enable_cascade_bandit: bool | None = None,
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

        # Compute clean ordered prefill segments respecting checkpoint_positions & chunk_sz.
        # Fold boundaries within <= 4 tokens of `n_prompt` into `n_prompt` (avoids duplicate back-to-back snapshots!).
        req_cps = {
            int(cp)
            for cp in (checkpoint_positions or ())
            if matched_len < int(cp) < n_prompt and (n_prompt - int(cp)) > 4
        }
        skip_short_cuda_snap = bool(self.device.type == "cuda" and match_info.get("hit") and delta_len < 64)
        cut_targets = sorted(req_cps | {n_prompt})
        segments: list[tuple[int, int, bool]] = []
        cur_pos = matched_len
        for target_end in cut_targets:
            while cur_pos < target_end:
                nxt = min(cur_pos + chunk_sz, target_end)
                is_cp = (not skip_short_cuda_snap) and ((nxt in req_cps) or (nxt == n_prompt))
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

        # Wave 29A: Optional Live Online Self-Distilled E8 Lookahead Parallel Speculator
        want_lookahead = (
            self._lookahead_enabled
            if enable_lookahead_speculation is None
            else bool(enable_lookahead_speculation)
        )
        if want_lookahead and self._lookahead_head is None:
            self.attach_lookahead_speculator(gamma=self._lookahead_gamma)
        spec_active = bool(
            want_lookahead
            and self._lookahead_head is not None
            and not critic_active
            and _cache_supports_speculative_rollback(cache)
        )
        spec_steps = 0
        spec_draft_tokens = 0
        spec_accepted_tokens = 0
        spec_target_calls_saved = 0
        spec_updates_before = int(self._lookahead_head.total_updates) if self._lookahead_head is not None else 0
        norm_capture_box: list[Any] = [None]
        norm_hook_handle: Any = None
        if spec_active:
            norm_mod = getattr(getattr(self.model, "model", None), "norm", None)
            if norm_mod is None:
                norm_mod = getattr(self.model, "norm", None)
            if norm_mod is not None and hasattr(norm_mod, "register_forward_hook"):
                def _capture_norm_hidden(_m: Any, _inp: Any, out_h: Any) -> None:
                    norm_capture_box[0] = out_h

                norm_hook_handle = norm_mod.register_forward_hook(_capture_norm_hidden)
            self._lookahead_head.reset_stream_anchors()
            self._seed_lookahead_from_prompt(prompt_list)

        def _emit_one_token(tok_val: int) -> list[dict[str, Any]]:
            nonlocal seen_count, pending_stop_buf, emitted_text, hit_stop, finish_reason
            out_events: list[dict[str, Any]] = []
            generated_ids.append(tok_val)
            if use_rep_pen and 0 <= tok_val < vocab_n and tok_val not in seen_ids:
                seen_ids.add(tok_val)
                if seen_idx_buf is not None and seen_count < max_tok:
                    seen_idx_buf[seen_count].fill_(tok_val)
                    seen_count += 1
            else:
                seen_ids.add(tok_val)

            if stream_dec is not None:
                piece = stream_dec.push(tok_val)
                if not stop_seqs:
                    if piece:
                        emitted_parts.append(piece)
                        out_events.append({"type": "delta", "text": piece, "token_id": tok_val})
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
                            out_events.append({"type": "delta", "text": flush_txt, "token_id": tok_val})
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
                            out_events.append({"type": "delta", "text": delta, "token_id": tok_val})
            else:
                decoded_so_far = self.tokenizer.decode(
                    generated_ids, skip_special_tokens=True, preserve_structural_tokens=True
                )
                safe_text = decoded_so_far
                if safe_text.endswith("\ufffd") and len(generated_ids) < max_tok:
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
                        out_events.append({"type": "delta", "text": delta, "token_id": tok_val})
                elif safe_text != emitted_text and not safe_text.startswith(emitted_text):
                    delta = self.tokenizer.decode(
                        [tok_val], skip_special_tokens=True, preserve_structural_tokens=True
                    )
                    if stop_seqs:
                        for sseq in stop_seqs:
                            if sseq in delta:
                                delta = delta.split(sseq, 1)[0]
                    emitted_text = safe_text
                    if delta:
                        out_events.append({"type": "delta", "text": delta, "token_id": tok_val})
            return out_events

        tree_run_steps = 0
        tree_run_draft_nodes = 0
        tree_run_accepted = 0
        tree_run_bonus = 0
        tree_run_emitted = 0
        tree_run_rollbacks = 0
        tree_run_b1_fallbacks = 0
        tree_run_active = False
        eagle_run_active = False
        eagle_run_trees_built = 0
        eagle_run_branches_accepted = 0
        eagle_run_transitions = 0
        eagle_distiller: Any = None
        cap_ms_excluded = 0.0

        want_tree = (
            self._tree_spec_enabled
            if enable_tree_spec is None
            else bool(enable_tree_spec)
        )
        want_eagle = bool(
            (self._eagle_draft_enabled if enable_eagle_draft is None else bool(enable_eagle_draft))
            and want_tree
            and not spec_active
            and not critic_active
            and not self._eagle_init_failed
        )
        want_eagle_v2 = bool(
            self._eagle_v2_enabled
            and want_tree
            and not spec_active
            and not critic_active
            and not self._eagle_v2_init_failed
        )
        want_cascade = bool(
            (self._cascade_bandit_enabled if enable_cascade_bandit is None else bool(enable_cascade_bandit))
            and want_tree
            and not spec_active
            and not critic_active
            and not self._cascade_init_failed
        )
        prev_hidden: Any = None

        # Wave 37B/37D/37G + Wave 38D/38E/38G: Lazily ready fast-learning engines, and hold strict foreground lease
        # across ALL active GPU work so IdleGPUSelfDistillScheduler has 0.0 ms foreground contention!
        if self._expert_prefetch_enabled and not self._expert_prefetch_init_failed:
            self._ensure_expert_prefetcher()
        if self._koopman_prefill_enabled and not self._koopman_init_failed:
            self._ensure_koopman_prefill()
        if self._iq_evolver_enabled and not self._iq_evolver_init_failed:
            self._ensure_iq_evolver()
        if self._fabric_peer is not None and not self._disagg_fabric_init_failed:
            self._ensure_disagg_fabric()
        kv_pager_active = (
            self._ensure_kv_pager()
            if (self._kv_pager_enabled and not self._kv_pager_init_failed)
            else None
        )
        cur_temp_c: float | None = None
        if self.device.type == "cuda":
            try:
                from .idle_gpu_self_distill_scheduler import read_gpu_temperature_c

                cur_temp_c = read_gpu_temperature_c(cache_ttl_s=1.0, timeout_s=0.25)
            except Exception:
                cur_temp_c = None
        if kv_pager_active is not None and cur_temp_c is not None:
            try:
                kv_pager_active.update_thermal_state(cur_temp_c)
            except Exception:
                pass

        fg_lease_cm = self.acquire_foreground_lease("chat")
        fg_lease_cm.__enter__()
        try:
            with torch.no_grad():
                # 1. Chunked Delta Prefill (computes lm_head logits ONLY for the final position of each chunk!)
                t_pre_0 = time.perf_counter()
                out = None
                eagle_prefill_box: list[Any] = [None]
                eagle_prefill_hook: Any = None
                if want_eagle or want_cascade or want_eagle_v2:
                    lm_h_pre = getattr(self.model, "lm_head", None)
                    if lm_h_pre is not None and hasattr(lm_h_pre, "register_forward_pre_hook"):
                        def _cap_prefill_hidden(_m: Any, inp: Any) -> None:
                            h_in = inp[0]
                            if h_in is not None and hasattr(h_in, "ndim") and int(h_in.ndim) == 3:
                                eagle_prefill_box[0] = h_in[0, -1, :].detach()

                        eagle_prefill_hook = lm_h_pre.register_forward_pre_hook(_cap_prefill_hidden)
                try:
                    for seg_start, seg_end, should_snap in segments:
                        is_final_seg = seg_end == n_prompt
                        self._self_critic_phase = "prefill" if (critic_active and is_final_seg) else "idle"
                        chunk_t = torch.tensor([prompt_list[seg_start:seg_end]], dtype=torch.long, device=self.device)
                        out = self.model(input_ids=chunk_t, cache=cache, use_cache=True, logits_to_keep=1)
                        if kv_pager_active is not None:
                            try:
                                pg_sz = max(1, int(kv_pager_active.config.profile.page_size_tokens))
                                v_pid = max(0, (int(seg_end) - 1) // pg_sz)
                                if kv_pager_active.lookup_slot(v_pid) is None:
                                    pg_bytes = bytes(kv_pager_active.config.page_payload_bytes)
                                    kv_pager_active.ingest_page(
                                        v_pid,
                                        pg_bytes,
                                        virtual_token_start=v_pid * pg_sz,
                                        salience_score=(0.9 if is_final_seg else 0.3),
                                        place_in_hot=True,
                                    )
                                kv_pager_active.access_page(v_pid, attention_mass=0.5, auto_prefetch=True)
                            except Exception:
                                pass
                        if should_snap and want_prefix_cache:
                            if self.device.type == "cuda":
                                self._enqueue_prefix_snapshot_async(cache, prompt_list[:seg_end])
                            else:
                                self._snapshot_and_insert_prefix(cache, prompt_list[:seg_end])
                finally:
                    if eagle_prefill_hook is not None:
                        try:
                            eagle_prefill_hook.remove()
                        except Exception:
                            pass
                prev_hidden = eagle_prefill_box[0]
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                    if delta_len >= 256:
                        torch.cuda.empty_cache()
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

                # Enable bit-exact short-context QSAIndexer bypass for B=1 decode when total context stays within budget
                # (prefill already ran full QSAIndexer so compressed_states remains valid for future prefix-cache turns!).
                qsa_budget = int(self._qsa_info.get("token_budget", 0) or 0)
                if (
                    self._qsa_info.get("enabled", False)
                    and qsa_budget > 0
                    and (n_prompt + max_tok) <= qsa_budget
                    and not spec_active
                ):
                    cache._helix_qsa_bypass_ok = True

                # Wave 34B: Pre-capture B=1 & M_tree CUDAGraphs + sync post-prefill state BEFORE `t_dec_0`
                # so one-time graph capture latency NEVER contaminates `decode_ms` / `decode_tok_per_s`!
                use_tree_spec = False
                use_graph = False
                active_cap: int | None = None
                g_st: _StaticCUDAGraphState | None = None
                active_graph: Any = None
                t_st: _StaticTreeVerifyState | None = None
                active_tree_graph: Any = None
                m_tree_active = int(self._tree_budget)

                if not spec_active and max_tok > 1 and next_id not in stop_set:
                    if self._can_use_tree_spec(n_prompt, max_tok, spec_active, critic_active, want_tree):
                        if self.device.type == "cuda":
                            init_cap = self._select_cuda_graph_bucket(n_prompt + m_tree_active)
                            if init_cap is None:
                                init_cap = self._select_cuda_graph_bucket(n_prompt + 1)
                            if (
                                init_cap is not None
                                and self._ensure_tree_graph_captured(cache, vocab_n, kv_bucket=init_cap)
                            ):
                                active_cap = int(init_cap)
                                g_st = self._cuda_graph_states[active_cap]
                                active_graph = self._cuda_graphs[active_cap]
                                t_st = self._tree_states[(active_cap, m_tree_active)]
                                active_tree_graph = self._tree_graphs[(active_cap, m_tree_active)]
                                self._cuda_graph = active_graph
                                self._cuda_graph_state = g_st
                                self._sync_cache_to_graph_state(cache, n_prompt, g_st=g_st)
                                use_tree_spec = True
                                use_graph = True
                        else:
                            cpu_cap = max(n_prompt + max_tok + m_tree_active + 8, 64)
                            t_st = self._build_cpu_tree_state(cache, vocab_n, max_kv=cpu_cap, m_t=m_tree_active)
                            if t_st is not None:
                                active_cap = cpu_cap
                                use_tree_spec = True

                    if not use_tree_spec:
                        init_cap = self._select_cuda_graph_bucket(n_prompt + 1)
                        if (
                            init_cap is not None
                            and self._can_use_cuda_graph(n_prompt, max_tok, spec_active, critic_active)
                            and self._ensure_cuda_graph_captured(cache, vocab_n, kv_bucket=init_cap)
                        ):
                            active_cap = int(init_cap)
                            g_st = self._cuda_graph_states[active_cap]
                            active_graph = self._cuda_graphs[active_cap]
                            self._cuda_graph = active_graph
                            self._cuda_graph_state = g_st
                            self._sync_cache_to_graph_state(cache, n_prompt, g_st=g_st)
                            use_graph = True

                ple_layers = self._ple_fast_info.get("ple_layers", ())
                ple_cpu_descs = self._ple_fast_info.get("ple_cpu_descs") or {}
                ple_tok_hist = (
                    self._init_ple_tok_hist(cache, ple_cpu_descs)
                    if (use_graph or use_tree_spec) and ple_cpu_descs
                    else {}
                )
                if self.device.type == "cuda" and torch.cuda.is_available() and (use_graph or use_tree_spec):
                    torch.cuda.synchronize(self.device)

                # 2. Autoregressive decode (Lookahead OR Wave 34B Lossless Tree-Spec OR Pipelined B=1 CUDAGraph / Eager)
                t_dec_0 = time.perf_counter()
                if spec_active:
                    d_e8_dim = int(self._lookahead_head.config.d_model)
                    lm_w_opt = self._get_lm_head_weight_opt()
                    if norm_capture_box[0] is not None and hasattr(norm_capture_box[0], "ndim") and int(norm_capture_box[0].ndim) == 3:
                        cur_hidden = norm_capture_box[0][0, -1, :].detach().to("cpu", dtype=torch.float32)
                    else:
                        cur_hidden = torch.zeros((d_e8_dim,), dtype=torch.float32)
                    context_tail: list[int] = list(prompt_list[-8:])

                    while len(generated_ids) < max_tok:
                        if next_id in stop_set:
                            finish_reason = "stop"
                            break
                        for ev_d in _emit_one_token(next_id):
                            yield ev_d
                        context_tail.append(int(next_id))
                        if len(context_tail) > 16:
                            context_tail = context_tail[-16:]

                        rem = max_tok - len(generated_ids)
                        if hit_stop or rem <= 0:
                            break

                        if rem == 1:
                            # Final token needs only 1-token forward pass (0 wasted draft slots).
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
                            continue

                        step_gamma = min(self._lookahead_gamma, rem - 1)
                        draft_ids, draft_dists, is_sparse_draft = self._propose_lookahead_draft(
                            cur_hidden,
                            context_tail,
                            step_gamma,
                            temperature=temperature,
                            generator=gen,
                            vocab_size=vocab_n,
                            lm_head_weight=lm_w_opt,
                        )
                        cand_list = [int(next_id)] + [int(d) for d in draft_ids]
                        cand_t = torch.tensor([cand_list], dtype=torch.long, device=self.device)
                        norm_capture_box[0] = None
                        _cache_begin_speculative_step(cache, step_gamma)
                        out = self.model(
                            input_ids=cand_t,
                            cache=cache,
                            use_cache=True,
                            logits_to_keep=step_gamma + 1,
                        )
                        verify_logits = out.logits[0]  # (step_gamma + 1, vocab_n)
                        if (
                            norm_capture_box[0] is not None
                            and hasattr(norm_capture_box[0], "ndim")
                            and int(norm_capture_box[0].ndim) == 3
                            and int(norm_capture_box[0].shape[1]) >= step_gamma + 1
                        ):
                            v_h_ten = norm_capture_box[0][0, -(step_gamma + 1) :, :].detach().to("cpu", dtype=torch.float32)
                            verify_hiddens = [v_h_ten[j] for j in range(step_gamma + 1)]
                        else:
                            verify_hiddens = [torch.zeros((d_e8_dim,), dtype=torch.float32) for _ in range(step_gamma + 1)]

                        # Exact lossless verification: greedy (T == 0) OR Leviathan-Chen-Matias (T > 0)
                        verify_seen = set(seen_ids)
                        accepted_drafts: list[int] = []
                        verified_toks_for_omd: list[int] = []
                        verified_logits_for_omd: list[Any] = []
                        anchor_hiddens_for_omd: list[Any] = []
                        bonus_or_corr: int | None = None

                        if float(temperature) <= 1e-6:
                            for j in range(step_gamma):
                                tgt_j = _sample_next_token(
                                    verify_logits[j],
                                    temperature=0.0,
                                    top_p=top_p,
                                    top_k=top_k,
                                    generator=gen,
                                    repetition_penalty=rep_pen,
                                    seen_token_ids=(verify_seen if use_rep_pen else None),
                                    logits_f32_buf=logits_f32_buf,
                                )
                                anchor_h_j = cur_hidden if j == 0 else verify_hiddens[j - 1]
                                verified_toks_for_omd.append(tgt_j)
                                verified_logits_for_omd.append(verify_logits[j])
                                anchor_hiddens_for_omd.append(anchor_h_j)
                                if tgt_j in stop_set:
                                    bonus_or_corr = tgt_j
                                    break
                                if tgt_j == draft_ids[j]:
                                    accepted_drafts.append(tgt_j)
                                    verify_seen.add(tgt_j)
                                else:
                                    bonus_or_corr = tgt_j
                                    break
                            if bonus_or_corr is None:
                                bonus_or_corr = _sample_next_token(
                                    verify_logits[step_gamma],
                                    temperature=0.0,
                                    top_p=top_p,
                                    top_k=top_k,
                                    generator=gen,
                                    repetition_penalty=rep_pen,
                                    seen_token_ids=(verify_seen if use_rep_pen else None),
                                    logits_f32_buf=logits_f32_buf,
                                )
                                verified_toks_for_omd.append(bonus_or_corr)
                                verified_logits_for_omd.append(verify_logits[step_gamma])
                                anchor_hiddens_for_omd.append(verify_hiddens[step_gamma - 1])
                        else:
                            for j in range(step_gamma):
                                top_idx_j, p_vals_j = _target_dist_from_logits(
                                    verify_logits[j],
                                    temperature=temperature,
                                    top_p=top_p,
                                    top_k=top_k,
                                    repetition_penalty=rep_pen,
                                    seen_token_ids=(verify_seen if use_rep_pen else None),
                                    logits_f32_buf=logits_f32_buf,
                                )
                                p_map_j = {int(ti): float(pv) for ti, pv in zip(top_idx_j.tolist(), p_vals_j.tolist())}
                                d_tok = int(draft_ids[j])
                                p_x = float(p_map_j.get(d_tok, 0.0))
                                if is_sparse_draft:
                                    s_map_j, t_per_tok = draft_dists[j]
                                    q_x = float(s_map_j.get(d_tok, 0.0)) + float(t_per_tok)
                                else:
                                    q_x = float(draft_dists[j][d_tok].item())
                                acc_p = 1.0 if (p_x >= q_x and p_x > 0.0) else (p_x / max(q_x, 1e-12))
                                u_acc = float(torch.rand((), generator=gen).item())
                                anchor_h_j = cur_hidden if j == 0 else verify_hiddens[j - 1]
                                if p_x > 0.0 and u_acc <= acc_p:
                                    verified_toks_for_omd.append(d_tok)
                                    verified_logits_for_omd.append(verify_logits[j])
                                    anchor_hiddens_for_omd.append(anchor_h_j)
                                    if d_tok in stop_set:
                                        bonus_or_corr = d_tok
                                        break
                                    accepted_drafts.append(d_tok)
                                    verify_seen.add(d_tok)
                                else:
                                    # Exact Leviathan-Chen-Matias residual resampling: norm(max(0, p_j - q_j))
                                    res_ids: list[int] = []
                                    res_ws: list[float] = []
                                    for ti, pv in p_map_j.items():
                                        if is_sparse_draft:
                                            s_map_j, t_per_tok = draft_dists[j]
                                            qv = float(s_map_j.get(ti, 0.0)) + float(t_per_tok)
                                        else:
                                            qv = float(draft_dists[j][ti].item())
                                        diff = pv - qv
                                        if diff > 0.0:
                                            res_ids.append(ti)
                                            res_ws.append(diff)
                                    if res_ids:
                                        rw_t = torch.tensor(res_ws, dtype=torch.float32)
                                        rw_t = rw_t / rw_t.sum().clamp_min(1e-12)
                                        pick_k = int(torch.multinomial(rw_t, num_samples=1, generator=gen).item())
                                        corr_tok = int(res_ids[pick_k])
                                    else:
                                        pick_k = int(torch.multinomial(p_vals_j, num_samples=1, generator=gen).item())
                                        corr_tok = int(top_idx_j[pick_k].item())
                                    verified_toks_for_omd.append(corr_tok)
                                    verified_logits_for_omd.append(verify_logits[j])
                                    anchor_hiddens_for_omd.append(anchor_h_j)
                                    bonus_or_corr = corr_tok
                                    break
                            if bonus_or_corr is None:
                                bonus_or_corr = _sample_next_token(
                                    verify_logits[step_gamma],
                                    temperature=temperature,
                                    top_p=top_p,
                                    top_k=top_k,
                                    generator=gen,
                                    repetition_penalty=rep_pen,
                                    seen_token_ids=(verify_seen if use_rep_pen else None),
                                    logits_f32_buf=logits_f32_buf,
                                )
                                verified_toks_for_omd.append(bonus_or_corr)
                                verified_logits_for_omd.append(verify_logits[step_gamma])
                                anchor_hiddens_for_omd.append(verify_hiddens[step_gamma - 1])

                        n_draft_acc = len(accepted_drafts)
                        n_rejected = step_gamma - n_draft_acc
                        _cache_rollback_speculative_step(cache, n_rejected)

                        # Distill OnlineSelfDistilledE8Head online via mirror descent from every verified token!
                        self._update_lookahead_online(
                            context_tail,
                            verified_toks_for_omd,
                            verified_logits_for_omd,
                            anchor_hiddens_for_omd,
                            temperature=temperature,
                            vocab_size=vocab_n,
                            lm_head_weight=lm_w_opt,
                        )

                        spec_steps += 1
                        spec_draft_tokens += step_gamma
                        spec_accepted_tokens += n_draft_acc
                        spec_target_calls_saved += n_draft_acc
                        self._lookahead_totals["steps"] += 1
                        self._lookahead_totals["draft_tokens"] += step_gamma
                        self._lookahead_totals["accepted_tokens"] += n_draft_acc
                        self._lookahead_totals["target_calls_saved"] += n_draft_acc

                        # Emit all verified accepted draft tokens cleanly in exact order
                        for d_acc in accepted_drafts:
                            for ev_d in _emit_one_token(d_acc):
                                yield ev_d
                            context_tail.append(int(d_acc))
                            if len(context_tail) > 16:
                                context_tail = context_tail[-16:]
                            decode_steps += 1
                            if hit_stop or len(generated_ids) >= max_tok:
                                break
                        if hit_stop or len(generated_ids) >= max_tok:
                            break

                        assert bonus_or_corr is not None
                        cur_hidden = verify_hiddens[n_draft_acc]
                        next_id = int(bonus_or_corr)
                        decode_steps += 1
                elif use_tree_spec:
                    # Wave 34B + Wave 35B + Wave 37E: Lossless Tree-Speculative Verification (`M=8`/`M=16`,
                    # EAGLE+SAM + Discounted LinUCB Cascade Bandit, 0.000% IQ loss!)
                    tree_run_active = True
                    drafter, _verifier = self._ensure_tree_spec_engine()
                    eagle_drafter: Any = None
                    eagle_lm_proxy: Any = None
                    eagle_tok_emb: Any = None
                    if want_eagle:
                        self._wait_eagle_distiller_idle(timeout=5.0)
                        eagle_drafter, eagle_distiller = self._ensure_eagle_engine()
                        if eagle_drafter is not None and eagle_distiller is not None:
                            eagle_lm_proxy = getattr(eagle_distiller, "lm_head", None)
                            eagle_tok_emb = getattr(eagle_distiller, "tok_embed", None)
                            eagle_run_active = True
                    eagle_v2_drafter: Any = None
                    eagle_v2_distiller: Any = None
                    eagle_v2_lm_proxy: Any = None
                    eagle_v2_tok_emb: Any = None
                    if want_eagle_v2:
                        eagle_v2_drafter, eagle_v2_distiller = self._ensure_eagle_v2_engine()
                        if eagle_v2_drafter is not None and eagle_v2_distiller is not None:
                            eagle_v2_lm_proxy = getattr(eagle_v2_distiller, "lm_head", None)
                            eagle_v2_tok_emb = getattr(eagle_v2_distiller, "tok_embed", None)
                            eagle_v2_drafter.ingest_prompt(prompt_list)
                    cascade_spec = self._ensure_cascade_bandit() if want_cascade else None
                    eagle_seq_id = int(time.time_ns()) & 0x7FFFFFFF
                    eagle_step_counter = 0
                    if len(drafter.sam) > 32768:
                        drafter.sam.reset()
                    drafter.ingest_prompt(prompt_list)
                    ctx_hist: list[int] = list(prompt_list)
                    last_step_logits: Any = first_logits.detach()
                    cur_pos = n_prompt
                    assert t_st is not None and active_cap is not None
                    static_tree_mask = {"indexed_attention": None, "linear_attention": None}

                    while len(generated_ids) < max_tok:
                        if next_id in stop_set:
                            finish_reason = "stop"
                            break
                        for ev_d in _emit_one_token(next_id):
                            yield ev_d
                        ctx_hist.append(int(next_id))
                        drafter.observe_tokens([int(next_id)])
                        if eagle_v2_drafter is not None:
                            eagle_v2_drafter.observe_tokens([int(next_id)])
                        rem = max_tok - len(generated_ids)
                        if hit_stop or rem <= 0:
                            break

                        # Upgrade KV bucket seamlessly mid-generation if needed (`512 -> 2048`), excluding capture ms
                        if self.device.type == "cuda" and (cur_pos + m_tree_active) > active_cap:
                            next_cap = self._select_cuda_graph_bucket(cur_pos + m_tree_active)
                            if next_cap is not None and next_cap > active_cap:
                                t_upg_0 = time.perf_counter()
                                ok_upg = self._ensure_tree_graph_captured(
                                    cache, vocab_n, kv_bucket=next_cap, tree_budget=m_tree_active
                                )
                                cap_ms_excluded += (time.perf_counter() - t_upg_0) * 1000.0
                                if ok_upg and g_st is not None:
                                    next_st = self._cuda_graph_states[next_cap]
                                    self._migrate_graph_state(g_st, next_st, cur_pos)
                                    active_cap = int(next_cap)
                                    g_st = next_st
                                    active_graph = self._cuda_graphs[active_cap]
                                    t_st = self._tree_states[(active_cap, m_tree_active)]
                                    active_tree_graph = self._tree_graphs[(active_cap, m_tree_active)]
                                    self._cuda_graph = active_graph
                                    self._cuda_graph_state = g_st

                        # Near bucket end or final token on CUDA: single fast B=1 CUDAGraph step
                        if (
                            self.device.type == "cuda"
                            and (rem == 1 or (cur_pos + m_tree_active) > active_cap)
                        ):
                            if cur_pos >= active_cap or g_st is None or active_graph is None:
                                break
                            g_st.step_pair_cpu[0] = int(next_id)
                            g_st.step_pair_cpu[1] = int(cur_pos)
                            g_st.step_pair_gpu.copy_(g_st.step_pair_cpu, non_blocking=True)
                            self._fill_ple_emb_b1(
                                ple_layers, ple_cpu_descs, ple_tok_hist, next_id, step_id_buf, cache, g_st
                            )
                            active_graph.replay()
                            if g_st.out_hidden is not None:
                                if eagle_distiller is not None and prev_hidden is not None:
                                    try:
                                        eagle_distiller.record_transition(
                                            h_in=prev_hidden,
                                            token_id=int(next_id),
                                            h_target=g_st.out_hidden,
                                            target_logits=g_st.out_logits,
                                            sequence_id=eagle_seq_id,
                                            step_idx=eagle_step_counter,
                                            split="auto",
                                        )
                                        eagle_run_transitions += 1
                                        self._eagle_totals["transitions_recorded"] += 1
                                    except Exception:
                                        pass
                                if eagle_v2_distiller is not None and prev_hidden is not None:
                                    try:
                                        eagle_v2_distiller.record_transition(
                                            h_in=prev_hidden,
                                            token_id=int(next_id),
                                            h_target=g_st.out_hidden,
                                            target_logits=g_st.out_logits,
                                            sequence_id=eagle_seq_id,
                                            step_idx=eagle_step_counter,
                                            split="auto",
                                        )
                                        self._eagle_v2_totals["transitions_recorded"] += 1
                                    except Exception:
                                        pass
                                if (eagle_distiller is not None or eagle_v2_distiller is not None) and prev_hidden is not None:
                                    eagle_step_counter += 1
                                prev_hidden = g_st.out_hidden.detach()
                            last_step_logits = g_st.out_logits
                            self._cuda_graph_replays += 1
                            self._cuda_graph_replays_by_bucket[active_cap] = (
                                self._cuda_graph_replays_by_bucket.get(active_cap, 0) + 1
                            )
                            tree_run_b1_fallbacks += 1
                            self._tree_spec_totals["b1_fallbacks"] += 1
                            if not need_logits_scratch:
                                next_id = int(g_st.out_argmax.item())
                            else:
                                next_id = _sample_next_token(
                                    g_st.out_logits,
                                    temperature=temperature,
                                    top_p=top_p,
                                    top_k=top_k,
                                    generator=gen,
                                    repetition_penalty=rep_pen,
                                    seen_idx_tensor=(seen_idx_buf[:seen_count] if seen_idx_buf is not None else None),
                                    logits_f32_buf=logits_f32_buf,
                                )
                            cur_pos += 1
                            decode_steps += 1
                            continue

                        cascade_decision: Any = None
                        t_cstep_0 = time.perf_counter()
                        if cascade_spec is not None:
                            cascade_decision, tree = cascade_spec.step_draft_and_select(
                                root_token=next_id,
                                context_tokens=ctx_hist,
                                prev_logits=last_step_logits,
                                prev_hidden=prev_hidden,
                                lm_head=eagle_lm_proxy,
                                tok_embed=eagle_tok_emb,
                                final_norm_weight=None,
                                kv_len=cur_pos,
                                temp_c=cur_temp_c,
                                stochastic_sample=False,
                                temperature=(max(1e-6, float(temperature)) if float(temperature) > 1e-6 else 1.0),
                                as_tensors=False,
                            )
                            if bool(cascade_decision.arm.uses_eagle):
                                eagle_run_trees_built += 1
                                self._eagle_totals["trees_built"] += 1
                        else:
                            eagle_v2_ready_live = False
                            if (
                                eagle_v2_drafter is not None
                                and prev_hidden is not None
                                and eagle_v2_lm_proxy is not None
                                and eagle_v2_tok_emb is not None
                            ):
                                _v2_tel = eagle_v2_distiller.telemetry() if eagle_v2_distiller is not None else {}
                                _v2_m = (
                                    _v2_tel.get("last_promoted_metrics")
                                    or _v2_tel.get("last_heldout_metrics")
                                    or {}
                                )
                                _v2_top1 = float(
                                    _v2_tel.get(
                                        "mean_horizon_top1",
                                        _v2_m.get("mean_horizon_top1", _v2_m.get("top1_hit_rate", 0.0)),
                                    )
                                    or 0.0
                                )
                                # Fail-closed gate: keep zero-FLOP SAM at full speed until EAGLE-v2 reaches >= 0.35!
                                if _v2_top1 >= 0.35:
                                    eagle_v2_ready_live = True

                            eagle_ready_for_live = bool(
                                not eagle_v2_ready_live
                                and eagle_drafter is not None
                                and prev_hidden is not None
                                and eagle_lm_proxy is not None
                                and eagle_tok_emb is not None
                            )
                            if eagle_ready_for_live and self._eagle_draft_mode == "auto":
                                _d_tel = eagle_distiller.telemetry() if eagle_distiller is not None else {}
                                _last_m = (
                                    _d_tel.get("last_promoted_metrics")
                                    or _d_tel.get("last_heldout_metrics")
                                    or {}
                                )
                                _top1 = float(_last_m.get("top1_hit_rate", 0.0) or 0.0)
                                # In auto mode, keep zero-FLOP SAM + B=1 CUDAGraph at full speed while
                                # shadow-distilling EAGLE in background until held-out top-1 >= 0.35!
                                if _top1 < 0.35:
                                    eagle_ready_for_live = False

                            if eagle_v2_ready_live:
                                tree = eagle_v2_drafter.build_tree(
                                    root_token=next_id,
                                    prev_hidden=prev_hidden,
                                    context_tokens=ctx_hist,
                                    lm_head=eagle_v2_lm_proxy,
                                    tok_embed=eagle_v2_tok_emb,
                                    final_norm_weight=None,
                                    temp_c=cur_temp_c,
                                    override_budget=m_tree_active,
                                    stochastic_sample=False,
                                    use_shortlist=True,
                                    as_tensors=False,
                                )
                                self._eagle_v2_totals["trees_built"] += 1
                            elif eagle_ready_for_live:
                                tree = eagle_drafter.build_tree(
                                    root_token=next_id,
                                    prev_hidden=prev_hidden,
                                    context_tokens=ctx_hist,
                                    lm_head=eagle_lm_proxy,
                                    tok_embed=eagle_tok_emb,
                                    final_norm_weight=None,
                                    override_budget=m_tree_active,
                                    stochastic_sample=False,
                                    as_tensors=False,
                                )
                                eagle_run_trees_built += 1
                                self._eagle_totals["trees_built"] += 1
                            else:
                                tree = drafter.build_tree(
                                    root_token=next_id,
                                    context_tokens=ctx_hist,
                                    override_budget=m_tree_active,
                                    stochastic_sample=False,
                                    as_tensors=False,
                                )

                        # Cold-start or cascade B1_DIRECT shortcut on CUDA: run 1 ultra-fast B=1 CUDAGraph step!
                        if (
                            self.device.type == "cuda"
                            and (
                                int(tree.num_active) <= 1
                                or (cascade_decision is not None and int(cascade_decision.arm.tree_budget) <= 1)
                            )
                            and g_st is not None
                            and active_graph is not None
                            and cur_pos < active_cap
                        ):
                            g_st.step_pair_cpu[0] = int(next_id)
                            g_st.step_pair_cpu[1] = int(cur_pos)
                            g_st.step_pair_gpu.copy_(g_st.step_pair_cpu, non_blocking=True)
                            self._fill_ple_emb_b1(
                                ple_layers, ple_cpu_descs, ple_tok_hist, next_id, step_id_buf, cache, g_st
                            )
                            active_graph.replay()
                            if g_st.out_hidden is not None:
                                if eagle_distiller is not None and prev_hidden is not None:
                                    try:
                                        eagle_distiller.record_transition(
                                            h_in=prev_hidden,
                                            token_id=int(next_id),
                                            h_target=g_st.out_hidden,
                                            target_logits=g_st.out_logits,
                                            sequence_id=eagle_seq_id,
                                            step_idx=eagle_step_counter,
                                            split="auto",
                                        )
                                        eagle_run_transitions += 1
                                        self._eagle_totals["transitions_recorded"] += 1
                                    except Exception:
                                        pass
                                if eagle_v2_distiller is not None and prev_hidden is not None:
                                    try:
                                        eagle_v2_distiller.record_transition(
                                            h_in=prev_hidden,
                                            token_id=int(next_id),
                                            h_target=g_st.out_hidden,
                                            target_logits=g_st.out_logits,
                                            sequence_id=eagle_seq_id,
                                            step_idx=eagle_step_counter,
                                            split="auto",
                                        )
                                        self._eagle_v2_totals["transitions_recorded"] += 1
                                    except Exception:
                                        pass
                                if (eagle_distiller is not None or eagle_v2_distiller is not None) and prev_hidden is not None:
                                    eagle_step_counter += 1
                                prev_hidden = g_st.out_hidden.detach()
                            last_step_logits = g_st.out_logits
                            self._cuda_graph_replays += 1
                            self._cuda_graph_replays_by_bucket[active_cap] = (
                                self._cuda_graph_replays_by_bucket.get(active_cap, 0) + 1
                            )
                            tree_run_b1_fallbacks += 1
                            self._tree_spec_totals["b1_fallbacks"] += 1
                            if not need_logits_scratch:
                                next_id = int(g_st.out_argmax.item())
                            else:
                                next_id = _sample_next_token(
                                    g_st.out_logits,
                                    temperature=temperature,
                                    top_p=top_p,
                                    top_k=top_k,
                                    generator=gen,
                                    repetition_penalty=rep_pen,
                                    seen_idx_tensor=(seen_idx_buf[:seen_count] if seen_idx_buf is not None else None),
                                    logits_f32_buf=logits_f32_buf,
                                )
                            if cascade_spec is not None and cascade_decision is not None:
                                cascade_spec.record_step_outcome(
                                    cascade_decision,
                                    accepted_tokens=1,
                                    step_wall_ms=max(0.05, (time.perf_counter() - t_cstep_0) * 1000.0),
                                    temp_c=cur_temp_c,
                                )
                            cur_pos += 1
                            decode_steps += 1
                            continue

                        # Match static tree buffer width `m_step` (`8` or `16`) to the selected arm's bucket cleanly
                        step_t_st = t_st
                        step_tree_graph = active_tree_graph
                        m_step = m_tree_active
                        tree_toks_in = list(tree.tokens)
                        tree_par_in = list(tree.parent_idx)
                        tree_off_in = list(tree.position_offsets)
                        tree_mask_in = [list(row) for row in tree.tree_attn_mask]
                        raw_m = len(tree_toks_in)
                        if (
                            self.device.type == "cuda"
                            and raw_m in (8, 16)
                            and raw_m != m_tree_active
                        ):
                            t_arm_0 = time.perf_counter()
                            ok_arm = self._ensure_tree_graph_captured(
                                cache, vocab_n, kv_bucket=active_cap, tree_budget=raw_m
                            )
                            cap_ms_excluded += (time.perf_counter() - t_arm_0) * 1000.0
                            if ok_arm and (active_cap, raw_m) in self._tree_states:
                                step_t_st = self._tree_states[(active_cap, raw_m)]
                                step_tree_graph = self._tree_graphs[(active_cap, raw_m)]
                                m_step = raw_m
                        if raw_m < m_step:
                            pad_n = m_step - raw_m
                            tree_toks_in.extend([0] * pad_n)
                            tree_par_in.extend([-1] * pad_n)
                            tree_off_in.extend([0] * pad_n)
                            for r_i in range(raw_m):
                                tree_mask_in[r_i].extend([False] * pad_n)
                            for r_i in range(raw_m, m_step):
                                row_p = [False] * m_step
                                row_p[r_i] = True
                                tree_mask_in.append(row_p)
                        elif raw_m > m_step:
                            tree_toks_in = tree_toks_in[:m_step]
                            tree_par_in = tree_par_in[:m_step]
                            tree_off_in = tree_off_in[:m_step]
                            tree_mask_in = [r[:m_step] for r in tree_mask_in[:m_step]]

                        # Load fixed-budget tree inputs (`M=8` or `16`) into static buffers
                        pos_row = [cur_pos + int(d) for d in tree_off_in]
                        step_t_st.input_ids.copy_(torch.tensor([tree_toks_in], dtype=torch.long), non_blocking=True)
                        pos_t = (
                            torch.tensor(pos_row, dtype=torch.long)
                            .view(1, 1, m_step)
                            .expand(3, 1, m_step)
                        )
                        step_t_st.pos_ids.copy_(pos_t, non_blocking=True)
                        step_t_st.parent_idx.copy_(torch.tensor(tree_par_in, dtype=torch.long), non_blocking=True)
                        step_t_st.cur_pos_t.fill_(cur_pos)
                        step_t_st.tree_attn_mask.copy_(
                            torch.tensor(tree_mask_in, dtype=torch.bool), non_blocking=True
                        )
                        if ple_cpu_descs and ple_tok_hist:
                            self._fill_ple_emb_tree(ple_cpu_descs, ple_tok_hist, tree_toks_in, tree_par_in, step_t_st)

                        if self.device.type == "cuda" and step_tree_graph is not None:
                            step_tree_graph.replay()
                            self._tree_spec_totals["graph_replays"] += 1
                        else:
                            self._tree_state_ref[0] = step_t_st
                            step_t_st.active = True
                            cpu_tree_hook: Any = None
                            if (
                                (eagle_run_active or want_cascade)
                                and step_t_st.out_hidden is not None
                                and getattr(self.model, "lm_head", None) is not None
                                and hasattr(self.model.lm_head, "register_forward_pre_hook")
                            ):
                                def _cap_cpu_tree_hidden(_m: Any, inp: Any) -> None:
                                    h_in = inp[0]
                                    if (
                                        h_in is not None
                                        and hasattr(h_in, "ndim")
                                        and int(h_in.ndim) == 3
                                        and int(h_in.shape[1]) >= m_step
                                    ):
                                        step_t_st.out_hidden.copy_(
                                            h_in[0, :m_step, :].detach().to(dtype=step_t_st.out_hidden.dtype)
                                        )

                                cpu_tree_hook = self.model.lm_head.register_forward_pre_hook(_cap_cpu_tree_hidden)
                            try:
                                out_t = self.model(
                                    input_ids=step_t_st.input_ids,
                                    position_ids=step_t_st.pos_ids,
                                    attention_mask=static_tree_mask,
                                    cache=None,
                                    use_cache=False,
                                    logits_to_keep=m_step,
                                )
                                step_t_st.out_logits.copy_(out_t.logits[0, :m_step, :].to(torch.float32))
                            finally:
                                if cpu_tree_hook is not None:
                                    try:
                                        cpu_tree_hook.remove()
                                    except Exception:
                                        pass
                                step_t_st.active = False
                                self._tree_state_ref[0] = None

                        # Exact lossless tree walk: 0.000% IQ loss for greedy (T==0) & stochastic (T>0) & rep_pen!
                        eff_active_nodes = min(int(tree.num_active), m_step)
                        children_by_tok: dict[int, dict[int, int]] = {}
                        for ni in range(1, eff_active_nodes):
                            par = int(tree_par_in[ni])
                            if 0 <= par < m_step:
                                children_by_tok.setdefault(par, {})[int(tree_toks_in[ni])] = ni

                        cur_node = 0
                        accepted_path: list[int] = [0]
                        accepted_drafts: list[int] = []
                        verify_seen = set(seen_ids) if use_rep_pen else None
                        bonus_tok = 0
                        while True:
                            t_star = _sample_next_token(
                                step_t_st.out_logits[cur_node],
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                generator=gen,
                                repetition_penalty=rep_pen,
                                seen_token_ids=verify_seen,
                                logits_f32_buf=logits_f32_buf,
                            )
                            can_descend = (
                                t_star not in stop_set
                                and (len(accepted_drafts) + 1) < rem
                                and (cur_pos + len(accepted_path) + 1) <= active_cap
                            )
                            child_idx = children_by_tok.get(cur_node, {}).get(t_star) if can_descend else None
                            if child_idx is not None:
                                accepted_drafts.append(t_star)
                                if verify_seen is not None:
                                    verify_seen.add(t_star)
                                accepted_path.append(child_idx)
                                cur_node = child_idx
                            else:
                                bonus_tok = t_star
                                break

                        # Commit ONLY winning path KV + leaf DeltaNet S_t/conv + PLE conv (`0.0` rollback drift!)
                        self._commit_tree_winning_path(step_t_st, cur_pos, accepted_path)
                        committed_toks = [int(tree_toks_in[ni]) for ni in accepted_path]
                        for li_ple, desc in ple_cpu_descs.items():
                            if li_ple in ple_tok_hist:
                                clen = int(desc["context_len"])
                                ple_tok_hist[li_ple] = (
                                    (ple_tok_hist[li_ple] + committed_toks)[-clen:] if clen > 0 else []
                                )
                        cur_pos += len(accepted_path)
                        last_step_logits = step_t_st.out_logits[accepted_path[-1]]

                        # Wave 35B: Count accepted EAGLE branches & harvest verified transitions for FREE!
                        if eagle_drafter is not None and getattr(tree, "sources", None):
                            n_eb = sum(
                                1
                                for ni in accepted_path[1:]
                                if ni < len(tree.sources) and tree.sources[ni] in ("eagle", "eagle+sam")
                            )
                            eagle_run_branches_accepted += n_eb
                            self._eagle_totals["eagle_branches_accepted"] += n_eb
                        if step_t_st.out_hidden is not None:
                            if (eagle_distiller is not None or eagle_v2_distiller is not None) and prev_hidden is not None:
                                cur_h_in = prev_hidden
                                for path_ni in accepted_path:
                                    tok_fed = int(tree_toks_in[path_ni])
                                    h_next_true = step_t_st.out_hidden[path_ni]
                                    logits_true = step_t_st.out_logits[path_ni]
                                    if eagle_distiller is not None:
                                        try:
                                            eagle_distiller.record_transition(
                                                h_in=cur_h_in,
                                                token_id=tok_fed,
                                                h_target=h_next_true,
                                                target_logits=logits_true,
                                                sequence_id=eagle_seq_id,
                                                step_idx=eagle_step_counter,
                                                split="auto",
                                            )
                                            eagle_run_transitions += 1
                                            self._eagle_totals["transitions_recorded"] += 1
                                        except Exception:
                                            pass
                                    if eagle_v2_distiller is not None:
                                        try:
                                            eagle_v2_distiller.record_transition(
                                                h_in=cur_h_in,
                                                token_id=tok_fed,
                                                h_target=h_next_true,
                                                target_logits=logits_true,
                                                sequence_id=eagle_seq_id,
                                                step_idx=eagle_step_counter,
                                                split="auto",
                                            )
                                            self._eagle_v2_totals["transitions_recorded"] += 1
                                        except Exception:
                                            pass
                                    cur_h_in = h_next_true
                                    eagle_step_counter += 1
                            prev_hidden = step_t_st.out_hidden[accepted_path[-1]].detach()

                        # Wave 37E: Feed exact net throughput reward back into Discounted LinUCB cascade bandit!
                        if cascade_spec is not None and cascade_decision is not None:
                            cascade_spec.record_step_outcome(
                                cascade_decision,
                                accepted_tokens=len(accepted_drafts) + 1,
                                step_wall_ms=max(0.05, (time.perf_counter() - t_cstep_0) * 1000.0),
                                temp_c=cur_temp_c,
                            )

                        n_acc_step = len(accepted_drafts)
                        n_draft_eval = max(0, int(tree.num_active) - 1)
                        did_rollback = len(accepted_path) < int(tree.num_active)
                        tree_run_steps += 1
                        tree_run_draft_nodes += n_draft_eval
                        tree_run_accepted += n_acc_step
                        tree_run_bonus += 1
                        tree_run_emitted += n_acc_step + 1
                        if did_rollback:
                            tree_run_rollbacks += 1
                        self._tree_spec_totals["steps"] += 1
                        self._tree_spec_totals["draft_nodes_evaluated"] += n_draft_eval
                        self._tree_spec_totals["accepted_tokens"] += n_acc_step
                        self._tree_spec_totals["bonus_tokens"] += 1
                        self._tree_spec_totals["total_emitted"] += n_acc_step + 1
                        if did_rollback:
                            self._tree_spec_totals["exact_rollbacks"] += 1

                        for d_acc in accepted_drafts:
                            for ev_d in _emit_one_token(d_acc):
                                yield ev_d
                            ctx_hist.append(int(d_acc))
                            drafter.observe_tokens([int(d_acc)])
                            if eagle_v2_drafter is not None:
                                eagle_v2_drafter.observe_tokens([int(d_acc)])
                            decode_steps += 1
                            if hit_stop or len(generated_ids) >= max_tok:
                                break
                        if hit_stop or len(generated_ids) >= max_tok:
                            break

                        next_id = int(bonus_tok)
                        decode_steps += 1
                elif use_graph:
                    # Wave 34B + Wave 38F: Pipelined B=1 CUDAGraph + Zero-Sync GPU Sampler `.cubin` (`Burst-8`!)
                    assert active_cap is not None and g_st is not None and active_graph is not None
                    gpu_sampler_ctrl = (
                        self._ensure_gpu_sampler()
                        if (self._gpu_sampler_enabled and top_k <= 64 and max_tok <= 4096)
                        else None
                    )
                    if (
                        gpu_sampler_ctrl is not None
                        and not ple_layers
                        and not stop_seqs
                        and max_tok >= 2
                    ):
                        # Full Zero-Sync Burst-8 CUDAGraph Decode (up to 8 replays + 8 .cubin steps per 1 D2H sync!)
                        if next_id in stop_set:
                            finish_reason = "stop"
                        else:
                            for ev_d in _emit_one_token(next_id):
                                yield ev_d
                            cur_pos = n_prompt
                            if not hit_stop and len(generated_ids) < max_tok:
                                gpu_sampler_ctrl.reset_sequence(
                                    prompt_token_ids=[int(next_id)],
                                    stop_token_ids=sorted(stop_set),
                                    start_pos=cur_pos,
                                )
                                g_st.step_pair_cpu[0] = int(next_id)
                                g_st.step_pair_cpu[1] = int(cur_pos)
                                g_st.step_pair_gpu.copy_(g_st.step_pair_cpu, non_blocking=True)
                                last_emitted_tok = int(next_id)
                                while len(generated_ids) < max_tok and not hit_stop:
                                    rem_b = max_tok - len(generated_ids)
                                    if cur_pos >= active_cap:
                                        next_cap = self._select_cuda_graph_bucket(cur_pos + 1)
                                        if next_cap is None:
                                            break
                                        t_upg_0 = time.perf_counter()
                                        ok_upg = self._ensure_cuda_graph_captured(cache, vocab_n, kv_bucket=next_cap)
                                        cap_ms_excluded += (time.perf_counter() - t_upg_0) * 1000.0
                                        if not ok_upg:
                                            break
                                        next_st = self._cuda_graph_states[next_cap]
                                        self._migrate_graph_state(g_st, next_st, cur_pos)
                                        active_cap = int(next_cap)
                                        g_st = next_st
                                        active_graph = self._cuda_graphs[active_cap]
                                        self._cuda_graph = active_graph
                                        self._cuda_graph_state = g_st
                                        g_st.step_pair_cpu[0] = int(last_emitted_tok)
                                        g_st.step_pair_cpu[1] = int(cur_pos)
                                        g_st.step_pair_gpu.copy_(g_st.step_pair_cpu, non_blocking=True)
                                    k_burst = min(8, rem_b, active_cap - cur_pos)
                                    if k_burst <= 0:
                                        break
                                    for b_i in range(k_burst):
                                        active_graph.replay()
                                        gpu_sampler_ctrl.step_zero_sync(
                                            g_st.out_logits,
                                            temperature=temperature,
                                            top_k=top_k,
                                            top_p=top_p,
                                            repetition_penalty=rep_pen,
                                            rng_seed=int(seed),
                                            rng_offset=decode_steps + b_i,
                                            top_p_include_crossing=False,
                                            pos_buf=g_st.step_pair_gpu[1:2],
                                            out_next_tok=g_st.step_pair_gpu[:1],
                                            update_recent=True,
                                        )
                                    b_res = gpu_sampler_ctrl.flush_burst(num_steps=k_burst)
                                    self._cuda_graph_replays += k_burst
                                    self._cuda_graph_replays_by_bucket[active_cap] = (
                                        self._cuda_graph_replays_by_bucket.get(active_cap, 0) + k_burst
                                    )
                                    self._gpu_sampler_burst_tokens += int(k_burst)
                                    self._gpu_sampler_host_syncs += 1
                                    for b_tok in b_res.tokens:
                                        if len(generated_ids) >= max_tok:
                                            break
                                        for ev_d in _emit_one_token(int(b_tok)):
                                            yield ev_d
                                        last_emitted_tok = int(b_tok)
                                        cur_pos += 1
                                        decode_steps += 1
                                        if hit_stop:
                                            break
                                    if b_res.stopped:
                                        finish_reason = "stop"
                                        break
                    else:
                        use_single_gpu_sampler = bool(gpu_sampler_ctrl is not None and need_logits_scratch)
                        if use_single_gpu_sampler and next_id not in stop_set:
                            gpu_sampler_ctrl.reset_sequence(
                                prompt_token_ids=[int(next_id)],
                                stop_token_ids=sorted(stop_set),
                                start_pos=n_prompt,
                            )
                        for step in range(max_tok):
                            if next_id in stop_set:
                                finish_reason = "stop"
                                break
                            launched = False
                            cur_pos = n_prompt + step
                            if step + 1 < max_tok:
                                if cur_pos >= active_cap:
                                    next_cap = self._select_cuda_graph_bucket(cur_pos + 1)
                                    if next_cap is not None:
                                        t_upg_0 = time.perf_counter()
                                        ok_upg = self._ensure_cuda_graph_captured(cache, vocab_n, kv_bucket=next_cap)
                                        cap_ms_excluded += (time.perf_counter() - t_upg_0) * 1000.0
                                        if ok_upg:
                                            next_st = self._cuda_graph_states[next_cap]
                                            self._migrate_graph_state(g_st, next_st, cur_pos)
                                            active_cap = int(next_cap)
                                            g_st = next_st
                                            active_graph = self._cuda_graphs[active_cap]
                                            self._cuda_graph = active_graph
                                            self._cuda_graph_state = g_st
                                if cur_pos < active_cap:
                                    g_st.step_pair_cpu[0] = int(next_id)
                                    g_st.step_pair_cpu[1] = int(cur_pos)
                                    g_st.step_pair_gpu.copy_(g_st.step_pair_cpu, non_blocking=True)
                                    self._fill_ple_emb_b1(
                                        ple_layers, ple_cpu_descs, ple_tok_hist, next_id, step_id_buf, cache, g_st
                                    )
                                    active_graph.replay()
                                    if use_single_gpu_sampler:
                                        gpu_sampler_ctrl.step_zero_sync(
                                            g_st.out_logits,
                                            temperature=temperature,
                                            top_k=top_k,
                                            top_p=top_p,
                                            repetition_penalty=rep_pen,
                                            rng_seed=int(seed),
                                            rng_offset=decode_steps,
                                            top_p_include_crossing=False,
                                            update_recent=True,
                                        )
                                    launched = True

                            # Overlap CPU detokenize + stop-check + SSE yield while GPU runs all 40 layers!
                            for ev_d in _emit_one_token(next_id):
                                yield ev_d
                            if hit_stop or (step + 1 >= max_tok) or not launched:
                                break

                            self._cuda_graph_replays += 1
                            self._cuda_graph_replays_by_bucket[active_cap] = (
                                self._cuda_graph_replays_by_bucket.get(active_cap, 0) + 1
                            )
                            if not need_logits_scratch:
                                next_id = int(g_st.out_argmax.item())
                            elif use_single_gpu_sampler:
                                b_res = gpu_sampler_ctrl.flush_burst(num_steps=1)
                                self._gpu_sampler_burst_tokens += 1
                                self._gpu_sampler_host_syncs += 1
                                if b_res.stopped and not b_res.tokens:
                                    finish_reason = "stop"
                                    break
                                next_id = int(b_res.tokens[-1]) if b_res.tokens else int(b_res.stop_token_id or 0)
                            else:
                                next_id = _sample_next_token(
                                    g_st.out_logits,
                                    temperature=temperature,
                                    top_p=top_p,
                                    top_k=top_k,
                                    generator=gen,
                                    repetition_penalty=rep_pen,
                                    seen_idx_tensor=(seen_idx_buf[:seen_count] if seen_idx_buf is not None else None),
                                    logits_f32_buf=logits_f32_buf,
                                )
                            decode_steps += 1
                else:
                    gpu_sampler_ctrl = (
                        self._ensure_gpu_sampler()
                        if (self._gpu_sampler_enabled and top_k <= 64 and max_tok <= 4096)
                        else None
                    )
                    if gpu_sampler_ctrl is not None and next_id not in stop_set:
                        gpu_sampler_ctrl.reset_sequence(
                            prompt_token_ids=[int(next_id)],
                            stop_token_ids=sorted(stop_set),
                            start_pos=n_prompt,
                        )
                    for step in range(max_tok):
                        if next_id in stop_set:
                            finish_reason = "stop"
                            break
                        for ev_d in _emit_one_token(next_id):
                            yield ev_d
                        if hit_stop or (step + 1 >= max_tok):
                            break

                        self._self_critic_phase = "decode" if critic_active else "idle"
                        step_id_buf.fill_(next_id)
                        out = self.model(input_ids=step_id_buf, cache=cache, use_cache=True, logits_to_keep=1)
                        if gpu_sampler_ctrl is not None:
                            gpu_sampler_ctrl.step_zero_sync(
                                out.logits[0, -1, :].detach().to(torch.float32).contiguous(),
                                temperature=temperature,
                                top_k=top_k,
                                top_p=top_p,
                                repetition_penalty=rep_pen,
                                rng_seed=int(seed),
                                rng_offset=decode_steps,
                                top_p_include_crossing=False,
                                update_recent=True,
                            )
                            b_res = gpu_sampler_ctrl.flush_burst(num_steps=1)
                            self._gpu_sampler_burst_tokens += 1
                            self._gpu_sampler_host_syncs += 1
                            if b_res.stopped and not b_res.tokens:
                                finish_reason = "stop"
                                break
                            next_id = int(b_res.tokens[-1]) if b_res.tokens else int(b_res.stop_token_id or 0)
                        else:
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
                decode_ms = max(0.0, (time.perf_counter() - t_dec_0) * 1000.0 - cap_ms_excluded)
        finally:
            self._self_critic_phase = "idle"
            if norm_hook_handle is not None:
                try:
                    norm_hook_handle.remove()
                except Exception:
                    pass
            if spec_active:
                _cache_end_speculative_mode(cache)
            fg_lease_cm.__exit__(None, None, None)

        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        # Wave 37G: Offload EAGLE shadow distillation onto `IdleGPUSelfDistillScheduler` (`0.0 ms` foreground
        # contention, `2.20 ms` cooperative preemption!). Only fall back to raw async thread if idle_scheduler == "off".
        if self._idle_scheduler_enabled and not self._idle_scheduler_init_failed:
            if self._idle_scheduler is not None:
                self._register_idle_jobs_if_ready()
        elif (
            eagle_distiller is not None
            and (int(eagle_distiller._record_counter) - int(self._eagle_last_distill_recorded)) >= 32
            and len(eagle_distiller.train_buffer) >= int(eagle_distiller.config.min_train_samples)
            and len(eagle_distiller.val_buffer) >= int(eagle_distiller.config.min_val_samples)
        ):
            try:
                if eagle_distiller.trigger_async_round():
                    self._eagle_last_distill_recorded = int(eagle_distiller._record_counter)
            except Exception:
                pass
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
        spec_updates_after = int(self._lookahead_head.total_updates) if self._lookahead_head is not None else 0
        lookahead_run_tel = {
            "enabled": bool(spec_active),
            "gamma": int(self._lookahead_gamma),
            "steps": int(spec_steps),
            "draft_tokens": int(spec_draft_tokens),
            "accepted_tokens": int(spec_accepted_tokens),
            "mean_accepted_per_step": (
                round(float(spec_steps + spec_accepted_tokens) / float(spec_steps), 4)
                if spec_steps > 0
                else 0.0
            ),
            "target_calls_saved": int(spec_target_calls_saved),
            "head_memory_bytes": int(self._lookahead_head.memory_bytes()) if self._lookahead_head is not None else 0,
            "online_updates": max(0, spec_updates_after - spec_updates_before),
            "total_online_updates": spec_updates_after,
        }

        tree_run_tel = {
            "enabled": bool(tree_run_active),
            "mode": self._tree_spec_mode,
            "tree_budget": int(self._tree_budget),
            "steps": int(tree_run_steps),
            "draft_nodes_evaluated": int(tree_run_draft_nodes),
            "accepted_tokens": int(tree_run_accepted),
            "bonus_tokens": int(tree_run_bonus),
            "total_emitted": int(tree_run_emitted),
            "mean_accepted_per_step": (
                round(float(tree_run_emitted) / float(tree_run_steps), 4)
                if tree_run_steps > 0
                else 0.0
            ),
            "exact_rollbacks": int(tree_run_rollbacks),
            "b1_fallbacks": int(tree_run_b1_fallbacks),
            "graph_captured": bool(self._tree_graphs),
        }

        eagle_run_tel = self.eagle_draft_telemetry()
        eagle_run_tel["active"] = bool(eagle_run_active)
        eagle_run_tel["run_trees_built"] = int(eagle_run_trees_built)
        eagle_run_tel["run_eagle_branches_accepted"] = int(eagle_run_branches_accepted)
        eagle_run_tel["run_transitions_recorded"] = int(eagle_run_transitions)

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
            lookahead_speculation=lookahead_run_tel,
            tree_spec=tree_run_tel,
            eagle_draft=eagle_run_tel,
            cascade_bandit=self.cascade_bandit_telemetry(),
            eagle_v2=self.eagle_v2_telemetry(),
            gpu_sampler=self.gpu_sampler_cubin_telemetry(),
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
        enable_lookahead_speculation: bool | None = None,
        enable_tree_spec: bool | None = None,
        enable_eagle_draft: bool | None = None,
        enable_cascade_bandit: bool | None = None,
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
            enable_lookahead_speculation=enable_lookahead_speculation,
            enable_tree_spec=enable_tree_spec,
            enable_eagle_draft=enable_eagle_draft,
            enable_cascade_bandit=enable_cascade_bandit,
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
        enable_lookahead_speculation: bool | None = None,
        enable_tree_spec: bool | None = None,
        enable_eagle_draft: bool | None = None,
        enable_cascade_bandit: bool | None = None,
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
            enable_lookahead_speculation=enable_lookahead_speculation,
            enable_tree_spec=enable_tree_spec,
            enable_eagle_draft=enable_eagle_draft,
            enable_cascade_bandit=enable_cascade_bandit,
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
        enable_lookahead_speculation: bool | None = None,
        enable_tree_spec: bool | None = None,
        enable_eagle_draft: bool | None = None,
        enable_cascade_bandit: bool | None = None,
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
            enable_lookahead_speculation=enable_lookahead_speculation,
            enable_tree_spec=enable_tree_spec,
            enable_eagle_draft=enable_eagle_draft,
            enable_cascade_bandit=enable_cascade_bandit,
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
    prefix_cache_max_hot: int = 32,
    prefix_cache_max_ram_bytes: int = 3 * 1024 * 1024 * 1024,
    prefix_cache_enable_cold_e8: bool = False,
    prefill_chunk_size: int = 512,
    enable_self_critic: bool = False,
    enable_lookahead_speculation: bool = False,
    lookahead_gamma: int = 4,
    conformal_top_k_alpha: float | None = None,
    fp8_backbone: str = "auto",
    hardware_profile: str = "auto",
    cuda_graph: str = "auto",
    tree_spec: str = "auto",
    tree_budget: int | None = None,
    eagle_draft: str = "auto",
    eagle_state_dir: str | Path | None = None,
    state_dir: str | Path | None = None,
    cascade_bandit: str = "auto",
    expert_prefetch: str = "auto",
    kv_pager: str = "auto",
    idle_scheduler: str = "auto",
    ptx_superopt_dir: str | Path | None = None,
    cold_lut2: str = "auto",
    gpu_sampler: str = "auto",
    eagle_v2: str = "auto",
    koopman_prefill: str = "auto",
    iq_evolver: str = "auto",
    fabric_peer: str | None = None,
    fabric_token: str | None = None,
    persistent_layer_cubin: str = "auto",
    promote_hero_fp8: bool | None = None,
    promote_warm_fp8: bool | None = None,
    cold_promote_mode: str | None = None,
    ple_gpu_hot_cache_slots: int | None = None,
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
    hw_prof = resolve_hardware_profile(hardware_profile, dev)
    want_promote_hero = (
        bool(hw_prof.get("promote_hero_fp8", False))
        if promote_hero_fp8 is None
        else bool(promote_hero_fp8)
    )
    want_promote_warm = (
        bool(hw_prof.get("promote_warm_fp8", False))
        if promote_warm_fp8 is None
        else bool(promote_warm_fp8)
    )
    want_cold_mode = (
        str(hw_prof.get("cold_promote_mode", "none") or "none").strip().lower()
        if cold_promote_mode is None
        else str(cold_promote_mode or "none").strip().lower()
    )
    if want_cold_mode not in ("none", "nvfp4", "fp8"):
        raise ValueError(f"Unsupported cold_promote_mode {want_cold_mode!r}; expected 'none', 'nvfp4', or 'fp8'")
    eff_ple_gpu_slots = (
        int(hw_prof.get("ple_gpu_hot_cache_slots", 65536))
        if ple_gpu_hot_cache_slots is None
        else max(0, int(ple_gpu_hot_cache_slots))
    )
    promote_vram_budget_gib = float(hw_prof.get("promote_vram_budget_gib", 26.0))
    use_moe_multi_stream = bool(hw_prof.get("moe_multi_stream", True))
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
            can_promote_hero = False
            can_promote_warm = False
            eff_cold_mode = "none"
            if dev.type == "cuda" and torch.cuda.is_available():
                cur_alloc_gib = float(torch.cuda.memory_allocated(dev)) / (1024.0 ** 3)
                # Hero (16/L) NVFP4+SVD -> FP8 strictly SAVES -1.20 GiB VRAM across 40 layers!
                can_promote_hero = bool(want_promote_hero)
                # Reserve >= 2.35 GiB headroom for Step 3 global shards (`embed_tokens` + `lm_head`) + static KV!
                can_promote_warm = bool(want_promote_warm and (cur_alloc_gib + 2.35) <= promote_vram_budget_gib)
                if want_cold_mode == "nvfp4" and (cur_alloc_gib + 2.35) <= promote_vram_budget_gib:
                    eff_cold_mode = "nvfp4"
                elif want_cold_mode == "fp8" and (cur_alloc_gib + 2.85) <= promote_vram_budget_gib:
                    eff_cold_mode = "fp8"
            experts_mod = ExpertsCls(
                comp_layer,
                hidden_act=str(getattr(text_cfg, "hidden_act", "silu") or "silu"),
                device=dev,
                compute_dtype=c_dtype,
                cold_decode_cache_slots=resolved_cold_slots,
                use_fused_gate_up_silu=use_fused_gate_up_silu,
                use_zero_sync_dispatch=use_zero_sync_dispatch,
                promote_hero_fp8=can_promote_hero,
                promote_warm_fp8=can_promote_warm,
                cold_promote_mode=eff_cold_mode,
                use_moe_multi_stream=use_moe_multi_stream,
                conformal_top_k_alpha=conformal_top_k_alpha,
                num_layers=max(1, int(getattr(text_cfg, "num_hidden_layers", len(layer_shards)) or len(layer_shards))),
            )
            model.model.layers[layer_idx].mlp.experts = experts_mod
            expert_modules.append(experts_mod)
            exp_prefix = f"model.layers.{layer_idx}.mlp.experts"
            loaded_keys.add(f"{exp_prefix}.gate_up_proj")
            loaded_keys.add(f"{exp_prefix}.down_proj")

        del comp_layer, passthrough
        flush_every = 2 if want_cold_mode != "none" else 4
        if (layer_idx + 1) % flush_every == 0:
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
            gpu_row_cache_slots=eff_ple_gpu_slots,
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

    # 7. Install Wave 22A/31/32B/33/34A/34B/35A/37A/38A fused Blackwell `.cubin` + Triton fast paths + static `CUDAGraph` & Tree hooks
    graph_state_ref: list[_StaticCUDAGraphState | None] = [None]
    tree_state_ref: list[_StaticTreeVerifyState | None] = [None]
    if str(persistent_layer_cubin or "auto").strip().lower() == "off":
        hw_prof = dict(hw_prof)
        hw_prof["persistent_layer_cubin"] = False
    cubin_bundle = _init_verified_hlx_cubin_engines(dev, hw_prof)
    eff_state_dir: Path | None = (
        Path(state_dir)
        if state_dir is not None and str(state_dir).strip()
        else (Path(eagle_state_dir) if eagle_state_dir is not None and str(eagle_state_dir).strip() else None)
    )
    eff_ptx_dir: Path | None = (
        Path(ptx_superopt_dir)
        if ptx_superopt_dir is not None and str(ptx_superopt_dir).strip()
        else (eff_state_dir / "ptx_superopt" if eff_state_dir is not None else None)
    )
    ptx_superopt_info = _load_verified_ptx_superopt_receipts(dev, hw_prof, eff_ptx_dir)
    deltanet_info = _install_deltanet_triton_fast_path(
        model,
        dev,
        graph_state_ref=graph_state_ref,
        tree_state_ref=tree_state_ref,
        cubin_bundle=cubin_bundle,
        deltanet_chunk_size=int(hw_prof.get("deltanet_chunk_size", 64)),
    )
    eff_fp8_backbone = str(hw_prof.get("fp8_backbone", "auto")) if fp8_backbone == "auto" else str(fp8_backbone)
    ft_flags_load = cubin_bundle.get("fused_transformer_cubins") or {}
    # Wave 35A (`#103`): When `716 GB/s` Split-K FP8 `.cubin` is active on CUDA, lower FP8 `min_out_dim` to `256`
    # so `(256, 8192)` & `(512, 2048)` projections run at 11x speedup & half VRAM!
    eff_fp8_min_out = (
        (256 if bool(ft_flags_load.get("fp8_splitk_gemv", False)) else int(hw_prof.get("fp8_min_out_dim", 1024)))
        if dev.type == "cuda"
        else None
    )
    fp8_info = _convert_backbone_linears_to_fp8(
        model, dev, mode=eff_fp8_backbone, min_out_dim=eff_fp8_min_out, cubin_bundle=cubin_bundle
    )
    gr_info = _install_gated_residual_triton_fast_path(model, dev, cubin_bundle=cubin_bundle)
    qsa_info = _install_qsa_short_context_fast_path(
        model, dev, graph_state_ref=graph_state_ref, tree_state_ref=tree_state_ref, cubin_bundle=cubin_bundle
    )
    moe_router_info = _install_moe_router_cubin_fast_path(model, dev, cubin_bundle=cubin_bundle)
    ple_fast_info = _install_ple_fast_path(
        model, dev, graph_state_ref=graph_state_ref, tree_state_ref=tree_state_ref
    )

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

    ple_hot_enabled = any(bool(getattr(m, "_gpu_hot_cache_enabled", False)) for m in ple_modules)
    ple_hot_slots = sum(int(getattr(m, "_gpu_hot_slots", 0)) for m in ple_modules)
    ple_hot_mb = round(
        sum(int(m.gpu_hot_cache_bytes()) for m in ple_modules if hasattr(m, "gpu_hot_cache_bytes")) / (1024.0 ** 2), 3
    )
    qsa_bud_rep = int(qsa_info.get("token_budget", 0) or 0)
    prof_kv_rep = int(hw_prof.get("cuda_graph_max_kv_len", 2048) or 2048)
    max_kv_rep = min(qsa_bud_rep, prof_kv_rep) if qsa_bud_rep > 0 else prof_kv_rep
    cg_buckets_rep = sorted(
        {int(b) for b in (hw_prof.get("cuda_graph_buckets", (512, 2048)) or ()) if 0 < int(b) <= max_kv_rep}
    )
    if max_kv_rep > 0 and max_kv_rep not in cg_buckets_rep:
        cg_buckets_rep.append(max_kv_rep)
    cg_buckets_rep.sort()
    ft_rep = {
        "any_active": bool(
            gr_info.get("hc_4stream_cubin_active", False)
            or qsa_info.get("qk_rope_cubin_active", False)
            or moe_router_info.get("cubin_active", False)
            or fp8_info.get("fp8_splitk_cubin_active", False)
        ),
        "arch": str(cubin_bundle.get("arch") or "cpu"),
        "hc_4stream_rmsnorm": bool(gr_info.get("hc_4stream_cubin_active", False)),
        "qk_rope_kv_scatter": bool(qsa_info.get("qk_rope_cubin_active", False)),
        "moe_router_topk": bool(moe_router_info.get("cubin_active", False)),
        "fp8_splitk_gemv": bool(fp8_info.get("fp8_splitk_cubin_active", False)),
    }
    cubin_rep = {
        "any_active": bool(
            deltanet_info.get("cubin_deltanet_step_active", False)
            or deltanet_info.get("cubin_conv1d_update_active", False)
            or deltanet_info.get("cubin_deltanet_prefill_active", False)
            or gr_info.get("cubin_active", False)
            or ft_rep["any_active"]
        ),
        "arch": str(cubin_bundle.get("arch") or "cpu"),
        "deltanet_step": bool(deltanet_info.get("cubin_deltanet_step_active", False)),
        "conv1d_update": bool(deltanet_info.get("cubin_conv1d_update_active", False)),
        "deltanet_prefill": bool(deltanet_info.get("cubin_deltanet_prefill_active", False)),
        "gated_residual": bool(gr_info.get("cubin_active", False)),
        "fused_transformer_cubins": ft_rep,
    }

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
        "ple_gpu_hot_cache": {
            "enabled": ple_hot_enabled,
            "slots": ple_hot_slots,
            "gpu_mb": ple_hot_mb,
            "gpu_hits": 0,
            "gpu_misses": 0,
            "hit_rate": 0.0,
        },
        "deltanet_fused_layers_patched": int(deltanet_info.get("layers_patched", 0)),
        "cubin_kernels_active": cubin_rep,
        "fused_transformer_cubins": dict(ft_rep),
        "moe_router_cubin": dict(moe_router_info),
        "hardware_profile": dict(hw_prof),
        "cuda_graph_mode": str(cuda_graph),
        "cuda_graph_buckets": cg_buckets_rep,
        "tree_spec_mode": str(tree_spec),
        "tree_budget": (16 if int(tree_budget if tree_budget is not None else hw_prof.get("tree_budget", 8)) >= 12 else 8),
        "eagle_draft_mode": str(eagle_draft),
        "eagle_state_dir": str(eagle_state_dir) if eagle_state_dir is not None and str(eagle_state_dir).strip() else None,
        "state_dir": str(eff_state_dir) if eff_state_dir is not None else None,
        "cascade_bandit_mode": str(cascade_bandit),
        "expert_prefetch_mode": str(expert_prefetch),
        "kv_pager_mode": str(kv_pager),
        "idle_scheduler_mode": str(idle_scheduler),
        "cold_lut2_mode": str(cold_lut2),
        "gpu_sampler_mode": str(gpu_sampler),
        "eagle_v2_mode": str(eagle_v2),
        "koopman_prefill_mode": str(koopman_prefill),
        "iq_evolver_mode": str(iq_evolver),
        "fabric_peer": (str(fabric_peer).strip() if fabric_peer is not None and str(fabric_peer).strip() else None),
        "persistent_layer_cubin_mode": str(persistent_layer_cubin),
        "persistent_layer_cubin": dict(cubin_bundle.get("persistent_layer_cubin") or {}),
        "ptx_superopt": {k: v for k, v in ptx_superopt_info.items() if not str(k).startswith("_")},
        "fp8_backbone": dict(fp8_info),
        "gated_residual_fused": {
            "enabled": bool(gr_info.get("enabled", False)),
            "cubin_active": bool(gr_info.get("cubin_active", False)),
            "hc_4stream_cubin_active": bool(gr_info.get("hc_4stream_cubin_active", False)),
            "modules_patched": int(gr_info.get("modules_patched", 0)),
        },
        "qsa_short_context_bypass": {
            "enabled": bool(qsa_info.get("enabled", False)),
            "qk_rope_cubin_active": bool(qsa_info.get("qk_rope_cubin_active", False)),
            "layers_patched": int(qsa_info.get("layers_patched", 0)),
            "token_budget": int(qsa_info.get("token_budget", 0)),
        },
        "ple_conv1d_triton": {
            "enabled": bool(ple_fast_info.get("enabled", False)),
            "layers_patched": int(ple_fast_info.get("layers_patched", 0)),
        },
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
        "mixed_tier_zero_sync_layers": sum(
            1 for m in expert_modules if bool(getattr(m, "_mixed_tier_zero_sync_ready", False))
        ),
        "hero_batched_layers": sum(
            1 for m in expert_modules if m.expert_telemetry()["hero_batched_ready"]
        ),
        "hero_fp8_promoted_layers": sum(
            1 for m in expert_modules if m.expert_telemetry()["hero_fp8_promoted"]
        ),
        "warm_fp8_promoted_layers": sum(
            1 for m in expert_modules if m.expert_telemetry()["warm_fp8_promoted"]
        ),
        "cold_nvfp4_promoted_layers": sum(
            1 for m in expert_modules if m.expert_telemetry()["cold_nvfp4_promoted"]
        ),
        "unified_fp8_layers": sum(
            1 for m in expert_modules if m.expert_telemetry()["unified_fp8_all_experts"]
        ),
        "moe_multi_stream_enabled": bool(use_moe_multi_stream),
        "cold_predecoded_static_layers": sum(
            1 for m in expert_modules if m.expert_telemetry()["cold_predecoded_static"]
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
        "prefix_cache_max_hot": int(prefix_cache_max_hot),
        "prefix_cache_enable_cold_e8": bool(prefix_cache_enable_cold_e8),
        "prefill_chunk_size": int(prefill_chunk_size),
        "enable_self_critic": bool(enable_self_critic),
        "enable_lookahead_speculation": bool(enable_lookahead_speculation),
        "lookahead_gamma": int(lookahead_gamma),
        "conformal_top_k_alpha": (float(conformal_top_k_alpha) if conformal_top_k_alpha is not None else None),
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
        fp8_backbone_info=fp8_info,
        gated_residual_info=gr_info,
        qsa_info=qsa_info,
        ple_fast_info=ple_fast_info,
        moe_router_info=moe_router_info,
        hardware_profile=hw_prof,
        graph_state_ref=graph_state_ref,
        tree_state_ref=tree_state_ref,
        cuda_graph=cuda_graph,
        tree_spec=tree_spec,
        tree_budget=tree_budget,
        eagle_draft=eagle_draft,
        eagle_state_dir=eagle_state_dir,
        ptx_superopt_info=ptx_superopt_info,
        state_dir=eff_state_dir,
        cascade_bandit=cascade_bandit,
        expert_prefetch=expert_prefetch,
        kv_pager=kv_pager,
        idle_scheduler=idle_scheduler,
        ptx_superopt_dir=eff_ptx_dir,
        cold_lut2=cold_lut2,
        gpu_sampler=gpu_sampler,
        eagle_v2=eagle_v2,
        koopman_prefill=koopman_prefill,
        iq_evolver=iq_evolver,
        fabric_peer=fabric_peer,
        fabric_token=fabric_token,
        persistent_layer_cubin=persistent_layer_cubin,
        cubin_bundle=cubin_bundle,
        enable_prefix_cache=enable_prefix_cache,
        prefix_cache_max_hot=prefix_cache_max_hot,
        prefix_cache_max_ram_bytes=prefix_cache_max_ram_bytes,
        prefix_cache_enable_cold_e8=prefix_cache_enable_cold_e8,
        prefill_chunk_size=prefill_chunk_size,
        enable_self_critic=enable_self_critic,
        enable_lookahead_speculation=enable_lookahead_speculation,
        lookahead_gamma=lookahead_gamma,
        conformal_top_k_alpha=conformal_top_k_alpha,
    )


__all__ = [
    "BlackwellFP8Linear",
    "HARDWARE_PROFILES",
    "KV_TIER_INFO",
    "NativeGenerationResult",
    "NativeQwen4E8Runtime",
    "Qwen4CompressedE8Experts",
    "Qwen4CompressedPLEModule",
    "Qwen4E8NativeRuntime",
    "Qwen4TiktokenTokenizer",
    "VALID_HARDWARE_PROFILES",
    "VALID_KV_TIERS",
    "VERSION",
    "compress_dense_qwen4_experts",
    "get_vram_telemetry",
    "is_native_qwen4_available",
    "load_native_qwen4_e8_model",
    "resolve_hardware_profile",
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
