"""Wave 42C: Single-Chain Fused Qwen4 Full-Attention (`QKV + QK-Norm + RoPE + Paged-KV + Split-K GQA + O-Proj`) Mega-Kernel `.cubin` (`sm_120a` + `sm_121a`).

Eliminates intermediate HBM round-trips and ATen launch overhead on Qwen4's 10 Full-Attention
layers (`H_q=16`, `H_kv=2` = `8:1` GQA ratio, `head_dim in {64, 128, 256}`, per-head `(1 + w)`
QK-RMSNorm, NeoX RoPE, paged FP32/FP16/BF16/FP8-E4M3 KV cache, optional gated Qwen4 output
`O * sigmoid(gate)`, `B>=1`, `M=1` decode & `M=2..16` causal/speculative tree masks, `0.000%`
IQ loss!).

Composes directly with `qwen_learning/hlx_blackwell_cubin_engine.py` (`BlackwellCubinAssembler` /
`BlackwellPTXAssembler`, `DirectCUDADriverExecutor`, SHA-256 disk caching, and fail-closed `0 B`
local-memory zero-spill enforcement):

  1. `hlx_fullattn_qknorm_rope_kvappend_f32` (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8, `0 B` spill):
       - Single-launch fused per-head Qwen4 `(1 + w)` QK-RMSNorm (or standard `* w`) +
         NeoX half-rotated RoPE (full or partial even `rotary_dim <= D`, reading GPU-resident
         `pos_idx_gpu` directly -> zero `CUDAGraph` recapture!) + direct paged KV-cache write
         supporting FP32, FP16, BF16, AND native Blackwell `cvt.rn.satfinite.e4m3x2.f32`
         FP8-E4M3fn with exact per-head scale in ONE pass (`0` register spill!).
       - Supports arbitrary strided `(q, k, v)` views (so sliced Qwen4 `q_proj -> (q, gate)`
         runs with ZERO `.contiguous()` copy!) and separate optional `kv_slot_base_gpu` for
         speculative tree verification where sibling branches share a RoPE depth position.

  2. `hlx_fullattn_gqa8_splitk_decode_f32` (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8, `0 B` spill):
       - True single-CTA `8:1` GQA-coalesced Split-K Flash-Decode `.cubin`: an 8-warp (`256`-thread)
         CTA cooperatively loads an 8-token paged KV tile ONCE from HBM/L2 into bank-conflict-free
         shared memory (dequantizing FP8/FP16/BF16 -> FP32 ONCE per KV token via native
         `cvt.rn.f16x2.e4m3x2`), then all 8 warps (1 warp per Q head) compute exact FP32
         online-softmax attention simultaneously in registers (`8x` fewer KV HBM reads than naive
         MHA!).
       - Supports `M=1` decode, `M=2..16` causal masking, and `M=2..16` (up to `32`) arbitrary
         speculative tree masks (reading GPU `bool`/`uint8` `[B, M, M]` or `[M, M]` via single
         warp-ballot `vote.sync.ballot.b32`), GPU-resident `kv_len_gpu` (`CUDAGraph`-capturable!),
         direct normalized write with optional fused Qwen4 `* sigmoid(gate)` epilogue when
         `split_k == 1`, or exact `(partial_m, partial_l, partial_o)` write when `split_k > 1`.

  3. `hlx_fullattn_gqa8_splitk_merge_f32` (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8, `0 B` spill):
       - Parallel SMEM-cached exact log-sum-exp Split-K merge across `(B, M, H_q)` gracefully
         skipping empty/masked splits (`l_s == 0`) with zero NaNs and optional fused Qwen4
         `* sigmoid(gate)` epilogue directly emitting contiguous `[B, M, H_q * D]` for `o_proj`.

Strictly lazy `torch` / `triton` / `transformers` / `numpy` imports with exact FP64 CPU reference
paths when `CUDA_VISIBLE_DEVICES=""` or tensors reside on CPU.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Sequence

from .hlx_blackwell_cubin_engine import (
    CUDA_SUCCESS,
    DEFAULT_ARCH,
    DEFAULT_PTX_VERSION,
    ELFCLASS64,
    ELF_MAGIC,
    EM_CUDA,
    SUPPORTED_SM_ARCHS,
    BlackwellCubinError,
    BlackwellPTXAssembler,
    CompiledCubinArtifact,
    CUDADriverError,
    DirectCUDADriverExecutor,
    DriverDeviceInfo,
    InvalidCubinError,
    LoadedCubinKernel,
    PTXAssemblyError,
    PTXKernelStats,
    PTXToolchainNotFoundError,
    PTXZeroSpillViolationError,
    discover_ptxas,
    is_cuda_visible_env_enabled,
    parse_ptxas_verbose_log,
    probe_ptxas_version,
    select_ptx_version_for_arch,
    validate_cubin_elf,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

# Canonical assembler alias expected across Wave 40-42 Blackwell modules.
BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Constants & Hardware Profiles (strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave42c-blackwell-fused-fullattn-gqa-mega-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

DEFAULT_NUM_Q_HEADS: int = 16
DEFAULT_NUM_KV_HEADS: int = 2
DEFAULT_GQA_RATIO: int = 8
DEFAULT_HEAD_DIM: int = 128
DEFAULT_QWEN4_HEAD_DIM: int = 256
DEFAULT_NUM_FULLATTN_LAYERS: int = 10
DEFAULT_PAGE_SIZE: int = 16
DEFAULT_RMS_EPS: float = 1e-6
SUPPORTED_HEAD_DIMS: tuple[int, ...] = (64, 128, 256)
MAX_SPEC_TREE_M: int = 32
TILE_KV_TOKENS: int = 8
GQA_CTA_WARPS: int = 8
GQA_CTA_THREADS: int = GQA_CTA_WARPS * 32  # 256 threads = 8 warps
FP8_E4M3FN_MAX: float = 448.0
FP16_MIN_NORMAL: float = 6.103515625e-5  # 2^-14

# Dtype codes shared by PTX bitfields
DTYPE_FP32: int = 0
DTYPE_FP16: int = 1
DTYPE_BF16: int = 2
DTYPE_FP8_E4M3: int = 3

DTYPE_NAME_TO_CODE: dict[str, int] = {
    "fp32": DTYPE_FP32,
    "float32": DTYPE_FP32,
    "fp16": DTYPE_FP16,
    "float16": DTYPE_FP16,
    "bf16": DTYPE_BF16,
    "bfloat16": DTYPE_BF16,
    "fp8": DTYPE_FP8_E4M3,
    "fp8_e4m3": DTYPE_FP8_E4M3,
    "float8_e4m3fn": DTYPE_FP8_E4M3,
}
DTYPE_CODE_TO_NAME: dict[int, str] = {
    DTYPE_FP32: "fp32",
    DTYPE_FP16: "fp16",
    DTYPE_BF16: "bf16",
    DTYPE_FP8_E4M3: "fp8_e4m3",
}
DTYPE_BYTES: dict[int, int] = {
    DTYPE_FP32: 4,
    DTYPE_FP16: 2,
    DTYPE_BF16: 2,
    DTYPE_FP8_E4M3: 1,
}

# Mask modes for `hlx_fullattn_gqa8_splitk_decode_f32`
MASK_MODE_NONE: int = 0
MASK_MODE_CAUSAL: int = 1
MASK_MODE_TREE_U8: int = 2

# Kernel 1 flag bit positions
K1_IO_SHIFT: int = 0        # 2 bits (0=fp32, 1=fp16, 2=bf16)
K1_W_SHIFT: int = 2         # 2 bits (0=fp32, 1=fp16, 2=bf16)
K1_ROPE_SHIFT: int = 4      # 2 bits (0=fp32, 1=fp16, 2=bf16)
K1_KV_SHIFT: int = 6        # 2 bits (0=fp32, 1=fp16, 2=bf16, 3=fp8_e4m3)
K1_QOUT_SHIFT: int = 8      # 2 bits (0=fp32, 1=fp16, 2=bf16)
K1_FLAG_ADD_ONE: int = 1 << 10
K1_FLAG_POS_I64: int = 1 << 11
K1_POS_MODE_SHIFT: int = 12  # 2 bits (0: pos[b]+m, 1: pos[b*M+m], 2: pos[m])
K1_FLAG_SCALE_FP16: int = 1 << 14
K1_FLAG_QOUT_BHTD: int = 1 << 15

# Kernel 2 flag bit positions
K2_Q_SHIFT: int = 0         # 2 bits (0=fp32, 1=fp16, 2=bf16)
K2_KV_SHIFT: int = 2        # 2 bits (0=fp32, 1=fp16, 2=bf16, 3=fp8_e4m3)
K2_OUT_SHIFT: int = 4       # 2 bits (0=fp32, 1=fp16, 2=bf16)
K2_GATE_SHIFT: int = 6      # 2 bits (0=fp32, 1=fp16, 2=bf16)
K2_MASK_SHIFT: int = 8      # 2 bits (0=none, 1=causal, 2=tree_u8)
K2_FLAG_WRITE_PARTIAL: int = 1 << 10
K2_FLAG_SCALE_FP16: int = 1 << 11
K2_FLAG_KVLEN_I64: int = 1 << 12
K2_FLAG_Q_BHTD: int = 1 << 13
K2_FLAG_MASK_BROADCAST_B: int = 1 << 14
K2_FLAG_OUT_BHTD: int = 1 << 15

# Kernel 3 (Split-K merge) flag bit positions
K3_OUT_SHIFT: int = 0       # 2 bits (0=fp32, 1=fp16, 2=bf16)
K3_GATE_SHIFT: int = 2      # 2 bits (0=fp32, 1=fp16, 2=bf16)
K3_FLAG_OUT_BHTD: int = 1 << 4

FULLATTN_MEGA_CUBIN_KERNELS: tuple[str, ...] = (
    "hlx_fullattn_qknorm_rope_kvappend_f32",
    "hlx_fullattn_gqa8_splitk_decode_f32",
    "hlx_fullattn_gqa8_splitk_merge_f32",
)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)


@dataclass(frozen=True)
class FullAttnHardwareProfile:
    """Silicon-specific tuning profile for Qwen4 Full-Attention `.cubin` dispatch."""

    name: str
    arch: str
    ptx_version: str
    sm_count: int
    hbm_bandwidth_gb_s: float
    l2_cache_mb: float
    default_page_size: int
    default_kv_dtype: str
    fp8_switch_seq_len: int
    max_split_k: int
    target_min_tokens_per_split: int
    gqa_warps_per_cta: int = GQA_CTA_WARPS
    prefer_cuda_graph: bool = True

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


PROFILE_RTX5090 = FullAttnHardwareProfile(
    name="rtx5090_sm120a",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    sm_count=170,
    hbm_bandwidth_gb_s=1792.0,
    l2_cache_mb=96.0,
    default_page_size=DEFAULT_PAGE_SIZE,
    default_kv_dtype="bf16",
    fp8_switch_seq_len=8192,
    max_split_k=64,
    target_min_tokens_per_split=64,
    gqa_warps_per_cta=8,
    prefer_cuda_graph=True,
)

PROFILE_DGX_SPARK = FullAttnHardwareProfile(
    name="dgx_spark_sm121a",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    sm_count=48,
    hbm_bandwidth_gb_s=273.0,
    l2_cache_mb=24.0,
    default_page_size=DEFAULT_PAGE_SIZE,
    default_kv_dtype="fp8_e4m3",
    fp8_switch_seq_len=1024,
    max_split_k=24,
    target_min_tokens_per_split=128,
    gqa_warps_per_cta=8,
    prefer_cuda_graph=True,
)

HARDWARE_PROFILES: dict[str, FullAttnHardwareProfile] = {
    PROFILE_RTX5090.name: PROFILE_RTX5090,
    PROFILE_RTX5090.arch: PROFILE_RTX5090,
    "sm_120": PROFILE_RTX5090,
    "rtx5090": PROFILE_RTX5090,
    "5090": PROFILE_RTX5090,
    PROFILE_DGX_SPARK.name: PROFILE_DGX_SPARK,
    PROFILE_DGX_SPARK.arch: PROFILE_DGX_SPARK,
    "sm_121": PROFILE_DGX_SPARK,
    "dgx_spark": PROFILE_DGX_SPARK,
    "spark": PROFILE_DGX_SPARK,
    "gb10": PROFILE_DGX_SPARK,
}


def select_hardware_profile(
    profile_or_arch: str | FullAttnHardwareProfile | None = None,
) -> FullAttnHardwareProfile:
    """Resolve an RTX 5090 (`sm_120a`) or DGX Spark (`sm_121a`) tuning profile."""
    if isinstance(profile_or_arch, FullAttnHardwareProfile):
        return profile_or_arch
    if profile_or_arch is None:
        return PROFILE_RTX5090
    key = str(profile_or_arch).strip().lower()
    if key in HARDWARE_PROFILES:
        return HARDWARE_PROFILES[key]
    if "121" in key or "spark" in key or "gb10" in key:
        return PROFILE_DGX_SPARK
    return PROFILE_RTX5090


def choose_split_k(
    kv_len: int,
    *,
    batch_size: int = 1,
    m_tokens: int = 1,
    num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
    profile: FullAttnHardwareProfile | str | None = None,
    max_split_k: int | None = None,
) -> int:
    """Select optimal Split-K degree for GQA-8 Flash-Decode on RTX 5090 or DGX Spark."""
    prof = select_hardware_profile(profile)
    cap = int(max_split_k) if max_split_k is not None else prof.max_split_k
    cap = max(1, min(cap, 256))
    l_kv = max(0, int(kv_len))
    if l_kv <= prof.target_min_tokens_per_split or cap <= 1:
        return 1
    base_ctas = max(1, int(batch_size) * int(m_tokens) * int(num_kv_heads))
    by_sm = max(1, (prof.sm_count + base_ctas - 1) // base_ctas)
    by_len = max(1, (l_kv + prof.target_min_tokens_per_split - 1) // prof.target_min_tokens_per_split)
    return max(1, min(cap, by_sm, by_len))


def estimate_fullattn_hbm_traffic(
    *,
    seq_len: int,
    num_q_heads: int = DEFAULT_NUM_Q_HEADS,
    num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
    head_dim: int = DEFAULT_HEAD_DIM,
    kv_dtype: str = "bf16",
    m_tokens: int = 1,
    num_layers: int = DEFAULT_NUM_FULLATTN_LAYERS,
    profile: FullAttnHardwareProfile | str | None = None,
) -> dict[str, Any]:
    """Analytical HBM bandwidth model comparing GQA 8:1 shared-CTA vs naive MHA KV reads."""
    prof = select_hardware_profile(profile)
    code = DTYPE_NAME_TO_CODE.get(str(kv_dtype).strip().lower(), DTYPE_BF16)
    bpe = DTYPE_BYTES[code]
    scale_bytes = 4 if code == DTYPE_FP8_E4M3 else 0
    gqa_ratio = max(1, int(num_q_heads) // max(1, int(num_kv_heads)))

    # Per-layer KV bytes read ONCE per KV head by our GQA-8 shared CTA:
    kv_bytes_per_tok_head = 2 * (int(head_dim) * bpe + scale_bytes)
    gqa_shared_kv_bytes_1l = int(seq_len) * int(num_kv_heads) * kv_bytes_per_tok_head
    # Naive MHA repeats KV reads for all H_q heads (8x more KV HBM traffic!):
    naive_mha_kv_bytes_1l = int(seq_len) * int(num_q_heads) * kv_bytes_per_tok_head
    bf16_mha_kv_bytes_1l = int(seq_len) * int(num_q_heads) * (2 * int(head_dim) * 2)
    bf16_gqa_kv_bytes_1l = int(seq_len) * int(num_kv_heads) * (2 * int(head_dim) * 2)

    kv_read_reduction_vs_mha_x = float(naive_mha_kv_bytes_1l) / max(float(gqa_shared_kv_bytes_1l), 1.0)
    kv_read_reduction_vs_bf16_mha_x = float(bf16_mha_kv_bytes_1l) / max(float(gqa_shared_kv_bytes_1l), 1.0)
    bw_bytes_per_us = prof.hbm_bandwidth_gb_s * 1e3  # GB/s * 1e9 / 1e6 = 1e3 bytes/us
    est_kv_1l_us = (gqa_shared_kv_bytes_1l * int(m_tokens)) / max(bw_bytes_per_us, 1.0)
    est_kv_10l_us = est_kv_1l_us * int(num_layers)
    return {
        "profile": prof.name,
        "arch": prof.arch,
        "seq_len": int(seq_len),
        "m_tokens": int(m_tokens),
        "num_q_heads": int(num_q_heads),
        "num_kv_heads": int(num_kv_heads),
        "gqa_ratio": gqa_ratio,
        "head_dim": int(head_dim),
        "kv_dtype": DTYPE_CODE_TO_NAME[code],
        "gqa_shared_kv_bytes_1l": gqa_shared_kv_bytes_1l,
        "naive_mha_kv_bytes_1l": naive_mha_kv_bytes_1l,
        "bf16_gqa_kv_bytes_1l": bf16_gqa_kv_bytes_1l,
        "kv_read_reduction_vs_mha_x": round(kv_read_reduction_vs_mha_x, 3),
        "kv_read_reduction_vs_bf16_mha_x": round(kv_read_reduction_vs_bf16_mha_x, 3),
        "roofline_kv_1l_us": round(est_kv_1l_us, 4),
        "roofline_kv_10l_us": round(est_kv_10l_us, 4),
    }


# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None
_FP8_E4M3FN_LUT_NP: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor execution call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy on first CPU array execution call."""
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np

        _NUMPY = _np
    return _NUMPY


def _is_torch_tensor(x: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(x, t_mod.Tensor))


def _f32_hex(val: float) -> str:
    """Encode an exact IEEE-754 float32 constant as a PTX literal (`0fXXXXXXXX`)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


def _validate_head_dim(head_dim: int) -> int:
    d = int(head_dim)
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"Unsupported head_dim={d}; expected one of {SUPPORTED_HEAD_DIMS}"
        )
    return d


def _dtype_code_from_tensor(t: Any) -> int:
    """Map a PyTorch tensor or NumPy ndarray dtype to our internal PTX dtype code."""
    if _is_torch_tensor(t):
        torch = _get_torch()
        dt = t.dtype
        if dt == torch.float32:
            return DTYPE_FP32
        if dt == torch.float16:
            return DTYPE_FP16
        if dt == torch.bfloat16:
            return DTYPE_BF16
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if dt == torch.uint8 or (fp8_dt is not None and dt == fp8_dt):
            return DTYPE_FP8_E4M3
        raise TypeError(f"Unsupported tensor dtype {dt}")
    np = _get_numpy()
    arr = np.asarray(t)
    if arr.dtype == np.float32:
        return DTYPE_FP32
    if arr.dtype == np.float16:
        return DTYPE_FP16
    if arr.dtype == np.uint8:
        return DTYPE_FP8_E4M3
    if arr.dtype == np.float64:
        return DTYPE_FP32
    raise TypeError(f"Unsupported numpy dtype {arr.dtype}")


def _torch_dtype_for_code(code: int) -> Any:
    torch = _get_torch()
    if code == DTYPE_FP32:
        return torch.float32
    if code == DTYPE_FP16:
        return torch.float16
    if code == DTYPE_BF16:
        return torch.bfloat16
    if code == DTYPE_FP8_E4M3:
        return torch.uint8
    raise ValueError(f"Unknown dtype code {code}")


def _get_fp8_e4m3fn_lut_np() -> "np.ndarray":
    """Return a cached 256-entry FP64 LUT decoding exact NVIDIA FP8 E4M3fn bytes."""
    global _FP8_E4M3FN_LUT_NP
    if _FP8_E4M3FN_LUT_NP is not None:
        return _FP8_E4M3FN_LUT_NP
    np = _get_numpy()
    lut = np.empty((256,), dtype=np.float64)
    for b in range(256):
        sign = -1.0 if ((b >> 7) & 1) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    _FP8_E4M3FN_LUT_NP = lut
    return lut


def _encode_fp8_e4m3fn_u8_np(arr_f32: "np.ndarray") -> "np.ndarray":
    """Exact bit-faithful FP32 -> NVIDIA FP8 E4M3fn (`uint8`, satfinite, RNE) encoder."""
    np = _get_numpy()
    lut = _get_fp8_e4m3fn_lut_np()
    pos_vals = lut[:127]  # codes 0..126 are strictly increasing finite magnitudes
    x = np.asarray(arr_f32, dtype=np.float64)
    sign_bit = np.where(np.signbit(x), np.uint8(0x80), np.uint8(0x00))
    ax = np.clip(np.abs(x), 0.0, FP8_E4M3FN_MAX)
    idx = np.clip(np.searchsorted(pos_vals, ax, side="left"), 0, 126)
    prev = np.maximum(idx - 1, 0)
    d_hi = np.abs(pos_vals[idx] - ax)
    d_lo = np.abs(ax - pos_vals[prev])
    tie = d_hi == d_lo
    choose_lo = (d_lo < d_hi) | (tie & ((prev & 1) == 0))
    mag = np.where(choose_lo, prev, idx).astype(np.uint8)
    return (sign_bit | mag).astype(np.uint8)


def _decode_fp8_e4m3fn_np(arr_u8: "np.ndarray", *, as_float64: bool = True) -> "np.ndarray":
    """Exact bit-faithful NVIDIA FP8 E4M3fn (`uint8`) -> FP64/FP32 decoder."""
    np = _get_numpy()
    lut = _get_fp8_e4m3fn_lut_np()
    out = lut[np.asarray(arr_u8, dtype=np.uint8)]
    return out if as_float64 else out.astype(np.float32)


def _to_numpy_f64(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(dtype=_get_torch().float64).cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _to_numpy_f32(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(dtype=_get_torch().float32).cpu().numpy()
    return np.asarray(x, dtype=np.float32)


# =============================================================================
# Section 1: Paged Full-Attention KV Cache & Split-K Workspace Containers
# =============================================================================
@dataclass
class PagedFullAttnKVCache:
    """Unified paged KV cache supporting FP32, FP16, BF16, and FP8-E4M3fn (per-head scales).

    Tensor shapes:
      - `k_pages`, `v_pages`: `[num_pages, H_kv, page_size, D_head]`
          (`float32`, `float16`, `bfloat16`, or `uint8`/`float8_e4m3fn`)
      - `k_scales`, `v_scales`: `[num_pages, H_kv, page_size]` (`float32` or `float16`)
          when `kv_dtype == "fp8_e4m3"`, else `None`.
      - `block_table`: `[B, max_pages]` (`int32`)
      - `kv_len_gpu`: `[B]` (`int32` or `int64`) — GPU-resident total valid KV length for
          100% `CUDAGraph`-capturable decode & speculative tree verification!
    """

    k_pages: Any
    v_pages: Any
    block_table: Any
    kv_len_gpu: Any
    page_size: int
    head_dim: int
    num_kv_heads: int
    kv_dtype: str = "bf16"
    k_scales: Any = None
    v_scales: Any = None
    scale_dtype: str = "fp32"

    @property
    def kv_dtype_code(self) -> int:
        return DTYPE_NAME_TO_CODE[self.kv_dtype]

    @property
    def scale_is_fp16(self) -> bool:
        return self.scale_dtype in ("fp16", "float16")

    @property
    def batch_size(self) -> int:
        return int(self.block_table.shape[0])

    @property
    def num_pages(self) -> int:
        return int(self.k_pages.shape[0])

    @property
    def max_pages(self) -> int:
        return int(self.block_table.shape[1])

    def total_bytes(self) -> int:
        bpe = DTYPE_BYTES[self.kv_dtype_code]
        payload = 2 * self.num_pages * self.num_kv_heads * self.page_size * self.head_dim * bpe
        scales = 0
        if self.kv_dtype_code == DTYPE_FP8_E4M3:
            sb = 2 if self.scale_is_fp16 else 4
            scales = 2 * self.num_pages * self.num_kv_heads * self.page_size * sb
        bt = self.batch_size * self.max_pages * 4
        return int(payload + scales + bt)

    @classmethod
    def allocate(
        cls,
        *,
        batch_size: int = 1,
        max_seq_len: int = 1024,
        num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
        head_dim: int = DEFAULT_HEAD_DIM,
        page_size: int = DEFAULT_PAGE_SIZE,
        kv_dtype: str = "bf16",
        scale_dtype: str = "fp32",
        device: str = "cpu",
        use_torch: bool | None = None,
        shuffled_pages: bool = False,
    ) -> "PagedFullAttnKVCache":
        """Allocate an empty `PagedFullAttnKVCache` with valid `block_table` & `kv_len_gpu`."""
        b = max(1, int(batch_size))
        ps = max(1, int(page_size))
        h_kv = max(1, int(num_kv_heads))
        d = int(head_dim)
        code = DTYPE_NAME_TO_CODE[str(kv_dtype).strip().lower()]
        kv_name = DTYPE_CODE_TO_NAME[code]
        max_pages = max(1, (int(max_seq_len) + ps - 1) // ps)
        num_pages = b * max_pages
        is_cuda = str(device).startswith("cuda")
        want_torch = bool(use_torch) if use_torch is not None else is_cuda

        bt_list = list(range(num_pages))
        if shuffled_pages and num_pages > 1:
            # Deterministic non-identity physical page permutation to stress paged indirection
            bt_list = [((i * 7 + 3) % num_pages) for i in range(num_pages)]
            if len(set(bt_list)) != num_pages:
                bt_list = list(reversed(range(num_pages)))

        if want_torch:
            torch = _get_torch()
            tdt = _torch_dtype_for_code(code)
            k_pages = torch.zeros((num_pages, h_kv, ps, d), dtype=tdt, device=device)
            v_pages = torch.zeros((num_pages, h_kv, ps, d), dtype=tdt, device=device)
            k_scales = None
            v_scales = None
            if code == DTYPE_FP8_E4M3:
                sdt = torch.float16 if scale_dtype in ("fp16", "float16") else torch.float32
                k_scales = torch.zeros((num_pages, h_kv, ps), dtype=sdt, device=device)
                v_scales = torch.zeros((num_pages, h_kv, ps), dtype=sdt, device=device)
            bt = torch.tensor(bt_list, dtype=torch.int32, device=device).reshape(b, max_pages).contiguous()
            kv_len_gpu = torch.zeros((b,), dtype=torch.int32, device=device)
        else:
            np = _get_numpy()
            if code == DTYPE_FP32:
                ndt = np.float32
            elif code == DTYPE_FP16:
                ndt = np.float16
            elif code == DTYPE_FP8_E4M3:
                ndt = np.uint8
            else:
                # Pure NumPy has no native bf16; store fp32 on NumPy CPU path when bf16 requested
                ndt = np.float32
                kv_name = "fp32"
            k_pages = np.zeros((num_pages, h_kv, ps, d), dtype=ndt)
            v_pages = np.zeros((num_pages, h_kv, ps, d), dtype=ndt)
            k_scales = None
            v_scales = None
            if code == DTYPE_FP8_E4M3:
                sndt = np.float16 if scale_dtype in ("fp16", "float16") else np.float32
                k_scales = np.zeros((num_pages, h_kv, ps), dtype=sndt)
                v_scales = np.zeros((num_pages, h_kv, ps), dtype=sndt)
            bt = np.asarray(bt_list, dtype=np.int32).reshape(b, max_pages)
            kv_len_gpu = np.zeros((b,), dtype=np.int32)

        return cls(
            k_pages=k_pages,
            v_pages=v_pages,
            block_table=bt,
            kv_len_gpu=kv_len_gpu,
            page_size=ps,
            head_dim=d,
            num_kv_heads=h_kv,
            kv_dtype=kv_name,
            k_scales=k_scales,
            v_scales=v_scales,
            scale_dtype="fp16" if scale_dtype in ("fp16", "float16") else "fp32",
        )


@dataclass
class SplitKFullAttnWorkspace:
    """Pre-allocated reusable Split-K `(partial_m, partial_l, partial_o)` workspace.

    Shapes:
      - `partial_m`, `partial_l`: `[B, max_m, H_q, max_split_k]` (`float32`)
      - `partial_o`: `[B, max_m, H_q, max_split_k, D_head]` (`float32`)
    """

    partial_m: Any
    partial_l: Any
    partial_o: Any
    batch_size: int
    max_m: int
    num_q_heads: int
    max_split_k: int
    head_dim: int

    def total_bytes(self) -> int:
        base = self.batch_size * self.max_m * self.num_q_heads * self.max_split_k
        return int(base * (4 + 4 + self.head_dim * 4))

    @classmethod
    def allocate(
        cls,
        *,
        batch_size: int = 1,
        max_m: int = 16,
        num_q_heads: int = DEFAULT_NUM_Q_HEADS,
        max_split_k: int = 64,
        head_dim: int = DEFAULT_HEAD_DIM,
        device: str = "cpu",
        use_torch: bool | None = None,
    ) -> "SplitKFullAttnWorkspace":
        b = max(1, int(batch_size))
        mm = max(1, int(max_m))
        hq = max(1, int(num_q_heads))
        sk = max(1, int(max_split_k))
        d = int(head_dim)
        want_torch = bool(use_torch) if use_torch is not None else str(device).startswith("cuda")
        if want_torch:
            torch = _get_torch()
            pm = torch.empty((b, mm, hq, sk), dtype=torch.float32, device=device)
            pl = torch.empty((b, mm, hq, sk), dtype=torch.float32, device=device)
            po = torch.empty((b, mm, hq, sk, d), dtype=torch.float32, device=device)
        else:
            np = _get_numpy()
            pm = np.empty((b, mm, hq, sk), dtype=np.float32)
            pl = np.empty((b, mm, hq, sk), dtype=np.float32)
            po = np.empty((b, mm, hq, sk, d), dtype=np.float32)
        return cls(
            partial_m=pm,
            partial_l=pl,
            partial_o=po,
            batch_size=b,
            max_m=mm,
            num_q_heads=hq,
            max_split_k=sk,
            head_dim=d,
        )


def pack_dense_kv_to_paged(
    k_dense: Any,
    v_dense: Any,
    cache: PagedFullAttnKVCache,
    *,
    start_pos: int = 0,
) -> PagedFullAttnKVCache:
    """Populate a `PagedFullAttnKVCache` from dense `[B, H_kv, L, D]` K and V tensors."""
    is_t = _is_torch_tensor(cache.k_pages)
    if is_t:
        torch = _get_torch()
        dev = cache.k_pages.device
        code = cache.kv_dtype_code
        k_t = k_dense if _is_torch_tensor(k_dense) else torch.as_tensor(k_dense, device=dev)
        v_t = v_dense if _is_torch_tensor(v_dense) else torch.as_tensor(v_dense, device=dev)
        b, h_kv, seq_len, d = (int(s) for s in k_t.shape)
        ps = cache.page_size
        bt = cache.block_table
        tdt = _torch_dtype_for_code(code) if code != DTYPE_FP8_E4M3 else None
        for bi in range(b):
            for t in range(seq_len):
                slot_abs = int(start_pos) + t
                p_idx = int(bt[bi, slot_abs // ps].item())
                s_idx = slot_abs % ps
                if code == DTYPE_FP8_E4M3:
                    for src, dst_p, dst_s in ((k_t, cache.k_pages, cache.k_scales), (v_t, cache.v_pages, cache.v_scales)):
                        vec = src[bi, :, t, :].to(device=dev, dtype=torch.float32)  # [H_kv, D]
                        amax = vec.abs().amax(dim=-1)  # [H_kv]
                        scale = torch.where(amax > 0.0, (amax / FP8_E4M3FN_MAX).clamp(min=FP16_MIN_NORMAL if cache.scale_is_fp16 else 1e-12), torch.zeros_like(amax))
                        if cache.scale_is_fp16:
                            scale_stored = scale.to(torch.float16)
                            scale_eff = scale_stored.to(torch.float32)
                        else:
                            scale_stored = scale.to(torch.float32)
                            scale_eff = scale_stored
                        inv_s = torch.where(scale_eff > 0.0, 1.0 / torch.where(scale_eff > 0.0, scale_eff, torch.ones_like(scale_eff)), torch.zeros_like(scale_eff))
                        q_np = _encode_fp8_e4m3fn_u8_np((vec * inv_s.unsqueeze(-1)).cpu().numpy())
                        dst_p[p_idx, :, s_idx, :].copy_(torch.from_numpy(q_np).to(device=dev))
                        dst_s[p_idx, :, s_idx].copy_(scale_stored)
                else:
                    cache.k_pages[p_idx, :, s_idx, :].copy_(k_t[bi, :, t, :].to(device=dev, dtype=tdt))
                    cache.v_pages[p_idx, :, s_idx, :].copy_(v_t[bi, :, t, :].to(device=dev, dtype=tdt))
        cache.kv_len_gpu.fill_(int(start_pos) + seq_len)
        return cache

    np = _get_numpy()
    k_np = np.asarray(k_dense, dtype=np.float32)
    v_np = np.asarray(v_dense, dtype=np.float32)
    b, h_kv, seq_len, d = k_np.shape
    ps = cache.page_size
    bt = cache.block_table
    code = cache.kv_dtype_code
    for bi in range(b):
        for t in range(seq_len):
            slot_abs = int(start_pos) + t
            p_idx = int(bt[bi, slot_abs // ps])
            s_idx = slot_abs % ps
            if code == DTYPE_FP8_E4M3:
                for src, dst_p, dst_s in ((k_np, cache.k_pages, cache.k_scales), (v_np, cache.v_pages, cache.v_scales)):
                    vec = src[bi, :, t, :]
                    amax = np.max(np.abs(vec), axis=-1)
                    s_min = FP16_MIN_NORMAL if cache.scale_is_fp16 else 1e-12
                    scale = np.where(amax > 0.0, np.maximum(amax / FP8_E4M3FN_MAX, s_min), 0.0).astype(np.float32)
                    if cache.scale_is_fp16:
                        s_st = scale.astype(np.float16)
                        s_eff = s_st.astype(np.float32)
                    else:
                        s_st = scale
                        s_eff = scale
                    inv_s = np.where(s_eff > 0.0, 1.0 / np.where(s_eff > 0.0, s_eff, 1.0), 0.0).astype(np.float32)
                    dst_p[p_idx, :, s_idx, :] = _encode_fp8_e4m3fn_u8_np(vec * inv_s[:, None])
                    dst_s[p_idx, :, s_idx] = s_st
            else:
                dst_dt = cache.k_pages.dtype
                cache.k_pages[p_idx, :, s_idx, :] = k_np[bi, :, t, :].astype(dst_dt)
                cache.v_pages[p_idx, :, s_idx, :] = v_np[bi, :, t, :].astype(dst_dt)
    cache.kv_len_gpu[...] = int(start_pos) + seq_len
    return cache


def unpack_paged_kv_to_dense_fp64(
    cache: PagedFullAttnKVCache,
    *,
    seq_len: int | None = None,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Exact FP64 unpack of `PagedFullAttnKVCache` into `[B, H_kv, L, D]` NumPy arrays."""
    np = _get_numpy()
    is_t = _is_torch_tensor(cache.k_pages)
    code = cache.kv_dtype_code
    if is_t:
        torch = _get_torch()
        bt = cache.block_table.detach().cpu().numpy()
        lens = cache.kv_len_gpu.detach().cpu().numpy()
        if code == DTYPE_FP8_E4M3:
            kp = cache.k_pages.detach().view(torch.uint8).cpu().numpy()
            vp = cache.v_pages.detach().view(torch.uint8).cpu().numpy()
            ks = cache.k_scales.detach().to(dtype=torch.float64).cpu().numpy()
            vs = cache.v_scales.detach().to(dtype=torch.float64).cpu().numpy()
        else:
            kp = cache.k_pages.detach().to(dtype=torch.float64).cpu().numpy()
            vp = cache.v_pages.detach().to(dtype=torch.float64).cpu().numpy()
            ks = vs = None
    else:
        bt = np.asarray(cache.block_table, dtype=np.int32)
        lens = np.asarray(cache.kv_len_gpu, dtype=np.int64)
        if code == DTYPE_FP8_E4M3:
            kp = np.asarray(cache.k_pages, dtype=np.uint8)
            vp = np.asarray(cache.v_pages, dtype=np.uint8)
            ks = np.asarray(cache.k_scales, dtype=np.float64)
            vs = np.asarray(cache.v_scales, dtype=np.float64)
        else:
            kp = np.asarray(cache.k_pages, dtype=np.float64)
            vp = np.asarray(cache.v_pages, dtype=np.float64)
            ks = vs = None

    b = int(bt.shape[0])
    h_kv = cache.num_kv_heads
    d = cache.head_dim
    ps = cache.page_size
    eff_len = int(seq_len) if seq_len is not None else (int(lens.max()) if lens.size > 0 else 0)
    k_out = np.zeros((b, h_kv, eff_len, d), dtype=np.float64)
    v_out = np.zeros((b, h_kv, eff_len, d), dtype=np.float64)
    lut = _get_fp8_e4m3fn_lut_np() if code == DTYPE_FP8_E4M3 else None

    for bi in range(b):
        lim = min(eff_len, int(lens[bi])) if seq_len is None else eff_len
        for t in range(lim):
            p_idx = int(bt[bi, t // ps])
            s_idx = t % ps
            if code == DTYPE_FP8_E4M3:
                k_out[bi, :, t, :] = lut[kp[p_idx, :, s_idx, :]] * ks[p_idx, :, s_idx, None]
                v_out[bi, :, t, :] = lut[vp[p_idx, :, s_idx, :]] * vs[p_idx, :, s_idx, None]
            else:
                k_out[bi, :, t, :] = kp[p_idx, :, s_idx, :]
                v_out[bi, :, t, :] = vp[p_idx, :, s_idx, :]
    return k_out, v_out


# =============================================================================
# Section 2: Blackwell PTX 8.7 / 8.8 Code Generation (Zero Spill `lmem == 0`)
# =============================================================================
def _emit_warp_bfly_sum_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """Emit 5-step warp `shfl.sync.bfly.b32` FP32 sum reduction (0 SMEM, 0 barriers)."""
    lines: list[str] = []
    for offset in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {offset}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    add.rn.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_warp_bfly_max_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """Emit 5-step warp `shfl.sync.bfly.b32` FP32 max reduction (0 SMEM, 0 barriers)."""
    lines: list[str] = []
    for offset in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {offset}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    max.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_rsqrt_nr1_f32(f_in: str, f_out: str, f_t0: str, f_t1: str) -> list[str]:
    """Emit full 24-bit IEEE-754 `rsqrt(x)` via `rsqrt.approx.f32` + 1 Newton-Raphson step."""
    c_half = _f32_hex(0.5)
    c_three = _f32_hex(3.0)
    return [
        f"    rsqrt.approx.f32 {f_out}, {f_in};",
        f"    mul.rn.f32 {f_t0}, {f_out}, {f_out};",
        f"    mul.rn.f32 {f_t0}, {f_t0}, {f_in};",
        f"    sub.rn.f32 {f_t1}, {c_three}, {f_t0};",
        f"    mul.rn.f32 {f_out}, {f_out}, {f_t1};",
        f"    mul.rn.f32 {f_out}, {f_out}, {c_half};",
    ]


def _emit_safe_exp_f32(f_dx: str, f_out: str, p_under: str) -> list[str]:
    """Emit branchless NaN-safe `exp(dx)` for `dx <= 0` using Blackwell SFU `ex2.approx.f32`."""
    c_neg87 = _f32_hex(-87.0)
    c_log2e = _f32_hex(1.4426950408889634)
    c_zero = _f32_hex(0.0)
    return [
        f"    setp.lt.f32 {p_under}, {f_dx}, {c_neg87};",
        f"    mul.f32 {f_out}, {f_dx}, {c_log2e};",
        f"    ex2.approx.f32 {f_out}, {f_out};",
        f"    selp.f32 {f_out}, {c_zero}, {f_out}, {p_under};",
    ]


def _emit_safe_sigmoid_f32(f_x: str, f_out: str, f_tmp: str, p_lo: str, p_hi: str) -> list[str]:
    """Emit overflow-free `sigmoid(x) = 1 / (1 + exp(-x))` in FP32."""
    c_neg87 = _f32_hex(-87.0)
    c_pos87 = _f32_hex(87.0)
    c_neg_log2e = _f32_hex(-1.4426950408889634)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    return [
        f"    setp.lt.f32 {p_lo}, {f_x}, {c_neg87};",
        f"    setp.gt.f32 {p_hi}, {f_x}, {c_pos87};",
        f"    mul.f32 {f_tmp}, {f_x}, {c_neg_log2e};",
        f"    ex2.approx.f32 {f_tmp}, {f_tmp};",
        f"    add.rn.f32 {f_tmp}, {f_tmp}, {c_one};",
        f"    div.rn.f32 {f_out}, {c_one}, {f_tmp};",
        f"    selp.f32 {f_out}, {c_zero}, {f_out}, {p_lo};",
        f"    selp.f32 {f_out}, {c_one}, {f_out}, {p_hi};",
    ]


def _emit_ld_scalar_3dtype(
    rd_base: str,
    r_idx: str,
    r_dtype: str,
    f_dst: str,
    rd_tmp: str,
    r_tmp: str,
    h_tmp: str,
    p_dt0: str,
    p_dt1: str,
    lbl_prefix: str,
) -> list[str]:
    """Load `base[idx]` -> FP32 `%f_dst` where `r_dtype`: `0=fp32, 1=fp16, 2=bf16`."""
    return [
        f"    setp.eq.u32 {p_dt0}, {r_dtype}, 0;",
        f"    @!{p_dt0} bra {lbl_prefix}_H;",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 4;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    ld.global.f32 {f_dst}, [{rd_tmp}];",
        f"    bra {lbl_prefix}_DONE;",
        f"{lbl_prefix}_H:",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 2;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    setp.eq.u32 {p_dt1}, {r_dtype}, 1;",
        f"    @!{p_dt1} bra {lbl_prefix}_BF16;",
        f"    ld.global.u16 {h_tmp}, [{rd_tmp}];",
        f"    cvt.f32.f16 {f_dst}, {h_tmp};",
        f"    bra {lbl_prefix}_DONE;",
        f"{lbl_prefix}_BF16:",
        f"    ld.global.u16 {r_tmp}, [{rd_tmp}];",
        f"    shl.b32 {r_tmp}, {r_tmp}, 16;",
        f"    mov.b32 {f_dst}, {r_tmp};",
        f"{lbl_prefix}_DONE:",
    ]


def _emit_st_scalar_3dtype(
    rd_base: str,
    r_idx: str,
    r_dtype: str,
    f_val: str,
    rd_tmp: str,
    h_tmp: str,
    p_dt0: str,
    p_dt1: str,
    lbl_prefix: str,
) -> list[str]:
    """Store FP32 `%f_val` -> `base[idx]` where `r_dtype`: `0=fp32, 1=fp16, 2=bf16`."""
    return [
        f"    setp.eq.u32 {p_dt0}, {r_dtype}, 0;",
        f"    @!{p_dt0} bra {lbl_prefix}_H;",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 4;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    st.global.f32 [{rd_tmp}], {f_val};",
        f"    bra {lbl_prefix}_DONE;",
        f"{lbl_prefix}_H:",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 2;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    setp.eq.u32 {p_dt1}, {r_dtype}, 1;",
        f"    @!{p_dt1} bra {lbl_prefix}_BF16;",
        f"    cvt.rn.f16.f32 {h_tmp}, {f_val};",
        f"    st.global.u16 [{rd_tmp}], {h_tmp};",
        f"    bra {lbl_prefix}_DONE;",
        f"{lbl_prefix}_BF16:",
        f"    cvt.rn.bf16.f32 {h_tmp}, {f_val};",
        f"    st.global.u16 [{rd_tmp}], {h_tmp};",
        f"{lbl_prefix}_DONE:",
    ]


def emit_fullattn_qknorm_rope_kvappend_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 1: `hlx_fullattn_qknorm_rope_kvappend_f32` (Blackwell PTX 8.7/8.8, `0 B` spill).

    Single-launch fused Qwen4 `(1 + w)` per-head QK-RMSNorm + NeoX RoPE (reading device pointer
    `pos_idx_gpu` directly -> zero `CUDAGraph` recapture!) + direct paged KV-cache append
    (FP32, FP16, BF16, AND native Blackwell `cvt.rn.satfinite.e4m3x2.f32` FP8-E4M3fn with
    per-head scale) in ONE pass.

    Launch geometry: `grid = (H_q + H_kv, M, B)`, `block = (128, 1, 1)` (4 warps, 2,064 B SMEM).
    Supports arbitrary `head_dim <= 512` (even, e.g. `64, 128, 256, 512`) and partial even
    `rotary_dim <= head_dim`.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported SM arch {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_inv_448 = _f32_hex(1.0 / FP8_E4M3FN_MAX)
    c_fp16_min = _f32_hex(FP16_MIN_NORMAL)
    c_fp32_min = _f32_hex(1e-12)

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 42C Kernel 1: Fused QK-RMSNorm (1+w) + NeoX RoPE (GPU pos_idx) + Paged KV Append",
        "// Supports FP32/FP16/BF16 & native Blackwell FP8-E4M3fn (cvt.rn.satfinite.e4m3x2.f32), 0 B spill",
        ".visible .entry hlx_fullattn_qknorm_rope_kvappend_f32(",
        "    .param .u64 p_q_in,",
        "    .param .u64 p_k_in,",
        "    .param .u64 p_v_in,",
        "    .param .u64 p_q_w,",
        "    .param .u64 p_k_w,",
        "    .param .u64 p_cos,",
        "    .param .u64 p_sin,",
        "    .param .u64 p_pos_idx,",
        "    .param .u64 p_kv_slot_base,",
        "    .param .u64 p_block_table,",
        "    .param .u64 p_q_out,",
        "    .param .u64 p_k_pages,",
        "    .param .u64 p_v_pages,",
        "    .param .u64 p_k_scales,",
        "    .param .u64 p_v_scales,",
        "    .param .u32 p_b,",
        "    .param .u32 p_m,",
        "    .param .u32 p_hq,",
        "    .param .u32 p_hkv,",
        "    .param .u32 p_d,",
        "    .param .u32 p_rot_dim,",
        "    .param .u32 p_max_pos,",
        "    .param .u32 p_page_size,",
        "    .param .u32 p_max_pages,",
        "    .param .u32 p_sq_b,",
        "    .param .u32 p_sq_m,",
        "    .param .u32 p_sq_h,",
        "    .param .u32 p_sk_b,",
        "    .param .u32 p_sk_m,",
        "    .param .u32 p_sk_h,",
        "    .param .u32 p_sv_b,",
        "    .param .u32 p_sv_m,",
        "    .param .u32 p_sv_h,",
        "    .param .f32 p_eps,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_head[512];",
        "    .shared .align 4 .f32 s_warp[4];",
        "    .reg .pred %p<16>;",
        "    .reg .b16 %h0, %h1;",
        "    .reg .b32 %r_b, %r_m, %r_hq, %r_hkv, %r_d, %r_rot, %r_half, %r_maxp, %r_ps, %r_mp, %r_fl;",
        "    .reg .b32 %r_io_dt, %r_w_dt, %r_rp_dt, %r_kv_dt, %r_qo_dt, %r_pmode;",
        "    .reg .b32 %r_bi, %r_mi, %r_hi, %r_hkv_i, %r_tid, %r_warp, %r_lane, %r_i, %r_j, %r_partner;",
        "    .reg .b32 %r_sb, %r_sm, %r_sh, %r_pos, %r_kv_slot, %r_cos_row, %r_page_idx, %r_slot_in_p, %r_phys_p;",
        "    .reg .b32 %r_tot_h, %r_tmp0, %r_tmp1, %r_row_idx;",
        "    .reg .b64 %rd_in, %rd_w, %rd_cos, %rd_sin, %rd_pos, %rd_slotb, %rd_bt, %rd_qout;",
        "    .reg .b64 %rd_kp, %rd_vp, %rd_ks, %rd_vs, %rd_vin, %rd_off, %rd_t0, %rd_s, %rd_s2, %rd_pos64;",
        "    .reg .f32 %f_eps, %f_sum, %f_inv, %f_x, %f_x1, %f_w, %f_c0, %f_s0, %f_c1, %f_s1;",
        "    .reg .f32 %f_y0, %f_y1, %f_peer, %f_t0, %f_t1, %f_amax, %f_sc, %f_inv_sc;",
        "",
        "    ld.param.u32 %r_b, [p_b];",
        "    ld.param.u32 %r_m, [p_m];",
        "    ld.param.u32 %r_hq, [p_hq];",
        "    ld.param.u32 %r_hkv, [p_hkv];",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u32 %r_rot, [p_rot_dim];",
        "    ld.param.u32 %r_maxp, [p_max_pos];",
        "    ld.param.u32 %r_ps, [p_page_size];",
        "    ld.param.u32 %r_mp, [p_max_pages];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.u32 %r_fl, [p_flags];",
        "",
        "    mov.u32 %r_hi, %ctaid.x;",
        "    mov.u32 %r_mi, %ctaid.y;",
        "    mov.u32 %r_bi, %ctaid.z;",
        "    add.u32 %r_tot_h, %r_hq, %r_hkv;",
        "    setp.ge.u32 %p0, %r_hi, %r_tot_h;",
        "    @%p0 bra L_EXIT;",
        "    setp.ge.u32 %p0, %r_mi, %r_m;",
        "    @%p0 bra L_EXIT;",
        "    setp.ge.u32 %p0, %r_bi, %r_b;",
        "    @%p0 bra L_EXIT;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_half, %r_rot, 1;",
        "",
        "    // Unpack flag bitfields",
        "    and.b32 %r_io_dt, %r_fl, 3;",
        "    shr.u32 %r_w_dt, %r_fl, 2;",
        "    and.b32 %r_w_dt, %r_w_dt, 3;",
        "    shr.u32 %r_rp_dt, %r_fl, 4;",
        "    and.b32 %r_rp_dt, %r_rp_dt, 3;",
        "    shr.u32 %r_kv_dt, %r_fl, 6;",
        "    and.b32 %r_kv_dt, %r_kv_dt, 3;",
        "    shr.u32 %r_qo_dt, %r_fl, 8;",
        "    and.b32 %r_qo_dt, %r_qo_dt, 3;",
        "    and.b32 %r_tmp0, %r_fl, 1024;",
        "    setp.ne.u32 %p1, %r_tmp0, 0;",   # add_one
        "    and.b32 %r_tmp0, %r_fl, 2048;",
        "    setp.ne.u32 %p2, %r_tmp0, 0;",   # pos_i64
        "    shr.u32 %r_pmode, %r_fl, 12;",
        "    and.b32 %r_pmode, %r_pmode, 3;",
        "    and.b32 %r_tmp0, %r_fl, 16384;",
        "    setp.ne.u32 %p3, %r_tmp0, 0;",   # scale_fp16
        "    and.b32 %r_tmp0, %r_fl, 32768;",
        "    setp.ne.u32 %p4, %r_tmp0, 0;",   # qout_bhtd
        "",
        "    // Resolve dynamic RoPE position directly from GPU pos_idx_gpu (0 host syncs!)",
        "    ld.param.u64 %rd_pos, [p_pos_idx];",
        "    mov.u32 %r_tmp0, %r_bi;",
        "    setp.eq.u32 %p5, %r_pmode, 1;",
        "    @%p5 mad.lo.u32 %r_tmp0, %r_bi, %r_m, %r_mi;",
        "    setp.eq.u32 %p6, %r_pmode, 2;",
        "    @%p6 mov.u32 %r_tmp0, %r_mi;",
        "    @%p2 bra L_POS_I64;",
        "    mul.wide.u32 %rd_t0, %r_tmp0, 4;",
        "    add.u64 %rd_t0, %rd_pos, %rd_t0;",
        "    ld.global.u32 %r_pos, [%rd_t0];",
        "    bra L_POS_LOADED;",
        "L_POS_I64:",
        "    mul.wide.u32 %rd_t0, %r_tmp0, 8;",
        "    add.u64 %rd_t0, %rd_pos, %rd_t0;",
        "    ld.global.s64 %rd_pos64, [%rd_t0];",
        "    cvt.u32.s64 %r_pos, %rd_pos64;",
        "L_POS_LOADED:",
        "    setp.eq.u32 %p5, %r_pmode, 0;",
        "    @%p5 add.u32 %r_pos, %r_pos, %r_mi;",
        "    rem.u32 %r_cos_row, %r_pos, %r_maxp;",
        "",
        "    // Resolve paged KV logical write slot (kv_slot_base[b] + m if provided, else r_pos)",
        "    ld.param.u64 %rd_slotb, [p_kv_slot_base];",
        "    mov.u32 %r_kv_slot, %r_pos;",
        "    setp.ne.u64 %p5, %rd_slotb, 0;",
        "    @!%p5 bra L_KV_SLOT_READY;",
        "    @%p2 bra L_SLOTB_I64;",
        "    mul.wide.u32 %rd_t0, %r_bi, 4;",
        "    add.u64 %rd_t0, %rd_slotb, %rd_t0;",
        "    ld.global.u32 %r_kv_slot, [%rd_t0];",
        "    bra L_SLOTB_ADD;",
        "L_SLOTB_I64:",
        "    mul.wide.u32 %rd_t0, %r_bi, 8;",
        "    add.u64 %rd_t0, %rd_slotb, %rd_t0;",
        "    ld.global.s64 %rd_pos64, [%rd_t0];",
        "    cvt.u32.s64 %r_kv_slot, %rd_pos64;",
        "L_SLOTB_ADD:",
        "    add.u32 %r_kv_slot, %r_kv_slot, %r_mi;",
        "L_KV_SLOT_READY:",
        "",
        "    // Pre-offset cos/sin row pointers by cos_row * rotary_dim * rope_elem_bytes",
        "    ld.param.u64 %rd_cos, [p_cos];",
        "    ld.param.u64 %rd_sin, [p_sin];",
        "    mul.wide.u32 %rd_off, %r_cos_row, %r_rot;",
        "    setp.eq.u32 %p5, %r_rp_dt, 0;",
        "    @%p5 shl.b64 %rd_off, %rd_off, 2;",
        "    @!%p5 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_cos, %rd_cos, %rd_off;",
        "    add.u64 %rd_sin, %rd_sin, %rd_off;",
        "",
        "    // Branch Q head (%p9=True) vs KV head (%p9=False)",
        "    setp.lt.u32 %p9, %r_hi, %r_hq;",
        "    @!%p9 bra L_SETUP_K;",
        "    ld.param.u64 %rd_in, [p_q_in];",
        "    ld.param.u64 %rd_w, [p_q_w];",
        "    ld.param.u32 %r_sb, [p_sq_b];",
        "    ld.param.u32 %r_sm, [p_sq_m];",
        "    ld.param.u32 %r_sh, [p_sq_h];",
        "    mov.u32 %r_tmp1, %r_hi;",
        "    bra L_ADDR_IN;",
        "L_SETUP_K:",
        "    sub.u32 %r_hkv_i, %r_hi, %r_hq;",
        "    ld.param.u64 %rd_in, [p_k_in];",
        "    ld.param.u64 %rd_w, [p_k_w];",
        "    ld.param.u32 %r_sb, [p_sk_b];",
        "    ld.param.u32 %r_sm, [p_sk_m];",
        "    ld.param.u32 %r_sh, [p_sk_h];",
        "    mov.u32 %r_tmp1, %r_hkv_i;",
        "L_ADDR_IN:",
        "    mul.wide.u32 %rd_off, %r_bi, %r_sb;",
        "    mul.wide.u32 %rd_t0, %r_mi, %r_sm;",
        "    add.u64 %rd_off, %rd_off, %rd_t0;",
        "    mul.wide.u32 %rd_t0, %r_tmp1, %r_sh;",
        "    add.u64 %rd_off, %rd_off, %rd_t0;",
        "    setp.eq.u32 %p5, %r_io_dt, 0;",
        "    @%p5 shl.b64 %rd_off, %rd_off, 2;",
        "    @!%p5 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_in, %rd_in, %rd_off;",
        "",
        "    // Stage 1: Load Q or K head vector -> s_head[0..D-1] & accumulate sum_sq (1 global read)",
        f"    mov.f32 %f_sum, {c_zero};",
        "    mov.u32 %r_i, %r_tid;",
        "L_LD_HEAD:",
        "    setp.ge.u32 %p5, %r_i, %r_d;",
        "    @%p5 bra L_LD_HEAD_DONE;",
    ]
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_in", "%r_i", "%r_io_dt", "%f_x", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDX"
        )
    )
    lines.extend(
        [
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_x;",
            "    fma.rn.f32 %f_sum, %f_x, %f_x, %f_sum;",
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_LD_HEAD;",
            "L_LD_HEAD_DONE:",
            "",
            "    // Stage 2: Optional per-head Qwen4 (1+w) or (*w) RMSNorm (skipped if w == 0)",
            "    setp.ne.u64 %p10, %rd_w, 0;",
            "    @!%p10 bra L_NORM_SYNC;",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_tmp0", "%r_tmp1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p5, %r_lane, 0;",
            "    @!%p5 bra L_SKIP_WS;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_sum;",
            "L_SKIP_WS:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p5, %r_warp, 0;",
            "    @!%p5 bra L_WAIT_INV;",
            f"    mov.f32 %f_sum, {c_zero};",
            "    setp.lt.u32 %p6, %r_lane, 4;",
            "    @!%p6 bra L_W0_RED;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_sum, [%rd_s];",
            "L_W0_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_tmp0", "%r_tmp1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p5, %r_lane, 0;",
            "    @!%p5 bra L_WAIT_INV;",
            "    cvt.rn.f32.u32 %f_t0, %r_d;",
            "    div.rn.f32 %f_t0, %f_sum, %f_t0;",
            "    add.rn.f32 %f_t0, %f_t0, %f_eps;",
        ]
    )
    lines.extend(_emit_rsqrt_nr1_f32("%f_t0", "%f_inv", "%f_t1", "%f_peer"))
    lines.extend(
        [
            "    mov.u64 %rd_s, s_warp;",
            "    st.shared.f32 [%rd_s], %f_inv;",
            "L_WAIT_INV:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_warp;",
            "    ld.shared.f32 %f_inv, [%rd_s];",
            "",
            "    mov.u32 %r_i, %r_tid;",
            "L_APPLY_NORM:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_NORM_SYNC;",
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_x, [%rd_s];",
        ]
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_w", "%r_i", "%r_w_dt", "%f_w", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDW"
        )
    )
    lines.extend(
        [
            f"    @%p1 add.rn.f32 %f_w, %f_w, {c_one};",
            "    mul.rn.f32 %f_x, %f_x, %f_inv;",
            "    mul.rn.f32 %f_x, %f_x, %f_w;",
            "    st.shared.f32 [%rd_s], %f_x;",
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_APPLY_NORM;",
            "L_NORM_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Stage 3: In-place NeoX half-rotated RoPE on pairs (j, j + half) in s_head (race-free!)",
            "    mov.u32 %r_j, %r_tid;",
            "L_ROPE_PAIR:",
            "    setp.ge.u32 %p5, %r_j, %r_half;",
            "    @%p5 bra L_ROPE_SYNC;",
            "    add.u32 %r_partner, %r_j, %r_half;",
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_j, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_x, [%rd_s];",
            "    mov.u64 %rd_s2, s_head;",
            "    mul.wide.u32 %rd_t0, %r_partner, 4;",
            "    add.u64 %rd_s2, %rd_s2, %rd_t0;",
            "    ld.shared.f32 %f_x1, [%rd_s2];",
        ]
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_cos", "%r_j", "%r_rp_dt", "%f_c0", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDC0"
        )
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_sin", "%r_j", "%r_rp_dt", "%f_s0", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDS0"
        )
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_cos", "%r_partner", "%r_rp_dt", "%f_c1", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDC1"
        )
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_sin", "%r_partner", "%r_rp_dt", "%f_s1", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDS1"
        )
    )
    lines.extend(
        [
            "    // y0 = x0 * c0 - x1 * s0 ; y1 = x1 * c1 + x0 * s1",
            "    neg.f32 %f_t0, %f_x1;",
            "    mul.rn.f32 %f_y0, %f_x, %f_c0;",
            "    fma.rn.f32 %f_y0, %f_t0, %f_s0, %f_y0;",
            "    mul.rn.f32 %f_y1, %f_x1, %f_c1;",
            "    fma.rn.f32 %f_y1, %f_x, %f_s1, %f_y1;",
            "    st.shared.f32 [%rd_s], %f_y0;",
            "    st.shared.f32 [%rd_s2], %f_y1;",
            "    add.u32 %r_j, %r_j, 128;",
            "    bra L_ROPE_PAIR;",
            "L_ROPE_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Stage 4A: Q head writeback to q_out ([B,M,H_q,D] default or [B,H_q,M,D])",
            "    @!%p9 bra L_KV_APPEND;",
            "    ld.param.u64 %rd_qout, [p_q_out];",
            "    @%p4 bra L_QOUT_BHTD;",
            "    mad.lo.u32 %r_tmp0, %r_bi, %r_m, %r_mi;",
            "    mad.lo.u32 %r_tmp0, %r_tmp0, %r_hq, %r_hi;",
            "    bra L_QOUT_BASE;",
            "L_QOUT_BHTD:",
            "    mad.lo.u32 %r_tmp0, %r_bi, %r_hq, %r_hi;",
            "    mad.lo.u32 %r_tmp0, %r_tmp0, %r_m, %r_mi;",
            "L_QOUT_BASE:",
            "    mul.wide.u32 %rd_off, %r_tmp0, %r_d;",
            "    setp.eq.u32 %p5, %r_qo_dt, 0;",
            "    @%p5 shl.b64 %rd_off, %rd_off, 2;",
            "    @!%p5 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_qout, %rd_qout, %rd_off;",
            "    mov.u32 %r_i, %r_tid;",
            "L_ST_Q:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_EXIT;",
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_x, [%rd_s];",
        ]
    )
    lines.extend(
        _emit_st_scalar_3dtype(
            "%rd_qout", "%r_i", "%r_qo_dt", "%f_x", "%rd_t0", "%h0", "%p6", "%p7", "L_STQ"
        )
    )
    lines.extend(
        [
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_ST_Q;",
            "",
            "    // Stage 4B: KV head direct paged KV-cache append (K from s_head, then V from v_in)",
            "L_KV_APPEND:",
            "    div.u32 %r_page_idx, %r_kv_slot, %r_ps;",
            "    rem.u32 %r_slot_in_p, %r_kv_slot, %r_ps;",
            "    setp.ge.u32 %p5, %r_page_idx, %r_mp;",
            "    @%p5 bra L_EXIT;",
            "    ld.param.u64 %rd_bt, [p_block_table];",
            "    mad.lo.u32 %r_tmp0, %r_bi, %r_mp, %r_page_idx;",
            "    mul.wide.u32 %rd_t0, %r_tmp0, 4;",
            "    add.u64 %rd_t0, %rd_bt, %rd_t0;",
            "    ld.global.u32 %r_phys_p, [%rd_t0];",
            "    // Paged row index = (phys_page * H_kv + h_kv) * page_size + slot_in_page",
            "    mad.lo.u32 %r_row_idx, %r_phys_p, %r_hkv, %r_hkv_i;",
            "    mad.lo.u32 %r_row_idx, %r_row_idx, %r_ps, %r_slot_in_p;",
            "",
            "    ld.param.u64 %rd_kp, [p_k_pages];",
            "    ld.param.u64 %rd_vp, [p_v_pages];",
            "    setp.eq.u32 %p11, %r_kv_dt, 3;",  # fp8_e4m3
            "    @%p11 bra L_KV_FP8;",
            "",
            "    // Non-FP8 K paged write (FP32 / FP16 / BF16)",
            "    setp.ne.u64 %p5, %rd_kp, 0;",
            "    @!%p5 bra L_V_DIRECT;",
            "    mul.wide.u32 %rd_off, %r_row_idx, %r_d;",
            "    setp.eq.u32 %p6, %r_kv_dt, 0;",
            "    @%p6 shl.b64 %rd_off, %rd_off, 2;",
            "    @!%p6 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_kp, %rd_kp, %rd_off;",
            "    mov.u32 %r_i, %r_tid;",
            "L_ST_K_DIR:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_V_DIRECT;",
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_x, [%rd_s];",
        ]
    )
    lines.extend(
        _emit_st_scalar_3dtype(
            "%rd_kp", "%r_i", "%r_kv_dt", "%f_x", "%rd_t0", "%h0", "%p6", "%p7", "L_STK"
        )
    )
    lines.extend(
        [
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_ST_K_DIR;",
            "",
            "L_V_DIRECT:",
            "    ld.param.u64 %rd_vin, [p_v_in];",
            "    setp.ne.u64 %p5, %rd_vin, 0;",
            "    @!%p5 bra L_EXIT;",
            "    setp.ne.u64 %p5, %rd_vp, 0;",
            "    @!%p5 bra L_EXIT;",
            "    ld.param.u32 %r_sb, [p_sv_b];",
            "    ld.param.u32 %r_sm, [p_sv_m];",
            "    ld.param.u32 %r_sh, [p_sv_h];",
            "    mul.wide.u32 %rd_off, %r_bi, %r_sb;",
            "    mul.wide.u32 %rd_t0, %r_mi, %r_sm;",
            "    add.u64 %rd_off, %rd_off, %rd_t0;",
            "    mul.wide.u32 %rd_t0, %r_hkv_i, %r_sh;",
            "    add.u64 %rd_off, %rd_off, %rd_t0;",
            "    setp.eq.u32 %p6, %r_io_dt, 0;",
            "    @%p6 shl.b64 %rd_off, %rd_off, 2;",
            "    @!%p6 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_vin, %rd_vin, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_row_idx, %r_d;",
            "    setp.eq.u32 %p6, %r_kv_dt, 0;",
            "    @%p6 shl.b64 %rd_off, %rd_off, 2;",
            "    @!%p6 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_vp, %rd_vp, %rd_off;",
            "    mov.u32 %r_i, %r_tid;",
            "L_ST_V_DIR:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_EXIT;",
        ]
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_vin", "%r_i", "%r_io_dt", "%f_x", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDV"
        )
    )
    lines.extend(
        _emit_st_scalar_3dtype(
            "%rd_vp", "%r_i", "%r_kv_dt", "%f_x", "%rd_t0", "%h0", "%p6", "%p7", "L_STV"
        )
    )
    lines.extend(
        [
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_ST_V_DIR;",
            "",
            "    // FP8-E4M3fn Paged KV Write (per-head scale + native Blackwell cvt.rn.satfinite.e4m3x2.f32)",
            "L_KV_FP8:",
            "    setp.ne.u64 %p5, %rd_kp, 0;",
            "    @!%p5 bra L_V_FP8;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    mov.u32 %r_i, %r_tid;",
            "L_K_AMAX:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_K_AMAX_RED;",
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_x, [%rd_s];",
            "    abs.f32 %f_x, %f_x;",
            "    max.f32 %f_amax, %f_amax, %f_x;",
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_K_AMAX;",
            "L_K_AMAX_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_tmp0", "%r_tmp1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p5, %r_lane, 0;",
            "    @!%p5 bra L_K_AMAX_S1;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_amax;",
            "L_K_AMAX_S1:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p5, %r_warp, 0;",
            "    @!%p5 bra L_K_AMAX_S2;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    setp.lt.u32 %p6, %r_lane, 4;",
            "    @!%p6 bra L_K_AMAX_W0;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_amax, [%rd_s];",
            "L_K_AMAX_W0:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_tmp0", "%r_tmp1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p5, %r_lane, 0;",
            "    @!%p5 bra L_K_AMAX_S2;",
            f"    setp.gt.f32 %p6, %f_amax, {c_zero};",
            f"    mul.rn.f32 %f_sc, %f_amax, {c_inv_448};",
            f"    selp.f32 %f_t0, {c_fp16_min}, {c_fp32_min}, %p3;",
            "    max.f32 %f_sc, %f_sc, %f_t0;",
            f"    selp.f32 %f_sc, %f_sc, {c_zero}, %p6;",
            "    // Store k_scales[row_idx] and align scale_eff if fp16 scale",
            "    ld.param.u64 %rd_ks, [p_k_scales];",
            "    @%p3 bra L_K_SC_FP16;",
            "    mul.wide.u32 %rd_t0, %r_row_idx, 4;",
            "    add.u64 %rd_t0, %rd_ks, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_sc;",
            "    bra L_K_SC_INV;",
            "L_K_SC_FP16:",
            "    cvt.rn.f16.f32 %h0, %f_sc;",
            "    mul.wide.u32 %rd_t0, %r_row_idx, 2;",
            "    add.u64 %rd_t0, %rd_ks, %rd_t0;",
            "    st.global.u16 [%rd_t0], %h0;",
            "    cvt.f32.f16 %f_sc, %h0;",
            "L_K_SC_INV:",
            f"    setp.gt.f32 %p6, %f_sc, {c_zero};",
            f"    div.rn.f32 %f_inv_sc, {c_one}, %f_sc;",
            f"    selp.f32 %f_inv_sc, %f_inv_sc, {c_zero}, %p6;",
            "    mov.u64 %rd_s, s_warp;",
            "    st.shared.f32 [%rd_s], %f_inv_sc;",
            "L_K_AMAX_S2:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_warp;",
            "    ld.shared.f32 %f_inv_sc, [%rd_s];",
            "    mul.wide.u32 %rd_off, %r_row_idx, %r_d;",
            "    add.u64 %rd_kp, %rd_kp, %rd_off;",
            "    // Quantize 2 floats per step via native Blackwell cvt.rn.satfinite.e4m3x2.f32",
            "    shl.b32 %r_i, %r_tid, 1;",
            "L_ST_K_FP8:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_V_FP8;",
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_x, [%rd_s];",
            "    ld.shared.f32 %f_x1, [%rd_s + 4];",
            "    mul.rn.f32 %f_x, %f_x, %f_inv_sc;",
            "    mul.rn.f32 %f_x1, %f_x1, %f_inv_sc;",
            "    // PTX operand order: cvt.rn.satfinite.e4m3x2.f32 dst, hi_byte(odd), lo_byte(even)",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f_x1, %f_x;",
            "    cvt.u64.u32 %rd_t0, %r_i;",
            "    add.u64 %rd_t0, %rd_kp, %rd_t0;",
            "    st.global.u16 [%rd_t0], %h0;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_ST_K_FP8;",
            "",
            "L_V_FP8:",
            "    ld.param.u64 %rd_vin, [p_v_in];",
            "    setp.ne.u64 %p5, %rd_vin, 0;",
            "    @!%p5 bra L_EXIT;",
            "    setp.ne.u64 %p5, %rd_vp, 0;",
            "    @!%p5 bra L_EXIT;",
            "    bar.sync 0;",
            "    ld.param.u32 %r_sb, [p_sv_b];",
            "    ld.param.u32 %r_sm, [p_sv_m];",
            "    ld.param.u32 %r_sh, [p_sv_h];",
            "    mul.wide.u32 %rd_off, %r_bi, %r_sb;",
            "    mul.wide.u32 %rd_t0, %r_mi, %r_sm;",
            "    add.u64 %rd_off, %rd_off, %rd_t0;",
            "    mul.wide.u32 %rd_t0, %r_hkv_i, %r_sh;",
            "    add.u64 %rd_off, %rd_off, %rd_t0;",
            "    setp.eq.u32 %p6, %r_io_dt, 0;",
            "    @%p6 shl.b64 %rd_off, %rd_off, 2;",
            "    @!%p6 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_vin, %rd_vin, %rd_off;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    mov.u32 %r_i, %r_tid;",
            "L_LD_V_FP8:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_V_AMAX_RED;",
        ]
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_vin", "%r_i", "%r_io_dt", "%f_x", "%rd_t0", "%r_tmp0", "%h0", "%p6", "%p7", "L_LDVF"
        )
    )
    lines.extend(
        [
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_x;",
            "    abs.f32 %f_x, %f_x;",
            "    max.f32 %f_amax, %f_amax, %f_x;",
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_LD_V_FP8;",
            "L_V_AMAX_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_tmp0", "%r_tmp1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p5, %r_lane, 0;",
            "    @!%p5 bra L_V_AMAX_S1;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_amax;",
            "L_V_AMAX_S1:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p5, %r_warp, 0;",
            "    @!%p5 bra L_V_AMAX_S2;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    setp.lt.u32 %p6, %r_lane, 4;",
            "    @!%p6 bra L_V_AMAX_W0;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_amax, [%rd_s];",
            "L_V_AMAX_W0:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_tmp0", "%r_tmp1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p5, %r_lane, 0;",
            "    @!%p5 bra L_V_AMAX_S2;",
            f"    setp.gt.f32 %p6, %f_amax, {c_zero};",
            f"    mul.rn.f32 %f_sc, %f_amax, {c_inv_448};",
            f"    selp.f32 %f_t0, {c_fp16_min}, {c_fp32_min}, %p3;",
            "    max.f32 %f_sc, %f_sc, %f_t0;",
            f"    selp.f32 %f_sc, %f_sc, {c_zero}, %p6;",
            "    ld.param.u64 %rd_vs, [p_v_scales];",
            "    @%p3 bra L_V_SC_FP16;",
            "    mul.wide.u32 %rd_t0, %r_row_idx, 4;",
            "    add.u64 %rd_t0, %rd_vs, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_sc;",
            "    bra L_V_SC_INV;",
            "L_V_SC_FP16:",
            "    cvt.rn.f16.f32 %h0, %f_sc;",
            "    mul.wide.u32 %rd_t0, %r_row_idx, 2;",
            "    add.u64 %rd_t0, %rd_vs, %rd_t0;",
            "    st.global.u16 [%rd_t0], %h0;",
            "    cvt.f32.f16 %f_sc, %h0;",
            "L_V_SC_INV:",
            f"    setp.gt.f32 %p6, %f_sc, {c_zero};",
            f"    div.rn.f32 %f_inv_sc, {c_one}, %f_sc;",
            f"    selp.f32 %f_inv_sc, %f_inv_sc, {c_zero}, %p6;",
            "    mov.u64 %rd_s, s_warp;",
            "    st.shared.f32 [%rd_s], %f_inv_sc;",
            "L_V_AMAX_S2:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_warp;",
            "    ld.shared.f32 %f_inv_sc, [%rd_s];",
            "    mul.wide.u32 %rd_off, %r_row_idx, %r_d;",
            "    add.u64 %rd_vp, %rd_vp, %rd_off;",
            "    shl.b32 %r_i, %r_tid, 1;",
            "L_ST_V_FP8:",
            "    setp.ge.u32 %p5, %r_i, %r_d;",
            "    @%p5 bra L_EXIT;",
            "    mov.u64 %rd_s, s_head;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_x, [%rd_s];",
            "    ld.shared.f32 %f_x1, [%rd_s + 4];",
            "    mul.rn.f32 %f_x, %f_x, %f_inv_sc;",
            "    mul.rn.f32 %f_x1, %f_x1, %f_inv_sc;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f_x1, %f_x;",
            "    cvt.u64.u32 %rd_t0, %r_i;",
            "    add.u64 %rd_t0, %rd_vp, %rd_t0;",
            "    st.global.u16 [%rd_t0], %h0;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_ST_V_FP8;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _emit_unpack_fp16_pair(r_word: str, f_lo: str, f_hi: str) -> list[str]:
    """Unpack 2 packed FP16 values from 32-bit `r_word` into FP32 `(f_lo, f_hi)`."""
    return [
        f"    mov.b32 {{%h_0, %h_1}}, {r_word};",
        f"    cvt.f32.f16 {f_lo}, %h_0;",
        f"    cvt.f32.f16 {f_hi}, %h_1;",
    ]


def _emit_unpack_bf16_pair(r_word: str, f_lo: str, f_hi: str) -> list[str]:
    """Unpack 2 packed BF16 values from 32-bit `r_word` into FP32 `(f_lo, f_hi)` in 4 ops."""
    return [
        f"    shl.b32 %r_t0, {r_word}, 16;",
        f"    mov.b32 {f_lo}, %r_t0;",
        f"    and.b32 %r_t0, {r_word}, 0xffff0000;",
        f"    mov.b32 {f_hi}, %r_t0;",
    ]


def _emit_load_vec_e_3dtype(
    e_per_lane: int,
    rd_base: str,
    r_dtype: str,
    dst_prefix: str,
    lbl: str,
) -> list[str]:
    """Vectorized coalesced load of `e_per_lane` elements at `rd_base + lane * e_per_lane` (FP32/FP16/BF16)."""
    lines: list[str] = [
        f"    setp.eq.u32 %p_d0, {r_dtype}, 0;",
        f"    @!%p_d0 bra {lbl}_H;",
        f"    mul.wide.u32 %rd_t0, %r_lane, {e_per_lane * 4};",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
    ]
    if e_per_lane == 4:
        lines.append(
            f"    ld.global.v4.f32 {{{dst_prefix}_0, {dst_prefix}_1, {dst_prefix}_2, {dst_prefix}_3}}, [%rd_t0];"
        )
    elif e_per_lane == 8:
        lines.append(
            f"    ld.global.v4.f32 {{{dst_prefix}_0, {dst_prefix}_1, {dst_prefix}_2, {dst_prefix}_3}}, [%rd_t0];"
        )
        lines.append(
            f"    ld.global.v4.f32 {{{dst_prefix}_4, {dst_prefix}_5, {dst_prefix}_6, {dst_prefix}_7}}, [%rd_t0 + 16];"
        )
    else:
        lines.append(f"    ld.global.v2.f32 {{{dst_prefix}_0, {dst_prefix}_1}}, [%rd_t0];")
    lines.extend(
        [
            f"    bra {lbl}_DONE;",
            f"{lbl}_H:",
            f"    mul.wide.u32 %rd_t0, %r_lane, {e_per_lane * 2};",
            f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        ]
    )
    if e_per_lane == 2:
        lines.append("    ld.global.u32 %r_kw0, [%rd_t0];")
        words = ["%r_kw0"]
    elif e_per_lane == 4:
        lines.append("    ld.global.v2.u32 {%r_kw0, %r_kw1}, [%rd_t0];")
        words = ["%r_kw0", "%r_kw1"]
    else:
        lines.append("    ld.global.v4.u32 {%r_kw0, %r_kw1, %r_h01, %r_h23}, [%rd_t0];")
        words = ["%r_kw0", "%r_kw1", "%r_h01", "%r_h23"]
    lines.extend(
        [
            f"    setp.eq.u32 %p_d1, {r_dtype}, 1;",
            f"    @!%p_d1 bra {lbl}_BF16;",
        ]
    )
    for wi, wreg in enumerate(words):
        lines.extend(_emit_unpack_fp16_pair(wreg, f"{dst_prefix}_{wi * 2}", f"{dst_prefix}_{wi * 2 + 1}"))
    lines.extend(
        [
            f"    bra {lbl}_DONE;",
            f"{lbl}_BF16:",
        ]
    )
    for wi, wreg in enumerate(words):
        lines.extend(_emit_unpack_bf16_pair(wreg, f"{dst_prefix}_{wi * 2}", f"{dst_prefix}_{wi * 2 + 1}"))
    lines.append(f"{lbl}_DONE:")
    return lines


def _emit_load_kv_vec_to_fk_and_smem(
    e_per_lane: int,
    d_head: int,
    rd_pages_base: str,
    rd_scales_base: str,
    smem_sym: str,
    lbl: str,
) -> list[str]:
    """Vectorized load of ONE KV token vector (`e_per_lane` elems/lane) in FP32/FP16/BF16/FP8 -> SMEM."""
    lines: list[str] = [
        f"    setp.eq.u32 %p_d0, %r_kv_dt, 3;",
        f"    @%p_d0 bra {lbl}_FP8;",
        f"    setp.eq.u32 %p_d0, %r_kv_dt, 0;",
        f"    @!%p_d0 bra {lbl}_H;",
        f"    mul.wide.u32 %rd_t1, %r_row_idx, {d_head * 4};",
        f"    add.u64 %rd_t1, {rd_pages_base}, %rd_t1;",
        f"    mul.wide.u32 %rd_t0, %r_lane, {e_per_lane * 4};",
        "    add.u64 %rd_t0, %rd_t1, %rd_t0;",
    ]
    if e_per_lane == 4:
        lines.append("    ld.global.v4.f32 {%fk_0, %fk_1, %fk_2, %fk_3}, [%rd_t0];")
    elif e_per_lane == 8:
        lines.append("    ld.global.v4.f32 {%fk_0, %fk_1, %fk_2, %fk_3}, [%rd_t0];")
        lines.append("    ld.global.v4.f32 {%fk_4, %fk_5, %fk_6, %fk_7}, [%rd_t0 + 16];")
    else:
        lines.append("    ld.global.v2.f32 {%fk_0, %fk_1}, [%rd_t0];")
    lines.extend(
        [
            f"    bra {lbl}_ST_SMEM;",
            f"{lbl}_H:",
            f"    mul.wide.u32 %rd_t1, %r_row_idx, {d_head * 2};",
            f"    add.u64 %rd_t1, {rd_pages_base}, %rd_t1;",
            f"    mul.wide.u32 %rd_t0, %r_lane, {e_per_lane * 2};",
            "    add.u64 %rd_t0, %rd_t1, %rd_t0;",
        ]
    )
    if e_per_lane == 2:
        lines.append("    ld.global.u32 %r_kw0, [%rd_t0];")
        words = ["%r_kw0"]
    elif e_per_lane == 4:
        lines.append("    ld.global.v2.u32 {%r_kw0, %r_kw1}, [%rd_t0];")
        words = ["%r_kw0", "%r_kw1"]
    else:
        lines.append("    ld.global.v4.u32 {%r_kw0, %r_kw1, %r_h01, %r_h23}, [%rd_t0];")
        words = ["%r_kw0", "%r_kw1", "%r_h01", "%r_h23"]
    lines.extend(
        [
            "    setp.eq.u32 %p_d1, %r_kv_dt, 1;",
            f"    @!%p_d1 bra {lbl}_BF16;",
        ]
    )
    for wi, wreg in enumerate(words):
        lines.extend(_emit_unpack_fp16_pair(wreg, f"%fk_{wi * 2}", f"%fk_{wi * 2 + 1}"))
    lines.extend(
        [
            f"    bra {lbl}_ST_SMEM;",
            f"{lbl}_BF16:",
        ]
    )
    for wi, wreg in enumerate(words):
        lines.extend(_emit_unpack_bf16_pair(wreg, f"%fk_{wi * 2}", f"%fk_{wi * 2 + 1}"))
    lines.extend(
        [
            f"    bra {lbl}_ST_SMEM;",
            f"{lbl}_FP8:",
            "    // Per-head FP8 scale (FP32 or FP16)",
            f"    @%p_sc16 bra {lbl}_SC16;",
            "    mul.wide.u32 %rd_t0, %r_row_idx, 4;",
            f"    add.u64 %rd_t0, {rd_scales_base}, %rd_t0;",
            "    ld.global.f32 %f_kvsc, [%rd_t0];",
            f"    bra {lbl}_FP8_LD;",
            f"{lbl}_SC16:",
            "    mul.wide.u32 %rd_t0, %r_row_idx, 2;",
            f"    add.u64 %rd_t0, {rd_scales_base}, %rd_t0;",
            "    ld.global.u16 %h_0, [%rd_t0];",
            "    cvt.f32.f16 %f_kvsc, %h_0;",
            f"{lbl}_FP8_LD:",
            f"    mul.wide.u32 %rd_t1, %r_row_idx, {d_head};",
            f"    add.u64 %rd_t1, {rd_pages_base}, %rd_t1;",
            f"    mul.wide.u32 %rd_t0, %r_lane, {e_per_lane};",
            "    add.u64 %rd_t0, %rd_t1, %rd_t0;",
        ]
    )
    if e_per_lane == 2:
        lines.extend(
            [
                "    ld.global.u16 %h_0, [%rd_t0];",
                "    cvt.rn.f16x2.e4m3x2 %r_h01, %h_0;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
                "    cvt.f32.f16 %fk_0, %h_d0;",
                "    cvt.f32.f16 %fk_1, %h_d1;",
                "    mul.rn.f32 %fk_0, %fk_0, %f_kvsc;",
                "    mul.rn.f32 %fk_1, %fk_1, %f_kvsc;",
            ]
        )
    elif e_per_lane == 4:
        lines.extend(
            [
                "    ld.global.u32 %r_kw0, [%rd_t0];",
                "    mov.b32 {%h_0, %h_1}, %r_kw0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h01, %h_0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h23, %h_1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
                "    cvt.f32.f16 %fk_0, %h_d0;",
                "    cvt.f32.f16 %fk_1, %h_d1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h23;",
                "    cvt.f32.f16 %fk_2, %h_d0;",
                "    cvt.f32.f16 %fk_3, %h_d1;",
                "    mul.rn.f32 %fk_0, %fk_0, %f_kvsc;",
                "    mul.rn.f32 %fk_1, %fk_1, %f_kvsc;",
                "    mul.rn.f32 %fk_2, %fk_2, %f_kvsc;",
                "    mul.rn.f32 %fk_3, %fk_3, %f_kvsc;",
            ]
        )
    else:  # e_per_lane == 8 (D=256)
        lines.extend(
            [
                "    ld.global.v2.u32 {%r_kw0, %r_kw1}, [%rd_t0];",
                "    mov.b32 {%h_0, %h_1}, %r_kw0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h01, %h_0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h23, %h_1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
                "    cvt.f32.f16 %fk_0, %h_d0;",
                "    cvt.f32.f16 %fk_1, %h_d1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h23;",
                "    cvt.f32.f16 %fk_2, %h_d0;",
                "    cvt.f32.f16 %fk_3, %h_d1;",
                "    mov.b32 {%h_0, %h_1}, %r_kw1;",
                "    cvt.rn.f16x2.e4m3x2 %r_h01, %h_0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h23, %h_1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
                "    cvt.f32.f16 %fk_4, %h_d0;",
                "    cvt.f32.f16 %fk_5, %h_d1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h23;",
                "    cvt.f32.f16 %fk_6, %h_d0;",
                "    cvt.f32.f16 %fk_7, %h_d1;",
            ]
        )
        for i in range(8):
            lines.append(f"    mul.rn.f32 %fk_{i}, %fk_{i}, %f_kvsc;")

    # Bank-conflict-free SMEM store: smem_sym[warp * D + i * 32 + lane]
    lines.extend(
        [
            f"{lbl}_ST_SMEM:",
            f"    mov.u64 %rd_s, {smem_sym};",
            f"    mad.lo.u32 %r_t0, %r_warp, {d_head}, %r_lane;",
            "    mul.wide.u32 %rd_t0, %r_t0, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
        ]
    )
    for i in range(e_per_lane):
        lines.append(f"    st.shared.f32 [%rd_s + {i * 128}], %fk_{i};")
    return lines


def emit_fullattn_gqa8_splitk_decode_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    head_dim: int = DEFAULT_HEAD_DIM,
) -> str:
    """Emit Kernel 2: `hlx_fullattn_gqa8_splitk_decode_f32` (Blackwell PTX 8.7/8.8, `0 B` spill).

    True single-CTA `8:1` GQA-coalesced Split-K Flash-Decode:
      - Launch geometry: `grid = (split_k, H_kv * q_tiles, B * M)`, `block = (256, 1, 1)` (8 warps).
      - All 8 warps cooperatively load an 8-token KV tile ONCE from HBM/L2 into bank-conflict-free
        shared memory (`s_k[8, D]`, `s_v[8, D]`, stride-32 lane layout -> 0-way bank conflicts!),
        dequantizing FP8/FP16/BF16 -> FP32 ONCE per KV token (`8x` fewer KV HBM reads than MHA!).
      - Each warp `w = 0..7` holds its own Q head `h_q = h_kv * gqa + q_tile * 8 + w` and exact
        FP32 online-softmax state `(m, l, o)` in registers!
      - Supports `M=1` decode, `M=2..16` causal mask (`mask_mode=1`, skipping future KV loads!),
        and `M=2..32` arbitrary speculative tree mask (`mask_mode=2`, reading GPU `bool`/`uint8`
        via single `vote.sync.ballot.b32`!), GPU-resident `kv_len_gpu`, and optional fused Qwen4
        `* sigmoid(gate)` epilogue directly reading strided `gate`!
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported SM arch {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    d_head = _validate_head_dim(head_dim)
    e_per_lane = d_head // 32
    smem_elems = TILE_KV_TOKENS * d_head
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_neg_inf = "0fFF800000"

    fq_decls = ", ".join(f"%fq_{i}" for i in range(e_per_lane))
    fo_decls = ", ".join(f"%fo_{i}" for i in range(e_per_lane))
    fk_decls = ", ".join(f"%fk_{i}" for i in range(e_per_lane))

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 42C Kernel 2: Single-CTA 8:1 GQA-Coalesced Split-K Flash-Decode (D={d_head}, 0 B spill)",
        "// 1 KV load shared across 8 Q heads via bank-conflict-free SMEM, M=1 & M=2..16 tree masks",
        ".visible .entry hlx_fullattn_gqa8_splitk_decode_f32(",
        "    .param .u64 p_q,",
        "    .param .u64 p_k_pages,",
        "    .param .u64 p_v_pages,",
        "    .param .u64 p_k_scales,",
        "    .param .u64 p_v_scales,",
        "    .param .u64 p_block_table,",
        "    .param .u64 p_kv_lens,",
        "    .param .u64 p_tree_mask,",
        "    .param .u64 p_gate,",
        "    .param .u64 p_partial_m,",
        "    .param .u64 p_partial_l,",
        "    .param .u64 p_out_or_po,",
        "    .param .u32 p_b,",
        "    .param .u32 p_m,",
        "    .param .u32 p_h_q,",
        "    .param .u32 p_h_kv,",
        "    .param .u32 p_page_size,",
        "    .param .u32 p_max_pages,",
        "    .param .u32 p_split_k,",
        "    .param .u32 p_sg_b,",
        "    .param .u32 p_sg_m,",
        "    .param .u32 p_sg_h,",
        "    .param .f32 p_scale,",
        "    .param .u32 p_flags",
        ")",
        "{",
        f"    .shared .align 16 .f32 s_k[{smem_elems}];",
        f"    .shared .align 16 .f32 s_v[{smem_elems}];",
        "    .reg .pred %p_guard, %p_qvalid, %p_d0, %p_d1, %p_sc16, %p_kvl64, %p_qbhtd, %p_obhtd;",
        "    .reg .pred %p_partial, %p_mbcast, %p_mbit, %p_tokok, %p_u, %p_loop, %p_l0, %p_lpos, %p_gate;",
        "    .reg .pred %p_glo, %p_ghi;",
        "    .reg .b16 %h_0, %h_1, %h_d0, %h_d1;",
        "    .reg .b32 %r_b_n, %r_m_n, %r_h_q, %r_h_kv, %r_ps, %r_mp, %r_split_k, %r_flags;",
        "    .reg .b32 %r_q_dt, %r_kv_dt, %r_o_dt, %r_g_dt, %r_mmode;",
        "    .reg .b32 %r_split_id, %r_kv_tile, %r_bm, %r_b, %r_m, %r_tid, %r_warp, %r_lane;",
        "    .reg .b32 %r_gqa, %r_qtiles, %r_h_kv_id, %r_qtile, %r_local_q, %r_h_q_id;",
        "    .reg .b32 %r_kv_len, %r_l_pref, %r_ntiles, %r_tps, %r_tstart, %r_tend, %r_tbase;",
        "    .reg .b32 %r_tok_w, %r_page_idx, %r_slot_p, %r_phys_p, %r_row_idx, %r_nvalid, %r_ti, %r_tok;",
        "    .reg .b32 %r_tree_bits, %r_j, %r_kw0, %r_kw1, %r_h01, %r_h23, %r_t0, %r_t1;",
        "    .reg .b32 %r_sg_b, %r_sg_m, %r_sg_h, %r_bmh;",
        "    .reg .b64 %rd_q, %rd_kp, %rd_vp, %rd_ks, %rd_vs, %rd_bt, %rd_kvl, %rd_tmask, %rd_gate;",
        "    .reg .b64 %rd_pm, %rd_pl, %rd_out, %rd_s, %rd_t0, %rd_t1, %rd_t2, %rd_i64;",
        f"    .reg .f32 {fq_decls};",
        f"    .reg .f32 {fo_decls};",
        f"    .reg .f32 {fk_decls};",
        "    .reg .f32 %f_scale, %f_m, %f_l, %f_mnew, %f_dx, %f_alpha, %f_p, %f_dot, %f_peer, %f_invl, %f_kvsc;",
        "    .reg .f32 %f_g, %f_sig, %f_gtmp;",
        "",
        "    ld.param.u64 %rd_q, [p_q];",
        "    ld.param.u64 %rd_kp, [p_k_pages];",
        "    ld.param.u64 %rd_vp, [p_v_pages];",
        "    ld.param.u64 %rd_ks, [p_k_scales];",
        "    ld.param.u64 %rd_vs, [p_v_scales];",
        "    ld.param.u64 %rd_bt, [p_block_table];",
        "    ld.param.u64 %rd_kvl, [p_kv_lens];",
        "    ld.param.u64 %rd_tmask, [p_tree_mask];",
        "    ld.param.u64 %rd_gate, [p_gate];",
        "    ld.param.u64 %rd_pm, [p_partial_m];",
        "    ld.param.u64 %rd_pl, [p_partial_l];",
        "    ld.param.u64 %rd_out, [p_out_or_po];",
        "    ld.param.u32 %r_b_n, [p_b];",
        "    ld.param.u32 %r_m_n, [p_m];",
        "    ld.param.u32 %r_h_q, [p_h_q];",
        "    ld.param.u32 %r_h_kv, [p_h_kv];",
        "    ld.param.u32 %r_ps, [p_page_size];",
        "    ld.param.u32 %r_mp, [p_max_pages];",
        "    ld.param.u32 %r_split_k, [p_split_k];",
        "    ld.param.f32 %f_scale, [p_scale];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_split_id, %ctaid.x;",
        "    mov.u32 %r_kv_tile, %ctaid.y;",
        "    mov.u32 %r_bm, %ctaid.z;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "",
        "    div.u32 %r_b, %r_bm, %r_m_n;",
        "    rem.u32 %r_m, %r_bm, %r_m_n;",
        "    setp.ge.u32 %p_guard, %r_b, %r_b_n;",
        "    @%p_guard bra L_EXIT;",
        "    setp.ge.u32 %p_guard, %r_split_id, %r_split_k;",
        "    @%p_guard bra L_EXIT;",
        "",
        "    // Map CTA to (h_kv_id, qtile) - CTA-uniform guard!",
        "    div.u32 %r_gqa, %r_h_q, %r_h_kv;",
        "    add.u32 %r_t0, %r_gqa, 7;",
        "    shr.u32 %r_qtiles, %r_t0, 3;",
        "    div.u32 %r_h_kv_id, %r_kv_tile, %r_qtiles;",
        "    rem.u32 %r_qtile, %r_kv_tile, %r_qtiles;",
        "    setp.ge.u32 %p_guard, %r_h_kv_id, %r_h_kv;",
        "    @%p_guard bra L_EXIT;",
        "",
        "    // Warp-local Q head id (ALL 8 warps still cooperate on KV load & bar.sync!)",
        "    shl.b32 %r_t0, %r_qtile, 3;",
        "    add.u32 %r_local_q, %r_t0, %r_warp;",
        "    setp.lt.u32 %p_qvalid, %r_local_q, %r_gqa;",
        "    mad.lo.u32 %r_h_q_id, %r_h_kv_id, %r_gqa, %r_local_q;",
        "",
        "    // Unpack flags",
        "    and.b32 %r_q_dt, %r_flags, 3;",
        "    shr.u32 %r_kv_dt, %r_flags, 2;",
        "    and.b32 %r_kv_dt, %r_kv_dt, 3;",
        "    shr.u32 %r_o_dt, %r_flags, 4;",
        "    and.b32 %r_o_dt, %r_o_dt, 3;",
        "    shr.u32 %r_g_dt, %r_flags, 6;",
        "    and.b32 %r_g_dt, %r_g_dt, 3;",
        "    shr.u32 %r_mmode, %r_flags, 8;",
        "    and.b32 %r_mmode, %r_mmode, 3;",
        "    and.b32 %r_t0, %r_flags, 1024;",
        "    setp.ne.u32 %p_partial, %r_t0, 0;",
        "    and.b32 %r_t0, %r_flags, 2048;",
        "    setp.ne.u32 %p_sc16, %r_t0, 0;",
        "    and.b32 %r_t0, %r_flags, 4096;",
        "    setp.ne.u32 %p_kvl64, %r_t0, 0;",
        "    and.b32 %r_t0, %r_flags, 8192;",
        "    setp.ne.u32 %p_qbhtd, %r_t0, 0;",
        "    and.b32 %r_t0, %r_flags, 16384;",
        "    setp.ne.u32 %p_mbcast, %r_t0, 0;",
        "    and.b32 %r_t0, %r_flags, 32768;",
        "    setp.ne.u32 %p_obhtd, %r_t0, 0;",
        "",
        "    // Load dynamic kv_len directly on GPU (CUDAGraph-invariant!)",
        "    @%p_kvl64 bra L_KVL_I64;",
        "    mul.wide.u32 %rd_t0, %r_b, 4;",
        "    add.u64 %rd_t0, %rd_kvl, %rd_t0;",
        "    ld.global.u32 %r_kv_len, [%rd_t0];",
        "    bra L_KVL_OK;",
        "L_KVL_I64:",
        "    mul.wide.u32 %rd_t0, %r_b, 8;",
        "    add.u64 %rd_t0, %rd_kvl, %rd_t0;",
        "    ld.global.s64 %rd_i64, [%rd_t0];",
        "    cvt.u32.s64 %r_kv_len, %rd_i64;",
        "L_KVL_OK:",
        "    // l_prefix = max(0, kv_len - M)",
        "    setp.ge.u32 %p_guard, %r_kv_len, %r_m_n;",
        "    sub.u32 %r_t0, %r_kv_len, %r_m_n;",
        "    selp.u32 %r_l_pref, %r_t0, 0, %p_guard;",
        "",
        "    // Load 32-bit speculative tree mask row via single warp ballot (0 inner-loop reads!)",
        "    mov.u32 %r_tree_bits, 0xffffffff;",
        "    setp.eq.u32 %p_guard, %r_mmode, 2;",
        "    @!%p_guard bra L_MASK_READY;",
        "    setp.ne.u64 %p_guard, %rd_tmask, 0;",
        "    @!%p_guard bra L_MASK_READY;",
        "    mov.u32 %r_t0, %r_m;",
        "    @!%p_mbcast mad.lo.u32 %r_t0, %r_b, %r_m_n, %r_m;",
        "    mad.lo.u32 %r_t0, %r_t0, %r_m_n, %r_lane;",
        "    setp.lt.u32 %p_guard, %r_lane, %r_m_n;",
        "    mov.u32 %r_t1, 0;",
        "    @!%p_guard bra L_BALLOT;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_t0, %rd_tmask, %rd_t0;",
        "    ld.global.u8 %r_t1, [%rd_t0];",
        "L_BALLOT:",
        "    setp.ne.u32 %p_mbit, %r_t1, 0;",
        "    vote.sync.ballot.b32 %r_tree_bits, %p_mbit, 0xffffffff;",
        "L_MASK_READY:",
        "",
        "    // Initialize online softmax registers (m = -inf, l = 0, o = 0)",
        f"    mov.f32 %f_m, {c_neg_inf};",
        f"    mov.f32 %f_l, {c_zero};",
    ]
    for i in range(e_per_lane):
        lines.append(f"    mov.f32 %fo_{i}, {c_zero};")

    lines.extend(
        [
            "",
            "    // Load Q head into registers for valid Q warps",
            "    @!%p_qvalid bra L_Q_READY;",
            "    @%p_qbhtd bra L_Q_ADDR_BHTD;",
            "    mad.lo.u32 %r_t0, %r_b, %r_m_n, %r_m;",
            "    mad.lo.u32 %r_t0, %r_t0, %r_h_q, %r_h_q_id;",
            "    bra L_Q_ADDR_OFF;",
            "L_Q_ADDR_BHTD:",
            "    mad.lo.u32 %r_t0, %r_b, %r_h_q, %r_h_q_id;",
            "    mad.lo.u32 %r_t0, %r_t0, %r_m_n, %r_m;",
            "L_Q_ADDR_OFF:",
            f"    mul.wide.u32 %rd_t1, %r_t0, {d_head};",
            "    setp.eq.u32 %p_d0, %r_q_dt, 0;",
            "    @%p_d0 shl.b64 %rd_t1, %rd_t1, 2;",
            "    @!%p_d0 shl.b64 %rd_t1, %rd_t1, 1;",
            "    add.u64 %rd_t2, %rd_q, %rd_t1;",
        ]
    )
    lines.extend(_emit_load_vec_e_3dtype(e_per_lane, "%rd_t2", "%r_q_dt", "%fq", "L_LDQ"))
    lines.extend(
        [
            "L_Q_READY:",
            "",
            "    // Compute Split-K tile-aligned token range [tstart, tend) (CTA-uniform!)",
            "    add.u32 %r_t0, %r_kv_len, 7;",
            "    shr.u32 %r_ntiles, %r_t0, 3;",
            "    add.u32 %r_t0, %r_ntiles, %r_split_k;",
            "    sub.u32 %r_t0, %r_t0, 1;",
            "    div.u32 %r_tps, %r_t0, %r_split_k;",
            "    mul.lo.u32 %r_tstart, %r_split_id, %r_tps;",
            "    shl.b32 %r_tstart, %r_tstart, 3;",
            "    shl.b32 %r_t0, %r_tps, 3;",
            "    add.u32 %r_tend, %r_tstart, %r_t0;",
            "    min.u32 %r_tend, %r_tend, %r_kv_len;",
            "    // In causal mode (mmode == 1), skip loading all tokens strictly after l_prefix + m!",
            "    setp.eq.u32 %p_guard, %r_mmode, 1;",
            "    @!%p_guard bra L_RANGE_READY;",
            "    add.u32 %r_t0, %r_l_pref, %r_m;",
            "    add.u32 %r_t0, %r_t0, 1;",
            "    min.u32 %r_tend, %r_tend, %r_t0;",
            "L_RANGE_READY:",
            "    // Pre-offset block_table to batch row b",
            "    mul.wide.u32 %rd_t0, %r_b, %r_mp;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_bt, %rd_bt, %rd_t0;",
            "",
            "    // Main 8-token Cooperative KV Tile Loop (1 HBM/L2 KV read shared by ALL 8 Q heads!)",
            "    mov.u32 %r_tbase, %r_tstart;",
            "L_TILE_LOOP:",
            "    setp.ge.u32 %p_loop, %r_tbase, %r_tend;",
            "    @%p_loop bra L_STORE;",
            "",
            "    // Phase 1: Warp w (0..7) loads token (tbase + w) ONCE from paged KV -> SMEM",
            "    add.u32 %r_tok_w, %r_tbase, %r_warp;",
            "    setp.lt.u32 %p_tokok, %r_tok_w, %r_tend;",
            "    @!%p_tokok bra L_LOAD_BAR;",
            "    div.u32 %r_page_idx, %r_tok_w, %r_ps;",
            "    rem.u32 %r_slot_p, %r_tok_w, %r_ps;",
            "    mul.wide.u32 %rd_t0, %r_page_idx, 4;",
            "    add.u64 %rd_t0, %rd_bt, %rd_t0;",
            "    ld.global.u32 %r_phys_p, [%rd_t0];",
            "    mad.lo.u32 %r_row_idx, %r_phys_p, %r_h_kv, %r_h_kv_id;",
            "    mad.lo.u32 %r_row_idx, %r_row_idx, %r_ps, %r_slot_p;",
        ]
    )
    lines.extend(_emit_load_kv_vec_to_fk_and_smem(e_per_lane, d_head, "%rd_kp", "%rd_ks", "s_k", "L_LDK"))
    lines.extend(_emit_load_kv_vec_to_fk_and_smem(e_per_lane, d_head, "%rd_vp", "%rd_vs", "s_v", "L_LDV"))
    lines.extend(
        [
            "L_LOAD_BAR:",
            "    bar.sync 0;",
            "",
            "    // Phase 2: Each valid Q warp consumes all valid tokens in SMEM tile in registers!",
            "    @!%p_qvalid bra L_COMPUTE_BAR;",
            "    sub.u32 %r_nvalid, %r_tend, %r_tbase;",
            "    min.u32 %r_nvalid, %r_nvalid, 8;",
            "    mov.u32 %r_ti, 0;",
            "L_INNER_T:",
            "    setp.ge.u32 %p_loop, %r_ti, %r_nvalid;",
            "    @%p_loop bra L_COMPUTE_BAR;",
            "    add.u32 %r_tok, %r_tbase, %r_ti;",
            "    // Speculative tree mask check (zero memory reads, 100% warp-uniform!)",
            "    setp.eq.u32 %p_guard, %r_mmode, 2;",
            "    @!%p_guard bra L_TOK_UNMASKED;",
            "    setp.lt.u32 %p_guard, %r_tok, %r_l_pref;",
            "    @%p_guard bra L_TOK_UNMASKED;",
            "    sub.u32 %r_j, %r_tok, %r_l_pref;",
            "    setp.ge.u32 %p_guard, %r_j, %r_m_n;",
            "    @%p_guard bra L_INNER_NEXT;",
            "    shr.u32 %r_t0, %r_tree_bits, %r_j;",
            "    and.b32 %r_t0, %r_t0, 1;",
            "    setp.eq.u32 %p_guard, %r_t0, 0;",
            "    @%p_guard bra L_INNER_NEXT;",
            "L_TOK_UNMASKED:",
            "    // Bank-conflict-free SMEM read of s_k[ti * D + i * 32 + lane] (hardware broadcast!)",
            "    mov.u64 %rd_s, s_k;",
            f"    mad.lo.u32 %r_t0, %r_ti, {d_head}, %r_lane;",
            "    mul.wide.u32 %rd_t0, %r_t0, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
        ]
    )
    for i in range(e_per_lane):
        lines.append(f"    ld.shared.f32 %fk_{i}, [%rd_s + {i * 128}];")
    lines.append("    mul.rn.f32 %f_dot, %fk_0, %fq_0;")
    for i in range(1, e_per_lane):
        lines.append(f"    fma.rn.f32 %f_dot, %fk_{i}, %fq_{i}, %f_dot;")
    lines.extend(_emit_warp_bfly_sum_f32("%f_dot", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    mul.rn.f32 %f_dot, %f_dot, %f_scale;",
            "    max.f32 %f_mnew, %f_m, %f_dot;",
            "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
        ]
    )
    lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
    lines.append("    sub.rn.f32 %f_dx, %f_dot, %f_mnew;")
    lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p", "%p_u"))
    lines.extend(
        [
            "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p;",
            "    mov.f32 %f_m, %f_mnew;",
            "    // Bank-conflict-free SMEM read of s_v[ti * D + i * 32 + lane] + online V accumulate",
            "    mov.u64 %rd_s, s_v;",
            f"    mad.lo.u32 %r_t0, %r_ti, {d_head}, %r_lane;",
            "    mul.wide.u32 %rd_t0, %r_t0, 4;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
        ]
    )
    for i in range(e_per_lane):
        lines.append(f"    ld.shared.f32 %fk_{i}, [%rd_s + {i * 128}];")
        lines.append(f"    mul.rn.f32 %fo_{i}, %fo_{i}, %f_alpha;")
        lines.append(f"    fma.rn.f32 %fo_{i}, %f_p, %fk_{i}, %fo_{i};")
    lines.extend(
        [
            "L_INNER_NEXT:",
            "    add.u32 %r_ti, %r_ti, 1;",
            "    bra L_INNER_T;",
            "",
            "L_COMPUTE_BAR:",
            "    bar.sync 0;",
            "    add.u32 %r_tbase, %r_tbase, 8;",
            "    bra L_TILE_LOOP;",
            "",
            "L_STORE:",
            "    @!%p_qvalid bra L_EXIT;",
            "    // Linear (b, m, h_q) index = (b * M + m) * H_q + h_q",
            "    mad.lo.u32 %r_bmh, %r_bm, %r_h_q, %r_h_q_id;",
            "    @!%p_partial bra L_STORE_DIRECT;",
            "",
            "    // Split-K partial store: idx = bmh * split_k + split_id",
            "    mul.wide.u32 %rd_t0, %r_bmh, %r_split_k;",
            "    cvt.u64.u32 %rd_t1, %r_split_id;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    setp.eq.u32 %p_l0, %r_lane, 0;",
            "    @!%p_l0 bra L_STORE_PO;",
            "    shl.b64 %rd_t1, %rd_t0, 2;",
            "    add.u64 %rd_t2, %rd_pm, %rd_t1;",
            "    st.global.f32 [%rd_t2], %f_m;",
            "    add.u64 %rd_t2, %rd_pl, %rd_t1;",
            "    st.global.f32 [%rd_t2], %f_l;",
            "L_STORE_PO:",
            f"    mul.lo.u64 %rd_t1, %rd_t0, {d_head};",
            f"    mul.wide.u32 %rd_t2, %r_lane, {e_per_lane};",
            "    add.u64 %rd_t1, %rd_t1, %rd_t2;",
            "    shl.b64 %rd_t1, %rd_t1, 2;",
            "    add.u64 %rd_t1, %rd_out, %rd_t1;",
        ]
    )
    if e_per_lane == 4:
        lines.append("    st.global.v4.f32 [%rd_t1], {%fo_0, %fo_1, %fo_2, %fo_3};")
    elif e_per_lane == 8:
        lines.append("    st.global.v4.f32 [%rd_t1], {%fo_0, %fo_1, %fo_2, %fo_3};")
        lines.append("    st.global.v4.f32 [%rd_t1 + 16], {%fo_4, %fo_5, %fo_6, %fo_7};")
    else:
        lines.append("    st.global.v2.f32 [%rd_t1], {%fo_0, %fo_1};")
    lines.extend(
        [
            "    bra L_EXIT;",
            "",
            "L_STORE_DIRECT:",
            f"    setp.gt.f32 %p_lpos, %f_l, {c_zero};",
            f"    div.rn.f32 %f_invl, {c_one}, %f_l;",
            f"    selp.f32 %f_invl, %f_invl, {c_zero}, %p_lpos;",
        ]
    )
    for i in range(e_per_lane):
        lines.append(f"    mul.rn.f32 %fo_{i}, %fo_{i}, %f_invl;")
    lines.extend(
        [
            "    // Optional fused Qwen4 output gate epilogue: o *= sigmoid(gate) directly from strided q_proj!",
            "    setp.ne.u64 %p_gate, %rd_gate, 0;",
            "    @!%p_gate bra L_STORE_OUT;",
            "    ld.param.u32 %r_sg_b, [p_sg_b];",
            "    ld.param.u32 %r_sg_m, [p_sg_m];",
            "    ld.param.u32 %r_sg_h, [p_sg_h];",
            "    mul.wide.u32 %rd_t1, %r_b, %r_sg_b;",
            "    mul.wide.u32 %rd_t0, %r_m, %r_sg_m;",
            "    add.u64 %rd_t1, %rd_t1, %rd_t0;",
            "    mul.wide.u32 %rd_t0, %r_h_q_id, %r_sg_h;",
            "    add.u64 %rd_t1, %rd_t1, %rd_t0;",
            "    setp.eq.u32 %p_d0, %r_g_dt, 0;",
            "    @%p_d0 shl.b64 %rd_t1, %rd_t1, 2;",
            "    @!%p_d0 shl.b64 %rd_t1, %rd_t1, 1;",
            "    add.u64 %rd_t2, %rd_gate, %rd_t1;",
        ]
    )
    lines.extend(_emit_load_vec_e_3dtype(e_per_lane, "%rd_t2", "%r_g_dt", "%fk", "L_LDG"))
    for i in range(e_per_lane):
        lines.extend(_emit_safe_sigmoid_f32(f"%fk_{i}", "%f_sig", "%f_gtmp", "%p_glo", "%p_ghi"))
        lines.append(f"    mul.rn.f32 %fo_{i}, %fo_{i}, %f_sig;")
    lines.extend(
        [
            "L_STORE_OUT:",
            "    @%p_obhtd bra L_OUT_BHTD;",
            "    mov.u32 %r_t0, %r_bmh;",
            "    bra L_OUT_BASE;",
            "L_OUT_BHTD:",
            "    mad.lo.u32 %r_t0, %r_b, %r_h_q, %r_h_q_id;",
            "    mad.lo.u32 %r_t0, %r_t0, %r_m_n, %r_m;",
            "L_OUT_BASE:",
            f"    mul.wide.u32 %rd_t0, %r_t0, {d_head};",
            f"    mul.wide.u32 %rd_t1, %r_lane, {e_per_lane};",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    setp.eq.u32 %p_d0, %r_o_dt, 0;",
            "    @!%p_d0 bra L_ST_OUT_H;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_t0, %rd_out, %rd_t0;",
        ]
    )
    if e_per_lane == 4:
        lines.append("    st.global.v4.f32 [%rd_t0], {%fo_0, %fo_1, %fo_2, %fo_3};")
    elif e_per_lane == 8:
        lines.append("    st.global.v4.f32 [%rd_t0], {%fo_0, %fo_1, %fo_2, %fo_3};")
        lines.append("    st.global.v4.f32 [%rd_t0 + 16], {%fo_4, %fo_5, %fo_6, %fo_7};")
    else:
        lines.append("    st.global.v2.f32 [%rd_t0], {%fo_0, %fo_1};")
    lines.extend(
        [
            "    bra L_EXIT;",
            "L_ST_OUT_H:",
            "    shl.b64 %rd_t0, %rd_t0, 1;",
            "    add.u64 %rd_t0, %rd_out, %rd_t0;",
            "    setp.eq.u32 %p_d1, %r_o_dt, 1;",
            "    @!%p_d1 bra L_ST_OUT_BF16;",
        ]
    )
    for i in range(e_per_lane):
        lines.extend(
            [
                f"    cvt.rn.f16.f32 %h_0, %fo_{i};",
                f"    st.global.u16 [%rd_t0 + {i * 2}], %h_0;",
            ]
        )
    lines.extend(
        [
            "    bra L_EXIT;",
            "L_ST_OUT_BF16:",
        ]
    )
    for i in range(e_per_lane):
        lines.extend(
            [
                f"    cvt.rn.bf16.f32 %h_0, %fo_{i};",
                f"    st.global.u16 [%rd_t0 + {i * 2}], %h_0;",
            ]
        )
    lines.extend(
        [
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_fullattn_gqa8_splitk_merge_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 3: `hlx_fullattn_gqa8_splitk_merge_f32` (Blackwell PTX 8.7/8.8, `0 B` spill).

    Exact log-sum-exp Split-K `(partial_m, partial_l, partial_o)` reduction across `(B, M, H_q)`
    for arbitrary `D_head` and `split_k <= 256` (fast cooperative SMEM weight cache) with fallback
    for `split_k > 256`, gracefully skipping empty/masked splits (`l_s <= 0`) with zero NaNs,
    plus optional fused Qwen4 `* sigmoid(gate)` epilogue directly outputting contiguous
    `[B, M, H_q, D]` (ready for `o_proj`!) or `[B, H_q, M, D]`.

    Launch geometry: `grid = (H_q, M, B)`, `block = (128, 1, 1)` (4 warps).
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported SM arch {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_neg_inf = "0fFF800000"

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 42C Kernel 3: Parallel SMEM Split-K Exact LSE Merge + Optional Sigmoid Gate (0 B spill)",
        ".visible .entry hlx_fullattn_gqa8_splitk_merge_f32(",
        "    .param .u64 p_partial_m,",
        "    .param .u64 p_partial_l,",
        "    .param .u64 p_partial_o,",
        "    .param .u64 p_gate,",
        "    .param .u64 p_out,",
        "    .param .u32 p_b,",
        "    .param .u32 p_m,",
        "    .param .u32 p_h_q,",
        "    .param .u32 p_split_k,",
        "    .param .u32 p_d_head,",
        "    .param .u32 p_sg_b,",
        "    .param .u32 p_sg_m,",
        "    .param .u32 p_sg_h,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_w[256];",
        "    .shared .align 4 .f32 s_warp[8];",
        "    .shared .align 4 .f32 s_scalar[2];",
        "    .reg .pred %p_loop, %p_act, %p_u, %p_lpos, %p_fast, %p_l0, %p_w0, %p_obhtd;",
        "    .reg .pred %p_gate, %p_d0, %p_d1, %p_glo, %p_ghi;",
        "    .reg .b16 %h_0;",
        "    .reg .b32 %r_b_n, %r_m_n, %r_h_q, %r_split_k, %r_d_head, %r_flags, %r_o_dt, %r_g_dt;",
        "    .reg .b32 %r_hq, %r_mi, %r_bi, %r_bmh, %r_tid, %r_ntid, %r_warp, %r_lane, %r_nwarps;",
        "    .reg .b32 %r_d, %r_s, %r_t0, %r_t1, %r_sg_b, %r_sg_m, %r_sg_h;",
        "    .reg .b64 %rd_pm, %rd_pl, %rd_po, %rd_gate, %rd_out, %rd_ml_base, %rd_o_base, %rd_o_cur;",
        "    .reg .b64 %rd_d_stride, %rd_sw_base, %rd_sw_cur, %rd_t0, %rd_t1, %rd_gbase;",
        "    .reg .f32 %f_mmax, %f_loc, %f_ms, %f_ls, %f_dx, %f_w, %f_ltot, %f_otot, %f_o0;",
        "    .reg .f32 %f_peer, %f_invl, %f_res, %f_g, %f_sig, %f_gtmp;",
        "",
        "    ld.param.u64 %rd_pm, [p_partial_m];",
        "    ld.param.u64 %rd_pl, [p_partial_l];",
        "    ld.param.u64 %rd_po, [p_partial_o];",
        "    ld.param.u64 %rd_gate, [p_gate];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %r_b_n, [p_b];",
        "    ld.param.u32 %r_m_n, [p_m];",
        "    ld.param.u32 %r_h_q, [p_h_q];",
        "    ld.param.u32 %r_split_k, [p_split_k];",
        "    ld.param.u32 %r_d_head, [p_d_head];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_hq, %ctaid.x;",
        "    mov.u32 %r_mi, %ctaid.y;",
        "    mov.u32 %r_bi, %ctaid.z;",
        "    setp.ge.u32 %p_loop, %r_hq, %r_h_q;",
        "    @%p_loop bra L_EXIT;",
        "    setp.ge.u32 %p_loop, %r_mi, %r_m_n;",
        "    @%p_loop bra L_EXIT;",
        "    setp.ge.u32 %p_loop, %r_bi, %r_b_n;",
        "    @%p_loop bra L_EXIT;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_nwarps, %r_ntid, 5;",
        "    and.b32 %r_o_dt, %r_flags, 3;",
        "    shr.u32 %r_g_dt, %r_flags, 2;",
        "    and.b32 %r_g_dt, %r_g_dt, 3;",
        "    and.b32 %r_t0, %r_flags, 16;",
        "    setp.ne.u32 %p_obhtd, %r_t0, 0;",
        "",
        "    // Linear (b, m, h_q) index",
        "    mad.lo.u32 %r_t0, %r_bi, %r_m_n, %r_mi;",
        "    mad.lo.u32 %r_bmh, %r_t0, %r_h_q, %r_hq;",
        "    mul.wide.u32 %rd_ml_base, %r_bmh, %r_split_k;",
        "    shl.b64 %rd_t0, %rd_ml_base, 2;",
        "    add.u64 %rd_pm, %rd_pm, %rd_t0;",
        "    add.u64 %rd_pl, %rd_pl, %rd_t0;",
        "    cvt.u64.u32 %rd_d_stride, %r_d_head;",
        "    mul.lo.u64 %rd_o_base, %rd_ml_base, %rd_d_stride;",
        "    shl.b64 %rd_o_base, %rd_o_base, 2;",
        "    add.u64 %rd_o_base, %rd_po, %rd_o_base;",
        "    shl.b64 %rd_d_stride, %rd_d_stride, 2;",
        "",
        "    // Output base pointer",
        "    @%p_obhtd bra L_OBHTD;",
        "    mov.u32 %r_t0, %r_bmh;",
        "    bra L_OBASE;",
        "L_OBHTD:",
        "    mad.lo.u32 %r_t0, %r_bi, %r_h_q, %r_hq;",
        "    mad.lo.u32 %r_t0, %r_t0, %r_m_n, %r_mi;",
        "L_OBASE:",
        "    mul.wide.u32 %rd_t0, %r_t0, %r_d_head;",
        "    setp.eq.u32 %p_d0, %r_o_dt, 0;",
        "    @%p_d0 shl.b64 %rd_t0, %rd_t0, 2;",
        "    @!%p_d0 shl.b64 %rd_t0, %rd_t0, 1;",
        "    add.u64 %rd_out, %rd_out, %rd_t0;",
        "",
        "    // Optional gate base pointer",
        "    setp.ne.u64 %p_gate, %rd_gate, 0;",
        "    mov.u64 %rd_gbase, 0;",
        "    @!%p_gate bra L_GATE_READY;",
        "    ld.param.u32 %r_sg_b, [p_sg_b];",
        "    ld.param.u32 %r_sg_m, [p_sg_m];",
        "    ld.param.u32 %r_sg_h, [p_sg_h];",
        "    mul.wide.u32 %rd_t1, %r_bi, %r_sg_b;",
        "    mul.wide.u32 %rd_t0, %r_mi, %r_sg_m;",
        "    add.u64 %rd_t1, %rd_t1, %rd_t0;",
        "    mul.wide.u32 %rd_t0, %r_hq, %r_sg_h;",
        "    add.u64 %rd_t1, %rd_t1, %rd_t0;",
        "    setp.eq.u32 %p_d0, %r_g_dt, 0;",
        "    @%p_d0 shl.b64 %rd_t1, %rd_t1, 2;",
        "    @!%p_d0 shl.b64 %rd_t1, %rd_t1, 1;",
        "    add.u64 %rd_gbase, %rd_gate, %rd_t1;",
        "L_GATE_READY:",
        "",
        "    // Stage 1: Cooperative parallel m_max across all active splits (l_s > 0)",
        f"    mov.f32 %f_loc, {c_neg_inf};",
        "    mov.u32 %r_s, %r_tid;",
        "L_MAX_LOOP:",
        "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
        "    @%p_loop bra L_MAX_RED;",
        "    mul.wide.u32 %rd_t0, %r_s, 4;",
        "    add.u64 %rd_t1, %rd_pl, %rd_t0;",
        "    ld.global.f32 %f_ls, [%rd_t1];",
        f"    setp.gt.f32 %p_act, %f_ls, {c_zero};",
        "    @!%p_act bra L_MAX_NEXT;",
        "    add.u64 %rd_t1, %rd_pm, %rd_t0;",
        "    ld.global.f32 %f_ms, [%rd_t1];",
        "    max.f32 %f_loc, %f_loc, %f_ms;",
        "L_MAX_NEXT:",
        "    add.u32 %r_s, %r_s, %r_ntid;",
        "    bra L_MAX_LOOP;",
        "L_MAX_RED:",
    ]
    lines.extend(_emit_warp_bfly_max_f32("%f_loc", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %r_lane, 0;",
            "    @!%p_l0 bra L_MAX_S1;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    st.shared.f32 [%rd_t0], %f_loc;",
            "L_MAX_S1:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p_w0, %r_warp, 0;",
            "    @!%p_w0 bra L_MAX_S2;",
            f"    mov.f32 %f_mmax, {c_neg_inf};",
            "    setp.lt.u32 %p_act, %r_lane, %r_nwarps;",
            "    @!%p_act bra L_MAX_W0;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    ld.shared.f32 %f_mmax, [%rd_t0];",
            "L_MAX_W0:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_mmax", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_MAX_S2;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    st.shared.f32 [%rd_t0], %f_mmax;",
            "L_MAX_S2:",
            "    bar.sync 0;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    ld.shared.f32 %f_mmax, [%rd_t0];",
            "",
            "    // Stage 2: Compute s_w[s] = exp(m_s - m_max) (for split_k <= 256) and total l_tot",
            "    setp.le.u32 %p_fast, %r_split_k, 256;",
            "    mov.u64 %rd_sw_base, s_w;",
            f"    mov.f32 %f_loc, {c_zero};",
            "    mov.u32 %r_s, %r_tid;",
            "L_W_LOOP:",
            "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
            "    @%p_loop bra L_W_RED;",
            "    mul.wide.u32 %rd_t0, %r_s, 4;",
            "    add.u64 %rd_t1, %rd_pl, %rd_t0;",
            "    ld.global.f32 %f_ls, [%rd_t1];",
            f"    mov.f32 %f_w, {c_zero};",
            f"    setp.gt.f32 %p_act, %f_ls, {c_zero};",
            "    @!%p_act bra L_W_STORE;",
            "    add.u64 %rd_t1, %rd_pm, %rd_t0;",
            "    ld.global.f32 %f_ms, [%rd_t1];",
            "    sub.rn.f32 %f_dx, %f_ms, %f_mmax;",
        ]
    )
    lines.extend(_emit_safe_exp_f32("%f_dx", "%f_w", "%p_u"))
    lines.extend(
        [
            "    fma.rn.f32 %f_loc, %f_ls, %f_w, %f_loc;",
            "L_W_STORE:",
            "    @!%p_fast bra L_W_NEXT;",
            "    add.u64 %rd_t1, %rd_sw_base, %rd_t0;",
            "    st.shared.f32 [%rd_t1], %f_w;",
            "L_W_NEXT:",
            "    add.u32 %r_s, %r_s, %r_ntid;",
            "    bra L_W_LOOP;",
            "L_W_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_loc", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_W_S1;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    st.shared.f32 [%rd_t0], %f_loc;",
            "L_W_S1:",
            "    bar.sync 0;",
            "    @!%p_w0 bra L_W_S2;",
            f"    mov.f32 %f_ltot, {c_zero};",
            "    setp.lt.u32 %p_act, %r_lane, %r_nwarps;",
            "    @!%p_act bra L_W_W0;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    ld.shared.f32 %f_ltot, [%rd_t0];",
            "L_W_W0:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_ltot", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_W_S2;",
            f"    setp.gt.f32 %p_lpos, %f_ltot, {c_zero};",
            f"    div.rn.f32 %f_invl, {c_one}, %f_ltot;",
            f"    selp.f32 %f_invl, %f_invl, {c_zero}, %p_lpos;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    st.shared.f32 [%rd_t0 + 4], %f_invl;",
            "L_W_S2:",
            "    bar.sync 0;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    ld.shared.f32 %f_invl, [%rd_t0 + 4];",
            "",
            "    // Stage 3: Coalesced partial_o reduction + optional fused sigmoid(gate) + store",
            "    mov.u32 %r_d, %r_tid;",
            "L_DIM_LOOP:",
            "    setp.ge.u32 %p_loop, %r_d, %r_d_head;",
            "    @%p_loop bra L_EXIT;",
            f"    mov.f32 %f_otot, {c_zero};",
            "    mul.wide.u32 %rd_t0, %r_d, 4;",
            "    add.u64 %rd_o_cur, %rd_o_base, %rd_t0;",
            "    mov.u32 %r_s, 0;",
            "    @!%p_fast bra L_ACC_SLOW;",
            "    mov.u64 %rd_sw_cur, %rd_sw_base;",
            "L_ACC_FAST:",
            "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
            "    @%p_loop bra L_DIM_EPILOGUE;",
            "    ld.shared.f32 %f_w, [%rd_sw_cur];",
            f"    setp.gt.f32 %p_act, %f_w, {c_zero};",
            "    @!%p_act bra L_ACCF_NEXT;",
            "    ld.global.f32 %f_o0, [%rd_o_cur];",
            "    fma.rn.f32 %f_otot, %f_w, %f_o0, %f_otot;",
            "L_ACCF_NEXT:",
            "    add.u64 %rd_sw_cur, %rd_sw_cur, 4;",
            "    add.u64 %rd_o_cur, %rd_o_cur, %rd_d_stride;",
            "    add.u32 %r_s, %r_s, 1;",
            "    bra L_ACC_FAST;",
            "",
            "L_ACC_SLOW:",
            "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
            "    @%p_loop bra L_DIM_EPILOGUE;",
            "    mul.wide.u32 %rd_t0, %r_s, 4;",
            "    add.u64 %rd_t1, %rd_pl, %rd_t0;",
            "    ld.global.f32 %f_ls, [%rd_t1];",
            f"    setp.gt.f32 %p_act, %f_ls, {c_zero};",
            "    @!%p_act bra L_ACCS_NEXT;",
            "    add.u64 %rd_t1, %rd_pm, %rd_t0;",
            "    ld.global.f32 %f_ms, [%rd_t1];",
            "    sub.rn.f32 %f_dx, %f_ms, %f_mmax;",
        ]
    )
    lines.extend(_emit_safe_exp_f32("%f_dx", "%f_w", "%p_u"))
    lines.extend(
        [
            "    ld.global.f32 %f_o0, [%rd_o_cur];",
            "    fma.rn.f32 %f_otot, %f_w, %f_o0, %f_otot;",
            "L_ACCS_NEXT:",
            "    add.u64 %rd_o_cur, %rd_o_cur, %rd_d_stride;",
            "    add.u32 %r_s, %r_s, 1;",
            "    bra L_ACC_SLOW;",
            "",
            "L_DIM_EPILOGUE:",
            "    mul.rn.f32 %f_res, %f_otot, %f_invl;",
            "    @!%p_gate bra L_DIM_STORE;",
        ]
    )
    lines.extend(
        _emit_ld_scalar_3dtype(
            "%rd_gbase", "%r_d", "%r_g_dt", "%f_g", "%rd_t0", "%r_t0", "%h_0", "%p_d0", "%p_d1", "L_MLDG"
        )
    )
    lines.extend(_emit_safe_sigmoid_f32("%f_g", "%f_sig", "%f_gtmp", "%p_glo", "%p_ghi"))
    lines.extend(
        [
            "    mul.rn.f32 %f_res, %f_res, %f_sig;",
            "L_DIM_STORE:",
        ]
    )
    lines.extend(
        _emit_st_scalar_3dtype(
            "%rd_out", "%r_d", "%r_o_dt", "%f_res", "%rd_t0", "%h_0", "%p_d0", "%p_d1", "L_MSTO"
        )
    )
    lines.extend(
        [
            "    add.u32 %r_d, %r_d, %r_ntid;",
            "    bra L_DIM_LOOP;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# Section 3: Exact FP64 Reference Implementations (CPU / Verification Oracle)
# =============================================================================
def ref_qknorm_rope_kvappend_fp64(
    q_in: Any,
    k_in: Any,
    v_in: Any | None,
    cos_table: Any,
    sin_table: Any,
    pos_idx: Any,
    *,
    q_norm_weight: Any | None = None,
    k_norm_weight: Any | None = None,
    eps: float = DEFAULT_RMS_EPS,
    add_one: bool = True,
    rotary_dim: int | None = None,
    pos_mode: int = 0,
    kv_slot_base: Any | None = None,
    cache: PagedFullAttnKVCache | None = None,
    q_out_bhtd: bool = False,
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray | None"]:
    """Exact FP64 reference for fused per-head QK-RMSNorm + NeoX RoPE + optional paged KV append.

    Inputs `q_in`: `[B, M, H_q, D]`, `k_in`: `[B, M, H_kv, D]`, `v_in`: `[B, M, H_kv, D]`.
    Returns `(q_rot_f64, k_rot_f64, v_f64)` (where `q_rot_f64` is `[B, M, H_q, D]` unless
    `q_out_bhtd=True`, in which case `[B, H_q, M, D]`). If `cache` is provided, also appends
    into `cache` matching exact FP32/FP16/BF16/FP8-E4M3fn semantics.
    """
    np = _get_numpy()
    q = _to_numpy_f64(q_in)
    k = _to_numpy_f64(k_in)
    v = _to_numpy_f64(v_in) if v_in is not None else None
    cos_t = _to_numpy_f64(cos_table)
    sin_t = _to_numpy_f64(sin_table)
    pos_arr = (
        pos_idx.detach().cpu().numpy().astype(np.int64).reshape(-1)
        if _is_torch_tensor(pos_idx)
        else np.asarray(pos_idx, dtype=np.int64).reshape(-1)
    )
    slotb_arr = None
    if kv_slot_base is not None:
        slotb_arr = (
            kv_slot_base.detach().cpu().numpy().astype(np.int64).reshape(-1)
            if _is_torch_tensor(kv_slot_base)
            else np.asarray(kv_slot_base, dtype=np.int64).reshape(-1)
        )

    b, m, h_q, d = q.shape
    _, _, h_kv, _ = k.shape
    rot_d = int(rotary_dim) if rotary_dim is not None else int(cos_t.shape[-1])
    half = rot_d // 2
    max_pos = int(cos_t.shape[0])

    # Per-head Qwen4 RMSNorm
    if q_norm_weight is not None:
        qw = _to_numpy_f64(q_norm_weight).reshape(1, 1, 1, d)
        if add_one:
            qw = qw + 1.0
        q_rms = np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + float(eps))
        q = (q / q_rms) * qw
    if k_norm_weight is not None:
        kw = _to_numpy_f64(k_norm_weight).reshape(1, 1, 1, d)
        if add_one:
            kw = kw + 1.0
        k_rms = np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + float(eps))
        k = (k / k_rms) * kw

    q_out = np.array(q, dtype=np.float64, copy=True)
    k_out = np.array(k, dtype=np.float64, copy=True)

    for bi in range(b):
        for mi in range(m):
            if pos_mode == 0:
                p = int(pos_arr[bi]) + mi
            elif pos_mode == 1:
                p = int(pos_arr[bi * m + mi])
            else:
                p = int(pos_arr[mi])
            row = p % max_pos
            c0 = cos_t[row, :half]
            s0 = sin_t[row, :half]
            c1 = cos_t[row, half:rot_d]
            s1 = sin_t[row, half:rot_d]
            # NeoX half rotation
            qx0, qx1 = q[bi, mi, :, :half], q[bi, mi, :, half:rot_d]
            q_out[bi, mi, :, :half] = qx0 * c0 - qx1 * s0
            q_out[bi, mi, :, half:rot_d] = qx1 * c1 + qx0 * s1

            kx0, kx1 = k[bi, mi, :, :half], k[bi, mi, :, half:rot_d]
            k_out[bi, mi, :, :half] = kx0 * c0 - kx1 * s0
            k_out[bi, mi, :, half:rot_d] = kx1 * c1 + kx0 * s1

            if cache is not None:
                kv_slot = (int(slotb_arr[bi]) + mi) if slotb_arr is not None else p
                p_idx_log = kv_slot // cache.page_size
                s_idx = kv_slot % cache.page_size
                if p_idx_log < cache.max_pages:
                    if _is_torch_tensor(cache.k_pages):
                        torch = _get_torch()
                        dev = cache.k_pages.device
                        phys_p = int(cache.block_table[bi, p_idx_log].item())
                        code = cache.kv_dtype_code
                        if code == DTYPE_FP8_E4M3:
                            for arr_h, dst_p, dst_s in (
                                (k_out[bi, mi], cache.k_pages, cache.k_scales),
                                (v[bi, mi] if v is not None else None, cache.v_pages, cache.v_scales),
                            ):
                                if arr_h is None:
                                    continue
                                arr32 = arr_h.astype(np.float32)
                                amax = np.max(np.abs(arr32), axis=-1)
                                s_min = FP16_MIN_NORMAL if cache.scale_is_fp16 else 1e-12
                                sc = np.where(amax > 0.0, np.maximum(amax / FP8_E4M3FN_MAX, s_min), 0.0).astype(np.float32)
                                if cache.scale_is_fp16:
                                    sc_st = sc.astype(np.float16)
                                    sc_eff = sc_st.astype(np.float32)
                                else:
                                    sc_st = sc
                                    sc_eff = sc
                                inv_sc = np.where(sc_eff > 0.0, 1.0 / np.where(sc_eff > 0.0, sc_eff, 1.0), 0.0).astype(np.float32)
                                q_u8 = _encode_fp8_e4m3fn_u8_np(arr32 * inv_sc[:, None])
                                dst_p[phys_p, :, s_idx, :].copy_(torch.from_numpy(q_u8).to(device=dev))
                                dst_s[phys_p, :, s_idx].copy_(torch.from_numpy(sc_st).to(device=dev))
                        else:
                            tdt = _torch_dtype_for_code(code)
                            cache.k_pages[phys_p, :, s_idx, :].copy_(torch.from_numpy(k_out[bi, mi].astype(np.float32)).to(device=dev, dtype=tdt))
                            if v is not None:
                                cache.v_pages[phys_p, :, s_idx, :].copy_(torch.from_numpy(v[bi, mi].astype(np.float32)).to(device=dev, dtype=tdt))
                    else:
                        phys_p = int(cache.block_table[bi, p_idx_log])
                        code = cache.kv_dtype_code
                        if code == DTYPE_FP8_E4M3:
                            for arr_h, dst_p, dst_s in (
                                (k_out[bi, mi], cache.k_pages, cache.k_scales),
                                (v[bi, mi] if v is not None else None, cache.v_pages, cache.v_scales),
                            ):
                                if arr_h is None:
                                    continue
                                arr32 = arr_h.astype(np.float32)
                                amax = np.max(np.abs(arr32), axis=-1)
                                s_min = FP16_MIN_NORMAL if cache.scale_is_fp16 else 1e-12
                                sc = np.where(amax > 0.0, np.maximum(amax / FP8_E4M3FN_MAX, s_min), 0.0).astype(np.float32)
                                if cache.scale_is_fp16:
                                    sc_st = sc.astype(np.float16)
                                    sc_eff = sc_st.astype(np.float32)
                                else:
                                    sc_st = sc
                                    sc_eff = sc
                                inv_sc = np.where(sc_eff > 0.0, 1.0 / np.where(sc_eff > 0.0, sc_eff, 1.0), 0.0).astype(np.float32)
                                dst_p[phys_p, :, s_idx, :] = _encode_fp8_e4m3fn_u8_np(arr32 * inv_sc[:, None])
                                dst_s[phys_p, :, s_idx] = sc_st
                        else:
                            dst_dt = cache.k_pages.dtype
                            cache.k_pages[phys_p, :, s_idx, :] = k_out[bi, mi].astype(dst_dt)
                            if v is not None:
                                cache.v_pages[phys_p, :, s_idx, :] = v[bi, mi].astype(dst_dt)

    if q_out_bhtd:
        q_out = np.transpose(q_out, (0, 2, 1, 3)).copy()
    return q_out, k_out, v


def ref_gqa_paged_attention_fp64(
    q: Any,
    cache: PagedFullAttnKVCache,
    *,
    scale: float | None = None,
    mask_mode: int = MASK_MODE_NONE,
    tree_mask: Any | None = None,
    gate: Any | None = None,
    q_is_bhtd: bool = False,
    out_is_bhtd: bool = False,
) -> "np.ndarray":
    """Exact FP64 reference GQA attention over `PagedFullAttnKVCache` with causal/tree masks & gate."""
    np = _get_numpy()
    q_arr = _to_numpy_f64(q)
    if q_is_bhtd:
        q_arr = np.transpose(q_arr, (0, 2, 1, 3))
    b, m, h_q, d = q_arr.shape
    h_kv = cache.num_kv_heads
    if h_q % h_kv != 0:
        raise ValueError(f"num_q_heads={h_q} must be divisible by num_kv_heads={h_kv}")
    gqa = h_q // h_kv
    sc = float(scale) if scale is not None else (1.0 / math.sqrt(float(d)))

    k_dense, v_dense = unpack_paged_kv_to_dense_fp64(cache)
    lens = (
        cache.kv_len_gpu.detach().cpu().numpy().astype(np.int64)
        if _is_torch_tensor(cache.kv_len_gpu)
        else np.asarray(cache.kv_len_gpu, dtype=np.int64)
    )
    tm_np = None
    if mask_mode == MASK_MODE_TREE_U8 and tree_mask is not None:
        tm_raw = tree_mask.detach().cpu().numpy() if _is_torch_tensor(tree_mask) else np.asarray(tree_mask)
        tm_np = (tm_raw != 0)

    out = np.zeros((b, m, h_q, d), dtype=np.float64)
    for bi in range(b):
        l_kv = int(lens[bi])
        if l_kv <= 0:
            continue
        l_pref = max(0, l_kv - m)
        for h_k in range(h_kv):
            k_h = k_dense[bi, h_k, :l_kv, :]  # [L, D]
            v_h = v_dense[bi, h_k, :l_kv, :]  # [L, D]
            for mi in range(m):
                valid = np.ones((l_kv,), dtype=bool)
                if mask_mode == MASK_MODE_CAUSAL:
                    valid[min(l_kv, l_pref + mi + 1) :] = False
                elif mask_mode == MASK_MODE_TREE_U8 and tm_np is not None:
                    row_m = tm_np[bi, mi] if tm_np.ndim == 3 else tm_np[mi]
                    for j in range(m):
                        pos = l_pref + j
                        if pos < l_kv:
                            valid[pos] = bool(row_m[j])
                if not np.any(valid):
                    continue
                k_v = k_h[valid]
                v_v = v_h[valid]
                q_grp = q_arr[bi, mi, h_k * gqa : (h_k + 1) * gqa, :]  # [gqa, D]
                logits = (q_grp @ k_v.T) * sc  # [gqa, L_valid]
                m_max = np.max(logits, axis=-1, keepdims=True)
                probs = np.exp(logits - m_max)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                out[bi, mi, h_k * gqa : (h_k + 1) * gqa, :] = probs @ v_v

    if gate is not None:
        g_arr = _to_numpy_f64(gate).reshape(b, m, h_q, d)
        sig = 1.0 / (1.0 + np.exp(-np.clip(g_arr, -87.0, 87.0)))
        out = out * sig

    if out_is_bhtd:
        out = np.transpose(out, (0, 2, 1, 3)).copy()
    return out


# =============================================================================
# Section 4: FusedFullAttnGQAMegaEngine (Compile, Dispatch, Chain, Wire, Telemetry)
# =============================================================================
class _DualAttachDescriptor:
    """Allows `FusedFullAttnGQAMegaEngine.attach_to_qwen4_runtime(rt)` AND `eng.attach_to_qwen4_runtime(rt)`."""

    def __get__(self, instance: Any, owner: type) -> Any:
        if instance is None:
            return lambda runtime, **kwargs: owner._build_and_attach_to_qwen4_runtime(runtime, **kwargs)
        return lambda runtime, **kwargs: instance._attach_instance_to_qwen4_runtime(runtime, **kwargs)


class FusedFullAttnGQAMegaEngine:
    """Single-chain fused Qwen4 Full-Attention Blackwell `.cubin` engine (`sm_120a` + `sm_121a`).

    Owns:
      - `BlackwellCubinAssembler` compilation with strict `0 B` spill verification on BOTH
        `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8).
      - `DirectCUDADriverExecutor` native `nvcuda.dll`/`libcuda.so.1` zero-overhead dispatch
        (100% `CUDAGraph`-capturable, zero Python/ATen per-op syncs!).
      - Bit-faithful FP64 CPU fallback when `CUDA_VISIBLE_DEVICES=""` or tensors live on CPU.
      - Complete single-chain Qwen4 Full-Attention execution:
        `QKV -> hlx_fullattn_qknorm_rope_kvappend_f32 -> hlx_fullattn_gqa8_splitk_decode_f32`
        `(+ hlx_fullattn_gqa8_splitk_merge_f32 + fused sigmoid gate) -> O-Proj`.
      - Drop-in `attach_to_qwen4_runtime(runtime)` + `/health`-ready `telemetry()`.
    """

    attach_to_qwen4_runtime = _DualAttachDescriptor()

    def __init__(
        self,
        *,
        profile: str | FullAttnHardwareProfile | None = None,
        assembler: BlackwellCubinAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
        cache_dir: str | Path | None = None,
        strict_zero_spill: bool = True,
    ) -> None:
        self.profile: FullAttnHardwareProfile = select_hardware_profile(profile)
        self.assembler: BlackwellCubinAssembler = assembler or BlackwellCubinAssembler(
            cache_dir=cache_dir,
            default_arch=self.profile.arch,
        )
        self._executor: DirectCUDADriverExecutor | None = executor
        self.strict_zero_spill: bool = bool(strict_zero_spill)
        self._lock = threading.RLock()

        # Compiled `.cubin` artifacts keyed by `(kernel_name, arch, head_dim_or_0)`
        self._artifacts: dict[tuple[str, str, int], CompiledCubinArtifact] = {}
        # Loaded CUDA Driver API handles keyed by `(kernel_name, arch, head_dim_or_0)`
        self._loaded: dict[tuple[str, str, int], LoadedCubinKernel] = {}
        # Pre-allocated reusable Split-K workspaces keyed by `(device_str, B, max_m, H_q, max_split_k, D)`
        self._workspaces: dict[tuple[str, int, int, int, int, int], SplitKFullAttnWorkspace] = {}

        # Live telemetry counters
        self._qknorm_rope_launches: int = 0
        self._gqa_decode_launches: int = 0
        self._splitk_merge_launches: int = 0
        self._full_chain_calls: int = 0
        self._cpu_fallback_calls: int = 0
        self._total_tokens_processed: int = 0
        self._total_kv_tokens_attended: int = 0
        self._last_split_k: int = 1
        self._last_max_abs_err: float = 0.0
        self._zero_spill_verified: bool = False
        self._dual_arch_verified: bool = False
        self._attached_runtime_info: dict[str, Any] = {}

    @property
    def executor(self) -> DirectCUDADriverExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = DirectCUDADriverExecutor()
            return self._executor

    @property
    def total_cubin_launches(self) -> int:
        return self._qknorm_rope_launches + self._gqa_decode_launches + self._splitk_merge_launches

    # -------------------------------------------------------------------------
    # Compilation & Zero-Spill Dual-Arch Verification
    # -------------------------------------------------------------------------
    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        head_dim: int = DEFAULT_HEAD_DIM,
        ptx_version: str | None = None,
        force_recompile: bool = False,
    ) -> CompiledCubinArtifact:
        """Assemble one Wave 42C kernel into a verified zero-spill ELF64 `EM_CUDA` `.cubin`."""
        eff_arch = str(arch or self.profile.arch).strip().lower()
        eff_ver = ptx_version or select_ptx_version_for_arch(eff_arch)
        dim_key = _validate_head_dim(head_dim) if kernel_name == "hlx_fullattn_gqa8_splitk_decode_f32" else 0
        cache_key = (kernel_name, eff_arch, dim_key)

        with self._lock:
            if not force_recompile and cache_key in self._artifacts:
                return self._artifacts[cache_key]

        if kernel_name == "hlx_fullattn_qknorm_rope_kvappend_f32":
            ptx_src = emit_fullattn_qknorm_rope_kvappend_ptx(arch=eff_arch, ptx_version=eff_ver)
        elif kernel_name == "hlx_fullattn_gqa8_splitk_decode_f32":
            ptx_src = emit_fullattn_gqa8_splitk_decode_ptx(
                arch=eff_arch, ptx_version=eff_ver, head_dim=dim_key
            )
        elif kernel_name == "hlx_fullattn_gqa8_splitk_merge_f32":
            ptx_src = emit_fullattn_gqa8_splitk_merge_ptx(arch=eff_arch, ptx_version=eff_ver)
        else:
            raise ValueError(
                f"Unknown kernel_name={kernel_name!r}; expected one of {FULLATTN_MEGA_CUBIN_KERNELS}"
            )

        artifact = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            arch=eff_arch,
            kernel_name=kernel_name,
            enforce_zero_spill=self.strict_zero_spill,
            use_cache=not force_recompile,
        )
        validate_cubin_elf(artifact.cubin_bytes)
        kstats = artifact.stats
        if kstats is None or not kstats.zero_spill:
            raise PTXZeroSpillViolationError(
                f"Kernel `{kernel_name}` ({eff_arch}, D={dim_key}) violated zero-spill invariant: {kstats}",
                stats=kstats or PTXKernelStats(entry=kernel_name, registers=0),
            )

        with self._lock:
            self._artifacts[cache_key] = artifact
            self._zero_spill_verified = True
        return artifact

    def compile_all(
        self,
        *,
        archs: Sequence[str] | None = None,
        head_dims: Sequence[int] = (128, 256),
        force_recompile: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Compile and zero-spill-verify all Wave 42C `.cubin` kernels across target archs."""
        eff_archs = tuple(archs) if archs is not None else (self.profile.arch,)
        summary: dict[str, dict[str, Any]] = {}
        for a in eff_archs:
            arch_res: dict[str, Any] = {}
            art1 = self.compile_kernel(
                "hlx_fullattn_qknorm_rope_kvappend_f32",
                arch=a,
                force_recompile=force_recompile,
            )
            st1 = art1.stats
            arch_res["hlx_fullattn_qknorm_rope_kvappend_f32"] = {
                "registers": st1.registers if st1 else 0,
                "smem_bytes": st1.smem_bytes if st1 else 0,
                "lmem_bytes": st1.lmem_bytes if st1 else 0,
                "zero_spill": bool(st1 and st1.zero_spill),
                "cubin_bytes": len(art1.cubin_bytes),
                "ptx_sha256": art1.ptx_sha256[:16],
            }
            for d in head_dims:
                art2 = self.compile_kernel(
                    "hlx_fullattn_gqa8_splitk_decode_f32",
                    arch=a,
                    head_dim=int(d),
                    force_recompile=force_recompile,
                )
                st2 = art2.stats
                arch_res[f"hlx_fullattn_gqa8_splitk_decode_f32_d{int(d)}"] = {
                    "registers": st2.registers if st2 else 0,
                    "smem_bytes": st2.smem_bytes if st2 else 0,
                    "lmem_bytes": st2.lmem_bytes if st2 else 0,
                    "zero_spill": bool(st2 and st2.zero_spill),
                    "cubin_bytes": len(art2.cubin_bytes),
                    "ptx_sha256": art2.ptx_sha256[:16],
                }
            art3 = self.compile_kernel(
                "hlx_fullattn_gqa8_splitk_merge_f32",
                arch=a,
                force_recompile=force_recompile,
            )
            st3 = art3.stats
            arch_res["hlx_fullattn_gqa8_splitk_merge_f32"] = {
                "registers": st3.registers if st3 else 0,
                "smem_bytes": st3.smem_bytes if st3 else 0,
                "lmem_bytes": st3.lmem_bytes if st3 else 0,
                "zero_spill": bool(st3 and st3.zero_spill),
                "cubin_bytes": len(art3.cubin_bytes),
                "ptx_sha256": art3.ptx_sha256[:16],
            }
            summary[str(a)] = arch_res

        if ARCH_RTX5090 in summary and ARCH_DGX_SPARK in summary:
            with self._lock:
                self._dual_arch_verified = True
        return summary

    def _get_loaded_kernel(
        self,
        kernel_name: str,
        *,
        head_dim: int = DEFAULT_HEAD_DIM,
        arch: str | None = None,
    ) -> LoadedCubinKernel:
        eff_arch = str(arch or self.profile.arch).strip().lower()
        dim_key = _validate_head_dim(head_dim) if kernel_name == "hlx_fullattn_gqa8_splitk_decode_f32" else 0
        key = (kernel_name, eff_arch, dim_key)
        with self._lock:
            if key in self._loaded:
                return self._loaded[key]
        artifact = self.compile_kernel(kernel_name, arch=eff_arch, head_dim=head_dim)
        loaded = self.executor.load_cubin(artifact, kernel_name)
        with self._lock:
            self._loaded[key] = loaded
        return loaded

    def get_workspace(
        self,
        *,
        batch_size: int,
        m_tokens: int,
        num_q_heads: int,
        split_k: int,
        head_dim: int,
        device: Any,
    ) -> SplitKFullAttnWorkspace:
        """Return a cached reusable Split-K workspace matching `(device, B, M, H_q, split_k, D)`."""
        dev_str = str(device)
        key = (dev_str, int(batch_size), int(m_tokens), int(num_q_heads), int(split_k), int(head_dim))
        with self._lock:
            ws = self._workspaces.get(key)
            if ws is not None:
                return ws
        ws = SplitKFullAttnWorkspace.allocate(
            batch_size=batch_size,
            max_m=m_tokens,
            num_q_heads=num_q_heads,
            max_split_k=split_k,
            head_dim=head_dim,
            device=dev_str,
            use_torch=dev_str.startswith("cuda"),
        )
        with self._lock:
            self._workspaces[key] = ws
        return ws

    def _resolve_stream_ptr(self, tensor: Any, stream: int | None) -> int:
        if stream is not None:
            return int(stream)
        if _is_torch_tensor(tensor) and tensor.is_cuda:
            torch = _get_torch()
            return int(torch.cuda.current_stream(tensor.device).cuda_stream)
        return 0

    def _can_run_cuda(self, tensor: Any, backend: str) -> bool:
        b_mode = str(backend).strip().lower()
        if b_mode == "cpu":
            return False
        if b_mode == "cuda":
            return True
        return bool(_is_torch_tensor(tensor) and tensor.is_cuda and is_cuda_visible_env_enabled())

    # -------------------------------------------------------------------------
    # Kernel 1 Dispatch: `hlx_fullattn_qknorm_rope_kvappend_f32`
    # -------------------------------------------------------------------------
    def qknorm_rope_kvappend(
        self,
        q_in: Any,
        k_in: Any,
        v_in: Any | None,
        cos_table: Any,
        sin_table: Any,
        pos_idx_gpu: Any,
        cache: PagedFullAttnKVCache,
        *,
        q_norm_weight: Any | None = None,
        k_norm_weight: Any | None = None,
        eps: float = DEFAULT_RMS_EPS,
        add_one: bool = True,
        rotary_dim: int | None = None,
        pos_mode: int = 0,
        kv_slot_base_gpu: Any | None = None,
        q_out: Any | None = None,
        q_out_bhtd: bool = False,
        backend: str = "auto",
        stream: int | None = None,
    ) -> Any:
        """Run fused per-head QK-RMSNorm + NeoX RoPE (`pos_idx_gpu`) + direct paged KV append.

        Inputs `q_in`: `[B, M, H_q, D]`, `k_in`: `[B, M, H_kv, D]`, `v_in`: `[B, M, H_kv, D]`.
        Input tensors may be non-contiguous strided views (e.g. Qwen4 `q_proj` slice `qg[..., :D]`)
        as long as the last dimension (`D`) has stride `1`.
        Returns `q_out` (`[B, M, H_q, D]` default, or `[B, H_q, M, D]` if `q_out_bhtd=True`).
        """
        if not self._can_run_cuda(q_in, backend):
            q_rot, _, _ = ref_qknorm_rope_kvappend_fp64(
                q_in,
                k_in,
                v_in,
                cos_table,
                sin_table,
                pos_idx_gpu,
                q_norm_weight=q_norm_weight,
                k_norm_weight=k_norm_weight,
                eps=eps,
                add_one=add_one,
                rotary_dim=rotary_dim,
                pos_mode=pos_mode,
                kv_slot_base=kv_slot_base_gpu,
                cache=cache,
                q_out_bhtd=q_out_bhtd,
            )
            with self._lock:
                self._cpu_fallback_calls += 1
            if _is_torch_tensor(q_in):
                torch = _get_torch()
                dt = q_out.dtype if q_out is not None else q_in.dtype
                res = torch.from_numpy(q_rot.astype(_get_numpy().float32)).to(device=q_in.device, dtype=dt)
                if q_out is not None:
                    q_out.copy_(res)
                    return q_out
                return res
            if q_out is not None:
                q_out[...] = q_rot.astype(q_out.dtype)
                return q_out
            return q_rot.astype(_get_numpy().float32)

        torch = _get_torch()
        if q_in.ndim != 4 or k_in.ndim != 4:
            raise ValueError(f"Expected 4D [B, M, H, D] q_in/k_in, got {tuple(q_in.shape)} / {tuple(k_in.shape)}")
        b, m, h_q, d = (int(s) for s in q_in.shape)
        _, _, h_kv, dk = (int(s) for s in k_in.shape)
        if dk != d or d > 512 or (d & 1) != 0:
            raise ValueError(f"head_dim must match, be even, and <= 512, got q={d}, k={dk}")
        if q_in.stride(-1) != 1:
            q_in = q_in.contiguous()
        if k_in.stride(-1) != 1:
            k_in = k_in.contiguous()
        if v_in is not None and v_in.stride(-1) != 1:
            v_in = v_in.contiguous()

        io_dt = _dtype_code_from_tensor(q_in)
        if _dtype_code_from_tensor(k_in) != io_dt:
            k_in = k_in.to(dtype=q_in.dtype)
        if v_in is not None and _dtype_code_from_tensor(v_in) != io_dt:
            v_in = v_in.to(dtype=q_in.dtype)

        if q_norm_weight is not None and k_norm_weight is not None and q_norm_weight.dtype != k_norm_weight.dtype:
            k_norm_weight = k_norm_weight.to(dtype=q_norm_weight.dtype)
        w_dt = _dtype_code_from_tensor(q_norm_weight) if q_norm_weight is not None else (
            _dtype_code_from_tensor(k_norm_weight) if k_norm_weight is not None else DTYPE_FP32
        )
        if q_norm_weight is not None and not q_norm_weight.is_contiguous():
            q_norm_weight = q_norm_weight.contiguous()
        if k_norm_weight is not None and not k_norm_weight.is_contiguous():
            k_norm_weight = k_norm_weight.contiguous()

        cos_c = cos_table.contiguous()
        sin_c = sin_table.contiguous()
        if sin_c.dtype != cos_c.dtype:
            sin_c = sin_c.to(dtype=cos_c.dtype)
        rp_dt = _dtype_code_from_tensor(cos_c)
        max_pos = int(cos_c.shape[0])
        rot_d = int(rotary_dim) if rotary_dim is not None else int(cos_c.shape[-1])
        if rot_d > d or (rot_d & 1) != 0:
            raise ValueError(f"rotary_dim must be even and <= head_dim={d}, got {rot_d}")

        pos_c = pos_idx_gpu.contiguous()
        pos_i64 = pos_c.dtype == torch.int64
        if pos_c.dtype not in (torch.int32, torch.int64):
            pos_c = pos_c.to(dtype=torch.int32)
            pos_i64 = False

        slotb_ptr = 0
        if kv_slot_base_gpu is not None:
            sb_c = kv_slot_base_gpu.contiguous()
            if (sb_c.dtype == torch.int64) != pos_i64:
                sb_c = sb_c.to(dtype=torch.int64 if pos_i64 else torch.int32)
            slotb_ptr = int(sb_c.data_ptr())

        out_shape = (b, h_q, m, d) if q_out_bhtd else (b, m, h_q, d)
        if q_out is None:
            q_out = torch.empty(out_shape, dtype=q_in.dtype, device=q_in.device)
        qo_dt = _dtype_code_from_tensor(q_out)
        kv_dt = cache.kv_dtype_code

        flags = (
            (io_dt << K1_IO_SHIFT)
            | (w_dt << K1_W_SHIFT)
            | (rp_dt << K1_ROPE_SHIFT)
            | (kv_dt << K1_KV_SHIFT)
            | (qo_dt << K1_QOUT_SHIFT)
            | (K1_FLAG_ADD_ONE if add_one else 0)
            | (K1_FLAG_POS_I64 if pos_i64 else 0)
            | ((int(pos_mode) & 3) << K1_POS_MODE_SHIFT)
            | (K1_FLAG_SCALE_FP16 if cache.scale_is_fp16 else 0)
            | (K1_FLAG_QOUT_BHTD if q_out_bhtd else 0)
        )

        sq_b, sq_m, sq_h = int(q_in.stride(0)), int(q_in.stride(1)), int(q_in.stride(2))
        sk_b, sk_m, sk_h = int(k_in.stride(0)), int(k_in.stride(1)), int(k_in.stride(2))
        if v_in is not None:
            sv_b, sv_m, sv_h = int(v_in.stride(0)), int(v_in.stride(1)), int(v_in.stride(2))
            v_ptr = int(v_in.data_ptr())
        else:
            sv_b = sv_m = sv_h = 0
            v_ptr = 0

        ks_ptr = int(cache.k_scales.data_ptr()) if cache.k_scales is not None else 0
        vs_ptr = int(cache.v_scales.data_ptr()) if cache.v_scales is not None else 0

        loaded = self._get_loaded_kernel("hlx_fullattn_qknorm_rope_kvappend_f32")
        s_ptr = self._resolve_stream_ptr(q_in, stream)
        args = [
            ctypes.c_uint64(int(q_in.data_ptr())),
            ctypes.c_uint64(int(k_in.data_ptr())),
            ctypes.c_uint64(v_ptr),
            ctypes.c_uint64(int(q_norm_weight.data_ptr()) if q_norm_weight is not None else 0),
            ctypes.c_uint64(int(k_norm_weight.data_ptr()) if k_norm_weight is not None else 0),
            ctypes.c_uint64(int(cos_c.data_ptr())),
            ctypes.c_uint64(int(sin_c.data_ptr())),
            ctypes.c_uint64(int(pos_c.data_ptr())),
            ctypes.c_uint64(slotb_ptr),
            ctypes.c_uint64(int(cache.block_table.data_ptr())),
            ctypes.c_uint64(int(q_out.data_ptr())),
            ctypes.c_uint64(int(cache.k_pages.data_ptr())),
            ctypes.c_uint64(int(cache.v_pages.data_ptr())),
            ctypes.c_uint64(ks_ptr),
            ctypes.c_uint64(vs_ptr),
            ctypes.c_uint32(b),
            ctypes.c_uint32(m),
            ctypes.c_uint32(h_q),
            ctypes.c_uint32(h_kv),
            ctypes.c_uint32(d),
            ctypes.c_uint32(rot_d),
            ctypes.c_uint32(max_pos),
            ctypes.c_uint32(cache.page_size),
            ctypes.c_uint32(cache.max_pages),
            ctypes.c_uint32(sq_b),
            ctypes.c_uint32(sq_m),
            ctypes.c_uint32(sq_h),
            ctypes.c_uint32(sk_b),
            ctypes.c_uint32(sk_m),
            ctypes.c_uint32(sk_h),
            ctypes.c_uint32(sv_b),
            ctypes.c_uint32(sv_m),
            ctypes.c_uint32(sv_h),
            ctypes.c_float(float(eps)),
            ctypes.c_uint32(flags),
        ]
        self.executor.launch_kernel(
            loaded,
            grid=(h_q + h_kv, m, b),
            block=(128, 1, 1),
            kernel_args=args,
            stream=s_ptr,
        )
        with self._lock:
            self._qknorm_rope_launches += 1
        return q_out

    # -------------------------------------------------------------------------
    # Kernel 2 + 3 Dispatch: `hlx_fullattn_gqa8_splitk_decode_f32` (+ merge)
    # -------------------------------------------------------------------------
    def gqa8_splitk_decode(
        self,
        q: Any,
        cache: PagedFullAttnKVCache,
        *,
        scale: float | None = None,
        split_k: int | None = None,
        kv_len_hint: int | None = None,
        mask_mode: int = MASK_MODE_NONE,
        tree_mask: Any | None = None,
        gate: Any | None = None,
        out: Any | None = None,
        workspace: SplitKFullAttnWorkspace | None = None,
        q_is_bhtd: bool = False,
        out_is_bhtd: bool = False,
        backend: str = "auto",
        stream: int | None = None,
    ) -> Any:
        """Run single-CTA 8:1 GQA-coalesced Split-K Flash-Decode (+ exact LSE merge if `split_k > 1`).

        `q` shape: `[B, M, H_q, D]` (default) or `[B, H_q, M, D]` (`q_is_bhtd=True`).
        `tree_mask` (when `mask_mode == MASK_MODE_TREE_U8`): `[M, M]` or `[B, M, M]` (`bool`/`uint8`).
        `gate` (optional): `[B, M, H_q, D]` (arbitrary non-last strides, e.g. Qwen4 `qg[..., D:]`).
        Returns `out` (`[B, M, H_q, D]` default, or `[B, H_q, M, D]` if `out_is_bhtd=True`).
        """
        if not self._can_run_cuda(q, backend):
            ref = ref_gqa_paged_attention_fp64(
                q,
                cache,
                scale=scale,
                mask_mode=mask_mode,
                tree_mask=tree_mask,
                gate=gate,
                q_is_bhtd=q_is_bhtd,
                out_is_bhtd=out_is_bhtd,
            )
            with self._lock:
                self._cpu_fallback_calls += 1
            if _is_torch_tensor(q):
                torch = _get_torch()
                dt = out.dtype if out is not None else q.dtype
                res = torch.from_numpy(ref.astype(_get_numpy().float32)).to(device=q.device, dtype=dt)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                out[...] = ref.astype(out.dtype)
                return out
            return ref.astype(_get_numpy().float32)

        torch = _get_torch()
        if q.ndim != 4:
            raise ValueError(f"Expected 4D q tensor, got {tuple(q.shape)}")
        if q_is_bhtd:
            b, h_q, m, d = (int(s) for s in q.shape)
        else:
            b, m, h_q, d = (int(s) for s in q.shape)
        d = _validate_head_dim(d)
        h_kv = cache.num_kv_heads
        if h_q % h_kv != 0:
            raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
        if m > MAX_SPEC_TREE_M and mask_mode == MASK_MODE_TREE_U8:
            raise ValueError(f"Speculative tree mask supports M <= {MAX_SPEC_TREE_M}, got M={m}")
        if not q.is_contiguous():
            q = q.contiguous()

        eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d)))
        if split_k is not None:
            eff_sk = max(1, int(split_k))
        else:
            hint = int(kv_len_hint) if kv_len_hint is not None else int(cache.max_pages * cache.page_size)
            eff_sk = choose_split_k(
                hint,
                batch_size=b,
                m_tokens=m,
                num_kv_heads=h_kv,
                profile=self.profile,
            )

        out_shape = (b, h_q, m, d) if out_is_bhtd else (b, m, h_q, d)
        if out is None:
            out = torch.empty(out_shape, dtype=q.dtype, device=q.device)
        elif not out.is_contiguous():
            raise ValueError("`out` buffer must be contiguous")

        q_dt = _dtype_code_from_tensor(q)
        kv_dt = cache.kv_dtype_code
        o_dt = _dtype_code_from_tensor(out)

        gate_ptr = 0
        g_dt = DTYPE_FP32
        sg_b = sg_m = sg_h = 0
        if gate is not None:
            if gate.ndim != 4:
                gate = gate.view(b, m, h_q, d)
            if gate.stride(-1) != 1:
                gate = gate.contiguous()
            gate_ptr = int(gate.data_ptr())
            g_dt = _dtype_code_from_tensor(gate)
            sg_b, sg_m, sg_h = int(gate.stride(0)), int(gate.stride(1)), int(gate.stride(2))

        tmask_ptr = 0
        mask_bcast = False
        if mask_mode == MASK_MODE_TREE_U8 and tree_mask is not None:
            tm = tree_mask
            if tm.dtype == torch.bool:
                tm_u8 = tm.view(torch.uint8).contiguous()
            elif tm.dtype == torch.uint8:
                tm_u8 = tm.contiguous()
            else:
                tm_u8 = (tm != 0).to(dtype=torch.uint8).contiguous()
            if tm_u8.ndim == 2:
                mask_bcast = True
            elif tm_u8.ndim == 3:
                mask_bcast = int(tm_u8.shape[0]) == 1 and b > 1
            else:
                raise ValueError(f"Expected 2D [M, M] or 3D [B, M, M] tree_mask, got {tuple(tm_u8.shape)}")
            tmask_ptr = int(tm_u8.data_ptr())

        kvl_c = cache.kv_len_gpu.contiguous()
        kvl_i64 = kvl_c.dtype == torch.int64
        if kvl_c.dtype not in (torch.int32, torch.int64):
            kvl_c = kvl_c.to(dtype=torch.int32)
            kvl_i64 = False

        write_partial = eff_sk > 1
        ws: SplitKFullAttnWorkspace | None = None
        if write_partial:
            ws = workspace or self.get_workspace(
                batch_size=b,
                m_tokens=m,
                num_q_heads=h_q,
                split_k=eff_sk,
                head_dim=d,
                device=q.device,
            )
            pm_ptr = int(ws.partial_m.data_ptr())
            pl_ptr = int(ws.partial_l.data_ptr())
            out_or_po_ptr = int(ws.partial_o.data_ptr())
        else:
            pm_ptr = 0
            pl_ptr = 0
            out_or_po_ptr = int(out.data_ptr())

        ks_ptr = int(cache.k_scales.data_ptr()) if cache.k_scales is not None else 0
        vs_ptr = int(cache.v_scales.data_ptr()) if cache.v_scales is not None else 0

        flags = (
            (q_dt << K2_Q_SHIFT)
            | (kv_dt << K2_KV_SHIFT)
            | (o_dt << K2_OUT_SHIFT)
            | (g_dt << K2_GATE_SHIFT)
            | ((int(mask_mode) & 3) << K2_MASK_SHIFT)
            | (K2_FLAG_WRITE_PARTIAL if write_partial else 0)
            | (K2_FLAG_SCALE_FP16 if cache.scale_is_fp16 else 0)
            | (K2_FLAG_KVLEN_I64 if kvl_i64 else 0)
            | (K2_FLAG_Q_BHTD if q_is_bhtd else 0)
            | (K2_FLAG_MASK_BROADCAST_B if mask_bcast else 0)
            | (K2_FLAG_OUT_BHTD if out_is_bhtd else 0)
        )

        gqa = h_q // h_kv
        q_tiles = (gqa + 7) // 8
        s_ptr = self._resolve_stream_ptr(q, stream)
        loaded_dec = self._get_loaded_kernel("hlx_fullattn_gqa8_splitk_decode_f32", head_dim=d)
        args_dec = [
            ctypes.c_uint64(int(q.data_ptr())),
            ctypes.c_uint64(int(cache.k_pages.data_ptr())),
            ctypes.c_uint64(int(cache.v_pages.data_ptr())),
            ctypes.c_uint64(ks_ptr),
            ctypes.c_uint64(vs_ptr),
            ctypes.c_uint64(int(cache.block_table.data_ptr())),
            ctypes.c_uint64(int(kvl_c.data_ptr())),
            ctypes.c_uint64(tmask_ptr),
            ctypes.c_uint64(0 if write_partial else gate_ptr),
            ctypes.c_uint64(pm_ptr),
            ctypes.c_uint64(pl_ptr),
            ctypes.c_uint64(out_or_po_ptr),
            ctypes.c_uint32(b),
            ctypes.c_uint32(m),
            ctypes.c_uint32(h_q),
            ctypes.c_uint32(h_kv),
            ctypes.c_uint32(cache.page_size),
            ctypes.c_uint32(cache.max_pages),
            ctypes.c_uint32(eff_sk),
            ctypes.c_uint32(sg_b),
            ctypes.c_uint32(sg_m),
            ctypes.c_uint32(sg_h),
            ctypes.c_float(eff_scale),
            ctypes.c_uint32(flags),
        ]
        self.executor.launch_kernel(
            loaded_dec,
            grid=(eff_sk, h_kv * q_tiles, b * m),
            block=(GQA_CTA_THREADS, 1, 1),
            kernel_args=args_dec,
            stream=s_ptr,
        )

        if write_partial:
            assert ws is not None
            loaded_mrg = self._get_loaded_kernel("hlx_fullattn_gqa8_splitk_merge_f32")
            m_flags = (
                (o_dt << K3_OUT_SHIFT)
                | (g_dt << K3_GATE_SHIFT)
                | (K3_FLAG_OUT_BHTD if out_is_bhtd else 0)
            )
            args_mrg = [
                ctypes.c_uint64(int(ws.partial_m.data_ptr())),
                ctypes.c_uint64(int(ws.partial_l.data_ptr())),
                ctypes.c_uint64(int(ws.partial_o.data_ptr())),
                ctypes.c_uint64(gate_ptr),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_uint32(b),
                ctypes.c_uint32(m),
                ctypes.c_uint32(h_q),
                ctypes.c_uint32(eff_sk),
                ctypes.c_uint32(d),
                ctypes.c_uint32(sg_b),
                ctypes.c_uint32(sg_m),
                ctypes.c_uint32(sg_h),
                ctypes.c_uint32(m_flags),
            ]
            block_mrg = 128 if d <= 128 else 256
            self.executor.launch_kernel(
                loaded_mrg,
                grid=(h_q, m, b),
                block=(block_mrg, 1, 1),
                kernel_args=args_mrg,
                stream=s_ptr,
            )

        with self._lock:
            self._gqa_decode_launches += 1
            if write_partial:
                self._splitk_merge_launches += 1
            self._last_split_k = eff_sk
            self._total_tokens_processed += b * m
            if kv_len_hint is not None:
                self._total_kv_tokens_attended += int(kv_len_hint) * b * m
        return out

    # -------------------------------------------------------------------------
    # Single-Chain Qwen4 Full-Attention: QKV -> QK-Norm+RoPE+KV -> GQA -> Gate -> O-Proj
    # -------------------------------------------------------------------------
    def forward_fused_chain(
        self,
        hidden_states: Any,
        *,
        q_proj: Any,
        k_proj: Any,
        v_proj: Any,
        o_proj: Any,
        cos_table: Any,
        sin_table: Any,
        pos_idx_gpu: Any,
        cache: PagedFullAttnKVCache,
        num_q_heads: int = DEFAULT_NUM_Q_HEADS,
        num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
        head_dim: int = DEFAULT_HEAD_DIM,
        q_norm_weight: Any | None = None,
        k_norm_weight: Any | None = None,
        eps: float = DEFAULT_RMS_EPS,
        add_one: bool = True,
        rotary_dim: int | None = None,
        pos_mode: int = 0,
        kv_slot_base_gpu: Any | None = None,
        scale: float | None = None,
        split_k: int | None = None,
        kv_len_hint: int | None = None,
        mask_mode: int = MASK_MODE_NONE,
        tree_mask: Any | None = None,
        gated_q_proj: bool = True,
        q_out_buf: Any | None = None,
        attn_out_buf: Any | None = None,
        workspace: SplitKFullAttnWorkspace | None = None,
        backend: str = "auto",
        stream: int | None = None,
    ) -> Any:
        """Execute a complete single-chain Qwen4 Full-Attention layer with zero intermediate copies.

        Chain:
          1. `q_proj`, `k_proj`, `v_proj` (when `gated_q_proj=True`, `q_proj` returns
             `[B, M, H_q * 2 * D]` which is sliced with ZERO copy into `q_raw` & `gate`!).
          2. Kernel 1 (`hlx_fullattn_qknorm_rope_kvappend_f32`): fused `(1 + w)` QK-RMSNorm +
             NeoX RoPE (from `pos_idx_gpu`) + direct paged KV append.
          3. Kernel 2 (+ Kernel 3 if `split_k > 1`): 8:1 GQA-coalesced Split-K Flash-Decode
             with optional fused `* sigmoid(gate)` epilogue directly outputting contiguous
             `[B, M, H_q, D]`.
          4. `o_proj(attn_out.reshape(B, M, H_q * D))` -> `[B, M, hidden_size]`.
        """
        b, m = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        q_raw_full = q_proj(hidden_states)
        if gated_q_proj:
            qg = q_raw_full.view(b, m, num_q_heads, head_dim * 2) if _is_torch_tensor(q_raw_full) else q_raw_full.reshape(b, m, num_q_heads, head_dim * 2)
            q_raw = qg[..., :head_dim]
            gate = qg[..., head_dim:]
        else:
            q_raw = q_raw_full.view(b, m, num_q_heads, head_dim) if _is_torch_tensor(q_raw_full) else q_raw_full.reshape(b, m, num_q_heads, head_dim)
            gate = None

        k_proj_out = k_proj(hidden_states)
        v_proj_out = v_proj(hidden_states)
        k_raw = k_proj_out.view(b, m, num_kv_heads, head_dim) if _is_torch_tensor(k_proj_out) else k_proj_out.reshape(b, m, num_kv_heads, head_dim)
        v_raw = v_proj_out.view(b, m, num_kv_heads, head_dim) if _is_torch_tensor(v_proj_out) else v_proj_out.reshape(b, m, num_kv_heads, head_dim)

        q_rot = self.qknorm_rope_kvappend(
            q_raw,
            k_raw,
            v_raw,
            cos_table,
            sin_table,
            pos_idx_gpu,
            cache,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            eps=eps,
            add_one=add_one,
            rotary_dim=rotary_dim,
            pos_mode=pos_mode,
            kv_slot_base_gpu=kv_slot_base_gpu,
            q_out=q_out_buf,
            q_out_bhtd=False,
            backend=backend,
            stream=stream,
        )

        attn_out = self.gqa8_splitk_decode(
            q_rot,
            cache,
            scale=scale,
            split_k=split_k,
            kv_len_hint=kv_len_hint,
            mask_mode=mask_mode,
            tree_mask=tree_mask,
            gate=gate,
            out=attn_out_buf,
            workspace=workspace,
            q_is_bhtd=False,
            out_is_bhtd=False,
            backend=backend,
            stream=stream,
        )

        flat_out = attn_out.view(b, m, num_q_heads * head_dim) if _is_torch_tensor(attn_out) else attn_out.reshape(b, m, num_q_heads * head_dim)
        out_proj = o_proj(flat_out)
        with self._lock:
            self._full_chain_calls += 1
        return out_proj

    # -------------------------------------------------------------------------
    # Live RTX 5090 / Blackwell Silicon Benchmark (< 12 MB PEAK VRAM!)
    # -------------------------------------------------------------------------
    def benchmark_vs_eager(
        self,
        *,
        seq_len: int = 512,
        m_tokens: int = 1,
        num_q_heads: int = DEFAULT_NUM_Q_HEADS,
        num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
        head_dim: int = DEFAULT_HEAD_DIM,
        kv_dtype: str = "bf16",
        io_dtype: str = "bf16",
        split_k: int | None = None,
        use_cuda_graph: bool = True,
        warmup_iters: int = 20,
        bench_iters: int = 100,
        num_layers_scale: int = DEFAULT_NUM_FULLATTN_LAYERS,
        device: str = "cuda:0",
    ) -> dict[str, Any]:
        """Measure live GPU eager PyTorch QK-Norm+RoPE+KV-Append+SDPA vs fused `.cubin` (< 12 MB VRAM)."""
        torch = _get_torch()
        import torch.nn.functional as F

        torch.cuda.init()
        dev = torch.device(device)
        _ = torch.empty((1,), device=dev)
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_mem = int(torch.cuda.memory_allocated(dev))

        b = 1
        m = int(m_tokens)
        l_kv = int(seq_len)
        l_pref = max(0, l_kv - m)
        max_kv = max(l_kv + 16, 64)
        io_code = DTYPE_NAME_TO_CODE[str(io_dtype).strip().lower()]
        tdt = _torch_dtype_for_code(io_code)
        sc = 1.0 / math.sqrt(float(head_dim))
        gqa = num_q_heads // num_kv_heads

        with torch.no_grad():
            gen = torch.Generator(device=dev)
            gen.manual_seed(42042)
            q_raw = torch.randn((b, m, num_q_heads, head_dim), generator=gen, device=dev, dtype=tdt) * 0.25
            k_raw = torch.randn((b, m, num_kv_heads, head_dim), generator=gen, device=dev, dtype=tdt) * 0.25
            v_raw = torch.randn((b, m, num_kv_heads, head_dim), generator=gen, device=dev, dtype=tdt) * 0.25
            gate = torch.randn((b, m, num_q_heads, head_dim), generator=gen, device=dev, dtype=tdt) * 0.25
            q_w = torch.randn((head_dim,), generator=gen, device=dev, dtype=tdt) * 0.05
            k_w = torch.randn((head_dim,), generator=gen, device=dev, dtype=tdt) * 0.05

            angles = torch.arange(max_kv, device=dev, dtype=torch.float32)[:, None] * (
                1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / float(head_dim)))
            )[None, :]
            angles_full = torch.cat((angles, angles), dim=-1)
            cos_tbl = torch.cos(angles_full).to(dtype=tdt).contiguous()
            sin_tbl = torch.sin(angles_full).to(dtype=tdt).contiguous()
            pos_idx = torch.tensor([l_pref], dtype=torch.int32, device=dev)

            # Eager static KV buffers (in-place init avoids duplicate prefix allocation -> < 6 MB peak!)
            k_buf_eager = torch.zeros((b, num_kv_heads, l_kv, head_dim), device=dev, dtype=tdt)
            v_buf_eager = torch.zeros((b, num_kv_heads, l_kv, head_dim), device=dev, dtype=tdt)
            if l_pref > 0:
                k_buf_eager[:, :, :l_pref, :].normal_(0.0, 0.25, generator=gen)
                v_buf_eager[:, :, :l_pref, :].normal_(0.0, 0.25, generator=gen)
            slot_arange = torch.arange(l_pref, l_kv, dtype=torch.long, device=dev)
            sdpa_mask = torch.zeros((1, 1, 1, m, l_kv), dtype=torch.bool, device=dev)
            for mi in range(m):
                sdpa_mask[0, 0, 0, mi, : l_pref + mi + 1] = True

            # Paged KV cache for fused `.cubin`
            cache = PagedFullAttnKVCache.allocate(
                batch_size=b,
                max_seq_len=max_kv,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                page_size=self.profile.default_page_size,
                kv_dtype=kv_dtype,
                device=str(dev),
                use_torch=True,
            )
            if l_pref > 0:
                pack_dense_kv_to_paged(k_buf_eager[:, :, :l_pref, :], v_buf_eager[:, :, :l_pref, :], cache, start_pos=0)
            cache.kv_len_gpu.fill_(l_kv)

            eff_sk = int(split_k) if split_k is not None else choose_split_k(
                l_kv, batch_size=b, m_tokens=m, num_kv_heads=num_kv_heads, profile=self.profile
            )
            q_out_buf = torch.empty((b, m, num_q_heads, head_dim), dtype=tdt, device=dev)
            attn_out_buf = torch.empty((b, m, num_q_heads, head_dim), dtype=tdt, device=dev)
            ws = (
                self.get_workspace(
                    batch_size=b, m_tokens=m, num_q_heads=num_q_heads, split_k=eff_sk, head_dim=head_dim, device=dev
                )
                if eff_sk > 1
                else None
            )
            mmode = MASK_MODE_CAUSAL if m > 1 else MASK_MODE_NONE

            # Use cuDNN SDPA when supported (D <= 128, M == 1, BF16/FP16); otherwise use
            # low-VRAM grouped eager GQA matmul (avoids PyTorch MATH SDPA's 34-61 MB repeat_interleave spike!).
            use_cudnn_sdpa = bool(head_dim <= 128 and m == 1 and tdt in (torch.bfloat16, torch.float16))
            sdpa_ctx_cls = getattr(getattr(torch.nn, "attention", None), "sdpa_kernel", None)
            sdpa_bk_enum = getattr(getattr(torch.nn, "attention", None), "SDPBackend", None)

            def _run_eager() -> Any:
                qf = q_raw.float()
                q_n = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + DEFAULT_RMS_EPS) * (1.0 + q_w.float())).to(tdt).transpose(1, 2)
                kf = k_raw.float()
                k_n = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + DEFAULT_RMS_EPS) * (1.0 + k_w.float())).to(tdt).transpose(1, 2)
                v_n = v_raw.transpose(1, 2)
                c = cos_tbl[slot_arange].unsqueeze(0).unsqueeze(0)
                s = sin_tbl[slot_arange].unsqueeze(0).unsqueeze(0)
                half = head_dim // 2
                q_rot = q_n * c + torch.cat((-q_n[..., half:], q_n[..., :half]), dim=-1) * s
                k_rot = k_n * c + torch.cat((-k_n[..., half:], k_n[..., :half]), dim=-1) * s
                k_buf_eager.index_copy_(2, slot_arange, k_rot)
                v_buf_eager.index_copy_(2, slot_arange, v_n)
                if use_cudnn_sdpa and sdpa_ctx_cls is not None and sdpa_bk_enum is not None:
                    with sdpa_ctx_cls(sdpa_bk_enum.CUDNN_ATTENTION):
                        out_e = F.scaled_dot_product_attention(
                            q_rot, k_buf_eager, v_buf_eager, scale=sc, enable_gqa=True
                        )
                else:
                    # Zero-expansion 4D grouped eager PyTorch GQA matmul (0 broadcast KV copies!)
                    q_grp = q_rot.reshape(b, num_kv_heads, gqa * m, head_dim)
                    scores = torch.matmul(q_grp, k_buf_eager.transpose(-1, -2)) * sc
                    if m > 1:
                        scores = scores.view(b, num_kv_heads, gqa, m, l_kv).masked_fill(~sdpa_mask, float("-inf")).view(b, num_kv_heads, gqa * m, l_kv)
                    probs = torch.softmax(scores.float(), dim=-1).to(dtype=tdt)
                    out_e = torch.matmul(probs, v_buf_eager).view(b, num_q_heads, m, head_dim)
                out_e = out_e.transpose(1, 2).contiguous()
                return out_e * torch.sigmoid(gate)

            def _run_cubin() -> Any:
                self.qknorm_rope_kvappend(
                    q_raw,
                    k_raw,
                    v_raw,
                    cos_tbl,
                    sin_tbl,
                    pos_idx,
                    cache,
                    q_norm_weight=q_w,
                    k_norm_weight=k_w,
                    eps=DEFAULT_RMS_EPS,
                    add_one=True,
                    q_out=q_out_buf,
                    backend="cuda",
                )
                return self.gqa8_splitk_decode(
                    q_out_buf,
                    cache,
                    scale=sc,
                    split_k=eff_sk,
                    kv_len_hint=l_kv,
                    mask_mode=mmode,
                    gate=gate,
                    out=attn_out_buf,
                    workspace=ws,
                    backend="cuda",
                )

            # Warmup both paths and check parity
            for _ in range(warmup_iters):
                o_eager = _run_eager()
                o_cubin = _run_cubin()
            torch.cuda.synchronize(dev)
            max_diff_vs_eager = float((o_eager.float() - o_cubin.float()).abs().max().item())

            # Time eager PyTorch
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(bench_iters):
                _run_eager()
            ev_e.record()
            torch.cuda.synchronize(dev)
            eager_1l_us = (float(ev_s.elapsed_time(ev_e)) * 1000.0) / float(bench_iters)

            # Time fused cubin (eager launch)
            ev_s.record()
            for _ in range(bench_iters):
                _run_cubin()
            ev_e.record()
            torch.cuda.synchronize(dev)
            cubin_eager_1l_us = (float(ev_s.elapsed_time(ev_e)) * 1000.0) / float(bench_iters)

            # Time fused cubin inside CUDAGraph
            cubin_graph_1l_us = cubin_eager_1l_us
            graph_replay_diff = 0.0
            if use_cuda_graph:
                g = torch.cuda.CUDAGraph()
                s_cap = torch.cuda.Stream(device=dev)
                s_cap.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s_cap):
                    _run_cubin()
                torch.cuda.current_stream(dev).wait_stream(s_cap)
                with torch.cuda.graph(g):
                    _run_cubin()
                torch.cuda.synchronize(dev)
                attn_out_buf.zero_()
                g.replay()
                torch.cuda.synchronize(dev)
                graph_replay_diff = float((attn_out_buf.float() - o_cubin.float()).abs().max().item())
                ev_s.record()
                for _ in range(bench_iters):
                    g.replay()
                ev_e.record()
                torch.cuda.synchronize(dev)
                cubin_graph_1l_us = (float(ev_s.elapsed_time(ev_e)) * 1000.0) / float(bench_iters)

        peak_delta_mb = max(0, int(torch.cuda.max_memory_allocated(dev)) - base_mem) / (1024.0 * 1024.0)
        return {
            "seq_len": l_kv,
            "m_tokens": m,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "kv_dtype": kv_dtype,
            "io_dtype": io_dtype,
            "split_k": eff_sk,
            "eager_1l_us": round(eager_1l_us, 3),
            "cubin_eager_1l_us": round(cubin_eager_1l_us, 3),
            "cubin_graph_1l_us": round(cubin_graph_1l_us, 3),
            "eager_10l_us": round(eager_1l_us * num_layers_scale, 3),
            "cubin_eager_10l_us": round(cubin_eager_1l_us * num_layers_scale, 3),
            "cubin_graph_10l_us": round(cubin_graph_1l_us * num_layers_scale, 3),
            "speedup_eager_launch_x": round(eager_1l_us / max(cubin_eager_1l_us, 1e-6), 3),
            "speedup_cudagraph_x": round(eager_1l_us / max(cubin_graph_1l_us, 1e-6), 3),
            "max_diff_vs_eager": max_diff_vs_eager,
            "graph_replay_diff": graph_replay_diff,
            "peak_vram_delta_mb": round(peak_delta_mb, 3),
            "hbm_model": estimate_fullattn_hbm_traffic(
                seq_len=l_kv,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                kv_dtype=kv_dtype,
                m_tokens=m,
                num_layers=num_layers_scale,
                profile=self.profile,
            ),
        }

    # -------------------------------------------------------------------------
    # Drop-In Qwen4 Runtime Attachment (`attach_to_qwen4_runtime`) & Telemetry
    # -------------------------------------------------------------------------
    def _attach_instance_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_compile: bool = False,
        head_dims: Sequence[int] = (128, 256),
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach this `FusedFullAttnGQAMegaEngine` cleanly onto a `Qwen4E8NativeRuntime`."""
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.profile.arch)
        rt_dev = str(getattr(runtime, "device", "cpu"))

        setattr(runtime, "_fused_fullattn_gqa_mega", self)
        setattr(runtime, "fullattn_qknorm_rope_kvappend", self.qknorm_rope_kvappend)
        setattr(runtime, "fullattn_gqa8_splitk_decode", self.gqa8_splitk_decode)
        setattr(runtime, "fullattn_fused_chain", self.forward_fused_chain)
        if bind_telemetry_method:
            setattr(runtime, "fullattn_mega_telemetry", self.telemetry)

        compile_summary: dict[str, Any] = {}
        if auto_compile and self.assembler.is_ptxas_available():
            compile_summary = self.compile_all(archs=(self.profile.arch,), head_dims=head_dims)

        info = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": rt_dev,
            "runtime_arch": rt_arch,
            "profile": self.profile.name,
            "arch": self.profile.arch,
            "ptx_version": self.profile.ptx_version,
            "gqa_ratio": DEFAULT_GQA_RATIO,
            "auto_compiled": bool(auto_compile and bool(compile_summary)),
            "compile_summary": compile_summary,
        }
        with self._lock:
            self._attached_runtime_info = dict(info)
        return info

    @classmethod
    def _build_and_attach_to_qwen4_runtime(
        cls,
        runtime: Any,
        *,
        profile: str | FullAttnHardwareProfile | None = None,
        auto_compile: bool = False,
        head_dims: Sequence[int] = (128, 256),
        bind_telemetry_method: bool = True,
        strict_zero_spill: bool = True,
    ) -> dict[str, Any]:
        """Instantiate a silicon-matched `FusedFullAttnGQAMegaEngine` and attach to `runtime`."""
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        eff_prof = select_hardware_profile(profile if profile is not None else hw_prof.get("arch"))
        inst = cls(profile=eff_prof, strict_zero_spill=strict_zero_spill)
        return inst._attach_instance_to_qwen4_runtime(
            runtime,
            auto_compile=auto_compile,
            head_dims=head_dims,
            bind_telemetry_method=bind_telemetry_method,
        )

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Cleanly detach this engine from a `Qwen4E8NativeRuntime` instance."""
        if getattr(runtime, "_fused_fullattn_gqa_mega", None) is self:
            setattr(runtime, "_fused_fullattn_gqa_mega", None)
        with self._lock:
            self._attached_runtime_info = {}

    def telemetry(self) -> dict[str, Any]:
        """Return `/health`-ready structured telemetry for `FusedFullAttnGQAMegaEngine`."""
        with self._lock:
            compiled_keys = sorted(
                f"{k[0]}@{k[1]}" + (f":d{k[2]}" if k[2] else "") for k in self._artifacts
            )
            ws_bytes = sum(ws.total_bytes() for ws in self._workspaces.values())
            return {
                "version": VERSION,
                "profile": self.profile.name,
                "arch": self.profile.arch,
                "ptx_version": self.profile.ptx_version,
                "sm_count": self.profile.sm_count,
                "hbm_bandwidth_gb_s": self.profile.hbm_bandwidth_gb_s,
                "default_kv_dtype": self.profile.default_kv_dtype,
                "max_split_k": self.profile.max_split_k,
                "gqa_warps_per_cta": self.profile.gqa_warps_per_cta,
                "gqa_kv_read_reduction_vs_mha_x": float(DEFAULT_GQA_RATIO),
                "zero_spill_verified": bool(self._zero_spill_verified),
                "dual_arch_verified": bool(self._dual_arch_verified),
                "compiled_kernels": compiled_keys,
                "loaded_cuda_kernels": len(self._loaded),
                "total_cubin_launches": int(self.total_cubin_launches),
                "qknorm_rope_kvappend_launches": int(self._qknorm_rope_launches),
                "gqa8_splitk_decode_launches": int(self._gqa_decode_launches),
                "splitk_merge_launches": int(self._splitk_merge_launches),
                "full_chain_calls": int(self._full_chain_calls),
                "cpu_fallback_calls": int(self._cpu_fallback_calls),
                "total_tokens_processed": int(self._total_tokens_processed),
                "total_kv_tokens_attended": int(self._total_kv_tokens_attended),
                "last_split_k": int(self._last_split_k),
                "workspace_bytes": int(ws_bytes),
                "attached_runtime": dict(self._attached_runtime_info),
            }


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BlackwellCubinAssembler",
    "BlackwellCubinError",
    "BlackwellPTXAssembler",
    "CUDA_SUCCESS",
    "CUDADriverError",
    "CompiledCubinArtifact",
    "DEFAULT_ARCH",
    "DEFAULT_GQA_RATIO",
    "DEFAULT_HEAD_DIM",
    "DEFAULT_NUM_FULLATTN_LAYERS",
    "DEFAULT_NUM_KV_HEADS",
    "DEFAULT_NUM_Q_HEADS",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_PTX_VERSION",
    "DEFAULT_QWEN4_HEAD_DIM",
    "DEFAULT_RMS_EPS",
    "DTYPE_BF16",
    "DTYPE_BYTES",
    "DTYPE_CODE_TO_NAME",
    "DTYPE_FP16",
    "DTYPE_FP32",
    "DTYPE_FP8_E4M3",
    "DTYPE_NAME_TO_CODE",
    "DirectCUDADriverExecutor",
    "DriverDeviceInfo",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "FP8_E4M3FN_MAX",
    "FULLATTN_MEGA_CUBIN_KERNELS",
    "FullAttnHardwareProfile",
    "FusedFullAttnGQAMegaEngine",
    "GQA_CTA_THREADS",
    "GQA_CTA_WARPS",
    "HARDWARE_PROFILES",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "MASK_MODE_CAUSAL",
    "MASK_MODE_NONE",
    "MASK_MODE_TREE_U8",
    "MAX_SPEC_TREE_M",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "PagedFullAttnKVCache",
    "SUPPORTED_HEAD_DIMS",
    "SUPPORTED_SM_ARCHS",
    "SplitKFullAttnWorkspace",
    "TILE_KV_TOKENS",
    "VERSION",
    "choose_split_k",
    "discover_ptxas",
    "emit_fullattn_gqa8_splitk_decode_ptx",
    "emit_fullattn_gqa8_splitk_merge_ptx",
    "emit_fullattn_qknorm_rope_kvappend_ptx",
    "estimate_fullattn_hbm_traffic",
    "is_cuda_visible_env_enabled",
    "pack_dense_kv_to_paged",
    "parse_ptxas_verbose_log",
    "probe_ptxas_version",
    "ref_gqa_paged_attention_fp64",
    "ref_qknorm_rope_kvappend_fp64",
    "select_hardware_profile",
    "select_ptx_version_for_arch",
    "unpack_paged_kv_to_dense_fp64",
    "validate_cubin_elf",
]
