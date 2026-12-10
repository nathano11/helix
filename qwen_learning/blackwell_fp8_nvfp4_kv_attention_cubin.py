"""Wave 39E: Real `ptxas`-Verified Blackwell Flash-Decode `.cubin` Directly Over
Packed FP8-E4M3 & NVFP4-E2M1 Paged KV Cache (Zero HBM Dequant Materialization).

Eliminates uncompressed BF16 KV cache bandwidth dominance on Qwen4's 10 Full-Attention
GQA layers (`H_q=16, H_kv=2, D=128/256`) at long context (`32K-1M+`) by reading packed
quantized KV pages straight into registers with `0 B` intermediate HBM dequantization
and exact FP32 online-softmax accumulation.

Composes cleanly with `qwen_learning/hlx_blackwell_cubin_engine.py`
(`BlackwellPTXAssembler`, `DirectCUDADriverExecutor`, `discover_ptxas`, SHA-256 disk
caching, and fail-closed `0 B` local-memory zero-spill enforcement):

  1. `hlx_flash_decode_fp8_kv_f32` (`sm_120a` PTX 8.7 + `sm_121a` PTX 8.8, `0 B` spill):
       - Paged GQA Split-KV online-softmax Flash-Decode (`B>=1`, `H_q`, `H_kv`,
         `D_head in {64, 128, 256}`, arbitrary `page_size` e.g. `16`/`64`, `block_table`,
         and GPU-resident `seq_len_gpu` -> 100% `CUDAGraph`-capturable!).
       - GQA-shared CTA layout (`warps_per_cta = min(H_q // H_kv, 8)` -> all 8 Q heads
         sharing a KV head execute on the same SM sharing L1 cache with `0 B` SMEM and
         `0` barriers!).
       - Reads packed `FP8 E4M3fn` K/V pages directly into registers using native
         Blackwell **`cvt.rn.f16x2.e4m3x2`** + per-block FP16 scales with 2-token ILP
         batched online softmax (`~2.0x` less KV HBM traffic, ZERO HBM BF16 KV writes!).

  2. `hlx_flash_decode_nvfp4_kv_f32` (`sm_120a` PTX 8.7 + `sm_121a` PTX 8.8, `0 B` spill):
       - Same paged GQA Split-KV Flash-Decode reading packed `NVFP4 (E2M1)` nibbles
         (`uint32` = 8 values!) directly into registers via pure-register **`prmt.b32`**
         E2M1 nibble unpack + group-16 FP16 scales (`4.0x` payload / `3.2x-3.8x` total
         KV HBM traffic reduction!), 2-token 128-byte coalesced warp loads + `shfl.sync`,
         and exact FP32 online-softmax accumulation!

  3. `hlx_flash_decode_splitkv_merge_f32` (`sm_120a` + `sm_121a`, `0 B` spill):
       - Fast native `.cubin` Split-KV `(partial_m, partial_l, partial_o)` log-sum-exp
         reduction kernel handling arbitrary runtime `seq_len_gpu` (including empty
         splits when `seq_len < split_k` or `seq_len == 0`) with zero NaNs and optional
         native BF16 output epilogue (`cvt.rn.bf16.f32`).

Strictly lazy `torch` / `triton` / `numpy` imports with exact FP64-accumulated CPU
reference paths when `CUDA_VISIBLE_DEVICES=""` or tensors reside on CPU.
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

# =============================================================================
# Constants & Hardware Defaults (strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave39e-blackwell-fp8-nvfp4-kv-attention-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

SUPPORTED_HEAD_DIMS: tuple[int, ...] = (64, 128, 256)
DEFAULT_HEAD_DIM: int = 128
DEFAULT_PAGE_SIZE: int = 16
DEFAULT_FP8_GROUP_SIZE: int = 128
DEFAULT_NVFP4_GROUP_SIZE: int = 16
MAX_WARPS_PER_CTA: int = 8
DEFAULT_MAX_SPLIT_K: int = 80

FP8_E4M3FN_MAX: float = 448.0
NVFP4_E2M1_MAX: float = 6.0

# Exact 16-entry signed FP4 E2M1 lookup table (sign bit 3, 2-bit exp [2:1], 1-bit mant [0], bias=1)
E2M1_TABLE_VALUES: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
E2M1_POS_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_POS_THRESHOLDS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

# Pure-register FP16 high-byte LUT constants for `prmt.b32` E2M1 magnitude unpack:
#   m=0..3 -> FP16 0x0000(0.0), 0x3800(0.5), 0x3C00(1.0), 0x3E00(1.5)
#   m=4..7 -> FP16 0x4000(2.0), 0x4200(3.0), 0x4400(4.0), 0x4600(6.0)
_E2M1_FP16_HI_LUT_LO: str = "0x3E3C3800"
_E2M1_FP16_HI_LUT_HI: str = "0x46444240"

# Kernel flag bitmask
FLAG_Q_BF16: int = 1 << 0
FLAG_OUT_BF16: int = 1 << 1
FLAG_WRITE_PARTIAL: int = 1 << 2

KV_QUANT_CUBIN_KERNELS: tuple[str, ...] = (
    "hlx_flash_decode_fp8_kv_f32",
    "hlx_flash_decode_nvfp4_kv_f32",
    "hlx_flash_decode_splitkv_merge_f32",
)
_KERNEL_SET: frozenset[str] = frozenset(KV_QUANT_CUBIN_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None
_FP8_E4M3FN_LUT_NP: Any = None
_E2M1_LUT_NP: Any = None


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


def _get_e2m1_lut_np() -> "np.ndarray":
    """Return a cached 16-entry FP64 LUT decoding exact NVFP4 E2M1 nibbles."""
    global _E2M1_LUT_NP
    if _E2M1_LUT_NP is not None:
        return _E2M1_LUT_NP
    np = _get_numpy()
    _E2M1_LUT_NP = np.asarray(E2M1_TABLE_VALUES, dtype=np.float64)
    return _E2M1_LUT_NP


def _validate_head_dim(head_dim: int) -> int:
    d = int(head_dim)
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"Unsupported head_dim={d}; expected one of {SUPPORTED_HEAD_DIMS}"
        )
    return d


def _validate_group_size(group_size: int, head_dim: int, *, min_group: int) -> int:
    g = int(group_size)
    if g < min_group or g > head_dim or (g & (g - 1)) != 0 or (head_dim % g) != 0:
        raise ValueError(
            f"group_size must be a power-of-2 divisor of head_dim={head_dim} "
            f"with group_size >= {min_group}, got {g}"
        )
    return g


def _compute_group_shift(group_size: int, head_dim: int) -> int:
    elems_per_lane = head_dim // 32
    _validate_group_size(group_size, head_dim, min_group=elems_per_lane)
    ratio = group_size // elems_per_lane
    return int(round(math.log2(ratio)))


def _choose_warps_per_cta(gqa_group: int) -> int:
    g = int(gqa_group)
    if g <= 0:
        raise ValueError(f"gqa_group must be >= 1, got {g}")
    return min(g, MAX_WARPS_PER_CTA)


# =============================================================================
# Section 1: Paged Quantized KV Cache & Split-KV Workspace Containers
# =============================================================================
@dataclass
class PagedFP8KVCache:
    """Paged `FP8 E4M3fn` KV cache with per-block FP16 scales & GPU-resident `seq_len_gpu`.

    Tensor shapes:
      - `k_pages`, `v_pages`: `[num_pages, H_kv, page_size, D_head]` (`uint8` or `float8_e4m3fn`)
      - `k_scales`, `v_scales`: `[num_pages, H_kv, page_size, D_head // group_size]` (`float16`)
      - `block_table`: `[B, max_pages]` (`int32`)
      - `seq_len_gpu`: `[B]` (`int32`) — read directly on GPU for `CUDAGraph` invariance!
    """

    k_pages: Any
    v_pages: Any
    k_scales: Any
    v_scales: Any
    block_table: Any
    seq_len_gpu: Any
    page_size: int
    head_dim: int
    num_kv_heads: int
    group_size: int = DEFAULT_FP8_GROUP_SIZE

    @property
    def batch_size(self) -> int:
        return int(self.block_table.shape[0])

    @property
    def num_pages(self) -> int:
        return int(self.k_pages.shape[0])

    @property
    def max_pages(self) -> int:
        return int(self.block_table.shape[1])

    def kv_bytes_for_seq_len(self, seq_len: int) -> int:
        """Exact K+V HBM bytes read for `seq_len` tokens (FP8 payload + FP16 scales)."""
        n_groups = self.head_dim // self.group_size
        per_tok_per_head = self.head_dim * 1 + n_groups * 2
        return 2 * self.batch_size * self.num_kv_heads * int(seq_len) * per_tok_per_head

    def payload_bytes_for_seq_len(self, seq_len: int) -> int:
        """Raw FP8 payload bytes (excluding scales) for `seq_len` tokens."""
        return 2 * self.batch_size * self.num_kv_heads * int(seq_len) * self.head_dim

    def bf16_equivalent_bytes(self, seq_len: int) -> int:
        """Equivalent uncompressed BF16 K+V bytes for `seq_len` tokens."""
        return 2 * self.batch_size * self.num_kv_heads * int(seq_len) * self.head_dim * 2

    def compression_ratio(self) -> float:
        """Total BF16 / (FP8 payload + FP16 scales) traffic reduction ratio."""
        n_groups = self.head_dim // self.group_size
        return (self.head_dim * 2.0) / (self.head_dim * 1.0 + n_groups * 2.0)

    def payload_compression_ratio(self) -> float:
        """Raw BF16 / FP8 payload traffic reduction ratio (`2.0x`)."""
        return 2.0


@dataclass
class PagedNVFP4KVCache:
    """Paged `NVFP4 (E2M1)` KV cache (`uint32` = 8 nibbles) + group-16 FP16 scales.

    Tensor shapes:
      - `k_pages`, `v_pages`: `[num_pages, H_kv, page_size, D_head // 8]` (`uint32` or `int32`)
      - `k_scales`, `v_scales`: `[num_pages, H_kv, page_size, D_head // group_size]` (`float16`)
      - `block_table`: `[B, max_pages]` (`int32`)
      - `seq_len_gpu`: `[B]` (`int32`) — read directly on GPU for `CUDAGraph` invariance!
    """

    k_pages: Any
    v_pages: Any
    k_scales: Any
    v_scales: Any
    block_table: Any
    seq_len_gpu: Any
    page_size: int
    head_dim: int
    num_kv_heads: int
    group_size: int = DEFAULT_NVFP4_GROUP_SIZE

    @property
    def batch_size(self) -> int:
        return int(self.block_table.shape[0])

    @property
    def num_pages(self) -> int:
        return int(self.k_pages.shape[0])

    @property
    def max_pages(self) -> int:
        return int(self.block_table.shape[1])

    def kv_bytes_for_seq_len(self, seq_len: int) -> int:
        """Exact K+V HBM bytes read for `seq_len` tokens (NVFP4 nibbles + FP16 scales)."""
        n_groups = self.head_dim // self.group_size
        per_tok_per_head = (self.head_dim // 2) + n_groups * 2
        return 2 * self.batch_size * self.num_kv_heads * int(seq_len) * per_tok_per_head

    def payload_bytes_for_seq_len(self, seq_len: int) -> int:
        """Raw NVFP4 nibble payload bytes (excluding scales) for `seq_len` tokens."""
        return 2 * self.batch_size * self.num_kv_heads * int(seq_len) * (self.head_dim // 2)

    def bf16_equivalent_bytes(self, seq_len: int) -> int:
        """Equivalent uncompressed BF16 K+V bytes for `seq_len` tokens."""
        return 2 * self.batch_size * self.num_kv_heads * int(seq_len) * self.head_dim * 2

    def compression_ratio(self) -> float:
        """Total BF16 / (NVFP4 payload + FP16 scales) traffic reduction ratio."""
        n_groups = self.head_dim // self.group_size
        return (self.head_dim * 2.0) / ((self.head_dim * 0.5) + n_groups * 2.0)

    def payload_compression_ratio(self) -> float:
        """Raw BF16 / NVFP4 payload traffic reduction ratio (`4.0x`)."""
        return 4.0


@dataclass
class SplitKVWorkspace:
    """Pre-allocated reusable Split-KV `(partial_m, partial_l, partial_o)` GPU workspace."""

    partial_m: Any  # float32 [B, H_q, max_split_k]
    partial_l: Any  # float32 [B, H_q, max_split_k]
    partial_o: Any  # float32 [B, H_q, max_split_k, D_head]
    batch_size: int
    num_q_heads: int
    max_split_k: int
    head_dim: int


@dataclass(frozen=True)
class QuantKVBenchmarkResult:
    """Structured live RTX 5090 latency, bandwidth, and parity measurement."""

    seq_len: int
    page_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    split_k_fp8: int
    split_k_nvfp4: int
    bf16_sdpa_us: float
    fp8_cubin_us: float
    nvfp4_cubin_us: float
    bf16_sdpa_gb_s: float
    fp8_eff_bf16_gb_s: float
    nvfp4_eff_bf16_gb_s: float
    fp8_speedup_vs_bf16: float
    nvfp4_speedup_vs_bf16: float
    fp8_max_abs_err_vs_dq_fp64: float
    nvfp4_max_abs_err_vs_dq_fp64: float
    fp8_max_abs_err_vs_bf16: float
    fp8_cosine_vs_bf16: float
    nvfp4_max_abs_err_vs_bf16: float
    nvfp4_cosine_vs_bf16: float
    peak_vram_mb: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# =============================================================================
# Section 2: Exact Quantizers & Dequantizers (Paged FP8-E4M3fn & NVFP4-E2M1)
# =============================================================================
def _encode_fp8_e4m3fn_u8_np(arr_f32: "np.ndarray") -> "np.ndarray":
    """Exact bit-faithful FP32 -> NVIDIA FP8 E4M3fn (`uint8`) encoder in pure NumPy."""
    np = _get_numpy()
    lut = _get_fp8_e4m3fn_lut_np()
    # Positive finite E4M3fn values are codes 0..126 (127 is NaN), sorted strictly monotonically!
    pos_vals = lut[:127]
    x = np.asarray(arr_f32, dtype=np.float64)
    sign_bit = np.where(np.signbit(x), np.uint8(0x80), np.uint8(0x00))
    ax = np.clip(np.abs(x), 0.0, FP8_E4M3FN_MAX)
    idx = np.searchsorted(pos_vals, ax, side="left")
    idx = np.clip(idx, 0, 126)
    prev = np.maximum(idx - 1, 0)
    d_hi = np.abs(pos_vals[idx] - ax)
    d_lo = np.abs(ax - pos_vals[prev])
    # Round-to-nearest-even on ties
    tie = d_hi == d_lo
    choose_lo = (d_lo < d_hi) | (tie & ((prev & 1) == 0))
    mag = np.where(choose_lo, prev, idx).astype(np.uint8)
    return (sign_bit | mag).astype(np.uint8)


def _normalize_kv_4d(k: Any, v: Any) -> tuple[Any, Any, bool]:
    """Ensure K, V are 4D `(B, H_kv, L, D)` and return `(k4, v4, is_torch)`."""
    if _is_torch_tensor(k) and _is_torch_tensor(v):
        if k.ndim == 3:
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
        if k.ndim != 4 or tuple(k.shape) != tuple(v.shape):
            raise ValueError(
                f"k and v must have matching 3D/4D shapes (B, H_kv, L, D), "
                f"got {tuple(k.shape)} and {tuple(v.shape)}"
            )
        return k, v, True
    np = _get_numpy()
    kn = np.asarray(k)
    vn = np.asarray(v)
    if kn.ndim == 3:
        kn = kn[None, ...]
        vn = vn[None, ...]
    if kn.ndim != 4 or kn.shape != vn.shape:
        raise ValueError(
            f"k and v must have matching 3D/4D shapes (B, H_kv, L, D), "
            f"got {kn.shape} and {vn.shape}"
        )
    return kn, vn, False


def _prepare_block_table(
    batch_size: int,
    seq_len: int,
    page_size: int,
    *,
    block_table: Any | None,
    num_pages: int | None,
    use_torch: bool,
    device: Any,
) -> tuple[Any, int, int]:
    """Build or validate `block_table [B, max_pages]` (`int32`) and `num_pages`."""
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be >= 1, got {ps}")
    pages_needed = max(1, (int(seq_len) + ps - 1) // ps)

    if block_table is not None:
        if use_torch:
            torch = _get_torch()
            bt = (
                block_table
                if _is_torch_tensor(block_table)
                else torch.as_tensor(block_table, device=device)
            )
            if bt.ndim == 1:
                bt = bt.unsqueeze(0)
            bt = bt.to(device=device, dtype=torch.int32).contiguous()
            if bt.ndim != 2 or int(bt.shape[0]) != batch_size:
                raise ValueError(
                    f"block_table must have shape ({batch_size}, max_pages), got {tuple(bt.shape)}"
                )
            if int(bt.shape[1]) < pages_needed:
                raise ValueError(
                    f"block_table max_pages={int(bt.shape[1])} < pages_needed={pages_needed}"
                )
            min_p = int(bt[:, :pages_needed].min().item())
            max_p = int(bt[:, :pages_needed].max().item())
            if min_p < 0:
                raise ValueError(f"block_table contains negative page id {min_p}")
            eff_num_pages = max(max_p + 1, int(num_pages or 0))
            return bt, eff_num_pages, int(bt.shape[1])
        np = _get_numpy()
        bt_np = np.asarray(block_table, dtype=np.int32)
        if bt_np.ndim == 1:
            bt_np = bt_np[None, :]
        if bt_np.ndim != 2 or bt_np.shape[0] != batch_size:
            raise ValueError(
                f"block_table must have shape ({batch_size}, max_pages), got {bt_np.shape}"
            )
        if bt_np.shape[1] < pages_needed:
            raise ValueError(
                f"block_table max_pages={bt_np.shape[1]} < pages_needed={pages_needed}"
            )
        min_p = int(bt_np[:, :pages_needed].min())
        max_p = int(bt_np[:, :pages_needed].max())
        if min_p < 0:
            raise ValueError(f"block_table contains negative page id {min_p}")
        eff_num_pages = max(max_p + 1, int(num_pages or 0))
        return np.ascontiguousarray(bt_np), eff_num_pages, int(bt_np.shape[1])

    # Sequential default block_table
    total_pages = batch_size * pages_needed
    eff_num_pages = max(total_pages, int(num_pages or 0))
    if use_torch:
        torch = _get_torch()
        bt = torch.arange(total_pages, dtype=torch.int32, device=device).reshape(
            batch_size, pages_needed
        )
        return bt, eff_num_pages, pages_needed
    np = _get_numpy()
    bt_np = np.arange(total_pages, dtype=np.int32).reshape(batch_size, pages_needed)
    return np.ascontiguousarray(bt_np), eff_num_pages, pages_needed


def quantize_fp8_e4m3_paged_kv(
    k: Any,
    v: Any,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    group_size: int = DEFAULT_FP8_GROUP_SIZE,
    block_table: Any | None = None,
    num_pages: int | None = None,
) -> PagedFP8KVCache:
    """Quantize dense `K, V` `(B, H_kv, L, D)` into a `PagedFP8KVCache` (`uint8` + `float16`).

    Supports arbitrary `L` (including non-aligned lengths and `L=0`), arbitrary `page_size`,
    and arbitrary physical page permutations via `block_table`.
    """
    k4, v4, use_torch = _normalize_kv_4d(k, v)
    b, h_kv, seq_len, d_head = (int(k4.shape[0]), int(k4.shape[1]), int(k4.shape[2]), int(k4.shape[3]))
    _validate_head_dim(d_head)
    elems_per_lane = d_head // 32
    gs = _validate_group_size(group_size, d_head, min_group=elems_per_lane)
    n_groups = d_head // gs
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be >= 1, got {ps}")

    device = k4.device if use_torch else None
    bt, eff_num_pages, _max_pages = _prepare_block_table(
        b, seq_len, ps, block_table=block_table, num_pages=num_pages, use_torch=use_torch, device=device
    )

    if use_torch:
        torch = _get_torch()
        fp8_dt = getattr(torch, "float8_e4m3fn", None)

        def _quant_tensor(x: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            xf = x.to(dtype=torch.float32)
            # Fail-closed check for NaN/Inf on non-empty tensors
            if xf.numel() > 0 and not bool(torch.isfinite(xf).all().item()):
                raise ValueError("Input KV tensor contains NaN or Inf")
            xg = xf.reshape(b, h_kv, seq_len, n_groups, gs)
            amax = xg.abs().amax(dim=-1)
            raw_s = amax / FP8_E4M3FN_MAX
            # Representable FP16 scale; preserve exact 0.0 for all-zero groups
            s_fp16 = torch.where(
                amax > 0.0,
                raw_s.clamp(min=6.103515625e-5, max=65504.0),
                torch.zeros_like(raw_s),
            ).to(dtype=torch.float16)
            sf = s_fp16.to(dtype=torch.float32)
            safe_inv = torch.where(sf > 0.0, 1.0 / sf, torch.zeros_like(sf))
            scaled = (xg * safe_inv.unsqueeze(-1)).clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX)
            if fp8_dt is not None:
                q_u8 = scaled.to(dtype=fp8_dt).view(torch.uint8).reshape(b, h_kv, seq_len, d_head)
            else:
                q_np = _encode_fp8_e4m3fn_u8_np(scaled.detach().cpu().numpy())
                q_u8 = torch.from_numpy(q_np).to(device=device).reshape(b, h_kv, seq_len, d_head)
            return q_u8, s_fp16

        kq_u8, ks_f16 = _quant_tensor(k4)
        vq_u8, vs_f16 = _quant_tensor(v4)

        k_pages = torch.zeros((eff_num_pages, h_kv, ps, d_head), dtype=torch.uint8, device=device)
        v_pages = torch.zeros((eff_num_pages, h_kv, ps, d_head), dtype=torch.uint8, device=device)
        k_scales = torch.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=torch.float16, device=device)
        v_scales = torch.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=torch.float16, device=device)

        if seq_len > 0:
            n_full_pages = (seq_len + ps - 1) // ps
            pad_len = n_full_pages * ps - seq_len
            if pad_len > 0:
                kq_pad = torch.cat(
                    [kq_u8, torch.zeros((b, h_kv, pad_len, d_head), dtype=torch.uint8, device=device)],
                    dim=2,
                )
                vq_pad = torch.cat(
                    [vq_u8, torch.zeros((b, h_kv, pad_len, d_head), dtype=torch.uint8, device=device)],
                    dim=2,
                )
                ks_pad = torch.cat(
                    [ks_f16, torch.zeros((b, h_kv, pad_len, n_groups), dtype=torch.float16, device=device)],
                    dim=2,
                )
                vs_pad = torch.cat(
                    [vs_f16, torch.zeros((b, h_kv, pad_len, n_groups), dtype=torch.float16, device=device)],
                    dim=2,
                )
            else:
                kq_pad, vq_pad, ks_pad, vs_pad = kq_u8, vq_u8, ks_f16, vs_f16

            # Reshape [B, H_kv, n_full_pages, ps, ...] -> [B * n_full_pages, H_kv, ps, ...]
            kq_blk = kq_pad.reshape(b, h_kv, n_full_pages, ps, d_head).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, d_head
            )
            vq_blk = vq_pad.reshape(b, h_kv, n_full_pages, ps, d_head).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, d_head
            )
            ks_blk = ks_pad.reshape(b, h_kv, n_full_pages, ps, n_groups).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, n_groups
            )
            vs_blk = vs_pad.reshape(b, h_kv, n_full_pages, ps, n_groups).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, n_groups
            )
            phys_ids = bt[:, :n_full_pages].reshape(-1).to(dtype=torch.long)
            k_pages[phys_ids] = kq_blk
            v_pages[phys_ids] = vq_blk
            k_scales[phys_ids] = ks_blk
            v_scales[phys_ids] = vs_blk

        seq_len_gpu = torch.full((b,), int(seq_len), dtype=torch.int32, device=device)
        return PagedFP8KVCache(
            k_pages=k_pages.contiguous(),
            v_pages=v_pages.contiguous(),
            k_scales=k_scales.contiguous(),
            v_scales=v_scales.contiguous(),
            block_table=bt.contiguous(),
            seq_len_gpu=seq_len_gpu,
            page_size=ps,
            head_dim=d_head,
            num_kv_heads=h_kv,
            group_size=gs,
        )

    # Pure NumPy CPU path
    np = _get_numpy()

    def _quant_np(x: "np.ndarray") -> tuple["np.ndarray", "np.ndarray"]:
        xf = np.asarray(x, dtype=np.float32)
        if xf.size > 0 and not np.all(np.isfinite(xf)):
            raise ValueError("Input KV array contains NaN or Inf")
        xg = xf.reshape(b, h_kv, seq_len, n_groups, gs)
        amax = np.max(np.abs(xg), axis=-1)
        raw_s = amax / FP8_E4M3FN_MAX
        s_fp16 = np.where(
            amax > 0.0,
            np.clip(raw_s, 6.103515625e-5, 65504.0),
            0.0,
        ).astype(np.float16)
        sf = s_fp16.astype(np.float32)
        safe_denom = np.where(sf > 0.0, sf, np.float32(1.0))
        safe_inv = np.where(sf > 0.0, np.float32(1.0) / safe_denom, np.float32(0.0)).astype(np.float32)
        scaled = np.clip(xg * safe_inv[..., None], -FP8_E4M3FN_MAX, FP8_E4M3FN_MAX)
        q_u8 = _encode_fp8_e4m3fn_u8_np(scaled).reshape(b, h_kv, seq_len, d_head)
        return q_u8, s_fp16

    kq_u8, ks_f16 = _quant_np(k4)
    vq_u8, vs_f16 = _quant_np(v4)
    k_pages = np.zeros((eff_num_pages, h_kv, ps, d_head), dtype=np.uint8)
    v_pages = np.zeros((eff_num_pages, h_kv, ps, d_head), dtype=np.uint8)
    k_scales = np.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=np.float16)
    v_scales = np.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=np.float16)

    for bi in range(b):
        for t in range(seq_len):
            p_idx = int(bt[bi, t // ps])
            s_idx = t % ps
            k_pages[p_idx, :, s_idx, :] = kq_u8[bi, :, t, :]
            v_pages[p_idx, :, s_idx, :] = vq_u8[bi, :, t, :]
            k_scales[p_idx, :, s_idx, :] = ks_f16[bi, :, t, :]
            v_scales[p_idx, :, s_idx, :] = vs_f16[bi, :, t, :]

    seq_len_arr = np.full((b,), int(seq_len), dtype=np.int32)
    return PagedFP8KVCache(
        k_pages=np.ascontiguousarray(k_pages),
        v_pages=np.ascontiguousarray(v_pages),
        k_scales=np.ascontiguousarray(k_scales),
        v_scales=np.ascontiguousarray(v_scales),
        block_table=np.ascontiguousarray(bt),
        seq_len_gpu=seq_len_arr,
        page_size=ps,
        head_dim=d_head,
        num_kv_heads=h_kv,
        group_size=gs,
    )


def dequantize_fp8_e4m3_paged_kv(
    cache: PagedFP8KVCache,
    *,
    seq_len: int | None = None,
    as_float64: bool = True,
) -> tuple[Any, Any]:
    """Exact dequantization of `PagedFP8KVCache` into dense `(B, H_kv, L, D)` K and V."""
    np = _get_numpy()
    lut = _get_fp8_e4m3fn_lut_np()
    is_t = _is_torch_tensor(cache.k_pages)

    if is_t:
        kp_np = cache.k_pages.detach().view(_get_torch().uint8).cpu().numpy()
        vp_np = cache.v_pages.detach().view(_get_torch().uint8).cpu().numpy()
        ks_np = cache.k_scales.detach().to(dtype=_get_torch().float64).cpu().numpy()
        vs_np = cache.v_scales.detach().to(dtype=_get_torch().float64).cpu().numpy()
        bt_np = cache.block_table.detach().cpu().numpy()
        sl_np = cache.seq_len_gpu.detach().cpu().numpy()
    else:
        kp_np = np.asarray(cache.k_pages, dtype=np.uint8)
        vp_np = np.asarray(cache.v_pages, dtype=np.uint8)
        ks_np = np.asarray(cache.k_scales, dtype=np.float64)
        vs_np = np.asarray(cache.v_scales, dtype=np.float64)
        bt_np = np.asarray(cache.block_table, dtype=np.int32)
        sl_np = np.asarray(cache.seq_len_gpu, dtype=np.int32)

    b = int(bt_np.shape[0])
    h_kv = int(cache.num_kv_heads)
    d_head = int(cache.head_dim)
    ps = int(cache.page_size)
    gs = int(cache.group_size)
    eff_len = int(seq_len) if seq_len is not None else int(sl_np.max()) if sl_np.size > 0 else 0

    out_dt = np.float64 if as_float64 else np.float32
    k_out = np.zeros((b, h_kv, eff_len, d_head), dtype=out_dt)
    v_out = np.zeros((b, h_kv, eff_len, d_head), dtype=out_dt)

    for bi in range(b):
        cur_len = min(eff_len, int(sl_np[bi])) if seq_len is None else eff_len
        for t in range(cur_len):
            p_idx = int(bt_np[bi, t // ps])
            s_idx = t % ps
            kd = lut[kp_np[p_idx, :, s_idx, :]]
            vd = lut[vp_np[p_idx, :, s_idx, :]]
            ks_rep = np.repeat(ks_np[p_idx, :, s_idx, :], gs, axis=-1)
            vs_rep = np.repeat(vs_np[p_idx, :, s_idx, :], gs, axis=-1)
            k_out[bi, :, t, :] = (kd * ks_rep).astype(out_dt)
            v_out[bi, :, t, :] = (vd * vs_rep).astype(out_dt)

    if is_t:
        torch = _get_torch()
        tdt = torch.float64 if as_float64 else torch.float32
        return torch.from_numpy(k_out).to(dtype=tdt), torch.from_numpy(v_out).to(dtype=tdt)
    return k_out, v_out


def quantize_nvfp4_e2m1_paged_kv(
    k: Any,
    v: Any,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    group_size: int = DEFAULT_NVFP4_GROUP_SIZE,
    block_table: Any | None = None,
    num_pages: int | None = None,
) -> PagedNVFP4KVCache:
    """Quantize dense `K, V` `(B, H_kv, L, D)` into a `PagedNVFP4KVCache`.

    Packs 8 signed E2M1 nibbles into each `uint32` word (`c0 | (c1<<4) | ... | (c7<<28)`)
    with group-16 (or power-of-2) `float16` micro-scales.
    """
    k4, v4, use_torch = _normalize_kv_4d(k, v)
    b, h_kv, seq_len, d_head = (int(k4.shape[0]), int(k4.shape[1]), int(k4.shape[2]), int(k4.shape[3]))
    _validate_head_dim(d_head)
    elems_per_lane = d_head // 32
    gs = _validate_group_size(group_size, d_head, min_group=max(8, elems_per_lane))
    n_groups = d_head // gs
    n_words = d_head // 8
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be >= 1, got {ps}")

    device = k4.device if use_torch else None
    bt, eff_num_pages, _max_pages = _prepare_block_table(
        b, seq_len, ps, block_table=block_table, num_pages=num_pages, use_torch=use_torch, device=device
    )

    if use_torch:
        torch = _get_torch()
        u32_dt = getattr(torch, "uint32", torch.int32)

        def _quant_tensor_nvfp4(x: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            xf = x.to(dtype=torch.float32)
            if xf.numel() > 0 and not bool(torch.isfinite(xf).all().item()):
                raise ValueError("Input KV tensor contains NaN or Inf")
            xg = xf.reshape(b, h_kv, seq_len, n_groups, gs)
            amax = xg.abs().amax(dim=-1)
            raw_s = amax / NVFP4_E2M1_MAX
            s_fp16 = torch.where(
                amax > 0.0,
                raw_s.clamp(min=6.103515625e-5, max=65504.0),
                torch.zeros_like(raw_s),
            ).to(dtype=torch.float16)
            sf = s_fp16.to(dtype=torch.float32)
            safe_inv = torch.where(sf > 0.0, 1.0 / sf, torch.zeros_like(sf))
            xn = xg * safe_inv.unsqueeze(-1)
            sign = (xn < 0.0).to(dtype=torch.int32)
            ax = xn.abs()
            mag = (
                (ax >= 0.25).to(dtype=torch.int32)
                + (ax >= 0.75).to(dtype=torch.int32)
                + (ax >= 1.25).to(dtype=torch.int32)
                + (ax >= 1.75).to(dtype=torch.int32)
                + (ax >= 2.5).to(dtype=torch.int32)
                + (ax >= 3.5).to(dtype=torch.int32)
                + (ax >= 5.0).to(dtype=torch.int32)
            )
            # Clear sign bit on exact 0 magnitude so zero encodes cleanly as 0x0
            sign = torch.where(mag > 0, sign, torch.zeros_like(sign))
            code = ((sign << 3) | mag).reshape(b, h_kv, seq_len, n_words, 8)
            packed_i64 = (
                code[..., 0].to(torch.int64)
                | (code[..., 1].to(torch.int64) << 4)
                | (code[..., 2].to(torch.int64) << 8)
                | (code[..., 3].to(torch.int64) << 12)
                | (code[..., 4].to(torch.int64) << 16)
                | (code[..., 5].to(torch.int64) << 20)
                | (code[..., 6].to(torch.int64) << 24)
                | (code[..., 7].to(torch.int64) << 28)
            )
            packed_i32 = packed_i64.to(dtype=torch.int32)
            return packed_i32, s_fp16

        kq_i32, ks_f16 = _quant_tensor_nvfp4(k4)
        vq_i32, vs_f16 = _quant_tensor_nvfp4(v4)

        k_pages_i32 = torch.zeros((eff_num_pages, h_kv, ps, n_words), dtype=torch.int32, device=device)
        v_pages_i32 = torch.zeros((eff_num_pages, h_kv, ps, n_words), dtype=torch.int32, device=device)
        k_scales = torch.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=torch.float16, device=device)
        v_scales = torch.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=torch.float16, device=device)

        if seq_len > 0:
            n_full_pages = (seq_len + ps - 1) // ps
            pad_len = n_full_pages * ps - seq_len
            if pad_len > 0:
                kq_pad = torch.cat(
                    [kq_i32, torch.zeros((b, h_kv, pad_len, n_words), dtype=torch.int32, device=device)],
                    dim=2,
                )
                vq_pad = torch.cat(
                    [vq_i32, torch.zeros((b, h_kv, pad_len, n_words), dtype=torch.int32, device=device)],
                    dim=2,
                )
                ks_pad = torch.cat(
                    [ks_f16, torch.zeros((b, h_kv, pad_len, n_groups), dtype=torch.float16, device=device)],
                    dim=2,
                )
                vs_pad = torch.cat(
                    [vs_f16, torch.zeros((b, h_kv, pad_len, n_groups), dtype=torch.float16, device=device)],
                    dim=2,
                )
            else:
                kq_pad, vq_pad, ks_pad, vs_pad = kq_i32, vq_i32, ks_f16, vs_f16

            kq_blk = kq_pad.reshape(b, h_kv, n_full_pages, ps, n_words).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, n_words
            )
            vq_blk = vq_pad.reshape(b, h_kv, n_full_pages, ps, n_words).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, n_words
            )
            ks_blk = ks_pad.reshape(b, h_kv, n_full_pages, ps, n_groups).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, n_groups
            )
            vs_blk = vs_pad.reshape(b, h_kv, n_full_pages, ps, n_groups).permute(0, 2, 1, 3, 4).reshape(
                b * n_full_pages, h_kv, ps, n_groups
            )
            phys_ids = bt[:, :n_full_pages].reshape(-1).to(dtype=torch.long)
            k_pages_i32[phys_ids] = kq_blk
            v_pages_i32[phys_ids] = vq_blk
            k_scales[phys_ids] = ks_blk
            v_scales[phys_ids] = vs_blk

        k_pages = k_pages_i32.contiguous().view(u32_dt)
        v_pages = v_pages_i32.contiguous().view(u32_dt)
        seq_len_gpu = torch.full((b,), int(seq_len), dtype=torch.int32, device=device)
        return PagedNVFP4KVCache(
            k_pages=k_pages,
            v_pages=v_pages,
            k_scales=k_scales.contiguous(),
            v_scales=v_scales.contiguous(),
            block_table=bt.contiguous(),
            seq_len_gpu=seq_len_gpu,
            page_size=ps,
            head_dim=d_head,
            num_kv_heads=h_kv,
            group_size=gs,
        )

    # Pure NumPy CPU path
    np = _get_numpy()

    def _quant_np_nvfp4(x: "np.ndarray") -> tuple["np.ndarray", "np.ndarray"]:
        xf = np.asarray(x, dtype=np.float32)
        if xf.size > 0 and not np.all(np.isfinite(xf)):
            raise ValueError("Input KV array contains NaN or Inf")
        xg = xf.reshape(b, h_kv, seq_len, n_groups, gs)
        amax = np.max(np.abs(xg), axis=-1)
        raw_s = amax / NVFP4_E2M1_MAX
        s_fp16 = np.where(
            amax > 0.0,
            np.clip(raw_s, 6.103515625e-5, 65504.0),
            0.0,
        ).astype(np.float16)
        sf = s_fp16.astype(np.float32)
        safe_denom = np.where(sf > 0.0, sf, np.float32(1.0))
        safe_inv = np.where(sf > 0.0, np.float32(1.0) / safe_denom, np.float32(0.0)).astype(np.float32)
        xn = xg * safe_inv[..., None]
        sign = (xn < 0.0).astype(np.uint32)
        ax = np.abs(xn)
        mag = (
            (ax >= 0.25).astype(np.uint32)
            + (ax >= 0.75).astype(np.uint32)
            + (ax >= 1.25).astype(np.uint32)
            + (ax >= 1.75).astype(np.uint32)
            + (ax >= 2.5).astype(np.uint32)
            + (ax >= 3.5).astype(np.uint32)
            + (ax >= 5.0).astype(np.uint32)
        )
        code = ((sign << np.uint32(3)) | mag).reshape(b, h_kv, seq_len, n_words, 8)
        packed = np.zeros((b, h_kv, seq_len, n_words), dtype=np.uint32)
        for i in range(8):
            packed |= code[..., i] << np.uint32(i * 4)
        return packed, s_fp16

    kq_u32, ks_f16 = _quant_np_nvfp4(k4)
    vq_u32, vs_f16 = _quant_np_nvfp4(v4)
    k_pages = np.zeros((eff_num_pages, h_kv, ps, n_words), dtype=np.uint32)
    v_pages = np.zeros((eff_num_pages, h_kv, ps, n_words), dtype=np.uint32)
    k_scales = np.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=np.float16)
    v_scales = np.zeros((eff_num_pages, h_kv, ps, n_groups), dtype=np.float16)

    for bi in range(b):
        for t in range(seq_len):
            p_idx = int(bt[bi, t // ps])
            s_idx = t % ps
            k_pages[p_idx, :, s_idx, :] = kq_u32[bi, :, t, :]
            v_pages[p_idx, :, s_idx, :] = vq_u32[bi, :, t, :]
            k_scales[p_idx, :, s_idx, :] = ks_f16[bi, :, t, :]
            v_scales[p_idx, :, s_idx, :] = vs_f16[bi, :, t, :]

    seq_len_arr = np.full((b,), int(seq_len), dtype=np.int32)
    return PagedNVFP4KVCache(
        k_pages=np.ascontiguousarray(k_pages),
        v_pages=np.ascontiguousarray(v_pages),
        k_scales=np.ascontiguousarray(k_scales),
        v_scales=np.ascontiguousarray(v_scales),
        block_table=np.ascontiguousarray(bt),
        seq_len_gpu=seq_len_arr,
        page_size=ps,
        head_dim=d_head,
        num_kv_heads=h_kv,
        group_size=gs,
    )


def dequantize_nvfp4_e2m1_paged_kv(
    cache: PagedNVFP4KVCache,
    *,
    seq_len: int | None = None,
    as_float64: bool = True,
) -> tuple[Any, Any]:
    """Exact dequantization of `PagedNVFP4KVCache` into dense `(B, H_kv, L, D)` K and V."""
    np = _get_numpy()
    lut = _get_e2m1_lut_np()
    is_t = _is_torch_tensor(cache.k_pages)

    if is_t:
        torch = _get_torch()
        kp_np = cache.k_pages.detach().view(torch.int32).cpu().numpy().view(np.uint32)
        vp_np = cache.v_pages.detach().view(torch.int32).cpu().numpy().view(np.uint32)
        ks_np = cache.k_scales.detach().to(dtype=torch.float64).cpu().numpy()
        vs_np = cache.v_scales.detach().to(dtype=torch.float64).cpu().numpy()
        bt_np = cache.block_table.detach().cpu().numpy()
        sl_np = cache.seq_len_gpu.detach().cpu().numpy()
    else:
        kp_np = np.asarray(cache.k_pages).view(np.uint32)
        vp_np = np.asarray(cache.v_pages).view(np.uint32)
        ks_np = np.asarray(cache.k_scales, dtype=np.float64)
        vs_np = np.asarray(cache.v_scales, dtype=np.float64)
        bt_np = np.asarray(cache.block_table, dtype=np.int32)
        sl_np = np.asarray(cache.seq_len_gpu, dtype=np.int32)

    b = int(bt_np.shape[0])
    h_kv = int(cache.num_kv_heads)
    d_head = int(cache.head_dim)
    ps = int(cache.page_size)
    gs = int(cache.group_size)
    n_words = d_head // 8
    eff_len = int(seq_len) if seq_len is not None else int(sl_np.max()) if sl_np.size > 0 else 0

    out_dt = np.float64 if as_float64 else np.float32
    k_out = np.zeros((b, h_kv, eff_len, d_head), dtype=out_dt)
    v_out = np.zeros((b, h_kv, eff_len, d_head), dtype=out_dt)

    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    for bi in range(b):
        cur_len = min(eff_len, int(sl_np[bi])) if seq_len is None else eff_len
        for t in range(cur_len):
            p_idx = int(bt_np[bi, t // ps])
            s_idx = t % ps
            kw = kp_np[p_idx, :, s_idx, :]  # [H_kv, n_words]
            vw = vp_np[p_idx, :, s_idx, :]
            knibs = ((kw[..., None] >> shifts) & np.uint32(0xF)).reshape(h_kv, n_words * 8)
            vnibs = ((vw[..., None] >> shifts) & np.uint32(0xF)).reshape(h_kv, n_words * 8)
            kd = lut[knibs]
            vd = lut[vnibs]
            ks_rep = np.repeat(ks_np[p_idx, :, s_idx, :], gs, axis=-1)
            vs_rep = np.repeat(vs_np[p_idx, :, s_idx, :], gs, axis=-1)
            k_out[bi, :, t, :] = (kd * ks_rep).astype(out_dt)
            v_out[bi, :, t, :] = (vd * vs_rep).astype(out_dt)

    if is_t:
        torch = _get_torch()
        tdt = torch.float64 if as_float64 else torch.float32
        return torch.from_numpy(k_out).to(dtype=tdt), torch.from_numpy(v_out).to(dtype=tdt)
    return k_out, v_out


# =============================================================================
# Section 3: Real Blackwell PTX 8.7/8.8 Kernels (0 B SMEM, 0 Barriers, 0 B Spill!)
# =============================================================================
def _emit_warp_bfly_sum_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """Emit 5-step full-warp `shfl.sync.bfly.b32` FP32 sum reduction (0 SMEM, 0 barriers)."""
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


def _emit_load_q_block(
    e_per_lane: int,
    rd_q_f32: str,
    rd_q_bf16: str,
    p_q_bf16: str,
) -> list[str]:
    """Load `e_per_lane` query elements into `%fq_0 .. %fq_{E-1}` from FP32 or BF16."""
    lines = [
        f"    @!{p_q_bf16} bra L_LOAD_Q_F32;",
    ]
    for i in range(e_per_lane):
        lines.extend(
            [
                f"    ld.global.u16 %r_t0, [{rd_q_bf16} + {i * 2}];",
                "    shl.b32 %r_t0, %r_t0, 16;",
                f"    mov.b32 %fq_{i}, %r_t0;",
            ]
        )
    lines.extend(
        [
            "    bra L_LOAD_Q_DONE;",
            "L_LOAD_Q_F32:",
        ]
    )
    if e_per_lane == 4:
        lines.append(f"    ld.global.v4.f32 {{%fq_0, %fq_1, %fq_2, %fq_3}}, [{rd_q_f32}];")
    elif e_per_lane == 8:
        lines.append(f"    ld.global.v4.f32 {{%fq_0, %fq_1, %fq_2, %fq_3}}, [{rd_q_f32}];")
        lines.append(f"    ld.global.v4.f32 {{%fq_4, %fq_5, %fq_6, %fq_7}}, [{rd_q_f32} + 16];")
    else:
        lines.append(f"    ld.global.v2.f32 {{%fq_0, %fq_1}}, [{rd_q_f32}];")
    lines.append("L_LOAD_Q_DONE:")
    return lines


def _emit_store_output_epilogue(
    e_per_lane: int,
    d_head: int,
) -> list[str]:
    """Emit Split-KV partial store OR direct normalized FP32/BF16 output store."""
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    lines: list[str] = [
        "L_STORE:",
        "    // bh_q = b * H_q + h_q",
        "    mad.lo.u32 %r_bhq, %r_b, %r_h_q, %r_h_q_id;",
        "    and.b32 %r_t0, %r_flags, 4;",
        "    setp.ne.u32 %p_partial, %r_t0, 0;",
        "    @!%p_partial bra L_STORE_DIRECT;",
        "",
        "    // Split-KV partial write: idx = bh_q * split_k + split_id",
        "    mul.wide.u32 %rd_t0, %r_bhq, %r_split_k;",
        "    cvt.u64.u32 %rd_t1, %r_split_id;",
        "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
        "    setp.eq.u32 %p_l0, %r_lane, 0;",
        "    @!%p_l0 bra L_STORE_PARTIAL_O;",
        "    shl.b64 %rd_t2, %rd_t0, 2;",
        "    add.u64 %rd_t3, %rd_pm, %rd_t2;",
        "    add.u64 %rd_t4, %rd_pl, %rd_t2;",
        "    st.global.f32 [%rd_t3], %f_m;",
        "    st.global.f32 [%rd_t4], %f_l;",
        "L_STORE_PARTIAL_O:",
        f"    mul.lo.u64 %rd_t2, %rd_t0, {d_head};",
        f"    mul.wide.u32 %rd_t3, %r_lane, {e_per_lane};",
        "    add.u64 %rd_t2, %rd_t2, %rd_t3;",
        "    shl.b64 %rd_t2, %rd_t2, 2;",
        "    add.u64 %rd_t2, %rd_po, %rd_t2;",
    ]
    if e_per_lane == 4:
        lines.append("    st.global.v4.f32 [%rd_t2], {%fo_0, %fo_1, %fo_2, %fo_3};")
    elif e_per_lane == 8:
        lines.append("    st.global.v4.f32 [%rd_t2], {%fo_0, %fo_1, %fo_2, %fo_3};")
        lines.append("    st.global.v4.f32 [%rd_t2 + 16], {%fo_4, %fo_5, %fo_6, %fo_7};")
    else:
        lines.append("    st.global.v2.f32 [%rd_t2], {%fo_0, %fo_1};")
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
            "    and.b32 %r_t0, %r_flags, 2;",
            "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
            f"    mul.wide.u32 %rd_t0, %r_bhq, {d_head};",
            f"    mul.wide.u32 %rd_t1, %r_lane, {e_per_lane};",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    @%p_out_bf16 bra L_STORE_DIRECT_BF16;",
            "    shl.b64 %rd_t2, %rd_t0, 2;",
            "    add.u64 %rd_t2, %rd_po, %rd_t2;",
        ]
    )
    if e_per_lane == 4:
        lines.append("    st.global.v4.f32 [%rd_t2], {%fo_0, %fo_1, %fo_2, %fo_3};")
    elif e_per_lane == 8:
        lines.append("    st.global.v4.f32 [%rd_t2], {%fo_0, %fo_1, %fo_2, %fo_3};")
        lines.append("    st.global.v4.f32 [%rd_t2 + 16], {%fo_4, %fo_5, %fo_6, %fo_7};")
    else:
        lines.append("    st.global.v2.f32 [%rd_t2], {%fo_0, %fo_1};")
    lines.extend(
        [
            "    bra L_EXIT;",
            "L_STORE_DIRECT_BF16:",
            "    shl.b64 %rd_t2, %rd_t0, 1;",
            "    add.u64 %rd_t2, %rd_po, %rd_t2;",
        ]
    )
    for i in range(e_per_lane):
        lines.extend(
            [
                f"    cvt.rn.bf16.f32 %h_d0, %fo_{i};",
                f"    st.global.u16 [%rd_t2 + {i * 2}], %h_d0;",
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
    return lines


def _emit_fp8_dot_4(r_kword: str, f_ks: str, f_dot_out: str, q_offset: int = 0) -> list[str]:
    """Decode 4 FP8 E4M3fn values via native `cvt.rn.f16x2.e4m3x2` & dot against 4 Q regs."""
    q0, q1, q2, q3 = (f"%fq_{q_offset + i}" for i in range(4))
    return [
        f"    mov.b32 {{%h_p0, %h_p1}}, {r_kword};",
        "    cvt.rn.f16x2.e4m3x2 %r_h01, %h_p0;",
        "    cvt.rn.f16x2.e4m3x2 %r_h23, %h_p1;",
        "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
        "    cvt.f32.f16 %fk_0, %h_d0;",
        "    cvt.f32.f16 %fk_1, %h_d1;",
        "    mov.b32 {%h_d0, %h_d1}, %r_h23;",
        "    cvt.f32.f16 %fk_2, %h_d0;",
        "    cvt.f32.f16 %fk_3, %h_d1;",
        f"    mul.rn.f32 %f_d0, %fk_0, {q0};",
        f"    fma.rn.f32 %f_d0, %fk_1, {q1}, %f_d0;",
        f"    fma.rn.f32 %f_d0, %fk_2, {q2}, %f_d0;",
        f"    fma.rn.f32 %f_d0, %fk_3, {q3}, %f_d0;",
        f"    mul.rn.f32 {f_dot_out}, %f_d0, {f_ks};",
    ]


def _emit_fp8_v_acc_4(r_vword: str, f_wv: str, o_offset: int = 0) -> list[str]:
    """Decode 4 FP8 E4M3fn V values via `cvt.rn.f16x2.e4m3x2` & accumulate `o += wv * v`."""
    o0, o1, o2, o3 = (f"%fo_{o_offset + i}" for i in range(4))
    return [
        f"    mov.b32 {{%h_p0, %h_p1}}, {r_vword};",
        "    cvt.rn.f16x2.e4m3x2 %r_h01, %h_p0;",
        "    cvt.rn.f16x2.e4m3x2 %r_h23, %h_p1;",
        "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
        "    cvt.f32.f16 %fk_0, %h_d0;",
        "    cvt.f32.f16 %fk_1, %h_d1;",
        "    mov.b32 {%h_d0, %h_d1}, %r_h23;",
        "    cvt.f32.f16 %fk_2, %h_d0;",
        "    cvt.f32.f16 %fk_3, %h_d1;",
        f"    fma.rn.f32 {o0}, {f_wv}, %fk_0, {o0};",
        f"    fma.rn.f32 {o1}, {f_wv}, %fk_1, {o1};",
        f"    fma.rn.f32 {o2}, {f_wv}, %fk_2, {o2};",
        f"    fma.rn.f32 {o3}, {f_wv}, %fk_3, {o3};",
    ]


def emit_flash_decode_fp8_kv_ptx(
    *,
    arch: str = DEFAULT_ARCH,
    ptx_version: str | None = None,
    head_dim: int = DEFAULT_HEAD_DIM,
) -> str:
    """Emit Kernel 1: `hlx_flash_decode_fp8_kv_f32` (Blackwell PTX 8.7/8.8, 0 B spill).

    Paged GQA Split-KV Online-Softmax Flash-Decode reading packed `FP8 E4M3fn` K/V pages
    directly into registers via native Blackwell `cvt.rn.f16x2.e4m3x2` + per-block FP16
    scales with ZERO intermediate HBM BF16 KV dequantization, `0 B` SMEM, and `0` barriers.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported SM arch {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    d_head = _validate_head_dim(head_dim)
    e_per_lane = d_head // 32
    d_shift = int(round(math.log2(d_head)))
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)

    c_zero = _f32_hex(0.0)
    c_neg_inf = "0fFF800000"  # IEEE-754 -inf

    fq_decls = ", ".join(f"%fq_{i}" for i in range(e_per_lane))
    fo_decls = ", ".join(f"%fo_{i}" for i in range(e_per_lane))

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 39E Kernel 1: Paged GQA Split-KV FP8-E4M3fn Flash-Decode (D={d_head}, 0 B SMEM/lmem)",
        "// Native Blackwell `cvt.rn.f16x2.e4m3x2` direct register decode, CUDAGraph-capturable",
        ".visible .entry hlx_flash_decode_fp8_kv_f32(",
        "    .param .u64 p_q,",
        "    .param .u64 p_k_pages,",
        "    .param .u64 p_v_pages,",
        "    .param .u64 p_k_scales,",
        "    .param .u64 p_v_scales,",
        "    .param .u64 p_block_table,",
        "    .param .u64 p_seq_lens,",
        "    .param .u64 p_partial_m,",
        "    .param .u64 p_partial_l,",
        "    .param .u64 p_partial_o,",
        "    .param .u32 p_h_q,",
        "    .param .u32 p_h_kv,",
        "    .param .u32 p_page_size,",
        "    .param .u32 p_max_pages,",
        "    .param .u32 p_split_k,",
        "    .param .u32 p_n_groups,",
        "    .param .u32 p_group_shift,",
        "    .param .f32 p_scale,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .reg .pred %p_guard, %p_q_bf16, %p_out_bf16, %p_partial, %p_l0, %p_lpos, %p_u, %p_loop;",
        "    .reg .b16 %h_p0, %h_p1, %h_d0, %h_d1, %h_ks0, %h_vs0, %h_ks1, %h_vs1;",
        "    .reg .b32 %r_h_q, %r_h_kv, %r_page_size, %r_max_pages, %r_split_k, %r_n_groups;",
        "    .reg .b32 %r_group_shift, %r_flags, %r_split_id, %r_kv_tile, %r_b, %r_tid, %r_ntid;",
        "    .reg .b32 %r_warp, %r_lane, %r_wcta, %r_gqa, %r_qtiles, %r_h_kv_id, %r_qtile;",
        "    .reg .b32 %r_local_q, %r_h_q_id, %r_bhq, %r_seq_len, %r_chunk, %r_start, %r_end;",
        "    .reg .b32 %r_tok, %r_page_idx, %r_slot, %r_phys_page, %r_sleft, %r_tleft, %r_nrun;",
        "    .reg .b32 %r_gidx, %r_k0, %r_v0, %r_k1, %r_v1, %r_h01, %r_h23, %r_t0, %r_t1;",
        "    .reg .b32 %r_srow_bytes, %r_srow2_bytes, %r_soff_bytes;",
        "    .reg .b64 %rd_q, %rd_kp_base, %rd_vp_base, %rd_ks_base, %rd_vs_base, %rd_bt, %rd_sl;",
        "    .reg .b64 %rd_pm, %rd_pl, %rd_po, %rd_kp, %rd_vp, %rd_ks, %rd_vs, %rd_row;",
        "    .reg .b64 %rd_t0, %rd_t1, %rd_t2, %rd_t3, %rd_t4, %rd_srow, %rd_srow2, %rd_lane_k;",
        f"    .reg .f32 {fq_decls};",
        f"    .reg .f32 {fo_decls};",
        "    .reg .f32 %f_scale, %f_m, %f_l, %f_mnew, %f_mpair, %f_dx, %f_alpha, %f_p0, %f_p1;",
        "    .reg .f32 %f_ks0, %f_vs0, %f_ks1, %f_vs1, %f_dot0, %f_dot1, %f_d0, %f_d1;",
        "    .reg .f32 %f_wv0, %f_wv1, %f_peer, %f_invl, %fk_0, %fk_1, %fk_2, %fk_3;",
        "",
        "    ld.param.u64 %rd_q, [p_q];",
        "    ld.param.u64 %rd_kp_base, [p_k_pages];",
        "    ld.param.u64 %rd_vp_base, [p_v_pages];",
        "    ld.param.u64 %rd_ks_base, [p_k_scales];",
        "    ld.param.u64 %rd_vs_base, [p_v_scales];",
        "    ld.param.u64 %rd_bt, [p_block_table];",
        "    ld.param.u64 %rd_sl, [p_seq_lens];",
        "    ld.param.u64 %rd_pm, [p_partial_m];",
        "    ld.param.u64 %rd_pl, [p_partial_l];",
        "    ld.param.u64 %rd_po, [p_partial_o];",
        "    ld.param.u32 %r_h_q, [p_h_q];",
        "    ld.param.u32 %r_h_kv, [p_h_kv];",
        "    ld.param.u32 %r_page_size, [p_page_size];",
        "    ld.param.u32 %r_max_pages, [p_max_pages];",
        "    ld.param.u32 %r_split_k, [p_split_k];",
        "    ld.param.u32 %r_n_groups, [p_n_groups];",
        "    ld.param.u32 %r_group_shift, [p_group_shift];",
        "    ld.param.f32 %f_scale, [p_scale];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_split_id, %ctaid.x;",
        "    mov.u32 %r_kv_tile, %ctaid.y;",
        "    mov.u32 %r_b, %ctaid.z;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_wcta, %r_ntid, 5;",
        "",
        "    // GQA head mapping: 1 CTA owns (h_kv, q_tile, split_id, b), 1 warp per Q head",
        "    div.u32 %r_gqa, %r_h_q, %r_h_kv;",
        "    add.u32 %r_t0, %r_gqa, %r_wcta;",
        "    sub.u32 %r_t0, %r_t0, 1;",
        "    div.u32 %r_qtiles, %r_t0, %r_wcta;",
        "    div.u32 %r_h_kv_id, %r_kv_tile, %r_qtiles;",
        "    rem.u32 %r_qtile, %r_kv_tile, %r_qtiles;",
        "    mad.lo.u32 %r_local_q, %r_qtile, %r_wcta, %r_warp;",
        "    setp.ge.u32 %p_guard, %r_local_q, %r_gqa;",
        "    @%p_guard bra L_EXIT;",
        "    setp.ge.u32 %p_guard, %r_h_kv_id, %r_h_kv;",
        "    @%p_guard bra L_EXIT;",
        "    mad.lo.u32 %r_h_q_id, %r_h_kv_id, %r_gqa, %r_local_q;",
        "",
        "    // Initialize online softmax state (m = -inf, l = 0, o = 0)",
        f"    mov.f32 %f_m, {c_neg_inf};",
        f"    mov.f32 %f_l, {c_zero};",
    ]
    for i in range(e_per_lane):
        lines.append(f"    mov.f32 %fo_{i}, {c_zero};")

    lines.extend(
        [
            "",
            "    // Read GPU-resident seq_len[b] (100% CUDAGraph-capturable!)",
            "    mul.wide.u32 %rd_t0, %r_b, 4;",
            "    add.u64 %rd_t0, %rd_sl, %rd_t0;",
            "    ld.global.s32 %r_seq_len, [%rd_t0];",
            "    setp.le.s32 %p_guard, %r_seq_len, 0;",
            "    @%p_guard bra L_STORE;",
            "",
            "    // Balanced Split-KV token range [split_start, split_end)",
            "    add.u32 %r_t0, %r_seq_len, %r_split_k;",
            "    sub.u32 %r_t0, %r_t0, 1;",
            "    div.u32 %r_chunk, %r_t0, %r_split_k;",
            "    mul.lo.u32 %r_start, %r_split_id, %r_chunk;",
            "    setp.ge.u32 %p_guard, %r_start, %r_seq_len;",
            "    @%p_guard bra L_STORE;",
            "    add.u32 %r_end, %r_start, %r_chunk;",
            "    min.u32 %r_end, %r_end, %r_seq_len;",
            "",
            "    // Load Q[b, h_q, lane*E .. lane*E + E - 1] once into registers",
            "    mad.lo.u32 %r_bhq, %r_b, %r_h_q, %r_h_q_id;",
            f"    mul.wide.u32 %rd_t0, %r_bhq, {d_head};",
            f"    mul.wide.u32 %rd_t1, %r_lane, {e_per_lane};",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    shl.b64 %rd_t1, %rd_t0, 2;",
            "    add.u64 %rd_t1, %rd_q, %rd_t1;",
            "    shl.b64 %rd_t2, %rd_t0, 1;",
            "    add.u64 %rd_t2, %rd_q, %rd_t2;",
            "    and.b32 %r_t0, %r_flags, 1;",
            "    setp.ne.u32 %p_q_bf16, %r_t0, 0;",
        ]
    )
    lines.extend(_emit_load_q_block(e_per_lane, "%rd_t1", "%rd_t2", "%p_q_bf16"))

    lines.extend(
        [
            "",
            "    // Precompute lane byte offsets & scale row strides",
            f"    mul.wide.u32 %rd_lane_k, %r_lane, {e_per_lane};",
            "    shr.u32 %r_gidx, %r_lane, %r_group_shift;",
            "    shl.b32 %r_soff_bytes, %r_gidx, 1;",
            "    shl.b32 %r_srow_bytes, %r_n_groups, 1;",
            "    shl.b32 %r_srow2_bytes, %r_n_groups, 2;",
            "    cvt.u64.u32 %rd_srow, %r_srow_bytes;",
            "    cvt.u64.u32 %rd_srow2, %r_srow2_bytes;",
            "",
            "    // Page-outer / slot-inner loop (ZERO div/rem in inner token loop!)",
            "    mov.u32 %r_tok, %r_start;",
            "    div.u32 %r_page_idx, %r_start, %r_page_size;",
            "    rem.u32 %r_slot, %r_start, %r_page_size;",
            "    // block_table row pointer for batch b",
            "    mul.wide.u32 %rd_t0, %r_b, %r_max_pages;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_bt, %rd_bt, %rd_t0;",
            "",
            "L_PAGE_LOOP:",
            "    setp.ge.u32 %p_loop, %r_tok, %r_end;",
            "    @%p_loop bra L_STORE;",
            "    mul.wide.u32 %rd_t0, %r_page_idx, 4;",
            "    add.u64 %rd_t0, %rd_bt, %rd_t0;",
            "    ld.global.u32 %r_phys_page, [%rd_t0];",
            "    sub.u32 %r_sleft, %r_page_size, %r_slot;",
            "    sub.u32 %r_tleft, %r_end, %r_tok;",
            "    min.u32 %r_nrun, %r_sleft, %r_tleft;",
            "",
            "    // 64-bit token row index = (phys_page * H_kv + h_kv) * page_size + slot",
            "    mul.wide.u32 %rd_row, %r_phys_page, %r_h_kv;",
            "    cvt.u64.u32 %rd_t0, %r_h_kv_id;",
            "    add.u64 %rd_row, %rd_row, %rd_t0;",
            "    cvt.u64.u32 %rd_t0, %r_page_size;",
            "    mul.lo.u64 %rd_row, %rd_row, %rd_t0;",
            "    cvt.u64.u32 %rd_t0, %r_slot;",
            "    add.u64 %rd_row, %rd_row, %rd_t0;",
            "",
            f"    shl.b64 %rd_t1, %rd_row, {d_shift};",
            "    add.u64 %rd_t1, %rd_t1, %rd_lane_k;",
            "    add.u64 %rd_kp, %rd_kp_base, %rd_t1;",
            "    add.u64 %rd_vp, %rd_vp_base, %rd_t1;",
            "    mul.lo.u64 %rd_t2, %rd_row, %rd_srow;",
            "    cvt.u64.u32 %rd_t3, %r_soff_bytes;",
            "    add.u64 %rd_t2, %rd_t2, %rd_t3;",
            "    add.u64 %rd_ks, %rd_ks_base, %rd_t2;",
            "    add.u64 %rd_vs, %rd_vs_base, %rd_t2;",
        ]
    )

    if d_head == 128:
        # 2-token ILP unrolled inner loop (issues 4 coalesced 128B loads in parallel + 1 rescale/2 toks!)
        lines.extend(
            [
                "",
                "L_TOK2_LOOP:",
                "    setp.lt.u32 %p_loop, %r_nrun, 2;",
                "    @%p_loop bra L_TOK1_TAIL;",
                "    ld.global.u32 %r_k0, [%rd_kp];",
                "    ld.global.u32 %r_v0, [%rd_vp];",
                "    ld.global.u32 %r_k1, [%rd_kp + 128];",
                "    ld.global.u32 %r_v1, [%rd_vp + 128];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    add.u64 %rd_t0, %rd_ks, %rd_srow;",
                "    add.u64 %rd_t1, %rd_vs, %rd_srow;",
                "    ld.global.u16 %h_ks1, [%rd_t0];",
                "    ld.global.u16 %h_vs1, [%rd_t1];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
                "    cvt.f32.f16 %f_ks1, %h_ks1;",
                "    cvt.f32.f16 %f_vs1, %h_vs1;",
            ]
        )
        lines.extend(_emit_fp8_dot_4("%r_k0", "%f_ks0", "%f_dot0", 0))
        lines.extend(_emit_fp8_dot_4("%r_k1", "%f_ks1", "%f_dot1", 0))
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot1", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    mul.rn.f32 %f_dot1, %f_dot1, %f_scale;",
                "    max.f32 %f_mpair, %f_dot0, %f_dot1;",
                "    max.f32 %f_mnew, %f_m, %f_mpair;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot1, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p1", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    add.rn.f32 %f_l, %f_l, %f_p1;",
                "    mov.f32 %f_m, %f_mnew;",
                "    mul.rn.f32 %fo_0, %fo_0, %f_alpha;",
                "    mul.rn.f32 %fo_1, %fo_1, %f_alpha;",
                "    mul.rn.f32 %fo_2, %fo_2, %f_alpha;",
                "    mul.rn.f32 %fo_3, %fo_3, %f_alpha;",
                "    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;",
                "    mul.rn.f32 %f_wv1, %f_p1, %f_vs1;",
            ]
        )
        lines.extend(_emit_fp8_v_acc_4("%r_v0", "%f_wv0", 0))
        lines.extend(_emit_fp8_v_acc_4("%r_v1", "%f_wv1", 0))
        lines.extend(
            [
                "    add.u64 %rd_kp, %rd_kp, 256;",
                "    add.u64 %rd_vp, %rd_vp, 256;",
                "    add.u64 %rd_ks, %rd_ks, %rd_srow2;",
                "    add.u64 %rd_vs, %rd_vs, %rd_srow2;",
                "    sub.u32 %r_nrun, %r_nrun, 2;",
                "    add.u32 %r_tok, %r_tok, 2;",
                "    bra L_TOK2_LOOP;",
                "",
                "L_TOK1_TAIL:",
                "    setp.eq.u32 %p_loop, %r_nrun, 0;",
                "    @%p_loop bra L_NEXT_PAGE;",
                "    ld.global.u32 %r_k0, [%rd_kp];",
                "    ld.global.u32 %r_v0, [%rd_vp];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
            ]
        )
        lines.extend(_emit_fp8_dot_4("%r_k0", "%f_ks0", "%f_dot0", 0))
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    max.f32 %f_mnew, %f_m, %f_dot0;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    mov.f32 %f_m, %f_mnew;",
                "    mul.rn.f32 %fo_0, %fo_0, %f_alpha;",
                "    mul.rn.f32 %fo_1, %fo_1, %f_alpha;",
                "    mul.rn.f32 %fo_2, %fo_2, %f_alpha;",
                "    mul.rn.f32 %fo_3, %fo_3, %f_alpha;",
                "    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;",
            ]
        )
        lines.extend(_emit_fp8_v_acc_4("%r_v0", "%f_wv0", 0))
        lines.append("    add.u32 %r_tok, %r_tok, 1;")
    elif d_head == 256:
        # 8 FP8 elements/lane (256 B/token = 2 coalesced 128B transactions)
        lines.extend(
            [
                "",
                "L_TOK1_LOOP:",
                "    setp.eq.u32 %p_loop, %r_nrun, 0;",
                "    @%p_loop bra L_NEXT_PAGE;",
                "    ld.global.v2.u32 {%r_k0, %r_k1}, [%rd_kp];",
                "    ld.global.v2.u32 {%r_v0, %r_v1}, [%rd_vp];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
            ]
        )
        lines.extend(_emit_fp8_dot_4("%r_k0", "%f_ks0", "%f_dot0", 0))
        lines.extend(_emit_fp8_dot_4("%r_k1", "%f_ks0", "%f_dot1", 4))
        lines.append("    add.rn.f32 %f_dot0, %f_dot0, %f_dot1;")
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    max.f32 %f_mnew, %f_m, %f_dot0;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    mov.f32 %f_m, %f_mnew;",
            ]
        )
        for i in range(8):
            lines.append(f"    mul.rn.f32 %fo_{i}, %fo_{i}, %f_alpha;")
        lines.append("    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;")
        lines.extend(_emit_fp8_v_acc_4("%r_v0", "%f_wv0", 0))
        lines.extend(_emit_fp8_v_acc_4("%r_v1", "%f_wv0", 4))
        lines.extend(
            [
                "    add.u64 %rd_kp, %rd_kp, 256;",
                "    add.u64 %rd_vp, %rd_vp, 256;",
                "    add.u64 %rd_ks, %rd_ks, %rd_srow;",
                "    add.u64 %rd_vs, %rd_vs, %rd_srow;",
                "    sub.u32 %r_nrun, %r_nrun, 1;",
                "    add.u32 %r_tok, %r_tok, 1;",
                "    bra L_TOK1_LOOP;",
            ]
        )
    else:
        # d_head == 64: 2 FP8 elements/lane (64 B/token coalesced)
        lines.extend(
            [
                "",
                "L_TOK1_LOOP:",
                "    setp.eq.u32 %p_loop, %r_nrun, 0;",
                "    @%p_loop bra L_NEXT_PAGE;",
                "    ld.global.u16 %h_p0, [%rd_kp];",
                "    ld.global.u16 %h_p1, [%rd_vp];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h01, %h_p0;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
                "    cvt.f32.f16 %fk_0, %h_d0;",
                "    cvt.f32.f16 %fk_1, %h_d1;",
                "    mul.rn.f32 %f_d0, %fk_0, %fq_0;",
                "    fma.rn.f32 %f_d0, %fk_1, %fq_1, %f_d0;",
                "    mul.rn.f32 %f_dot0, %f_d0, %f_ks0;",
            ]
        )
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    max.f32 %f_mnew, %f_m, %f_dot0;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    mov.f32 %f_m, %f_mnew;",
                "    mul.rn.f32 %fo_0, %fo_0, %f_alpha;",
                "    mul.rn.f32 %fo_1, %fo_1, %f_alpha;",
                "    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h23, %h_p1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h23;",
                "    cvt.f32.f16 %fk_0, %h_d0;",
                "    cvt.f32.f16 %fk_1, %h_d1;",
                "    fma.rn.f32 %fo_0, %f_wv0, %fk_0, %fo_0;",
                "    fma.rn.f32 %fo_1, %f_wv0, %fk_1, %fo_1;",
                "    add.u64 %rd_kp, %rd_kp, 64;",
                "    add.u64 %rd_vp, %rd_vp, 64;",
                "    add.u64 %rd_ks, %rd_ks, %rd_srow;",
                "    add.u64 %rd_vs, %rd_vs, %rd_srow;",
                "    sub.u32 %r_nrun, %r_nrun, 1;",
                "    add.u32 %r_tok, %r_tok, 1;",
                "    bra L_TOK1_LOOP;",
            ]
        )

    lines.extend(
        [
            "",
            "L_NEXT_PAGE:",
            "    add.u32 %r_page_idx, %r_page_idx, 1;",
            "    mov.u32 %r_slot, 0;",
            "    bra L_PAGE_LOOP;",
            "",
        ]
    )
    lines.extend(_emit_store_output_epilogue(e_per_lane, d_head))
    return "\n".join(lines)


def _emit_nvfp4_unpack4_prmt(r_nib4: str) -> list[str]:
    """Unpack 4 signed E2M1 nibbles (low 16 bits of `r_nib4`) -> `%fk_0..%fk_3` via `prmt.b32`."""
    return [
        f"    and.b32 %r_mag, {r_nib4}, 0x00007777;",
        "    prmt.b32 %r_hi4, %r_lut_lo, %r_lut_hi, %r_mag;",
        "    prmt.b32 %r_h01, %r_hi4, %r_zero, 0x1404;",
        "    prmt.b32 %r_h23, %r_hi4, %r_zero, 0x3424;",
        f"    and.b32 %r_s0, {r_nib4}, 0x00000088;",
        "    mul.lo.u32 %r_s0, %r_s0, 0x01001000;",
        "    and.b32 %r_s0, %r_s0, 0x80008000;",
        "    or.b32 %r_h01, %r_h01, %r_s0;",
        f"    and.b32 %r_s1, {r_nib4}, 0x00008800;",
        "    mul.lo.u32 %r_s1, %r_s1, 0x00010010;",
        "    and.b32 %r_s1, %r_s1, 0x80008000;",
        "    or.b32 %r_h23, %r_h23, %r_s1;",
        "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
        "    cvt.f32.f16 %fk_0, %h_d0;",
        "    cvt.f32.f16 %fk_1, %h_d1;",
        "    mov.b32 {%h_d0, %h_d1}, %r_h23;",
        "    cvt.f32.f16 %fk_2, %h_d0;",
        "    cvt.f32.f16 %fk_3, %h_d1;",
    ]


def _emit_nvfp4_dot_4(r_nib4: str, f_ks: str, f_dot_out: str, q_offset: int = 0) -> list[str]:
    q0, q1, q2, q3 = (f"%fq_{q_offset + i}" for i in range(4))
    lines = _emit_nvfp4_unpack4_prmt(r_nib4)
    lines.extend(
        [
            f"    mul.rn.f32 %f_d0, %fk_0, {q0};",
            f"    fma.rn.f32 %f_d0, %fk_1, {q1}, %f_d0;",
            f"    fma.rn.f32 %f_d0, %fk_2, {q2}, %f_d0;",
            f"    fma.rn.f32 %f_d0, %fk_3, {q3}, %f_d0;",
            f"    mul.rn.f32 {f_dot_out}, %f_d0, {f_ks};",
        ]
    )
    return lines


def _emit_nvfp4_v_acc_4(r_nib4: str, f_wv: str, o_offset: int = 0) -> list[str]:
    o0, o1, o2, o3 = (f"%fo_{o_offset + i}" for i in range(4))
    lines = _emit_nvfp4_unpack4_prmt(r_nib4)
    lines.extend(
        [
            f"    fma.rn.f32 {o0}, {f_wv}, %fk_0, {o0};",
            f"    fma.rn.f32 {o1}, {f_wv}, %fk_1, {o1};",
            f"    fma.rn.f32 {o2}, {f_wv}, %fk_2, {o2};",
            f"    fma.rn.f32 {o3}, {f_wv}, %fk_3, {o3};",
        ]
    )
    return lines


def emit_flash_decode_nvfp4_kv_ptx(
    *,
    arch: str = DEFAULT_ARCH,
    ptx_version: str | None = None,
    head_dim: int = DEFAULT_HEAD_DIM,
) -> str:
    """Emit Kernel 2: `hlx_flash_decode_nvfp4_kv_f32` (Blackwell PTX 8.7/8.8, 0 B spill).

    Paged GQA Split-KV Online-Softmax Flash-Decode reading packed `NVFP4 (E2M1)` nibbles
    (`uint32` = 8 values!) directly into registers via pure-register `prmt.b32` nibble
    unpack + group-16 FP16 scales with 128-byte coalesced 2-token warp loads, ZERO HBM
    dequant materialization, `0 B` SMEM, and `0` barriers.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported SM arch {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    d_head = _validate_head_dim(head_dim)
    e_per_lane = d_head // 32
    row_bytes = d_head // 2
    row_shift = int(round(math.log2(row_bytes)))
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)

    c_zero = _f32_hex(0.0)
    c_neg_inf = "0fFF800000"

    fq_decls = ", ".join(f"%fq_{i}" for i in range(e_per_lane))
    fo_decls = ", ".join(f"%fo_{i}" for i in range(e_per_lane))

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 39E Kernel 2: Paged GQA Split-KV NVFP4-E2M1 Flash-Decode (D={d_head}, 0 B SMEM/lmem)",
        "// Pure-register `prmt.b32` E2M1 nibble unpack + group-16 FP16 scales, CUDAGraph-capturable",
        ".visible .entry hlx_flash_decode_nvfp4_kv_f32(",
        "    .param .u64 p_q,",
        "    .param .u64 p_k_pages,",
        "    .param .u64 p_v_pages,",
        "    .param .u64 p_k_scales,",
        "    .param .u64 p_v_scales,",
        "    .param .u64 p_block_table,",
        "    .param .u64 p_seq_lens,",
        "    .param .u64 p_partial_m,",
        "    .param .u64 p_partial_l,",
        "    .param .u64 p_partial_o,",
        "    .param .u32 p_h_q,",
        "    .param .u32 p_h_kv,",
        "    .param .u32 p_page_size,",
        "    .param .u32 p_max_pages,",
        "    .param .u32 p_split_k,",
        "    .param .u32 p_n_groups,",
        "    .param .u32 p_group_shift,",
        "    .param .f32 p_scale,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .reg .pred %p_guard, %p_q_bf16, %p_out_bf16, %p_partial, %p_l0, %p_lpos, %p_u, %p_loop;",
        "    .reg .b16 %h_d0, %h_d1, %h_ks0, %h_vs0, %h_ks1, %h_vs1;",
        "    .reg .b32 %r_h_q, %r_h_kv, %r_page_size, %r_max_pages, %r_split_k, %r_n_groups;",
        "    .reg .b32 %r_group_shift, %r_flags, %r_split_id, %r_kv_tile, %r_b, %r_tid, %r_ntid;",
        "    .reg .b32 %r_warp, %r_lane, %r_wcta, %r_gqa, %r_qtiles, %r_h_kv_id, %r_qtile;",
        "    .reg .b32 %r_local_q, %r_h_q_id, %r_bhq, %r_seq_len, %r_chunk, %r_start, %r_end;",
        "    .reg .b32 %r_tok, %r_page_idx, %r_slot, %r_phys_page, %r_sleft, %r_tleft, %r_nrun;",
        "    .reg .b32 %r_gidx, %r_k01, %r_v01, %r_kw0, %r_kw1, %r_vw0, %r_vw1;",
        "    .reg .b32 %r_lut_lo, %r_lut_hi, %r_zero, %r_mag, %r_hi4, %r_h01, %r_h23;",
        "    .reg .b32 %r_s0, %r_s1, %r_src0, %r_src1, %r_nib_shift, %r_t0, %r_t1;",
        "    .reg .b32 %r_srow_bytes, %r_srow2_bytes, %r_soff_bytes;",
        "    .reg .b64 %rd_q, %rd_kp_base, %rd_vp_base, %rd_ks_base, %rd_vs_base, %rd_bt, %rd_sl;",
        "    .reg .b64 %rd_pm, %rd_pl, %rd_po, %rd_kp, %rd_vp, %rd_ks, %rd_vs, %rd_row;",
        "    .reg .b64 %rd_t0, %rd_t1, %rd_t2, %rd_t3, %rd_t4, %rd_srow, %rd_srow2;",
        "    .reg .b64 %rd_lane4, %rd_lane_tail;",
        f"    .reg .f32 {fq_decls};",
        f"    .reg .f32 {fo_decls};",
        "    .reg .f32 %f_scale, %f_m, %f_l, %f_mnew, %f_mpair, %f_dx, %f_alpha, %f_p0, %f_p1;",
        "    .reg .f32 %f_ks0, %f_vs0, %f_ks1, %f_vs1, %f_dot0, %f_dot1, %f_d0;",
        "    .reg .f32 %f_wv0, %f_wv1, %f_peer, %f_invl, %fk_0, %fk_1, %fk_2, %fk_3;",
        "",
        "    ld.param.u64 %rd_q, [p_q];",
        "    ld.param.u64 %rd_kp_base, [p_k_pages];",
        "    ld.param.u64 %rd_vp_base, [p_v_pages];",
        "    ld.param.u64 %rd_ks_base, [p_k_scales];",
        "    ld.param.u64 %rd_vs_base, [p_v_scales];",
        "    ld.param.u64 %rd_bt, [p_block_table];",
        "    ld.param.u64 %rd_sl, [p_seq_lens];",
        "    ld.param.u64 %rd_pm, [p_partial_m];",
        "    ld.param.u64 %rd_pl, [p_partial_l];",
        "    ld.param.u64 %rd_po, [p_partial_o];",
        "    ld.param.u32 %r_h_q, [p_h_q];",
        "    ld.param.u32 %r_h_kv, [p_h_kv];",
        "    ld.param.u32 %r_page_size, [p_page_size];",
        "    ld.param.u32 %r_max_pages, [p_max_pages];",
        "    ld.param.u32 %r_split_k, [p_split_k];",
        "    ld.param.u32 %r_n_groups, [p_n_groups];",
        "    ld.param.u32 %r_group_shift, [p_group_shift];",
        "    ld.param.f32 %f_scale, [p_scale];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_split_id, %ctaid.x;",
        "    mov.u32 %r_kv_tile, %ctaid.y;",
        "    mov.u32 %r_b, %ctaid.z;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_wcta, %r_ntid, 5;",
        "",
        "    // GQA head mapping",
        "    div.u32 %r_gqa, %r_h_q, %r_h_kv;",
        "    add.u32 %r_t0, %r_gqa, %r_wcta;",
        "    sub.u32 %r_t0, %r_t0, 1;",
        "    div.u32 %r_qtiles, %r_t0, %r_wcta;",
        "    div.u32 %r_h_kv_id, %r_kv_tile, %r_qtiles;",
        "    rem.u32 %r_qtile, %r_kv_tile, %r_qtiles;",
        "    mad.lo.u32 %r_local_q, %r_qtile, %r_wcta, %r_warp;",
        "    setp.ge.u32 %p_guard, %r_local_q, %r_gqa;",
        "    @%p_guard bra L_EXIT;",
        "    setp.ge.u32 %p_guard, %r_h_kv_id, %r_h_kv;",
        "    @%p_guard bra L_EXIT;",
        "    mad.lo.u32 %r_h_q_id, %r_h_kv_id, %r_gqa, %r_local_q;",
        "",
        "    // Initialize online softmax state",
        f"    mov.f32 %f_m, {c_neg_inf};",
        f"    mov.f32 %f_l, {c_zero};",
    ]
    for i in range(e_per_lane):
        lines.append(f"    mov.f32 %fo_{i}, {c_zero};")

    lines.extend(
        [
            "",
            "    // Read GPU-resident seq_len[b]",
            "    mul.wide.u32 %rd_t0, %r_b, 4;",
            "    add.u64 %rd_t0, %rd_sl, %rd_t0;",
            "    ld.global.s32 %r_seq_len, [%rd_t0];",
            "    setp.le.s32 %p_guard, %r_seq_len, 0;",
            "    @%p_guard bra L_STORE;",
            "",
            "    add.u32 %r_t0, %r_seq_len, %r_split_k;",
            "    sub.u32 %r_t0, %r_t0, 1;",
            "    div.u32 %r_chunk, %r_t0, %r_split_k;",
            "    mul.lo.u32 %r_start, %r_split_id, %r_chunk;",
            "    setp.ge.u32 %p_guard, %r_start, %r_seq_len;",
            "    @%p_guard bra L_STORE;",
            "    add.u32 %r_end, %r_start, %r_chunk;",
            "    min.u32 %r_end, %r_end, %r_seq_len;",
            "",
            "    // Load Q once into registers",
            "    mad.lo.u32 %r_bhq, %r_b, %r_h_q, %r_h_q_id;",
            f"    mul.wide.u32 %rd_t0, %r_bhq, {d_head};",
            f"    mul.wide.u32 %rd_t1, %r_lane, {e_per_lane};",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    shl.b64 %rd_t1, %rd_t0, 2;",
            "    add.u64 %rd_t1, %rd_q, %rd_t1;",
            "    shl.b64 %rd_t2, %rd_t0, 1;",
            "    add.u64 %rd_t2, %rd_q, %rd_t2;",
            "    and.b32 %r_t0, %r_flags, 1;",
            "    setp.ne.u32 %p_q_bf16, %r_t0, 0;",
        ]
    )
    lines.extend(_emit_load_q_block(e_per_lane, "%rd_t1", "%rd_t2", "%p_q_bf16"))

    lines.extend(
        [
            "",
            "    // Pure-register E2M1 FP16 high-byte LUT constants for `prmt.b32`",
            f"    mov.b32 %r_lut_lo, {_E2M1_FP16_HI_LUT_LO};",
            f"    mov.b32 %r_lut_hi, {_E2M1_FP16_HI_LUT_HI};",
            "    mov.b32 %r_zero, 0;",
            "    shr.u32 %r_src0, %r_lane, 1;",
            "    add.u32 %r_src1, %r_src0, 16;",
            "    and.b32 %r_t0, %r_lane, 1;",
            "    shl.b32 %r_nib_shift, %r_t0, 4;",
            "    mul.wide.u32 %rd_lane4, %r_lane, 4;",
            "    mul.wide.u32 %rd_lane_tail, %r_src0, 4;",
            "",
            "    // Scale indexing",
            "    shr.u32 %r_gidx, %r_lane, %r_group_shift;",
            "    shl.b32 %r_soff_bytes, %r_gidx, 1;",
            "    shl.b32 %r_srow_bytes, %r_n_groups, 1;",
            "    shl.b32 %r_srow2_bytes, %r_n_groups, 2;",
            "    cvt.u64.u32 %rd_srow, %r_srow_bytes;",
            "    cvt.u64.u32 %rd_srow2, %r_srow2_bytes;",
            "",
            "    // Page-outer / slot-inner loop",
            "    mov.u32 %r_tok, %r_start;",
            "    div.u32 %r_page_idx, %r_start, %r_page_size;",
            "    rem.u32 %r_slot, %r_start, %r_page_size;",
            "    mul.wide.u32 %rd_t0, %r_b, %r_max_pages;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_bt, %rd_bt, %rd_t0;",
            "",
            "L_PAGE_LOOP:",
            "    setp.ge.u32 %p_loop, %r_tok, %r_end;",
            "    @%p_loop bra L_STORE;",
            "    mul.wide.u32 %rd_t0, %r_page_idx, 4;",
            "    add.u64 %rd_t0, %rd_bt, %rd_t0;",
            "    ld.global.u32 %r_phys_page, [%rd_t0];",
            "    sub.u32 %r_sleft, %r_page_size, %r_slot;",
            "    sub.u32 %r_tleft, %r_end, %r_tok;",
            "    min.u32 %r_nrun, %r_sleft, %r_tleft;",
            "",
            "    mul.wide.u32 %rd_row, %r_phys_page, %r_h_kv;",
            "    cvt.u64.u32 %rd_t0, %r_h_kv_id;",
            "    add.u64 %rd_row, %rd_row, %rd_t0;",
            "    cvt.u64.u32 %rd_t0, %r_page_size;",
            "    mul.lo.u64 %rd_row, %rd_row, %rd_t0;",
            "    cvt.u64.u32 %rd_t0, %r_slot;",
            "    add.u64 %rd_row, %rd_row, %rd_t0;",
            "",
            f"    shl.b64 %rd_t1, %rd_row, {row_shift};",
            "    add.u64 %rd_kp, %rd_kp_base, %rd_t1;",
            "    add.u64 %rd_vp, %rd_vp_base, %rd_t1;",
            "    mul.lo.u64 %rd_t2, %rd_row, %rd_srow;",
            "    cvt.u64.u32 %rd_t3, %r_soff_bytes;",
            "    add.u64 %rd_t2, %rd_t2, %rd_t3;",
            "    add.u64 %rd_ks, %rd_ks_base, %rd_t2;",
            "    add.u64 %rd_vs, %rd_vs_base, %rd_t2;",
        ]
    )

    if d_head == 128:
        # 2-token 128B coalesced warp loads + shfl.sync.idx + pure-register prmt.b32 E2M1 unpack!
        lines.extend(
            [
                "",
                "L_TOK2_LOOP:",
                "    setp.lt.u32 %p_loop, %r_nrun, 2;",
                "    @%p_loop bra L_TOK1_TAIL;",
                "    // 1 single 128-byte coalesced load covers 2 tokens of K (and 2 tokens of V!)",
                "    add.u64 %rd_t0, %rd_kp, %rd_lane4;",
                "    add.u64 %rd_t1, %rd_vp, %rd_lane4;",
                "    ld.global.u32 %r_k01, [%rd_t0];",
                "    ld.global.u32 %r_v01, [%rd_t1];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    add.u64 %rd_t2, %rd_ks, %rd_srow;",
                "    add.u64 %rd_t3, %rd_vs, %rd_srow;",
                "    ld.global.u16 %h_ks1, [%rd_t2];",
                "    ld.global.u16 %h_vs1, [%rd_t3];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
                "    cvt.f32.f16 %f_ks1, %h_ks1;",
                "    cvt.f32.f16 %f_vs1, %h_vs1;",
                "",
                "    // Distribute K words for token 0 & token 1 across warp via shfl.sync.idx",
                "    shfl.sync.idx.b32 %r_kw0, %r_k01, %r_src0, 0x1f, 0xffffffff;",
                "    shfl.sync.idx.b32 %r_kw1, %r_k01, %r_src1, 0x1f, 0xffffffff;",
                "    shr.u32 %r_kw0, %r_kw0, %r_nib_shift;",
                "    shr.u32 %r_kw1, %r_kw1, %r_nib_shift;",
            ]
        )
        lines.extend(_emit_nvfp4_dot_4("%r_kw0", "%f_ks0", "%f_dot0", 0))
        lines.extend(_emit_nvfp4_dot_4("%r_kw1", "%f_ks1", "%f_dot1", 0))
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot1", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    mul.rn.f32 %f_dot1, %f_dot1, %f_scale;",
                "    max.f32 %f_mpair, %f_dot0, %f_dot1;",
                "    max.f32 %f_mnew, %f_m, %f_mpair;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot1, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p1", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    add.rn.f32 %f_l, %f_l, %f_p1;",
                "    mov.f32 %f_m, %f_mnew;",
                "    mul.rn.f32 %fo_0, %fo_0, %f_alpha;",
                "    mul.rn.f32 %fo_1, %fo_1, %f_alpha;",
                "    mul.rn.f32 %fo_2, %fo_2, %f_alpha;",
                "    mul.rn.f32 %fo_3, %fo_3, %f_alpha;",
                "    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;",
                "    mul.rn.f32 %f_wv1, %f_p1, %f_vs1;",
                "",
                "    // Distribute V words & unpack via prmt.b32",
                "    shfl.sync.idx.b32 %r_vw0, %r_v01, %r_src0, 0x1f, 0xffffffff;",
                "    shfl.sync.idx.b32 %r_vw1, %r_v01, %r_src1, 0x1f, 0xffffffff;",
                "    shr.u32 %r_vw0, %r_vw0, %r_nib_shift;",
                "    shr.u32 %r_vw1, %r_vw1, %r_nib_shift;",
            ]
        )
        lines.extend(_emit_nvfp4_v_acc_4("%r_vw0", "%f_wv0", 0))
        lines.extend(_emit_nvfp4_v_acc_4("%r_vw1", "%f_wv1", 0))
        lines.extend(
            [
                "    add.u64 %rd_kp, %rd_kp, 128;",
                "    add.u64 %rd_vp, %rd_vp, 128;",
                "    add.u64 %rd_ks, %rd_ks, %rd_srow2;",
                "    add.u64 %rd_vs, %rd_vs, %rd_srow2;",
                "    sub.u32 %r_nrun, %r_nrun, 2;",
                "    add.u32 %r_tok, %r_tok, 2;",
                "    bra L_TOK2_LOOP;",
                "",
                "L_TOK1_TAIL:",
                "    setp.eq.u32 %p_loop, %r_nrun, 0;",
                "    @%p_loop bra L_NEXT_PAGE;",
                "    add.u64 %rd_t0, %rd_kp, %rd_lane_tail;",
                "    add.u64 %rd_t1, %rd_vp, %rd_lane_tail;",
                "    ld.global.u32 %r_kw0, [%rd_t0];",
                "    ld.global.u32 %r_vw0, [%rd_t1];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
                "    shr.u32 %r_kw0, %r_kw0, %r_nib_shift;",
                "    shr.u32 %r_vw0, %r_vw0, %r_nib_shift;",
            ]
        )
        lines.extend(_emit_nvfp4_dot_4("%r_kw0", "%f_ks0", "%f_dot0", 0))
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    max.f32 %f_mnew, %f_m, %f_dot0;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    mov.f32 %f_m, %f_mnew;",
                "    mul.rn.f32 %fo_0, %fo_0, %f_alpha;",
                "    mul.rn.f32 %fo_1, %fo_1, %f_alpha;",
                "    mul.rn.f32 %fo_2, %fo_2, %f_alpha;",
                "    mul.rn.f32 %fo_3, %fo_3, %f_alpha;",
                "    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;",
            ]
        )
        lines.extend(_emit_nvfp4_v_acc_4("%r_vw0", "%f_wv0", 0))
        lines.append("    add.u32 %r_tok, %r_tok, 1;")
    elif d_head == 256:
        # 8 nibbles = 1 uint32 per lane -> 128B coalesced load per token, zero shuffles!
        lines.extend(
            [
                "",
                "L_TOK1_LOOP:",
                "    setp.eq.u32 %p_loop, %r_nrun, 0;",
                "    @%p_loop bra L_NEXT_PAGE;",
                "    add.u64 %rd_t0, %rd_kp, %rd_lane4;",
                "    add.u64 %rd_t1, %rd_vp, %rd_lane4;",
                "    ld.global.u32 %r_kw0, [%rd_t0];",
                "    ld.global.u32 %r_vw0, [%rd_t1];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
                "    shr.u32 %r_kw1, %r_kw0, 16;",
                "    shr.u32 %r_vw1, %r_vw0, 16;",
            ]
        )
        lines.extend(_emit_nvfp4_dot_4("%r_kw0", "%f_ks0", "%f_dot0", 0))
        lines.extend(_emit_nvfp4_dot_4("%r_kw1", "%f_ks0", "%f_dot1", 4))
        lines.append("    add.rn.f32 %f_dot0, %f_dot0, %f_dot1;")
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    max.f32 %f_mnew, %f_m, %f_dot0;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    mov.f32 %f_m, %f_mnew;",
            ]
        )
        for i in range(8):
            lines.append(f"    mul.rn.f32 %fo_{i}, %fo_{i}, %f_alpha;")
        lines.append("    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;")
        lines.extend(_emit_nvfp4_v_acc_4("%r_vw0", "%f_wv0", 0))
        lines.extend(_emit_nvfp4_v_acc_4("%r_vw1", "%f_wv0", 4))
        lines.extend(
            [
                "    add.u64 %rd_kp, %rd_kp, 128;",
                "    add.u64 %rd_vp, %rd_vp, 128;",
                "    add.u64 %rd_ks, %rd_ks, %rd_srow;",
                "    add.u64 %rd_vs, %rd_vs, %rd_srow;",
                "    sub.u32 %r_nrun, %r_nrun, 1;",
                "    add.u32 %r_tok, %r_tok, 1;",
                "    bra L_TOK1_LOOP;",
            ]
        )
    else:
        # d_head == 64: 2 nibbles/lane, word = lane >> 2, shift = (lane & 3) * 8
        lines.extend(
            [
                "    shr.u32 %r_t0, %r_lane, 2;",
                "    mul.wide.u32 %rd_lane_tail, %r_t0, 4;",
                "    and.b32 %r_t0, %r_lane, 3;",
                "    shl.b32 %r_nib_shift, %r_t0, 3;",
                "",
                "L_TOK1_LOOP:",
                "    setp.eq.u32 %p_loop, %r_nrun, 0;",
                "    @%p_loop bra L_NEXT_PAGE;",
                "    add.u64 %rd_t0, %rd_kp, %rd_lane_tail;",
                "    add.u64 %rd_t1, %rd_vp, %rd_lane_tail;",
                "    ld.global.u32 %r_kw0, [%rd_t0];",
                "    ld.global.u32 %r_vw0, [%rd_t1];",
                "    ld.global.u16 %h_ks0, [%rd_ks];",
                "    ld.global.u16 %h_vs0, [%rd_vs];",
                "    cvt.f32.f16 %f_ks0, %h_ks0;",
                "    cvt.f32.f16 %f_vs0, %h_vs0;",
                "    shr.u32 %r_kw0, %r_kw0, %r_nib_shift;",
                "    shr.u32 %r_vw0, %r_vw0, %r_nib_shift;",
                "    and.b32 %r_mag, %r_kw0, 0x00000077;",
                "    prmt.b32 %r_hi4, %r_lut_lo, %r_lut_hi, %r_mag;",
                "    prmt.b32 %r_h01, %r_hi4, %r_zero, 0x1404;",
                "    shl.b32 %r_s0, %r_kw0, 12;",
                "    and.b32 %r_s0, %r_s0, 0x00008000;",
                "    shl.b32 %r_s1, %r_kw0, 24;",
                "    and.b32 %r_s1, %r_s1, 0x80000000;",
                "    or.b32 %r_h01, %r_h01, %r_s0;",
                "    or.b32 %r_h01, %r_h01, %r_s1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
                "    cvt.f32.f16 %fk_0, %h_d0;",
                "    cvt.f32.f16 %fk_1, %h_d1;",
                "    mul.rn.f32 %f_d0, %fk_0, %fq_0;",
                "    fma.rn.f32 %f_d0, %fk_1, %fq_1, %f_d0;",
                "    mul.rn.f32 %f_dot0, %f_d0, %f_ks0;",
            ]
        )
        lines.extend(_emit_warp_bfly_sum_f32("%f_dot0", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                "    mul.rn.f32 %f_dot0, %f_dot0, %f_scale;",
                "    max.f32 %f_mnew, %f_m, %f_dot0;",
                "    sub.rn.f32 %f_dx, %f_m, %f_mnew;",
            ]
        )
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_alpha", "%p_u"))
        lines.append("    sub.rn.f32 %f_dx, %f_dot0, %f_mnew;")
        lines.extend(_emit_safe_exp_f32("%f_dx", "%f_p0", "%p_u"))
        lines.extend(
            [
                "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p0;",
                "    mov.f32 %f_m, %f_mnew;",
                "    mul.rn.f32 %fo_0, %fo_0, %f_alpha;",
                "    mul.rn.f32 %fo_1, %fo_1, %f_alpha;",
                "    mul.rn.f32 %f_wv0, %f_p0, %f_vs0;",
                "    and.b32 %r_mag, %r_vw0, 0x00000077;",
                "    prmt.b32 %r_hi4, %r_lut_lo, %r_lut_hi, %r_mag;",
                "    prmt.b32 %r_h01, %r_hi4, %r_zero, 0x1404;",
                "    shl.b32 %r_s0, %r_vw0, 12;",
                "    and.b32 %r_s0, %r_s0, 0x00008000;",
                "    shl.b32 %r_s1, %r_vw0, 24;",
                "    and.b32 %r_s1, %r_s1, 0x80000000;",
                "    or.b32 %r_h01, %r_h01, %r_s0;",
                "    or.b32 %r_h01, %r_h01, %r_s1;",
                "    mov.b32 {%h_d0, %h_d1}, %r_h01;",
                "    cvt.f32.f16 %fk_0, %h_d0;",
                "    cvt.f32.f16 %fk_1, %h_d1;",
                "    fma.rn.f32 %fo_0, %f_wv0, %fk_0, %fo_0;",
                "    fma.rn.f32 %fo_1, %f_wv0, %fk_1, %fo_1;",
                "    add.u64 %rd_kp, %rd_kp, 32;",
                "    add.u64 %rd_vp, %rd_vp, 32;",
                "    add.u64 %rd_ks, %rd_ks, %rd_srow;",
                "    add.u64 %rd_vs, %rd_vs, %rd_srow;",
                "    sub.u32 %r_nrun, %r_nrun, 1;",
                "    add.u32 %r_tok, %r_tok, 1;",
                "    bra L_TOK1_LOOP;",
            ]
        )

    lines.extend(
        [
            "",
            "L_NEXT_PAGE:",
            "    add.u32 %r_page_idx, %r_page_idx, 1;",
            "    mov.u32 %r_slot, 0;",
            "    bra L_PAGE_LOOP;",
            "",
        ]
    )
    lines.extend(_emit_store_output_epilogue(e_per_lane, d_head))
    return "\n".join(lines)


def _emit_warp_bfly_max_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """Emit 5-step full-warp `shfl.sync.bfly.b32` FP32 max reduction."""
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


def emit_flash_decode_splitkv_merge_ptx(
    *,
    arch: str = DEFAULT_ARCH,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 3: `hlx_flash_decode_splitkv_merge_f32` (parallel SMEM weights, 0 B spill).

    Exact online-softmax Split-KV `(partial_m, partial_l, partial_o)` merge across all
    `split_k` partitions for arbitrary `D_head` and arbitrary runtime `seq_len_gpu`
    (gracefully skipping empty splits with `l_s <= 0.0`!).
    For `split_k <= 256` (all practical Blackwell Split-KV configs), all CTA threads compute
    `m_max`, `s_w[s] = exp(m_s - m_max)`, and `inv_l` cooperatively in parallel ONCE via
    1,064 B SMEM, followed by a 4-way unrolled coalesced `partial_o` FMA reduction.
    Launch geometry: `grid = (H_q, B, 1)`, `block = (block_x, 1, 1)` where `block_x` is a
    multiple of 32 in `[32, 256]` (recommended `128` for `D<=128`, `256` for `D=256`).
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
        "// Wave 39E Kernel 3: Parallel SMEM-Cached Split-KV Online-Softmax Merge (0 B spill)",
        ".visible .entry hlx_flash_decode_splitkv_merge_f32(",
        "    .param .u64 p_partial_m,",
        "    .param .u64 p_partial_l,",
        "    .param .u64 p_partial_o,",
        "    .param .u64 p_out,",
        "    .param .u32 p_h_q,",
        "    .param .u32 p_split_k,",
        "    .param .u32 p_d_head,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_w[256];",
        "    .shared .align 4 .f32 s_warp[8];",
        "    .shared .align 4 .f32 s_scalar[2];",
        "    .reg .pred %p_loop, %p_act, %p_u, %p_out_bf16, %p_lpos, %p_fast, %p_l0, %p_w0;",
        "    .reg .pred %p_a0, %p_a1, %p_a2, %p_a3;",
        "    .reg .b16 %h_out;",
        "    .reg .b32 %r_h_q, %r_split_k, %r_d_head, %r_flags, %r_hq, %r_b, %r_bhq;",
        "    .reg .b32 %r_tid, %r_ntid, %r_warp, %r_lane, %r_nwarps, %r_d, %r_s, %r_rem, %r_t0, %r_t1;",
        "    .reg .b64 %rd_pm, %rd_pl, %rd_po, %rd_out, %rd_ml_base, %rd_o_base, %rd_o_cur;",
        "    .reg .b64 %rd_d_stride, %rd_d_stride2, %rd_d_stride3, %rd_d_stride4;",
        "    .reg .b64 %rd_sw_base, %rd_sw_cur, %rd_t0, %rd_t1, %rd_t2, %rd_t3;",
        "    .reg .f32 %f_mmax, %f_loc, %f_ms, %f_ls, %f_dx, %f_w, %f_ltot, %f_otot;",
        "    .reg .f32 %f_w0, %f_w1, %f_w2, %f_w3, %f_o0, %f_o1, %f_o2, %f_o3;",
        "    .reg .f32 %f_peer, %f_invl, %f_res;",
        "",
        "    ld.param.u64 %rd_pm, [p_partial_m];",
        "    ld.param.u64 %rd_pl, [p_partial_l];",
        "    ld.param.u64 %rd_po, [p_partial_o];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %r_h_q, [p_h_q];",
        "    ld.param.u32 %r_split_k, [p_split_k];",
        "    ld.param.u32 %r_d_head, [p_d_head];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_hq, %ctaid.x;",
        "    mov.u32 %r_b, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_nwarps, %r_ntid, 5;",
        "    mad.lo.u32 %r_bhq, %r_b, %r_h_q, %r_hq;",
        "",
        "    // Base pointers for (b, h_q)",
        "    mul.wide.u32 %rd_ml_base, %r_bhq, %r_split_k;",
        "    shl.b64 %rd_t0, %rd_ml_base, 2;",
        "    add.u64 %rd_pm, %rd_pm, %rd_t0;",
        "    add.u64 %rd_pl, %rd_pl, %rd_t0;",
        "    cvt.u64.u32 %rd_d_stride, %r_d_head;",
        "    mul.lo.u64 %rd_o_base, %rd_ml_base, %rd_d_stride;",
        "    shl.b64 %rd_o_base, %rd_o_base, 2;",
        "    add.u64 %rd_o_base, %rd_po, %rd_o_base;",
        "    shl.b64 %rd_d_stride, %rd_d_stride, 2;",
        "    shl.b64 %rd_d_stride2, %rd_d_stride, 1;",
        "    add.u64 %rd_d_stride3, %rd_d_stride2, %rd_d_stride;",
        "    shl.b64 %rd_d_stride4, %rd_d_stride, 2;",
        "",
        "    and.b32 %r_t0, %r_flags, 2;",
        "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
        "    setp.le.u32 %p_fast, %r_split_k, 256;",
        "    @!%p_fast bra L_SLOW_PATH;",
        "",
        "    // Fast parallel SMEM path (split_k <= 256):",
        "    // Stage 1: Cooperative parallel max(m_s) across all active splits",
        f"    mov.f32 %f_loc, {c_neg_inf};",
        "    mov.u32 %r_s, %r_tid;",
        "L_FMAX_LOOP:",
        "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
        "    @%p_loop bra L_FMAX_RED;",
        "    mul.wide.u32 %rd_t0, %r_s, 4;",
        "    add.u64 %rd_t1, %rd_pl, %rd_t0;",
        "    ld.global.f32 %f_ls, [%rd_t1];",
        f"    setp.gt.f32 %p_act, %f_ls, {c_zero};",
        "    @!%p_act bra L_FMAX_NEXT;",
        "    add.u64 %rd_t1, %rd_pm, %rd_t0;",
        "    ld.global.f32 %f_ms, [%rd_t1];",
        "    max.f32 %f_loc, %f_loc, %f_ms;",
        "L_FMAX_NEXT:",
        "    add.u32 %r_s, %r_s, %r_ntid;",
        "    bra L_FMAX_LOOP;",
        "L_FMAX_RED:",
    ]
    lines.extend(_emit_warp_bfly_max_f32("%f_loc", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %r_lane, 0;",
            "    @!%p_l0 bra L_FMAX_SYNC1;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    st.shared.f32 [%rd_t0], %f_loc;",
            "L_FMAX_SYNC1:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p_w0, %r_warp, 0;",
            "    @!%p_w0 bra L_FMAX_SYNC2;",
            f"    mov.f32 %f_mmax, {c_neg_inf};",
            "    setp.lt.u32 %p_act, %r_lane, %r_nwarps;",
            "    @!%p_act bra L_FMAX_W0_RED;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    ld.shared.f32 %f_mmax, [%rd_t0];",
            "L_FMAX_W0_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_mmax", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_FMAX_SYNC2;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    st.shared.f32 [%rd_t0], %f_mmax;",
            "L_FMAX_SYNC2:",
            "    bar.sync 0;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    ld.shared.f32 %f_mmax, [%rd_t0];",
            "",
            "    // Stage 2: Cooperative parallel s_w[s] = exp(m_s - m_max) & l_tot",
            "    mov.u64 %rd_sw_base, s_w;",
            f"    mov.f32 %f_loc, {c_zero};",
            "    mov.u32 %r_s, %r_tid;",
            "L_FW_LOOP:",
            "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
            "    @%p_loop bra L_FW_RED;",
            "    mul.wide.u32 %rd_t0, %r_s, 4;",
            "    add.u64 %rd_t1, %rd_pl, %rd_t0;",
            "    ld.global.f32 %f_ls, [%rd_t1];",
            f"    mov.f32 %f_w, {c_zero};",
            f"    setp.gt.f32 %p_act, %f_ls, {c_zero};",
            "    @!%p_act bra L_FW_STORE;",
            "    add.u64 %rd_t1, %rd_pm, %rd_t0;",
            "    ld.global.f32 %f_ms, [%rd_t1];",
            "    sub.rn.f32 %f_dx, %f_ms, %f_mmax;",
        ]
    )
    lines.extend(_emit_safe_exp_f32("%f_dx", "%f_w", "%p_u"))
    lines.extend(
        [
            "    fma.rn.f32 %f_loc, %f_ls, %f_w, %f_loc;",
            "L_FW_STORE:",
            "    add.u64 %rd_t1, %rd_sw_base, %rd_t0;",
            "    st.shared.f32 [%rd_t1], %f_w;",
            "    add.u32 %r_s, %r_s, %r_ntid;",
            "    bra L_FW_LOOP;",
            "L_FW_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_loc", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_FW_SYNC1;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    st.shared.f32 [%rd_t0], %f_loc;",
            "L_FW_SYNC1:",
            "    bar.sync 0;",
            "    @!%p_w0 bra L_FW_SYNC2;",
            f"    mov.f32 %f_ltot, {c_zero};",
            "    setp.lt.u32 %p_act, %r_lane, %r_nwarps;",
            "    @!%p_act bra L_FW_W0_RED;",
            "    mov.u64 %rd_t0, s_warp;",
            "    mul.wide.u32 %rd_t1, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    ld.shared.f32 %f_ltot, [%rd_t0];",
            "L_FW_W0_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_ltot", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_FW_SYNC2;",
            f"    setp.gt.f32 %p_lpos, %f_ltot, {c_zero};",
            f"    div.rn.f32 %f_invl, {c_one}, %f_ltot;",
            f"    selp.f32 %f_invl, %f_invl, {c_zero}, %p_lpos;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    st.shared.f32 [%rd_t0 + 4], %f_invl;",
            "L_FW_SYNC2:",
            "    bar.sync 0;",
            "    mov.u64 %rd_t0, s_scalar;",
            "    ld.shared.f32 %f_invl, [%rd_t0 + 4];",
            "",
            "    // Stage 3: 4-way unrolled coalesced partial_o reduction using cached s_w[s]",
            "    mov.u32 %r_d, %r_tid;",
            "L_FDIM_LOOP:",
            "    setp.ge.u32 %p_loop, %r_d, %r_d_head;",
            "    @%p_loop bra L_EXIT;",
            f"    mov.f32 %f_otot, {c_zero};",
            "    mul.wide.u32 %rd_t0, %r_d, 4;",
            "    add.u64 %rd_o_cur, %rd_o_base, %rd_t0;",
            "    mov.u64 %rd_sw_cur, %rd_sw_base;",
            "    mov.u32 %r_rem, %r_split_k;",
            "L_FACC4_LOOP:",
            "    setp.lt.u32 %p_loop, %r_rem, 4;",
            "    @%p_loop bra L_FACC1_LOOP;",
            "    ld.shared.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_sw_cur];",
            f"    setp.gt.f32 %p_a0, %f_w0, {c_zero};",
            f"    setp.gt.f32 %p_a1, %f_w1, {c_zero};",
            f"    setp.gt.f32 %p_a2, %f_w2, {c_zero};",
            f"    setp.gt.f32 %p_a3, %f_w3, {c_zero};",
            "    add.u64 %rd_t1, %rd_o_cur, %rd_d_stride;",
            "    add.u64 %rd_t2, %rd_o_cur, %rd_d_stride2;",
            "    add.u64 %rd_t3, %rd_o_cur, %rd_d_stride3;",
            f"    mov.f32 %f_o0, {c_zero};",
            f"    mov.f32 %f_o1, {c_zero};",
            f"    mov.f32 %f_o2, {c_zero};",
            f"    mov.f32 %f_o3, {c_zero};",
            "    @%p_a0 ld.global.f32 %f_o0, [%rd_o_cur];",
            "    @%p_a1 ld.global.f32 %f_o1, [%rd_t1];",
            "    @%p_a2 ld.global.f32 %f_o2, [%rd_t2];",
            "    @%p_a3 ld.global.f32 %f_o3, [%rd_t3];",
            "    @%p_a0 fma.rn.f32 %f_otot, %f_o0, %f_w0, %f_otot;",
            "    @%p_a1 fma.rn.f32 %f_otot, %f_o1, %f_w1, %f_otot;",
            "    @%p_a2 fma.rn.f32 %f_otot, %f_o2, %f_w2, %f_otot;",
            "    @%p_a3 fma.rn.f32 %f_otot, %f_o3, %f_w3, %f_otot;",
            "    add.u64 %rd_o_cur, %rd_o_cur, %rd_d_stride4;",
            "    add.u64 %rd_sw_cur, %rd_sw_cur, 16;",
            "    sub.u32 %r_rem, %r_rem, 4;",
            "    bra L_FACC4_LOOP;",
            "L_FACC1_LOOP:",
            "    setp.eq.u32 %p_loop, %r_rem, 0;",
            "    @%p_loop bra L_FWRITE;",
            "    ld.shared.f32 %f_w0, [%rd_sw_cur];",
            f"    setp.gt.f32 %p_a0, %f_w0, {c_zero};",
            "    @%p_a0 ld.global.f32 %f_o0, [%rd_o_cur];",
            "    @%p_a0 fma.rn.f32 %f_otot, %f_o0, %f_w0, %f_otot;",
            "    add.u64 %rd_o_cur, %rd_o_cur, %rd_d_stride;",
            "    add.u64 %rd_sw_cur, %rd_sw_cur, 4;",
            "    sub.u32 %r_rem, %r_rem, 1;",
            "    bra L_FACC1_LOOP;",
            "L_FWRITE:",
            "    mul.rn.f32 %f_res, %f_otot, %f_invl;",
            "    mul.wide.u32 %rd_t0, %r_bhq, %r_d_head;",
            "    cvt.u64.u32 %rd_t1, %r_d;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    @%p_out_bf16 bra L_FWRITE_BF16;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_t0, %rd_out, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_res;",
            "    bra L_FDIM_NEXT;",
            "L_FWRITE_BF16:",
            "    shl.b64 %rd_t0, %rd_t0, 1;",
            "    add.u64 %rd_t0, %rd_out, %rd_t0;",
            "    cvt.rn.bf16.f32 %h_out, %f_res;",
            "    st.global.u16 [%rd_t0], %h_out;",
            "L_FDIM_NEXT:",
            "    add.u32 %r_d, %r_d, %r_ntid;",
            "    bra L_FDIM_LOOP;",
            "",
            "    // General fallback path for split_k > 256",
            "L_SLOW_PATH:",
            f"    mov.f32 %f_mmax, {c_neg_inf};",
            "    mov.u32 %r_s, 0;",
            "L_MAX_LOOP:",
            "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
            "    @%p_loop bra L_DIM_LOOP;",
            "    mul.wide.u32 %rd_t0, %r_s, 4;",
            "    add.u64 %rd_t1, %rd_pl, %rd_t0;",
            "    ld.global.f32 %f_ls, [%rd_t1];",
            f"    setp.gt.f32 %p_act, %f_ls, {c_zero};",
            "    @!%p_act bra L_MAX_NEXT;",
            "    add.u64 %rd_t1, %rd_pm, %rd_t0;",
            "    ld.global.f32 %f_ms, [%rd_t1];",
            "    max.f32 %f_mmax, %f_mmax, %f_ms;",
            "L_MAX_NEXT:",
            "    add.u32 %r_s, %r_s, 1;",
            "    bra L_MAX_LOOP;",
            "",
            "L_DIM_LOOP:",
            "    mov.u32 %r_d, %r_tid;",
            "L_DIM_INNER:",
            "    setp.ge.u32 %p_loop, %r_d, %r_d_head;",
            "    @%p_loop bra L_EXIT;",
            f"    mov.f32 %f_ltot, {c_zero};",
            f"    mov.f32 %f_otot, {c_zero};",
            "    mul.wide.u32 %rd_t0, %r_d, 4;",
            "    add.u64 %rd_o_cur, %rd_o_base, %rd_t0;",
            "    mov.u32 %r_s, 0;",
            "L_ACC_LOOP:",
            "    setp.ge.u32 %p_loop, %r_s, %r_split_k;",
            "    @%p_loop bra L_WRITE;",
            "    mul.wide.u32 %rd_t0, %r_s, 4;",
            "    add.u64 %rd_t1, %rd_pl, %rd_t0;",
            "    ld.global.f32 %f_ls, [%rd_t1];",
            f"    setp.gt.f32 %p_act, %f_ls, {c_zero};",
            "    @!%p_act bra L_ACC_NEXT;",
            "    add.u64 %rd_t1, %rd_pm, %rd_t0;",
            "    ld.global.f32 %f_ms, [%rd_t1];",
            "    ld.global.f32 %f_o0, [%rd_o_cur];",
            "    sub.rn.f32 %f_dx, %f_ms, %f_mmax;",
        ]
    )
    lines.extend(_emit_safe_exp_f32("%f_dx", "%f_w", "%p_u"))
    lines.extend(
        [
            "    fma.rn.f32 %f_ltot, %f_ls, %f_w, %f_ltot;",
            "    fma.rn.f32 %f_otot, %f_o0, %f_w, %f_otot;",
            "L_ACC_NEXT:",
            "    add.u64 %rd_o_cur, %rd_o_cur, %rd_d_stride;",
            "    add.u32 %r_s, %r_s, 1;",
            "    bra L_ACC_LOOP;",
            "",
            "L_WRITE:",
            f"    setp.gt.f32 %p_lpos, %f_ltot, {c_zero};",
            f"    div.rn.f32 %f_invl, {c_one}, %f_ltot;",
            f"    selp.f32 %f_invl, %f_invl, {c_zero}, %p_lpos;",
            "    mul.rn.f32 %f_res, %f_otot, %f_invl;",
            "    mul.wide.u32 %rd_t0, %r_bhq, %r_d_head;",
            "    cvt.u64.u32 %rd_t1, %r_d;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    @%p_out_bf16 bra L_WRITE_BF16;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_t0, %rd_out, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_res;",
            "    bra L_DIM_NEXT;",
            "L_WRITE_BF16:",
            "    shl.b64 %rd_t0, %rd_t0, 1;",
            "    add.u64 %rd_t0, %rd_out, %rd_t0;",
            "    cvt.rn.bf16.f32 %h_out, %f_res;",
            "    st.global.u16 [%rd_t0], %h_out;",
            "L_DIM_NEXT:",
            "    add.u32 %r_d, %r_d, %r_ntid;",
            "    bra L_DIM_INNER;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_kv_quant_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = DEFAULT_ARCH,
    ptx_version: str | None = None,
    head_dim: int = DEFAULT_HEAD_DIM,
) -> str:
    """Emit Blackwell PTX 8.7/8.8 for one of the 3 Wave 39E KV Flash-Decode `.cubin` kernels."""
    if kernel_name == "hlx_flash_decode_fp8_kv_f32":
        return emit_flash_decode_fp8_kv_ptx(arch=arch, ptx_version=ptx_version, head_dim=head_dim)
    if kernel_name == "hlx_flash_decode_nvfp4_kv_f32":
        return emit_flash_decode_nvfp4_kv_ptx(arch=arch, ptx_version=ptx_version, head_dim=head_dim)
    if kernel_name == "hlx_flash_decode_splitkv_merge_f32":
        return emit_flash_decode_splitkv_merge_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown KV quant kernel {kernel_name!r}; expected one of {KV_QUANT_CUBIN_KERNELS}"
    )


# =============================================================================
# Section 4: Exact FP64-Accumulated CPU Reference Paths (Zero GPU Required)
# =============================================================================
def _normalize_q_shape(q: Any) -> tuple[Any, tuple[int, ...], bool]:
    """Normalize query `q` from `[H_q, D]`, `[B, H_q, D]`, or `[B, H_q, 1, D]` -> `[B, H_q, D]`."""
    is_t = _is_torch_tensor(q)
    orig_shape = tuple(int(s) for s in q.shape)
    if q.ndim == 2:
        q3 = q.unsqueeze(0) if is_t else q[None, ...]
    elif q.ndim == 3:
        q3 = q
    elif q.ndim == 4 and int(q.shape[2]) == 1:
        q3 = q.squeeze(2) if is_t else q[:, :, 0, :]
    else:
        raise ValueError(
            f"q must have shape (H_q, D), (B, H_q, D), or (B, H_q, 1, D), got {orig_shape}"
        )
    return q3, orig_shape, is_t


def _restore_out_shape(out3: Any, orig_shape: tuple[int, ...], is_t: bool) -> Any:
    if len(orig_shape) == 2:
        return out3.squeeze(0) if is_t else out3[0]
    if len(orig_shape) == 4:
        return out3.unsqueeze(2) if is_t else out3[:, :, None, :]
    return out3


def _ref_paged_gqa_attention_fp64(
    q3: Any,
    k_dq64_np: "np.ndarray",
    v_dq64_np: "np.ndarray",
    seq_lens_np: "np.ndarray",
    *,
    scale: float,
    out_dtype: Any | None,
    return_torch: bool,
    device: Any,
) -> Any:
    """Exact FP64 GQA attention reference over dequantized `[B, H_kv, L_max, D]` K and V."""
    np = _get_numpy()
    if _is_torch_tensor(q3):
        q64 = q3.detach().to(device="cpu", dtype=_get_torch().float64).numpy()
    else:
        q64 = np.asarray(q3, dtype=np.float64)

    b, h_q, d_head = q64.shape
    h_kv = k_dq64_np.shape[1]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    gqa = h_q // h_kv
    out64 = np.zeros((b, h_q, d_head), dtype=np.float64)

    for bi in range(b):
        sl = int(seq_lens_np[bi])
        if sl <= 0:
            continue
        for hq in range(h_q):
            hkv = hq // gqa
            qv = q64[bi, hq]  # [D]
            km = k_dq64_np[bi, hkv, :sl]  # [sl, D]
            vm = v_dq64_np[bi, hkv, :sl]  # [sl, D]
            scores = (km @ qv) * float(scale)
            m_max = float(np.max(scores))
            w = np.exp(scores - m_max)
            w_sum = float(np.sum(w))
            if w_sum > 0.0:
                out64[bi, hq] = (w @ vm) / w_sum

    if return_torch:
        torch = _get_torch()
        eff_dt = out_dtype if out_dtype is not None else (
            q3.dtype if (_is_torch_tensor(q3) and q3.dtype in (torch.float32, torch.bfloat16)) else torch.float32
        )
        return torch.from_numpy(out64.astype(np.float32)).to(device=device, dtype=eff_dt)
    return out64.astype(np.float32)


def ref_flash_decode_fp8_kv_f32(
    q: Any,
    cache: PagedFP8KVCache,
    *,
    scale: float | None = None,
    out_dtype: Any | None = None,
) -> Any:
    """Deterministic FP64-accumulated CPU reference for `hlx_flash_decode_fp8_kv_f32`."""
    q3, orig_shape, is_t = _normalize_q_shape(q)
    d_head = int(q3.shape[-1])
    if d_head != cache.head_dim:
        raise ValueError(f"q head_dim={d_head} != cache.head_dim={cache.head_dim}")
    eff_scale = (1.0 / math.sqrt(float(d_head))) if scale is None else float(scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"scale must be finite, got {eff_scale!r}")

    np = _get_numpy()
    k_dq, v_dq = dequantize_fp8_e4m3_paged_kv(cache, as_float64=True)
    k_np = k_dq.numpy() if _is_torch_tensor(k_dq) else np.asarray(k_dq, dtype=np.float64)
    v_np = v_dq.numpy() if _is_torch_tensor(v_dq) else np.asarray(v_dq, dtype=np.float64)
    sl_np = (
        cache.seq_len_gpu.detach().cpu().numpy()
        if _is_torch_tensor(cache.seq_len_gpu)
        else np.asarray(cache.seq_len_gpu, dtype=np.int32)
    )
    dev = q3.device if is_t else None
    out3 = _ref_paged_gqa_attention_fp64(
        q3, k_np, v_np, sl_np, scale=eff_scale, out_dtype=out_dtype, return_torch=is_t, device=dev
    )
    return _restore_out_shape(out3, orig_shape, is_t)


def ref_flash_decode_nvfp4_kv_f32(
    q: Any,
    cache: PagedNVFP4KVCache,
    *,
    scale: float | None = None,
    out_dtype: Any | None = None,
) -> Any:
    """Deterministic FP64-accumulated CPU reference for `hlx_flash_decode_nvfp4_kv_f32`."""
    q3, orig_shape, is_t = _normalize_q_shape(q)
    d_head = int(q3.shape[-1])
    if d_head != cache.head_dim:
        raise ValueError(f"q head_dim={d_head} != cache.head_dim={cache.head_dim}")
    eff_scale = (1.0 / math.sqrt(float(d_head))) if scale is None else float(scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"scale must be finite, got {eff_scale!r}")

    np = _get_numpy()
    k_dq, v_dq = dequantize_nvfp4_e2m1_paged_kv(cache, as_float64=True)
    k_np = k_dq.numpy() if _is_torch_tensor(k_dq) else np.asarray(k_dq, dtype=np.float64)
    v_np = v_dq.numpy() if _is_torch_tensor(v_dq) else np.asarray(v_dq, dtype=np.float64)
    sl_np = (
        cache.seq_len_gpu.detach().cpu().numpy()
        if _is_torch_tensor(cache.seq_len_gpu)
        else np.asarray(cache.seq_len_gpu, dtype=np.int32)
    )
    dev = q3.device if is_t else None
    out3 = _ref_paged_gqa_attention_fp64(
        q3, k_np, v_np, sl_np, scale=eff_scale, out_dtype=out_dtype, return_torch=is_t, device=dev
    )
    return _restore_out_shape(out3, orig_shape, is_t)


def ref_flash_decode_splitkv_merge_f32(
    partial_m: Any,
    partial_l: Any,
    partial_o: Any,
    *,
    out_dtype: Any | None = None,
) -> Any:
    """Deterministic FP64-accumulated CPU reference for `hlx_flash_decode_splitkv_merge_f32`."""
    np = _get_numpy()
    is_t = _is_torch_tensor(partial_o)
    pm = partial_m.detach().cpu().numpy().astype(np.float64) if _is_torch_tensor(partial_m) else np.asarray(partial_m, dtype=np.float64)
    pl = partial_l.detach().cpu().numpy().astype(np.float64) if _is_torch_tensor(partial_l) else np.asarray(partial_l, dtype=np.float64)
    po = partial_o.detach().cpu().numpy().astype(np.float64) if is_t else np.asarray(partial_o, dtype=np.float64)

    if pm.ndim != 3 or pl.shape != pm.shape or po.ndim != 4 or po.shape[:3] != pm.shape:
        raise ValueError(
            f"Invalid Split-KV partial shapes: m={pm.shape}, l={pl.shape}, o={po.shape}"
        )
    b, h_q, split_k, d_head = po.shape
    out = np.zeros((b, h_q, d_head), dtype=np.float64)
    for bi in range(b):
        for hq in range(h_q):
            active = pl[bi, hq] > 0.0
            if not np.any(active):
                continue
            m_act = pm[bi, hq, active]
            l_act = pl[bi, hq, active]
            o_act = po[bi, hq, active]
            m_max = float(np.max(m_act))
            w = np.exp(m_act - m_max)
            l_tot = float(np.sum(l_act * w))
            if l_tot > 0.0:
                out[bi, hq] = (w @ o_act) / l_tot

    if is_t:
        torch = _get_torch()
        eff_dt = out_dtype if out_dtype is not None else torch.float32
        return torch.from_numpy(out.astype(np.float32)).to(device=partial_o.device, dtype=eff_dt)
    return out.astype(np.float32)


# =============================================================================
# Section 5: Unified Production Facade (`BlackwellQuantKVAttentionCubinEngine`)
# =============================================================================
class BlackwellQuantKVAttentionCubinEngine:
    """Real `ptxas`-verified Blackwell FP8-E4M3 & NVFP4-E2M1 Paged KV Flash-Decode Engine.

    Compiles and dispatches `hlx_flash_decode_fp8_kv_f32`, `hlx_flash_decode_nvfp4_kv_f32`,
    and `hlx_flash_decode_splitkv_merge_f32` directly through `BlackwellPTXAssembler` and
    `DirectCUDADriverExecutor` (`cuLaunchKernel`) with strictly `0 B` local-memory spill,
    `0 B` intermediate HBM BF16 KV materialization, and 100% `CUDAGraph` compatibility.
    """

    def __init__(
        self,
        *,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        arch: str = DEFAULT_ARCH,
        opt_level: int = 3,
    ) -> None:
        self.arch: str = str(arch).strip().lower()
        if self.arch not in _SUPPORTED_ARCH_SET:
            raise ValueError(
                f"Unsupported arch {self.arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
            )
        self.assembler = BlackwellPTXAssembler(
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
            default_arch=self.arch,
            opt_level=opt_level,
        )
        self.executor = DirectCUDADriverExecutor(assembler=self.assembler)
        self._lock = threading.RLock()
        self._artifacts: dict[tuple[str, str, int], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str, int], LoadedCubinKernel] = {}
        self._workspaces: dict[tuple[str, int, int, int, int], SplitKVWorkspace] = {}
        self._fp8_launches: int = 0
        self._nvfp4_launches: int = 0
        self._merge_launches: int = 0

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        head_dim: int = DEFAULT_HEAD_DIM,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Compile one Wave 39E KV Flash-Decode kernel via real `ptxas` with 0-spill gate."""
        if kernel_name not in _KERNEL_SET:
            raise ValueError(
                f"Unknown kernel {kernel_name!r}; expected one of {KV_QUANT_CUBIN_KERNELS}"
            )
        eff_arch = str(arch or self.arch).strip().lower()
        eff_d = 0 if kernel_name == "hlx_flash_decode_splitkv_merge_f32" else _validate_head_dim(head_dim)
        key = (kernel_name, eff_arch, eff_d)
        with self._lock:
            if use_cache and key in self._artifacts:
                return self._artifacts[key]
            ptx = emit_kv_quant_kernel_ptx(
                kernel_name,
                arch=eff_arch,
                head_dim=head_dim if eff_d == 0 else eff_d,
            )
            art = self.assembler.compile_ptx_to_cubin(
                ptx,
                arch=eff_arch,
                kernel_name=kernel_name,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            if use_cache:
                self._artifacts[key] = art
            return art

    def compile_all(
        self,
        *,
        head_dim: int = DEFAULT_HEAD_DIM,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile and zero-spill verify all 3 Wave 39E `.cubin` kernels."""
        return {
            name: self.compile_kernel(
                name,
                head_dim=head_dim,
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            for name in KV_QUANT_CUBIN_KERNELS
        }

    def verify_all_architectures(
        self,
        *,
        head_dims: Sequence[int] = (DEFAULT_HEAD_DIM,),
        archs: Sequence[str] = (ARCH_RTX5090, ARCH_DGX_SPARK),
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Compile and verify `0 B` local-memory spill across all target SM architectures."""
        report: dict[str, Any] = {
            "version": VERSION,
            "archs": {},
            "all_zero_spill": True,
        }
        for a in archs:
            a_rep: dict[str, Any] = {}
            for d in head_dims:
                arts = self.compile_all(head_dim=int(d), arch=a, enforce_zero_spill=True, use_cache=use_cache)
                for kname, art in arts.items():
                    label = f"{kname}_d{d}" if kname != "hlx_flash_decode_splitkv_merge_f32" else kname
                    a_rep[label] = art.summary()
                    if not art.stats.zero_spill:
                        report["all_zero_spill"] = False
            report["archs"][a] = a_rep
        return report

    def _ensure_loaded(
        self,
        kernel_name: str,
        *,
        head_dim: int = DEFAULT_HEAD_DIM,
        arch: str | None = None,
    ) -> LoadedCubinKernel:
        eff_arch = str(arch or self.arch).strip().lower()
        eff_d = 0 if kernel_name == "hlx_flash_decode_splitkv_merge_f32" else _validate_head_dim(head_dim)
        key = (kernel_name, eff_arch, eff_d)
        with self._lock:
            existing = self._loaded.get(key)
            if existing is not None:
                return existing
            art = self.compile_kernel(kernel_name, head_dim=head_dim, arch=eff_arch, enforce_zero_spill=True)
            loaded = self.executor.load_cubin(art, kernel_name=kernel_name)
            self._loaded[key] = loaded
            return loaded

    def allocate_workspace(
        self,
        *,
        batch_size: int,
        num_q_heads: int,
        split_k: int,
        head_dim: int,
        device: Any = "cuda",
    ) -> SplitKVWorkspace:
        """Allocate a reusable `CUDAGraph`-safe Split-KV `(partial_m, partial_l, partial_o)` buffer."""
        torch = _get_torch()
        b, hq, sk, d = int(batch_size), int(num_q_heads), int(split_k), int(head_dim)
        if min(b, hq, sk, d) <= 0:
            raise ValueError(f"Invalid workspace dimensions: B={b}, H_q={hq}, split_k={sk}, D={d}")
        return SplitKVWorkspace(
            partial_m=torch.empty((b, hq, sk), dtype=torch.float32, device=device),
            partial_l=torch.empty((b, hq, sk), dtype=torch.float32, device=device),
            partial_o=torch.empty((b, hq, sk, d), dtype=torch.float32, device=device),
            batch_size=b,
            num_q_heads=hq,
            max_split_k=sk,
            head_dim=d,
        )

    def _get_or_alloc_workspace(
        self,
        *,
        batch_size: int,
        num_q_heads: int,
        split_k: int,
        head_dim: int,
        device: Any,
    ) -> SplitKVWorkspace:
        key = (str(device), int(batch_size), int(num_q_heads), int(split_k), int(head_dim))
        with self._lock:
            ws = self._workspaces.get(key)
            if ws is None:
                ws = self.allocate_workspace(
                    batch_size=batch_size,
                    num_q_heads=num_q_heads,
                    split_k=split_k,
                    head_dim=head_dim,
                    device=device,
                )
                self._workspaces[key] = ws
            return ws

    @staticmethod
    def choose_split_k(
        *,
        seq_len_hint: int,
        num_kv_heads: int,
        batch_size: int = 1,
        max_split_k: int = DEFAULT_MAX_SPLIT_K,
    ) -> int:
        """Choose an SM-saturating Split-KV partition count for Blackwell (`sm_120a`/`sm_121a`)."""
        sl = max(1, int(seq_len_hint))
        base_ctas = max(1, int(batch_size) * int(num_kv_heads))
        # Very short contexts (<= 32 tokens): single-launch fast path avoids merge launch!
        if sl <= 32 and base_ctas >= 2:
            return 1
        # Target ~160 CTAs (saturating RTX 5090's 170 SMs) with >= 16 tokens per split
        target_ctas = 160
        desired = max(1, (target_ctas + base_ctas - 1) // base_ctas)
        max_useful = max(1, (sl + 15) // 16)
        sk = min(int(max_split_k), desired, max_useful)
        return max(1, sk)

    def _should_dispatch_cuda(self, *tensors: Any, backend: str = "auto") -> bool:
        return self.executor._should_dispatch_cuda(*tensors, backend=backend)

    def _resolve_fp8_inputs(
        self,
        cache_or_k_pages: Any,
        v_pages: Any,
        k_scales: Any,
        v_scales: Any,
        block_table: Any,
        seq_len_gpu: Any,
        group_size: int | None,
    ) -> PagedFP8KVCache:
        if isinstance(cache_or_k_pages, PagedFP8KVCache):
            return cache_or_k_pages
        if any(x is None for x in (v_pages, k_scales, v_scales, block_table, seq_len_gpu)):
            raise ValueError(
                "Pass either a PagedFP8KVCache or all of (k_pages, v_pages, k_scales, v_scales, block_table, seq_len_gpu)"
            )
        kp = cache_or_k_pages
        if kp.ndim != 4:
            raise ValueError(f"k_pages must be 4D [num_pages, H_kv, page_size, D], got {tuple(kp.shape)}")
        h_kv, ps, d_head = int(kp.shape[1]), int(kp.shape[2]), int(kp.shape[3])
        n_groups = int(k_scales.shape[-1])
        gs = int(group_size) if group_size is not None else (d_head // n_groups)
        bt = block_table.unsqueeze(0) if block_table.ndim == 1 else block_table
        sl = seq_len_gpu.unsqueeze(0) if seq_len_gpu.ndim == 0 else seq_len_gpu
        return PagedFP8KVCache(
            k_pages=kp,
            v_pages=v_pages,
            k_scales=k_scales,
            v_scales=v_scales,
            block_table=bt,
            seq_len_gpu=sl,
            page_size=ps,
            head_dim=d_head,
            num_kv_heads=h_kv,
            group_size=gs,
        )

    def _resolve_nvfp4_inputs(
        self,
        cache_or_k_pages: Any,
        v_pages: Any,
        k_scales: Any,
        v_scales: Any,
        block_table: Any,
        seq_len_gpu: Any,
        group_size: int | None,
    ) -> PagedNVFP4KVCache:
        if isinstance(cache_or_k_pages, PagedNVFP4KVCache):
            return cache_or_k_pages
        if any(x is None for x in (v_pages, k_scales, v_scales, block_table, seq_len_gpu)):
            raise ValueError(
                "Pass either a PagedNVFP4KVCache or all of (k_pages, v_pages, k_scales, v_scales, block_table, seq_len_gpu)"
            )
        kp = cache_or_k_pages
        if kp.ndim != 4:
            raise ValueError(
                f"k_pages must be 4D [num_pages, H_kv, page_size, D//8], got {tuple(kp.shape)}"
            )
        h_kv, ps, n_words = int(kp.shape[1]), int(kp.shape[2]), int(kp.shape[3])
        d_head = n_words * 8
        n_groups = int(k_scales.shape[-1])
        gs = int(group_size) if group_size is not None else (d_head // n_groups)
        bt = block_table.unsqueeze(0) if block_table.ndim == 1 else block_table
        sl = seq_len_gpu.unsqueeze(0) if seq_len_gpu.ndim == 0 else seq_len_gpu
        return PagedNVFP4KVCache(
            k_pages=kp,
            v_pages=v_pages,
            k_scales=k_scales,
            v_scales=v_scales,
            block_table=bt,
            seq_len_gpu=sl,
            page_size=ps,
            head_dim=d_head,
            num_kv_heads=h_kv,
            group_size=gs,
        )

    def splitkv_merge(
        self,
        partial_m: Any,
        partial_l: Any,
        partial_o: Any,
        *,
        out: Any | None = None,
        out_dtype: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute `hlx_flash_decode_splitkv_merge_f32` on Blackwell `.cubin` or CPU."""
        if not self._should_dispatch_cuda(partial_m, partial_l, partial_o, backend=backend):
            res = ref_flash_decode_splitkv_merge_f32(
                partial_m, partial_l, partial_o, out_dtype=out_dtype
            )
            if out is not None and _is_torch_tensor(out):
                out.copy_(res)
                return out
            return res

        torch = _get_torch()
        pm = partial_m.to(dtype=torch.float32).contiguous()
        pl = partial_l.to(dtype=torch.float32).contiguous()
        po = partial_o.to(dtype=torch.float32).contiguous()
        if pm.ndim != 3 or tuple(pl.shape) != tuple(pm.shape) or po.ndim != 4 or tuple(po.shape[:3]) != tuple(pm.shape):
            raise ValueError(
                f"Invalid Split-KV partial shapes: m={tuple(pm.shape)}, l={tuple(pl.shape)}, o={tuple(po.shape)}"
            )
        b, h_q, split_k, d_head = (int(po.shape[0]), int(po.shape[1]), int(po.shape[2]), int(po.shape[3]))
        eff_dt = out.dtype if out is not None else (out_dtype if out_dtype is not None else torch.float32)
        if eff_dt not in (torch.float32, torch.bfloat16):
            raise ValueError(f"splitkv_merge supports float32 or bfloat16 output, got {eff_dt}")
        out_buf = (
            out
            if out is not None
            else torch.empty((b, h_q, d_head), dtype=eff_dt, device=po.device)
        )
        if not out_buf.is_contiguous():
            raise ValueError("Pre-allocated `out` buffer must be contiguous")
        flags = FLAG_OUT_BF16 if eff_dt == torch.bfloat16 else 0

        loaded = self._ensure_loaded("hlx_flash_decode_splitkv_merge_f32")
        # Round block_x up to a multiple of 32 in [32, 256] for warp-parallel SMEM reduction
        block_x = min(256, max(32, ((d_head + 31) // 32) * 32))
        args = [
            ctypes.c_uint64(int(pm.data_ptr())),
            ctypes.c_uint64(int(pl.data_ptr())),
            ctypes.c_uint64(int(po.data_ptr())),
            ctypes.c_uint64(int(out_buf.data_ptr())),
            ctypes.c_uint32(h_q),
            ctypes.c_uint32(split_k),
            ctypes.c_uint32(d_head),
            ctypes.c_uint32(flags),
        ]
        self.executor.launch_kernel(
            loaded,
            grid=(h_q, b, 1),
            block=(block_x, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=synchronize,
        )
        self._merge_launches += 1
        return out_buf

    def _run_quant_flash_decode_cuda(
        self,
        kernel_name: str,
        q: Any,
        cache: PagedFP8KVCache | PagedNVFP4KVCache,
        *,
        scale: float | None,
        split_k: int | None,
        seq_len_hint: int | None,
        workspace: SplitKVWorkspace | None,
        out: Any | None,
        out_dtype: Any | None,
        stream: int | None,
        synchronize: bool,
    ) -> Any:
        torch = _get_torch()
        q3, orig_shape, _ = _normalize_q_shape(q)
        b, h_q, d_head = (int(q3.shape[0]), int(q3.shape[1]), int(q3.shape[2]))
        _validate_head_dim(d_head)
        if d_head != cache.head_dim:
            raise ValueError(f"q head_dim={d_head} != cache.head_dim={cache.head_dim}")
        h_kv = int(cache.num_kv_heads)
        if h_q < h_kv or (h_q % h_kv) != 0:
            raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")
        if int(cache.block_table.shape[0]) != b or int(cache.seq_len_gpu.shape[0]) != b:
            raise ValueError(
                f"Batch size mismatch: q B={b}, block_table={tuple(cache.block_table.shape)}, "
                f"seq_len_gpu={tuple(cache.seq_len_gpu.shape)}"
            )

        eff_scale = (1.0 / math.sqrt(float(d_head))) if scale is None else float(scale)
        if not math.isfinite(eff_scale):
            raise ValueError(f"scale must be finite, got {eff_scale!r}")

        # Zero-sync dtype handling: accept float32 or bfloat16 natively without casting!
        if q3.dtype == torch.bfloat16 and q3.is_contiguous():
            q_c = q3
            q_is_bf16 = True
        elif q3.dtype == torch.float32 and q3.is_contiguous():
            q_c = q3
            q_is_bf16 = False
        elif q3.dtype == torch.bfloat16:
            q_c = q3.contiguous()
            q_is_bf16 = True
        else:
            q_c = q3.to(dtype=torch.float32).contiguous()
            q_is_bf16 = False

        kp_c = cache.k_pages if cache.k_pages.is_contiguous() else cache.k_pages.contiguous()
        vp_c = cache.v_pages if cache.v_pages.is_contiguous() else cache.v_pages.contiguous()
        ks_c = cache.k_scales if (cache.k_scales.dtype == torch.float16 and cache.k_scales.is_contiguous()) else cache.k_scales.to(dtype=torch.float16).contiguous()
        vs_c = cache.v_scales if (cache.v_scales.dtype == torch.float16 and cache.v_scales.is_contiguous()) else cache.v_scales.to(dtype=torch.float16).contiguous()
        bt_c = cache.block_table if (cache.block_table.dtype == torch.int32 and cache.block_table.is_contiguous()) else cache.block_table.to(dtype=torch.int32).contiguous()
        sl_c = cache.seq_len_gpu if (cache.seq_len_gpu.dtype == torch.int32 and cache.seq_len_gpu.is_contiguous()) else cache.seq_len_gpu.to(dtype=torch.int32).contiguous()

        eff_out_dt = out.dtype if out is not None else (
            out_dtype if out_dtype is not None else (torch.bfloat16 if q_is_bf16 else torch.float32)
        )
        if eff_out_dt not in (torch.float32, torch.bfloat16):
            raise ValueError(f"Supported output dtypes are float32 and bfloat16, got {eff_out_dt}")

        if out is not None:
            out3, _, _ = _normalize_q_shape(out)
            if not out3.is_contiguous():
                raise ValueError("Pre-allocated `out` buffer must be contiguous")
            out_buf = out3
        else:
            out_buf = torch.empty((b, h_q, d_head), dtype=eff_out_dt, device=q_c.device)

        if split_k is not None:
            eff_split_k = int(split_k)
        else:
            # Never call .item() on seq_len_gpu (zero-sync & CUDAGraph-safe!): derive hint from cache capacity
            hint = int(seq_len_hint) if seq_len_hint is not None else (cache.max_pages * cache.page_size)
            eff_split_k = self.choose_split_k(
                seq_len_hint=hint, num_kv_heads=h_kv, batch_size=b
            )
        if eff_split_k <= 0:
            raise ValueError(f"split_k must be >= 1, got {eff_split_k}")

        n_groups = d_head // cache.group_size
        group_shift = _compute_group_shift(cache.group_size, d_head)
        gqa_group = h_q // h_kv
        warps_per_cta = _choose_warps_per_cta(gqa_group)
        q_tiles_per_kv = (gqa_group + warps_per_cta - 1) // warps_per_cta

        flags = (FLAG_Q_BF16 if q_is_bf16 else 0) | (FLAG_OUT_BF16 if eff_out_dt == torch.bfloat16 else 0)
        use_split_merge = eff_split_k > 1
        if use_split_merge:
            flags |= FLAG_WRITE_PARTIAL
            if workspace is not None:
                if (
                    workspace.batch_size != b
                    or workspace.num_q_heads != h_q
                    or workspace.max_split_k < eff_split_k
                    or workspace.head_dim != d_head
                ):
                    raise ValueError(
                        f"SplitKVWorkspace incompatible with (B={b}, H_q={h_q}, split_k={eff_split_k}, D={d_head})"
                    )
                ws = workspace
            else:
                ws = self._get_or_alloc_workspace(
                    batch_size=b, num_q_heads=h_q, split_k=eff_split_k, head_dim=d_head, device=q_c.device
                )
            pm_t = ws.partial_m[:, :, :eff_split_k]
            pl_t = ws.partial_l[:, :, :eff_split_k]
            po_t = ws.partial_o[:, :, :eff_split_k, :]
            if not (pm_t.is_contiguous() and pl_t.is_contiguous() and po_t.is_contiguous()):
                ws = self._get_or_alloc_workspace(
                    batch_size=b, num_q_heads=h_q, split_k=eff_split_k, head_dim=d_head, device=q_c.device
                )
                pm_t, pl_t, po_t = ws.partial_m, ws.partial_l, ws.partial_o
            pm_ptr = int(pm_t.data_ptr())
            pl_ptr = int(pl_t.data_ptr())
            po_ptr = int(po_t.data_ptr())
        else:
            pm_t = pl_t = po_t = None
            pm_ptr = 0
            pl_ptr = 0
            po_ptr = int(out_buf.data_ptr())

        loaded = self._ensure_loaded(kernel_name, head_dim=d_head)
        args = [
            ctypes.c_uint64(int(q_c.data_ptr())),
            ctypes.c_uint64(int(kp_c.data_ptr())),
            ctypes.c_uint64(int(vp_c.data_ptr())),
            ctypes.c_uint64(int(ks_c.data_ptr())),
            ctypes.c_uint64(int(vs_c.data_ptr())),
            ctypes.c_uint64(int(bt_c.data_ptr())),
            ctypes.c_uint64(int(sl_c.data_ptr())),
            ctypes.c_uint64(pm_ptr),
            ctypes.c_uint64(pl_ptr),
            ctypes.c_uint64(po_ptr),
            ctypes.c_uint32(h_q),
            ctypes.c_uint32(h_kv),
            ctypes.c_uint32(int(cache.page_size)),
            ctypes.c_uint32(int(cache.max_pages)),
            ctypes.c_uint32(eff_split_k),
            ctypes.c_uint32(n_groups),
            ctypes.c_uint32(group_shift),
            ctypes.c_float(eff_scale),
            ctypes.c_uint32(flags),
        ]
        self.executor.launch_kernel(
            loaded,
            grid=(eff_split_k, h_kv * q_tiles_per_kv, b),
            block=(32 * warps_per_cta, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=(synchronize and not use_split_merge),
        )
        if kernel_name == "hlx_flash_decode_fp8_kv_f32":
            self._fp8_launches += 1
        else:
            self._nvfp4_launches += 1

        if use_split_merge:
            self.splitkv_merge(
                pm_t,
                pl_t,
                po_t,
                out=out_buf,
                out_dtype=eff_out_dt,
                backend="cuda",
                stream=stream,
                synchronize=synchronize,
            )

        return out if out is not None else _restore_out_shape(out_buf, orig_shape, True)

    def flash_decode_fp8(
        self,
        q: Any,
        cache_or_k_pages: Any,
        v_pages: Any | None = None,
        k_scales: Any | None = None,
        v_scales: Any | None = None,
        block_table: Any | None = None,
        seq_len_gpu: Any | None = None,
        *,
        scale: float | None = None,
        group_size: int | None = None,
        split_k: int | None = None,
        seq_len_hint: int | None = None,
        workspace: SplitKVWorkspace | None = None,
        out: Any | None = None,
        out_dtype: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute `hlx_flash_decode_fp8_kv_f32` directly over packed FP8-E4M3fn paged KV."""
        cache = self._resolve_fp8_inputs(
            cache_or_k_pages, v_pages, k_scales, v_scales, block_table, seq_len_gpu, group_size
        )
        if not self._should_dispatch_cuda(
            q, cache.k_pages, cache.v_pages, cache.k_scales, cache.v_scales, backend=backend
        ):
            res = ref_flash_decode_fp8_kv_f32(q, cache, scale=scale, out_dtype=out_dtype)
            if out is not None and _is_torch_tensor(out):
                out.copy_(res)
                return out
            return res
        return self._run_quant_flash_decode_cuda(
            "hlx_flash_decode_fp8_kv_f32",
            q,
            cache,
            scale=scale,
            split_k=split_k,
            seq_len_hint=seq_len_hint,
            workspace=workspace,
            out=out,
            out_dtype=out_dtype,
            stream=stream,
            synchronize=synchronize,
        )

    def flash_decode_nvfp4(
        self,
        q: Any,
        cache_or_k_pages: Any,
        v_pages: Any | None = None,
        k_scales: Any | None = None,
        v_scales: Any | None = None,
        block_table: Any | None = None,
        seq_len_gpu: Any | None = None,
        *,
        scale: float | None = None,
        group_size: int | None = None,
        split_k: int | None = None,
        seq_len_hint: int | None = None,
        workspace: SplitKVWorkspace | None = None,
        out: Any | None = None,
        out_dtype: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute `hlx_flash_decode_nvfp4_kv_f32` directly over packed NVFP4-E2M1 paged KV."""
        cache = self._resolve_nvfp4_inputs(
            cache_or_k_pages, v_pages, k_scales, v_scales, block_table, seq_len_gpu, group_size
        )
        if not self._should_dispatch_cuda(
            q, cache.k_pages, cache.v_pages, cache.k_scales, cache.v_scales, backend=backend
        ):
            res = ref_flash_decode_nvfp4_kv_f32(q, cache, scale=scale, out_dtype=out_dtype)
            if out is not None and _is_torch_tensor(out):
                out.copy_(res)
                return out
            return res
        return self._run_quant_flash_decode_cuda(
            "hlx_flash_decode_nvfp4_kv_f32",
            q,
            cache,
            scale=scale,
            split_k=split_k,
            seq_len_hint=seq_len_hint,
            workspace=workspace,
            out=out,
            out_dtype=out_dtype,
            stream=stream,
            synchronize=synchronize,
        )

    def benchmark_live_rtx5090(
        self,
        *,
        num_q_heads: int = 16,
        num_kv_heads: int = 2,
        head_dim: int = DEFAULT_HEAD_DIM,
        seq_lens: Sequence[int] = (128, 1024, 4096),
        page_size: int = DEFAULT_PAGE_SIZE,
        fp8_group_size: int = DEFAULT_FP8_GROUP_SIZE,
        nvfp4_group_size: int = DEFAULT_NVFP4_GROUP_SIZE,
        warmup: int = 8,
        iters: int = 200,
    ) -> dict[str, Any]:
        """Run live RTX 5090 `CUDAGraph` latency, BF16-equivalent bandwidth, & parity proof (< 12 MB VRAM)."""
        torch = _get_torch()
        import torch.nn.functional as F

        if not (torch.cuda.is_available() and self.executor.is_cuda_execution_allowed()):
            raise CUDADriverError("benchmark_live_rtx5090", 100, detail="CUDA GPU unavailable")

        gqa = num_q_heads // num_kv_heads
        results: list[dict[str, Any]] = []
        torch.manual_seed(2026)

        for seq_len in seq_lens:
            self._workspaces.clear()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            # Build & quantize on CPU so GPU working set stays strictly < 12 MB VRAM!
            basis_k = torch.randn((1, num_kv_heads, 16, head_dim), dtype=torch.float32) * 0.22
            basis_v = torch.randn((1, num_kv_heads, 16, head_dim), dtype=torch.float32) * 0.16
            coeff = torch.randn((1, num_kv_heads, int(seq_len), 16), dtype=torch.float32) / math.sqrt(16.0)
            k_bf16_cpu = (coeff @ basis_k + 0.05 * torch.randn((1, num_kv_heads, int(seq_len), head_dim))).to(torch.bfloat16)
            v_bf16_cpu = (coeff @ basis_v + 0.04 * torch.randn((1, num_kv_heads, int(seq_len), head_dim))).to(torch.bfloat16)
            q_bf16_cpu = (
                torch.randn((1, num_q_heads, 1, 16)) @ basis_k.repeat_interleave(gqa, dim=1) * 0.85
                + 0.06 * torch.randn((1, num_q_heads, 1, head_dim))
            ).to(torch.bfloat16).squeeze(2)

            n_pages = (int(seq_len) + page_size - 1) // page_size
            perm_cpu = torch.randperm(n_pages, dtype=torch.int32).unsqueeze(0)
            fp8_cpu = quantize_fp8_e4m3_paged_kv(
                k_bf16_cpu, v_bf16_cpu, page_size=page_size, group_size=fp8_group_size, block_table=perm_cpu
            )
            nvfp4_cpu = quantize_nvfp4_e2m1_paged_kv(
                k_bf16_cpu, v_bf16_cpu, page_size=page_size, group_size=nvfp4_group_size, block_table=perm_cpu
            )

            # Exact FP64 references (dequantized FP8/NVFP4 + original BF16) on CPU
            ref_fp8_dq = ref_flash_decode_fp8_kv_f32(q_bf16_cpu.float(), fp8_cpu, out_dtype=torch.float32)
            ref_nvfp4_dq = ref_flash_decode_nvfp4_kv_f32(q_bf16_cpu.float(), nvfp4_cpu, out_dtype=torch.float32)
            q_ref64 = q_bf16_cpu.double().reshape(1, num_kv_heads, gqa, head_dim)
            sc64 = torch.matmul(q_ref64, k_bf16_cpu.double().transpose(-2, -1)) / math.sqrt(float(head_dim))
            ref_bf16 = torch.matmul(torch.softmax(sc64, dim=-1), v_bf16_cpu.double()).reshape(1, num_q_heads, head_dim).float()

            sk_fp8 = self.choose_split_k(seq_len_hint=int(seq_len), num_kv_heads=num_kv_heads)
            sk_nv4 = self.choose_split_k(seq_len_hint=int(seq_len), num_kv_heads=num_kv_heads)
            q_bf16 = q_bf16_cpu.cuda().contiguous()

            def _time_graph(graph: Any) -> float:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(iters):
                    graph.replay()
                ev1.record()
                torch.cuda.synchronize()
                return (float(ev0.elapsed_time(ev1)) * 1000.0) / float(iters)

            # 1) Measure BF16 SDPA (zero-expansion GQA-folded) independently
            k_bf16 = k_bf16_cpu.cuda().contiguous()
            v_bf16 = v_bf16_cpu.cuda().contiguous()
            q_sdpa = q_bf16.reshape(1, num_kv_heads, gqa, head_dim).contiguous()
            for _ in range(warmup):
                _ = F.scaled_dot_product_attention(q_sdpa, k_bf16, v_bf16)
            torch.cuda.synchronize()
            g_bf16 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_bf16):
                _out_b = F.scaled_dot_product_attention(q_sdpa, k_bf16, v_bf16)
            torch.cuda.synchronize()
            us_bf16 = _time_graph(g_bf16)
            del g_bf16, _out_b, k_bf16, v_bf16, q_sdpa

            # 2) Measure FP8 .cubin parity & CUDAGraph latency
            fp8_cache = PagedFP8KVCache(
                k_pages=fp8_cpu.k_pages.cuda().contiguous(),
                v_pages=fp8_cpu.v_pages.cuda().contiguous(),
                k_scales=fp8_cpu.k_scales.cuda().contiguous(),
                v_scales=fp8_cpu.v_scales.cuda().contiguous(),
                block_table=fp8_cpu.block_table.cuda().contiguous(),
                seq_len_gpu=fp8_cpu.seq_len_gpu.cuda().contiguous(),
                page_size=fp8_cpu.page_size,
                head_dim=fp8_cpu.head_dim,
                num_kv_heads=fp8_cpu.num_kv_heads,
                group_size=fp8_cpu.group_size,
            )
            out_fp8 = torch.empty((1, num_q_heads, head_dim), dtype=torch.float32, device="cuda")
            self.flash_decode_fp8(q_bf16, fp8_cache, split_k=sk_fp8, out=out_fp8, synchronize=True)
            out_fp8_cpu = out_fp8.cpu()
            fp8_err_dq = float((out_fp8_cpu - ref_fp8_dq).abs().max().item())
            fp8_err_bf16 = float((out_fp8_cpu - ref_bf16).abs().max().item())
            fp8_cos = float(F.cosine_similarity(out_fp8_cpu.flatten(), ref_bf16.flatten(), dim=0).item())
            for _ in range(warmup):
                self.flash_decode_fp8(q_bf16, fp8_cache, split_k=sk_fp8, out=out_fp8)
            torch.cuda.synchronize()
            g_fp8 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fp8):
                self.flash_decode_fp8(q_bf16, fp8_cache, split_k=sk_fp8, out=out_fp8)
            torch.cuda.synchronize()
            us_fp8 = _time_graph(g_fp8)
            bf16_bytes = float(fp8_cache.bf16_equivalent_bytes(int(seq_len)))
            del g_fp8, fp8_cache, out_fp8

            # 3) Measure NVFP4 .cubin parity & CUDAGraph latency
            nvfp4_cache = PagedNVFP4KVCache(
                k_pages=nvfp4_cpu.k_pages.cuda().contiguous(),
                v_pages=nvfp4_cpu.v_pages.cuda().contiguous(),
                k_scales=nvfp4_cpu.k_scales.cuda().contiguous(),
                v_scales=nvfp4_cpu.v_scales.cuda().contiguous(),
                block_table=nvfp4_cpu.block_table.cuda().contiguous(),
                seq_len_gpu=nvfp4_cpu.seq_len_gpu.cuda().contiguous(),
                page_size=nvfp4_cpu.page_size,
                head_dim=nvfp4_cpu.head_dim,
                num_kv_heads=nvfp4_cpu.num_kv_heads,
                group_size=nvfp4_cpu.group_size,
            )
            out_nv4 = torch.empty((1, num_q_heads, head_dim), dtype=torch.float32, device="cuda")
            self.flash_decode_nvfp4(q_bf16, nvfp4_cache, split_k=sk_nv4, out=out_nv4, synchronize=True)
            out_nv4_cpu = out_nv4.cpu()
            nv4_err_dq = float((out_nv4_cpu - ref_nvfp4_dq).abs().max().item())
            nv4_err_bf16 = float((out_nv4_cpu - ref_bf16).abs().max().item())
            nv4_cos = float(F.cosine_similarity(out_nv4_cpu.flatten(), ref_bf16.flatten(), dim=0).item())
            for _ in range(warmup):
                self.flash_decode_nvfp4(q_bf16, nvfp4_cache, split_k=sk_nv4, out=out_nv4)
            torch.cuda.synchronize()
            g_nv4 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_nv4):
                self.flash_decode_nvfp4(q_bf16, nvfp4_cache, split_k=sk_nv4, out=out_nv4)
            torch.cuda.synchronize()
            us_nv4 = _time_graph(g_nv4)
            del g_nv4, nvfp4_cache, out_nv4, q_bf16

            bw_bf16 = bf16_bytes / (us_bf16 * 1e-6) / 1e9
            bw_fp8 = bf16_bytes / (us_fp8 * 1e-6) / 1e9
            bw_nv4 = bf16_bytes / (us_nv4 * 1e-6) / 1e9
            peak_mb = float(torch.cuda.max_memory_allocated()) / 1e6

            res = QuantKVBenchmarkResult(
                seq_len=int(seq_len),
                page_size=int(page_size),
                num_q_heads=int(num_q_heads),
                num_kv_heads=int(num_kv_heads),
                head_dim=int(head_dim),
                split_k_fp8=int(sk_fp8),
                split_k_nvfp4=int(sk_nv4),
                bf16_sdpa_us=round(us_bf16, 3),
                fp8_cubin_us=round(us_fp8, 3),
                nvfp4_cubin_us=round(us_nv4, 3),
                bf16_sdpa_gb_s=round(bw_bf16, 2),
                fp8_eff_bf16_gb_s=round(bw_fp8, 2),
                nvfp4_eff_bf16_gb_s=round(bw_nv4, 2),
                fp8_speedup_vs_bf16=round(us_bf16 / max(us_fp8, 1e-9), 2),
                nvfp4_speedup_vs_bf16=round(us_bf16 / max(us_nv4, 1e-9), 2),
                fp8_max_abs_err_vs_dq_fp64=fp8_err_dq,
                nvfp4_max_abs_err_vs_dq_fp64=nv4_err_dq,
                fp8_max_abs_err_vs_bf16=fp8_err_bf16,
                fp8_cosine_vs_bf16=fp8_cos,
                nvfp4_max_abs_err_vs_bf16=nv4_err_bf16,
                nvfp4_cosine_vs_bf16=nv4_cos,
                peak_vram_mb=round(peak_mb, 3),
            )
            results.append(res.to_dict())

        return {
            "version": VERSION,
            "arch": self.arch,
            "device": str(torch.cuda.get_device_name(0)),
            "results": results,
        }

    def health_summary(self) -> dict[str, Any]:
        """Return compact telemetry dictionary suitable for `/health` reporting."""
        with self._lock:
            compiled = {
                f"{k[0]}@{k[1]}:d{k[2]}": art.summary()
                for k, art in self._artifacts.items()
            }
            return {
                "version": VERSION,
                "arch": self.arch,
                "ptxas_available": self.assembler.is_ptxas_available(),
                "cuda_execution_allowed": self.executor.is_cuda_execution_allowed(),
                "fp8_launches": self._fp8_launches,
                "nvfp4_launches": self._nvfp4_launches,
                "merge_launches": self._merge_launches,
                "compiled_kernels": compiled,
                "cache_stats": self.assembler.cache_stats(),
            }

    def close(self) -> None:
        with self._lock:
            self._loaded.clear()
            self._workspaces.clear()
        self.executor.close()

    def __enter__(self) -> "BlackwellQuantKVAttentionCubinEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "VERSION",
    "ARCH_RTX5090",
    "ARCH_DGX_SPARK",
    "SUPPORTED_HEAD_DIMS",
    "DEFAULT_HEAD_DIM",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_FP8_GROUP_SIZE",
    "DEFAULT_NVFP4_GROUP_SIZE",
    "MAX_WARPS_PER_CTA",
    "DEFAULT_MAX_SPLIT_K",
    "FP8_E4M3FN_MAX",
    "NVFP4_E2M1_MAX",
    "E2M1_TABLE_VALUES",
    "E2M1_POS_LEVELS",
    "E2M1_POS_THRESHOLDS",
    "FLAG_Q_BF16",
    "FLAG_OUT_BF16",
    "FLAG_WRITE_PARTIAL",
    "KV_QUANT_CUBIN_KERNELS",
    "CUDA_SUCCESS",
    "DEFAULT_ARCH",
    "DEFAULT_PTX_VERSION",
    "ELF_MAGIC",
    "ELFCLASS64",
    "EM_CUDA",
    "SUPPORTED_SM_ARCHS",
    "BlackwellCubinError",
    "PTXToolchainNotFoundError",
    "PTXAssemblyError",
    "PTXZeroSpillViolationError",
    "InvalidCubinError",
    "CUDADriverError",
    "PTXKernelStats",
    "CompiledCubinArtifact",
    "LoadedCubinKernel",
    "DriverDeviceInfo",
    "BlackwellPTXAssembler",
    "DirectCUDADriverExecutor",
    "discover_ptxas",
    "is_cuda_visible_env_enabled",
    "parse_ptxas_verbose_log",
    "probe_ptxas_version",
    "select_ptx_version_for_arch",
    "validate_cubin_elf",
    "PagedFP8KVCache",
    "PagedNVFP4KVCache",
    "SplitKVWorkspace",
    "QuantKVBenchmarkResult",
    "quantize_fp8_e4m3_paged_kv",
    "dequantize_fp8_e4m3_paged_kv",
    "quantize_nvfp4_e2m1_paged_kv",
    "dequantize_nvfp4_e2m1_paged_kv",
    "emit_flash_decode_fp8_kv_ptx",
    "emit_flash_decode_nvfp4_kv_ptx",
    "emit_flash_decode_splitkv_merge_ptx",
    "emit_kv_quant_kernel_ptx",
    "ref_flash_decode_fp8_kv_f32",
    "ref_flash_decode_nvfp4_kv_f32",
    "ref_flash_decode_splitkv_merge_f32",
    "BlackwellQuantKVAttentionCubinEngine",
]
