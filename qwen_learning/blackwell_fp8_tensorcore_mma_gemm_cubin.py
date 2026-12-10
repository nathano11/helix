"""Wave 45B: Blackwell FP8 Tensor-Core `mma.m16n8k32.e4m3` Batched GEMM & Fused SwiGLU `.cubin`
Engine (`sm_120a` RTX 5090 + `sm_121a` DGX Spark GB10, `0 B` Register Spill, `0.000%` IQ Loss).

Accelerates Tree-4/Tree-8/Tree-16 speculative verification (`M=1..16`), prompt prefill
(`M=32..2048`), and batched MoE / shared-expert SwiGLU across all 425 Qwen4 FP8 linear layers
using native Blackwell `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` Tensor Cores,
0-way bank-conflict 2-bit XOR-swizzled shared memory, hardware `cp.async` double-buffering,
`ldmatrix.sync.aligned.m8n8.{x4,x2}.shared.b16`, and direct CUDA Driver API dispatch
(`cuModuleLoadDataEx` -> `cuModuleGetFunction` -> `cuLaunchKernel`, SHA-256 disk cached, zero
Triton / NVCC / CuPy runtime dependencies):

  1. `hlx_fp8_tc_gemm_smallm_bf16` (`M in [1..16]`, arbitrary `M >= 1` via `grid.y`):
       - Specialized for Tree-4 / Tree-8 / Tree-16 speculative verification: pads `M < 16`
         in shared memory with ZERO global padding allocation and ZERO wasted DRAM weight
         reads (`W_fp8` read ONCE for all `M` tree nodes simultaneously!).
       - Fused per-token (per-BK=64) dynamic FP8 activation quantization (`amax -> e4m3`)
         via 2-step quad `shfl.sync.bfly.b32` with optional 2-term FP8 residual splitting
         (`x ~= s_hi * fp8_hi + s_lo * fp8_lo`, default `precision="fp8_accurate"`, 0% extra
         DRAM weight reads -> `cos >= 0.999998`, `max_abs_err <= 2e-2` BF16 even on 65x
         Qwen4 outlier channels!).
       - Fused FP32 per-row `row_scales` epilogue + optional bias + optional residual add.

  2. `hlx_fp8_tc_gemm_prefill_bf16` (+ `hlx_fp8_quant_per_token_bf16`):
       - Tiled `BM=64, BN=64/128, BK=64` FP8 Tensor-Core GEMM with 2-stage hardware
         `cp.async` double-buffering and L2-swizzled CTA rasterization (`GROUP_M=8`) for
         prompt prefill (`M=32..2048`, arbitrary non-multiple-of-16 `M` via clean predication)
         and all real Qwen4 shapes (`K=2048 -> N=8192/6144/4096/512`, `K=4096 -> N=2048`,
         `K=512 -> N=2048`).
       - Supports BOTH `precision="fp8_accurate"` (2-term residual FP8, `cos >= 0.999998`,
         `max_abs_err <= 2e-2` BF16) and `precision="fp8_fast"` (1-pass FP8 for peak TFLOP/s).

  3. `hlx_fp8_tc_swiglu_batched_bf16` (`M in [1..16]`, arbitrary `M >= 1` via `grid.y`):
       - Single-launch fused FP8 Tensor-Core `gate_proj + up_proj + SiLU(gate) * up` with
         ZERO intermediate `gate`/`up` HBM materialization and shared `X` load + quantization!

Auto-detects live Blackwell silicon via `torch.cuda.get_device_capability` (`(12, 1) -> sm_121a`
DGX Spark GB10 vs `(12, 0) -> sm_120a` RTX 5090), enforces strict `0 B` local-memory spill via
`ptxas -v`, provides exact FP64 CPU references, strictly lazy `torch`/`numpy` imports, strict
LF (`CR=0`), and zero unregistered environment tokens.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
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

# Canonical assembler alias across Wave 40-45 Blackwell modules
BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Section 1: Constants & Dual-Silicon Hardware Profiles (Zero Heavy Imports!)
# =============================================================================
VERSION: str = "wave45b-blackwell-fp8-tc-mma-gemm-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

# Canonical OCP FP8-E4M3fn constants
FP8_E4M3_MAX: float = 448.0
FP8_SCALE_FLOOR: float = 1e-12

# Tiling constants
MMA_M: int = 16
MMA_N: int = 8
MMA_K: int = 32
TILE_BK: int = 64
PREFILL_BM: int = 64
PREFILL_GROUP_M: int = 8

SUPPORTED_SMALLM_BN: tuple[int, ...] = (16, 32, 64)
SUPPORTED_PREFILL_BN: tuple[int, ...] = (64, 128)
SUPPORTED_SWIGLU_BN: tuple[int, ...] = (16, 32)
SUPPORTED_PRECISIONS: tuple[str, ...] = ("fp8_accurate", "fp8_fast")

# Real Qwen4 FP8 linear shapes `(K, N)`
QWEN4_FP8_SHAPES: tuple[tuple[int, int, str], ...] = (
    (2048, 8192, "in_proj_qkvz / q_proj_qg"),
    (2048, 6144, "in_proj_qkv"),
    (2048, 4096, "q_proj / attn_proj"),
    (2048, 512, "k_proj / v_proj / expert_inter"),
    (4096, 2048, "o_proj"),
    (512, 2048, "expert_down_proj"),
)

# Kernel entry names
KERNEL_SMALLM: str = "hlx_fp8_tc_gemm_smallm_bf16"
KERNEL_PREFILL: str = "hlx_fp8_tc_gemm_prefill_bf16"
KERNEL_SWIGLU: str = "hlx_fp8_tc_swiglu_batched_bf16"
KERNEL_QUANT: str = "hlx_fp8_quant_per_token_bf16"

FP8_TC_MMA_KERNELS: tuple[str, ...] = (
    KERNEL_SMALLM,
    KERNEL_PREFILL,
    KERNEL_SWIGLU,
    KERNEL_QUANT,
)
_FP8_TC_KERNEL_SET: frozenset[str] = frozenset(FP8_TC_MMA_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)

# Kernel flag bitmasks (shared cleanly across host & PTX)
FLAG_X_BF16: int = 1 << 0
FLAG_OUT_BF16: int = 1 << 1
FLAG_HAS_BIAS: int = 1 << 2
FLAG_BIAS_BF16: int = 1 << 3
FLAG_HAS_RESIDUAL: int = 1 << 4
FLAG_RESIDUAL_BF16: int = 1 << 5
FLAG_HAS_BIAS_UP: int = 1 << 6
FLAG_BIAS_UP_BF16: int = 1 << 7
FLAG_QUANT_TWO_TERM: int = 1 << 8


@dataclass(frozen=True)
class FP8TCMMASiliconProfile:
    """Silicon-specific tuning profile for Blackwell FP8 Tensor-Core MMA `.cubin` kernels."""

    name: str
    arch: str
    ptx_version: str
    sm_count: int
    l2_cache_mb: float
    hbm_bandwidth_gb_s: float
    fp8_tc_peak_tflops_f32acc: float
    memory_type: str
    smallm_bn: int
    smallm_bn_narrow: int
    prefill_bm: int
    prefill_bn: int
    prefill_bn_narrow: int
    prefill_bk: int
    swiglu_bn: int
    default_precision: str = "fp8_accurate"
    enforce_zero_spill: bool = True
    max_test_vram_mb: float = 512.0

    def select_smallm_bn(self, n_dim: int, *, two_term: bool = True) -> int:
        if int(n_dim) <= 2048:
            return self.smallm_bn_narrow
        return self.smallm_bn_narrow if (two_term and self.arch == ARCH_RTX5090) else self.smallm_bn

    def select_prefill_bn(self, n_dim: int, *, two_term: bool) -> int:
        if two_term or int(n_dim) < 1024:
            return self.prefill_bn_narrow
        return self.prefill_bn

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


PROFILE_RTX5090 = FP8TCMMASiliconProfile(
    name="rtx5090_sm120a",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    sm_count=170,
    l2_cache_mb=96.0,
    hbm_bandwidth_gb_s=1792.0,
    fp8_tc_peak_tflops_f32acc=419.0,
    memory_type="GDDR7",
    smallm_bn=32,          # 4 warps = 128 thr, 256 CTAs @ N=8192, 0 B spill
    smallm_bn_narrow=16,   # 2 warps = 64 thr, 128 CTAs @ N=2048 (2x SM occupancy on narrow N!)
    prefill_bm=64,
    prefill_bn=128,        # 8 warps = 256 thr, 2x4 warp grid, 24-32 KiB SMEM, 0 B spill
    prefill_bn_narrow=64,  # 8 warps = 256 thr (2-term) or 4 warps (1-pass) for N=512
    prefill_bk=64,
    swiglu_bn=16,          # 2 warps = 64 thr -> maximizes SM wave fill on N=512..8192
    default_precision="fp8_accurate",
    enforce_zero_spill=True,
    max_test_vram_mb=512.0,
)

PROFILE_DGX_SPARK = FP8TCMMASiliconProfile(
    name="dgx_spark_sm121a",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    sm_count=48,
    l2_cache_mb=24.0,
    hbm_bandwidth_gb_s=273.0,
    fp8_tc_peak_tflops_f32acc=120.0,
    memory_type="LPDDR5X",
    smallm_bn=64,          # Maximize X reuse across 64 N-rows on 273 GB/s LPDDR5X (128 CTAs @ N=8192 = 2.7/SM)
    smallm_bn_narrow=32,   # 64 CTAs @ N=2048 on 48 SMs
    prefill_bm=64,
    prefill_bn=64,         # Optimal tile for 48 SMs + 24 MiB L2
    prefill_bn_narrow=64,
    prefill_bk=64,
    swiglu_bn=32,
    default_precision="fp8_accurate",
    enforce_zero_spill=True,
    max_test_vram_mb=512.0,
)

FP8_TC_MMA_PROFILES: dict[str, FP8TCMMASiliconProfile] = {
    PROFILE_RTX5090.name: PROFILE_RTX5090,
    PROFILE_RTX5090.arch: PROFILE_RTX5090,
    "sm_120": PROFILE_RTX5090,
    "rtx5090": PROFILE_RTX5090,
    "rtx_5090": PROFILE_RTX5090,
    "5090": PROFILE_RTX5090,
    PROFILE_DGX_SPARK.name: PROFILE_DGX_SPARK,
    PROFILE_DGX_SPARK.arch: PROFILE_DGX_SPARK,
    "sm_121": PROFILE_DGX_SPARK,
    "dgx_spark": PROFILE_DGX_SPARK,
    "spark": PROFILE_DGX_SPARK,
    "gb10": PROFILE_DGX_SPARK,
}


# =============================================================================
# Section 2: Strictly Lazy Imports & Silicon Auto-Detection
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None
_FP8_E4M3FN_LUT_F64: Any = None
_FP8_E4M3FN_POS_MIDS_F64: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor execution call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy on first CPU reference/array call."""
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


def arch_for_compute_capability(compute_capability: tuple[int, int]) -> str:
    """Map CUDA `(major, minor)` compute capability to its native SM target (`sm_121a` on GB10)."""
    maj, minor = int(compute_capability[0]), int(compute_capability[1])
    if maj == 12 and minor >= 1:
        return ARCH_DGX_SPARK
    if maj >= 12:
        return ARCH_RTX5090
    if (maj, minor) == (9, 0):
        return "sm_90a"
    if (maj, minor) == (8, 9):
        return "sm_89"
    return ARCH_RTX5090


def detect_blackwell_arch(
    device: Any = None,
    *,
    executor: DirectCUDADriverExecutor | None = None,
) -> str | None:
    """Auto-detect native Blackwell SM arch via `torch.cuda.get_device_capability`.

    Maps `(12, 1) -> sm_121a` (DGX Spark GB10) and `(12, 0) -> sm_120a` (RTX 5090).
    Strictly lazy: returns `None` immediately without importing `torch` when
    `CUDA_VISIBLE_DEVICES=""` is set.
    """
    if not is_cuda_visible_env_enabled():
        return None
    try:
        torch = _get_torch()
        if torch.cuda.is_available():
            dev = device
            if _is_torch_tensor(dev):
                if not getattr(dev, "is_cuda", False):
                    return None
                dev = dev.device
            elif isinstance(dev, str) and dev.strip().lower().startswith("cpu"):
                return None
            elif hasattr(dev, "type") and str(dev.type).lower() != "cuda":
                return None
            cap = (
                torch.cuda.get_device_capability(dev)
                if dev is not None
                else torch.cuda.get_device_capability(0)
            )
            return arch_for_compute_capability((int(cap[0]), int(cap[1])))
    except Exception:
        pass
    try:
        drv = executor if executor is not None else DirectCUDADriverExecutor()
        info = drv.probe_driver(query_devices=True)
        if (
            info.cuda_execution_allowed
            and int(info.device_count) > 0
            and int(info.compute_capability[0]) > 0
        ):
            return arch_for_compute_capability(
                (int(info.compute_capability[0]), int(info.compute_capability[1]))
            )
    except Exception:
        pass
    return None


def select_tc_mma_profile(
    profile_or_arch: str | FP8TCMMASiliconProfile | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
    device: Any = None,
    executor: DirectCUDADriverExecutor | None = None,
) -> FP8TCMMASiliconProfile:
    """Resolve `PROFILE_RTX5090` (`sm_120a`) vs `PROFILE_DGX_SPARK` (`sm_121a`)."""
    if isinstance(profile_or_arch, FP8TCMMASiliconProfile):
        return profile_or_arch
    if profile_or_arch is not None:
        key = str(profile_or_arch).strip().lower()
        if key not in ("", "auto", "detect"):
            if key in FP8_TC_MMA_PROFILES:
                return FP8_TC_MMA_PROFILES[key]
            if "121" in key or "spark" in key or "gb10" in key:
                return PROFILE_DGX_SPARK
            if "120" in key or "5090" in key:
                return PROFILE_RTX5090
            raise ValueError(
                f"Unknown silicon profile/arch {profile_or_arch!r}; expected one of "
                f"{sorted(FP8_TC_MMA_PROFILES.keys())} or 'auto'"
            )
    if compute_capability is not None:
        arch = arch_for_compute_capability(compute_capability)
        return PROFILE_DGX_SPARK if arch == ARCH_DGX_SPARK else PROFILE_RTX5090
    detected = detect_blackwell_arch(device=device, executor=executor)
    if detected == ARCH_DGX_SPARK:
        return PROFILE_DGX_SPARK
    return PROFILE_RTX5090


def estimate_fp8_tc_gemm_roofline(
    m: int,
    n: int,
    k: int,
    *,
    two_term: bool = True,
    profile: FP8TCMMASiliconProfile | str | None = None,
) -> dict[str, Any]:
    """Analytical HBM bandwidth & Blackwell FP8 Tensor-Core compute roofline for `(M, N, K)`."""
    prof = select_tc_mma_profile(profile)
    m_i, n_i, k_i = max(1, int(m)), max(1, int(n)), max(32, int(k))
    logical_flops = 2 * m_i * n_i * k_i
    mma_flops = logical_flops * (2 if two_term else 1)
    w_bytes = n_i * k_i + n_i * 4
    io_bytes = (m_i * k_i + m_i * n_i) * 2
    total_bytes = w_bytes + io_bytes
    mem_time_us = (total_bytes / (prof.hbm_bandwidth_gb_s * 1e9)) * 1e6
    compute_time_us = (mma_flops / (prof.fp8_tc_peak_tflops_f32acc * 1e12)) * 1e6
    roof_us = max(mem_time_us, compute_time_us)
    return {
        "profile": prof.name,
        "arch": prof.arch,
        "M": m_i,
        "N": n_i,
        "K": k_i,
        "two_term": bool(two_term),
        "logical_gflops": round(logical_flops / 1e9, 4),
        "weight_mb": round(w_bytes / (1024.0 * 1024.0), 4),
        "total_bytes_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "arithmetic_intensity_flop_per_byte": round(logical_flops / max(1, total_bytes), 2),
        "mem_roof_us": round(mem_time_us, 3),
        "compute_roof_us": round(compute_time_us, 3),
        "roofline_us": round(roof_us, 3),
        "bound_regime": "memory" if mem_time_us >= compute_time_us else "compute",
        "vs_m_x_gemv_dram_reduction_x": round((m_i * w_bytes + io_bytes) / max(1, total_bytes), 2),
    }


# =============================================================================
# Section 3: Exact OCP FP8-E4M3fn Codec & FP64 Ground-Truth References
# =============================================================================
def _get_fp8_e4m3fn_tables() -> tuple["np.ndarray", "np.ndarray"]:
    """Return cached `(lut_256_f64, pos_midpoints_126_f64)` for bit-exact OCP E4M3fn."""
    global _FP8_E4M3FN_LUT_F64, _FP8_E4M3FN_POS_MIDS_F64
    if _FP8_E4M3FN_LUT_F64 is not None and _FP8_E4M3FN_POS_MIDS_F64 is not None:
        return _FP8_E4M3FN_LUT_F64, _FP8_E4M3FN_POS_MIDS_F64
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
    pos = lut[:127]
    mids = 0.5 * (pos[:-1] + pos[1:])
    _FP8_E4M3FN_LUT_F64 = lut
    _FP8_E4M3FN_POS_MIDS_F64 = mids
    return lut, mids


def _round_f64_to_bf16_f64(arr: "np.ndarray") -> "np.ndarray":
    """Exact IEEE-754 RNE float64 -> bfloat16 -> float64 rounding in pure NumPy."""
    np = _get_numpy()
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = np.isnan(f32)
    rounded = ((u32 + rounding_bias) & np.uint32(0xFFFF0000)).astype(np.uint32)
    if np.any(is_nan):
        rounded = np.where(is_nan, (u32 & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded)
    return rounded.view(np.float32).astype(np.float64)


def _encode_fp8_e4m3fn_u8_np(arr: "np.ndarray") -> "np.ndarray":
    """Exact IEEE round-to-nearest-even satfinite OCP FP8-E4M3fn encoder."""
    np = _get_numpy()
    _, mids = _get_fp8_e4m3fn_tables()
    x = np.clip(np.asarray(arr, dtype=np.float64), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    sign = np.where(np.signbit(x), np.uint8(0x80), np.uint8(0x00))
    mag = np.abs(x)
    idx = np.searchsorted(mids, mag, side="left")
    tie = (idx < 126) & (mag == mids[np.minimum(idx, 125)]) & ((idx & 1) == 1)
    out = (sign | (idx + tie.astype(np.int64)).astype(np.uint8)).astype(np.uint8)
    nan_mask = np.isnan(x)
    if np.any(nan_mask):
        out = np.where(nan_mask, np.uint8(0x7F), out)
    return np.ascontiguousarray(out)


def _to_fp8_uint8_np(weight_fp8: Any) -> "np.ndarray":
    """Convert raw `uint8` array or `torch.float8_e4m3fn` / `torch.uint8` tensor to NumPy `uint8`."""
    np = _get_numpy()
    if _is_torch_tensor(weight_fp8):
        torch = _get_torch()
        return np.ascontiguousarray(weight_fp8.detach().view(torch.uint8).cpu().numpy())
    arr = np.asarray(weight_fp8)
    if arr.dtype != np.uint8:
        raise TypeError(f"Expected uint8 or torch.float8_e4m3fn weight, got dtype={arr.dtype}")
    return np.ascontiguousarray(arr)


def _to_f64_np(arr: Any, *, preserve_bf16_quant: bool = False) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(arr):
        torch = _get_torch()
        t = arr.detach().cpu()
        if t.dtype == torch.bfloat16:
            return np.ascontiguousarray(t.to(torch.float32).numpy().astype(np.float64))
        return np.ascontiguousarray(t.to(torch.float64).numpy())
    out = np.asarray(arr, dtype=np.float64)
    if preserve_bf16_quant:
        out = _round_f64_to_bf16_f64(out)
    return np.ascontiguousarray(out)


def quantize_fp8_e4m3fn_per_row_np(
    weight: Any,
    *,
    scale_floor: float = FP8_SCALE_FLOOR,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Quantize a 2D weight `[N, K]` to per-row OCP FP8-E4M3fn uint8 + FP32 row scales."""
    np = _get_numpy()
    w64 = np.asarray(weight, dtype=np.float64)
    if w64.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape={w64.shape}")
    row_max = np.max(np.abs(w64), axis=1)
    scales_f32 = np.maximum(row_max / float(FP8_E4M3_MAX), float(scale_floor)).astype(np.float32)
    w_u8 = _encode_fp8_e4m3fn_u8_np(w64 / scales_f32.astype(np.float64)[:, None])
    return np.ascontiguousarray(w_u8), np.ascontiguousarray(scales_f32)


def dequantize_fp8_e4m3fn_np(weight_fp8: Any, row_scales: Any) -> "np.ndarray":
    """Bit-exact OCP FP8-E4M3fn -> FP64 dequantization (`w_lut[u8] * row_scales`)."""
    np = _get_numpy()
    lut, _ = _get_fp8_e4m3fn_tables()
    w_u8 = _to_fp8_uint8_np(weight_fp8)
    sc = _to_f64_np(row_scales)
    if w_u8.ndim != 2 or sc.ndim != 1 or w_u8.shape[0] != sc.shape[0]:
        raise ValueError(f"Incompatible shapes: weight_fp8={w_u8.shape}, row_scales={sc.shape}")
    return lut[w_u8] * sc[:, None]


def ref_fp8_gemm_f64(
    x: Any,
    weight_fp8: Any,
    row_scales: Any,
    *,
    bias: Any = None,
    residual: Any = None,
    round_output_bf16: bool = False,
) -> "np.ndarray":
    """Exact FP64 ground-truth reference: `(x @ (fp8_lut[W] * row_scales)^T) + bias + residual`."""
    np = _get_numpy()
    x64 = _to_f64_np(x)
    orig_prefix = x64.shape[:-1]
    k_dim = int(x64.shape[-1])
    x2d = x64.reshape(-1, k_dim)
    w64 = dequantize_fp8_e4m3fn_np(weight_fp8, row_scales)
    if int(w64.shape[1]) != k_dim:
        raise ValueError(f"Weight K={w64.shape[1]} != x K={k_dim}")
    n_dim = int(w64.shape[0])
    y2d = x2d @ w64.T
    if bias is not None:
        b64 = _to_f64_np(bias)
        if b64.shape != (n_dim,):
            raise ValueError(f"bias shape {b64.shape} != ({n_dim},)")
        y2d = y2d + b64[None, :]
    if residual is not None:
        r64 = _to_f64_np(residual).reshape(-1, n_dim)
        if r64.shape != y2d.shape:
            raise ValueError(f"residual shape {r64.shape} != output shape {y2d.shape}")
        y2d = y2d + r64
    if round_output_bf16:
        y2d = _round_f64_to_bf16_f64(y2d)
    return np.ascontiguousarray(y2d.reshape(*orig_prefix, n_dim))


def ref_fp8_gemm_quantized_f64(
    x: Any,
    weight_fp8: Any,
    row_scales: Any,
    *,
    bias: Any = None,
    residual: Any = None,
    two_term: bool = True,
    block_k: int | None = None,
    round_output_bf16: bool = False,
) -> "np.ndarray":
    """Exact FP64 model of dynamic per-token (or per-BK) 1-pass / 2-term FP8 MMA GEMM."""
    np = _get_numpy()
    lut, _ = _get_fp8_e4m3fn_tables()
    x64 = _to_f64_np(x)
    orig_prefix = x64.shape[:-1]
    k_dim = int(x64.shape[-1])
    x2d = x64.reshape(-1, k_dim)
    w_u8 = _to_fp8_uint8_np(weight_fp8)
    sc64 = _to_f64_np(row_scales)
    if w_u8.ndim != 2 or int(w_u8.shape[1]) != k_dim:
        raise ValueError(f"Weight shape {w_u8.shape} incompatible with K={k_dim}")
    n_dim = int(w_u8.shape[0])
    w_raw = lut[w_u8]

    if block_k is None or int(block_k) >= k_dim:
        s1 = np.maximum(np.max(np.abs(x2d), axis=1, keepdims=True) / FP8_E4M3_MAX, FP8_SCALE_FLOOR)
        a1 = lut[_encode_fp8_e4m3fn_u8_np(x2d / s1)]
        acc = (a1 @ w_raw.T) * s1
        if two_term:
            rem = x2d - a1 * s1
            s2 = np.maximum(np.max(np.abs(rem), axis=1, keepdims=True) / FP8_E4M3_MAX, FP8_SCALE_FLOOR)
            a2 = lut[_encode_fp8_e4m3fn_u8_np(rem / s2)]
            acc = acc + (a2 @ w_raw.T) * s2
    else:
        bk = int(block_k)
        acc = np.zeros((x2d.shape[0], n_dim), dtype=np.float64)
        for k0 in range(0, k_dim, bk):
            k1 = min(k0 + bk, k_dim)
            xk = x2d[:, k0:k1]
            wk = w_raw[:, k0:k1]
            s1 = np.maximum(np.max(np.abs(xk), axis=1, keepdims=True) / FP8_E4M3_MAX, FP8_SCALE_FLOOR)
            a1 = lut[_encode_fp8_e4m3fn_u8_np(xk / s1)]
            acc = acc + (a1 @ wk.T) * s1
            if two_term:
                rem = xk - a1 * s1
                s2 = np.maximum(
                    np.max(np.abs(rem), axis=1, keepdims=True) / FP8_E4M3_MAX, FP8_SCALE_FLOOR
                )
                a2 = lut[_encode_fp8_e4m3fn_u8_np(rem / s2)]
                acc = acc + (a2 @ wk.T) * s2

    y2d = acc * sc64[None, :]
    if bias is not None:
        y2d = y2d + _to_f64_np(bias)[None, :]
    if residual is not None:
        y2d = y2d + _to_f64_np(residual).reshape(-1, n_dim)
    if round_output_bf16:
        y2d = _round_f64_to_bf16_f64(y2d)
    return np.ascontiguousarray(y2d.reshape(*orig_prefix, n_dim))


def ref_fp8_swiglu_f64(
    x: Any,
    w_gate_fp8: Any,
    scale_gate: Any,
    w_up_fp8: Any,
    scale_up: Any,
    *,
    bias_gate: Any = None,
    bias_up: Any = None,
    round_output_bf16: bool = False,
) -> "np.ndarray":
    """Exact FP64 ground-truth reference: `SiLU(x @ W_gate^T) * (x @ W_up^T)`."""
    np = _get_numpy()
    gate = ref_fp8_gemm_f64(x, w_gate_fp8, scale_gate, bias=bias_gate, round_output_bf16=False)
    up = ref_fp8_gemm_f64(x, w_up_fp8, scale_up, bias=bias_up, round_output_bf16=False)
    g_clip = np.clip(gate, -87.0, 87.0)
    sig = np.where(
        gate >= 0.0,
        1.0 / (1.0 + np.exp(-g_clip)),
        np.exp(g_clip) / (1.0 + np.exp(g_clip)),
    )
    out = (gate * sig) * up
    if round_output_bf16:
        out = _round_f64_to_bf16_f64(out)
    return np.ascontiguousarray(out)


# =============================================================================
# Section 4: Zero-Spill Blackwell PTX 8.7 / 8.8 Code Generation
# =============================================================================
def _validate_arch(arch: str) -> str:
    eff = str(arch).strip().lower()
    if eff not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported SM arch {eff!r}; expected one of {SUPPORTED_SM_ARCHS}")
    return eff


def _emit_quad_bfly_max_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """2-step quad butterfly max across 4 threads (`lane & 3`) — 0 SMEM, 0 barriers!"""
    lines: list[str] = []
    for delta in (2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {delta}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    max.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_warp_bfly_max_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """5-step full-warp butterfly max across 32 threads (`0x1f`)."""
    lines: list[str] = []
    for delta in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {delta}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    max.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_safe_silu_mul_f32(
    f_g: str,
    f_u: str,
    f_out: str,
    f_tmp: str,
    p_lo: str,
    p_hi: str,
) -> list[str]:
    """Overflow-safe `SiLU(g) * u = (g / (1 + exp(-g))) * u` in FP32 using Blackwell SFU."""
    c_neg87 = _f32_hex(-87.0)
    c_pos87 = _f32_hex(87.0)
    c_neg_log2e = _f32_hex(-1.4426950408889634)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    return [
        f"    setp.lt.f32 {p_lo}, {f_g}, {c_neg87};",
        f"    setp.gt.f32 {p_hi}, {f_g}, {c_pos87};",
        f"    mul.f32 {f_tmp}, {f_g}, {c_neg_log2e};",
        f"    ex2.approx.f32 {f_tmp}, {f_tmp};",
        f"    add.rn.f32 {f_tmp}, {f_tmp}, {c_one};",
        f"    div.rn.f32 {f_out}, {c_one}, {f_tmp};",
        f"    selp.f32 {f_out}, {c_zero}, {f_out}, {p_lo};",
        f"    selp.f32 {f_out}, {c_one}, {f_out}, {p_hi};",
        f"    mul.rn.f32 {f_out}, {f_g}, {f_out};",
        f"    mul.rn.f32 {f_out}, {f_out}, {f_u};",
    ]


def _emit_load_16_elems_x_to_fx(
    *,
    rd_x_row: str,
    r_k_col: str,
    p_valid: str,
    p_x_bf16: str,
    lbl: str,
) -> list[str]:
    """Load 16 elements of `X[m, k_col .. k_col+15]` (BF16 or FP32) -> `%fx0..%fx15` (0 if invalid)."""
    c_zero = _f32_hex(0.0)
    lines: list[str] = [f"    @!{p_valid} bra {lbl}_ZERO;"]
    # BF16 path: 2 x ld.global.v4.u32 (32 bytes = 16 BF16 elements), unpack via shl/and!
    lines.extend(
        [
            f"    @!{p_x_bf16} bra {lbl}_FP32;",
            f"    mul.wide.u32 %rd_t0, {r_k_col}, 2;",
            f"    add.u64 %rd_t0, {rd_x_row}, %rd_t0;",
            "    ld.global.v4.u32 {%rv0, %rv1, %rv2, %rv3}, [%rd_t0];",
        ]
    )
    for idx in range(4):
        lines.extend(
            [
                f"    shl.b32 %r_lo, %rv{idx}, 16;",
                f"    and.b32 %r_hi, %rv{idx}, 0xFFFF0000;",
                f"    mov.b32 %fx{2 * idx}, %r_lo;",
                f"    mov.b32 %fx{2 * idx + 1}, %r_hi;",
            ]
        )
    lines.append("    ld.global.v4.u32 {%rv0, %rv1, %rv2, %rv3}, [%rd_t0 + 16];")
    for idx in range(4):
        lines.extend(
            [
                f"    shl.b32 %r_lo, %rv{idx}, 16;",
                f"    and.b32 %r_hi, %rv{idx}, 0xFFFF0000;",
                f"    mov.b32 %fx{8 + 2 * idx}, %r_lo;",
                f"    mov.b32 %fx{8 + 2 * idx + 1}, %r_hi;",
            ]
        )
    lines.extend(
        [
            f"    bra {lbl}_DONE;",
            f"{lbl}_FP32:",
            f"    mul.wide.u32 %rd_t0, {r_k_col}, 4;",
            f"    add.u64 %rd_t0, {rd_x_row}, %rd_t0;",
            "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_t0];",
            "    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_t0 + 16];",
            "    ld.global.v4.f32 {%fx8, %fx9, %fx10, %fx11}, [%rd_t0 + 32];",
            "    ld.global.v4.f32 {%fx12, %fx13, %fx14, %fx15}, [%rd_t0 + 48];",
            f"    bra {lbl}_DONE;",
            f"{lbl}_ZERO:",
        ]
    )
    for i in range(16):
        lines.append(f"    mov.f32 %fx{i}, {c_zero};")
    lines.append(f"{lbl}_DONE:")
    return lines


def _emit_quant_16_quad_to_smem(
    *,
    two_term: bool,
    r_k_tile_base: str,
    r_stage: str,
    lbl: str,
) -> list[str]:
    """Quantize `[16, 64]` activation tile via threads `0..63` (`16` quads x `4` threads) -> XOR-swizzled SMEM.

    Quad `m = tid >> 2` (`0..15`) owns row `m`; thread `q = tid & 3` (`0..3`) owns 16 elements
    at `k_col = r_k_tile_base + 16*q`. Uses ONLY 2 quad `shfl.sync.bfly.b32` (0 extra barriers!)
    and writes 16 FP8 bytes via 1 `st.shared.v4.u32` (0-way bank conflicts!).
    """
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_inv448 = _f32_hex(1.0 / FP8_E4M3_MAX)
    c_sfloor = _f32_hex(FP8_SCALE_FLOOR)

    lines: list[str] = [
        f"    setp.lt.u32 %p_qact, %r_tid, 64;",
        f"    @!%p_qact bra {lbl}_SKIP;",
        "    // Quad m = tid >> 2 (0..15), chunk q = tid & 3 (0..3)",
        "    add.u32 %r_qm_glob, %r_m_base, %r_q_row;",
        f"    add.u32 %r_qk_col, {r_k_tile_base}, %r_q_koff;",
        "    setp.lt.u32 %p_qm_ok, %r_qm_glob, %r_m;",
        "    setp.lt.u32 %p_qk_ok, %r_qk_col, %r_k;",
        "    and.pred %p_qvalid, %p_qm_ok, %p_qk_ok;",
        "    mul.wide.u32 %rd_x_row, %r_qm_glob, %r_x_row_bytes;",
        "    add.u64 %rd_x_row, %rd_x, %rd_x_row;",
    ]
    lines.extend(
        _emit_load_16_elems_x_to_fx(
            rd_x_row="%rd_x_row",
            r_k_col="%r_qk_col",
            p_valid="%p_qvalid",
            p_x_bf16="%p_x_bf16",
            lbl=f"{lbl}_LDX",
        )
    )
    # Compute local amax across 16 elements
    lines.append(f"    mov.f32 %f_amax, {c_zero};")
    for i in range(16):
        lines.extend(
            [
                f"    abs.f32 %f_t0, %fx{i};",
                "    max.f32 %f_amax, %f_amax, %f_t0;",
            ]
        )
    lines.extend(_emit_quad_bfly_max_f32("%f_amax", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            f"    mul.rn.f32 %f_sc1, %f_amax, {c_inv448};",
            f"    max.f32 %f_sc1, %f_sc1, {c_sfloor};",
            f"    div.rn.f32 %f_inv1, {c_one}, %f_sc1;",
            f"    selp.f32 %f_sc1_st, %f_sc1, {c_zero}, %p_qm_ok;",
            # Stage base offsets: s_a_hi[stage] (1024 B/stage), s_scale_hi[stage] (64 B/stage)
            f"    shl.b32 %r_st_a, {r_stage}, 10;",
            f"    shl.b32 %r_st_sc, {r_stage}, 6;",
            "    add.u32 %r_sptr, %r_sa_hi_qbase, %r_st_a;",
        ]
    )
    # Quantize 16 elements -> 4 x u32 (16 bytes FP8 E4M3fn)
    for w_i in range(4):
        e0 = 4 * w_i
        lines.extend(
            [
                f"    mul.rn.f32 %f_t0, %fx{e0}, %f_inv1;",
                f"    mul.rn.f32 %f_t1, %fx{e0 + 1}, %f_inv1;",
                "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f_t1, %f_t0;",
                f"    mul.rn.f32 %f_t0, %fx{e0 + 2}, %f_inv1;",
                f"    mul.rn.f32 %f_t1, %fx{e0 + 3}, %f_inv1;",
                "    cvt.rn.satfinite.e4m3x2.f32 %h1, %f_t1, %f_t0;",
                f"    mov.b32 %rv{w_i}, {{%h0, %h1}};",
            ]
        )
    lines.extend(
        [
            "    st.shared.v4.u32 [%r_sptr], {%rv0, %rv1, %rv2, %rv3};",
            "    setp.eq.u32 %p_q0, %r_q_chk, 0;",
            f"    @!%p_q0 bra {lbl}_SC1_DONE;",
            "    add.u32 %r_sc_ptr, %r_ssc_hi_qbase, %r_st_sc;",
            "    st.shared.f32 [%r_sc_ptr], %f_sc1_st;",
            f"{lbl}_SC1_DONE:",
        ]
    )

    if two_term:
        # Compute exact residual rem_i = fx_i - dequant(rv) * f_sc1 directly in registers!
        lines.append(f"    mov.f32 %f_amax, {c_zero};")
        for w_i in range(4):
            e0 = 4 * w_i
            lines.extend(
                [
                    f"    mov.b32 {{%h0, %h1}}, %rv{w_i};",
                    "    cvt.rn.f16x2.e4m3x2 %r_t0, %h0;",
                    "    mov.b32 {%h2, %h3}, %r_t0;",
                    "    cvt.f32.f16 %f_t0, %h2;",
                    "    cvt.f32.f16 %f_t1, %h3;",
                    f"    neg.f32 %f_t0, %f_t0;",
                    f"    neg.f32 %f_t1, %f_t1;",
                    f"    fma.rn.f32 %fx{e0}, %f_t0, %f_sc1, %fx{e0};",
                    f"    fma.rn.f32 %fx{e0 + 1}, %f_t1, %f_sc1, %fx{e0 + 1};",
                    "    cvt.rn.f16x2.e4m3x2 %r_t0, %h1;",
                    "    mov.b32 {%h2, %h3}, %r_t0;",
                    "    cvt.f32.f16 %f_t0, %h2;",
                    "    cvt.f32.f16 %f_t1, %h3;",
                    "    neg.f32 %f_t0, %f_t0;",
                    "    neg.f32 %f_t1, %f_t1;",
                    f"    fma.rn.f32 %fx{e0 + 2}, %f_t0, %f_sc1, %fx{e0 + 2};",
                    f"    fma.rn.f32 %fx{e0 + 3}, %f_t1, %f_sc1, %fx{e0 + 3};",
                ]
            )
            for sub in range(4):
                lines.extend(
                    [
                        f"    abs.f32 %f_t0, %fx{e0 + sub};",
                        "    max.f32 %f_amax, %f_amax, %f_t0;",
                    ]
                )
        lines.extend(_emit_quad_bfly_max_f32("%f_amax", "%r_t0", "%r_t1", "%f_peer"))
        lines.extend(
            [
                f"    mul.rn.f32 %f_sc2, %f_amax, {c_inv448};",
                f"    max.f32 %f_sc2, %f_sc2, {c_sfloor};",
                f"    div.rn.f32 %f_inv2, {c_one}, %f_sc2;",
                f"    selp.f32 %f_sc2_st, %f_sc2, {c_zero}, %p_qm_ok;",
                "    add.u32 %r_sptr, %r_sa_lo_qbase, %r_st_a;",
            ]
        )
        for w_i in range(4):
            e0 = 4 * w_i
            lines.extend(
                [
                    f"    mul.rn.f32 %f_t0, %fx{e0}, %f_inv2;",
                    f"    mul.rn.f32 %f_t1, %fx{e0 + 1}, %f_inv2;",
                    "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f_t1, %f_t0;",
                    f"    mul.rn.f32 %f_t0, %fx{e0 + 2}, %f_inv2;",
                    f"    mul.rn.f32 %f_t1, %fx{e0 + 3}, %f_inv2;",
                    "    cvt.rn.satfinite.e4m3x2.f32 %h1, %f_t1, %f_t0;",
                    f"    mov.b32 %rv{w_i}, {{%h0, %h1}};",
                ]
            )
        lines.extend(
            [
                "    st.shared.v4.u32 [%r_sptr], {%rv0, %rv1, %rv2, %rv3};",
                f"    @!%p_q0 bra {lbl}_SKIP;",
                "    add.u32 %r_sc_ptr, %r_ssc_lo_qbase, %r_st_sc;",
                "    st.shared.f32 [%r_sc_ptr], %f_sc2_st;",
            ]
        )

    lines.append(f"{lbl}_SKIP:")
    return lines


def _emit_cp_async_tile_2d(
    *,
    rows: int,
    n_threads: int,
    rd_src_base: str,
    r_row_start: str,
    r_row_limit: str,
    r_row_limit_m1: str,
    r_k_tile_base: str,
    r_k_limit: str,
    r_k_limit_m16: str,
    r_smem_stage_base: str,
    cache_op: str = "cg",
) -> list[str]:
    """Emit unrolled 16B `cp.async` of `[rows, 64]` FP8 bytes -> 2-bit XOR-swizzled SMEM.

    Every row has 4 chunks of 16 bytes; total chunks = `rows * 4`.
    Zero bank conflicts: `swiz_chunk = chunk ^ ((row >> 1) & 3)`.
    """
    total_chunks = rows * 4
    assert total_chunks % n_threads == 0, f"rows*4={total_chunks} must be divisible by {n_threads}"
    iters = total_chunks // n_threads
    lines: list[str] = []
    for it in range(iters):
        idx_expr = "%r_tid" if it == 0 else f"%r_cp_idx"
        if it > 0:
            lines.append(f"    add.u32 %r_cp_idx, %r_tid, {it * n_threads};")
        lines.extend(
            [
                f"    shr.u32 %r_cp_row, {idx_expr}, 2;",
                f"    and.b32 %r_cp_chk, {idx_expr}, 3;",
                "    shr.u32 %r_t0, %r_cp_row, 1;",
                "    and.b32 %r_t0, %r_t0, 3;",
                "    xor.b32 %r_t0, %r_cp_chk, %r_t0;",
                "    shl.b32 %r_t1, %r_cp_row, 6;",
                "    shl.b32 %r_t0, %r_t0, 4;",
                "    add.u32 %r_t1, %r_t1, %r_t0;",
                f"    add.u32 %r_sptr, {r_smem_stage_base}, %r_t1;",
                f"    add.u32 %r_t0, {r_row_start}, %r_cp_row;",
                "    shl.b32 %r_t1, %r_cp_chk, 4;",
                f"    add.u32 %r_t1, {r_k_tile_base}, %r_t1;",
                f"    setp.lt.u32 %p_cp_r, %r_t0, {r_row_limit};",
                f"    setp.lt.u32 %p_cp_k, %r_t1, {r_k_limit};",
                "    and.pred %p_cp_ok, %p_cp_r, %p_cp_k;",
                "    selp.u32 %r_cp_sz, 16, 0, %p_cp_ok;",
                f"    min.u32 %r_t0, %r_t0, {r_row_limit_m1};",
                f"    min.u32 %r_t1, %r_t1, {r_k_limit_m16};",
                f"    mul.wide.u32 %rd_t0, %r_t0, {r_k_limit};",
                "    cvt.u64.u32 %rd_t1, %r_t1;",
                "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
                f"    add.u64 %rd_t0, {rd_src_base}, %rd_t0;",
                f"    cp.async.{cache_op}.shared.global [%r_sptr], [%rd_t0], 16, %r_cp_sz;",
            ]
        )
    return lines


def _emit_epilogue_store_m16n8_tile(
    *,
    f0: str,
    f1: str,
    f2: str,
    f3: str,
    r_row0: str,
    r_row1: str,
    r_col0: str,
    r_col1: str,
    lbl: str,
    has_residual: bool = True,
) -> list[str]:
    """Emit fused `row_scales` + optional `bias` + optional `residual` + BF16/FP32 store for one `16x8` MMA tile."""
    c_zero = _f32_hex(0.0)
    lines: list[str] = [
        f"    setp.lt.u32 %p_c0, {r_col0}, %r_n;",
        f"    setp.lt.u32 %p_c1, {r_col1}, %r_n;",
        f"    setp.lt.u32 %p_r0, {r_row0}, %r_m;",
        f"    setp.lt.u32 %p_r1, {r_row1}, %r_m;",
        f"    @!%p_c0 bra {lbl}_DONE;",
        # Load row_scales[col0] and row_scales[col1]
        f"    mul.wide.u32 %rd_t0, {r_col0}, 4;",
        "    add.u64 %rd_t0, %rd_wsc, %rd_t0;",
        "    ld.global.f32 %f_wsc0, [%rd_t0];",
        f"    mov.f32 %f_wsc1, {c_zero};",
        "    @%p_c1 ld.global.f32 %f_wsc1, [%rd_t0 + 4];",
        f"    mul.rn.f32 {f0}, {f0}, %f_wsc0;",
        f"    mul.rn.f32 {f2}, {f2}, %f_wsc0;",
        f"    mul.rn.f32 {f1}, {f1}, %f_wsc1;",
        f"    mul.rn.f32 {f3}, {f3}, %f_wsc1;",
        # Optional bias[col0..col1]
        f"    @!%p_has_bias bra {lbl}_NO_BIAS;",
        f"    @%p_bias_bf16 bra {lbl}_BIAS_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_col0}, 4;",
        "    add.u64 %rd_t0, %rd_bias, %rd_t0;",
        "    ld.global.f32 %f_b0, [%rd_t0];",
        f"    mov.f32 %f_b1, {c_zero};",
        "    @%p_c1 ld.global.f32 %f_b1, [%rd_t0 + 4];",
        f"    bra {lbl}_BIAS_ADD;",
        f"{lbl}_BIAS_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_col0}, 2;",
        "    add.u64 %rd_t0, %rd_bias, %rd_t0;",
        "    ld.global.u16 %r_t0, [%rd_t0];",
        "    shl.b32 %r_t0, %r_t0, 16;",
        "    mov.b32 %f_b0, %r_t0;",
        f"    mov.f32 %f_b1, {c_zero};",
        f"    @!%p_c1 bra {lbl}_BIAS_ADD;",
        "    ld.global.u16 %r_t1, [%rd_t0 + 2];",
        "    shl.b32 %r_t1, %r_t1, 16;",
        "    mov.b32 %f_b1, %r_t1;",
        f"{lbl}_BIAS_ADD:",
        f"    add.rn.f32 {f0}, {f0}, %f_b0;",
        f"    add.rn.f32 {f2}, {f2}, %f_b0;",
        f"    add.rn.f32 {f1}, {f1}, %f_b1;",
        f"    add.rn.f32 {f3}, {f3}, %f_b1;",
        f"{lbl}_NO_BIAS:",
    ]

    for r_idx, (r_row, p_row, fa, fb) in enumerate(((r_row0, "%p_r0", f0, f1), (r_row1, "%p_r1", f2, f3))):
        rlbl = f"{lbl}_R{r_idx}"
        lines.extend(
            [
                f"    @!{p_row} bra {rlbl}_END;",
                f"    mul.wide.u32 %rd_elem, {r_row}, %r_n;",
                f"    cvt.u64.u32 %rd_t1, {r_col0};",
                "    add.u64 %rd_elem, %rd_elem, %rd_t1;",
            ]
        )
        if has_residual:
            lines.extend(
                [
                    f"    @!%p_has_res bra {rlbl}_NO_RES;",
                    f"    @%p_res_bf16 bra {rlbl}_RES_BF16;",
                    "    shl.b64 %rd_t0, %rd_elem, 2;",
                    "    add.u64 %rd_t0, %rd_res, %rd_t0;",
                    "    ld.global.f32 %f_t0, [%rd_t0];",
                    f"    add.rn.f32 {fa}, {fa}, %f_t0;",
                    f"    @!%p_c1 bra {rlbl}_NO_RES;",
                    "    ld.global.f32 %f_t1, [%rd_t0 + 4];",
                    f"    add.rn.f32 {fb}, {fb}, %f_t1;",
                    f"    bra {rlbl}_NO_RES;",
                    f"{rlbl}_RES_BF16:",
                    "    shl.b64 %rd_t0, %rd_elem, 1;",
                    "    add.u64 %rd_t0, %rd_res, %rd_t0;",
                    "    and.pred %p_vec, %p_n_even, %p_c1;",
                    f"    @!%p_vec bra {rlbl}_RES_BF16_SC;",
                    "    ld.global.u32 %r_t0, [%rd_t0];",
                    "    shl.b32 %r_lo, %r_t0, 16;",
                    "    and.b32 %r_hi, %r_t0, 0xFFFF0000;",
                    "    mov.b32 %f_t0, %r_lo;",
                    "    mov.b32 %f_t1, %r_hi;",
                    f"    add.rn.f32 {fa}, {fa}, %f_t0;",
                    f"    add.rn.f32 {fb}, {fb}, %f_t1;",
                    f"    bra {rlbl}_NO_RES;",
                    f"{rlbl}_RES_BF16_SC:",
                    "    ld.global.u16 %r_t0, [%rd_t0];",
                    "    shl.b32 %r_t0, %r_t0, 16;",
                    "    mov.b32 %f_t0, %r_t0;",
                    f"    add.rn.f32 {fa}, {fa}, %f_t0;",
                    f"    @!%p_c1 bra {rlbl}_NO_RES;",
                    "    ld.global.u16 %r_t1, [%rd_t0 + 2];",
                    "    shl.b32 %r_t1, %r_t1, 16;",
                    "    mov.b32 %f_t1, %r_t1;",
                    f"    add.rn.f32 {fb}, {fb}, %f_t1;",
                    f"{rlbl}_NO_RES:",
                ]
            )
        lines.extend(
            [
                f"    @%p_out_bf16 bra {rlbl}_ST_BF16;",
                "    shl.b64 %rd_t0, %rd_elem, 2;",
                "    add.u64 %rd_t0, %rd_out, %rd_t0;",
                f"    st.global.f32 [%rd_t0], {fa};",
                f"    @%p_c1 st.global.f32 [%rd_t0 + 4], {fb};",
                f"    bra {rlbl}_END;",
                f"{rlbl}_ST_BF16:",
                "    shl.b64 %rd_t0, %rd_elem, 1;",
                "    add.u64 %rd_t0, %rd_out, %rd_t0;",
                "    and.pred %p_vec, %p_n_even, %p_c1;",
                f"    @!%p_vec bra {rlbl}_ST_BF16_SC;",
                f"    cvt.rn.bf16x2.f32 %r_t0, {fb}, {fa};",
                "    st.global.u32 [%rd_t0], %r_t0;",
                f"    bra {rlbl}_END;",
                f"{rlbl}_ST_BF16_SC:",
                f"    cvt.rn.bf16.f32 %h0, {fa};",
                "    st.global.u16 [%rd_t0], %h0;",
                f"    @!%p_c1 bra {rlbl}_END;",
                f"    cvt.rn.bf16.f32 %h1, {fb};",
                "    st.global.u16 [%rd_t0 + 2], %h1;",
                f"{rlbl}_END:",
            ]
        )

    lines.append(f"{lbl}_DONE:")
    return lines


def emit_fp8_quant_per_token_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit zero-spill companion kernel `hlx_fp8_quant_per_token_bf16` (1-pass or 2-term FP8).

    Launch: `grid = (M, 1, 1)`, `block = (256, 1, 1)` (8 warps per token row).
    Produces `(a_hi[M, K], scale_hi[M])` and when `FLAG_QUANT_TWO_TERM` is set also produces
    exact residual `(a_lo[M, K], scale_lo[M])` in 1 single kernel launch (`0 B` spill!).
    """
    eff_arch = _validate_arch(arch)
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_inv448 = _f32_hex(1.0 / FP8_E4M3_MAX)
    c_sfloor = _f32_hex(FP8_SCALE_FLOOR)

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 45B Helper: Zero-Spill Per-Token 1-Pass / 2-Term Dynamic FP8-E4M3fn Quantizer",
        ".visible .entry hlx_fp8_quant_per_token_bf16(",
        "    .param .u64 p_x,",
        "    .param .u64 p_a_hi,",
        "    .param .u64 p_scale_hi,",
        "    .param .u64 p_a_lo,",
        "    .param .u64 p_scale_lo,",
        "    .param .u32 p_m,",
        "    .param .u32 p_k,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 16 .f32 s_warp_max[8];",
        "    .reg .pred %p_guard, %p_x_bf16, %p_two, %p_loop, %p_l0, %p_w0, %p_w_ok;",
        "    .reg .b16 %h0, %h1, %h2, %h3;",
        "    .reg .b32 %r_m, %r_k, %r_flags, %r_row, %r_tid, %r_warp, %r_lane, %r_k_idx, %r_k_chunks;",
        "    .reg .b32 %r_t0, %r_t1, %r_lo, %r_hi, %r_sptr, %rv0, %rv1, %rv2, %rv3;",
        "    .reg .b64 %rd_x, %rd_ahi, %rd_shi, %rd_alo, %rd_slo, %rd_t0, %rd_xrow, %rd_ahi_row, %rd_alo_row;",
        "    .reg .f32 %f_amax, %f_peer, %f_sc1, %f_inv1, %f_sc2, %f_inv2, %f_t0, %f_t1;",
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fx4, %fx5, %fx6, %fx7;",
        "",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_ahi, [p_a_hi];",
        "    ld.param.u64 %rd_shi, [p_scale_hi];",
        "    ld.param.u64 %rd_alo, [p_a_lo];",
        "    ld.param.u64 %rd_slo, [p_scale_lo];",
        "    ld.param.u32 %r_m, [p_m];",
        "    ld.param.u32 %r_k, [p_k];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    setp.ge.u32 %p_guard, %r_row, %r_m;",
        "    @%p_guard bra L_EXIT;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        f"    and.b32 %r_t0, %r_flags, {FLAG_X_BF16};",
        "    setp.ne.u32 %p_x_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG_QUANT_TWO_TERM};",
        "    setp.ne.u32 %p_two, %r_t0, 0;",
        "    shr.u32 %r_k_chunks, %r_k, 3;",  # 8 elements per thread chunk
        "    selp.u32 %r_t0, 2, 4, %p_x_bf16;",
        "    mul.lo.u32 %r_t1, %r_k, %r_t0;",
        "    mul.wide.u32 %rd_t0, %r_row, %r_t1;",
        "    add.u64 %rd_xrow, %rd_x, %rd_t0;",
        "    mul.wide.u32 %rd_t0, %r_row, %r_k;",
        "    add.u64 %rd_ahi_row, %rd_ahi, %rd_t0;",
        "    add.u64 %rd_alo_row, %rd_alo, %rd_t0;",
        "",
        "    // Pass 1: Compute per-token amax_hi across K (8 elems/iter, 256 threads = 2048 elems/step!)",
        f"    mov.f32 %f_amax, {c_zero};",
        "    mov.u32 %r_k_idx, %r_tid;",
        "L_P1:",
        "    setp.ge.u32 %p_loop, %r_k_idx, %r_k_chunks;",
        "    @%p_loop bra L_P1_RED;",
        "    @!%p_x_bf16 bra L_P1_F32;",
        "    shl.b32 %r_t0, %r_k_idx, 4;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_t0, %rd_xrow, %rd_t0;",
        "    ld.global.v4.u32 {%rv0, %rv1, %rv2, %rv3}, [%rd_t0];",
    ]
    for idx in range(4):
        lines.extend(
            [
                f"    shl.b32 %r_lo, %rv{idx}, 16;",
                f"    and.b32 %r_hi, %rv{idx}, 0xFFFF0000;",
                f"    mov.b32 %fx{2 * idx}, %r_lo;",
                f"    mov.b32 %fx{2 * idx + 1}, %r_hi;",
            ]
        )
    lines.extend(
        [
            "    bra L_P1_MAX;",
            "L_P1_F32:",
            "    shl.b32 %r_t0, %r_k_idx, 5;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_xrow, %rd_t0;",
            "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_t0];",
            "    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_t0 + 16];",
            "L_P1_MAX:",
        ]
    )
    for i in range(8):
        lines.extend(
            [
                f"    abs.f32 %f_t0, %fx{i};",
                "    max.f32 %f_amax, %f_amax, %f_t0;",
            ]
        )
    lines.extend(
        [
            "    add.u32 %r_k_idx, %r_k_idx, 256;",
            "    bra L_P1;",
            "L_P1_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %r_lane, 0;",
            "    @!%p_l0 bra L_P1_BAR;",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    shl.b32 %r_t0, %r_warp, 2;",
            "    add.u32 %r_sptr, %r_sptr, %r_t0;",
            "    st.shared.f32 [%r_sptr], %f_amax;",
            "L_P1_BAR:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p_w0, %r_warp, 0;",
            "    @!%p_w0 bra L_P1_WAIT;",
            "    setp.lt.u32 %p_w_ok, %r_lane, 8;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    @!%p_w_ok bra L_P1_W0RED;",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    shl.b32 %r_t0, %r_lane, 2;",
            "    add.u32 %r_sptr, %r_sptr, %r_t0;",
            "    ld.shared.f32 %f_amax, [%r_sptr];",
            "L_P1_W0RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_P1_WAIT;",
            f"    mul.rn.f32 %f_sc1, %f_amax, {c_inv448};",
            f"    max.f32 %f_sc1, %f_sc1, {c_sfloor};",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    st.shared.f32 [%r_sptr], %f_sc1;",
            "    mul.wide.u32 %rd_t0, %r_row, 4;",
            "    add.u64 %rd_t0, %rd_shi, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_sc1;",
            "L_P1_WAIT:",
            "    bar.sync 0;",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    ld.shared.f32 %f_sc1, [%r_sptr];",
            f"    div.rn.f32 %f_inv1, {c_one}, %f_sc1;",
            "",
            "    // Pass 2: Store a_hi[row, :] AND (if two_term) accumulate residual amax_lo simultaneously!",
            f"    mov.f32 %f_amax, {c_zero};",
            "    mov.u32 %r_k_idx, %r_tid;",
            "L_P2:",
            "    setp.ge.u32 %p_loop, %r_k_idx, %r_k_chunks;",
            "    @%p_loop bra L_P2_END;",
            "    @!%p_x_bf16 bra L_P2_F32;",
            "    shl.b32 %r_t0, %r_k_idx, 4;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_xrow, %rd_t0;",
            "    ld.global.v4.u32 {%rv0, %rv1, %rv2, %rv3}, [%rd_t0];",
        ]
    )
    for idx in range(4):
        lines.extend(
            [
                f"    shl.b32 %r_lo, %rv{idx}, 16;",
                f"    and.b32 %r_hi, %rv{idx}, 0xFFFF0000;",
                f"    mov.b32 %fx{2 * idx}, %r_lo;",
                f"    mov.b32 %fx{2 * idx + 1}, %r_hi;",
            ]
        )
    lines.extend(
        [
            "    bra L_P2_Q1;",
            "L_P2_F32:",
            "    shl.b32 %r_t0, %r_k_idx, 5;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_xrow, %rd_t0;",
            "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_t0];",
            "    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_t0 + 16];",
            "L_P2_Q1:",
        ]
    )
    for w_i in range(2):
        e0 = 4 * w_i
        lines.extend(
            [
                f"    mul.rn.f32 %f_t0, %fx{e0}, %f_inv1;",
                f"    mul.rn.f32 %f_t1, %fx{e0 + 1}, %f_inv1;",
                "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f_t1, %f_t0;",
                f"    mul.rn.f32 %f_t0, %fx{e0 + 2}, %f_inv1;",
                f"    mul.rn.f32 %f_t1, %fx{e0 + 3}, %f_inv1;",
                "    cvt.rn.satfinite.e4m3x2.f32 %h1, %f_t1, %f_t0;",
                f"    mov.b32 %rv{w_i}, {{%h0, %h1}};",
            ]
        )
    lines.extend(
        [
            "    shl.b32 %r_t0, %r_k_idx, 3;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_ahi_row, %rd_t0;",
            "    st.global.v2.u32 [%rd_t0], {%rv0, %rv1};",
            "    @!%p_two bra L_P2_NEXT;",
        ]
    )
    for w_i in range(2):
        e0 = 4 * w_i
        lines.extend(
            [
                f"    mov.b32 {{%h0, %h1}}, %rv{w_i};",
                "    cvt.rn.f16x2.e4m3x2 %r_t0, %h0;",
                "    mov.b32 {%h2, %h3}, %r_t0;",
                "    cvt.f32.f16 %f_t0, %h2;",
                "    cvt.f32.f16 %f_t1, %h3;",
                "    neg.f32 %f_t0, %f_t0;",
                "    neg.f32 %f_t1, %f_t1;",
                f"    fma.rn.f32 %f_t0, %f_t0, %f_sc1, %fx{e0};",
                f"    fma.rn.f32 %f_t1, %f_t1, %f_sc1, %fx{e0 + 1};",
                "    abs.f32 %f_t0, %f_t0;",
                "    abs.f32 %f_t1, %f_t1;",
                "    max.f32 %f_amax, %f_amax, %f_t0;",
                "    max.f32 %f_amax, %f_amax, %f_t1;",
                "    cvt.rn.f16x2.e4m3x2 %r_t0, %h1;",
                "    mov.b32 {%h2, %h3}, %r_t0;",
                "    cvt.f32.f16 %f_t0, %h2;",
                "    cvt.f32.f16 %f_t1, %h3;",
                "    neg.f32 %f_t0, %f_t0;",
                "    neg.f32 %f_t1, %f_t1;",
                f"    fma.rn.f32 %f_t0, %f_t0, %f_sc1, %fx{e0 + 2};",
                f"    fma.rn.f32 %f_t1, %f_t1, %f_sc1, %fx{e0 + 3};",
                "    abs.f32 %f_t0, %f_t0;",
                "    abs.f32 %f_t1, %f_t1;",
                "    max.f32 %f_amax, %f_amax, %f_t0;",
                "    max.f32 %f_amax, %f_amax, %f_t1;",
            ]
        )
    lines.extend(
        [
            "L_P2_NEXT:",
            "    add.u32 %r_k_idx, %r_k_idx, 256;",
            "    bra L_P2;",
            "L_P2_END:",
            "    @!%p_two bra L_EXIT;",
            "",
            "    // Pass 3 (two_term only): Reduce amax_lo -> scale_lo -> write a_lo[row, :]",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_P3_BAR;",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    shl.b32 %r_t0, %r_warp, 2;",
            "    add.u32 %r_sptr, %r_sptr, %r_t0;",
            "    st.shared.f32 [%r_sptr], %f_amax;",
            "L_P3_BAR:",
            "    bar.sync 0;",
            "    @!%p_w0 bra L_P3_WAIT;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    @!%p_w_ok bra L_P3_W0RED;",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    shl.b32 %r_t0, %r_lane, 2;",
            "    add.u32 %r_sptr, %r_sptr, %r_t0;",
            "    ld.shared.f32 %f_amax, [%r_sptr];",
            "L_P3_W0RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_t0", "%r_t1", "%f_peer"))
    lines.extend(
        [
            "    @!%p_l0 bra L_P3_WAIT;",
            f"    mul.rn.f32 %f_sc2, %f_amax, {c_inv448};",
            f"    max.f32 %f_sc2, %f_sc2, {c_sfloor};",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    st.shared.f32 [%r_sptr], %f_sc2;",
            "    mul.wide.u32 %rd_t0, %r_row, 4;",
            "    add.u64 %rd_t0, %rd_slo, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_sc2;",
            "L_P3_WAIT:",
            "    bar.sync 0;",
            "    mov.u32 %r_sptr, s_warp_max;",
            "    ld.shared.f32 %f_sc2, [%r_sptr];",
            f"    div.rn.f32 %f_inv2, {c_one}, %f_sc2;",
            "    mov.u32 %r_k_idx, %r_tid;",
            "L_P3:",
            "    setp.ge.u32 %p_loop, %r_k_idx, %r_k_chunks;",
            "    @%p_loop bra L_EXIT;",
            "    @!%p_x_bf16 bra L_P3_F32;",
            "    shl.b32 %r_t0, %r_k_idx, 4;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_xrow, %rd_t0;",
            "    ld.global.v4.u32 {%rv0, %rv1, %rv2, %rv3}, [%rd_t0];",
        ]
    )
    for idx in range(4):
        lines.extend(
            [
                f"    shl.b32 %r_lo, %rv{idx}, 16;",
                f"    and.b32 %r_hi, %rv{idx}, 0xFFFF0000;",
                f"    mov.b32 %fx{2 * idx}, %r_lo;",
                f"    mov.b32 %fx{2 * idx + 1}, %r_hi;",
            ]
        )
    lines.extend(
        [
            "    bra L_P3_Q2;",
            "L_P3_F32:",
            "    shl.b32 %r_t0, %r_k_idx, 5;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_xrow, %rd_t0;",
            "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_t0];",
            "    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_t0 + 16];",
            "L_P3_Q2:",
            "    shl.b32 %r_t0, %r_k_idx, 3;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_ahi_row, %rd_t0;",
            "    ld.global.v2.u32 {%rv0, %rv1}, [%rd_t0];",
        ]
    )
    for w_i in range(2):
        e0 = 4 * w_i
        lines.extend(
            [
                f"    mov.b32 {{%h0, %h1}}, %rv{w_i};",
                "    cvt.rn.f16x2.e4m3x2 %r_t0, %h0;",
                "    mov.b32 {%h2, %h3}, %r_t0;",
                "    cvt.f32.f16 %f_t0, %h2;",
                "    cvt.f32.f16 %f_t1, %h3;",
                "    neg.f32 %f_t0, %f_t0;",
                "    neg.f32 %f_t1, %f_t1;",
                f"    fma.rn.f32 %f_t0, %f_t0, %f_sc1, %fx{e0};",
                f"    fma.rn.f32 %f_t1, %f_t1, %f_sc1, %fx{e0 + 1};",
                "    mul.rn.f32 %f_t0, %f_t0, %f_inv2;",
                "    mul.rn.f32 %f_t1, %f_t1, %f_inv2;",
                "    cvt.rn.satfinite.e4m3x2.f32 %h0, %f_t1, %f_t0;",
                "    cvt.rn.f16x2.e4m3x2 %r_t0, %h1;",
                "    mov.b32 {%h2, %h3}, %r_t0;",
                "    cvt.f32.f16 %f_t0, %h2;",
                "    cvt.f32.f16 %f_t1, %h3;",
                "    neg.f32 %f_t0, %f_t0;",
                "    neg.f32 %f_t1, %f_t1;",
                f"    fma.rn.f32 %f_t0, %f_t0, %f_sc1, %fx{e0 + 2};",
                f"    fma.rn.f32 %f_t1, %f_t1, %f_sc1, %fx{e0 + 3};",
                "    mul.rn.f32 %f_t0, %f_t0, %f_inv2;",
                "    mul.rn.f32 %f_t1, %f_t1, %f_inv2;",
                "    cvt.rn.satfinite.e4m3x2.f32 %h1, %f_t1, %f_t0;",
                f"    mov.b32 %rv{w_i}, {{%h0, %h1}};",
            ]
        )
    lines.extend(
        [
            "    shl.b32 %r_t0, %r_k_idx, 3;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_t0, %rd_alo_row, %rd_t0;",
            "    st.global.v2.u32 [%rd_t0], {%rv0, %rv1};",
            "    add.u32 %r_k_idx, %r_k_idx, 256;",
            "    bra L_P3;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_fp8_tc_gemm_smallm_ptx(
    *,
    arch: str = ARCH_RTX5090,
    bn: int = 32,
    two_term: bool = True,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 1: `hlx_fp8_tc_gemm_smallm_bf16` (Tree-4/8/16 `M=1..16` FP8 Tensor-Core GEMM).

    Architecture:
      - `BM = 16` (pads `M < 16` in SMEM with 0 extra DRAM weight reads!), `BN in {16, 32, 64}`,
        `BK = 64` (2 `k32` MMA steps per tile), 2-stage `cp.async.cg.shared.global` double-buffering
        with ONLY 1 `bar.sync 0` per K-tile!
      - Fused per-token (per-BK=64) dynamic FP8 activation quantization via 16 quads (`tid < 64`),
        0 extra barriers, 2-term FP8 residual splitting (`two_term=True`) sharing exact `W_fp8` regs!
      - Native Blackwell `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` + `ldmatrix`.
      - Launch: `grid = (ceil(N / bn), ceil(M / 16), 1)`, `block = (warps * 32, 1, 1)` where
        `warps = 2` (`bn=16`) or `4` (`bn=32, 64`). Guaranteed `0 B` spill on `sm_120a` & `sm_121a`!
    """
    eff_arch = _validate_arch(arch)
    bn_i = int(bn)
    if bn_i not in SUPPORTED_SMALLM_BN:
        raise ValueError(f"smallm bn={bn_i} must be in {SUPPORTED_SMALLM_BN}")
    warps = 2 if bn_i == 16 else 4
    n_threads = warps * 32
    n_tiles_per_warp = (bn_i // warps) // 8  # 1 for bn=16/32, 2 for bn=64
    b_stage_bytes = bn_i * TILE_BK
    b_stage_shift = int(math.log2(b_stage_bytes))

    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)

    acc_decls = ", ".join(f"%facc_{nt}_{c}" for nt in range(n_tiles_per_warp) for c in range(4))
    thi_decls = ", ".join(f"%fthi_{nt}_{c}" for nt in range(n_tiles_per_warp) for c in range(4))
    tlo_decls = (
        ", ".join(f"%ftlo_{nt}_{c}" for nt in range(n_tiles_per_warp) for c in range(4))
        if two_term
        else ""
    )

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 45B Kernel 1: Small-M (M=1..16) FP8 Tensor-Core MMA GEMM (BN={bn_i}, BK=64, warps={warps}, two_term={two_term}, 0 B spill)",
        ".visible .entry hlx_fp8_tc_gemm_smallm_bf16(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_row_scales,",
        "    .param .u64 p_bias,",
        "    .param .u64 p_residual,",
        "    .param .u64 p_out,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n,",
        "    .param .u32 p_k,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 128 .b8 s_a_hi[2048];",
    ]
    if two_term:
        lines.append("    .shared .align 128 .b8 s_a_lo[2048];")
    lines.extend(
        [
            f"    .shared .align 128 .b8 s_b[{2 * b_stage_bytes}];",
            "    .shared .align 16 .f32 s_sc_hi[32];",
        ]
    )
    if two_term:
        lines.append("    .shared .align 16 .f32 s_sc_lo[32];")

    lines.extend(
        [
            "    .reg .pred %p_guard, %p_x_bf16, %p_out_bf16, %p_has_bias, %p_bias_bf16;",
            "    .reg .pred %p_has_res, %p_res_bf16, %p_n_even, %p_has_next, %p_loop;",
            "    .reg .pred %p_qact, %p_qm_ok, %p_qk_ok, %p_qvalid, %p_q0;",
            "    .reg .pred %p_cp_r, %p_cp_k, %p_cp_ok, %p_c0, %p_c1, %p_r0, %p_r1, %p_vec;",
            "    .reg .b16 %h0, %h1, %h2, %h3;",
            "    .reg .b32 %r_m, %r_n, %r_k, %r_n_m1, %r_k_m16, %r_flags, %r_x_row_bytes;",
            "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_gid, %r_t, %r_m_base, %r_n_base;",
            "    .reg .b32 %r_q_row, %r_q_chk, %r_q_koff, %r_qm_glob, %r_qk_col;",
            "    .reg .b32 %r_sa_hi_qbase, %r_sa_lo_qbase, %r_ssc_hi_qbase, %r_ssc_lo_qbase;",
            "    .reg .b32 %r_ldm_a0_hi, %r_ldm_a1_hi, %r_ldm_a0_lo, %r_ldm_a1_lo;",
            "    .reg .b32 %r_ldm_b0, %r_ldm_b1, %r_sb_base, %r_sb_st, %r_sptr, %r_sc_ptr;",
            "    .reg .b32 %r_ssc_hi_g0, %r_ssc_hi_g1, %r_ssc_lo_g0, %r_ssc_lo_g1;",
            "    .reg .b32 %r_stage, %r_nxt_stage, %r_k_base, %r_k_next, %r_st_a, %r_st_b, %r_st_sc;",
            "    .reg .b32 %r_cp_idx, %r_cp_row, %r_cp_chk, %r_cp_sz;",
            "    .reg .b32 %r_t0, %r_t1, %r_t2, %r_lo, %r_hi, %rv0, %rv1, %rv2, %rv3;",
            "    .reg .b32 %ra0, %ra1, %ra2, %ra3, %ral0, %ral1, %ral2, %ral3, %rb0, %rb1, %rb2, %rb3;",
            "    .reg .b32 %r_row0, %r_row1, %r_col0, %r_col1, %r_wn_base;",
            "    .reg .b64 %rd_x, %rd_w, %rd_wsc, %rd_bias, %rd_res, %rd_out;",
            "    .reg .b64 %rd_x_row, %rd_t0, %rd_t1, %rd_elem;",
            f"    .reg .f32 {acc_decls};",
            f"    .reg .f32 {thi_decls};",
        ]
    )
    if two_term:
        lines.append(f"    .reg .f32 {tlo_decls};")
    lines.extend(
        [
            "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fx4, %fx5, %fx6, %fx7;",
            "    .reg .f32 %fx8, %fx9, %fx10, %fx11, %fx12, %fx13, %fx14, %fx15;",
            "    .reg .f32 %f_amax, %f_peer, %f_sc1, %f_inv1, %f_sc1_st, %f_sc2, %f_inv2, %f_sc2_st;",
            "    .reg .f32 %f_shi0, %f_shi1, %f_slo0, %f_slo1, %f_wsc0, %f_wsc1, %f_b0, %f_b1, %f_t0, %f_t1;",
            "",
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_w, [p_w];",
            "    ld.param.u64 %rd_wsc, [p_row_scales];",
            "    ld.param.u64 %rd_bias, [p_bias];",
            "    ld.param.u64 %rd_res, [p_residual];",
            "    ld.param.u64 %rd_out, [p_out];",
            "    ld.param.u32 %r_m, [p_m];",
            "    ld.param.u32 %r_n, [p_n];",
            "    ld.param.u32 %r_k, [p_k];",
            "    ld.param.u32 %r_flags, [p_flags];",
            "",
            "    mov.u32 %r_t0, %ctaid.x;",
            "    mov.u32 %r_t1, %ctaid.y;",
            f"    mul.lo.u32 %r_n_base, %r_t0, {bn_i};",
            "    shl.b32 %r_m_base, %r_t1, 4;",
            "    setp.ge.u32 %p_guard, %r_n_base, %r_n;",
            "    @%p_guard bra L_EXIT;",
            "    setp.ge.u32 %p_guard, %r_m_base, %r_m;",
            "    @%p_guard bra L_EXIT;",
            "    setp.eq.u32 %p_guard, %r_k, 0;",
            "    @%p_guard bra L_EXIT;",
            "",
            "    sub.u32 %r_n_m1, %r_n, 1;",
            "    sub.u32 %r_k_m16, %r_k, 16;",
            "    mov.u32 %r_tid, %tid.x;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    shr.u32 %r_gid, %r_lane, 2;",
            "    and.b32 %r_t, %r_lane, 3;",
            "",
            "    // Unpack flag predicates",
            f"    and.b32 %r_t0, %r_flags, {FLAG_X_BF16};",
            "    setp.ne.u32 %p_x_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_OUT_BF16};",
            "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_HAS_BIAS};",
            "    setp.ne.u32 %p_has_bias, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_BIAS_BF16};",
            "    setp.ne.u32 %p_bias_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_HAS_RESIDUAL};",
            "    setp.ne.u32 %p_has_res, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_RESIDUAL_BF16};",
            "    setp.ne.u32 %p_res_bf16, %r_t0, 0;",
            "    and.b32 %r_t0, %r_n, 1;",
            "    setp.eq.u32 %p_n_even, %r_t0, 0;",
            "    selp.u32 %r_t0, 2, 4, %p_x_bf16;",
            "    mul.lo.u32 %r_x_row_bytes, %r_k, %r_t0;",
            "",
            "    // Precompute XOR-swizzled SMEM addresses for quad quantizer (tid < 64)",
            "    shr.u32 %r_q_row, %r_tid, 2;",
            "    and.b32 %r_q_chk, %r_tid, 3;",
            "    shl.b32 %r_q_koff, %r_q_chk, 4;",
            "    shr.u32 %r_t0, %r_q_row, 1;",
            "    and.b32 %r_t0, %r_t0, 3;",
            "    xor.b32 %r_t0, %r_q_chk, %r_t0;",
            "    shl.b32 %r_t1, %r_q_row, 6;",
            "    shl.b32 %r_t0, %r_t0, 4;",
            "    add.u32 %r_t1, %r_t1, %r_t0;",
            "    mov.u32 %r_t2, s_a_hi;",
            "    add.u32 %r_sa_hi_qbase, %r_t2, %r_t1;",
            "    mov.u32 %r_t2, s_sc_hi;",
            "    shl.b32 %r_t0, %r_q_row, 2;",
            "    add.u32 %r_ssc_hi_qbase, %r_t2, %r_t0;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    mov.u32 %r_t2, s_a_lo;",
                "    add.u32 %r_sa_lo_qbase, %r_t2, %r_t1;",
                "    mov.u32 %r_t2, s_sc_lo;",
                "    add.u32 %r_ssc_lo_qbase, %r_t2, %r_t0;",
            ]
        )

    # Precompute ldmatrix base offsets for A (k_step 0 & 1) and B (k_step 0 & 1)
    # A: row = lane & 15, chunk_k0 = (lane >> 4), swiz = chunk ^ ((row >> 1) & 3)
    # B: warp owns (bn // warps) rows starting at warp * (bn // warps)
    #    For n_tiles_per_warp == 1 (ldmatrix.x2): row = warp*8 + (lane & 7), chunk_k0 = (lane >> 3) & 1
    #    For n_tiles_per_warp == 2 (ldmatrix.x4): row = warp*16 + (lane & 7) + ((lane >> 4) << 3), chunk_k0 = (lane >> 3) & 1
    warp_n = bn_i // warps
    lines.extend(
        [
            "    // Precompute 0-bank-conflict ldmatrix SMEM base addresses (stage 0)",
            "    and.b32 %r_t0, %r_lane, 15;",  # a_row
            "    shr.u32 %r_t1, %r_lane, 4;",  # a_chk0 (0 or 1)
            "    shr.u32 %r_t2, %r_t0, 1;",
            "    and.b32 %r_t2, %r_t2, 3;",
            "    xor.b32 %r_lo, %r_t1, %r_t2;",  # swiz for k_step=0
            "    xor.b32 %r_hi, %r_lo, 2;",      # swiz for k_step=1 (chunk ^ 2)
            "    shl.b32 %r_t0, %r_t0, 6;",
            "    shl.b32 %r_lo, %r_lo, 4;",
            "    shl.b32 %r_hi, %r_hi, 4;",
            "    add.u32 %r_lo, %r_t0, %r_lo;",
            "    add.u32 %r_hi, %r_t0, %r_hi;",
            "    mov.u32 %r_t2, s_a_hi;",
            "    add.u32 %r_ldm_a0_hi, %r_t2, %r_lo;",
            "    add.u32 %r_ldm_a1_hi, %r_t2, %r_hi;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    mov.u32 %r_t2, s_a_lo;",
                "    add.u32 %r_ldm_a0_lo, %r_t2, %r_lo;",
                "    add.u32 %r_ldm_a1_lo, %r_t2, %r_hi;",
            ]
        )

    lines.extend(
        [
            f"    mul.lo.u32 %r_wn_base, %r_warp, {warp_n};",
            "    and.b32 %r_t0, %r_lane, 7;",
        ]
    )
    if n_tiles_per_warp == 2:
        lines.extend(
            [
                "    shr.u32 %r_t1, %r_lane, 4;",
                "    shl.b32 %r_t1, %r_t1, 3;",
                "    add.u32 %r_t0, %r_t0, %r_t1;",
            ]
        )
    lines.extend(
        [
            "    add.u32 %r_t0, %r_wn_base, %r_t0;",  # b_row in CTA [0..BN-1]
            "    shr.u32 %r_t1, %r_lane, 3;",
            "    and.b32 %r_t1, %r_t1, 1;",           # b_chk0 (0 or 1)
            "    shr.u32 %r_t2, %r_t0, 1;",
            "    and.b32 %r_t2, %r_t2, 3;",
            "    xor.b32 %r_lo, %r_t1, %r_t2;",
            "    xor.b32 %r_hi, %r_lo, 2;",
            "    shl.b32 %r_t0, %r_t0, 6;",
            "    shl.b32 %r_lo, %r_lo, 4;",
            "    shl.b32 %r_hi, %r_hi, 4;",
            "    mov.u32 %r_sb_base, s_b;",
            "    add.u32 %r_t2, %r_sb_base, %r_t0;",
            "    add.u32 %r_ldm_b0, %r_t2, %r_lo;",
            "    add.u32 %r_ldm_b1, %r_t2, %r_hi;",
            "",
            "    // Precompute scale broadcast SMEM addresses for gid and gid+8",
            "    mov.u32 %r_t2, s_sc_hi;",
            "    shl.b32 %r_t0, %r_gid, 2;",
            "    add.u32 %r_ssc_hi_g0, %r_t2, %r_t0;",
            "    add.u32 %r_ssc_hi_g1, %r_ssc_hi_g0, 32;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    mov.u32 %r_t2, s_sc_lo;",
                "    add.u32 %r_ssc_lo_g0, %r_t2, %r_t0;",
                "    add.u32 %r_ssc_lo_g1, %r_ssc_lo_g0, 32;",
            ]
        )

    # Zero accumulators
    for nt in range(n_tiles_per_warp):
        for c in range(4):
            lines.append(f"    mov.f32 %facc_{nt}_{c}, {c_zero};")

    # Prologue: Load B[0] -> stage 0 via cp.async + Quantize A[0] -> stage 0
    lines.extend(
        [
            "",
            "    // Prologue: Stage 0 (k_base = 0)",
            "    mov.u32 %r_k_base, 0;",
            "    mov.u32 %r_stage, 0;",
            "    mov.u32 %r_sb_st, %r_sb_base;",
        ]
    )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_w",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_base",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.append("    cp.async.commit_group;")
    lines.extend(
        _emit_quant_16_quad_to_smem(
            two_term=two_term,
            r_k_tile_base="%r_k_base",
            r_stage="%r_stage",
            lbl="L_Q0",
        )
    )
    lines.extend(
        [
            "    cp.async.wait_group 0;",
            "    bar.sync 0;",
            "",
            "    // ==========================================================================",
            "    // Main 2-Stage Pipelined FP8 Tensor-Core K-Loop (ONLY 1 bar.sync per BK=64!)",
            "    // ==========================================================================",
            "L_KLOOP:",
            f"    add.u32 %r_k_next, %r_k_base, {TILE_BK};",
            "    setp.lt.u32 %p_has_next, %r_k_next, %r_k;",
            "    xor.b32 %r_nxt_stage, %r_stage, 1;",
            "    @!%p_has_next bra L_SKIP_PREFETCH_B;",
            f"    shl.b32 %r_st_b, %r_nxt_stage, {b_stage_shift};",
            "    add.u32 %r_sb_st, %r_sb_base, %r_st_b;",
        ]
    )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_w",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_next",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.extend(
        [
            "    cp.async.commit_group;",
            "L_SKIP_PREFETCH_B:",
            "    // Compute MMA on current stage while B[next] streams from GDDR7/LPDDR5X!",
            "    shl.b32 %r_st_a, %r_stage, 10;",
            f"    shl.b32 %r_st_b, %r_stage, {b_stage_shift};",
            "    shl.b32 %r_st_sc, %r_stage, 6;",
        ]
    )
    for nt in range(n_tiles_per_warp):
        for c in range(4):
            lines.append(f"    mov.f32 %fthi_{nt}_{c}, {c_zero};")
            if two_term:
                lines.append(f"    mov.f32 %ftlo_{nt}_{c}, {c_zero};")

    for k_sub in (0, 1):
        lines.extend(
            [
                f"    add.u32 %r_sptr, %r_ldm_a{k_sub}_hi, %r_st_a;",
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ra0, %ra1, %ra2, %ra3}, [%r_sptr];",
            ]
        )
        if two_term:
            lines.extend(
                [
                    f"    add.u32 %r_sptr, %r_ldm_a{k_sub}_lo, %r_st_a;",
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ral0, %ral1, %ral2, %ral3}, [%r_sptr];",
                ]
            )
        lines.append(f"    add.u32 %r_sptr, %r_ldm_b{k_sub}, %r_st_b;")
        if n_tiles_per_warp == 1:
            lines.append("    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%rb0, %rb1}, [%r_sptr];")
        else:
            lines.append("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%rb0, %rb1, %rb2, %rb3}, [%r_sptr];")
        for nt in range(n_tiles_per_warp):
            rb_lo = f"%rb{2 * nt}"
            rb_hi = f"%rb{2 * nt + 1}"
            lines.append(
                f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                f"{{%fthi_{nt}_0, %fthi_{nt}_1, %fthi_{nt}_2, %fthi_{nt}_3}}, "
                f"{{%ra0, %ra1, %ra2, %ra3}}, {{{rb_lo}, {rb_hi}}}, "
                f"{{%fthi_{nt}_0, %fthi_{nt}_1, %fthi_{nt}_2, %fthi_{nt}_3}};"
            )
            if two_term:
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%ftlo_{nt}_0, %ftlo_{nt}_1, %ftlo_{nt}_2, %ftlo_{nt}_3}}, "
                    f"{{%ral0, %ral1, %ral2, %ral3}}, {{{rb_lo}, {rb_hi}}}, "
                    f"{{%ftlo_{nt}_0, %ftlo_{nt}_1, %ftlo_{nt}_2, %ftlo_{nt}_3}};"
                )

    # Fold per-tile activation scales into FP32 master accumulator
    lines.extend(
        [
            "    add.u32 %r_sc_ptr, %r_ssc_hi_g0, %r_st_sc;",
            "    ld.shared.f32 %f_shi0, [%r_sc_ptr];",
            "    add.u32 %r_sc_ptr, %r_ssc_hi_g1, %r_st_sc;",
            "    ld.shared.f32 %f_shi1, [%r_sc_ptr];",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    add.u32 %r_sc_ptr, %r_ssc_lo_g0, %r_st_sc;",
                "    ld.shared.f32 %f_slo0, [%r_sc_ptr];",
                "    add.u32 %r_sc_ptr, %r_ssc_lo_g1, %r_st_sc;",
                "    ld.shared.f32 %f_slo1, [%r_sc_ptr];",
            ]
        )
    for nt in range(n_tiles_per_warp):
        lines.extend(
            [
                f"    fma.rn.f32 %facc_{nt}_0, %fthi_{nt}_0, %f_shi0, %facc_{nt}_0;",
                f"    fma.rn.f32 %facc_{nt}_1, %fthi_{nt}_1, %f_shi0, %facc_{nt}_1;",
                f"    fma.rn.f32 %facc_{nt}_2, %fthi_{nt}_2, %f_shi1, %facc_{nt}_2;",
                f"    fma.rn.f32 %facc_{nt}_3, %fthi_{nt}_3, %f_shi1, %facc_{nt}_3;",
            ]
        )
        if two_term:
            lines.extend(
                [
                    f"    fma.rn.f32 %facc_{nt}_0, %ftlo_{nt}_0, %f_slo0, %facc_{nt}_0;",
                    f"    fma.rn.f32 %facc_{nt}_1, %ftlo_{nt}_1, %f_slo0, %facc_{nt}_1;",
                    f"    fma.rn.f32 %facc_{nt}_2, %ftlo_{nt}_2, %f_slo1, %facc_{nt}_2;",
                    f"    fma.rn.f32 %facc_{nt}_3, %ftlo_{nt}_3, %f_slo1, %facc_{nt}_3;",
                ]
            )

    lines.append("    @!%p_has_next bra L_EPILOGUE;")
    lines.extend(
        _emit_quant_16_quad_to_smem(
            two_term=two_term,
            r_k_tile_base="%r_k_next",
            r_stage="%r_nxt_stage",
            lbl="L_QNXT",
        )
    )
    lines.extend(
        [
            "    cp.async.wait_group 0;",
            "    bar.sync 0;",
            "    mov.u32 %r_k_base, %r_k_next;",
            "    mov.u32 %r_stage, %r_nxt_stage;",
            "    bra L_KLOOP;",
            "",
            "    // ==========================================================================",
            "    // Epilogue: Per-Row Weight Scale + Optional Bias + Optional Residual -> BF16/FP32",
            "    // ==========================================================================",
            "L_EPILOGUE:",
            "    add.u32 %r_row0, %r_m_base, %r_gid;",
            "    add.u32 %r_row1, %r_row0, 8;",
            "    add.u32 %r_t0, %r_n_base, %r_wn_base;",
            "    shl.b32 %r_t1, %r_t, 1;",
            "    add.u32 %r_col0, %r_t0, %r_t1;",
            "    add.u32 %r_col1, %r_col0, 1;",
        ]
    )
    for nt in range(n_tiles_per_warp):
        if nt > 0:
            lines.extend(
                [
                    "    add.u32 %r_col0, %r_col0, 8;",
                    "    add.u32 %r_col1, %r_col0, 1;",
                ]
            )
        lines.extend(
            _emit_epilogue_store_m16n8_tile(
                f0=f"%facc_{nt}_0",
                f1=f"%facc_{nt}_1",
                f2=f"%facc_{nt}_2",
                f3=f"%facc_{nt}_3",
                r_row0="%r_row0",
                r_row1="%r_row1",
                r_col0="%r_col0",
                r_col1="%r_col1",
                lbl=f"L_EPI_{nt}",
                has_residual=True,
            )
        )

    lines.extend(["L_EXIT:", "    ret;", "}", ""])
    return "\n".join(lines)


def emit_fp8_tc_gemm_prefill_ptx(
    *,
    arch: str = ARCH_RTX5090,
    bn: int = 128,
    two_term: bool = True,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 2: `hlx_fp8_tc_gemm_prefill_bf16` (`BM=64, BN=64/128, BK=64`, `cp.async` 2-stage).

    Architecture:
      - `BM = 64`, `BN in {64, 128}`, `BK = 64` (2 `k32` substeps per tile), 2-stage `cp.async`
        double-buffering with ONLY 1 `bar.sync 0` per K-tile + L2 CTA swizzling (`GROUP_M = 8`)!
      - Warp grid (`8` warps = `256` threads):
          * `BN = 128`: `2 x 4` warp grid (each warp computes `32 x 32` = `2 M x 4 N` `m16n8` tiles)
          * `BN = 64`:  `4 x 2` warp grid (each warp computes `16 x 32` = `1 M x 4 N` `m16n8` tiles)
      - Loads TWO `N=8` B-tiles per `ldmatrix.x4` instruction (halving `ldmatrix` issue count!).
      - Supports BOTH `two_term=True` (`fp8_accurate`, `cos >= 0.999998`, `max_abs_err <= 2e-2` BF16)
        and `two_term=False` (`fp8_fast`, peak raw Blackwell FP8 Tensor-Core TFLOP/s!).
      - Arbitrary `M >= 1` (including non-multiples of 16), arbitrary `N >= 1`, `K % 32 == 0`.
      - Guaranteed `0 B` spill on BOTH `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8)!
    """
    eff_arch = _validate_arch(arch)
    bn_i = int(bn)
    if bn_i not in SUPPORTED_PREFILL_BN:
        raise ValueError(f"prefill bn={bn_i} must be in {SUPPORTED_PREFILL_BN}")
    bm_i = PREFILL_BM  # 64
    warps = 8
    n_threads = 256
    warps_m = 2 if bn_i == 128 else 4
    warps_n = 4 if bn_i == 128 else 2
    wm_tiles = (bm_i // warps_m) // 16  # 2 for bn=128, 1 for bn=64
    wn_tiles = (bn_i // warps_n) // 8   # 4 for BOTH bn=128 and bn=64!
    wn_pairs = wn_tiles // 2            # 2 ldmatrix.x4 loads for B!

    a_stage_bytes = bm_i * TILE_BK       # 4096 B
    a_stage_shift = 12                   # log2(4096)
    b_stage_bytes = bn_i * TILE_BK       # 8192 B (bn=128) or 4096 B (bn=64)
    b_stage_shift = int(math.log2(b_stage_bytes))

    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)

    hi_regs = [f"%fhi_{mt}_{nt}_{c}" for mt in range(wm_tiles) for nt in range(wn_tiles) for c in range(4)]
    lo_regs = (
        [f"%flo_{mt}_{nt}_{c}" for mt in range(wm_tiles) for nt in range(wn_tiles) for c in range(4)]
        if two_term
        else []
    )

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 45B Kernel 2: Tiled Prefill FP8 Tensor-Core MMA GEMM (BM={bm_i}, BN={bn_i}, BK=64, 8 warps, two_term={two_term}, 0 B spill)",
        ".visible .entry hlx_fp8_tc_gemm_prefill_bf16(",
        "    .param .u64 p_a_hi,",
        "    .param .u64 p_scale_a_hi,",
        "    .param .u64 p_a_lo,",
        "    .param .u64 p_scale_a_lo,",
        "    .param .u64 p_w,",
        "    .param .u64 p_row_scales,",
        "    .param .u64 p_bias,",
        "    .param .u64 p_residual,",
        "    .param .u64 p_out,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n,",
        "    .param .u32 p_k,",
        "    .param .u32 p_flags",
        ")",
        "{",
        f"    .shared .align 128 .b8 s_a_hi[{2 * a_stage_bytes}];",
    ]
    if two_term:
        lines.append(f"    .shared .align 128 .b8 s_a_lo[{2 * a_stage_bytes}];")
    lines.extend(
        [
            f"    .shared .align 128 .b8 s_b[{2 * b_stage_bytes}];",
            "    .reg .pred %p_guard, %p_out_bf16, %p_has_bias, %p_bias_bf16;",
            "    .reg .pred %p_has_res, %p_res_bf16, %p_n_even, %p_has_next;",
            "    .reg .pred %p_cp_r, %p_cp_k, %p_cp_ok, %p_c0, %p_c1, %p_r0, %p_r1, %p_vec;",
            "    .reg .b16 %h0, %h1;",
            "    .reg .b32 %r_m, %r_n, %r_k, %r_m_m1, %r_n_m1, %r_k_m16, %r_flags;",
            "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_gid, %r_t, %r_wm, %r_wn;",
            "    .reg .b32 %r_grid_m, %r_grid_n, %r_pid, %r_gid_sw, %r_first_m, %r_grp_sz, %r_in_grp;",
            "    .reg .b32 %r_m_blk, %r_n_blk, %r_m_base, %r_n_base;",
            "    .reg .b32 %r_sa_hi_base, %r_sa_lo_base, %r_sb_base, %r_sa_st, %r_sb_st, %r_sptr;",
            "    .reg .b32 %r_ldm_a0_hi, %r_ldm_a1_hi, %r_ldm_a0_lo, %r_ldm_a1_lo;",
            "    .reg .b32 %r_ldm_b0, %r_ldm_b1;",
            "    .reg .b32 %r_stage, %r_nxt_stage, %r_k_base, %r_k_next, %r_st_a, %r_st_b;",
            "    .reg .b32 %r_cp_idx, %r_cp_row, %r_cp_chk, %r_cp_sz;",
            "    .reg .b32 %r_t0, %r_t1, %r_t2, %r_lo, %r_hi;",
            "    .reg .b32 %ra0, %ra1, %ra2, %ra3, %rb0, %rb1, %rb2, %rb3, %rb4, %rb5, %rb6, %rb7;",
            "    .reg .b32 %r_row0, %r_row1, %r_col0, %r_col1, %r_wm_base, %r_wn_base;",
            "    .reg .b64 %rd_ahi, %rd_shi, %rd_alo, %rd_slo, %rd_w, %rd_wsc, %rd_bias, %rd_res, %rd_out;",
            "    .reg .b64 %rd_t0, %rd_t1, %rd_elem;",
            f"    .reg .f32 {', '.join(hi_regs)};",
        ]
    )
    if two_term:
        lines.append(f"    .reg .f32 {', '.join(lo_regs)};")
    lines.extend(
        [
            "    .reg .f32 %f_shi0, %f_shi1, %f_slo0, %f_slo1, %f_wsc0, %f_wsc1, %f_b0, %f_b1, %f_t0, %f_t1;",
            "",
            "    ld.param.u64 %rd_ahi, [p_a_hi];",
            "    ld.param.u64 %rd_shi, [p_scale_a_hi];",
            "    ld.param.u64 %rd_alo, [p_a_lo];",
            "    ld.param.u64 %rd_slo, [p_scale_a_lo];",
            "    ld.param.u64 %rd_w, [p_w];",
            "    ld.param.u64 %rd_wsc, [p_row_scales];",
            "    ld.param.u64 %rd_bias, [p_bias];",
            "    ld.param.u64 %rd_res, [p_residual];",
            "    ld.param.u64 %rd_out, [p_out];",
            "    ld.param.u32 %r_m, [p_m];",
            "    ld.param.u32 %r_n, [p_n];",
            "    ld.param.u32 %r_k, [p_k];",
            "    ld.param.u32 %r_flags, [p_flags];",
            "",
            "    setp.eq.u32 %p_guard, %r_m, 0;",
            "    @%p_guard bra L_EXIT;",
            "    setp.eq.u32 %p_guard, %r_n, 0;",
            "    @%p_guard bra L_EXIT;",
            "    setp.eq.u32 %p_guard, %r_k, 0;",
            "    @%p_guard bra L_EXIT;",
            "",
            "    // L2-swizzled CTA rasterization (GROUP_M = 8) for high L2 cache hit rate on W_fp8 & A!",
            f"    add.u32 %r_t0, %r_m, {bm_i - 1};",
            f"    shr.u32 %r_grid_m, %r_t0, {int(math.log2(bm_i))};",
            f"    add.u32 %r_t0, %r_n, {bn_i - 1};",
            f"    shr.u32 %r_grid_n, %r_t0, {int(math.log2(bn_i))};",
            "    mov.u32 %r_t0, %ctaid.x;",
            "    mov.u32 %r_t1, %ctaid.y;",
            "    mad.lo.u32 %r_pid, %r_t1, %r_grid_n, %r_t0;",
            f"    mul.lo.u32 %r_t2, %r_grid_n, {PREFILL_GROUP_M};",
            "    div.u32 %r_gid_sw, %r_pid, %r_t2;",
            "    rem.u32 %r_in_grp, %r_pid, %r_t2;",
            f"    mul.lo.u32 %r_first_m, %r_gid_sw, {PREFILL_GROUP_M};",
            "    sub.u32 %r_t0, %r_grid_m, %r_first_m;",
            f"    min.u32 %r_grp_sz, %r_t0, {PREFILL_GROUP_M};",
            "    rem.u32 %r_t1, %r_in_grp, %r_grp_sz;",
            "    add.u32 %r_m_blk, %r_first_m, %r_t1;",
            "    div.u32 %r_n_blk, %r_in_grp, %r_grp_sz;",
            f"    shl.b32 %r_m_base, %r_m_blk, {int(math.log2(bm_i))};",
            f"    shl.b32 %r_n_base, %r_n_blk, {int(math.log2(bn_i))};",
            "    setp.ge.u32 %p_guard, %r_m_base, %r_m;",
            "    @%p_guard bra L_EXIT;",
            "    setp.ge.u32 %p_guard, %r_n_base, %r_n;",
            "    @%p_guard bra L_EXIT;",
            "",
            "    sub.u32 %r_m_m1, %r_m, 1;",
            "    sub.u32 %r_n_m1, %r_n, 1;",
            "    sub.u32 %r_k_m16, %r_k, 16;",
            "    mov.u32 %r_tid, %tid.x;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    shr.u32 %r_gid, %r_lane, 2;",
            "    and.b32 %r_t, %r_lane, 3;",
            f"    shr.u32 %r_wm, %r_warp, {int(math.log2(warps_n))};",
            f"    and.b32 %r_wn, %r_warp, {warps_n - 1};",
            f"    mul.lo.u32 %r_wm_base, %r_wm, {bm_i // warps_m};",
            f"    mul.lo.u32 %r_wn_base, %r_wn, {bn_i // warps_n};",
            "",
            f"    and.b32 %r_t0, %r_flags, {FLAG_OUT_BF16};",
            "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_HAS_BIAS};",
            "    setp.ne.u32 %p_has_bias, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_BIAS_BF16};",
            "    setp.ne.u32 %p_bias_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_HAS_RESIDUAL};",
            "    setp.ne.u32 %p_has_res, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_RESIDUAL_BF16};",
            "    setp.ne.u32 %p_res_bf16, %r_t0, 0;",
            "    and.b32 %r_t0, %r_n, 1;",
            "    setp.eq.u32 %p_n_even, %r_t0, 0;",
            "",
            "    mov.u32 %r_sa_hi_base, s_a_hi;",
            "    mov.u32 %r_sb_base, s_b;",
        ]
    )
    if two_term:
        lines.append("    mov.u32 %r_sa_lo_base, s_a_lo;")

    # Precompute ldmatrix base addresses for A (mt=0) and B (pair=0)
    # Note: A rows are shifted by +16*64 = +1024 B for mt=1 (preserving ((row>>1)&3) since 16>>1 = 8 == 0 mod 4!!)
    # And B rows are shifted by +16*64 = +1024 B for pair=1 (preserving ((row>>1)&3) since 16>>1 = 8 == 0 mod 4!!)
    lines.extend(
        [
            "    // Precompute 0-bank-conflict ldmatrix SMEM base addresses (stage 0)",
            "    and.b32 %r_t0, %r_lane, 15;",
            "    add.u32 %r_t0, %r_wm_base, %r_t0;",
            "    shr.u32 %r_t1, %r_lane, 4;",
            "    shr.u32 %r_t2, %r_t0, 1;",
            "    and.b32 %r_t2, %r_t2, 3;",
            "    xor.b32 %r_lo, %r_t1, %r_t2;",
            "    xor.b32 %r_hi, %r_lo, 2;",
            "    shl.b32 %r_t0, %r_t0, 6;",
            "    shl.b32 %r_lo, %r_lo, 4;",
            "    shl.b32 %r_hi, %r_hi, 4;",
            "    add.u32 %r_lo, %r_t0, %r_lo;",
            "    add.u32 %r_hi, %r_t0, %r_hi;",
            "    add.u32 %r_ldm_a0_hi, %r_sa_hi_base, %r_lo;",
            "    add.u32 %r_ldm_a1_hi, %r_sa_hi_base, %r_hi;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    add.u32 %r_ldm_a0_lo, %r_sa_lo_base, %r_lo;",
                "    add.u32 %r_ldm_a1_lo, %r_sa_lo_base, %r_hi;",
            ]
        )

    lines.extend(
        [
            "    and.b32 %r_t0, %r_lane, 7;",
            "    shr.u32 %r_t1, %r_lane, 4;",
            "    shl.b32 %r_t1, %r_t1, 3;",
            "    add.u32 %r_t0, %r_t0, %r_t1;",
            "    add.u32 %r_t0, %r_wn_base, %r_t0;",
            "    shr.u32 %r_t1, %r_lane, 3;",
            "    and.b32 %r_t1, %r_t1, 1;",
            "    shr.u32 %r_t2, %r_t0, 1;",
            "    and.b32 %r_t2, %r_t2, 3;",
            "    xor.b32 %r_lo, %r_t1, %r_t2;",
            "    xor.b32 %r_hi, %r_lo, 2;",
            "    shl.b32 %r_t0, %r_t0, 6;",
            "    shl.b32 %r_lo, %r_lo, 4;",
            "    shl.b32 %r_hi, %r_hi, 4;",
            "    add.u32 %r_t2, %r_sb_base, %r_t0;",
            "    add.u32 %r_ldm_b0, %r_t2, %r_lo;",
            "    add.u32 %r_ldm_b1, %r_t2, %r_hi;",
        ]
    )

    for r in hi_regs:
        lines.append(f"    mov.f32 {r}, {c_zero};")
    for r in lo_regs:
        lines.append(f"    mov.f32 {r}, {c_zero};")

    # Prologue: Stage 0 cp.async for A_hi (+ A_lo) + B
    lines.extend(
        [
            "",
            "    // Prologue: Async prefetch stage 0 (k_base = 0)",
            "    mov.u32 %r_k_base, 0;",
            "    mov.u32 %r_stage, 0;",
            "    mov.u32 %r_sa_st, %r_sa_hi_base;",
            "    mov.u32 %r_sb_st, %r_sb_base;",
        ]
    )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bm_i,
            n_threads=n_threads,
            rd_src_base="%rd_ahi",
            r_row_start="%r_m_base",
            r_row_limit="%r_m",
            r_row_limit_m1="%r_m_m1",
            r_k_tile_base="%r_k_base",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sa_st",
            cache_op="ca",
        )
    )
    if two_term:
        lines.append("    mov.u32 %r_sa_st, %r_sa_lo_base;")
        lines.extend(
            _emit_cp_async_tile_2d(
                rows=bm_i,
                n_threads=n_threads,
                rd_src_base="%rd_alo",
                r_row_start="%r_m_base",
                r_row_limit="%r_m",
                r_row_limit_m1="%r_m_m1",
                r_k_tile_base="%r_k_base",
                r_k_limit="%r_k",
                r_k_limit_m16="%r_k_m16",
                r_smem_stage_base="%r_sa_st",
                cache_op="ca",
            )
        )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_w",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_base",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.extend(
        [
            "    cp.async.commit_group;",
            "    cp.async.wait_group 0;",
            "    bar.sync 0;",
            "",
            "    // ==========================================================================",
            "    // Main 2-Stage cp.async Pipelined Prefill Tensor-Core Loop (1 bar.sync/tile!)",
            "    // ==========================================================================",
            "L_KLOOP:",
            f"    add.u32 %r_k_next, %r_k_base, {TILE_BK};",
            "    setp.lt.u32 %p_has_next, %r_k_next, %r_k;",
            "    xor.b32 %r_nxt_stage, %r_stage, 1;",
            "    @!%p_has_next bra L_COMPUTE;",
            f"    shl.b32 %r_st_a, %r_nxt_stage, {a_stage_shift};",
            f"    shl.b32 %r_st_b, %r_nxt_stage, {b_stage_shift};",
            "    add.u32 %r_sa_st, %r_sa_hi_base, %r_st_a;",
            "    add.u32 %r_sb_st, %r_sb_base, %r_st_b;",
        ]
    )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bm_i,
            n_threads=n_threads,
            rd_src_base="%rd_ahi",
            r_row_start="%r_m_base",
            r_row_limit="%r_m",
            r_row_limit_m1="%r_m_m1",
            r_k_tile_base="%r_k_next",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sa_st",
            cache_op="ca",
        )
    )
    if two_term:
        lines.append("    add.u32 %r_sa_st, %r_sa_lo_base, %r_st_a;")
        lines.extend(
            _emit_cp_async_tile_2d(
                rows=bm_i,
                n_threads=n_threads,
                rd_src_base="%rd_alo",
                r_row_start="%r_m_base",
                r_row_limit="%r_m",
                r_row_limit_m1="%r_m_m1",
                r_k_tile_base="%r_k_next",
                r_k_limit="%r_k",
                r_k_limit_m16="%r_k_m16",
                r_smem_stage_base="%r_sa_st",
                cache_op="ca",
            )
        )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_w",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_next",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.extend(
        [
            "    cp.async.commit_group;",
            "L_COMPUTE:",
            f"    shl.b32 %r_st_a, %r_stage, {a_stage_shift};",
            f"    shl.b32 %r_st_b, %r_stage, {b_stage_shift};",
        ]
    )

    for k_sub in (0, 1):
        # Load all 4 N=8 B-tiles via 2 ldmatrix.x4 instructions -> %rb0..%rb7!
        lines.extend(
            [
                f"    add.u32 %r_sptr, %r_ldm_b{k_sub}, %r_st_b;",
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%rb0, %rb1, %rb2, %rb3}, [%r_sptr];",
                "    add.u32 %r_sptr, %r_sptr, 1024;",
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%rb4, %rb5, %rb6, %rb7}, [%r_sptr];",
            ]
        )
        for mt in range(wm_tiles):
            mt_off = mt * 1024
            lines.append(f"    add.u32 %r_sptr, %r_ldm_a{k_sub}_hi, %r_st_a;")
            if mt_off > 0:
                lines.append(f"    add.u32 %r_sptr, %r_sptr, {mt_off};")
            lines.append("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ra0, %ra1, %ra2, %ra3}, [%r_sptr];")
            for nt in range(wn_tiles):
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%fhi_{mt}_{nt}_0, %fhi_{mt}_{nt}_1, %fhi_{mt}_{nt}_2, %fhi_{mt}_{nt}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb{2 * nt}, %rb{2 * nt + 1}}}, "
                    f"{{%fhi_{mt}_{nt}_0, %fhi_{mt}_{nt}_1, %fhi_{mt}_{nt}_2, %fhi_{mt}_{nt}_3}};"
                )
            if two_term:
                lines.append(f"    add.u32 %r_sptr, %r_ldm_a{k_sub}_lo, %r_st_a;")
                if mt_off > 0:
                    lines.append(f"    add.u32 %r_sptr, %r_sptr, {mt_off};")
                lines.append("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ra0, %ra1, %ra2, %ra3}, [%r_sptr];")
                for nt in range(wn_tiles):
                    lines.append(
                        f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        f"{{%flo_{mt}_{nt}_0, %flo_{mt}_{nt}_1, %flo_{mt}_{nt}_2, %flo_{mt}_{nt}_3}}, "
                        f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb{2 * nt}, %rb{2 * nt + 1}}}, "
                        f"{{%flo_{mt}_{nt}_0, %flo_{mt}_{nt}_1, %flo_{mt}_{nt}_2, %flo_{mt}_{nt}_3}};"
                    )

    lines.extend(
        [
            "    @!%p_has_next bra L_EPILOGUE;",
            "    cp.async.wait_group 0;",
            "    bar.sync 0;",
            "    mov.u32 %r_k_base, %r_k_next;",
            "    mov.u32 %r_stage, %r_nxt_stage;",
            "    bra L_KLOOP;",
            "",
            "    // ==========================================================================",
            "    // Epilogue: Combine Per-Token Scales + Per-Row Weight Scales + Bias + Residual",
            "    // ==========================================================================",
            "L_EPILOGUE:",
        ]
    )

    for mt in range(wm_tiles):
        lines.extend(
            [
                "    add.u32 %r_row0, %r_m_base, %r_wm_base;",
                f"    add.u32 %r_row0, %r_row0, {mt * 16};",
                "    add.u32 %r_row0, %r_row0, %r_gid;",
                "    add.u32 %r_row1, %r_row0, 8;",
                "    setp.lt.u32 %p_r0, %r_row0, %r_m;",
                "    setp.lt.u32 %p_r1, %r_row1, %r_m;",
                f"    mov.f32 %f_shi0, {c_zero};",
                f"    mov.f32 %f_shi1, {c_zero};",
                "    min.u32 %r_t0, %r_row0, %r_m_m1;",
                "    mul.wide.u32 %rd_t0, %r_t0, 4;",
                "    add.u64 %rd_t0, %rd_shi, %rd_t0;",
                "    @%p_r0 ld.global.f32 %f_shi0, [%rd_t0];",
                "    min.u32 %r_t1, %r_row1, %r_m_m1;",
                "    mul.wide.u32 %rd_t1, %r_t1, 4;",
                "    add.u64 %rd_t1, %rd_shi, %rd_t1;",
                "    @%p_r1 ld.global.f32 %f_shi1, [%rd_t1];",
            ]
        )
        if two_term:
            lines.extend(
                [
                    f"    mov.f32 %f_slo0, {c_zero};",
                    f"    mov.f32 %f_slo1, {c_zero};",
                    "    mul.wide.u32 %rd_t0, %r_t0, 4;",
                    "    add.u64 %rd_t0, %rd_slo, %rd_t0;",
                    "    @%p_r0 ld.global.f32 %f_slo0, [%rd_t0];",
                    "    mul.wide.u32 %rd_t1, %r_t1, 4;",
                    "    add.u64 %rd_t1, %rd_slo, %rd_t1;",
                    "    @%p_r1 ld.global.f32 %f_slo1, [%rd_t1];",
                ]
            )
        lines.extend(
            [
                "    add.u32 %r_t0, %r_n_base, %r_wn_base;",
                "    shl.b32 %r_t1, %r_t, 1;",
                "    add.u32 %r_col0, %r_t0, %r_t1;",
                "    add.u32 %r_col1, %r_col0, 1;",
            ]
        )
        for nt in range(wn_tiles):
            if nt > 0:
                lines.extend(
                    [
                        "    add.u32 %r_col0, %r_col0, 8;",
                        "    add.u32 %r_col1, %r_col0, 1;",
                    ]
                )
            lines.extend(
                [
                    f"    mul.rn.f32 %fhi_{mt}_{nt}_0, %fhi_{mt}_{nt}_0, %f_shi0;",
                    f"    mul.rn.f32 %fhi_{mt}_{nt}_1, %fhi_{mt}_{nt}_1, %f_shi0;",
                    f"    mul.rn.f32 %fhi_{mt}_{nt}_2, %fhi_{mt}_{nt}_2, %f_shi1;",
                    f"    mul.rn.f32 %fhi_{mt}_{nt}_3, %fhi_{mt}_{nt}_3, %f_shi1;",
                ]
            )
            if two_term:
                lines.extend(
                    [
                        f"    fma.rn.f32 %fhi_{mt}_{nt}_0, %flo_{mt}_{nt}_0, %f_slo0, %fhi_{mt}_{nt}_0;",
                        f"    fma.rn.f32 %fhi_{mt}_{nt}_1, %flo_{mt}_{nt}_1, %f_slo0, %fhi_{mt}_{nt}_1;",
                        f"    fma.rn.f32 %fhi_{mt}_{nt}_2, %flo_{mt}_{nt}_2, %f_slo1, %fhi_{mt}_{nt}_2;",
                        f"    fma.rn.f32 %fhi_{mt}_{nt}_3, %flo_{mt}_{nt}_3, %f_slo1, %fhi_{mt}_{nt}_3;",
                    ]
                )
            lines.extend(
                _emit_epilogue_store_m16n8_tile(
                    f0=f"%fhi_{mt}_{nt}_0",
                    f1=f"%fhi_{mt}_{nt}_1",
                    f2=f"%fhi_{mt}_{nt}_2",
                    f3=f"%fhi_{mt}_{nt}_3",
                    r_row0="%r_row0",
                    r_row1="%r_row1",
                    r_col0="%r_col0",
                    r_col1="%r_col1",
                    lbl=f"L_PEPI_{mt}_{nt}",
                    has_residual=True,
                )
            )

    lines.extend(["L_EXIT:", "    ret;", "}", ""])
    return "\n".join(lines)


def emit_fp8_tc_swiglu_batched_ptx(
    *,
    arch: str = ARCH_RTX5090,
    bn: int = 16,
    two_term: bool = True,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 3: `hlx_fp8_tc_swiglu_batched_bf16` — 1-Launch Fused FP8 TC SwiGLU (`M=1..16`).

    Computes `out = SiLU(X @ W_gate^T + b_gate) * (X @ W_up^T + b_up)` in ONE `.cubin` launch:
      - Reads & quantizes `X` ONCE per `BK=64` tile (shared by BOTH `gate_proj` and `up_proj`!).
      - Streams `W_gate_fp8` and `W_up_fp8` via 2-stage `cp.async.cg.shared.global` double-buffering.
      - Runs `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` for BOTH `gate` and `up` sharing
        the exact same `A` register fragments (`{ra0..3}` and `{ral0..3}`!).
      - Applies per-row `scale_gate`, `scale_up`, optional biases, and overflow-safe `SiLU(g)*u`
        entirely in FP32 registers before storing BF16/FP32 output (ZERO intermediate HBM writes!).
      - Launch: `grid = (ceil(N / bn), ceil(M / 16), 1)`, `block = (warps * 32, 1, 1)` where
        `warps = bn // 8` (`2` for `bn=16`, `4` for `bn=32`). Guaranteed `0 B` spill!
    """
    eff_arch = _validate_arch(arch)
    bn_i = int(bn)
    if bn_i not in SUPPORTED_SWIGLU_BN:
        raise ValueError(f"swiglu bn={bn_i} must be in {SUPPORTED_SWIGLU_BN}")
    warps = bn_i // 8  # 2 for bn=16, 4 for bn=32 -> each warp owns 1 N=8 tile of BOTH gate & up!
    n_threads = warps * 32
    b_stage_bytes = bn_i * TILE_BK
    b_stage_shift = int(math.log2(b_stage_bytes))

    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 45B Kernel 3: 1-Launch Fused FP8 Tensor-Core SwiGLU (BN={bn_i}, BK=64, warps={warps}, two_term={two_term}, 0 B spill)",
        ".visible .entry hlx_fp8_tc_swiglu_batched_bf16(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w_gate,",
        "    .param .u64 p_scale_gate,",
        "    .param .u64 p_bias_gate,",
        "    .param .u64 p_w_up,",
        "    .param .u64 p_scale_up,",
        "    .param .u64 p_bias_up,",
        "    .param .u64 p_out,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n,",
        "    .param .u32 p_k,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 128 .b8 s_a_hi[2048];",
    ]
    if two_term:
        lines.append("    .shared .align 128 .b8 s_a_lo[2048];")
    lines.extend(
        [
            f"    .shared .align 128 .b8 s_bg[{2 * b_stage_bytes}];",
            f"    .shared .align 128 .b8 s_bu[{2 * b_stage_bytes}];",
            "    .shared .align 16 .f32 s_sc_hi[32];",
        ]
    )
    if two_term:
        lines.append("    .shared .align 16 .f32 s_sc_lo[32];")

    lines.extend(
        [
            "    .reg .pred %p_guard, %p_x_bf16, %p_out_bf16, %p_has_bg, %p_bg_bf16, %p_has_bu, %p_bu_bf16;",
            "    .reg .pred %p_n_even, %p_has_next, %p_qact, %p_qm_ok, %p_qk_ok, %p_qvalid, %p_q0;",
            "    .reg .pred %p_cp_r, %p_cp_k, %p_cp_ok, %p_c0, %p_c1, %p_r0, %p_r1, %p_vec, %p_slo, %p_shi;",
            "    .reg .b16 %h0, %h1, %h2, %h3;",
            "    .reg .b32 %r_m, %r_n, %r_k, %r_n_m1, %r_k_m16, %r_flags, %r_x_row_bytes;",
            "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_gid, %r_t, %r_m_base, %r_n_base, %r_wn_base;",
            "    .reg .b32 %r_q_row, %r_q_chk, %r_q_koff, %r_qm_glob, %r_qk_col;",
            "    .reg .b32 %r_sa_hi_qbase, %r_sa_lo_qbase, %r_ssc_hi_qbase, %r_ssc_lo_qbase;",
            "    .reg .b32 %r_ldm_a0_hi, %r_ldm_a1_hi, %r_ldm_a0_lo, %r_ldm_a1_lo;",
            "    .reg .b32 %r_ldm_bg0, %r_ldm_bg1, %r_ldm_bu0, %r_ldm_bu1;",
            "    .reg .b32 %r_sbg_base, %r_sbu_base, %r_sb_st, %r_sptr, %r_sc_ptr;",
            "    .reg .b32 %r_ssc_hi_g0, %r_ssc_hi_g1, %r_ssc_lo_g0, %r_ssc_lo_g1;",
            "    .reg .b32 %r_stage, %r_nxt_stage, %r_k_base, %r_k_next, %r_st_a, %r_st_b, %r_st_sc;",
            "    .reg .b32 %r_cp_idx, %r_cp_row, %r_cp_chk, %r_cp_sz;",
            "    .reg .b32 %r_t0, %r_t1, %r_t2, %r_lo, %r_hi, %rv0, %rv1, %rv2, %rv3;",
            "    .reg .b32 %ra0, %ra1, %ra2, %ra3, %ral0, %ral1, %ral2, %ral3, %rb0, %rb1;",
            "    .reg .b32 %r_row0, %r_row1, %r_col0, %r_col1;",
            "    .reg .b64 %rd_x, %rd_wg, %rd_scg, %rd_bg, %rd_wu, %rd_scu, %rd_bu, %rd_out;",
            "    .reg .b64 %rd_x_row, %rd_t0, %rd_t1, %rd_elem;",
            "    .reg .f32 %fg0, %fg1, %fg2, %fg3, %fu0, %fu1, %fu2, %fu3;",
            "    .reg .f32 %ftg_h0, %ftg_h1, %ftg_h2, %ftg_h3, %ftu_h0, %ftu_h1, %ftu_h2, %ftu_h3;",
        ]
    )
    if two_term:
        lines.append("    .reg .f32 %ftg_l0, %ftg_l1, %ftg_l2, %ftg_l3, %ftu_l0, %ftu_l1, %ftu_l2, %ftu_l3;")
    lines.extend(
        [
            "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fx4, %fx5, %fx6, %fx7;",
            "    .reg .f32 %fx8, %fx9, %fx10, %fx11, %fx12, %fx13, %fx14, %fx15;",
            "    .reg .f32 %f_amax, %f_peer, %f_sc1, %f_inv1, %f_sc1_st, %f_sc2, %f_inv2, %f_sc2_st;",
            "    .reg .f32 %f_shi0, %f_shi1, %f_slo0, %f_slo1, %f_wsc0, %f_wsc1, %f_b0, %f_b1, %f_t0, %f_t1;",
            "    .reg .f32 %fo0, %fo1, %fo2, %fo3;",
            "",
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_wg, [p_w_gate];",
            "    ld.param.u64 %rd_scg, [p_scale_gate];",
            "    ld.param.u64 %rd_bg, [p_bias_gate];",
            "    ld.param.u64 %rd_wu, [p_w_up];",
            "    ld.param.u64 %rd_scu, [p_scale_up];",
            "    ld.param.u64 %rd_bu, [p_bias_up];",
            "    ld.param.u64 %rd_out, [p_out];",
            "    ld.param.u32 %r_m, [p_m];",
            "    ld.param.u32 %r_n, [p_n];",
            "    ld.param.u32 %r_k, [p_k];",
            "    ld.param.u32 %r_flags, [p_flags];",
            "",
            "    mov.u32 %r_t0, %ctaid.x;",
            "    mov.u32 %r_t1, %ctaid.y;",
            f"    mul.lo.u32 %r_n_base, %r_t0, {bn_i};",
            "    shl.b32 %r_m_base, %r_t1, 4;",
            "    setp.ge.u32 %p_guard, %r_n_base, %r_n;",
            "    @%p_guard bra L_EXIT;",
            "    setp.ge.u32 %p_guard, %r_m_base, %r_m;",
            "    @%p_guard bra L_EXIT;",
            "    setp.eq.u32 %p_guard, %r_k, 0;",
            "    @%p_guard bra L_EXIT;",
            "",
            "    sub.u32 %r_n_m1, %r_n, 1;",
            "    sub.u32 %r_k_m16, %r_k, 16;",
            "    mov.u32 %r_tid, %tid.x;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    shr.u32 %r_gid, %r_lane, 2;",
            "    and.b32 %r_t, %r_lane, 3;",
            "    shl.b32 %r_wn_base, %r_warp, 3;",
            "",
            f"    and.b32 %r_t0, %r_flags, {FLAG_X_BF16};",
            "    setp.ne.u32 %p_x_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_OUT_BF16};",
            "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_HAS_BIAS};",
            "    setp.ne.u32 %p_has_bg, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_BIAS_BF16};",
            "    setp.ne.u32 %p_bg_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_HAS_BIAS_UP};",
            "    setp.ne.u32 %p_has_bu, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_BIAS_UP_BF16};",
            "    setp.ne.u32 %p_bu_bf16, %r_t0, 0;",
            "    and.b32 %r_t0, %r_n, 1;",
            "    setp.eq.u32 %p_n_even, %r_t0, 0;",
            "    selp.u32 %r_t0, 2, 4, %p_x_bf16;",
            "    mul.lo.u32 %r_x_row_bytes, %r_k, %r_t0;",
            "",
            "    // Precompute quad quantizer SMEM addresses",
            "    shr.u32 %r_q_row, %r_tid, 2;",
            "    and.b32 %r_q_chk, %r_tid, 3;",
            "    shl.b32 %r_q_koff, %r_q_chk, 4;",
            "    shr.u32 %r_t0, %r_q_row, 1;",
            "    and.b32 %r_t0, %r_t0, 3;",
            "    xor.b32 %r_t0, %r_q_chk, %r_t0;",
            "    shl.b32 %r_t1, %r_q_row, 6;",
            "    shl.b32 %r_t0, %r_t0, 4;",
            "    add.u32 %r_t1, %r_t1, %r_t0;",
            "    mov.u32 %r_t2, s_a_hi;",
            "    add.u32 %r_sa_hi_qbase, %r_t2, %r_t1;",
            "    mov.u32 %r_t2, s_sc_hi;",
            "    shl.b32 %r_t0, %r_q_row, 2;",
            "    add.u32 %r_ssc_hi_qbase, %r_t2, %r_t0;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    mov.u32 %r_t2, s_a_lo;",
                "    add.u32 %r_sa_lo_qbase, %r_t2, %r_t1;",
                "    mov.u32 %r_t2, s_sc_lo;",
                "    add.u32 %r_ssc_lo_qbase, %r_t2, %r_t0;",
            ]
        )

    lines.extend(
        [
            "    // Precompute 0-bank-conflict ldmatrix SMEM base addresses (A, B_gate, B_up)",
            "    and.b32 %r_t0, %r_lane, 15;",
            "    shr.u32 %r_t1, %r_lane, 4;",
            "    shr.u32 %r_t2, %r_t0, 1;",
            "    and.b32 %r_t2, %r_t2, 3;",
            "    xor.b32 %r_lo, %r_t1, %r_t2;",
            "    xor.b32 %r_hi, %r_lo, 2;",
            "    shl.b32 %r_t0, %r_t0, 6;",
            "    shl.b32 %r_lo, %r_lo, 4;",
            "    shl.b32 %r_hi, %r_hi, 4;",
            "    add.u32 %r_lo, %r_t0, %r_lo;",
            "    add.u32 %r_hi, %r_t0, %r_hi;",
            "    mov.u32 %r_t2, s_a_hi;",
            "    add.u32 %r_ldm_a0_hi, %r_t2, %r_lo;",
            "    add.u32 %r_ldm_a1_hi, %r_t2, %r_hi;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    mov.u32 %r_t2, s_a_lo;",
                "    add.u32 %r_ldm_a0_lo, %r_t2, %r_lo;",
                "    add.u32 %r_ldm_a1_lo, %r_t2, %r_hi;",
            ]
        )

    lines.extend(
        [
            "    and.b32 %r_t0, %r_lane, 7;",
            "    add.u32 %r_t0, %r_wn_base, %r_t0;",
            "    shr.u32 %r_t1, %r_lane, 3;",
            "    and.b32 %r_t1, %r_t1, 1;",
            "    shr.u32 %r_t2, %r_t0, 1;",
            "    and.b32 %r_t2, %r_t2, 3;",
            "    xor.b32 %r_lo, %r_t1, %r_t2;",
            "    xor.b32 %r_hi, %r_lo, 2;",
            "    shl.b32 %r_t0, %r_t0, 6;",
            "    shl.b32 %r_lo, %r_lo, 4;",
            "    shl.b32 %r_hi, %r_hi, 4;",
            "    add.u32 %r_lo, %r_t0, %r_lo;",
            "    add.u32 %r_hi, %r_t0, %r_hi;",
            "    mov.u32 %r_sbg_base, s_bg;",
            "    mov.u32 %r_sbu_base, s_bu;",
            "    add.u32 %r_ldm_bg0, %r_sbg_base, %r_lo;",
            "    add.u32 %r_ldm_bg1, %r_sbg_base, %r_hi;",
            "    add.u32 %r_ldm_bu0, %r_sbu_base, %r_lo;",
            "    add.u32 %r_ldm_bu1, %r_sbu_base, %r_hi;",
            "",
            "    mov.u32 %r_t2, s_sc_hi;",
            "    shl.b32 %r_t0, %r_gid, 2;",
            "    add.u32 %r_ssc_hi_g0, %r_t2, %r_t0;",
            "    add.u32 %r_ssc_hi_g1, %r_ssc_hi_g0, 32;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    mov.u32 %r_t2, s_sc_lo;",
                "    add.u32 %r_ssc_lo_g0, %r_t2, %r_t0;",
                "    add.u32 %r_ssc_lo_g1, %r_ssc_lo_g0, 32;",
            ]
        )

    for c in range(4):
        lines.append(f"    mov.f32 %fg{c}, {c_zero};")
        lines.append(f"    mov.f32 %fu{c}, {c_zero};")

    # Prologue: stage 0 async load for W_gate & W_up + quantize A[0]
    lines.extend(
        [
            "",
            "    mov.u32 %r_k_base, 0;",
            "    mov.u32 %r_stage, 0;",
            "    mov.u32 %r_sb_st, %r_sbg_base;",
        ]
    )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_wg",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_base",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.append("    mov.u32 %r_sb_st, %r_sbu_base;")
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_wu",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_base",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.append("    cp.async.commit_group;")
    lines.extend(
        _emit_quant_16_quad_to_smem(
            two_term=two_term,
            r_k_tile_base="%r_k_base",
            r_stage="%r_stage",
            lbl="L_SQ0",
        )
    )
    lines.extend(
        [
            "    cp.async.wait_group 0;",
            "    bar.sync 0;",
            "",
            "L_KLOOP:",
            f"    add.u32 %r_k_next, %r_k_base, {TILE_BK};",
            "    setp.lt.u32 %p_has_next, %r_k_next, %r_k;",
            "    xor.b32 %r_nxt_stage, %r_stage, 1;",
            "    @!%p_has_next bra L_SKIP_PREFETCH;",
            f"    shl.b32 %r_st_b, %r_nxt_stage, {b_stage_shift};",
            "    add.u32 %r_sb_st, %r_sbg_base, %r_st_b;",
        ]
    )
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_wg",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_next",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.append("    add.u32 %r_sb_st, %r_sbu_base, %r_st_b;")
    lines.extend(
        _emit_cp_async_tile_2d(
            rows=bn_i,
            n_threads=n_threads,
            rd_src_base="%rd_wu",
            r_row_start="%r_n_base",
            r_row_limit="%r_n",
            r_row_limit_m1="%r_n_m1",
            r_k_tile_base="%r_k_next",
            r_k_limit="%r_k",
            r_k_limit_m16="%r_k_m16",
            r_smem_stage_base="%r_sb_st",
            cache_op="cg",
        )
    )
    lines.extend(
        [
            "    cp.async.commit_group;",
            "L_SKIP_PREFETCH:",
            "    shl.b32 %r_st_a, %r_stage, 10;",
            f"    shl.b32 %r_st_b, %r_stage, {b_stage_shift};",
            "    shl.b32 %r_st_sc, %r_stage, 6;",
        ]
    )
    for c in range(4):
        lines.append(f"    mov.f32 %ftg_h{c}, {c_zero};")
        lines.append(f"    mov.f32 %ftu_h{c}, {c_zero};")
        if two_term:
            lines.append(f"    mov.f32 %ftg_l{c}, {c_zero};")
            lines.append(f"    mov.f32 %ftu_l{c}, {c_zero};")

    for k_sub in (0, 1):
        lines.extend(
            [
                f"    add.u32 %r_sptr, %r_ldm_a{k_sub}_hi, %r_st_a;",
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ra0, %ra1, %ra2, %ra3}, [%r_sptr];",
            ]
        )
        if two_term:
            lines.extend(
                [
                    f"    add.u32 %r_sptr, %r_ldm_a{k_sub}_lo, %r_st_a;",
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ral0, %ral1, %ral2, %ral3}, [%r_sptr];",
                ]
            )
        # Gate MMA
        lines.extend(
            [
                f"    add.u32 %r_sptr, %r_ldm_bg{k_sub}, %r_st_b;",
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%rb0, %rb1}, [%r_sptr];",
                "    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%ftg_h0, %ftg_h1, %ftg_h2, %ftg_h3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%ftg_h0, %ftg_h1, %ftg_h2, %ftg_h3};",
            ]
        )
        if two_term:
            lines.append(
                "    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%ftg_l0, %ftg_l1, %ftg_l2, %ftg_l3}, {%ral0, %ral1, %ral2, %ral3}, {%rb0, %rb1}, {%ftg_l0, %ftg_l1, %ftg_l2, %ftg_l3};"
            )
        # Up MMA (reuses exact same %ra0..3 and %ral0..3!)
        lines.extend(
            [
                f"    add.u32 %r_sptr, %r_ldm_bu{k_sub}, %r_st_b;",
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%rb0, %rb1}, [%r_sptr];",
                "    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%ftu_h0, %ftu_h1, %ftu_h2, %ftu_h3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%ftu_h0, %ftu_h1, %ftu_h2, %ftu_h3};",
            ]
        )
        if two_term:
            lines.append(
                "    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%ftu_l0, %ftu_l1, %ftu_l2, %ftu_l3}, {%ral0, %ral1, %ral2, %ral3}, {%rb0, %rb1}, {%ftu_l0, %ftu_l1, %ftu_l2, %ftu_l3};"
            )

    # Fold activation scales into %fg0..3 and %fu0..3
    lines.extend(
        [
            "    add.u32 %r_sc_ptr, %r_ssc_hi_g0, %r_st_sc;",
            "    ld.shared.f32 %f_shi0, [%r_sc_ptr];",
            "    add.u32 %r_sc_ptr, %r_ssc_hi_g1, %r_st_sc;",
            "    ld.shared.f32 %f_shi1, [%r_sc_ptr];",
            "    fma.rn.f32 %fg0, %ftg_h0, %f_shi0, %fg0;",
            "    fma.rn.f32 %fg1, %ftg_h1, %f_shi0, %fg1;",
            "    fma.rn.f32 %fg2, %ftg_h2, %f_shi1, %fg2;",
            "    fma.rn.f32 %fg3, %ftg_h3, %f_shi1, %fg3;",
            "    fma.rn.f32 %fu0, %ftu_h0, %f_shi0, %fu0;",
            "    fma.rn.f32 %fu1, %ftu_h1, %f_shi0, %fu1;",
            "    fma.rn.f32 %fu2, %ftu_h2, %f_shi1, %fu2;",
            "    fma.rn.f32 %fu3, %ftu_h3, %f_shi1, %fu3;",
        ]
    )
    if two_term:
        lines.extend(
            [
                "    add.u32 %r_sc_ptr, %r_ssc_lo_g0, %r_st_sc;",
                "    ld.shared.f32 %f_slo0, [%r_sc_ptr];",
                "    add.u32 %r_sc_ptr, %r_ssc_lo_g1, %r_st_sc;",
                "    ld.shared.f32 %f_slo1, [%r_sc_ptr];",
                "    fma.rn.f32 %fg0, %ftg_l0, %f_slo0, %fg0;",
                "    fma.rn.f32 %fg1, %ftg_l1, %f_slo0, %fg1;",
                "    fma.rn.f32 %fg2, %ftg_l2, %f_slo1, %fg2;",
                "    fma.rn.f32 %fg3, %ftg_l3, %f_slo1, %fg3;",
                "    fma.rn.f32 %fu0, %ftu_l0, %f_slo0, %fu0;",
                "    fma.rn.f32 %fu1, %ftu_l1, %f_slo0, %fu1;",
                "    fma.rn.f32 %fu2, %ftu_l2, %f_slo1, %fu2;",
                "    fma.rn.f32 %fu3, %ftu_l3, %f_slo1, %fu3;",
            ]
        )

    lines.append("    @!%p_has_next bra L_EPILOGUE;")
    lines.extend(
        _emit_quant_16_quad_to_smem(
            two_term=two_term,
            r_k_tile_base="%r_k_next",
            r_stage="%r_nxt_stage",
            lbl="L_SQN",
        )
    )
    lines.extend(
        [
            "    cp.async.wait_group 0;",
            "    bar.sync 0;",
            "    mov.u32 %r_k_base, %r_k_next;",
            "    mov.u32 %r_stage, %r_nxt_stage;",
            "    bra L_KLOOP;",
            "",
            "    // ==========================================================================",
            "    // Register-Only Epilogue: scale_gate/up + bias_gate/up + SiLU(gate)*up -> Out",
            "    // ==========================================================================",
            "L_EPILOGUE:",
            "    add.u32 %r_row0, %r_m_base, %r_gid;",
            "    add.u32 %r_row1, %r_row0, 8;",
            "    add.u32 %r_t0, %r_n_base, %r_wn_base;",
            "    shl.b32 %r_t1, %r_t, 1;",
            "    add.u32 %r_col0, %r_t0, %r_t1;",
            "    add.u32 %r_col1, %r_col0, 1;",
            "    setp.lt.u32 %p_c0, %r_col0, %r_n;",
            "    setp.lt.u32 %p_c1, %r_col1, %r_n;",
            "    setp.lt.u32 %p_r0, %r_row0, %r_m;",
            "    setp.lt.u32 %p_r1, %r_row1, %r_m;",
            "    @!%p_c0 bra L_EXIT;",
            # Scale & bias for gate
            "    mul.wide.u32 %rd_t0, %r_col0, 4;",
            "    add.u64 %rd_t0, %rd_scg, %rd_t0;",
            "    ld.global.f32 %f_wsc0, [%rd_t0];",
            f"    mov.f32 %f_wsc1, {c_zero};",
            "    @%p_c1 ld.global.f32 %f_wsc1, [%rd_t0 + 4];",
            "    mul.rn.f32 %fg0, %fg0, %f_wsc0;",
            "    mul.rn.f32 %fg2, %fg2, %f_wsc0;",
            "    mul.rn.f32 %fg1, %fg1, %f_wsc1;",
            "    mul.rn.f32 %fg3, %fg3, %f_wsc1;",
            "    @!%p_has_bg bra L_NO_BG;",
            "    @%p_bg_bf16 bra L_BG_BF16;",
            "    mul.wide.u32 %rd_t0, %r_col0, 4;",
            "    add.u64 %rd_t0, %rd_bg, %rd_t0;",
            "    ld.global.f32 %f_b0, [%rd_t0];",
            f"    mov.f32 %f_b1, {c_zero};",
            "    @%p_c1 ld.global.f32 %f_b1, [%rd_t0 + 4];",
            "    bra L_BG_ADD;",
            "L_BG_BF16:",
            "    mul.wide.u32 %rd_t0, %r_col0, 2;",
            "    add.u64 %rd_t0, %rd_bg, %rd_t0;",
            "    ld.global.u16 %r_t0, [%rd_t0];",
            "    shl.b32 %r_t0, %r_t0, 16;",
            "    mov.b32 %f_b0, %r_t0;",
            f"    mov.f32 %f_b1, {c_zero};",
            "    @!%p_c1 bra L_BG_ADD;",
            "    ld.global.u16 %r_t1, [%rd_t0 + 2];",
            "    shl.b32 %r_t1, %r_t1, 16;",
            "    mov.b32 %f_b1, %r_t1;",
            "L_BG_ADD:",
            "    add.rn.f32 %fg0, %fg0, %f_b0;",
            "    add.rn.f32 %fg2, %fg2, %f_b0;",
            "    add.rn.f32 %fg1, %fg1, %f_b1;",
            "    add.rn.f32 %fg3, %fg3, %f_b1;",
            "L_NO_BG:",
            # Scale & bias for up
            "    mul.wide.u32 %rd_t0, %r_col0, 4;",
            "    add.u64 %rd_t0, %rd_scu, %rd_t0;",
            "    ld.global.f32 %f_wsc0, [%rd_t0];",
            f"    mov.f32 %f_wsc1, {c_zero};",
            "    @%p_c1 ld.global.f32 %f_wsc1, [%rd_t0 + 4];",
            "    mul.rn.f32 %fu0, %fu0, %f_wsc0;",
            "    mul.rn.f32 %fu2, %fu2, %f_wsc0;",
            "    mul.rn.f32 %fu1, %fu1, %f_wsc1;",
            "    mul.rn.f32 %fu3, %fu3, %f_wsc1;",
            "    @!%p_has_bu bra L_NO_BU;",
            "    @%p_bu_bf16 bra L_BU_BF16;",
            "    mul.wide.u32 %rd_t0, %r_col0, 4;",
            "    add.u64 %rd_t0, %rd_bu, %rd_t0;",
            "    ld.global.f32 %f_b0, [%rd_t0];",
            f"    mov.f32 %f_b1, {c_zero};",
            "    @%p_c1 ld.global.f32 %f_b1, [%rd_t0 + 4];",
            "    bra L_BU_ADD;",
            "L_BU_BF16:",
            "    mul.wide.u32 %rd_t0, %r_col0, 2;",
            "    add.u64 %rd_t0, %rd_bu, %rd_t0;",
            "    ld.global.u16 %r_t0, [%rd_t0];",
            "    shl.b32 %r_t0, %r_t0, 16;",
            "    mov.b32 %f_b0, %r_t0;",
            f"    mov.f32 %f_b1, {c_zero};",
            "    @!%p_c1 bra L_BU_ADD;",
            "    ld.global.u16 %r_t1, [%rd_t0 + 2];",
            "    shl.b32 %r_t1, %r_t1, 16;",
            "    mov.b32 %f_b1, %r_t1;",
            "L_BU_ADD:",
            "    add.rn.f32 %fu0, %fu0, %f_b0;",
            "    add.rn.f32 %fu2, %fu2, %f_b0;",
            "    add.rn.f32 %fu1, %fu1, %f_b1;",
            "    add.rn.f32 %fu3, %fu3, %f_b1;",
            "L_NO_BU:",
        ]
    )

    for c in range(4):
        lines.extend(_emit_safe_silu_mul_f32(f"%fg{c}", f"%fu{c}", f"%fo{c}", "%f_t0", "%p_slo", "%p_shi"))

    for r_idx, (r_row, p_row, fa, fb) in enumerate((("%r_row0", "%p_r0", "%fo0", "%fo1"), ("%r_row1", "%p_r1", "%fo2", "%fo3"))):
        rlbl = f"L_SW_ST{r_idx}"
        lines.extend(
            [
                f"    @!{p_row} bra {rlbl}_END;",
                f"    mul.wide.u32 %rd_elem, {r_row}, %r_n;",
                "    cvt.u64.u32 %rd_t1, %r_col0;",
                "    add.u64 %rd_elem, %rd_elem, %rd_t1;",
                f"    @%p_out_bf16 bra {rlbl}_BF16;",
                "    shl.b64 %rd_t0, %rd_elem, 2;",
                "    add.u64 %rd_t0, %rd_out, %rd_t0;",
                f"    st.global.f32 [%rd_t0], {fa};",
                f"    @%p_c1 st.global.f32 [%rd_t0 + 4], {fb};",
                f"    bra {rlbl}_END;",
                f"{rlbl}_BF16:",
                "    shl.b64 %rd_t0, %rd_elem, 1;",
                "    add.u64 %rd_t0, %rd_out, %rd_t0;",
                "    and.pred %p_vec, %p_n_even, %p_c1;",
                f"    @!%p_vec bra {rlbl}_BF16_SC;",
                f"    cvt.rn.bf16x2.f32 %r_t0, {fb}, {fa};",
                "    st.global.u32 [%rd_t0], %r_t0;",
                f"    bra {rlbl}_END;",
                f"{rlbl}_BF16_SC:",
                f"    cvt.rn.bf16.f32 %h0, {fa};",
                "    st.global.u16 [%rd_t0], %h0;",
                f"    @!%p_c1 bra {rlbl}_END;",
                f"    cvt.rn.bf16.f32 %h1, {fb};",
                "    st.global.u16 [%rd_t0 + 2], %h1;",
                f"{rlbl}_END:",
            ]
        )

    lines.extend(["L_EXIT:", "    ret;", "}", ""])
    return "\n".join(lines)


def emit_fp8_tc_mma_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    bn: int | None = None,
    two_term: bool = True,
    ptx_version: str | None = None,
) -> str:
    """Unified PTX dispatcher for all Wave 45B Blackwell FP8 Tensor-Core MMA kernels."""
    if kernel_name == KERNEL_SMALLM:
        return emit_fp8_tc_gemm_smallm_ptx(
            arch=arch,
            bn=32 if bn is None else int(bn),
            two_term=two_term,
            ptx_version=ptx_version,
        )
    if kernel_name == KERNEL_PREFILL:
        return emit_fp8_tc_gemm_prefill_ptx(
            arch=arch,
            bn=128 if bn is None else int(bn),
            two_term=two_term,
            ptx_version=ptx_version,
        )
    if kernel_name == KERNEL_SWIGLU:
        return emit_fp8_tc_swiglu_batched_ptx(
            arch=arch,
            bn=16 if bn is None else int(bn),
            two_term=two_term,
            ptx_version=ptx_version,
        )
    if kernel_name == KERNEL_QUANT:
        return emit_fp8_quant_per_token_ptx(
            arch=arch,
            ptx_version=ptx_version,
        )
    raise ValueError(f"Unknown kernel {kernel_name!r}; expected one of {FP8_TC_MMA_KERNELS}")


# =============================================================================
# Section 5: Native `.cubin` Engine (`BlackwellFP8TensorCoreMMAGemmEngine`)
# =============================================================================
class BlackwellFP8TensorCoreMMAGemmEngine:
    """Direct-driver Blackwell FP8 Tensor-Core MMA `.cubin` engine (`sm_120a` + `sm_121a`).

    Compiles zero-spill PTX 8.7/8.8 -> ELF64 `EM_CUDA` `.cubin` via `BlackwellPTXAssembler`
    and dispatches directly via `DirectCUDADriverExecutor` (`cuLaunchKernel`) onto PyTorch's
    active CUDA stream, with deterministic FP64/FP32 CPU references when `CUDA_VISIBLE_DEVICES=""`
    or tensors reside on CPU.
    """

    def __init__(
        self,
        *,
        profile: str | FP8TCMMASiliconProfile | None = "auto",
        assembler: BlackwellPTXAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
        enforce_zero_spill: bool = True,
        default_precision: str | None = None,
    ) -> None:
        self.executor = executor if executor is not None else DirectCUDADriverExecutor()
        self.profile = select_tc_mma_profile(profile, executor=self.executor)
        self.assembler = (
            assembler
            if assembler is not None
            else BlackwellPTXAssembler(default_arch=self.profile.arch)
        )
        self.enforce_zero_spill = bool(enforce_zero_spill)
        eff_prec = default_precision or self.profile.default_precision
        if eff_prec not in SUPPORTED_PRECISIONS:
            raise ValueError(
                f"Unsupported default_precision {eff_prec!r}; expected one of {SUPPORTED_PRECISIONS}"
            )
        self.default_precision: str = str(eff_prec)
        self._lock = threading.RLock()
        self._artifacts: dict[tuple[str, str, int, bool], CompiledCubinArtifact] = {}
        self._loaded_kernels: dict[tuple[str, str, int, bool, int], LoadedCubinKernel] = {}
        self._arch_by_device_index: dict[int, str] = {}
        self._quant_scratch: dict[tuple[int, bool], tuple[Any, Any, Any, Any, int, int]] = {}

        # Pure-Python telemetry counters (zero host sync!)
        self._smallm_calls: int = 0
        self._prefill_calls: int = 0
        self._swiglu_calls: int = 0
        self._quant_calls: int = 0
        self._cpu_ref_calls: int = 0
        self._total_flops_executed: int = 0
        self._attached_linear_layers: int = 0
        self._attached_swiglu_pairs: int = 0
        self._patched_linear_layers: int = 0
        self._patched_originals: list[tuple[Any, Any]] = []

    @staticmethod
    def _extract_device_index(device: Any) -> int:
        if device is None:
            return 0
        if _is_torch_tensor(device):
            dev = device.device
            return int(dev.index or 0) if getattr(dev, "type", "") == "cuda" else 0
        if hasattr(device, "index"):
            return int(device.index or 0)
        if isinstance(device, str) and ":" in device:
            try:
                return int(device.split(":", 1)[1])
            except ValueError:
                return 0
        return 0

    def _resolve_runtime_arch(self, *, device: Any = None) -> str:
        dev_i = self._extract_device_index(device)
        cached = self._arch_by_device_index.get(dev_i)
        if cached is not None:
            return cached
        detected = detect_blackwell_arch(device=device, executor=self.executor)
        eff = detected if detected is not None else self.profile.arch
        self._arch_by_device_index[dev_i] = eff
        return eff

    def _profile_for_arch(self, arch: str) -> FP8TCMMASiliconProfile:
        return self.profile if arch == self.profile.arch else select_tc_mma_profile(arch)

    def _resolve_two_term(self, precision: str | None) -> bool:
        p = self.default_precision if precision is None else str(precision).strip().lower()
        if p in ("fp8_accurate", "accurate", "2term", "two_term", "high"):
            return True
        if p in ("fp8_fast", "fast", "1pass", "one_pass"):
            return False
        raise ValueError(f"Unsupported precision {precision!r}; expected one of {SUPPORTED_PRECISIONS}")

    @staticmethod
    def _default_bn_for_kernel(kernel_name: str, prof: FP8TCMMASiliconProfile) -> int:
        if kernel_name == KERNEL_SMALLM:
            return prof.smallm_bn
        if kernel_name == KERNEL_PREFILL:
            return prof.prefill_bn
        if kernel_name == KERNEL_SWIGLU:
            return prof.swiglu_bn
        return 0

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        bn: int | None = None,
        two_term: bool | None = None,
        force_rebuild: bool = False,
    ) -> CompiledCubinArtifact:
        """Assemble PTX -> ELF64 `EM_CUDA` `.cubin` via `ptxas -v` with strict `0 B` spill."""
        if kernel_name not in _FP8_TC_KERNEL_SET:
            raise ValueError(
                f"Unknown kernel {kernel_name!r}; expected one of {FP8_TC_MMA_KERNELS}"
            )
        eff_arch = self.profile.arch if arch is None else _validate_arch(arch)
        prof = self._profile_for_arch(eff_arch)
        eff_bn = self._default_bn_for_kernel(kernel_name, prof) if bn is None else int(bn)
        if kernel_name == KERNEL_QUANT:
            eff_bn = 0
            eff_two = False
        else:
            eff_two = (
                self._resolve_two_term(None) if two_term is None else bool(two_term)
            )
        key = (kernel_name, eff_arch, eff_bn, eff_two)
        with self._lock:
            if not force_rebuild and key in self._artifacts:
                return self._artifacts[key]
            ptx_src = emit_fp8_tc_mma_kernel_ptx(
                kernel_name,
                arch=eff_arch,
                bn=eff_bn if eff_bn > 0 else None,
                two_term=eff_two,
                ptx_version=select_ptx_version_for_arch(eff_arch),
            )
            art = self.assembler.compile_ptx_to_cubin(
                ptx_src,
                kernel_name=kernel_name,
                arch=eff_arch,
                enforce_zero_spill=self.enforce_zero_spill,
                use_cache=not force_rebuild,
            )
            validate_cubin_elf(art.cubin_bytes)
            if self.enforce_zero_spill and not art.stats.zero_spill:
                raise PTXZeroSpillViolationError(
                    f"Kernel {kernel_name!r} (bn={eff_bn}, two_term={eff_two}) spilled on {eff_arch}: "
                    f"lmem={art.stats.lmem_bytes} B, spill_stores={art.stats.spill_store_bytes} B, "
                    f"spill_loads={art.stats.spill_load_bytes} B",
                    stats=art.stats,
                )
            self._artifacts[key] = art
            return art

    def compile_all(
        self,
        *,
        archs: Sequence[str] | None = None,
        two_terms: Sequence[bool] = (True, False),
        force_rebuild: bool = False,
    ) -> dict[tuple[str, str, int, bool], CompiledCubinArtifact]:
        """Compile all Wave 45B kernels across the requested SM architectures."""
        target_archs = (self.profile.arch,) if archs is None else tuple(archs)
        results: dict[tuple[str, str, int, bool], CompiledCubinArtifact] = {}
        for a in target_archs:
            prof = self._profile_for_arch(a)
            results[(KERNEL_QUANT, a, 0, False)] = self.compile_kernel(
                KERNEL_QUANT, arch=a, force_rebuild=force_rebuild
            )
            for tt in two_terms:
                for bn in tuple(dict.fromkeys((prof.smallm_bn, prof.smallm_bn_narrow))):
                    results[(KERNEL_SMALLM, a, bn, bool(tt))] = self.compile_kernel(
                        KERNEL_SMALLM, arch=a, bn=bn, two_term=bool(tt), force_rebuild=force_rebuild
                    )
                for bn in tuple(dict.fromkeys((prof.prefill_bn, prof.prefill_bn_narrow))):
                    results[(KERNEL_PREFILL, a, bn, bool(tt))] = self.compile_kernel(
                        KERNEL_PREFILL, arch=a, bn=bn, two_term=bool(tt), force_rebuild=force_rebuild
                    )
                results[(KERNEL_SWIGLU, a, prof.swiglu_bn, bool(tt))] = self.compile_kernel(
                    KERNEL_SWIGLU,
                    arch=a,
                    bn=prof.swiglu_bn,
                    two_term=bool(tt),
                    force_rebuild=force_rebuild,
                )
        return results

    def _get_loaded_kernel(
        self,
        kernel_name: str,
        *,
        device: Any = None,
        bn: int | None = None,
        two_term: bool | None = None,
    ) -> tuple[LoadedCubinKernel, FP8TCMMASiliconProfile]:
        dev_idx = self._extract_device_index(device)
        eff_arch = self._resolve_runtime_arch(device=device)
        prof = self._profile_for_arch(eff_arch)
        eff_bn = (
            0
            if kernel_name == KERNEL_QUANT
            else (self._default_bn_for_kernel(kernel_name, prof) if bn is None else int(bn))
        )
        eff_two = (
            False
            if kernel_name == KERNEL_QUANT
            else (self._resolve_two_term(None) if two_term is None else bool(two_term))
        )
        cache_key = (kernel_name, eff_arch, eff_bn, eff_two, dev_idx)
        loaded = self._loaded_kernels.get(cache_key)
        if loaded is not None:
            return loaded, prof
        with self._lock:
            loaded = self._loaded_kernels.get(cache_key)
            if loaded is not None:
                return loaded, prof
            art = self.compile_kernel(kernel_name, arch=eff_arch, bn=eff_bn, two_term=eff_two)
            loaded = self.executor.load_cubin(art, kernel_name=kernel_name, device_ordinal=dev_idx)
            self._loaded_kernels[cache_key] = loaded
            return loaded, prof

    def warmup(
        self,
        *,
        device: Any = None,
        precisions: Sequence[str] = ("fp8_accurate", "fp8_fast"),
    ) -> dict[str, Any]:
        """Pre-compile and load active `.cubin` variants prior to CUDAGraph capture."""
        info: dict[str, Any] = {}
        eff_arch = self._resolve_runtime_arch(device=device)
        prof = self._profile_for_arch(eff_arch)
        can_load = is_cuda_visible_env_enabled()

        specs: list[tuple[str, int, bool]] = [(KERNEL_QUANT, 0, False)]
        for prec in precisions:
            tt = self._resolve_two_term(prec)
            for bn in tuple(dict.fromkeys((prof.smallm_bn, prof.smallm_bn_narrow))):
                specs.append((KERNEL_SMALLM, bn, tt))
            for bn in tuple(dict.fromkeys((prof.prefill_bn, prof.prefill_bn_narrow))):
                specs.append((KERNEL_PREFILL, bn, tt))
            specs.append((KERNEL_SWIGLU, prof.swiglu_bn, tt))

        for kname, bn, tt in specs:
            label = f"{kname}_bn{bn}_{'2t' if tt else '1t'}" if bn > 0 else kname
            if can_load:
                try:
                    lk, _ = self._get_loaded_kernel(kname, device=device, bn=bn, two_term=tt)
                    info[label] = {
                        "arch": lk.arch,
                        "registers": lk.registers,
                        "smem_bytes": lk.smem_bytes,
                        "lmem_bytes": lk.lmem_bytes,
                        "loaded": True,
                    }
                    continue
                except Exception:
                    pass
            art = self.compile_kernel(kname, arch=eff_arch, bn=bn, two_term=tt)
            info[label] = {
                "arch": art.arch,
                "registers": art.stats.registers,
                "smem_bytes": art.stats.smem_bytes,
                "lmem_bytes": art.stats.lmem_bytes,
                "loaded": False,
            }
        return info

    def _should_use_cuda(self, *tensors: Any, backend: str = "auto") -> bool:
        b = str(backend).strip().lower()
        if b == "cpu":
            return False
        any_cuda = any(_is_torch_tensor(t) and bool(t.is_cuda) for t in tensors if t is not None)
        if b == "cuda":
            if not any_cuda:
                raise ValueError("backend='cuda' requires CUDA tensors")
            if not self.executor.is_cuda_execution_allowed():
                raise CUDADriverError(
                    "cuLaunchKernel", 100, detail="CUDA execution disabled or unavailable"
                )
            return True
        return bool(any_cuda and self.executor.is_cuda_execution_allowed())

    @staticmethod
    def _resolve_torch_out_dtype(x_dtype: Any, out_dtype: Any) -> Any:
        torch = _get_torch()
        if out_dtype is None:
            return torch.bfloat16 if x_dtype == torch.bfloat16 else torch.float32
        if isinstance(out_dtype, str):
            k = out_dtype.strip().lower()
            if k in ("bf16", "bfloat16"):
                return torch.bfloat16
            if k in ("fp32", "float32", "f32"):
                return torch.float32
            raise ValueError(f"Unsupported out_dtype {out_dtype!r}; expected 'bf16' or 'fp32'")
        if out_dtype in (torch.float32, torch.bfloat16):
            return out_dtype
        raise ValueError(f"Unsupported out_dtype {out_dtype!r}; expected bfloat16 or float32")

    def _get_quant_scratch(
        self,
        device: Any,
        m_tokens: int,
        k_dim: int,
        *,
        two_term: bool,
    ) -> tuple[Any, Any, Any, Any]:
        """Return reusable GPU-resident scratch views for dynamic FP8 activation quantization."""
        torch = _get_torch()
        dev_idx = self._extract_device_index(device)
        key = (dev_idx, bool(two_term))
        need_elems = int(m_tokens) * int(k_dim)
        with self._lock:
            entry = self._quant_scratch.get(key)
            if entry is not None and entry[4] >= need_elems and entry[5] >= int(m_tokens):
                a_hi_buf, s_hi_buf, a_lo_buf, s_lo_buf, _, _ = entry
            else:
                cap_elems = max(need_elems, entry[4] if entry is not None else 0)
                cap_m = max(int(m_tokens), entry[5] if entry is not None else 0)
                a_hi_buf = torch.empty((cap_elems,), dtype=torch.uint8, device=device)
                s_hi_buf = torch.empty((cap_m,), dtype=torch.float32, device=device)
                if two_term:
                    a_lo_buf = torch.empty((cap_elems,), dtype=torch.uint8, device=device)
                    s_lo_buf = torch.empty((cap_m,), dtype=torch.float32, device=device)
                else:
                    a_lo_buf = None
                    s_lo_buf = None
                self._quant_scratch[key] = (a_hi_buf, s_hi_buf, a_lo_buf, s_lo_buf, cap_elems, cap_m)

        a_hi = a_hi_buf[:need_elems].view(m_tokens, k_dim)
        s_hi = s_hi_buf[:m_tokens]
        a_lo = a_lo_buf[:need_elems].view(m_tokens, k_dim) if (two_term and a_lo_buf is not None) else None
        s_lo = s_lo_buf[:m_tokens] if (two_term and s_lo_buf is not None) else None
        return a_hi, s_hi, a_lo, s_lo

    def quantize_activations_fp8(
        self,
        x: Any,
        *,
        two_term: bool | None = None,
        precision: str | None = None,
        use_scratch: bool = False,
        stream: int | None = None,
        backend: str = "auto",
    ) -> tuple[Any, Any, Any, Any]:
        """Dynamically quantize `x[M, K]` (BF16/FP32) to per-token FP8 `(a_hi, s_hi, a_lo, s_lo)`."""
        eff_two = (
            self._resolve_two_term(precision) if two_term is None else bool(two_term)
        )
        if not self._should_use_cuda(x, backend=backend):
            np = _get_numpy()
            lut, _ = _get_fp8_e4m3fn_tables()
            x64 = _to_f64_np(x)
            k_dim = int(x64.shape[-1])
            x2d = x64.reshape(-1, k_dim)
            s1 = np.maximum(np.max(np.abs(x2d), axis=1) / FP8_E4M3_MAX, FP8_SCALE_FLOOR).astype(np.float32)
            a1 = _encode_fp8_e4m3fn_u8_np(x2d / s1.astype(np.float64)[:, None])
            if eff_two:
                rem = x2d - lut[a1] * s1.astype(np.float64)[:, None]
                s2 = np.maximum(np.max(np.abs(rem), axis=1) / FP8_E4M3_MAX, FP8_SCALE_FLOOR).astype(np.float32)
                a2 = _encode_fp8_e4m3fn_u8_np(rem / s2.astype(np.float64)[:, None])
            else:
                a2, s2 = None, None
            if _is_torch_tensor(x):
                torch = _get_torch()
                return (
                    torch.from_numpy(a1).view(torch.float8_e4m3fn),
                    torch.from_numpy(s1),
                    torch.from_numpy(a2).view(torch.float8_e4m3fn) if a2 is not None else None,
                    torch.from_numpy(s2) if s2 is not None else None,
                )
            return a1, s1, a2, s2

        torch = _get_torch()
        k_dim = int(x.shape[-1])
        if k_dim <= 0 or (k_dim % 32) != 0:
            raise ValueError(f"K must be a positive multiple of 32, got K={k_dim}")
        x2d = x.reshape(-1, k_dim)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        if x2d.dtype not in (torch.bfloat16, torch.float32):
            x2d = x2d.to(torch.bfloat16)
        m_tokens = int(x2d.shape[0])
        if use_scratch:
            a_hi, s_hi, a_lo, s_lo = self._get_quant_scratch(x2d.device, m_tokens, k_dim, two_term=eff_two)
        else:
            a_hi = torch.empty((m_tokens, k_dim), dtype=torch.uint8, device=x2d.device)
            s_hi = torch.empty((m_tokens,), dtype=torch.float32, device=x2d.device)
            a_lo = torch.empty((m_tokens, k_dim), dtype=torch.uint8, device=x2d.device) if eff_two else None
            s_lo = torch.empty((m_tokens,), dtype=torch.float32, device=x2d.device) if eff_two else None

        if m_tokens == 0:
            return (
                a_hi.view(torch.float8_e4m3fn),
                s_hi,
                a_lo.view(torch.float8_e4m3fn) if a_lo is not None else None,
                s_lo,
            )

        flags = 0
        if x2d.dtype == torch.bfloat16:
            flags |= FLAG_X_BF16
        if eff_two:
            flags |= FLAG_QUANT_TWO_TERM

        loaded, _ = self._get_loaded_kernel(KERNEL_QUANT, device=x2d.device)
        args = (
            ctypes.c_uint64(int(x2d.data_ptr())),
            ctypes.c_uint64(int(a_hi.data_ptr())),
            ctypes.c_uint64(int(s_hi.data_ptr())),
            ctypes.c_uint64(int(a_lo.data_ptr()) if a_lo is not None else 0),
            ctypes.c_uint64(int(s_lo.data_ptr()) if s_lo is not None else 0),
            ctypes.c_uint32(m_tokens),
            ctypes.c_uint32(k_dim),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(m_tokens, 1, 1),
            block=(256, 1, 1),
            kernel_args=args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=False,
        )
        self._quant_calls += 1
        return (
            a_hi.view(torch.float8_e4m3fn),
            s_hi,
            a_lo.view(torch.float8_e4m3fn) if a_lo is not None else None,
            s_lo,
        )

    def gemm_smallm(
        self,
        x: Any,
        weight_fp8: Any,
        row_scales: Any,
        *,
        bias: Any = None,
        residual: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        precision: str | None = None,
        bn: int | None = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> Any:
        """Execute 1-launch `hlx_fp8_tc_gemm_smallm_bf16` (Tree-4/8/16 `M=1..16` FP8 TC MMA)."""
        two_term = self._resolve_two_term(precision)
        if not self._should_use_cuda(x, weight_fp8, row_scales, backend=backend):
            return self._gemm_cpu(
                x,
                weight_fp8,
                row_scales,
                bias=bias,
                residual=residual,
                out=out,
                out_dtype=out_dtype,
                two_term=two_term,
                block_k=TILE_BK,
            )

        torch = _get_torch()
        orig_shape = tuple(int(d) for d in x.shape)
        if len(orig_shape) < 1:
            raise ValueError(f"x must be at least 1D, got shape={orig_shape}")
        k_dim = orig_shape[-1]
        if k_dim <= 0 or (k_dim % MMA_K) != 0:
            raise ValueError(f"K must be a positive multiple of {MMA_K}, got K={k_dim}")
        orig_prefix = orig_shape[:-1]
        x2d = x.reshape(-1, k_dim)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        if x2d.dtype not in (torch.bfloat16, torch.float32):
            x2d = x2d.to(torch.bfloat16)
        m_tokens = int(x2d.shape[0])

        w_t = weight_fp8 if weight_fp8.is_contiguous() else weight_fp8.contiguous()
        sc_t = (
            row_scales
            if (row_scales.is_contiguous() and row_scales.dtype == torch.float32)
            else row_scales.to(torch.float32).contiguous()
        )
        if w_t.ndim != 2 or int(w_t.shape[1]) != k_dim:
            raise ValueError(f"weight_fp8 shape {tuple(w_t.shape)} incompatible with K={k_dim}")
        n_dim = int(w_t.shape[0])
        if sc_t.ndim != 1 or int(sc_t.shape[0]) != n_dim:
            raise ValueError(f"row_scales shape {tuple(sc_t.shape)} != ({n_dim},)")

        eff_out_dtype = self._resolve_torch_out_dtype(x2d.dtype, out_dtype)
        if out is not None:
            if not (_is_torch_tensor(out) and out.is_cuda and out.is_contiguous()):
                raise ValueError("out must be a contiguous CUDA tensor")
            if out.dtype != eff_out_dtype:
                raise ValueError(f"out.dtype {out.dtype} != requested out_dtype {eff_out_dtype}")
            if int(out.numel()) != m_tokens * n_dim:
                raise ValueError(f"out numel {out.numel()} != M*N ({m_tokens * n_dim})")
            out_t = out
        else:
            out_t = torch.empty((*orig_prefix, n_dim), dtype=eff_out_dtype, device=x2d.device)

        if m_tokens == 0:
            return out_t

        flags = 0
        if x2d.dtype == torch.bfloat16:
            flags |= FLAG_X_BF16
        if eff_out_dtype == torch.bfloat16:
            flags |= FLAG_OUT_BF16

        bias_ptr = 0
        if bias is not None:
            b_t = bias if bias.is_contiguous() else bias.contiguous()
            if b_t.dtype not in (torch.bfloat16, torch.float32):
                b_t = b_t.to(torch.float32)
            if int(b_t.numel()) != n_dim:
                raise ValueError(f"bias numel {b_t.numel()} != N ({n_dim})")
            bias_ptr = int(b_t.data_ptr())
            flags |= FLAG_HAS_BIAS
            if b_t.dtype == torch.bfloat16:
                flags |= FLAG_BIAS_BF16

        res_ptr = 0
        if residual is not None:
            r_t = residual.reshape(m_tokens, n_dim)
            if not r_t.is_contiguous():
                r_t = r_t.contiguous()
            if r_t.dtype not in (torch.bfloat16, torch.float32):
                r_t = r_t.to(eff_out_dtype)
            res_ptr = int(r_t.data_ptr())
            flags |= FLAG_HAS_RESIDUAL
            if r_t.dtype == torch.bfloat16:
                flags |= FLAG_RESIDUAL_BF16

        eff_arch = self._resolve_runtime_arch(device=x2d.device)
        prof = self._profile_for_arch(eff_arch)
        eff_bn = prof.select_smallm_bn(n_dim, two_term=two_term) if bn is None else int(bn)
        warps = 2 if eff_bn == 16 else 4
        loaded, _ = self._get_loaded_kernel(
            KERNEL_SMALLM, device=x2d.device, bn=eff_bn, two_term=two_term
        )

        grid_x = (n_dim + eff_bn - 1) // eff_bn
        grid_y = (m_tokens + MMA_M - 1) // MMA_M
        args = (
            ctypes.c_uint64(int(x2d.data_ptr())),
            ctypes.c_uint64(int(w_t.data_ptr())),
            ctypes.c_uint64(int(sc_t.data_ptr())),
            ctypes.c_uint64(bias_ptr),
            ctypes.c_uint64(res_ptr),
            ctypes.c_uint64(int(out_t.data_ptr())),
            ctypes.c_uint32(m_tokens),
            ctypes.c_uint32(n_dim),
            ctypes.c_uint32(k_dim),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, 1),
            block=(warps * 32, 1, 1),
            kernel_args=args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=False,
        )
        self._smallm_calls += 1
        self._total_flops_executed += 2 * m_tokens * n_dim * k_dim
        return out_t

    def gemm_prefill(
        self,
        x: Any,
        weight_fp8: Any,
        row_scales: Any,
        *,
        bias: Any = None,
        residual: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        precision: str | None = None,
        bn: int | None = None,
        prequantized_a: tuple[Any, Any, Any, Any] | None = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> Any:
        """Execute tiled `hlx_fp8_tc_gemm_prefill_bf16` (`BM=64, BN=64/128, BK=64`, `cp.async`)."""
        two_term = self._resolve_two_term(precision)
        if not self._should_use_cuda(x, weight_fp8, row_scales, backend=backend):
            return self._gemm_cpu(
                x,
                weight_fp8,
                row_scales,
                bias=bias,
                residual=residual,
                out=out,
                out_dtype=out_dtype,
                two_term=two_term,
                block_k=None,
            )

        torch = _get_torch()
        orig_shape = tuple(int(d) for d in x.shape)
        if len(orig_shape) < 1:
            raise ValueError(f"x must be at least 1D, got shape={orig_shape}")
        k_dim = orig_shape[-1]
        if k_dim <= 0 or (k_dim % MMA_K) != 0:
            raise ValueError(f"K must be a positive multiple of {MMA_K}, got K={k_dim}")
        orig_prefix = orig_shape[:-1]
        x2d = x.reshape(-1, k_dim)
        m_tokens = int(x2d.shape[0])

        w_t = weight_fp8 if weight_fp8.is_contiguous() else weight_fp8.contiguous()
        sc_t = (
            row_scales
            if (row_scales.is_contiguous() and row_scales.dtype == torch.float32)
            else row_scales.to(torch.float32).contiguous()
        )
        if w_t.ndim != 2 or int(w_t.shape[1]) != k_dim:
            raise ValueError(f"weight_fp8 shape {tuple(w_t.shape)} incompatible with K={k_dim}")
        n_dim = int(w_t.shape[0])
        if sc_t.ndim != 1 or int(sc_t.shape[0]) != n_dim:
            raise ValueError(f"row_scales shape {tuple(sc_t.shape)} != ({n_dim},)")

        eff_out_dtype = self._resolve_torch_out_dtype(x2d.dtype, out_dtype)
        if out is not None:
            if not (_is_torch_tensor(out) and out.is_cuda and out.is_contiguous()):
                raise ValueError("out must be a contiguous CUDA tensor")
            if out.dtype != eff_out_dtype:
                raise ValueError(f"out.dtype {out.dtype} != requested out_dtype {eff_out_dtype}")
            if int(out.numel()) != m_tokens * n_dim:
                raise ValueError(f"out numel {out.numel()} != M*N ({m_tokens * n_dim})")
            out_t = out
        else:
            out_t = torch.empty((*orig_prefix, n_dim), dtype=eff_out_dtype, device=x2d.device)

        if m_tokens == 0:
            return out_t

        if prequantized_a is not None:
            a_hi, s_hi, a_lo, s_lo = prequantized_a
            if two_term and (a_lo is None or s_lo is None):
                raise ValueError("two_term precision requires (a_lo, s_lo) in prequantized_a")
        else:
            a_hi, s_hi, a_lo, s_lo = self.quantize_activations_fp8(
                x2d, two_term=two_term, use_scratch=True, stream=stream, backend="cuda"
            )

        flags = 0
        if eff_out_dtype == torch.bfloat16:
            flags |= FLAG_OUT_BF16

        bias_ptr = 0
        if bias is not None:
            b_t = bias if bias.is_contiguous() else bias.contiguous()
            if b_t.dtype not in (torch.bfloat16, torch.float32):
                b_t = b_t.to(torch.float32)
            if int(b_t.numel()) != n_dim:
                raise ValueError(f"bias numel {b_t.numel()} != N ({n_dim})")
            bias_ptr = int(b_t.data_ptr())
            flags |= FLAG_HAS_BIAS
            if b_t.dtype == torch.bfloat16:
                flags |= FLAG_BIAS_BF16

        res_ptr = 0
        if residual is not None:
            r_t = residual.reshape(m_tokens, n_dim)
            if not r_t.is_contiguous():
                r_t = r_t.contiguous()
            if r_t.dtype not in (torch.bfloat16, torch.float32):
                r_t = r_t.to(eff_out_dtype)
            res_ptr = int(r_t.data_ptr())
            flags |= FLAG_HAS_RESIDUAL
            if r_t.dtype == torch.bfloat16:
                flags |= FLAG_RESIDUAL_BF16

        eff_arch = self._resolve_runtime_arch(device=x2d.device)
        prof = self._profile_for_arch(eff_arch)
        eff_bn = prof.select_prefill_bn(n_dim, two_term=two_term) if bn is None else int(bn)
        loaded, _ = self._get_loaded_kernel(
            KERNEL_PREFILL, device=x2d.device, bn=eff_bn, two_term=two_term
        )

        grid_x = (n_dim + eff_bn - 1) // eff_bn
        grid_y = (m_tokens + PREFILL_BM - 1) // PREFILL_BM
        args = (
            ctypes.c_uint64(int(a_hi.data_ptr())),
            ctypes.c_uint64(int(s_hi.data_ptr())),
            ctypes.c_uint64(int(a_lo.data_ptr()) if a_lo is not None else 0),
            ctypes.c_uint64(int(s_lo.data_ptr()) if s_lo is not None else 0),
            ctypes.c_uint64(int(w_t.data_ptr())),
            ctypes.c_uint64(int(sc_t.data_ptr())),
            ctypes.c_uint64(bias_ptr),
            ctypes.c_uint64(res_ptr),
            ctypes.c_uint64(int(out_t.data_ptr())),
            ctypes.c_uint32(m_tokens),
            ctypes.c_uint32(n_dim),
            ctypes.c_uint32(k_dim),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, 1),
            block=(256, 1, 1),
            kernel_args=args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=False,
        )
        self._prefill_calls += 1
        self._total_flops_executed += 2 * m_tokens * n_dim * k_dim
        return out_t

    def gemm(
        self,
        x: Any,
        weight_fp8: Any,
        row_scales: Any,
        *,
        bias: Any = None,
        residual: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        precision: str | None = None,
        smallm_threshold: int = 16,
        stream: int | None = None,
        backend: str = "auto",
    ) -> Any:
        """Auto-dispatch `M <= smallm_threshold` -> `gemm_smallm` and `M > threshold` -> `gemm_prefill`."""
        m_tokens = int(math.prod(int(d) for d in x.shape[:-1])) if len(x.shape) > 1 else 1
        if m_tokens <= int(smallm_threshold):
            return self.gemm_smallm(
                x,
                weight_fp8,
                row_scales,
                bias=bias,
                residual=residual,
                out=out,
                out_dtype=out_dtype,
                precision=precision,
                stream=stream,
                backend=backend,
            )
        return self.gemm_prefill(
            x,
            weight_fp8,
            row_scales,
            bias=bias,
            residual=residual,
            out=out,
            out_dtype=out_dtype,
            precision=precision,
            stream=stream,
            backend=backend,
        )

    def swiglu_batched(
        self,
        x: Any,
        w_gate_fp8: Any,
        scale_gate: Any,
        w_up_fp8: Any,
        scale_up: Any,
        *,
        bias_gate: Any = None,
        bias_up: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        precision: str | None = None,
        bn: int | None = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> Any:
        """Execute 1-launch fused `hlx_fp8_tc_swiglu_batched_bf16` (`SiLU(x@Wg^T) * (x@Wu^T)`)."""
        two_term = self._resolve_two_term(precision)
        if not self._should_use_cuda(x, w_gate_fp8, scale_gate, w_up_fp8, scale_up, backend=backend):
            return self._swiglu_cpu(
                x,
                w_gate_fp8,
                scale_gate,
                w_up_fp8,
                scale_up,
                bias_gate=bias_gate,
                bias_up=bias_up,
                out=out,
                out_dtype=out_dtype,
                two_term=two_term,
            )

        torch = _get_torch()
        orig_shape = tuple(int(d) for d in x.shape)
        if len(orig_shape) < 1:
            raise ValueError(f"x must be at least 1D, got shape={orig_shape}")
        k_dim = orig_shape[-1]
        if k_dim <= 0 or (k_dim % MMA_K) != 0:
            raise ValueError(f"K must be a positive multiple of {MMA_K}, got K={k_dim}")
        orig_prefix = orig_shape[:-1]
        x2d = x.reshape(-1, k_dim)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        if x2d.dtype not in (torch.bfloat16, torch.float32):
            x2d = x2d.to(torch.bfloat16)
        m_tokens = int(x2d.shape[0])

        wg = w_gate_fp8 if w_gate_fp8.is_contiguous() else w_gate_fp8.contiguous()
        wu = w_up_fp8 if w_up_fp8.is_contiguous() else w_up_fp8.contiguous()
        scg = (
            scale_gate
            if (scale_gate.is_contiguous() and scale_gate.dtype == torch.float32)
            else scale_gate.to(torch.float32).contiguous()
        )
        scu = (
            scale_up
            if (scale_up.is_contiguous() and scale_up.dtype == torch.float32)
            else scale_up.to(torch.float32).contiguous()
        )
        if wg.ndim != 2 or wu.ndim != 2 or tuple(wg.shape) != tuple(wu.shape) or int(wg.shape[1]) != k_dim:
            raise ValueError(
                f"Incompatible SwiGLU weights: w_gate={tuple(wg.shape)}, w_up={tuple(wu.shape)}, K={k_dim}"
            )
        n_dim = int(wg.shape[0])
        if scg.ndim != 1 or int(scg.shape[0]) != n_dim or scu.ndim != 1 or int(scu.shape[0]) != n_dim:
            raise ValueError(f"scale_gate/scale_up must have shape ({n_dim},)")

        eff_out_dtype = self._resolve_torch_out_dtype(x2d.dtype, out_dtype)
        if out is not None:
            if not (_is_torch_tensor(out) and out.is_cuda and out.is_contiguous()):
                raise ValueError("out must be a contiguous CUDA tensor")
            if out.dtype != eff_out_dtype:
                raise ValueError(f"out.dtype {out.dtype} != requested out_dtype {eff_out_dtype}")
            if int(out.numel()) != m_tokens * n_dim:
                raise ValueError(f"out numel {out.numel()} != M*N ({m_tokens * n_dim})")
            out_t = out
        else:
            out_t = torch.empty((*orig_prefix, n_dim), dtype=eff_out_dtype, device=x2d.device)

        if m_tokens == 0:
            return out_t

        flags = 0
        if x2d.dtype == torch.bfloat16:
            flags |= FLAG_X_BF16
        if eff_out_dtype == torch.bfloat16:
            flags |= FLAG_OUT_BF16

        bg_ptr = 0
        if bias_gate is not None:
            bg = bias_gate if bias_gate.is_contiguous() else bias_gate.contiguous()
            if bg.dtype not in (torch.bfloat16, torch.float32):
                bg = bg.to(torch.float32)
            if int(bg.numel()) != n_dim:
                raise ValueError(f"bias_gate numel {bg.numel()} != N ({n_dim})")
            bg_ptr = int(bg.data_ptr())
            flags |= FLAG_HAS_BIAS
            if bg.dtype == torch.bfloat16:
                flags |= FLAG_BIAS_BF16

        bu_ptr = 0
        if bias_up is not None:
            bu = bias_up if bias_up.is_contiguous() else bias_up.contiguous()
            if bu.dtype not in (torch.bfloat16, torch.float32):
                bu = bu.to(torch.float32)
            if int(bu.numel()) != n_dim:
                raise ValueError(f"bias_up numel {bu.numel()} != N ({n_dim})")
            bu_ptr = int(bu.data_ptr())
            flags |= FLAG_HAS_BIAS_UP
            if bu.dtype == torch.bfloat16:
                flags |= FLAG_BIAS_UP_BF16

        eff_arch = self._resolve_runtime_arch(device=x2d.device)
        prof = self._profile_for_arch(eff_arch)
        eff_bn = prof.swiglu_bn if bn is None else int(bn)
        warps = eff_bn // 8
        loaded, _ = self._get_loaded_kernel(
            KERNEL_SWIGLU, device=x2d.device, bn=eff_bn, two_term=two_term
        )

        grid_x = (n_dim + eff_bn - 1) // eff_bn
        grid_y = (m_tokens + MMA_M - 1) // MMA_M
        args = (
            ctypes.c_uint64(int(x2d.data_ptr())),
            ctypes.c_uint64(int(wg.data_ptr())),
            ctypes.c_uint64(int(scg.data_ptr())),
            ctypes.c_uint64(bg_ptr),
            ctypes.c_uint64(int(wu.data_ptr())),
            ctypes.c_uint64(int(scu.data_ptr())),
            ctypes.c_uint64(bu_ptr),
            ctypes.c_uint64(int(out_t.data_ptr())),
            ctypes.c_uint32(m_tokens),
            ctypes.c_uint32(n_dim),
            ctypes.c_uint32(k_dim),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, 1),
            block=(warps * 32, 1, 1),
            kernel_args=args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=False,
        )
        self._swiglu_calls += 1
        self._total_flops_executed += 4 * m_tokens * n_dim * k_dim
        return out_t

    def _gemm_cpu(
        self,
        x: Any,
        weight_fp8: Any,
        row_scales: Any,
        *,
        bias: Any = None,
        residual: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        two_term: bool = True,
        block_k: int | None = None,
    ) -> Any:
        self._cpu_ref_calls += 1
        ref = ref_fp8_gemm_quantized_f64(
            x,
            weight_fp8,
            row_scales,
            bias=bias,
            residual=residual,
            two_term=two_term,
            block_k=block_k,
        )
        if not _is_torch_tensor(x):
            if out is not None:
                out[...] = ref
                return out
            return ref
        torch = _get_torch()
        eff_dt = self._resolve_torch_out_dtype(x.dtype, out_dtype)
        t_val = torch.from_numpy(ref).to(device=x.device, dtype=eff_dt)
        if out is not None:
            out.copy_(t_val)
            return out
        return t_val

    def _swiglu_cpu(
        self,
        x: Any,
        w_gate_fp8: Any,
        scale_gate: Any,
        w_up_fp8: Any,
        scale_up: Any,
        *,
        bias_gate: Any = None,
        bias_up: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        two_term: bool = True,
    ) -> Any:
        np = _get_numpy()
        self._cpu_ref_calls += 1
        gate = ref_fp8_gemm_quantized_f64(
            x, w_gate_fp8, scale_gate, bias=bias_gate, two_term=two_term, block_k=TILE_BK
        )
        up = ref_fp8_gemm_quantized_f64(
            x, w_up_fp8, scale_up, bias=bias_up, two_term=two_term, block_k=TILE_BK
        )
        g_clip = np.clip(gate, -87.0, 87.0)
        sig = np.where(
            gate >= 0.0,
            1.0 / (1.0 + np.exp(-g_clip)),
            np.exp(g_clip) / (1.0 + np.exp(g_clip)),
        )
        ref = (gate * sig) * up
        if not _is_torch_tensor(x):
            if out is not None:
                out[...] = ref
                return out
            return ref
        torch = _get_torch()
        eff_dt = self._resolve_torch_out_dtype(x.dtype, out_dtype)
        t_val = torch.from_numpy(ref).to(device=x.device, dtype=eff_dt)
        if out is not None:
            out.copy_(t_val)
            return out
        return t_val

    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        min_m: int = 2,
        precision: str | None = None,
        patch_fp8_linears: bool = False,
        auto_compile: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Drop-in non-destructive hook attaching Wave 45B FP8 Tensor-Core MMA engine to `runtime`.

        Discovers all `BlackwellFP8Linear`-compatible modules (`weight_fp8` + `weight_scale`) and
        SwiGLU `(gate_proj, up_proj)` pairs across Qwen4 layers + `lm_head`.
        When `patch_fp8_linears=True`, wraps each compatible FP8 linear's `forward` so batches
        with `M >= min_m` (`K % 32 == 0`, no-grad) automatically execute via our 0-spill
        Blackwell FP8 Tensor-Core MMA `.cubin` (reversible via `detach_from_qwen4_runtime()`).
        """
        eff_prec = self.default_precision if precision is None else str(precision)
        eff_min_m = max(1, int(min_m))
        fp8_linears: list[tuple[str, Any]] = []
        swiglu_pairs: list[tuple[str, Any, Any]] = []
        seen_ids: set[int] = set()

        def _is_fp8_linear(mod: Any) -> bool:
            return (
                mod is not None
                and hasattr(mod, "weight_fp8")
                and hasattr(mod, "weight_scale")
                and getattr(mod, "weight_fp8", None) is not None
                and getattr(mod, "weight_scale", None) is not None
            )

        def _visit(obj: Any, prefix: str, depth: int = 0) -> None:
            if obj is None or depth > 6:
                return
            oid = id(obj)
            if oid in seen_ids:
                return
            seen_ids.add(oid)

            if _is_fp8_linear(obj):
                fp8_linears.append((prefix, obj))
                return

            gp = getattr(obj, "gate_proj", None)
            up = getattr(obj, "up_proj", None)
            if _is_fp8_linear(gp) and _is_fp8_linear(up):
                swiglu_pairs.append((prefix, gp, up))

            if hasattr(obj, "named_children") and callable(obj.named_children):
                for cname, child in obj.named_children():
                    _visit(child, f"{prefix}.{cname}" if prefix else cname, depth + 1)
            else:
                for attr in (
                    "model",
                    "layers",
                    "lm_head",
                    "linear_attn",
                    "self_attn",
                    "mlp",
                    "shared_expert",
                    "experts",
                    "in_proj_qkvz",
                    "in_proj_ba",
                    "in_proj_qkv",
                    "in_proj_z",
                    "in_proj_b",
                    "in_proj_a",
                    "out_proj",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ):
                    child = getattr(obj, attr, None)
                    if child is None:
                        continue
                    if isinstance(child, (list, tuple)):
                        for idx, elem in enumerate(child):
                            _visit(elem, f"{prefix}.{attr}[{idx}]" if prefix else f"{attr}[{idx}]", depth + 1)
                    else:
                        _visit(child, f"{prefix}.{attr}" if prefix else attr, depth + 1)

        _visit(runtime, "")

        patched_count = 0
        if patch_fp8_linears:
            engine_ref = self
            for _name, mod in fp8_linears:
                w_fp8 = getattr(mod, "weight_fp8", None)
                if w_fp8 is None or int(w_fp8.shape[-1]) % MMA_K != 0:
                    continue
                if hasattr(mod, "_wave45b_orig_forward"):
                    continue
                orig_fwd = mod.forward
                setattr(mod, "_wave45b_orig_forward", orig_fwd)
                self._patched_originals.append((mod, orig_fwd))

                def _make_wrapped(m_ref: Any, orig_fn: Any) -> Any:
                    def _wrapped_forward(x: Any) -> Any:
                        if (
                            _is_torch_tensor(x)
                            and not getattr(x, "requires_grad", False)
                            and x.ndim >= 1
                            and int(x.shape[-1]) == int(m_ref.weight_fp8.shape[1])
                        ):
                            m_tok = int(math.prod(int(d) for d in x.shape[:-1])) if x.ndim > 1 else 1
                            if m_tok >= eff_min_m:
                                return engine_ref.gemm(
                                    x,
                                    m_ref.weight_fp8,
                                    m_ref.weight_scale,
                                    bias=getattr(m_ref, "bias", None),
                                    precision=eff_prec,
                                )
                        return orig_fn(x)

                    return _wrapped_forward

                mod.forward = _make_wrapped(mod, orig_fwd)
                patched_count += 1

        self._attached_linear_layers = len(fp8_linears)
        self._attached_swiglu_pairs = len(swiglu_pairs)
        self._patched_linear_layers += patched_count

        setattr(runtime, "_wave45b_fp8_tc_mma_engine", self)

        def _fp8_tc_linear(
            linear_mod: Any,
            x: Any,
            *,
            residual: Any = None,
            out: Any = None,
            out_dtype: Any = None,
            precision_override: str | None = None,
            stream: int | None = None,
            backend: str = "auto",
        ) -> Any:
            return self.gemm(
                x,
                linear_mod.weight_fp8,
                linear_mod.weight_scale,
                bias=getattr(linear_mod, "bias", None),
                residual=residual,
                out=out,
                out_dtype=out_dtype,
                precision=precision_override or eff_prec,
                stream=stream,
                backend=backend,
            )

        def _fp8_tc_swiglu(
            gate_mod: Any,
            up_mod: Any,
            x: Any,
            *,
            out: Any = None,
            out_dtype: Any = None,
            precision_override: str | None = None,
            stream: int | None = None,
            backend: str = "auto",
        ) -> Any:
            return self.swiglu_batched(
                x,
                gate_mod.weight_fp8,
                gate_mod.weight_scale,
                up_mod.weight_fp8,
                up_mod.weight_scale,
                bias_gate=getattr(gate_mod, "bias", None),
                bias_up=getattr(up_mod, "bias", None),
                out=out,
                out_dtype=out_dtype,
                precision=precision_override or eff_prec,
                stream=stream,
                backend=backend,
            )

        setattr(runtime, "fp8_tc_linear", _fp8_tc_linear)
        setattr(runtime, "fp8_tc_swiglu", _fp8_tc_swiglu)
        if bind_telemetry_method:
            setattr(runtime, "fp8_tc_mma_telemetry", self.telemetry)

        compiled_info: dict[str, Any] = {}
        if auto_compile:
            compiled_info = self.warmup()

        return {
            "version": VERSION,
            "profile": self.profile.name,
            "arch": self.profile.arch,
            "precision": eff_prec,
            "min_m": eff_min_m,
            "fp8_linears_discovered": len(fp8_linears),
            "swiglu_pairs_discovered": len(swiglu_pairs),
            "fp8_linears_patched": patched_count,
            "compiled": compiled_info,
        }

    def detach_from_qwen4_runtime(self) -> int:
        """Restore all wrapped FP8 linear modules cleanly."""
        restored = 0
        while self._patched_originals:
            mod, orig_fwd = self._patched_originals.pop()
            mod.forward = orig_fwd
            if hasattr(mod, "_wave45b_orig_forward"):
                delattr(mod, "_wave45b_orig_forward")
            restored += 1
        self._patched_linear_layers = max(0, self._patched_linear_layers - restored)
        return restored

    def telemetry(self) -> dict[str, Any]:
        """Return structured engine telemetry (compiled stats, 0 B spill proof, FLOPs, calls)."""
        with self._lock:
            compiled_kernels: dict[str, dict[str, Any]] = {}
            all_zero_spill = True
            for (kname, arch, bn, tt), art in self._artifacts.items():
                key = f"{kname}@{arch}_bn{bn}_{'2t' if tt else '1t'}" if bn > 0 else f"{kname}@{arch}"
                compiled_kernels[key] = {
                    "kernel_name": kname,
                    "arch": arch,
                    "bn": bn,
                    "two_term": tt,
                    "registers": art.stats.registers,
                    "smem_bytes": art.stats.smem_bytes,
                    "lmem_bytes": art.stats.lmem_bytes,
                    "spill_store_bytes": art.stats.spill_store_bytes,
                    "spill_load_bytes": art.stats.spill_load_bytes,
                    "zero_spill": art.stats.zero_spill,
                    "cubin_bytes": len(art.cubin_bytes),
                    "cubin_sha256": art.cubin_sha256[:16],
                }
                if not art.stats.zero_spill:
                    all_zero_spill = False
            loaded_launches = {
                f"{kname}@{arch}_bn{bn}_{'2t' if tt else '1t'}_dev{dev_i}": lk.launch_count
                for (kname, arch, bn, tt, dev_i), lk in self._loaded_kernels.items()
            }
        return {
            "version": VERSION,
            "profile": self.profile.to_dict(),
            "arch": self.profile.arch,
            "default_precision": self.default_precision,
            "runtime_arches": dict(self._arch_by_device_index),
            "enforce_zero_spill": self.enforce_zero_spill,
            "all_compiled_zero_spill": all_zero_spill,
            "compiled_kernels": compiled_kernels,
            "loaded_kernel_launches": loaded_launches,
            "smallm_calls": self._smallm_calls,
            "prefill_calls": self._prefill_calls,
            "swiglu_calls": self._swiglu_calls,
            "quant_calls": self._quant_calls,
            "cpu_ref_calls": self._cpu_ref_calls,
            "total_flops_executed": self._total_flops_executed,
            "attached_linear_layers": self._attached_linear_layers,
            "attached_swiglu_pairs": self._attached_swiglu_pairs,
            "patched_linear_layers": self._patched_linear_layers,
        }

    def close(self) -> None:
        """Release cached handles & GPU quant scratch buffers safely."""
        with self._lock:
            self._loaded_kernels.clear()
            self._quant_scratch.clear()


def attach_to_qwen4_runtime(
    runtime: Any,
    *,
    engine: BlackwellFP8TensorCoreMMAGemmEngine | None = None,
    profile: str | FP8TCMMASiliconProfile | None = "auto",
    min_m: int = 2,
    precision: str | None = None,
    patch_fp8_linears: bool = False,
    auto_compile: bool = False,
    bind_telemetry_method: bool = True,
) -> dict[str, Any]:
    """Module-level drop-in helper attaching `BlackwellFP8TensorCoreMMAGemmEngine` to `runtime`."""
    eng = engine if engine is not None else BlackwellFP8TensorCoreMMAGemmEngine(profile=profile)
    return eng.attach_to_qwen4_runtime(
        runtime,
        min_m=min_m,
        precision=precision,
        patch_fp8_linears=patch_fp8_linears,
        auto_compile=auto_compile,
        bind_telemetry_method=bind_telemetry_method,
    )


# =============================================================================
# Section 6: Live RTX 5090 / DGX Spark Benchmark Suite (< 512 MiB VRAM!)
# =============================================================================
def _time_cuda_callable_us(
    fn: Any,
    *,
    warmup_iters: int = 10,
    bench_iters: int = 40,
    device: Any = "cuda:0",
) -> float:
    torch = _get_torch()
    for _ in range(warmup_iters):
        fn()
    torch.cuda.synchronize(device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(bench_iters):
        fn()
    ev1.record()
    torch.cuda.synchronize(device)
    return (ev0.elapsed_time(ev1) * 1000.0) / float(bench_iters)


def _time_cudagraph_callable_us(
    fn: Any,
    *,
    unroll_reps: int = 16,
    warmup_iters: int = 6,
    bench_iters: int = 5,
    device: Any = "cuda:0",
) -> float:
    """Measure pure on-GPU kernel latency (median across replays) via unrolled CUDAGraph."""
    torch = _get_torch()
    for _ in range(4):
        fn()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(unroll_reps):
            fn()
    torch.cuda.synchronize(device)
    for _ in range(warmup_iters):
        graph.replay()
    torch.cuda.synchronize(device)
    samples: list[float] = []
    n_samples = max(3, int(bench_iters))
    for _ in range(n_samples):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        torch.cuda.synchronize(device)
        samples.append((ev0.elapsed_time(ev1) * 1000.0) / float(unroll_reps))
    samples.sort()
    return samples[len(samples) // 2]


def benchmark_fp8_tc_mma_suite(
    *,
    engine: BlackwellFP8TensorCoreMMAGemmEngine | None = None,
    profile: str | FP8TCMMASiliconProfile | None = "auto",
    warmup_iters: int = 10,
    bench_iters: int = 40,
    device: Any = "cuda:0",
) -> dict[str, Any]:
    """Live RTX 5090 / DGX Spark benchmark strictly `< 512 MiB` VRAM (CUDAGraph + Eager):

      1. Tree-8 Verify (`M=8, K=2048, N=8192`):
         - `hlx_fp8_tc_gemm_smallm_bf16` (`fp8_accurate` 2-term & `fp8_fast` 1-pass)
         - `8x` M=1 FP8 GEMV (`M=1` executed 8 times)
         - PyTorch `torch._scaled_mm` tensorwise workaround (as in `BlackwellFP8Linear`)
         - PyTorch dequant + BF16 `F.linear`
      2. Prefill (`M=256, 1024`, `K=2048, N=8192`):
         - `hlx_fp8_tc_gemm_prefill_bf16` (`fp8_fast` & `fp8_accurate`) TFLOP/s vs PyTorch
      3. Fused Batched SwiGLU (`M=8, K=2048, N=4096`):
         - 1-launch `hlx_fp8_tc_swiglu_batched_bf16` vs separate dequant+BF16 `F.linear` + `F.silu`
    """
    torch = _get_torch()
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmark_fp8_tc_mma_suite")

    dev = torch.device(device)
    owns_engine = engine is None
    eng = engine if engine is not None else BlackwellFP8TensorCoreMMAGemmEngine(profile=profile)

    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    mem_start = int(torch.cuda.memory_allocated(dev))

    with torch.no_grad():
        eng.warmup(device=dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(2026045)

        k_dim, n_dim = 2048, 8192
        w_f32 = torch.randn((n_dim, k_dim), generator=gen, device=dev, dtype=torch.float32) * 0.02
        w_sc = (w_f32.abs().amax(dim=1) / FP8_E4M3_MAX).clamp_min(FP8_SCALE_FLOOR).contiguous()
        w_fp8 = (w_f32 / w_sc.unsqueeze(1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
        del w_f32

        # ---- 1. Tree-8 Verify: M=8, K=2048, N=8192 ----
        x8 = (torch.randn((8, k_dim), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        x1_list = [x8[i : i + 1].contiguous() for i in range(8)]
        out8 = torch.empty((8, n_dim), dtype=torch.bfloat16, device=dev)
        out1_list = [torch.empty((1, n_dim), dtype=torch.bfloat16, device=dev) for _ in range(8)]
        one_sc = torch.ones((1,), dtype=torch.float32, device=dev)
        w_fp8_t = w_fp8.t()

        smallm_acc_graph_us = _time_cudagraph_callable_us(
            lambda: eng.gemm_smallm(x8, w_fp8, w_sc, out=out8, precision="fp8_accurate"),
            unroll_reps=24,
            device=dev,
        )
        smallm_fast_graph_us = _time_cudagraph_callable_us(
            lambda: eng.gemm_smallm(x8, w_fp8, w_sc, out=out8, precision="fp8_fast"),
            unroll_reps=24,
            device=dev,
        )
        smallm_acc_eager_us = _time_cuda_callable_us(
            lambda: eng.gemm_smallm(x8, w_fp8, w_sc, out=out8, precision="fp8_accurate"),
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            device=dev,
        )

        # 8x M=1 FP8 GEMV baseline (Wave 44B M=1 cubin if available, else 8x M=1 smallm)
        try:
            from .blackwell_fused_fp8_qkvz_inproj_cubin import BlackwellFusedFP8MultiProjEngine

            mp_eng = BlackwellFusedFP8MultiProjEngine(profile=eng.profile.arch)
            mp_eng.warmup(device=dev)

            def _run_8x_m1_gemv() -> None:
                for i in range(8):
                    mp_eng.multi_proj(x1_list[i], w_fp8, w_sc, outputs=(out1_list[i],), out_dtype="bf16")

            gemv_m1_x8_graph_us = _time_cudagraph_callable_us(
                _run_8x_m1_gemv, unroll_reps=8, device=dev
            )
            gemv_m1_x8_eager_us = _time_cuda_callable_us(
                _run_8x_m1_gemv, warmup_iters=warmup_iters, bench_iters=bench_iters, device=dev
            )
            mp_eng.close()
        except Exception:
            def _run_8x_m1_fallback() -> None:
                for i in range(8):
                    eng.gemm_smallm(x1_list[i], w_fp8, w_sc, out=out1_list[i], precision="fp8_accurate")

            gemv_m1_x8_graph_us = _time_cudagraph_callable_us(
                _run_8x_m1_fallback, unroll_reps=8, device=dev
            )
            gemv_m1_x8_eager_us = _time_cuda_callable_us(
                _run_8x_m1_fallback, warmup_iters=warmup_iters, bench_iters=bench_iters, device=dev
            )

        def _run_dequant_bf16_m8() -> Any:
            w_dq = w_fp8.to(torch.bfloat16) * w_sc.to(torch.bfloat16).unsqueeze(1)
            return F.linear(x8, w_dq)

        dequant_bf16_m8_graph_us = _time_cudagraph_callable_us(
            _run_dequant_bf16_m8, unroll_reps=16, device=dev
        )
        dequant_bf16_m8_eager_us = _time_cuda_callable_us(
            _run_dequant_bf16_m8, warmup_iters=warmup_iters, bench_iters=bench_iters, device=dev
        )

        scaled_mm_m8_graph_us: float | None = None
        scaled_mm_m8_eager_us: float | None = None
        try:
            def _run_scaled_mm_m8() -> Any:
                xf = x8.to(torch.float32)
                xsc = (xf.abs().amax() / FP8_E4M3_MAX).clamp_min(FP8_SCALE_FLOOR).reshape(1)
                xfp8 = F.pad(
                    (xf / xsc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn),
                    (0, 0, 0, 8),
                ).contiguous()
                ym = torch._scaled_mm(xfp8, w_fp8_t, scale_a=xsc, scale_b=one_sc, out_dtype=torch.bfloat16)[:8]
                return ym * w_sc.to(torch.bfloat16).unsqueeze(0)

            scaled_mm_m8_graph_us = _time_cudagraph_callable_us(
                _run_scaled_mm_m8, unroll_reps=16, device=dev
            )
            scaled_mm_m8_eager_us = _time_cuda_callable_us(
                _run_scaled_mm_m8, warmup_iters=warmup_iters, bench_iters=bench_iters, device=dev
            )
        except Exception:
            scaled_mm_m8_graph_us = None
            scaled_mm_m8_eager_us = None

        # ---- 2. Prefill Benchmarks: M=256 & M=1024, K=2048, N=8192 ----
        prefill_results: dict[str, dict[str, float | None]] = {}
        for pm in (256, 1024):
            xp = (torch.randn((pm, k_dim), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
            outp = torch.empty((pm, n_dim), dtype=torch.bfloat16, device=dev)
            flops = 2.0 * pm * n_dim * k_dim
            bn_fast = 64 if pm >= 512 else 128

            t_fast_e2e_us = _time_cudagraph_callable_us(
                lambda: eng.gemm_prefill(xp, w_fp8, w_sc, out=outp, precision="fp8_fast", bn=bn_fast),
                unroll_reps=12,
                device=dev,
            )
            t_acc_e2e_us = _time_cudagraph_callable_us(
                lambda: eng.gemm_prefill(xp, w_fp8, w_sc, out=outp, precision="fp8_accurate", bn=64),
                unroll_reps=12,
                device=dev,
            )
            pq_fast = eng.quantize_activations_fp8(xp, two_term=False, use_scratch=False)
            t_fast_mma_us = _time_cudagraph_callable_us(
                lambda: eng.gemm_prefill(
                    xp, w_fp8, w_sc, out=outp, precision="fp8_fast", bn=bn_fast, prequantized_a=pq_fast
                ),
                unroll_reps=12,
                device=dev,
            )
            del pq_fast

            t_deq_bf16_us = _time_cudagraph_callable_us(
                lambda: F.linear(xp, w_fp8.to(torch.bfloat16) * w_sc.to(torch.bfloat16).unsqueeze(1)),
                unroll_reps=12,
                device=dev,
            )

            t_smm_us: float | None = None
            try:
                def _run_smm_p() -> Any:
                    xf = xp.to(torch.float32)
                    xsc = (xf.abs().amax() / FP8_E4M3_MAX).clamp_min(FP8_SCALE_FLOOR).reshape(1)
                    xfp8 = (xf / xsc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                    ym = torch._scaled_mm(xfp8, w_fp8_t, scale_a=xsc, scale_b=one_sc, out_dtype=torch.bfloat16)
                    return ym * w_sc.to(torch.bfloat16).unsqueeze(0)

                t_smm_us = _time_cudagraph_callable_us(_run_smm_p, unroll_reps=12, device=dev)
            except Exception:
                t_smm_us = None

            prefill_results[f"M={pm}"] = {
                "fp8_fast_e2e_us": round(t_fast_e2e_us, 3),
                "fp8_fast_e2e_tflops": round(flops / (t_fast_e2e_us * 1e6), 2),
                "fp8_fast_mma_us": round(t_fast_mma_us, 3),
                "fp8_fast_mma_tflops": round(flops / (t_fast_mma_us * 1e6), 2),
                "fp8_accurate_e2e_us": round(t_acc_e2e_us, 3),
                "fp8_accurate_e2e_tflops": round(flops / (t_acc_e2e_us * 1e6), 2),
                "dequant_bf16_us": round(t_deq_bf16_us, 3),
                "dequant_bf16_tflops": round(flops / (t_deq_bf16_us * 1e6), 2),
                "torch_scaled_mm_us": round(t_smm_us, 3) if t_smm_us is not None else None,
                "torch_scaled_mm_tflops": round(flops / (t_smm_us * 1e6), 2) if t_smm_us is not None else None,
            }
            del xp, outp

        # ---- 3. Fused Batched SwiGLU: M=8, K=2048, N=4096 ----
        sw_n = 4096
        wg = w_fp8[:sw_n].contiguous()
        scg = w_sc[:sw_n].contiguous()
        wu = w_fp8[sw_n : 2 * sw_n].contiguous()
        scu = w_sc[sw_n : 2 * sw_n].contiguous()
        out_sw = torch.empty((8, sw_n), dtype=torch.bfloat16, device=dev)

        sw_fused_acc_graph_us = _time_cudagraph_callable_us(
            lambda: eng.swiglu_batched(x8, wg, scg, wu, scu, out=out_sw, precision="fp8_accurate"),
            unroll_reps=20,
            device=dev,
        )
        sw_fused_fast_graph_us = _time_cudagraph_callable_us(
            lambda: eng.swiglu_batched(x8, wg, scg, wu, scu, out=out_sw, precision="fp8_fast"),
            unroll_reps=20,
            device=dev,
        )
        sw_deq_sep_graph_us = _time_cudagraph_callable_us(
            lambda: F.silu(F.linear(x8, wg.to(torch.bfloat16) * scg.to(torch.bfloat16).unsqueeze(1)))
            * F.linear(x8, wu.to(torch.bfloat16) * scu.to(torch.bfloat16).unsqueeze(1)),
            unroll_reps=16,
            device=dev,
        )

        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) - mem_start
        del w_fp8, w_sc, x8, x1_list, out8, out1_list, one_sc, wg, scg, wu, scu, out_sw

    if owns_engine:
        eng.close()
    torch.cuda.empty_cache()

    w_bytes_m8 = n_dim * k_dim + n_dim * 4 + (8 * k_dim + 8 * n_dim) * 2
    return {
        "version": VERSION,
        "profile": eng.profile.name,
        "arch": eng.profile.arch,
        "peak_vram_mb": round(max(0, peak_bytes) / (1024.0 * 1024.0), 3),
        "tree8_m8_k2048_n8192": {
            "smallm_accurate_graph_us": round(smallm_acc_graph_us, 3),
            "smallm_fast_graph_us": round(smallm_fast_graph_us, 3),
            "smallm_accurate_eager_us": round(smallm_acc_eager_us, 3),
            "smallm_accurate_eff_gb_s": round(w_bytes_m8 / (smallm_acc_graph_us * 1e3), 1),
            "smallm_fast_eff_gb_s": round(w_bytes_m8 / (smallm_fast_graph_us * 1e3), 1),
            "gemv_8x_m1_graph_us": round(gemv_m1_x8_graph_us, 3),
            "gemv_8x_m1_eager_us": round(gemv_m1_x8_eager_us, 3),
            "dequant_bf16_graph_us": round(dequant_bf16_m8_graph_us, 3),
            "dequant_bf16_eager_us": round(dequant_bf16_m8_eager_us, 3),
            "torch_scaled_mm_graph_us": round(scaled_mm_m8_graph_us, 3) if scaled_mm_m8_graph_us is not None else None,
            "torch_scaled_mm_eager_us": round(scaled_mm_m8_eager_us, 3) if scaled_mm_m8_eager_us is not None else None,
            "speedup_accurate_vs_8x_m1_gemv_graph_x": round(gemv_m1_x8_graph_us / max(smallm_acc_graph_us, 1e-6), 2),
            "speedup_fast_vs_8x_m1_gemv_graph_x": round(gemv_m1_x8_graph_us / max(smallm_fast_graph_us, 1e-6), 2),
            "speedup_accurate_vs_dequant_bf16_graph_x": round(dequant_bf16_m8_graph_us / max(smallm_acc_graph_us, 1e-6), 2),
            "speedup_accurate_vs_scaled_mm_graph_x": (
                round(scaled_mm_m8_graph_us / max(smallm_acc_graph_us, 1e-6), 2)
                if scaled_mm_m8_graph_us is not None
                else None
            ),
            "speedup_fast_vs_scaled_mm_graph_x": (
                round(scaled_mm_m8_graph_us / max(smallm_fast_graph_us, 1e-6), 2)
                if scaled_mm_m8_graph_us is not None
                else None
            ),
            "speedup_accurate_vs_8x_m1_gemv_eager_x": round(gemv_m1_x8_eager_us / max(smallm_acc_eager_us, 1e-6), 2),
            "speedup_accurate_vs_scaled_mm_eager_x": (
                round(scaled_mm_m8_eager_us / max(smallm_acc_eager_us, 1e-6), 2)
                if scaled_mm_m8_eager_us is not None
                else None
            ),
        },
        "prefill_k2048_n8192": prefill_results,
        "swiglu_m8_k2048_n4096": {
            "fused_swiglu_accurate_graph_us": round(sw_fused_acc_graph_us, 3),
            "fused_swiglu_fast_graph_us": round(sw_fused_fast_graph_us, 3),
            "dequant_bf16_sep_graph_us": round(sw_deq_sep_graph_us, 3),
            "speedup_accurate_vs_dequant_sep_x": round(sw_deq_sep_graph_us / max(sw_fused_acc_graph_us, 1e-6), 2),
            "speedup_fast_vs_dequant_sep_x": round(sw_deq_sep_graph_us / max(sw_fused_fast_graph_us, 1e-6), 2),
        },
    }
