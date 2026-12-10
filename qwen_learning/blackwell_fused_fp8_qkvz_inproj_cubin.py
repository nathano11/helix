"""Wave 44B: Single-Launch Multi-Output Fused FP8-E4M3fn Backbone Projection `.cubin`
Engine (`sm_120a` RTX 5090 + `sm_121a` DGX Spark, `0 B` Register Spill, ZERO IQ Loss).

Across Qwen4's 40 transformer layers (`30` GatedDeltaNet + `10` Full-Attention), input
projections (`in_proj_qkvz`, `in_proj_ba`, `in_proj_qkv`, `in_proj_z`, `in_proj_b`,
`in_proj_a`, `q_proj`, `k_proj`, `v_proj`) repeatedly read the exact same normalized
activation vector `x` (`K=2048`, `M=1..8`) across `90..150` separate GEMV launches per
decode token plus separate `RMSNorm` and `torch.split().contiguous()` copies.

This module collapses each layer's entire multi-projection fan-out into ONE zero-spill
Blackwell PTX 8.7/8.8 `.cubin` kernel compiled via `ptxas` and dispatched directly over
the CUDA Driver API (`cuModuleLoadDataEx` -> `cuModuleGetFunction` -> `cuLaunchKernel`,
SHA-256 disk cached, zero Triton / NVCC / CuPy runtime dependencies):

  1. `hlx_fp8_multi_proj_gemv_f32` (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8, `0 B` spill):
       - Reads `x[M, K]` (`M=1..8` in 1 `grid.y=1` launch, arbitrary `M >= 1` via
         `grid.y`, `K=2048` or arbitrary `K % 16 == 0`, BF16 or FP32) ONCE per `K=512`
         tile into bank-conflict-free XOR-swizzled SMEM (`16 KiB`, `0`-way bank
         conflicts on both `st.shared.v4.f32` and `ld.shared.v4.f32`).
       - Streams packed multi-segment OCP FP8-E4M3fn weight banks `[N_total, K]` using
         128-bit vectorized `ld.global.v4.u32` (`16` FP8 weights/load) + native
         Blackwell `cvt.rn.f16x2.e4m3x2` + warp-butterfly (`shfl.sync.bfly.b32`) FP32
         reduction + per-row FP32 scales + optional FP32/BF16 bias.
       - Writes directly into up to `4` independent contiguous output buffers
         `[out0, out1, out2, out3]` (e.g. `[qkvz, ba]`, `[qkv, z, b, a]`, `[qg, k, v]`,
         or `[q, g, k, v]`) with ZERO post-GEMV `torch.split().contiguous()` copies!

  2. `hlx_fp8_fused_rmsnorm_multi_proj_f32` (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8,
     `0 B` spill):
       - Single-launch fused Qwen4 zero-centered `(1 + gamma)` (or standard `gamma`)
         exact FP32 RMSNorm (`sqrt.rn.f32` + `div.rn.f32`, `<= 1 ULP`) + Multi-Output
         FP8-E4M3fn GEMV directly into up to `4` contiguous output buffers, eliminating
         the separate RMSNorm launch and intermediate `x_norm` HBM round-trip!

Auto-detects live Blackwell silicon via `torch.cuda.get_device_capability`
(`(12, 1) -> sm_121a` DGX Spark GB10 vs `(12, 0) -> sm_120a` RTX 5090), enforces strict
`0 B` local-memory spill, provides exact FP64 CPU references (`ref_fp8_multi_proj_f64`,
`ref_fp8_fused_rmsnorm_multi_proj_f64`), strictly lazy `torch`/`numpy` imports, strict
LF (`CR=0`), and zero unregistered environment tokens.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import gc
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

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

# Canonical assembler alias across Blackwell cubin modules
BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Section 1: Constants & Silicon Hardware Profiles (Zero Heavy Imports!)
# =============================================================================
VERSION: str = "wave44b-blackwell-fused-fp8-multi-proj-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

# Qwen4 40-layer backbone geometry
QWEN4_HIDDEN_SIZE: int = 2048
QWEN4_NUM_LAYERS: int = 40
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_FULLATTN_LAYERS: int = 10

QWEN4_DELTANET_QKVZ_DIM: int = 8192
QWEN4_DELTANET_BA_DIM: int = 64
QWEN4_DELTANET_TOTAL_DIM: int = QWEN4_DELTANET_QKVZ_DIM + QWEN4_DELTANET_BA_DIM  # 8256

QWEN4_FULLATTN_Q_DIM: int = 4096
QWEN4_FULLATTN_G_DIM: int = 4096
QWEN4_FULLATTN_K_DIM: int = 512
QWEN4_FULLATTN_V_DIM: int = 512
QWEN4_FULLATTN_QG_DIM: int = QWEN4_FULLATTN_Q_DIM + QWEN4_FULLATTN_G_DIM  # 8192
QWEN4_FULLATTN_TOTAL_DIM: int = (
    QWEN4_FULLATTN_Q_DIM
    + QWEN4_FULLATTN_G_DIM
    + QWEN4_FULLATTN_K_DIM
    + QWEN4_FULLATTN_V_DIM
)  # 9216

# Kernel tiling & OCP FP8-E4M3fn constants
MAX_OUTPUT_SEGMENTS: int = 4
TILE_K: int = 512
M_TILE_MAX: int = 8
ROWS_PER_WARP: int = 2
SUPPORTED_WARPS_PER_CTA: tuple[int, ...] = (4, 8)
SMEM_X_BYTES: int = M_TILE_MAX * TILE_K * 4  # 16,384 B (exact 16 KiB, 0 bank conflicts)
FP8_E4M3_MAX: float = 448.0
FP8_SCALE_FLOOR: float = 1e-12
DEFAULT_RMS_EPS: float = 1e-6

# Dtype & kernel flag bitmasks
DTYPE_FP32: int = 0
DTYPE_BF16: int = 1

FLAG_X_BF16: int = 1 << 0
FLAG_OUT_BF16: int = 1 << 1
FLAG_BIAS_BF16: int = 1 << 2
FLAG_HAS_BIAS: int = 1 << 3
FLAG_RMS_ADD_ONE: int = 1 << 4
FLAG_GAMMA_BF16: int = 1 << 5
FLAG_WRITE_XNORM: int = 1 << 6
FLAG_XNORM_OUT_BF16: int = 1 << 7

KERNEL_MULTI_PROJ: str = "hlx_fp8_multi_proj_gemv_f32"
KERNEL_FUSED_RMSNORM_MULTI_PROJ: str = "hlx_fp8_fused_rmsnorm_multi_proj_f32"
MULTI_PROJ_CUBIN_KERNELS: tuple[str, ...] = (
    KERNEL_MULTI_PROJ,
    KERNEL_FUSED_RMSNORM_MULTI_PROJ,
)
_MULTI_PROJ_KERNEL_SET: frozenset[str] = frozenset(MULTI_PROJ_CUBIN_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`) + FP8 LUT Cache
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
    # Round-to-nearest-even at bit 16
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs without overflow corruption
    is_nan = np.isnan(f32)
    rounded = ((u32 + rounding_bias) & np.uint32(0xFFFF0000)).astype(np.uint32)
    if np.any(is_nan):
        rounded = np.where(is_nan, (u32 & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded)
    return rounded.view(np.float32).astype(np.float64)


# =============================================================================
# Section 2: Dual-Silicon Hardware Profiles & Auto-Detection
# =============================================================================
@dataclass(frozen=True)
class FP8MultiProjSiliconProfile:
    """Silicon-specific tuning & test budget profile for fused FP8 multi-projection `.cubin`."""

    name: str
    arch: str
    ptx_version: str
    sm_count: int
    l2_cache_mb: float
    hbm_bandwidth_gb_s: float
    memory_type: str
    warps_per_cta: int
    warps_per_cta_batched: int
    rows_per_warp: int
    use_streaming_load: bool
    target_40l_decode_ms: float
    min_expected_speedup_x: float
    max_test_vram_mb: float
    bench_deltanet_pool: int
    bench_fullattn_pool: int
    prefer_cuda_graph: bool = True
    enforce_zero_spill: bool = True

    @property
    def threads_per_cta(self) -> int:
        return int(self.warps_per_cta * 32)

    @property
    def rows_per_cta(self) -> int:
        return int(self.warps_per_cta * self.rows_per_warp)

    def select_warps_for_m(self, m_tokens: int) -> int:
        """Select optimal zero-spill CTA warp count for single-token vs tree-spec batched decode."""
        return self.warps_per_cta if int(m_tokens) <= 2 else self.warps_per_cta_batched

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["threads_per_cta"] = self.threads_per_cta
        d["rows_per_cta"] = self.rows_per_cta
        return d


PROFILE_RTX5090 = FP8MultiProjSiliconProfile(
    name="rtx5090_sm120a",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    sm_count=170,
    l2_cache_mb=96.0,
    hbm_bandwidth_gb_s=1792.0,
    memory_type="GDDR7",
    warps_per_cta=4,          # M=1..2: 128 threads, 8 rows/CTA -> 1032..1152 CTAs = 6.1..6.8 CTAs/SM!
    warps_per_cta_batched=8,  # M=3..8: 256 threads, 16 rows/CTA -> halves SMEM x / RMSNorm sweeps!
    rows_per_warp=ROWS_PER_WARP,
    use_streaming_load=True,  # Keep streaming FP8 weights from evicting hot x/gamma in 96 MiB L2
    target_40l_decode_ms=0.80,
    min_expected_speedup_x=1.50,
    max_test_vram_mb=512.0,
    bench_deltanet_pool=6,    # 6*16.1 + 3*18.0 = 150.7 MiB FP8 + 168.8 MiB BF16 (> 1.5x 96 MiB L2, < 400 MiB!)
    bench_fullattn_pool=3,
    prefer_cuda_graph=True,
    enforce_zero_spill=True,
)

PROFILE_DGX_SPARK = FP8MultiProjSiliconProfile(
    name="dgx_spark_sm121a",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    sm_count=48,
    l2_cache_mb=24.0,
    hbm_bandwidth_gb_s=273.0,
    memory_type="LPDDR5X",
    warps_per_cta=8,          # 256 threads, 16 rows/CTA -> 516..576 CTAs = 10.8..12.0 CTAs/SM, 2x x reuse!
    warps_per_cta_batched=8,
    rows_per_warp=ROWS_PER_WARP,
    use_streaming_load=True,  # Protect 24 MiB L2 for x/gamma on LPDDR5X unified memory
    target_40l_decode_ms=4.00,
    min_expected_speedup_x=1.25,
    max_test_vram_mb=512.0,
    bench_deltanet_pool=4,    # 4*16.1 + 2*18.0 = 100.5 MiB (> 4x 24 MiB L2 -> genuine cold LPDDR5X!)
    bench_fullattn_pool=2,
    prefer_cuda_graph=True,
    enforce_zero_spill=True,
)

MULTI_PROJ_PROFILES: dict[str, FP8MultiProjSiliconProfile] = {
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


def arch_for_compute_capability(compute_capability: tuple[int, int]) -> str:
    """Map CUDA `(major, minor)` compute capability to its native SM target (`sm_121a` on GB10)."""
    maj, minor = int(compute_capability[0]), int(compute_capability[1])
    if (maj, minor) == (12, 1) or (maj == 12 and minor >= 1):
        return ARCH_DGX_SPARK
    if maj >= 12:
        return ARCH_RTX5090
    if (maj, minor) == (9, 0):
        return "sm_90a"
    if (maj, minor) == (8, 9):
        return "sm_89"
    if (maj, minor) == (8, 6):
        return "sm_86"
    if (maj, minor) == (8, 0):
        return "sm_80"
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
            and int(info.compute_capability_major) > 0
        ):
            return arch_for_compute_capability(
                (int(info.compute_capability_major), int(info.compute_capability_minor))
            )
    except Exception:
        pass
    return None


def select_multi_proj_profile(
    profile_or_arch: str | FP8MultiProjSiliconProfile | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
    device: Any = None,
    executor: DirectCUDADriverExecutor | None = None,
) -> FP8MultiProjSiliconProfile:
    """Resolve `PROFILE_RTX5090` (`sm_120a`) vs `PROFILE_DGX_SPARK` (`sm_121a`).

    When `profile_or_arch` is `None` or `"auto"`, auto-detects via
    `torch.cuda.get_device_capability` (`(12, 1) -> sm_121a`, `(12, 0) -> sm_120a`),
    defaulting cleanly to `PROFILE_RTX5090` on CPU-only hosts without eagerly importing
    `torch`.
    """
    if isinstance(profile_or_arch, FP8MultiProjSiliconProfile):
        return profile_or_arch
    if profile_or_arch is not None:
        key = str(profile_or_arch).strip().lower()
        if key not in ("", "auto", "detect"):
            if key in MULTI_PROJ_PROFILES:
                return MULTI_PROJ_PROFILES[key]
            if "121" in key or "spark" in key or "gb10" in key:
                return PROFILE_DGX_SPARK
            if "120" in key or "5090" in key:
                return PROFILE_RTX5090
            raise ValueError(
                f"Unknown silicon profile/arch {profile_or_arch!r}; expected one of "
                f"{sorted(MULTI_PROJ_PROFILES.keys())} or 'auto'"
            )
    if compute_capability is not None:
        arch = arch_for_compute_capability(compute_capability)
        return PROFILE_DGX_SPARK if arch == ARCH_DGX_SPARK else PROFILE_RTX5090
    detected = detect_blackwell_arch(device=device, executor=executor)
    if detected == ARCH_DGX_SPARK:
        return PROFILE_DGX_SPARK
    return PROFILE_RTX5090


def estimate_40l_multi_proj_roofline(
    *,
    m_tokens: int = 1,
    hidden_size: int = QWEN4_HIDDEN_SIZE,
    deltanet_layers: int = QWEN4_DELTANET_LAYERS,
    fullattn_layers: int = QWEN4_FULLATTN_LAYERS,
    deltanet_total_dim: int = QWEN4_DELTANET_TOTAL_DIM,
    fullattn_total_dim: int = QWEN4_FULLATTN_TOTAL_DIM,
    deltanet_separate_projs: int = 4,
    fullattn_separate_projs: int = 3,
    io_dtype: str = "bf16",
    include_rmsnorm: bool = True,
    profile: FP8MultiProjSiliconProfile | str | None = None,
) -> dict[str, Any]:
    """Analytical HBM bandwidth & launch-count roofline across 40 Qwen4 layers."""
    prof = select_multi_proj_profile(profile)
    m = max(1, int(m_tokens))
    k = max(16, int(hidden_size))
    n_dn = max(0, int(deltanet_layers))
    n_fa = max(0, int(fullattn_layers))
    total_layers = n_dn + n_fa
    io_bpe = 2 if str(io_dtype).strip().lower() in ("bf16", "bfloat16", "fp16") else 4

    # Separate baseline launches (per token):
    # - RMSNorm: 1 launch per layer (writes x_norm to HBM, reads x_raw)
    # - Projections: 4 per DeltaNet (qkv, z, b, a) or 2 (qkvz, ba) + 3 per FullAttn (q, k, v)
    # - Post-split contiguous copies: ~1 per layer for Q/G or QKVZ split
    sep_gemv_launches = n_dn * deltanet_separate_projs + n_fa * fullattn_separate_projs
    sep_rmsnorm_launches = total_layers if include_rmsnorm else 0
    sep_total_launches = sep_gemv_launches + sep_rmsnorm_launches

    fused_launches = total_layers  # EXACTLY 1 launch per layer!

    # Weight bytes across all 40 layers
    fp8_weight_bytes = (n_dn * deltanet_total_dim + n_fa * fullattn_total_dim) * k
    fp8_scale_bytes = (n_dn * deltanet_total_dim + n_fa * fullattn_total_dim) * 4
    bf16_weight_bytes = fp8_weight_bytes * 2

    # Activation x bytes read/written
    x_bytes = m * k * io_bpe
    sep_x_reads = sep_gemv_launches * x_bytes + (2 * total_layers * x_bytes if include_rmsnorm else 0)
    fused_x_reads = total_layers * x_bytes  # 1 read per layer (0 x_norm HBM write!)
    out_bytes = (n_dn * deltanet_total_dim + n_fa * fullattn_total_dim) * m * io_bpe

    fp8_total_bytes = fp8_weight_bytes + fp8_scale_bytes + fused_x_reads + out_bytes
    bf16_total_bytes = bf16_weight_bytes + sep_x_reads + out_bytes
    bw_bytes_per_ms = prof.hbm_bandwidth_gb_s * 1e6  # GB/s -> bytes/ms

    return {
        "profile": prof.name,
        "arch": prof.arch,
        "sm_count": prof.sm_count,
        "hbm_bandwidth_gb_s": prof.hbm_bandwidth_gb_s,
        "m_tokens": m,
        "hidden_size": k,
        "total_layers": total_layers,
        "separate_launches_per_tok": sep_total_launches,
        "fused_launches_per_tok": fused_launches,
        "launch_reduction_x": round(sep_total_launches / max(1, fused_launches), 2),
        "fp8_weight_mb": round(fp8_weight_bytes / (1024.0 * 1024.0), 3),
        "bf16_weight_mb": round(bf16_weight_bytes / (1024.0 * 1024.0), 3),
        "x_activation_traffic_saved_kb": round((sep_x_reads - fused_x_reads) / 1024.0, 3),
        "theoretical_fp8_fused_ms": round(fp8_total_bytes / bw_bytes_per_ms, 4),
        "theoretical_bf16_sep_ms": round(bf16_total_bytes / bw_bytes_per_ms, 4),
        "target_40l_decode_ms": prof.target_40l_decode_ms,
    }


# =============================================================================
# Section 3: Exact OCP FP8-E4M3fn Codec & FP64 Ground-Truth References
# =============================================================================
def quantize_fp8_e4m3fn_per_row_np(
    weight: Any,
    *,
    scale_floor: float = FP8_SCALE_FLOOR,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Quantize a 2D weight `[N, K]` to per-row OCP FP8-E4M3fn uint8 + FP32 row scales.

    Uses exact IEEE round-to-nearest-even (`RNE`) matching Blackwell hardware and
    `BlackwellFP8Linear.from_linear`.
    """
    np = _get_numpy()
    _, mids = _get_fp8_e4m3fn_tables()
    w64 = np.asarray(weight, dtype=np.float64)
    if w64.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape={w64.shape}")
    row_max = np.max(np.abs(w64), axis=1)
    scales_f32 = np.maximum(row_max / float(FP8_E4M3_MAX), float(scale_floor)).astype(np.float32)
    scaled = w64 / scales_f32.astype(np.float64)[:, None]
    scaled = np.clip(scaled, -float(FP8_E4M3_MAX), float(FP8_E4M3_MAX))

    sign = np.where(np.signbit(scaled), np.uint8(0x80), np.uint8(0x00))
    mag = np.abs(scaled)
    idx = np.searchsorted(mids, mag, side="left")
    tie = (idx < 126) & (mag == mids[np.minimum(idx, 125)]) & ((idx & 1) == 1)
    w_u8 = (sign | (idx + tie.astype(np.int64)).astype(np.uint8)).astype(np.uint8)
    return np.ascontiguousarray(w_u8), np.ascontiguousarray(scales_f32)


def dequantize_fp8_e4m3fn_np(
    weight_fp8: Any,
    weight_scale: Any,
) -> "np.ndarray":
    """Bit-exact OCP FP8-E4M3fn -> FP64 dequantization (`w_lut[u8] * scale_f64`)."""
    np = _get_numpy()
    lut, _ = _get_fp8_e4m3fn_tables()
    w_u8 = _to_fp8_uint8_np(weight_fp8)
    sc = np.asarray(weight_scale, dtype=np.float64)
    if w_u8.ndim != 2 or sc.ndim != 1 or w_u8.shape[0] != sc.shape[0]:
        raise ValueError(
            f"Incompatible shapes: weight_fp8={w_u8.shape}, weight_scale={sc.shape}"
        )
    return lut[w_u8] * sc[:, None]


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
    """Convert NumPy array or PyTorch tensor cleanly to FP64."""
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


def _normalize_split_sizes(
    n_total: int,
    split_sizes: Sequence[int] | None,
) -> tuple[int, ...]:
    """Validate and normalize output segment sizes (`1..4` positive segments summing to `N_total`)."""
    n_tot = int(n_total)
    if n_tot <= 0:
        raise ValueError(f"N_total must be positive, got {n_tot}")
    if split_sizes is None:
        return (n_tot,)
    segs = tuple(int(s) for s in split_sizes)
    if not (1 <= len(segs) <= MAX_OUTPUT_SEGMENTS):
        raise ValueError(
            f"Expected 1..{MAX_OUTPUT_SEGMENTS} output segments, got {len(segs)}: {segs}"
        )
    if any(s <= 0 for s in segs):
        raise ValueError(f"All segment sizes must be positive, got {segs}")
    if sum(segs) != n_tot:
        raise ValueError(
            f"Sum of split_sizes {segs} ({sum(segs)}) != N_total ({n_tot})"
        )
    return segs


def _segment_cumulative_ends(segs: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Compute cumulative `[seg_end0, seg_end1, seg_end2, seg_end3]` for PTX descriptor."""
    n_tot = sum(segs)
    ends: list[int] = []
    acc = 0
    for s in segs:
        acc += s
        ends.append(acc)
    while len(ends) < MAX_OUTPUT_SEGMENTS:
        ends.append(n_tot)
    return (ends[0], ends[1], ends[2], ends[3])


def ref_fp8_multi_proj_f64(
    x: Any,
    weight_fp8: Any,
    weight_scale: Any,
    *,
    bias: Any = None,
    split_sizes: Sequence[int] | None = None,
    quantize_x_bf16: bool = False,
    round_output_bf16: bool = False,
) -> "np.ndarray | tuple[np.ndarray, ...]":
    """Exact FP64 ground-truth reference for `hlx_fp8_multi_proj_gemv_f32`.

    Computes `y[m, n] = (sum_k x[m, k] * fp8_lut[w[n, k]]) * scale[n] + bias[n]` in
    exact IEEE-754 float64, then splits along the last dimension if `split_sizes` is
    provided.
    """
    np = _get_numpy()
    x64 = _to_f64_np(x, preserve_bf16_quant=quantize_x_bf16)
    orig_prefix = x64.shape[:-1]
    k_dim = int(x64.shape[-1])
    x2d = x64.reshape(-1, k_dim)
    w_u8 = _to_fp8_uint8_np(weight_fp8)
    sc64 = _to_f64_np(weight_scale)
    if w_u8.ndim != 2 or w_u8.shape[1] != k_dim:
        raise ValueError(f"Weight shape {w_u8.shape} incompatible with K={k_dim}")
    n_total = int(w_u8.shape[0])
    if sc64.shape != (n_total,):
        raise ValueError(f"Scale shape {sc64.shape} != ({n_total},)")

    lut, _ = _get_fp8_e4m3fn_tables()
    w64 = lut[w_u8]  # Exact FP64 OCP E4M3fn values
    y2d = (x2d @ w64.T) * sc64[None, :]
    if bias is not None:
        b64 = _to_f64_np(bias)
        if b64.shape != (n_total,):
            raise ValueError(f"Bias shape {b64.shape} != ({n_total},)")
        y2d = y2d + b64[None, :]
    if round_output_bf16:
        y2d = _round_f64_to_bf16_f64(y2d)

    if split_sizes is None:
        return np.ascontiguousarray(y2d.reshape(*orig_prefix, n_total))

    segs = _normalize_split_sizes(n_total, split_sizes)
    outs: list["np.ndarray"] = []
    off = 0
    for s in segs:
        part = np.ascontiguousarray(y2d[:, off : off + s].reshape(*orig_prefix, s))
        outs.append(part)
        off += s
    return tuple(outs)


def ref_fp8_fused_rmsnorm_multi_proj_f64(
    x_raw: Any,
    gamma: Any,
    weight_fp8: Any,
    weight_scale: Any,
    *,
    eps: float = DEFAULT_RMS_EPS,
    add_one: bool = True,
    bias: Any = None,
    split_sizes: Sequence[int] | None = None,
    quantize_x_bf16: bool = False,
    round_output_bf16: bool = False,
    return_x_norm: bool = False,
) -> Any:
    """Exact FP64 ground-truth reference for `hlx_fp8_fused_rmsnorm_multi_proj_f32`.

    Computes Qwen4 zero-centered `(1 + gamma)` (or standard `gamma`) RMSNorm in exact
    FP64 followed by exact FP64 OCP FP8-E4M3fn multi-output projection.
    """
    np = _get_numpy()
    x64 = _to_f64_np(x_raw, preserve_bf16_quant=quantize_x_bf16)
    g64 = _to_f64_np(gamma)
    orig_prefix = x64.shape[:-1]
    k_dim = int(x64.shape[-1])
    if g64.shape != (k_dim,):
        raise ValueError(f"gamma shape {g64.shape} != ({k_dim},)")
    x2d = x64.reshape(-1, k_dim)
    inv_rms = 1.0 / np.sqrt(np.mean(x2d * x2d, axis=-1, keepdims=True) + float(eps))
    eff_g = (1.0 + g64) if add_one else g64
    x_norm = np.ascontiguousarray((x2d * inv_rms) * eff_g[None, :])
    proj_out = ref_fp8_multi_proj_f64(
        x_norm.reshape(*orig_prefix, k_dim),
        weight_fp8,
        weight_scale,
        bias=bias,
        split_sizes=split_sizes,
        quantize_x_bf16=False,
        round_output_bf16=round_output_bf16,
    )
    if return_x_norm:
        xn_ret = _round_f64_to_bf16_f64(x_norm) if round_output_bf16 else x_norm
        return proj_out, np.ascontiguousarray(xn_ret.reshape(*orig_prefix, k_dim))
    return proj_out


# =============================================================================
# Section 4: Zero-Spill Blackwell PTX 8.7 / 8.8 Code Generation
# =============================================================================
def _emit_fp8_decode_4_to_regs(w_reg: str, f_prefix: str) -> list[str]:
    """Decode 4 packed FP8-E4M3fn weights via native Blackwell `cvt.rn.f16x2.e4m3x2`."""
    return [
        f"    mov.b32 {{%h0, %h1}}, {w_reg};",
        "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
        "    cvt.rn.f16x2.e4m3x2 %r_h23, %h1;",
        "    mov.b32 {%h0, %h1}, %r_h01;",
        f"    cvt.f32.f16 {f_prefix}0, %h0;",
        f"    cvt.f32.f16 {f_prefix}1, %h1;",
        "    mov.b32 {%h0, %h1}, %r_h23;",
        f"    cvt.f32.f16 {f_prefix}2, %h0;",
        f"    cvt.f32.f16 {f_prefix}3, %h1;",
    ]


def _emit_fp8_decode_4_and_fma_m1(
    w_reg: str,
    acc_reg: str,
) -> list[str]:
    """Decode 4 packed FP8-E4M3fn weights via native `cvt.rn.f16x2.e4m3x2` & FMA with `%fx0..3`."""
    return [
        *_emit_fp8_decode_4_to_regs(w_reg, "%fw"),
        f"    fma.rn.f32 {acc_reg}, %fw0, %fx0, {acc_reg};",
        f"    fma.rn.f32 {acc_reg}, %fw1, %fx1, {acc_reg};",
        f"    fma.rn.f32 {acc_reg}, %fw2, %fx2, {acc_reg};",
        f"    fma.rn.f32 {acc_reg}, %fw3, %fx3, {acc_reg};",
    ]


def _emit_fp8_dual_row_branchfree_m(
    w0_reg: str,
    w1_reg: str,
    saddr_reg: str,
    num_tokens: int,
) -> list[str]:
    """Branch-free dual-row decode + SMEM `x` reuse across `num_tokens` (4 or 8) tokens.

    Reads each token's `x` ONCE from SMEM (`ld.shared.v4.f32`) and FMAs against BOTH rows'
    decoded FP8 weights with ZERO inner branches so `ptxas` fully pipelines SMEM loads!
    """
    out = [
        *_emit_fp8_decode_4_to_regs(w0_reg, "%fw"),
        *_emit_fp8_decode_4_to_regs(w1_reg, "%fwb"),
    ]
    for m in range(num_tokens):
        off = m * 2048
        addr_expr = f"[{saddr_reg}]" if off == 0 else f"[{saddr_reg} + {off}]"
        out.extend(
            [
                f"    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, {addr_expr};",
                f"    fma.rn.f32 %fa0_{m}, %fw0, %fx0, %fa0_{m};",
                f"    fma.rn.f32 %fa0_{m}, %fw1, %fx1, %fa0_{m};",
                f"    fma.rn.f32 %fa0_{m}, %fw2, %fx2, %fa0_{m};",
                f"    fma.rn.f32 %fa0_{m}, %fw3, %fx3, %fa0_{m};",
                f"    fma.rn.f32 %fa1_{m}, %fwb0, %fx0, %fa1_{m};",
                f"    fma.rn.f32 %fa1_{m}, %fwb1, %fx1, %fa1_{m};",
                f"    fma.rn.f32 %fa1_{m}, %fwb2, %fx2, %fa1_{m};",
                f"    fma.rn.f32 %fa1_{m}, %fwb3, %fx3, %fa1_{m};",
            ]
        )
    return out


def _emit_warp_bfly_reduce(reg: str) -> list[str]:
    """5-step full-warp butterfly sum reduction (`shfl.sync.bfly.b32`)."""
    lines: list[str] = []
    for delta in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %f_shfl, {reg}, {delta}, 0x1f, 0xffffffff;",
                f"    add.f32 {reg}, {reg}, %f_shfl;",
            ]
        )
    return lines


def _emit_row_epilogue(
    *,
    row_reg: str,
    row_pred: str,
    acc_prefix: str,
    label_prefix: str,
) -> list[str]:
    """Warp-reduce row accumulators, apply scale + optional bias, write to segment buffer `0..3`."""
    lines: list[str] = []
    lines.append(f"    @!{row_pred} bra {label_prefix}_END;")

    # Warp-reduce token 0 unconditionally, then tokens 1..7 if active (uniform across warp!)
    lines.extend(_emit_warp_bfly_reduce(f"{acc_prefix}0"))
    lines.append(f"    @%p_m1_only bra {label_prefix}_STORE;")
    for m in range(1, M_TILE_MAX):
        lines.append(f"    @!%p_m{m} bra {label_prefix}_STORE;")
        lines.extend(_emit_warp_bfly_reduce(f"{acc_prefix}{m}"))

    lines.extend(
        [
            f"{label_prefix}_STORE:",
            f"    @!%p_l0 bra {label_prefix}_END;",
            # Load per-row FP32 scale
            f"    mul.wide.u32 %rd_t0, {row_reg}, 4;",
            "    add.u64 %rd_t1, %rd_scale, %rd_t0;",
            "    ld.global.f32 %f_rscale, [%rd_t1];",
            # Load optional per-row bias (FP32 or BF16)
            f"    mov.f32 %f_rbias, {_f32_hex(0.0)};",
            f"    @!%p_has_bias bra {label_prefix}_NO_BIAS;",
            f"    @%p_bias_bf16 bra {label_prefix}_BIAS_BF16;",
            "    add.u64 %rd_t1, %rd_bias, %rd_t0;",
            "    ld.global.f32 %f_rbias, [%rd_t1];",
            f"    bra {label_prefix}_NO_BIAS;",
            f"{label_prefix}_BIAS_BF16:",
            f"    mul.wide.u32 %rd_t2, {row_reg}, 2;",
            "    add.u64 %rd_t1, %rd_bias, %rd_t2;",
            "    ld.global.u16 %r_t0, [%rd_t1];",
            "    shl.b32 %r_t0, %r_t0, 16;",
            "    mov.b32 %f_rbias, %r_t0;",
            f"{label_prefix}_NO_BIAS:",
            # Resolve target segment buffer [0..3], local_col, and segment row stride!
            f"    setp.lt.u32 %p0, {row_reg}, %r_seg0;",
            f"    @%p0 bra {label_prefix}_SEG0;",
            f"    setp.lt.u32 %p0, {row_reg}, %r_seg1;",
            f"    @%p0 bra {label_prefix}_SEG1;",
            f"    setp.lt.u32 %p0, {row_reg}, %r_seg2;",
            f"    @%p0 bra {label_prefix}_SEG2;",
            # Segment 3
            "    mov.u64 %rd_obuf, %rd_out3;",
            f"    sub.u32 %r_lcol, {row_reg}, %r_seg2;",
            "    sub.u32 %r_ostride, %r_seg3, %r_seg2;",
            f"    bra {label_prefix}_SEG_DONE;",
            f"{label_prefix}_SEG0:",
            "    mov.u64 %rd_obuf, %rd_out0;",
            f"    mov.u32 %r_lcol, {row_reg};",
            "    mov.u32 %r_ostride, %r_seg0;",
            f"    bra {label_prefix}_SEG_DONE;",
            f"{label_prefix}_SEG1:",
            "    mov.u64 %rd_obuf, %rd_out1;",
            f"    sub.u32 %r_lcol, {row_reg}, %r_seg0;",
            "    sub.u32 %r_ostride, %r_seg1, %r_seg0;",
            f"    bra {label_prefix}_SEG_DONE;",
            f"{label_prefix}_SEG2:",
            "    mov.u64 %rd_obuf, %rd_out2;",
            f"    sub.u32 %r_lcol, {row_reg}, %r_seg1;",
            "    sub.u32 %r_ostride, %r_seg2, %r_seg1;",
            f"{label_prefix}_SEG_DONE:",
            # Guard null destination pointer (defensive)
            "    setp.eq.u64 %p0, %rd_obuf, 0;",
            f"    @%p0 bra {label_prefix}_END;",
            # Compute base address for token m_base at local_col:
            # idx0 = m_base * ostride + lcol; step = ostride
            "    mul.wide.u32 %rd_t0, %r_mbase, %r_ostride;",
            "    cvt.u64.u32 %rd_t1, %r_lcol;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    cvt.u64.u32 %rd_ostep, %r_ostride;",
            f"    @%p_out_bf16 bra {label_prefix}_OUT_BF16;",
            # FP32 output path (element stride = 4 bytes)
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    shl.b64 %rd_ostep, %rd_ostep, 2;",
            "    add.u64 %rd_obuf, %rd_obuf, %rd_t0;",
        ]
    )
    for m in range(M_TILE_MAX):
        if m > 0:
            lines.append(f"    @!%p_m{m} bra {label_prefix}_END;")
        lines.extend(
            [
                f"    fma.rn.f32 %f_val, {acc_prefix}{m}, %f_rscale, %f_rbias;",
                "    st.global.f32 [%rd_obuf], %f_val;",
            ]
        )
        if m + 1 < M_TILE_MAX:
            lines.append("    add.u64 %rd_obuf, %rd_obuf, %rd_ostep;")
    lines.append(f"    bra {label_prefix}_END;")

    # BF16 output path (element stride = 2 bytes)
    lines.extend(
        [
            f"{label_prefix}_OUT_BF16:",
            "    shl.b64 %rd_t0, %rd_t0, 1;",
            "    shl.b64 %rd_ostep, %rd_ostep, 1;",
            "    add.u64 %rd_obuf, %rd_obuf, %rd_t0;",
        ]
    )
    for m in range(M_TILE_MAX):
        if m > 0:
            lines.append(f"    @!%p_m{m} bra {label_prefix}_END;")
        lines.extend(
            [
                f"    fma.rn.f32 %f_val, {acc_prefix}{m}, %f_rscale, %f_rbias;",
                "    cvt.rn.bf16.f32 %h0, %f_val;",
                "    st.global.b16 [%rd_obuf], %h0;",
            ]
        )
        if m + 1 < M_TILE_MAX:
            lines.append("    add.u64 %rd_obuf, %rd_obuf, %rd_ostep;")

    lines.append(f"{label_prefix}_END:")
    return lines


def _emit_core_multi_proj_ptx(
    *,
    kernel_name: str,
    fused_rmsnorm: bool,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    warps_per_cta: int = 4,
    use_streaming_load: bool = True,
) -> str:
    """Emit zero-spill Blackwell PTX 8.7/8.8 for Kernel 1 or Kernel 2."""
    if arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    if warps_per_cta not in SUPPORTED_WARPS_PER_CTA:
        raise ValueError(
            f"warps_per_cta must be in {SUPPORTED_WARPS_PER_CTA}, got {warps_per_cta}"
        )
    ptx_ver = ptx_version or select_ptx_version_for_arch(arch)
    threads = int(warps_per_cta * 32)
    rows_per_cta = int(warps_per_cta * ROWS_PER_WARP)
    w_ld_op = "ld.global.cs.v4.u32" if use_streaming_load else "ld.global.v4.u32"

    # Parameter list
    if fused_rmsnorm:
        param_lines = [
            "    .param .u64 p_x,",
            "    .param .u64 p_gamma,",
            "    .param .u64 p_xnorm_out,",
            "    .param .u64 p_w,",
            "    .param .u64 p_scale,",
            "    .param .u64 p_bias,",
            "    .param .u64 p_out0,",
            "    .param .u64 p_out1,",
            "    .param .u64 p_out2,",
            "    .param .u64 p_out3,",
            "    .param .u32 p_M,",
            "    .param .u32 p_K,",
            "    .param .u32 p_N,",
            "    .param .u32 p_seg0,",
            "    .param .u32 p_seg1,",
            "    .param .u32 p_seg2,",
            "    .param .u32 p_seg3,",
            "    .param .f32 p_eps,",
            "    .param .u32 p_flags",
        ]
    else:
        param_lines = [
            "    .param .u64 p_x,",
            "    .param .u64 p_w,",
            "    .param .u64 p_scale,",
            "    .param .u64 p_bias,",
            "    .param .u64 p_out0,",
            "    .param .u64 p_out1,",
            "    .param .u64 p_out2,",
            "    .param .u64 p_out3,",
            "    .param .u32 p_M,",
            "    .param .u32 p_K,",
            "    .param .u32 p_N,",
            "    .param .u32 p_seg0,",
            "    .param .u32 p_seg1,",
            "    .param .u32 p_seg2,",
            "    .param .u32 p_seg3,",
            "    .param .u32 p_flags",
        ]

    lines: list[str] = [
        f".version {ptx_ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        f".visible .entry {kernel_name}(",
        *param_lines,
        ")",
        f".maxntid {threads}, 1, 1",
        "{",
        # Shared memory: 16 KiB XOR-swizzled x tile (0-way bank conflicts for v4.f32!)
        f"    .shared .align 16 .b8 smem_x[{SMEM_X_BYTES}];",
    ]
    if fused_rmsnorm:
        lines.extend(
            [
                f"    .shared .align 16 .f32 smem_sq[{warps_per_cta}];",
                f"    .shared .align 16 .f32 smem_invrms[{M_TILE_MAX}];",
            ]
        )

    # Register declarations (strictly lean -> ~52 regs/thread, 0 B spill!)
    lines.extend(
        [
            "    .reg .pred %p<24>;",
            "    .reg .pred %p_x_bf16, %p_out_bf16, %p_bias_bf16, %p_has_bias;",
            "    .reg .pred %p_r0, %p_r1, %p_l0, %p_m1_only, %p_k_ok;",
            "    .reg .pred %p_m1, %p_m2, %p_m3, %p_m4, %p_m5, %p_m6, %p_m7;",
            "    .reg .b16 %h0, %h1;",
            "    .reg .u32 %r_tid, %r_warp, %r_lane, %r_ctax, %r_ctay;",
            "    .reg .u32 %r_M, %r_K, %r_N, %r_flags;",
            "    .reg .u32 %r_seg0, %r_seg1, %r_seg2, %r_seg3;",
            "    .reg .u32 %r_mbase, %r_mrem, %r_row0, %r_row1;",
            "    .reg .u32 %r_kcur, %r_koff_st, %r_klane, %r_m, %r_mstep;",
            "    .reg .u32 %r_sbase, %r_s_st_base, %r_s_st, %r_s_st_step;",
            "    .reg .u32 %r_s0, %r_s1, %r_s2, %r_s3;",
            "    .reg .u32 %r_rw0, %r_rw1, %r_rw2, %r_rw3;",
            "    .reg .u32 %r_rw4, %r_rw5, %r_rw6, %r_rw7;",
            "    .reg .b32 %r_h01, %r_h23, %r_b0, %r_b1;",
            "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_lcol, %r_ostride;",
            "    .reg .u64 %rd_x, %rd_w, %rd_scale, %rd_bias;",
            "    .reg .u64 %rd_out0, %rd_out1, %rd_out2, %rd_out3;",
            "    .reg .u64 %rd_w0, %rd_w1, %rd_wcur0, %rd_wcur1;",
            "    .reg .u64 %rd_xbase, %rd_xptr, %rd_xrow_bytes, %rd_xstep;",
            "    .reg .u64 %rd_obuf, %rd_ostep, %rd_t0, %rd_t1, %rd_t2;",
            "    .reg .f32 %fx0, %fx1, %fx2, %fx3;",
            "    .reg .f32 %fw0, %fw1, %fw2, %fw3;",
            "    .reg .f32 %fwb0, %fwb1, %fwb2, %fwb3;",
            "    .reg .f32 %fa0_0, %fa0_1, %fa0_2, %fa0_3, %fa0_4, %fa0_5, %fa0_6, %fa0_7;",
            "    .reg .f32 %fa1_0, %fa1_1, %fa1_2, %fa1_3, %fa1_4, %fa1_5, %fa1_6, %fa1_7;",
            "    .reg .f32 %f_shfl, %f_rscale, %f_rbias, %f_val;",
        ]
    )
    if fused_rmsnorm:
        lines.extend(
            [
                "    .reg .pred %p_add_one, %p_gamma_bf16, %p_write_xn, %p_xn_bf16;",
                "    .reg .u64 %rd_gamma, %rd_xn_out, %rd_xnbase, %rd_xnptr, %rd_xnstep;",
                "    .reg .u32 %r_kscan, %r_sqbase, %r_irbase, %r_sq_off, %r_ir_off;",
                "    .reg .f32 %f_eps, %fg0, %fg1, %fg2, %fg3, %f_inv, %f_tmp;",
            ]
        )

    # Load parameters needed during setup & K-loop (defer epilogue-only params to L_EPILOGUE to save 16+ regs!)
    lines.extend(
        [
            "",
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_w, [p_w];",
            "    ld.param.u32 %r_M, [p_M];",
            "    ld.param.u32 %r_K, [p_K];",
            "    ld.param.u32 %r_N, [p_N];",
            "    ld.param.u32 %r_flags, [p_flags];",
        ]
    )
    if fused_rmsnorm:
        lines.extend(
            [
                "    ld.param.u64 %rd_gamma, [p_gamma];",
                "    ld.param.u64 %rd_xn_out, [p_xnorm_out];",
                "    ld.param.f32 %f_eps, [p_eps];",
            ]
        )

    # Decode flags needed before epilogue into predicates
    lines.extend(
        [
            f"    and.b32 %r_t0, %r_flags, {FLAG_X_BF16};",
            "    setp.ne.u32 %p_x_bf16, %r_t0, 0;",
        ]
    )
    if fused_rmsnorm:
        lines.extend(
            [
                f"    and.b32 %r_t0, %r_flags, {FLAG_RMS_ADD_ONE};",
                "    setp.ne.u32 %p_add_one, %r_t0, 0;",
                f"    and.b32 %r_t0, %r_flags, {FLAG_GAMMA_BF16};",
                "    setp.ne.u32 %p_gamma_bf16, %r_t0, 0;",
                f"    and.b32 %r_t0, %r_flags, {FLAG_XNORM_OUT_BF16};",
                "    setp.ne.u32 %p_xn_bf16, %r_t0, 0;",
                f"    and.b32 %r_t0, %r_flags, {FLAG_WRITE_XNORM};",
                "    setp.ne.u32 %p0, %r_t0, 0;",
                "    setp.ne.u64 %p1, %rd_xn_out, 0;",
                "    and.pred %p_write_xn, %p0, %p1;",
            ]
        )

    # Thread / CTA / token-tile geometry
    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctax, %ctaid.x;",
            "    mov.u32 %r_ctay, %ctaid.y;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    setp.eq.u32 %p_l0, %r_lane, 0;",
            "",
            # Token tile m_base = ctaid.y * 8, m_rem = min(8, M - m_base)
            "    shl.b32 %r_mbase, %r_ctay, 3;",
            "    setp.ge.u32 %p0, %r_mbase, %r_M;",
            "    @%p0 bra L_EXIT;",
            "    sub.u32 %r_mrem, %r_M, %r_mbase;",
            f"    min.u32 %r_mrem, %r_mrem, {M_TILE_MAX};",
            "    setp.eq.u32 %p_m1_only, %r_mrem, 1;",
        ]
    )
    for m in range(1, M_TILE_MAX):
        lines.append(f"    setp.gt.u32 %p_m{m}, %r_mrem, {m};")

    if fused_rmsnorm:
        lines.extend(
            [
                "    setp.eq.u32 %p0, %r_ctax, 0;",
                "    and.pred %p_write_xn, %p_write_xn, %p0;",
            ]
        )

    # Output row indices for this warp (2 rows/warp)
    lines.extend(
        [
            "",
            f"    mul.lo.u32 %r_t0, %r_ctax, {rows_per_cta};",
            "    shl.b32 %r_t1, %r_warp, 1;",
            "    add.u32 %r_row0, %r_t0, %r_t1;",
            "    add.u32 %r_row1, %r_row0, 1;",
            "    setp.lt.u32 %p_r0, %r_row0, %r_N;",
            "    setp.lt.u32 %p_r1, %r_row1, %r_N;",
            # Weight row base pointers (1 byte per FP8 weight!)
            "    mul.wide.u32 %rd_t0, %r_row0, %r_K;",
            "    add.u64 %rd_w0, %rd_w, %rd_t0;",
            "    cvt.u64.u32 %rd_t1, %r_K;",
            "    add.u64 %rd_w1, %rd_w0, %rd_t1;",
            # x row stride in bytes (K * 4 if FP32, K * 2 if BF16)
            "    cvt.u64.u32 %rd_xrow_bytes, %r_K;",
            "    @!%p_x_bf16 shl.b64 %rd_xrow_bytes, %rd_xrow_bytes, 2;",
            "    @%p_x_bf16 shl.b64 %rd_xrow_bytes, %rd_xrow_bytes, 1;",
            "    cvt.u64.u32 %rd_t0, %r_mbase;",
            "    mul.lo.u64 %rd_t0, %rd_t0, %rd_xrow_bytes;",
            "    add.u64 %rd_xbase, %rd_x, %rd_t0;",
            "",
            # Precompute 0-bank-conflict XOR-swizzled SMEM addresses!
            "    mov.u32 %r_sbase, smem_x;",
            # Read addresses %r_s0..%r_s3 for warp lane %r_lane & chunk c=0..3:
            # byte_off = (c * 512) + ((lane ^ (c * 2)) * 16)
            "    shl.b32 %r_t0, %r_lane, 4;",
            "    add.u32 %r_s0, %r_sbase, %r_t0;",
            "    xor.b32 %r_t0, %r_lane, 2;",
            "    shl.b32 %r_t0, %r_t0, 4;",
            "    add.u32 %r_t0, %r_t0, 512;",
            "    add.u32 %r_s1, %r_sbase, %r_t0;",
            "    xor.b32 %r_t0, %r_lane, 4;",
            "    shl.b32 %r_t0, %r_t0, 4;",
            "    add.u32 %r_t0, %r_t0, 1024;",
            "    add.u32 %r_s2, %r_sbase, %r_t0;",
            "    xor.b32 %r_t0, %r_lane, 6;",
            "    shl.b32 %r_t0, %r_t0, 4;",
            "    add.u32 %r_t0, %r_t0, 1536;",
            "    add.u32 %r_s3, %r_sbase, %r_t0;",
            "",
            # Cooperative SMEM write mapping for tid_128 = tid & 127:
            # k_off_st = tid_128 * 4, slot_lane = tid_128 >> 2, slot_chunk = tid_128 & 3
            "    and.b32 %r_t0, %r_tid, 127;",
            "    shl.b32 %r_koff_st, %r_t0, 2;",
            "    shr.u32 %r_t1, %r_t0, 2;",
            "    and.b32 %r_t2, %r_t0, 3;",
            "    shl.b32 %r_t0, %r_t2, 1;",
            "    xor.b32 %r_t1, %r_t1, %r_t0;",
            "    shl.b32 %r_t2, %r_t2, 9;",
            "    shl.b32 %r_t1, %r_t1, 4;",
            "    add.u32 %r_t1, %r_t1, %r_t2;",
            "    add.u32 %r_s_st_base, %r_sbase, %r_t1;",
        ]
    )

    # For warps_per_cta == 8 (256 threads): half 0 loads m=0,2,4,6; half 1 loads m=1,3,5,7!
    if warps_per_cta == 8:
        lines.extend(
            [
                "    shr.u32 %r_t0, %r_tid, 7;",  # 0 or 1
                "    mov.u32 %r_mstep, 2;",
                "    mov.u32 %r_s_st_step, 4096;",
                "    shl.b64 %rd_xstep, %rd_xrow_bytes, 1;",
                "    shl.b32 %r_t1, %r_t0, 11;",  # 0 or 2048
                "    add.u32 %r_s_st_base, %r_s_st_base, %r_t1;",
            ]
        )
    else:
        lines.extend(
            [
                "    mov.u32 %r_mstep, 1;",
                "    mov.u32 %r_s_st_step, 2048;",
                "    mov.u64 %rd_xstep, %rd_xrow_bytes;",
            ]
        )

    # =========================================================================
    # Kernel 2 Pass 1: Fast Exact FP32 RMSNorm inv_rms[0..m_rem-1]
    #   - M == 1: All warps cooperate across K -> 1 warp reduce -> thread 0 sqrt/div
    #   - M >= 2: Warp-per-token parallel RMSNorm -> 1 bar.sync, 0 smem_sq traffic!
    # =========================================================================
    if fused_rmsnorm:
        lines.extend(
            [
                "",
                "    // === Pass 1: Fast Exact FP32 RMSNorm inv_rms[0..m_rem-1] ===",
                "    mov.u32 %r_sqbase, smem_sq;",
                "    mov.u32 %r_irbase, smem_invrms;",
                "    @!%p_m1_only bra L_RMS_MULTI_M;",
                "",
                "    // --- M == 1 Cooperative All-Warp Sum-of-Squares ---",
                f"    mov.f32 %fa0_0, {_f32_hex(0.0)};",
                "    shl.b32 %r_kscan, %r_tid, 2;",
                "L_RMS1_LOOP:",
                "    setp.ge.u32 %p0, %r_kscan, %r_K;",
                "    @%p0 bra L_RMS1_REDUCE;",
                "    cvt.u64.u32 %rd_t0, %r_kscan;",
                "    @!%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 2;",
                "    @%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 1;",
                "    add.u64 %rd_xptr, %rd_xbase, %rd_t0;",
                "    @%p_x_bf16 bra L_RMS1_BF16;",
                "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xptr];",
                "    bra L_RMS1_ACC;",
                "L_RMS1_BF16:",
                "    ld.global.v2.u32 {%r_b0, %r_b1}, [%rd_xptr];",
                "    shl.b32 %r_t0, %r_b0, 16;",
                "    mov.b32 %fx0, %r_t0;",
                "    and.b32 %r_t1, %r_b0, 0xFFFF0000;",
                "    mov.b32 %fx1, %r_t1;",
                "    shl.b32 %r_t0, %r_b1, 16;",
                "    mov.b32 %fx2, %r_t0;",
                "    and.b32 %r_t1, %r_b1, 0xFFFF0000;",
                "    mov.b32 %fx3, %r_t1;",
                "L_RMS1_ACC:",
                "    fma.rn.f32 %fa0_0, %fx0, %fx0, %fa0_0;",
                "    fma.rn.f32 %fa0_0, %fx1, %fx1, %fa0_0;",
                "    fma.rn.f32 %fa0_0, %fx2, %fx2, %fa0_0;",
                "    fma.rn.f32 %fa0_0, %fx3, %fx3, %fa0_0;",
                f"    add.u32 %r_kscan, %r_kscan, {threads * 4};",
                "    bra L_RMS1_LOOP;",
                "L_RMS1_REDUCE:",
            ]
        )
        lines.extend(_emit_warp_bfly_reduce("%fa0_0"))
        lines.extend(
            [
                "    @!%p_l0 bra L_RMS1_BAR;",
                "    shl.b32 %r_t0, %r_warp, 2;",
                "    add.u32 %r_sq_off, %r_sqbase, %r_t0;",
                "    st.shared.f32 [%r_sq_off], %fa0_0;",
                "L_RMS1_BAR:",
                "    bar.sync 0;",
                "    setp.eq.u32 %p0, %r_tid, 0;",
                "    @!%p0 bra L_RMS_DONE;",
                f"    mov.f32 %f_val, {_f32_hex(0.0)};",
            ]
        )
        for w_i in range(warps_per_cta):
            off_b = w_i * 4
            expr = "[%r_sqbase]" if off_b == 0 else f"[%r_sqbase + {off_b}]"
            lines.extend(
                [
                    f"    ld.shared.f32 %f_tmp, {expr};",
                    "    add.f32 %f_val, %f_val, %f_tmp;",
                ]
            )
        lines.extend(
            [
                "    cvt.rn.f32.u32 %f_tmp, %r_K;",
                "    div.rn.f32 %f_val, %f_val, %f_tmp;",
                "    add.f32 %f_val, %f_val, %f_eps;",
                "    sqrt.rn.f32 %f_val, %f_val;",
                f"    div.rn.f32 %f_inv, {_f32_hex(1.0)}, %f_val;",
                "    st.shared.f32 [%r_irbase], %f_inv;",
                "    bra L_RMS_DONE;",
                "",
                "    // --- M >= 2 Warp-Per-Token Parallel RMSNorm (Zero Cross-Warp Reduction!) ---",
                "L_RMS_MULTI_M:",
                "    mov.u32 %r_m, %r_warp;",
                "L_RMSM_TOK_LOOP:",
                "    setp.ge.u32 %p0, %r_m, %r_mrem;",
                "    @%p0 bra L_RMS_DONE;",
                f"    mov.f32 %fa0_0, {_f32_hex(0.0)};",
                "    cvt.u64.u32 %rd_t0, %r_m;",
                "    mul.lo.u64 %rd_t0, %rd_t0, %rd_xrow_bytes;",
                "    add.u64 %rd_t1, %rd_xbase, %rd_t0;",
                "    shl.b32 %r_kscan, %r_lane, 2;",
                "L_RMSM_K_LOOP:",
                "    setp.ge.u32 %p0, %r_kscan, %r_K;",
                "    @%p0 bra L_RMSM_REDUCE;",
                "    cvt.u64.u32 %rd_t0, %r_kscan;",
                "    @!%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 2;",
                "    @%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 1;",
                "    add.u64 %rd_xptr, %rd_t1, %rd_t0;",
                "    @%p_x_bf16 bra L_RMSM_BF16;",
                "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xptr];",
                "    bra L_RMSM_ACC;",
                "L_RMSM_BF16:",
                "    ld.global.v2.u32 {%r_b0, %r_b1}, [%rd_xptr];",
                "    shl.b32 %r_t0, %r_b0, 16;",
                "    mov.b32 %fx0, %r_t0;",
                "    and.b32 %r_t1, %r_b0, 0xFFFF0000;",
                "    mov.b32 %fx1, %r_t1;",
                "    shl.b32 %r_t0, %r_b1, 16;",
                "    mov.b32 %fx2, %r_t0;",
                "    and.b32 %r_t1, %r_b1, 0xFFFF0000;",
                "    mov.b32 %fx3, %r_t1;",
                "L_RMSM_ACC:",
                "    fma.rn.f32 %fa0_0, %fx0, %fx0, %fa0_0;",
                "    fma.rn.f32 %fa0_0, %fx1, %fx1, %fa0_0;",
                "    fma.rn.f32 %fa0_0, %fx2, %fx2, %fa0_0;",
                "    fma.rn.f32 %fa0_0, %fx3, %fx3, %fa0_0;",
                "    add.u32 %r_kscan, %r_kscan, 128;",
                "    bra L_RMSM_K_LOOP;",
                "L_RMSM_REDUCE:",
            ]
        )
        lines.extend(_emit_warp_bfly_reduce("%fa0_0"))
        lines.extend(
            [
                "    @!%p_l0 bra L_RMSM_NEXT_TOK;",
                "    cvt.rn.f32.u32 %f_tmp, %r_K;",
                "    div.rn.f32 %f_val, %fa0_0, %f_tmp;",
                "    add.f32 %f_val, %f_val, %f_eps;",
                "    sqrt.rn.f32 %f_val, %f_val;",
                f"    div.rn.f32 %f_inv, {_f32_hex(1.0)}, %f_val;",
                "    shl.b32 %r_t0, %r_m, 2;",
                "    add.u32 %r_ir_off, %r_irbase, %r_t0;",
                "    st.shared.f32 [%r_ir_off], %f_inv;",
                "L_RMSM_NEXT_TOK:",
                f"    add.u32 %r_m, %r_m, {warps_per_cta};",
                "    bra L_RMSM_TOK_LOOP;",
                "",
                "L_RMS_DONE:",
                "    bar.sync 0;",
            ]
        )
        # Setup optional x_norm_out row base & stride
        lines.extend(
            [
                "    cvt.u64.u32 %rd_xnstep, %r_K;",
                "    @!%p_xn_bf16 shl.b64 %rd_xnstep, %rd_xnstep, 2;",
                "    @%p_xn_bf16 shl.b64 %rd_xnstep, %rd_xnstep, 1;",
                "    cvt.u64.u32 %rd_t0, %r_mbase;",
                "    mul.lo.u64 %rd_t0, %rd_t0, %rd_xnstep;",
                "    add.u64 %rd_xnbase, %rd_xn_out, %rd_t0;",
            ]
        )
        if warps_per_cta == 8:
            lines.append("    shl.b64 %rd_xnstep, %rd_xnstep, 1;")

    # =========================================================================
    # Zero FP32 GEMV accumulators for both rows x up to 8 tokens
    # =========================================================================
    lines.append("")
    for m in range(M_TILE_MAX):
        lines.append(f"    mov.f32 %fa0_{m}, {_f32_hex(0.0)};")
        lines.append(f"    mov.f32 %fa1_{m}, {_f32_hex(0.0)};")

    # =========================================================================
    # Main K-Tile Loop (`TILE_K = 512`, 100% 128-bit `v4.u32` even on partial K%512!)
    # =========================================================================
    lines.extend(
        [
            "",
            "    mov.u32 %r_kcur, 0;",
            "L_K_LOOP:",
            "    setp.ge.u32 %p0, %r_kcur, %r_K;",
            "    @%p0 bra L_EPILOGUE;",
            "",
            "    // --- Cooperative Load of x[m_base..m_base+m_rem-1, k_cur..k_cur+511] into SMEM ---",
            "    add.u32 %r_t0, %r_kcur, %r_koff_st;",
            "    setp.lt.u32 %p0, %r_t0, %r_K;",
            "    @!%p0 bra L_AFTER_XLOAD;",
        ]
    )

    if fused_rmsnorm:
        # Load gamma[k_global..k_global+3] ONCE across all M tokens!
        lines.extend(
            [
                "    cvt.u64.u32 %rd_t0, %r_t0;",
                "    @%p_gamma_bf16 bra L_G_BF16;",
                "    shl.b64 %rd_t0, %rd_t0, 2;",
                "    add.u64 %rd_t1, %rd_gamma, %rd_t0;",
                "    ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd_t1];",
                "    bra L_G_ADD1;",
                "L_G_BF16:",
                "    shl.b64 %rd_t0, %rd_t0, 1;",
                "    add.u64 %rd_t1, %rd_gamma, %rd_t0;",
                "    ld.global.v2.u32 {%r_b0, %r_b1}, [%rd_t1];",
                "    shl.b32 %r_t1, %r_b0, 16;",
                "    mov.b32 %fg0, %r_t1;",
                "    and.b32 %r_t2, %r_b0, 0xFFFF0000;",
                "    mov.b32 %fg1, %r_t2;",
                "    shl.b32 %r_t1, %r_b1, 16;",
                "    mov.b32 %fg2, %r_t1;",
                "    and.b32 %r_t2, %r_b1, 0xFFFF0000;",
                "    mov.b32 %fg3, %r_t2;",
                "L_G_ADD1:",
                f"    @%p_add_one add.f32 %fg0, %fg0, {_f32_hex(1.0)};",
                f"    @%p_add_one add.f32 %fg1, %fg1, {_f32_hex(1.0)};",
                f"    @%p_add_one add.f32 %fg2, %fg2, {_f32_hex(1.0)};",
                f"    @%p_add_one add.f32 %fg3, %fg3, {_f32_hex(1.0)};",
            ]
        )

    # Starting m & pointer for this thread's cooperative load
    if warps_per_cta == 8:
        lines.extend(
            [
                "    shr.u32 %r_m, %r_tid, 7;",  # 0 or 1
                "    cvt.u64.u32 %rd_t0, %r_t0;",
                "    @!%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 2;",
                "    @%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 1;",
                "    add.u64 %rd_xptr, %rd_xbase, %rd_t0;",
                "    setp.ne.u32 %p1, %r_m, 0;",
                "    @%p1 add.u64 %rd_xptr, %rd_xptr, %rd_xrow_bytes;",
                "    mov.u32 %r_s_st, %r_s_st_base;",
            ]
        )
        if fused_rmsnorm:
            lines.extend(
                [
                    "    cvt.u64.u32 %rd_t1, %r_t0;",
                    "    @!%p_xn_bf16 shl.b64 %rd_t1, %rd_t1, 2;",
                    "    @%p_xn_bf16 shl.b64 %rd_t1, %rd_t1, 1;",
                    "    add.u64 %rd_xnptr, %rd_xnbase, %rd_t1;",
                    "    shr.u64 %rd_t2, %rd_xnstep, 1;",
                    "    @%p1 add.u64 %rd_xnptr, %rd_xnptr, %rd_t2;",
                ]
            )
    else:
        lines.extend(
            [
                "    mov.u32 %r_m, 0;",
                "    cvt.u64.u32 %rd_t0, %r_t0;",
                "    @!%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 2;",
                "    @%p_x_bf16 shl.b64 %rd_t0, %rd_t0, 1;",
                "    add.u64 %rd_xptr, %rd_xbase, %rd_t0;",
                "    mov.u32 %r_s_st, %r_s_st_base;",
            ]
        )
        if fused_rmsnorm:
            lines.extend(
                [
                    "    cvt.u64.u32 %rd_t1, %r_t0;",
                    "    @!%p_xn_bf16 shl.b64 %rd_t1, %rd_t1, 2;",
                    "    @%p_xn_bf16 shl.b64 %rd_t1, %rd_t1, 1;",
                    "    add.u64 %rd_xnptr, %rd_xnbase, %rd_t1;",
                ]
            )

    lines.extend(
        [
            "L_XLOAD_M_LOOP:",
            "    setp.ge.u32 %p1, %r_m, %r_mrem;",
            "    @%p1 bra L_AFTER_XLOAD;",
            "    @%p_x_bf16 bra L_XLOAD_BF16;",
            "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xptr];",
            "    bra L_XLOAD_STORE;",
            "L_XLOAD_BF16:",
            "    ld.global.v2.u32 {%r_b0, %r_b1}, [%rd_xptr];",
            "    shl.b32 %r_t1, %r_b0, 16;",
            "    mov.b32 %fx0, %r_t1;",
            "    and.b32 %r_t2, %r_b0, 0xFFFF0000;",
            "    mov.b32 %fx1, %r_t2;",
            "    shl.b32 %r_t1, %r_b1, 16;",
            "    mov.b32 %fx2, %r_t1;",
            "    and.b32 %r_t2, %r_b1, 0xFFFF0000;",
            "    mov.b32 %fx3, %r_t2;",
            "L_XLOAD_STORE:",
        ]
    )
    if fused_rmsnorm:
        lines.extend(
            [
                "    shl.b32 %r_t1, %r_m, 2;",
                "    add.u32 %r_ir_off, %r_irbase, %r_t1;",
                "    ld.shared.f32 %f_inv, [%r_ir_off];",
                "    mul.f32 %fx0, %fx0, %f_inv;",
                "    mul.f32 %fx1, %fx1, %f_inv;",
                "    mul.f32 %fx2, %fx2, %f_inv;",
                "    mul.f32 %fx3, %fx3, %f_inv;",
                "    mul.f32 %fx0, %fx0, %fg0;",
                "    mul.f32 %fx1, %fx1, %fg1;",
                "    mul.f32 %fx2, %fx2, %fg2;",
                "    mul.f32 %fx3, %fx3, %fg3;",
                "    @!%p_write_xn bra L_XN_SKIP;",
                "    @%p_xn_bf16 bra L_XN_BF16;",
                "    st.global.v4.f32 [%rd_xnptr], {%fx0, %fx1, %fx2, %fx3};",
                "    bra L_XN_SKIP;",
                "L_XN_BF16:",
                "    cvt.rn.bf16x2.f32 %r_b0, %fx1, %fx0;",
                "    cvt.rn.bf16x2.f32 %r_b1, %fx3, %fx2;",
                "    st.global.v2.u32 [%rd_xnptr], {%r_b0, %r_b1};",
                "L_XN_SKIP:",
                "    add.u64 %rd_xnptr, %rd_xnptr, %rd_xnstep;",
            ]
        )

    lines.extend(
        [
            "    st.shared.v4.f32 [%r_s_st], {%fx0, %fx1, %fx2, %fx3};",
            "    add.u32 %r_m, %r_m, %r_mstep;",
            "    add.u32 %r_s_st, %r_s_st, %r_s_st_step;",
            "    add.u64 %rd_xptr, %rd_xptr, %rd_xstep;",
            "    bra L_XLOAD_M_LOOP;",
            "",
            "L_AFTER_XLOAD:",
            "    bar.sync 0;",
            "",
            "    // --- Warp Compute (16 FP8 weights/lane via 128-bit ld.global.v4.u32!) ---",
            "    @!%p_r0 bra L_K_SYNC;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_k_ok, %r_klane, %r_K;",
            "    @!%p_k_ok bra L_K_SYNC;",
            "    cvt.u64.u32 %rd_t0, %r_klane;",
            "    add.u64 %rd_wcur0, %rd_w0, %rd_t0;",
            "    add.u64 %rd_wcur1, %rd_w1, %rd_t0;",
            "    @!%p_m1_only bra L_COMP_MULTI_M;",
            "",
            "    // === Fast Path M == 1: Branch-Free Dual-Row Overlapped 128-bit Loads ===",
            f"    {w_ld_op} {{%r_rw0, %r_rw1, %r_rw2, %r_rw3}}, [%rd_wcur0];",
            "    mov.u32 %r_rw4, 0;",
            "    mov.u32 %r_rw5, 0;",
            "    mov.u32 %r_rw6, 0;",
            "    mov.u32 %r_rw7, 0;",
            f"    @%p_r1 {w_ld_op} {{%r_rw4, %r_rw5, %r_rw6, %r_rw7}}, [%rd_wcur1];",
        ]
    )

    for c_i in range(4):
        lines.append(
            f"    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%r_s{c_i}];"
        )
        lines.extend(_emit_fp8_decode_4_and_fma_m1(f"%r_rw{c_i}", "%fa0_0"))
        lines.extend(_emit_fp8_decode_4_and_fma_m1(f"%r_rw{c_i + 4}", "%fa1_0"))

    lines.extend(
        [
            "    bra L_K_SYNC;",
            "",
            "    // === Multi-Token Path M = 2..8: Branch-Free Dual-Row Overlapped Loads & 2x SMEM Reuse ===",
            "L_COMP_MULTI_M:",
            f"    {w_ld_op} {{%r_rw0, %r_rw1, %r_rw2, %r_rw3}}, [%rd_wcur0];",
            "    mov.u32 %r_rw4, 0;",
            "    mov.u32 %r_rw5, 0;",
            "    mov.u32 %r_rw6, 0;",
            "    mov.u32 %r_rw7, 0;",
            f"    @%p_r1 {w_ld_op} {{%r_rw4, %r_rw5, %r_rw6, %r_rw7}}, [%rd_wcur1];",
            "    setp.le.u32 %p0, %r_mrem, 4;",
            "    @%p0 bra L_COMP_M4;",
        ]
    )
    for c_i in range(4):
        lines.extend(
            _emit_fp8_dual_row_branchfree_m(
                f"%r_rw{c_i}",
                f"%r_rw{c_i + 4}",
                f"%r_s{c_i}",
                8,
            )
        )
    lines.extend(
        [
            "    bra L_K_SYNC;",
            "L_COMP_M4:",
        ]
    )
    for c_i in range(4):
        lines.extend(
            _emit_fp8_dual_row_branchfree_m(
                f"%r_rw{c_i}",
                f"%r_rw{c_i + 4}",
                f"%r_s{c_i}",
                4,
            )
        )

    lines.extend(
        [
            "",
            "L_K_SYNC:",
            "    bar.sync 0;",
            f"    add.u32 %r_kcur, %r_kcur, {TILE_K};",
            "    bra L_K_LOOP;",
            "",
            "    // === Epilogue: Load deferred output/scale/bias descriptors & scatter ===",
            "L_EPILOGUE:",
            "    ld.param.u64 %rd_scale, [p_scale];",
            "    ld.param.u64 %rd_bias, [p_bias];",
            "    ld.param.u64 %rd_out0, [p_out0];",
            "    ld.param.u64 %rd_out1, [p_out1];",
            "    ld.param.u64 %rd_out2, [p_out2];",
            "    ld.param.u64 %rd_out3, [p_out3];",
            "    ld.param.u32 %r_seg0, [p_seg0];",
            "    ld.param.u32 %r_seg1, [p_seg1];",
            "    ld.param.u32 %r_seg2, [p_seg2];",
            "    ld.param.u32 %r_seg3, [p_seg3];",
            "    ld.param.u32 %r_flags, [p_flags];",
            f"    and.b32 %r_t0, %r_flags, {FLAG_OUT_BF16};",
            "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_BIAS_BF16};",
            "    setp.ne.u32 %p_bias_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_HAS_BIAS};",
            "    setp.ne.u32 %p0, %r_t0, 0;",
            "    setp.ne.u64 %p1, %rd_bias, 0;",
            "    and.pred %p_has_bias, %p0, %p1;",
        ]
    )
    lines.extend(
        _emit_row_epilogue(
            row_reg="%r_row0",
            row_pred="%p_r0",
            acc_prefix="%fa0_",
            label_prefix="L_EPI_R0",
        )
    )
    lines.extend(
        _emit_row_epilogue(
            row_reg="%r_row1",
            row_pred="%p_r1",
            acc_prefix="%fa1_",
            label_prefix="L_EPI_R1",
        )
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


def emit_fp8_multi_proj_gemv_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    warps_per_cta: int = 4,
    use_streaming_load: bool = True,
) -> str:
    """Emit Blackwell PTX 8.7/8.8 for `hlx_fp8_multi_proj_gemv_f32` (`0 B` spill)."""
    return _emit_core_multi_proj_ptx(
        kernel_name=KERNEL_MULTI_PROJ,
        fused_rmsnorm=False,
        arch=arch,
        ptx_version=ptx_version,
        warps_per_cta=warps_per_cta,
        use_streaming_load=use_streaming_load,
    )


def emit_fp8_fused_rmsnorm_multi_proj_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    warps_per_cta: int = 4,
    use_streaming_load: bool = True,
) -> str:
    """Emit Blackwell PTX 8.7/8.8 for `hlx_fp8_fused_rmsnorm_multi_proj_f32` (`0 B` spill)."""
    return _emit_core_multi_proj_ptx(
        kernel_name=KERNEL_FUSED_RMSNORM_MULTI_PROJ,
        fused_rmsnorm=True,
        arch=arch,
        ptx_version=ptx_version,
        warps_per_cta=warps_per_cta,
        use_streaming_load=use_streaming_load,
    )


def emit_multi_proj_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    warps_per_cta: int | None = None,
    use_streaming_load: bool | None = None,
) -> str:
    """Unified PTX dispatcher for Wave 44B kernels."""
    if kernel_name not in _MULTI_PROJ_KERNEL_SET:
        raise ValueError(
            f"Unknown kernel {kernel_name!r}; expected one of {MULTI_PROJ_CUBIN_KERNELS}"
        )
    prof = select_multi_proj_profile(arch)
    w_cta = prof.warps_per_cta if warps_per_cta is None else int(warps_per_cta)
    stream_ld = prof.use_streaming_load if use_streaming_load is None else bool(use_streaming_load)
    if kernel_name == KERNEL_MULTI_PROJ:
        return emit_fp8_multi_proj_gemv_ptx(
            arch=arch,
            ptx_version=ptx_version,
            warps_per_cta=w_cta,
            use_streaming_load=stream_ld,
        )
    return emit_fp8_fused_rmsnorm_multi_proj_ptx(
        arch=arch,
        ptx_version=ptx_version,
        warps_per_cta=w_cta,
        use_streaming_load=stream_ld,
    )


# =============================================================================
# Section 5: Packed Multi-Segment FP8 Weight Bank Descriptor
# =============================================================================
def _detect_fp8_module_attrs(mod: Any) -> tuple[str | None, str | None]:
    """Detect FP8 weight & per-row scale buffer names on `BlackwellFP8Linear` or compatible modules."""
    w_attr: str | None = None
    for cand in ("weight_fp8", "w_fp8"):
        if getattr(mod, cand, None) is not None:
            w_attr = cand
            break
    s_attr: str | None = None
    for cand in ("weight_scale", "row_scales", "row_scale"):
        if getattr(mod, cand, None) is not None:
            s_attr = cand
            break
    return w_attr, s_attr


def _same_torch_device(d1: Any, d2: Any) -> bool:
    """Compare two `torch.device` objects normalizing implicit default CUDA index `None -> 0`."""
    if d1 == d2:
        return True
    if d1 is None or d2 is None:
        return False
    t1 = getattr(d1, "type", None)
    t2 = getattr(d2, "type", None)
    if t1 != t2:
        return False
    if t1 == "cpu":
        return True
    i1 = 0 if getattr(d1, "index", None) is None else int(d1.index)
    i2 = 0 if getattr(d2, "index", None) is None else int(d2.index)
    return i1 == i2


def _replace_module_tensor_buffer(mod: Any, attr_name: str, new_tensor: Any) -> None:
    """Replace an `nn.Module` registered buffer (or plain attribute) in place to drop old storage."""
    buffers = getattr(mod, "_buffers", None)
    if isinstance(buffers, dict) and attr_name in buffers:
        buffers[attr_name] = new_tensor
        return
    setattr(mod, attr_name, new_tensor)


@dataclass
class PackedFP8MultiProjBank:
    """Contiguous multi-segment OCP FP8-E4M3fn weight bank for 1-launch layer projection."""

    layer_idx: int
    layer_kind: str  # "deltanet" | "full_attn" | "custom"
    segment_names: tuple[str, ...]
    segment_sizes: tuple[int, ...]
    in_features: int
    out_features: int
    weight_fp8: Any       # [N_total, K] uint8 or torch.float8_e4m3fn contiguous
    weight_scale: Any     # [N_total] float32 contiguous
    bias: Any = None      # [N_total] float32/bfloat16 contiguous or None
    rms_gamma: Any = None # [K] float32/bfloat16 contiguous or None
    rms_eps: float = DEFAULT_RMS_EPS
    rms_add_one: bool = True
    source_weights_released: bool = False
    released_source_bytes: int = 0
    net_extra_bytes: int = 0

    @property
    def w_fp8(self) -> Any:
        """Canonical alias for `weight_fp8` (`[N_total, K]` contiguous OCP FP8-E4M3fn)."""
        return self.weight_fp8

    @property
    def row_scales(self) -> Any:
        """Canonical alias for `weight_scale` (`[N_total]` contiguous FP32 per-row scales)."""
        return self.weight_scale

    @property
    def segment_ends(self) -> tuple[int, int, int, int]:
        return _segment_cumulative_ends(self.segment_sizes)

    @property
    def resident_bytes(self) -> int:
        def _nbytes(t: Any) -> int:
            if t is None:
                return 0
            if _is_torch_tensor(t):
                return int(t.numel() * t.element_size())
            return int(getattr(t, "nbytes", 0))

        return (
            _nbytes(self.weight_fp8)
            + _nbytes(self.weight_scale)
            + _nbytes(self.bias)
            + _nbytes(self.rms_gamma)
        )

    @classmethod
    def from_linears(
        cls,
        named_linears: Sequence[tuple[str, Any]],
        *,
        layer_idx: int = 0,
        layer_kind: str = "custom",
        rms_norm: Any = None,
        rms_eps: float | None = None,
        rms_add_one: bool = True,
        device: Any = None,
        release_source_weights: bool = False,
        max_extra_vram_mib: float | None = None,
    ) -> "PackedFP8MultiProjBank":
        """Pack 1..4 `BlackwellFP8Linear` or `nn.Linear` modules into ONE FP8 weight bank.

        - Supports both `(weight_fp8, weight_scale)` and `(w_fp8, row_scales)` FP8 linear
          modules with ZERO re-quantization error, plus dense `nn.Linear` modules.
        - When `release_source_weights=True`, replaces each source FP8 linear module's
          weight, per-row scale, and matching-dtype bias buffers with zero-copy contiguous
          row-slices (`bank.weight_fp8[off:off+n]`, `bank.weight_scale[off:off+n]`) of the
          packed bank so BOTH the 1-launch `.cubin` AND any individual `linear(x)` fallback
          share ONE physical GPU allocation (`net_extra_bytes == 0`, `0.0 MiB` extra VRAM!).
        - When `max_extra_vram_mib` is set, verifies BEFORE allocating that projected net
          extra bytes do not exceed `max_extra_vram_mib`, raising `MemoryError` otherwise.
        """
        if not (1 <= len(named_linears) <= MAX_OUTPUT_SEGMENTS):
            raise ValueError(
                f"Expected 1..{MAX_OUTPUT_SEGMENTS} projections, got {len(named_linears)}"
            )
        torch = _get_torch()
        seg_names: list[str] = []
        seg_sizes: list[int] = []
        seg_specs: list[dict[str, Any]] = []
        in_features: int | None = None
        target_dev = device

        # Pass 1: Inspect shapes, dtypes & devices BEFORE allocating (exact VRAM budget check!)
        first_bias_dtype: Any = None
        has_any_bias = False
        for name, mod in named_linears:
            seg_names.append(str(name))
            w_attr, s_attr = _detect_fp8_module_attrs(mod)
            if w_attr is not None and s_attr is not None:
                orig_w = getattr(mod, w_attr)
                orig_s = getattr(mod, s_attr)
                orig_b = getattr(mod, "bias", None)
                is_fp8_src = True
            elif getattr(mod, "weight", None) is not None:
                orig_w = getattr(mod, "weight")
                orig_s = None
                orig_b = getattr(mod, "bias", None)
                is_fp8_src = False
            else:
                raise TypeError(
                    f"Segment {name!r} ({type(mod).__name__}) lacks weight_fp8/w_fp8/weight"
                )

            if target_dev is None:
                target_dev = orig_w.device
            else:
                target_dev = torch.device(target_dev)
            n_seg, k_seg = int(orig_w.shape[0]), int(orig_w.shape[1])
            if in_features is None:
                in_features = k_seg
            elif in_features != k_seg:
                raise ValueError(
                    f"Mismatched in_features across segments: {in_features} vs {k_seg} ({name!r})"
                )
            seg_sizes.append(n_seg)
            if orig_b is not None:
                has_any_bias = True
                if first_bias_dtype is None:
                    first_bias_dtype = (
                        torch.bfloat16 if orig_b.dtype == torch.bfloat16 else torch.float32
                    )
            seg_specs.append(
                {
                    "mod": mod,
                    "is_fp8_src": is_fp8_src,
                    "w_attr": w_attr,
                    "s_attr": s_attr,
                    "n_seg": n_seg,
                    "orig_w_dtype": orig_w.dtype,
                    "orig_w_dev": orig_w.device,
                    "orig_w_bytes": int(orig_w.numel() * orig_w.element_size()),
                    "orig_s_dev": None if orig_s is None else orig_s.device,
                    "orig_s_bytes": 0 if orig_s is None else int(orig_s.numel() * orig_s.element_size()),
                    "has_bias": orig_b is not None,
                    "orig_b_dtype": None if orig_b is None else orig_b.dtype,
                    "orig_b_dev": None if orig_b is None else orig_b.device,
                    "orig_b_bytes": 0 if orig_b is None else int(orig_b.numel() * orig_b.element_size()),
                }
            )

        assert in_features is not None and target_dev is not None
        n_total = sum(seg_sizes)
        b_dtype = first_bias_dtype if has_any_bias else None
        b_bpe = (2 if b_dtype == torch.bfloat16 else 4) if has_any_bias else 0

        # Exact projected VRAM check before allocating
        rms_copied_bytes = 0
        if rms_norm is not None:
            g_probe = getattr(rms_norm, "weight", rms_norm)
            if _is_torch_tensor(g_probe):
                if not _same_torch_device(g_probe.device, target_dev) or not g_probe.is_contiguous():
                    rms_copied_bytes = int(g_probe.numel() * g_probe.element_size())

        projected_alloc_bytes = n_total * in_features + n_total * 4 + n_total * b_bpe + rms_copied_bytes
        projected_released_bytes = 0
        if release_source_weights:
            for sp in seg_specs:
                if sp["is_fp8_src"] and _same_torch_device(sp["orig_w_dev"], target_dev):
                    projected_released_bytes += sp["orig_w_bytes"]
                    if _same_torch_device(sp["orig_s_dev"], target_dev):
                        projected_released_bytes += sp["orig_s_bytes"]
                    if (
                        sp["has_bias"]
                        and _same_torch_device(sp["orig_b_dev"], target_dev)
                        and sp["orig_b_dtype"] == b_dtype
                    ):
                        projected_released_bytes += sp["orig_b_bytes"]

        projected_net_extra_bytes = max(0, projected_alloc_bytes - projected_released_bytes)
        if max_extra_vram_mib is not None:
            max_bytes = int(max(0.0, float(max_extra_vram_mib)) * 1024.0 * 1024.0)
            if projected_net_extra_bytes > max_bytes:
                raise MemoryError(
                    f"PackedFP8MultiProjBank(layer={layer_idx}, kind={layer_kind}) requires "
                    f"{projected_net_extra_bytes / (1024.0 * 1024.0):.3f} MiB net extra VRAM "
                    f"> max_extra_vram_mib={float(max_extra_vram_mib):.3f} MiB"
                )

        # Pass 2: Materialize contiguous packed bank tensors
        w_parts: list[Any] = []
        s_parts: list[Any] = []
        b_parts: list[Any | None] = []
        for sp in seg_specs:
            mod = sp["mod"]
            if sp["is_fp8_src"]:
                w_fp8 = getattr(mod, sp["w_attr"]).detach().contiguous()
                w_sc = getattr(mod, sp["s_attr"]).detach().to(torch.float32).contiguous()
                b = getattr(mod, "bias", None)
                if b is not None:
                    b = b.detach().contiguous()
            else:
                w_raw = mod.weight.detach()
                w_f32 = w_raw.to(torch.float32)
                w_sc = (
                    (w_f32.abs().amax(dim=1) / float(FP8_E4M3_MAX))
                    .clamp_min(float(FP8_SCALE_FLOOR))
                    .to(torch.float32)
                    .contiguous()
                )
                w_fp8 = (
                    (w_f32 / w_sc.unsqueeze(1))
                    .clamp(-float(FP8_E4M3_MAX), float(FP8_E4M3_MAX))
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                )
                del w_f32
                b = getattr(mod, "bias", None)
                if b is not None:
                    b = b.detach().contiguous()

            w_parts.append(w_fp8.view(torch.uint8).to(target_dev))
            s_parts.append(w_sc.to(device=target_dev, dtype=torch.float32))
            b_parts.append(None if b is None else b.to(target_dev))

        packed_w = torch.cat(w_parts, dim=0).contiguous().view(torch.float8_e4m3fn)
        packed_s = torch.cat(s_parts, dim=0).contiguous()
        del w_parts, s_parts

        packed_b: Any = None
        if has_any_bias:
            assert b_dtype is not None
            filled = [
                bp.to(dtype=b_dtype) if bp is not None else torch.zeros((sz,), dtype=b_dtype, device=target_dev)
                for bp, sz in zip(b_parts, seg_sizes)
            ]
            packed_b = torch.cat(filled, dim=0).contiguous()
            del filled
        del b_parts

        # Pass 3: Zero-copy source weight aliasing / release (net extra VRAM = 0.0 MiB!)
        actual_released_bytes = 0
        any_released = False
        if release_source_weights:
            off = 0
            for sp in seg_specs:
                n_seg = sp["n_seg"]
                mod = sp["mod"]
                if sp["is_fp8_src"] and _same_torch_device(sp["orig_w_dev"], target_dev):
                    if sp["orig_w_dtype"] == torch.float8_e4m3fn:
                        w_slice = packed_w[off : off + n_seg]
                    else:
                        w_slice = packed_w.view(torch.uint8)[off : off + n_seg]
                    _replace_module_tensor_buffer(mod, sp["w_attr"], w_slice)
                    actual_released_bytes += sp["orig_w_bytes"]
                    any_released = True

                    if _same_torch_device(sp["orig_s_dev"], target_dev):
                        s_slice = packed_s[off : off + n_seg]
                        _replace_module_tensor_buffer(mod, sp["s_attr"], s_slice)
                        actual_released_bytes += sp["orig_s_bytes"]

                    if (
                        sp["has_bias"]
                        and packed_b is not None
                        and _same_torch_device(sp["orig_b_dev"], target_dev)
                        and sp["orig_b_dtype"] == packed_b.dtype
                    ):
                        b_slice = packed_b[off : off + n_seg]
                        _replace_module_tensor_buffer(mod, "bias", b_slice)
                        actual_released_bytes += sp["orig_b_bytes"]
                off += n_seg

        rms_gamma: Any = None
        eff_eps = DEFAULT_RMS_EPS if rms_eps is None else float(rms_eps)
        if rms_norm is not None:
            g = getattr(rms_norm, "weight", rms_norm)
            if _is_torch_tensor(g):
                if _same_torch_device(g.device, target_dev) and g.is_contiguous():
                    rms_gamma = g.detach()  # Zero-copy alias onto existing RMSNorm weight!
                else:
                    rms_gamma = g.detach().to(target_dev).contiguous()
            if rms_eps is None:
                for attr in ("variance_epsilon", "eps"):
                    val = getattr(rms_norm, attr, None)
                    if val is not None:
                        eff_eps = float(val)
                        break

        actual_alloc_bytes = (
            int(packed_w.numel() * packed_w.element_size())
            + int(packed_s.numel() * packed_s.element_size())
            + (0 if packed_b is None else int(packed_b.numel() * packed_b.element_size()))
            + rms_copied_bytes
        )
        net_extra_bytes = max(0, actual_alloc_bytes - actual_released_bytes)

        return cls(
            layer_idx=int(layer_idx),
            layer_kind=str(layer_kind),
            segment_names=tuple(seg_names),
            segment_sizes=tuple(seg_sizes),
            in_features=int(in_features),
            out_features=int(n_total),
            weight_fp8=packed_w,
            weight_scale=packed_s,
            bias=packed_b,
            rms_gamma=rms_gamma,
            rms_eps=eff_eps,
            rms_add_one=bool(rms_add_one),
            source_weights_released=bool(any_released),
            released_source_bytes=int(actual_released_bytes),
            net_extra_bytes=int(net_extra_bytes),
        )


# =============================================================================
# Section 6: BlackwellFusedFP8MultiProjEngine
# =============================================================================
class BlackwellFusedFP8MultiProjEngine:
    """Single-launch multi-output fused FP8-E4M3fn projection `.cubin` engine (`sm_120a` & `sm_121a`).

    Compiles and dispatches:
      - `hlx_fp8_multi_proj_gemv_f32`
      - `hlx_fp8_fused_rmsnorm_multi_proj_f32`

    Auto-detects live GPU compute capability (`(12, 1) -> sm_121a`, `(12, 0) -> sm_120a`),
    caches per-device runtime SM arch for `CUDAGraph`-safe zero-overhead dispatch,
    enforces `0 B` register spill via `ptxas -v`, and falls back seamlessly to exact FP64
    CPU references when tensors reside on CPU or `CUDA_VISIBLE_DEVICES=""`.
    """

    def __init__(
        self,
        *,
        profile: str | FP8MultiProjSiliconProfile | None = None,
        arch: str | None = None,
        cache_dir: str | Path | None = None,
        assembler: BlackwellPTXAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
        enforce_zero_spill: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.executor = executor if executor is not None else DirectCUDADriverExecutor()
        target_spec: str | FP8MultiProjSiliconProfile | None = (
            arch if (profile is None and arch is not None) else profile
        )
        self.profile: FP8MultiProjSiliconProfile = select_multi_proj_profile(
            target_spec,
            executor=self.executor,
        )
        self.enforce_zero_spill = bool(enforce_zero_spill)
        self.assembler = (
            assembler
            if assembler is not None
            else BlackwellPTXAssembler(
                cache_dir=cache_dir,
                default_arch=self.profile.arch,
            )
        )
        self._artifacts: dict[tuple[str, str, int], CompiledCubinArtifact] = {}
        self._loaded_kernels: dict[tuple[str, str, int, int], LoadedCubinKernel] = {}
        self._arch_by_device_index: dict[int, str] = {}

        # Telemetry counters (plain ints -> zero CUDA sync overhead!)
        self._multi_proj_calls: int = 0
        self._fused_rmsnorm_calls: int = 0
        self._cpu_ref_calls: int = 0
        self._total_outputs_emitted: int = 0
        self._launches_saved: int = 0
        self._x_hbm_bytes_saved: int = 0
        self._attached_deltanet_layers: int = 0
        self._attached_fullattn_layers: int = 0
        self._released_source_bytes: int = 0
        self._net_extra_vram_bytes: int = 0
        self._skipped_vram_budget_layers: int = 0
        self._release_source_weights_enabled: bool = False

    @staticmethod
    def _extract_device_index(device: Any) -> int:
        if device is None:
            return 0
        if isinstance(device, int):
            return int(device)
        if isinstance(device, str):
            if ":" in device:
                try:
                    return int(device.split(":", 1)[1])
                except ValueError:
                    return 0
            return 0
        idx = getattr(device, "index", None)
        if isinstance(idx, int):
            return idx
        return 0

    def _resolve_runtime_arch(self, device: Any = None) -> str:
        """Resolve and cache the native SM arch for the live CUDA device (`CUDAGraph`-safe!)."""
        dev_idx = self._extract_device_index(device)
        cached = self._arch_by_device_index.get(dev_idx)
        if cached is not None:
            return cached
        detected = detect_blackwell_arch(device=device, executor=self.executor)
        eff = detected if detected is not None else self.profile.arch
        self._arch_by_device_index[dev_idx] = eff
        return eff

    def _profile_for_arch(self, arch: str) -> FP8MultiProjSiliconProfile:
        if arch == self.profile.arch:
            return self.profile
        return select_multi_proj_profile(arch)

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        warps_per_cta: int | None = None,
        use_streaming_load: bool | None = None,
        force_rebuild: bool = False,
    ) -> CompiledCubinArtifact:
        """Assemble PTX -> ELF64 `EM_CUDA` `.cubin` via `ptxas -v` with strict `0 B` spill."""
        if kernel_name not in _MULTI_PROJ_KERNEL_SET:
            raise ValueError(
                f"Unknown kernel {kernel_name!r}; expected one of {MULTI_PROJ_CUBIN_KERNELS}"
            )
        eff_arch = self.profile.arch if arch is None else str(arch)
        prof = self._profile_for_arch(eff_arch)
        w_cta = prof.warps_per_cta if warps_per_cta is None else int(warps_per_cta)
        stream_ld = prof.use_streaming_load if use_streaming_load is None else bool(use_streaming_load)
        key = (kernel_name, eff_arch, w_cta)
        with self._lock:
            if not force_rebuild and key in self._artifacts:
                return self._artifacts[key]
            ptx_src = emit_multi_proj_kernel_ptx(
                kernel_name,
                arch=eff_arch,
                ptx_version=select_ptx_version_for_arch(eff_arch),
                warps_per_cta=w_cta,
                use_streaming_load=stream_ld,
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
                    f"Kernel {kernel_name!r} spilled on {eff_arch}: "
                    f"lmem={art.stats.lmem_bytes} B, "
                    f"spill_stores={art.stats.spill_store_bytes} B, "
                    f"spill_loads={art.stats.spill_load_bytes} B",
                    stats=art.stats,
                )
            self._artifacts[key] = art
            return art

    def compile_all(
        self,
        *,
        archs: Sequence[str] | None = None,
        force_rebuild: bool = False,
    ) -> dict[tuple[str, str], CompiledCubinArtifact]:
        """Compile both Wave 44B kernels across the requested SM architectures."""
        target_archs = (self.profile.arch,) if archs is None else tuple(archs)
        results: dict[tuple[str, str], CompiledCubinArtifact] = {}
        for a in target_archs:
            for kname in MULTI_PROJ_CUBIN_KERNELS:
                results[(kname, a)] = self.compile_kernel(
                    kname, arch=a, force_rebuild=force_rebuild
                )
        return results

    def _get_loaded_kernel(
        self,
        kernel_name: str,
        *,
        device: Any = None,
        warps_per_cta: int | None = None,
    ) -> tuple[LoadedCubinKernel, FP8MultiProjSiliconProfile]:
        """Load & cache the native `.cubin` function for the live CUDA device."""
        dev_idx = self._extract_device_index(device)
        eff_arch = self._resolve_runtime_arch(device=device)
        prof = self._profile_for_arch(eff_arch)
        w_cta = prof.warps_per_cta if warps_per_cta is None else int(warps_per_cta)
        cache_key = (kernel_name, eff_arch, w_cta, dev_idx)
        loaded = self._loaded_kernels.get(cache_key)
        if loaded is not None:
            return loaded, prof
        with self._lock:
            loaded = self._loaded_kernels.get(cache_key)
            if loaded is not None:
                return loaded, prof
            art = self.compile_kernel(kernel_name, arch=eff_arch, warps_per_cta=w_cta)
            loaded = self.executor.load_cubin(art, kernel_name=kernel_name, device_ordinal=dev_idx)
            self._loaded_kernels[cache_key] = loaded
            return loaded, prof

    def warmup(self, *, device: Any = None) -> dict[str, Any]:
        """Pre-compile and load all active warp variants onto the CUDA device prior to graph capture."""
        info: dict[str, Any] = {}
        eff_arch = self._resolve_runtime_arch(device=device)
        prof_eff = self._profile_for_arch(eff_arch)
        warp_variants = tuple(dict.fromkeys((prof_eff.warps_per_cta, prof_eff.warps_per_cta_batched)))
        for kname in MULTI_PROJ_CUBIN_KERNELS:
            for w_cta in warp_variants:
                entry_key = kname if w_cta == prof_eff.warps_per_cta else f"{kname}_w{w_cta}"
                if is_cuda_visible_env_enabled():
                    try:
                        loaded, _ = self._get_loaded_kernel(
                            kname, device=device, warps_per_cta=w_cta
                        )
                        info[entry_key] = {
                            "arch": loaded.arch,
                            "registers": loaded.registers,
                            "smem_bytes": loaded.smem_bytes,
                            "lmem_bytes": loaded.lmem_bytes,
                            "warps_per_cta": w_cta,
                            "loaded": True,
                        }
                        continue
                    except Exception:
                        pass
                art = self.compile_kernel(kname, arch=eff_arch, warps_per_cta=w_cta)
                info[entry_key] = {
                    "arch": art.arch,
                    "registers": art.stats.registers,
                    "smem_bytes": art.stats.smem_bytes,
                    "lmem_bytes": art.stats.lmem_bytes,
                    "warps_per_cta": w_cta,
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
            raise ValueError(f"Unsupported out_dtype {out_dtype!r}; expected 'fp32' or 'bf16'")
        if out_dtype in (torch.float32, torch.bfloat16):
            return out_dtype
        raise ValueError(f"Unsupported out_dtype {out_dtype!r}; expected float32 or bfloat16")

    def _prepare_cuda_outputs(
        self,
        *,
        orig_prefix: tuple[int, ...],
        m_tokens: int,
        segs: tuple[int, ...],
        out_dtype: Any,
        device: Any,
        outputs: Sequence[Any] | None,
    ) -> list[Any]:
        """Validate pre-allocated output buffers or allocate contiguous buffers directly."""
        torch = _get_torch()
        if outputs is not None:
            if len(outputs) != len(segs):
                raise ValueError(
                    f"Expected {len(segs)} pre-allocated outputs for split_sizes={segs}, "
                    f"got {len(outputs)}"
                )
            out_list: list[Any] = []
            for idx, (buf, seg_n) in enumerate(zip(outputs, segs)):
                if not (_is_torch_tensor(buf) and buf.is_cuda and buf.is_contiguous()):
                    raise ValueError(f"outputs[{idx}] must be a contiguous CUDA tensor")
                if buf.dtype != out_dtype:
                    raise ValueError(
                        f"outputs[{idx}] dtype {buf.dtype} != requested out_dtype {out_dtype}"
                    )
                if int(buf.numel()) != m_tokens * seg_n or int(buf.shape[-1]) != seg_n:
                    raise ValueError(
                        f"outputs[{idx}] shape {tuple(buf.shape)} incompatible with "
                        f"M={m_tokens}, seg_len={seg_n}"
                    )
                out_list.append(buf)
            return out_list
        return [
            torch.empty((*orig_prefix, seg_n), dtype=out_dtype, device=device)
            for seg_n in segs
        ]

    def multi_proj(
        self,
        x: Any,
        weight_fp8: Any,
        weight_scale: Any,
        *,
        bias: Any = None,
        split_sizes: Sequence[int] | None = None,
        outputs: Sequence[Any] | None = None,
        out_dtype: Any = None,
        warps_per_cta: int | None = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> Any:
        """Execute 1-launch multi-output FP8-E4M3fn projection (`hlx_fp8_multi_proj_gemv_f32`).

        Reads `x[M, K]` ONCE into bank-conflict-free SMEM and writes directly into `1..4`
        independent contiguous output buffers (ZERO post-GEMV `split().contiguous()`!).
        Returns a single tensor/array if `split_sizes is None`, else a tuple of `len(split_sizes)`
        contiguous outputs.
        """
        if not self._should_use_cuda(x, weight_fp8, weight_scale, backend=backend):
            return self._multi_proj_cpu(
                x,
                weight_fp8,
                weight_scale,
                bias=bias,
                split_sizes=split_sizes,
                outputs=outputs,
                out_dtype=out_dtype,
            )

        torch = _get_torch()
        orig_shape = tuple(int(d) for d in x.shape)
        if len(orig_shape) < 1:
            raise ValueError(f"x must be at least 1D, got shape={orig_shape}")
        k_dim = orig_shape[-1]
        if k_dim <= 0 or (k_dim % 16) != 0:
            raise ValueError(f"K must be a positive multiple of 16, got K={k_dim}")
        orig_prefix = orig_shape[:-1]
        x2d = x.reshape(-1, k_dim)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        if x2d.dtype not in (torch.float32, torch.bfloat16):
            x2d = x2d.to(torch.float32)

        m_tokens = int(x2d.shape[0])
        w_t = weight_fp8 if weight_fp8.is_contiguous() else weight_fp8.contiguous()
        sc_t = (
            weight_scale
            if (weight_scale.is_contiguous() and weight_scale.dtype == torch.float32)
            else weight_scale.to(torch.float32).contiguous()
        )
        if w_t.ndim != 2 or int(w_t.shape[1]) != k_dim:
            raise ValueError(f"weight_fp8 shape {tuple(w_t.shape)} incompatible with K={k_dim}")
        n_total = int(w_t.shape[0])
        if sc_t.ndim != 1 or int(sc_t.shape[0]) != n_total:
            raise ValueError(f"weight_scale shape {tuple(sc_t.shape)} != ({n_total},)")

        segs = _normalize_split_sizes(n_total, split_sizes)
        seg0, seg1, seg2, seg3 = _segment_cumulative_ends(segs)
        eff_out_dtype = self._resolve_torch_out_dtype(x2d.dtype, out_dtype)

        if m_tokens == 0:
            empty_outs = self._prepare_cuda_outputs(
                orig_prefix=orig_prefix,
                m_tokens=0,
                segs=segs,
                out_dtype=eff_out_dtype,
                device=x2d.device,
                outputs=outputs,
            )
            return empty_outs[0] if split_sizes is None else tuple(empty_outs)

        out_list = self._prepare_cuda_outputs(
            orig_prefix=orig_prefix,
            m_tokens=m_tokens,
            segs=segs,
            out_dtype=eff_out_dtype,
            device=x2d.device,
            outputs=outputs,
        )

        bias_ptr = 0
        flags = 0
        if x2d.dtype == torch.bfloat16:
            flags |= FLAG_X_BF16
        if eff_out_dtype == torch.bfloat16:
            flags |= FLAG_OUT_BF16
        if bias is not None:
            b_t = bias if bias.is_contiguous() else bias.contiguous()
            if b_t.dtype not in (torch.float32, torch.bfloat16):
                b_t = b_t.to(torch.float32)
            if int(b_t.numel()) != n_total:
                raise ValueError(f"bias numel {int(b_t.numel())} != N_total {n_total}")
            bias_ptr = int(b_t.data_ptr())
            flags |= FLAG_HAS_BIAS
            if b_t.dtype == torch.bfloat16:
                flags |= FLAG_BIAS_BF16

        eff_arch = self._resolve_runtime_arch(device=x2d.device)
        prof = self._profile_for_arch(eff_arch)
        eff_warps = prof.select_warps_for_m(m_tokens) if warps_per_cta is None else int(warps_per_cta)
        loaded, _ = self._get_loaded_kernel(
            KERNEL_MULTI_PROJ,
            device=x2d.device,
            warps_per_cta=eff_warps,
        )
        rows_per_cta = eff_warps * ROWS_PER_WARP
        grid_x = (n_total + rows_per_cta - 1) // rows_per_cta
        grid_y = (m_tokens + M_TILE_MAX - 1) // M_TILE_MAX

        out_ptrs = [int(t.data_ptr()) for t in out_list]
        while len(out_ptrs) < MAX_OUTPUT_SEGMENTS:
            out_ptrs.append(0)

        kernel_args = (
            ctypes.c_uint64(int(x2d.data_ptr())),
            ctypes.c_uint64(int(w_t.data_ptr())),
            ctypes.c_uint64(int(sc_t.data_ptr())),
            ctypes.c_uint64(bias_ptr),
            ctypes.c_uint64(out_ptrs[0]),
            ctypes.c_uint64(out_ptrs[1]),
            ctypes.c_uint64(out_ptrs[2]),
            ctypes.c_uint64(out_ptrs[3]),
            ctypes.c_uint32(m_tokens),
            ctypes.c_uint32(k_dim),
            ctypes.c_uint32(n_total),
            ctypes.c_uint32(seg0),
            ctypes.c_uint32(seg1),
            ctypes.c_uint32(seg2),
            ctypes.c_uint32(seg3),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, 1),
            block=(eff_warps * 32, 1, 1),
            kernel_args=kernel_args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=False,
        )

        # Telemetry (pure Python ints, zero host sync!)
        self._multi_proj_calls += 1
        self._total_outputs_emitted += len(segs)
        if len(segs) > 1:
            self._launches_saved += len(segs) - 1
            self._x_hbm_bytes_saved += (len(segs) - 1) * m_tokens * k_dim * int(x2d.element_size())

        return out_list[0] if split_sizes is None else tuple(out_list)

    def fused_rmsnorm_multi_proj(
        self,
        x_raw: Any,
        gamma: Any,
        weight_fp8: Any,
        weight_scale: Any,
        *,
        eps: float = DEFAULT_RMS_EPS,
        add_one: bool = True,
        bias: Any = None,
        split_sizes: Sequence[int] | None = None,
        outputs: Sequence[Any] | None = None,
        x_norm_out: Any = None,
        out_dtype: Any = None,
        warps_per_cta: int | None = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> Any:
        """Execute 1-launch fused Qwen4 RMSNorm + Multi-Output FP8 GEMV.

        Eliminates the separate RMSNorm kernel launch AND the intermediate `x_norm` HBM
        round-trip completely (`hlx_fp8_fused_rmsnorm_multi_proj_f32`).
        """
        if not self._should_use_cuda(x_raw, gamma, weight_fp8, weight_scale, backend=backend):
            return self._fused_rmsnorm_multi_proj_cpu(
                x_raw,
                gamma,
                weight_fp8,
                weight_scale,
                eps=eps,
                add_one=add_one,
                bias=bias,
                split_sizes=split_sizes,
                outputs=outputs,
                x_norm_out=x_norm_out,
                out_dtype=out_dtype,
            )

        torch = _get_torch()
        orig_shape = tuple(int(d) for d in x_raw.shape)
        if len(orig_shape) < 1:
            raise ValueError(f"x_raw must be at least 1D, got shape={orig_shape}")
        k_dim = orig_shape[-1]
        if k_dim <= 0 or (k_dim % 16) != 0:
            raise ValueError(f"K must be a positive multiple of 16, got K={k_dim}")
        orig_prefix = orig_shape[:-1]
        x2d = x_raw.reshape(-1, k_dim)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        if x2d.dtype not in (torch.float32, torch.bfloat16):
            x2d = x2d.to(torch.float32)

        g_t = gamma if gamma.is_contiguous() else gamma.contiguous()
        if g_t.dtype not in (torch.float32, torch.bfloat16):
            g_t = g_t.to(torch.float32)
        if g_t.ndim != 1 or int(g_t.shape[0]) != k_dim:
            raise ValueError(f"gamma shape {tuple(g_t.shape)} != ({k_dim},)")

        m_tokens = int(x2d.shape[0])
        w_t = weight_fp8 if weight_fp8.is_contiguous() else weight_fp8.contiguous()
        sc_t = (
            weight_scale
            if (weight_scale.is_contiguous() and weight_scale.dtype == torch.float32)
            else weight_scale.to(torch.float32).contiguous()
        )
        if w_t.ndim != 2 or int(w_t.shape[1]) != k_dim:
            raise ValueError(f"weight_fp8 shape {tuple(w_t.shape)} incompatible with K={k_dim}")
        n_total = int(w_t.shape[0])
        if sc_t.ndim != 1 or int(sc_t.shape[0]) != n_total:
            raise ValueError(f"weight_scale shape {tuple(sc_t.shape)} != ({n_total},)")

        segs = _normalize_split_sizes(n_total, split_sizes)
        seg0, seg1, seg2, seg3 = _segment_cumulative_ends(segs)
        eff_out_dtype = self._resolve_torch_out_dtype(x2d.dtype, out_dtype)

        if m_tokens == 0:
            empty_outs = self._prepare_cuda_outputs(
                orig_prefix=orig_prefix,
                m_tokens=0,
                segs=segs,
                out_dtype=eff_out_dtype,
                device=x2d.device,
                outputs=outputs,
            )
            return empty_outs[0] if split_sizes is None else tuple(empty_outs)

        out_list = self._prepare_cuda_outputs(
            orig_prefix=orig_prefix,
            m_tokens=m_tokens,
            segs=segs,
            out_dtype=eff_out_dtype,
            device=x2d.device,
            outputs=outputs,
        )

        flags = 0
        if x2d.dtype == torch.bfloat16:
            flags |= FLAG_X_BF16
        if eff_out_dtype == torch.bfloat16:
            flags |= FLAG_OUT_BF16
        if add_one:
            flags |= FLAG_RMS_ADD_ONE
        if g_t.dtype == torch.bfloat16:
            flags |= FLAG_GAMMA_BF16

        bias_ptr = 0
        if bias is not None:
            b_t = bias if bias.is_contiguous() else bias.contiguous()
            if b_t.dtype not in (torch.float32, torch.bfloat16):
                b_t = b_t.to(torch.float32)
            if int(b_t.numel()) != n_total:
                raise ValueError(f"bias numel {int(b_t.numel())} != N_total {n_total}")
            bias_ptr = int(b_t.data_ptr())
            flags |= FLAG_HAS_BIAS
            if b_t.dtype == torch.bfloat16:
                flags |= FLAG_BIAS_BF16

        xn_ptr = 0
        if x_norm_out is not None:
            if not (_is_torch_tensor(x_norm_out) and x_norm_out.is_cuda and x_norm_out.is_contiguous()):
                raise ValueError("x_norm_out must be a contiguous CUDA tensor")
            if x_norm_out.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"Unsupported x_norm_out dtype {x_norm_out.dtype}")
            if int(x_norm_out.numel()) != m_tokens * k_dim:
                raise ValueError(
                    f"x_norm_out numel {int(x_norm_out.numel())} != M*K ({m_tokens * k_dim})"
                )
            xn_ptr = int(x_norm_out.data_ptr())
            flags |= FLAG_WRITE_XNORM
            if x_norm_out.dtype == torch.bfloat16:
                flags |= FLAG_XNORM_OUT_BF16

        eff_arch = self._resolve_runtime_arch(device=x2d.device)
        prof = self._profile_for_arch(eff_arch)
        eff_warps = prof.select_warps_for_m(m_tokens) if warps_per_cta is None else int(warps_per_cta)
        loaded, _ = self._get_loaded_kernel(
            KERNEL_FUSED_RMSNORM_MULTI_PROJ,
            device=x2d.device,
            warps_per_cta=eff_warps,
        )
        rows_per_cta = eff_warps * ROWS_PER_WARP
        grid_x = (n_total + rows_per_cta - 1) // rows_per_cta
        grid_y = (m_tokens + M_TILE_MAX - 1) // M_TILE_MAX

        out_ptrs = [int(t.data_ptr()) for t in out_list]
        while len(out_ptrs) < MAX_OUTPUT_SEGMENTS:
            out_ptrs.append(0)

        kernel_args = (
            ctypes.c_uint64(int(x2d.data_ptr())),
            ctypes.c_uint64(int(g_t.data_ptr())),
            ctypes.c_uint64(xn_ptr),
            ctypes.c_uint64(int(w_t.data_ptr())),
            ctypes.c_uint64(int(sc_t.data_ptr())),
            ctypes.c_uint64(bias_ptr),
            ctypes.c_uint64(out_ptrs[0]),
            ctypes.c_uint64(out_ptrs[1]),
            ctypes.c_uint64(out_ptrs[2]),
            ctypes.c_uint64(out_ptrs[3]),
            ctypes.c_uint32(m_tokens),
            ctypes.c_uint32(k_dim),
            ctypes.c_uint32(n_total),
            ctypes.c_uint32(seg0),
            ctypes.c_uint32(seg1),
            ctypes.c_uint32(seg2),
            ctypes.c_uint32(seg3),
            ctypes.c_float(float(eps)),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, 1),
            block=(eff_warps * 32, 1, 1),
            kernel_args=kernel_args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=False,
        )

        # Telemetry: saves RMSNorm launch + (len(segs)-1) GEMV launches + x_norm HBM round-trip!
        self._fused_rmsnorm_calls += 1
        self._total_outputs_emitted += len(segs)
        self._launches_saved += len(segs)  # 1 RMSNorm + (len(segs) - 1) extra GEMVs
        self._x_hbm_bytes_saved += (len(segs) + 1) * m_tokens * k_dim * int(x2d.element_size())

        return out_list[0] if split_sizes is None else tuple(out_list)

    def _multi_proj_cpu(
        self,
        x: Any,
        weight_fp8: Any,
        weight_scale: Any,
        *,
        bias: Any = None,
        split_sizes: Sequence[int] | None = None,
        outputs: Sequence[Any] | None = None,
        out_dtype: Any = None,
    ) -> Any:
        self._cpu_ref_calls += 1
        is_t = _is_torch_tensor(x)
        ref = ref_fp8_multi_proj_f64(
            x,
            weight_fp8,
            weight_scale,
            bias=bias,
            split_sizes=split_sizes,
        )
        if not is_t:
            if outputs is not None:
                ref_seq = (ref,) if split_sizes is None else ref
                for dst, src in zip(outputs, ref_seq):
                    dst[...] = src
                return outputs[0] if split_sizes is None else tuple(outputs)
            return ref
        torch = _get_torch()
        eff_dt = self._resolve_torch_out_dtype(x.dtype, out_dtype)
        ref_seq = (ref,) if split_sizes is None else ref
        t_outs: list[Any] = []
        for idx, arr in enumerate(ref_seq):
            t_val = torch.from_numpy(arr).to(device=x.device, dtype=eff_dt)
            if outputs is not None:
                outputs[idx].copy_(t_val)
                t_outs.append(outputs[idx])
            else:
                t_outs.append(t_val)
        return t_outs[0] if split_sizes is None else tuple(t_outs)

    def _fused_rmsnorm_multi_proj_cpu(
        self,
        x_raw: Any,
        gamma: Any,
        weight_fp8: Any,
        weight_scale: Any,
        *,
        eps: float = DEFAULT_RMS_EPS,
        add_one: bool = True,
        bias: Any = None,
        split_sizes: Sequence[int] | None = None,
        outputs: Sequence[Any] | None = None,
        x_norm_out: Any = None,
        out_dtype: Any = None,
    ) -> Any:
        self._cpu_ref_calls += 1
        is_t = _is_torch_tensor(x_raw)
        proj_ref, xn_ref = ref_fp8_fused_rmsnorm_multi_proj_f64(
            x_raw,
            gamma,
            weight_fp8,
            weight_scale,
            eps=eps,
            add_one=add_one,
            bias=bias,
            split_sizes=split_sizes,
            return_x_norm=True,
        )
        if not is_t:
            if x_norm_out is not None:
                x_norm_out[...] = xn_ref
            if outputs is not None:
                ref_seq = (proj_ref,) if split_sizes is None else proj_ref
                for dst, src in zip(outputs, ref_seq):
                    dst[...] = src
                return outputs[0] if split_sizes is None else tuple(outputs)
            return proj_ref
        torch = _get_torch()
        eff_dt = self._resolve_torch_out_dtype(x_raw.dtype, out_dtype)
        if x_norm_out is not None:
            x_norm_out.copy_(torch.from_numpy(xn_ref).to(device=x_norm_out.device, dtype=x_norm_out.dtype))
        ref_seq = (proj_ref,) if split_sizes is None else proj_ref
        t_outs: list[Any] = []
        for idx, arr in enumerate(ref_seq):
            t_val = torch.from_numpy(arr).to(device=x_raw.device, dtype=eff_dt)
            if outputs is not None:
                outputs[idx].copy_(t_val)
                t_outs.append(outputs[idx])
            else:
                t_outs.append(t_val)
        return t_outs[0] if split_sizes is None else tuple(t_outs)

    def run_bank(
        self,
        x: Any,
        bank: PackedFP8MultiProjBank,
        *,
        outputs: Sequence[Any] | None = None,
        out_dtype: Any = None,
        use_fused_rmsnorm: bool = False,
        x_norm_out: Any = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> tuple[Any, ...]:
        """Run a `PackedFP8MultiProjBank` in ONE kernel launch returning `(seg0, seg1, ...)`."""
        if use_fused_rmsnorm:
            if bank.rms_gamma is None:
                raise ValueError(
                    f"Layer {bank.layer_idx} bank has no rms_gamma bound for fused RMSNorm"
                )
            res = self.fused_rmsnorm_multi_proj(
                x,
                bank.rms_gamma,
                bank.weight_fp8,
                bank.weight_scale,
                eps=bank.rms_eps,
                add_one=bank.rms_add_one,
                bias=bank.bias,
                split_sizes=bank.segment_sizes,
                outputs=outputs,
                x_norm_out=x_norm_out,
                out_dtype=out_dtype,
                stream=stream,
                backend=backend,
            )
            return res if isinstance(res, tuple) else (res,)
        res = self.multi_proj(
            x,
            bank.weight_fp8,
            bank.weight_scale,
            bias=bank.bias,
            split_sizes=bank.segment_sizes,
            outputs=outputs,
            out_dtype=out_dtype,
            stream=stream,
            backend=backend,
        )
        return res if isinstance(res, tuple) else (res,)

    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        fuse_rmsnorm: bool = False,
        rms_add_one: bool = True,
        auto_compile: bool = False,
        bind_telemetry_method: bool = True,
        release_source_weights: bool = False,
        max_extra_vram_mib: float | None = None,
    ) -> dict[str, Any]:
        """Pack Qwen4 DeltaNet (`in_proj_*`) & Full-Attn (`q/k/v_proj`) banks onto `runtime`.

        Supports BOTH:
          - DeltaNet 2-proj layout `(in_proj_qkvz, in_proj_ba)`
          - DeltaNet 4-proj layout `(in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)`
          - Full-Attn 3-proj layout `(q_proj, k_proj, v_proj)`

        When `release_source_weights=True`, replaces each source `BlackwellFP8Linear`'s
        FP8 weight / scale / matching-dtype bias buffers with zero-copy contiguous
        row-slices (`bank.weight_fp8[off:off+n]`, `bank.weight_scale[off:off+n]`) of the
        packed bank so BOTH the fused 1-launch `.cubin` AND any individual `linear(x)`
        fallback share ONE physical GPU allocation (`net_extra_vram_mb == 0.0`!).
        When `max_extra_vram_mib` is set, enforces a strict cumulative net-extra-VRAM cap
        and skips any layer that would exceed the budget cleanly (zero OOM risk).
        """
        layers = _discover_qwen4_layers(runtime)
        banks: dict[int, PackedFP8MultiProjBank] = {}
        dn_count = 0
        fa_count = 0
        total_bank_bytes = 0
        total_released_bytes = 0
        cumulative_net_extra_bytes = 0
        skipped_vram_layers = 0
        total_projs_fused = 0
        any_cuda_released = False
        max_extra_bytes = (
            None
            if max_extra_vram_mib is None
            else int(max(0.0, float(max_extra_vram_mib)) * 1024.0 * 1024.0)
        )

        def _try_pack_layer(
            target_mod: Any,
            segs: Sequence[tuple[str, Any]],
            *,
            layer_idx: int,
            layer_kind: str,
            ln: Any,
        ) -> PackedFP8MultiProjBank | None:
            nonlocal total_bank_bytes, total_released_bytes, cumulative_net_extra_bytes
            nonlocal skipped_vram_layers, total_projs_fused, any_cuda_released
            rem_mib: float | None = None
            if max_extra_bytes is not None:
                rem_bytes = max(0, max_extra_bytes - cumulative_net_extra_bytes)
                rem_mib = rem_bytes / (1024.0 * 1024.0)
            try:
                bank = PackedFP8MultiProjBank.from_linears(
                    segs,
                    layer_idx=layer_idx,
                    layer_kind=layer_kind,
                    rms_norm=ln,
                    rms_add_one=rms_add_one,
                    release_source_weights=release_source_weights,
                    max_extra_vram_mib=rem_mib,
                )
            except MemoryError:
                skipped_vram_layers += 1
                return None
            banks[layer_idx] = bank
            setattr(target_mod, "_wave44b_fp8_multi_proj_bank", bank)
            setattr(target_mod, "_wave44b_fp8_multi_proj_engine", self)
            total_bank_bytes += bank.resident_bytes
            total_released_bytes += bank.released_source_bytes
            cumulative_net_extra_bytes += bank.net_extra_bytes
            total_projs_fused += len(segs)
            if (
                bank.source_weights_released
                and _is_torch_tensor(bank.weight_fp8)
                and bool(bank.weight_fp8.is_cuda)
            ):
                any_cuda_released = True
            return bank

        for idx, layer in enumerate(layers):
            ln = getattr(layer, "input_layernorm", None) if fuse_rmsnorm else None
            lin_attn = getattr(layer, "linear_attn", None)
            self_attn = getattr(layer, "self_attn", None)

            if lin_attn is not None:
                segs: list[tuple[str, Any]] = []
                if hasattr(lin_attn, "in_proj_qkvz") and hasattr(lin_attn, "in_proj_ba"):
                    segs = [
                        ("in_proj_qkvz", lin_attn.in_proj_qkvz),
                        ("in_proj_ba", lin_attn.in_proj_ba),
                    ]
                elif (
                    hasattr(lin_attn, "in_proj_qkv")
                    and hasattr(lin_attn, "in_proj_z")
                    and hasattr(lin_attn, "in_proj_b")
                    and hasattr(lin_attn, "in_proj_a")
                ):
                    segs = [
                        ("in_proj_qkv", lin_attn.in_proj_qkv),
                        ("in_proj_z", lin_attn.in_proj_z),
                        ("in_proj_b", lin_attn.in_proj_b),
                        ("in_proj_a", lin_attn.in_proj_a),
                    ]
                if segs:
                    packed = _try_pack_layer(
                        lin_attn, segs, layer_idx=idx, layer_kind="deltanet", ln=ln
                    )
                    if packed is not None:
                        dn_count += 1
                    continue

            if self_attn is not None:
                if (
                    hasattr(self_attn, "q_proj")
                    and hasattr(self_attn, "k_proj")
                    and hasattr(self_attn, "v_proj")
                ):
                    segs = [
                        ("q_proj", self_attn.q_proj),
                        ("k_proj", self_attn.k_proj),
                        ("v_proj", self_attn.v_proj),
                    ]
                    packed = _try_pack_layer(
                        self_attn, segs, layer_idx=idx, layer_kind="full_attn", ln=ln
                    )
                    if packed is not None:
                        fa_count += 1

        if any_cuda_released:
            gc.collect()
            try:
                torch = _get_torch()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        self._attached_deltanet_layers = dn_count
        self._attached_fullattn_layers = fa_count
        self._released_source_bytes = total_released_bytes
        self._net_extra_vram_bytes = cumulative_net_extra_bytes
        self._skipped_vram_budget_layers = skipped_vram_layers
        self._release_source_weights_enabled = bool(release_source_weights)

        setattr(runtime, "_wave44b_fused_fp8_multi_proj_engine", self)
        setattr(runtime, "_wave44b_layer_banks", banks)

        def _project_layer_inputs_fp8(
            layer_idx: int,
            x: Any,
            *,
            outputs: Sequence[Any] | None = None,
            out_dtype: Any = None,
            use_fused_rmsnorm: bool | None = None,
            x_norm_out: Any = None,
            stream: int | None = None,
            backend: str = "auto",
        ) -> tuple[Any, ...]:
            bank_l = banks[int(layer_idx)]
            do_rms = (
                bool(bank_l.rms_gamma is not None)
                if use_fused_rmsnorm is None
                else bool(use_fused_rmsnorm)
            )
            return self.run_bank(
                x,
                bank_l,
                outputs=outputs,
                out_dtype=out_dtype,
                use_fused_rmsnorm=do_rms,
                x_norm_out=x_norm_out,
                stream=stream,
                backend=backend,
            )

        setattr(runtime, "project_layer_inputs_fp8", _project_layer_inputs_fp8)
        if bind_telemetry_method:
            setattr(runtime, "fused_fp8_multi_proj_telemetry", self.telemetry)

        compiled_info: dict[str, Any] = {}
        if auto_compile:
            compiled_info = self.warmup()

        return {
            "version": VERSION,
            "profile": self.profile.name,
            "arch": self.profile.arch,
            "layers_discovered": len(layers),
            "deltanet_layers_packed": dn_count,
            "fullattn_layers_packed": fa_count,
            "total_layers_packed": dn_count + fa_count,
            "total_projections_fused": total_projs_fused,
            "fuse_rmsnorm": bool(fuse_rmsnorm),
            "release_source_weights": bool(release_source_weights),
            "max_extra_vram_mib": None if max_extra_vram_mib is None else float(max_extra_vram_mib),
            "packed_bank_mb": round(total_bank_bytes / (1024.0 * 1024.0), 3),
            "released_source_mb": round(total_released_bytes / (1024.0 * 1024.0), 3),
            "net_extra_vram_mb": round(cumulative_net_extra_bytes / (1024.0 * 1024.0), 3),
            "skipped_vram_budget_layers": skipped_vram_layers,
            "compiled": compiled_info,
        }

    def telemetry(self) -> dict[str, Any]:
        """Return structured engine telemetry (compiled stats, spill proof, launch savings)."""
        with self._lock:
            compiled_kernels: dict[str, dict[str, Any]] = {}
            all_zero_spill = True
            for (kname, arch, w_cta), art in self._artifacts.items():
                key = f"{kname}@{arch}_w{w_cta}"
                compiled_kernels[key] = {
                    "kernel_name": kname,
                    "arch": arch,
                    "warps_per_cta": w_cta,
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
                f"{kname}@{arch}_dev{dev_i}": lk.launch_count
                for (kname, arch, _w, dev_i), lk in self._loaded_kernels.items()
            }
        return {
            "version": VERSION,
            "profile": self.profile.to_dict(),
            "arch": self.profile.arch,
            "runtime_arches": dict(self._arch_by_device_index),
            "enforce_zero_spill": self.enforce_zero_spill,
            "all_compiled_zero_spill": all_zero_spill,
            "compiled_kernels": compiled_kernels,
            "loaded_kernel_launches": loaded_launches,
            "multi_proj_calls": self._multi_proj_calls,
            "fused_rmsnorm_calls": self._fused_rmsnorm_calls,
            "cpu_ref_calls": self._cpu_ref_calls,
            "total_outputs_emitted": self._total_outputs_emitted,
            "launches_saved": self._launches_saved,
            "x_hbm_bytes_saved": self._x_hbm_bytes_saved,
            "attached_deltanet_layers": self._attached_deltanet_layers,
            "attached_fullattn_layers": self._attached_fullattn_layers,
            "release_source_weights": self._release_source_weights_enabled,
            "released_source_bytes": self._released_source_bytes,
            "net_extra_vram_bytes": self._net_extra_vram_bytes,
            "skipped_vram_budget_layers": self._skipped_vram_budget_layers,
        }

    def close(self) -> None:
        """Clear local handles safely."""
        with self._lock:
            self._loaded_kernels.clear()


def _discover_qwen4_layers(runtime: Any) -> list[Any]:
    """Locate the transformer layer ModuleList on a Qwen4 runtime or HF model."""
    for chain in (
        ("model", "model", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur = runtime
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    return []


def attach_to_qwen4_runtime(
    runtime: Any,
    *,
    engine: BlackwellFusedFP8MultiProjEngine | None = None,
    profile: str | FP8MultiProjSiliconProfile | None = None,
    fuse_rmsnorm: bool = False,
    rms_add_one: bool = True,
    auto_compile: bool = False,
    bind_telemetry_method: bool = True,
    release_source_weights: bool = False,
    max_extra_vram_mib: float | None = None,
) -> dict[str, Any]:
    """Module-level convenience wrapper attaching `BlackwellFusedFP8MultiProjEngine` to `runtime`."""
    eng = engine if engine is not None else BlackwellFusedFP8MultiProjEngine(profile=profile)
    return eng.attach_to_qwen4_runtime(
        runtime,
        fuse_rmsnorm=fuse_rmsnorm,
        rms_add_one=rms_add_one,
        auto_compile=auto_compile,
        bind_telemetry_method=bind_telemetry_method,
        release_source_weights=release_source_weights,
        max_extra_vram_mib=max_extra_vram_mib,
    )


# =============================================================================
# Section 7: Live 40-Layer Qwen4 Benchmark (< 512 MiB VRAM, CUDAGraph 0.0 Diff!)
# =============================================================================
def benchmark_40l_fp8_multi_proj(
    *,
    engine: BlackwellFusedFP8MultiProjEngine | None = None,
    profile: str | FP8MultiProjSiliconProfile | None = "auto",
    m_tokens: int = 1,
    hidden_size: int = QWEN4_HIDDEN_SIZE,
    deltanet_layers: int = QWEN4_DELTANET_LAYERS,
    fullattn_layers: int = QWEN4_FULLATTN_LAYERS,
    io_dtype: str = "bf16",
    warmup_iters: int = 10,
    bench_iters: int = 40,
    graph_replay_steps: int = 32,
    device: Any = "cuda:0",
) -> dict[str, Any]:
    """Live 40-layer Qwen4 (`30` DeltaNet `[8192+64]` + `10` Full-Attn `[4096+4096+512+512]`)
    benchmark comparing:
      1. Separate PyTorch BF16 `F.linear` + `torch.split().contiguous()` + RMSNorm
      2. Separate PyTorch FP8 dequant + `F.linear` + `torch.split().contiguous()`
      3. Wave 44B 1-launch Fused FP8 Multi-Proj `.cubin` (stream & `CUDAGraph`)
      4. Wave 44B 1-launch Fused RMSNorm + FP8 Multi-Proj `.cubin` (`CUDAGraph`)

    Uses an L2-thrashing cold weight pool (`> 2x L2` cache size on RTX 5090 and `> 4x L2`
    on DGX Spark) while staying strictly `< 512 MiB` peak VRAM!
    """
    torch = _get_torch()
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmark_40l_fp8_multi_proj")

    dev = torch.device(device)
    owns_engine = engine is None
    eng = engine if engine is not None else BlackwellFusedFP8MultiProjEngine(profile=profile)
    prof = eng.profile

    eff_dtype = torch.bfloat16 if str(io_dtype).strip().lower() in ("bf16", "bfloat16") else torch.float32
    m = int(m_tokens)
    k = int(hidden_size)
    dn_splits = (QWEN4_DELTANET_QKVZ_DIM, QWEN4_DELTANET_BA_DIM)
    fa_splits = (
        QWEN4_FULLATTN_Q_DIM,
        QWEN4_FULLATTN_G_DIM,
        QWEN4_FULLATTN_K_DIM,
        QWEN4_FULLATTN_V_DIM,
    )
    dn_n = sum(dn_splits)  # 8256
    fa_n = sum(fa_splits)  # 9216
    dn_pool = int(prof.bench_deltanet_pool)
    fa_pool = int(prof.bench_fullattn_pool)

    # Interleaved Qwen4 3:1 schedule (3 DeltaNet + 1 Full-Attn repeated 10x = 40 layers!)
    schedule: list[tuple[str, int]] = []
    dn_i = 0
    fa_i = 0
    while dn_i < deltanet_layers or fa_i < fullattn_layers:
        for _ in range(3):
            if dn_i < deltanet_layers:
                schedule.append(("dn", dn_i % dn_pool))
                dn_i += 1
        if fa_i < fullattn_layers:
            schedule.append(("fa", fa_i % fa_pool))
            fa_i += 1

    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    mem_start = int(torch.cuda.memory_allocated(dev))

    no_grad_ctx = torch.no_grad()
    no_grad_ctx.__enter__()
    try:
        eng.warmup(device=dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(2026044)

        x_raw = torch.randn((m, k), generator=gen, device=dev, dtype=eff_dtype) * 0.5
        gamma_dn = torch.randn((k,), generator=gen, device=dev, dtype=torch.float32) * 0.05
        gamma_fa = torch.randn((k,), generator=gen, device=dev, dtype=torch.float32) * 0.05

        def _rms_torch(x_in: Any, g_w: Any) -> Any:
            xf = x_in.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + DEFAULT_RMS_EPS)
            return ((xf * inv) * (1.0 + g_w.float())).to(eff_dtype)

        x_norm = _rms_torch(x_raw, gamma_dn)

        # ---- Allocate Both Cold L2-Thrashing Pools Simultaneously (< 400 MiB Total!) ----
        # Co-residency allows interleaved back-to-back timing across all baselines and fused
        # cubins in the exact same GPU boost/load regime (zero cross-phase contention skew!).
        bf16_dn_pool = max(1, (dn_pool + 1) // 2)
        bf16_fa_pool = max(1, (fa_pool + 1) // 2)
        bf16_dn_w = [
            (torch.randn((dn_n, k), generator=gen, device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
            for _ in range(bf16_dn_pool)
        ]
        bf16_fa_w = [
            (torch.randn((fa_n, k), generator=gen, device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
            for _ in range(bf16_fa_pool)
        ]

        def _make_fp8_bank(rows: int) -> tuple[Any, Any]:
            # Construct valid non-NaN FP8 bytes directly in uint8 to keep peak VRAM tiny!
            raw_u8 = torch.randint(0, 126, (rows, k), generator=gen, device=dev, dtype=torch.uint8)
            sign_u8 = torch.randint(0, 2, (rows, k), generator=gen, device=dev, dtype=torch.uint8) << 7
            raw_u8.bitwise_or_(sign_u8)
            del sign_u8
            w_fp8 = raw_u8.view(torch.float8_e4m3fn).contiguous()
            w_sc = (torch.rand((rows,), generator=gen, device=dev, dtype=torch.float32) * 0.002 + 0.0005).contiguous()
            return w_fp8, w_sc

        fp8_dn = [_make_fp8_bank(dn_n) for _ in range(dn_pool)]
        fp8_fa = [_make_fp8_bank(fa_n) for _ in range(fa_pool)]

        # Pre-allocated static output buffers for zero-alloc CUDAGraph capture & replay!
        dn_outs = tuple(torch.empty((m, s), dtype=eff_dtype, device=dev) for s in dn_splits)
        fa_outs = tuple(torch.empty((m, s), dtype=eff_dtype, device=dev) for s in fa_splits)

        def _run_sep_bf16_eager(include_rms: bool) -> Any:
            last = None
            for kind, pidx in schedule:
                if kind == "dn":
                    w_all = bf16_dn_w[pidx % bf16_dn_pool]
                    xin = _rms_torch(x_raw, gamma_dn) if include_rms else x_norm
                    w_qkvz = w_all[: QWEN4_DELTANET_QKVZ_DIM]
                    w_ba = w_all[QWEN4_DELTANET_QKVZ_DIM :]
                    y0 = F.linear(xin.to(torch.bfloat16), w_qkvz)
                    y1 = F.linear(xin.to(torch.bfloat16), w_ba)
                    last = (y0, y1)
                else:
                    w_all = bf16_fa_w[pidx % bf16_fa_pool]
                    xin = _rms_torch(x_raw, gamma_fa) if include_rms else x_norm
                    w_qg = w_all[: QWEN4_FULLATTN_QG_DIM]
                    w_k = w_all[QWEN4_FULLATTN_QG_DIM : QWEN4_FULLATTN_QG_DIM + QWEN4_FULLATTN_K_DIM]
                    w_v = w_all[QWEN4_FULLATTN_QG_DIM + QWEN4_FULLATTN_K_DIM :]
                    qg = F.linear(xin.to(torch.bfloat16), w_qg)
                    q_s, g_s = torch.split(qg, [QWEN4_FULLATTN_Q_DIM, QWEN4_FULLATTN_G_DIM], dim=-1)
                    last = (q_s.contiguous(), g_s.contiguous(), F.linear(xin.to(torch.bfloat16), w_k), F.linear(xin.to(torch.bfloat16), w_v))
            return last

        # Separate PyTorch FP8 baseline (dequant + separate F.linear + split.contiguous())
        def _run_sep_fp8_torch_eager() -> Any:
            last = None
            for kind, pidx in schedule:
                if kind == "dn":
                    wf, ws = fp8_dn[pidx]
                    w0 = wf[: QWEN4_DELTANET_QKVZ_DIM].to(eff_dtype) * ws[: QWEN4_DELTANET_QKVZ_DIM].to(eff_dtype).unsqueeze(1)
                    w1 = wf[QWEN4_DELTANET_QKVZ_DIM :].to(eff_dtype) * ws[QWEN4_DELTANET_QKVZ_DIM :].to(eff_dtype).unsqueeze(1)
                    last = (F.linear(x_norm, w0), F.linear(x_norm, w1))
                else:
                    wf, ws = fp8_fa[pidx]
                    w_qg = wf[: QWEN4_FULLATTN_QG_DIM].to(eff_dtype) * ws[: QWEN4_FULLATTN_QG_DIM].to(eff_dtype).unsqueeze(1)
                    w_k = wf[QWEN4_FULLATTN_QG_DIM : QWEN4_FULLATTN_QG_DIM + QWEN4_FULLATTN_K_DIM].to(eff_dtype) * ws[QWEN4_FULLATTN_QG_DIM : QWEN4_FULLATTN_QG_DIM + QWEN4_FULLATTN_K_DIM].to(eff_dtype).unsqueeze(1)
                    w_v = wf[QWEN4_FULLATTN_QG_DIM + QWEN4_FULLATTN_K_DIM :].to(eff_dtype) * ws[QWEN4_FULLATTN_QG_DIM + QWEN4_FULLATTN_K_DIM :].to(eff_dtype).unsqueeze(1)
                    qg = F.linear(x_norm, w_qg)
                    qs, gs = torch.split(qg, [QWEN4_FULLATTN_Q_DIM, QWEN4_FULLATTN_G_DIM], dim=-1)
                    last = (qs.contiguous(), gs.contiguous(), F.linear(x_norm, w_k), F.linear(x_norm, w_v))
            return last

        def _run_cubin_multi_proj() -> None:
            for kind, pidx in schedule:
                if kind == "dn":
                    wf, ws = fp8_dn[pidx]
                    eng.multi_proj(
                        x_norm, wf, ws, split_sizes=dn_splits, outputs=dn_outs, out_dtype=eff_dtype, backend="cuda"
                    )
                else:
                    wf, ws = fp8_fa[pidx]
                    eng.multi_proj(
                        x_norm, wf, ws, split_sizes=fa_splits, outputs=fa_outs, out_dtype=eff_dtype, backend="cuda"
                    )

        def _run_cubin_fused_rmsnorm() -> None:
            for kind, pidx in schedule:
                if kind == "dn":
                    wf, ws = fp8_dn[pidx]
                    eng.fused_rmsnorm_multi_proj(
                        x_raw, gamma_dn, wf, ws, eps=DEFAULT_RMS_EPS, add_one=True,
                        split_sizes=dn_splits, outputs=dn_outs, out_dtype=eff_dtype, backend="cuda",
                    )
                else:
                    wf, ws = fp8_fa[pidx]
                    eng.fused_rmsnorm_multi_proj(
                        x_raw, gamma_fa, wf, ws, eps=DEFAULT_RMS_EPS, add_one=True,
                        split_sizes=fa_splits, outputs=fa_outs, out_dtype=eff_dtype, backend="cuda",
                    )

        # Warmup all paths
        for _ in range(warmup_iters):
            _run_sep_bf16_eager(include_rms=False)
            _run_sep_bf16_eager(include_rms=True)
            _run_sep_fp8_torch_eager()
            _run_cubin_multi_proj()
            _run_cubin_fused_rmsnorm()
        torch.cuda.synchronize(dev)

        # Capture & verify 32-step CUDAGraph bit-exact `0.0` diff for Kernel 1
        _run_cubin_multi_proj()
        torch.cuda.synchronize(dev)
        ref_dn = tuple(t.clone() for t in dn_outs)
        ref_fa = tuple(t.clone() for t in fa_outs)

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            _run_cubin_multi_proj()
        torch.cuda.synchronize(dev)

        g1_max_diff = 0.0
        for _ in range(graph_replay_steps):
            g1.replay()
        torch.cuda.synchronize(dev)
        for a, b in zip(dn_outs, ref_dn):
            g1_max_diff = max(g1_max_diff, float((a - b).abs().max().item()))
        for a, b in zip(fa_outs, ref_fa):
            g1_max_diff = max(g1_max_diff, float((a - b).abs().max().item()))

        # Capture & verify 32-step CUDAGraph bit-exact `0.0` diff for Kernel 2 (Fused RMSNorm)
        _run_cubin_fused_rmsnorm()
        torch.cuda.synchronize(dev)
        ref_dn2 = tuple(t.clone() for t in dn_outs)
        ref_fa2 = tuple(t.clone() for t in fa_outs)

        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            _run_cubin_fused_rmsnorm()
        torch.cuda.synchronize(dev)

        g2_max_diff = 0.0
        for _ in range(graph_replay_steps):
            g2.replay()
        torch.cuda.synchronize(dev)
        for a, b in zip(dn_outs, ref_dn2):
            g2_max_diff = max(g2_max_diff, float((a - b).abs().max().item()))
        for a, b in zip(fa_outs, ref_fa2):
            g2_max_diff = max(g2_max_diff, float((a - b).abs().max().item()))

        # Interleaved micro-rounds eliminate cross-phase background GPU contention!
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        n_rounds = 4
        per_round = max(2, bench_iters // n_rounds)

        def _time_one(fn: Any) -> float:
            ev_s.record()
            for _ in range(per_round):
                fn()
            ev_e.record()
            torch.cuda.synchronize(dev)
            return (ev_s.elapsed_time(ev_e) * 1000.0) / float(per_round)

        samples_bf16: list[float] = []
        samples_bf16_rms: list[float] = []
        samples_fp8: list[float] = []
        samples_k1_eager: list[float] = []
        samples_k1_graph: list[float] = []
        samples_k2_graph: list[float] = []

        for _ in range(n_rounds):
            samples_bf16.append(_time_one(lambda: _run_sep_bf16_eager(include_rms=False)))
            samples_k1_graph.append(_time_one(g1.replay))
            samples_bf16_rms.append(_time_one(lambda: _run_sep_bf16_eager(include_rms=True)))
            samples_k2_graph.append(_time_one(g2.replay))
            samples_fp8.append(_time_one(_run_sep_fp8_torch_eager))
            samples_k1_eager.append(_time_one(_run_cubin_multi_proj))

        # Use median across interleaved rounds (robust to single-round background bursts)
        def _med(vals: list[float]) -> float:
            s = sorted(vals)
            mid = len(s) // 2
            return 0.5 * (s[mid - 1] + s[mid]) if (len(s) % 2 == 0) else s[mid]

        sep_bf16_eager_us = _med(samples_bf16)
        sep_bf16_rms_eager_us = _med(samples_bf16_rms)
        sep_fp8_eager_us = _med(samples_fp8)
        cubin_eager_us = _med(samples_k1_eager)
        cubin_graph_us = _med(samples_k1_graph)
        cubin_rms_graph_us = _med(samples_k2_graph)

        peak_delta_bytes = max(0, int(torch.cuda.max_memory_allocated(dev)) - mem_start)
        peak_vram_mb = peak_delta_bytes / (1024.0 * 1024.0)
        total_fp8_bytes = (deltanet_layers * dn_n + fullattn_layers * fa_n) * (k + 4)
        eff_gb_s = (total_fp8_bytes / (cubin_graph_us * 1e-6)) / 1e9
        eff_rms_gb_s = (total_fp8_bytes / (cubin_rms_graph_us * 1e-6)) / 1e9

        return {
            "version": VERSION,
            "profile": prof.name,
            "arch": eng._resolve_runtime_arch(dev),
            "m_tokens": m,
            "hidden_size": k,
            "deltanet_layers": deltanet_layers,
            "fullattn_layers": fullattn_layers,
            "io_dtype": str(io_dtype),
            "fp8_pool_mb": round((dn_pool * dn_n * k + fa_pool * fa_n * k) / (1024.0 * 1024.0), 2),
            "sep_bf16_eager_40l_us": round(sep_bf16_eager_us, 2),
            "sep_bf16_rms_eager_40l_us": round(sep_bf16_rms_eager_us, 2),
            "sep_fp8_torch_eager_40l_us": round(sep_fp8_eager_us, 2),
            "cubin_multi_proj_eager_40l_us": round(cubin_eager_us, 2),
            "cubin_multi_proj_graph_40l_us": round(cubin_graph_us, 2),
            "cubin_fused_rmsnorm_graph_40l_us": round(cubin_rms_graph_us, 2),
            "speedup_vs_bf16_sep_x": round(sep_bf16_eager_us / max(cubin_graph_us, 1e-6), 2),
            "speedup_vs_bf16_rms_sep_x": round(sep_bf16_rms_eager_us / max(cubin_rms_graph_us, 1e-6), 2),
            "speedup_vs_fp8_torch_sep_x": round(sep_fp8_eager_us / max(cubin_graph_us, 1e-6), 2),
            "effective_gb_s": round(eff_gb_s, 1),
            "effective_fused_rms_gb_s": round(eff_rms_gb_s, 1),
            "cudagraph_32step_max_diff_k1": g1_max_diff,
            "cudagraph_32step_max_diff_k2": g2_max_diff,
            "peak_vram_mb": round(peak_vram_mb, 2),
        }
    finally:
        no_grad_ctx.__exit__(None, None, None)
        if owns_engine:
            eng.close()


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BlackwellCubinAssembler",
    "BlackwellCubinError",
    "BlackwellFusedFP8MultiProjEngine",
    "BlackwellPTXAssembler",
    "CompiledCubinArtifact",
    "CUDADriverError",
    "DEFAULT_RMS_EPS",
    "DTYPE_BF16",
    "DTYPE_FP32",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "FLAG_BIAS_BF16",
    "FLAG_GAMMA_BF16",
    "FLAG_HAS_BIAS",
    "FLAG_OUT_BF16",
    "FLAG_RMS_ADD_ONE",
    "FLAG_WRITE_XNORM",
    "FLAG_XNORM_OUT_BF16",
    "FLAG_X_BF16",
    "FP8MultiProjSiliconProfile",
    "FP8_E4M3_MAX",
    "FP8_SCALE_FLOOR",
    "InvalidCubinError",
    "KERNEL_FUSED_RMSNORM_MULTI_PROJ",
    "KERNEL_MULTI_PROJ",
    "LoadedCubinKernel",
    "MAX_OUTPUT_SEGMENTS",
    "MULTI_PROJ_CUBIN_KERNELS",
    "MULTI_PROJ_PROFILES",
    "M_TILE_MAX",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "PackedFP8MultiProjBank",
    "QWEN4_DELTANET_BA_DIM",
    "QWEN4_DELTANET_LAYERS",
    "QWEN4_DELTANET_QKVZ_DIM",
    "QWEN4_DELTANET_TOTAL_DIM",
    "QWEN4_FULLATTN_G_DIM",
    "QWEN4_FULLATTN_K_DIM",
    "QWEN4_FULLATTN_LAYERS",
    "QWEN4_FULLATTN_QG_DIM",
    "QWEN4_FULLATTN_Q_DIM",
    "QWEN4_FULLATTN_TOTAL_DIM",
    "QWEN4_FULLATTN_V_DIM",
    "QWEN4_HIDDEN_SIZE",
    "QWEN4_NUM_LAYERS",
    "ROWS_PER_WARP",
    "SMEM_X_BYTES",
    "SUPPORTED_WARPS_PER_CTA",
    "TILE_K",
    "VERSION",
    "arch_for_compute_capability",
    "attach_to_qwen4_runtime",
    "benchmark_40l_fp8_multi_proj",
    "dequantize_fp8_e4m3fn_np",
    "detect_blackwell_arch",
    "discover_ptxas",
    "emit_fp8_fused_rmsnorm_multi_proj_ptx",
    "emit_fp8_multi_proj_gemv_ptx",
    "emit_multi_proj_kernel_ptx",
    "estimate_40l_multi_proj_roofline",
    "is_cuda_visible_env_enabled",
    "quantize_fp8_e4m3fn_per_row_np",
    "ref_fp8_fused_rmsnorm_multi_proj_f64",
    "ref_fp8_multi_proj_f64",
    "select_multi_proj_profile",
    "validate_cubin_elf",
]
