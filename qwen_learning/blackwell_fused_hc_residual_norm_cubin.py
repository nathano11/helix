"""Wave 42B: Single-Launch Fused 4-Stream Hyper-Connection (`hc_residual`) + Qwen4
Zero-Centered RMSNorm + Dynamic OCP FP8-E4M3fn Quantize `.cubin` Engine
(`sm_120a` RTX 5090 + `sm_121a` DGX Spark, `0 B` Register Spill).

Eliminates the #2 decode wall exposed by live `POST /v1/profile_decode` on RTX 5090
(`Qwen4-35B-A3B-E8`: `hc_residual` consumes `12.79%` / `29.6 ms` eager across `121`
separate PyTorch calls/tok) by collapsing 4-stream Hyper-Connection pre-mixing,
Qwen4 zero-centered `(1 + gamma)` or standard `gamma` RMSNorm, per-token dynamic
OCP FP8-E4M3fn quantization, and post-sublayer 4-stream gated residual mixing into
TWO zero-spill, `CUDAGraph`-capturable Blackwell `.cubin` kernels:

  1. `hlx_fused_hc4_pre_rmsnorm_fp8_f32`:
       Reads `H[B, 4, D]` (4 hyper-connection streams, FP32 or BF16) ONCE from DRAM,
       computes exact 4-stream convex/learned pre-mix
           x_in[b, d] = sum_{s=0..3} alpha[s] * H[b, s, d]
       (supporting both shared `alpha[4]` and per-token `alpha[B, 4]`), computes exact
       warp-reduced FP32 inverse RMS `inv_rms = 1 / sqrt(mean(x_in^2) + eps)`, applies
       Qwen4 zero-centered `(1 + gamma)` OR standard `gamma` RMSNorm, writes FP32/BF16
       `x_norm[B, D]`, and optionally computes per-token dynamically scaled OCP
       FP8-E4M3fn (`q_u8[B, D]`, `row_scale_f32[B]`) directly from register-resident
       `x_norm` using native Blackwell `cvt.rn.satfinite.e4m3x2.f32` (`1` DRAM read
       pass for `D <= 2048`, `0 B` lmem spill, supports `B = 1..32` tree-spec & any
       `B >= 1`, `D >= 1`).

  2. `hlx_fused_hc4_post_residual_f32`:
       Reads `H[B, 4, D]`, `sublayer_out[B, D]`, `beta[4]` (or `beta[B, 4]`), and
       either full `4x4` mixing matrix `M_res[4, 4]` (or `M_res[B, 4, 4]`) OR diagonal
       residual weights `diag[4]` / identity `I_4`, updating ALL 4 streams
           H_next[b, s, d] = sum_{j=0..3} M_res[s, j] * H[b, j, d]
                             + beta[s] * sublayer_out[b, d]
       in ONE vectorized `v4` launch (`0 B` SMEM, `0` barriers, `0 B` lmem spill,
       100% race-free true in-place `H_out == H_in` AND ping-pong `H_out != H_in`,
       `CUDAGraph`-capturable!).

Composes directly with `BlackwellCubinAssembler` (`BlackwellPTXAssembler`) and
`DirectCUDADriverExecutor` (`nvcuda.dll` / `libcuda.so.1`) with separate RTX 5090
(`sm_120a`, PTX 8.7) and DGX Spark (`sm_121a`, PTX 8.8) silicon profiles, drop-in
`FusedHCResidualNormEngine.attach_to_qwen4_runtime(runtime)` + `telemetry()`,
strictly lazy `torch`/`numpy` imports (`torch`, `triton`, `transformers` never in
`sys.modules` on import), exact FP64 CPU reference paths, strict LF (`CR=0`), and
zero unregistered env tokens.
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

# Canonical Wave 42 alias composing directly with `BlackwellPTXAssembler`
BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Constants & Hardware Profiles (strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave42b-blackwell-fused-hc-residual-norm-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

HC_NUM_STREAMS: int = 4
QWEN4_HIDDEN_SIZE: int = 2048
QWEN4_NUM_LAYERS: int = 40
QWEN4_HC_CALLS_PER_TOKEN: int = 121
FAST_PATH_MAX_D: int = 2048
PRE_THREADS_PER_BLOCK: int = 256

# OCP FP8 E4M3fn exact dynamic quantization constants
FP8_E4M3_MAX: float = 448.0
FP8_SCALE_FLOOR: float = 1e-12

# Dtype codes passed to PTX kernels
DTYPE_FP32: int = 0
DTYPE_BF16: int = 1

# Kernel 1 (`hlx_fused_hc4_pre_rmsnorm_fp8_f32`) flag bitmasks
PRE_FLAG_ADD_ONE: int = 1 << 0
PRE_FLAG_EMIT_FP8: int = 1 << 1
PRE_FLAG_ALPHA_PER_TOKEN: int = 1 << 2

# Kernel 2 (`hlx_fused_hc4_post_residual_f32`) flag bitmasks
POST_FLAG_DIAGONAL_MRES: int = 1 << 0
POST_FLAG_BETA_PER_TOKEN: int = 1 << 1
POST_FLAG_MRES_PER_TOKEN: int = 1 << 2

HC_RESIDUAL_NORM_KERNELS: tuple[str, ...] = (
    "hlx_fused_hc4_pre_rmsnorm_fp8_f32",
    "hlx_fused_hc4_post_residual_f32",
)
_HC_KERNEL_SET: frozenset[str] = frozenset(HC_RESIDUAL_NORM_KERNELS)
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


# =============================================================================
# Section 1: Dual-Silicon Hardware Profiles (`sm_120a` & `sm_121a`)
# =============================================================================
@dataclass(frozen=True)
class HCResidualNormProfile:
    """Silicon-specific profile for fused 4-stream HC residual + RMSNorm + FP8 `.cubin`."""

    name: str
    arch: str
    ptx_version: str
    sm_count: int
    l2_cache_mb: int
    hbm_bandwidth_gbps: float
    pre_block_x: int
    post_block_x: int
    max_tree_batch: int
    prefer_in_place_post: bool
    prefer_fp8_activation: bool
    max_scratch_mb: float
    enforce_zero_spill: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "ptx_version": self.ptx_version,
            "sm_count": self.sm_count,
            "l2_cache_mb": self.l2_cache_mb,
            "hbm_bandwidth_gbps": self.hbm_bandwidth_gbps,
            "pre_block_x": self.pre_block_x,
            "post_block_x": self.post_block_x,
            "max_tree_batch": self.max_tree_batch,
            "prefer_in_place_post": self.prefer_in_place_post,
            "prefer_fp8_activation": self.prefer_fp8_activation,
            "max_scratch_mb": self.max_scratch_mb,
            "enforce_zero_spill": self.enforce_zero_spill,
        }


PROFILE_RTX5090 = HCResidualNormProfile(
    name="rtx5090_sm120a",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    sm_count=170,
    l2_cache_mb=96,
    hbm_bandwidth_gbps=3352.0,
    pre_block_x=PRE_THREADS_PER_BLOCK,
    post_block_x=128,
    max_tree_batch=32,
    prefer_in_place_post=True,
    prefer_fp8_activation=True,
    max_scratch_mb=12.0,
    enforce_zero_spill=True,
)

PROFILE_DGX_SPARK = HCResidualNormProfile(
    name="dgx_spark_sm121a",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    sm_count=48,
    l2_cache_mb=24,
    hbm_bandwidth_gbps=273.0,
    pre_block_x=PRE_THREADS_PER_BLOCK,
    post_block_x=256,
    max_tree_batch=32,
    prefer_in_place_post=True,
    prefer_fp8_activation=True,
    max_scratch_mb=12.0,
    enforce_zero_spill=True,
)

SILICON_PROFILES: dict[str, HCResidualNormProfile] = {
    "rtx5090": PROFILE_RTX5090,
    "rtx5090_sm120a": PROFILE_RTX5090,
    "sm_120a": PROFILE_RTX5090,
    "sm_120": PROFILE_RTX5090,
    "dgx_spark": PROFILE_DGX_SPARK,
    "dgx_spark_sm121a": PROFILE_DGX_SPARK,
    "spark": PROFILE_DGX_SPARK,
    "gb10": PROFILE_DGX_SPARK,
    "sm_121a": PROFILE_DGX_SPARK,
    "sm_121": PROFILE_DGX_SPARK,
}


def select_hc_silicon_profile(
    profile_or_arch: str | HCResidualNormProfile | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> HCResidualNormProfile:
    """Resolve the Blackwell silicon profile (`sm_120a` RTX 5090 vs `sm_121a` DGX Spark)."""
    if isinstance(profile_or_arch, HCResidualNormProfile):
        return profile_or_arch
    if profile_or_arch is not None:
        key = str(profile_or_arch).strip().lower()
        if key in SILICON_PROFILES:
            return SILICON_PROFILES[key]
        if key in _SUPPORTED_ARCH_SET:
            ptx_v = select_ptx_version_for_arch(key)
            return HCResidualNormProfile(
                name=f"custom_{key}",
                arch=key,
                ptx_version=ptx_v,
                sm_count=PROFILE_RTX5090.sm_count,
                l2_cache_mb=PROFILE_RTX5090.l2_cache_mb,
                hbm_bandwidth_gbps=PROFILE_RTX5090.hbm_bandwidth_gbps,
                pre_block_x=PRE_THREADS_PER_BLOCK,
                post_block_x=128,
                max_tree_batch=32,
                prefer_in_place_post=True,
                prefer_fp8_activation=True,
                max_scratch_mb=12.0,
                enforce_zero_spill=True,
            )
        raise ValueError(
            f"Unsupported profile/arch {profile_or_arch!r}; expected one of "
            f"{sorted(SILICON_PROFILES)} or {SUPPORTED_SM_ARCHS}"
        )
    if compute_capability is not None:
        maj, min_cc = int(compute_capability[0]), int(compute_capability[1])
        if (maj, min_cc) == (12, 1):
            return PROFILE_DGX_SPARK
        if (maj, min_cc) == (12, 0):
            return PROFILE_RTX5090
    return PROFILE_RTX5090


def get_dual_os_driver_candidates(
    platform_name: str | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return ordered `(library_name, loader_kind)` candidates for Windows & Linux/ARM64."""
    plat = (platform_name or sys.platform).lower()
    if plat == "win32" or plat.startswith("win"):
        return (("nvcuda.dll", "WinDLL"),)
    if plat.startswith("linux"):
        return (
            ("libcuda.so.1", "CDLL"),
            ("/usr/lib/aarch64-linux-gnu/libcuda.so.1", "CDLL"),
            ("/usr/lib/x86_64-linux-gnu/libcuda.so.1", "CDLL"),
            ("/usr/local/cuda/lib64/libcuda.so.1", "CDLL"),
            ("libcuda.so", "CDLL"),
        )
    return (("libcuda.dylib", "CDLL"),)


class _DualOSFastHCExecutor(DirectCUDADriverExecutor):
    """Dual-OS `DirectCUDADriverExecutor` (`nvcuda.dll` / `libcuda.so.1`) with fast launch."""

    def __init__(self, *, assembler: BlackwellPTXAssembler | None = None) -> None:
        super().__init__(assembler=assembler)
        self._cu_launch_fn: Any = None

    def _load_driver_library(self) -> Any:
        if self._driver_probed:
            return self._lib
        self._driver_probed = True
        for name, loader_kind in get_dual_os_driver_candidates():
            loader = (
                ctypes.WinDLL
                if (loader_kind == "WinDLL" and hasattr(ctypes, "WinDLL"))
                else ctypes.CDLL
            )
            try:
                lib = loader(name)
                self._bind_driver_functions(lib)
                self._lib = lib
                self._library_name = name
                self._cu_launch_fn = self._resolve_fn(lib, "cuLaunchKernel")
                return lib
            except OSError:
                continue
        self._lib = None
        return None

    def launch_fast(
        self,
        loaded: LoadedCubinKernel,
        gx: int,
        gy: int,
        gz: int,
        bx: int,
        by: int,
        bz: int,
        param_ptrs: Any,
        stream_handle: int,
        *,
        shared_mem_bytes: int = 0,
        synchronize: bool = False,
    ) -> None:
        """Direct `cuLaunchKernel` dispatch (`CUDAGraph`-capturable, zero host syncs)."""
        fn = self._cu_launch_fn
        if fn is None or not self._driver_initialized:
            lib = self._ensure_driver_init()
            fn = self._resolve_fn(lib, "cuLaunchKernel")
            self._cu_launch_fn = fn
        rc = fn(
            loaded.function_handle,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            shared_mem_bytes,
            stream_handle,
            param_ptrs,
            None,
        )
        if rc != CUDA_SUCCESS:
            self._check("cuLaunchKernel", rc)
        loaded.launch_count += 1
        if synchronize:
            self.synchronize_stream(stream_handle)


# =============================================================================
# Section 2: Shared Blackwell PTX 8.7/8.8 Building Blocks (`0 B` Spill)
# =============================================================================
def _emit_warp_bfly_sum_f32(
    f_acc: str, r_tmp: str, r_peer: str, f_peer: str, offsets: tuple[int, ...] = (16, 8, 4, 2, 1)
) -> list[str]:
    """Emit warp-shuffle FP32 sum butterfly reduction (`0 B` SMEM, `0` barriers)."""
    lines: list[str] = []
    for off in offsets:
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    add.rn.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_warp_bfly_max_f32(
    f_val: str, r_tmp: str, r_peer: str, f_peer: str, offsets: tuple[int, ...] = (16, 8, 4, 2, 1)
) -> list[str]:
    """Emit warp-shuffle FP32 max butterfly reduction (`0 B` SMEM, `0` barriers)."""
    lines: list[str] = []
    for off in offsets:
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_val};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    max.f32 {f_val}, {f_val}, {f_peer};",
            ]
        )
    return lines


def _emit_load_v4_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_dsts: tuple[str, str, str, str],
    lbl: str,
) -> list[str]:
    """Load 4 contiguous FP32 (`v4.f32`) or BF16 (`v2.u32`) values into FP32 registers."""
    f0, f1, f2, f3 = f_dsts
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    ld.global.v4.f32 {{{f0}, {f1}, {f2}, {f3}}}, [%rd_t0];",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        "    ld.global.v2.u32 {%r_b0, %r_b1}, [%rd_t0];",
        "    shl.b32 %r_t0, %r_b0, 16;",
        "    and.b32 %r_t1, %r_b0, 0xffff0000;",
        "    shl.b32 %r_t2, %r_b1, 16;",
        "    and.b32 %r_t3, %r_b1, 0xffff0000;",
        f"    mov.b32 {f0}, %r_t0;",
        f"    mov.b32 {f1}, %r_t1;",
        f"    mov.b32 {f2}, %r_t2;",
        f"    mov.b32 {f3}, %r_t3;",
        f"{lbl}_DONE:",
    ]


def _emit_store_v4_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_srcs: tuple[str, str, str, str],
    lbl: str,
) -> list[str]:
    """Store 4 FP32 registers as contiguous FP32 (`v4.f32`) or BF16 (`v2.u32`)."""
    f0, f1, f2, f3 = f_srcs
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    st.global.v4.f32 [%rd_t0], {{{f0}, {f1}, {f2}, {f3}}};",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    cvt.rn.bf16.f32 %h0, {f0};",
        f"    cvt.rn.bf16.f32 %h1, {f1};",
        f"    cvt.rn.bf16.f32 %h2, {f2};",
        f"    cvt.rn.bf16.f32 %h3, {f3};",
        "    mov.b32 %r_b0, {%h0, %h1};",
        "    mov.b32 %r_b1, {%h2, %h3};",
        "    st.global.v2.u32 [%rd_t0], {%r_b0, %r_b1};",
        f"{lbl}_DONE:",
    ]


def _emit_load_scalar_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_dst: str,
    lbl: str,
) -> list[str]:
    """Load 1 FP32 or BF16 scalar element into FP32 register `f_dst`."""
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    ld.global.f32 {f_dst}, [%rd_t0];",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        "    ld.global.u16 %r_t0, [%rd_t0];",
        "    shl.b32 %r_t0, %r_t0, 16;",
        f"    mov.b32 {f_dst}, %r_t0;",
        f"{lbl}_DONE:",
    ]


def _emit_store_scalar_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_src: str,
    lbl: str,
) -> list[str]:
    """Store 1 FP32 register as FP32 or BF16 scalar."""
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    st.global.f32 [%rd_t0], {f_src};",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    cvt.rn.bf16.f32 %h0, {f_src};",
        "    st.global.u16 [%rd_t0], %h0;",
        f"{lbl}_DONE:",
    ]


# =============================================================================
# Section 3: Blackwell PTX 8.7/8.8 Kernel Emitters (2 Zero-Spill `.cubin`s)
# =============================================================================
def emit_fused_hc4_pre_rmsnorm_fp8_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 1: `hlx_fused_hc4_pre_rmsnorm_fp8_f32` (Blackwell PTX 8.7/8.8, 0 B spill).

    Single-pass register-resident 4-stream Hyper-Connection pre-mix + Qwen4 zero-centered
    `(1 + gamma)` or standard `gamma` RMSNorm + optional dynamic per-token OCP FP8-E4M3fn
    quantization (`cvt.rn.satfinite.e4m3x2.f32`).

    Fast path (`D <= 2048` and `D % 4 == 0`, `block = (256, 1, 1)`):
      - Reads `H[b, 0..3, :]` ONCE via 128-bit coalesced `v4.f32` / 64-bit `v2.u32` (BF16).
      - Accumulates `x_in = sum_{s=0..3} alpha_s * H[b, s, :]` directly into `%fx0..%fx7`.
      - Exact warp butterfly + 8-warp SMEM reduction -> IEEE `sqrt.rn.f32` + `div.rn.f32`
        `inv_rms` (`< 1e-6` vs FP64).
      - Reads `gamma` ONCE, computes `x_norm = x_in * inv_rms * (add_one ? 1 + gamma : gamma)`
        in registers, writes `x_norm[b, :]` vectorized, and tracks `absmax` on the fly.
      - When `PRE_FLAG_EMIT_FP8` is set, reduces `absmax`, writes `row_scale_f32[b]`, and
        emits packed 32-bit `q_u8[b, :]` directly from registers with ZERO extra DRAM reads!

    General path (`D > 2048` or `D % 4 != 0`):
      - Exact loop over arbitrary `D >= 1`, `0 B` spill, identical FP32 math & FP8 scaling.

    Launch geometry: `grid = (B, 1, 1)`, `block = (256, 1, 1)`.
    """
    ver = ptx_version or select_ptx_version_for_arch(arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_fp8_max = _f32_hex(FP8_E4M3_MAX)
    c_scale_floor = _f32_hex(FP8_SCALE_FLOOR)

    lines: list[str] = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Wave 42B Kernel 1: Fused 4-Stream HC Pre-Mix + Qwen4 RMSNorm + Dynamic OCP FP8-E4M3fn",
        ".visible .entry hlx_fused_hc4_pre_rmsnorm_fp8_f32(",
        "    .param .u64 p_h,",
        "    .param .u64 p_alpha,",
        "    .param .u64 p_gamma,",
        "    .param .u64 p_x_norm,",
        "    .param .u64 p_q_u8,",
        "    .param .u64 p_row_scale,",
        "    .param .u32 p_b,",
        "    .param .u32 p_d,",
        "    .param .f32 p_eps,",
        "    .param .u32 p_in_dtype,",
        "    .param .u32 p_out_dtype,",
        "    .param .u32 p_w_dtype,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_warp[8];",
        "    .shared .align 4 .f32 s_scalar[2];",
        "    .reg .pred %p<16>;",
        "    .reg .b16 %h<4>;",
        "    .reg .b32 %r_b, %r_nb, %r_d, %r_in_dt, %r_out_dt, %r_w_dt, %r_flags;",
        "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_idx0, %r_idx1, %r_i;",
        "    .reg .b32 %r_b0, %r_b1, %r_t0, %r_t1, %r_t2, %r_t3, %r_shuf0, %r_shuf1, %r_q0;",
        "    .reg .b64 %rd_h, %rd_alpha, %rd_gamma, %rd_xout, %rd_qout, %rd_rscale;",
        "    .reg .b64 %rd_h0, %rd_h1, %rd_h2, %rd_h3, %rd_stride, %rd_off, %rd_t0, %rd_s;",
        "    .reg .f32 %f_eps, %f_a0, %f_a1, %f_a2, %f_a3;",
        "    .reg .f32 %f_sum, %f_amax, %f_peer, %f_inv, %f_scale, %f_inv_scale, %f_d, %f_tmp;",
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fx4, %fx5, %fx6, %fx7;",
        "    .reg .f32 %ft0, %ft1, %ft2, %ft3;",
        "",
        "    ld.param.u64 %rd_h, [p_h];",
        "    ld.param.u64 %rd_alpha, [p_alpha];",
        "    ld.param.u64 %rd_gamma, [p_gamma];",
        "    ld.param.u64 %rd_xout, [p_x_norm];",
        "    ld.param.u64 %rd_qout, [p_q_u8];",
        "    ld.param.u64 %rd_rscale, [p_row_scale];",
        "    ld.param.u32 %r_nb, [p_b];",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.u32 %r_in_dt, [p_in_dtype];",
        "    ld.param.u32 %r_out_dt, [p_out_dtype];",
        "    ld.param.u32 %r_w_dt, [p_w_dtype];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_b, %ctaid.x;",
        "    setp.ge.u32 %p0, %r_b, %r_nb;",
        "    @%p0 bra L_EXIT;",
        "    setp.eq.u32 %p0, %r_d, 0;",
        "    @%p0 bra L_EXIT;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "",
        "    // Decode dtype & feature flags (CTA-uniform)",
        "    setp.ne.u32 %p1, %r_in_dt, 0;   // p1: H is BF16",
        "    setp.ne.u32 %p2, %r_out_dt, 0;  // p2: x_norm is BF16",
        "    setp.ne.u32 %p3, %r_w_dt, 0;    // p3: gamma is BF16",
        f"    and.b32 %r_t0, %r_flags, {PRE_FLAG_ADD_ONE};",
        "    setp.ne.u32 %p4, %r_t0, 0;      // p4: Qwen4 zero-centered (1 + gamma)",
        f"    and.b32 %r_t0, %r_flags, {PRE_FLAG_EMIT_FP8};",
        "    setp.ne.u32 %p5, %r_t0, 0;      // p5: emit dynamic OCP FP8-E4M3fn",
        f"    and.b32 %r_t0, %r_flags, {PRE_FLAG_ALPHA_PER_TOKEN};",
        "    setp.ne.u32 %p6, %r_t0, 0;      // p6: alpha is [B, 4] per-token",
        "",
        "    // Load 4 stream mixing weights alpha[0..3] (128-bit uniform L1 broadcast)",
        "    @!%p6 bra L_ALPHA_SHARED;",
        "    mul.wide.u32 %rd_t0, %r_b, 16;",
        "    add.u64 %rd_alpha, %rd_alpha, %rd_t0;",
        "L_ALPHA_SHARED:",
        "    ld.global.v4.f32 {%f_a0, %f_a1, %f_a2, %f_a3}, [%rd_alpha];",
        "",
        "    // Stream base pointers for token b: H[b, s, 0..D-1]",
        "    cvt.u64.u32 %rd_stride, %r_d;",
        "    @!%p1 shl.b64 %rd_stride, %rd_stride, 2;",
        "    @%p1 shl.b64 %rd_stride, %rd_stride, 1;",
        "    cvt.u64.u32 %rd_off, %r_b;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_stride;",
        "    add.u64 %rd_h0, %rd_h, %rd_off;",
        "    add.u64 %rd_h1, %rd_h0, %rd_stride;",
        "    add.u64 %rd_h2, %rd_h1, %rd_stride;",
        "    add.u64 %rd_h3, %rd_h2, %rd_stride;",
        "",
        "    // Output base pointers for token b",
        "    mul.wide.u32 %rd_off, %r_b, %r_d;",
        "    add.u64 %rd_qout, %rd_qout, %rd_off;",
        "    @!%p2 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p2 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_xout, %rd_xout, %rd_off;",
        "",
        "    // Select 1-pass register-resident fast path: D <= 2048 and (D & 3) == 0",
        "    and.b32 %r_t0, %r_d, 3;",
        "    setp.eq.u32 %p7, %r_t0, 0;",
        f"    setp.le.u32 %p8, %r_d, {FAST_PATH_MAX_D};",
        "    and.pred %p7, %p7, %p8;",
        "    @!%p7 bra L_GEN_PATH;",
        "",
        "    // =====================================================================",
        "    // FAST 1-PASS REGISTER-RESIDENT PATH (D <= 2048, D % 4 == 0, block=256)",
        "    // =====================================================================",
        f"    mov.f32 %f_sum, {c_zero};",
        f"    mov.f32 %f_amax, {c_zero};",
        "    shl.b32 %r_idx0, %r_tid, 2;",
        "    add.u32 %r_idx1, %r_idx0, 1024;",
        "    setp.lt.u32 %p9, %r_idx0, %r_d;",
        "    setp.lt.u32 %p10, %r_idx1, %r_d;",
        "",
        "    // Chunk 0: load H[b, 0..3, idx0..idx0+3], mix into %fx0..%fx3, accumulate sq",
        "    @!%p9 bra L_FAST_C1_LOAD;",
    ]
    # Stream 0 chunk 0
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_h0", "%r_idx0", "%p1", ("%ft0", "%ft1", "%ft2", "%ft3"), "L_FC0_S0"))
    lines.extend(
        [
            "    mul.rn.f32 %fx0, %ft0, %f_a0;",
            "    mul.rn.f32 %fx1, %ft1, %f_a0;",
            "    mul.rn.f32 %fx2, %ft2, %f_a0;",
            "    mul.rn.f32 %fx3, %ft3, %f_a0;",
        ]
    )
    # Streams 1..3 chunk 0
    for s_idx, (rd_s, fa_s) in enumerate((("%rd_h1", "%f_a1"), ("%rd_h2", "%f_a2"), ("%rd_h3", "%f_a3")), start=1):
        lines.extend(
            _emit_load_v4_f32_or_bf16(rd_s, "%r_idx0", "%p1", ("%ft0", "%ft1", "%ft2", "%ft3"), f"L_FC0_S{s_idx}")
        )
        lines.extend(
            [
                f"    fma.rn.f32 %fx0, %ft0, {fa_s}, %fx0;",
                f"    fma.rn.f32 %fx1, %ft1, {fa_s}, %fx1;",
                f"    fma.rn.f32 %fx2, %ft2, {fa_s}, %fx2;",
                f"    fma.rn.f32 %fx3, %ft3, {fa_s}, %fx3;",
            ]
        )
    lines.extend(
        [
            "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;",
            "    fma.rn.f32 %f_sum, %fx1, %fx1, %f_sum;",
            "    fma.rn.f32 %f_sum, %fx2, %fx2, %f_sum;",
            "    fma.rn.f32 %f_sum, %fx3, %fx3, %f_sum;",
            "",
            "L_FAST_C1_LOAD:",
            "    // Chunk 1: load H[b, 0..3, idx1..idx1+3], mix into %fx4..%fx7, accumulate sq",
            "    @!%p10 bra L_FAST_REDUCE_RMS;",
        ]
    )
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_h0", "%r_idx1", "%p1", ("%ft0", "%ft1", "%ft2", "%ft3"), "L_FC1_S0"))
    lines.extend(
        [
            "    mul.rn.f32 %fx4, %ft0, %f_a0;",
            "    mul.rn.f32 %fx5, %ft1, %f_a0;",
            "    mul.rn.f32 %fx6, %ft2, %f_a0;",
            "    mul.rn.f32 %fx7, %ft3, %f_a0;",
        ]
    )
    for s_idx, (rd_s, fa_s) in enumerate((("%rd_h1", "%f_a1"), ("%rd_h2", "%f_a2"), ("%rd_h3", "%f_a3")), start=1):
        lines.extend(
            _emit_load_v4_f32_or_bf16(rd_s, "%r_idx1", "%p1", ("%ft0", "%ft1", "%ft2", "%ft3"), f"L_FC1_S{s_idx}")
        )
        lines.extend(
            [
                f"    fma.rn.f32 %fx4, %ft0, {fa_s}, %fx4;",
                f"    fma.rn.f32 %fx5, %ft1, {fa_s}, %fx5;",
                f"    fma.rn.f32 %fx6, %ft2, {fa_s}, %fx6;",
                f"    fma.rn.f32 %fx7, %ft3, {fa_s}, %fx7;",
            ]
        )
    lines.extend(
        [
            "    fma.rn.f32 %f_sum, %fx4, %fx4, %f_sum;",
            "    fma.rn.f32 %f_sum, %fx5, %fx5, %f_sum;",
            "    fma.rn.f32 %f_sum, %fx6, %fx6, %f_sum;",
            "    fma.rn.f32 %f_sum, %fx7, %fx7, %f_sum;",
            "",
            "L_FAST_REDUCE_RMS:",
        ]
    )
    # Warp + block sum reduction
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_shuf0", "%r_shuf1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p11, %r_lane, 0;",
            "    @!%p11 bra L_FAST_SKIP_SW0;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_t0], %f_sum;",
            "L_FAST_SKIP_SW0:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p12, %r_warp, 0;",
            "    @!%p12 bra L_FAST_WAIT_INV;",
            "    setp.lt.u32 %p13, %r_lane, 8;",
            f"    mov.f32 %f_sum, {c_zero};",
            "    @!%p13 bra L_FAST_W0_REDUCE;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_sum, [%rd_t0];",
            "L_FAST_W0_REDUCE:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_shuf0", "%r_shuf1", "%f_peer", offsets=(4, 2, 1)))
    lines.extend(
        [
            "    @!%p11 bra L_FAST_WAIT_INV;",
            "    cvt.rn.f32.u32 %f_d, %r_d;",
            "    div.rn.f32 %f_tmp, %f_sum, %f_d;",
            "    add.rn.f32 %f_tmp, %f_tmp, %f_eps;",
            "    sqrt.rn.f32 %f_tmp, %f_tmp;",
            f"    div.rn.f32 %f_inv, {c_one}, %f_tmp;",
            "    mov.u64 %rd_s, s_scalar;",
            "    st.shared.f32 [%rd_s], %f_inv;",
            "L_FAST_WAIT_INV:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_scalar;",
            "    ld.shared.f32 %f_inv, [%rd_s];",
            "",
            "    // Apply Qwen4 (1 + gamma) or standard gamma RMSNorm, store x_norm, track absmax",
            "    @!%p9 bra L_FAST_NORM_C1;",
        ]
    )
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_gamma", "%r_idx0", "%p3", ("%ft0", "%ft1", "%ft2", "%ft3"), "L_FG0"))
    lines.extend(
        [
            f"    @%p4 add.rn.f32 %ft0, %ft0, {c_one};",
            f"    @%p4 add.rn.f32 %ft1, %ft1, {c_one};",
            f"    @%p4 add.rn.f32 %ft2, %ft2, {c_one};",
            f"    @%p4 add.rn.f32 %ft3, %ft3, {c_one};",
            "    mul.rn.f32 %fx0, %fx0, %f_inv;",
            "    mul.rn.f32 %fx1, %fx1, %f_inv;",
            "    mul.rn.f32 %fx2, %fx2, %f_inv;",
            "    mul.rn.f32 %fx3, %fx3, %f_inv;",
            "    mul.rn.f32 %fx0, %fx0, %ft0;",
            "    mul.rn.f32 %fx1, %fx1, %ft1;",
            "    mul.rn.f32 %fx2, %fx2, %ft2;",
            "    mul.rn.f32 %fx3, %fx3, %ft3;",
            "    abs.f32 %f_tmp, %fx0;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fx1;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fx2;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fx3;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_xout", "%r_idx0", "%p2", ("%fx0", "%fx1", "%fx2", "%fx3"), "L_SX0"))
    lines.extend(
        [
            "L_FAST_NORM_C1:",
            "    @!%p10 bra L_FAST_FP8_CHECK;",
        ]
    )
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_gamma", "%r_idx1", "%p3", ("%ft0", "%ft1", "%ft2", "%ft3"), "L_FG1"))
    lines.extend(
        [
            f"    @%p4 add.rn.f32 %ft0, %ft0, {c_one};",
            f"    @%p4 add.rn.f32 %ft1, %ft1, {c_one};",
            f"    @%p4 add.rn.f32 %ft2, %ft2, {c_one};",
            f"    @%p4 add.rn.f32 %ft3, %ft3, {c_one};",
            "    mul.rn.f32 %fx4, %fx4, %f_inv;",
            "    mul.rn.f32 %fx5, %fx5, %f_inv;",
            "    mul.rn.f32 %fx6, %fx6, %f_inv;",
            "    mul.rn.f32 %fx7, %fx7, %f_inv;",
            "    mul.rn.f32 %fx4, %fx4, %ft0;",
            "    mul.rn.f32 %fx5, %fx5, %ft1;",
            "    mul.rn.f32 %fx6, %fx6, %ft2;",
            "    mul.rn.f32 %fx7, %fx7, %ft3;",
            "    abs.f32 %f_tmp, %fx4;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fx5;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fx6;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fx7;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_xout", "%r_idx1", "%p2", ("%fx4", "%fx5", "%fx6", "%fx7"), "L_SX1"))
    lines.extend(
        [
            "L_FAST_FP8_CHECK:",
            "    @!%p5 bra L_EXIT;",
            "",
            "    // Dynamic per-token OCP FP8-E4M3fn quantization directly from registers",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_shuf0", "%r_shuf1", "%f_peer"))
    lines.extend(
        [
            "    @!%p11 bra L_FAST_SKIP_MAXW;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_t0], %f_amax;",
            "L_FAST_SKIP_MAXW:",
            "    bar.sync 0;",
            "    @!%p12 bra L_FAST_WAIT_SCALE;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    @!%p13 bra L_FAST_W0_MAX;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_amax, [%rd_t0];",
            "L_FAST_W0_MAX:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_shuf0", "%r_shuf1", "%f_peer", offsets=(4, 2, 1)))
    lines.extend(
        [
            "    @!%p11 bra L_FAST_WAIT_SCALE;",
            f"    div.rn.f32 %f_scale, %f_amax, {c_fp8_max};",
            f"    max.f32 %f_scale, %f_scale, {c_scale_floor};",
            f"    div.rn.f32 %f_inv_scale, {c_one}, %f_scale;",
            "    mul.wide.u32 %rd_t0, %r_b, 4;",
            "    add.u64 %rd_t0, %rd_rscale, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_scale;",
            "    mov.u64 %rd_s, s_scalar;",
            "    st.shared.f32 [%rd_s+4], %f_inv_scale;",
            "L_FAST_WAIT_SCALE:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_scalar;",
            "    ld.shared.f32 %f_inv_scale, [%rd_s+4];",
            "",
            "    @!%p9 bra L_FAST_FP8_C1;",
            "    mul.rn.f32 %fx0, %fx0, %f_inv_scale;",
            "    mul.rn.f32 %fx1, %fx1, %f_inv_scale;",
            "    mul.rn.f32 %fx2, %fx2, %f_inv_scale;",
            "    mul.rn.f32 %fx3, %fx3, %f_inv_scale;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %fx1, %fx0;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h1, %fx3, %fx2;",
            "    mov.b32 %r_q0, {%h0, %h1};",
            "    cvt.u64.u32 %rd_t0, %r_idx0;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u32 [%rd_t0], %r_q0;",
            "L_FAST_FP8_C1:",
            "    @!%p10 bra L_EXIT;",
            "    mul.rn.f32 %fx4, %fx4, %f_inv_scale;",
            "    mul.rn.f32 %fx5, %fx5, %f_inv_scale;",
            "    mul.rn.f32 %fx6, %fx6, %f_inv_scale;",
            "    mul.rn.f32 %fx7, %fx7, %f_inv_scale;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %fx5, %fx4;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h1, %fx7, %fx6;",
            "    mov.b32 %r_q0, {%h0, %h1};",
            "    cvt.u64.u32 %rd_t0, %r_idx1;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u32 [%rd_t0], %r_q0;",
            "    bra L_EXIT;",
            "",
            "    // =====================================================================",
            "    // GENERAL FALLBACK PATH (arbitrary D > 2048 or D % 4 != 0, 0 B spill)",
            "    // =====================================================================",
            "L_GEN_PATH:",
            f"    mov.f32 %f_sum, {c_zero};",
            f"    mov.f32 %f_amax, {c_zero};",
            "    mov.u32 %r_i, %r_tid;",
            "L_GEN_P1:",
            "    setp.ge.u32 %p9, %r_i, %r_d;",
            "    @%p9 bra L_GEN_P1_END;",
        ]
    )
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_h0", "%r_i", "%p1", "%ft0", "L_GP1_S0"))
    lines.append("    mul.rn.f32 %fx0, %ft0, %f_a0;")
    for s_idx, (rd_s, fa_s) in enumerate((("%rd_h1", "%f_a1"), ("%rd_h2", "%f_a2"), ("%rd_h3", "%f_a3")), start=1):
        lines.extend(_emit_load_scalar_f32_or_bf16(rd_s, "%r_i", "%p1", "%ft0", f"L_GP1_S{s_idx}"))
        lines.append(f"    fma.rn.f32 %fx0, %ft0, {fa_s}, %fx0;")
    lines.extend(
        [
            "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_GEN_P1;",
            "L_GEN_P1_END:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_shuf0", "%r_shuf1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p11, %r_lane, 0;",
            "    @!%p11 bra L_GEN_SKIP_SW0;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_t0], %f_sum;",
            "L_GEN_SKIP_SW0:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p12, %r_warp, 0;",
            "    @!%p12 bra L_GEN_WAIT_INV;",
            "    setp.lt.u32 %p13, %r_lane, 8;",
            f"    mov.f32 %f_sum, {c_zero};",
            "    @!%p13 bra L_GEN_W0_REDUCE;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_sum, [%rd_t0];",
            "L_GEN_W0_REDUCE:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_shuf0", "%r_shuf1", "%f_peer", offsets=(4, 2, 1)))
    lines.extend(
        [
            "    @!%p11 bra L_GEN_WAIT_INV;",
            "    cvt.rn.f32.u32 %f_d, %r_d;",
            "    div.rn.f32 %f_tmp, %f_sum, %f_d;",
            "    add.rn.f32 %f_tmp, %f_tmp, %f_eps;",
            "    sqrt.rn.f32 %f_tmp, %f_tmp;",
            f"    div.rn.f32 %f_inv, {c_one}, %f_tmp;",
            "    mov.u64 %rd_s, s_scalar;",
            "    st.shared.f32 [%rd_s], %f_inv;",
            "L_GEN_WAIT_INV:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_scalar;",
            "    ld.shared.f32 %f_inv, [%rd_s];",
            "",
            "    mov.u32 %r_i, %r_tid;",
            "L_GEN_P2:",
            "    setp.ge.u32 %p9, %r_i, %r_d;",
            "    @%p9 bra L_GEN_P2_END;",
        ]
    )
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_h0", "%r_i", "%p1", "%ft0", "L_GP2_S0"))
    lines.append("    mul.rn.f32 %fx0, %ft0, %f_a0;")
    for s_idx, (rd_s, fa_s) in enumerate((("%rd_h1", "%f_a1"), ("%rd_h2", "%f_a2"), ("%rd_h3", "%f_a3")), start=1):
        lines.extend(_emit_load_scalar_f32_or_bf16(rd_s, "%r_i", "%p1", "%ft0", f"L_GP2_S{s_idx}"))
        lines.append(f"    fma.rn.f32 %fx0, %ft0, {fa_s}, %fx0;")
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_gamma", "%r_i", "%p3", "%ft1", "L_GP2_G"))
    lines.extend(
        [
            f"    @%p4 add.rn.f32 %ft1, %ft1, {c_one};",
            "    mul.rn.f32 %fx0, %fx0, %f_inv;",
            "    mul.rn.f32 %fx0, %fx0, %ft1;",
            "    abs.f32 %f_tmp, %fx0;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
        ]
    )
    lines.extend(_emit_store_scalar_f32_or_bf16("%rd_xout", "%r_i", "%p2", "%fx0", "L_GP2_SX"))
    lines.extend(
        [
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_GEN_P2;",
            "L_GEN_P2_END:",
            "    @!%p5 bra L_EXIT;",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_shuf0", "%r_shuf1", "%f_peer"))
    lines.extend(
        [
            "    @!%p11 bra L_GEN_SKIP_MAXW;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_t0], %f_amax;",
            "L_GEN_SKIP_MAXW:",
            "    bar.sync 0;",
            "    @!%p12 bra L_GEN_WAIT_SCALE;",
            f"    mov.f32 %f_amax, {c_zero};",
            "    @!%p13 bra L_GEN_W0_MAX;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_amax, [%rd_t0];",
            "L_GEN_W0_MAX:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_shuf0", "%r_shuf1", "%f_peer", offsets=(4, 2, 1)))
    lines.extend(
        [
            "    @!%p11 bra L_GEN_WAIT_SCALE;",
            f"    div.rn.f32 %f_scale, %f_amax, {c_fp8_max};",
            f"    max.f32 %f_scale, %f_scale, {c_scale_floor};",
            f"    div.rn.f32 %f_inv_scale, {c_one}, %f_scale;",
            "    mul.wide.u32 %rd_t0, %r_b, 4;",
            "    add.u64 %rd_t0, %rd_rscale, %rd_t0;",
            "    st.global.f32 [%rd_t0], %f_scale;",
            "    mov.u64 %rd_s, s_scalar;",
            "    st.shared.f32 [%rd_s+4], %f_inv_scale;",
            "L_GEN_WAIT_SCALE:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_scalar;",
            "    ld.shared.f32 %f_inv_scale, [%rd_s+4];",
            "",
            "    mov.u32 %r_i, %r_tid;",
            "L_GEN_P3:",
            "    setp.ge.u32 %p9, %r_i, %r_d;",
            "    @%p9 bra L_EXIT;",
        ]
    )
    # Recompute exact FP32 x_norm from L1-hot H + gamma so even BF16 x_norm gets exact FP32->FP8
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_h0", "%r_i", "%p1", "%ft0", "L_GP3_S0"))
    lines.append("    mul.rn.f32 %fx0, %ft0, %f_a0;")
    for s_idx, (rd_s, fa_s) in enumerate((("%rd_h1", "%f_a1"), ("%rd_h2", "%f_a2"), ("%rd_h3", "%f_a3")), start=1):
        lines.extend(_emit_load_scalar_f32_or_bf16(rd_s, "%r_i", "%p1", "%ft0", f"L_GP3_S{s_idx}"))
        lines.append(f"    fma.rn.f32 %fx0, %ft0, {fa_s}, %fx0;")
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_gamma", "%r_i", "%p3", "%ft1", "L_GP3_G"))
    lines.extend(
        [
            f"    @%p4 add.rn.f32 %ft1, %ft1, {c_one};",
            "    mul.rn.f32 %fx0, %fx0, %f_inv;",
            "    mul.rn.f32 %fx0, %fx0, %ft1;",
            "    mul.rn.f32 %fx0, %fx0, %f_inv_scale;",
            f"    cvt.rn.satfinite.e4m3x2.f32 %h0, {c_zero}, %fx0;",
            "    cvt.u32.u16 %r_q0, %h0;",
            "    cvt.u64.u32 %rd_t0, %r_i;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u8 [%rd_t0], %r_q0;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_GEN_P3;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_fused_hc4_post_residual_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 2: `hlx_fused_hc4_post_residual_f32` (Blackwell PTX 8.7/8.8, 0 B spill).

    Updates ALL 4 Hyper-Connection streams in ONE vectorized `v4` launch:
        H_next[b, s, d] = sum_{j=0..3} M_res[s, j] * H[b, j, d] + beta[s] * sublayer_out[b, d]

    Features:
      - `0 B` SMEM, `0` barriers, `0 B` local-memory spill.
      - Supports FULL `4x4` `M_res` (`[4, 4]` or `[B, 4, 4]`), DIAGONAL `M_res` (`[4]` or
        `[B, 4]`), AND pure IDENTITY diagonal (`p_m_res == 0`, zero extra reads!).
      - Supports BOTH shared `beta[4]` and per-token dynamic `beta[B, 4]`.
      - Supports BOTH true IN-PLACE (`H_out == H_in`) and ping-pong (`H_out != H_in`)
        with ZERO race conditions (all 4 input streams are loaded into thread registers
        before any output stream is written!).
      - Supports FP32 and BF16 for `H` and `sublayer_out` independently.
      - Fast vectorized `v4` path for `D % 4 == 0` (`grid = (ceil((D/4)/block_x), B, 1)`)
        and exact scalar fallback for arbitrary `D % 4 != 0` (`grid = (ceil(D/block_x), B, 1)`).
    """
    ver = ptx_version or select_ptx_version_for_arch(arch)
    c_one = _f32_hex(1.0)

    lines: list[str] = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Wave 42B Kernel 2: Fused 4-Stream HC Post-Sublayer Residual Mix (0 B SMEM, 0 B spill)",
        ".visible .entry hlx_fused_hc4_post_residual_f32(",
        "    .param .u64 p_h_in,",
        "    .param .u64 p_sub_out,",
        "    .param .u64 p_beta,",
        "    .param .u64 p_m_res,",
        "    .param .u64 p_h_out,",
        "    .param .u32 p_b,",
        "    .param .u32 p_d,",
        "    .param .u32 p_h_dtype,",
        "    .param .u32 p_sub_dtype,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .reg .pred %p<12>;",
        "    .reg .b16 %h<4>;",
        "    .reg .b32 %r_b, %r_nb, %r_d, %r_h_dt, %r_sub_dt, %r_flags;",
        "    .reg .b32 %r_gidx, %r_elem, %r_ntid, %r_ctax, %r_tid;",
        "    .reg .b32 %r_b0, %r_b1, %r_t0, %r_t1, %r_t2, %r_t3;",
        "    .reg .b64 %rd_hin, %rd_sub, %rd_beta, %rd_mres, %rd_hout;",
        "    .reg .b64 %rd_hin0, %rd_hin1, %rd_hin2, %rd_hin3;",
        "    .reg .b64 %rd_hout0, %rd_hout1, %rd_hout2, %rd_hout3;",
        "    .reg .b64 %rd_stride, %rd_off, %rd_t0;",
        "    .reg .f32 %fb0, %fb1, %fb2, %fb3;",
        "    .reg .f32 %fm0, %fm1, %fm2, %fm3;",
        "    .reg .f32 %fs0, %fs1, %fs2, %fs3;",
        "    .reg .f32 %fo0, %fo1, %fo2, %fo3;",
        "    .reg .f32 %fh00, %fh01, %fh02, %fh03;",
        "    .reg .f32 %fh10, %fh11, %fh12, %fh13;",
        "    .reg .f32 %fh20, %fh21, %fh22, %fh23;",
        "    .reg .f32 %fh30, %fh31, %fh32, %fh33;",
        "",
        "    ld.param.u64 %rd_hin, [p_h_in];",
        "    ld.param.u64 %rd_sub, [p_sub_out];",
        "    ld.param.u64 %rd_beta, [p_beta];",
        "    ld.param.u64 %rd_mres, [p_m_res];",
        "    ld.param.u64 %rd_hout, [p_h_out];",
        "    ld.param.u32 %r_nb, [p_b];",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u32 %r_h_dt, [p_h_dtype];",
        "    ld.param.u32 %r_sub_dt, [p_sub_dtype];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_b, %ctaid.y;",
        "    setp.ge.u32 %p0, %r_b, %r_nb;",
        "    @%p0 bra L_EXIT;",
        "    setp.eq.u32 %p0, %r_d, 0;",
        "    @%p0 bra L_EXIT;",
        "",
        "    mov.u32 %r_ctax, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_gidx, %r_ctax, %r_ntid, %r_tid;",
        "",
        "    setp.ne.u32 %p1, %r_h_dt, 0;    // p1: H_in/H_out is BF16",
        "    setp.ne.u32 %p2, %r_sub_dt, 0;  // p2: sublayer_out is BF16",
        f"    and.b32 %r_t0, %r_flags, {POST_FLAG_DIAGONAL_MRES};",
        "    setp.ne.u32 %p3, %r_t0, 0;      // p3: diagonal M_res mode",
        f"    and.b32 %r_t0, %r_flags, {POST_FLAG_BETA_PER_TOKEN};",
        "    setp.ne.u32 %p4, %r_t0, 0;      // p4: beta is [B, 4]",
        f"    and.b32 %r_t0, %r_flags, {POST_FLAG_MRES_PER_TOKEN};",
        "    setp.ne.u32 %p5, %r_t0, 0;      // p5: M_res is [B, 4, 4] or [B, 4]",
        "    setp.eq.u64 %p6, %rd_mres, 0;   // p6: M_res ptr is null (identity diag)",
        "",
        "    // Load beta[0..3] (128-bit uniform L1 broadcast)",
        "    @!%p4 bra L_BETA_SHARED;",
        "    mul.wide.u32 %rd_t0, %r_b, 16;",
        "    add.u64 %rd_beta, %rd_beta, %rd_t0;",
        "L_BETA_SHARED:",
        "    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd_beta];",
        "",
        "    // Advance M_res pointer for per-token mode (64 B for 4x4, 16 B for diag)",
        "    @!%p5 bra L_MRES_BASE_OK;",
        "    @%p6 bra L_MRES_BASE_OK;",
        "    @%p3 bra L_MRES_DIAG_SHIFT;",
        "    mul.wide.u32 %rd_t0, %r_b, 64;",
        "    add.u64 %rd_mres, %rd_mres, %rd_t0;",
        "    bra L_MRES_BASE_OK;",
        "L_MRES_DIAG_SHIFT:",
        "    mul.wide.u32 %rd_t0, %r_b, 16;",
        "    add.u64 %rd_mres, %rd_mres, %rd_t0;",
        "L_MRES_BASE_OK:",
        "",
        "    // Stream base pointers for token b (supports H_out == H_in in-place safely)",
        "    cvt.u64.u32 %rd_stride, %r_d;",
        "    @!%p1 shl.b64 %rd_stride, %rd_stride, 2;",
        "    @%p1 shl.b64 %rd_stride, %rd_stride, 1;",
        "    cvt.u64.u32 %rd_off, %r_b;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_stride;",
        "    add.u64 %rd_hin0, %rd_hin, %rd_off;",
        "    add.u64 %rd_hin1, %rd_hin0, %rd_stride;",
        "    add.u64 %rd_hin2, %rd_hin1, %rd_stride;",
        "    add.u64 %rd_hin3, %rd_hin2, %rd_stride;",
        "    add.u64 %rd_hout0, %rd_hout, %rd_off;",
        "    add.u64 %rd_hout1, %rd_hout0, %rd_stride;",
        "    add.u64 %rd_hout2, %rd_hout1, %rd_stride;",
        "    add.u64 %rd_hout3, %rd_hout2, %rd_stride;",
        "",
        "    mul.wide.u32 %rd_off, %r_b, %r_d;",
        "    @!%p2 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p2 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_sub, %rd_sub, %rd_off;",
        "",
        "    // Check vectorized v4 alignment: (D & 3) == 0",
        "    and.b32 %r_t0, %r_d, 3;",
        "    setp.eq.u32 %p7, %r_t0, 0;",
        "    @!%p7 bra L_SCALAR_PATH;",
        "",
        "    // =====================================================================",
        "    // VECTORIZED v4 PATH (D % 4 == 0, 100% 16B/8B aligned, 0 B SMEM/spill)",
        "    // =====================================================================",
        "    shl.b32 %r_elem, %r_gidx, 2;",
        "    setp.ge.u32 %p8, %r_elem, %r_d;",
        "    @%p8 bra L_EXIT;",
        "",
    ]
    # Load sublayer_out[b, elem..elem+3]
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_sub", "%r_elem", "%p2", ("%fs0", "%fs1", "%fs2", "%fs3"), "L_V4_SUB"))
    lines.append("    @%p3 bra L_V4_DIAG;")

    # Full 4x4 M_res path: load all 4 input streams into registers FIRST (100% in-place safe!)
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin0", "%r_elem", "%p1", ("%fh00", "%fh01", "%fh02", "%fh03"), "L_V4_H0"))
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin1", "%r_elem", "%p1", ("%fh10", "%fh11", "%fh12", "%fh13"), "L_V4_H1"))
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin2", "%r_elem", "%p1", ("%fh20", "%fh21", "%fh22", "%fh23"), "L_V4_H2"))
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin3", "%r_elem", "%p1", ("%fh30", "%fh31", "%fh32", "%fh33"), "L_V4_H3"))

    for s_idx, (fb_s, rd_out_s) in enumerate(
        (("%fb0", "%rd_hout0"), ("%fb1", "%rd_hout1"), ("%fb2", "%rd_hout2"), ("%fb3", "%rd_hout3"))
    ):
        m_off = s_idx * 16
        addr = f"[%rd_mres+{m_off}]" if m_off > 0 else "[%rd_mres]"
        lines.extend(
            [
                f"    ld.global.v4.f32 {{%fm0, %fm1, %fm2, %fm3}}, {addr};",
                f"    mul.rn.f32 %fo0, {fb_s}, %fs0;",
                f"    mul.rn.f32 %fo1, {fb_s}, %fs1;",
                f"    mul.rn.f32 %fo2, {fb_s}, %fs2;",
                f"    mul.rn.f32 %fo3, {fb_s}, %fs3;",
                "    fma.rn.f32 %fo0, %fm0, %fh00, %fo0;",
                "    fma.rn.f32 %fo1, %fm0, %fh01, %fo1;",
                "    fma.rn.f32 %fo2, %fm0, %fh02, %fo2;",
                "    fma.rn.f32 %fo3, %fm0, %fh03, %fo3;",
                "    fma.rn.f32 %fo0, %fm1, %fh10, %fo0;",
                "    fma.rn.f32 %fo1, %fm1, %fh11, %fo1;",
                "    fma.rn.f32 %fo2, %fm1, %fh12, %fo2;",
                "    fma.rn.f32 %fo3, %fm1, %fh13, %fo3;",
                "    fma.rn.f32 %fo0, %fm2, %fh20, %fo0;",
                "    fma.rn.f32 %fo1, %fm2, %fh21, %fo1;",
                "    fma.rn.f32 %fo2, %fm2, %fh22, %fo2;",
                "    fma.rn.f32 %fo3, %fm2, %fh23, %fo3;",
                "    fma.rn.f32 %fo0, %fm3, %fh30, %fo0;",
                "    fma.rn.f32 %fo1, %fm3, %fh31, %fo1;",
                "    fma.rn.f32 %fo2, %fm3, %fh32, %fo2;",
                "    fma.rn.f32 %fo3, %fm3, %fh33, %fo3;",
            ]
        )
        lines.extend(
            _emit_store_v4_f32_or_bf16(rd_out_s, "%r_elem", "%p1", ("%fo0", "%fo1", "%fo2", "%fo3"), f"L_V4_ST{s_idx}")
        )
    lines.extend(
        [
            "    bra L_EXIT;",
            "",
            "L_V4_DIAG:",
            f"    mov.f32 %fm0, {c_one};",
            f"    mov.f32 %fm1, {c_one};",
            f"    mov.f32 %fm2, {c_one};",
            f"    mov.f32 %fm3, {c_one};",
            "    @%p6 bra L_V4_DIAG_COMPUTE;",
            "    ld.global.v4.f32 {%fm0, %fm1, %fm2, %fm3}, [%rd_mres];",
            "L_V4_DIAG_COMPUTE:",
        ]
    )
    for s_idx, (rd_in_s, rd_out_s, fm_s, fb_s) in enumerate(
        (
            ("%rd_hin0", "%rd_hout0", "%fm0", "%fb0"),
            ("%rd_hin1", "%rd_hout1", "%fm1", "%fb1"),
            ("%rd_hin2", "%rd_hout2", "%fm2", "%fb2"),
            ("%rd_hin3", "%rd_hout3", "%fm3", "%fb3"),
        )
    ):
        lines.extend(
            _emit_load_v4_f32_or_bf16(rd_in_s, "%r_elem", "%p1", ("%fo0", "%fo1", "%fo2", "%fo3"), f"L_V4D_LD{s_idx}")
        )
        lines.extend(
            [
                f"    mul.rn.f32 %fo0, %fo0, {fm_s};",
                f"    mul.rn.f32 %fo1, %fo1, {fm_s};",
                f"    mul.rn.f32 %fo2, %fo2, {fm_s};",
                f"    mul.rn.f32 %fo3, %fo3, {fm_s};",
                f"    fma.rn.f32 %fo0, {fb_s}, %fs0, %fo0;",
                f"    fma.rn.f32 %fo1, {fb_s}, %fs1, %fo1;",
                f"    fma.rn.f32 %fo2, {fb_s}, %fs2, %fo2;",
                f"    fma.rn.f32 %fo3, {fb_s}, %fs3, %fo3;",
            ]
        )
        lines.extend(
            _emit_store_v4_f32_or_bf16(rd_out_s, "%r_elem", "%p1", ("%fo0", "%fo1", "%fo2", "%fo3"), f"L_V4D_ST{s_idx}")
        )
    lines.extend(
        [
            "    bra L_EXIT;",
            "",
            "    // =====================================================================",
            "    // SCALAR FALLBACK PATH (arbitrary D % 4 != 0, 100% in-place safe)",
            "    // =====================================================================",
            "L_SCALAR_PATH:",
            "    mov.u32 %r_elem, %r_gidx;",
            "    setp.ge.u32 %p8, %r_elem, %r_d;",
            "    @%p8 bra L_EXIT;",
        ]
    )
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_sub", "%r_elem", "%p2", "%fs0", "L_SC_SUB"))
    lines.append("    @%p3 bra L_SC_DIAG;")
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin0", "%r_elem", "%p1", "%fh00", "L_SC_H0"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin1", "%r_elem", "%p1", "%fh10", "L_SC_H1"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin2", "%r_elem", "%p1", "%fh20", "L_SC_H2"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin3", "%r_elem", "%p1", "%fh30", "L_SC_H3"))
    for s_idx, (fb_s, rd_out_s) in enumerate(
        (("%fb0", "%rd_hout0"), ("%fb1", "%rd_hout1"), ("%fb2", "%rd_hout2"), ("%fb3", "%rd_hout3"))
    ):
        m_off = s_idx * 16
        addr = f"[%rd_mres+{m_off}]" if m_off > 0 else "[%rd_mres]"
        lines.extend(
            [
                f"    ld.global.v4.f32 {{%fm0, %fm1, %fm2, %fm3}}, {addr};",
                f"    mul.rn.f32 %fo0, {fb_s}, %fs0;",
                "    fma.rn.f32 %fo0, %fm0, %fh00, %fo0;",
                "    fma.rn.f32 %fo0, %fm1, %fh10, %fo0;",
                "    fma.rn.f32 %fo0, %fm2, %fh20, %fo0;",
                "    fma.rn.f32 %fo0, %fm3, %fh30, %fo0;",
            ]
        )
        lines.extend(_emit_store_scalar_f32_or_bf16(rd_out_s, "%r_elem", "%p1", "%fo0", f"L_SC_ST{s_idx}"))
    lines.extend(
        [
            "    bra L_EXIT;",
            "",
            "L_SC_DIAG:",
            f"    mov.f32 %fm0, {c_one};",
            f"    mov.f32 %fm1, {c_one};",
            f"    mov.f32 %fm2, {c_one};",
            f"    mov.f32 %fm3, {c_one};",
            "    @%p6 bra L_SC_DIAG_COMPUTE;",
            "    ld.global.v4.f32 {%fm0, %fm1, %fm2, %fm3}, [%rd_mres];",
            "L_SC_DIAG_COMPUTE:",
        ]
    )
    for s_idx, (rd_in_s, rd_out_s, fm_s, fb_s) in enumerate(
        (
            ("%rd_hin0", "%rd_hout0", "%fm0", "%fb0"),
            ("%rd_hin1", "%rd_hout1", "%fm1", "%fb1"),
            ("%rd_hin2", "%rd_hout2", "%fm2", "%fb2"),
            ("%rd_hin3", "%rd_hout3", "%fm3", "%fb3"),
        )
    ):
        lines.extend(_emit_load_scalar_f32_or_bf16(rd_in_s, "%r_elem", "%p1", "%fo0", f"L_SCD_LD{s_idx}"))
        lines.extend(
            [
                f"    mul.rn.f32 %fo0, %fo0, {fm_s};",
                f"    fma.rn.f32 %fo0, {fb_s}, %fs0, %fo0;",
            ]
        )
        lines.extend(_emit_store_scalar_f32_or_bf16(rd_out_s, "%r_elem", "%p1", "%fo0", f"L_SCD_ST{s_idx}"))
    lines.extend(
        [
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_hc_residual_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Blackwell PTX 8.7/8.8 source for a named Wave 42B kernel."""
    if kernel_name == "hlx_fused_hc4_pre_rmsnorm_fp8_f32":
        return emit_fused_hc4_pre_rmsnorm_fp8_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == "hlx_fused_hc4_post_residual_f32":
        return emit_fused_hc4_post_residual_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown Wave 42B kernel {kernel_name!r}; expected one of {HC_RESIDUAL_NORM_KERNELS}"
    )


# =============================================================================
# Section 4: Exact FP64 CPU Reference & Bit-Exact OCP FP8-E4M3fn Codec
# =============================================================================
def _to_numpy_f64(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float64).numpy()
    return np.asarray(x, dtype=np.float64)


def quantize_ocp_fp8_e4m3fn_np(
    x: Any,
    *,
    scale_floor: float = FP8_SCALE_FLOOR,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Per-row dynamic OCP FP8-E4M3fn quantization (exact IEEE RNE + `satfinite`).

    Matches Blackwell hardware `cvt.rn.satfinite.e4m3x2.f32` bit-for-bit across all
    finite normal, subnormal, midpoint-tie, and saturation values.
    """
    np = _get_numpy()
    _, mids = _get_fp8_e4m3fn_tables()
    arr = _to_numpy_f64(x)
    was_1d = arr.ndim == 1
    arr2 = arr[None, :] if was_1d else arr.reshape(-1, arr.shape[-1])
    absmax = np.max(np.abs(arr2), axis=-1) if arr2.shape[-1] > 0 else np.zeros((arr2.shape[0],), dtype=np.float64)
    row_scale = np.maximum(absmax / float(FP8_E4M3_MAX), float(scale_floor))
    scaled = arr2 / row_scale[:, None]

    sign = np.where(np.signbit(scaled), np.uint8(0x80), np.uint8(0x00))
    mag = np.abs(scaled)
    idx = np.searchsorted(mids, mag, side="left")
    tie = (idx < 126) & (mag == mids[np.minimum(idx, 125)]) & ((idx & 1) == 1)
    mag_code = (idx + tie.astype(np.int64)).astype(np.uint8)
    q_u8 = np.where(np.isnan(scaled), np.uint8(0x7F), sign | mag_code)
    if was_1d:
        return q_u8[0], row_scale[0:1]
    return q_u8.reshape(arr.shape), row_scale.reshape(arr.shape[:-1])


def dequantize_ocp_fp8_e4m3fn_np(q_u8: Any, row_scale: Any) -> "np.ndarray":
    """Exact FP64 dequantization of OCP FP8-E4M3fn bytes (`q_u8`) with `row_scale`."""
    np = _get_numpy()
    lut, _ = _get_fp8_e4m3fn_tables()
    if _is_torch_tensor(q_u8):
        q_np = q_u8.detach().to(device="cpu").numpy().astype(np.uint8, copy=False)
    else:
        q_np = np.asarray(q_u8, dtype=np.uint8)
    s_np = _to_numpy_f64(row_scale)
    vals = lut[q_np]
    if vals.ndim == 1:
        scale_val = float(s_np.reshape(-1)[0])
        return vals * scale_val
    return vals * s_np.reshape(vals.shape[:-1] + (1,))


def ref_hc4_pre_rmsnorm_fp8_f64(
    h_streams: Any,
    alpha: Any,
    gamma: Any,
    *,
    eps: float = 1e-6,
    add_one: bool = True,
    emit_fp8: bool = False,
) -> tuple["np.ndarray", "np.ndarray | None", "np.ndarray | None"]:
    """Exact FP64 reference for `hlx_fused_hc4_pre_rmsnorm_fp8_f32`.

    Accepts `h_streams` of shape `(B, 4, D)` (or `(4, D)` unbatched), `alpha` of shape
    `(4,)` or `(B, 4)`, and `gamma` of shape `(D,)`.
    Returns `(x_norm_f64, q_u8_or_none, row_scale_f64_or_none)`.
    """
    np = _get_numpy()
    h = _to_numpy_f64(h_streams)
    unbatched = h.ndim == 2
    if unbatched:
        h = h[None, :, :]
    if h.ndim != 3 or h.shape[1] != HC_NUM_STREAMS:
        raise ValueError(f"Expected H shape (B, 4, D) or (4, D), got {tuple(h.shape)}")
    B, _, D = h.shape
    a = _to_numpy_f64(alpha)
    if a.ndim == 1:
        if a.shape != (HC_NUM_STREAMS,):
            raise ValueError(f"Expected alpha shape (4,) or (B, 4), got {tuple(a.shape)}")
        a_b = np.broadcast_to(a[None, :, None], (B, HC_NUM_STREAMS, 1))
    elif a.ndim == 2 and a.shape == (B, HC_NUM_STREAMS):
        a_b = a[:, :, None]
    else:
        raise ValueError(f"Expected alpha shape (4,) or ({B}, 4), got {tuple(a.shape)}")

    g = _to_numpy_f64(gamma).reshape(-1)
    if g.shape[0] != D:
        raise ValueError(f"Expected gamma length {D}, got {g.shape[0]}")

    x_in = np.sum(h * a_b, axis=1, dtype=np.float64)
    mean_sq = np.mean(x_in * x_in, axis=-1, keepdims=True, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(mean_sq + float(eps))
    w_eff = (1.0 + g) if add_one else g
    x_norm = x_in * inv_rms * w_eff[None, :]

    q_u8: Any = None
    row_scale: Any = None
    if emit_fp8:
        q_u8, row_scale = quantize_ocp_fp8_e4m3fn_np(x_norm)
        if unbatched:
            q_u8 = q_u8[0]
            row_scale = row_scale[0:1]

    if unbatched:
        return x_norm[0], q_u8, row_scale
    return x_norm, q_u8, row_scale


def ref_hc4_post_residual_f64(
    h_streams: Any,
    sublayer_out: Any,
    beta: Any,
    m_res: Any | None = None,
    *,
    diagonal: bool = False,
) -> "np.ndarray":
    """Exact FP64 reference for `hlx_fused_hc4_post_residual_f32`.

    Computes:
        H_next[b, s, d] = sum_{j=0..3} M_res[s, j] * H[b, j, d] + beta[s] * sublayer_out[b, d]
    """
    np = _get_numpy()
    h = _to_numpy_f64(h_streams)
    unbatched = h.ndim == 2
    if unbatched:
        h = h[None, :, :]
    if h.ndim != 3 or h.shape[1] != HC_NUM_STREAMS:
        raise ValueError(f"Expected H shape (B, 4, D) or (4, D), got {tuple(h.shape)}")
    B, _, D = h.shape

    sub = _to_numpy_f64(sublayer_out)
    if sub.ndim == 1:
        sub = sub[None, :]
    if sub.shape != (B, D):
        raise ValueError(f"Expected sublayer_out shape ({B}, {D}), got {tuple(sub.shape)}")

    bt = _to_numpy_f64(beta)
    if bt.ndim == 1:
        if bt.shape != (HC_NUM_STREAMS,):
            raise ValueError(f"Expected beta shape (4,) or ({B}, 4), got {tuple(bt.shape)}")
        bt_b = np.broadcast_to(bt[None, :, None], (B, HC_NUM_STREAMS, 1))
    elif bt.ndim == 2 and bt.shape == (B, HC_NUM_STREAMS):
        bt_b = bt[:, :, None]
    else:
        raise ValueError(f"Expected beta shape (4,) or ({B}, 4), got {tuple(bt.shape)}")

    if diagonal or m_res is None:
        if m_res is None:
            h_mixed = h.copy()
        else:
            md = _to_numpy_f64(m_res)
            if md.ndim == 1 and md.shape == (HC_NUM_STREAMS,):
                h_mixed = h * md[None, :, None]
            elif md.ndim == 2 and md.shape == (B, HC_NUM_STREAMS):
                h_mixed = h * md[:, :, None]
            elif md.ndim == 2 and md.shape == (HC_NUM_STREAMS, HC_NUM_STREAMS):
                diag_v = np.diag(md)
                h_mixed = h * diag_v[None, :, None]
            else:
                raise ValueError(
                    f"Expected diagonal m_res shape (4,) or ({B}, 4), got {tuple(md.shape)}"
                )
    else:
        m = _to_numpy_f64(m_res)
        if m.ndim == 2 and m.shape == (HC_NUM_STREAMS, HC_NUM_STREAMS):
            h_mixed = np.einsum("sj,bjd->bsd", m, h, optimize=True)
        elif m.ndim == 3 and m.shape == (B, HC_NUM_STREAMS, HC_NUM_STREAMS):
            h_mixed = np.einsum("bsj,bjd->bsd", m, h, optimize=True)
        else:
            raise ValueError(
                f"Expected full m_res shape (4, 4) or ({B}, 4, 4), got {tuple(m.shape)}"
            )

    out = h_mixed + bt_b * sub[:, None, :]
    if unbatched:
        return out[0]
    return out


# =============================================================================
# Section 5: `FusedHCResidualNormEngine` + Runtime Wiring Hook + Telemetry
# =============================================================================
class _DualAttachDescriptor:
    """Supports `FusedHCResidualNormEngine.attach_to_qwen4_runtime(rt)` as class OR instance call."""

    def __get__(self, instance: Any, owner: type) -> Any:
        if instance is not None:
            return lambda runtime, **kwargs: instance._attach_instance_to_qwen4_runtime(runtime, **kwargs)
        return lambda runtime, **kwargs: owner._build_and_attach_to_qwen4_runtime(runtime, **kwargs)


def _tensor_dtype_code(t: Any, name: str) -> int:
    torch = _get_torch()
    if t.dtype == torch.float32:
        return DTYPE_FP32
    if t.dtype == torch.bfloat16:
        return DTYPE_BF16
    raise TypeError(f"{name} must be float32 or bfloat16, got {t.dtype}")


def _ensure_f32_aligned16_cuda(t: Any) -> Any:
    """Ensure small parameter tensor (`alpha`, `beta`, `M_res`) is FP32, contiguous, 16B aligned."""
    torch = _get_torch()
    if t.dtype != torch.float32 or not t.is_contiguous() or (int(t.data_ptr()) & 15) != 0:
        return t.to(dtype=torch.float32).contiguous().clone()
    return t


class FusedHCResidualNormEngine:
    """Dual-Silicon Blackwell `.cubin` Engine for Fused 4-Stream HC Residual + RMSNorm + FP8.

    Compiles and dispatches:
      - `hlx_fused_hc4_pre_rmsnorm_fp8_f32`
      - `hlx_fused_hc4_post_residual_f32`
    with fail-closed `0 B` register spill verification (`lmem == 0`, `zero_spill == True`)
    across RTX 5090 (`sm_120a`, PTX 8.7) and DGX Spark (`sm_121a`, PTX 8.8), native
    `CUDAGraph`-capturable CUDA Driver dispatch, and bit-faithful FP64 CPU fallback.
    """

    attach_to_qwen4_runtime = _DualAttachDescriptor()

    def __init__(
        self,
        *,
        profile: str | HCResidualNormProfile | None = None,
        arch: str | None = None,
        assembler: BlackwellCubinAssembler | None = None,
        executor: _DualOSFastHCExecutor | None = None,
    ) -> None:
        self.profile: HCResidualNormProfile = select_hc_silicon_profile(
            profile if profile is not None else arch
        )
        self.default_arch: str = self.profile.arch
        self.assembler: BlackwellCubinAssembler = assembler or BlackwellCubinAssembler(
            default_arch=self.profile.arch
        )
        self._owns_executor: bool = executor is None
        self.executor: _DualOSFastHCExecutor = executor or _DualOSFastHCExecutor(
            assembler=self.assembler
        )
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._compiled: dict[tuple[str, str], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str], LoadedCubinKernel] = {}
        self._device_arch_by_ordinal: dict[int, str] = {}

        # Telemetry counters
        self._pre_calls: int = 0
        self._pre_cuda_calls: int = 0
        self._pre_cpu_calls: int = 0
        self._pre_fp8_calls: int = 0
        self._post_calls: int = 0
        self._post_cuda_calls: int = 0
        self._post_cpu_calls: int = 0
        self._post_inplace_calls: int = 0
        self._post_diagonal_calls: int = 0
        self._tokens_processed: int = 0
        self._attached_runtime_info: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # Compilation & Zero-Spill Loading (`BlackwellCubinAssembler`)
    # -------------------------------------------------------------------------
    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        ptx_version: str | None = None,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Assemble one Wave 42B kernel into a verified zero-spill ELF64 `.cubin`."""
        if kernel_name not in _HC_KERNEL_SET:
            raise ValueError(
                f"Unknown Wave 42B kernel {kernel_name!r}; expected one of {HC_RESIDUAL_NORM_KERNELS}"
            )
        eff_arch = str(arch or self.default_arch).strip().lower()
        key = (kernel_name, eff_arch)
        with self._lock:
            if use_cache and key in self._compiled:
                return self._compiled[key]
        eff_ptx_ver = ptx_version or select_ptx_version_for_arch(eff_arch)
        ptx_src = emit_hc_residual_kernel_ptx(
            kernel_name, arch=eff_arch, ptx_version=eff_ptx_ver
        )
        art = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            arch=eff_arch,
            kernel_name=kernel_name,
            enforce_zero_spill=self.profile.enforce_zero_spill,
            use_cache=use_cache,
        )
        if not art.stats.zero_spill or art.stats.lmem_bytes != 0:
            raise PTXZeroSpillViolationError(
                f"Kernel {kernel_name} ({eff_arch}) violated 0-spill invariant: {art.stats.to_dict()}",
                stats=art.stats,
            )
        with self._lock:
            self._compiled[key] = art
        return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile both Wave 42B `.cubin` kernels for `arch` (`sm_120a` or `sm_121a`)."""
        eff_arch = str(arch or self.default_arch).strip().lower()
        return {
            kname: self.compile_kernel(kname, arch=eff_arch, use_cache=use_cache)
            for kname in HC_RESIDUAL_NORM_KERNELS
        }

    def compile_dual_silicon(
        self,
        *,
        use_cache: bool = True,
    ) -> dict[str, dict[str, CompiledCubinArtifact]]:
        """Compile & verify zero-spill `.cubin`s for BOTH RTX 5090 (`sm_120a`) & DGX Spark (`sm_121a`)."""
        return {
            ARCH_RTX5090: self.compile_all(arch=ARCH_RTX5090, use_cache=use_cache),
            ARCH_DGX_SPARK: self.compile_all(arch=ARCH_DGX_SPARK, use_cache=use_cache),
        }

    def _resolve_device_arch(self, device: Any | None = None) -> str:
        if device is not None and hasattr(device, "type") and device.type == "cuda":
            idx = device.index
            if idx is None:
                idx = int(_get_torch().cuda.current_device())
            else:
                idx = int(idx)
            cached = self._device_arch_by_ordinal.get(idx)
            if cached is not None:
                return cached
            cc = _get_torch().cuda.get_device_capability(idx)
            if cc == (12, 1):
                arch = ARCH_DGX_SPARK
            elif cc == (12, 0):
                arch = ARCH_RTX5090
            else:
                arch = f"sm_{cc[0]}{cc[1]}"
            self._device_arch_by_ordinal[idx] = arch
            return arch
        return self.default_arch

    def _ensure_loaded(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        device_ordinal: int = 0,
    ) -> LoadedCubinKernel:
        eff_arch = self.default_arch if arch is None else arch
        key = (kernel_name, eff_arch)
        lk = self._loaded.get(key)
        if lk is not None:
            return lk
        eff_arch = str(eff_arch).strip().lower()
        key = (kernel_name, eff_arch)
        with self._lock:
            lk = self._loaded.get(key)
            if lk is not None:
                return lk
        art = self.compile_kernel(kernel_name, arch=eff_arch, use_cache=True)
        lk = self.executor.load_cubin(art, device_ordinal=device_ordinal)
        with self._lock:
            self._loaded[key] = lk
        return lk

    def _get_pre_arg_pack(self) -> tuple[list[Any], Any]:
        pack = getattr(self._tls, "pre_pack", None)
        if pack is None:
            vals = [
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
                ctypes.c_float(0.0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
            ]
            ptrs = (ctypes.c_void_p * 13)(*(ctypes.addressof(v) for v in vals))
            pack = (vals, ptrs)
            self._tls.pre_pack = pack
        return pack

    def _get_post_arg_pack(self) -> tuple[list[Any], Any]:
        pack = getattr(self._tls, "post_pack", None)
        if pack is None:
            vals = [
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
                ctypes.c_uint32(0),
            ]
            ptrs = (ctypes.c_void_p * 10)(*(ctypes.addressof(v) for v in vals))
            pack = (vals, ptrs)
            self._tls.post_pack = pack
        return pack

    def warmup(
        self,
        *,
        device: Any | None = None,
        arch: str | None = None,
    ) -> dict[str, LoadedCubinKernel]:
        """Compile & load both zero-spill `.cubin` kernels onto the active CUDA context."""
        if not is_cuda_visible_env_enabled():
            return {}
        torch = _get_torch()
        if not torch.cuda.is_available():
            return {}
        dev = torch.device(device) if device is not None else torch.device("cuda")
        if dev.type != "cuda":
            return {}
        ordinal = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        eff_arch = arch or self._resolve_device_arch(dev)
        # Ensure CUDA primary context is active before loading modules
        torch.cuda.set_device(ordinal)
        _ = torch.empty((1,), dtype=torch.float32, device=dev)
        return {
            kname: self._ensure_loaded(kname, arch=eff_arch, device_ordinal=ordinal)
            for kname in HC_RESIDUAL_NORM_KERNELS
        }

    def _should_use_cuda(self, tensor: Any, backend: str) -> bool:
        mode = str(backend).strip().lower()
        if mode == "cpu":
            return False
        if mode not in ("auto", "cuda"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'cuda', or 'cpu'")
        if not _is_torch_tensor(tensor):
            if mode == "cuda":
                raise TypeError("backend='cuda' requires a CUDA torch.Tensor")
            return False
        if not tensor.is_cuda:
            if mode == "cuda":
                raise ValueError("backend='cuda' requires tensors on a CUDA device")
            return False
        if not is_cuda_visible_env_enabled():
            if mode == "cuda":
                raise RuntimeError("CUDA is disabled via CUDA_VISIBLE_DEVICES")
            return False
        return True

    # -------------------------------------------------------------------------
    # Kernel 1 Dispatch: `hlx_fused_hc4_pre_rmsnorm_fp8_f32`
    # -------------------------------------------------------------------------
    def pre_rmsnorm_fp8(
        self,
        h_streams: Any,
        alpha: Any,
        gamma: Any,
        *,
        eps: float = 1e-6,
        add_one: bool = True,
        emit_fp8: bool = False,
        out_dtype: Any | None = None,
        x_norm_out: Any | None = None,
        q_u8_out: Any | None = None,
        row_scale_out: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute fused 4-stream HC pre-mix + Qwen4 RMSNorm + optional dynamic OCP FP8-E4M3fn.

        Args:
            h_streams: `(B, 4, D)` or `(4, D)` FP32/BF16 tensor or NumPy array.
            alpha: `(4,)` or `(B, 4)` stream mixing weights.
            gamma: `(D,)` RMSNorm weights (applied as `1 + gamma` when `add_one=True`).
            eps: RMSNorm variance floor (`1e-6` default).
            add_one: True for Qwen4 zero-centered `(1 + gamma)`, False for standard `gamma`.
            emit_fp8: If True, returns `(x_norm, q_u8, row_scale_f32)`; else returns `x_norm`.
            out_dtype: Output dtype for `x_norm` (defaults to `h_streams.dtype`).
            x_norm_out, q_u8_out, row_scale_out: Optional preallocated outputs for zero-alloc
                `CUDAGraph` capture/replay.
            backend: `"auto"`, `"cuda"`, or `"cpu"`.
            stream: Optional raw CUDA stream pointer (defaults to active PyTorch stream).
            synchronize: If True, synchronizes CUDA stream after launch.
        """
        use_cuda = self._should_use_cuda(h_streams, backend)
        if not use_cuda:
            return self._run_pre_cpu(
                h_streams,
                alpha,
                gamma,
                eps=eps,
                add_one=add_one,
                emit_fp8=emit_fp8,
                out_dtype=out_dtype,
                x_norm_out=x_norm_out,
                q_u8_out=q_u8_out,
                row_scale_out=row_scale_out,
            )

        torch = _get_torch()
        unbatched = h_streams.ndim == 2
        if unbatched:
            h_3d = h_streams.unsqueeze(0)
        elif h_streams.ndim == 3:
            h_3d = h_streams
        else:
            raise ValueError(f"Expected h_streams shape (B, 4, D) or (4, D), got {tuple(h_streams.shape)}")
        B, S, D = int(h_3d.shape[0]), int(h_3d.shape[1]), int(h_3d.shape[2])
        if S != HC_NUM_STREAMS:
            raise ValueError(f"Expected 4 HC streams, got S={S}")
        if B < 1 or D < 1:
            raise ValueError(f"B and D must be >= 1, got B={B}, D={D}")

        dev = h_3d.device
        h_c = h_3d if h_3d.is_contiguous() else h_3d.contiguous()
        in_dt_code = _tensor_dtype_code(h_c, "h_streams")

        if not _is_torch_tensor(alpha):
            alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=dev)
        else:
            alpha_t = alpha.to(device=dev) if alpha.device != dev else alpha
        if alpha_t.ndim == 1:
            if int(alpha_t.numel()) != HC_NUM_STREAMS:
                raise ValueError(f"Expected alpha shape (4,) or ({B}, 4), got {tuple(alpha_t.shape)}")
            alpha_per_tok = False
        elif alpha_t.ndim == 2 and tuple(alpha_t.shape) == (B, HC_NUM_STREAMS):
            alpha_per_tok = True
        else:
            raise ValueError(f"Expected alpha shape (4,) or ({B}, 4), got {tuple(alpha_t.shape)}")
        alpha_c = _ensure_f32_aligned16_cuda(alpha_t)

        if not _is_torch_tensor(gamma):
            gamma_t = torch.as_tensor(gamma, dtype=h_c.dtype, device=dev)
        else:
            gamma_t = gamma.to(device=dev) if gamma.device != dev else gamma
        gamma_c = gamma_t.reshape(-1)
        if int(gamma_c.numel()) != D:
            raise ValueError(f"Expected gamma length {D}, got {int(gamma_c.numel())}")
        if not gamma_c.is_contiguous():
            gamma_c = gamma_c.contiguous()
        w_dt_code = _tensor_dtype_code(gamma_c, "gamma")

        eff_out_dtype = out_dtype if out_dtype is not None else h_c.dtype
        if x_norm_out is not None:
            x_out_2d = x_norm_out.unsqueeze(0) if (unbatched and x_norm_out.ndim == 1) else x_norm_out
            if tuple(x_out_2d.shape) != (B, D) or not x_out_2d.is_contiguous() or x_out_2d.device != dev:
                raise ValueError(f"Invalid x_norm_out shape/device/contiguity: {tuple(x_out_2d.shape)}")
            out_dt_code = _tensor_dtype_code(x_out_2d, "x_norm_out")
        else:
            x_out_2d = torch.empty((B, D), dtype=eff_out_dtype, device=dev)
            out_dt_code = _tensor_dtype_code(x_out_2d, "x_norm_out")

        q_out_2d: Any = None
        rs_out_1d: Any = None
        q_ptr = 0
        rs_ptr = 0
        if emit_fp8:
            if q_u8_out is not None:
                q_out_2d = q_u8_out.unsqueeze(0) if (unbatched and q_u8_out.ndim == 1) else q_u8_out
                if (
                    tuple(q_out_2d.shape) != (B, D)
                    or q_out_2d.dtype != torch.uint8
                    or not q_out_2d.is_contiguous()
                    or q_out_2d.device != dev
                ):
                    raise ValueError(f"Invalid q_u8_out: shape={tuple(q_out_2d.shape)}, dtype={q_out_2d.dtype}")
            else:
                q_out_2d = torch.empty((B, D), dtype=torch.uint8, device=dev)
            if row_scale_out is not None:
                rs_out_1d = row_scale_out.reshape(-1)
                if (
                    int(rs_out_1d.numel()) != B
                    or rs_out_1d.dtype != torch.float32
                    or not rs_out_1d.is_contiguous()
                    or rs_out_1d.device != dev
                ):
                    raise ValueError(f"Invalid row_scale_out: shape={tuple(row_scale_out.shape)}")
            else:
                rs_out_1d = torch.empty((B,), dtype=torch.float32, device=dev)
            q_ptr = int(q_out_2d.data_ptr())
            rs_ptr = int(rs_out_1d.data_ptr())

        flags = 0
        if add_one:
            flags |= PRE_FLAG_ADD_ONE
        if emit_fp8:
            flags |= PRE_FLAG_EMIT_FP8
        if alpha_per_tok:
            flags |= PRE_FLAG_ALPHA_PER_TOKEN

        ordinal = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        eff_arch = self._resolve_device_arch(dev)
        lk = self._ensure_loaded("hlx_fused_hc4_pre_rmsnorm_fp8_f32", arch=eff_arch, device_ordinal=ordinal)
        stream_h = int(stream) if stream is not None else int(torch.cuda.current_stream(dev).cuda_stream)

        vals, params = self._get_pre_arg_pack()
        vals[0].value = int(h_c.data_ptr())
        vals[1].value = int(alpha_c.data_ptr())
        vals[2].value = int(gamma_c.data_ptr())
        vals[3].value = int(x_out_2d.data_ptr())
        vals[4].value = q_ptr
        vals[5].value = rs_ptr
        vals[6].value = B
        vals[7].value = D
        vals[8].value = float(eps)
        vals[9].value = in_dt_code
        vals[10].value = out_dt_code
        vals[11].value = w_dt_code
        vals[12].value = flags
        self.executor.launch_fast(
            lk,
            B,
            1,
            1,
            PRE_THREADS_PER_BLOCK,
            1,
            1,
            params,
            stream_h,
            shared_mem_bytes=0,
            synchronize=synchronize,
        )

        self._pre_calls += 1
        self._pre_cuda_calls += 1
        self._tokens_processed += B
        if emit_fp8:
            self._pre_fp8_calls += 1

        x_res = x_out_2d[0] if unbatched else x_out_2d
        if emit_fp8:
            q_res = q_out_2d[0] if unbatched else q_out_2d
            return x_res, q_res, rs_out_1d
        return x_res

    def _run_pre_cpu(
        self,
        h_streams: Any,
        alpha: Any,
        gamma: Any,
        *,
        eps: float,
        add_one: bool,
        emit_fp8: bool,
        out_dtype: Any | None,
        x_norm_out: Any | None,
        q_u8_out: Any | None,
        row_scale_out: Any | None,
    ) -> Any:
        x_f64, q_np, rs_f64 = ref_hc4_pre_rmsnorm_fp8_f64(
            h_streams,
            alpha,
            gamma,
            eps=eps,
            add_one=add_one,
            emit_fp8=emit_fp8,
        )
        B = 1 if x_f64.ndim == 1 else int(x_f64.shape[0])
        self._pre_calls += 1
        self._pre_cpu_calls += 1
        self._tokens_processed += B
        if emit_fp8:
            self._pre_fp8_calls += 1

        if _is_torch_tensor(h_streams):
            torch = _get_torch()
            eff_dt = out_dtype if out_dtype is not None else h_streams.dtype
            x_t = torch.from_numpy(x_f64.astype("float32", copy=False)).to(dtype=eff_dt, device=h_streams.device)
            if x_norm_out is not None:
                x_norm_out.copy_(x_t)
                x_t = x_norm_out
            if not emit_fp8:
                return x_t
            q_t = torch.from_numpy(q_np.copy()).to(device=h_streams.device)
            rs_t = torch.from_numpy(rs_f64.astype("float32", copy=False)).to(device=h_streams.device)
            if q_u8_out is not None:
                q_u8_out.copy_(q_t)
                q_t = q_u8_out
            if row_scale_out is not None:
                row_scale_out.copy_(rs_t)
                rs_t = row_scale_out
            return x_t, q_t, rs_t

        np = _get_numpy()
        x_arr = x_f64.astype(out_dtype if out_dtype is not None else np.float32, copy=False)
        if not emit_fp8:
            return x_arr
        return x_arr, q_np, rs_f64.astype(np.float32, copy=False)

    # -------------------------------------------------------------------------
    # Kernel 2 Dispatch: `hlx_fused_hc4_post_residual_f32`
    # -------------------------------------------------------------------------
    def post_residual(
        self,
        h_streams: Any,
        sublayer_out: Any,
        beta: Any,
        m_res: Any | None = None,
        *,
        diagonal: bool = False,
        in_place: bool = False,
        out: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute fused 4-stream HC post-sublayer residual mixing in ONE vectorized launch.

        Args:
            h_streams: `(B, 4, D)` or `(4, D)` FP32/BF16 tensor or NumPy array.
            sublayer_out: `(B, D)` or `(D,)` FP32/BF16 sublayer output.
            beta: `(4,)` or `(B, 4)` per-stream injection weights.
            m_res: Full `(4, 4)` / `(B, 4, 4)` mixing matrix, diagonal `(4,)` / `(B, 4)`,
                or `None` (exact identity `I_4` residual).
            diagonal: If True (or `m_res is None`), runs diagonal residual fast path.
            in_place: If True, updates `h_streams` in-place (100% race-free!).
            out: Optional preallocated output tensor `(B, 4, D)` for ping-pong / `CUDAGraph`.
            backend: `"auto"`, `"cuda"`, or `"cpu"`.
            stream: Optional raw CUDA stream pointer.
            synchronize: If True, synchronizes CUDA stream after launch.
        """
        use_cuda = self._should_use_cuda(h_streams, backend)
        eff_diag = bool(diagonal or m_res is None)
        if not use_cuda:
            return self._run_post_cpu(
                h_streams,
                sublayer_out,
                beta,
                m_res,
                diagonal=eff_diag,
                in_place=in_place,
                out=out,
            )

        torch = _get_torch()
        unbatched = h_streams.ndim == 2
        if unbatched:
            h_3d = h_streams.unsqueeze(0)
        elif h_streams.ndim == 3:
            h_3d = h_streams
        else:
            raise ValueError(f"Expected h_streams shape (B, 4, D) or (4, D), got {tuple(h_streams.shape)}")
        B, S, D = int(h_3d.shape[0]), int(h_3d.shape[1]), int(h_3d.shape[2])
        if S != HC_NUM_STREAMS:
            raise ValueError(f"Expected 4 HC streams, got S={S}")
        if B < 1 or D < 1:
            raise ValueError(f"B and D must be >= 1, got B={B}, D={D}")

        dev = h_3d.device
        if in_place and not h_3d.is_contiguous():
            raise ValueError("in_place=True requires a contiguous h_streams tensor")
        h_c = h_3d if h_3d.is_contiguous() else h_3d.contiguous()
        h_dt_code = _tensor_dtype_code(h_c, "h_streams")

        if not _is_torch_tensor(sublayer_out):
            sub_t = torch.as_tensor(sublayer_out, dtype=h_c.dtype, device=dev)
        else:
            sub_t = sublayer_out.to(device=dev) if sublayer_out.device != dev else sublayer_out
        sub_2d = sub_t.unsqueeze(0) if (unbatched and sub_t.ndim == 1) else sub_t
        if tuple(sub_2d.shape) != (B, D):
            raise ValueError(f"Expected sublayer_out shape ({B}, {D}), got {tuple(sub_2d.shape)}")
        sub_c = sub_2d if sub_2d.is_contiguous() else sub_2d.contiguous()
        sub_dt_code = _tensor_dtype_code(sub_c, "sublayer_out")

        if not _is_torch_tensor(beta):
            beta_t = torch.as_tensor(beta, dtype=torch.float32, device=dev)
        else:
            beta_t = beta.to(device=dev) if beta.device != dev else beta
        if beta_t.ndim == 1:
            if int(beta_t.numel()) != HC_NUM_STREAMS:
                raise ValueError(f"Expected beta shape (4,) or ({B}, 4), got {tuple(beta_t.shape)}")
            beta_per_tok = False
        elif beta_t.ndim == 2 and tuple(beta_t.shape) == (B, HC_NUM_STREAMS):
            beta_per_tok = True
        else:
            raise ValueError(f"Expected beta shape (4,) or ({B}, 4), got {tuple(beta_t.shape)}")
        beta_c = _ensure_f32_aligned16_cuda(beta_t)

        mres_ptr = 0
        mres_per_tok = False
        mres_c: Any = None
        if m_res is not None:
            if not _is_torch_tensor(m_res):
                mres_t = torch.as_tensor(m_res, dtype=torch.float32, device=dev)
            else:
                mres_t = m_res.to(device=dev) if m_res.device != dev else m_res
            if eff_diag:
                if mres_t.ndim == 1 and int(mres_t.numel()) == HC_NUM_STREAMS:
                    mres_per_tok = False
                elif mres_t.ndim == 2 and tuple(mres_t.shape) == (B, HC_NUM_STREAMS):
                    mres_per_tok = True
                elif mres_t.ndim == 2 and tuple(mres_t.shape) == (HC_NUM_STREAMS, HC_NUM_STREAMS):
                    mres_t = torch.diagonal(mres_t, 0).contiguous()
                    mres_per_tok = False
                else:
                    raise ValueError(
                        f"Expected diagonal m_res shape (4,) or ({B}, 4), got {tuple(mres_t.shape)}"
                    )
            else:
                if mres_t.ndim == 2 and tuple(mres_t.shape) == (HC_NUM_STREAMS, HC_NUM_STREAMS):
                    mres_per_tok = False
                elif mres_t.ndim == 3 and tuple(mres_t.shape) == (B, HC_NUM_STREAMS, HC_NUM_STREAMS):
                    mres_per_tok = True
                else:
                    raise ValueError(
                        f"Expected full m_res shape (4, 4) or ({B}, 4, 4), got {tuple(mres_t.shape)}"
                    )
            mres_c = _ensure_f32_aligned16_cuda(mres_t)
            mres_ptr = int(mres_c.data_ptr())

        if in_place:
            h_out_3d = h_c
        elif out is not None:
            h_out_3d = out.unsqueeze(0) if (unbatched and out.ndim == 2) else out
            if (
                tuple(h_out_3d.shape) != (B, HC_NUM_STREAMS, D)
                or h_out_3d.dtype != h_c.dtype
                or not h_out_3d.is_contiguous()
                or h_out_3d.device != dev
            ):
                raise ValueError(
                    f"Invalid out tensor: shape={tuple(h_out_3d.shape)}, dtype={h_out_3d.dtype}"
                )
        else:
            h_out_3d = torch.empty_like(h_c)

        flags = 0
        if eff_diag:
            flags |= POST_FLAG_DIAGONAL_MRES
        if beta_per_tok:
            flags |= POST_FLAG_BETA_PER_TOKEN
        if mres_per_tok:
            flags |= POST_FLAG_MRES_PER_TOKEN

        ordinal = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        eff_arch = self._resolve_device_arch(dev)
        lk = self._ensure_loaded("hlx_fused_hc4_post_residual_f32", arch=eff_arch, device_ordinal=ordinal)
        stream_h = int(stream) if stream is not None else int(torch.cuda.current_stream(dev).cuda_stream)

        block_x = int(self.profile.post_block_x)
        work_units = (D // 4) if (D % 4 == 0) else D
        grid_x = (work_units + block_x - 1) // block_x

        vals, params = self._get_post_arg_pack()
        vals[0].value = int(h_c.data_ptr())
        vals[1].value = int(sub_c.data_ptr())
        vals[2].value = int(beta_c.data_ptr())
        vals[3].value = mres_ptr
        vals[4].value = int(h_out_3d.data_ptr())
        vals[5].value = B
        vals[6].value = D
        vals[7].value = h_dt_code
        vals[8].value = sub_dt_code
        vals[9].value = flags
        self.executor.launch_fast(
            lk,
            grid_x,
            B,
            1,
            block_x,
            1,
            1,
            params,
            stream_h,
            shared_mem_bytes=0,
            synchronize=synchronize,
        )

        self._post_calls += 1
        self._post_cuda_calls += 1
        self._tokens_processed += B
        if in_place:
            self._post_inplace_calls += 1
        if eff_diag:
            self._post_diagonal_calls += 1

        return h_out_3d[0] if unbatched else h_out_3d

    def _run_post_cpu(
        self,
        h_streams: Any,
        sublayer_out: Any,
        beta: Any,
        m_res: Any | None,
        *,
        diagonal: bool,
        in_place: bool,
        out: Any | None,
    ) -> Any:
        out_f64 = ref_hc4_post_residual_f64(
            h_streams, sublayer_out, beta, m_res, diagonal=diagonal
        )
        B = 1 if out_f64.ndim == 2 else int(out_f64.shape[0])
        self._post_calls += 1
        self._post_cpu_calls += 1
        self._tokens_processed += B
        if in_place:
            self._post_inplace_calls += 1
        if diagonal:
            self._post_diagonal_calls += 1

        if _is_torch_tensor(h_streams):
            torch = _get_torch()
            res_t = torch.from_numpy(out_f64.astype("float32", copy=False)).to(
                dtype=h_streams.dtype, device=h_streams.device
            )
            if in_place:
                h_streams.copy_(res_t)
                return h_streams
            if out is not None:
                out.copy_(res_t)
                return out
            return res_t

        np = _get_numpy()
        res_np = out_f64.astype(getattr(h_streams, "dtype", np.float32), copy=False)
        if in_place and isinstance(h_streams, np.ndarray):
            h_streams[...] = res_np
            return h_streams
        return res_np

    # -------------------------------------------------------------------------
    # Drop-In Qwen4 Runtime Attachment (`attach_to_qwen4_runtime`) & Telemetry
    # -------------------------------------------------------------------------
    @classmethod
    def _build_and_attach_to_qwen4_runtime(
        cls,
        runtime: Any,
        *,
        profile: str | HCResidualNormProfile | None = None,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = profile if profile is not None else hw_prof.get("arch")
        engine = cls(profile=rt_arch)
        return engine._attach_instance_to_qwen4_runtime(
            runtime,
            auto_warmup=auto_warmup,
            bind_telemetry_method=bind_telemetry_method,
        )

    def _attach_instance_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach this Wave 42B `.cubin` engine non-intrusively onto `Qwen4E8NativeRuntime`."""
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.profile.arch).strip().lower()
        rt_dev = getattr(runtime, "device", "cuda")
        text_cfg = getattr(runtime, "text_config", None)
        rt_layers = int(getattr(text_cfg, "num_hidden_layers", QWEN4_NUM_LAYERS) or QWEN4_NUM_LAYERS)
        rt_hidden = int(getattr(text_cfg, "hidden_size", QWEN4_HIDDEN_SIZE) or QWEN4_HIDDEN_SIZE)
        rt_hc = int(getattr(text_cfg, "hc_count", HC_NUM_STREAMS) or HC_NUM_STREAMS)

        if rt_arch in SILICON_PROFILES and rt_arch != self.profile.arch:
            self.profile = select_hc_silicon_profile(rt_arch)
            self.default_arch = self.profile.arch

        discovered_hc = 0
        model_obj = getattr(runtime, "model", None)
        if model_obj is not None and hasattr(model_obj, "modules"):
            try:
                for mod in model_obj.modules():
                    tname = type(mod).__name__
                    if tname == "Qwen4MoeTextGatedResidual" or hasattr(mod, "hc_norm"):
                        discovered_hc += 1
            except Exception:
                discovered_hc = 0

        setattr(runtime, "_fused_hc_residual_norm_engine", self)
        setattr(runtime, "fused_hc4_pre_rmsnorm_fp8", self.pre_rmsnorm_fp8)
        setattr(runtime, "fused_hc4_post_residual", self.post_residual)
        if bind_telemetry_method:
            setattr(runtime, "fused_hc_residual_norm_telemetry", self.telemetry)

        hc_info = getattr(runtime, "_hc_residual_info", None)
        if isinstance(hc_info, dict):
            hc_info["fused_hc_residual_norm_attached"] = True
            hc_info["fused_hc_residual_norm_arch"] = self.profile.arch
            hc_info["fused_hc_residual_norm_kernels"] = list(HC_RESIDUAL_NORM_KERNELS)

        warm_kernels: list[str] = []
        if auto_warmup:
            loaded = self.warmup(device=rt_dev)
            warm_kernels = sorted(loaded.keys())

        info: dict[str, Any] = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "profile": self.profile.name,
            "arch": self.profile.arch,
            "ptx_version": self.profile.ptx_version,
            "num_layers": rt_layers,
            "hidden_size": rt_hidden,
            "hc_streams": rt_hc,
            "discovered_hc_modules": discovered_hc,
            "auto_warmed_up": bool(auto_warmup),
            "warmed_kernels": warm_kernels,
            "kernels": list(HC_RESIDUAL_NORM_KERNELS),
        }
        with self._lock:
            self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Detach this Wave 42B engine cleanly from a `Qwen4E8NativeRuntime` instance."""
        if getattr(runtime, "_fused_hc_residual_norm_engine", None) is self:
            setattr(runtime, "_fused_hc_residual_norm_engine", None)
        hc_info = getattr(runtime, "_hc_residual_info", None)
        if isinstance(hc_info, dict):
            hc_info["fused_hc_residual_norm_attached"] = False
        with self._lock:
            self._attached_runtime_info = {}

    def telemetry(self) -> dict[str, Any]:
        """Return `/health`-ready compilation, zero-spill, dispatch, and wiring telemetry."""
        with self._lock:
            compiled_summary = {
                f"{kname}@{arch}": art.summary()
                for (kname, arch), art in sorted(self._compiled.items())
            }
            loaded_summary = {
                f"{kname}@{arch}": {
                    "registers": lk.registers,
                    "smem_bytes": lk.smem_bytes,
                    "lmem_bytes": lk.lmem_bytes,
                    "launch_count": lk.launch_count,
                }
                for (kname, arch), lk in sorted(self._loaded.items())
            }
            all_zero_spill = bool(self._compiled) and all(
                art.stats.zero_spill and art.stats.lmem_bytes == 0
                for art in self._compiled.values()
            )
            return {
                "version": VERSION,
                "profile": self.profile.to_dict(),
                "arch": self.profile.arch,
                "ptx_version": self.profile.ptx_version,
                "kernels": list(HC_RESIDUAL_NORM_KERNELS),
                "compiled_kernels": compiled_summary,
                "loaded_kernels": loaded_summary,
                "zero_spill_verified": all_zero_spill,
                "pre_calls": self._pre_calls,
                "pre_cuda_calls": self._pre_cuda_calls,
                "pre_cpu_calls": self._pre_cpu_calls,
                "pre_fp8_calls": self._pre_fp8_calls,
                "post_calls": self._post_calls,
                "post_cuda_calls": self._post_cuda_calls,
                "post_cpu_calls": self._post_cpu_calls,
                "post_inplace_calls": self._post_inplace_calls,
                "post_diagonal_calls": self._post_diagonal_calls,
                "total_cubin_launches": self._pre_cuda_calls + self._post_cuda_calls,
                "tokens_processed": self._tokens_processed,
                "attached_runtime": dict(self._attached_runtime_info),
            }

    def close(self) -> None:
        """Unload loaded `.cubin` modules (if owned)."""
        if self._owns_executor:
            self.executor.close()
        with self._lock:
            self._loaded.clear()

    def __enter__(self) -> "FusedHCResidualNormEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# =============================================================================
# Section 6: Eager PyTorch Baselines & Live 40L (`121` Calls/Tok) Benchmark
# =============================================================================
def eager_hc4_pre_rmsnorm_fp8_torch(
    h_streams: Any,
    alpha: Any,
    gamma: Any,
    *,
    eps: float = 1e-6,
    add_one: bool = True,
    emit_fp8: bool = False,
) -> Any:
    """Unfused eager PyTorch baseline for 4-stream HC pre-mix + RMSNorm + dynamic FP8."""
    torch = _get_torch()
    h_f32 = h_streams.to(torch.float32)
    a_f32 = alpha.to(torch.float32)
    if a_f32.ndim == 1:
        x_in = (
            h_f32[:, 0, :] * a_f32[0]
            + h_f32[:, 1, :] * a_f32[1]
            + h_f32[:, 2, :] * a_f32[2]
            + h_f32[:, 3, :] * a_f32[3]
        )
    else:
        x_in = (h_f32 * a_f32.unsqueeze(-1)).sum(dim=1)
    inv_rms = torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w = gamma.to(torch.float32)
    if add_one:
        w = w + 1.0
    x_norm_f32 = x_in * inv_rms * w
    x_norm = x_norm_f32.to(dtype=h_streams.dtype)
    if not emit_fp8:
        return x_norm
    amax = x_norm_f32.abs().amax(dim=-1)
    row_scale = torch.clamp(amax / float(FP8_E4M3_MAX), min=float(FP8_SCALE_FLOOR))
    scaled = torch.clamp(x_norm_f32 / row_scale.unsqueeze(-1), -float(FP8_E4M3_MAX), float(FP8_E4M3_MAX))
    q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
    return x_norm, q_u8, row_scale


def eager_hc4_post_residual_torch(
    h_streams: Any,
    sublayer_out: Any,
    beta: Any,
    m_res: Any | None = None,
    *,
    diagonal: bool = False,
) -> Any:
    """Unfused eager PyTorch baseline for 4-stream HC post-sublayer residual mixing."""
    torch = _get_torch()
    h_f32 = h_streams.to(torch.float32)
    sub_f32 = sublayer_out.to(torch.float32)
    b_f32 = beta.to(torch.float32)
    b_exp = b_f32.view(1, HC_NUM_STREAMS, 1) if b_f32.ndim == 1 else b_f32.unsqueeze(-1)
    if diagonal or m_res is None:
        if m_res is None:
            mixed = h_f32
        else:
            md = m_res.to(torch.float32)
            md_exp = md.view(1, HC_NUM_STREAMS, 1) if md.ndim == 1 else md.unsqueeze(-1)
            mixed = h_f32 * md_exp
    else:
        m_f32 = m_res.to(torch.float32)
        if m_f32.ndim == 2:
            mixed = torch.einsum("sj,bjd->bsd", m_f32, h_f32)
        else:
            mixed = torch.einsum("bsj,bjd->bsd", m_f32, h_f32)
    return (mixed + b_exp * sub_f32.unsqueeze(1)).to(dtype=h_streams.dtype)


def benchmark_40l_hc_residual_eager_vs_cubin(
    engine: FusedHCResidualNormEngine | None = None,
    *,
    batch_size: int = 1,
    hidden_size: int = QWEN4_HIDDEN_SIZE,
    num_layers: int = QWEN4_NUM_LAYERS,
    dtype_name: str = "bfloat16",
    emit_fp8: bool = True,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    seed: int = 2026,
) -> dict[str, Any]:
    """Live RTX 5090 40-Layer (`121` calls/tok simulated) eager vs `.cubin` vs `CUDAGraph`.

    Simulates Qwen4's exact 40-layer Hyper-Connection decode schedule:
      - 40 layers x (pre_attn + post_attn + pre_mlp) + 1 final pre_mixer = `121` HC calls/tok
        (81 `pre_rmsnorm_fp8` + 40 `post_residual` calls chained across all 40 layers!),
      - Strictly `< 12 MB` peak VRAM!
    """
    torch = _get_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_40l_hc_residual_eager_vs_cubin requires a CUDA GPU")

    owns_engine = engine is None
    eng = engine or FusedHCResidualNormEngine()
    dev = torch.device("cuda")
    dt = torch.bfloat16 if dtype_name == "bfloat16" else torch.float32
    B = int(batch_size)
    D = int(hidden_size)
    L = int(num_layers)
    total_hc_calls = L * 3 + 1  # 40 * 3 + 1 = 121 calls/tok

    no_grad_ctx = torch.no_grad()
    no_grad_ctx.__enter__()
    try:
        eng.warmup(device=dev)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        mem_start = int(torch.cuda.memory_allocated(dev))

        g = torch.Generator(device="cpu").manual_seed(seed)
        h_init = torch.randn((B, HC_NUM_STREAMS, D), generator=g, dtype=torch.float32).to(device=dev, dtype=dt)
        sub_out = (torch.randn((B, D), generator=g, dtype=torch.float32) * 0.05).to(device=dev, dtype=dt)

        # Compact per-layer parameters (< 0.5 MB total for 40L!)
        alphas = [
            torch.softmax(torch.randn((HC_NUM_STREAMS,), generator=g, dtype=torch.float32), dim=0).to(dev)
            for _ in range(L * 2 + 1)
        ]
        gammas = [
            (torch.randn((D,), generator=g, dtype=torch.float32) * 0.05).to(device=dev, dtype=dt)
            for _ in range(L * 2 + 1)
        ]
        betas = [
            (torch.sigmoid(torch.randn((HC_NUM_STREAMS,), generator=g, dtype=torch.float32)) * 0.25).to(dev)
            for _ in range(L)
        ]
        # Near-orthogonal doubly-stochastic-like 4x4 residual matrices (stable over 40L!)
        eye4 = torch.eye(HC_NUM_STREAMS, dtype=torch.float32)
        m_mats = [
            (0.85 * eye4 + 0.15 * torch.softmax(torch.randn((4, 4), generator=g), dim=-1)).to(dev)
            for _ in range(L)
        ]

        # Preallocated ping-pong buffers for zero-alloc cubin / CUDAGraph
        h_buf = h_init.clone()
        x_buf = torch.empty((B, D), dtype=dt, device=dev)
        q_buf = torch.empty((B, D), dtype=torch.uint8, device=dev)
        s_buf = torch.empty((B,), dtype=torch.float32, device=dev)

        def _run_eager() -> Any:
            h_cur = h_init.clone()
            x_last = None
            for l_idx in range(L):
                _ = eager_hc4_pre_rmsnorm_fp8_torch(
                    h_cur, alphas[2 * l_idx], gammas[2 * l_idx], eps=1e-6, add_one=True, emit_fp8=emit_fp8
                )
                h_cur = eager_hc4_post_residual_torch(h_cur, sub_out, betas[l_idx], m_mats[l_idx])
                x_last = eager_hc4_pre_rmsnorm_fp8_torch(
                    h_cur, alphas[2 * l_idx + 1], gammas[2 * l_idx + 1], eps=1e-6, add_one=True, emit_fp8=emit_fp8
                )
            x_last = eager_hc4_pre_rmsnorm_fp8_torch(
                h_cur, alphas[2 * L], gammas[2 * L], eps=1e-6, add_one=True, emit_fp8=emit_fp8
            )
            return h_cur, x_last

        def _run_cubin_chain() -> None:
            for l_idx in range(L):
                eng.pre_rmsnorm_fp8(
                    h_buf,
                    alphas[2 * l_idx],
                    gammas[2 * l_idx],
                    eps=1e-6,
                    add_one=True,
                    emit_fp8=emit_fp8,
                    x_norm_out=x_buf,
                    q_u8_out=q_buf if emit_fp8 else None,
                    row_scale_out=s_buf if emit_fp8 else None,
                    backend="cuda",
                )
                eng.post_residual(
                    h_buf,
                    sub_out,
                    betas[l_idx],
                    m_mats[l_idx],
                    in_place=True,
                    backend="cuda",
                )
                eng.pre_rmsnorm_fp8(
                    h_buf,
                    alphas[2 * l_idx + 1],
                    gammas[2 * l_idx + 1],
                    eps=1e-6,
                    add_one=True,
                    emit_fp8=emit_fp8,
                    x_norm_out=x_buf,
                    q_u8_out=q_buf if emit_fp8 else None,
                    row_scale_out=s_buf if emit_fp8 else None,
                    backend="cuda",
                )
            eng.pre_rmsnorm_fp8(
                h_buf,
                alphas[2 * L],
                gammas[2 * L],
                eps=1e-6,
                add_one=True,
                emit_fp8=emit_fp8,
                x_norm_out=x_buf,
                q_u8_out=q_buf if emit_fp8 else None,
                row_scale_out=s_buf if emit_fp8 else None,
                backend="cuda",
            )

        # Warmup eager & cubin
        for _ in range(warmup_iters):
            _run_eager()
            h_buf.copy_(h_init)
            _run_cubin_chain()
        torch.cuda.synchronize(dev)

        # Measure Eager (40L, 121 HC ops/tok)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(bench_iters):
            _run_eager()
        ev_e.record()
        torch.cuda.synchronize(dev)
        eager_us = (ev_s.elapsed_time(ev_e) * 1000.0) / float(bench_iters)

        # Measure Fused `.cubin` (stream dispatch, 40L, 121 calls/tok)
        ev_s.record()
        for _ in range(bench_iters):
            h_buf.copy_(h_init)
            _run_cubin_chain()
        ev_e.record()
        torch.cuda.synchronize(dev)
        cubin_us = (ev_s.elapsed_time(ev_e) * 1000.0) / float(bench_iters)

        # Capture & measure `CUDAGraph` replay of entire 40L (121-call) `.cubin` chain!
        h_buf.copy_(h_init)
        _run_cubin_chain()
        torch.cuda.synchronize(dev)
        h_ref_direct = h_buf.clone()
        x_ref_direct = x_buf.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            h_buf.copy_(h_init)
            _run_cubin_chain()
        torch.cuda.synchronize(dev)

        for _ in range(warmup_iters):
            graph.replay()
        torch.cuda.synchronize(dev)
        graph_diff_h = float((h_buf - h_ref_direct).abs().max().item())
        graph_diff_x = float((x_buf - x_ref_direct).abs().max().item())

        ev_s.record()
        for _ in range(bench_iters):
            graph.replay()
        ev_e.record()
        torch.cuda.synchronize(dev)
        cudagraph_us = (ev_s.elapsed_time(ev_e) * 1000.0) / float(bench_iters)

        peak_delta_bytes = max(0, int(torch.cuda.max_memory_allocated(dev)) - mem_start)
        peak_vram_mb = peak_delta_bytes / (1024.0 * 1024.0)

        return {
            "version": VERSION,
            "arch": eng.profile.arch,
            "batch_size": B,
            "hidden_size": D,
            "num_layers": L,
            "hc_calls_per_tok": total_hc_calls,
            "dtype": dtype_name,
            "emit_fp8": bool(emit_fp8),
            "eager_40l_us": round(eager_us, 3),
            "cubin_40l_us": round(cubin_us, 3),
            "cudagraph_40l_us": round(cudagraph_us, 3),
            "speedup_cubin_x": round(eager_us / max(cubin_us, 1e-6), 2),
            "speedup_cudagraph_x": round(eager_us / max(cudagraph_us, 1e-6), 2),
            "cudagraph_max_diff_h": graph_diff_h,
            "cudagraph_max_diff_x": graph_diff_x,
            "peak_vram_mb": round(peak_vram_mb, 3),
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
    "BlackwellPTXAssembler",
    "CompiledCubinArtifact",
    "CUDADriverError",
    "DTYPE_BF16",
    "DTYPE_FP32",
    "FAST_PATH_MAX_D",
    "FP8_E4M3_MAX",
    "FP8_SCALE_FLOOR",
    "FusedHCResidualNormEngine",
    "HCResidualNormProfile",
    "HC_NUM_STREAMS",
    "HC_RESIDUAL_NORM_KERNELS",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "POST_FLAG_BETA_PER_TOKEN",
    "POST_FLAG_DIAGONAL_MRES",
    "POST_FLAG_MRES_PER_TOKEN",
    "PRE_FLAG_ADD_ONE",
    "PRE_FLAG_ALPHA_PER_TOKEN",
    "PRE_FLAG_EMIT_FP8",
    "PRE_THREADS_PER_BLOCK",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "QWEN4_HC_CALLS_PER_TOKEN",
    "QWEN4_HIDDEN_SIZE",
    "QWEN4_NUM_LAYERS",
    "SILICON_PROFILES",
    "VERSION",
    "benchmark_40l_hc_residual_eager_vs_cubin",
    "dequantize_ocp_fp8_e4m3fn_np",
    "eager_hc4_post_residual_torch",
    "eager_hc4_pre_rmsnorm_fp8_torch",
    "emit_fused_hc4_post_residual_ptx",
    "emit_fused_hc4_pre_rmsnorm_fp8_ptx",
    "emit_hc_residual_kernel_ptx",
    "get_dual_os_driver_candidates",
    "quantize_ocp_fp8_e4m3fn_np",
    "ref_hc4_post_residual_f64",
    "ref_hc4_pre_rmsnorm_fp8_f64",
    "select_hc_silicon_profile",
]
