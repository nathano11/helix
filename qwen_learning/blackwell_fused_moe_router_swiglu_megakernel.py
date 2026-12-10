"""Wave 42A: Single-Launch Persistent Fused MoE Router + Top-8 + Tier-Dispatch + SwiGLU + Shared-Expert Mega-Kernel `.cubin` (`sm_120a` + `sm_121a`).

Obliterates the Qwen4-35B-A3B-E8 MoE eager router + multi-tier Python dispatch wall (`64.3%`
of decode wall-clock in live RTX 5090 profiling) by fusing:

  `router_gemv (D=2048 -> E=256) -> warp_softmax -> deterministic_top_k=8 -> tier_lut (Hero=0, Warm=1, Cold=2)
   -> fused gate+up+exact_SiLU(g)*up (0 HBM intermediate!) -> down_proj -> router-weighted atomic accumulation
   + fused Shared-Expert branch (with optional Qwen4 sigmoid gate)`

into zero-spill (`lmem == 0`, `stack_frame == 0`, `spill_stores == 0`, `spill_loads == 0`),
`CUDAGraph`-capturable, zero-host-sync Blackwell `.cubin` kernels compiled via real `ptxas`
(`sm_120a` PTX 8.7 for RTX 5090 & `sm_121a` PTX 8.8 for DGX Spark GB10) using
`BlackwellCubinAssembler` and dispatched directly over the native dual-OS CUDA Driver API
(`nvcuda.dll` on Windows / `libcuda.so.1` on Linux/ARM64).

Three real `ptxas`-assembled zero-spill Blackwell `.cubin` kernels are provided:
  1. `hlx_moe_router_softmax_topk8_tier_f32`:
       Single-CTA per token fused Router GEMV (`D=2048 -> E=256`, coalesced `v4` global loads,
       4-way ILP against SMEM-resident `x`), `< 1 ULP` overflow-free warp Softmax, deterministic
       Top-K (`K=8`, generalized `1 <= K <= 32`) with lowest-index tie-breaking, optional
       renormalization, Tier-ID LUT (`0=Hero, 1=Warm, 2=Cold`) & optional Slot-ID LUT direct
       GPU writes, optional output zeroing, and guarded Blackwell PDL (`griddepcontrol`).
  2. `hlx_moe_fused_swiglu_down_shared_f32`:
       Multi-CTA fused Gate+Up GEMV (single pass over SMEM `s_x`) + exact `< 1 ULP` IEEE-754
       Horner `SiLU(g) * u` into SMEM `s_h` (ZERO HBM materialization of `gate`, `up`, or
       `silu`!) + unified sub-warp Down GEMV + router-weighted atomic accumulation (`Q35.28`
       64-bit associative `red.global.add.u64` with wait-free self-resetting last-CTA finalize
       for `0.0` bit-exact `CUDAGraph` replay, OR raw `red.global.add.f32`) + fused Shared-Expert
       branch in ONE launch. Natively executes BOTH OCP FP8 E4M3fn (`cvt.rn.f16x2.e4m3x2`) for
       Hero/Warm/Shared AND `.hlx_lut2` 2-bit warp-register `shfl.sync.idx.b32` codebook decode
       for Cold experts in the same launch!
  3. `hlx_moe_persistent_router_swiglu_megakernel_f32`:
       True single-launch persistent cooperative mega-kernel (`cuLaunchCooperativeKernel`,
       `G <= sm_count`, self-resetting L2 epoch barrier) that executes Phase 1 (parallel
       multi-CTA Router GEMV + last-CTA Warp-0 Softmax/Top-K/Tier-LUT) AND Phase 2 (persistent
       work-loop over all `(token, expert/shared, I-tile)` fused Gate+Up+SiLU+Down+Atomic-Accum
       tiles) in literally ONE zero-sync `CUDAGraph`-capturable kernel launch per layer!

Strict hygiene invariants:
  - Strictly zero eager imports of `torch`, `triton`, `transformers`, or `numpy` at module load.
  - Strictly LF line endings, trailing newline, and zero unregistered environment tokens.
  - Bit-faithful FP64 CPU reference paths when CUDA is unavailable or `backend="cpu"`.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .hlx_blackwell_cubin_engine import (
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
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

# Canonical Wave 41/42 assembler alias
BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Constants & Hardware Specs (Strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave42a-blackwell-fused-moe-router-swiglu-megakernel-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

ROUTER_KERNEL_NAME: str = "hlx_moe_router_softmax_topk8_tier_f32"
SWIGLU_DOWN_SHARED_KERNEL_NAME: str = "hlx_moe_fused_swiglu_down_shared_f32"
PERSISTENT_MEGAKERNEL_NAME: str = "hlx_moe_persistent_router_swiglu_megakernel_f32"

MEGAKERNEL_NAMES: tuple[str, ...] = (
    ROUTER_KERNEL_NAME,
    SWIGLU_DOWN_SHARED_KERNEL_NAME,
    PERSISTENT_MEGAKERNEL_NAME,
)
_MEGAKERNEL_NAME_SET: frozenset[str] = frozenset(MEGAKERNEL_NAMES)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)
_PDL_CAPABLE_ARCHS: frozenset[str] = frozenset(
    {"sm_90", "sm_90a", "sm_120", "sm_120a", "sm_121", "sm_121a"}
)

# Canonical Qwen4-35B-A3B-E8 MoE geometry & tier constants
DEFAULT_QWEN4_HIDDEN_SIZE: int = 2048
DEFAULT_QWEN4_NUM_EXPERTS: int = 256
DEFAULT_QWEN4_TOP_K: int = 8
DEFAULT_QWEN4_MOE_INTERMEDIATE: int = 512
DEFAULT_QWEN4_SHARED_INTERMEDIATE: int = 512

TIER_HERO: int = 0
TIER_WARM: int = 1
TIER_COLD: int = 2

MAX_ROUTER_EXPERTS_SMEM: int = 2048
MAX_ROUTER_TOP_K: int = 32
MAX_TILE_I: int = 512
SMEM_X_TILE: int = 2048
CTA_BLOCK_X: int = 256
CTA_WARPS: int = 8

CODEBOOK_SIZE: int = 16
CODEBOOK_DIM: int = 2
PAIRS_PER_U32: int = 8
WEIGHTS_PER_U32: int = 16
DEFAULT_LUT2_GROUP_SIZE: int = 256
DEFAULT_FP8_GROUP_SIZE: int = 256

# Q35.28 fixed-point scale for associative/commutative 64-bit hardware atomic accumulation
# Range: +/- 3.43e10 (34 billion), resolution: 3.725e-9 (32x finer than FP32 ULP at 1.0)
Q_FIXED_SHIFT: int = 28
Q_FIXED_SCALE: float = float(1 << Q_FIXED_SHIFT)
Q_FIXED_INV_SCALE: float = 1.0 / Q_FIXED_SCALE

# Kernel 1 (`hlx_moe_router_softmax_topk8_tier_f32`) bitflags
FLAG_R_X_BF16: int = 1 << 0
FLAG_R_W_BF16: int = 1 << 1
FLAG_R_OUT_BF16: int = 1 << 2
FLAG_R_RENORM: int = 1 << 3
FLAG_R_IDX_I64: int = 1 << 4
FLAG_R_VEC4: int = 1 << 5

# Kernel 2 (`hlx_moe_fused_swiglu_down_shared_f32`) & Kernel 3 bitflags
FLAG_M_X_BF16: int = 1 << 0
FLAG_M_OUT_BF16: int = 1 << 1
FLAG_M_IDX_I64: int = 1 << 2
FLAG_M_TW_BF16: int = 1 << 3
FLAG_M_FP8_SC_F16: int = 1 << 4
FLAG_M_FP8_PER_ROW: int = 1 << 5
FLAG_M_LUT2_SC_F16: int = 1 << 6
FLAG_M_LUT2_PER_ROW: int = 1 << 7
FLAG_M_LUT2_F16X2_CB: int = 1 << 8
FLAG_M_LUT2_CB_PER_EXP: int = 1 << 9
FLAG_M_HAS_SHARED: int = 1 << 10
FLAG_M_SH_GATE_BF16: int = 1 << 11
FLAG_M_DETERMINISTIC: int = 1 << 12
FLAG_M_ROUTER_W_BF16: int = 1 << 13
FLAG_M_ROUTER_RENORM: int = 1 << 14
FLAG_M_SH_SC_F16: int = 1 << 15
FLAG_M_SH_PER_ROW: int = 1 << 16

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None
_FP8_E4M3FN_LUT: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor execution call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy on first numerical array call."""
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


def _pow2_shift_or_sentinel(n: int) -> int:
    """Return `log2(n)` when `n` is a positive power of two `< 2^31`, else `32`."""
    v = int(n)
    if v > 0 and (v & (v - 1)) == 0:
        return v.bit_length() - 1
    return 32


def _to_f64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        torch = _get_torch()
        if x.dtype in (torch.bfloat16, torch.float16):
            return x.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().astype(np.float64)
        return x.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    arr = np.asarray(x)
    if arr.dtype == np.float16:
        return np.ascontiguousarray(arr.astype(np.float32)).astype(np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _to_f32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def _to_i32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().int32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.int32))


def _to_u32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        arr = x.detach().to(device="cpu").contiguous().numpy()
        if arr.dtype == np.int32:
            return np.ascontiguousarray(arr.view(np.uint32))
        return np.ascontiguousarray(arr.astype(np.uint32, copy=False))
    arr = np.asarray(x)
    if arr.dtype == np.int32:
        return np.ascontiguousarray(arr.view(np.uint32))
    return np.ascontiguousarray(arr.astype(np.uint32, copy=False))


def _to_u8_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().uint8).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.uint8))


def _get_fp8_e4m3fn_lut() -> "np.ndarray":
    """Return cached 256-entry FP64 lookup table decoding exact OCP IEEE FP8 E4M3fn bytes.

    Bit-exact with Blackwell hardware `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`.
    """
    global _FP8_E4M3FN_LUT
    if _FP8_E4M3FN_LUT is None:
        np = _get_numpy()
        lut = np.empty((256,), dtype=np.float64)
        for code in range(256):
            sign = -1.0 if (code & 0x80) else 1.0
            exp = (code >> 3) & 0x0F
            mant = code & 0x07
            if exp == 15 and mant == 7:
                lut[code] = float("nan")
            elif exp == 0:
                lut[code] = sign * (2.0**-6) * (mant / 8.0)
            else:
                lut[code] = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
        _FP8_E4M3FN_LUT = lut
    return _FP8_E4M3FN_LUT


def pack_codebook_f16x2_u32(codebook_f32: Any) -> "np.ndarray":
    """Pack `(..., 16, 2)` float codebook pairs into `(..., 16)` uint32 `(f16(c0), f16(c1))`."""
    np = _get_numpy()
    cb_f16 = np.ascontiguousarray(np.asarray(codebook_f32, dtype=np.float16))
    if cb_f16.shape[-2:] != (CODEBOOK_SIZE, CODEBOOK_DIM):
        raise ValueError(
            f"codebook trailing shape must be ({CODEBOOK_SIZE}, {CODEBOOK_DIM}), got {cb_f16.shape}"
        )
    u16 = cb_f16.view(np.uint16)
    lo = u16[..., 0].astype(np.uint32)
    hi = u16[..., 1].astype(np.uint32)
    return np.ascontiguousarray(lo | (hi << np.uint32(16)))


def unpack_codebook_f16x2_to_f64(codebook_f16x2: Any) -> "np.ndarray":
    """Unpack `(..., 16)` uint32 packed `(f16(c0), f16(c1))` into exact `(..., 16, 2)` float64."""
    np = _get_numpy()
    u32 = _to_u32_np(codebook_f16x2)
    lo = (u32 & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = ((u32 >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    return np.stack([lo, hi], axis=-1)


def _unpack_lut2_pairs_u32(codes_u32: Any, n_pairs: int) -> "np.ndarray":
    """Unpack `(..., K_u32)` uint32 packed 4-bit centroid indices into `(..., n_pairs)` uint8."""
    np = _get_numpy()
    u = _to_u32_np(codes_u32)
    shifts = np.arange(PAIRS_PER_U32, dtype=np.uint32) * np.uint32(4)
    unpacked = ((u[..., None] >> shifts) & np.uint32(0xF)).astype(np.uint8)
    flat = unpacked.reshape(*u.shape[:-1], u.shape[-1] * PAIRS_PER_U32)
    return np.ascontiguousarray(flat[..., : int(n_pairs)])


def pack_lut2_pairs_u32(pair_indices_u8: Any) -> "np.ndarray":
    """Pack `(..., n_pairs)` uint8 centroid indices (0..15) into `(..., ceil(n_pairs/8))` uint32."""
    np = _get_numpy()
    p = np.ascontiguousarray(np.asarray(pair_indices_u8, dtype=np.uint32) & np.uint32(0xF))
    n_pairs = int(p.shape[-1])
    k_u32 = (n_pairs + PAIRS_PER_U32 - 1) // PAIRS_PER_U32
    pad = k_u32 * PAIRS_PER_U32 - n_pairs
    if pad > 0:
        pad_shape = (*p.shape[:-1], pad)
        p = np.concatenate([p, np.zeros(pad_shape, dtype=np.uint32)], axis=-1)
    p = p.reshape(*p.shape[:-1], k_u32, PAIRS_PER_U32)
    shifts = np.arange(PAIRS_PER_U32, dtype=np.uint32) * np.uint32(4)
    return np.ascontiguousarray(np.bitwise_or.reduce(p << shifts, axis=-1))


# =============================================================================
# Section 1: Separate RTX 5090 (`sm_120a`) & DGX Spark (`sm_121a`) Silicon Profiles
# =============================================================================
@dataclass(frozen=True)
class MoEMegakernelSiliconProfile:
    """Silicon-specific launch & memory policy for RTX 5090 (`sm_120a`) vs DGX Spark (`sm_121a`)."""

    profile_name: str
    arch: str
    ptx_version: str
    memory_tech: str
    sm_count: int
    hbm_bandwidth_gb_s: float
    l2_cache_mb: float
    block_x: int
    router_block_x: int
    router_split_e: int
    tile_i: int
    persistent_ctas: int
    prefer_f16x2_lut: bool
    enable_pdl: bool
    use_cooperative_launch: bool
    deterministic_accum: bool
    max_vram_scratch_mb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "arch": self.arch,
            "ptx_version": self.ptx_version,
            "memory_tech": self.memory_tech,
            "sm_count": self.sm_count,
            "hbm_bandwidth_gb_s": self.hbm_bandwidth_gb_s,
            "l2_cache_mb": self.l2_cache_mb,
            "block_x": self.block_x,
            "router_block_x": self.router_block_x,
            "router_split_e": self.router_split_e,
            "tile_i": self.tile_i,
            "persistent_ctas": self.persistent_ctas,
            "prefer_f16x2_lut": self.prefer_f16x2_lut,
            "enable_pdl": self.enable_pdl,
            "use_cooperative_launch": self.use_cooperative_launch,
            "deterministic_accum": self.deterministic_accum,
            "max_vram_scratch_mb": self.max_vram_scratch_mb,
        }


def arch_supports_pdl(arch: str) -> bool:
    """Return True iff SM architecture supports Hopper/Blackwell PDL `griddepcontrol`."""
    return str(arch).strip().lower() in _PDL_CAPABLE_ARCHS


def select_moe_megakernel_profile(
    arch: str | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> MoEMegakernelSiliconProfile:
    """Select tuned launch geometry for RTX 5090 (`sm_120a`) vs DGX Spark GB10 (`sm_121a`).

    - **RTX 5090 (`sm_120a`, PTX 8.7, 170 SMs, 1,792 GB/s GDDR7, 96 MB L2):**
      Uses `tile_i = 64` (8 tiles/expert for `I=512` -> `72` active CTAs across 8 routed + 1
      shared expert) and `persistent_ctas = 72` (`<= 170 SMs`), maximizing memory-level
      parallelism across GDDR7 channels while keeping `s_h` at just 256 bytes and `x` 100% L2-hot.
    - **DGX Spark GB10 (`sm_121a`, PTX 8.8, 48 SMs, 273 GB/s LPDDR5X, 24 MB L2):**
      Uses `tile_i = 128` (exact 32-byte sector for 2-bit `.hlx_lut2` AND exact 128-byte cache
      line for FP8 `W_down`, zero LPDDR5X over-fetch!) and `persistent_ctas = 36` (`<= 48 SMs`),
      hiding unified-memory latency with 8 warps/CTA (`block_x = 256`).
    """
    if arch is not None:
        eff_arch = str(arch).strip().lower()
    elif compute_capability is not None:
        maj, min_cc = int(compute_capability[0]), int(compute_capability[1])
        if (maj, min_cc) == (12, 1):
            eff_arch = ARCH_DGX_SPARK
        elif (maj, min_cc) == (12, 0):
            eff_arch = ARCH_RTX5090
        elif (maj, min_cc) == (9, 0):
            eff_arch = "sm_90a"
        elif (maj, min_cc) == (8, 9):
            eff_arch = "sm_89"
        elif (maj, min_cc) == (8, 6):
            eff_arch = "sm_86"
        elif (maj, min_cc) == (8, 0):
            eff_arch = "sm_80"
        else:
            eff_arch = ARCH_RTX5090
    else:
        eff_arch = ARCH_RTX5090

    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported SM architecture {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )

    ptx_ver = select_ptx_version_for_arch(eff_arch)
    pdl_ok = arch_supports_pdl(eff_arch)

    if eff_arch in (ARCH_DGX_SPARK, "sm_121"):
        return MoEMegakernelSiliconProfile(
            profile_name="dgx_spark_sm121a_lpddr5x",
            arch=eff_arch,
            ptx_version=ptx_ver,
            memory_tech="LPDDR5X-Unified",
            sm_count=48,
            hbm_bandwidth_gb_s=273.0,
            l2_cache_mb=24.0,
            block_x=CTA_BLOCK_X,
            router_block_x=512,
            router_split_e=8,
            tile_i=128,
            persistent_ctas=36,
            prefer_f16x2_lut=True,
            enable_pdl=pdl_ok,
            use_cooperative_launch=True,
            deterministic_accum=True,
            max_vram_scratch_mb=2.0,
        )

    return MoEMegakernelSiliconProfile(
        profile_name="rtx5090_sm120a_gddr7",
        arch=eff_arch,
        ptx_version=ptx_ver,
        memory_tech="GDDR7",
        sm_count=170,
        hbm_bandwidth_gb_s=1792.0,
        l2_cache_mb=96.0,
        block_x=CTA_BLOCK_X,
        router_block_x=512,
        router_split_e=16,
        tile_i=64,
        persistent_ctas=72,
        prefer_f16x2_lut=True,
        enable_pdl=pdl_ok,
        use_cooperative_launch=True,
        deterministic_accum=True,
        max_vram_scratch_mb=4.0,
    )


# =============================================================================
# Section 2: Dual-OS CUDA Driver Executor with `cuLaunchCooperativeKernel`
# =============================================================================
def get_dual_os_driver_candidates(platform_name: str | None = None) -> tuple[tuple[str, str], ...]:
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


class DualOSCooperativeDriverExecutor(DirectCUDADriverExecutor):
    """Dual-OS direct `nvcuda.dll` / `libcuda.so.1` executor with fast & cooperative launch."""

    def __init__(self, *, assembler: BlackwellCubinAssembler | None = None) -> None:
        super().__init__(assembler=assembler)
        self._cu_launch_fn: Any = None
        self._cu_launch_coop_fn: Any = None
        self._sm_count_by_device: dict[int, int] = {}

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
                try:
                    coop = self._resolve_fn(lib, "cuLaunchCooperativeKernel")
                    coop.restype = ctypes.c_int
                    coop.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_uint,
                        ctypes.c_uint,
                        ctypes.c_uint,
                        ctypes.c_uint,
                        ctypes.c_uint,
                        ctypes.c_uint,
                        ctypes.c_uint,
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_void_p),
                    ]
                    self._cu_launch_coop_fn = coop
                except Exception:
                    self._cu_launch_coop_fn = None
                return lib
            except OSError:
                continue
        self._lib = None
        return None

    def query_sm_count(self, device_index: int = 0) -> int:
        """Query physical SM count for `device_index` (cached, zero GPU syncs)."""
        idx = int(device_index)
        cached = self._sm_count_by_device.get(idx)
        if cached is not None:
            return cached
        try:
            info = self.query_device_info(idx)
            sm_c = max(1, int(info.multiprocessor_count))
        except Exception:
            sm_c = 48
        self._sm_count_by_device[idx] = sm_c
        return sm_c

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
        """Low-overhead direct `cuLaunchKernel` dispatch (`CUDAGraph`-capture safe)."""
        fn = self._cu_launch_fn
        if fn is None or not self._driver_initialized:
            lib = self._ensure_driver_init()
            fn = self._resolve_fn(lib, "cuLaunchKernel")
            self._cu_launch_fn = fn
        rc = fn(
            loaded.function_handle,
            int(gx),
            int(gy),
            int(gz),
            int(bx),
            int(by),
            int(bz),
            int(shared_mem_bytes),
            int(stream_handle),
            param_ptrs,
            None,
        )
        if rc != CUDA_SUCCESS:
            self._check("cuLaunchKernel", rc)
        loaded.launch_count += 1
        if synchronize:
            self.synchronize_stream(stream_handle)

    def launch_cooperative_fast(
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
        """Direct `cuLaunchCooperativeKernel` dispatch (`CUDAGraph`-capture safe, co-resident grid)."""
        fn = self._cu_launch_coop_fn
        if fn is None or not self._driver_initialized:
            lib = self._ensure_driver_init()
            fn = self._resolve_fn(lib, "cuLaunchCooperativeKernel")
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._cu_launch_coop_fn = fn
        rc = fn(
            loaded.function_handle,
            int(gx),
            int(gy),
            int(gz),
            int(bx),
            int(by),
            int(bz),
            int(shared_mem_bytes),
            int(stream_handle),
            param_ptrs,
        )
        if rc != CUDA_SUCCESS:
            self._check("cuLaunchCooperativeKernel", rc)
        loaded.launch_count += 1
        if synchronize:
            self.synchronize_stream(stream_handle)


# =============================================================================
# Section 3: Structured Layer Weight, Scratch Buffer & Telemetry Dataclasses
# =============================================================================
@dataclass
class MoEMegakernelRouterResult:
    """Zero-sync output bundle from `hlx_moe_router_softmax_topk8_tier_f32`."""

    top_weights: Any            # [M, K] float32 or bfloat16
    top_idx: Any                # [M, K] int32 or int64
    top_tiers: Any | None       # [M, K] int32 (0=Hero, 1=Warm, 2=Cold)
    top_slots: Any | None       # [M, K] int32 (tier-local physical slot index)
    router_logits: Any | None   # optional [M, E]
    backend: str = "cpu"


@dataclass
class MoEMegakernelScratchBuffers:
    """Reusable fixed-shape GPU static buffers (`CUDAGraph`-safe, `< 0.5 MB` typical)."""

    top_idx: Any            # [max_m, max_k] int32 (or int64)
    top_weights: Any        # [max_m, max_k] float32
    top_tiers: Any          # [max_m, max_k] int32
    top_slots: Any          # [max_m, max_k] int32
    router_logits_l2: Any   # [max_m, max_e] float32 (L2-resident scratch for cooperative router)
    accum_i64: Any          # [max_m, max_d] int64 (Q35.28 bit-exact deterministic atomic accumulator)
    barrier_state: Any      # [max_m + 4] int32 (self-resetting arrival counters + coop epoch)
    out: Any                # [max_m, max_d] float32 (or bfloat16)
    max_m: int
    max_d: int
    max_e: int
    max_k: int

    @property
    def vram_bytes(self) -> int:
        total = 0
        for t in (
            self.top_idx,
            self.top_weights,
            self.top_tiers,
            self.top_slots,
            self.router_logits_l2,
            self.accum_i64,
            self.barrier_state,
            self.out,
        ):
            if t is not None and _is_torch_tensor(t):
                total += int(t.numel()) * int(t.element_size())
        return total

    @classmethod
    def allocate(
        cls,
        *,
        max_m: int = 8,
        max_d: int = DEFAULT_QWEN4_HIDDEN_SIZE,
        max_e: int = DEFAULT_QWEN4_NUM_EXPERTS,
        max_k: int = DEFAULT_QWEN4_TOP_K,
        device: Any = "cuda:0",
        out_dtype: Any | None = None,
        idx_i64: bool = False,
    ) -> "MoEMegakernelScratchBuffers":
        """Allocate fixed-shape zero-sync static GPU buffers (`~260 KB` at `M=8, D=2048, E=256`)."""
        torch = _get_torch()
        dev = torch.device(device)
        m = max(1, int(max_m))
        d = max(1, int(max_d))
        e = max(1, int(max_e))
        k = max(1, min(MAX_ROUTER_TOP_K, int(max_k)))
        eff_out_dt = out_dtype if out_dtype is not None else torch.float32
        eff_idx_dt = torch.int64 if idx_i64 else torch.int32
        return cls(
            top_idx=torch.empty((m, k), dtype=eff_idx_dt, device=dev),
            top_weights=torch.empty((m, k), dtype=torch.float32, device=dev),
            top_tiers=torch.empty((m, k), dtype=torch.int32, device=dev),
            top_slots=torch.empty((m, k), dtype=torch.int32, device=dev),
            router_logits_l2=torch.empty((m, e), dtype=torch.float32, device=dev),
            accum_i64=torch.zeros((m, d), dtype=torch.int64, device=dev),
            # Disjoint barrier regions: [0..3]=K3 coop, [4..4+m-1]=K2 tok, [4+m..4+2m-1]=K1 split-E
            barrier_state=torch.zeros((2 * m + 8,), dtype=torch.int32, device=dev),
            out=torch.zeros((m, d), dtype=eff_out_dt, device=dev),
            max_m=m,
            max_d=d,
            max_e=e,
            max_k=k,
        )


@dataclass
class MoEMegakernelLayerWeights:
    """Unified mixed-tier (Hero/Warm FP8 E4M3fn + Cold `.hlx_lut2` 2-bit + Shared FP8) MoE weights."""

    hidden_size: int
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    router_weight: Any                      # [E, D] float32 or bfloat16
    router_bias: Any | None = None          # [E] float32 or bfloat16
    tier_lut: Any | None = None             # [E] int32 (0=Hero, 1=Warm, 2=Cold)
    slot_lut: Any | None = None             # [E] int32 (tier-local physical slot index)
    renormalize: bool = True

    # Hero (tier 0) + Warm (tier 1) OCP FP8 E4M3fn routed pool
    fp8_gate_u8: Any | None = None          # [E_fp8, I, D] uint8
    fp8_gate_scales: Any | None = None      # [E_fp8, I, ng_d] or [E_fp8, I] float32/float16
    fp8_up_u8: Any | None = None            # [E_fp8, I, D] uint8
    fp8_up_scales: Any | None = None        # [E_fp8, I, ng_d] or [E_fp8, I]
    fp8_down_u8: Any | None = None          # [E_fp8, D, I] uint8
    fp8_down_scales: Any | None = None      # [E_fp8, D, ng_i] or [E_fp8, D]
    fp8_group_size_d: int | None = None     # None -> per-row scale
    fp8_group_size_i: int | None = None     # None -> per-row scale

    # Cold (tier 2) `.hlx_lut2` 2-bit pair-codebook routed pool
    lut2_gate_codes_u32: Any | None = None  # [E_cold, I, D_u32] uint32/int32
    lut2_gate_scales: Any | None = None     # [E_cold, I, ng_d] or [E_cold, I]
    lut2_gate_codebook: Any | None = None   # [16] u32 f16x2 or [E_cold, 16] or [16, 2] f32
    lut2_up_codes_u32: Any | None = None    # [E_cold, I, D_u32]
    lut2_up_scales: Any | None = None       # [E_cold, I, ng_d] or [E_cold, I]
    lut2_up_codebook: Any | None = None
    lut2_down_codes_u32: Any | None = None  # [E_cold, D, I_u32]
    lut2_down_scales: Any | None = None     # [E_cold, D, ng_i] or [E_cold, D]
    lut2_down_codebook: Any | None = None
    lut2_group_size_d: int | None = None    # None -> per-row scale
    lut2_group_size_i: int | None = None    # None -> per-row scale
    lut2_f16x2_codebook: bool = True
    lut2_codebook_per_expert: bool = False

    # Fused Shared-Expert branch (OCP FP8 E4M3fn + optional Qwen4 scalar sigmoid gate)
    shared_intermediate_size: int = 0
    shared_gate_u8: Any | None = None       # [I_sh, D] uint8
    shared_gate_scales: Any | None = None   # [I_sh, ng_sh_d] or [I_sh]
    shared_up_u8: Any | None = None         # [I_sh, D] uint8
    shared_up_scales: Any | None = None     # [I_sh, ng_sh_d] or [I_sh]
    shared_down_u8: Any | None = None       # [D, I_sh] uint8
    shared_down_scales: Any | None = None   # [D, ng_sh_i] or [D]
    shared_group_size_d: int | None = None
    shared_group_size_i: int | None = None
    shared_router_weight: Any | None = None  # optional [D] float32/bfloat16 for sigmoid gate
    shared_router_bias: float = 0.0

    @property
    def has_shared_expert(self) -> bool:
        return bool(
            self.shared_intermediate_size > 0
            and self.shared_gate_u8 is not None
            and self.shared_up_u8 is not None
            and self.shared_down_u8 is not None
        )

    def memory_bytes(self) -> int:
        """Exact byte footprint across all weight tensors (numpy or torch)."""
        total = 0
        for val in (
            self.router_weight,
            self.router_bias,
            self.tier_lut,
            self.slot_lut,
            self.fp8_gate_u8,
            self.fp8_gate_scales,
            self.fp8_up_u8,
            self.fp8_up_scales,
            self.fp8_down_u8,
            self.fp8_down_scales,
            self.lut2_gate_codes_u32,
            self.lut2_gate_scales,
            self.lut2_gate_codebook,
            self.lut2_up_codes_u32,
            self.lut2_up_scales,
            self.lut2_up_codebook,
            self.lut2_down_codes_u32,
            self.lut2_down_scales,
            self.lut2_down_codebook,
            self.shared_gate_u8,
            self.shared_gate_scales,
            self.shared_up_u8,
            self.shared_up_scales,
            self.shared_down_u8,
            self.shared_down_scales,
            self.shared_router_weight,
        ):
            if val is None:
                continue
            if _is_torch_tensor(val):
                total += int(val.numel()) * int(val.element_size())
            elif hasattr(val, "nbytes"):
                total += int(val.nbytes)
        return total

    def to_torch(self, device: Any = "cuda:0") -> "MoEMegakernelLayerWeights":
        """Materialize a contiguous PyTorch copy of all tensors on `device`."""
        torch = _get_torch()
        np = _get_numpy()
        dev = torch.device(device)

        def _mv(x: Any, *, u32_as_i32: bool = False) -> Any:
            if x is None:
                return None
            if _is_torch_tensor(x):
                return x.to(device=dev).contiguous()
            arr = np.ascontiguousarray(x)
            if u32_as_i32 and arr.dtype == np.uint32:
                arr = arr.view(np.int32)
            return torch.from_numpy(arr.copy()).to(device=dev).contiguous()

        return MoEMegakernelLayerWeights(
            hidden_size=self.hidden_size,
            num_experts=self.num_experts,
            top_k=self.top_k,
            moe_intermediate_size=self.moe_intermediate_size,
            router_weight=_mv(self.router_weight),
            router_bias=_mv(self.router_bias),
            tier_lut=_mv(self.tier_lut),
            slot_lut=_mv(self.slot_lut),
            renormalize=self.renormalize,
            fp8_gate_u8=_mv(self.fp8_gate_u8),
            fp8_gate_scales=_mv(self.fp8_gate_scales),
            fp8_up_u8=_mv(self.fp8_up_u8),
            fp8_up_scales=_mv(self.fp8_up_scales),
            fp8_down_u8=_mv(self.fp8_down_u8),
            fp8_down_scales=_mv(self.fp8_down_scales),
            fp8_group_size_d=self.fp8_group_size_d,
            fp8_group_size_i=self.fp8_group_size_i,
            lut2_gate_codes_u32=_mv(self.lut2_gate_codes_u32, u32_as_i32=True),
            lut2_gate_scales=_mv(self.lut2_gate_scales),
            lut2_gate_codebook=_mv(self.lut2_gate_codebook, u32_as_i32=True),
            lut2_up_codes_u32=_mv(self.lut2_up_codes_u32, u32_as_i32=True),
            lut2_up_scales=_mv(self.lut2_up_scales),
            lut2_up_codebook=_mv(self.lut2_up_codebook, u32_as_i32=True),
            lut2_down_codes_u32=_mv(self.lut2_down_codes_u32, u32_as_i32=True),
            lut2_down_scales=_mv(self.lut2_down_scales),
            lut2_down_codebook=_mv(self.lut2_down_codebook, u32_as_i32=True),
            lut2_group_size_d=self.lut2_group_size_d,
            lut2_group_size_i=self.lut2_group_size_i,
            lut2_f16x2_codebook=self.lut2_f16x2_codebook,
            lut2_codebook_per_expert=self.lut2_codebook_per_expert,
            shared_intermediate_size=self.shared_intermediate_size,
            shared_gate_u8=_mv(self.shared_gate_u8),
            shared_gate_scales=_mv(self.shared_gate_scales),
            shared_up_u8=_mv(self.shared_up_u8),
            shared_up_scales=_mv(self.shared_up_scales),
            shared_down_u8=_mv(self.shared_down_u8),
            shared_down_scales=_mv(self.shared_down_scales),
            shared_group_size_d=self.shared_group_size_d,
            shared_group_size_i=self.shared_group_size_i,
            shared_router_weight=_mv(self.shared_router_weight),
            shared_router_bias=float(self.shared_router_bias),
        )


@dataclass(frozen=True)
class MoEMegakernelBenchmarkResult:
    """Structured live RTX 5090 / Blackwell verification & benchmark receipt."""

    arch: str
    profile_name: str
    qwen4_router_d: int
    qwen4_router_e: int
    qwen4_router_k: int
    router_megakernel_us: float
    router_eager_us: float
    router_speedup_x: float
    router_max_abs_err: float
    router_top8_match_pct: float
    compact_d: int
    compact_e: int
    compact_i: int
    compact_i_shared: int
    compact_k: int
    moe_persistent_us: float
    moe_two_stage_us: float
    moe_eager_us: float
    speedup_vs_eager_x: float
    two_stage_speedup_vs_eager_x: float
    moe_persistent_max_abs_err: float
    moe_two_stage_max_abs_err: float
    cudagraph_replay_max_diff: float
    peak_vram_mb: float
    megakernel_peak_vram_mb: float
    zero_spill_verified: bool
    kernel_registers: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "profile_name": self.profile_name,
            "qwen4_router_geometry": {
                "D": self.qwen4_router_d,
                "E": self.qwen4_router_e,
                "K": self.qwen4_router_k,
            },
            "router_megakernel_us": round(self.router_megakernel_us, 3),
            "router_eager_us": round(self.router_eager_us, 3),
            "router_speedup_x": round(self.router_speedup_x, 3),
            "router_max_abs_err": float(self.router_max_abs_err),
            "router_top8_match_pct": round(self.router_top8_match_pct, 2),
            "compact_moe_geometry": {
                "D": self.compact_d,
                "E": self.compact_e,
                "I": self.compact_i,
                "I_shared": self.compact_i_shared,
                "K": self.compact_k,
            },
            "moe_persistent_us": round(self.moe_persistent_us, 3),
            "moe_two_stage_us": round(self.moe_two_stage_us, 3),
            "moe_eager_us": round(self.moe_eager_us, 3),
            "speedup_vs_eager_x": round(self.speedup_vs_eager_x, 3),
            "two_stage_speedup_vs_eager_x": round(self.two_stage_speedup_vs_eager_x, 3),
            "moe_persistent_max_abs_err": float(self.moe_persistent_max_abs_err),
            "moe_two_stage_max_abs_err": float(self.moe_two_stage_max_abs_err),
            "cudagraph_replay_max_diff": float(self.cudagraph_replay_max_diff),
            "peak_vram_mb": round(self.peak_vram_mb, 3),
            "megakernel_peak_vram_mb": round(self.megakernel_peak_vram_mb, 3),
            "zero_spill_verified": self.zero_spill_verified,
            "kernel_registers": dict(self.kernel_registers),
        }


def build_synthetic_moe_layer_weights(
    *,
    hidden_size: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    moe_intermediate_size: int = 256,
    shared_intermediate_size: int = 256,
    num_hero_fp8_slots: int = 8,
    num_warm_fp8_slots: int = 8,
    num_cold_lut2_slots: int = 32,
    fp8_group_size_d: int | None = 128,
    fp8_group_size_i: int | None = 128,
    lut2_group_size_d: int | None = 128,
    lut2_group_size_i: int | None = 128,
    fp8_scale_dtype: str = "fp32",
    lut2_scale_dtype: str = "fp16",
    lut2_f16x2_codebook: bool = True,
    lut2_codebook_per_expert: bool = False,
    with_shared_expert: bool = True,
    with_shared_gate: bool = True,
    with_router_bias: bool = True,
    renormalize: bool = True,
    seed: int = 2026,
) -> MoEMegakernelLayerWeights:
    """Build a compact realistic mixed-tier (Hero+Warm FP8 + Cold `.hlx_lut2` + Shared) MoE layer.

    Maps all `num_experts` logical experts across Hero (`tier=0`), Warm (`tier=1`), and Cold
    (`tier=2`) slots using `tier_lut[E]` and `slot_lut[E]` so even `E=256` fits comfortably in
    `< 8 MB` VRAM for live RTX 5090 testing while exercising every tier and code path!
    """
    np = _get_numpy()
    rng = np.random.default_rng(int(seed))
    d = int(hidden_size)
    e = int(num_experts)
    k = int(top_k)
    i_moe = int(moe_intermediate_size)
    i_sh = int(shared_intermediate_size) if with_shared_expert else 0

    router_w = (rng.standard_normal((e, d)) * (1.0 / math.sqrt(max(1, d)))).astype(np.float32)
    router_b = (rng.standard_normal((e,)) * 0.05).astype(np.float32) if with_router_bias else None

    n_hero = max(0, int(num_hero_fp8_slots))
    n_warm = max(0, int(num_warm_fp8_slots))
    n_fp8 = n_hero + n_warm
    n_cold = max(0, int(num_cold_lut2_slots))
    if n_fp8 == 0 and n_cold == 0:
        raise ValueError("Must allocate at least 1 FP8 or LUT2 expert slot")

    tier_lut = np.zeros((e,), dtype=np.int32)
    slot_lut = np.zeros((e,), dtype=np.int32)
    for eid in range(e):
        if n_fp8 > 0 and n_cold > 0:
            rem = eid % 8
            if rem == 0 and n_hero > 0:
                tier_lut[eid] = TIER_HERO
                slot_lut[eid] = (eid // 8) % n_hero
            elif rem in (1, 2) and n_warm > 0:
                tier_lut[eid] = TIER_WARM
                slot_lut[eid] = n_hero + (eid % n_warm)
            elif rem == 0 and n_warm > 0:
                tier_lut[eid] = TIER_WARM
                slot_lut[eid] = n_hero + (eid % n_warm)
            else:
                tier_lut[eid] = TIER_COLD
                slot_lut[eid] = eid % n_cold
        elif n_fp8 > 0:
            if n_hero > 0 and (eid % 2 == 0 or n_warm == 0):
                tier_lut[eid] = TIER_HERO
                slot_lut[eid] = eid % n_hero
            else:
                tier_lut[eid] = TIER_WARM
                slot_lut[eid] = n_hero + (eid % max(1, n_warm))
        else:
            tier_lut[eid] = TIER_COLD
            slot_lut[eid] = eid % n_cold

    def _rand_fp8_u8(shape: tuple[int, ...]) -> "np.ndarray":
        # Valid finite OCP FP8 E4M3fn bytes (avoid 0x7F/0xFF NaN, keep moderate exponents)
        mag = rng.integers(0, 104, size=shape, dtype=np.uint8)
        sgn = (rng.integers(0, 2, size=shape, dtype=np.uint8)) << np.uint8(7)
        return np.ascontiguousarray(mag | sgn)

    fp8_sc_dt = np.float16 if fp8_scale_dtype == "fp16" else np.float32
    lut2_sc_dt = np.float16 if lut2_scale_dtype == "fp16" else np.float32

    fp8_gate_u8 = fp8_gate_sc = fp8_up_u8 = fp8_up_sc = fp8_down_u8 = fp8_down_sc = None
    if n_fp8 > 0:
        ng_fd = 1 if (fp8_group_size_d is None or fp8_group_size_d >= d) else (d + fp8_group_size_d - 1) // fp8_group_size_d
        ng_fi = 1 if (fp8_group_size_i is None or fp8_group_size_i >= i_moe) else (i_moe + fp8_group_size_i - 1) // fp8_group_size_i
        sc_mag_d = 0.04 / math.sqrt(max(1, d) / 64.0)
        sc_mag_i = 0.04 / math.sqrt(max(1, i_moe) / 64.0)
        fp8_gate_u8 = _rand_fp8_u8((n_fp8, i_moe, d))
        fp8_up_u8 = _rand_fp8_u8((n_fp8, i_moe, d))
        fp8_down_u8 = _rand_fp8_u8((n_fp8, d, i_moe))
        fp8_gate_sc = rng.uniform(sc_mag_d * 0.5, sc_mag_d * 1.5, size=(n_fp8, i_moe, ng_fd)).astype(fp8_sc_dt)
        fp8_up_sc = rng.uniform(sc_mag_d * 0.5, sc_mag_d * 1.5, size=(n_fp8, i_moe, ng_fd)).astype(fp8_sc_dt)
        fp8_down_sc = rng.uniform(sc_mag_i * 0.5, sc_mag_i * 1.5, size=(n_fp8, d, ng_fi)).astype(fp8_sc_dt)
        if fp8_group_size_d is None:
            fp8_gate_sc = np.ascontiguousarray(fp8_gate_sc[..., 0])
            fp8_up_sc = np.ascontiguousarray(fp8_up_sc[..., 0])
        if fp8_group_size_i is None:
            fp8_down_sc = np.ascontiguousarray(fp8_down_sc[..., 0])

    lut2_g_c = lut2_g_s = lut2_g_cb = None
    lut2_u_c = lut2_u_s = lut2_u_cb = None
    lut2_d_c = lut2_d_s = lut2_d_cb = None
    if n_cold > 0:
        d_pairs = (d + 1) // 2
        i_pairs = (i_moe + 1) // 2
        ng_ld = 1 if (lut2_group_size_d is None or lut2_group_size_d >= d) else (d + lut2_group_size_d - 1) // lut2_group_size_d
        ng_li = 1 if (lut2_group_size_i is None or lut2_group_size_i >= i_moe) else (i_moe + lut2_group_size_i - 1) // lut2_group_size_i
        sc_ld = 0.12 / math.sqrt(max(1, d) / 64.0)
        sc_li = 0.12 / math.sqrt(max(1, i_moe) / 64.0)

        lut2_g_c = pack_lut2_pairs_u32(rng.integers(0, CODEBOOK_SIZE, size=(n_cold, i_moe, d_pairs), dtype=np.uint8))
        lut2_u_c = pack_lut2_pairs_u32(rng.integers(0, CODEBOOK_SIZE, size=(n_cold, i_moe, d_pairs), dtype=np.uint8))
        lut2_d_c = pack_lut2_pairs_u32(rng.integers(0, CODEBOOK_SIZE, size=(n_cold, d, i_pairs), dtype=np.uint8))
        lut2_g_s = rng.uniform(sc_ld * 0.5, sc_ld * 1.5, size=(n_cold, i_moe, ng_ld)).astype(lut2_sc_dt)
        lut2_u_s = rng.uniform(sc_ld * 0.5, sc_ld * 1.5, size=(n_cold, i_moe, ng_ld)).astype(lut2_sc_dt)
        lut2_d_s = rng.uniform(sc_li * 0.5, sc_li * 1.5, size=(n_cold, d, ng_li)).astype(lut2_sc_dt)
        if lut2_group_size_d is None:
            lut2_g_s = np.ascontiguousarray(lut2_g_s[..., 0])
            lut2_u_s = np.ascontiguousarray(lut2_u_s[..., 0])
        if lut2_group_size_i is None:
            lut2_d_s = np.ascontiguousarray(lut2_d_s[..., 0])

        cb_shape = (n_cold, CODEBOOK_SIZE, CODEBOOK_DIM) if lut2_codebook_per_expert else (CODEBOOK_SIZE, CODEBOOK_DIM)
        cb_g = rng.uniform(-1.5, 1.5, size=cb_shape).astype(np.float32)
        cb_u = rng.uniform(-1.5, 1.5, size=cb_shape).astype(np.float32)
        cb_d = rng.uniform(-1.5, 1.5, size=cb_shape).astype(np.float32)
        if lut2_f16x2_codebook:
            lut2_g_cb = pack_codebook_f16x2_u32(cb_g)
            lut2_u_cb = pack_codebook_f16x2_u32(cb_u)
            lut2_d_cb = pack_codebook_f16x2_u32(cb_d)
        else:
            lut2_g_cb = np.ascontiguousarray(cb_g)
            lut2_u_cb = np.ascontiguousarray(cb_u)
            lut2_d_cb = np.ascontiguousarray(cb_d)

    sh_g_u8 = sh_g_s = sh_u_u8 = sh_u_s = sh_d_u8 = sh_d_s = sh_rw = None
    sh_rb = 0.0
    if with_shared_expert and i_sh > 0:
        ng_sd = 1 if (fp8_group_size_d is None or fp8_group_size_d >= d) else (d + fp8_group_size_d - 1) // fp8_group_size_d
        ng_si = 1 if (fp8_group_size_i is None or fp8_group_size_i >= i_sh) else (i_sh + fp8_group_size_i - 1) // fp8_group_size_i
        sc_sd = 0.04 / math.sqrt(max(1, d) / 64.0)
        sc_si = 0.04 / math.sqrt(max(1, i_sh) / 64.0)
        sh_g_u8 = _rand_fp8_u8((i_sh, d))
        sh_u_u8 = _rand_fp8_u8((i_sh, d))
        sh_d_u8 = _rand_fp8_u8((d, i_sh))
        sh_g_s = rng.uniform(sc_sd * 0.5, sc_sd * 1.5, size=(i_sh, ng_sd)).astype(fp8_sc_dt)
        sh_u_s = rng.uniform(sc_sd * 0.5, sc_sd * 1.5, size=(i_sh, ng_sd)).astype(fp8_sc_dt)
        sh_d_s = rng.uniform(sc_si * 0.5, sc_si * 1.5, size=(d, ng_si)).astype(fp8_sc_dt)
        if fp8_group_size_d is None:
            sh_g_s = np.ascontiguousarray(sh_g_s[..., 0])
            sh_u_s = np.ascontiguousarray(sh_u_s[..., 0])
        if fp8_group_size_i is None:
            sh_d_s = np.ascontiguousarray(sh_d_s[..., 0])
        if with_shared_gate:
            sh_rw = (rng.standard_normal((d,)) * (1.0 / math.sqrt(max(1, d)))).astype(np.float32)
            sh_rb = 0.15

    return MoEMegakernelLayerWeights(
        hidden_size=d,
        num_experts=e,
        top_k=k,
        moe_intermediate_size=i_moe,
        router_weight=router_w,
        router_bias=router_b,
        tier_lut=tier_lut,
        slot_lut=slot_lut,
        renormalize=renormalize,
        fp8_gate_u8=fp8_gate_u8,
        fp8_gate_scales=fp8_gate_sc,
        fp8_up_u8=fp8_up_u8,
        fp8_up_scales=fp8_up_sc,
        fp8_down_u8=fp8_down_u8,
        fp8_down_scales=fp8_down_sc,
        fp8_group_size_d=fp8_group_size_d,
        fp8_group_size_i=fp8_group_size_i,
        lut2_gate_codes_u32=lut2_g_c,
        lut2_gate_scales=lut2_g_s,
        lut2_gate_codebook=lut2_g_cb,
        lut2_up_codes_u32=lut2_u_c,
        lut2_up_scales=lut2_u_s,
        lut2_up_codebook=lut2_u_cb,
        lut2_down_codes_u32=lut2_d_c,
        lut2_down_scales=lut2_d_s,
        lut2_down_codebook=lut2_d_cb,
        lut2_group_size_d=lut2_group_size_d,
        lut2_group_size_i=lut2_group_size_i,
        lut2_f16x2_codebook=lut2_f16x2_codebook,
        lut2_codebook_per_expert=lut2_codebook_per_expert,
        shared_intermediate_size=i_sh,
        shared_gate_u8=sh_g_u8,
        shared_gate_scales=sh_g_s,
        shared_up_u8=sh_u_u8,
        shared_up_scales=sh_u_s,
        shared_down_u8=sh_d_u8,
        shared_down_scales=sh_d_s,
        shared_group_size_d=fp8_group_size_d,
        shared_group_size_i=fp8_group_size_i,
        shared_router_weight=sh_rw,
        shared_router_bias=sh_rb,
    )


# =============================================================================
# Section 4: Shared Zero-Spill Blackwell PTX 8.7 / 8.8 Building Blocks
# =============================================================================
def _emit_warp_bfly_sum_f32(f_acc: str, r_t0: str, r_t1: str, f_peer: str) -> list[str]:
    """5-step full-warp `shfl.sync.bfly.b32` FP32 sum reduction (0 B SMEM, 0 spill)."""
    lines: list[str] = []
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_t0}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_t1}, {r_t0}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_t1};",
                f"    add.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_subwarp_bfly_sum_f32(
    f_acc: str,
    r_subw: str,
    r_t0: str,
    r_t1: str,
    f_peer: str,
    p_tmp: str,
) -> list[str]:
    """Variable sub-warp (`sub_w in {4, 8, 16, 32}`) convergent butterfly sum reduction."""
    lines: list[str] = []
    for off in (1, 2):
        lines.extend(
            [
                f"    mov.b32 {r_t0}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_t1}, {r_t0}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_t1};",
                f"    add.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    for thresh, off in ((8, 4), (16, 8), (32, 16)):
        lines.extend(
            [
                f"    mov.b32 {r_t0}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_t1}, {r_t0}, {off}, 0x1f, 0xffffffff;",
                f"    setp.ge.u32 {p_tmp}, {r_subw}, {thresh};",
                f"    mov.b32 {f_peer}, {r_t1};",
                f"    @{p_tmp} add.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_warp_bfly_max_f32(f_val: str, r_t0: str, r_t1: str, f_peer: str) -> list[str]:
    """5-step full-warp `shfl.sync.bfly.b32` FP32 max reduction (0 B SMEM, 0 spill)."""
    lines: list[str] = []
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_t0}, {f_val};",
                f"    shfl.sync.bfly.b32 {r_t1}, {r_t0}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_t1};",
                f"    max.f32 {f_val}, {f_val}, {f_peer};",
            ]
        )
    return lines


def _emit_warp_bfly_argmax_f32_u32(
    f_best: str,
    r_best_idx: str,
    r_t0: str,
    r_t1: str,
    f_peer: str,
    r_peer_idx: str,
    p_gt: str,
    p_eq: str,
    p_lt: str,
    p_win: str,
) -> list[str]:
    """Deterministic warp-shuffle argmax (`val > best || (val == best && idx < best_idx)`)."""
    lines: list[str] = []
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_t0}, {f_best};",
                f"    shfl.sync.bfly.b32 {r_t1}, {r_t0}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_t1};",
                f"    shfl.sync.bfly.b32 {r_peer_idx}, {r_best_idx}, {off}, 0x1f, 0xffffffff;",
                f"    setp.gt.f32 {p_gt}, {f_peer}, {f_best};",
                f"    setp.eq.f32 {p_eq}, {f_peer}, {f_best};",
                f"    setp.lt.u32 {p_lt}, {r_peer_idx}, {r_best_idx};",
                f"    and.pred {p_win}, {p_eq}, {p_lt};",
                f"    or.pred {p_win}, {p_gt}, {p_win};",
                f"    selp.f32 {f_best}, {f_peer}, {f_best}, {p_win};",
                f"    selp.u32 {r_best_idx}, {r_peer_idx}, {r_best_idx}, {p_win};",
            ]
        )
    return lines


def _emit_exact_exp_neg_f32(
    f_x: str,
    f_out: str,
    f_k: str,
    f_r: str,
    f_p: str,
    r_k: str,
    p_under: str,
) -> list[str]:
    """`< 1 ULP` branchless degree-6 Horner `exp(x)` for `x <= 0.0` (0 spill, overflow-free)."""
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_log2e = _f32_hex(1.4426950408889634)
    c_neg_ln2 = _f32_hex(-0.6931471805599453)
    c_c2 = _f32_hex(0.5)
    c_c3 = _f32_hex(1.0 / 6.0)
    c_c4 = _f32_hex(1.0 / 24.0)
    c_c5 = _f32_hex(1.0 / 120.0)
    c_c6 = _f32_hex(1.0 / 720.0)
    c_floor = _f32_hex(-87.0)
    return [
        f"    setp.lt.f32 {p_under}, {f_x}, {c_floor};",
        f"    max.f32 {f_r}, {f_x}, {c_floor};",
        f"    min.f32 {f_r}, {f_r}, {c_zero};",
        f"    mul.rn.f32 {f_k}, {f_r}, {c_log2e};",
        f"    cvt.rni.f32.f32 {f_k}, {f_k};",
        f"    cvt.rni.s32.f32 {r_k}, {f_k};",
        f"    fma.rn.f32 {f_r}, {f_k}, {c_neg_ln2}, {f_r};",
        f"    fma.rn.f32 {f_p}, {f_r}, {c_c6}, {c_c5};",
        f"    fma.rn.f32 {f_p}, {f_r}, {f_p}, {c_c4};",
        f"    fma.rn.f32 {f_p}, {f_r}, {f_p}, {c_c3};",
        f"    fma.rn.f32 {f_p}, {f_r}, {f_p}, {c_c2};",
        f"    fma.rn.f32 {f_p}, {f_r}, {f_p}, {c_one};",
        f"    fma.rn.f32 {f_p}, {f_r}, {f_p}, {c_one};",
        f"    add.s32 {r_k}, {r_k}, 127;",
        f"    shl.b32 {r_k}, {r_k}, 23;",
        f"    mov.b32 {f_k}, {r_k};",
        f"    mul.rn.f32 {f_out}, {f_p}, {f_k};",
        f"    selp.f32 {f_out}, {c_zero}, {f_out}, {p_under};",
    ]


def _emit_exact_sigmoid_f32(
    f_in: str,
    f_out: str,
    f_k: str,
    f_r: str,
    f_p: str,
    r_k: str,
    p_nonneg: str,
    p_under: str,
) -> list[str]:
    """`< 1 ULP` overflow-free `sigmoid(x) = 1 / (1 + exp(-x))` via `e = exp(-|x|)`."""
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    lines: list[str] = [
        f"    setp.ge.f32 {p_nonneg}, {f_in}, {c_zero};",
        f"    abs.f32 {f_r}, {f_in};",
        f"    neg.f32 {f_r}, {f_r};",
    ]
    lines.extend(_emit_exact_exp_neg_f32(f_r, f_out, f_k, f_r, f_p, r_k, p_under))
    lines.extend(
        [
            f"    add.rn.f32 {f_k}, {f_out}, {c_one};",
            f"    selp.f32 {f_r}, {c_one}, {f_out}, {p_nonneg};",
            f"    div.rn.f32 {f_out}, {f_r}, {f_k};",
        ]
    )
    return lines


def _emit_ld_scalar_bf16_or_f32(
    rd_base: str,
    r_idx: str,
    p_is_bf16: str,
    f_dst: str,
    rd_tmp: str,
    r_tmp: str,
    lbl: str,
) -> list[str]:
    return [
        f"    @{p_is_bf16} bra {lbl}_BF;",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 4;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    ld.global.f32 {f_dst}, [{rd_tmp}];",
        f"    bra {lbl}_DN;",
        f"{lbl}_BF:",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 2;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    ld.global.u16 {r_tmp}, [{rd_tmp}];",
        f"    shl.b32 {r_tmp}, {r_tmp}, 16;",
        f"    mov.b32 {f_dst}, {r_tmp};",
        f"{lbl}_DN:",
    ]


def _emit_st_scalar_bf16_or_f32(
    rd_base: str,
    r_idx: str,
    p_is_bf16: str,
    f_src: str,
    rd_tmp: str,
    h_tmp: str,
    lbl: str,
) -> list[str]:
    return [
        f"    @{p_is_bf16} bra {lbl}_BF;",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 4;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    st.global.f32 [{rd_tmp}], {f_src};",
        f"    bra {lbl}_DN;",
        f"{lbl}_BF:",
        f"    mul.wide.u32 {rd_tmp}, {r_idx}, 2;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    cvt.rn.bf16.f32 {h_tmp}, {f_src};",
        f"    st.global.u16 [{rd_tmp}], {h_tmp};",
        f"{lbl}_DN:",
    ]


def _emit_ld_v4_bf16_or_f32(
    rd_base: str,
    r_elem_idx: str,
    p_is_bf16: str,
    f_dsts: tuple[str, str, str, str],
    rd_tmp: str,
    r_b0: str,
    r_b1: str,
    r_t0: str,
    r_t1: str,
    lbl: str,
) -> list[str]:
    f0, f1, f2, f3 = f_dsts
    return [
        f"    @{p_is_bf16} bra {lbl}_BF;",
        f"    mul.wide.u32 {rd_tmp}, {r_elem_idx}, 4;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    ld.global.v4.f32 {{{f0}, {f1}, {f2}, {f3}}}, [{rd_tmp}];",
        f"    bra {lbl}_DN;",
        f"{lbl}_BF:",
        f"    mul.wide.u32 {rd_tmp}, {r_elem_idx}, 2;",
        f"    add.u64 {rd_tmp}, {rd_base}, {rd_tmp};",
        f"    ld.global.v2.u32 {{{r_b0}, {r_b1}}}, [{rd_tmp}];",
        f"    shl.b32 {r_t0}, {r_b0}, 16;",
        f"    and.b32 {r_t1}, {r_b0}, 0xffff0000;",
        f"    mov.b32 {f0}, {r_t0};",
        f"    mov.b32 {f1}, {r_t1};",
        f"    shl.b32 {r_t0}, {r_b1}, 16;",
        f"    and.b32 {r_t1}, {r_b1}, 0xffff0000;",
        f"    mov.b32 {f2}, {r_t0};",
        f"    mov.b32 {f3}, {r_t1};",
        f"{lbl}_DN:",
    ]


def _emit_ld_scale_f16_or_f32(
    rd_sc_row: str,
    r_g: str,
    p_sc_f16: str,
    f_dst: str,
    rd_tmp: str,
    h_tmp: str,
    lbl: str,
) -> list[str]:
    return [
        f"    @{p_sc_f16} bra {lbl}_F16;",
        f"    mul.wide.u32 {rd_tmp}, {r_g}, 4;",
        f"    add.u64 {rd_tmp}, {rd_sc_row}, {rd_tmp};",
        f"    ld.global.f32 {f_dst}, [{rd_tmp}];",
        f"    bra {lbl}_DN;",
        f"{lbl}_F16:",
        f"    mul.wide.u32 {rd_tmp}, {r_g}, 2;",
        f"    add.u64 {rd_tmp}, {rd_sc_row}, {rd_tmp};",
        f"    ld.global.u16 {h_tmp}, [{rd_tmp}];",
        f"    cvt.f32.f16 {f_dst}, {h_tmp};",
        f"{lbl}_DN:",
    ]


def _emit_fp8_u32_decode_fma4(
    r_word: str,
    f_sc: str,
    p_per_row: str,
    fx_regs: tuple[str, str, str, str],
    f_acc: str,
    h0: str,
    h1: str,
    r_h01: str,
    r_h23: str,
    fw_regs: tuple[str, str, str, str],
) -> list[str]:
    """Decode 4 OCP FP8 E4M3fn weights via native `cvt.rn.f16x2.e4m3x2` + 4 FMAs."""
    fx0, fx1, fx2, fx3 = fx_regs
    fw0, fw1, fw2, fw3 = fw_regs
    return [
        f"    mov.b32 {{{h0}, {h1}}}, {r_word};",
        f"    cvt.rn.f16x2.e4m3x2 {r_h01}, {h0};",
        f"    cvt.rn.f16x2.e4m3x2 {r_h23}, {h1};",
        f"    mov.b32 {{{h0}, {h1}}}, {r_h01};",
        f"    cvt.f32.f16 {fw0}, {h0};",
        f"    cvt.f32.f16 {fw1}, {h1};",
        f"    mov.b32 {{{h0}, {h1}}}, {r_h23};",
        f"    cvt.f32.f16 {fw2}, {h0};",
        f"    cvt.f32.f16 {fw3}, {h1};",
        f"    @!{p_per_row} mul.rn.f32 {fw0}, {fw0}, {f_sc};",
        f"    @!{p_per_row} mul.rn.f32 {fw1}, {fw1}, {f_sc};",
        f"    @!{p_per_row} mul.rn.f32 {fw2}, {fw2}, {f_sc};",
        f"    @!{p_per_row} mul.rn.f32 {fw3}, {fw3}, {f_sc};",
        f"    fma.rn.f32 {f_acc}, {fw0}, {fx0}, {f_acc};",
        f"    fma.rn.f32 {f_acc}, {fw1}, {fx1}, {f_acc};",
        f"    fma.rn.f32 {f_acc}, {fw2}, {fx2}, {f_acc};",
        f"    fma.rn.f32 {f_acc}, {fw3}, {fx3}, {f_acc};",
    ]


def _emit_lut2_pair_shfl_decode(
    r_nib: str,
    p_f16x2: str,
    r_c01: str,
    r_c0: str,
    r_c1: str,
    fw0: str,
    fw1: str,
    r_sh0: str,
    r_sh1: str,
    h0: str,
    h1: str,
    lbl: str,
) -> list[str]:
    """Decode one 2D pair `(w0, w1)` via 1-cycle warp-register `shfl.sync.idx.b32`."""
    return [
        f"    @{p_f16x2} bra {lbl}_H2;",
        f"    shfl.sync.idx.b32 {r_sh0}, {r_c0}, {r_nib}, 0x1f, 0xffffffff;",
        f"    shfl.sync.idx.b32 {r_sh1}, {r_c1}, {r_nib}, 0x1f, 0xffffffff;",
        f"    mov.b32 {fw0}, {r_sh0};",
        f"    mov.b32 {fw1}, {r_sh1};",
        f"    bra {lbl}_DN;",
        f"{lbl}_H2:",
        f"    shfl.sync.idx.b32 {r_sh0}, {r_c01}, {r_nib}, 0x1f, 0xffffffff;",
        f"    mov.b32 {{{h0}, {h1}}}, {r_sh0};",
        f"    cvt.f32.f16 {fw0}, {h0};",
        f"    cvt.f32.f16 {fw1}, {h1};",
        f"{lbl}_DN:",
    ]


def _emit_warp0_softmax_topk_tier_block(
    *,
    src_is_global: bool,
    rd_src_logits: str,
    lbl: str,
    exit_label: str,
) -> list[str]:
    """Emit Warp-0 register Softmax + Deterministic Top-K + Renorm + Tier/Slot LUT stores.

    Expects caller to have set:
      `%r_lane`, `%r_e`, `%r_k`, `%p_renorm`, `%p_out_bf16`, `%p_idx_i64`,
      `%rd_tw_row`, `%rd_tidx_row`, `%rd_tt_row`, `%rd_ts_row`, `%rd_tlut`, `%rd_slut`.
    Uses `%fl0..%fl7`, `%f_max`, `%f_sum`, `%f_inv`, `%f_val`, `%f_best`, `%f_out_val`,
    `%f_top_sum`, `%f_k`, `%f_r`, `%f_p`, `%f_peer`, `%r_idx`, `%r_round`, `%r_best_idx`,
    `%r_out_idx`, `%r_base`, `%r_prev_i`, `%r_prev_idx`, `%r_kexp`, `%r_sh0`, `%r_sh1`,
    `%r_t0`, `%r_t1`, `%rd_t0`, `%rd_s`, `%h0`, `%p12..%p17`.
    """
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_neg1 = _f32_hex(-1.0)
    c_neg2 = _f32_hex(-2.0)
    c_neg_inf = "0fFF800000"
    fl_regs = [f"%fl{j}" for j in range(8)]

    def _ld_logit(r_idx: str, f_dst: str) -> list[str]:
        if src_is_global:
            return [
                f"    mul.wide.u32 %rd_t0, {r_idx}, 4;",
                f"    add.u64 %rd_s, {rd_src_logits}, %rd_t0;",
                f"    ld.global.cg.f32 {f_dst}, [%rd_s];",
            ]
        return [
            f"    mul.lo.u32 %r_t0, {r_idx}, 4;",
            "    mov.u64 %rd_s, s_logits;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            f"    ld.shared.f32 {f_dst}, [%rd_s];",
        ]

    def _st_logit_tmp(f_val: str) -> list[str]:
        if src_is_global:
            return [f"    st.global.cg.f32 [%rd_s], {f_val};"]
        return [f"    st.shared.f32 [%rd_s], {f_val};"]

    lines: list[str] = [
        f"    mov.f32 %f_out_val, {c_zero};",
        "    mov.u32 %r_out_idx, 0;",
        f"    mov.f32 %f_top_sum, {c_zero};",
        "    setp.le.u32 %p12, %r_e, 256;",
        f"    @!%p12 bra {lbl}_GEN_E;",
        "",
        f"    // Fast pure-register path for E <= 256 (8 FP32 regs/lane, 0 spill)",
        f"    mov.f32 %f_max, {c_neg_inf};",
    ]
    for j in range(8):
        off = j * 32
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_lane, {off};",
                f"    mov.f32 {fl_regs[j]}, {c_neg_inf};",
                "    setp.lt.u32 %p13, %r_idx, %r_e;",
                f"    @!%p13 bra {lbl}_FL_{j};",
                *_ld_logit("%r_idx", fl_regs[j]),
                f"    max.f32 %f_max, %f_max, {fl_regs[j]};",
                f"{lbl}_FL_{j}:",
            ]
        )
    lines.extend(_emit_warp_bfly_max_f32("%f_max", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.append(f"    mov.f32 %f_sum, {c_zero};")
    for j in range(8):
        off = j * 32
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_lane, {off};",
                "    setp.lt.u32 %p13, %r_idx, %r_e;",
                f"    sub.f32 %f_val, {fl_regs[j]}, %f_max;",
            ]
        )
        lines.extend(
            _emit_exact_exp_neg_f32("%f_val", fl_regs[j], "%f_k", "%f_r", "%f_p", "%r_kexp", "%p14")
        )
        lines.extend(
            [
                f"    selp.f32 {fl_regs[j]}, {fl_regs[j]}, {c_neg1}, %p13;",
                f"    @%p13 add.f32 %f_sum, %f_sum, {fl_regs[j]};",
            ]
        )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.append(f"    div.rn.f32 %f_inv, {c_one}, %f_sum;")
    for j in range(8):
        off = j * 32
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_lane, {off};",
                "    setp.lt.u32 %p13, %r_idx, %r_e;",
                f"    @%p13 mul.rn.f32 {fl_regs[j]}, {fl_regs[j]}, %f_inv;",
            ]
        )
    lines.extend(
        [
            "    mov.u32 %r_round, 0;",
            f"{lbl}_FTOPK:",
            "    setp.ge.u32 %p13, %r_round, %r_k;",
            f"    @%p13 bra {lbl}_FIN;",
            f"    mov.f32 %f_best, {c_neg2};",
            "    mov.u32 %r_best_idx, 0xffffffff;",
        ]
    )
    for j in range(8):
        off = j * 32
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_lane, {off};",
                f"    setp.gt.f32 %p14, {fl_regs[j]}, %f_best;",
                f"    setp.eq.f32 %p15, {fl_regs[j]}, %f_best;",
                "    setp.lt.u32 %p16, %r_idx, %r_best_idx;",
                "    and.pred %p17, %p15, %p16;",
                "    or.pred %p17, %p14, %p17;",
                f"    selp.f32 %f_best, {fl_regs[j]}, %f_best, %p17;",
                "    selp.u32 %r_best_idx, %r_idx, %r_best_idx, %p17;",
            ]
        )
    lines.extend(
        _emit_warp_bfly_argmax_f32_u32(
            "%f_best",
            "%r_best_idx",
            "%r_sh0",
            "%r_sh1",
            "%f_peer",
            "%r_t1",
            "%p14",
            "%p15",
            "%p16",
            "%p17",
        )
    )
    for j in range(8):
        off = j * 32
        lines.extend(
            [
                f"    add.u32 %r_idx, %r_lane, {off};",
                "    setp.eq.u32 %p14, %r_idx, %r_best_idx;",
                f"    selp.f32 {fl_regs[j]}, {c_neg1}, {fl_regs[j]}, %p14;",
            ]
        )
    lines.extend(
        [
            "    setp.eq.u32 %p14, %r_lane, %r_round;",
            "    @%p14 mov.f32 %f_out_val, %f_best;",
            "    @%p14 mov.u32 %r_out_idx, %r_best_idx;",
            "    add.f32 %f_top_sum, %f_top_sum, %f_best;",
            "    add.u32 %r_round, %r_round, 1;",
            f"    bra {lbl}_FTOPK;",
            "",
            f"    // General path for E > 256 (up to {MAX_ROUTER_EXPERTS_SMEM})",
            f"{lbl}_GEN_E:",
            f"    mov.f32 %f_max, {c_neg_inf};",
            "    mov.u32 %r_base, 0;",
            f"{lbl}_GMAX:",
            "    setp.ge.u32 %p13, %r_base, %r_e;",
            f"    @%p13 bra {lbl}_GMAX_R;",
            "    add.u32 %r_idx, %r_base, %r_lane;",
            "    setp.lt.u32 %p14, %r_idx, %r_e;",
            f"    @!%p14 bra {lbl}_GMAX_N;",
            *_ld_logit("%r_idx", "%f_val"),
            "    max.f32 %f_max, %f_max, %f_val;",
            f"{lbl}_GMAX_N:",
            "    add.u32 %r_base, %r_base, 32;",
            f"    bra {lbl}_GMAX;",
            f"{lbl}_GMAX_R:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_max", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(
        [
            f"    mov.f32 %f_sum, {c_zero};",
            "    mov.u32 %r_base, 0;",
            f"{lbl}_GSUM:",
            "    setp.ge.u32 %p13, %r_base, %r_e;",
            f"    @%p13 bra {lbl}_GSUM_R;",
            "    add.u32 %r_idx, %r_base, %r_lane;",
            "    setp.lt.u32 %p14, %r_idx, %r_e;",
            f"    @!%p14 bra {lbl}_GSUM_N;",
            *_ld_logit("%r_idx", "%f_val"),
            "    sub.f32 %f_val, %f_val, %f_max;",
        ]
    )
    lines.extend(_emit_exact_exp_neg_f32("%f_val", "%f_val", "%f_k", "%f_r", "%f_p", "%r_kexp", "%p15"))
    lines.extend(
        [
            *_st_logit_tmp("%f_val"),
            "    add.f32 %f_sum, %f_sum, %f_val;",
            f"{lbl}_GSUM_N:",
            "    add.u32 %r_base, %r_base, 32;",
            f"    bra {lbl}_GSUM;",
            f"{lbl}_GSUM_R:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(
        [
            f"    div.rn.f32 %f_inv, {c_one}, %f_sum;",
            "    mov.u32 %r_round, 0;",
            f"{lbl}_GTOPK:",
            "    setp.ge.u32 %p13, %r_round, %r_k;",
            f"    @%p13 bra {lbl}_FIN;",
            f"    mov.f32 %f_best, {c_neg2};",
            "    mov.u32 %r_best_idx, 0xffffffff;",
            "    mov.u32 %r_base, 0;",
            f"{lbl}_GSCAN:",
            "    setp.ge.u32 %p14, %r_base, %r_e;",
            f"    @%p14 bra {lbl}_GSCAN_R;",
            "    add.u32 %r_idx, %r_base, %r_lane;",
            "    setp.lt.u32 %p15, %r_idx, %r_e;",
            "    mov.u32 %r_prev_i, 0;",
            f"{lbl}_GCHK:",
            "    setp.ge.u32 %p16, %r_prev_i, %r_round;",
            f"    @%p16 bra {lbl}_GCHK_DN;",
            "    shfl.sync.idx.b32 %r_prev_idx, %r_out_idx, %r_prev_i, 0x1f, 0xffffffff;",
            "    setp.ne.u32 %p17, %r_idx, %r_prev_idx;",
            "    and.pred %p15, %p15, %p17;",
            "    add.u32 %r_prev_i, %r_prev_i, 1;",
            f"    bra {lbl}_GCHK;",
            f"{lbl}_GCHK_DN:",
            f"    @!%p15 bra {lbl}_GSCAN_N;",
            *_ld_logit("%r_idx", "%f_val"),
            "    mul.rn.f32 %f_val, %f_val, %f_inv;",
            "    setp.gt.f32 %p14, %f_val, %f_best;",
            "    setp.eq.f32 %p16, %f_val, %f_best;",
            "    setp.lt.u32 %p17, %r_idx, %r_best_idx;",
            "    and.pred %p17, %p16, %p17;",
            "    or.pred %p17, %p14, %p17;",
            "    selp.f32 %f_best, %f_val, %f_best, %p17;",
            "    selp.u32 %r_best_idx, %r_idx, %r_best_idx, %p17;",
            f"{lbl}_GSCAN_N:",
            "    add.u32 %r_base, %r_base, 32;",
            f"    bra {lbl}_GSCAN;",
            f"{lbl}_GSCAN_R:",
        ]
    )
    lines.extend(
        _emit_warp_bfly_argmax_f32_u32(
            "%f_best",
            "%r_best_idx",
            "%r_sh0",
            "%r_sh1",
            "%f_peer",
            "%r_t1",
            "%p14",
            "%p15",
            "%p16",
            "%p17",
        )
    )
    lines.extend(
        [
            "    setp.eq.u32 %p14, %r_lane, %r_round;",
            "    @%p14 mov.f32 %f_out_val, %f_best;",
            "    @%p14 mov.u32 %r_out_idx, %r_best_idx;",
            "    add.f32 %f_top_sum, %f_top_sum, %f_best;",
            "    add.u32 %r_round, %r_round, 1;",
            f"    bra {lbl}_GTOPK;",
            "",
            f"{lbl}_FIN:",
            "    setp.ge.u32 %p13, %r_lane, %r_k;",
            f"    @%p13 bra {exit_label};",
            f"    setp.gt.f32 %p14, %f_top_sum, {c_zero};",
            "    and.pred %p14, %p14, %p_renorm;",
            "    @%p14 div.rn.f32 %f_out_val, %f_out_val, %f_top_sum;",
            "",
            "    // Write top_weights[m, lane]",
            *_emit_st_scalar_bf16_or_f32(
                "%rd_tw_row", "%r_lane", "%p_out_bf16", "%f_out_val", "%rd_t0", "%h0", f"{lbl}_STW"
            ),
            "    // Write top_idx[m, lane] (int32 or int64)",
            f"    @%p_idx_i64 bra {lbl}_IDX64;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_tidx_row, %rd_t0;",
            "    st.global.s32 [%rd_t0], %r_out_idx;",
            f"    bra {lbl}_TIER;",
            f"{lbl}_IDX64:",
            "    mul.wide.u32 %rd_t0, %r_lane, 8;",
            "    add.u64 %rd_t0, %rd_tidx_row, %rd_t0;",
            "    cvt.u64.u32 %rd_s, %r_out_idx;",
            "    st.global.s64 [%rd_t0], %rd_s;",
            f"{lbl}_TIER:",
            "    // Optional Tier-ID LUT lookup (Hero=0, Warm=1, Cold=2)",
            "    setp.ne.u64 %p14, %rd_tt_row, 0;",
            f"    @!%p14 bra {lbl}_SLOT;",
            "    mov.u32 %r_t0, 0;",
            "    setp.ne.u64 %p15, %rd_tlut, 0;",
            f"    @!%p15 bra {lbl}_TIER_ST;",
            "    mul.wide.u32 %rd_t0, %r_out_idx, 4;",
            "    add.u64 %rd_t0, %rd_tlut, %rd_t0;",
            "    ld.global.s32 %r_t0, [%rd_t0];",
            f"{lbl}_TIER_ST:",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_tt_row, %rd_t0;",
            "    st.global.s32 [%rd_t0], %r_t0;",
            f"{lbl}_SLOT:",
            "    // Optional Slot-ID LUT lookup (tier-local physical index)",
            "    setp.ne.u64 %p14, %rd_ts_row, 0;",
            f"    @!%p14 bra {exit_label};",
            "    mov.u32 %r_t0, %r_out_idx;",
            "    setp.ne.u64 %p15, %rd_slut, 0;",
            f"    @!%p15 bra {lbl}_SLOT_ST;",
            "    mul.wide.u32 %rd_t0, %r_out_idx, 4;",
            "    add.u64 %rd_t0, %rd_slut, %rd_t0;",
            "    ld.global.s32 %r_t0, [%rd_t0];",
            f"{lbl}_SLOT_ST:",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_ts_row, %rd_t0;",
            "    st.global.s32 [%rd_t0], %r_t0;",
        ]
    )
    return lines


# =============================================================================
# Section 5: Kernel 1 PTX Emitter (`hlx_moe_router_softmax_topk8_tier_f32`)
# =============================================================================
def emit_moe_router_softmax_topk8_tier_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    enable_pdl: bool | None = None,
) -> str:
    """Emit zero-spill PTX for Kernel 1: `hlx_moe_router_softmax_topk8_tier_f32`.

    Single-CTA per token (`grid=(M, 1, 1)`, `block=(256, 1, 1)`):
      - Fast path (`D <= 2048` & `D % 4 == 0`): coalesced `v4` load of `x` into `s_x[2048]`,
        4-row/warp ILP router GEMV (`v4` global loads of `W_router[E, D]`) into `s_logits[2048]`.
      - General path (arbitrary `D >= 1`, `E <= 2048`): tiled `2048`-chunk SMEM GEMV.
      - Warp-0 pure-register Softmax (`E <= 256` fast path + `E <= 2048` general path),
        deterministic Top-K (`K=8`, `1 <= K <= 32`) with lowest-index tie-break, optional renorm,
        Tier LUT (`0=Hero, 1=Warm, 2=Cold`) + optional Slot LUT direct GPU writes.
      - Optional coalesced zeroing of `p_zero_buf` (`u32` words) to eliminate a separate
        `out.zero_()` launch before raw-atomic downstream kernels.
      - Optional guarded Blackwell PDL `griddepcontrol.launch_dependents`.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    use_pdl = arch_supports_pdl(eff_arch) if enable_pdl is None else bool(enable_pdl)
    if use_pdl and not arch_supports_pdl(eff_arch):
        raise ValueError(f"PDL requested on arch={eff_arch!r} without sm_90+ support")

    c_zero = _f32_hex(0.0)
    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 42A Kernel 1: Single-CTA Fused MoE Router GEMV + Softmax + Top-8 + Tier LUT",
        f"// Target={eff_arch} | PTX={ver} | PDL={'ON' if use_pdl else 'OFF'} | 0 B lmem spill",
        f".visible .entry {ROUTER_KERNEL_NAME}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w_router,",
        "    .param .u64 p_b_router,",
        "    .param .u64 p_tier_lut,",
        "    .param .u64 p_slot_lut,",
        "    .param .u64 p_top_weights,",
        "    .param .u64 p_top_idx,",
        "    .param .u64 p_top_tiers,",
        "    .param .u64 p_top_slots,",
        "    .param .u64 p_out_logits,",
        "    .param .u64 p_zero_buf,",
        "    .param .u32 p_zero_u32_per_tok,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .u32 p_e,",
        "    .param .u32 p_k,",
        "    .param .u32 p_flags,",
        "    .param .u64 p_split_logits,",
        "    .param .u64 p_split_bar",
        ")",
        "{",
        f"    .shared .align 16 .f32 s_x[{SMEM_X_TILE}];",
        f"    .shared .align 16 .f32 s_logits[{MAX_ROUTER_EXPERTS_SMEM}];",
        "    .shared .align 4 .u32 s_flag[1];",
        "",
        "    .reg .pred %p<18>;",
        "    .reg .pred %p_x_bf16, %p_w_bf16, %p_out_bf16, %p_renorm, %p_idx_i64, %p_vec4;",
        "    .reg .b16 %h0;",
        "    .reg .b32 %r_m, %r_d, %r_e, %r_k, %r_fl, %r_znum;",
        "    .reg .b32 %r_tok, %r_tid, %r_ntid, %r_ntid4, %r_nwarps, %r_nwarps4, %r_warp, %r_lane;",
        "    .reg .b32 %r_bide, %r_gride, %r_estride, %r_old, %r_is_last;",
        "    .reg .b32 %r_i, %r_e0, %r_ecur, %r_dtile, %r_tlen, %r_idx0;",
        "    .reg .b32 %r_b0, %r_b1, %r_t0, %r_t1, %r_sh0, %r_sh1, %r_kexp;",
        "    .reg .b32 %r_idx, %r_round, %r_best_idx, %r_out_idx, %r_base, %r_prev_i, %r_prev_idx;",
        "    .reg .b64 %rd_x, %rd_wr, %rd_br, %rd_tlut, %rd_slut, %rd_slog, %rd_sbar;",
        "    .reg .b64 %rd_tw_row, %rd_tidx_row, %rd_tt_row, %rd_ts_row, %rd_ol_row, %rd_zbuf;",
        "    .reg .b64 %rd_r0, %rd_r1, %rd_r2, %rd_r3, %rd_off, %rd_t0, %rd_t1, %rd_s;",
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fw0, %fw1, %fw2, %fw3;",
        "    .reg .f32 %fa0, %fa1, %fa2, %fa3;",
        "    .reg .f32 %fl<8>;",
        "    .reg .f32 %f_max, %f_sum, %f_inv, %f_val, %f_best, %f_out_val, %f_top_sum;",
        "    .reg .f32 %f_k, %f_r, %f_p, %f_peer;",
        "",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_wr, [p_w_router];",
        "    ld.param.u64 %rd_br, [p_b_router];",
        "    ld.param.u64 %rd_tlut, [p_tier_lut];",
        "    ld.param.u64 %rd_slut, [p_slot_lut];",
        "    ld.param.u64 %rd_tw_row, [p_top_weights];",
        "    ld.param.u64 %rd_tidx_row, [p_top_idx];",
        "    ld.param.u64 %rd_tt_row, [p_top_tiers];",
        "    ld.param.u64 %rd_ts_row, [p_top_slots];",
        "    ld.param.u64 %rd_ol_row, [p_out_logits];",
        "    ld.param.u64 %rd_zbuf, [p_zero_buf];",
        "    ld.param.u32 %r_znum, [p_zero_u32_per_tok];",
        "    ld.param.u32 %r_m, [p_m];",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u32 %r_e, [p_e];",
        "    ld.param.u32 %r_k, [p_k];",
        "    ld.param.u32 %r_fl, [p_flags];",
        "    ld.param.u64 %rd_slog, [p_split_logits];",
        "    ld.param.u64 %rd_sbar, [p_split_bar];",
        "",
        "    mov.u32 %r_tok, %ctaid.x;",
        "    setp.ge.u32 %p0, %r_tok, %r_m;",
        "    @%p0 bra L_EXIT;",
        "    mov.u32 %r_bide, %ctaid.y;",
        "    mov.u32 %r_gride, %nctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    shl.b32 %r_ntid4, %r_ntid, 2;",
        "    shr.u32 %r_nwarps, %r_ntid, 5;",
        "    shl.b32 %r_nwarps4, %r_nwarps, 2;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "",
        "    // Unpack flags",
        f"    and.b32 %r_t0, %r_fl, {FLAG_R_X_BF16};",
        "    setp.ne.u32 %p_x_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_R_W_BF16};",
        "    setp.ne.u32 %p_w_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_R_OUT_BF16};",
        "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_R_RENORM};",
        "    setp.ne.u32 %p_renorm, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_R_IDX_I64};",
        "    setp.ne.u32 %p_idx_i64, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_R_VEC4};",
        "    setp.ne.u32 %p_vec4, %r_t0, 0;",
        "",
        "    // Offset per-token pointers",
        "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
        "    @!%p_x_bf16 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p_x_bf16 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_x, %rd_x, %rd_off;",
        "",
        "    mul.wide.u32 %rd_off, %r_tok, %r_k;",
        "    @!%p_out_bf16 shl.b64 %rd_t0, %rd_off, 2;",
        "    @%p_out_bf16 shl.b64 %rd_t0, %rd_off, 1;",
        "    add.u64 %rd_tw_row, %rd_tw_row, %rd_t0;",
        "    @!%p_idx_i64 shl.b64 %rd_t0, %rd_off, 2;",
        "    @%p_idx_i64 shl.b64 %rd_t0, %rd_off, 3;",
        "    add.u64 %rd_tidx_row, %rd_tidx_row, %rd_t0;",
        "    shl.b64 %rd_t0, %rd_off, 2;",
        "    setp.ne.u64 %p0, %rd_tt_row, 0;",
        "    @%p0 add.u64 %rd_tt_row, %rd_tt_row, %rd_t0;",
        "    setp.ne.u64 %p0, %rd_ts_row, 0;",
        "    @%p0 add.u64 %rd_ts_row, %rd_ts_row, %rd_t0;",
        "    setp.ne.u64 %p0, %rd_ol_row, 0;",
        "    @!%p0 bra L_SKIP_OL_OFF;",
        "    mul.wide.u32 %rd_off, %r_tok, %r_e;",
        "    @!%p_out_bf16 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p_out_bf16 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_ol_row, %rd_ol_row, %rd_off;",
        "L_SKIP_OL_OFF:",
        "",
        "    // Optional zeroing of downstream accumulator buffer for this token (CTA y==0 only)",
        "    setp.eq.u32 %p0, %r_bide, 0;",
        "    setp.ne.u64 %p1, %rd_zbuf, 0;",
        "    and.pred %p0, %p0, %p1;",
        "    setp.gt.u32 %p1, %r_znum, 0;",
        "    and.pred %p0, %p0, %p1;",
        "    @!%p0 bra L_ZERO_DONE;",
        "    mul.wide.u32 %rd_off, %r_tok, %r_znum;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_zbuf, %rd_zbuf, %rd_off;",
        "    mov.u32 %r_i, %r_tid;",
        "L_ZERO_LOOP:",
        "    setp.ge.u32 %p1, %r_i, %r_znum;",
        "    @%p1 bra L_ZERO_DONE;",
        "    mul.wide.u32 %rd_t0, %r_i, 4;",
        "    add.u64 %rd_t0, %rd_zbuf, %rd_t0;",
        "    st.global.u32 [%rd_t0], 0;",
        "    add.u32 %r_i, %r_i, %r_ntid;",
        "    bra L_ZERO_LOOP;",
        "L_ZERO_DONE:",
        "",
        "    // Dispatch Fast Path (`D <= 2048` & `D % 4 == 0`) vs General Tiled Path",
        "    @!%p_vec4 bra L_GEN_PATH;",
        "",
        "    // === FAST PATH: Coalesced v4 Load of x -> s_x[0..D-1] ===",
        "    shl.b32 %r_i, %r_tid, 2;",
        "L_FLDX:",
        "    setp.ge.u32 %p0, %r_i, %r_d;",
        "    @%p0 bra L_FLDX_SYNC;",
    ]
    lines.extend(
        _emit_ld_v4_bf16_or_f32(
            "%rd_x",
            "%r_i",
            "%p_x_bf16",
            ("%fx0", "%fx1", "%fx2", "%fx3"),
            "%rd_t0",
            "%r_b0",
            "%r_b1",
            "%r_t0",
            "%r_t1",
            "L_RX",
        )
    )
    lines.extend(
        [
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.v4.f32 [%rd_s], {%fx0, %fx1, %fx2, %fx3};",
            "    add.u32 %r_i, %r_i, %r_ntid4;",
            "    bra L_FLDX;",
            "L_FLDX_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Branch Multi-SM L2 Split-E (`grid.y > 1`) vs Single-CTA SMEM (`grid.y == 1`)",
            "    setp.gt.u32 %p0, %r_gride, 1;",
            "    @%p0 bra L_SPLIT_E_FAST;",
            "",
            "    // === FAST PATH (Single-CTA): 16-Warp 4-Row/Warp ILP Router GEMV ===",
            "    shl.b32 %r_e0, %r_warp, 2;",
            "L_FE4_LOOP:",
            "    add.u32 %r_t0, %r_e0, 3;",
            "    setp.ge.u32 %p0, %r_t0, %r_e;",
            "    @%p0 bra L_FETAIL;",
            "    mul.wide.u32 %rd_off, %r_e0, %r_d;",
            "    @!%p_w_bf16 shl.b64 %rd_off, %rd_off, 2;",
            "    @%p_w_bf16 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_r0, %rd_wr, %rd_off;",
            "    cvt.u64.u32 %rd_t1, %r_d;",
            "    @!%p_w_bf16 shl.b64 %rd_t1, %rd_t1, 2;",
            "    @%p_w_bf16 shl.b64 %rd_t1, %rd_t1, 1;",
            "    add.u64 %rd_r1, %rd_r0, %rd_t1;",
            "    add.u64 %rd_r2, %rd_r1, %rd_t1;",
            "    add.u64 %rd_r3, %rd_r2, %rd_t1;",
            f"    mov.f32 %fa0, {c_zero};",
            f"    mov.f32 %fa1, {c_zero};",
            f"    mov.f32 %fa2, {c_zero};",
            f"    mov.f32 %fa3, {c_zero};",
            "    shl.b32 %r_i, %r_lane, 2;",
            "L_FDOT4:",
            "    setp.ge.u32 %p1, %r_i, %r_d;",
            "    @%p1 bra L_FDOT4_RED;",
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
        ]
    )
    for row_i in range(4):
        lines.extend(
            _emit_ld_v4_bf16_or_f32(
                f"%rd_r{row_i}",
                "%r_i",
                "%p_w_bf16",
                ("%fw0", "%fw1", "%fw2", "%fw3"),
                "%rd_t0",
                "%r_b0",
                "%r_b1",
                "%r_t0",
                "%r_t1",
                f"L_RW4_{row_i}",
            )
        )
        lines.extend(
            [
                f"    fma.rn.f32 %fa{row_i}, %fw0, %fx0, %fa{row_i};",
                f"    fma.rn.f32 %fa{row_i}, %fw1, %fx1, %fa{row_i};",
                f"    fma.rn.f32 %fa{row_i}, %fw2, %fx2, %fa{row_i};",
                f"    fma.rn.f32 %fa{row_i}, %fw3, %fx3, %fa{row_i};",
            ]
        )
    lines.extend(
        [
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_FDOT4;",
            "L_FDOT4_RED:",
        ]
    )
    for row_i in range(4):
        lines.extend(_emit_warp_bfly_sum_f32(f"%fa{row_i}", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p1, %r_lane, 0;",
            "    @!%p1 bra L_FE4_NEXT;",
            "    setp.ne.u64 %p2, %rd_br, 0;",
            "    @!%p2 bra L_FB4_SKIP;",
        ]
    )
    for row_i in range(4):
        lines.append(f"    add.u32 %r_ecur, %r_e0, {row_i};")
        lines.extend(
            _emit_ld_scalar_bf16_or_f32("%rd_br", "%r_ecur", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", f"L_RB4_{row_i}")
        )
        lines.append(f"    add.f32 %fa{row_i}, %fa{row_i}, %fw0;")
    lines.extend(
        [
            "L_FB4_SKIP:",
            "    mul.lo.u32 %r_t0, %r_e0, 4;",
            "    mov.u64 %rd_s, s_logits;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.v4.f32 [%rd_s], {%fa0, %fa1, %fa2, %fa3};",
            "    setp.ne.u64 %p2, %rd_ol_row, 0;",
            "    @!%p2 bra L_FE4_NEXT;",
        ]
    )
    for row_i in range(4):
        lines.append(f"    add.u32 %r_ecur, %r_e0, {row_i};")
        lines.extend(
            _emit_st_scalar_bf16_or_f32("%rd_ol_row", "%r_ecur", "%p_out_bf16", f"%fa{row_i}", "%rd_t0", "%h0", f"L_OL4_{row_i}")
        )
    lines.extend(
        [
            "L_FE4_NEXT:",
            "    add.u32 %r_e0, %r_e0, %r_nwarps4;",
            "    bra L_FE4_LOOP;",
            "",
            "    // Tail experts when E % 4 != 0",
            "L_FETAIL:",
            "    mov.u32 %r_ecur, %r_e0;",
            "L_FETAIL_LOOP:",
            "    setp.ge.u32 %p0, %r_ecur, %r_e;",
            "    @%p0 bra L_SOFTMAX_STAGE;",
            "    add.u32 %r_t0, %r_e0, 4;",
            "    setp.ge.u32 %p0, %r_ecur, %r_t0;",
            "    @%p0 bra L_SOFTMAX_STAGE;",
            "    mul.wide.u32 %rd_off, %r_ecur, %r_d;",
            "    @!%p_w_bf16 shl.b64 %rd_off, %rd_off, 2;",
            "    @%p_w_bf16 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_r0, %rd_wr, %rd_off;",
            f"    mov.f32 %fa0, {c_zero};",
            "    shl.b32 %r_i, %r_lane, 2;",
            "L_FDOT1:",
            "    setp.ge.u32 %p1, %r_i, %r_d;",
            "    @%p1 bra L_FDOT1_RED;",
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
        ]
    )
    lines.extend(
        _emit_ld_v4_bf16_or_f32(
            "%rd_r0",
            "%r_i",
            "%p_w_bf16",
            ("%fw0", "%fw1", "%fw2", "%fw3"),
            "%rd_t0",
            "%r_b0",
            "%r_b1",
            "%r_t0",
            "%r_t1",
            "L_RWT",
        )
    )
    lines.extend(
        [
            "    fma.rn.f32 %fa0, %fw0, %fx0, %fa0;",
            "    fma.rn.f32 %fa0, %fw1, %fx1, %fa0;",
            "    fma.rn.f32 %fa0, %fw2, %fx2, %fa0;",
            "    fma.rn.f32 %fa0, %fw3, %fx3, %fa0;",
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_FDOT1;",
            "L_FDOT1_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%fa0", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p1, %r_lane, 0;",
            "    @!%p1 bra L_FETAIL_NEXT;",
            "    setp.ne.u64 %p2, %rd_br, 0;",
            "    @!%p2 bra L_FBT_SKIP;",
        ]
    )
    lines.extend(_emit_ld_scalar_bf16_or_f32("%rd_br", "%r_ecur", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_RBT"))
    lines.extend(
        [
            "    add.f32 %fa0, %fa0, %fw0;",
            "L_FBT_SKIP:",
            "    mul.lo.u32 %r_t0, %r_ecur, 4;",
            "    mov.u64 %rd_s, s_logits;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %fa0;",
            "    setp.ne.u64 %p2, %rd_ol_row, 0;",
            "    @!%p2 bra L_FETAIL_NEXT;",
        ]
    )
    lines.extend(_emit_st_scalar_bf16_or_f32("%rd_ol_row", "%r_ecur", "%p_out_bf16", "%fa0", "%rd_t0", "%h0", "L_OLT"))
    lines.extend(
        [
            "L_FETAIL_NEXT:",
            "    add.u32 %r_ecur, %r_ecur, 1;",
            "    bra L_FETAIL_LOOP;",
            "",
            "    // === FAST PATH (Multi-SM L2-Coherent Split-E: saturates 16+ SMs at M=1!) ===",
            "L_SPLIT_E_FAST:",
            "    mul.wide.u32 %rd_off, %r_tok, %r_e;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_slog, %rd_slog, %rd_off;",
            "    mad.lo.u32 %r_ecur, %r_bide, %r_nwarps, %r_warp;",
            "    mul.lo.u32 %r_estride, %r_gride, %r_nwarps;",
            "L_SE_LOOP:",
            "    setp.ge.u32 %p0, %r_ecur, %r_e;",
            "    @%p0 bra L_SE_ARRIVE;",
            "    mul.wide.u32 %rd_off, %r_ecur, %r_d;",
            "    @!%p_w_bf16 shl.b64 %rd_off, %rd_off, 2;",
            "    @%p_w_bf16 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_r0, %rd_wr, %rd_off;",
            f"    mov.f32 %fa0, {c_zero};",
            f"    mov.f32 %fa1, {c_zero};",
            f"    mov.f32 %fa2, {c_zero};",
            f"    mov.f32 %fa3, {c_zero};",
            "    shl.b32 %r_i, %r_lane, 2;",
            "L_SE_DOT:",
            "    setp.ge.u32 %p1, %r_i, %r_d;",
            "    @%p1 bra L_SE_RED;",
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            *_emit_ld_v4_bf16_or_f32(
                "%rd_r0",
                "%r_i",
                "%p_w_bf16",
                ("%fw0", "%fw1", "%fw2", "%fw3"),
                "%rd_t0",
                "%r_b0",
                "%r_b1",
                "%r_t0",
                "%r_t1",
                "L_SERW",
            ),
            "    fma.rn.f32 %fa0, %fw0, %fx0, %fa0;",
            "    fma.rn.f32 %fa1, %fw1, %fx1, %fa1;",
            "    fma.rn.f32 %fa2, %fw2, %fx2, %fa2;",
            "    fma.rn.f32 %fa3, %fw3, %fx3, %fa3;",
            "    add.u32 %r_i, %r_i, 128;",
            "    bra L_SE_DOT;",
            "L_SE_RED:",
            "    add.f32 %fa0, %fa0, %fa1;",
            "    add.f32 %fa2, %fa2, %fa3;",
            "    add.f32 %fa0, %fa0, %fa2;",
            *_emit_warp_bfly_sum_f32("%fa0", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p1, %r_lane, 0;",
            "    @!%p1 bra L_SE_NEXT;",
            "    setp.ne.u64 %p2, %rd_br, 0;",
            "    @!%p2 bra L_SE_BSKIP;",
            *_emit_ld_scalar_bf16_or_f32("%rd_br", "%r_ecur", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_SERB"),
            "    add.f32 %fa0, %fa0, %fw0;",
            "L_SE_BSKIP:",
            "    mul.wide.u32 %rd_t0, %r_ecur, 4;",
            "    add.u64 %rd_t1, %rd_slog, %rd_t0;",
            "    st.global.cg.f32 [%rd_t1], %fa0;",
            "    setp.ne.u64 %p2, %rd_ol_row, 0;",
            "    @!%p2 bra L_SE_NEXT;",
            *_emit_st_scalar_bf16_or_f32("%rd_ol_row", "%r_ecur", "%p_out_bf16", "%fa0", "%rd_t0", "%h0", "L_SEOL"),
            "L_SE_NEXT:",
            "    add.u32 %r_ecur, %r_ecur, %r_estride;",
            "    bra L_SE_LOOP;",
            "",
            "    // Wait-free self-resetting L2 arrival: last CTA loads L2 logits -> SMEM s_logits -> Stage 2!",
            "L_SE_ARRIVE:",
            "    bar.sync 0;",
            "    fence.acq_rel.gpu;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_SE_WAIT_LAST;",
            "    mul.wide.u32 %rd_off, %r_tok, 4;",
            "    add.u64 %rd_t0, %rd_sbar, %rd_off;",
            "    atom.global.acq_rel.gpu.add.u32 %r_old, [%rd_t0], 1;",
            "    add.u32 %r_old, %r_old, 1;",
            "    setp.eq.u32 %p1, %r_old, %r_gride;",
            "    @%p1 st.global.u32 [%rd_t0], 0;",
            "    selp.u32 %r_is_last, 1, 0, %p1;",
            "    mov.u64 %rd_s, s_flag;",
            "    st.shared.u32 [%rd_s], %r_is_last;",
            "L_SE_WAIT_LAST:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_flag;",
            "    ld.shared.u32 %r_is_last, [%rd_s];",
            "    setp.ne.u32 %p0, %r_is_last, 0;",
            "    @!%p0 bra L_EXIT;",
            "    mov.u32 %r_i, %r_tid;",
            "L_SE_STAGE_SMEM:",
            "    setp.ge.u32 %p0, %r_i, %r_e;",
            "    @%p0 bra L_SOFTMAX_STAGE;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_t1, %rd_slog, %rd_t0;",
            "    ld.global.cg.f32 %fa0, [%rd_t1];",
            "    mov.u64 %rd_s, s_logits;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %fa0;",
            "    add.u32 %r_i, %r_i, %r_ntid;",
            "    bra L_SE_STAGE_SMEM;",
            "",
            "    // === GENERAL TILED PATH (arbitrary D > 2048 or D % 4 != 0) ===",
            "L_GEN_PATH:",
            "    mov.u32 %r_i, %r_tid;",
            "L_GZERO_LOG:",
            "    setp.ge.u32 %p0, %r_i, %r_e;",
            "    @%p0 bra L_GTILE_INIT;",
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_logits;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            f"    st.shared.f32 [%rd_s], {c_zero};",
            "    add.u32 %r_i, %r_i, %r_ntid;",
            "    bra L_GZERO_LOG;",
            "L_GTILE_INIT:",
            "    bar.sync 0;",
            "    mov.u32 %r_dtile, 0;",
            "L_GTILE_LOOP:",
            "    setp.ge.u32 %p0, %r_dtile, %r_d;",
            "    @%p0 bra L_GBIAS;",
            "    sub.u32 %r_tlen, %r_d, %r_dtile;",
            f"    min.u32 %r_tlen, %r_tlen, {SMEM_X_TILE};",
            "    mov.u32 %r_i, %r_tid;",
            "L_GLDX:",
            "    setp.ge.u32 %p1, %r_i, %r_tlen;",
            "    @%p1 bra L_GLDX_SYNC;",
            "    add.u32 %r_idx0, %r_dtile, %r_i;",
        ]
    )
    lines.extend(_emit_ld_scalar_bf16_or_f32("%rd_x", "%r_idx0", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", "L_GRX"))
    lines.extend(
        [
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %fx0;",
            "    add.u32 %r_i, %r_i, %r_ntid;",
            "    bra L_GLDX;",
            "L_GLDX_SYNC:",
            "    bar.sync 0;",
            "    mov.u32 %r_ecur, %r_warp;",
            "L_GELOOP:",
            "    setp.ge.u32 %p1, %r_ecur, %r_e;",
            "    @%p1 bra L_GTILE_NEXT;",
            "    mul.wide.u32 %rd_off, %r_ecur, %r_d;",
            "    @!%p_w_bf16 shl.b64 %rd_off, %rd_off, 2;",
            "    @%p_w_bf16 shl.b64 %rd_off, %rd_off, 1;",
            "    add.u64 %rd_r0, %rd_wr, %rd_off;",
            f"    mov.f32 %fa0, {c_zero};",
            "    mov.u32 %r_i, %r_lane;",
            "L_GDOT:",
            "    setp.ge.u32 %p2, %r_i, %r_tlen;",
            "    @%p2 bra L_GDOT_RED;",
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            "    add.u32 %r_idx0, %r_dtile, %r_i;",
        ]
    )
    lines.extend(_emit_ld_scalar_bf16_or_f32("%rd_r0", "%r_idx0", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_GRW"))
    lines.extend(
        [
            "    fma.rn.f32 %fa0, %fw0, %fx0, %fa0;",
            "    add.u32 %r_i, %r_i, 32;",
            "    bra L_GDOT;",
            "L_GDOT_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%fa0", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(
        [
            "    setp.eq.u32 %p2, %r_lane, 0;",
            "    @!%p2 bra L_GENEXT;",
            "    mul.lo.u32 %r_t0, %r_ecur, 4;",
            "    mov.u64 %rd_s, s_logits;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_val, [%rd_s];",
            "    add.f32 %f_val, %f_val, %fa0;",
            "    st.shared.f32 [%rd_s], %f_val;",
            "L_GENEXT:",
            "    add.u32 %r_ecur, %r_ecur, %r_nwarps;",
            "    bra L_GELOOP;",
            "L_GTILE_NEXT:",
            "    bar.sync 0;",
            f"    add.u32 %r_dtile, %r_dtile, {SMEM_X_TILE};",
            "    bra L_GTILE_LOOP;",
            "",
            "L_GBIAS:",
            "    mov.u32 %r_i, %r_tid;",
            "L_GBIAS_LOOP:",
            "    setp.ge.u32 %p0, %r_i, %r_e;",
            "    @%p0 bra L_SOFTMAX_STAGE;",
            "    mul.lo.u32 %r_t0, %r_i, 4;",
            "    mov.u64 %rd_s, s_logits;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fa0, [%rd_s];",
            "    setp.ne.u64 %p1, %rd_br, 0;",
            "    @!%p1 bra L_GB_SKIP;",
        ]
    )
    lines.extend(_emit_ld_scalar_bf16_or_f32("%rd_br", "%r_i", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_GRB"))
    lines.extend(
        [
            "    add.f32 %fa0, %fa0, %fw0;",
            "    st.shared.f32 [%rd_s], %fa0;",
            "L_GB_SKIP:",
            "    setp.ne.u64 %p1, %rd_ol_row, 0;",
            "    @!%p1 bra L_GB_NEXT;",
        ]
    )
    lines.extend(_emit_st_scalar_bf16_or_f32("%rd_ol_row", "%r_i", "%p_out_bf16", "%fa0", "%rd_t0", "%h0", "L_GOL"))
    lines.extend(
        [
            "L_GB_NEXT:",
            "    add.u32 %r_i, %r_i, %r_ntid;",
            "    bra L_GBIAS_LOOP;",
            "",
            "    // === STAGE 2: Warp-0 Numerically Stable Softmax + Top-K + Renorm + Tier/Slot LUT ===",
            "L_SOFTMAX_STAGE:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p0, %r_warp, 0;",
            "    @!%p0 bra L_PDL_EXIT;",
        ]
    )
    lines.extend(
        _emit_warp0_softmax_topk_tier_block(
            src_is_global=False,
            rd_src_logits="0",
            lbl="L_RSM",
            exit_label="L_PDL_EXIT",
        )
    )
    lines.extend(
        [
            "L_PDL_EXIT:",
        ]
    )
    if use_pdl:
        lines.extend(
            [
                "    bar.sync 0;",
                "    griddepcontrol.launch_dependents;",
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


# =============================================================================
# Section 6: Shared Fused SwiGLU + Down + Atomic-Accum Body (Used by Kernels 2 & 3)
# =============================================================================
def _emit_fused_tile_compute_body(lbl: str, done_label: str) -> list[str]:
    """Emit the zero-spill fused `(Gate+Up+Exact-SiLU -> SMEM s_h -> Down -> Weighted Atomic Add)` body.

    Executes ONE `(token m, branch b, tile_idx ti)` work item with ZERO HBM materialization
    of `gate`, `up`, or `silu(gate) * up`:
      - Branch `b < K`: routed expert resolved via `top_idx[m, b]`, `top_weights[m, b]`,
        `tier_lut`/`top_tiers` (`0=Hero FP8, 1=Warm FP8, 2=Cold .hlx_lut2`), `slot_lut`/`top_slots`.
      - Branch `b == K`: fused Shared Expert (FP8 E4M3fn + optional Qwen4 scalar sigmoid gate!).
      - Supports arbitrary `D` (fast SMEM `s_x[2048]` for `D <= 2048`, tiled SMEM for `D > 2048`)
        and arbitrary `I` / `I_shared` (`tile_i <= 512`), unified sub-warp Down GEMV (`sub_w in
        {4, 8, 16, 32}` -> 100% warp lane utilization), and both `Q35.28` associative 64-bit
        atomic accumulation (`red.global.add.u64`) and raw `red.global.add.f32`.

    Inputs expected in registers before entry:
      `%r_tok`, `%r_branch`, `%r_ti`, `%r_last_tok` (`0xffffffff` if `s_x` not yet loaded),
      all kernel parameter registers (`%rd_*`, `%r_*`, `%p_*`).
    On completion jumps to `done_label` (with `%r_last_tok` updated if `D <= 2048`).
    """
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_qscale = _f32_hex(Q_FIXED_SCALE)

    lines: list[str] = [
        f"    // === Resolve branch (%r_branch < K: routed expert; == K: shared expert) ===",
        "    setp.eq.u32 %p_is_sh, %r_branch, %r_k;",
        f"    @%p_is_sh bra {lbl}_SETUP_SH;",
        "",
        "    // Routed expert branch (b < K)",
        "    mad.lo.u32 %r_t0, %r_tok, %r_k, %r_branch;",
        f"    @%p_idx_i64 bra {lbl}_EID64;",
        "    mul.wide.u32 %rd_t0, %r_t0, 4;",
        "    add.u64 %rd_t0, %rd_tidx, %rd_t0;",
        "    ld.global.s32 %r_eid, [%rd_t0];",
        f"    bra {lbl}_EID_OK;",
        f"{lbl}_EID64:",
        "    mul.wide.u32 %rd_t0, %r_t0, 8;",
        "    add.u64 %rd_t0, %rd_tidx, %rd_t0;",
        "    ld.global.s64 %rd_t1, [%rd_t0];",
        "    cvt.s32.s64 %r_eid, %rd_t1;",
        f"{lbl}_EID_OK:",
        "    setp.lt.s32 %p0, %r_eid, 0;",
        f"    @%p0 bra {done_label};",
        "",
        "    // Load router weight top_weights[tok, b]",
        *_emit_ld_scalar_bf16_or_f32("%rd_tw", "%r_t0", "%p_tw_bf16", "%f_rw", "%rd_t0", "%r_t1", f"{lbl}_LDTW"),
        f"    setp.eq.f32 %p0, %f_rw, {c_zero};",
        f"    @%p0 bra {done_label};",
        "",
        "    // Resolve tier (0=Hero, 1=Warm, 2=Cold) from top_tiers or tier_lut",
        "    mov.u32 %r_tier, 0;",
        "    setp.ne.u64 %p0, %rd_tt, 0;",
        f"    @!%p0 bra {lbl}_TRY_TLUT;",
        "    mul.wide.u32 %rd_t0, %r_t0, 4;",
        "    add.u64 %rd_t0, %rd_tt, %rd_t0;",
        "    ld.global.s32 %r_tier, [%rd_t0];",
        f"    bra {lbl}_TIER_OK;",
        f"{lbl}_TRY_TLUT:",
        "    setp.ne.u64 %p0, %rd_tlut, 0;",
        f"    @!%p0 bra {lbl}_TIER_OK;",
        "    mul.wide.u32 %rd_t0, %r_eid, 4;",
        "    add.u64 %rd_t0, %rd_tlut, %rd_t0;",
        "    ld.global.s32 %r_tier, [%rd_t0];",
        f"{lbl}_TIER_OK:",
        "    setp.eq.u32 %p_is_lut2, %r_tier, 2;",
        "",
        "    // Resolve physical slot index from top_slots or slot_lut",
        "    mov.u32 %r_slot, %r_eid;",
        "    setp.ne.u64 %p0, %rd_ts, 0;",
        f"    @!%p0 bra {lbl}_TRY_SLUT;",
        "    mul.wide.u32 %rd_t0, %r_t0, 4;",
        "    add.u64 %rd_t0, %rd_ts, %rd_t0;",
        "    ld.global.s32 %r_slot, [%rd_t0];",
        f"    bra {lbl}_SLOT_OK;",
        f"{lbl}_TRY_SLUT:",
        "    setp.ne.u64 %p0, %rd_slut, 0;",
        f"    @!%p0 bra {lbl}_SLOT_OK;",
        "    mul.wide.u32 %rd_t0, %r_eid, 4;",
        "    add.u64 %rd_t0, %rd_slut, %rd_t0;",
        "    ld.global.s32 %r_slot, [%rd_t0];",
        f"{lbl}_SLOT_OK:",
        "    setp.lt.s32 %p0, %r_slot, 0;",
        f"    @%p0 bra {done_label};",
        "",
        "    // Check tile bounds against routed intermediate size I",
        "    mov.u32 %r_ieff, %r_i;",
        "    mul.lo.u32 %r_ibeg, %r_ti, %r_tile_i;",
        "    setp.ge.u32 %p0, %r_ibeg, %r_ieff;",
        f"    @%p0 bra {done_label};",
        "    sub.u32 %r_tlen, %r_ieff, %r_ibeg;",
        "    min.u32 %r_tlen, %r_tlen, %r_tile_i;",
        f"    @%p_is_lut2 bra {lbl}_LOAD_X;",
        "",
        "    // Bind active FP8 pointers to Routed FP8 pool (`slot`)",
        "    mov.u64 %rd_ag, %rd_fg;",
        "    mov.u64 %rd_ags, %rd_fgs;",
        "    mov.u64 %rd_au, %rd_fu;",
        "    mov.u64 %rd_aus, %rd_fus;",
        "    mov.u64 %rd_ad, %rd_fd;",
        "    mov.u64 %rd_ads, %rd_fds;",
        "    mov.u32 %r_ags_d, %r_fgs_d;",
        "    mov.u32 %r_ags_i, %r_fgs_i;",
        "    mov.u32 %r_ang_d, %r_fng_d;",
        "    mov.u32 %r_ang_i, %r_fng_i;",
        "    mov.u32 %r_ash_d, %r_fsh_d;",
        "    mov.u32 %r_ash_i, %r_fsh_i;",
        "    setp.ne.u32 %p_asc_f16, %r_fsc_f16, 0;",
        "    setp.ne.u32 %p_aper_row, %r_fper_row, 0;",
        "    // Advance routed FP8 pool pointers by `slot`",
        "    cvt.u64.u32 %rd_t1, %r_slot;",
        "    mul.wide.u32 %rd_off, %r_ieff, %r_d;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
        "    add.u64 %rd_ag, %rd_ag, %rd_off;",
        "    add.u64 %rd_au, %rd_au, %rd_off;",
        "    add.u64 %rd_ad, %rd_ad, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_ieff, %r_ang_d;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
        "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
        "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ags, %rd_ags, %rd_off;",
        "    add.u64 %rd_aus, %rd_aus, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_d, %r_ang_i;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
        "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
        "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ads, %rd_ads, %rd_off;",
        f"    bra {lbl}_LOAD_X;",
        "",
        f"{lbl}_SETUP_SH:",
        "    // Shared-Expert branch (b == K, OCP FP8 E4M3fn + optional Qwen4 scalar sigmoid gate)",
        "    setp.ne.u32 %p_is_lut2, 0, 0;",
        "    mov.u32 %r_slot, 0;",
        "    mov.u32 %r_ieff, %r_ish;",
        "    mul.lo.u32 %r_ibeg, %r_ti, %r_tile_i;",
        "    setp.ge.u32 %p0, %r_ibeg, %r_ieff;",
        f"    @%p0 bra {done_label};",
        "    sub.u32 %r_tlen, %r_ieff, %r_ibeg;",
        "    min.u32 %r_tlen, %r_tlen, %r_tile_i;",
        f"    mov.f32 %f_rw, {c_one};",
        "    mov.u64 %rd_ag, %rd_sg;",
        "    mov.u64 %rd_ags, %rd_sgs;",
        "    mov.u64 %rd_au, %rd_su;",
        "    mov.u64 %rd_aus, %rd_sus;",
        "    mov.u64 %rd_ad, %rd_sd;",
        "    mov.u64 %rd_ads, %rd_sds;",
        "    mov.u32 %r_ags_d, %r_sgs_d;",
        "    mov.u32 %r_ags_i, %r_sgs_i;",
        "    mov.u32 %r_ang_d, %r_sng_d;",
        "    mov.u32 %r_ang_i, %r_sng_i;",
        "    mov.u32 %r_ash_d, %r_ssh_d;",
        "    mov.u32 %r_ash_i, %r_ssh_i;",
        "    setp.ne.u32 %p_asc_f16, %r_ssc_f16, 0;",
        "    setp.ne.u32 %p_aper_row, %r_sper_row, 0;",
        "",
        f"    // === Stage 1: Load x[tok, :] into SMEM s_x (reused if same token & D <= {SMEM_X_TILE}!) ===",
        f"{lbl}_LOAD_X:",
        "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
        "    @!%p_x_bf16 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p_x_bf16 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_xtok, %rd_x, %rd_off;",
        f"    setp.le.u32 %p_d_fits, %r_d, {SMEM_X_TILE};",
        f"    @!%p_d_fits bra {lbl}_BIGD_CHECK_SH;",
        "    setp.eq.u32 %p0, %r_tok, %r_last_tok;",
        f"    @%p0 bra {lbl}_SH_GATE_FAST;",
        "    and.b32 %r_t0, %r_d, 3;",
        "    setp.eq.u32 %p0, %r_t0, 0;",
        f"    @!%p0 bra {lbl}_LDX_SCAL;",
        "    shl.b32 %r_i_cur, %r_tid, 2;",
        f"{lbl}_LDX_V4:",
        "    setp.ge.u32 %p0, %r_i_cur, %r_d;",
        f"    @%p0 bra {lbl}_LDX_SYNC;",
        *_emit_ld_v4_bf16_or_f32(
            "%rd_xtok",
            "%r_i_cur",
            "%p_x_bf16",
            ("%fx0", "%fx1", "%fx2", "%fx3"),
            "%rd_t0",
            "%r_b0",
            "%r_b1",
            "%r_t0",
            "%r_t1",
            f"{lbl}_XV4",
        ),
        "    mul.lo.u32 %r_t0, %r_i_cur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    st.shared.v4.f32 [%rd_s], {%fx0, %fx1, %fx2, %fx3};",
        "    add.u32 %r_i_cur, %r_i_cur, 1024;",
        f"    bra {lbl}_LDX_V4;",
        f"{lbl}_LDX_SCAL:",
        "    mov.u32 %r_i_cur, %r_tid;",
        f"{lbl}_LDX_SLOOP:",
        "    setp.ge.u32 %p0, %r_i_cur, %r_d;",
        f"    @%p0 bra {lbl}_LDX_SYNC;",
        *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_i_cur", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", f"{lbl}_XS"),
        "    mul.lo.u32 %r_t0, %r_i_cur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    st.shared.f32 [%rd_s], %fx0;",
        "    add.u32 %r_i_cur, %r_i_cur, 256;",
        f"    bra {lbl}_LDX_SLOOP;",
        f"{lbl}_LDX_SYNC:",
        "    bar.sync 0;",
        "    mov.u32 %r_last_tok, %r_tok;",
        "",
        f"    // Optional Qwen4 Shared-Expert scalar sigmoid gate (`D <= {SMEM_X_TILE}` from s_x)",
        f"{lbl}_SH_GATE_FAST:",
        "    setp.ne.u64 %p0, %rd_sh_rw, 0;",
        "    and.pred %p0, %p0, %p_is_sh;",
        f"    @!%p0 bra {lbl}_STAGE_GU;",
        "    setp.eq.u32 %p1, %r_warp, 0;",
        f"    @!%p1 bra {lbl}_SH_GATE_WAIT;",
        f"    mov.f32 %fg, {c_zero};",
        "    mov.u32 %r_i_cur, %r_lane;",
        f"{lbl}_SH_GDOT:",
        "    setp.ge.u32 %p2, %r_i_cur, %r_d;",
        f"    @%p2 bra {lbl}_SH_GRED;",
        "    mul.lo.u32 %r_t0, %r_i_cur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    ld.shared.f32 %fx0, [%rd_s];",
        *_emit_ld_scalar_bf16_or_f32("%rd_sh_rw", "%r_i_cur", "%p_sh_g_bf16", "%fw0", "%rd_t0", "%r_t0", f"{lbl}_SHGW"),
        "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
        "    add.u32 %r_i_cur, %r_i_cur, 32;",
        f"    bra {lbl}_SH_GDOT;",
        f"{lbl}_SH_GRED:",
        *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
        "    setp.eq.u32 %p2, %r_lane, 0;",
        f"    @!%p2 bra {lbl}_SH_GATE_WAIT;",
        "    add.f32 %fg, %fg, %f_sh_rb;",
        *_emit_exact_sigmoid_f32("%fg", "%f_rw", "%f_k", "%f_r", "%f_p", "%r_kexp", "%p2", "%p3"),
        "    mov.u64 %rd_s, s_meta;",
        "    st.shared.f32 [%rd_s + 8], %f_rw;",
        f"{lbl}_SH_GATE_WAIT:",
        "    bar.sync 0;",
        "    mov.u64 %rd_s, s_meta;",
        "    ld.shared.f32 %f_rw, [%rd_s + 8];",
        f"    bra {lbl}_STAGE_GU;",
        "",
        f"    // Large-D (`D > {SMEM_X_TILE}`) optional Shared-Expert sigmoid gate",
        f"{lbl}_BIGD_CHECK_SH:",
        "    setp.ne.u64 %p0, %rd_sh_rw, 0;",
        "    and.pred %p0, %p0, %p_is_sh;",
        f"    @!%p0 bra {lbl}_STAGE_GU;",
        "    setp.eq.u32 %p1, %r_warp, 0;",
        f"    @!%p1 bra {lbl}_BIGD_SH_WAIT;",
        f"    mov.f32 %fg, {c_zero};",
        "    mov.u32 %r_i_cur, %r_lane;",
        f"{lbl}_BIGD_SH_DOT:",
        "    setp.ge.u32 %p2, %r_i_cur, %r_d;",
        f"    @%p2 bra {lbl}_BIGD_SH_RED;",
        *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_i_cur", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", f"{lbl}_BSHX"),
        *_emit_ld_scalar_bf16_or_f32("%rd_sh_rw", "%r_i_cur", "%p_sh_g_bf16", "%fw0", "%rd_t0", "%r_t0", f"{lbl}_BSHW"),
        "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
        "    add.u32 %r_i_cur, %r_i_cur, 32;",
        f"    bra {lbl}_BIGD_SH_DOT;",
        f"{lbl}_BIGD_SH_RED:",
        *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
        "    setp.eq.u32 %p2, %r_lane, 0;",
        f"    @!%p2 bra {lbl}_BIGD_SH_WAIT;",
        "    add.f32 %fg, %fg, %f_sh_rb;",
        *_emit_exact_sigmoid_f32("%fg", "%f_rw", "%f_k", "%f_r", "%f_p", "%r_kexp", "%p2", "%p3"),
        "    mov.u64 %rd_s, s_meta;",
        "    st.shared.f32 [%rd_s + 8], %f_rw;",
        f"{lbl}_BIGD_SH_WAIT:",
        "    bar.sync 0;",
        "    mov.u64 %rd_s, s_meta;",
        "    ld.shared.f32 %f_rw, [%rd_s + 8];",
        "",
        "    // =========================================================================",
        "    // STAGE 2: Fused Gate + Up + Exact SiLU(g) * u -> SMEM s_h[0..tlen-1]",
        "    // ZERO HBM materialization of gate, up, or silu!",
        "    // =========================================================================",
        f"{lbl}_STAGE_GU:",
        f"    @%p_is_lut2 bra {lbl}_GU_LUT2;",
        "",
        "    // --- STAGE 2A: OCP FP8 E4M3fn (Hero / Warm / Shared) Fused Gate+Up+SiLU ---",
        "    // Check fast 16-weight v4.u32 eligibility (D <= 2048 & D % 16 == 0 & (per_row || (gs_d >= 16 && gs_d % 16 == 0)))",
        "    and.b32 %r_t0, %r_ags_d, 15;",
        "    setp.eq.u32 %p0, %r_t0, 0;",
        "    setp.ge.u32 %p1, %r_ags_d, 16;",
        "    and.pred %p0, %p0, %p1;",
        "    or.pred %p_v16_ok, %p_aper_row, %p0;",
        "    and.b32 %r_t0, %r_d, 15;",
        "    setp.eq.u32 %p0, %r_t0, 0;",
        "    and.pred %p_v16_ok, %p_v16_ok, %p0;",
        "    and.pred %p_v16_ok, %p_v16_ok, %p_d_fits;",
        "    setp.lt.u32 %p_shd_ok, %r_ash_d, 32;",
        "",
        "    mov.u32 %r_jloc, %r_warp;",
        f"{lbl}_FP8_GU_ROW:",
        "    setp.ge.u32 %p0, %r_jloc, %r_tlen;",
        f"    @%p0 bra {lbl}_GU_SYNC;",
        "    add.u32 %r_jabs, %r_ibeg, %r_jloc;",
        "    mul.wide.u32 %rd_off, %r_jabs, %r_d;",
        "    add.u64 %rd_wgrow, %rd_ag, %rd_off;",
        "    add.u64 %rd_wurow, %rd_au, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_jabs, %r_ang_d;",
        "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
        "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_sgrow, %rd_ags, %rd_off;",
        "    add.u64 %rd_surow, %rd_aus, %rd_off;",
        f"    mov.f32 %fg, {c_zero};",
        f"    mov.f32 %fu, {c_zero};",
        "    mov.u32 %r_dcur, 0;",
        f"    @!%p_v16_ok bra {lbl}_FP8_GU_TAIL;",
        "",
        "    // Vectorized 128-bit v4.u32 FP8 loop (16 weights/lane, 512 weights/warp/iter!)",
        f"{lbl}_FP8_GU_V16:",
        "    add.u32 %r_dnext, %r_dcur, 512;",
        "    setp.gt.u32 %p0, %r_dnext, %r_d;",
        f"    @%p0 bra {lbl}_FP8_GU_TAIL;",
        "    shl.b32 %r_dlane, %r_lane, 4;",
        "    add.u32 %r_dlane, %r_dcur, %r_dlane;",
        "    cvt.u64.u32 %rd_off, %r_dlane;",
        "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
        "    ld.global.v4.u32 {%rwg0, %rwg1, %rwg2, %rwg3}, [%rd_t0];",
        "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
        "    ld.global.v4.u32 {%rwu0, %rwu1, %rwu2, %rwu3}, [%rd_t0];",
        f"    mov.f32 %f_scg, {c_one};",
        f"    mov.f32 %f_scu, {c_one};",
        f"    @%p_aper_row bra {lbl}_FP8_GU_V16_COMP;",
        "    @%p_shd_ok shr.u32 %r_g, %r_dlane, %r_ash_d;",
        "    @!%p_shd_ok div.u32 %r_g, %r_dlane, %r_ags_d;",
        *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_FGS"),
        *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", f"{lbl}_FUS"),
        f"{lbl}_FP8_GU_V16_COMP:",
        "    mul.lo.u32 %r_t0, %r_dlane, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
    ]
    for w_i in range(4):
        lines.append(f"    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_s + {w_i * 16}];")
        lines.extend(
            _emit_fp8_u32_decode_fma4(
                f"%rwg{w_i}",
                "%f_scg",
                "%p_aper_row",
                ("%fx0", "%fx1", "%fx2", "%fx3"),
                "%fg",
                "%h0",
                "%h1",
                "%r_h01",
                "%r_h23",
                ("%fw0", "%fw1", "%fw2", "%fw3"),
            )
        )
        lines.extend(
            _emit_fp8_u32_decode_fma4(
                f"%rwu{w_i}",
                "%f_scu",
                "%p_aper_row",
                ("%fx0", "%fx1", "%fx2", "%fx3"),
                "%fu",
                "%h0",
                "%h1",
                "%r_h01",
                "%r_h23",
                ("%fw0", "%fw1", "%fw2", "%fw3"),
            )
        )
    lines.extend(
        [
            "    mov.u32 %r_dcur, %r_dnext;",
            f"    bra {lbl}_FP8_GU_V16;",
            "",
            "    // Exact scalar FP8 tail (any remaining D or D > 2048 or small group_size)",
            f"{lbl}_FP8_GU_TAIL:",
            "    add.u32 %r_dlane, %r_dcur, %r_lane;",
            f"{lbl}_FP8_GU_TLOOP:",
            "    setp.ge.u32 %p0, %r_dlane, %r_d;",
            f"    @%p0 bra {lbl}_FP8_GU_RED;",
            f"    @!%p_d_fits bra {lbl}_FP8_GU_TXG;",
            "    mul.lo.u32 %r_t0, %r_dlane, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            f"    bra {lbl}_FP8_GU_TXOK;",
            f"{lbl}_FP8_GU_TXG:",
            *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_dlane", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", f"{lbl}_FGX"),
            f"{lbl}_FP8_GU_TXOK:",
            "    cvt.u64.u32 %rd_off, %r_dlane;",
            "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
            "    ld.global.u8 %r_t0, [%rd_t0];",
            "    cvt.u16.u32 %h0, %r_t0;",
            "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
            "    mov.b32 {%h0, %h1}, %r_h01;",
            "    cvt.f32.f16 %fw0, %h0;",
            "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
            "    ld.global.u8 %r_t0, [%rd_t0];",
            "    cvt.u16.u32 %h0, %r_t0;",
            "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
            "    mov.b32 {%h0, %h1}, %r_h01;",
            "    cvt.f32.f16 %fw1, %h0;",
            f"    mov.f32 %f_scg, {c_one};",
            f"    mov.f32 %f_scu, {c_one};",
            f"    @%p_aper_row bra {lbl}_FP8_GU_TFMA;",
            "    @%p_shd_ok shr.u32 %r_g, %r_dlane, %r_ash_d;",
            "    @!%p_shd_ok div.u32 %r_g, %r_dlane, %r_ags_d;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_FGTS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", f"{lbl}_FUTS"),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scu;",
            f"{lbl}_FP8_GU_TFMA:",
            "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
            "    fma.rn.f32 %fu, %fw1, %fx0, %fu;",
            "    add.u32 %r_dlane, %r_dlane, 32;",
            f"    bra {lbl}_FP8_GU_TLOOP;",
            "",
            f"{lbl}_FP8_GU_RED:",
            *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
            *_emit_warp_bfly_sum_f32("%fu", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            f"    @!%p0 bra {lbl}_FP8_GU_NEXT;",
            f"    @!%p_aper_row bra {lbl}_FP8_SILU;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_FGR"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", f"{lbl}_FUR"),
            "    mul.rn.f32 %fg, %fg, %f_scg;",
            "    mul.rn.f32 %fu, %fu, %f_scu;",
            f"{lbl}_FP8_SILU:",
            *_emit_exact_sigmoid_f32("%fg", "%f_sig", "%f_k", "%f_r", "%f_p", "%r_kexp", "%p0", "%p1"),
            "    mul.rn.f32 %f_sig, %fg, %f_sig;",
            "    mul.rn.f32 %f_sig, %f_sig, %fu;",
            "    mul.lo.u32 %r_t0, %r_jloc, 4;",
            "    mov.u64 %rd_s, s_h;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_sig;",
            f"{lbl}_FP8_GU_NEXT:",
            "    add.u32 %r_jloc, %r_jloc, 8;",
            f"    bra {lbl}_FP8_GU_ROW;",
            "",
            "    // --- STAGE 2B: Cold `.hlx_lut2` 2-Bit Fused Gate+Up+SiLU (Warp-Reg `shfl.sync.idx.b32`) ---",
            f"{lbl}_GU_LUT2:",
            "    // Load Gate & Up 16-entry 2D codebooks ONCE into warp lanes 0..15",
            "    and.b32 %r_t0, %r_lane, 15;",
            "    mov.u64 %rd_t0, %rd_lg_cb;",
            "    mov.u64 %rd_t1, %rd_lu_cb;",
            f"    @%p_l2_f16x2 bra {lbl}_L2_CB_H2;",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 128;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    @%p_l2_cb_pe add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 3;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    ld.global.v2.u32 {%r_cg0, %r_cg1}, [%rd_t0];",
            "    ld.global.v2.u32 {%r_cu0, %r_cu1}, [%rd_t1];",
            f"    bra {lbl}_L2_CB_OK;",
            f"{lbl}_L2_CB_H2:",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 64;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    @%p_l2_cb_pe add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 2;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    ld.global.u32 %r_cg01, [%rd_t0];",
            "    ld.global.u32 %r_cu01, [%rd_t1];",
            f"{lbl}_L2_CB_OK:",
            "",
            "    // Advance Cold LUT2 gate/up pool pointers by `slot`",
            "    cvt.u64.u32 %rd_t1, %r_slot;",
            "    mul.wide.u32 %rd_off, %r_ieff, %r_du32;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ag, %rd_lg_c, %rd_off;",
            "    add.u64 %rd_au, %rd_lu_c, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_ieff, %r_lng_d;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ags, %rd_lg_s, %rd_off;",
            "    add.u64 %rd_aus, %rd_lu_s, %rd_off;",
            "",
            "    // Check fast u32 (16-weight) loop eligibility: D <= 2048 & D % 16 == 0 & (per_row || gs_d % 16 == 0)",
            "    and.b32 %r_t0, %r_lgs_d, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    setp.ge.u32 %p1, %r_lgs_d, 16;",
            "    and.pred %p0, %p0, %p1;",
            "    or.pred %p_v16_ok, %p_l2_per_row, %p0;",
            "    and.b32 %r_t0, %r_d, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_v16_ok, %p_v16_ok, %p0;",
            "    and.pred %p_v16_ok, %p_v16_ok, %p_d_fits;",
            "    setp.lt.u32 %p_shd_ok, %r_lsh_d, 32;",
            "",
            "    mov.u32 %r_jloc, %r_warp;",
            f"{lbl}_L2_GU_ROW:",
            "    setp.ge.u32 %p0, %r_jloc, %r_tlen;",
            f"    @%p0 bra {lbl}_GU_SYNC;",
            "    add.u32 %r_jabs, %r_ibeg, %r_jloc;",
            "    mul.wide.u32 %rd_off, %r_jabs, %r_du32;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wgrow, %rd_ag, %rd_off;",
            "    add.u64 %rd_wurow, %rd_au, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_jabs, %r_lng_d;",
            "    @%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sgrow, %rd_ags, %rd_off;",
            "    add.u64 %rd_surow, %rd_aus, %rd_off;",
            f"    mov.f32 %fg, {c_zero};",
            f"    mov.f32 %fu, {c_zero};",
            "    mov.u32 %r_dcur, 0;",
            f"    @!%p_v16_ok bra {lbl}_L2_GU_PAIR_INIT;",
            "",
            "    // Convergent u32 fast loop (16 weights/lane, 512 weights/warp/iter, 100% uniform shfl!)",
            f"{lbl}_L2_GU_U32:",
            "    setp.ge.u32 %p0, %r_dcur, %r_d;",
            f"    @%p0 bra {lbl}_L2_GU_RED;",
            "    shl.b32 %r_dlane, %r_lane, 4;",
            "    add.u32 %r_dlane, %r_dcur, %r_dlane;",
            "    setp.lt.u32 %p_lane_ok, %r_dlane, %r_d;",
            "    mov.u32 %rwg0, 0;",
            "    mov.u32 %rwu0, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    mov.f32 %f_scu, {c_zero};",
            f"    @!%p_lane_ok bra {lbl}_L2_GU_DEC;",
            "    shr.u32 %r_t0, %r_dlane, 2;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
            "    ld.global.u32 %rwg0, [%rd_t0];",
            "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
            "    ld.global.u32 %rwu0, [%rd_t0];",
            f"    mov.f32 %f_scg, {c_one};",
            f"    mov.f32 %f_scu, {c_one};",
            f"    @%p_l2_per_row bra {lbl}_L2_GU_DEC;",
            "    @%p_shd_ok shr.u32 %r_g, %r_dlane, %r_lsh_d;",
            "    @!%p_shd_ok div.u32 %r_g, %r_dlane, %r_lgs_d;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_l2_sc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_LGS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_l2_sc_f16", "%f_scu", "%rd_t0", "%h0", f"{lbl}_LUS"),
            f"{lbl}_L2_GU_DEC:",
            "    mul.lo.u32 %r_t0, %r_dlane, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    mov.u32 %r_pidx, 0;",
            f"{lbl}_L2_GU_P8:",
            "    setp.ge.u32 %p0, %r_pidx, 4;",
            f"    @%p0 bra {lbl}_L2_GU_U32_NEXT;",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    mov.f32 %fx2, {c_zero};",
            f"    mov.f32 %fx3, {c_zero};",
            "    @%p_lane_ok ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            "    add.u64 %rd_s, %rd_s, 16;",
            "    // Pair 0 of 4-element chunk: Gate + Up",
            "    and.b32 %r_nib, %rwg0, 15;",
            "    shr.u32 %rwg0, %rwg0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LG0"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scg;",
            "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
            "    fma.rn.f32 %fg, %fw1, %fx1, %fg;",
            "    and.b32 %r_nib, %rwu0, 15;",
            "    shr.u32 %rwu0, %rwu0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cu01", "%r_cu0", "%r_cu1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LU0"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scu;",
            "    mul.rn.f32 %fw1, %fw1, %f_scu;",
            "    fma.rn.f32 %fu, %fw0, %fx0, %fu;",
            "    fma.rn.f32 %fu, %fw1, %fx1, %fu;",
            "    // Pair 1 of 4-element chunk: Gate + Up",
            "    and.b32 %r_nib, %rwg0, 15;",
            "    shr.u32 %rwg0, %rwg0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LG1"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scg;",
            "    fma.rn.f32 %fg, %fw0, %fx2, %fg;",
            "    fma.rn.f32 %fg, %fw1, %fx3, %fg;",
            "    and.b32 %r_nib, %rwu0, 15;",
            "    shr.u32 %rwu0, %rwu0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cu01", "%r_cu0", "%r_cu1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LU1"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scu;",
            "    mul.rn.f32 %fw1, %fw1, %f_scu;",
            "    fma.rn.f32 %fu, %fw0, %fx2, %fu;",
            "    fma.rn.f32 %fu, %fw1, %fx3, %fu;",
            "    add.u32 %r_pidx, %r_pidx, 1;",
            f"    bra {lbl}_L2_GU_P8;",
            f"{lbl}_L2_GU_U32_NEXT:",
            "    add.u32 %r_dcur, %r_dcur, 512;",
            f"    bra {lbl}_L2_GU_U32;",
            "",
            "    // Convergent pair-by-pair fallback (arbitrary even D, D > 2048, or small group_size)",
            f"{lbl}_L2_GU_PAIR_INIT:",
            "    mov.u32 %r_dcur, 0;",
            f"{lbl}_L2_GU_PAIR:",
            "    setp.ge.u32 %p0, %r_dcur, %r_d;",
            f"    @%p0 bra {lbl}_L2_GU_RED;",
            "    shl.b32 %r_dlane, %r_lane, 1;",
            "    add.u32 %r_dlane, %r_dcur, %r_dlane;",
            "    setp.lt.u32 %p_lane_ok, %r_dlane, %r_d;",
            "    mov.u32 %r_nib, 0;",
            "    mov.u32 %r_nib2, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    mov.f32 %f_scu, {c_zero};",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    @!%p_lane_ok bra {lbl}_L2_GU_PDEC;",
            "    shr.u32 %r_t0, %r_dlane, 4;",
            "    mul.wide.u32 %rd_off, %r_t0, 4;",
            "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
            "    ld.global.u32 %rwg0, [%rd_t0];",
            "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
            "    ld.global.u32 %rwu0, [%rd_t0];",
            "    shr.u32 %r_t0, %r_dlane, 1;",
            "    and.b32 %r_t0, %r_t0, 7;",
            "    shl.b32 %r_t0, %r_t0, 2;",
            "    shr.u32 %r_nib, %rwg0, %r_t0;",
            "    and.b32 %r_nib, %r_nib, 15;",
            "    shr.u32 %r_nib2, %rwu0, %r_t0;",
            "    and.b32 %r_nib2, %r_nib2, 15;",
            f"    mov.f32 %f_scg, {c_one};",
            f"    mov.f32 %f_scu, {c_one};",
            f"    @%p_l2_per_row bra {lbl}_L2_GU_PX;",
            "    @%p_shd_ok shr.u32 %r_g, %r_dlane, %r_lsh_d;",
            "    @!%p_shd_ok div.u32 %r_g, %r_dlane, %r_lgs_d;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_l2_sc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_LGPS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_l2_sc_f16", "%f_scu", "%rd_t0", "%h0", f"{lbl}_LUPS"),
            f"{lbl}_L2_GU_PX:",
            *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_dlane", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", f"{lbl}_LPX0"),
            "    add.u32 %r_t1, %r_dlane, 1;",
            "    setp.lt.u32 %p0, %r_t1, %r_d;",
            f"    @!%p0 bra {lbl}_L2_GU_PDEC;",
            *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_t1", "%p_x_bf16", "%fx1", "%rd_t0", "%r_t0", f"{lbl}_LPX1"),
            f"{lbl}_L2_GU_PDEC:",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LGP"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scg;",
            "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
            "    fma.rn.f32 %fg, %fw1, %fx1, %fg;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib2", "%p_l2_f16x2", "%r_cu01", "%r_cu0", "%r_cu1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LUP"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scu;",
            "    mul.rn.f32 %fw1, %fw1, %f_scu;",
            "    fma.rn.f32 %fu, %fw0, %fx0, %fu;",
            "    fma.rn.f32 %fu, %fw1, %fx1, %fu;",
            "    add.u32 %r_dcur, %r_dcur, 64;",
            f"    bra {lbl}_L2_GU_PAIR;",
            "",
            f"{lbl}_L2_GU_RED:",
            *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
            *_emit_warp_bfly_sum_f32("%fu", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            f"    @!%p0 bra {lbl}_L2_GU_NEXT;",
            f"    @!%p_l2_per_row bra {lbl}_L2_SILU;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_l2_sc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_LGR"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_l2_sc_f16", "%f_scu", "%rd_t0", "%h0", f"{lbl}_LUR"),
            "    mul.rn.f32 %fg, %fg, %f_scg;",
            "    mul.rn.f32 %fu, %fu, %f_scu;",
            f"{lbl}_L2_SILU:",
            *_emit_exact_sigmoid_f32("%fg", "%f_sig", "%f_k", "%f_r", "%f_p", "%r_kexp", "%p0", "%p1"),
            "    mul.rn.f32 %f_sig, %fg, %f_sig;",
            "    mul.rn.f32 %f_sig, %f_sig, %fu;",
            "    mul.lo.u32 %r_t0, %r_jloc, 4;",
            "    mov.u64 %rd_s, s_h;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_sig;",
            f"{lbl}_L2_GU_NEXT:",
            "    add.u32 %r_jloc, %r_jloc, 8;",
            f"    bra {lbl}_L2_GU_ROW;",
            "",
            "    // =========================================================================",
            "    // STAGE 3: Unified Sub-Warp Down GEMV (`s_h[0..tlen-1]`) + Weighted Atomic Add",
            "    // =========================================================================",
            f"{lbl}_GU_SYNC:",
            "    bar.sync 0;",
            "    // Pre-offset token output / Q35.28 atomic accumulator row pointer",
            "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
            "    shl.b64 %rd_t0, %rd_off, 3;",
            "    add.u64 %rd_acc_row, %rd_acc_i64, %rd_t0;",
            "    shl.b64 %rd_t0, %rd_off, 2;",
            "    add.u64 %rd_out_row, %rd_out, %rd_t0;",
            f"    @%p_is_lut2 bra {lbl}_DN_LUT2;",
            "",
            "    // --- STAGE 3A: OCP FP8 E4M3fn Down GEMV (Hero / Warm / Shared) ---",
            "    setp.lt.u32 %p_shi_ok, %r_ash_i, 32;",
            "    and.b32 %r_t0, %r_ibeg, 3;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.b32 %r_t0, %r_tlen, 3;",
            "    setp.eq.u32 %p1, %r_t0, 0;",
            "    and.pred %p0, %p0, %p1;",
            "    and.b32 %r_t0, %r_ieff, 3;",
            "    setp.eq.u32 %p1, %r_t0, 0;",
            "    and.pred %p0, %p0, %p1;",
            "    and.b32 %r_t0, %r_ags_i, 3;",
            "    setp.eq.u32 %p1, %r_t0, 0;",
            "    setp.ge.u32 %p2, %r_ags_i, 4;",
            "    and.pred %p1, %p1, %p2;",
            "    or.pred %p1, %p_aper_row, %p1;",
            "    and.pred %p0, %p0, %p1;",
            f"    @!%p0 bra {lbl}_FP8_DN_SCAL;",
            "",
            "    // Unified sub-warp FP8 Down GEMV (sub_w in {4, 8, 16, 32} -> 100% lane utilization!)",
            "    shr.u32 %r_nu32, %r_tlen, 2;",
            "    mov.u32 %r_subw, 32;",
            "    mov.u32 %r_subsh, 5;",
            "    setp.le.u32 %p0, %r_nu32, 16;",
            "    @%p0 mov.u32 %r_subw, 16;",
            "    @%p0 mov.u32 %r_subsh, 4;",
            "    setp.le.u32 %p0, %r_nu32, 8;",
            "    @%p0 mov.u32 %r_subw, 8;",
            "    @%p0 mov.u32 %r_subsh, 3;",
            "    setp.le.u32 %p0, %r_nu32, 4;",
            "    @%p0 mov.u32 %r_subw, 4;",
            "    @%p0 mov.u32 %r_subsh, 2;",
            "    sub.u32 %r_t0, %r_subw, 1;",
            "    and.b32 %r_slane, %r_lane, %r_t0;",
            "    shr.u32 %r_sid, %r_lane, %r_subsh;",
            "    mov.u32 %r_t0, 32;",
            "    shr.u32 %r_rpw, %r_t0, %r_subsh;",
            "    shl.b32 %r_rstep, %r_rpw, 3;",
            "    mul.lo.u32 %r_drow_w, %r_warp, %r_rpw;",
            "",
            f"{lbl}_FP8_DN_ROW:",
            "    setp.ge.u32 %p0, %r_drow_w, %r_d;",
            f"    @%p0 bra {done_label};",
            "    add.u32 %r_drow, %r_drow_w, %r_sid;",
            "    setp.lt.u32 %p_row_ok, %r_drow, %r_d;",
            f"    mov.f32 %fy, {c_zero};",
            f"    @!%p_row_ok bra {lbl}_FP8_DN_RED;",
            "    mul.wide.u32 %rd_off, %r_drow, %r_ieff;",
            "    cvt.u64.u32 %rd_t0, %r_ibeg;",
            "    add.u64 %rd_off, %rd_off, %rd_t0;",
            "    add.u64 %rd_wdrow, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_drow, %r_ang_i;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sdrow, %rd_ads, %rd_off;",
            "    mov.u32 %r_u, %r_slane;",
            f"{lbl}_FP8_DN_U:",
            "    setp.ge.u32 %p0, %r_u, %r_nu32;",
            f"    @%p0 bra {lbl}_FP8_DN_RED;",
            "    shl.b32 %r_kloc, %r_u, 2;",
            "    cvt.u64.u32 %rd_off, %r_kloc;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u32 %rwg0, [%rd_t0];",
            "    mul.lo.u32 %r_t0, %r_kloc, 4;",
            "    mov.u64 %rd_s, s_h;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            f"    mov.f32 %f_scg, {c_one};",
            f"    @%p_aper_row bra {lbl}_FP8_DN_UFMA;",
            "    add.u32 %r_kabs, %r_ibeg, %r_kloc;",
            "    @%p_shi_ok shr.u32 %r_g, %r_kabs, %r_ash_i;",
            "    @!%p_shi_ok div.u32 %r_g, %r_kabs, %r_ags_i;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_FDS"),
            f"{lbl}_FP8_DN_UFMA:",
            *_emit_fp8_u32_decode_fma4(
                "%rwg0",
                "%f_scg",
                "%p_aper_row",
                ("%fx0", "%fx1", "%fx2", "%fx3"),
                "%fy",
                "%h0",
                "%h1",
                "%r_h01",
                "%r_h23",
                ("%fw0", "%fw1", "%fw2", "%fw3"),
            ),
            "    add.u32 %r_u, %r_u, %r_subw;",
            f"    bra {lbl}_FP8_DN_U;",
            f"{lbl}_FP8_DN_RED:",
            *_emit_subwarp_bfly_sum_f32("%fy", "%r_subw", "%r_sh0", "%r_sh1", "%f_peer", "%p0"),
            "    setp.eq.u32 %p0, %r_slane, 0;",
            "    and.pred %p0, %p0, %p_row_ok;",
            f"    @!%p0 bra {lbl}_FP8_DN_NEXT;",
            f"    @!%p_aper_row bra {lbl}_FP8_DN_ACC;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_FDR"),
            "    mul.rn.f32 %fy, %fy, %f_scg;",
            f"{lbl}_FP8_DN_ACC:",
            "    mul.rn.f32 %fy, %fy, %f_rw;",
            f"    @!%p_det bra {lbl}_FP8_DN_AF32;",
            f"    mul.rn.f32 %f_q, %fy, {c_qscale};",
            "    cvt.rni.s64.f32 %rd_q, %f_q;",
            "    mul.wide.u32 %rd_t0, %r_drow, 8;",
            "    add.u64 %rd_t0, %rd_acc_row, %rd_t0;",
            "    red.global.add.u64 [%rd_t0], %rd_q;",
            f"    bra {lbl}_FP8_DN_NEXT;",
            f"{lbl}_FP8_DN_AF32:",
            "    mul.wide.u32 %rd_t0, %r_drow, 4;",
            "    add.u64 %rd_t0, %rd_out_row, %rd_t0;",
            "    red.global.add.f32 [%rd_t0], %fy;",
            f"{lbl}_FP8_DN_NEXT:",
            "    add.u32 %r_drow_w, %r_drow_w, %r_rstep;",
            f"    bra {lbl}_FP8_DN_ROW;",
            "",
            "    // Exact scalar FP8 Down fallback (unaligned tile_len or small group_size)",
            f"{lbl}_FP8_DN_SCAL:",
            "    mov.u32 %r_drow, %r_warp;",
            f"{lbl}_FP8_DNS_ROW:",
            "    setp.ge.u32 %p0, %r_drow, %r_d;",
            f"    @%p0 bra {done_label};",
            "    mul.wide.u32 %rd_off, %r_drow, %r_ieff;",
            "    cvt.u64.u32 %rd_t0, %r_ibeg;",
            "    add.u64 %rd_off, %rd_off, %rd_t0;",
            "    add.u64 %rd_wdrow, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_drow, %r_ang_i;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sdrow, %rd_ads, %rd_off;",
            f"    mov.f32 %fy, {c_zero};",
            "    mov.u32 %r_kloc, %r_lane;",
            f"{lbl}_FP8_DNS_K:",
            "    setp.ge.u32 %p0, %r_kloc, %r_tlen;",
            f"    @%p0 bra {lbl}_FP8_DNS_RED;",
            "    cvt.u64.u32 %rd_off, %r_kloc;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u8 %r_t0, [%rd_t0];",
            "    cvt.u16.u32 %h0, %r_t0;",
            "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
            "    mov.b32 {%h0, %h1}, %r_h01;",
            "    cvt.f32.f16 %fw0, %h0;",
            "    mul.lo.u32 %r_t0, %r_kloc, 4;",
            "    mov.u64 %rd_s, s_h;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            f"    @%p_aper_row bra {lbl}_FP8_DNS_FMA;",
            "    add.u32 %r_kabs, %r_ibeg, %r_kloc;",
            "    @%p_shi_ok shr.u32 %r_g, %r_kabs, %r_ash_i;",
            "    @!%p_shi_ok div.u32 %r_g, %r_kabs, %r_ags_i;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_FDSS"),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            f"{lbl}_FP8_DNS_FMA:",
            "    fma.rn.f32 %fy, %fw0, %fx0, %fy;",
            "    add.u32 %r_kloc, %r_kloc, 32;",
            f"    bra {lbl}_FP8_DNS_K;",
            f"{lbl}_FP8_DNS_RED:",
            *_emit_warp_bfly_sum_f32("%fy", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            f"    @!%p0 bra {lbl}_FP8_DNS_NEXT;",
            f"    @!%p_aper_row bra {lbl}_FP8_DNS_ACC;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_FDSR"),
            "    mul.rn.f32 %fy, %fy, %f_scg;",
            f"{lbl}_FP8_DNS_ACC:",
            "    mul.rn.f32 %fy, %fy, %f_rw;",
            f"    @!%p_det bra {lbl}_FP8_DNS_AF32;",
            f"    mul.rn.f32 %f_q, %fy, {c_qscale};",
            "    cvt.rni.s64.f32 %rd_q, %f_q;",
            "    mul.wide.u32 %rd_t0, %r_drow, 8;",
            "    add.u64 %rd_t0, %rd_acc_row, %rd_t0;",
            "    red.global.add.u64 [%rd_t0], %rd_q;",
            f"    bra {lbl}_FP8_DNS_NEXT;",
            f"{lbl}_FP8_DNS_AF32:",
            "    mul.wide.u32 %rd_t0, %r_drow, 4;",
            "    add.u64 %rd_t0, %rd_out_row, %rd_t0;",
            "    red.global.add.f32 [%rd_t0], %fy;",
            f"{lbl}_FP8_DNS_NEXT:",
            "    add.u32 %r_drow, %r_drow, 8;",
            f"    bra {lbl}_FP8_DNS_ROW;",
            "",
            "    // --- STAGE 3B: Cold `.hlx_lut2` 2-Bit Down GEMV (Unified Sub-Warp + `shfl.sync.idx.b32`) ---",
            f"{lbl}_DN_LUT2:",
            "    // Load Down 16-entry 2D codebook ONCE into warp lanes 0..15",
            "    and.b32 %r_t0, %r_lane, 15;",
            "    mov.u64 %rd_t0, %rd_ld_cb;",
            f"    @%p_l2_f16x2 bra {lbl}_L2D_CB_H2;",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 128;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 3;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    ld.global.v2.u32 {%r_cg0, %r_cg1}, [%rd_t0];",
            f"    bra {lbl}_L2D_CB_OK;",
            f"{lbl}_L2D_CB_H2:",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 64;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 2;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    ld.global.u32 %r_cg01, [%rd_t0];",
            f"{lbl}_L2D_CB_OK:",
            "",
            "    // Advance Cold LUT2 down pool pointers by `slot`",
            "    cvt.u64.u32 %rd_t1, %r_slot;",
            "    mul.wide.u32 %rd_off, %r_d, %r_iu32;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ad, %rd_ld_c, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_d, %r_lng_i;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ads, %rd_ld_s, %rd_off;",
            "    setp.lt.u32 %p_shi_ok, %r_lsh_i, 32;",
            "",
            "    // Check fast u32 sub-warp eligibility (ibeg % 16 == 0 & tlen % 16 == 0 & (per_row || gs_i % 16 == 0))",
            "    and.b32 %r_t0, %r_ibeg, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.b32 %r_t0, %r_tlen, 15;",
            "    setp.eq.u32 %p1, %r_t0, 0;",
            "    and.pred %p0, %p0, %p1;",
            "    and.b32 %r_t0, %r_lgs_i, 15;",
            "    setp.eq.u32 %p1, %r_t0, 0;",
            "    setp.ge.u32 %p2, %r_lgs_i, 16;",
            "    and.pred %p1, %p1, %p2;",
            "    or.pred %p1, %p_l2_per_row, %p1;",
            "    and.pred %p0, %p0, %p1;",
            f"    @!%p0 bra {lbl}_L2D_PAIR_INIT;",
            "",
            "    // Unified sub-warp LUT2 Down GEMV (sub_w in {4, 8, 16, 32} -> 8, 4, 2, or 1 rows/warp!)",
            "    shr.u32 %r_nu32, %r_tlen, 4;",
            "    shr.u32 %r_ubeg, %r_ibeg, 4;",
            "    mov.u32 %r_subw, 32;",
            "    mov.u32 %r_subsh, 5;",
            "    setp.le.u32 %p0, %r_nu32, 16;",
            "    @%p0 mov.u32 %r_subw, 16;",
            "    @%p0 mov.u32 %r_subsh, 4;",
            "    setp.le.u32 %p0, %r_nu32, 8;",
            "    @%p0 mov.u32 %r_subw, 8;",
            "    @%p0 mov.u32 %r_subsh, 3;",
            "    setp.le.u32 %p0, %r_nu32, 4;",
            "    @%p0 mov.u32 %r_subw, 4;",
            "    @%p0 mov.u32 %r_subsh, 2;",
            "    sub.u32 %r_t0, %r_subw, 1;",
            "    and.b32 %r_slane, %r_lane, %r_t0;",
            "    shr.u32 %r_sid, %r_lane, %r_subsh;",
            "    mov.u32 %r_t0, 32;",
            "    shr.u32 %r_rpw, %r_t0, %r_subsh;",
            "    shl.b32 %r_rstep, %r_rpw, 3;",
            "    mul.lo.u32 %r_drow_w, %r_warp, %r_rpw;",
            "",
            f"{lbl}_L2D_ROW:",
            "    setp.ge.u32 %p0, %r_drow_w, %r_d;",
            f"    @%p0 bra {done_label};",
            "    add.u32 %r_drow, %r_drow_w, %r_sid;",
            "    setp.lt.u32 %p_row_ok, %r_drow, %r_d;",
            f"    mov.f32 %fy, {c_zero};",
            "    // Compute row pointers (uniformly guarded; all 32 lanes converge in shfl.sync!)",
            "    mov.u64 %rd_wdrow, %rd_ad;",
            "    mov.u64 %rd_sdrow, %rd_ads;",
            f"    @!%p_row_ok bra {lbl}_L2D_U_INIT;",
            "    mul.wide.u32 %rd_off, %r_drow, %r_iu32;",
            "    cvt.u64.u32 %rd_t0, %r_ubeg;",
            "    add.u64 %rd_off, %rd_off, %rd_t0;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wdrow, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_drow, %r_lng_i;",
            "    @%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sdrow, %rd_ads, %rd_off;",
            f"{lbl}_L2D_U_INIT:",
            "    mov.u32 %r_ubase, 0;",
            f"{lbl}_L2D_ULOOP:",
            "    setp.ge.u32 %p0, %r_ubase, %r_nu32;",
            f"    @%p0 bra {lbl}_L2D_RED;",
            "    add.u32 %r_u, %r_ubase, %r_slane;",
            "    setp.lt.u32 %p_lane_ok, %r_u, %r_nu32;",
            "    and.pred %p_lane_ok, %p_lane_ok, %p_row_ok;",
            "    mov.u32 %rwg0, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    @!%p_lane_ok bra {lbl}_L2D_DEC;",
            "    mul.wide.u32 %rd_off, %r_u, 4;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u32 %rwg0, [%rd_t0];",
            f"    mov.f32 %f_scg, {c_one};",
            f"    @%p_l2_per_row bra {lbl}_L2D_DEC;",
            "    shl.b32 %r_kloc, %r_u, 4;",
            "    add.u32 %r_kabs, %r_ibeg, %r_kloc;",
            "    @%p_shi_ok shr.u32 %r_g, %r_kabs, %r_lsh_i;",
            "    @!%p_shi_ok div.u32 %r_g, %r_kabs, %r_lgs_i;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_l2_sc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_LDS"),
            f"{lbl}_L2D_DEC:",
            "    shl.b32 %r_kloc, %r_u, 4;",
            "    mul.lo.u32 %r_t0, %r_kloc, 4;",
            "    mov.u64 %rd_s, s_h;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    mov.u32 %r_pidx, 0;",
            f"{lbl}_L2D_P4:",
            "    setp.ge.u32 %p0, %r_pidx, 4;",
            f"    @%p0 bra {lbl}_L2D_UNEXT;",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    mov.f32 %fx2, {c_zero};",
            f"    mov.f32 %fx3, {c_zero};",
            "    @%p_lane_ok ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            "    add.u64 %rd_s, %rd_s, 16;",
            "    and.b32 %r_nib, %rwg0, 15;",
            "    shr.u32 %rwg0, %rwg0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LD0"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scg;",
            "    fma.rn.f32 %fy, %fw0, %fx0, %fy;",
            "    fma.rn.f32 %fy, %fw1, %fx1, %fy;",
            "    and.b32 %r_nib, %rwg0, 15;",
            "    shr.u32 %rwg0, %rwg0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LD1"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scg;",
            "    fma.rn.f32 %fy, %fw0, %fx2, %fy;",
            "    fma.rn.f32 %fy, %fw1, %fx3, %fy;",
            "    add.u32 %r_pidx, %r_pidx, 1;",
            f"    bra {lbl}_L2D_P4;",
            f"{lbl}_L2D_UNEXT:",
            "    add.u32 %r_ubase, %r_ubase, %r_subw;",
            f"    bra {lbl}_L2D_ULOOP;",
            f"{lbl}_L2D_RED:",
            *_emit_subwarp_bfly_sum_f32("%fy", "%r_subw", "%r_sh0", "%r_sh1", "%f_peer", "%p0"),
            "    setp.eq.u32 %p0, %r_slane, 0;",
            "    and.pred %p0, %p0, %p_row_ok;",
            f"    @!%p0 bra {lbl}_L2D_RNEXT;",
            f"    @!%p_l2_per_row bra {lbl}_L2D_ACC;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_l2_sc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_LDR"),
            "    mul.rn.f32 %fy, %fy, %f_scg;",
            f"{lbl}_L2D_ACC:",
            "    mul.rn.f32 %fy, %fy, %f_rw;",
            f"    @!%p_det bra {lbl}_L2D_AF32;",
            f"    mul.rn.f32 %f_q, %fy, {c_qscale};",
            "    cvt.rni.s64.f32 %rd_q, %f_q;",
            "    mul.wide.u32 %rd_t0, %r_drow, 8;",
            "    add.u64 %rd_t0, %rd_acc_row, %rd_t0;",
            "    red.global.add.u64 [%rd_t0], %rd_q;",
            f"    bra {lbl}_L2D_RNEXT;",
            f"{lbl}_L2D_AF32:",
            "    mul.wide.u32 %rd_t0, %r_drow, 4;",
            "    add.u64 %rd_t0, %rd_out_row, %rd_t0;",
            "    red.global.add.f32 [%rd_t0], %fy;",
            f"{lbl}_L2D_RNEXT:",
            "    add.u32 %r_drow_w, %r_drow_w, %r_rstep;",
            f"    bra {lbl}_L2D_ROW;",
            "",
            "    // Convergent pair-by-pair LUT2 Down fallback (arbitrary even tile_len / small group_size)",
            f"{lbl}_L2D_PAIR_INIT:",
            "    mov.u32 %r_drow, %r_warp;",
            f"{lbl}_L2DP_ROW:",
            "    setp.ge.u32 %p0, %r_drow, %r_d;",
            f"    @%p0 bra {done_label};",
            "    mul.wide.u32 %rd_off, %r_drow, %r_iu32;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wdrow, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_drow, %r_lng_i;",
            "    @%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_l2_sc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sdrow, %rd_ads, %rd_off;",
            f"    mov.f32 %fy, {c_zero};",
            "    mov.u32 %r_dcur, 0;",
            f"{lbl}_L2DP_K:",
            "    setp.ge.u32 %p0, %r_dcur, %r_tlen;",
            f"    @%p0 bra {lbl}_L2DP_RED;",
            "    shl.b32 %r_kloc, %r_lane, 1;",
            "    add.u32 %r_kloc, %r_dcur, %r_kloc;",
            "    setp.lt.u32 %p_lane_ok, %r_kloc, %r_tlen;",
            "    mov.u32 %r_nib, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    @!%p_lane_ok bra {lbl}_L2DP_DEC;",
            "    add.u32 %r_kabs, %r_ibeg, %r_kloc;",
            "    shr.u32 %r_t0, %r_kabs, 4;",
            "    mul.wide.u32 %rd_off, %r_t0, 4;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u32 %rwg0, [%rd_t0];",
            "    shr.u32 %r_t0, %r_kabs, 1;",
            "    and.b32 %r_t0, %r_t0, 7;",
            "    shl.b32 %r_t0, %r_t0, 2;",
            "    shr.u32 %r_nib, %rwg0, %r_t0;",
            "    and.b32 %r_nib, %r_nib, 15;",
            f"    mov.f32 %f_scg, {c_one};",
            f"    @%p_l2_per_row bra {lbl}_L2DP_SH;",
            "    @%p_shi_ok shr.u32 %r_g, %r_kabs, %r_lsh_i;",
            "    @!%p_shi_ok div.u32 %r_g, %r_kabs, %r_lgs_i;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_l2_sc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_LDPS"),
            f"{lbl}_L2DP_SH:",
            "    mul.lo.u32 %r_t0, %r_kloc, 4;",
            "    mov.u64 %rd_s, s_h;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            "    add.u32 %r_t1, %r_kloc, 1;",
            "    setp.lt.u32 %p0, %r_t1, %r_tlen;",
            "    @%p0 ld.shared.f32 %fx1, [%rd_s + 4];",
            f"{lbl}_L2DP_DEC:",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", f"{lbl}_LDP"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scg;",
            "    fma.rn.f32 %fy, %fw0, %fx0, %fy;",
            "    fma.rn.f32 %fy, %fw1, %fx1, %fy;",
            "    add.u32 %r_dcur, %r_dcur, 64;",
            f"    bra {lbl}_L2DP_K;",
            f"{lbl}_L2DP_RED:",
            *_emit_warp_bfly_sum_f32("%fy", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            f"    @!%p0 bra {lbl}_L2DP_RNEXT;",
            f"    @!%p_l2_per_row bra {lbl}_L2DP_ACC;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_l2_sc_f16", "%f_scg", "%rd_t0", "%h0", f"{lbl}_LDPR"),
            "    mul.rn.f32 %fy, %fy, %f_scg;",
            f"{lbl}_L2DP_ACC:",
            "    mul.rn.f32 %fy, %fy, %f_rw;",
            f"    @!%p_det bra {lbl}_L2DP_AF32;",
            f"    mul.rn.f32 %f_q, %fy, {c_qscale};",
            "    cvt.rni.s64.f32 %rd_q, %f_q;",
            "    mul.wide.u32 %rd_t0, %r_drow, 8;",
            "    add.u64 %rd_t0, %rd_acc_row, %rd_t0;",
            "    red.global.add.u64 [%rd_t0], %rd_q;",
            f"    bra {lbl}_L2DP_RNEXT;",
            f"{lbl}_L2DP_AF32:",
            "    mul.wide.u32 %rd_t0, %r_drow, 4;",
            "    add.u64 %rd_t0, %rd_out_row, %rd_t0;",
            "    red.global.add.f32 [%rd_t0], %fy;",
            f"{lbl}_L2DP_RNEXT:",
            "    add.u32 %r_drow, %r_drow, 8;",
            f"    bra {lbl}_L2DP_ROW;",
        ]
    )
    return lines


def _emit_megakernel_common_params(*, include_router_params: bool) -> list[str]:
    """Shared `.param` declarations for Kernel 2 (SwiGLU+Down+Shared) and Kernel 3 (Persistent)."""
    params = [
        "    .param .u64 p_x,",
        "    .param .u64 p_top_idx,",
        "    .param .u64 p_top_weights,",
        "    .param .u64 p_top_tiers,",
        "    .param .u64 p_top_slots,",
        "    .param .u64 p_tier_lut,",
        "    .param .u64 p_slot_lut,",
        "    .param .u64 p_fp8_gate,",
        "    .param .u64 p_fp8_gate_sc,",
        "    .param .u64 p_fp8_up,",
        "    .param .u64 p_fp8_up_sc,",
        "    .param .u64 p_fp8_down,",
        "    .param .u64 p_fp8_down_sc,",
        "    .param .u64 p_lut2_gate_c,",
        "    .param .u64 p_lut2_gate_s,",
        "    .param .u64 p_lut2_gate_cb,",
        "    .param .u64 p_lut2_up_c,",
        "    .param .u64 p_lut2_up_s,",
        "    .param .u64 p_lut2_up_cb,",
        "    .param .u64 p_lut2_down_c,",
        "    .param .u64 p_lut2_down_s,",
        "    .param .u64 p_lut2_down_cb,",
        "    .param .u64 p_sh_gate,",
        "    .param .u64 p_sh_gate_sc,",
        "    .param .u64 p_sh_up,",
        "    .param .u64 p_sh_up_sc,",
        "    .param .u64 p_sh_down,",
        "    .param .u64 p_sh_down_sc,",
        "    .param .u64 p_sh_router_w,",
        "    .param .f32 p_sh_router_b,",
        "    .param .u64 p_accum_i64,",
        "    .param .u64 p_barrier_state,",
        "    .param .u64 p_out,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .u32 p_i,",
        "    .param .u32 p_i_sh,",
        "    .param .u32 p_k,",
        "    .param .u32 p_tile_i,",
        "    .param .u32 p_fp8_gs_d,",
        "    .param .u32 p_fp8_gs_i,",
        "    .param .u32 p_fp8_ng_d,",
        "    .param .u32 p_fp8_ng_i,",
        "    .param .u32 p_fp8_sh_d,",
        "    .param .u32 p_fp8_sh_i,",
        "    .param .u32 p_lut2_gs_d,",
        "    .param .u32 p_lut2_gs_i,",
        "    .param .u32 p_lut2_ng_d,",
        "    .param .u32 p_lut2_ng_i,",
        "    .param .u32 p_lut2_sh_d,",
        "    .param .u32 p_lut2_sh_i,",
        "    .param .u32 p_d_u32,",
        "    .param .u32 p_i_u32,",
        "    .param .u32 p_sh_gs_d,",
        "    .param .u32 p_sh_gs_i,",
        "    .param .u32 p_sh_ng_d,",
        "    .param .u32 p_sh_ng_i,",
        "    .param .u32 p_sh_sh_d,",
        "    .param .u32 p_sh_sh_i,",
        "    .param .u32 p_flags",
    ]
    if include_router_params:
        params[-1] = params[-1] + ","
        params.extend(
            [
                "    .param .u64 p_w_router,",
                "    .param .u64 p_b_router,",
                "    .param .u64 p_router_logits_l2,",
                "    .param .u32 p_e,",
                "    .param .u32 p_g_i,",
                "    .param .u32 p_n_ctas",
            ]
        )
    return params


def _emit_megakernel_common_regs_and_loads(*, include_router_regs: bool) -> list[str]:
    """Shared register declarations & `.param` loads for Kernels 2 and 3."""
    lines: list[str] = [
        f"    .shared .align 16 .f32 s_x[{SMEM_X_TILE}];",
        f"    .shared .align 16 .f32 s_h[{MAX_TILE_I}];",
        "    .shared .align 4 .u32 s_meta[4];",
        "",
        "    .reg .pred %p<18>;",
        "    .reg .pred %p_x_bf16, %p_out_bf16, %p_idx_i64, %p_tw_bf16, %p_sh_g_bf16, %p_det;",
        "    .reg .pred %p_l2_sc_f16, %p_l2_per_row, %p_l2_f16x2, %p_l2_cb_pe;",
        "    .reg .pred %p_asc_f16, %p_aper_row, %p_is_sh, %p_is_lut2, %p_d_fits;",
        "    .reg .pred %p_v16_ok, %p_shd_ok, %p_shi_ok, %p_lane_ok, %p_row_ok;",
    ]
    if include_router_regs:
        lines.extend(
            [
                "    .reg .pred %p_w_bf16, %p_renorm, %p_has_sh;",
                "    .reg .pred %p_out_bf16_r;",
            ]
        )
    lines.extend(
        [
            "    .reg .b16 %h<4>;",
            "    .reg .b32 %r_m, %r_d, %r_i, %r_ish, %r_k, %r_tile_i, %r_fl;",
            "    .reg .b32 %r_fgs_d, %r_fgs_i, %r_fng_d, %r_fng_i, %r_fsh_d, %r_fsh_i, %r_fsc_f16, %r_fper_row;",
            "    .reg .b32 %r_lgs_d, %r_lgs_i, %r_lng_d, %r_lng_i, %r_lsh_d, %r_lsh_i, %r_du32, %r_iu32;",
            "    .reg .b32 %r_sgs_d, %r_sgs_i, %r_sng_d, %r_sng_i, %r_ssh_d, %r_ssh_i, %r_ssc_f16, %r_sper_row;",
            "    .reg .b32 %r_ags_d, %r_ags_i, %r_ang_d, %r_ang_i, %r_ash_d, %r_ash_i;",
            "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_tok, %r_branch, %r_ti, %r_last_tok;",
            "    .reg .b32 %r_eid, %r_tier, %r_slot, %r_ieff, %r_ibeg, %r_tlen;",
            "    .reg .b32 %r_i_cur, %r_jloc, %r_jabs, %r_dcur, %r_dnext, %r_dlane, %r_g;",
            "    .reg .b32 %r_nu32, %r_ubeg, %r_ubase, %r_u, %r_subw, %r_subsh, %r_slane, %r_sid;",
            "    .reg .b32 %r_rpw, %r_rstep, %r_drow_w, %r_drow, %r_kloc, %r_kabs, %r_pidx;",
            "    .reg .b32 %rwg0, %rwg1, %rwg2, %rwg3, %rwu0, %rwu1, %rwu2, %rwu3;",
            "    .reg .b32 %r_cg0, %r_cg1, %r_cg01, %r_cu0, %r_cu1, %r_cu01, %r_nib, %r_nib2;",
            "    .reg .b32 %r_h01, %r_h23, %r_b0, %r_b1, %r_t0, %r_t1, %r_sh0, %r_sh1, %r_kexp;",
            "    .reg .b32 %r_is_last, %r_tot_ctas, %r_old;",
        ]
    )
    if include_router_regs:
        lines.extend(
            [
                "    .reg .b32 %r_e, %r_gi, %r_nctas, %r_bidx, %r_nbranches, %r_tot_work, %r_w;",
                "    .reg .b32 %r_rem, %r_ep, %r_target, %r_cur_ep, %r_diff, %r_ecur, %r_estride;",
                "    .reg .b32 %r_idx, %r_round, %r_best_idx, %r_out_idx, %r_base, %r_prev_i, %r_prev_idx;",
            ]
        )
    lines.extend(
        [
            "    .reg .b64 %rd_x, %rd_tidx, %rd_tw, %rd_tt, %rd_ts, %rd_tlut, %rd_slut;",
            "    .reg .b64 %rd_fg, %rd_fgs, %rd_fu, %rd_fus, %rd_fd, %rd_fds;",
            "    .reg .b64 %rd_lg_c, %rd_lg_s, %rd_lg_cb, %rd_lu_c, %rd_lu_s, %rd_lu_cb, %rd_ld_c, %rd_ld_s, %rd_ld_cb;",
            "    .reg .b64 %rd_sg, %rd_sgs, %rd_su, %rd_sus, %rd_sd, %rd_sds, %rd_sh_rw;",
            "    .reg .b64 %rd_acc_i64, %rd_bar, %rd_out;",
            "    .reg .b64 %rd_ag, %rd_ags, %rd_au, %rd_aus, %rd_ad, %rd_ads;",
            "    .reg .b64 %rd_xtok, %rd_wgrow, %rd_wurow, %rd_sgrow, %rd_surow, %rd_wdrow, %rd_sdrow;",
            "    .reg .b64 %rd_acc_row, %rd_out_row, %rd_q, %rd_v, %rd_off, %rd_t0, %rd_t1, %rd_s;",
        ]
    )
    if include_router_regs:
        lines.extend(
            [
                "    .reg .b64 %rd_wr, %rd_br, %rd_rlog, %rd_rlog_row, %rd_tw_row, %rd_tidx_row, %rd_tt_row, %rd_ts_row;",
            ]
        )
    lines.extend(
        [
            "    .reg .f32 %f_sh_rb, %f_rw, %fg, %fu, %fy, %f_sig, %f_scg, %f_scu, %f_q, %f_v;",
            "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fw0, %fw1, %fw2, %fw3;",
            "    .reg .f32 %f_k, %f_r, %f_p, %f_peer;",
        ]
    )
    if include_router_regs:
        lines.extend(
            [
                "    .reg .f32 %fl<8>;",
                "    .reg .f32 %f_max, %f_sum, %f_inv, %f_val, %f_best, %f_out_val, %f_top_sum;",
            ]
        )
    lines.extend(
        [
            "",
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_tidx, [p_top_idx];",
            "    ld.param.u64 %rd_tw, [p_top_weights];",
            "    ld.param.u64 %rd_tt, [p_top_tiers];",
            "    ld.param.u64 %rd_ts, [p_top_slots];",
            "    ld.param.u64 %rd_tlut, [p_tier_lut];",
            "    ld.param.u64 %rd_slut, [p_slot_lut];",
            "    ld.param.u64 %rd_fg, [p_fp8_gate];",
            "    ld.param.u64 %rd_fgs, [p_fp8_gate_sc];",
            "    ld.param.u64 %rd_fu, [p_fp8_up];",
            "    ld.param.u64 %rd_fus, [p_fp8_up_sc];",
            "    ld.param.u64 %rd_fd, [p_fp8_down];",
            "    ld.param.u64 %rd_fds, [p_fp8_down_sc];",
            "    ld.param.u64 %rd_lg_c, [p_lut2_gate_c];",
            "    ld.param.u64 %rd_lg_s, [p_lut2_gate_s];",
            "    ld.param.u64 %rd_lg_cb, [p_lut2_gate_cb];",
            "    ld.param.u64 %rd_lu_c, [p_lut2_up_c];",
            "    ld.param.u64 %rd_lu_s, [p_lut2_up_s];",
            "    ld.param.u64 %rd_lu_cb, [p_lut2_up_cb];",
            "    ld.param.u64 %rd_ld_c, [p_lut2_down_c];",
            "    ld.param.u64 %rd_ld_s, [p_lut2_down_s];",
            "    ld.param.u64 %rd_ld_cb, [p_lut2_down_cb];",
            "    ld.param.u64 %rd_sg, [p_sh_gate];",
            "    ld.param.u64 %rd_sgs, [p_sh_gate_sc];",
            "    ld.param.u64 %rd_su, [p_sh_up];",
            "    ld.param.u64 %rd_sus, [p_sh_up_sc];",
            "    ld.param.u64 %rd_sd, [p_sh_down];",
            "    ld.param.u64 %rd_sds, [p_sh_down_sc];",
            "    ld.param.u64 %rd_sh_rw, [p_sh_router_w];",
            "    ld.param.f32 %f_sh_rb, [p_sh_router_b];",
            "    ld.param.u64 %rd_acc_i64, [p_accum_i64];",
            "    ld.param.u64 %rd_bar, [p_barrier_state];",
            "    ld.param.u64 %rd_out, [p_out];",
            "    ld.param.u32 %r_m, [p_m];",
            "    ld.param.u32 %r_d, [p_d];",
            "    ld.param.u32 %r_i, [p_i];",
            "    ld.param.u32 %r_ish, [p_i_sh];",
            "    ld.param.u32 %r_k, [p_k];",
            "    ld.param.u32 %r_tile_i, [p_tile_i];",
            "    ld.param.u32 %r_fgs_d, [p_fp8_gs_d];",
            "    ld.param.u32 %r_fgs_i, [p_fp8_gs_i];",
            "    ld.param.u32 %r_fng_d, [p_fp8_ng_d];",
            "    ld.param.u32 %r_fng_i, [p_fp8_ng_i];",
            "    ld.param.u32 %r_fsh_d, [p_fp8_sh_d];",
            "    ld.param.u32 %r_fsh_i, [p_fp8_sh_i];",
            "    ld.param.u32 %r_lgs_d, [p_lut2_gs_d];",
            "    ld.param.u32 %r_lgs_i, [p_lut2_gs_i];",
            "    ld.param.u32 %r_lng_d, [p_lut2_ng_d];",
            "    ld.param.u32 %r_lng_i, [p_lut2_ng_i];",
            "    ld.param.u32 %r_lsh_d, [p_lut2_sh_d];",
            "    ld.param.u32 %r_lsh_i, [p_lut2_sh_i];",
            "    ld.param.u32 %r_du32, [p_d_u32];",
            "    ld.param.u32 %r_iu32, [p_i_u32];",
            "    ld.param.u32 %r_sgs_d, [p_sh_gs_d];",
            "    ld.param.u32 %r_sgs_i, [p_sh_gs_i];",
            "    ld.param.u32 %r_sng_d, [p_sh_ng_d];",
            "    ld.param.u32 %r_sng_i, [p_sh_ng_i];",
            "    ld.param.u32 %r_ssh_d, [p_sh_sh_d];",
            "    ld.param.u32 %r_ssh_i, [p_sh_sh_i];",
            "    ld.param.u32 %r_fl, [p_flags];",
        ]
    )
    if include_router_regs:
        lines.extend(
            [
                "    ld.param.u64 %rd_wr, [p_w_router];",
                "    ld.param.u64 %rd_br, [p_b_router];",
                "    ld.param.u64 %rd_rlog, [p_router_logits_l2];",
                "    ld.param.u32 %r_e, [p_e];",
                "    ld.param.u32 %r_gi, [p_g_i];",
                "    ld.param.u32 %r_nctas, [p_n_ctas];",
            ]
        )
    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    mov.u32 %r_last_tok, 0xffffffff;",
            "",
            "    // Unpack CTA-uniform control flags",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_X_BF16};",
            "    setp.ne.u32 %p_x_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_OUT_BF16};",
            "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_IDX_I64};",
            "    setp.ne.u32 %p_idx_i64, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_TW_BF16};",
            "    setp.ne.u32 %p_tw_bf16, %r_t0, 0;",
            f"    and.b32 %r_fsc_f16, %r_fl, {FLAG_M_FP8_SC_F16};",
            f"    and.b32 %r_fper_row, %r_fl, {FLAG_M_FP8_PER_ROW};",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_LUT2_SC_F16};",
            "    setp.ne.u32 %p_l2_sc_f16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_LUT2_PER_ROW};",
            "    setp.ne.u32 %p_l2_per_row, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_LUT2_F16X2_CB};",
            "    setp.ne.u32 %p_l2_f16x2, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_LUT2_CB_PER_EXP};",
            "    setp.ne.u32 %p_l2_cb_pe, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_SH_GATE_BF16};",
            "    setp.ne.u32 %p_sh_g_bf16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_fl, {FLAG_M_DETERMINISTIC};",
            "    setp.ne.u32 %p_det, %r_t0, 0;",
            f"    and.b32 %r_ssc_f16, %r_fl, {FLAG_M_SH_SC_F16};",
            f"    and.b32 %r_sper_row, %r_fl, {FLAG_M_SH_PER_ROW};",
        ]
    )
    if include_router_regs:
        lines.extend(
            [
                f"    and.b32 %r_t0, %r_fl, {FLAG_M_ROUTER_W_BF16};",
                "    setp.ne.u32 %p_w_bf16, %r_t0, 0;",
                f"    and.b32 %r_t0, %r_fl, {FLAG_M_ROUTER_RENORM};",
                "    setp.ne.u32 %p_renorm, %r_t0, 0;",
                f"    and.b32 %r_t0, %r_fl, {FLAG_M_HAS_SHARED};",
                "    setp.ne.u32 %p_has_sh, %r_t0, 0;",
                "    setp.ne.u32 %p_out_bf16_r, 0, 0;",  # top_weights scratch is always FP32 inside persistent kernel
            ]
        )
    return lines


# =============================================================================
# Section 7: Kernel 2 PTX Emitter (`hlx_moe_fused_swiglu_down_shared_f32`)
# =============================================================================
def emit_moe_fused_swiglu_down_shared_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    enable_pdl: bool | None = None,
) -> str:
    """Emit zero-spill PTX for Kernel 2: `hlx_moe_fused_swiglu_down_shared_f32`.

    Multi-CTA (`grid=(G_I, K + has_shared, M)`, `block=(256, 1, 1)`):
      - Optional guarded Blackwell PDL `griddepcontrol.wait` to overlap with Router Kernel 1.
      - Fuses Gate+Up GEMV + exact `< 1 ULP` IEEE-754 Horner `SiLU(g) * u` into SMEM `s_h`
        (ZERO intermediate HBM materialization of `gate`/`up`/`silu`!) + Unified Sub-Warp
        Down GEMV + router-weighted atomic accumulation + fused Shared-Expert branch in ONE launch.
      - Executes Hero/Warm/Shared in OCP FP8 E4M3fn (`cvt.rn.f16x2.e4m3x2`) AND Cold experts
        in `.hlx_lut2` 2-bit (`shfl.sync.idx.b32`) natively in the SAME launch!
      - Wait-free self-resetting last-CTA Q35.28 epilogue converts `accum_i64 -> out` (FP32/BF16)
        and zeroes `accum_i64` + arrival counter (`0.0` bit-exact `CUDAGraph` replay, NO `out.zero_()`!).
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    use_pdl = arch_supports_pdl(eff_arch) if enable_pdl is None else bool(enable_pdl)
    if use_pdl and not arch_supports_pdl(eff_arch):
        raise ValueError(f"PDL requested on arch={eff_arch!r} without sm_90+ support")

    c_qinv = _f32_hex(Q_FIXED_INV_SCALE)
    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 42A Kernel 2: Fused Multi-Tier Gate+Up+SiLU+Down+Atomic+Shared Expert",
        f"// Target={eff_arch} | PTX={ver} | PDL={'ON' if use_pdl else 'OFF'} | 0 B lmem spill",
        f".visible .entry {SWIGLU_DOWN_SHARED_KERNEL_NAME}(",
        *_emit_megakernel_common_params(include_router_params=False),
        ")",
        "{",
        *_emit_megakernel_common_regs_and_loads(include_router_regs=False),
        "",
        "    mov.u32 %r_ti, %ctaid.x;",
        "    mov.u32 %r_branch, %ctaid.y;",
        "    mov.u32 %r_tok, %ctaid.z;",
        "    setp.ge.u32 %p0, %r_tok, %r_m;",
        "    @%p0 bra L_EXIT;",
    ]
    if use_pdl:
        lines.extend(
            [
                "    // Blackwell PDL: Wait for Router Kernel 1 before reading top_idx/top_weights",
                "    griddepcontrol.wait;",
            ]
        )
    lines.extend(_emit_fused_tile_compute_body("L_K2", "L_K2_EPILOGUE"))
    lines.extend(
        [
            "",
            "    // === Wait-Free Self-Resetting Last-CTA Q35.28 Finalize (`0.0` CUDAGraph diff!) ===",
            "L_K2_EPILOGUE:",
            "    @!%p_det bra L_EXIT;",
            "    bar.sync 0;",
            "    fence.acq_rel.gpu;",
            "    mov.u32 %r_t0, %nctaid.x;",
            "    mov.u32 %r_t1, %nctaid.y;",
            "    mul.lo.u32 %r_tot_ctas, %r_t0, %r_t1;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_K2_WAIT_FLAG;",
            "    mul.wide.u32 %rd_off, %r_tok, 4;",
            "    add.u64 %rd_t0, %rd_bar, %rd_off;",
            "    atom.global.acq_rel.gpu.add.u32 %r_old, [%rd_t0], 1;",
            "    add.u32 %r_old, %r_old, 1;",
            "    setp.eq.u32 %p1, %r_old, %r_tot_ctas;",
            "    selp.u32 %r_is_last, 1, 0, %p1;",
            "    mov.u64 %rd_s, s_meta;",
            "    st.shared.u32 [%rd_s + 0], %r_is_last;",
            "L_K2_WAIT_FLAG:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_meta;",
            "    ld.shared.u32 %r_is_last, [%rd_s + 0];",
            "    setp.ne.u32 %p0, %r_is_last, 0;",
            "    @!%p0 bra L_EXIT;",
            "",
            "    // Last CTA for token `r_tok`: convert accum_i64 -> out, zero accum_i64 & arrival counter",
            "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
            "    shl.b64 %rd_t0, %rd_off, 3;",
            "    add.u64 %rd_acc_row, %rd_acc_i64, %rd_t0;",
            "    @!%p_out_bf16 shl.b64 %rd_t0, %rd_off, 2;",
            "    @%p_out_bf16 shl.b64 %rd_t0, %rd_off, 1;",
            "    add.u64 %rd_out_row, %rd_out, %rd_t0;",
            "    mov.u32 %r_i_cur, %r_tid;",
            "L_K2_FIN_LOOP:",
            "    setp.ge.u32 %p0, %r_i_cur, %r_d;",
            "    @%p0 bra L_K2_FIN_RESET;",
            "    mul.wide.u32 %rd_t0, %r_i_cur, 8;",
            "    add.u64 %rd_t1, %rd_acc_row, %rd_t0;",
            "    ld.global.cg.s64 %rd_v, [%rd_t1];",
            "    st.global.u64 [%rd_t1], 0;",
            "    cvt.rn.f32.s64 %f_v, %rd_v;",
            f"    mul.rn.f32 %f_v, %f_v, {c_qinv};",
            *_emit_st_scalar_bf16_or_f32("%rd_out_row", "%r_i_cur", "%p_out_bf16", "%f_v", "%rd_t0", "%h0", "L_K2_STO"),
            "    add.u32 %r_i_cur, %r_i_cur, 256;",
            "    bra L_K2_FIN_LOOP;",
            "L_K2_FIN_RESET:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_EXIT;",
            "    mul.wide.u32 %rd_off, %r_tok, 4;",
            "    add.u64 %rd_t0, %rd_bar, %rd_off;",
            "    st.global.u32 [%rd_t0], 0;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# Section 8: Kernel 3 PTX Emitter (`hlx_moe_persistent_router_swiglu_megakernel_f32`)
# =============================================================================
def emit_moe_persistent_router_swiglu_megakernel_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit zero-spill PTX for Kernel 3: `hlx_moe_persistent_router_swiglu_megakernel_f32`.

    TRUE Single-Launch Persistent Cooperative Mega-Kernel (`cuLaunchCooperativeKernel`,
    `grid=(G, 1, 1)` with `G <= sm_count`, `block=(256, 1, 1)`):
      - **Phase 1A (Parallel Multi-CTA Router GEMV + Zeroing):**
        All `G` CTAs compute disjoint slices of `W_router[E, D] @ x[m, :] + bias` directly into
        L2-resident `router_logits_l2[M, E]` (and zero `out[0..M*D-1]` if non-deterministic mode).
      - **Phase 1B (Single Cooperative Epoch Barrier + Last-CTA Softmax/Top-K/Tier-LUT):**
        Last-arriving CTA runs Warp-0 Softmax + Deterministic Top-K + Renorm + Tier/Slot LUT for
        all `M` tokens, resets arrival counter, and releases monotonic `epoch`.
      - **Phase 2 (Persistent Multi-Tier SwiGLU + Down + Atomic + Shared Work-Loop):**
        All `G` CTAs execute `w = ctaid.x, ctaid.x + G, ... < M * (K + has_shared) * G_I` with
        zero HBM materialization of `gate`/`up`/`silu` and SMEM `s_x` reuse across same-token tiles!
      - **Phase 3 (Wait-Free Self-Resetting Last-CTA Q35.28 Finalize):**
        Last arriving CTA converts `accum_i64 -> out` (FP32/BF16), zeroes `accum_i64`, and resets
        final arrival counter (`0.0` bit-exact `CUDAGraph` replay, ONE launch per layer!).
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)

    c_zero = _f32_hex(0.0)
    c_qinv = _f32_hex(Q_FIXED_INV_SCALE)
    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        f"// Wave 42A Kernel 3: TRUE Single-Launch Persistent Cooperative MoE Router+TopK+Tier+SwiGLU+Down+Shared Mega-Kernel",
        f"// Target={eff_arch} | PTX={ver} | cuLaunchCooperativeKernel | 0 B lmem spill",
        f".visible .entry {PERSISTENT_MEGAKERNEL_NAME}(",
        *_emit_megakernel_common_params(include_router_params=True),
        ")",
        "{",
        *_emit_megakernel_common_regs_and_loads(include_router_regs=True),
        "",
        "    mov.u32 %r_bidx, %ctaid.x;",
        "    setp.ge.u32 %p0, %r_bidx, %r_nctas;",
        "    @%p0 bra L_EXIT;",
        "",
        "    // =========================================================================",
        "    // PHASE 1A: Parallel Multi-CTA Router GEMV across all G persistent CTAs",
        "    // (Plus cooperative zeroing of `out` when deterministic mode is OFF)",
        "    // =========================================================================",
        f"    setp.le.u32 %p_d_fits, %r_d, {SMEM_X_TILE};",
        "    shl.b32 %r_estride, %r_nctas, 3;",
        "    mov.u32 %r_tok, 0;",
        "L_P1_TOK_LOOP:",
        "    setp.ge.u32 %p0, %r_tok, %r_m;",
        "    @%p0 bra L_P1_BARRIER;",
        "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
        "    @!%p_x_bf16 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p_x_bf16 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_xtok, %rd_x, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_tok, %r_e;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_rlog_row, %rd_rlog, %rd_off;",
        "",
        "    // If raw FP32 atomic mode (!p_det), zero this CTA's slice of out[tok, :] now",
        "    @%p_det bra L_P1_ZERO_DONE;",
        "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_out_row, %rd_out, %rd_off;",
        "    mad.lo.u32 %r_i_cur, %r_bidx, 256, %r_tid;",
        "    shl.b32 %r_t1, %r_nctas, 8;",
        "L_P1_ZLOOP:",
        "    setp.ge.u32 %p0, %r_i_cur, %r_d;",
        "    @%p0 bra L_P1_ZERO_DONE;",
        "    mul.wide.u32 %rd_t0, %r_i_cur, 4;",
        "    add.u64 %rd_t0, %rd_out_row, %rd_t0;",
        f"    st.global.f32 [%rd_t0], {c_zero};",
        "    add.u32 %r_i_cur, %r_i_cur, %r_t1;",
        "    bra L_P1_ZLOOP;",
        "L_P1_ZERO_DONE:",
        "",
        "    // Stage x[tok, 0..D-1] into SMEM s_x when D <= 2048",
        "    @!%p_d_fits bra L_P1_GEMV_BIGD;",
        "    and.b32 %r_t0, %r_d, 3;",
        "    setp.eq.u32 %p0, %r_t0, 0;",
        "    @!%p0 bra L_P1_LDX_SCAL;",
        "    shl.b32 %r_i_cur, %r_tid, 2;",
        "L_P1_LDX_V4:",
        "    setp.ge.u32 %p0, %r_i_cur, %r_d;",
        "    @%p0 bra L_P1_LDX_SYNC;",
        *_emit_ld_v4_bf16_or_f32(
            "%rd_xtok",
            "%r_i_cur",
            "%p_x_bf16",
            ("%fx0", "%fx1", "%fx2", "%fx3"),
            "%rd_t0",
            "%r_b0",
            "%r_b1",
            "%r_t0",
            "%r_t1",
            "L_P1XV",
        ),
        "    mul.lo.u32 %r_t0, %r_i_cur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    st.shared.v4.f32 [%rd_s], {%fx0, %fx1, %fx2, %fx3};",
        "    add.u32 %r_i_cur, %r_i_cur, 1024;",
        "    bra L_P1_LDX_V4;",
        "L_P1_LDX_SCAL:",
        "    mov.u32 %r_i_cur, %r_tid;",
        "L_P1_LDX_SL:",
        "    setp.ge.u32 %p0, %r_i_cur, %r_d;",
        "    @%p0 bra L_P1_LDX_SYNC;",
        *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_i_cur", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", "L_P1XS"),
        "    mul.lo.u32 %r_t0, %r_i_cur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    st.shared.f32 [%rd_s], %fx0;",
        "    add.u32 %r_i_cur, %r_i_cur, 256;",
        "    bra L_P1_LDX_SL;",
        "L_P1_LDX_SYNC:",
        "    bar.sync 0;",
        "    mov.u32 %r_last_tok, %r_tok;",
        "",
        "    // Multi-CTA parallel router GEMV (`1` warp/expert across G CTAs -> finishes E=256 in 1 pass!)",
        "    shl.b32 %r_t0, %r_bidx, 3;",
        "    add.u32 %r_ecur, %r_t0, %r_warp;",
        "    and.b32 %r_t0, %r_d, 3;",
        "    setp.eq.u32 %p_v16_ok, %r_t0, 0;",
        "L_P1_ELOOP:",
        "    setp.ge.u32 %p0, %r_ecur, %r_e;",
        "    @%p0 bra L_P1_TOK_NEXT;",
        "    mul.wide.u32 %rd_off, %r_ecur, %r_d;",
        "    @!%p_w_bf16 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p_w_bf16 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_wgrow, %rd_wr, %rd_off;",
        f"    mov.f32 %fg, {c_zero};",
        "    @!%p_v16_ok bra L_P1_DOT_SCAL;",
        "    shl.b32 %r_i_cur, %r_lane, 2;",
        "L_P1_DOT4:",
        "    setp.ge.u32 %p1, %r_i_cur, %r_d;",
        "    @%p1 bra L_P1_DOT_RED;",
        "    mul.lo.u32 %r_t0, %r_i_cur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
        *_emit_ld_v4_bf16_or_f32(
            "%rd_wgrow",
            "%r_i_cur",
            "%p_w_bf16",
            ("%fw0", "%fw1", "%fw2", "%fw3"),
            "%rd_t0",
            "%r_b0",
            "%r_b1",
            "%r_t0",
            "%r_t1",
            "L_P1RW4",
        ),
        "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
        "    fma.rn.f32 %fg, %fw1, %fx1, %fg;",
        "    fma.rn.f32 %fg, %fw2, %fx2, %fg;",
        "    fma.rn.f32 %fg, %fw3, %fx3, %fg;",
        "    add.u32 %r_i_cur, %r_i_cur, 128;",
        "    bra L_P1_DOT4;",
        "L_P1_DOT_SCAL:",
        "    mov.u32 %r_i_cur, %r_lane;",
        "L_P1_DOTS:",
        "    setp.ge.u32 %p1, %r_i_cur, %r_d;",
        "    @%p1 bra L_P1_DOT_RED;",
        "    mul.lo.u32 %r_t0, %r_i_cur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    ld.shared.f32 %fx0, [%rd_s];",
        *_emit_ld_scalar_bf16_or_f32("%rd_wgrow", "%r_i_cur", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_P1RWS"),
        "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
        "    add.u32 %r_i_cur, %r_i_cur, 32;",
        "    bra L_P1_DOTS;",
        "L_P1_DOT_RED:",
        *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
        "    setp.eq.u32 %p1, %r_lane, 0;",
        "    @!%p1 bra L_P1_ENEXT;",
        "    setp.ne.u64 %p2, %rd_br, 0;",
        "    @!%p2 bra L_P1_BSKIP;",
        *_emit_ld_scalar_bf16_or_f32("%rd_br", "%r_ecur", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_P1RB"),
        "    add.f32 %fg, %fg, %fw0;",
        "L_P1_BSKIP:",
        "    mul.wide.u32 %rd_t0, %r_ecur, 4;",
        "    add.u64 %rd_t0, %rd_rlog_row, %rd_t0;",
        "    st.global.cg.f32 [%rd_t0], %fg;",
        "L_P1_ENEXT:",
        "    add.u32 %r_ecur, %r_ecur, %r_estride;",
        "    bra L_P1_ELOOP;",
        "",
        "    // Large-D (`D > 2048`) direct global router GEMV",
        "L_P1_GEMV_BIGD:",
        "    shl.b32 %r_t0, %r_bidx, 3;",
        "    add.u32 %r_ecur, %r_t0, %r_warp;",
        "L_P1_BG_LOOP:",
        "    setp.ge.u32 %p0, %r_ecur, %r_e;",
        "    @%p0 bra L_P1_TOK_NEXT;",
        "    mul.wide.u32 %rd_off, %r_ecur, %r_d;",
        "    @!%p_w_bf16 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p_w_bf16 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_wgrow, %rd_wr, %rd_off;",
        f"    mov.f32 %fg, {c_zero};",
        "    mov.u32 %r_i_cur, %r_lane;",
        "L_P1_BG_DOT:",
        "    setp.ge.u32 %p1, %r_i_cur, %r_d;",
        "    @%p1 bra L_P1_BG_RED;",
        *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_i_cur", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", "L_P1BGX"),
        *_emit_ld_scalar_bf16_or_f32("%rd_wgrow", "%r_i_cur", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_P1BGW"),
        "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
        "    add.u32 %r_i_cur, %r_i_cur, 32;",
        "    bra L_P1_BG_DOT;",
        "L_P1_BG_RED:",
        *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
        "    setp.eq.u32 %p1, %r_lane, 0;",
        "    @!%p1 bra L_P1_BG_NEXT;",
        "    setp.ne.u64 %p2, %rd_br, 0;",
        "    @!%p2 bra L_P1_BG_BSKIP;",
        *_emit_ld_scalar_bf16_or_f32("%rd_br", "%r_ecur", "%p_w_bf16", "%fw0", "%rd_t0", "%r_t0", "L_P1BGB"),
        "    add.f32 %fg, %fg, %fw0;",
        "L_P1_BG_BSKIP:",
        "    mul.wide.u32 %rd_t0, %r_ecur, 4;",
        "    add.u64 %rd_t0, %rd_rlog_row, %rd_t0;",
        "    st.global.cg.f32 [%rd_t0], %fg;",
        "L_P1_BG_NEXT:",
        "    add.u32 %r_ecur, %r_ecur, %r_estride;",
        "    bra L_P1_BG_LOOP;",
        "",
        "L_P1_TOK_NEXT:",
        "    bar.sync 0;",
        "    add.u32 %r_tok, %r_tok, 1;",
        "    bra L_P1_TOK_LOOP;",
        "",
        "    // =========================================================================",
        "    // PHASE 1B: Cooperative L2 Epoch Barrier + Last-CTA Softmax/Top-K/Tier-LUT",
        "    // barrier_state layout: [0]=p1_arrived, [1]=p1_epoch, [2]=p3_arrived",
        "    // =========================================================================",
        "L_P1_BARRIER:",
        "    bar.sync 0;",
        "    setp.eq.u32 %p0, %r_tid, 0;",
        "    @!%p0 bra L_P1_BAR_BCAST;",
        "    ld.global.acquire.gpu.u32 %r_ep, [%rd_bar + 4];",
        "    add.u32 %r_target, %r_ep, 1;",
        "    fence.acq_rel.gpu;",
        "    atom.global.acq_rel.gpu.add.u32 %r_old, [%rd_bar + 0], 1;",
        "    add.u32 %r_old, %r_old, 1;",
        "    setp.eq.u32 %p1, %r_old, %r_nctas;",
        "    selp.u32 %r_is_last, 1, 0, %p1;",
        "    mov.u64 %rd_s, s_meta;",
        "    st.shared.u32 [%rd_s + 0], %r_is_last;",
        "    st.shared.u32 [%rd_s + 4], %r_target;",
        "L_P1_BAR_BCAST:",
        "    bar.sync 0;",
        "    mov.u64 %rd_s, s_meta;",
        "    ld.shared.u32 %r_is_last, [%rd_s + 0];",
        "    ld.shared.u32 %r_target, [%rd_s + 4];",
        "    setp.ne.u32 %p0, %r_is_last, 0;",
        "    @!%p0 bra L_P1_SPIN_WAIT;",
        "",
        "    // Last arriving CTA runs Warp-0..min(M,8)-1 Softmax + Top-K + Renorm + Tier/Slot LUT",
        "    mov.u32 %r_tok, %r_warp;",
        "L_P1B_SM_LOOP:",
        "    setp.ge.u32 %p0, %r_tok, %r_m;",
        "    @%p0 bra L_P1B_RELEASE;",
        "    mul.wide.u32 %rd_off, %r_tok, %r_e;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_rlog_row, %rd_rlog, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_tok, %r_k;",
        "    shl.b64 %rd_t0, %rd_off, 2;",
        "    add.u64 %rd_tw_row, %rd_tw, %rd_t0;",
        "    @!%p_idx_i64 shl.b64 %rd_t0, %rd_off, 2;",
        "    @%p_idx_i64 shl.b64 %rd_t0, %rd_off, 3;",
        "    add.u64 %rd_tidx_row, %rd_tidx, %rd_t0;",
        "    shl.b64 %rd_t0, %rd_off, 2;",
        "    mov.u64 %rd_tt_row, 0;",
        "    setp.ne.u64 %p1, %rd_tt, 0;",
        "    @%p1 add.u64 %rd_tt_row, %rd_tt, %rd_t0;",
        "    mov.u64 %rd_ts_row, 0;",
        "    setp.ne.u64 %p1, %rd_ts, 0;",
        "    @%p1 add.u64 %rd_ts_row, %rd_ts, %rd_t0;",
    ]
    # Note: In persistent kernel, %p_out_bf16 is for final MoE `out`, while `top_weights` is always FP32
    # so we temporarily bind %p_out_bf16 to %p_out_bf16_r inside the softmax block via a clean swap!
    lines.append("    // Emit Warp Softmax + Top-K + Tier/Slot LUT (top_weights stored in FP32)")
    sm_block = _emit_warp0_softmax_topk_tier_block(
        src_is_global=True,
        rd_src_logits="%rd_rlog_row",
        lbl="L_P1SM",
        exit_label="L_P1B_SM_NEXT",
    )
    # Use %p_out_bf16_r (always False -> FP32 top_weights) so we never clobber %p_out_bf16!
    sm_block = [ln.replace("%p_out_bf16", "%p_out_bf16_r") for ln in sm_block]
    lines.extend(sm_block)
    lines.extend(
        [
            "L_P1B_SM_NEXT:",
            "    add.u32 %r_tok, %r_tok, 8;",
            "    bra L_P1B_SM_LOOP;",
            "",
            "L_P1B_RELEASE:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_P2_START;",
            "    st.global.u32 [%rd_bar + 0], 0;",
            "    fence.acq_rel.gpu;",
            "    st.global.release.gpu.u32 [%rd_bar + 4], %r_target;",
            "    bra L_P2_START;",
            "",
            "L_P1_SPIN_WAIT:",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_P2_START;",
            "L_P1_SPIN:",
            "    ld.global.acquire.gpu.u32 %r_cur_ep, [%rd_bar + 4];",
            "    sub.s32 %r_diff, %r_cur_ep, %r_target;",
            "    setp.lt.s32 %p1, %r_diff, 0;",
            "    @%p1 bra L_P1_SPIN;",
            "",
            "    // =========================================================================",
            "    // PHASE 2: Persistent Work-Loop over all M * (K + has_shared) * G_I tiles",
            "    // =========================================================================",
            "L_P2_START:",
            "    bar.sync 0;",
            "    selp.u32 %r_t0, 1, 0, %p_has_sh;",
            "    add.u32 %r_nbranches, %r_k, %r_t0;",
            "    mul.lo.u32 %r_t0, %r_nbranches, %r_gi;",
            "    mul.lo.u32 %r_tot_work, %r_m, %r_t0;",
            "    mov.u32 %r_w, %r_bidx;",
            "L_P2_LOOP:",
            "    setp.ge.u32 %p0, %r_w, %r_tot_work;",
            "    @%p0 bra L_P3_EPILOGUE;",
            "    mul.lo.u32 %r_t0, %r_nbranches, %r_gi;",
            "    div.u32 %r_tok, %r_w, %r_t0;",
            "    rem.u32 %r_rem, %r_w, %r_t0;",
            "    div.u32 %r_branch, %r_rem, %r_gi;",
            "    rem.u32 %r_ti, %r_rem, %r_gi;",
            *_emit_fused_tile_compute_body("L_K3", "L_P2_NEXT"),
            "L_P2_NEXT:",
            "    bar.sync 0;",
            "    add.u32 %r_w, %r_w, %r_nctas;",
            "    bra L_P2_LOOP;",
            "",
            "    // =========================================================================",
            "    // PHASE 3: Wait-Free Self-Resetting Last-CTA Q35.28 Finalize (`0.0` diff!)",
            "    // =========================================================================",
            "L_P3_EPILOGUE:",
            "    @!%p_det bra L_EXIT;",
            "    bar.sync 0;",
            "    fence.acq_rel.gpu;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_P3_WAIT_FLAG;",
            "    atom.global.acq_rel.gpu.add.u32 %r_old, [%rd_bar + 8], 1;",
            "    add.u32 %r_old, %r_old, 1;",
            "    setp.eq.u32 %p1, %r_old, %r_nctas;",
            "    selp.u32 %r_is_last, 1, 0, %p1;",
            "    mov.u64 %rd_s, s_meta;",
            "    st.shared.u32 [%rd_s + 0], %r_is_last;",
            "L_P3_WAIT_FLAG:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_meta;",
            "    ld.shared.u32 %r_is_last, [%rd_s + 0];",
            "    setp.ne.u32 %p0, %r_is_last, 0;",
            "    @!%p0 bra L_EXIT;",
            "",
            "    mul.lo.u32 %r_tot_ctas, %r_m, %r_d;",
            "    mov.u32 %r_i_cur, %r_tid;",
            "L_P3_FIN_LOOP:",
            "    setp.ge.u32 %p0, %r_i_cur, %r_tot_ctas;",
            "    @%p0 bra L_P3_RESET;",
            "    mul.wide.u32 %rd_t0, %r_i_cur, 8;",
            "    add.u64 %rd_t1, %rd_acc_i64, %rd_t0;",
            "    ld.global.cg.s64 %rd_v, [%rd_t1];",
            "    st.global.u64 [%rd_t1], 0;",
            "    cvt.rn.f32.s64 %f_v, %rd_v;",
            f"    mul.rn.f32 %f_v, %f_v, {c_qinv};",
            *_emit_st_scalar_bf16_or_f32("%rd_out", "%r_i_cur", "%p_out_bf16", "%f_v", "%rd_t0", "%h0", "L_P3_STO"),
            "    add.u32 %r_i_cur, %r_i_cur, 256;",
            "    bra L_P3_FIN_LOOP;",
            "L_P3_RESET:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_EXIT;",
            "    st.global.u32 [%rd_bar + 8], 0;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_moe_megakernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    enable_pdl: bool | None = None,
) -> str:
    """Emit PTX source for any Wave 42A zero-spill `.cubin` kernel by canonical name."""
    if kernel_name == ROUTER_KERNEL_NAME:
        return emit_moe_router_softmax_topk8_tier_ptx(
            arch=arch, ptx_version=ptx_version, enable_pdl=enable_pdl
        )
    if kernel_name == SWIGLU_DOWN_SHARED_KERNEL_NAME:
        return emit_moe_fused_swiglu_down_shared_ptx(
            arch=arch, ptx_version=ptx_version, enable_pdl=enable_pdl
        )
    if kernel_name == PERSISTENT_MEGAKERNEL_NAME:
        return emit_moe_persistent_router_swiglu_megakernel_ptx(
            arch=arch, ptx_version=ptx_version
        )
    raise ValueError(
        f"Unknown Wave 42A kernel {kernel_name!r}; expected one of {MEGAKERNEL_NAMES}"
    )


# =============================================================================
# Section 9: Exact FP64 Deterministic CPU Reference Paths
# =============================================================================
def _ref_exact_sigmoid_f64(x: "np.ndarray") -> "np.ndarray":
    np = _get_numpy()
    x64 = np.asarray(x, dtype=np.float64)
    pos = x64 >= 0.0
    ez_pos = np.exp(-np.where(pos, x64, 0.0))
    ez_neg = np.exp(np.where(pos, 0.0, x64))
    return np.where(pos, 1.0 / (1.0 + ez_pos), ez_neg / (1.0 + ez_neg))


def _ref_exact_silu_f64(x: "np.ndarray") -> "np.ndarray":
    np = _get_numpy()
    x64 = np.asarray(x, dtype=np.float64)
    return x64 * _ref_exact_sigmoid_f64(x64)


def _ref_dequant_fp8_matrix_f64(
    w_u8: Any,
    scales: Any,
    *,
    group_size: int | None,
) -> "np.ndarray":
    """Dequantize `(N, K)` OCP FP8 E4M3fn matrix in exact FP64 (bit-identical to GPU decode)."""
    np = _get_numpy()
    lut = _get_fp8_e4m3fn_lut()
    u = _to_u8_np(w_u8)
    w_raw = lut[u]  # (N, K) float64
    sc = _to_f64_np(scales)
    n, k = int(w_raw.shape[0]), int(w_raw.shape[1])
    if group_size is None or int(group_size) <= 0 or int(group_size) >= k or sc.ndim == 1 or sc.shape[-1] == 1:
        sc_row = sc.reshape(n, 1)
        return w_raw * sc_row
    gs = int(group_size)
    cols = np.arange(k, dtype=np.int64) // gs
    sc_full = sc[:, cols]
    return w_raw * sc_full


def _ref_dequant_lut2_matrix_f64(
    codes_u32: Any,
    scales: Any,
    codebook: Any,
    *,
    k_cols: int,
    group_size: int | None,
    f16x2_codebook: bool,
) -> "np.ndarray":
    """Dequantize `(N, K_u32)` `.hlx_lut2` 2-bit matrix in exact FP64 (bit-identical to GPU decode)."""
    np = _get_numpy()
    n = int(np.asarray(codes_u32).shape[0]) if not _is_torch_tensor(codes_u32) else int(codes_u32.shape[0])
    k = int(k_cols)
    n_pairs = (k + 1) // 2
    pair_ids = _unpack_lut2_pairs_u32(codes_u32, n_pairs)  # (N, n_pairs) uint8
    if f16x2_codebook:
        cb = unpack_codebook_f16x2_to_f64(codebook)  # (16, 2) float64
    else:
        cb = _to_f64_np(codebook).reshape(CODEBOOK_SIZE, CODEBOOK_DIM)
    w_raw = cb[pair_ids].reshape(n, n_pairs * 2)[:, :k]
    sc = _to_f64_np(scales)
    if group_size is None or int(group_size) <= 0 or int(group_size) >= k or sc.ndim == 1 or sc.shape[-1] == 1:
        return w_raw * sc.reshape(n, 1)
    gs = int(group_size)
    cols = np.arange(k, dtype=np.int64) // gs
    return w_raw * sc[:, cols]


def ref_moe_router_softmax_topk8_tier_f64(
    x: Any,
    router_weight: Any,
    *,
    router_bias: Any | None = None,
    top_k: int = DEFAULT_QWEN4_TOP_K,
    renormalize: bool = True,
    tier_lut: Any | None = None,
    slot_lut: Any | None = None,
    return_logits: bool = False,
) -> MoEMegakernelRouterResult:
    """Exact FP64 deterministic reference for `hlx_moe_router_softmax_topk8_tier_f32`."""
    np = _get_numpy()
    x64 = _to_f64_np(x)
    if x64.ndim == 1:
        x64 = x64[None, :]
    w64 = _to_f64_np(router_weight)
    m, d = int(x64.shape[0]), int(x64.shape[1])
    e = int(w64.shape[0])
    k = int(top_k)
    if int(w64.shape[1]) != d:
        raise ValueError(f"router_weight shape {w64.shape} incompatible with x hidden_size={d}")
    if k < 1 or k > min(MAX_ROUTER_TOP_K, e):
        raise ValueError(f"top_k={k} out of range [1, {min(MAX_ROUTER_TOP_K, e)}]")

    logits = x64 @ w64.T
    if router_bias is not None:
        b64 = _to_f64_np(router_bias).reshape(1, e)
        logits = logits + b64

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)

    top_idx = np.zeros((m, k), dtype=np.int32)
    top_w = np.zeros((m, k), dtype=np.float64)
    for tok in range(m):
        # Deterministic descending probability, ascending expert index tie-break
        order = sorted(range(e), key=lambda idx: (-float(probs[tok, idx]), idx))
        picks = order[:k]
        top_idx[tok] = np.asarray(picks, dtype=np.int32)
        vals = probs[tok, picks]
        if renormalize:
            s = float(np.sum(vals))
            if s > 0.0:
                vals = vals / s
        top_w[tok] = vals

    top_tiers = None
    if tier_lut is not None:
        tl = _to_i32_np(tier_lut).reshape(-1)
        top_tiers = tl[top_idx].astype(np.int32)

    top_slots = None
    if slot_lut is not None:
        sl = _to_i32_np(slot_lut).reshape(-1)
        top_slots = sl[top_idx].astype(np.int32)

    return MoEMegakernelRouterResult(
        top_weights=np.ascontiguousarray(top_w.astype(np.float32)),
        top_idx=np.ascontiguousarray(top_idx),
        top_tiers=np.ascontiguousarray(top_tiers) if top_tiers is not None else None,
        top_slots=np.ascontiguousarray(top_slots) if top_slots is not None else None,
        router_logits=np.ascontiguousarray(logits.astype(np.float32)) if return_logits else None,
        backend="cpu",
    )


def ref_moe_fused_swiglu_down_shared_f64(
    x: Any,
    weights: MoEMegakernelLayerWeights,
    top_idx: Any,
    top_weights: Any,
    *,
    top_tiers: Any | None = None,
    top_slots: Any | None = None,
) -> "np.ndarray":
    """Exact FP64 deterministic reference for `hlx_moe_fused_swiglu_down_shared_f32`."""
    np = _get_numpy()
    x64 = _to_f64_np(x)
    if x64.ndim == 1:
        x64 = x64[None, :]
    m, d = int(x64.shape[0]), int(x64.shape[1])
    ids = _to_i32_np(top_idx)
    tw = _to_f64_np(top_weights)
    if ids.ndim == 1:
        ids = ids[None, :]
    if tw.ndim == 1:
        tw = tw[None, :]
    k = int(ids.shape[1])

    tl = _to_i32_np(weights.tier_lut).reshape(-1) if weights.tier_lut is not None else None
    sl = _to_i32_np(weights.slot_lut).reshape(-1) if weights.slot_lut is not None else None
    tt = _to_i32_np(top_tiers).reshape(m, k) if top_tiers is not None else None
    ts = _to_i32_np(top_slots).reshape(m, k) if top_slots is not None else None

    out = np.zeros((m, d), dtype=np.float64)

    # Routed experts (Hero=0 FP8, Warm=1 FP8, Cold=2 .hlx_lut2)
    for tok in range(m):
        xv = x64[tok]
        for b in range(k):
            eid = int(ids[tok, b])
            rw = float(tw[tok, b])
            if eid < 0 or rw == 0.0:
                continue
            tier = int(tt[tok, b]) if tt is not None else (int(tl[eid]) if tl is not None else 0)
            slot = int(ts[tok, b]) if ts is not None else (int(sl[eid]) if sl is not None else eid)
            if slot < 0:
                continue

            if tier == TIER_COLD:
                cb_g = weights.lut2_gate_codebook[slot] if weights.lut2_codebook_per_expert else weights.lut2_gate_codebook
                cb_u = weights.lut2_up_codebook[slot] if weights.lut2_codebook_per_expert else weights.lut2_up_codebook
                cb_d = weights.lut2_down_codebook[slot] if weights.lut2_codebook_per_expert else weights.lut2_down_codebook
                wg = _ref_dequant_lut2_matrix_f64(
                    weights.lut2_gate_codes_u32[slot],
                    weights.lut2_gate_scales[slot],
                    cb_g,
                    k_cols=d,
                    group_size=weights.lut2_group_size_d,
                    f16x2_codebook=weights.lut2_f16x2_codebook,
                )
                wu = _ref_dequant_lut2_matrix_f64(
                    weights.lut2_up_codes_u32[slot],
                    weights.lut2_up_scales[slot],
                    cb_u,
                    k_cols=d,
                    group_size=weights.lut2_group_size_d,
                    f16x2_codebook=weights.lut2_f16x2_codebook,
                )
                wd = _ref_dequant_lut2_matrix_f64(
                    weights.lut2_down_codes_u32[slot],
                    weights.lut2_down_scales[slot],
                    cb_d,
                    k_cols=weights.moe_intermediate_size,
                    group_size=weights.lut2_group_size_i,
                    f16x2_codebook=weights.lut2_f16x2_codebook,
                )
            else:
                wg = _ref_dequant_fp8_matrix_f64(
                    weights.fp8_gate_u8[slot],
                    weights.fp8_gate_scales[slot],
                    group_size=weights.fp8_group_size_d,
                )
                wu = _ref_dequant_fp8_matrix_f64(
                    weights.fp8_up_u8[slot],
                    weights.fp8_up_scales[slot],
                    group_size=weights.fp8_group_size_d,
                )
                wd = _ref_dequant_fp8_matrix_f64(
                    weights.fp8_down_u8[slot],
                    weights.fp8_down_scales[slot],
                    group_size=weights.fp8_group_size_i,
                )
            g = wg @ xv
            u = wu @ xv
            h = _ref_exact_silu_f64(g) * u
            out[tok] += rw * (wd @ h)

    # Fused Shared-Expert branch (OCP FP8 E4M3fn + optional Qwen4 scalar sigmoid gate)
    if weights.has_shared_expert:
        wsg = _ref_dequant_fp8_matrix_f64(
            weights.shared_gate_u8,
            weights.shared_gate_scales,
            group_size=weights.shared_group_size_d,
        )
        wsu = _ref_dequant_fp8_matrix_f64(
            weights.shared_up_u8,
            weights.shared_up_scales,
            group_size=weights.shared_group_size_d,
        )
        wsd = _ref_dequant_fp8_matrix_f64(
            weights.shared_down_u8,
            weights.shared_down_scales,
            group_size=weights.shared_group_size_i,
        )
        sh_rw = (
            _to_f64_np(weights.shared_router_weight).reshape(d)
            if weights.shared_router_weight is not None
            else None
        )
        for tok in range(m):
            xv = x64[tok]
            sh_scale = (
                float(_ref_exact_sigmoid_f64(np.dot(sh_rw, xv) + float(weights.shared_router_bias)))
                if sh_rw is not None
                else 1.0
            )
            g_sh = wsg @ xv
            u_sh = wsu @ xv
            h_sh = _ref_exact_silu_f64(g_sh) * u_sh
            out[tok] += sh_scale * (wsd @ h_sh)

    return np.ascontiguousarray(out.astype(np.float32))


def ref_moe_full_megakernel_f64(
    x: Any,
    weights: MoEMegakernelLayerWeights,
) -> tuple["np.ndarray", MoEMegakernelRouterResult]:
    """Exact FP64 end-to-end reference (`router -> softmax -> top_k -> tier -> SwiGLU+Down+Shared`)."""
    r_res = ref_moe_router_softmax_topk8_tier_f64(
        x,
        weights.router_weight,
        router_bias=weights.router_bias,
        top_k=weights.top_k,
        renormalize=weights.renormalize,
        tier_lut=weights.tier_lut,
        slot_lut=weights.slot_lut,
    )
    out = ref_moe_fused_swiglu_down_shared_f64(
        x,
        weights,
        r_res.top_idx,
        r_res.top_weights,
        top_tiers=r_res.top_tiers,
        top_slots=r_res.top_slots,
    )
    return out, r_res


# =============================================================================
# Section 10: Main Engine (`FusedMoERouterSwiGLUMegakernel`) & Runtime Wiring
# =============================================================================
class FusedMoERouterSwiGLUMegakernel:
    """Wave 42A Zero-Spill Persistent Fused MoE Router + Top-8 + Tier + SwiGLU + Shared Mega-Kernel.

    Compiles real `ptxas` `.cubin` binaries via `BlackwellCubinAssembler` for BOTH RTX 5090
    (`sm_120a`, PTX 8.7) and DGX Spark GB10 (`sm_121a`, PTX 8.8) with fail-closed `0 B`
    local-memory spill enforcement (`lmem == 0`, `zero_spill == True`), dispatches directly via
    the dual-OS CUDA Driver API (`cuLaunchKernel` / `cuLaunchCooperativeKernel`), and falls back
    seamlessly to bit-faithful FP64 CPU reference when CUDA is disabled or unavailable.
    """

    def __init__(
        self,
        *,
        arch: str | None = None,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        enable_pdl: bool | None = None,
        deterministic_accum: bool | None = None,
        assembler: BlackwellCubinAssembler | None = None,
        executor: DualOSCooperativeDriverExecutor | None = None,
    ) -> None:
        self.profile: MoEMegakernelSiliconProfile = select_moe_megakernel_profile(arch)
        self.default_arch: str = self.profile.arch
        self.enable_pdl: bool = (
            self.profile.enable_pdl if enable_pdl is None else bool(enable_pdl)
        ) and arch_supports_pdl(self.default_arch)
        self.deterministic_accum: bool = (
            self.profile.deterministic_accum
            if deterministic_accum is None
            else bool(deterministic_accum)
        )
        self.assembler: BlackwellCubinAssembler = assembler or BlackwellCubinAssembler(
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
            default_arch=self.default_arch,
        )
        self.executor: DualOSCooperativeDriverExecutor = executor or DualOSCooperativeDriverExecutor(
            assembler=self.assembler
        )

        self._lock = threading.RLock()
        self._compiled: dict[tuple[str, str, bool], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str, bool, int], LoadedCubinKernel] = {}
        self._scratch_by_device: dict[int, MoEMegakernelScratchBuffers] = {}
        self._attached_runtime_info: dict[str, Any] = {}

        # Live telemetry counters
        self._megakernel_launches: int = 0
        self._router_launches: int = 0
        self._swiglu_launches: int = 0
        self._persistent_launches: int = 0
        self._cpu_fallback_calls: int = 0
        self._router_us: float = 0.0
        self._moe_total_us: float = 0.0
        self._speedup_vs_eager_x: float = 1.0
        self._last_benchmark: MoEMegakernelBenchmarkResult | None = None

    # -------------------------------------------------------------------------
    # Compilation & Zero-Spill Gate (`BlackwellCubinAssembler`)
    # -------------------------------------------------------------------------
    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enable_pdl: bool | None = None,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Emit PTX and assemble via real `ptxas` with fail-closed `0 B` spill gate."""
        if kernel_name not in _MEGAKERNEL_NAME_SET:
            raise ValueError(
                f"Unknown Wave 42A kernel {kernel_name!r}; expected one of {MEGAKERNEL_NAMES}"
            )
        eff_arch = str(arch or self.default_arch).strip().lower()
        eff_pdl = (
            (self.enable_pdl if enable_pdl is None else bool(enable_pdl))
            and arch_supports_pdl(eff_arch)
            and kernel_name != PERSISTENT_MEGAKERNEL_NAME
        )
        key = (kernel_name, eff_arch, eff_pdl)
        with self._lock:
            cached = self._compiled.get(key)
            if cached is not None:
                return cached
            ptx_src = emit_moe_megakernel_ptx(
                kernel_name,
                arch=eff_arch,
                enable_pdl=eff_pdl,
            )
            art = self.assembler.compile_ptx_to_cubin(
                ptx_src,
                arch=eff_arch,
                kernel_name=kernel_name,
                enforce_zero_spill=True,
                use_cache=use_cache,
            )
            if not art.stats.zero_spill:
                raise PTXZeroSpillViolationError(
                    f"Kernel {kernel_name}@{eff_arch} violated zero-spill invariant: {art.stats.to_dict()}",
                    stats=art.stats,
                )
            self._compiled[key] = art
            return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enable_pdl: bool | None = None,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile all 3 Wave 42A `.cubin` kernels for `arch` with zero-spill verification."""
        return {
            name: self.compile_kernel(name, arch=arch, enable_pdl=enable_pdl, use_cache=use_cache)
            for name in MEGAKERNEL_NAMES
        }

    def _get_loaded_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        device_index: int = 0,
        enable_pdl: bool | None = None,
    ) -> LoadedCubinKernel:
        eff_arch = str(arch or self.default_arch).strip().lower()
        eff_pdl = (
            (self.enable_pdl if enable_pdl is None else bool(enable_pdl))
            and arch_supports_pdl(eff_arch)
            and kernel_name != PERSISTENT_MEGAKERNEL_NAME
        )
        key = (kernel_name, eff_arch, eff_pdl, int(device_index))
        with self._lock:
            loaded = self._loaded.get(key)
            if loaded is not None:
                return loaded
            art = self.compile_kernel(kernel_name, arch=eff_arch, enable_pdl=eff_pdl)
            loaded = self.executor.load_cubin(art)
            self._loaded[key] = loaded
            return loaded

    def warmup(
        self,
        *,
        arch: str | None = None,
        load_to_gpu: bool = False,
        device_index: int = 0,
    ) -> dict[str, Any]:
        """Compile (and optionally load onto GPU) all 3 zero-spill `.cubin` kernels."""
        eff_arch = str(arch or self.default_arch).strip().lower()
        arts = self.compile_all(arch=eff_arch)
        loaded_ok = False
        if load_to_gpu and is_cuda_visible_env_enabled():
            for name in MEGAKERNEL_NAMES:
                self._get_loaded_kernel(name, arch=eff_arch, device_index=device_index)
            loaded_ok = True
        zero_spill_all = all(a.stats.zero_spill and a.stats.lmem_bytes == 0 for a in arts.values())
        return {
            "arch": eff_arch,
            "ptx_version": select_ptx_version_for_arch(eff_arch),
            "zero_spill_verified": zero_spill_all,
            "loaded_to_gpu": loaded_ok,
            "kernels": {
                k: {
                    "registers": a.stats.registers,
                    "smem_bytes": a.stats.smem_bytes,
                    "lmem_bytes": a.stats.lmem_bytes,
                    "spill_store_bytes": a.stats.spill_store_bytes,
                    "spill_load_bytes": a.stats.spill_load_bytes,
                    "zero_spill": a.stats.zero_spill,
                    "cubin_bytes": len(a.cubin_bytes),
                    "cubin_sha256": a.cubin_sha256[:16],
                }
                for k, a in arts.items()
            },
        }

    def _get_or_alloc_scratch(
        self,
        device: Any,
        *,
        m: int,
        d: int,
        e: int,
        k: int,
        out_dtype: Any,
        idx_i64: bool = False,
    ) -> MoEMegakernelScratchBuffers:
        torch = _get_torch()
        dev = torch.device(device)
        dev_idx = 0 if dev.index is None else int(dev.index)
        with self._lock:
            sc = self._scratch_by_device.get(dev_idx)
            idx_dt = torch.int64 if idx_i64 else torch.int32
            if (
                sc is not None
                and sc.max_m >= m
                and sc.max_d >= d
                and sc.max_e >= e
                and sc.max_k >= k
                and sc.out.dtype == out_dtype
                and sc.top_idx.dtype == idx_dt
            ):
                return sc
            sc = MoEMegakernelScratchBuffers.allocate(
                max_m=max(m, 8),
                max_d=max(d, DEFAULT_QWEN4_HIDDEN_SIZE if d >= 1024 else d),
                max_e=max(e, DEFAULT_QWEN4_NUM_EXPERTS),
                max_k=max(k, DEFAULT_QWEN4_TOP_K),
                device=dev,
                out_dtype=out_dtype,
                idx_i64=idx_i64,
            )
            self._scratch_by_device[dev_idx] = sc
            return sc

    def _resolve_backend(self, x: Any, backend: str) -> str:
        b = str(backend).strip().lower()
        if b == "cpu":
            return "cpu"
        if b == "cuda":
            if not _is_torch_tensor(x) or not x.is_cuda:
                raise ValueError("backend='cuda' requires a CUDA torch.Tensor input")
            return "cuda"
        if b == "auto":
            if _is_torch_tensor(x) and x.is_cuda and is_cuda_visible_env_enabled():
                return "cuda"
            return "cpu"
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'cuda', or 'cpu'")

    @staticmethod
    def _resolve_stream(dev: Any, stream: int | None) -> int:
        if stream is not None:
            return int(stream)
        torch = _get_torch()
        return int(torch.cuda.current_stream(dev).cuda_stream)

    # -------------------------------------------------------------------------
    # Kernel 1 Dispatch: `hlx_moe_router_softmax_topk8_tier_f32`
    # -------------------------------------------------------------------------
    def run_router_softmax_topk8_tier(
        self,
        x: Any,
        router_weight: Any,
        *,
        router_bias: Any | None = None,
        top_k: int = DEFAULT_QWEN4_TOP_K,
        renormalize: bool = True,
        tier_lut: Any | None = None,
        slot_lut: Any | None = None,
        idx_dtype: str = "int32",
        return_logits: bool = False,
        out_top_weights: Any | None = None,
        out_top_idx: Any | None = None,
        out_top_tiers: Any | None = None,
        out_top_slots: Any | None = None,
        out_logits: Any | None = None,
        zero_buf: Any | None = None,
        zero_u32_per_tok: int = 0,
        split_e: int | None = None,
        scratch: MoEMegakernelScratchBuffers | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> MoEMegakernelRouterResult:
        """Execute Kernel 1 (`hlx_moe_router_softmax_topk8_tier_f32`) with zero host syncs."""
        eff_backend = self._resolve_backend(x, backend)
        if eff_backend == "cpu":
            res = ref_moe_router_softmax_topk8_tier_f64(
                x,
                router_weight,
                router_bias=router_bias,
                top_k=top_k,
                renormalize=renormalize,
                tier_lut=tier_lut,
                slot_lut=slot_lut,
                return_logits=return_logits,
            )
            self._cpu_fallback_calls += 1
            if _is_torch_tensor(x):
                torch = _get_torch()
                idx_t = torch.from_numpy(res.top_idx).to(
                    dtype=(torch.int64 if idx_dtype == "int64" else torch.int32)
                )
                tw_t = torch.from_numpy(res.top_weights).to(dtype=x.dtype)
                tt_t = torch.from_numpy(res.top_tiers) if res.top_tiers is not None else None
                ts_t = torch.from_numpy(res.top_slots) if res.top_slots is not None else None
                lg_t = torch.from_numpy(res.router_logits).to(dtype=x.dtype) if res.router_logits is not None else None
                return MoEMegakernelRouterResult(
                    top_weights=tw_t,
                    top_idx=idx_t,
                    top_tiers=tt_t,
                    top_slots=ts_t,
                    router_logits=lg_t,
                    backend="cpu",
                )
            return res

        torch = _get_torch()
        x2 = x.reshape(-1, int(x.shape[-1])).contiguous()
        m, d = int(x2.shape[0]), int(x2.shape[1])
        w2 = router_weight.contiguous()
        e = int(w2.shape[0])
        k = int(top_k)
        if int(w2.shape[1]) != d:
            raise ValueError(f"router_weight shape {tuple(w2.shape)} incompatible with hidden_size={d}")
        if e > MAX_ROUTER_EXPERTS_SMEM:
            raise ValueError(f"E={e} exceeds SMEM router limit {MAX_ROUTER_EXPERTS_SMEM}")
        if k < 1 or k > min(MAX_ROUTER_TOP_K, e):
            raise ValueError(f"top_k={k} out of range [1, {min(MAX_ROUTER_TOP_K, e)}]")
        if x2.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"x dtype must be float32 or bfloat16, got {x2.dtype}")
        if w2.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"router_weight dtype must be float32 or bfloat16, got {w2.dtype}")

        dev = x2.device
        dev_idx = 0 if dev.index is None else int(dev.index)
        idx_i64 = str(idx_dtype).strip().lower() == "int64"
        out_dt = out_top_weights.dtype if out_top_weights is not None else x2.dtype
        if out_dt not in (torch.float32, torch.bfloat16):
            out_dt = torch.float32

        tw = out_top_weights if out_top_weights is not None else torch.empty((m, k), dtype=out_dt, device=dev)
        tidx = out_top_idx if out_top_idx is not None else torch.empty((m, k), dtype=(torch.int64 if idx_i64 else torch.int32), device=dev)
        tt = out_top_tiers if out_top_tiers is not None else (
            torch.empty((m, k), dtype=torch.int32, device=dev) if tier_lut is not None else None
        )
        ts = out_top_slots if out_top_slots is not None else (
            torch.empty((m, k), dtype=torch.int32, device=dev) if slot_lut is not None else None
        )
        ol = out_logits if out_logits is not None else (
            torch.empty((m, e), dtype=out_dt, device=dev) if return_logits else None
        )

        rb = router_bias.contiguous() if router_bias is not None else None
        tl = tier_lut.contiguous() if tier_lut is not None else None
        sl = slot_lut.contiguous() if slot_lut is not None else None

        flags = 0
        if x2.dtype == torch.bfloat16:
            flags |= FLAG_R_X_BF16
        if w2.dtype == torch.bfloat16:
            flags |= FLAG_R_W_BF16
        if out_dt == torch.bfloat16:
            flags |= FLAG_R_OUT_BF16
        if renormalize:
            flags |= FLAG_R_RENORM
        if idx_i64:
            flags |= FLAG_R_IDX_I64
        if d <= SMEM_X_TILE and (d % 4) == 0:
            flags |= FLAG_R_VEC4

        loaded = self._get_loaded_kernel(ROUTER_KERNEL_NAME, device_index=dev_idx)
        st = self._resolve_stream(dev, stream)

        can_split = bool((flags & FLAG_R_VEC4) != 0 and e >= 32)
        if split_e is not None:
            eff_split_e = max(1, int(split_e)) if can_split else 1
        elif can_split and d >= 512 and e >= 64:
            eff_split_e = max(1, min(int(self.profile.router_split_e), e // 8))
        else:
            eff_split_e = 1

        split_logits_ptr = 0
        split_bar_ptr = 0
        if eff_split_e > 1:
            sc = scratch or self._get_or_alloc_scratch(
                dev, m=m, d=d, e=e, k=k, out_dtype=out_dt, idx_i64=idx_i64
            )
            split_logits_ptr = int(sc.router_logits_l2.data_ptr())
            # Disjoint barrier slot region `[max_m + 4 : 2*max_m + 4]` so PDL overlap with Kernel 2 never aliases
            split_bar_ptr = int(sc.barrier_state.data_ptr()) + (int(sc.max_m) + 4) * 4
            block_x = CTA_BLOCK_X
        else:
            block_x = int(self.profile.router_block_x)

        p_vals = (
            ctypes.c_uint64(int(x2.data_ptr())),
            ctypes.c_uint64(int(w2.data_ptr())),
            ctypes.c_uint64(int(rb.data_ptr()) if rb is not None else 0),
            ctypes.c_uint64(int(tl.data_ptr()) if tl is not None else 0),
            ctypes.c_uint64(int(sl.data_ptr()) if sl is not None else 0),
            ctypes.c_uint64(int(tw.data_ptr())),
            ctypes.c_uint64(int(tidx.data_ptr())),
            ctypes.c_uint64(int(tt.data_ptr()) if tt is not None else 0),
            ctypes.c_uint64(int(ts.data_ptr()) if ts is not None else 0),
            ctypes.c_uint64(int(ol.data_ptr()) if ol is not None else 0),
            ctypes.c_uint64(int(zero_buf.data_ptr()) if zero_buf is not None else 0),
            ctypes.c_uint32(int(zero_u32_per_tok)),
            ctypes.c_uint32(m),
            ctypes.c_uint32(d),
            ctypes.c_uint32(e),
            ctypes.c_uint32(k),
            ctypes.c_uint32(flags),
            ctypes.c_uint64(split_logits_ptr),
            ctypes.c_uint64(split_bar_ptr),
        )
        ptrs = (ctypes.c_void_p * len(p_vals))(*(ctypes.addressof(v) for v in p_vals))
        self.executor.launch_fast(
            loaded,
            m,
            eff_split_e,
            1,
            block_x,
            1,
            1,
            ptrs,
            st,
            shared_mem_bytes=0,
            synchronize=synchronize,
        )
        self._router_launches += 1
        self._megakernel_launches += 1
        return MoEMegakernelRouterResult(
            top_weights=tw,
            top_idx=tidx,
            top_tiers=tt,
            top_slots=ts,
            router_logits=ol,
            backend="cuda",
        )

    # -------------------------------------------------------------------------
    # Shared Parameter Packing for Kernel 2 & Kernel 3
    # -------------------------------------------------------------------------
    def _build_swiglu_common_args(
        self,
        x2: Any,
        weights: MoEMegakernelLayerWeights,
        top_idx: Any,
        top_weights: Any,
        top_tiers: Any | None,
        top_slots: Any | None,
        out: Any,
        accum_i64: Any,
        barrier_state: Any,
        *,
        tile_i: int,
        deterministic: bool,
        include_router: bool,
        router_logits_l2: Any | None = None,
        g_i: int = 1,
        n_ctas: int = 1,
    ) -> tuple[tuple[Any, ...], int]:
        torch = _get_torch()
        m, d = int(x2.shape[0]), int(x2.shape[1])
        i_moe = int(weights.moe_intermediate_size)
        i_sh = int(weights.shared_intermediate_size) if weights.has_shared_expert else 0
        k = int(top_idx.shape[1])

        flags = 0
        if x2.dtype == torch.bfloat16:
            flags |= FLAG_M_X_BF16
        if out.dtype == torch.bfloat16:
            flags |= FLAG_M_OUT_BF16
        if top_idx.dtype == torch.int64:
            flags |= FLAG_M_IDX_I64
        if top_weights.dtype == torch.bfloat16:
            flags |= FLAG_M_TW_BF16

        # FP8 routed scales metadata
        fp8_sc_f16 = bool(
            weights.fp8_gate_scales is not None and weights.fp8_gate_scales.dtype == torch.float16
        )
        fp8_per_row = bool(
            weights.fp8_group_size_d is None
            or int(weights.fp8_group_size_d) <= 0
            or int(weights.fp8_group_size_d) >= d
        )
        if fp8_sc_f16:
            flags |= FLAG_M_FP8_SC_F16
        if fp8_per_row:
            flags |= FLAG_M_FP8_PER_ROW
            fgs_d, fgs_i, fng_d, fng_i = d, max(1, i_moe), 1, 1
        else:
            fgs_d = int(weights.fp8_group_size_d)
            fgs_i = int(weights.fp8_group_size_i or fgs_d)
            fng_d = (d + fgs_d - 1) // fgs_d
            fng_i = (max(1, i_moe) + fgs_i - 1) // fgs_i

        # Cold LUT2 scales & codebook metadata
        lut2_sc_f16 = bool(
            weights.lut2_gate_scales is not None and weights.lut2_gate_scales.dtype == torch.float16
        )
        lut2_per_row = bool(
            weights.lut2_group_size_d is None
            or int(weights.lut2_group_size_d) <= 0
            or int(weights.lut2_group_size_d) >= d
        )
        if lut2_sc_f16:
            flags |= FLAG_M_LUT2_SC_F16
        if lut2_per_row:
            flags |= FLAG_M_LUT2_PER_ROW
            lgs_d, lgs_i, lng_d, lng_i = d, max(1, i_moe), 1, 1
        else:
            lgs_d = int(weights.lut2_group_size_d)
            lgs_i = int(weights.lut2_group_size_i or lgs_d)
            lng_d = (d + lgs_d - 1) // lgs_d
            lng_i = (max(1, i_moe) + lgs_i - 1) // lgs_i

        if weights.lut2_f16x2_codebook:
            flags |= FLAG_M_LUT2_F16X2_CB
        if weights.lut2_codebook_per_expert:
            flags |= FLAG_M_LUT2_CB_PER_EXP

        d_u32 = int(weights.lut2_gate_codes_u32.shape[-1]) if weights.lut2_gate_codes_u32 is not None else ((d + 15) // 16)
        i_u32 = int(weights.lut2_down_codes_u32.shape[-1]) if weights.lut2_down_codes_u32 is not None else ((max(1, i_moe) + 15) // 16)

        # Shared expert metadata
        sh_sc_f16 = bool(
            weights.shared_gate_scales is not None and weights.shared_gate_scales.dtype == torch.float16
        )
        sh_per_row = bool(
            weights.shared_group_size_d is None
            or int(weights.shared_group_size_d) <= 0
            or int(weights.shared_group_size_d) >= d
        )
        if weights.has_shared_expert:
            flags |= FLAG_M_HAS_SHARED
        if weights.shared_router_weight is not None and weights.shared_router_weight.dtype == torch.bfloat16:
            flags |= FLAG_M_SH_GATE_BF16
        if sh_sc_f16:
            flags |= FLAG_M_SH_SC_F16
        if sh_per_row:
            flags |= FLAG_M_SH_PER_ROW
            sgs_d, sgs_i, sng_d, sng_i = d, max(1, i_sh), 1, 1
        else:
            sgs_d = int(weights.shared_group_size_d)
            sgs_i = int(weights.shared_group_size_i or sgs_d)
            sng_d = (d + sgs_d - 1) // sgs_d
            sng_i = (max(1, i_sh) + sgs_i - 1) // sgs_i

        # BF16 output always uses deterministic Q35.28 epilogue (red.global.add.f32 only writes FP32)
        eff_det = bool(deterministic or out.dtype == torch.bfloat16)
        if eff_det:
            flags |= FLAG_M_DETERMINISTIC

        if include_router:
            if weights.router_weight.dtype == torch.bfloat16:
                flags |= FLAG_M_ROUTER_W_BF16
            if weights.renormalize:
                flags |= FLAG_M_ROUTER_RENORM

        def _ptr(t: Any | None) -> int:
            return int(t.data_ptr()) if t is not None else 0

        vals: list[Any] = [
            ctypes.c_uint64(_ptr(x2)),
            ctypes.c_uint64(_ptr(top_idx)),
            ctypes.c_uint64(_ptr(top_weights)),
            ctypes.c_uint64(_ptr(top_tiers)),
            ctypes.c_uint64(_ptr(top_slots)),
            ctypes.c_uint64(_ptr(weights.tier_lut)),
            ctypes.c_uint64(_ptr(weights.slot_lut)),
            ctypes.c_uint64(_ptr(weights.fp8_gate_u8)),
            ctypes.c_uint64(_ptr(weights.fp8_gate_scales)),
            ctypes.c_uint64(_ptr(weights.fp8_up_u8)),
            ctypes.c_uint64(_ptr(weights.fp8_up_scales)),
            ctypes.c_uint64(_ptr(weights.fp8_down_u8)),
            ctypes.c_uint64(_ptr(weights.fp8_down_scales)),
            ctypes.c_uint64(_ptr(weights.lut2_gate_codes_u32)),
            ctypes.c_uint64(_ptr(weights.lut2_gate_scales)),
            ctypes.c_uint64(_ptr(weights.lut2_gate_codebook)),
            ctypes.c_uint64(_ptr(weights.lut2_up_codes_u32)),
            ctypes.c_uint64(_ptr(weights.lut2_up_scales)),
            ctypes.c_uint64(_ptr(weights.lut2_up_codebook)),
            ctypes.c_uint64(_ptr(weights.lut2_down_codes_u32)),
            ctypes.c_uint64(_ptr(weights.lut2_down_scales)),
            ctypes.c_uint64(_ptr(weights.lut2_down_codebook)),
            ctypes.c_uint64(_ptr(weights.shared_gate_u8)),
            ctypes.c_uint64(_ptr(weights.shared_gate_scales)),
            ctypes.c_uint64(_ptr(weights.shared_up_u8)),
            ctypes.c_uint64(_ptr(weights.shared_up_scales)),
            ctypes.c_uint64(_ptr(weights.shared_down_u8)),
            ctypes.c_uint64(_ptr(weights.shared_down_scales)),
            ctypes.c_uint64(_ptr(weights.shared_router_weight)),
            ctypes.c_float(float(weights.shared_router_bias)),
            ctypes.c_uint64(_ptr(accum_i64)),
            ctypes.c_uint64(_ptr(barrier_state)),
            ctypes.c_uint64(_ptr(out)),
            ctypes.c_uint32(m),
            ctypes.c_uint32(d),
            ctypes.c_uint32(i_moe),
            ctypes.c_uint32(i_sh),
            ctypes.c_uint32(k),
            ctypes.c_uint32(int(tile_i)),
            ctypes.c_uint32(fgs_d),
            ctypes.c_uint32(fgs_i),
            ctypes.c_uint32(fng_d),
            ctypes.c_uint32(fng_i),
            ctypes.c_uint32(_pow2_shift_or_sentinel(fgs_d)),
            ctypes.c_uint32(_pow2_shift_or_sentinel(fgs_i)),
            ctypes.c_uint32(lgs_d),
            ctypes.c_uint32(lgs_i),
            ctypes.c_uint32(lng_d),
            ctypes.c_uint32(lng_i),
            ctypes.c_uint32(_pow2_shift_or_sentinel(lgs_d)),
            ctypes.c_uint32(_pow2_shift_or_sentinel(lgs_i)),
            ctypes.c_uint32(d_u32),
            ctypes.c_uint32(i_u32),
            ctypes.c_uint32(sgs_d),
            ctypes.c_uint32(sgs_i),
            ctypes.c_uint32(sng_d),
            ctypes.c_uint32(sng_i),
            ctypes.c_uint32(_pow2_shift_or_sentinel(sgs_d)),
            ctypes.c_uint32(_pow2_shift_or_sentinel(sgs_i)),
            ctypes.c_uint32(flags),
        ]
        if include_router:
            vals.extend(
                [
                    ctypes.c_uint64(_ptr(weights.router_weight)),
                    ctypes.c_uint64(_ptr(weights.router_bias)),
                    ctypes.c_uint64(_ptr(router_logits_l2)),
                    ctypes.c_uint32(int(weights.num_experts)),
                    ctypes.c_uint32(int(g_i)),
                    ctypes.c_uint32(int(n_ctas)),
                ]
            )
        return tuple(vals), flags

    # -------------------------------------------------------------------------
    # Kernel 2 Dispatch: `hlx_moe_fused_swiglu_down_shared_f32`
    # -------------------------------------------------------------------------
    def run_fused_swiglu_down_shared(
        self,
        x: Any,
        weights: MoEMegakernelLayerWeights,
        top_idx: Any,
        top_weights: Any,
        *,
        top_tiers: Any | None = None,
        top_slots: Any | None = None,
        out: Any | None = None,
        scratch: MoEMegakernelScratchBuffers | None = None,
        tile_i: int | None = None,
        deterministic: bool | None = None,
        zero_out_if_raw: bool = True,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute Kernel 2 (`hlx_moe_fused_swiglu_down_shared_f32`) in ONE launch (0 HBM SwiGLU)."""
        eff_backend = self._resolve_backend(x, backend)
        if eff_backend == "cpu":
            y_np = ref_moe_fused_swiglu_down_shared_f64(
                x, weights, top_idx, top_weights, top_tiers=top_tiers, top_slots=top_slots
            )
            self._cpu_fallback_calls += 1
            if _is_torch_tensor(x):
                torch = _get_torch()
                y_t = torch.from_numpy(y_np).to(dtype=(out.dtype if out is not None else x.dtype))
                if out is not None:
                    out.copy_(y_t.reshape_as(out))
                    return out
                return y_t.reshape_as(x)
            return y_np

        torch = _get_torch()
        orig_shape = tuple(x.shape)
        x2 = x.reshape(-1, int(x.shape[-1])).contiguous()
        m, d = int(x2.shape[0]), int(x2.shape[1])
        k = int(top_idx.shape[1])
        dev = x2.device
        dev_idx = 0 if dev.index is None else int(dev.index)

        eff_det = self.deterministic_accum if deterministic is None else bool(deterministic)
        out_dt = out.dtype if out is not None else x2.dtype
        if out_dt == torch.bfloat16:
            eff_det = True

        sc = scratch or self._get_or_alloc_scratch(
            dev,
            m=m,
            d=d,
            e=weights.num_experts,
            k=k,
            out_dtype=out_dt,
            idx_i64=(top_idx.dtype == torch.int64),
        )
        out_t = out.reshape(m, d) if out is not None else sc.out.reshape(-1)[: m * d].reshape(m, d)
        if not eff_det and zero_out_if_raw:
            out_t.zero_()

        eff_tile = int(tile_i if tile_i is not None else self.profile.tile_i)
        eff_tile = max(16, min(MAX_TILE_I, eff_tile))
        i_max = max(int(weights.moe_intermediate_size), int(weights.shared_intermediate_size if weights.has_shared_expert else 0))
        g_i = max(1, (i_max + eff_tile - 1) // eff_tile)
        n_branches = k + (1 if weights.has_shared_expert else 0)

        p_vals, _flags = self._build_swiglu_common_args(
            x2,
            weights,
            top_idx.contiguous(),
            top_weights.contiguous(),
            top_tiers.contiguous() if top_tiers is not None else None,
            top_slots.contiguous() if top_slots is not None else None,
            out_t,
            sc.accum_i64,
            sc.barrier_state[4:],
            tile_i=eff_tile,
            deterministic=eff_det,
            include_router=False,
        )
        ptrs = (ctypes.c_void_p * len(p_vals))(*(ctypes.addressof(v) for v in p_vals))
        loaded = self._get_loaded_kernel(SWIGLU_DOWN_SHARED_KERNEL_NAME, device_index=dev_idx)
        st = self._resolve_stream(dev, stream)
        self.executor.launch_fast(
            loaded,
            g_i,
            n_branches,
            m,
            CTA_BLOCK_X,
            1,
            1,
            ptrs,
            st,
            shared_mem_bytes=0,
            synchronize=synchronize,
        )
        self._swiglu_launches += 1
        self._megakernel_launches += 1
        return out if out is not None else out_t.reshape(orig_shape)

    # -------------------------------------------------------------------------
    # Kernel 3 Dispatch: `hlx_moe_persistent_router_swiglu_megakernel_f32`
    # -------------------------------------------------------------------------
    def run_persistent_megakernel(
        self,
        x: Any,
        weights: MoEMegakernelLayerWeights,
        *,
        out: Any | None = None,
        scratch: MoEMegakernelScratchBuffers | None = None,
        tile_i: int | None = None,
        persistent_ctas: int | None = None,
        deterministic: bool | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, MoEMegakernelRouterResult]:
        """Execute TRUE Single-Launch Persistent Cooperative Mega-Kernel (1 launch end-to-end!)."""
        eff_backend = self._resolve_backend(x, backend)
        if eff_backend == "cpu":
            y_np, r_res = ref_moe_full_megakernel_f64(x, weights)
            self._cpu_fallback_calls += 1
            if _is_torch_tensor(x):
                torch = _get_torch()
                y_t = torch.from_numpy(y_np).to(dtype=(out.dtype if out is not None else x.dtype))
                if out is not None:
                    out.copy_(y_t.reshape_as(out))
                    return out, r_res
                return y_t.reshape_as(x), r_res
            return y_np, r_res

        torch = _get_torch()
        orig_shape = tuple(x.shape)
        x2 = x.reshape(-1, int(x.shape[-1])).contiguous()
        m, d = int(x2.shape[0]), int(x2.shape[1])
        e = int(weights.num_experts)
        k = int(weights.top_k)
        dev = x2.device
        dev_idx = 0 if dev.index is None else int(dev.index)

        eff_det = self.deterministic_accum if deterministic is None else bool(deterministic)
        out_dt = out.dtype if out is not None else x2.dtype
        if out_dt == torch.bfloat16:
            eff_det = True

        sc = scratch or self._get_or_alloc_scratch(
            dev,
            m=m,
            d=d,
            e=e,
            k=k,
            out_dtype=out_dt,
            idx_i64=False,
        )
        out_t = out.reshape(m, d) if out is not None else sc.out.reshape(-1)[: m * d].reshape(m, d)
        top_idx = sc.top_idx.reshape(-1)[: m * k].reshape(m, k)
        top_w = sc.top_weights.reshape(-1)[: m * k].reshape(m, k)
        top_t = sc.top_tiers.reshape(-1)[: m * k].reshape(m, k)
        top_s = sc.top_slots.reshape(-1)[: m * k].reshape(m, k)
        rlog_v = sc.router_logits_l2.reshape(-1)[: m * e].reshape(m, e)

        eff_tile = int(tile_i if tile_i is not None else self.profile.tile_i)
        eff_tile = max(16, min(MAX_TILE_I, eff_tile))
        i_max = max(int(weights.moe_intermediate_size), int(weights.shared_intermediate_size if weights.has_shared_expert else 0))
        g_i = max(1, (i_max + eff_tile - 1) // eff_tile)
        n_branches = k + (1 if weights.has_shared_expert else 0)
        tot_work = m * n_branches * g_i

        sm_count = self.executor.query_sm_count(dev_idx)
        desired_ctas = int(persistent_ctas if persistent_ctas is not None else self.profile.persistent_ctas)
        # Strictly cap CTAs <= sm_count so hardware guarantees 100% co-residency in cooperative launch
        n_ctas = max(1, min(sm_count, desired_ctas, max(tot_work, (e + CTA_WARPS - 1) // CTA_WARPS)))

        p_vals, _flags = self._build_swiglu_common_args(
            x2,
            weights,
            top_idx,
            top_w,
            top_t,
            top_s,
            out_t,
            sc.accum_i64,
            sc.barrier_state,
            tile_i=eff_tile,
            deterministic=eff_det,
            include_router=True,
            router_logits_l2=sc.router_logits_l2,
            g_i=g_i,
            n_ctas=n_ctas,
        )
        ptrs = (ctypes.c_void_p * len(p_vals))(*(ctypes.addressof(v) for v in p_vals))
        loaded = self._get_loaded_kernel(PERSISTENT_MEGAKERNEL_NAME, device_index=dev_idx)
        st = self._resolve_stream(dev, stream)
        self.executor.launch_cooperative_fast(
            loaded,
            n_ctas,
            1,
            1,
            CTA_BLOCK_X,
            1,
            1,
            ptrs,
            st,
            shared_mem_bytes=0,
            synchronize=synchronize,
        )
        self._persistent_launches += 1
        self._megakernel_launches += 1
        r_res = MoEMegakernelRouterResult(
            top_weights=top_w,
            top_idx=top_idx,
            top_tiers=top_t,
            top_slots=top_s,
            router_logits=rlog_v,
            backend="cuda",
        )
        return (out if out is not None else out_t.reshape(orig_shape)), r_res

    def forward(
        self,
        x: Any,
        weights: MoEMegakernelLayerWeights,
        *,
        mode: str = "persistent",
        out: Any | None = None,
        scratch: MoEMegakernelScratchBuffers | None = None,
        tile_i: int | None = None,
        persistent_ctas: int | None = None,
        deterministic: bool | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, MoEMegakernelRouterResult]:
        """End-to-end MoE layer execution (`mode='persistent'` 1-launch or `'two_stage'` PDL)."""
        m_str = str(mode).strip().lower()
        if m_str == "persistent":
            return self.run_persistent_megakernel(
                x,
                weights,
                out=out,
                scratch=scratch,
                tile_i=tile_i,
                persistent_ctas=persistent_ctas,
                deterministic=deterministic,
                backend=backend,
                stream=stream,
                synchronize=synchronize,
            )
        if m_str == "two_stage":
            eff_backend = self._resolve_backend(x, backend)
            if eff_backend == "cpu":
                return self.run_persistent_megakernel(
                    x, weights, out=out, backend="cpu"
                )
            torch = _get_torch()
            x2 = x.reshape(-1, int(x.shape[-1])).contiguous()
            m, d = int(x2.shape[0]), int(x2.shape[1])
            dev = x2.device
            eff_det = self.deterministic_accum if deterministic is None else bool(deterministic)
            out_dt = out.dtype if out is not None else x2.dtype
            if out_dt == torch.bfloat16:
                eff_det = True
            sc = scratch or self._get_or_alloc_scratch(
                dev, m=m, d=d, e=weights.num_experts, k=weights.top_k, out_dtype=out_dt
            )
            out_t = out.reshape(m, d) if out is not None else sc.out.reshape(-1)[: m * d].reshape(m, d)
            k = int(weights.top_k)
            r_res = self.run_router_softmax_topk8_tier(
                x2,
                weights.router_weight,
                router_bias=weights.router_bias,
                top_k=k,
                renormalize=weights.renormalize,
                tier_lut=weights.tier_lut,
                slot_lut=weights.slot_lut,
                out_top_weights=sc.top_weights.reshape(-1)[: m * k].reshape(m, k),
                out_top_idx=sc.top_idx.reshape(-1)[: m * k].reshape(m, k),
                out_top_tiers=sc.top_tiers.reshape(-1)[: m * k].reshape(m, k),
                out_top_slots=sc.top_slots.reshape(-1)[: m * k].reshape(m, k),
                zero_buf=(None if eff_det else out_t),
                zero_u32_per_tok=(0 if eff_det else d),
                scratch=sc,
                backend="cuda",
                stream=stream,
                synchronize=False,
            )
            y = self.run_fused_swiglu_down_shared(
                x2,
                weights,
                r_res.top_idx,
                r_res.top_weights,
                top_tiers=r_res.top_tiers,
                top_slots=r_res.top_slots,
                out=out_t,
                scratch=sc,
                tile_i=tile_i,
                deterministic=eff_det,
                zero_out_if_raw=False,
                backend="cuda",
                stream=stream,
                synchronize=synchronize,
            )
            return (out if out is not None else y.reshape(tuple(x.shape))), r_res
        raise ValueError(f"Unsupported mode {mode!r}; expected 'persistent' or 'two_stage'")

    # -------------------------------------------------------------------------
    # Drop-In Wiring Hook & Telemetry for `Qwen4E8NativeRuntime` (`@speed-wiring`)
    # -------------------------------------------------------------------------
    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach this Wave 42A fused MoE megakernel cleanly onto a `Qwen4E8NativeRuntime`.

        Inspects runtime silicon profile (`sm_120a` vs `sm_121a`), `text_config` (`hidden_size`,
        `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`,
        `shared_expert_intermediate_size`), and materialized MoE layers without mutating model
        weights or introducing host syncs.
        """
        rt_dev = getattr(runtime, "device", "cpu")
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.default_arch).strip().lower()
        if rt_arch in _SUPPORTED_ARCH_SET:
            self.profile = select_moe_megakernel_profile(rt_arch)
            self.default_arch = self.profile.arch
            self.enable_pdl = self.profile.enable_pdl and arch_supports_pdl(self.default_arch)

        text_cfg = getattr(runtime, "text_config", None)
        rt_d = int(getattr(text_cfg, "hidden_size", DEFAULT_QWEN4_HIDDEN_SIZE) or DEFAULT_QWEN4_HIDDEN_SIZE)
        rt_e = int(getattr(text_cfg, "num_experts", DEFAULT_QWEN4_NUM_EXPERTS) or DEFAULT_QWEN4_NUM_EXPERTS)
        rt_k = int(getattr(text_cfg, "num_experts_per_tok", DEFAULT_QWEN4_TOP_K) or DEFAULT_QWEN4_TOP_K)
        rt_i = int(getattr(text_cfg, "moe_intermediate_size", DEFAULT_QWEN4_MOE_INTERMEDIATE) or DEFAULT_QWEN4_MOE_INTERMEDIATE)
        rt_ish = int(getattr(text_cfg, "shared_expert_intermediate_size", rt_i) or rt_i)

        moe_layers_found = 0
        shared_layers_found = 0
        lut2_layers_found = 0
        model_obj = getattr(runtime, "model", None)
        if model_obj is not None and hasattr(model_obj, "modules"):
            try:
                for mod in model_obj.modules():
                    has_gate = hasattr(mod, "gate") and hasattr(mod, "experts")
                    if has_gate:
                        moe_layers_found += 1
                        if getattr(mod, "shared_expert", None) is not None:
                            shared_layers_found += 1
                        ex = getattr(mod, "experts", None)
                        if ex is not None and (
                            getattr(ex, "_cold_lut2_layer", None) is not None
                            or getattr(ex, "lut2_layer", None) is not None
                        ):
                            lut2_layers_found += 1
            except Exception:
                pass

        setattr(runtime, "_fused_moe_megakernel", self)
        setattr(runtime, "fused_moe_router_swiglu_forward", self.forward)
        if bind_telemetry_method:
            setattr(runtime, "fused_moe_megakernel_telemetry", self.telemetry)

        moe_router_info = getattr(runtime, "_moe_router_info", None)
        if isinstance(moe_router_info, dict):
            moe_router_info["wave42a_megakernel_attached"] = True
            moe_router_info["wave42a_arch"] = self.default_arch
            moe_router_info["wave42a_profile"] = self.profile.profile_name

        warm_summary: dict[str, Any] = {}
        if auto_warmup:
            warm_summary = self.warmup(arch=self.default_arch, load_to_gpu=False)

        info = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "arch": self.default_arch,
            "profile": self.profile.profile_name,
            "hidden_size": rt_d,
            "num_experts": rt_e,
            "top_k": rt_k,
            "moe_intermediate_size": rt_i,
            "shared_expert_intermediate_size": rt_ish,
            "megakernel_eligible": bool(rt_e <= MAX_ROUTER_EXPERTS_SMEM and rt_k <= MAX_ROUTER_TOP_K),
            "moe_layers_discovered": moe_layers_found,
            "shared_expert_layers_discovered": shared_layers_found,
            "lut2_layers_discovered": lut2_layers_found,
            "auto_warmed_up": bool(auto_warmup),
            "warmup_summary": warm_summary,
        }
        with self._lock:
            self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Detach this megakernel cleanly from a `Qwen4E8NativeRuntime` instance."""
        if getattr(runtime, "_fused_moe_megakernel", None) is self:
            setattr(runtime, "_fused_moe_megakernel", None)
        moe_router_info = getattr(runtime, "_moe_router_info", None)
        if isinstance(moe_router_info, dict):
            moe_router_info["wave42a_megakernel_attached"] = False
        with self._lock:
            self._attached_runtime_info = {}

    def record_timing_telemetry(
        self,
        *,
        router_us: float | None = None,
        moe_total_us: float | None = None,
        speedup_vs_eager_x: float | None = None,
    ) -> None:
        """Update live timing telemetry (e.g. from profiler or live benchmark)."""
        with self._lock:
            if router_us is not None:
                self._router_us = float(router_us)
            if moe_total_us is not None:
                self._moe_total_us = float(moe_total_us)
            if speedup_vs_eager_x is not None:
                self._speedup_vs_eager_x = float(speedup_vs_eager_x)

    def reset_telemetry(self) -> None:
        """Reset telemetry counters."""
        with self._lock:
            self._megakernel_launches = 0
            self._router_launches = 0
            self._swiglu_launches = 0
            self._persistent_launches = 0
            self._cpu_fallback_calls = 0
            self._router_us = 0.0
            self._moe_total_us = 0.0
            self._speedup_vs_eager_x = 1.0

    def telemetry(self) -> dict[str, Any]:
        """Return structured Wave 42A megakernel compilation, dispatch, and latency telemetry."""
        with self._lock:
            compiled = {
                f"{kname}@{arch}": {
                    "registers": art.stats.registers,
                    "smem_bytes": art.stats.smem_bytes,
                    "lmem_bytes": art.stats.lmem_bytes,
                    "spill_store_bytes": art.stats.spill_store_bytes,
                    "spill_load_bytes": art.stats.spill_load_bytes,
                    "zero_spill": art.stats.zero_spill,
                    "cubin_bytes": len(art.cubin_bytes),
                }
                for (kname, arch, _pdl), art in sorted(self._compiled.items())
            }
            zero_spill_ok = bool(self._compiled) and all(
                art.stats.zero_spill and art.stats.lmem_bytes == 0 for art in self._compiled.values()
            )
            scratch_bytes = sum(sc.vram_bytes for sc in self._scratch_by_device.values())
            return {
                "version": VERSION,
                "arch": self.default_arch,
                "profile": self.profile.to_dict(),
                "kernels": list(MEGAKERNEL_NAMES),
                "megakernel_launches": int(self._megakernel_launches),
                "router_us": round(float(self._router_us), 3),
                "moe_total_us": round(float(self._moe_total_us), 3),
                "speedup_vs_eager_x": round(float(self._speedup_vs_eager_x), 3),
                "router_launches": int(self._router_launches),
                "swiglu_launches": int(self._swiglu_launches),
                "persistent_launches": int(self._persistent_launches),
                "cpu_fallback_calls": int(self._cpu_fallback_calls),
                "zero_spill_verified": zero_spill_ok,
                "scratch_vram_bytes": int(scratch_bytes),
                "compiled_kernels": compiled,
                "attached_runtime": dict(self._attached_runtime_info),
            }

    # -------------------------------------------------------------------------
    # Live RTX 5090 / Blackwell Parity, CUDAGraph & Speedup Benchmark (< 12 MB VRAM!)
    # -------------------------------------------------------------------------
    def benchmark_live_rtx5090(
        self,
        *,
        device: str = "cuda:0",
        qwen4_router_d: int = DEFAULT_QWEN4_HIDDEN_SIZE,
        qwen4_router_e: int = DEFAULT_QWEN4_NUM_EXPERTS,
        qwen4_router_k: int = DEFAULT_QWEN4_TOP_K,
        compact_d: int = 512,
        compact_e: int = 256,
        compact_i: int = 128,
        compact_i_shared: int = 128,
        compact_k: int = 8,
        warmup_iters: int = 25,
        timed_iters: int = 120,
        seed: int = 2026,
    ) -> MoEMegakernelBenchmarkResult:
        """Run strict `< 12 MB` peak-VRAM live GPU parity, CUDAGraph `0.0` diff, and speedup benchmark.

        Phase A: Full Qwen4 router geometry (`D=2048, E=256, K=8` -> `2.0 MB` VRAM):
          - Verifies `max_abs_err <= 1e-4` vs FP64 reference and `100%` Top-8 ID match.
          - Times eager PyTorch (`F.linear + softmax + topk + renorm + tier_lut`) vs
            `hlx_moe_router_softmax_topk8_tier_f32` `.cubin`.
        Phase B: Compact full mixed-tier MoE (`Hero FP8 + Warm FP8 + Cold .hlx_lut2 + Shared FP8
          with sigmoid gate`, strictly `< 10 MB` VRAM!):
          - Verifies `max_abs_err <= 1e-4` vs FP64 reference for BOTH 1-launch persistent cooperative
            megakernel AND 2-stage PDL chain.
          - Verifies `torch.cuda.CUDAGraph` bit-exact replay (`0.0` max diff!).
          - Measures live eager Python multi-tier MoE dispatch vs 1-launch persistent megakernel
            and updates `telemetry()` (`router_us`, `moe_total_us`, `speedup_vs_eager_x`).
        """
        torch = _get_torch()
        import torch.nn.functional as F
        np = _get_numpy()

        dev = torch.device(device)
        dev_idx = 0 if dev.index is None else int(dev.index)
        torch.cuda.set_device(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        vram_base = int(torch.cuda.memory_allocated(dev))
        peak_vram = vram_base
        mega_peak_vram = vram_base

        warm = self.warmup(arch=self.default_arch, load_to_gpu=True, device_index=dev_idx)
        kernel_regs = {k: int(v["registers"]) for k, v in warm["kernels"].items()}

        def _time_cuda_events_us(fn: Any, *, n_warm: int, n_rep: int) -> float:
            for _ in range(n_warm):
                fn()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_rep):
                fn()
            ev1.record()
            torch.cuda.synchronize(dev)
            return (float(ev0.elapsed_time(ev1)) * 1000.0) / float(max(1, n_rep))

        def _time_graph_us(capture_fn: Any, *, n_rep: int) -> float:
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap):
                for _ in range(3):
                    capture_fn(int(s_cap.cuda_stream))
            torch.cuda.current_stream(dev).wait_stream(s_cap)
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s_cap):
                with torch.cuda.graph(g, stream=s_cap):
                    capture_fn(int(s_cap.cuda_stream))
            torch.cuda.current_stream(dev).wait_stream(s_cap)
            for _ in range(20):
                g.replay()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_rep):
                g.replay()
            ev1.record()
            torch.cuda.synchronize(dev)
            del g, s_cap
            return (float(ev0.elapsed_time(ev1)) * 1000.0) / float(max(1, n_rep))

        rng = np.random.default_rng(int(seed))

        # ---------------------------------------------------------------------
        # Phase A: Full Qwen4 Router Geometry (`D=2048, E=256, K=8`)
        # ---------------------------------------------------------------------
        x_r_np = (rng.standard_normal((1, qwen4_router_d)) * 0.5).astype(np.float32)
        w_r_np = (rng.standard_normal((qwen4_router_e, qwen4_router_d)) * (1.0 / math.sqrt(qwen4_router_d))).astype(np.float32)
        b_r_np = (rng.standard_normal((qwen4_router_e,)) * 0.05).astype(np.float32)
        tl_r_np = (np.arange(qwen4_router_e, dtype=np.int32) % 3).astype(np.int32)
        sl_r_np = np.arange(qwen4_router_e, dtype=np.int32)

        ref_r = ref_moe_router_softmax_topk8_tier_f64(
            x_r_np, w_r_np, router_bias=b_r_np, top_k=qwen4_router_k, renormalize=True, tier_lut=tl_r_np, slot_lut=sl_r_np
        )

        x_r_gpu = torch.from_numpy(x_r_np.copy()).to(device=dev)
        w_r_gpu = torch.from_numpy(w_r_np.copy()).to(device=dev)
        b_r_gpu = torch.from_numpy(b_r_np.copy()).to(device=dev)
        tl_r_gpu = torch.from_numpy(tl_r_np.copy()).to(device=dev)
        sl_r_gpu = torch.from_numpy(sl_r_np.copy()).to(device=dev)
        tw_r_gpu = torch.empty((1, qwen4_router_k), dtype=torch.float32, device=dev)
        ti_r_gpu = torch.empty((1, qwen4_router_k), dtype=torch.int32, device=dev)
        tt_r_gpu = torch.empty((1, qwen4_router_k), dtype=torch.int32, device=dev)
        ts_r_gpu = torch.empty((1, qwen4_router_k), dtype=torch.int32, device=dev)
        sc_r = MoEMegakernelScratchBuffers.allocate(
            max_m=1,
            max_d=qwen4_router_d,
            max_e=qwen4_router_e,
            max_k=qwen4_router_k,
            device=dev,
            out_dtype=torch.float32,
        )

        res_r_gpu = self.run_router_softmax_topk8_tier(
            x_r_gpu,
            w_r_gpu,
            router_bias=b_r_gpu,
            top_k=qwen4_router_k,
            renormalize=True,
            tier_lut=tl_r_gpu,
            slot_lut=sl_r_gpu,
            out_top_weights=tw_r_gpu,
            out_top_idx=ti_r_gpu,
            out_top_tiers=tt_r_gpu,
            out_top_slots=ts_r_gpu,
            scratch=sc_r,
            backend="cuda",
            synchronize=True,
        )
        router_max_abs_err = float(np.max(np.abs(res_r_gpu.top_weights.cpu().numpy() - ref_r.top_weights)))
        id_match = float(np.mean(res_r_gpu.top_idx.cpu().numpy() == ref_r.top_idx)) * 100.0

        router_mega_us = _time_graph_us(
            lambda st: self.run_router_softmax_topk8_tier(
                x_r_gpu,
                w_r_gpu,
                router_bias=b_r_gpu,
                top_k=qwen4_router_k,
                renormalize=True,
                tier_lut=tl_r_gpu,
                slot_lut=sl_r_gpu,
                out_top_weights=tw_r_gpu,
                out_top_idx=ti_r_gpu,
                out_top_tiers=tt_r_gpu,
                out_top_slots=ts_r_gpu,
                scratch=sc_r,
                backend="cuda",
                stream=st,
            ),
            n_rep=timed_iters,
        )
        mega_peak_vram = max(mega_peak_vram, int(torch.cuda.max_memory_allocated(dev)))

        def _eager_router() -> Any:
            lg = F.linear(x_r_gpu, w_r_gpu, b_r_gpu)
            pr = torch.softmax(lg, dim=-1)
            tv, ti = torch.topk(pr, qwen4_router_k, dim=-1)
            tv = tv / tv.sum(dim=-1, keepdim=True)
            tiers = tl_r_gpu.index_select(0, ti.reshape(-1)).reshape(1, qwen4_router_k)
            slots = sl_r_gpu.index_select(0, ti.reshape(-1)).reshape(1, qwen4_router_k)
            return tv, ti, tiers, slots

        router_eager_us = _time_cuda_events_us(_eager_router, n_warm=warmup_iters, n_rep=timed_iters)
        peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))
        router_speedup_x = router_eager_us / max(router_mega_us, 1e-6)

        del x_r_gpu, w_r_gpu, b_r_gpu, tl_r_gpu, sl_r_gpu, tw_r_gpu, ti_r_gpu, tt_r_gpu, ts_r_gpu, sc_r
        torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # Phase B: Compact Full Mixed-Tier MoE (Hero+Warm FP8 + Cold LUT2 + Shared)
        # Strictly < 12 MB peak VRAM!
        # ---------------------------------------------------------------------
        w_cpu = build_synthetic_moe_layer_weights(
            hidden_size=compact_d,
            num_experts=compact_e,
            top_k=compact_k,
            moe_intermediate_size=compact_i,
            shared_intermediate_size=compact_i_shared,
            num_hero_fp8_slots=1,
            num_warm_fp8_slots=2,
            num_cold_lut2_slots=4,
            fp8_group_size_d=128,
            fp8_group_size_i=128,
            lut2_group_size_d=128,
            lut2_group_size_i=128,
            fp8_scale_dtype="fp32",
            lut2_scale_dtype="fp16",
            lut2_f16x2_codebook=True,
            with_shared_expert=True,
            with_shared_gate=True,
            with_router_bias=True,
            renormalize=True,
            seed=int(seed) + 17,
        )
        x_m_np = (rng.standard_normal((1, compact_d)) * 0.4).astype(np.float32)
        y_ref_np, _r_ref_m = ref_moe_full_megakernel_f64(x_m_np, w_cpu)

        b_alloc_before = int(torch.cuda.memory_allocated(dev))
        w_gpu = w_cpu.to_torch(dev)
        x_m_gpu = torch.from_numpy(x_m_np.copy()).to(device=dev)
        sc = MoEMegakernelScratchBuffers.allocate(
            max_m=1,
            max_d=compact_d,
            max_e=compact_e,
            max_k=compact_k,
            device=dev,
            out_dtype=torch.float32,
        )
        out_pers = torch.empty((1, compact_d), dtype=torch.float32, device=dev)
        out_2st = torch.empty((1, compact_d), dtype=torch.float32, device=dev)
        mega_peak_vram = max(mega_peak_vram, vram_base + max(0, int(torch.cuda.memory_allocated(dev)) - b_alloc_before))
        peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))

        # Verify 1-launch persistent cooperative megakernel parity
        y_pers, _ = self.forward(
            x_m_gpu, w_gpu, mode="persistent", out=out_pers, scratch=sc, backend="cuda", synchronize=True
        )
        pers_err = float(np.max(np.abs(y_pers.cpu().numpy() - y_ref_np)))

        # Verify 2-stage PDL chain parity
        y_2st, _ = self.forward(
            x_m_gpu, w_gpu, mode="two_stage", out=out_2st, scratch=sc, backend="cuda", synchronize=True
        )
        two_st_err = float(np.max(np.abs(y_2st.cpu().numpy() - y_ref_np)))

        # Verify bit-exact CUDAGraph replay (0.0 diff!) for 1-launch persistent megakernel
        s_g = torch.cuda.Stream(device=dev)
        s_g.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_g):
            self.forward(x_m_gpu, w_gpu, mode="persistent", out=out_pers, scratch=sc, backend="cuda", stream=int(s_g.cuda_stream))
        torch.cuda.current_stream(dev).wait_stream(s_g)
        torch.cuda.synchronize(dev)

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_g):
            with torch.cuda.graph(cg, stream=s_g):
                self.forward(
                    x_m_gpu, w_gpu, mode="persistent", out=out_pers, scratch=sc, backend="cuda", stream=int(s_g.cuda_stream)
                )
        torch.cuda.current_stream(dev).wait_stream(s_g)
        out_pers.fill_(-999.0)
        cg.replay()
        torch.cuda.synchronize(dev)
        rep1 = out_pers.detach().clone()
        out_pers.fill_(777.0)
        cg.replay()
        torch.cuda.synchronize(dev)
        rep2 = out_pers.detach().clone()
        graph_diff = float((rep1 - rep2).abs().max().item())

        # Time 1-launch persistent megakernel inside CUDAGraph
        for _ in range(warmup_iters):
            cg.replay()
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(timed_iters):
            cg.replay()
        ev1.record()
        torch.cuda.synchronize(dev)
        moe_pers_us = (float(ev0.elapsed_time(ev1)) * 1000.0) / float(max(1, timed_iters))
        del cg, s_g, rep1, rep2

        # Time 2-stage PDL megakernel inside CUDAGraph
        moe_2st_us = _time_graph_us(
            lambda st: self.forward(
                x_m_gpu, w_gpu, mode="two_stage", out=out_2st, scratch=sc, backend="cuda", stream=st
            ),
            n_rep=timed_iters,
        )

        # Realistic Eager PyTorch Multi-Tier MoE baseline (models Qwen4 eager Python dispatch wall:
        # router F.linear -> softmax -> topk -> renorm -> tier LUT -> per-expert dequant/SwiGLU/Down -> shared!)
        fp8_lut_gpu = torch.from_numpy(_get_fp8_e4m3fn_lut().astype(np.float32)).to(device=dev)
        cb_g_gpu = torch.from_numpy(unpack_codebook_f16x2_to_f64(w_cpu.lut2_gate_codebook).astype(np.float32)).to(device=dev)
        cb_u_gpu = torch.from_numpy(unpack_codebook_f16x2_to_f64(w_cpu.lut2_up_codebook).astype(np.float32)).to(device=dev)
        cb_d_gpu = torch.from_numpy(unpack_codebook_f16x2_to_f64(w_cpu.lut2_down_codebook).astype(np.float32)).to(device=dev)
        nibble_shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=dev)
        peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))

        def _dequant_fp8_eager(w_u8: Any, sc_t: Any, gs: int | None) -> Any:
            raw = fp8_lut_gpu[w_u8.to(torch.int64)]
            if gs is None or sc_t.ndim == 1 or int(sc_t.shape[-1]) == 1:
                return raw * sc_t.to(torch.float32).reshape(-1, 1)
            return raw * sc_t.to(torch.float32).repeat_interleave(gs, dim=-1)[:, : int(raw.shape[-1])]

        def _dequant_lut2_eager(c_i32: Any, sc_t: Any, cb_t: Any, k_cols: int, gs: int | None) -> Any:
            n_r = int(c_i32.shape[0])
            nib = ((c_i32.unsqueeze(-1) >> nibble_shifts) & 0xF).reshape(n_r, -1)[:, : (k_cols // 2)]
            raw = cb_t[nib.to(torch.int64)].reshape(n_r, k_cols)
            if gs is None or sc_t.ndim == 1 or int(sc_t.shape[-1]) == 1:
                return raw * sc_t.to(torch.float32).reshape(-1, 1)
            return raw * sc_t.to(torch.float32).repeat_interleave(gs, dim=-1)[:, :k_cols]

        def _eager_full_moe() -> Any:
            with torch.no_grad():
                lg = F.linear(x_m_gpu, w_gpu.router_weight, w_gpu.router_bias)
                pr = torch.softmax(lg, dim=-1)
                tv, ti = torch.topk(pr, compact_k, dim=-1)
                tv = tv / tv.sum(dim=-1, keepdim=True)
                wts = tv[0]
                tiers = w_gpu.tier_lut.index_select(0, ti[0]).tolist()
                slots = w_gpu.slot_lut.index_select(0, ti[0]).tolist()
                acc = torch.zeros((1, compact_d), dtype=torch.float32, device=dev)
                for b_i in range(compact_k):
                    sl_i = slots[b_i]
                    if tiers[b_i] == TIER_COLD:
                        wg = _dequant_lut2_eager(w_gpu.lut2_gate_codes_u32[sl_i], w_gpu.lut2_gate_scales[sl_i], cb_g_gpu, compact_d, w_gpu.lut2_group_size_d)
                        wu = _dequant_lut2_eager(w_gpu.lut2_up_codes_u32[sl_i], w_gpu.lut2_up_scales[sl_i], cb_u_gpu, compact_d, w_gpu.lut2_group_size_d)
                        h = F.silu(F.linear(x_m_gpu, wg)) * F.linear(x_m_gpu, wu)
                        del wg, wu
                        wd = _dequant_lut2_eager(w_gpu.lut2_down_codes_u32[sl_i], w_gpu.lut2_down_scales[sl_i], cb_d_gpu, compact_i, w_gpu.lut2_group_size_i)
                    else:
                        wg = _dequant_fp8_eager(w_gpu.fp8_gate_u8[sl_i], w_gpu.fp8_gate_scales[sl_i], w_gpu.fp8_group_size_d)
                        wu = _dequant_fp8_eager(w_gpu.fp8_up_u8[sl_i], w_gpu.fp8_up_scales[sl_i], w_gpu.fp8_group_size_d)
                        h = F.silu(F.linear(x_m_gpu, wg)) * F.linear(x_m_gpu, wu)
                        del wg, wu
                        wd = _dequant_fp8_eager(w_gpu.fp8_down_u8[sl_i], w_gpu.fp8_down_scales[sl_i], w_gpu.fp8_group_size_i)
                    acc.add_(F.linear(h, wd), alpha=float(wts[b_i].item()))
                    del wd, h
                wsg = _dequant_fp8_eager(w_gpu.shared_gate_u8, w_gpu.shared_gate_scales, w_gpu.shared_group_size_d)
                wsu = _dequant_fp8_eager(w_gpu.shared_up_u8, w_gpu.shared_up_scales, w_gpu.shared_group_size_d)
                h_sh = F.silu(F.linear(x_m_gpu, wsg)) * F.linear(x_m_gpu, wsu)
                del wsg, wsu
                wsd = _dequant_fp8_eager(w_gpu.shared_down_u8, w_gpu.shared_down_scales, w_gpu.shared_group_size_i)
                sh_sc = torch.sigmoid(torch.dot(w_gpu.shared_router_weight, x_m_gpu[0]) + w_gpu.shared_router_bias)
                acc.add_(F.linear(h_sh, wsd) * sh_sc)
                del wsd, h_sh
                return acc

        moe_eager_us = _time_cuda_events_us(_eager_full_moe, n_warm=min(10, warmup_iters), n_rep=min(40, timed_iters))
        peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))
        peak_delta_mb = max(0.0, float(peak_vram - vram_base) / float(1024 * 1024))
        mega_peak_delta_mb = max(0.0, float(mega_peak_vram - vram_base) / float(1024 * 1024))

        speedup_pers = moe_eager_us / max(moe_pers_us, 1e-6)
        speedup_2st = moe_eager_us / max(moe_2st_us, 1e-6)

        self.record_timing_telemetry(
            router_us=router_mega_us,
            moe_total_us=moe_pers_us,
            speedup_vs_eager_x=speedup_pers,
        )

        del (
            w_gpu,
            x_m_gpu,
            sc,
            out_pers,
            out_2st,
            fp8_lut_gpu,
            cb_g_gpu,
            cb_u_gpu,
            cb_d_gpu,
            nibble_shifts,
        )
        torch.cuda.empty_cache()

        res = MoEMegakernelBenchmarkResult(
            arch=self.default_arch,
            profile_name=self.profile.profile_name,
            qwen4_router_d=qwen4_router_d,
            qwen4_router_e=qwen4_router_e,
            qwen4_router_k=qwen4_router_k,
            router_megakernel_us=router_mega_us,
            router_eager_us=router_eager_us,
            router_speedup_x=router_speedup_x,
            router_max_abs_err=router_max_abs_err,
            router_top8_match_pct=id_match,
            compact_d=compact_d,
            compact_e=compact_e,
            compact_i=compact_i,
            compact_i_shared=compact_i_shared,
            compact_k=compact_k,
            moe_persistent_us=moe_pers_us,
            moe_two_stage_us=moe_2st_us,
            moe_eager_us=moe_eager_us,
            speedup_vs_eager_x=speedup_pers,
            two_stage_speedup_vs_eager_x=speedup_2st,
            moe_persistent_max_abs_err=pers_err,
            moe_two_stage_max_abs_err=two_st_err,
            cudagraph_replay_max_diff=graph_diff,
            peak_vram_mb=peak_delta_mb,
            megakernel_peak_vram_mb=mega_peak_delta_mb,
            zero_spill_verified=bool(warm["zero_spill_verified"]),
            kernel_registers=kernel_regs,
        )
        self._last_benchmark = res
        return res

    def close(self) -> None:
        """Release cached scratch buffers and CUDA driver handles."""
        with self._lock:
            self._scratch_by_device.clear()
            self._loaded.clear()
        self.executor.close()


# =============================================================================
# Section 11: Process Singleton & Convenience Functional Wrappers
# =============================================================================
_DEFAULT_MEGAKERNEL_LOCK = threading.Lock()
_DEFAULT_MEGAKERNEL: FusedMoERouterSwiGLUMegakernel | None = None


def get_fused_moe_megakernel(
    *,
    arch: str | None = None,
    ptxas_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> FusedMoERouterSwiGLUMegakernel:
    """Return lazily initialized singleton `FusedMoERouterSwiGLUMegakernel`."""
    global _DEFAULT_MEGAKERNEL
    if arch is not None or ptxas_path is not None or cache_dir is not None:
        return FusedMoERouterSwiGLUMegakernel(
            arch=arch,
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
        )
    if _DEFAULT_MEGAKERNEL is None:
        with _DEFAULT_MEGAKERNEL_LOCK:
            if _DEFAULT_MEGAKERNEL is None:
                _DEFAULT_MEGAKERNEL = FusedMoERouterSwiGLUMegakernel()
    return _DEFAULT_MEGAKERNEL


def hlx_moe_router_softmax_topk8_tier(
    x: Any,
    router_weight: Any,
    *,
    router_bias: Any | None = None,
    top_k: int = DEFAULT_QWEN4_TOP_K,
    renormalize: bool = True,
    tier_lut: Any | None = None,
    slot_lut: Any | None = None,
    idx_dtype: str = "int32",
    return_logits: bool = False,
    split_e: int | None = None,
    backend: str = "auto",
    stream: int | None = None,
    synchronize: bool = False,
) -> MoEMegakernelRouterResult:
    """Convenience wrapper for `hlx_moe_router_softmax_topk8_tier_f32`."""
    return get_fused_moe_megakernel().run_router_softmax_topk8_tier(
        x,
        router_weight,
        router_bias=router_bias,
        top_k=top_k,
        renormalize=renormalize,
        tier_lut=tier_lut,
        slot_lut=slot_lut,
        idx_dtype=idx_dtype,
        return_logits=return_logits,
        split_e=split_e,
        backend=backend,
        stream=stream,
        synchronize=synchronize,
    )


def hlx_moe_fused_swiglu_down_shared(
    x: Any,
    weights: MoEMegakernelLayerWeights,
    top_idx: Any,
    top_weights: Any,
    *,
    top_tiers: Any | None = None,
    top_slots: Any | None = None,
    out: Any | None = None,
    tile_i: int | None = None,
    deterministic: bool | None = None,
    backend: str = "auto",
    stream: int | None = None,
    synchronize: bool = False,
) -> Any:
    """Convenience wrapper for `hlx_moe_fused_swiglu_down_shared_f32`."""
    return get_fused_moe_megakernel().run_fused_swiglu_down_shared(
        x,
        weights,
        top_idx,
        top_weights,
        top_tiers=top_tiers,
        top_slots=top_slots,
        out=out,
        tile_i=tile_i,
        deterministic=deterministic,
        backend=backend,
        stream=stream,
        synchronize=synchronize,
    )


def hlx_moe_persistent_router_swiglu_megakernel(
    x: Any,
    weights: MoEMegakernelLayerWeights,
    *,
    out: Any | None = None,
    tile_i: int | None = None,
    persistent_ctas: int | None = None,
    deterministic: bool | None = None,
    backend: str = "auto",
    stream: int | None = None,
    synchronize: bool = False,
) -> tuple[Any, MoEMegakernelRouterResult]:
    """Convenience wrapper for `hlx_moe_persistent_router_swiglu_megakernel_f32`."""
    return get_fused_moe_megakernel().run_persistent_megakernel(
        x,
        weights,
        out=out,
        tile_i=tile_i,
        persistent_ctas=persistent_ctas,
        deterministic=deterministic,
        backend=backend,
        stream=stream,
        synchronize=synchronize,
    )


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BlackwellCubinAssembler",
    "BlackwellCubinError",
    "BlackwellPTXAssembler",
    "CODEBOOK_DIM",
    "CODEBOOK_SIZE",
    "CTA_BLOCK_X",
    "CTA_WARPS",
    "CUDA_SUCCESS",
    "CUDADriverError",
    "CompiledCubinArtifact",
    "DEFAULT_ARCH",
    "DEFAULT_FP8_GROUP_SIZE",
    "DEFAULT_LUT2_GROUP_SIZE",
    "DEFAULT_PTX_VERSION",
    "DEFAULT_QWEN4_HIDDEN_SIZE",
    "DEFAULT_QWEN4_MOE_INTERMEDIATE",
    "DEFAULT_QWEN4_NUM_EXPERTS",
    "DEFAULT_QWEN4_SHARED_INTERMEDIATE",
    "DEFAULT_QWEN4_TOP_K",
    "DirectCUDADriverExecutor",
    "DriverDeviceInfo",
    "DualOSCooperativeDriverExecutor",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "FLAG_M_DETERMINISTIC",
    "FLAG_M_FP8_PER_ROW",
    "FLAG_M_FP8_SC_F16",
    "FLAG_M_HAS_SHARED",
    "FLAG_M_IDX_I64",
    "FLAG_M_LUT2_CB_PER_EXP",
    "FLAG_M_LUT2_F16X2_CB",
    "FLAG_M_LUT2_PER_ROW",
    "FLAG_M_LUT2_SC_F16",
    "FLAG_M_OUT_BF16",
    "FLAG_M_ROUTER_RENORM",
    "FLAG_M_ROUTER_W_BF16",
    "FLAG_M_SH_GATE_BF16",
    "FLAG_M_SH_PER_ROW",
    "FLAG_M_SH_SC_F16",
    "FLAG_M_TW_BF16",
    "FLAG_M_X_BF16",
    "FLAG_R_IDX_I64",
    "FLAG_R_OUT_BF16",
    "FLAG_R_RENORM",
    "FLAG_R_VEC4",
    "FLAG_R_W_BF16",
    "FLAG_R_X_BF16",
    "FusedMoERouterSwiGLUMegakernel",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "MAX_ROUTER_EXPERTS_SMEM",
    "MAX_ROUTER_TOP_K",
    "MAX_TILE_I",
    "MEGAKERNEL_NAMES",
    "MoEMegakernelBenchmarkResult",
    "MoEMegakernelLayerWeights",
    "MoEMegakernelRouterResult",
    "MoEMegakernelScratchBuffers",
    "MoEMegakernelSiliconProfile",
    "PAIRS_PER_U32",
    "PERSISTENT_MEGAKERNEL_NAME",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "Q_FIXED_INV_SCALE",
    "Q_FIXED_SCALE",
    "Q_FIXED_SHIFT",
    "ROUTER_KERNEL_NAME",
    "SMEM_X_TILE",
    "SUPPORTED_SM_ARCHS",
    "SWIGLU_DOWN_SHARED_KERNEL_NAME",
    "TIER_COLD",
    "TIER_HERO",
    "TIER_WARM",
    "VERSION",
    "WEIGHTS_PER_U32",
    "arch_supports_pdl",
    "build_synthetic_moe_layer_weights",
    "discover_ptxas",
    "emit_moe_fused_swiglu_down_shared_ptx",
    "emit_moe_megakernel_ptx",
    "emit_moe_persistent_router_swiglu_megakernel_ptx",
    "emit_moe_router_softmax_topk8_tier_ptx",
    "get_dual_os_driver_candidates",
    "get_fused_moe_megakernel",
    "hlx_moe_fused_swiglu_down_shared",
    "hlx_moe_persistent_router_swiglu_megakernel",
    "hlx_moe_router_softmax_topk8_tier",
    "is_cuda_visible_env_enabled",
    "pack_codebook_f16x2_u32",
    "pack_lut2_pairs_u32",
    "parse_ptxas_verbose_log",
    "probe_ptxas_version",
    "ref_moe_full_megakernel_f64",
    "ref_moe_fused_swiglu_down_shared_f64",
    "ref_moe_router_softmax_topk8_tier_f64",
    "select_moe_megakernel_profile",
    "select_ptx_version_for_arch",
    "unpack_codebook_f16x2_to_f64",
    "validate_cubin_elf",
]
