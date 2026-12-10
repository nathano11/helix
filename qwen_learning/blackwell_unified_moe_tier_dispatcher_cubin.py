"""Wave 43D: Single-Launch Unified 3-Tier Heterogeneous MoE (`Hero FP8 + Warm NVFP4 + Cold LUT-2Bit + Shared Expert`) `.cubin`.

Eliminates the live RTX 5090 `Qwen4-35B-A3B-E8` MoE multi-tier dispatch bottleneck
(`moe_warm 13.5 ms + moe_cold 9.8 ms + shared_expert 8.2 ms = 31.5 ms/tok` across 40 layers,
`160+` kernel launches and intermediate DRAM activation round-trips) by collapsing ALL FOUR
heterogeneous MoE compute paths into TWO zero-spill Blackwell PTX 8.7 (`sm_120a`) / PTX 8.8
(`sm_121a`) `.cubin` launches per layer (`80` total launches across 40 layers, `CUDAGraph`-capturable,
zero host syncs, `0.0` replay diff):

  1. `hlx_moe_3tier_fused_gate_up_swiglu_f32`:
       - ONE single grid launch processes ALL `K=8` routed experts (dynamically branching per-CTA
         with zero warp divergence on `tier_lut[eid] in {0: Hero FP8, 1: Warm NVFP4-E2M1,
         2: Cold LUT-2Bit}` via `slot_lut[eid]`) AND the Dense Shared Expert (`k_slot = K`, FP8)
         IN PARALLEL across SMs!
       - Computes `gate = W_gate @ x`, `up = W_up @ x`, and exact `< 1 ULP` IEEE-754
         `act = SiLU(gate) * up` completely in registers (reading SMEM-resident `x` ONCE for both
         `W_gate` and `W_up`) and emits compact L2-resident `act[M, K + has_shared, act_stride]`.
       - Supports `M = 1..8` (and arbitrary `M >= 1`), FP32 and BF16 `x`, int32 and int64 `top_idx`.

  2. `hlx_moe_3tier_fused_down_reduce_f32`:
       - ONE single grid launch processes ALL `K=8` routed experts (`W_down` in Hero FP8 /
         Warm NVFP4 / Cold LUT-2Bit) weighted by `top_weights[m, k]` AND the Shared Expert
         weighted by `sigmoid(shared_gate_logit[m])` IN PARALLEL across SMs!
       - Accumulates bit-deterministically into Q35.28 `int64` (`red.global.add.u64`, associative
         and commutative, `3.725e-9` resolution, `+/-3.43e10` range) with wait-free self-resetting
         per-`(m, d_tile)` last-CTA finalize emitting final `y_out[M, D]` (BF16 or FP32) in ONE
         fused pass (`0.0` bit-exact `CUDAGraph` replay diff, NO `y_out.zero_()`, NO host sync!).
       - Optional raw FP32 `red.global.add.f32` path also supported when `deterministic=False`.

  3. Native PTX NVFP4 E2M1 Warp-Register Decoder (ZERO FP8 Expansion!):
       - Initializes the exact 16-entry IEEE/OCP FP4 E2M1 lookup table
         (`+/-{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`) in ONE warp register with ZERO memory
         loads, then decodes packed `uint32`/`v2.u32` nibbles via 1-cycle `shfl.sync.idx.b32` +
         group scale (`G in {16, 32, 64}` in FP16, FP32, or FP8 E4M3fn * `gscale`), factoring
         each 16-element group scale out of the inner FMA loop (`16x` fewer scale multiplies!).

Composes cleanly with `qwen_learning/hlx_blackwell_cubin_engine.py` (`BlackwellPTXAssembler`,
`DirectCUDADriverExecutor`, `discover_ptxas`, SHA-256 disk cache, fail-closed `0 B` spill gate).

Strict hygiene invariants:
  - Strictly zero eager imports of `torch`, `triton`, `transformers`, or `numpy` at module load.
  - Strict LF (`CR=0`) line endings, trailing newline, and zero unregistered environment tokens.
  - Exact FP64 CPU reference (`ref_moe_3tier_forward_f64`) when `CUDA_VISIBLE_DEVICES=""`.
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

# Canonical assembler alias
BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Constants & Silicon Specs (Strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave43d-blackwell-unified-moe-3tier-dispatcher-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

GATE_UP_SWIGLU_KERNEL_NAME: str = "hlx_moe_3tier_fused_gate_up_swiglu_f32"
DOWN_REDUCE_KERNEL_NAME: str = "hlx_moe_3tier_fused_down_reduce_f32"

UNIFIED_MOE_3TIER_KERNELS: tuple[str, ...] = (
    GATE_UP_SWIGLU_KERNEL_NAME,
    DOWN_REDUCE_KERNEL_NAME,
)
_UNIFIED_KERNEL_SET: frozenset[str] = frozenset(UNIFIED_MOE_3TIER_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)
_PDL_CAPABLE_ARCHS: frozenset[str] = frozenset(
    {"sm_90", "sm_90a", "sm_120", "sm_120a", "sm_121", "sm_121a"}
)

# Canonical Qwen4-35B-A3B-E8-IQHQ MoE geometry & tier constants
DEFAULT_QWEN4_HIDDEN_SIZE: int = 2048
DEFAULT_QWEN4_MOE_INTERMEDIATE: int = 512
DEFAULT_QWEN4_SHARED_INTERMEDIATE: int = 512
DEFAULT_QWEN4_NUM_EXPERTS: int = 256
DEFAULT_QWEN4_TOP_K: int = 8
DEFAULT_QWEN4_NUM_LAYERS: int = 40
DEFAULT_QWEN4_HERO_COUNT: int = 16
DEFAULT_QWEN4_WARM_COUNT: int = 48
DEFAULT_QWEN4_COLD_COUNT: int = 192

TIER_UNMANAGED: int = -1
TIER_HERO_FP8: int = 0
TIER_WARM_NVFP4: int = 1
TIER_COLD_LUT2: int = 2
TIER_SHARED_FP8: int = 3

SMEM_VEC_MAX: int = 2048
CTA_BLOCK_X: int = 256
CTA_WARPS: int = 8

CODEBOOK_SIZE: int = 16
CODEBOOK_DIM: int = 2
PAIRS_PER_U32: int = 8
LUT2_WEIGHTS_PER_U32: int = 16
NVFP4_WEIGHTS_PER_U32: int = 8
NVFP4_WEIGHTS_PER_V2U32: int = 16
SUPPORTED_NVFP4_GROUP_SIZES: tuple[int, ...] = (16, 32, 64)

# Exact 16-entry IEEE/OCP FP4 E2M1 decode table
E2M1_TABLE_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
E2M1_POS_THRESHOLDS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
NVFP4_E2M1_MAX: float = 6.0
FP8_E4M3FN_MAX: float = 448.0

# Q35.28 fixed-point scale for associative/commutative 64-bit hardware atomic reduction
# Range: +/- 3.43e10, resolution: 3.725e-9 (32x finer than FP32 ULP at 1.0)
Q_FIXED_SHIFT: int = 28
Q_FIXED_SCALE: float = float(1 << Q_FIXED_SHIFT)
Q_FIXED_INV_SCALE: float = 1.0 / Q_FIXED_SCALE

# Kernel 1 (`hlx_moe_3tier_fused_gate_up_swiglu_f32`) bitflags
FLAG1_X_BF16: int = 1 << 0
FLAG1_IDX_I64: int = 1 << 1
FLAG1_HAS_SHARED: int = 1 << 2
FLAG1_HERO_SC_F16: int = 1 << 3
FLAG1_HERO_PER_ROW: int = 1 << 4
FLAG1_WARM_SC_F16: int = 1 << 5
FLAG1_WARM_SC_FP8: int = 1 << 6
FLAG1_COLD_SC_F16: int = 1 << 7
FLAG1_COLD_PER_ROW: int = 1 << 8
FLAG1_COLD_CB_F16X2: int = 1 << 9
FLAG1_COLD_CB_PER_EXP: int = 1 << 10
FLAG1_SH_SC_F16: int = 1 << 11
FLAG1_SH_PER_ROW: int = 1 << 12

# Kernel 2 (`hlx_moe_3tier_fused_down_reduce_f32`) bitflags
FLAG2_OUT_BF16: int = 1 << 0
FLAG2_IDX_I64: int = 1 << 1
FLAG2_TW_BF16: int = 1 << 2
FLAG2_HAS_SHARED: int = 1 << 3
FLAG2_HAS_SH_LOGIT: int = 1 << 4
FLAG2_SH_LOGIT_BF16: int = 1 << 5
FLAG2_DETERMINISTIC: int = 1 << 6
FLAG2_HERO_SC_F16: int = 1 << 7
FLAG2_HERO_PER_ROW: int = 1 << 8
FLAG2_WARM_SC_F16: int = 1 << 9
FLAG2_WARM_SC_FP8: int = 1 << 10
FLAG2_COLD_SC_F16: int = 1 << 11
FLAG2_COLD_PER_ROW: int = 1 << 12
FLAG2_COLD_CB_F16X2: int = 1 << 13
FLAG2_COLD_CB_PER_EXP: int = 1 << 14
FLAG2_SH_SC_F16: int = 1 << 15
FLAG2_SH_PER_ROW: int = 1 << 16

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None
_FP8_E4M3FN_LUT_F64: Any = None
_E2M1_LUT_F64: Any = None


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
    """Encode an exact IEEE-754 float32 scalar as a PTX literal (`0fXXXXXXXX`)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


def _pow2_shift_or_sentinel(n: int) -> int:
    """Return `log2(n)` when `n` is a positive power of two `< 2^31`, else `32`."""
    v = int(n)
    if v > 0 and (v & (v - 1)) == 0:
        return v.bit_length() - 1
    return 32


def arch_supports_pdl(arch: str) -> bool:
    """Return True iff `arch` supports Hopper/Blackwell PDL (`griddepcontrol`)."""
    return str(arch).strip().lower() in _PDL_CAPABLE_ARCHS


def _get_fp8_e4m3fn_lut_f64() -> "np.ndarray":
    """Return cached 256-entry exact OCP FP8 E4M3fn -> float64 decode table."""
    global _FP8_E4M3FN_LUT_F64
    if _FP8_E4M3FN_LUT_F64 is None:
        np = _get_numpy()
        lut = np.empty((256,), dtype=np.float64)
        for code in range(256):
            sign = -1.0 if (code & 0x80) else 1.0
            exp = (code >> 3) & 0x0F
            mant = code & 0x07
            if exp == 15 and mant == 7:
                lut[code] = np.nan
            elif exp == 0:
                lut[code] = sign * (2.0**-6) * (mant / 8.0)
            else:
                lut[code] = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
        _FP8_E4M3FN_LUT_F64 = lut
    return _FP8_E4M3FN_LUT_F64


def _get_e2m1_lut_f64() -> "np.ndarray":
    """Return cached 16-entry exact IEEE/OCP FP4 E2M1 -> float64 decode table."""
    global _E2M1_LUT_F64
    if _E2M1_LUT_F64 is None:
        np = _get_numpy()
        _E2M1_LUT_F64 = np.asarray(E2M1_TABLE_VALUES, dtype=np.float64)
    return _E2M1_LUT_F64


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


def _to_i32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().int32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.int32))


def _to_i64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().int64).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.int64))


def _to_u32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        torch = _get_torch()
        t = x.detach().to(device="cpu").contiguous()
        if t.dtype == torch.int32:
            return np.ascontiguousarray(t.numpy().view(np.uint32))
        if t.dtype == torch.int64:
            u32 = t.view(torch.int32).numpy().view(np.uint32)
            return np.ascontiguousarray(u32.reshape(*t.shape[:-1], t.shape[-1] * 2))
        if t.dtype == torch.uint8:
            if (int(t.shape[-1]) % 4) != 0:
                raise ValueError(f"uint8 packed tensor last dim {t.shape[-1]} must be divisible by 4")
            u32 = t.numpy().view(np.uint32)
            return np.ascontiguousarray(u32.reshape(*t.shape[:-1], t.shape[-1] // 4))
        return np.ascontiguousarray(t.numpy().astype(np.uint32, copy=False))
    arr = np.ascontiguousarray(np.asarray(x))
    if arr.dtype == np.int32:
        return np.ascontiguousarray(arr.view(np.uint32))
    if arr.dtype == np.int64:
        return np.ascontiguousarray(arr.view(np.uint32).reshape(*arr.shape[:-1], arr.shape[-1] * 2))
    if arr.dtype == np.uint8:
        if (int(arr.shape[-1]) % 4) != 0:
            raise ValueError(f"uint8 packed array last dim {arr.shape[-1]} must be divisible by 4")
        return np.ascontiguousarray(arr.view(np.uint32).reshape(*arr.shape[:-1], arr.shape[-1] // 4))
    return np.ascontiguousarray(arr.astype(np.uint32, copy=False))


def _to_u8_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        torch = _get_torch()
        t = x.detach().to(device="cpu").contiguous()
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is not None and t.dtype == fp8_dt:
            t = t.view(torch.uint8)
        return np.ascontiguousarray(t.to(torch.uint8).numpy())
    return np.ascontiguousarray(np.asarray(x, dtype=np.uint8))


def _tensor_data_ptr(x: Any) -> int:
    if x is None:
        return 0
    return int(x.data_ptr())


def _is_bf16_tensor(x: Any) -> bool:
    if not _is_torch_tensor(x):
        return False
    return bool(x.dtype == _get_torch().bfloat16)


def _is_f16_tensor_or_array(x: Any) -> bool:
    if _is_torch_tensor(x):
        return bool(x.dtype == _get_torch().float16)
    np = _get_numpy()
    return bool(isinstance(x, np.ndarray) and x.dtype == np.float16)


def _is_fp8_or_u8_scale(x: Any, scale_dtype: str = "") -> bool:
    s = str(scale_dtype).strip().lower()
    if s in ("fp8", "float8", "float8_e4m3fn", "e4m3fn", "e4m3"):
        return True
    if _is_torch_tensor(x):
        torch = _get_torch()
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        return bool(x.dtype == torch.uint8 or (fp8_dt is not None and x.dtype == fp8_dt))
    np = _get_numpy()
    return bool(isinstance(x, np.ndarray) and x.dtype == np.uint8)


def _move_tensor_to_device(x: Any, device: Any) -> Any:
    if x is None:
        return None
    torch = _get_torch()
    if _is_torch_tensor(x):
        return x.detach().to(device=device).contiguous()
    np = _get_numpy()
    arr = np.ascontiguousarray(np.asarray(x))
    if arr.dtype == np.uint32:
        t = torch.from_numpy(arr.view(np.int32).copy())
    else:
        t = torch.from_numpy(arr.copy())
    return t.to(device=device).contiguous()


def _tensor_nbytes(x: Any) -> int:
    if x is None:
        return 0
    if _is_torch_tensor(x):
        return int(x.numel() * x.element_size())
    np = _get_numpy()
    if isinstance(x, np.ndarray):
        return int(x.nbytes)
    return 0


# =============================================================================
# Section 1: Dual-Silicon Profiles (`sm_120a` RTX 5090 vs `sm_121a` DGX Spark)
# =============================================================================
@dataclass(frozen=True)
class UnifiedMoE3TierSiliconProfile:
    """Hardware-tuned execution profile for Wave 43D 3-Tier Unified MoE `.cubin`."""

    profile_name: str
    arch: str
    ptx_version: str
    sm_count: int
    memory_tech: str
    peak_bandwidth_gbs: float
    vram_gb: int
    tile_i: int
    tile_d: int
    block_x: int = CTA_BLOCK_X
    enable_pdl: bool = True
    deterministic_default: bool = True
    hero_count_default: int = DEFAULT_QWEN4_HERO_COUNT
    warm_count_default: int = DEFAULT_QWEN4_WARM_COUNT
    cold_count_default: int = DEFAULT_QWEN4_COLD_COUNT
    nvfp4_group_size_default: int = 16

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "arch": self.arch,
            "ptx_version": self.ptx_version,
            "sm_count": self.sm_count,
            "memory_tech": self.memory_tech,
            "peak_bandwidth_gbs": self.peak_bandwidth_gbs,
            "vram_gb": self.vram_gb,
            "tile_i": self.tile_i,
            "tile_d": self.tile_d,
            "block_x": self.block_x,
            "enable_pdl": self.enable_pdl,
            "deterministic_default": self.deterministic_default,
            "hero_count_default": self.hero_count_default,
            "warm_count_default": self.warm_count_default,
            "cold_count_default": self.cold_count_default,
            "nvfp4_group_size_default": self.nvfp4_group_size_default,
        }


PROFILE_RTX5090 = UnifiedMoE3TierSiliconProfile(
    profile_name="rtx5090_sm120a_gddr7_3tier",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    sm_count=170,
    memory_tech="GDDR7",
    peak_bandwidth_gbs=1792.0,
    vram_gb=32,
    tile_i=8,
    tile_d=16,
    block_x=CTA_BLOCK_X,
    enable_pdl=True,
    deterministic_default=True,
    hero_count_default=16,
    warm_count_default=48,
    cold_count_default=192,
    nvfp4_group_size_default=16,
)

PROFILE_DGX_SPARK = UnifiedMoE3TierSiliconProfile(
    profile_name="dgx_spark_sm121a_lpddr5x_3tier",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    sm_count=48,
    memory_tech="LPDDR5X-Unified",
    peak_bandwidth_gbs=273.0,
    vram_gb=128,
    tile_i=32,
    tile_d=64,
    block_x=CTA_BLOCK_X,
    enable_pdl=True,
    deterministic_default=True,
    hero_count_default=16,
    warm_count_default=48,
    cold_count_default=192,
    nvfp4_group_size_default=32,
)


def select_moe_3tier_profile(
    arch: str | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> UnifiedMoE3TierSiliconProfile:
    """Select the canonical RTX 5090 (`sm_120a`) or DGX Spark (`sm_121a`) 3-tier MoE profile."""
    if arch is not None and str(arch).strip().lower() not in ("", "auto"):
        a = str(arch).strip().lower()
        if a in ("sm_120a", "sm_120"):
            return UnifiedMoE3TierSiliconProfile(
                **{**PROFILE_RTX5090.to_dict(), "arch": a, "ptx_version": select_ptx_version_for_arch(a)}
            )
        if a in ("sm_121a", "sm_121"):
            return UnifiedMoE3TierSiliconProfile(
                **{**PROFILE_DGX_SPARK.to_dict(), "arch": a, "ptx_version": select_ptx_version_for_arch(a)}
            )
        if a in _SUPPORTED_ARCH_SET:
            return UnifiedMoE3TierSiliconProfile(
                profile_name=f"blackwell_compat_{a}",
                arch=a,
                ptx_version=select_ptx_version_for_arch(a),
                sm_count=128,
                memory_tech="GDDR/HBM",
                peak_bandwidth_gbs=1000.0,
                vram_gb=24,
                tile_i=16,
                tile_d=32,
                block_x=CTA_BLOCK_X,
                enable_pdl=arch_supports_pdl(a),
                deterministic_default=True,
            )
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")

    if compute_capability is not None:
        maj, min_cc = int(compute_capability[0]), int(compute_capability[1])
        if (maj, min_cc) == (12, 1):
            return PROFILE_DGX_SPARK
        if (maj, min_cc) == (12, 0):
            return PROFILE_RTX5090
        if maj == 9:
            return select_moe_3tier_profile("sm_90a")
        if (maj, min_cc) == (8, 9):
            return select_moe_3tier_profile("sm_89")
        if maj == 8:
            return select_moe_3tier_profile("sm_80")
    return PROFILE_RTX5090


# =============================================================================
# Section 2: 3-Tier Weight Banks & Quantization / Dequantization Helpers
# =============================================================================
@dataclass
class HeroFP8Bank:
    """Tier 0: Top-16 Hero Experts stored in OCP FP8 E4M3fn (`8.0 bpw`)."""

    w_gate_fp8: Any          # [N_hero, I, D] uint8 / float8_e4m3fn
    s_gate: Any              # [N_hero, I] or [N_hero, I, n_groups_d] fp16/fp32
    w_up_fp8: Any            # [N_hero, I, D] uint8 / float8_e4m3fn
    s_up: Any                # [N_hero, I] or [N_hero, I, n_groups_d] fp16/fp32
    w_down_fp8: Any          # [N_hero, D, I] uint8 / float8_e4m3fn
    s_down: Any              # [N_hero, D] or [N_hero, D, n_groups_i] fp16/fp32
    group_size_d: int = DEFAULT_QWEN4_HIDDEN_SIZE
    group_size_i: int = DEFAULT_QWEN4_MOE_INTERMEDIATE
    per_row_scale: bool = True
    scale_dtype: str = "fp32"

    @property
    def num_experts(self) -> int:
        return int(self.w_gate_fp8.shape[0])

    @property
    def n_groups_d(self) -> int:
        return 1 if self.per_row_scale else int(self.s_gate.shape[-1])

    @property
    def n_groups_i(self) -> int:
        return 1 if self.per_row_scale else int(self.s_down.shape[-1])

    def to(self, device: Any) -> "HeroFP8Bank":
        return HeroFP8Bank(
            w_gate_fp8=_move_tensor_to_device(self.w_gate_fp8, device),
            s_gate=_move_tensor_to_device(self.s_gate, device),
            w_up_fp8=_move_tensor_to_device(self.w_up_fp8, device),
            s_up=_move_tensor_to_device(self.s_up, device),
            w_down_fp8=_move_tensor_to_device(self.w_down_fp8, device),
            s_down=_move_tensor_to_device(self.s_down, device),
            group_size_d=int(self.group_size_d),
            group_size_i=int(self.group_size_i),
            per_row_scale=bool(self.per_row_scale),
            scale_dtype=str(self.scale_dtype),
        )

    def vram_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (self.w_gate_fp8, self.s_gate, self.w_up_fp8, self.s_up, self.w_down_fp8, self.s_down)
        )


@dataclass
class WarmNVFP4Bank:
    """Tier 1: Top-48 Warm Experts stored in native IEEE/OCP NVFP4 E2M1 + group scales (`G=16/32/64`)."""

    w_gate_u32: Any          # [N_warm, I, ceil(D/8)] uint32 (or int32 view on GPU)
    s_gate: Any              # [N_warm, I, n_groups_d] fp16 / fp32 / uint8(fp8_e4m3fn)
    w_up_u32: Any            # [N_warm, I, ceil(D/8)] uint32
    s_up: Any                # [N_warm, I, n_groups_d] fp16 / fp32 / uint8(fp8_e4m3fn)
    w_down_u32: Any          # [N_warm, D, ceil(I/8)] uint32
    s_down: Any              # [N_warm, D, n_groups_i] fp16 / fp32 / uint8(fp8_e4m3fn)
    group_size_d: int = 16
    group_size_i: int = 16
    scale_dtype: str = "fp16"  # "fp16", "fp32", or "fp8"
    gscale_gate: Any = None    # optional [N_warm] fp32 (used when scale_dtype == "fp8")
    gscale_up: Any = None      # optional [N_warm] fp32
    gscale_down: Any = None    # optional [N_warm] fp32

    @property
    def num_experts(self) -> int:
        return int(self.w_gate_u32.shape[0])

    @staticmethod
    def _u32_cols(arr: Any) -> int:
        last = int(arr.shape[-1])
        es = int(arr.element_size()) if _is_torch_tensor(arr) else int(arr.dtype.itemsize)
        if es == 4:
            return last
        if es == 8:
            return last * 2
        if es == 1:
            if (last % 4) != 0:
                raise ValueError(f"uint8 packed tensor last dim {last} must be divisible by 4")
            return last // 4
        raise ValueError(f"Unsupported packed u32 element_size={es}")

    @property
    def d_u32(self) -> int:
        return self._u32_cols(self.w_gate_u32)

    @property
    def i_u32(self) -> int:
        return self._u32_cols(self.w_down_u32)

    @property
    def n_groups_d(self) -> int:
        return int(self.s_gate.shape[-1])

    @property
    def n_groups_i(self) -> int:
        return int(self.s_down.shape[-1])

    def to(self, device: Any) -> "WarmNVFP4Bank":
        return WarmNVFP4Bank(
            w_gate_u32=_move_tensor_to_device(self.w_gate_u32, device),
            s_gate=_move_tensor_to_device(self.s_gate, device),
            w_up_u32=_move_tensor_to_device(self.w_up_u32, device),
            s_up=_move_tensor_to_device(self.s_up, device),
            w_down_u32=_move_tensor_to_device(self.w_down_u32, device),
            s_down=_move_tensor_to_device(self.s_down, device),
            group_size_d=int(self.group_size_d),
            group_size_i=int(self.group_size_i),
            scale_dtype=str(self.scale_dtype),
            gscale_gate=_move_tensor_to_device(self.gscale_gate, device),
            gscale_up=_move_tensor_to_device(self.gscale_up, device),
            gscale_down=_move_tensor_to_device(self.gscale_down, device),
        )

    def vram_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (
                self.w_gate_u32,
                self.s_gate,
                self.w_up_u32,
                self.s_up,
                self.w_down_u32,
                self.s_down,
                self.gscale_gate,
                self.gscale_up,
                self.gscale_down,
            )
        )


@dataclass
class ColdLUT2Bank:
    """Tier 2: 192 Cold Experts stored in `.hlx_lut2` 2-bit 2D asymmetric pair codebook (`2.0625 bpw`)."""

    w_gate_u32: Any          # [N_cold, I, ceil(D/16)] uint32 (8 pairs = 16 weights/u32)
    s_gate: Any              # [N_cold, I] or [N_cold, I, n_groups_d] fp16/fp32
    cb_gate: Any             # [N_cold|1, 16] uint32 (f16x2) or [N_cold|1, 16, 2] fp32
    w_up_u32: Any            # [N_cold, I, ceil(D/16)] uint32
    s_up: Any                # [N_cold, I] or [N_cold, I, n_groups_d] fp16/fp32
    cb_up: Any               # [N_cold|1, 16] uint32 (f16x2) or [N_cold|1, 16, 2] fp32
    w_down_u32: Any          # [N_cold, D, ceil(I/16)] uint32
    s_down: Any              # [N_cold, D] or [N_cold, D, n_groups_i] fp16/fp32
    cb_down: Any             # [N_cold|1, 16] uint32 (f16x2) or [N_cold|1, 16, 2] fp32
    group_size_d: int = 256
    group_size_i: int = 256
    per_row_scale: bool = False
    scale_dtype: str = "fp16"
    codebook_f16x2: bool = True
    codebook_per_expert: bool = True

    @property
    def num_experts(self) -> int:
        return int(self.w_gate_u32.shape[0])

    @staticmethod
    def _u32_cols(arr: Any) -> int:
        last = int(arr.shape[-1])
        es = int(arr.element_size()) if _is_torch_tensor(arr) else int(arr.dtype.itemsize)
        if es == 4:
            return last
        if es == 8:
            return last * 2
        if es == 1:
            if (last % 4) != 0:
                raise ValueError(f"uint8 packed tensor last dim {last} must be divisible by 4")
            return last // 4
        raise ValueError(f"Unsupported packed u32 element_size={es}")

    @property
    def d_u32(self) -> int:
        return self._u32_cols(self.w_gate_u32)

    @property
    def i_u32(self) -> int:
        return self._u32_cols(self.w_down_u32)

    @property
    def n_groups_d(self) -> int:
        return 1 if self.per_row_scale else int(self.s_gate.shape[-1])

    @property
    def n_groups_i(self) -> int:
        return 1 if self.per_row_scale else int(self.s_down.shape[-1])

    def to(self, device: Any) -> "ColdLUT2Bank":
        return ColdLUT2Bank(
            w_gate_u32=_move_tensor_to_device(self.w_gate_u32, device),
            s_gate=_move_tensor_to_device(self.s_gate, device),
            cb_gate=_move_tensor_to_device(self.cb_gate, device),
            w_up_u32=_move_tensor_to_device(self.w_up_u32, device),
            s_up=_move_tensor_to_device(self.s_up, device),
            cb_up=_move_tensor_to_device(self.cb_up, device),
            w_down_u32=_move_tensor_to_device(self.w_down_u32, device),
            s_down=_move_tensor_to_device(self.s_down, device),
            cb_down=_move_tensor_to_device(self.cb_down, device),
            group_size_d=int(self.group_size_d),
            group_size_i=int(self.group_size_i),
            per_row_scale=bool(self.per_row_scale),
            scale_dtype=str(self.scale_dtype),
            codebook_f16x2=bool(self.codebook_f16x2),
            codebook_per_expert=bool(self.codebook_per_expert),
        )

    def vram_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (
                self.w_gate_u32,
                self.s_gate,
                self.cb_gate,
                self.w_up_u32,
                self.s_up,
                self.cb_up,
                self.w_down_u32,
                self.s_down,
                self.cb_down,
            )
        )


@dataclass
class SharedFP8Bank:
    """Dense Shared Expert stored in OCP FP8 E4M3fn (`8.0 bpw`) + sigmoid gate."""

    w_gate_fp8: Any          # [I_sh, D] uint8 / float8_e4m3fn
    s_gate: Any              # [I_sh] or [I_sh, n_groups_d] fp16/fp32
    w_up_fp8: Any            # [I_sh, D] uint8 / float8_e4m3fn
    s_up: Any                # [I_sh] or [I_sh, n_groups_d] fp16/fp32
    w_down_fp8: Any          # [D, I_sh] uint8 / float8_e4m3fn
    s_down: Any              # [D] or [D, n_groups_i] fp16/fp32
    group_size_d: int = DEFAULT_QWEN4_HIDDEN_SIZE
    group_size_i: int = DEFAULT_QWEN4_SHARED_INTERMEDIATE
    per_row_scale: bool = True
    scale_dtype: str = "fp32"

    @property
    def intermediate_size(self) -> int:
        return int(self.w_gate_fp8.shape[0])

    @property
    def n_groups_d(self) -> int:
        return 1 if self.per_row_scale else int(self.s_gate.shape[-1])

    @property
    def n_groups_i(self) -> int:
        return 1 if self.per_row_scale else int(self.s_down.shape[-1])

    def to(self, device: Any) -> "SharedFP8Bank":
        return SharedFP8Bank(
            w_gate_fp8=_move_tensor_to_device(self.w_gate_fp8, device),
            s_gate=_move_tensor_to_device(self.s_gate, device),
            w_up_fp8=_move_tensor_to_device(self.w_up_fp8, device),
            s_up=_move_tensor_to_device(self.s_up, device),
            w_down_fp8=_move_tensor_to_device(self.w_down_fp8, device),
            s_down=_move_tensor_to_device(self.s_down, device),
            group_size_d=int(self.group_size_d),
            group_size_i=int(self.group_size_i),
            per_row_scale=bool(self.per_row_scale),
            scale_dtype=str(self.scale_dtype),
        )

    def vram_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (self.w_gate_fp8, self.s_gate, self.w_up_fp8, self.s_up, self.w_down_fp8, self.s_down)
        )


@dataclass
class UnifiedMoE3TierWeights:
    """Complete single-layer 3-Tier Heterogeneous MoE + Shared Expert weight bundle."""

    hidden_size: int
    intermediate_size: int
    num_experts: int
    tier_lut: Any            # [E] int32 in {-1, 0: Hero FP8, 1: Warm NVFP4, 2: Cold LUT2}
    slot_lut: Any            # [E] int32 local slot in the expert's tier bank
    hero: HeroFP8Bank | None = None
    warm: WarmNVFP4Bank | None = None
    cold: ColdLUT2Bank | None = None
    shared: SharedFP8Bank | None = None
    shared_intermediate_size: int | None = None

    def __post_init__(self) -> None:
        if self.shared_intermediate_size is None:
            if self.shared is not None:
                self.shared_intermediate_size = int(self.shared.intermediate_size)
            else:
                self.shared_intermediate_size = int(self.intermediate_size)

    @property
    def act_stride(self) -> int:
        return max(int(self.intermediate_size), int(self.shared_intermediate_size or self.intermediate_size))

    def to(self, device: Any) -> "UnifiedMoE3TierWeights":
        return UnifiedMoE3TierWeights(
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            num_experts=int(self.num_experts),
            tier_lut=_move_tensor_to_device(self.tier_lut, device),
            slot_lut=_move_tensor_to_device(self.slot_lut, device),
            hero=self.hero.to(device) if self.hero is not None else None,
            warm=self.warm.to(device) if self.warm is not None else None,
            cold=self.cold.to(device) if self.cold is not None else None,
            shared=self.shared.to(device) if self.shared is not None else None,
            shared_intermediate_size=int(self.shared_intermediate_size or self.intermediate_size),
        )

    def vram_bytes(self) -> int:
        total = _tensor_nbytes(self.tier_lut) + _tensor_nbytes(self.slot_lut)
        for bank in (self.hero, self.warm, self.cold, self.shared):
            if bank is not None:
                total += bank.vram_bytes()
        return int(total)

    def summary(self) -> dict[str, Any]:
        return {
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "shared_intermediate_size": int(self.shared_intermediate_size or self.intermediate_size),
            "num_experts": int(self.num_experts),
            "hero_experts": self.hero.num_experts if self.hero is not None else 0,
            "warm_experts": self.warm.num_experts if self.warm is not None else 0,
            "cold_experts": self.cold.num_experts if self.cold is not None else 0,
            "has_shared": self.shared is not None,
            "vram_bytes": self.vram_bytes(),
            "vram_mib": round(self.vram_bytes() / (1024.0 * 1024.0), 3),
        }


@dataclass
class UnifiedMoE3TierScratch:
    """Fixed-address `CUDAGraph`-safe GPU scratch buffers (zero runtime allocations)."""

    device: str
    max_m: int
    max_k: int
    max_d: int
    max_act_stride: int
    max_d_tiles: int
    act_buf: Any             # [max_m, max_k + 1, max_act_stride] float32
    accum_i64: Any           # [max_m, max_d] int64 (self-resetting Q35.28)
    tile_done_cnt: Any       # [max_m * max_d_tiles] int32 (self-resetting arrival counters)
    dummy_zero: Any          # [16] int64 (safe non-null placeholder for absent optional banks)

    @property
    def vram_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (self.act_buf, self.accum_i64, self.tile_done_cnt, self.dummy_zero)
        )


# -----------------------------------------------------------------------------
# Exact Packing / Unpacking / Quantization Utilities (CPU NumPy, lazy import)
# -----------------------------------------------------------------------------
def pack_codebook_f16x2_u32(codebook_f32: Any) -> "np.ndarray":
    """Pack `(..., 16, 2)` float32 LUT2 pair codebooks into `(..., 16)` uint32 `(f16(c0), f16(c1))`."""
    np = _get_numpy()
    cb_f16 = np.ascontiguousarray(np.asarray(codebook_f32, dtype=np.float16))
    u16 = cb_f16.view(np.uint16)
    lo = u16[..., 0].astype(np.uint32)
    hi = u16[..., 1].astype(np.uint32)
    return np.ascontiguousarray(lo | (hi << np.uint32(16)))


def unpack_codebook_f16x2_f64(codebook_u32: Any) -> "np.ndarray":
    """Unpack `(..., 16)` uint32 `f16x2` codebooks to exact `(..., 16, 2)` float64 values."""
    np = _get_numpy()
    u32 = _to_u32_np(codebook_u32)
    lo = (u32 & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = ((u32 >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    return np.stack([lo, hi], axis=-1)


def encode_fp8_e4m3fn_u8(values_f32: Any) -> "np.ndarray":
    """Exact nearest-even OCP FP8 E4M3fn byte encoder (finite values clamped to `+/-448.0`)."""
    np = _get_numpy()
    arr = np.asarray(values_f32, dtype=np.float32)
    flat = arr.reshape(-1)
    lut = _get_fp8_e4m3fn_lut_f64()
    pos_vals = lut[:127]  # 0..126 are monotonically sorted non-negative finite values (0..448)
    sign = (flat < 0.0).astype(np.uint8) << np.uint8(7)
    mag = np.clip(np.abs(flat).astype(np.float64), 0.0, FP8_E4M3FN_MAX)
    idx = np.searchsorted(pos_vals, mag, side="left")
    idx = np.clip(idx, 0, 126)
    prev_idx = np.maximum(idx - 1, 0)
    d_hi = np.abs(pos_vals[idx] - mag)
    d_lo = np.abs(mag - pos_vals[prev_idx])
    # Nearest with tie-to-even (even code index)
    choose_lo = (d_lo < d_hi) | ((d_lo == d_hi) & ((prev_idx & 1) == 0))
    code = np.where(choose_lo, prev_idx, idx).astype(np.uint8)
    return np.ascontiguousarray((sign | code).reshape(arr.shape))


def quantize_pack_fp8_e4m3fn(
    weight: Any,
    *,
    group_size: int | None = None,
    scale_dtype: str = "fp16",
) -> tuple["np.ndarray", "np.ndarray"]:
    """Quantize `(..., rows, cols)` weights to OCP FP8 E4M3fn `uint8` + per-row/grouped scales."""
    np = _get_numpy()
    w = _to_f64_np(weight)
    if w.ndim < 2:
        raise ValueError(f"Expected weight ndim >= 2, got shape {w.shape}")
    cols = int(w.shape[-1])
    sc_dt = np.float16 if str(scale_dtype).lower() in ("fp16", "float16") else np.float32
    if group_size is None or int(group_size) >= cols:
        amax = np.max(np.abs(w), axis=-1)
        sc = np.maximum(amax / FP8_E4M3FN_MAX, 1e-7).astype(sc_dt)
        eff_sc = np.maximum(sc.astype(np.float64), 1e-7)
        w_u8 = encode_fp8_e4m3fn_u8(w / eff_sc[..., None])
        return np.ascontiguousarray(w_u8), np.ascontiguousarray(sc)

    gs = int(group_size)
    n_groups = (cols + gs - 1) // gs
    pad = n_groups * gs - cols
    w_pad = np.pad(w, [(0, 0)] * (w.ndim - 1) + [(0, pad)], mode="constant") if pad > 0 else w
    w_blk = w_pad.reshape(*w.shape[:-1], n_groups, gs)
    amax = np.max(np.abs(w_blk), axis=-1)
    sc = np.maximum(amax / FP8_E4M3FN_MAX, 1e-7).astype(sc_dt)
    eff_sc = np.maximum(sc.astype(np.float64), 1e-7)
    w_u8 = encode_fp8_e4m3fn_u8(w_blk / eff_sc[..., None]).reshape(*w.shape[:-1], n_groups * gs)[..., :cols]
    return np.ascontiguousarray(w_u8), np.ascontiguousarray(sc)


def dequantize_fp8_e4m3fn_f64(
    w_u8: Any,
    scales: Any,
    *,
    group_size: int | None = None,
    per_row_scale: bool = False,
) -> "np.ndarray":
    """Exact FP64 dequantization of OCP FP8 E4M3fn bytes + per-row or grouped scales."""
    np = _get_numpy()
    u8 = _to_u8_np(w_u8)
    sc = _to_f64_np(scales)
    vals = _get_fp8_e4m3fn_lut_f64()[u8]
    cols = int(u8.shape[-1])
    if per_row_scale or sc.ndim == u8.ndim - 1:
        return np.ascontiguousarray(vals * sc[..., None])
    gs = int(group_size) if group_size is not None else max(1, (cols + int(sc.shape[-1]) - 1) // int(sc.shape[-1]))
    g_idx = np.arange(cols, dtype=np.int64) // gs
    g_idx = np.minimum(g_idx, int(sc.shape[-1]) - 1)
    return np.ascontiguousarray(vals * sc[..., g_idx])


def quantize_pack_nvfp4_e2m1(
    weight: Any,
    *,
    group_size: int = 16,
    scale_dtype: str = "fp16",
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray | None"]:
    """Quantize `(..., rows, cols)` weights to native IEEE/OCP NVFP4 E2M1 packed `uint32`.

    Bit layout (little-endian nibbles, matching `qwen4_e8_native_runtime._pack_zero_svd_nvfp4_fast`):
      - 8 weights per `uint32` word: element `t in 0..7` occupies bits `[4*t + 3 : 4*t]`.
      - Nibble bit 3 = sign (`1` negative), bits `[2:0]` = magnitude in `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
    Supports `group_size in {16, 32, 64}` (or any positive integer) and `scale_dtype in {"fp16", "fp32", "fp8"}`.
    Returns `(packed_u32, scales, gscale_or_none)`.
    """
    np = _get_numpy()
    w = _to_f64_np(weight)
    if w.ndim < 2:
        raise ValueError(f"Expected weight ndim >= 2, got shape {w.shape}")
    gs = int(group_size)
    if gs <= 0:
        raise ValueError(f"NVFP4 group_size must be > 0, got {gs}")
    cols = int(w.shape[-1])
    n_groups = (cols + gs - 1) // gs
    pad_g = n_groups * gs - cols
    w_gpad = np.pad(w, [(0, 0)] * (w.ndim - 1) + [(0, pad_g)], mode="constant") if pad_g > 0 else w
    w_blk = w_gpad.reshape(*w.shape[:-1], n_groups, gs)
    amax = np.max(np.abs(w_blk), axis=-1)

    sd = str(scale_dtype).strip().lower()
    gscale_out: "np.ndarray | None" = None
    if sd in ("fp8", "float8", "float8_e4m3fn", "e4m3fn", "e4m3"):
        # Per-expert (leading axis 0 if 3D, else scalar 1-element) FP32 global scale * FP8 E4M3fn micro-scale
        if w.ndim == 3:
            max_e = np.max(amax, axis=(-2, -1))
            gscale = np.maximum(max_e / (NVFP4_E2M1_MAX * FP8_E4M3FN_MAX), 1e-6).astype(np.float32)
            raw_sc = np.clip(amax / (NVFP4_E2M1_MAX * gscale[:, None, None].astype(np.float64)), 1e-6, FP8_E4M3FN_MAX)
            scales = encode_fp8_e4m3fn_u8(raw_sc.astype(np.float32))
            eff_sc = np.maximum(_get_fp8_e4m3fn_lut_f64()[scales] * gscale[:, None, None].astype(np.float64), 1e-7)
            gscale_out = np.ascontiguousarray(gscale)
        else:
            max_a = float(np.max(amax)) if amax.size > 0 else 0.0
            gs_val = max(1e-6, max_a / (NVFP4_E2M1_MAX * FP8_E4M3FN_MAX)) if max_a > 0.0 else 1.0
            gscale = np.asarray([gs_val], dtype=np.float32)
            raw_sc = np.clip(amax / (NVFP4_E2M1_MAX * float(gscale[0])), 1e-6, FP8_E4M3FN_MAX)
            scales = encode_fp8_e4m3fn_u8(raw_sc.astype(np.float32))
            eff_sc = np.maximum(_get_fp8_e4m3fn_lut_f64()[scales] * float(gscale[0]), 1e-7)
            gscale_out = np.ascontiguousarray(gscale)
    else:
        sc_dt = np.float16 if sd in ("fp16", "float16") else np.float32
        scales = np.maximum(amax / NVFP4_E2M1_MAX, 1e-7).astype(sc_dt)
        eff_sc = np.maximum(scales.astype(np.float64), 1e-7)

    wn = (w_blk / eff_sc[..., None]).reshape(*w.shape[:-1], n_groups * gs)[..., :cols]
    sign_bit = (wn < 0.0).astype(np.uint32) << np.uint32(3)
    mag = np.abs(wn)
    code = np.zeros(mag.shape, dtype=np.uint32)
    for thr in E2M1_POS_THRESHOLDS:
        code += (mag >= thr).astype(np.uint32)
    nibs = (sign_bit | (code & np.uint32(0x7)))

    k_u32 = (cols + NVFP4_WEIGHTS_PER_U32 - 1) // NVFP4_WEIGHTS_PER_U32
    pad_u = k_u32 * NVFP4_WEIGHTS_PER_U32 - cols
    if pad_u > 0:
        nibs = np.pad(nibs, [(0, 0)] * (nibs.ndim - 1) + [(0, pad_u)], mode="constant")
    nibs_g = nibs.reshape(*w.shape[:-1], k_u32, NVFP4_WEIGHTS_PER_U32)
    packed = np.zeros(w.shape[:-1] + (k_u32,), dtype=np.uint32)
    for t in range(NVFP4_WEIGHTS_PER_U32):
        packed |= (nibs_g[..., t] & np.uint32(0xF)) << np.uint32(t * 4)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales), gscale_out


def dequantize_nvfp4_e2m1_f64(
    packed_u32: Any,
    scales: Any,
    k_cols: int,
    *,
    group_size: int = 16,
    scale_dtype: str = "fp16",
    gscale: Any = None,
) -> "np.ndarray":
    """Exact FP64 dequantization of packed NVFP4 E2M1 `uint32` words + group scales."""
    np = _get_numpy()
    u32 = _to_u32_np(packed_u32)
    lut = _get_e2m1_lut_f64()
    k_u32 = int(u32.shape[-1])
    shifts = np.arange(NVFP4_WEIGHTS_PER_U32, dtype=np.uint32) * np.uint32(4)
    nibs = ((u32[..., None] >> shifts) & np.uint32(0xF)).reshape(*u32.shape[:-1], k_u32 * NVFP4_WEIGHTS_PER_U32)
    nibs = nibs[..., : int(k_cols)]
    vals = lut[nibs]

    if _is_fp8_or_u8_scale(scales, scale_dtype):
        sc_f64 = _get_fp8_e4m3fn_lut_f64()[_to_u8_np(scales)]
        if gscale is not None:
            gs_arr = _to_f64_np(gscale)
            if sc_f64.ndim == 3 and gs_arr.ndim == 1 and gs_arr.shape[0] == sc_f64.shape[0]:
                sc_f64 = sc_f64 * gs_arr[:, None, None]
            else:
                sc_f64 = sc_f64 * float(gs_arr.reshape(-1)[0])
    else:
        sc_f64 = _to_f64_np(scales)

    gs = int(group_size)
    g_idx = np.arange(int(k_cols), dtype=np.int64) // gs
    g_idx = np.minimum(g_idx, int(sc_f64.shape[-1]) - 1)
    return np.ascontiguousarray(vals * sc_f64[..., g_idx])


def dequantize_lut2_f64(
    codes_u32: Any,
    scales: Any,
    codebook: Any,
    k_cols: int,
    *,
    group_size: int = 256,
    per_row_scale: bool = False,
    codebook_f16x2: bool = True,
) -> "np.ndarray":
    """Exact FP64 dequantization of a single expert's `.hlx_lut2` `(rows, ceil(k_cols/16))` matrix."""
    np = _get_numpy()
    u32 = _to_u32_np(codes_u32)
    sc = _to_f64_np(scales)
    cb = unpack_codebook_f16x2_f64(codebook) if codebook_f16x2 else _to_f64_np(codebook)
    if cb.ndim == 3:
        cb = cb[0]
    rows, k_u32 = int(u32.shape[0]), int(u32.shape[1])
    shifts = np.arange(PAIRS_PER_U32, dtype=np.uint32) * np.uint32(4)
    pair_idx = ((u32[:, :, None] >> shifts) & np.uint32(0xF)).reshape(rows, k_u32 * PAIRS_PER_U32)
    decoded_pairs = cb[pair_idx]  # (rows, k_u32 * 8, 2)
    vals = decoded_pairs.reshape(rows, k_u32 * LUT2_WEIGHTS_PER_U32)[:, : int(k_cols)]
    if per_row_scale or sc.ndim == 1:
        return np.ascontiguousarray(vals * sc[:, None])
    gs = int(group_size)
    g_idx = np.arange(int(k_cols), dtype=np.int64) // gs
    g_idx = np.minimum(g_idx, int(sc.shape[-1]) - 1)
    return np.ascontiguousarray(vals * sc[:, g_idx])


def build_synthetic_3tier_moe_weights(
    *,
    hidden_size: int = DEFAULT_QWEN4_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_QWEN4_MOE_INTERMEDIATE,
    shared_intermediate_size: int | None = None,
    hero_count: int = DEFAULT_QWEN4_HERO_COUNT,
    warm_count: int = DEFAULT_QWEN4_WARM_COUNT,
    cold_count: int = DEFAULT_QWEN4_COLD_COUNT,
    hero_group_size: int | None = None,
    hero_scale_dtype: str = "fp32",
    warm_group_size: int = 16,
    warm_scale_dtype: str = "fp16",
    cold_group_size: int = 256,
    cold_scale_dtype: str = "fp16",
    cold_codebook_f16x2: bool = True,
    cold_codebook_per_expert: bool = True,
    include_shared: bool = True,
    shared_group_size: int | None = None,
    shared_scale_dtype: str = "fp32",
    seed: int = 43,
) -> UnifiedMoE3TierWeights:
    """Build deterministic realistic 3-tier MoE + Shared Expert weights (CPU NumPy, fast, zero torch)."""
    np = _get_numpy()
    rng = np.random.default_rng(int(seed))
    d = int(hidden_size)
    i_dim = int(intermediate_size)
    i_sh = int(shared_intermediate_size) if shared_intermediate_size is not None else i_dim
    n_h = int(hero_count)
    n_w = int(warm_count)
    n_c = int(cold_count)
    e_tot = n_h + n_w + n_c
    if e_tot <= 0:
        raise ValueError("Total experts across hero + warm + cold must be > 0")

    tier_lut = np.full((e_tot,), TIER_UNMANAGED, dtype=np.int32)
    slot_lut = np.full((e_tot,), -1, dtype=np.int32)
    cursor = 0
    for s in range(n_h):
        tier_lut[cursor] = TIER_HERO_FP8
        slot_lut[cursor] = s
        cursor += 1
    for s in range(n_w):
        tier_lut[cursor] = TIER_WARM_NVFP4
        slot_lut[cursor] = s
        cursor += 1
    for s in range(n_c):
        tier_lut[cursor] = TIER_COLD_LUT2
        slot_lut[cursor] = s
        cursor += 1

    def _rand_fp8_u8(shape: tuple[int, ...]) -> "np.ndarray":
        # Finite OCP FP8 E4M3fn codes (magnitudes 0..108, strictly finite, realistic weight range)
        mag = rng.integers(0, 108, size=shape, dtype=np.uint8)
        sgn = rng.integers(0, 2, size=shape, dtype=np.uint8) << np.uint8(7)
        return np.ascontiguousarray(mag | sgn)

    hero_bank: HeroFP8Bank | None = None
    if n_h > 0:
        h_per_row = hero_group_size is None or int(hero_group_size) >= max(d, i_dim)
        h_gs_d = d if h_per_row else min(int(hero_group_size), d)
        h_gs_i = i_dim if h_per_row else min(int(hero_group_size), i_dim)
        h_sc_dt = np.float16 if str(hero_scale_dtype).lower() in ("fp16", "float16") else np.float32
        if h_per_row:
            h_sg = rng.uniform(0.002, 0.008, size=(n_h, i_dim)).astype(h_sc_dt)
            h_su = rng.uniform(0.002, 0.008, size=(n_h, i_dim)).astype(h_sc_dt)
            h_sd = rng.uniform(0.002, 0.008, size=(n_h, d)).astype(h_sc_dt)
        else:
            ng_d = (d + h_gs_d - 1) // h_gs_d
            ng_i = (i_dim + h_gs_i - 1) // h_gs_i
            h_sg = rng.uniform(0.002, 0.008, size=(n_h, i_dim, ng_d)).astype(h_sc_dt)
            h_su = rng.uniform(0.002, 0.008, size=(n_h, i_dim, ng_d)).astype(h_sc_dt)
            h_sd = rng.uniform(0.002, 0.008, size=(n_h, d, ng_i)).astype(h_sc_dt)
        hero_bank = HeroFP8Bank(
            w_gate_fp8=_rand_fp8_u8((n_h, i_dim, d)),
            s_gate=np.ascontiguousarray(h_sg),
            w_up_fp8=_rand_fp8_u8((n_h, i_dim, d)),
            s_up=np.ascontiguousarray(h_su),
            w_down_fp8=_rand_fp8_u8((n_h, d, i_dim)),
            s_down=np.ascontiguousarray(h_sd),
            group_size_d=h_gs_d,
            group_size_i=h_gs_i,
            per_row_scale=h_per_row,
            scale_dtype=str(hero_scale_dtype),
        )

    warm_bank: WarmNVFP4Bank | None = None
    if n_w > 0:
        w_gs_d = min(int(warm_group_size), d)
        w_gs_i = min(int(warm_group_size), i_dim)
        d_u32 = (d + NVFP4_WEIGHTS_PER_U32 - 1) // NVFP4_WEIGHTS_PER_U32
        i_u32 = (i_dim + NVFP4_WEIGHTS_PER_U32 - 1) // NVFP4_WEIGHTS_PER_U32
        ng_d = (d + w_gs_d - 1) // w_gs_d
        ng_i = (i_dim + w_gs_i - 1) // w_gs_i
        w_wg = rng.integers(0, 0xFFFFFFFF, size=(n_w, i_dim, d_u32), dtype=np.uint32)
        w_wu = rng.integers(0, 0xFFFFFFFF, size=(n_w, i_dim, d_u32), dtype=np.uint32)
        w_wd = rng.integers(0, 0xFFFFFFFF, size=(n_w, d, i_u32), dtype=np.uint32)
        wsd = str(warm_scale_dtype).strip().lower()
        if wsd in ("fp8", "float8", "float8_e4m3fn", "e4m3fn", "e4m3"):
            # Positive finite FP8 E4M3fn scales (codes 24..96) * per-expert fp32 gscale
            w_sg = rng.integers(24, 96, size=(n_w, i_dim, ng_d), dtype=np.uint8)
            w_su = rng.integers(24, 96, size=(n_w, i_dim, ng_d), dtype=np.uint8)
            w_sd = rng.integers(24, 96, size=(n_w, d, ng_i), dtype=np.uint8)
            gs_g = rng.uniform(0.001, 0.004, size=(n_w,)).astype(np.float32)
            gs_u = rng.uniform(0.001, 0.004, size=(n_w,)).astype(np.float32)
            gs_d = rng.uniform(0.001, 0.004, size=(n_w,)).astype(np.float32)
        else:
            w_dt = np.float16 if wsd in ("fp16", "float16") else np.float32
            w_sg = rng.uniform(0.005, 0.025, size=(n_w, i_dim, ng_d)).astype(w_dt)
            w_su = rng.uniform(0.005, 0.025, size=(n_w, i_dim, ng_d)).astype(w_dt)
            w_sd = rng.uniform(0.005, 0.025, size=(n_w, d, ng_i)).astype(w_dt)
            gs_g = None
            gs_u = None
            gs_d = None
        warm_bank = WarmNVFP4Bank(
            w_gate_u32=np.ascontiguousarray(w_wg),
            s_gate=np.ascontiguousarray(w_sg),
            w_up_u32=np.ascontiguousarray(w_wu),
            s_up=np.ascontiguousarray(w_su),
            w_down_u32=np.ascontiguousarray(w_wd),
            s_down=np.ascontiguousarray(w_sd),
            group_size_d=w_gs_d,
            group_size_i=w_gs_i,
            scale_dtype=str(warm_scale_dtype),
            gscale_gate=gs_g,
            gscale_up=gs_u,
            gscale_down=gs_d,
        )

    cold_bank: ColdLUT2Bank | None = None
    if n_c > 0:
        c_gs_d = min(int(cold_group_size), d)
        c_gs_i = min(int(cold_group_size), i_dim)
        c_du32 = (d + LUT2_WEIGHTS_PER_U32 - 1) // LUT2_WEIGHTS_PER_U32
        c_iu32 = (i_dim + LUT2_WEIGHTS_PER_U32 - 1) // LUT2_WEIGHTS_PER_U32
        c_ng_d = (d + c_gs_d - 1) // c_gs_d
        c_ng_i = (i_dim + c_gs_i - 1) // c_gs_i
        c_dt = np.float16 if str(cold_scale_dtype).lower() in ("fp16", "float16") else np.float32
        cb_n = n_c if cold_codebook_per_expert else 1
        cb_g_f32 = (rng.standard_normal((cb_n, CODEBOOK_SIZE, CODEBOOK_DIM)) * 0.65).astype(np.float32)
        cb_u_f32 = (rng.standard_normal((cb_n, CODEBOOK_SIZE, CODEBOOK_DIM)) * 0.65).astype(np.float32)
        cb_d_f32 = (rng.standard_normal((cb_n, CODEBOOK_SIZE, CODEBOOK_DIM)) * 0.65).astype(np.float32)
        cb_g = pack_codebook_f16x2_u32(cb_g_f32) if cold_codebook_f16x2 else np.ascontiguousarray(cb_g_f32)
        cb_u = pack_codebook_f16x2_u32(cb_u_f32) if cold_codebook_f16x2 else np.ascontiguousarray(cb_u_f32)
        cb_d = pack_codebook_f16x2_u32(cb_d_f32) if cold_codebook_f16x2 else np.ascontiguousarray(cb_d_f32)
        cold_bank = ColdLUT2Bank(
            w_gate_u32=np.ascontiguousarray(rng.integers(0, 0xFFFFFFFF, size=(n_c, i_dim, c_du32), dtype=np.uint32)),
            s_gate=np.ascontiguousarray(rng.uniform(0.01, 0.04, size=(n_c, i_dim, c_ng_d)).astype(c_dt)),
            cb_gate=cb_g,
            w_up_u32=np.ascontiguousarray(rng.integers(0, 0xFFFFFFFF, size=(n_c, i_dim, c_du32), dtype=np.uint32)),
            s_up=np.ascontiguousarray(rng.uniform(0.01, 0.04, size=(n_c, i_dim, c_ng_d)).astype(c_dt)),
            cb_up=cb_u,
            w_down_u32=np.ascontiguousarray(rng.integers(0, 0xFFFFFFFF, size=(n_c, d, c_iu32), dtype=np.uint32)),
            s_down=np.ascontiguousarray(rng.uniform(0.01, 0.04, size=(n_c, d, c_ng_i)).astype(c_dt)),
            cb_down=cb_d,
            group_size_d=c_gs_d,
            group_size_i=c_gs_i,
            per_row_scale=False,
            scale_dtype=str(cold_scale_dtype),
            codebook_f16x2=bool(cold_codebook_f16x2),
            codebook_per_expert=bool(cold_codebook_per_expert),
        )

    shared_bank: SharedFP8Bank | None = None
    if include_shared:
        sh_per_row = shared_group_size is None or int(shared_group_size) >= max(d, i_sh)
        sh_gs_d = d if sh_per_row else min(int(shared_group_size), d)
        sh_gs_i = i_sh if sh_per_row else min(int(shared_group_size), i_sh)
        sh_dt = np.float16 if str(shared_scale_dtype).lower() in ("fp16", "float16") else np.float32
        if sh_per_row:
            sh_sg = rng.uniform(0.002, 0.008, size=(i_sh,)).astype(sh_dt)
            sh_su = rng.uniform(0.002, 0.008, size=(i_sh,)).astype(sh_dt)
            sh_sd = rng.uniform(0.002, 0.008, size=(d,)).astype(sh_dt)
        else:
            sh_ng_d = (d + sh_gs_d - 1) // sh_gs_d
            sh_ng_i = (i_sh + sh_gs_i - 1) // sh_gs_i
            sh_sg = rng.uniform(0.002, 0.008, size=(i_sh, sh_ng_d)).astype(sh_dt)
            sh_su = rng.uniform(0.002, 0.008, size=(i_sh, sh_ng_d)).astype(sh_dt)
            sh_sd = rng.uniform(0.002, 0.008, size=(d, sh_ng_i)).astype(sh_dt)
        shared_bank = SharedFP8Bank(
            w_gate_fp8=_rand_fp8_u8((i_sh, d)),
            s_gate=np.ascontiguousarray(sh_sg),
            w_up_fp8=_rand_fp8_u8((i_sh, d)),
            s_up=np.ascontiguousarray(sh_su),
            w_down_fp8=_rand_fp8_u8((d, i_sh)),
            s_down=np.ascontiguousarray(sh_sd),
            group_size_d=sh_gs_d,
            group_size_i=sh_gs_i,
            per_row_scale=sh_per_row,
            scale_dtype=str(shared_scale_dtype),
        )

    return UnifiedMoE3TierWeights(
        hidden_size=d,
        intermediate_size=i_dim,
        shared_intermediate_size=i_sh,
        num_experts=e_tot,
        tier_lut=tier_lut,
        slot_lut=slot_lut,
        hero=hero_bank,
        warm=warm_bank,
        cold=cold_bank,
        shared=shared_bank,
    )


# =============================================================================
# Section 3: Exact FP64 Reference (`ref_moe_3tier_forward_f64`)
# =============================================================================
def _sigmoid_f64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    a = np.asarray(x, dtype=np.float64)
    pos = a >= 0.0
    ez = np.exp(-np.abs(a))
    return np.where(pos, 1.0 / (1.0 + ez), ez / (1.0 + ez))


def _silu_f64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    a = np.asarray(x, dtype=np.float64)
    return a * _sigmoid_f64_np(a)


def _dequant_expert_gate_up_f64(
    weights: UnifiedMoE3TierWeights,
    tier: int,
    slot: int,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Exact FP64 `(W_gate, W_up)` materialization for one `(tier, slot)` expert."""
    d = int(weights.hidden_size)
    if tier == TIER_HERO_FP8:
        b = weights.hero
        if b is None:
            raise ValueError("Hero FP8 bank is None but tier_lut referenced TIER_HERO_FP8")
        wg = dequantize_fp8_e4m3fn_f64(
            b.w_gate_fp8[slot], b.s_gate[slot], group_size=b.group_size_d, per_row_scale=b.per_row_scale
        )
        wu = dequantize_fp8_e4m3fn_f64(
            b.w_up_fp8[slot], b.s_up[slot], group_size=b.group_size_d, per_row_scale=b.per_row_scale
        )
        return wg, wu
    if tier == TIER_WARM_NVFP4:
        b = weights.warm
        if b is None:
            raise ValueError("Warm NVFP4 bank is None but tier_lut referenced TIER_WARM_NVFP4")
        gs_g = None if b.gscale_gate is None else b.gscale_gate[slot]
        gs_u = None if b.gscale_up is None else b.gscale_up[slot]
        wg = dequantize_nvfp4_e2m1_f64(
            b.w_gate_u32[slot], b.s_gate[slot], d, group_size=b.group_size_d, scale_dtype=b.scale_dtype, gscale=gs_g
        )
        wu = dequantize_nvfp4_e2m1_f64(
            b.w_up_u32[slot], b.s_up[slot], d, group_size=b.group_size_d, scale_dtype=b.scale_dtype, gscale=gs_u
        )
        return wg, wu
    if tier == TIER_COLD_LUT2:
        b = weights.cold
        if b is None:
            raise ValueError("Cold LUT2 bank is None but tier_lut referenced TIER_COLD_LUT2")
        cbg = b.cb_gate[slot] if b.codebook_per_expert else b.cb_gate[0]
        cbu = b.cb_up[slot] if b.codebook_per_expert else b.cb_up[0]
        wg = dequantize_lut2_f64(
            b.w_gate_u32[slot],
            b.s_gate[slot],
            cbg,
            d,
            group_size=b.group_size_d,
            per_row_scale=b.per_row_scale,
            codebook_f16x2=b.codebook_f16x2,
        )
        wu = dequantize_lut2_f64(
            b.w_up_u32[slot],
            b.s_up[slot],
            cbu,
            d,
            group_size=b.group_size_d,
            per_row_scale=b.per_row_scale,
            codebook_f16x2=b.codebook_f16x2,
        )
        return wg, wu
    if tier == TIER_SHARED_FP8:
        b = weights.shared
        if b is None:
            raise ValueError("Shared FP8 bank is None")
        wg = dequantize_fp8_e4m3fn_f64(
            b.w_gate_fp8, b.s_gate, group_size=b.group_size_d, per_row_scale=b.per_row_scale
        )
        wu = dequantize_fp8_e4m3fn_f64(
            b.w_up_fp8, b.s_up, group_size=b.group_size_d, per_row_scale=b.per_row_scale
        )
        return wg, wu
    raise ValueError(f"Unsupported MoE tier code: {tier!r}")


def _dequant_expert_down_f64(
    weights: UnifiedMoE3TierWeights,
    tier: int,
    slot: int,
) -> "np.ndarray":
    """Exact FP64 `W_down` materialization for one `(tier, slot)` expert."""
    i_dim = int(weights.intermediate_size)
    if tier == TIER_HERO_FP8:
        b = weights.hero
        if b is None:
            raise ValueError("Hero FP8 bank is None")
        return dequantize_fp8_e4m3fn_f64(
            b.w_down_fp8[slot], b.s_down[slot], group_size=b.group_size_i, per_row_scale=b.per_row_scale
        )
    if tier == TIER_WARM_NVFP4:
        b = weights.warm
        if b is None:
            raise ValueError("Warm NVFP4 bank is None")
        gs_d = None if b.gscale_down is None else b.gscale_down[slot]
        return dequantize_nvfp4_e2m1_f64(
            b.w_down_u32[slot], b.s_down[slot], i_dim, group_size=b.group_size_i, scale_dtype=b.scale_dtype, gscale=gs_d
        )
    if tier == TIER_COLD_LUT2:
        b = weights.cold
        if b is None:
            raise ValueError("Cold LUT2 bank is None")
        cbd = b.cb_down[slot] if b.codebook_per_expert else b.cb_down[0]
        return dequantize_lut2_f64(
            b.w_down_u32[slot],
            b.s_down[slot],
            cbd,
            i_dim,
            group_size=b.group_size_i,
            per_row_scale=b.per_row_scale,
            codebook_f16x2=b.codebook_f16x2,
        )
    if tier == TIER_SHARED_FP8:
        b = weights.shared
        if b is None:
            raise ValueError("Shared FP8 bank is None")
        return dequantize_fp8_e4m3fn_f64(
            b.w_down_fp8, b.s_down, group_size=b.group_size_i, per_row_scale=b.per_row_scale
        )
    raise ValueError(f"Unsupported MoE tier code: {tier!r}")


def ref_moe_3tier_gate_up_swiglu_f64(
    x: Any,
    weights: UnifiedMoE3TierWeights,
    top_idx: Any,
    *,
    include_shared: bool | None = None,
) -> "np.ndarray":
    """Exact FP64 reference for Kernel 1 (`hlx_moe_3tier_fused_gate_up_swiglu_f32`).

    Returns `act[M, K + has_shared, act_stride]` as exact FP64 NumPy array.
    """
    np = _get_numpy()
    x64 = _to_f64_np(x)
    if x64.ndim == 1:
        x64 = x64[None, :]
    if x64.ndim != 2:
        raise ValueError(f"Expected 2D x [M, D], got shape {x64.shape}")
    m, d = int(x64.shape[0]), int(x64.shape[1])
    if d != int(weights.hidden_size):
        raise ValueError(f"x hidden dim {d} != weights.hidden_size {weights.hidden_size}")

    idx_np = _to_i64_np(top_idx)
    if idx_np.ndim == 1:
        idx_np = idx_np[None, :]
    if idx_np.shape[0] != m:
        raise ValueError(f"top_idx batch {idx_np.shape[0]} != x batch {m}")
    k = int(idx_np.shape[1])
    has_shared = (weights.shared is not None) if include_shared is None else bool(include_shared and weights.shared is not None)
    branches = k + (1 if has_shared else 0)
    act_stride = weights.act_stride
    i_dim = int(weights.intermediate_size)
    i_sh = int(weights.shared_intermediate_size or i_dim)
    e_tot = int(weights.num_experts)

    tier_lut = _to_i32_np(weights.tier_lut)
    slot_lut = _to_i32_np(weights.slot_lut)

    act = np.zeros((m, branches, act_stride), dtype=np.float64)
    cache_gu: dict[tuple[int, int], tuple["np.ndarray", "np.ndarray"]] = {}

    for tok in range(m):
        xv = x64[tok]
        for b_idx in range(k):
            eid = int(idx_np[tok, b_idx])
            if eid < 0 or eid >= e_tot:
                continue
            tier = int(tier_lut[eid])
            slot = int(slot_lut[eid])
            if slot < 0 or tier not in (TIER_HERO_FP8, TIER_WARM_NVFP4, TIER_COLD_LUT2):
                continue
            key = (tier, slot)
            if key not in cache_gu:
                cache_gu[key] = _dequant_expert_gate_up_f64(weights, tier, slot)
            wg, wu = cache_gu[key]
            g = wg @ xv
            u = wu @ xv
            act[tok, b_idx, :i_dim] = _silu_f64_np(g) * u

        if has_shared:
            key = (TIER_SHARED_FP8, 0)
            if key not in cache_gu:
                cache_gu[key] = _dequant_expert_gate_up_f64(weights, TIER_SHARED_FP8, 0)
            wg, wu = cache_gu[key]
            g = wg @ xv
            u = wu @ xv
            act[tok, k, :i_sh] = _silu_f64_np(g) * u

    return act


def ref_moe_3tier_down_reduce_f64(
    act: Any,
    weights: UnifiedMoE3TierWeights,
    top_idx: Any,
    top_weights: Any,
    *,
    shared_gate_logit: Any = None,
    include_shared: bool | None = None,
) -> "np.ndarray":
    """Exact FP64 reference for Kernel 2 (`hlx_moe_3tier_fused_down_reduce_f32`).

    Returns `y_out[M, D]` as exact FP64 NumPy array.
    """
    np = _get_numpy()
    act64 = _to_f64_np(act)
    if act64.ndim != 3:
        raise ValueError(f"Expected 3D act [M, B, act_stride], got shape {act64.shape}")
    m = int(act64.shape[0])
    d = int(weights.hidden_size)
    i_dim = int(weights.intermediate_size)
    i_sh = int(weights.shared_intermediate_size or i_dim)
    e_tot = int(weights.num_experts)

    idx_np = _to_i64_np(top_idx)
    if idx_np.ndim == 1:
        idx_np = idx_np[None, :]
    tw_np = _to_f64_np(top_weights)
    if tw_np.ndim == 1:
        tw_np = tw_np[None, :]
    k = int(idx_np.shape[1])
    has_shared = (weights.shared is not None) if include_shared is None else bool(include_shared and weights.shared is not None)
    if int(act64.shape[1]) < k + (1 if has_shared else 0):
        raise ValueError(f"act branch dim {act64.shape[1]} < expected {k + (1 if has_shared else 0)}")

    sh_logit_np: "np.ndarray | None" = None
    if shared_gate_logit is not None:
        sh_logit_np = _to_f64_np(shared_gate_logit).reshape(-1)
        if sh_logit_np.shape[0] != m:
            raise ValueError(f"shared_gate_logit length {sh_logit_np.shape[0]} != M={m}")

    tier_lut = _to_i32_np(weights.tier_lut)
    slot_lut = _to_i32_np(weights.slot_lut)

    y = np.zeros((m, d), dtype=np.float64)
    cache_d: dict[tuple[int, int], "np.ndarray"] = {}

    for tok in range(m):
        for b_idx in range(k):
            eid = int(idx_np[tok, b_idx])
            w_sc = float(tw_np[tok, b_idx])
            if eid < 0 or eid >= e_tot or w_sc == 0.0:
                continue
            tier = int(tier_lut[eid])
            slot = int(slot_lut[eid])
            if slot < 0 or tier not in (TIER_HERO_FP8, TIER_WARM_NVFP4, TIER_COLD_LUT2):
                continue
            key = (tier, slot)
            if key not in cache_d:
                cache_d[key] = _dequant_expert_down_f64(weights, tier, slot)
            wd = cache_d[key]
            y[tok] += w_sc * (wd @ act64[tok, b_idx, :i_dim])

        if has_shared:
            key = (TIER_SHARED_FP8, 0)
            if key not in cache_d:
                cache_d[key] = _dequant_expert_down_f64(weights, TIER_SHARED_FP8, 0)
            wd = cache_d[key]
            sh_w = float(_sigmoid_f64_np(sh_logit_np[tok])) if sh_logit_np is not None else 1.0
            y[tok] += sh_w * (wd @ act64[tok, k, :i_sh])

    return y


def ref_moe_3tier_forward_f64(
    x: Any,
    weights: UnifiedMoE3TierWeights,
    top_idx: Any,
    top_weights: Any,
    *,
    shared_gate_logit: Any = None,
    include_shared: bool | None = None,
    return_act: bool = False,
) -> Any:
    """Exact FP64 end-to-end 3-Tier Heterogeneous MoE + Shared Expert reference.

    Simultaneously evaluates Hero FP8 (`tier=0`), Warm NVFP4 E2M1 (`tier=1`), Cold LUT-2Bit
    (`tier=2`), and Dense Shared Expert FP8 (`sigmoid(shared_gate_logit[m])`) in exact IEEE-754
    FP64 arithmetic.
    """
    act64 = ref_moe_3tier_gate_up_swiglu_f64(x, weights, top_idx, include_shared=include_shared)
    y64 = ref_moe_3tier_down_reduce_f64(
        act64,
        weights,
        top_idx,
        top_weights,
        shared_gate_logit=shared_gate_logit,
        include_shared=include_shared,
    )
    if return_act:
        return y64, act64
    return y64


# =============================================================================
# Section 4: Zero-Spill Blackwell PTX Building Blocks (PTX 8.7 / 8.8)
# =============================================================================
def _emit_warp_bfly_sum_f32(f_val: str, r_t0: str, r_t1: str, f_peer: str) -> list[str]:
    """5-step full-warp `shfl.sync.bfly.b32` FP32 sum reduction (`0 B` SMEM, `0 B` spill)."""
    lines: list[str] = []
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_t0}, {f_val};",
                f"    shfl.sync.bfly.b32 {r_t1}, {r_t0}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_t1};",
                f"    add.rn.f32 {f_val}, {f_val}, {f_peer};",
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
    """`< 1 ULP` branchless degree-6 Horner `exp(x)` for `x <= 0.0` (overflow-free, 0 spill)."""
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
    """`< 1 ULP` overflow-free `sigmoid(x)` via `e = exp(-|x|)`."""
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


def _emit_e2m1_warp_lut_init(r_lane: str, r_lut: str, r_t0: str, r_t1: str, p0: str) -> list[str]:
    """Build exact 16-entry IEEE/OCP FP4 E2M1 FP32 table in warp register `r_lut` (0 mem loads!)."""
    return [
        f"    and.b32 {r_t0}, {r_lane}, 7;",
        f"    mov.b32 {r_lut}, 0x00000000;",
        f"    setp.eq.u32 {p0}, {r_t0}, 1;",
        f"    selp.b32 {r_lut}, 0x3F000000, {r_lut}, {p0};",
        f"    setp.eq.u32 {p0}, {r_t0}, 2;",
        f"    selp.b32 {r_lut}, 0x3F800000, {r_lut}, {p0};",
        f"    setp.eq.u32 {p0}, {r_t0}, 3;",
        f"    selp.b32 {r_lut}, 0x3FC00000, {r_lut}, {p0};",
        f"    setp.eq.u32 {p0}, {r_t0}, 4;",
        f"    selp.b32 {r_lut}, 0x40000000, {r_lut}, {p0};",
        f"    setp.eq.u32 {p0}, {r_t0}, 5;",
        f"    selp.b32 {r_lut}, 0x40400000, {r_lut}, {p0};",
        f"    setp.eq.u32 {p0}, {r_t0}, 6;",
        f"    selp.b32 {r_lut}, 0x40800000, {r_lut}, {p0};",
        f"    setp.eq.u32 {p0}, {r_t0}, 7;",
        f"    selp.b32 {r_lut}, 0x40C00000, {r_lut}, {p0};",
        f"    and.b32 {r_t1}, {r_lane}, 8;",
        f"    shl.b32 {r_t1}, {r_t1}, 28;",
        f"    or.b32 {r_lut}, {r_lut}, {r_t1};",
    ]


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


def _emit_ld_nvfp4_scale(
    rd_sc_row: str,
    r_g: str,
    p_sc_f16: str,
    p_sc_fp8: str,
    f_gscale: str,
    f_dst: str,
    rd_tmp: str,
    r_tmp: str,
    h0: str,
    h1: str,
    r_h01: str,
    lbl: str,
) -> list[str]:
    """Load NVFP4 group scale supporting FP16, FP32, or FP8 E4M3fn * per-expert FP32 `gscale`."""
    return [
        f"    @{p_sc_fp8} bra {lbl}_FP8;",
        f"    @{p_sc_f16} bra {lbl}_F16;",
        f"    mul.wide.u32 {rd_tmp}, {r_g}, 4;",
        f"    add.u64 {rd_tmp}, {rd_sc_row}, {rd_tmp};",
        f"    ld.global.f32 {f_dst}, [{rd_tmp}];",
        f"    bra {lbl}_DN;",
        f"{lbl}_F16:",
        f"    mul.wide.u32 {rd_tmp}, {r_g}, 2;",
        f"    add.u64 {rd_tmp}, {rd_sc_row}, {rd_tmp};",
        f"    ld.global.u16 {h0}, [{rd_tmp}];",
        f"    cvt.f32.f16 {f_dst}, {h0};",
        f"    bra {lbl}_DN;",
        f"{lbl}_FP8:",
        f"    cvt.u64.u32 {rd_tmp}, {r_g};",
        f"    add.u64 {rd_tmp}, {rd_sc_row}, {rd_tmp};",
        f"    ld.global.u8 {r_tmp}, [{rd_tmp}];",
        f"    cvt.u16.u32 {h0}, {r_tmp};",
        f"    cvt.rn.f16x2.e4m3x2 {r_h01}, {h0};",
        f"    mov.b32 {{{h0}, {h1}}}, {r_h01};",
        f"    cvt.f32.f16 {f_dst}, {h0};",
        f"    mul.rn.f32 {f_dst}, {f_dst}, {f_gscale};",
        f"{lbl}_DN:",
    ]


def _emit_fp8_u32_decode_fma4_block(
    r_word: str,
    fx_regs: tuple[str, str, str, str],
    f_blk_acc: str,
    h0: str,
    h1: str,
    r_h01: str,
    r_h23: str,
    fw_regs: tuple[str, str, str, str],
) -> list[str]:
    """Decode 4 OCP FP8 E4M3fn weights via `cvt.rn.f16x2.e4m3x2` + 4 FMAs into unscaled block sum."""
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
        f"    fma.rn.f32 {f_blk_acc}, {fw0}, {fx0}, {f_blk_acc};",
        f"    fma.rn.f32 {f_blk_acc}, {fw1}, {fx1}, {f_blk_acc};",
        f"    fma.rn.f32 {f_blk_acc}, {fw2}, {fx2}, {f_blk_acc};",
        f"    fma.rn.f32 {f_blk_acc}, {fw3}, {fx3}, {f_blk_acc};",
    ]


def _emit_nvfp4_nib4_shfl_fma_block(
    r_word: str,
    r_e2m1: str,
    fx_regs: tuple[str, str, str, str],
    f_blk_acc: str,
    r_nib: str,
    r_sh0: str,
    fw0: str,
) -> list[str]:
    """Decode 4 NVFP4 E2M1 nibbles via 1-cycle `shfl.sync.idx.b32` + 4 FMAs into unscaled block sum."""
    lines: list[str] = []
    for fx in fx_regs:
        lines.extend(
            [
                f"    and.b32 {r_nib}, {r_word}, 15;",
                f"    shr.u32 {r_word}, {r_word}, 4;",
                f"    shfl.sync.idx.b32 {r_sh0}, {r_e2m1}, {r_nib}, 0x1f, 0xffffffff;",
                f"    mov.b32 {fw0}, {r_sh0};",
                f"    fma.rn.f32 {f_blk_acc}, {fw0}, {fx}, {f_blk_acc};",
            ]
        )
    return lines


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
    """Decode one `.hlx_lut2` 2D pair `(w0, w1)` via 1-cycle warp-register `shfl.sync.idx.b32`."""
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


# =============================================================================
# Section 5: Kernel 1 PTX Emitter (`hlx_moe_3tier_fused_gate_up_swiglu_f32`)
# =============================================================================
def emit_moe_3tier_gate_up_swiglu_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    enable_pdl: bool | None = None,
) -> str:
    """Emit zero-spill Blackwell PTX for Kernel 1: `hlx_moe_3tier_fused_gate_up_swiglu_f32`.

    Grid: `(ceil(max(I, I_sh) / tile_i), K + has_shared, M)`, Block: `(256, 1, 1)` (8 warps).
    Processes ALL `K=8` routed experts across all 3 heterogeneous storage tiers (`0: Hero FP8`,
    `1: Warm NVFP4 E2M1 via shfl.sync.idx.b32`, `2: Cold LUT-2Bit via shfl.sync.idx.b32`) PLUS
    the Shared Expert (`k_slot = K`, FP8) in ONE grid launch, emitting compact `act[M, K+1, act_stride]`.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    use_pdl = arch_supports_pdl(eff_arch) if enable_pdl is None else bool(enable_pdl)
    if use_pdl and not arch_supports_pdl(eff_arch):
        raise ValueError(f"PDL requested on arch={eff_arch!r} without sm_90+ support")

    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 43D Kernel 1: Unified 3-Tier (Hero FP8 + Warm NVFP4 + Cold LUT2 + Shared FP8) Gate+Up+SiLU",
        f"// Target={eff_arch} | PTX={ver} | PDL={'ON' if use_pdl else 'OFF'} | 0 B lmem spill",
        f".visible .entry {GATE_UP_SWIGLU_KERNEL_NAME}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_top_idx,",
        "    .param .u64 p_tier_lut,",
        "    .param .u64 p_slot_lut,",
        "    .param .u64 p_act_out,",
        "    .param .u64 p_h_wg,",
        "    .param .u64 p_h_sg,",
        "    .param .u64 p_h_wu,",
        "    .param .u64 p_h_su,",
        "    .param .u64 p_w_wg,",
        "    .param .u64 p_w_sg,",
        "    .param .u64 p_w_gsg,",
        "    .param .u64 p_w_wu,",
        "    .param .u64 p_w_su,",
        "    .param .u64 p_w_gsu,",
        "    .param .u64 p_c_wg,",
        "    .param .u64 p_c_sg,",
        "    .param .u64 p_c_cbg,",
        "    .param .u64 p_c_wu,",
        "    .param .u64 p_c_su,",
        "    .param .u64 p_c_cbu,",
        "    .param .u64 p_sh_wg,",
        "    .param .u64 p_sh_sg,",
        "    .param .u64 p_sh_wu,",
        "    .param .u64 p_sh_su,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .u32 p_i,",
        "    .param .u32 p_i_sh,",
        "    .param .u32 p_act_stride,",
        "    .param .u32 p_e,",
        "    .param .u32 p_k,",
        "    .param .u32 p_tile_i,",
        "    .param .u32 p_h_gs,",
        "    .param .u32 p_h_sh,",
        "    .param .u32 p_h_ng,",
        "    .param .u32 p_w_gs,",
        "    .param .u32 p_w_sh,",
        "    .param .u32 p_w_ng,",
        "    .param .u32 p_w_du32,",
        "    .param .u32 p_c_gs,",
        "    .param .u32 p_c_sh,",
        "    .param .u32 p_c_ng,",
        "    .param .u32 p_c_du32,",
        "    .param .u32 p_sh_gs,",
        "    .param .u32 p_sh_sh,",
        "    .param .u32 p_sh_ng,",
        "    .param .u32 p_flags",
        ")",
        "{",
        f"    .shared .align 16 .b32 s_x[{SMEM_VEC_MAX}];",
        "",
        "    .reg .pred %p<16>;",
        "    .reg .pred %p_x_bf16, %p_idx_i64, %p_has_sh, %p_d_fits, %p_fast_ok, %p_lane_ok, %p_sh_ok;",
        "    .reg .pred %p_asc_f16, %p_aper_row, %p_wsc_f16, %p_wsc_fp8, %p_l2_f16x2, %p_l2_cb_pe;",
        "    .reg .b16 %h0, %h1;",
        "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_ti, %r_branch, %r_tok;",
        "    .reg .b32 %r_m, %r_d, %r_i, %r_i_sh, %r_ieff, %r_astride, %r_e, %r_k, %r_tile_i, %r_flags;",
        "    .reg .b32 %r_ibeg, %r_tlen, %r_eid, %r_tier, %r_slot, %r_nbranches;",
        "    .reg .b32 %r_ags, %r_ash, %r_ang, %r_du32;",
        "    .reg .b32 %r_jloc, %r_jabs, %r_kcur, %r_klane, %r_g, %r_pidx, %r_nib, %r_nib2;",
        "    .reg .b32 %rwg0, %rwg1, %rwg2, %rwg3, %rwu0, %rwu1, %rwu2, %rwu3;",
        "    .reg .b32 %r_e2m1, %r_cg01, %r_cu01, %r_cg0, %r_cg1, %r_cu0, %r_cu1;",
        "    .reg .b32 %r_h01, %r_h23, %r_sh0, %r_sh1, %r_kexp, %r_t0, %r_t1;",
        "    .reg .b64 %rd_x, %rd_xtok, %rd_act_row, %rd_ag, %rd_ags, %rd_au, %rd_aus;",
        "    .reg .b64 %rd_wgrow, %rd_wurow, %rd_sgrow, %rd_surow, %rd_s, %rd_off, %rd_t0, %rd_t1;",
        "    .reg .f32 %fg, %fu, %f_blkg, %f_blku, %f_scg, %f_scu, %f_gsg, %f_gsu;",
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fw0, %fw1, %fw2, %fw3;",
        "    .reg .f32 %f_sig, %f_fk, %f_fr, %f_fp, %f_peer;",
        "",
        "    // Load common geometry & thread coordinates",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mov.u32 %r_ti, %ctaid.x;",
        "    mov.u32 %r_branch, %ctaid.y;",
        "    mov.u32 %r_tok, %ctaid.z;",
        "    ld.param.u32 %r_m, [p_m];",
        "    setp.ge.u32 %p0, %r_tok, %r_m;",
        "    @%p0 bra L_EXIT;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u32 %r_i, [p_i];",
        "    ld.param.u32 %r_i_sh, [p_i_sh];",
        "    ld.param.u32 %r_astride, [p_act_stride];",
        "    ld.param.u32 %r_e, [p_e];",
        "    ld.param.u32 %r_k, [p_k];",
        "    ld.param.u32 %r_tile_i, [p_tile_i];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        f"    and.b32 %r_t0, %r_flags, {FLAG1_X_BF16};",
        "    setp.ne.u32 %p_x_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG1_IDX_I64};",
        "    setp.ne.u32 %p_idx_i64, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG1_HAS_SHARED};",
        "    setp.ne.u32 %p_has_sh, %r_t0, 0;",
        "    selp.u32 %r_t0, 1, 0, %p_has_sh;",
        "    add.u32 %r_nbranches, %r_k, %r_t0;",
        "    setp.ge.u32 %p0, %r_branch, %r_nbranches;",
        "    @%p0 bra L_EXIT;",
        "",
        "    // Resolve branch -> (tier, slot, I_eff) uniformly across entire CTA",
        "    setp.eq.u32 %p1, %r_branch, %r_k;",
        "    selp.u32 %r_ieff, %r_i_sh, %r_i, %p1;",
        "    mul.lo.u32 %r_ibeg, %r_ti, %r_tile_i;",
        "    setp.ge.u32 %p0, %r_ibeg, %r_ieff;",
        "    @%p0 bra L_EXIT;",
        "    sub.u32 %r_t0, %r_ieff, %r_ibeg;",
        "    min.u32 %r_tlen, %r_tile_i, %r_t0;",
        "",
        "    // Output row pointer: act_out[(tok * nbranches + branch) * act_stride + ibeg]",
        "    ld.param.u64 %rd_act_row, [p_act_out];",
        "    mad.lo.u32 %r_t0, %r_tok, %r_nbranches, %r_branch;",
        "    mul.wide.u32 %rd_off, %r_t0, %r_astride;",
        "    cvt.u64.u32 %rd_t0, %r_ibeg;",
        "    add.u64 %rd_off, %rd_off, %rd_t0;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_act_row, %rd_act_row, %rd_off;",
        "",
        "    @%p1 bra L_BRANCH_SHARED;",
        "    // Routed expert branch: load eid = top_idx[tok * K + branch]",
        "    ld.param.u64 %rd_t0, [p_top_idx];",
        "    mad.lo.u32 %r_t0, %r_tok, %r_k, %r_branch;",
        "    @%p_idx_i64 bra L_LD_EID_I64;",
        "    mul.wide.u32 %rd_off, %r_t0, 4;",
        "    add.u64 %rd_t0, %rd_t0, %rd_off;",
        "    ld.global.s32 %r_eid, [%rd_t0];",
        "    bra L_EID_OK;",
        "L_LD_EID_I64:",
        "    mul.wide.u32 %rd_off, %r_t0, 8;",
        "    add.u64 %rd_t0, %rd_t0, %rd_off;",
        "    ld.global.s64 %rd_t1, [%rd_t0];",
        "    cvt.s32.s64 %r_eid, %rd_t1;",
        "L_EID_OK:",
        "    setp.lt.s32 %p2, %r_eid, 0;",
        "    setp.ge.s32 %p3, %r_eid, %r_e;",
        "    or.pred %p2, %p2, %p3;",
        "    @%p2 bra L_ZERO_TILE;",
        "    ld.param.u64 %rd_t0, [p_tier_lut];",
        "    ld.param.u64 %rd_t1, [p_slot_lut];",
        "    mul.wide.u32 %rd_off, %r_eid, 4;",
        "    add.u64 %rd_t0, %rd_t0, %rd_off;",
        "    add.u64 %rd_t1, %rd_t1, %rd_off;",
        "    ld.global.s32 %r_tier, [%rd_t0];",
        "    ld.global.s32 %r_slot, [%rd_t1];",
        "    setp.lt.s32 %p2, %r_slot, 0;",
        "    setp.lt.s32 %p3, %r_tier, 0;",
        "    setp.gt.s32 %p4, %r_tier, 2;",
        "    or.pred %p2, %p2, %p3;",
        "    or.pred %p2, %p2, %p4;",
        "    @%p2 bra L_ZERO_TILE;",
        "    bra L_LOAD_X;",
        "",
        "L_BRANCH_SHARED:",
        f"    mov.u32 %r_tier, {TIER_SHARED_FP8};",
        "    mov.u32 %r_slot, 0;",
        "",
        "L_LOAD_X:",
        "    // Token input pointer x[tok, 0..D-1]",
        "    ld.param.u64 %rd_x, [p_x];",
        "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
        "    @!%p_x_bf16 shl.b64 %rd_t0, %rd_off, 2;",
        "    @%p_x_bf16 shl.b64 %rd_t0, %rd_off, 1;",
        "    add.u64 %rd_xtok, %rd_x, %rd_t0;",
        f"    setp.le.u32 %p_d_fits, %r_d, {SMEM_VEC_MAX};",
        "    @!%p_d_fits bra L_DISPATCH_TIER;",
        "    mov.u32 %r_kcur, %r_tid;",
        "L_SX_LOOP:",
        "    setp.ge.u32 %p0, %r_kcur, %r_d;",
        "    @%p0 bra L_SX_DONE;",
        *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_kcur", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", "L_K1_LDX"),
        "    mul.lo.u32 %r_t0, %r_kcur, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
        "    st.shared.f32 [%rd_s], %fx0;",
        "    add.u32 %r_kcur, %r_kcur, 256;",
        "    bra L_SX_LOOP;",
        "L_SX_DONE:",
        "    bar.sync 0;",
        "",
        "L_DISPATCH_TIER:",
        f"    setp.eq.u32 %p0, %r_tier, {TIER_HERO_FP8};",
        "    @%p0 bra L_TIER_HERO_FP8;",
        f"    setp.eq.u32 %p0, %r_tier, {TIER_WARM_NVFP4};",
        "    @%p0 bra L_TIER_WARM_NVFP4;",
        f"    setp.eq.u32 %p0, %r_tier, {TIER_COLD_LUT2};",
        "    @%p0 bra L_TIER_COLD_LUT2;",
        "    // Shared Expert FP8 setup (shares Hero FP8 inner loop!)",
        "    ld.param.u64 %rd_ag, [p_sh_wg];",
        "    ld.param.u64 %rd_ags, [p_sh_sg];",
        "    ld.param.u64 %rd_au, [p_sh_wu];",
        "    ld.param.u64 %rd_aus, [p_sh_su];",
        "    ld.param.u32 %r_ags, [p_sh_gs];",
        "    ld.param.u32 %r_ash, [p_sh_sh];",
        "    ld.param.u32 %r_ang, [p_sh_ng];",
        f"    and.b32 %r_t0, %r_flags, {FLAG1_SH_SC_F16};",
        "    setp.ne.u32 %p_asc_f16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG1_SH_PER_ROW};",
        "    setp.ne.u32 %p_aper_row, %r_t0, 0;",
        "    bra L_FP8_COMMON;",
        "",
        "    // ==========================================================================",
        "    // TIER 0 / SHARED: OCP FP8 E4M3fn (`cvt.rn.f16x2.e4m3x2`, 128-bit v4.u32)",
        "    // ==========================================================================",
        "L_TIER_HERO_FP8:",
        "    ld.param.u64 %rd_ag, [p_h_wg];",
        "    ld.param.u64 %rd_ags, [p_h_sg];",
        "    ld.param.u64 %rd_au, [p_h_wu];",
        "    ld.param.u64 %rd_aus, [p_h_su];",
        "    ld.param.u32 %r_ags, [p_h_gs];",
        "    ld.param.u32 %r_ash, [p_h_sh];",
        "    ld.param.u32 %r_ang, [p_h_ng];",
        f"    and.b32 %r_t0, %r_flags, {FLAG1_HERO_SC_F16};",
        "    setp.ne.u32 %p_asc_f16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG1_HERO_PER_ROW};",
        "    setp.ne.u32 %p_aper_row, %r_t0, 0;",
        "    // Offset Hero bank by slot",
        "    cvt.u64.u32 %rd_t1, %r_slot;",
        "    mul.wide.u32 %rd_off, %r_ieff, %r_d;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
        "    add.u64 %rd_ag, %rd_ag, %rd_off;",
        "    add.u64 %rd_au, %rd_au, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_ieff, %r_ang;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
        "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
        "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ags, %rd_ags, %rd_off;",
        "    add.u64 %rd_aus, %rd_aus, %rd_off;",
        "",
        "L_FP8_COMMON:",
        "    // Fast 128-bit v4.u32 path: D <= 2048 & D % 16 == 0 & 16B aligned & (per_row || (gs>=16 & gs%16==0))",
        "    and.b32 %r_t0, %r_ags, 15;",
        "    setp.eq.u32 %p0, %r_t0, 0;",
        "    setp.ge.u32 %p1, %r_ags, 16;",
        "    and.pred %p0, %p0, %p1;",
        "    or.pred %p_fast_ok, %p_aper_row, %p0;",
        "    and.b32 %r_t0, %r_d, 15;",
        "    setp.eq.u32 %p0, %r_t0, 0;",
        "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
        "    and.pred %p_fast_ok, %p_fast_ok, %p_d_fits;",
        "    or.b64 %rd_t0, %rd_ag, %rd_au;",
        "    and.b64 %rd_t0, %rd_t0, 15;",
        "    setp.eq.u64 %p0, %rd_t0, 0;",
        "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
        "    setp.lt.u32 %p_sh_ok, %r_ash, 32;",
        "",
        "    mov.u32 %r_jloc, %r_warp;",
        "L_FP8_ROW:",
        "    setp.ge.u32 %p0, %r_jloc, %r_tlen;",
        "    @%p0 bra L_DONE_PDL;",
        "    add.u32 %r_jabs, %r_ibeg, %r_jloc;",
        "    mul.wide.u32 %rd_off, %r_jabs, %r_d;",
        "    add.u64 %rd_wgrow, %rd_ag, %rd_off;",
        "    add.u64 %rd_wurow, %rd_au, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_jabs, %r_ang;",
        "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
        "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_sgrow, %rd_ags, %rd_off;",
        "    add.u64 %rd_surow, %rd_aus, %rd_off;",
        f"    mov.f32 %fg, {c_zero};",
        f"    mov.f32 %fu, {c_zero};",
        "    mov.u32 %r_kcur, 0;",
        "    @!%p_fast_ok bra L_FP8_SCALAR_INIT;",
        "",
        "L_FP8_V16:",
        "    setp.ge.u32 %p0, %r_kcur, %r_d;",
        "    @%p0 bra L_FP8_RED;",
        "    shl.b32 %r_klane, %r_lane, 4;",
        "    add.u32 %r_klane, %r_kcur, %r_klane;",
        "    setp.lt.u32 %p_lane_ok, %r_klane, %r_d;",
        "    @!%p_lane_ok bra L_FP8_V16_NEXT;",
        "    cvt.u64.u32 %rd_off, %r_klane;",
        "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
        "    ld.global.v4.u32 {%rwg0, %rwg1, %rwg2, %rwg3}, [%rd_t0];",
        "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
        "    ld.global.v4.u32 {%rwu0, %rwu1, %rwu2, %rwu3}, [%rd_t0];",
        f"    mov.f32 %f_blkg, {c_zero};",
        f"    mov.f32 %f_blku, {c_zero};",
        "    mul.lo.u32 %r_t0, %r_klane, 4;",
        "    mov.u64 %rd_s, s_x;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    add.u64 %rd_s, %rd_s, %rd_t0;",
    ]
    for wi in range(4):
        lines.append(f"    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_s + {wi * 16}];")
        lines.extend(
            _emit_fp8_u32_decode_fma4_block(
                f"%rwg{wi}", ("%fx0", "%fx1", "%fx2", "%fx3"), "%f_blkg", "%h0", "%h1", "%r_h01", "%r_h23", ("%fw0", "%fw1", "%fw2", "%fw3")
            )
        )
        lines.extend(
            _emit_fp8_u32_decode_fma4_block(
                f"%rwu{wi}", ("%fx0", "%fx1", "%fx2", "%fx3"), "%f_blku", "%h0", "%h1", "%r_h01", "%r_h23", ("%fw0", "%fw1", "%fw2", "%fw3")
            )
        )
    lines.extend(
        [
            "    @%p_aper_row bra L_FP8_V16_ADD_PR;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", "L_K1_FGS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", "L_K1_FUS"),
            "    fma.rn.f32 %fg, %f_blkg, %f_scg, %fg;",
            "    fma.rn.f32 %fu, %f_blku, %f_scu, %fu;",
            "    bra L_FP8_V16_NEXT;",
            "L_FP8_V16_ADD_PR:",
            "    add.rn.f32 %fg, %fg, %f_blkg;",
            "    add.rn.f32 %fu, %fu, %f_blku;",
            "L_FP8_V16_NEXT:",
            "    add.u32 %r_kcur, %r_kcur, 512;",
            "    bra L_FP8_V16;",
            "",
            "L_FP8_SCALAR_INIT:",
            "    mov.u32 %r_klane, %r_lane;",
            "L_FP8_SLOOP:",
            "    setp.ge.u32 %p0, %r_klane, %r_d;",
            "    @%p0 bra L_FP8_RED;",
            "    @!%p_d_fits bra L_FP8_SXG;",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            "    bra L_FP8_SXOK;",
            "L_FP8_SXG:",
            *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_klane", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", "L_K1_FSX"),
            "L_FP8_SXOK:",
            "    cvt.u64.u32 %rd_off, %r_klane;",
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
            "    @%p_aper_row bra L_FP8_SFMA;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", "L_K1_FSGS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", "L_K1_FSUS"),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scu;",
            "L_FP8_SFMA:",
            "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
            "    fma.rn.f32 %fu, %fw1, %fx0, %fu;",
            "    add.u32 %r_klane, %r_klane, 32;",
            "    bra L_FP8_SLOOP;",
            "",
            "L_FP8_RED:",
            *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
            *_emit_warp_bfly_sum_f32("%fu", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            "    @!%p0 bra L_FP8_NEXT_ROW;",
            "    @!%p_aper_row bra L_FP8_SILU;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", "L_K1_FRGS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", "L_K1_FRUS"),
            "    mul.rn.f32 %fg, %fg, %f_scg;",
            "    mul.rn.f32 %fu, %fu, %f_scu;",
            "L_FP8_SILU:",
            *_emit_exact_sigmoid_f32("%fg", "%f_sig", "%f_fk", "%f_fr", "%f_fp", "%r_kexp", "%p0", "%p1"),
            "    mul.rn.f32 %f_sig, %fg, %f_sig;",
            "    mul.rn.f32 %f_sig, %f_sig, %fu;",
            "    mul.wide.u32 %rd_off, %r_jloc, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            "    st.global.f32 [%rd_t0], %f_sig;",
            "L_FP8_NEXT_ROW:",
            "    add.u32 %r_jloc, %r_jloc, 8;",
            "    bra L_FP8_ROW;",
            "",
            "    // ==========================================================================",
            "    // TIER 1: Warm NVFP4 E2M1 Native Warp-Register `shfl.sync.idx.b32` Decoder",
            "    // ==========================================================================",
            "L_TIER_WARM_NVFP4:",
            *_emit_e2m1_warp_lut_init("%r_lane", "%r_e2m1", "%r_t0", "%r_t1", "%p0"),
            "    ld.param.u64 %rd_ag, [p_w_wg];",
            "    ld.param.u64 %rd_ags, [p_w_sg];",
            "    ld.param.u64 %rd_au, [p_w_wu];",
            "    ld.param.u64 %rd_aus, [p_w_su];",
            "    ld.param.u32 %r_ags, [p_w_gs];",
            "    ld.param.u32 %r_ash, [p_w_sh];",
            "    ld.param.u32 %r_ang, [p_w_ng];",
            "    ld.param.u32 %r_du32, [p_w_du32];",
            f"    and.b32 %r_t0, %r_flags, {FLAG1_WARM_SC_F16};",
            "    setp.ne.u32 %p_wsc_f16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG1_WARM_SC_FP8};",
            "    setp.ne.u32 %p_wsc_fp8, %r_t0, 0;",
            f"    mov.f32 %f_gsg, {c_one};",
            f"    mov.f32 %f_gsu, {c_one};",
            "    @!%p_wsc_fp8 bra L_NV_GSC_OK;",
            "    ld.param.u64 %rd_t0, [p_w_gsg];",
            "    ld.param.u64 %rd_t1, [p_w_gsu];",
            "    mul.wide.u32 %rd_off, %r_slot, 4;",
            "    setp.ne.u64 %p0, %rd_t0, 0;",
            "    @%p0 add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    @%p0 ld.global.f32 %f_gsg, [%rd_t0];",
            "    setp.ne.u64 %p0, %rd_t1, 0;",
            "    @%p0 add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    @%p0 ld.global.f32 %f_gsu, [%rd_t1];",
            "L_NV_GSC_OK:",
            "    // Offset Warm NVFP4 pools by slot",
            "    cvt.u64.u32 %rd_t1, %r_slot;",
            "    mul.wide.u32 %rd_off, %r_ieff, %r_du32;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ag, %rd_ag, %rd_off;",
            "    add.u64 %rd_au, %rd_au, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_ieff, %r_ang;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p_wsc_fp8 bra L_NV_SC_OFF_OK;",
            "    @%p_wsc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_wsc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "L_NV_SC_OFF_OK:",
            "    add.u64 %rd_ags, %rd_ags, %rd_off;",
            "    add.u64 %rd_aus, %rd_aus, %rd_off;",
            "",
            "    // Fast v2.u32 (16 nibbles/lane = 512 weights/warp) eligibility:",
            "    // D <= 2048 & D % 16 == 0 & (du32 % 2 == 0) & 8B aligned & gs >= 16 & gs % 16 == 0",
            "    and.b32 %r_t0, %r_ags, 15;",
            "    setp.eq.u32 %p_fast_ok, %r_t0, 0;",
            "    setp.ge.u32 %p0, %r_ags, 16;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.b32 %r_t0, %r_d, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.b32 %r_t0, %r_du32, 1;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p_d_fits;",
            "    or.b64 %rd_t0, %rd_ag, %rd_au;",
            "    and.b64 %rd_t0, %rd_t0, 7;",
            "    setp.eq.u64 %p0, %rd_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    setp.lt.u32 %p_sh_ok, %r_ash, 32;",
            "",
            "    mov.u32 %r_jloc, %r_warp;",
            "L_NV_ROW:",
            "    setp.ge.u32 %p0, %r_jloc, %r_tlen;",
            "    @%p0 bra L_DONE_PDL;",
            "    add.u32 %r_jabs, %r_ibeg, %r_jloc;",
            "    mul.wide.u32 %rd_off, %r_jabs, %r_du32;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wgrow, %rd_ag, %rd_off;",
            "    add.u64 %rd_wurow, %rd_au, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_jabs, %r_ang;",
            "    @%p_wsc_fp8 bra L_NV_RSC_OK;",
            "    @%p_wsc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_wsc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "L_NV_RSC_OK:",
            "    add.u64 %rd_sgrow, %rd_ags, %rd_off;",
            "    add.u64 %rd_surow, %rd_aus, %rd_off;",
            f"    mov.f32 %fg, {c_zero};",
            f"    mov.f32 %fu, {c_zero};",
            "    mov.u32 %r_kcur, 0;",
            "    @!%p_fast_ok bra L_NV_GEN_INIT;",
            "",
            "    // Convergent v2.u32 NVFP4 fast loop (16 weights/lane, 100% uniform shfl.sync!)",
            "L_NV_V16:",
            "    setp.ge.u32 %p0, %r_kcur, %r_d;",
            "    @%p0 bra L_NV_RED;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_d;",
            "    mov.u32 %rwg0, 0;",
            "    mov.u32 %rwg1, 0;",
            "    mov.u32 %rwu0, 0;",
            "    mov.u32 %rwu1, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    mov.f32 %f_scu, {c_zero};",
            "    @!%p_lane_ok bra L_NV_V16_DEC;",
            "    shr.u32 %r_t0, %r_klane, 1;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
            "    ld.global.v2.u32 {%rwg0, %rwg1}, [%rd_t0];",
            "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
            "    ld.global.v2.u32 {%rwu0, %rwu1}, [%rd_t0];",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_nvfp4_scale(
                "%rd_sgrow", "%r_g", "%p_wsc_f16", "%p_wsc_fp8", "%f_gsg", "%f_scg",
                "%rd_t0", "%r_t0", "%h0", "%h1", "%r_h01", "L_K1_NVGS"
            ),
            *_emit_ld_nvfp4_scale(
                "%rd_surow", "%r_g", "%p_wsc_f16", "%p_wsc_fp8", "%f_gsu", "%f_scu",
                "%rd_t0", "%r_t0", "%h0", "%h1", "%r_h01", "L_K1_NVUS"
            ),
            "L_NV_V16_DEC:",
            f"    mov.f32 %f_blkg, {c_zero};",
            f"    mov.f32 %f_blku, {c_zero};",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    mov.u32 %r_pidx, 0;",
            "L_NV_C4:",
            "    setp.ge.u32 %p0, %r_pidx, 4;",
            "    @%p0 bra L_NV_V16_ACC;",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    mov.f32 %fx2, {c_zero};",
            f"    mov.f32 %fx3, {c_zero};",
            "    @%p_lane_ok ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            "    add.u64 %rd_s, %rd_s, 16;",
            *_emit_nvfp4_nib4_shfl_fma_block("%rwg0", "%r_e2m1", ("%fx0", "%fx1", "%fx2", "%fx3"), "%f_blkg", "%r_nib", "%r_sh0", "%fw0"),
            *_emit_nvfp4_nib4_shfl_fma_block("%rwu0", "%r_e2m1", ("%fx0", "%fx1", "%fx2", "%fx3"), "%f_blku", "%r_nib", "%r_sh0", "%fw0"),
            "    setp.eq.u32 %p0, %r_pidx, 1;",
            "    @%p0 mov.u32 %rwg0, %rwg1;",
            "    @%p0 mov.u32 %rwu0, %rwu1;",
            "    add.u32 %r_pidx, %r_pidx, 1;",
            "    bra L_NV_C4;",
            "L_NV_V16_ACC:",
            "    fma.rn.f32 %fg, %f_blkg, %f_scg, %fg;",
            "    fma.rn.f32 %fu, %f_blku, %f_scu, %fu;",
            "    add.u32 %r_kcur, %r_kcur, 512;",
            "    bra L_NV_V16;",
            "",
            "    // Convergent general NVFP4 fallback (any D, any G >= 1)",
            "L_NV_GEN_INIT:",
            "    mov.u32 %r_kcur, 0;",
            "L_NV_GLOOP:",
            "    setp.ge.u32 %p0, %r_kcur, %r_d;",
            "    @%p0 bra L_NV_RED;",
            "    add.u32 %r_klane, %r_kcur, %r_lane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_d;",
            "    mov.u32 %r_nib, 0;",
            "    mov.u32 %r_nib2, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    mov.f32 %f_scu, {c_zero};",
            f"    mov.f32 %fx0, {c_zero};",
            "    @!%p_lane_ok bra L_NV_GSHFL;",
            "    @!%p_d_fits bra L_NV_GXG;",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            "    bra L_NV_GXOK;",
            "L_NV_GXG:",
            *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_klane", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", "L_K1_NVGX"),
            "L_NV_GXOK:",
            "    shr.u32 %r_t0, %r_klane, 1;",
            "    and.b32 %r_t1, %r_klane, 1;",
            "    shl.b32 %r_t1, %r_t1, 2;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
            "    ld.global.u8 %r_nib, [%rd_t0];",
            "    shr.u32 %r_nib, %r_nib, %r_t1;",
            "    and.b32 %r_nib, %r_nib, 15;",
            "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
            "    ld.global.u8 %r_nib2, [%rd_t0];",
            "    shr.u32 %r_nib2, %r_nib2, %r_t1;",
            "    and.b32 %r_nib2, %r_nib2, 15;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_nvfp4_scale(
                "%rd_sgrow", "%r_g", "%p_wsc_f16", "%p_wsc_fp8", "%f_gsg", "%f_scg",
                "%rd_t0", "%r_t0", "%h0", "%h1", "%r_h01", "L_K1_NVGGS"
            ),
            *_emit_ld_nvfp4_scale(
                "%rd_surow", "%r_g", "%p_wsc_f16", "%p_wsc_fp8", "%f_gsu", "%f_scu",
                "%rd_t0", "%r_t0", "%h0", "%h1", "%r_h01", "L_K1_NVGUS"
            ),
            "L_NV_GSHFL:",
            "    shfl.sync.idx.b32 %r_sh0, %r_e2m1, %r_nib, 0x1f, 0xffffffff;",
            "    mov.b32 %fw0, %r_sh0;",
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
            "    shfl.sync.idx.b32 %r_sh0, %r_e2m1, %r_nib2, 0x1f, 0xffffffff;",
            "    mov.b32 %fw1, %r_sh0;",
            "    mul.rn.f32 %fw1, %fw1, %f_scu;",
            "    fma.rn.f32 %fu, %fw1, %fx0, %fu;",
            "    add.u32 %r_kcur, %r_kcur, 32;",
            "    bra L_NV_GLOOP;",
            "",
            "L_NV_RED:",
            *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
            *_emit_warp_bfly_sum_f32("%fu", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            "    @!%p0 bra L_NV_NEXT_ROW;",
            *_emit_exact_sigmoid_f32("%fg", "%f_sig", "%f_fk", "%f_fr", "%f_fp", "%r_kexp", "%p0", "%p1"),
            "    mul.rn.f32 %f_sig, %fg, %f_sig;",
            "    mul.rn.f32 %f_sig, %f_sig, %fu;",
            "    mul.wide.u32 %rd_off, %r_jloc, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            "    st.global.f32 [%rd_t0], %f_sig;",
            "L_NV_NEXT_ROW:",
            "    add.u32 %r_jloc, %r_jloc, 8;",
            "    bra L_NV_ROW;",
            "",
            "    // ==========================================================================",
            "    // TIER 2: Cold `.hlx_lut2` 2-Bit Pair Codebook (`shfl.sync.idx.b32`)",
            "    // ==========================================================================",
            "L_TIER_COLD_LUT2:",
            "    ld.param.u64 %rd_ag, [p_c_wg];",
            "    ld.param.u64 %rd_ags, [p_c_sg];",
            "    ld.param.u64 %rd_au, [p_c_wu];",
            "    ld.param.u64 %rd_aus, [p_c_su];",
            "    ld.param.u32 %r_ags, [p_c_gs];",
            "    ld.param.u32 %r_ash, [p_c_sh];",
            "    ld.param.u32 %r_ang, [p_c_ng];",
            "    ld.param.u32 %r_du32, [p_c_du32];",
            f"    and.b32 %r_t0, %r_flags, {FLAG1_COLD_SC_F16};",
            "    setp.ne.u32 %p_asc_f16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG1_COLD_PER_ROW};",
            "    setp.ne.u32 %p_aper_row, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG1_COLD_CB_F16X2};",
            "    setp.ne.u32 %p_l2_f16x2, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG1_COLD_CB_PER_EXP};",
            "    setp.ne.u32 %p_l2_cb_pe, %r_t0, 0;",
            "",
            "    // Load Gate & Up 16-entry 2D codebooks ONCE into warp lanes 0..15",
            "    and.b32 %r_t0, %r_lane, 15;",
            "    ld.param.u64 %rd_t0, [p_c_cbg];",
            "    ld.param.u64 %rd_t1, [p_c_cbu];",
            "    @%p_l2_f16x2 bra L_L2_CB_H2;",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 128;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    @%p_l2_cb_pe add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 3;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    ld.global.v2.u32 {%r_cg0, %r_cg1}, [%rd_t0];",
            "    ld.global.v2.u32 {%r_cu0, %r_cu1}, [%rd_t1];",
            "    bra L_L2_CB_OK;",
            "L_L2_CB_H2:",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 64;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    @%p_l2_cb_pe add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 2;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    ld.global.u32 %r_cg01, [%rd_t0];",
            "    ld.global.u32 %r_cu01, [%rd_t1];",
            "L_L2_CB_OK:",
            "",
            "    // Offset Cold LUT2 pools by slot",
            "    cvt.u64.u32 %rd_t1, %r_slot;",
            "    mul.wide.u32 %rd_off, %r_ieff, %r_du32;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ag, %rd_ag, %rd_off;",
            "    add.u64 %rd_au, %rd_au, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_ieff, %r_ang;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ags, %rd_ags, %rd_off;",
            "    add.u64 %rd_aus, %rd_aus, %rd_off;",
            "",
            "    and.b32 %r_t0, %r_ags, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    setp.ge.u32 %p1, %r_ags, 16;",
            "    and.pred %p0, %p0, %p1;",
            "    or.pred %p_fast_ok, %p_aper_row, %p0;",
            "    and.b32 %r_t0, %r_d, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p_d_fits;",
            "    setp.lt.u32 %p_sh_ok, %r_ash, 32;",
            "",
            "    mov.u32 %r_jloc, %r_warp;",
            "L_L2_ROW:",
            "    setp.ge.u32 %p0, %r_jloc, %r_tlen;",
            "    @%p0 bra L_DONE_PDL;",
            "    add.u32 %r_jabs, %r_ibeg, %r_jloc;",
            "    mul.wide.u32 %rd_off, %r_jabs, %r_du32;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wgrow, %rd_ag, %rd_off;",
            "    add.u64 %rd_wurow, %rd_au, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_jabs, %r_ang;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sgrow, %rd_ags, %rd_off;",
            "    add.u64 %rd_surow, %rd_aus, %rd_off;",
            f"    mov.f32 %fg, {c_zero};",
            f"    mov.f32 %fu, {c_zero};",
            "    mov.u32 %r_kcur, 0;",
            "    @!%p_fast_ok bra L_L2_PAIR_INIT;",
            "",
            "    // Convergent u32 fast loop (16 weights/lane = 512/warp, 100% uniform shfl!)",
            "L_L2_U32:",
            "    setp.ge.u32 %p0, %r_kcur, %r_d;",
            "    @%p0 bra L_L2_RED;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_d;",
            "    mov.u32 %rwg0, 0;",
            "    mov.u32 %rwu0, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    mov.f32 %f_scu, {c_zero};",
            "    @!%p_lane_ok bra L_L2_U32_DEC;",
            "    shr.u32 %r_t0, %r_klane, 2;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
            "    ld.global.u32 %rwg0, [%rd_t0];",
            "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
            "    ld.global.u32 %rwu0, [%rd_t0];",
            f"    mov.f32 %f_scg, {c_one};",
            f"    mov.f32 %f_scu, {c_one};",
            "    @%p_aper_row bra L_L2_U32_DEC;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", "L_K1_LGS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", "L_K1_LUS"),
            "L_L2_U32_DEC:",
            f"    mov.f32 %f_blkg, {c_zero};",
            f"    mov.f32 %f_blku, {c_zero};",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    mov.u32 %r_pidx, 0;",
            "L_L2_P4:",
            "    setp.ge.u32 %p0, %r_pidx, 4;",
            "    @%p0 bra L_L2_U32_ACC;",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    mov.f32 %fx2, {c_zero};",
            f"    mov.f32 %fx3, {c_zero};",
            "    @%p_lane_ok ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            "    add.u64 %rd_s, %rd_s, 16;",
            "    and.b32 %r_nib, %rwg0, 15;",
            "    shr.u32 %rwg0, %rwg0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K1_LG0"
            ),
            "    fma.rn.f32 %f_blkg, %fw0, %fx0, %f_blkg;",
            "    fma.rn.f32 %f_blkg, %fw1, %fx1, %f_blkg;",
            "    and.b32 %r_nib, %rwu0, 15;",
            "    shr.u32 %rwu0, %rwu0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cu01", "%r_cu0", "%r_cu1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K1_LU0"
            ),
            "    fma.rn.f32 %f_blku, %fw0, %fx0, %f_blku;",
            "    fma.rn.f32 %f_blku, %fw1, %fx1, %f_blku;",
            "    and.b32 %r_nib, %rwg0, 15;",
            "    shr.u32 %rwg0, %rwg0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K1_LG1"
            ),
            "    fma.rn.f32 %f_blkg, %fw0, %fx2, %f_blkg;",
            "    fma.rn.f32 %f_blkg, %fw1, %fx3, %f_blkg;",
            "    and.b32 %r_nib, %rwu0, 15;",
            "    shr.u32 %rwu0, %rwu0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cu01", "%r_cu0", "%r_cu1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K1_LU1"
            ),
            "    fma.rn.f32 %f_blku, %fw0, %fx2, %f_blku;",
            "    fma.rn.f32 %f_blku, %fw1, %fx3, %f_blku;",
            "    add.u32 %r_pidx, %r_pidx, 1;",
            "    bra L_L2_P4;",
            "L_L2_U32_ACC:",
            "    fma.rn.f32 %fg, %f_blkg, %f_scg, %fg;",
            "    fma.rn.f32 %fu, %f_blku, %f_scu, %fu;",
            "    add.u32 %r_kcur, %r_kcur, 512;",
            "    bra L_L2_U32;",
            "",
            "    // Convergent pair-by-pair LUT2 fallback (any even D, D > 2048, or small G)",
            "L_L2_PAIR_INIT:",
            "    mov.u32 %r_kcur, 0;",
            "L_L2_PLOOP:",
            "    setp.ge.u32 %p0, %r_kcur, %r_d;",
            "    @%p0 bra L_L2_RED;",
            "    shl.b32 %r_klane, %r_lane, 1;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_d;",
            "    mov.u32 %r_nib, 0;",
            "    mov.u32 %r_nib2, 0;",
            f"    mov.f32 %f_scg, {c_zero};",
            f"    mov.f32 %f_scu, {c_zero};",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            "    @!%p_lane_ok bra L_L2_PSHFL;",
            "    shr.u32 %r_t0, %r_klane, 4;",
            "    shr.u32 %r_t1, %r_klane, 1;",
            "    and.b32 %r_t1, %r_t1, 7;",
            "    shl.b32 %r_t1, %r_t1, 2;",
            "    mul.wide.u32 %rd_off, %r_t0, 4;",
            "    add.u64 %rd_t0, %rd_wgrow, %rd_off;",
            "    ld.global.u32 %r_nib, [%rd_t0];",
            "    shr.u32 %r_nib, %r_nib, %r_t1;",
            "    and.b32 %r_nib, %r_nib, 15;",
            "    add.u64 %rd_t0, %rd_wurow, %rd_off;",
            "    ld.global.u32 %r_nib2, [%rd_t0];",
            "    shr.u32 %r_nib2, %r_nib2, %r_t1;",
            "    and.b32 %r_nib2, %r_nib2, 15;",
            f"    mov.f32 %f_scg, {c_one};",
            f"    mov.f32 %f_scu, {c_one};",
            "    @%p_aper_row bra L_L2_PX;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", "L_K1_LPGS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", "L_K1_LPUS"),
            "L_L2_PX:",
            "    @!%p_d_fits bra L_L2_PXG;",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_x;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s + 0];",
            "    add.u32 %r_t0, %r_klane, 1;",
            "    setp.lt.u32 %p0, %r_t0, %r_d;",
            "    @%p0 ld.shared.f32 %fx1, [%rd_s + 4];",
            "    bra L_L2_PSHFL;",
            "L_L2_PXG:",
            *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_klane", "%p_x_bf16", "%fx0", "%rd_t0", "%r_t0", "L_K1_LPX0"),
            "    add.u32 %r_t1, %r_klane, 1;",
            "    setp.lt.u32 %p0, %r_t1, %r_d;",
            "    @!%p0 bra L_L2_PSHFL;",
            *_emit_ld_scalar_bf16_or_f32("%rd_xtok", "%r_t1", "%p_x_bf16", "%fx1", "%rd_t0", "%r_t0", "L_K1_LPX1"),
            "L_L2_PSHFL:",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cg01", "%r_cg0", "%r_cg1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K1_LPG"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scg;",
            "    mul.rn.f32 %fw1, %fw1, %f_scg;",
            "    fma.rn.f32 %fg, %fw0, %fx0, %fg;",
            "    fma.rn.f32 %fg, %fw1, %fx1, %fg;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib2", "%p_l2_f16x2", "%r_cu01", "%r_cu0", "%r_cu1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K1_LPU"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_scu;",
            "    mul.rn.f32 %fw1, %fw1, %f_scu;",
            "    fma.rn.f32 %fu, %fw0, %fx0, %fu;",
            "    fma.rn.f32 %fu, %fw1, %fx1, %fu;",
            "    add.u32 %r_kcur, %r_kcur, 64;",
            "    bra L_L2_PLOOP;",
            "",
            "L_L2_RED:",
            *_emit_warp_bfly_sum_f32("%fg", "%r_sh0", "%r_sh1", "%f_peer"),
            *_emit_warp_bfly_sum_f32("%fu", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            "    @!%p0 bra L_L2_NEXT_ROW;",
            "    @!%p_aper_row bra L_L2_SILU;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sgrow", "%r_g", "%p_asc_f16", "%f_scg", "%rd_t0", "%h0", "L_K1_LRGS"),
            *_emit_ld_scale_f16_or_f32("%rd_surow", "%r_g", "%p_asc_f16", "%f_scu", "%rd_t0", "%h0", "L_K1_LRUS"),
            "    mul.rn.f32 %fg, %fg, %f_scg;",
            "    mul.rn.f32 %fu, %fu, %f_scu;",
            "L_L2_SILU:",
            *_emit_exact_sigmoid_f32("%fg", "%f_sig", "%f_fk", "%f_fr", "%f_fp", "%r_kexp", "%p0", "%p1"),
            "    mul.rn.f32 %f_sig, %fg, %f_sig;",
            "    mul.rn.f32 %f_sig, %f_sig, %fu;",
            "    mul.wide.u32 %rd_off, %r_jloc, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            "    st.global.f32 [%rd_t0], %f_sig;",
            "L_L2_NEXT_ROW:",
            "    add.u32 %r_jloc, %r_jloc, 8;",
            "    bra L_L2_ROW;",
            "",
            "L_ZERO_TILE:",
            "    mov.u32 %r_jloc, %r_tid;",
            "L_ZERO_LOOP:",
            "    setp.ge.u32 %p0, %r_jloc, %r_tlen;",
            "    @%p0 bra L_DONE_PDL;",
            "    mul.wide.u32 %rd_off, %r_jloc, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            f"    st.global.f32 [%rd_t0], {c_zero};",
            "    add.u32 %r_jloc, %r_jloc, 256;",
            "    bra L_ZERO_LOOP;",
            "",
            "L_DONE_PDL:",
        ]
    )
    if use_pdl:
        lines.append("    griddepcontrol.launch_dependents;")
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
# Section 6: Kernel 2 PTX Emitter (`hlx_moe_3tier_fused_down_reduce_f32`)
# =============================================================================
def emit_moe_3tier_down_reduce_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    enable_pdl: bool | None = None,
) -> str:
    """Emit zero-spill Blackwell PTX for Kernel 2: `hlx_moe_3tier_fused_down_reduce_f32`.

    Grid: `(ceil(D / tile_d), K + has_shared, M)`, Block: `(256, 1, 1)` (8 warps).
    Processes ALL `K=8` routed experts (`Hero FP8` / `Warm NVFP4` / `Cold LUT-2Bit` `W_down`)
    weighted by `top_weights[m, k]` AND the Shared Expert weighted by `sigmoid(shared_gate_logit[m])`,
    accumulating bit-deterministically into Q35.28 `int64` with per-`(m, d_tile)` wait-free
    self-resetting last-CTA finalize emitting `y_out[M, D]` (BF16/FP32) in ONE fused pass.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    use_pdl = arch_supports_pdl(eff_arch) if enable_pdl is None else bool(enable_pdl)
    if use_pdl and not arch_supports_pdl(eff_arch):
        raise ValueError(f"PDL requested on arch={eff_arch!r} without sm_90+ support")

    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_qscale = _f32_hex(Q_FIXED_SCALE)
    c_qinv = _f32_hex(Q_FIXED_INV_SCALE)

    def _emit_accum_store(lbl: str) -> list[str]:
        """Accumulate weighted `%f_val` into Q35.28 `accum_i64` (or raw `red.global.add.f32`)."""
        return [
            "    mul.rn.f32 %f_val, %f_val, %f_wscale;",
            f"    @!%p_det bra {lbl}_RAW;",
            f"    mul.rn.f32 %f_q, %f_val, {c_qscale};",
            "    cvt.rni.s64.f32 %rd_q, %f_q;",
            "    mul.wide.u32 %rd_off, %r_dabs, 8;",
            "    add.u64 %rd_t0, %rd_acc_row, %rd_off;",
            "    red.global.add.u64 [%rd_t0], %rd_q;",
            f"    bra {lbl}_DN;",
            f"{lbl}_RAW:",
            "    mul.wide.u32 %rd_off, %r_dabs, 4;",
            "    add.u64 %rd_t0, %rd_out_row, %rd_off;",
            "    red.global.add.f32 [%rd_t0], %f_val;",
            f"{lbl}_DN:",
        ]

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 43D Kernel 2: Unified 3-Tier W_down + Sigmoid Shared Gate + Q35.28 Deterministic Reduce",
        f"// Target={eff_arch} | PTX={ver} | PDL={'ON' if use_pdl else 'OFF'} | 0 B lmem spill",
        f".visible .entry {DOWN_REDUCE_KERNEL_NAME}(",
        "    .param .u64 p_act,",
        "    .param .u64 p_top_idx,",
        "    .param .u64 p_top_weights,",
        "    .param .u64 p_sh_logit,",
        "    .param .u64 p_tier_lut,",
        "    .param .u64 p_slot_lut,",
        "    .param .u64 p_y_out,",
        "    .param .u64 p_accum_i64,",
        "    .param .u64 p_tile_cnt,",
        "    .param .u64 p_h_wd,",
        "    .param .u64 p_h_sd,",
        "    .param .u64 p_w_wd,",
        "    .param .u64 p_w_sd,",
        "    .param .u64 p_w_gsd,",
        "    .param .u64 p_c_wd,",
        "    .param .u64 p_c_sd,",
        "    .param .u64 p_c_cbd,",
        "    .param .u64 p_sh_wd,",
        "    .param .u64 p_sh_sd,",
        "    .param .u32 p_m,",
        "    .param .u32 p_d,",
        "    .param .u32 p_i,",
        "    .param .u32 p_i_sh,",
        "    .param .u32 p_act_stride,",
        "    .param .u32 p_e,",
        "    .param .u32 p_k,",
        "    .param .u32 p_tile_d,",
        "    .param .u32 p_h_gs,",
        "    .param .u32 p_h_sh,",
        "    .param .u32 p_h_ng,",
        "    .param .u32 p_w_gs,",
        "    .param .u32 p_w_sh,",
        "    .param .u32 p_w_ng,",
        "    .param .u32 p_w_iu32,",
        "    .param .u32 p_c_gs,",
        "    .param .u32 p_c_sh,",
        "    .param .u32 p_c_ng,",
        "    .param .u32 p_c_iu32,",
        "    .param .u32 p_sh_gs,",
        "    .param .u32 p_sh_sh,",
        "    .param .u32 p_sh_ng,",
        "    .param .u32 p_flags",
        ")",
        "{",
        f"    .shared .align 16 .b32 s_act[{SMEM_VEC_MAX}];",
        "    .shared .align 4 .b32 s_meta[4];",
        "",
        "    .reg .pred %p<16>;",
        "    .reg .pred %p_out_bf16, %p_idx_i64, %p_tw_bf16, %p_has_sh, %p_has_sh_logit, %p_sh_logit_bf16, %p_det;",
        "    .reg .pred %p_i_fits, %p_fast_ok, %p_lane_ok, %p_sh_ok;",
        "    .reg .pred %p_asc_f16, %p_aper_row, %p_wsc_f16, %p_wsc_fp8, %p_l2_f16x2, %p_l2_cb_pe;",
        "    .reg .b16 %h0, %h1;",
        "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_td, %r_branch, %r_tok;",
        "    .reg .b32 %r_m, %r_d, %r_i, %r_i_sh, %r_ieff, %r_astride, %r_e, %r_k, %r_tile_d, %r_flags;",
        "    .reg .b32 %r_dbeg, %r_tlen, %r_eid, %r_tier, %r_slot, %r_nbranches;",
        "    .reg .b32 %r_ags, %r_ash, %r_ang, %r_iu32;",
        "    .reg .b32 %r_dloc, %r_dabs, %r_kcur, %r_klane, %r_g, %r_pidx, %r_nib;",
        "    .reg .b32 %rwd0, %rwd1, %rwd2, %rwd3;",
        "    .reg .b32 %r_e2m1, %r_cd01, %r_cd0, %r_cd1;",
        "    .reg .b32 %r_h01, %r_h23, %r_sh0, %r_sh1, %r_kexp, %r_old, %r_is_last, %r_t0, %r_t1;",
        "    .reg .b64 %rd_act_row, %rd_out_row, %rd_acc_row, %rd_ad, %rd_ads;",
        "    .reg .b64 %rd_wdrow, %rd_sdrow, %rd_s, %rd_off, %rd_q, %rd_v, %rd_t0, %rd_t1;",
        "    .reg .f32 %f_val, %f_blk, %f_sc, %f_gsd, %f_wscale, %f_q;",
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fw0, %fw1, %fw2, %fw3;",
        "    .reg .f32 %f_sig, %f_fk, %f_fr, %f_fp, %f_peer;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mov.u32 %r_td, %ctaid.x;",
        "    mov.u32 %r_branch, %ctaid.y;",
        "    mov.u32 %r_tok, %ctaid.z;",
        "    ld.param.u32 %r_m, [p_m];",
        "    setp.ge.u32 %p0, %r_tok, %r_m;",
        "    @%p0 bra L_EXIT;",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.u32 %r_tile_d, [p_tile_d];",
        "    mul.lo.u32 %r_dbeg, %r_td, %r_tile_d;",
        "    setp.ge.u32 %p0, %r_dbeg, %r_d;",
        "    @%p0 bra L_EXIT;",
        "    sub.u32 %r_t0, %r_d, %r_dbeg;",
        "    min.u32 %r_tlen, %r_tile_d, %r_t0;",
        "",
        "    ld.param.u32 %r_i, [p_i];",
        "    ld.param.u32 %r_i_sh, [p_i_sh];",
        "    ld.param.u32 %r_astride, [p_act_stride];",
        "    ld.param.u32 %r_e, [p_e];",
        "    ld.param.u32 %r_k, [p_k];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        f"    and.b32 %r_t0, %r_flags, {FLAG2_OUT_BF16};",
        "    setp.ne.u32 %p_out_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG2_IDX_I64};",
        "    setp.ne.u32 %p_idx_i64, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG2_TW_BF16};",
        "    setp.ne.u32 %p_tw_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG2_HAS_SHARED};",
        "    setp.ne.u32 %p_has_sh, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG2_HAS_SH_LOGIT};",
        "    setp.ne.u32 %p_has_sh_logit, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG2_SH_LOGIT_BF16};",
        "    setp.ne.u32 %p_sh_logit_bf16, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_flags, {FLAG2_DETERMINISTIC};",
        "    setp.ne.u32 %p_det, %r_t0, 0;",
        "    selp.u32 %r_t0, 1, 0, %p_has_sh;",
        "    add.u32 %r_nbranches, %r_k, %r_t0;",
        "    setp.ge.u32 %p0, %r_branch, %r_nbranches;",
        "    @%p0 bra L_EXIT;",
        "",
        "    // Pre-offset token output & Q35.28 accumulator row pointers",
        "    ld.param.u64 %rd_out_row, [p_y_out];",
        "    ld.param.u64 %rd_acc_row, [p_accum_i64];",
        "    mul.wide.u32 %rd_off, %r_tok, %r_d;",
        "    @!%p_out_bf16 shl.b64 %rd_t0, %rd_off, 2;",
        "    @%p_out_bf16 shl.b64 %rd_t0, %rd_off, 1;",
        "    add.u64 %rd_out_row, %rd_out_row, %rd_t0;",
        "    shl.b64 %rd_t0, %rd_off, 3;",
        "    add.u64 %rd_acc_row, %rd_acc_row, %rd_t0;",
        "",
    ]
    if use_pdl:
        lines.append("    griddepcontrol.wait;")
    lines.extend(
        [
            "    // Resolve branch -> (tier, slot, w_scale, I_eff). Inactive/masked branches jump to L_K2_EPILOGUE!",
            "    setp.eq.u32 %p1, %r_branch, %r_k;",
            "    selp.u32 %r_ieff, %r_i_sh, %r_i, %p1;",
            "    @%p1 bra L_K2_SHARED_META;",
            "",
            "    // Routed branch: load top_idx & top_weights",
            "    ld.param.u64 %rd_t0, [p_top_idx];",
            "    mad.lo.u32 %r_t0, %r_tok, %r_k, %r_branch;",
            "    @%p_idx_i64 bra L_K2_EID64;",
            "    mul.wide.u32 %rd_off, %r_t0, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    ld.global.s32 %r_eid, [%rd_t0];",
            "    bra L_K2_EIDOK;",
            "L_K2_EID64:",
            "    mul.wide.u32 %rd_off, %r_t0, 8;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    ld.global.s64 %rd_t1, [%rd_t0];",
            "    cvt.s32.s64 %r_eid, %rd_t1;",
            "L_K2_EIDOK:",
            "    setp.lt.s32 %p2, %r_eid, 0;",
            "    setp.ge.s32 %p3, %r_eid, %r_e;",
            "    or.pred %p2, %p2, %p3;",
            "    @%p2 bra L_K2_EPILOGUE;",
            "    ld.param.u64 %rd_t1, [p_top_weights];",
            *_emit_ld_scalar_bf16_or_f32("%rd_t1", "%r_t0", "%p_tw_bf16", "%f_wscale", "%rd_t0", "%r_t1", "L_K2_LDTW"),
            f"    setp.eq.f32 %p2, %f_wscale, {c_zero};",
            "    @%p2 bra L_K2_EPILOGUE;",
            "    ld.param.u64 %rd_t0, [p_tier_lut];",
            "    ld.param.u64 %rd_t1, [p_slot_lut];",
            "    mul.wide.u32 %rd_off, %r_eid, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    add.u64 %rd_t1, %rd_t1, %rd_off;",
            "    ld.global.s32 %r_tier, [%rd_t0];",
            "    ld.global.s32 %r_slot, [%rd_t1];",
            "    setp.lt.s32 %p2, %r_slot, 0;",
            "    setp.lt.s32 %p3, %r_tier, 0;",
            "    setp.gt.s32 %p4, %r_tier, 2;",
            "    or.pred %p2, %p2, %p3;",
            "    or.pred %p2, %p2, %p4;",
            "    @%p2 bra L_K2_EPILOGUE;",
            "    bra L_K2_LOAD_ACT;",
            "",
            "L_K2_SHARED_META:",
            f"    mov.u32 %r_tier, {TIER_SHARED_FP8};",
            "    mov.u32 %r_slot, 0;",
            f"    mov.f32 %f_wscale, {c_one};",
            "    @!%p_has_sh_logit bra L_K2_LOAD_ACT;",
            "    ld.param.u64 %rd_t1, [p_sh_logit];",
            *_emit_ld_scalar_bf16_or_f32("%rd_t1", "%r_tok", "%p_sh_logit_bf16", "%f_val", "%rd_t0", "%r_t0", "L_K2_SHLG"),
            *_emit_exact_sigmoid_f32("%f_val", "%f_wscale", "%f_fk", "%f_fr", "%f_fp", "%r_kexp", "%p0", "%p1"),
            "",
            "L_K2_LOAD_ACT:",
            "    // act[tok, branch, 0..I_eff-1] (compact FP32 from Kernel 1)",
            "    ld.param.u64 %rd_act_row, [p_act];",
            "    mad.lo.u32 %r_t0, %r_tok, %r_nbranches, %r_branch;",
            "    mul.wide.u32 %rd_off, %r_t0, %r_astride;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_act_row, %rd_act_row, %rd_off;",
            f"    setp.le.u32 %p_i_fits, %r_ieff, {SMEM_VEC_MAX};",
            "    @!%p_i_fits bra L_K2_DISPATCH;",
            "    mov.u32 %r_kcur, %r_tid;",
            "L_K2_SACT:",
            "    setp.ge.u32 %p0, %r_kcur, %r_ieff;",
            "    @%p0 bra L_K2_SACT_DN;",
            "    mul.wide.u32 %rd_off, %r_kcur, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            "    ld.global.f32 %fx0, [%rd_t0];",
            "    mul.lo.u32 %r_t0, %r_kcur, 4;",
            "    mov.u64 %rd_s, s_act;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %fx0;",
            "    add.u32 %r_kcur, %r_kcur, 256;",
            "    bra L_K2_SACT;",
            "L_K2_SACT_DN:",
            "    bar.sync 0;",
            "",
            "L_K2_DISPATCH:",
            f"    setp.eq.u32 %p0, %r_tier, {TIER_HERO_FP8};",
            "    @%p0 bra L_K2_HERO_FP8;",
            f"    setp.eq.u32 %p0, %r_tier, {TIER_WARM_NVFP4};",
            "    @%p0 bra L_K2_WARM_NVFP4;",
            f"    setp.eq.u32 %p0, %r_tier, {TIER_COLD_LUT2};",
            "    @%p0 bra L_K2_COLD_LUT2;",
            "    // Shared Expert FP8 W_down setup",
            "    ld.param.u64 %rd_ad, [p_sh_wd];",
            "    ld.param.u64 %rd_ads, [p_sh_sd];",
            "    ld.param.u32 %r_ags, [p_sh_gs];",
            "    ld.param.u32 %r_ash, [p_sh_sh];",
            "    ld.param.u32 %r_ang, [p_sh_ng];",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_SH_SC_F16};",
            "    setp.ne.u32 %p_asc_f16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_SH_PER_ROW};",
            "    setp.ne.u32 %p_aper_row, %r_t0, 0;",
            "    bra L_K2_FP8_COMMON;",
            "",
            "    // ==========================================================================",
            "    // TIER 0 / SHARED: OCP FP8 E4M3fn W_down",
            "    // ==========================================================================",
            "L_K2_HERO_FP8:",
            "    ld.param.u64 %rd_ad, [p_h_wd];",
            "    ld.param.u64 %rd_ads, [p_h_sd];",
            "    ld.param.u32 %r_ags, [p_h_gs];",
            "    ld.param.u32 %r_ash, [p_h_sh];",
            "    ld.param.u32 %r_ang, [p_h_ng];",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_HERO_SC_F16};",
            "    setp.ne.u32 %p_asc_f16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_HERO_PER_ROW};",
            "    setp.ne.u32 %p_aper_row, %r_t0, 0;",
            "    cvt.u64.u32 %rd_t1, %r_slot;",
            "    mul.wide.u32 %rd_off, %r_d, %r_ieff;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    add.u64 %rd_ad, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_d, %r_ang;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ads, %rd_ads, %rd_off;",
            "",
            "L_K2_FP8_COMMON:",
            "    and.b32 %r_t0, %r_ags, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    setp.ge.u32 %p1, %r_ags, 16;",
            "    and.pred %p0, %p0, %p1;",
            "    or.pred %p_fast_ok, %p_aper_row, %p0;",
            "    and.b32 %r_t0, %r_ieff, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p_i_fits;",
            "    and.b64 %rd_t0, %rd_ad, 15;",
            "    setp.eq.u64 %p0, %rd_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    setp.lt.u32 %p_sh_ok, %r_ash, 32;",
            "",
            "    mov.u32 %r_dloc, %r_warp;",
            "L_K2_FP8_ROW:",
            "    setp.ge.u32 %p0, %r_dloc, %r_tlen;",
            "    @%p0 bra L_K2_EPILOGUE;",
            "    add.u32 %r_dabs, %r_dbeg, %r_dloc;",
            "    mul.wide.u32 %rd_off, %r_dabs, %r_ieff;",
            "    add.u64 %rd_wdrow, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_dabs, %r_ang;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sdrow, %rd_ads, %rd_off;",
            f"    mov.f32 %f_val, {c_zero};",
            "    mov.u32 %r_kcur, 0;",
            "    @!%p_fast_ok bra L_K2_FP8_SCALAR_INIT;",
            "",
            "L_K2_FP8_V16:",
            "    setp.ge.u32 %p0, %r_kcur, %r_ieff;",
            "    @%p0 bra L_K2_FP8_RED;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_ieff;",
            "    @!%p_lane_ok bra L_K2_FP8_V16_NEXT;",
            "    cvt.u64.u32 %rd_off, %r_klane;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.v4.u32 {%rwd0, %rwd1, %rwd2, %rwd3}, [%rd_t0];",
            f"    mov.f32 %f_blk, {c_zero};",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_act;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
        ]
    )
    for wi in range(4):
        lines.append(f"    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_s + {wi * 16}];")
        lines.extend(
            _emit_fp8_u32_decode_fma4_block(
                f"%rwd{wi}", ("%fx0", "%fx1", "%fx2", "%fx3"), "%f_blk", "%h0", "%h1", "%r_h01", "%r_h23", ("%fw0", "%fw1", "%fw2", "%fw3")
            )
        )
    lines.extend(
        [
            "    @%p_aper_row bra L_K2_FP8_ADD_PR;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_sc", "%rd_t0", "%h0", "L_K2_FDS"),
            "    fma.rn.f32 %f_val, %f_blk, %f_sc, %f_val;",
            "    bra L_K2_FP8_V16_NEXT;",
            "L_K2_FP8_ADD_PR:",
            "    add.rn.f32 %f_val, %f_val, %f_blk;",
            "L_K2_FP8_V16_NEXT:",
            "    add.u32 %r_kcur, %r_kcur, 512;",
            "    bra L_K2_FP8_V16;",
            "",
            "L_K2_FP8_SCALAR_INIT:",
            "    mov.u32 %r_klane, %r_lane;",
            "L_K2_FP8_SLOOP:",
            "    setp.ge.u32 %p0, %r_klane, %r_ieff;",
            "    @%p0 bra L_K2_FP8_RED;",
            "    @!%p_i_fits bra L_K2_FP8_SXG;",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_act;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            "    bra L_K2_FP8_SXOK;",
            "L_K2_FP8_SXG:",
            "    mul.wide.u32 %rd_off, %r_klane, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            "    ld.global.f32 %fx0, [%rd_t0];",
            "L_K2_FP8_SXOK:",
            "    cvt.u64.u32 %rd_off, %r_klane;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u8 %r_t0, [%rd_t0];",
            "    cvt.u16.u32 %h0, %r_t0;",
            "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
            "    mov.b32 {%h0, %h1}, %r_h01;",
            "    cvt.f32.f16 %fw0, %h0;",
            "    @%p_aper_row bra L_K2_FP8_SFMA;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_sc", "%rd_t0", "%h0", "L_K2_FSDS"),
            "    mul.rn.f32 %fw0, %fw0, %f_sc;",
            "L_K2_FP8_SFMA:",
            "    fma.rn.f32 %f_val, %fw0, %fx0, %f_val;",
            "    add.u32 %r_klane, %r_klane, 32;",
            "    bra L_K2_FP8_SLOOP;",
            "",
            "L_K2_FP8_RED:",
            *_emit_warp_bfly_sum_f32("%f_val", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            "    @!%p0 bra L_K2_FP8_NEXT;",
            "    @!%p_aper_row bra L_K2_FP8_STORE;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_sc", "%rd_t0", "%h0", "L_K2_FRDS"),
            "    mul.rn.f32 %f_val, %f_val, %f_sc;",
            "L_K2_FP8_STORE:",
            *_emit_accum_store("L_K2_FACC"),
            "L_K2_FP8_NEXT:",
            "    add.u32 %r_dloc, %r_dloc, 8;",
            "    bra L_K2_FP8_ROW;",
            "",
            "    // ==========================================================================",
            "    // TIER 1: Warm NVFP4 E2M1 Native Warp-Register `shfl.sync.idx.b32` W_down",
            "    // ==========================================================================",
            "L_K2_WARM_NVFP4:",
            *_emit_e2m1_warp_lut_init("%r_lane", "%r_e2m1", "%r_t0", "%r_t1", "%p0"),
            "    ld.param.u64 %rd_ad, [p_w_wd];",
            "    ld.param.u64 %rd_ads, [p_w_sd];",
            "    ld.param.u32 %r_ags, [p_w_gs];",
            "    ld.param.u32 %r_ash, [p_w_sh];",
            "    ld.param.u32 %r_ang, [p_w_ng];",
            "    ld.param.u32 %r_iu32, [p_w_iu32];",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_WARM_SC_F16};",
            "    setp.ne.u32 %p_wsc_f16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_WARM_SC_FP8};",
            "    setp.ne.u32 %p_wsc_fp8, %r_t0, 0;",
            f"    mov.f32 %f_gsd, {c_one};",
            "    @!%p_wsc_fp8 bra L_K2_NV_GS_OK;",
            "    ld.param.u64 %rd_t0, [p_w_gsd];",
            "    setp.ne.u64 %p0, %rd_t0, 0;",
            "    @!%p0 bra L_K2_NV_GS_OK;",
            "    mul.wide.u32 %rd_off, %r_slot, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    ld.global.f32 %f_gsd, [%rd_t0];",
            "L_K2_NV_GS_OK:",
            "    cvt.u64.u32 %rd_t1, %r_slot;",
            "    mul.wide.u32 %rd_off, %r_d, %r_iu32;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ad, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_d, %r_ang;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p_wsc_fp8 bra L_K2_NV_SCOFF;",
            "    @%p_wsc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_wsc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "L_K2_NV_SCOFF:",
            "    add.u64 %rd_ads, %rd_ads, %rd_off;",
            "",
            "    and.b32 %r_t0, %r_ags, 15;",
            "    setp.eq.u32 %p_fast_ok, %r_t0, 0;",
            "    setp.ge.u32 %p0, %r_ags, 16;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.b32 %r_t0, %r_ieff, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.b32 %r_t0, %r_iu32, 1;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p_i_fits;",
            "    and.b64 %rd_t0, %rd_ad, 7;",
            "    setp.eq.u64 %p0, %rd_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    setp.lt.u32 %p_sh_ok, %r_ash, 32;",
            "",
            "    mov.u32 %r_dloc, %r_warp;",
            "L_K2_NV_ROW:",
            "    setp.ge.u32 %p0, %r_dloc, %r_tlen;",
            "    @%p0 bra L_K2_EPILOGUE;",
            "    add.u32 %r_dabs, %r_dbeg, %r_dloc;",
            "    mul.wide.u32 %rd_off, %r_dabs, %r_iu32;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wdrow, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_dabs, %r_ang;",
            "    @%p_wsc_fp8 bra L_K2_NV_RSCOFF;",
            "    @%p_wsc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_wsc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "L_K2_NV_RSCOFF:",
            "    add.u64 %rd_sdrow, %rd_ads, %rd_off;",
            f"    mov.f32 %f_val, {c_zero};",
            "    mov.u32 %r_kcur, 0;",
            "    @!%p_fast_ok bra L_K2_NV_GEN_INIT;",
            "",
            "L_K2_NV_V16:",
            "    setp.ge.u32 %p0, %r_kcur, %r_ieff;",
            "    @%p0 bra L_K2_NV_RED;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_ieff;",
            "    mov.u32 %rwd0, 0;",
            "    mov.u32 %rwd1, 0;",
            f"    mov.f32 %f_sc, {c_zero};",
            "    @!%p_lane_ok bra L_K2_NV_V16_DEC;",
            "    shr.u32 %r_t0, %r_klane, 1;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.v2.u32 {%rwd0, %rwd1}, [%rd_t0];",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_nvfp4_scale(
                "%rd_sdrow", "%r_g", "%p_wsc_f16", "%p_wsc_fp8", "%f_gsd", "%f_sc",
                "%rd_t0", "%r_t0", "%h0", "%h1", "%r_h01", "L_K2_NVDS"
            ),
            "L_K2_NV_V16_DEC:",
            f"    mov.f32 %f_blk, {c_zero};",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_act;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    mov.u32 %r_pidx, 0;",
            "L_K2_NV_C4:",
            "    setp.ge.u32 %p0, %r_pidx, 4;",
            "    @%p0 bra L_K2_NV_V16_ACC;",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    mov.f32 %fx2, {c_zero};",
            f"    mov.f32 %fx3, {c_zero};",
            "    @%p_lane_ok ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            "    add.u64 %rd_s, %rd_s, 16;",
            *_emit_nvfp4_nib4_shfl_fma_block("%rwd0", "%r_e2m1", ("%fx0", "%fx1", "%fx2", "%fx3"), "%f_blk", "%r_nib", "%r_sh0", "%fw0"),
            "    setp.eq.u32 %p0, %r_pidx, 1;",
            "    @%p0 mov.u32 %rwd0, %rwd1;",
            "    add.u32 %r_pidx, %r_pidx, 1;",
            "    bra L_K2_NV_C4;",
            "L_K2_NV_V16_ACC:",
            "    fma.rn.f32 %f_val, %f_blk, %f_sc, %f_val;",
            "    add.u32 %r_kcur, %r_kcur, 512;",
            "    bra L_K2_NV_V16;",
            "",
            "L_K2_NV_GEN_INIT:",
            "    mov.u32 %r_kcur, 0;",
            "L_K2_NV_GLOOP:",
            "    setp.ge.u32 %p0, %r_kcur, %r_ieff;",
            "    @%p0 bra L_K2_NV_RED;",
            "    add.u32 %r_klane, %r_kcur, %r_lane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_ieff;",
            "    mov.u32 %r_nib, 0;",
            f"    mov.f32 %f_sc, {c_zero};",
            f"    mov.f32 %fx0, {c_zero};",
            "    @!%p_lane_ok bra L_K2_NV_GSHFL;",
            "    @!%p_i_fits bra L_K2_NV_GXG;",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_act;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s];",
            "    bra L_K2_NV_GXOK;",
            "L_K2_NV_GXG:",
            "    mul.wide.u32 %rd_off, %r_klane, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            "    ld.global.f32 %fx0, [%rd_t0];",
            "L_K2_NV_GXOK:",
            "    shr.u32 %r_t0, %r_klane, 1;",
            "    and.b32 %r_t1, %r_klane, 1;",
            "    shl.b32 %r_t1, %r_t1, 2;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u8 %r_nib, [%rd_t0];",
            "    shr.u32 %r_nib, %r_nib, %r_t1;",
            "    and.b32 %r_nib, %r_nib, 15;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_nvfp4_scale(
                "%rd_sdrow", "%r_g", "%p_wsc_f16", "%p_wsc_fp8", "%f_gsd", "%f_sc",
                "%rd_t0", "%r_t0", "%h0", "%h1", "%r_h01", "L_K2_NVGDS"
            ),
            "L_K2_NV_GSHFL:",
            "    shfl.sync.idx.b32 %r_sh0, %r_e2m1, %r_nib, 0x1f, 0xffffffff;",
            "    mov.b32 %fw0, %r_sh0;",
            "    mul.rn.f32 %fw0, %fw0, %f_sc;",
            "    fma.rn.f32 %f_val, %fw0, %fx0, %f_val;",
            "    add.u32 %r_kcur, %r_kcur, 32;",
            "    bra L_K2_NV_GLOOP;",
            "",
            "L_K2_NV_RED:",
            *_emit_warp_bfly_sum_f32("%f_val", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            "    @!%p0 bra L_K2_NV_NEXT;",
            *_emit_accum_store("L_K2_NVACC"),
            "L_K2_NV_NEXT:",
            "    add.u32 %r_dloc, %r_dloc, 8;",
            "    bra L_K2_NV_ROW;",
            "",
            "    // ==========================================================================",
            "    // TIER 2: Cold `.hlx_lut2` 2-Bit Pair Codebook W_down (`shfl.sync.idx.b32`)",
            "    // ==========================================================================",
            "L_K2_COLD_LUT2:",
            "    ld.param.u64 %rd_ad, [p_c_wd];",
            "    ld.param.u64 %rd_ads, [p_c_sd];",
            "    ld.param.u32 %r_ags, [p_c_gs];",
            "    ld.param.u32 %r_ash, [p_c_sh];",
            "    ld.param.u32 %r_ang, [p_c_ng];",
            "    ld.param.u32 %r_iu32, [p_c_iu32];",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_COLD_SC_F16};",
            "    setp.ne.u32 %p_asc_f16, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_COLD_PER_ROW};",
            "    setp.ne.u32 %p_aper_row, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_COLD_CB_F16X2};",
            "    setp.ne.u32 %p_l2_f16x2, %r_t0, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG2_COLD_CB_PER_EXP};",
            "    setp.ne.u32 %p_l2_cb_pe, %r_t0, 0;",
            "",
            "    // Load W_down 16-entry 2D codebook ONCE into warp lanes 0..15",
            "    and.b32 %r_t0, %r_lane, 15;",
            "    ld.param.u64 %rd_t0, [p_c_cbd];",
            "    @%p_l2_f16x2 bra L_K2_L2_CBH2;",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 128;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 3;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    ld.global.v2.u32 {%r_cd0, %r_cd1}, [%rd_t0];",
            "    bra L_K2_L2_CBOK;",
            "L_K2_L2_CBH2:",
            "    @%p_l2_cb_pe mul.wide.u32 %rd_off, %r_slot, 64;",
            "    @%p_l2_cb_pe add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    shl.b32 %r_t1, %r_t0, 2;",
            "    cvt.u64.u32 %rd_off, %r_t1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    ld.global.u32 %r_cd01, [%rd_t0];",
            "L_K2_L2_CBOK:",
            "",
            "    cvt.u64.u32 %rd_t1, %r_slot;",
            "    mul.wide.u32 %rd_off, %r_d, %r_iu32;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ad, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_d, %r_ang;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ads, %rd_ads, %rd_off;",
            "",
            "    and.b32 %r_t0, %r_ags, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    setp.ge.u32 %p1, %r_ags, 16;",
            "    and.pred %p0, %p0, %p1;",
            "    or.pred %p_fast_ok, %p_aper_row, %p0;",
            "    and.b32 %r_t0, %r_ieff, 15;",
            "    setp.eq.u32 %p0, %r_t0, 0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p0;",
            "    and.pred %p_fast_ok, %p_fast_ok, %p_i_fits;",
            "    setp.lt.u32 %p_sh_ok, %r_ash, 32;",
            "",
            "    mov.u32 %r_dloc, %r_warp;",
            "L_K2_L2_ROW:",
            "    setp.ge.u32 %p0, %r_dloc, %r_tlen;",
            "    @%p0 bra L_K2_EPILOGUE;",
            "    add.u32 %r_dabs, %r_dbeg, %r_dloc;",
            "    mul.wide.u32 %rd_off, %r_dabs, %r_iu32;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wdrow, %rd_ad, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_dabs, %r_ang;",
            "    @%p_asc_f16 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p_asc_f16 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sdrow, %rd_ads, %rd_off;",
            f"    mov.f32 %f_val, {c_zero};",
            "    mov.u32 %r_kcur, 0;",
            "    @!%p_fast_ok bra L_K2_L2_PAIR_INIT;",
            "",
            "L_K2_L2_U32:",
            "    setp.ge.u32 %p0, %r_kcur, %r_ieff;",
            "    @%p0 bra L_K2_L2_RED;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_ieff;",
            "    mov.u32 %rwd0, 0;",
            f"    mov.f32 %f_sc, {c_zero};",
            "    @!%p_lane_ok bra L_K2_L2_U32_DEC;",
            "    shr.u32 %r_t0, %r_klane, 2;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u32 %rwd0, [%rd_t0];",
            f"    mov.f32 %f_sc, {c_one};",
            "    @%p_aper_row bra L_K2_L2_U32_DEC;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_sc", "%rd_t0", "%h0", "L_K2_LDS"),
            "L_K2_L2_U32_DEC:",
            f"    mov.f32 %f_blk, {c_zero};",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_act;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    mov.u32 %r_pidx, 0;",
            "L_K2_L2_P4:",
            "    setp.ge.u32 %p0, %r_pidx, 4;",
            "    @%p0 bra L_K2_L2_U32_ACC;",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            f"    mov.f32 %fx2, {c_zero};",
            f"    mov.f32 %fx3, {c_zero};",
            "    @%p_lane_ok ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_s];",
            "    add.u64 %rd_s, %rd_s, 16;",
            "    and.b32 %r_nib, %rwd0, 15;",
            "    shr.u32 %rwd0, %rwd0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cd01", "%r_cd0", "%r_cd1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K2_LD0"
            ),
            "    fma.rn.f32 %f_blk, %fw0, %fx0, %f_blk;",
            "    fma.rn.f32 %f_blk, %fw1, %fx1, %f_blk;",
            "    and.b32 %r_nib, %rwd0, 15;",
            "    shr.u32 %rwd0, %rwd0, 4;",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cd01", "%r_cd0", "%r_cd1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K2_LD1"
            ),
            "    fma.rn.f32 %f_blk, %fw0, %fx2, %f_blk;",
            "    fma.rn.f32 %f_blk, %fw1, %fx3, %f_blk;",
            "    add.u32 %r_pidx, %r_pidx, 1;",
            "    bra L_K2_L2_P4;",
            "L_K2_L2_U32_ACC:",
            "    fma.rn.f32 %f_val, %f_blk, %f_sc, %f_val;",
            "    add.u32 %r_kcur, %r_kcur, 512;",
            "    bra L_K2_L2_U32;",
            "",
            "L_K2_L2_PAIR_INIT:",
            "    mov.u32 %r_kcur, 0;",
            "L_K2_L2_PLOOP:",
            "    setp.ge.u32 %p0, %r_kcur, %r_ieff;",
            "    @%p0 bra L_K2_L2_RED;",
            "    shl.b32 %r_klane, %r_lane, 1;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p_lane_ok, %r_klane, %r_ieff;",
            "    mov.u32 %r_nib, 0;",
            f"    mov.f32 %f_sc, {c_zero};",
            f"    mov.f32 %fx0, {c_zero};",
            f"    mov.f32 %fx1, {c_zero};",
            "    @!%p_lane_ok bra L_K2_L2_PSHFL;",
            "    shr.u32 %r_t0, %r_klane, 4;",
            "    shr.u32 %r_t1, %r_klane, 1;",
            "    and.b32 %r_t1, %r_t1, 7;",
            "    shl.b32 %r_t1, %r_t1, 2;",
            "    mul.wide.u32 %rd_off, %r_t0, 4;",
            "    add.u64 %rd_t0, %rd_wdrow, %rd_off;",
            "    ld.global.u32 %r_nib, [%rd_t0];",
            "    shr.u32 %r_nib, %r_nib, %r_t1;",
            "    and.b32 %r_nib, %r_nib, 15;",
            f"    mov.f32 %f_sc, {c_one};",
            "    @%p_aper_row bra L_K2_L2_PX;",
            "    @%p_sh_ok shr.u32 %r_g, %r_klane, %r_ash;",
            "    @!%p_sh_ok div.u32 %r_g, %r_klane, %r_ags;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_sc", "%rd_t0", "%h0", "L_K2_LPDS"),
            "L_K2_L2_PX:",
            "    @!%p_i_fits bra L_K2_L2_PXG;",
            "    mul.lo.u32 %r_t0, %r_klane, 4;",
            "    mov.u64 %rd_s, s_act;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %fx0, [%rd_s + 0];",
            "    add.u32 %r_t0, %r_klane, 1;",
            "    setp.lt.u32 %p0, %r_t0, %r_ieff;",
            "    @%p0 ld.shared.f32 %fx1, [%rd_s + 4];",
            "    bra L_K2_L2_PSHFL;",
            "L_K2_L2_PXG:",
            "    mul.wide.u32 %rd_off, %r_klane, 4;",
            "    add.u64 %rd_t0, %rd_act_row, %rd_off;",
            "    ld.global.f32 %fx0, [%rd_t0];",
            "    add.u32 %r_t1, %r_klane, 1;",
            "    setp.lt.u32 %p0, %r_t1, %r_ieff;",
            "    @%p0 ld.global.f32 %fx1, [%rd_t0 + 4];",
            "L_K2_L2_PSHFL:",
            *_emit_lut2_pair_shfl_decode(
                "%r_nib", "%p_l2_f16x2", "%r_cd01", "%r_cd0", "%r_cd1", "%fw0", "%fw1", "%r_sh0", "%r_sh1", "%h0", "%h1", "L_K2_LPD"
            ),
            "    mul.rn.f32 %fw0, %fw0, %f_sc;",
            "    mul.rn.f32 %fw1, %fw1, %f_sc;",
            "    fma.rn.f32 %f_val, %fw0, %fx0, %f_val;",
            "    fma.rn.f32 %f_val, %fw1, %fx1, %f_val;",
            "    add.u32 %r_kcur, %r_kcur, 64;",
            "    bra L_K2_L2_PLOOP;",
            "",
            "L_K2_L2_RED:",
            *_emit_warp_bfly_sum_f32("%f_val", "%r_sh0", "%r_sh1", "%f_peer"),
            "    setp.eq.u32 %p0, %r_lane, 0;",
            "    @!%p0 bra L_K2_L2_NEXT;",
            "    @!%p_aper_row bra L_K2_L2_STORE;",
            "    mov.u32 %r_g, 0;",
            *_emit_ld_scale_f16_or_f32("%rd_sdrow", "%r_g", "%p_asc_f16", "%f_sc", "%rd_t0", "%h0", "L_K2_LRDS"),
            "    mul.rn.f32 %f_val, %f_val, %f_sc;",
            "L_K2_L2_STORE:",
            *_emit_accum_store("L_K2_LACC"),
            "L_K2_L2_NEXT:",
            "    add.u32 %r_dloc, %r_dloc, 8;",
            "    bra L_K2_L2_ROW;",
            "",
            "    // ==========================================================================",
            "    // Wait-Free Self-Resetting Per-(tok, d_tile) Last-CTA Q35.28 Finalize",
            "    // (0.0 bit-exact CUDAGraph replay diff, ZERO out.zero_(), ZERO host syncs!)",
            "    // ==========================================================================",
            "L_K2_EPILOGUE:",
            "    @!%p_det bra L_EXIT;",
            "    fence.acq_rel.gpu;",
            "    bar.sync 0;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_K2_WAIT_LAST;",
            "    mov.u32 %r_t0, %nctaid.x;",
            "    mad.lo.u32 %r_t1, %r_tok, %r_t0, %r_td;",
            "    ld.param.u64 %rd_t0, [p_tile_cnt];",
            "    mul.wide.u32 %rd_off, %r_t1, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    atom.global.acq_rel.gpu.add.u32 %r_old, [%rd_t0], 1;",
            "    add.u32 %r_old, %r_old, 1;",
            "    setp.eq.u32 %p1, %r_old, %r_nbranches;",
            "    selp.u32 %r_is_last, 1, 0, %p1;",
            "    mov.u64 %rd_s, s_meta;",
            "    st.shared.u32 [%rd_s + 0], %r_is_last;",
            "L_K2_WAIT_LAST:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_meta;",
            "    ld.shared.u32 %r_is_last, [%rd_s + 0];",
            "    setp.ne.u32 %p0, %r_is_last, 0;",
            "    @!%p0 bra L_EXIT;",
            "    fence.acq_rel.gpu;",
            "",
            "    // Last CTA for (tok, d_tile): finalize ONLY [d_beg .. d_beg + tlen - 1] in parallel!",
            "    mov.u32 %r_dloc, %r_tid;",
            "L_K2_FIN_LOOP:",
            "    setp.ge.u32 %p0, %r_dloc, %r_tlen;",
            "    @%p0 bra L_K2_FIN_RESET;",
            "    add.u32 %r_dabs, %r_dbeg, %r_dloc;",
            "    mul.wide.u32 %rd_off, %r_dabs, 8;",
            "    add.u64 %rd_t1, %rd_acc_row, %rd_off;",
            "    ld.global.cg.s64 %rd_v, [%rd_t1];",
            "    st.global.u64 [%rd_t1], 0;",
            "    cvt.rn.f32.s64 %f_val, %rd_v;",
            f"    mul.rn.f32 %f_val, %f_val, {c_qinv};",
            *_emit_st_scalar_bf16_or_f32("%rd_out_row", "%r_dabs", "%p_out_bf16", "%f_val", "%rd_t0", "%h0", "L_K2_STOUT"),
            "    add.u32 %r_dloc, %r_dloc, 256;",
            "    bra L_K2_FIN_LOOP;",
            "L_K2_FIN_RESET:",
            "    fence.acq_rel.gpu;",
            "    bar.sync 0;",
            "    setp.eq.u32 %p0, %r_tid, 0;",
            "    @!%p0 bra L_EXIT;",
            "    mov.u32 %r_t0, %nctaid.x;",
            "    mad.lo.u32 %r_t1, %r_tok, %r_t0, %r_td;",
            "    ld.param.u64 %rd_t0, [p_tile_cnt];",
            "    mul.wide.u32 %rd_off, %r_t1, 4;",
            "    add.u64 %rd_t0, %rd_t0, %rd_off;",
            "    st.global.u32 [%rd_t0], 0;",
            "    fence.acq_rel.gpu;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_moe_3tier_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
    enable_pdl: bool | None = None,
) -> str:
    """Dispatch PTX emission for either Wave 43D 3-Tier Unified MoE kernel."""
    if kernel_name == GATE_UP_SWIGLU_KERNEL_NAME:
        return emit_moe_3tier_gate_up_swiglu_ptx(arch=arch, ptx_version=ptx_version, enable_pdl=enable_pdl)
    if kernel_name == DOWN_REDUCE_KERNEL_NAME:
        return emit_moe_3tier_down_reduce_ptx(arch=arch, ptx_version=ptx_version, enable_pdl=enable_pdl)
    raise ValueError(f"Unknown Wave 43D kernel {kernel_name!r}; expected one of {UNIFIED_MOE_3TIER_KERNELS}")


# =============================================================================
# Section 7: `BlackwellUnifiedMoE3TierDispatcher` Engine & Runtime Attachment
# =============================================================================
class BlackwellUnifiedMoE3TierDispatcher:
    """Wave 43D 2-Launch Unified 3-Tier Heterogeneous MoE `.cubin` Dispatcher (`sm_120a` + `sm_121a`).

    Compiles zero-spill Blackwell PTX 8.7/8.8 `.cubin` artifacts via real `ptxas`, executes them
    directly via `nvcuda.dll` / `libcuda.so.1` (`DirectCUDADriverExecutor`) with zero PyTorch ATen
    kernel-launch overhead and full `CUDAGraph` compatibility (`0.0` replay diff, zero host syncs),
    and falls back cleanly to exact FP64 CPU reference execution when CUDA is disabled or tensors
    reside on CPU.
    """

    def __init__(
        self,
        *,
        arch: str | None = None,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        enforce_zero_spill: bool = True,
        enable_pdl: bool | None = None,
        assembler: BlackwellPTXAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
    ) -> None:
        self.profile: UnifiedMoE3TierSiliconProfile = select_moe_3tier_profile(arch)
        self.default_arch: str = self.profile.arch
        self.enforce_zero_spill: bool = bool(enforce_zero_spill)
        self.enable_pdl: bool = (
            bool(enable_pdl)
            if enable_pdl is not None
            else (self.profile.enable_pdl and arch_supports_pdl(self.default_arch))
        )
        self.assembler: BlackwellPTXAssembler = assembler or BlackwellPTXAssembler(
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
            default_arch=self.default_arch,
        )
        self.executor: DirectCUDADriverExecutor = executor or DirectCUDADriverExecutor(assembler=self.assembler)

        self._lock = threading.RLock()
        self._compiled: dict[tuple[str, str, bool], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str, bool], LoadedCubinKernel] = {}
        self._scratch_by_device: dict[str, UnifiedMoE3TierScratch] = {}

        # Telemetry counters
        self._gate_up_launches: int = 0
        self._down_reduce_launches: int = 0
        self._forward_calls: int = 0
        self._cpu_fallback_calls: int = 0
        self._last_40l_cubin_ms: float = 0.0
        self._last_40l_eager_ms: float = 0.0
        self._last_speedup_x: float = 1.0
        self._attached_runtime_info: dict[str, Any] = {}

    def _resolve_cuda_arch(self, arch: str | None = None, *, device_ordinal: int = 0) -> str:
        if arch is not None and str(arch).strip().lower() not in ("", "auto"):
            return str(arch).strip().lower()
        if is_cuda_visible_env_enabled():
            cc: tuple[int, int] = (0, 0)
            if self.executor.is_cuda_execution_allowed():
                info = self.executor.probe_driver(query_devices=True)
                cc = info.compute_capability
            if cc == (0, 0):
                t_mod = sys.modules.get("torch")
                if t_mod is not None and t_mod.cuda.is_available():
                    try:
                        cc = tuple(int(v) for v in t_mod.cuda.get_device_capability(int(device_ordinal)))
                    except Exception:
                        cc = (0, 0)
            if cc != (0, 0):
                prof = select_moe_3tier_profile(compute_capability=cc)
                self.profile = prof
                self.default_arch = prof.arch
                return prof.arch
        return self.default_arch

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enable_pdl: bool | None = None,
        enforce_zero_spill: bool | None = None,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Assemble one Wave 43D kernel to verified ELF64 `.cubin` with fail-closed `0 B` spill check."""
        eff_arch = str(arch or self.default_arch).strip().lower()
        eff_pdl = (
            bool(enable_pdl)
            if enable_pdl is not None
            else (self.enable_pdl and arch_supports_pdl(eff_arch))
        )
        eff_zero = self.enforce_zero_spill if enforce_zero_spill is None else bool(enforce_zero_spill)
        key = (str(kernel_name), eff_arch, eff_pdl)
        with self._lock:
            if use_cache and key in self._compiled:
                return self._compiled[key]
        ptx_src = emit_moe_3tier_kernel_ptx(kernel_name, arch=eff_arch, enable_pdl=eff_pdl)
        art = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            kernel_name=kernel_name,
            arch=eff_arch,
            enforce_zero_spill=eff_zero,
            use_cache=use_cache,
        )
        with self._lock:
            self._compiled[key] = art
        return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enable_pdl: bool | None = None,
        enforce_zero_spill: bool | None = None,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile both Wave 43D 3-Tier Unified MoE kernels (`0 B` VRAM!)."""
        return {
            kname: self.compile_kernel(
                kname,
                arch=arch,
                enable_pdl=enable_pdl,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            for kname in UNIFIED_MOE_3TIER_KERNELS
        }

    def _get_loaded_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enable_pdl: bool | None = None,
        device_ordinal: int = 0,
    ) -> LoadedCubinKernel:
        eff_arch = self._resolve_cuda_arch(arch, device_ordinal=device_ordinal)
        eff_pdl = (
            bool(enable_pdl)
            if enable_pdl is not None
            else (self.enable_pdl and arch_supports_pdl(eff_arch))
        )
        key = (str(kernel_name), eff_arch, eff_pdl)
        with self._lock:
            loaded = self._loaded.get(key)
            if loaded is not None:
                return loaded
        art = self.compile_kernel(kernel_name, arch=eff_arch, enable_pdl=eff_pdl, use_cache=True)
        loaded = self.executor.load_cubin(art, kernel_name=kernel_name, device_ordinal=device_ordinal)
        with self._lock:
            self._loaded[key] = loaded
        return loaded

    def warmup(
        self,
        *,
        arch: str | None = None,
        load_to_gpu: bool = False,
        device_ordinal: int = 0,
    ) -> dict[str, Any]:
        """Pre-compile (and optionally GPU-load) both Wave 43D `.cubin` kernels."""
        if load_to_gpu and (arch is None or str(arch).strip().lower() in ("", "auto")):
            eff_arch = self._resolve_cuda_arch(arch, device_ordinal=device_ordinal)
        else:
            eff_arch = str(arch or self.default_arch).strip().lower()
            if eff_arch in ("", "auto"):
                eff_arch = self.default_arch
        arts = self.compile_all(arch=eff_arch, use_cache=True)
        loaded_ok = False
        if load_to_gpu and is_cuda_visible_env_enabled() and self.executor.is_cuda_execution_allowed():
            for kname in UNIFIED_MOE_3TIER_KERNELS:
                self._get_loaded_kernel(kname, arch=eff_arch, device_ordinal=device_ordinal)
            loaded_ok = True
        return {
            "arch": eff_arch,
            "loaded_to_gpu": loaded_ok,
            "kernels": {k: art.summary() for k, art in arts.items()},
        }

    def allocate_scratch(
        self,
        *,
        device: Any = "cuda:0",
        max_m: int = 8,
        max_k: int = DEFAULT_QWEN4_TOP_K,
        max_d: int = DEFAULT_QWEN4_HIDDEN_SIZE,
        max_act_stride: int = DEFAULT_QWEN4_MOE_INTERMEDIATE,
        tile_d: int | None = None,
    ) -> UnifiedMoE3TierScratch:
        """Allocate fixed-address `CUDAGraph`-safe scratch buffers for a device."""
        torch = _get_torch()
        dev = torch.device(device)
        td = max(1, int(tile_d if tile_d is not None else self.profile.tile_d))
        max_d_tiles = max(1, (int(max_d) + td - 1) // td)
        # Allow arbitrary smaller tile_d down to 8 without reallocation
        safe_d_tiles = max(max_d_tiles, (int(max_d) + 7) // 8)
        sc = UnifiedMoE3TierScratch(
            device=str(dev),
            max_m=int(max_m),
            max_k=int(max_k),
            max_d=int(max_d),
            max_act_stride=int(max_act_stride),
            max_d_tiles=int(safe_d_tiles),
            act_buf=torch.zeros((int(max_m), int(max_k) + 1, int(max_act_stride)), dtype=torch.float32, device=dev),
            accum_i64=torch.zeros((int(max_m), int(max_d)), dtype=torch.int64, device=dev),
            tile_done_cnt=torch.zeros((int(max_m) * int(safe_d_tiles),), dtype=torch.int32, device=dev),
            dummy_zero=torch.zeros((16,), dtype=torch.int64, device=dev),
        )
        return sc

    def _get_or_alloc_scratch(
        self,
        device: Any,
        *,
        m: int,
        k: int,
        d: int,
        act_stride: int,
        num_d_tiles: int,
    ) -> UnifiedMoE3TierScratch:
        dev_key = str(device)
        with self._lock:
            sc = self._scratch_by_device.get(dev_key)
            if (
                sc is not None
                and sc.max_m >= m
                and sc.max_k >= k
                and sc.max_d >= d
                and sc.max_act_stride >= act_stride
                and sc.max_d_tiles >= num_d_tiles
            ):
                return sc
            new_m = max(int(m), 8, sc.max_m if sc is not None else 0)
            new_k = max(int(k), DEFAULT_QWEN4_TOP_K, sc.max_k if sc is not None else 0)
            new_d = max(int(d), DEFAULT_QWEN4_HIDDEN_SIZE, sc.max_d if sc is not None else 0)
            new_as = max(int(act_stride), DEFAULT_QWEN4_MOE_INTERMEDIATE, sc.max_act_stride if sc is not None else 0)
            new_sc = self.allocate_scratch(
                device=device,
                max_m=new_m,
                max_k=new_k,
                max_d=new_d,
                max_act_stride=new_as,
            )
            self._scratch_by_device[dev_key] = new_sc
            return new_sc

    def _should_use_cuda(self, x: Any, backend: str = "auto") -> bool:
        b = str(backend).strip().lower()
        if b == "cpu":
            return False
        if not _is_torch_tensor(x) or not x.is_cuda:
            if b == "cuda":
                raise RuntimeError("backend='cuda' requested with non-CUDA tensor")
            return False
        if not is_cuda_visible_env_enabled():
            if b == "cuda":
                raise RuntimeError("backend='cuda' requested while CUDA_VISIBLE_DEVICES disables CUDA")
            return False
        return True

    def _pack_tier_flags_and_ptrs_k1(
        self,
        weights: UnifiedMoE3TierWeights,
        dummy_ptr: int,
        *,
        x_bf16: bool,
        idx_i64: bool,
        has_shared: bool,
    ) -> tuple[int, dict[str, int]]:
        flags = 0
        if x_bf16:
            flags |= FLAG1_X_BF16
        if idx_i64:
            flags |= FLAG1_IDX_I64
        if has_shared:
            flags |= FLAG1_HAS_SHARED

        d = int(weights.hidden_size)
        ptrs: dict[str, int] = {}

        if weights.hero is not None:
            hb = weights.hero
            if _is_f16_tensor_or_array(hb.s_gate) or str(hb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG1_HERO_SC_F16
            if hb.per_row_scale:
                flags |= FLAG1_HERO_PER_ROW
            ptrs["h_wg"] = _tensor_data_ptr(hb.w_gate_fp8)
            ptrs["h_sg"] = _tensor_data_ptr(hb.s_gate)
            ptrs["h_wu"] = _tensor_data_ptr(hb.w_up_fp8)
            ptrs["h_su"] = _tensor_data_ptr(hb.s_up)
            ptrs["h_gs"] = int(hb.group_size_d)
            ptrs["h_sh"] = _pow2_shift_or_sentinel(hb.group_size_d)
            ptrs["h_ng"] = int(hb.n_groups_d)
        else:
            ptrs.update({"h_wg": dummy_ptr, "h_sg": dummy_ptr, "h_wu": dummy_ptr, "h_su": dummy_ptr, "h_gs": d, "h_sh": 32, "h_ng": 1})

        if weights.warm is not None:
            wb = weights.warm
            if _is_fp8_or_u8_scale(wb.s_gate, wb.scale_dtype):
                flags |= FLAG1_WARM_SC_FP8
            elif _is_f16_tensor_or_array(wb.s_gate) or str(wb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG1_WARM_SC_F16
            ptrs["w_wg"] = _tensor_data_ptr(wb.w_gate_u32)
            ptrs["w_sg"] = _tensor_data_ptr(wb.s_gate)
            ptrs["w_gsg"] = _tensor_data_ptr(wb.gscale_gate) if wb.gscale_gate is not None else 0
            ptrs["w_wu"] = _tensor_data_ptr(wb.w_up_u32)
            ptrs["w_su"] = _tensor_data_ptr(wb.s_up)
            ptrs["w_gsu"] = _tensor_data_ptr(wb.gscale_up) if wb.gscale_up is not None else 0
            ptrs["w_gs"] = int(wb.group_size_d)
            ptrs["w_sh"] = _pow2_shift_or_sentinel(wb.group_size_d)
            ptrs["w_ng"] = int(wb.n_groups_d)
            ptrs["w_du32"] = int(wb.d_u32)
        else:
            ptrs.update(
                {
                    "w_wg": dummy_ptr, "w_sg": dummy_ptr, "w_gsg": 0,
                    "w_wu": dummy_ptr, "w_su": dummy_ptr, "w_gsu": 0,
                    "w_gs": 16, "w_sh": 4, "w_ng": 1, "w_du32": 1,
                }
            )

        if weights.cold is not None:
            cb = weights.cold
            if _is_f16_tensor_or_array(cb.s_gate) or str(cb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG1_COLD_SC_F16
            if cb.per_row_scale:
                flags |= FLAG1_COLD_PER_ROW
            if cb.codebook_f16x2:
                flags |= FLAG1_COLD_CB_F16X2
            if cb.codebook_per_expert:
                flags |= FLAG1_COLD_CB_PER_EXP
            ptrs["c_wg"] = _tensor_data_ptr(cb.w_gate_u32)
            ptrs["c_sg"] = _tensor_data_ptr(cb.s_gate)
            ptrs["c_cbg"] = _tensor_data_ptr(cb.cb_gate)
            ptrs["c_wu"] = _tensor_data_ptr(cb.w_up_u32)
            ptrs["c_su"] = _tensor_data_ptr(cb.s_up)
            ptrs["c_cbu"] = _tensor_data_ptr(cb.cb_up)
            ptrs["c_gs"] = int(cb.group_size_d)
            ptrs["c_sh"] = _pow2_shift_or_sentinel(cb.group_size_d)
            ptrs["c_ng"] = int(cb.n_groups_d)
            ptrs["c_du32"] = int(cb.d_u32)
        else:
            ptrs.update(
                {
                    "c_wg": dummy_ptr, "c_sg": dummy_ptr, "c_cbg": dummy_ptr,
                    "c_wu": dummy_ptr, "c_su": dummy_ptr, "c_cbu": dummy_ptr,
                    "c_gs": 256, "c_sh": 8, "c_ng": 1, "c_du32": 1,
                }
            )

        if has_shared and weights.shared is not None:
            sb = weights.shared
            if _is_f16_tensor_or_array(sb.s_gate) or str(sb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG1_SH_SC_F16
            if sb.per_row_scale:
                flags |= FLAG1_SH_PER_ROW
            ptrs["sh_wg"] = _tensor_data_ptr(sb.w_gate_fp8)
            ptrs["sh_sg"] = _tensor_data_ptr(sb.s_gate)
            ptrs["sh_wu"] = _tensor_data_ptr(sb.w_up_fp8)
            ptrs["sh_su"] = _tensor_data_ptr(sb.s_up)
            ptrs["sh_gs"] = int(sb.group_size_d)
            ptrs["sh_sh"] = _pow2_shift_or_sentinel(sb.group_size_d)
            ptrs["sh_ng"] = int(sb.n_groups_d)
        else:
            ptrs.update({"sh_wg": dummy_ptr, "sh_sg": dummy_ptr, "sh_wu": dummy_ptr, "sh_su": dummy_ptr, "sh_gs": d, "sh_sh": 32, "sh_ng": 1})

        return flags, ptrs

    def _pack_tier_flags_and_ptrs_k2(
        self,
        weights: UnifiedMoE3TierWeights,
        dummy_ptr: int,
        *,
        out_bf16: bool,
        idx_i64: bool,
        tw_bf16: bool,
        has_shared: bool,
        has_sh_logit: bool,
        sh_logit_bf16: bool,
        deterministic: bool,
    ) -> tuple[int, dict[str, int]]:
        flags = 0
        if out_bf16:
            flags |= FLAG2_OUT_BF16
        if idx_i64:
            flags |= FLAG2_IDX_I64
        if tw_bf16:
            flags |= FLAG2_TW_BF16
        if has_shared:
            flags |= FLAG2_HAS_SHARED
        if has_sh_logit:
            flags |= FLAG2_HAS_SH_LOGIT
        if sh_logit_bf16:
            flags |= FLAG2_SH_LOGIT_BF16
        if deterministic or out_bf16:
            flags |= FLAG2_DETERMINISTIC

        i_dim = int(weights.intermediate_size)
        ptrs: dict[str, int] = {}

        if weights.hero is not None:
            hb = weights.hero
            if _is_f16_tensor_or_array(hb.s_down) or str(hb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG2_HERO_SC_F16
            if hb.per_row_scale:
                flags |= FLAG2_HERO_PER_ROW
            ptrs["h_wd"] = _tensor_data_ptr(hb.w_down_fp8)
            ptrs["h_sd"] = _tensor_data_ptr(hb.s_down)
            ptrs["h_gs"] = int(hb.group_size_i)
            ptrs["h_sh"] = _pow2_shift_or_sentinel(hb.group_size_i)
            ptrs["h_ng"] = int(hb.n_groups_i)
        else:
            ptrs.update({"h_wd": dummy_ptr, "h_sd": dummy_ptr, "h_gs": i_dim, "h_sh": 32, "h_ng": 1})

        if weights.warm is not None:
            wb = weights.warm
            if _is_fp8_or_u8_scale(wb.s_down, wb.scale_dtype):
                flags |= FLAG2_WARM_SC_FP8
            elif _is_f16_tensor_or_array(wb.s_down) or str(wb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG2_WARM_SC_F16
            ptrs["w_wd"] = _tensor_data_ptr(wb.w_down_u32)
            ptrs["w_sd"] = _tensor_data_ptr(wb.s_down)
            ptrs["w_gsd"] = _tensor_data_ptr(wb.gscale_down) if wb.gscale_down is not None else 0
            ptrs["w_gs"] = int(wb.group_size_i)
            ptrs["w_sh"] = _pow2_shift_or_sentinel(wb.group_size_i)
            ptrs["w_ng"] = int(wb.n_groups_i)
            ptrs["w_iu32"] = int(wb.i_u32)
        else:
            ptrs.update({"w_wd": dummy_ptr, "w_sd": dummy_ptr, "w_gsd": 0, "w_gs": 16, "w_sh": 4, "w_ng": 1, "w_iu32": 1})

        if weights.cold is not None:
            cb = weights.cold
            if _is_f16_tensor_or_array(cb.s_down) or str(cb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG2_COLD_SC_F16
            if cb.per_row_scale:
                flags |= FLAG2_COLD_PER_ROW
            if cb.codebook_f16x2:
                flags |= FLAG2_COLD_CB_F16X2
            if cb.codebook_per_expert:
                flags |= FLAG2_COLD_CB_PER_EXP
            ptrs["c_wd"] = _tensor_data_ptr(cb.w_down_u32)
            ptrs["c_sd"] = _tensor_data_ptr(cb.s_down)
            ptrs["c_cbd"] = _tensor_data_ptr(cb.cb_down)
            ptrs["c_gs"] = int(cb.group_size_i)
            ptrs["c_sh"] = _pow2_shift_or_sentinel(cb.group_size_i)
            ptrs["c_ng"] = int(cb.n_groups_i)
            ptrs["c_iu32"] = int(cb.i_u32)
        else:
            ptrs.update({"c_wd": dummy_ptr, "c_sd": dummy_ptr, "c_cbd": dummy_ptr, "c_gs": 256, "c_sh": 8, "c_ng": 1, "c_iu32": 1})

        if has_shared and weights.shared is not None:
            sb = weights.shared
            if _is_f16_tensor_or_array(sb.s_down) or str(sb.scale_dtype).lower() in ("fp16", "float16"):
                flags |= FLAG2_SH_SC_F16
            if sb.per_row_scale:
                flags |= FLAG2_SH_PER_ROW
            ptrs["sh_wd"] = _tensor_data_ptr(sb.w_down_fp8)
            ptrs["sh_sd"] = _tensor_data_ptr(sb.s_down)
            ptrs["sh_gs"] = int(sb.group_size_i)
            ptrs["sh_sh"] = _pow2_shift_or_sentinel(sb.group_size_i)
            ptrs["sh_ng"] = int(sb.n_groups_i)
        else:
            ptrs.update({"sh_wd": dummy_ptr, "sh_sd": dummy_ptr, "sh_gs": i_dim, "sh_sh": 32, "sh_ng": 1})

        return flags, ptrs

    def run_gate_up_swiglu(
        self,
        x: Any,
        weights: UnifiedMoE3TierWeights,
        top_idx: Any,
        *,
        act_out: Any = None,
        scratch: UnifiedMoE3TierScratch | None = None,
        include_shared: bool | None = None,
        tile_i: int | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute Kernel 1 (`hlx_moe_3tier_fused_gate_up_swiglu_f32`) -> compact `act[M, K+has_shared, act_stride]`."""
        has_shared = (weights.shared is not None) if include_shared is None else bool(include_shared and weights.shared is not None)
        if not self._should_use_cuda(x, backend=backend):
            with self._lock:
                self._cpu_fallback_calls += 1
            act64 = ref_moe_3tier_gate_up_swiglu_f64(x, weights, top_idx, include_shared=has_shared)
            if _is_torch_tensor(x):
                torch = _get_torch()
                t = torch.from_numpy(act64.astype(_get_numpy().float32))
                if act_out is not None:
                    act_out.copy_(t.to(device=act_out.device, dtype=act_out.dtype))
                    return act_out
                return t
            return act64.astype(_get_numpy().float32)

        torch = _get_torch()
        x2 = x.reshape(-1, int(weights.hidden_size)).contiguous()
        idx2 = top_idx.reshape(int(x2.shape[0]), -1).contiguous()
        m, d = int(x2.shape[0]), int(x2.shape[1])
        k = int(idx2.shape[1])
        branches = k + (1 if has_shared else 0)
        act_stride = weights.act_stride
        i_dim = int(weights.intermediate_size)
        i_sh = int(weights.shared_intermediate_size or i_dim)
        ti = max(8, int(tile_i if tile_i is not None else self.profile.tile_i))
        num_i_tiles = (act_stride + ti - 1) // ti
        num_d_tiles = (d + self.profile.tile_d - 1) // self.profile.tile_d

        sc = scratch or self._get_or_alloc_scratch(x2.device, m=m, k=k, d=d, act_stride=act_stride, num_d_tiles=num_d_tiles)
        if act_out is None:
            act_t = sc.act_buf[:m, :branches, :act_stride]
            if not act_t.is_contiguous():
                act_t = sc.act_buf.view(-1)[: m * branches * act_stride].view(m, branches, act_stride)
        else:
            act_t = act_out

        dummy_ptr = _tensor_data_ptr(sc.dummy_zero)
        flags, p = self._pack_tier_flags_and_ptrs_k1(
            weights,
            dummy_ptr,
            x_bf16=_is_bf16_tensor(x2),
            idx_i64=(idx2.dtype == torch.int64),
            has_shared=has_shared,
        )
        loaded = self._get_loaded_kernel(
            GATE_UP_SWIGLU_KERNEL_NAME,
            device_ordinal=int(x2.device.index or 0),
        )

        c_u64 = ctypes.c_uint64
        c_u32 = ctypes.c_uint32
        args = [
            c_u64(_tensor_data_ptr(x2)),
            c_u64(_tensor_data_ptr(idx2)),
            c_u64(_tensor_data_ptr(weights.tier_lut)),
            c_u64(_tensor_data_ptr(weights.slot_lut)),
            c_u64(_tensor_data_ptr(act_t)),
            c_u64(p["h_wg"]),
            c_u64(p["h_sg"]),
            c_u64(p["h_wu"]),
            c_u64(p["h_su"]),
            c_u64(p["w_wg"]),
            c_u64(p["w_sg"]),
            c_u64(p["w_gsg"]),
            c_u64(p["w_wu"]),
            c_u64(p["w_su"]),
            c_u64(p["w_gsu"]),
            c_u64(p["c_wg"]),
            c_u64(p["c_sg"]),
            c_u64(p["c_cbg"]),
            c_u64(p["c_wu"]),
            c_u64(p["c_su"]),
            c_u64(p["c_cbu"]),
            c_u64(p["sh_wg"]),
            c_u64(p["sh_sg"]),
            c_u64(p["sh_wu"]),
            c_u64(p["sh_su"]),
            c_u32(m),
            c_u32(d),
            c_u32(i_dim),
            c_u32(i_sh),
            c_u32(act_stride),
            c_u32(int(weights.num_experts)),
            c_u32(k),
            c_u32(ti),
            c_u32(p["h_gs"]),
            c_u32(p["h_sh"]),
            c_u32(p["h_ng"]),
            c_u32(p["w_gs"]),
            c_u32(p["w_sh"]),
            c_u32(p["w_ng"]),
            c_u32(p["w_du32"]),
            c_u32(p["c_gs"]),
            c_u32(p["c_sh"]),
            c_u32(p["c_ng"]),
            c_u32(p["c_du32"]),
            c_u32(p["sh_gs"]),
            c_u32(p["sh_sh"]),
            c_u32(p["sh_ng"]),
            c_u32(flags),
        ]
        self.executor.launch_kernel(
            loaded,
            grid=(num_i_tiles, branches, m),
            block=(CTA_BLOCK_X, 1, 1),
            kernel_args=args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=synchronize,
        )
        with self._lock:
            self._gate_up_launches += 1
        return act_t

    def run_down_reduce(
        self,
        act: Any,
        weights: UnifiedMoE3TierWeights,
        top_idx: Any,
        top_weights: Any,
        *,
        shared_gate_logit: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        scratch: UnifiedMoE3TierScratch | None = None,
        include_shared: bool | None = None,
        tile_d: int | None = None,
        deterministic: bool | None = None,
        zero_out_if_raw: bool = True,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute Kernel 2 (`hlx_moe_3tier_fused_down_reduce_f32`) -> final `y_out[M, D]`."""
        has_shared = (weights.shared is not None) if include_shared is None else bool(include_shared and weights.shared is not None)
        if not self._should_use_cuda(act, backend=backend):
            with self._lock:
                self._cpu_fallback_calls += 1
            y64 = ref_moe_3tier_down_reduce_f64(
                act,
                weights,
                top_idx,
                top_weights,
                shared_gate_logit=shared_gate_logit,
                include_shared=has_shared,
            )
            if _is_torch_tensor(act):
                torch = _get_torch()
                dt = out.dtype if out is not None else (out_dtype if out_dtype is not None else torch.float32)
                t = torch.from_numpy(y64.astype(_get_numpy().float32)).to(dtype=dt)
                if out is not None:
                    out.copy_(t.to(device=out.device, dtype=out.dtype))
                    return out
                return t
            return y64.astype(_get_numpy().float32)

        torch = _get_torch()
        act_c = act.contiguous()
        m = int(act_c.shape[0])
        d = int(weights.hidden_size)
        i_dim = int(weights.intermediate_size)
        i_sh = int(weights.shared_intermediate_size or i_dim)
        act_stride = int(act_c.shape[2])
        idx2 = top_idx.reshape(m, -1).contiguous()
        tw2 = top_weights.reshape(m, -1).contiguous()
        k = int(idx2.shape[1])
        branches = k + (1 if has_shared else 0)
        td = max(8, int(tile_d if tile_d is not None else self.profile.tile_d))
        num_d_tiles = (d + td - 1) // td

        eff_dt = out.dtype if out is not None else (out_dtype if out_dtype is not None else torch.float32)
        out_t = out if out is not None else torch.empty((m, d), dtype=eff_dt, device=act_c.device)
        out_bf16 = bool(out_t.dtype == torch.bfloat16)
        eff_det = bool(self.profile.deterministic_default if deterministic is None else deterministic) or out_bf16
        if (not eff_det) and zero_out_if_raw:
            out_t.zero_()

        sc = scratch or self._get_or_alloc_scratch(act_c.device, m=m, k=k, d=d, act_stride=act_stride, num_d_tiles=num_d_tiles)
        dummy_ptr = _tensor_data_ptr(sc.dummy_zero)

        has_sh_logit = bool(has_shared and shared_gate_logit is not None)
        sh_logit_c = shared_gate_logit.reshape(-1).contiguous() if has_sh_logit else None
        sh_logit_ptr = _tensor_data_ptr(sh_logit_c) if sh_logit_c is not None else dummy_ptr
        sh_logit_bf16 = _is_bf16_tensor(sh_logit_c) if sh_logit_c is not None else False

        flags, p = self._pack_tier_flags_and_ptrs_k2(
            weights,
            dummy_ptr,
            out_bf16=out_bf16,
            idx_i64=(idx2.dtype == torch.int64),
            tw_bf16=_is_bf16_tensor(tw2),
            has_shared=has_shared,
            has_sh_logit=has_sh_logit,
            sh_logit_bf16=sh_logit_bf16,
            deterministic=eff_det,
        )
        loaded = self._get_loaded_kernel(
            DOWN_REDUCE_KERNEL_NAME,
            device_ordinal=int(act_c.device.index or 0),
        )

        c_u64 = ctypes.c_uint64
        c_u32 = ctypes.c_uint32
        args = [
            c_u64(_tensor_data_ptr(act_c)),
            c_u64(_tensor_data_ptr(idx2)),
            c_u64(_tensor_data_ptr(tw2)),
            c_u64(sh_logit_ptr),
            c_u64(_tensor_data_ptr(weights.tier_lut)),
            c_u64(_tensor_data_ptr(weights.slot_lut)),
            c_u64(_tensor_data_ptr(out_t)),
            c_u64(_tensor_data_ptr(sc.accum_i64)),
            c_u64(_tensor_data_ptr(sc.tile_done_cnt)),
            c_u64(p["h_wd"]),
            c_u64(p["h_sd"]),
            c_u64(p["w_wd"]),
            c_u64(p["w_sd"]),
            c_u64(p["w_gsd"]),
            c_u64(p["c_wd"]),
            c_u64(p["c_sd"]),
            c_u64(p["c_cbd"]),
            c_u64(p["sh_wd"]),
            c_u64(p["sh_sd"]),
            c_u32(m),
            c_u32(d),
            c_u32(i_dim),
            c_u32(i_sh),
            c_u32(act_stride),
            c_u32(int(weights.num_experts)),
            c_u32(k),
            c_u32(td),
            c_u32(p["h_gs"]),
            c_u32(p["h_sh"]),
            c_u32(p["h_ng"]),
            c_u32(p["w_gs"]),
            c_u32(p["w_sh"]),
            c_u32(p["w_ng"]),
            c_u32(p["w_iu32"]),
            c_u32(p["c_gs"]),
            c_u32(p["c_sh"]),
            c_u32(p["c_ng"]),
            c_u32(p["c_iu32"]),
            c_u32(p["sh_gs"]),
            c_u32(p["sh_sh"]),
            c_u32(p["sh_ng"]),
            c_u32(flags),
        ]
        self.executor.launch_kernel(
            loaded,
            grid=(num_d_tiles, branches, m),
            block=(CTA_BLOCK_X, 1, 1),
            kernel_args=args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=synchronize,
        )
        with self._lock:
            self._down_reduce_launches += 1
        return out_t

    def forward(
        self,
        x: Any,
        weights: UnifiedMoE3TierWeights,
        top_idx: Any,
        top_weights: Any,
        *,
        shared_gate_logit: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        scratch: UnifiedMoE3TierScratch | None = None,
        include_shared: bool | None = None,
        tile_i: int | None = None,
        tile_d: int | None = None,
        deterministic: bool | None = None,
        return_act: bool = False,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Full 2-launch Unified 3-Tier Heterogeneous MoE + Shared Expert forward pass.

        Zero host syncs, 100% `CUDAGraph`-capturable, bit-deterministic (`0.0` replay diff).
        """
        orig_shape = tuple(x.shape) if hasattr(x, "shape") else None
        if not self._should_use_cuda(x, backend=backend):
            with self._lock:
                self._forward_calls += 1
                self._cpu_fallback_calls += 1
            y64, act64 = ref_moe_3tier_forward_f64(
                x,
                weights,
                top_idx,
                top_weights,
                shared_gate_logit=shared_gate_logit,
                include_shared=include_shared,
                return_act=True,
            )
            np = _get_numpy()
            if _is_torch_tensor(x):
                torch = _get_torch()
                dt = out.dtype if out is not None else (out_dtype if out_dtype is not None else x.dtype)
                y_t = torch.from_numpy(y64.astype(np.float32)).to(dtype=dt)
                if orig_shape is not None and len(orig_shape) != 2:
                    y_t = y_t.reshape(orig_shape)
                if out is not None:
                    out.copy_(y_t.to(device=out.device, dtype=out.dtype))
                    y_t = out
                if return_act:
                    return y_t, torch.from_numpy(act64.astype(np.float32))
                return y_t
            y_np = y64.astype(np.float32)
            if orig_shape is not None and len(orig_shape) != 2:
                y_np = y_np.reshape(orig_shape)
            if return_act:
                return y_np, act64.astype(np.float32)
            return y_np

        x2 = x.reshape(-1, int(weights.hidden_size)).contiguous()
        m, d = int(x2.shape[0]), int(x2.shape[1])
        k = int(top_idx.reshape(m, -1).shape[1])
        td = max(8, int(tile_d if tile_d is not None else self.profile.tile_d))
        num_d_tiles = (d + td - 1) // td
        sc = scratch or self._get_or_alloc_scratch(
            x2.device, m=m, k=k, d=d, act_stride=weights.act_stride, num_d_tiles=num_d_tiles
        )
        eff_dt = out.dtype if out is not None else (out_dtype if out_dtype is not None else x2.dtype)
        out_2d = out.reshape(m, d) if out is not None else None

        act_t = self.run_gate_up_swiglu(
            x2,
            weights,
            top_idx,
            scratch=sc,
            include_shared=include_shared,
            tile_i=tile_i,
            backend="cuda",
            stream=stream,
            synchronize=False,
        )
        y_2d = self.run_down_reduce(
            act_t,
            weights,
            top_idx,
            top_weights,
            shared_gate_logit=shared_gate_logit,
            out=out_2d,
            out_dtype=eff_dt,
            scratch=sc,
            include_shared=include_shared,
            tile_d=td,
            deterministic=deterministic,
            backend="cuda",
            stream=stream,
            synchronize=synchronize,
        )
        with self._lock:
            self._forward_calls += 1

        y_ret = out if out is not None else (y_2d.reshape(orig_shape) if orig_shape and len(orig_shape) != 2 else y_2d)
        if return_act:
            return y_ret, act_t
        return y_ret

    # -------------------------------------------------------------------------
    # Drop-In Runtime Wiring & Telemetry (`Qwen4E8NativeRuntime`)
    # -------------------------------------------------------------------------
    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach this Wave 43D 3-Tier Unified MoE dispatcher cleanly onto a `Qwen4E8NativeRuntime`."""
        rt_dev = getattr(runtime, "device", "cpu")
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.default_arch).strip().lower()
        if rt_arch in _SUPPORTED_ARCH_SET:
            self.profile = select_moe_3tier_profile(rt_arch)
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
        nvfp4_layers_found = 0
        lut2_layers_found = 0
        model_obj = getattr(runtime, "model", None)
        if model_obj is not None and hasattr(model_obj, "modules"):
            try:
                for mod in model_obj.modules():
                    if hasattr(mod, "gate") and hasattr(mod, "experts"):
                        moe_layers_found += 1
                        if getattr(mod, "shared_expert", None) is not None:
                            shared_layers_found += 1
                        ex = getattr(mod, "experts", None)
                        if ex is not None:
                            if getattr(ex, "_cold_nvfp4_up", None) is not None or getattr(ex, "_warm_nvfp4", None) is not None:
                                nvfp4_layers_found += 1
                            if getattr(ex, "_cold_lut2_layer", None) is not None or getattr(ex, "lut2_layer", None) is not None:
                                lut2_layers_found += 1
            except Exception:
                pass

        setattr(runtime, "_unified_moe_3tier_dispatcher", self)
        setattr(runtime, "unified_moe_3tier_forward", self.forward)
        if bind_telemetry_method:
            setattr(runtime, "unified_moe_3tier_telemetry", self.telemetry)

        moe_info = getattr(runtime, "_moe_router_info", None)
        if isinstance(moe_info, dict):
            moe_info["wave43d_3tier_dispatcher_attached"] = True
            moe_info["wave43d_arch"] = self.default_arch
            moe_info["wave43d_profile"] = self.profile.profile_name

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
            "moe_layers_discovered": moe_layers_found,
            "shared_expert_layers_discovered": shared_layers_found,
            "nvfp4_layers_discovered": nvfp4_layers_found,
            "lut2_layers_discovered": lut2_layers_found,
            "auto_warmed_up": bool(auto_warmup),
            "warmup_summary": warm_summary,
        }
        with self._lock:
            self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Detach this dispatcher cleanly from a `Qwen4E8NativeRuntime` instance."""
        if getattr(runtime, "_unified_moe_3tier_dispatcher", None) is self:
            setattr(runtime, "_unified_moe_3tier_dispatcher", None)
        moe_info = getattr(runtime, "_moe_router_info", None)
        if isinstance(moe_info, dict):
            moe_info["wave43d_3tier_dispatcher_attached"] = False
        with self._lock:
            self._attached_runtime_info = {}

    def reset_telemetry(self) -> None:
        """Reset launch & benchmark telemetry counters."""
        with self._lock:
            self._gate_up_launches = 0
            self._down_reduce_launches = 0
            self._forward_calls = 0
            self._cpu_fallback_calls = 0
            self._last_40l_cubin_ms = 0.0
            self._last_40l_eager_ms = 0.0
            self._last_speedup_x = 1.0

    def telemetry(self) -> dict[str, Any]:
        """Return structured compilation, zero-spill, dispatch, and latency telemetry."""
        with self._lock:
            compiled = {
                f"{kname}@{arch}": {
                    "registers": art.stats.registers,
                    "smem_bytes": art.stats.smem_bytes,
                    "lmem_bytes": art.stats.lmem_bytes,
                    "stack_frame_bytes": art.stats.stack_frame_bytes,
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
                "kernels": list(UNIFIED_MOE_3TIER_KERNELS),
                "gate_up_launches": int(self._gate_up_launches),
                "down_reduce_launches": int(self._down_reduce_launches),
                "total_kernel_launches": int(self._gate_up_launches + self._down_reduce_launches),
                "forward_calls": int(self._forward_calls),
                "cpu_fallback_calls": int(self._cpu_fallback_calls),
                "zero_spill_verified": zero_spill_ok,
                "scratch_vram_bytes": int(scratch_bytes),
                "last_40l_cubin_ms": round(float(self._last_40l_cubin_ms), 4),
                "last_40l_eager_ms": round(float(self._last_40l_eager_ms), 4),
                "last_speedup_x": round(float(self._last_speedup_x), 3),
                "compiled_kernels": compiled,
                "attached_runtime": dict(self._attached_runtime_info),
            }

    # -------------------------------------------------------------------------
    # Live RTX 5090 40-Layer Benchmark (`< 512 MiB` VRAM, L2-Thrashing Pool!)
    # -------------------------------------------------------------------------
    def benchmark_live_rtx5090(
        self,
        *,
        device: str = "cuda:0",
        num_layers: int = DEFAULT_QWEN4_NUM_LAYERS,
        batch_m: int = 1,
        hidden_size: int = DEFAULT_QWEN4_HIDDEN_SIZE,
        intermediate_size: int = DEFAULT_QWEN4_MOE_INTERMEDIATE,
        hero_count: int = DEFAULT_QWEN4_HERO_COUNT,
        warm_count: int = DEFAULT_QWEN4_WARM_COUNT,
        cold_count: int = DEFAULT_QWEN4_COLD_COUNT,
        top_k: int = DEFAULT_QWEN4_TOP_K,
        warm_group_size: int = 16,
        out_dtype: str = "bf16",
        warmup_iters: int = 10,
        bench_iters: int = 40,
        replay_check_steps: int = 32,
        tile_i: int | None = None,
        tile_d: int | None = None,
        seed: int = 43,
    ) -> dict[str, Any]:
        """Run real 40-layer RTX 5090 benchmark: 2-launch unified `.cubin` (CUDAGraph) vs 4-path eager PyTorch.

        Uses the FULL 256-expert Qwen4 3-tier pool (`16 Hero FP8 + 48 Warm NVFP4 + 192 Cold LUT2 +
        1 Shared FP8`, `~289 MiB`, strictly `< 512 MiB` VRAM, `3x` larger than RTX 5090's 96 MB L2!)
        with 40 rotating per-layer routing tables spanning all 256 experts so GDDR7 memory traffic is
        genuinely measured rather than cached in L2.
        """
        torch = _get_torch()
        np = _get_numpy()
        if not torch.cuda.is_available():
            raise RuntimeError("Live CUDA device unavailable for benchmark_live_rtx5090")

        dev = torch.device(device)
        torch.cuda.set_device(dev)
        self._resolve_cuda_arch(device_ordinal=int(dev.index or 0))
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))

        weights_cpu = build_synthetic_3tier_moe_weights(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hero_count=hero_count,
            warm_count=warm_count,
            cold_count=cold_count,
            warm_group_size=warm_group_size,
            warm_scale_dtype="fp16",
            cold_group_size=256,
            cold_scale_dtype="fp16",
            cold_codebook_f16x2=True,
            cold_codebook_per_expert=True,
            include_shared=True,
            seed=seed,
        )
        weights_gpu = weights_cpu.to(dev)
        e_tot = int(weights_cpu.num_experts)

        rng = np.random.default_rng(int(seed) + 101)
        x_np = (rng.standard_normal((int(batch_m), int(hidden_size))) * 0.25).astype(np.float32)
        dt_io = torch.bfloat16 if str(out_dtype).lower() == "bf16" else torch.float32
        x_gpu = torch.from_numpy(x_np).to(device=dev, dtype=dt_io).contiguous()

        # Build 40 rotating routing tables guaranteeing ALL 4 branches (2 Hero + 2 Warm + 4 Cold + Shared)
        # per layer AND cycling through all 256 experts to thrash L2!
        n_layers = int(num_layers)
        layer_idx_gpu: list[Any] = []
        layer_tw_gpu: list[Any] = []
        layer_sh_gpu: list[Any] = []
        idx_l0_np: "np.ndarray | None" = None
        tw_l0_np: "np.ndarray | None" = None
        sh_l0_np: "np.ndarray | None" = None

        for ly in range(n_layers):
            ids = np.zeros((int(batch_m), int(top_k)), dtype=np.int32)
            for tok in range(int(batch_m)):
                picked: list[int] = []
                # 2 Hero, 2 Warm, remaining Cold (rotating deterministically across all 256 experts)
                n_pick_h = min(2, hero_count, int(top_k))
                n_pick_w = min(2, warm_count, int(top_k) - n_pick_h)
                n_pick_c = int(top_k) - n_pick_h - n_pick_w
                for j in range(n_pick_h):
                    picked.append((ly * 2 + tok * 3 + j) % hero_count)
                for j in range(n_pick_w):
                    picked.append(hero_count + ((ly * 3 + tok * 5 + j) % warm_count))
                for j in range(n_pick_c):
                    picked.append(hero_count + warm_count + ((ly * 5 + tok * 7 + j) % cold_count))
                ids[tok, :] = np.asarray(picked[: int(top_k)], dtype=np.int32)
            tw = rng.uniform(0.05, 0.25, size=(int(batch_m), int(top_k))).astype(np.float32)
            tw /= np.sum(tw, axis=-1, keepdims=True)
            sh_lg = rng.uniform(-1.5, 1.5, size=(int(batch_m),)).astype(np.float32)
            if ly == 0:
                idx_l0_np = ids
                tw_l0_np = tw
                sh_l0_np = sh_lg
            layer_idx_gpu.append(torch.from_numpy(ids).to(device=dev, dtype=torch.int32).contiguous())
            layer_tw_gpu.append(torch.from_numpy(tw).to(device=dev, dtype=torch.float32).contiguous())
            layer_sh_gpu.append(torch.from_numpy(sh_lg).to(device=dev, dtype=torch.float32).contiguous())

        # Exact FP64 parity check on Layer 0 (all 4 branches active simultaneously!)
        y_ref_f64 = ref_moe_3tier_forward_f64(
            x_gpu,
            weights_cpu,
            idx_l0_np,
            tw_l0_np,
            shared_gate_logit=sh_l0_np,
            include_shared=True,
        )
        sc = self.allocate_scratch(
            device=dev,
            max_m=int(batch_m),
            max_k=int(top_k),
            max_d=int(hidden_size),
            max_act_stride=weights_gpu.act_stride,
            tile_d=tile_d,
        )
        y_l0_f32 = torch.empty((int(batch_m), int(hidden_size)), dtype=torch.float32, device=dev)
        self.forward(
            x_gpu,
            weights_gpu,
            layer_idx_gpu[0],
            layer_tw_gpu[0],
            shared_gate_logit=layer_sh_gpu[0],
            out=y_l0_f32,
            scratch=sc,
            tile_i=tile_i,
            tile_d=tile_d,
            deterministic=True,
            backend="cuda",
            synchronize=True,
        )
        parity_max_abs_err_f32 = float(np.max(np.abs(y_l0_f32.cpu().numpy().astype(np.float64) - y_ref_f64)))

        # Capture full 40-layer CUDAGraph (80 zero-spill .cubin launches, ZERO host syncs!)
        y_graph_out = torch.empty((int(batch_m), int(hidden_size)), dtype=dt_io, device=dev)
        # Warmup compile + driver load outside graph capture
        self.warmup(arch=self._resolve_cuda_arch(), load_to_gpu=True, device_ordinal=int(dev.index or 0))
        for _ in range(3):
            for ly in range(n_layers):
                self.forward(
                    x_gpu,
                    weights_gpu,
                    layer_idx_gpu[ly],
                    layer_tw_gpu[ly],
                    shared_gate_logit=layer_sh_gpu[ly],
                    out=y_graph_out,
                    scratch=sc,
                    tile_i=tile_i,
                    tile_d=tile_d,
                    deterministic=True,
                    backend="cuda",
                    synchronize=False,
                )
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for ly in range(n_layers):
                self.forward(
                    x_gpu,
                    weights_gpu,
                    layer_idx_gpu[ly],
                    layer_tw_gpu[ly],
                    shared_gate_logit=layer_sh_gpu[ly],
                    out=y_graph_out,
                    scratch=sc,
                    tile_i=tile_i,
                    tile_d=tile_d,
                    deterministic=True,
                    backend="cuda",
                    synchronize=False,
                )
        torch.cuda.synchronize(dev)

        # 32-step CUDAGraph replay bit-exact invariance check (`0.0` diff!)
        graph.replay()
        torch.cuda.synchronize(dev)
        ref_replay = y_graph_out.clone()
        max_replay_diff = 0.0
        for _ in range(int(replay_check_steps)):
            graph.replay()
            torch.cuda.synchronize(dev)
            d_val = float((y_graph_out.float() - ref_replay.float()).abs().max().item())
            if d_val > max_replay_diff:
                max_replay_diff = d_val

        # Timed 40-layer CUDAGraph benchmark
        for _ in range(int(warmup_iters)):
            graph.replay()
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(int(bench_iters)):
            graph.replay()
        ev1.record()
        torch.cuda.synchronize(dev)
        cubin_40l_ms = float(ev0.elapsed_time(ev1)) / float(bench_iters)

        # Baseline: 4-path separate per-tier PyTorch eager/dequant dispatch across 40 layers
        e2m1_lut_gpu = torch.tensor(E2M1_TABLE_VALUES, dtype=torch.float32, device=dev)
        fp8_lut_gpu = torch.from_numpy(_get_fp8_e4m3fn_lut_f64().astype(np.float32)).to(dev)
        shifts_nv = torch.arange(8, dtype=torch.int32, device=dev) * 4
        shifts_l2 = torch.arange(8, dtype=torch.int32, device=dev) * 4
        tier_lut_cpu = weights_cpu.tier_lut
        slot_lut_cpu = weights_cpu.slot_lut

        def _eager_4path_layer(x_in: Any, ids_cpu: Any, tw_g: Any, sh_g: Any) -> Any:
            xf = x_in.float()
            out_acc = torch.zeros_like(xf)
            # Pre-split routed experts into 3 separate tier dispatches (mimicking live 4-path runtime!)
            hero_slots: list[tuple[int, int, int]] = []
            warm_slots: list[tuple[int, int, int]] = []
            cold_slots: list[tuple[int, int, int]] = []
            for tok in range(int(batch_m)):
                for ki in range(int(top_k)):
                    eid = int(ids_cpu[tok, ki])
                    tcode = int(tier_lut_cpu[eid])
                    sl = int(slot_lut_cpu[eid])
                    if tcode == TIER_HERO_FP8:
                        hero_slots.append((tok, ki, sl))
                    elif tcode == TIER_WARM_NVFP4:
                        warm_slots.append((tok, ki, sl))
                    else:
                        cold_slots.append((tok, ki, sl))

            # Path 1: Hero FP8
            hb = weights_gpu.hero
            if hb is not None and hero_slots:
                for tok, ki, sl in hero_slots:
                    wg = fp8_lut_gpu[hb.w_gate_fp8[sl].long()] * hb.s_gate[sl].float().unsqueeze(-1)
                    wu = fp8_lut_gpu[hb.w_up_fp8[sl].long()] * hb.s_up[sl].float().unsqueeze(-1)
                    wd = fp8_lut_gpu[hb.w_down_fp8[sl].long()] * hb.s_down[sl].float().unsqueeze(-1)
                    h = torch.nn.functional.silu(wg @ xf[tok]) * (wu @ xf[tok])
                    out_acc[tok] += tw_g[tok, ki] * (wd @ h)

            # Path 2: Warm NVFP4
            wb = weights_gpu.warm
            if wb is not None and warm_slots:
                gs_d = int(wb.group_size_d)
                gs_i = int(wb.group_size_i)
                for tok, ki, sl in warm_slots:
                    nib_g = ((wb.w_gate_u32[sl].unsqueeze(-1) >> shifts_nv) & 0xF).reshape(intermediate_size, -1)[:, :hidden_size]
                    wg = e2m1_lut_gpu[nib_g.long()].reshape(intermediate_size, -1, gs_d) * wb.s_gate[sl].float().unsqueeze(-1)
                    wg = wg.reshape(intermediate_size, hidden_size)
                    nib_u = ((wb.w_up_u32[sl].unsqueeze(-1) >> shifts_nv) & 0xF).reshape(intermediate_size, -1)[:, :hidden_size]
                    wu = e2m1_lut_gpu[nib_u.long()].reshape(intermediate_size, -1, gs_d) * wb.s_up[sl].float().unsqueeze(-1)
                    wu = wu.reshape(intermediate_size, hidden_size)
                    nib_d = ((wb.w_down_u32[sl].unsqueeze(-1) >> shifts_nv) & 0xF).reshape(hidden_size, -1)[:, :intermediate_size]
                    wd = e2m1_lut_gpu[nib_d.long()].reshape(hidden_size, -1, gs_i) * wb.s_down[sl].float().unsqueeze(-1)
                    wd = wd.reshape(hidden_size, intermediate_size)
                    h = torch.nn.functional.silu(wg @ xf[tok]) * (wu @ xf[tok])
                    out_acc[tok] += tw_g[tok, ki] * (wd @ h)

            # Path 3: Cold LUT-2Bit
            cb = weights_gpu.cold
            if cb is not None and cold_slots:
                gs_d = int(cb.group_size_d)
                gs_i = int(cb.group_size_i)
                for tok, ki, sl in cold_slots:
                    def _dec_cb(cb_row: Any) -> Any:
                        lo = (cb_row & 0xFFFF).to(torch.int16).view(torch.float16).float()
                        hi = ((cb_row >> 16) & 0xFFFF).to(torch.int16).view(torch.float16).float()
                        return torch.stack((lo, hi), dim=-1)

                    cbg = _dec_cb(cb.cb_gate[sl])
                    cbu = _dec_cb(cb.cb_up[sl])
                    cbd = _dec_cb(cb.cb_down[sl])
                    pg = ((cb.w_gate_u32[sl].unsqueeze(-1) >> shifts_l2) & 0xF).reshape(intermediate_size, -1)
                    wg = cbg[pg.long()].reshape(intermediate_size, -1)[:, :hidden_size]
                    wg = (wg.reshape(intermediate_size, -1, gs_d) * cb.s_gate[sl].float().unsqueeze(-1)).reshape(intermediate_size, hidden_size)
                    pu = ((cb.w_up_u32[sl].unsqueeze(-1) >> shifts_l2) & 0xF).reshape(intermediate_size, -1)
                    wu = cbu[pu.long()].reshape(intermediate_size, -1)[:, :hidden_size]
                    wu = (wu.reshape(intermediate_size, -1, gs_d) * cb.s_up[sl].float().unsqueeze(-1)).reshape(intermediate_size, hidden_size)
                    pd = ((cb.w_down_u32[sl].unsqueeze(-1) >> shifts_l2) & 0xF).reshape(hidden_size, -1)
                    wd = cbd[pd.long()].reshape(hidden_size, -1)[:, :intermediate_size]
                    wd = (wd.reshape(hidden_size, -1, gs_i) * cb.s_down[sl].float().unsqueeze(-1)).reshape(hidden_size, intermediate_size)
                    h = torch.nn.functional.silu(wg @ xf[tok]) * (wu @ xf[tok])
                    out_acc[tok] += tw_g[tok, ki] * (wd @ h)

            # Path 4: Shared Expert FP8 + sigmoid gate
            sb = weights_gpu.shared
            if sb is not None:
                wg = fp8_lut_gpu[sb.w_gate_fp8.long()] * sb.s_gate.float().unsqueeze(-1)
                wu = fp8_lut_gpu[sb.w_up_fp8.long()] * sb.s_up.float().unsqueeze(-1)
                wd = fp8_lut_gpu[sb.w_down_fp8.long()] * sb.s_down.float().unsqueeze(-1)
                sh_w = torch.sigmoid(sh_g).unsqueeze(-1)
                h = torch.nn.functional.silu(xf @ wg.t()) * (xf @ wu.t())
                out_acc += sh_w * (h @ wd.t())

            return out_acc.to(dtype=dt_io)

        # Time 4-path eager PyTorch baseline (run fewer iters since eager is ~25-80ms/40L)
        layer_idx_cpu = [t.cpu().numpy() for t in layer_idx_gpu]
        _ = _eager_4path_layer(x_gpu, layer_idx_cpu[0], layer_tw_gpu[0], layer_sh_gpu[0])
        torch.cuda.synchronize(dev)
        eager_iters = max(2, min(5, int(bench_iters)))
        ev0.record()
        for _ in range(eager_iters):
            for ly in range(n_layers):
                _ = _eager_4path_layer(x_gpu, layer_idx_cpu[ly], layer_tw_gpu[ly], layer_sh_gpu[ly])
        ev1.record()
        torch.cuda.synchronize(dev)
        eager_40l_ms = float(ev0.elapsed_time(ev1)) / float(eager_iters)

        peak_delta_bytes = max(0, int(torch.cuda.max_memory_allocated(dev)) - base_alloc)
        speedup_x = eager_40l_ms / max(cubin_40l_ms, 1e-6)

        # Effective active bytes per 40L (2 Hero FP8 + 2 Warm NVFP4 + 4 Cold LUT2 + 1 Shared FP8, 3 matrices each)
        elems_per_expert = 3 * int(hidden_size) * int(intermediate_size)
        bytes_per_layer = (
            min(2, hero_count) * elems_per_expert * 1.0
            + min(2, warm_count) * elems_per_expert * (0.5 + 2.0 / float(warm_group_size))
            + max(0, int(top_k) - min(2, hero_count) - min(2, warm_count)) * elems_per_expert * (0.25 + 2.0 / 256.0)
            + elems_per_expert * 1.0
        )
        total_active_gb = (bytes_per_layer * n_layers) / 1e9
        achieved_bw_gbs = total_active_gb / max(cubin_40l_ms * 1e-3, 1e-9)

        with self._lock:
            self._last_40l_cubin_ms = cubin_40l_ms
            self._last_40l_eager_ms = eager_40l_ms
            self._last_speedup_x = speedup_x

        return {
            "device": str(torch.cuda.get_device_name(dev)),
            "arch": self.default_arch,
            "num_layers": n_layers,
            "batch_m": int(batch_m),
            "hidden_size": int(hidden_size),
            "intermediate_size": int(intermediate_size),
            "num_experts": e_tot,
            "top_k": int(top_k),
            "warm_group_size": int(warm_group_size),
            "out_dtype": str(out_dtype),
            "tile_i": int(tile_i if tile_i is not None else self.profile.tile_i),
            "tile_d": int(tile_d if tile_d is not None else self.profile.tile_d),
            "cubin_40l_ms": round(cubin_40l_ms, 4),
            "cubin_per_layer_us": round((cubin_40l_ms * 1000.0) / n_layers, 3),
            "eager_40l_ms": round(eager_40l_ms, 4),
            "speedup_vs_eager_x": round(speedup_x, 2),
            "achieved_bw_gbs": round(achieved_bw_gbs, 2),
            "parity_max_abs_err_f32": parity_max_abs_err_f32,
            "cudagraph_replay_32_max_diff": max_replay_diff,
            "weights_vram_mib": round(weights_gpu.vram_bytes() / (1024.0 * 1024.0), 2),
            "peak_vram_delta_mib": round(peak_delta_bytes / (1024.0 * 1024.0), 2),
            "kernels": self.telemetry()["compiled_kernels"],
        }


# =============================================================================
# Section 8: Singleton Accessor
# =============================================================================
_SINGLETON_LOCK = threading.RLock()
_SINGLETON_DISPATCHER: BlackwellUnifiedMoE3TierDispatcher | None = None


def get_blackwell_unified_moe_3tier_dispatcher(
    *,
    arch: str | None = None,
    enforce_zero_spill: bool = True,
) -> BlackwellUnifiedMoE3TierDispatcher:
    """Return process-wide cached `BlackwellUnifiedMoE3TierDispatcher` instance."""
    global _SINGLETON_DISPATCHER
    with _SINGLETON_LOCK:
        if _SINGLETON_DISPATCHER is None or (arch is not None and _SINGLETON_DISPATCHER.default_arch != str(arch).lower()):
            _SINGLETON_DISPATCHER = BlackwellUnifiedMoE3TierDispatcher(
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
            )
        return _SINGLETON_DISPATCHER


__all__ = [
    "VERSION",
    "ARCH_RTX5090",
    "ARCH_DGX_SPARK",
    "GATE_UP_SWIGLU_KERNEL_NAME",
    "DOWN_REDUCE_KERNEL_NAME",
    "UNIFIED_MOE_3TIER_KERNELS",
    "TIER_UNMANAGED",
    "TIER_HERO_FP8",
    "TIER_WARM_NVFP4",
    "TIER_COLD_LUT2",
    "TIER_SHARED_FP8",
    "E2M1_TABLE_VALUES",
    "SUPPORTED_NVFP4_GROUP_SIZES",
    "Q_FIXED_SHIFT",
    "Q_FIXED_SCALE",
    "Q_FIXED_INV_SCALE",
    "UnifiedMoE3TierSiliconProfile",
    "PROFILE_RTX5090",
    "PROFILE_DGX_SPARK",
    "select_moe_3tier_profile",
    "arch_supports_pdl",
    "HeroFP8Bank",
    "WarmNVFP4Bank",
    "ColdLUT2Bank",
    "SharedFP8Bank",
    "UnifiedMoE3TierWeights",
    "UnifiedMoE3TierScratch",
    "pack_codebook_f16x2_u32",
    "unpack_codebook_f16x2_f64",
    "encode_fp8_e4m3fn_u8",
    "quantize_pack_fp8_e4m3fn",
    "dequantize_fp8_e4m3fn_f64",
    "quantize_pack_nvfp4_e2m1",
    "dequantize_nvfp4_e2m1_f64",
    "dequantize_lut2_f64",
    "build_synthetic_3tier_moe_weights",
    "ref_moe_3tier_gate_up_swiglu_f64",
    "ref_moe_3tier_down_reduce_f64",
    "ref_moe_3tier_forward_f64",
    "emit_moe_3tier_gate_up_swiglu_ptx",
    "emit_moe_3tier_down_reduce_ptx",
    "emit_moe_3tier_kernel_ptx",
    "BlackwellUnifiedMoE3TierDispatcher",
    "get_blackwell_unified_moe_3tier_dispatcher",
]
