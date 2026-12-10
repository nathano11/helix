"""Wave 41C: Zero-Sync GPU Radix Expert Coalescer + Fused Grouped `M`-Token MoE LUT2/FP8 `.cubin`.

Eliminates `3x-6x` redundant MoE expert weight loads during parallel speculative tree verification
(`M = 4, 8, 16, 32` tokens, `E = 256` experts, `top_k = 8`) by coalescing `(token_idx, k_slot)`
routing assignments entirely on-GPU in 1 CTA's shared memory with ZERO host syncs (`CUDAGraph`
capturable!), then multiplying each unique active expert's `.hlx_lut2` (`2.0625 bpw`) or OCP FP8
E4M3fn (`8.0 bpw`) weights ONCE across all `m_e` tokens routed to it in registers!

Composes cleanly with:
  - `qwen_learning/hlx_blackwell_cubin_engine.py` (`BlackwellPTXAssembler`,
    `DirectCUDADriverExecutor`, `discover_ptxas`, SHA-256 disk cache, fail-closed `0 B` spill gate)
  - `qwen_learning/blackwell_lut_tensorcore_gemm.py` (Wave 37F `PackedLUT2BitMoEExpertPool`,
    16-entry 2D asymmetric pair codebook `C[16, 2]` / packed `f16x2` LUT)
  - `qwen_learning/blackwell_lut2_moe_hotconverter.py` (Wave 38C `.hlx_lut2`
    `DualStageLUT2ProjectionPool` Stage-1 + Stage-2 + Warm FP8 multi-tier routing LUTs)

Three zero-spill native Blackwell PTX 8.7 (`sm_120a` RTX 5090) & PTX 8.8 (`sm_121a` DGX Spark)
`.cubin` kernels are provided:
  1. `hlx_moe_radix_coalesce_u32`:
       - 1-CTA (`block=(256, 1, 1), grid=(1, 1, 1)`) shared-memory radix expert coalescer for
         `E <= 256`, `M <= 32`, `K <= 8` (`M * K <= 256` pairs), `0 B` local-memory spill.
       - Atomic-free deterministic warp `match.any.sync.b32` + `popc.b32` histogram + 2-level
         warp-shuffle exclusive prefix scan (`9,288 B` static SMEM).
       - Produces fixed-shape `CUDAGraph`-safe `unique_experts[M*K]`, `expert_offsets[M*K+1]`,
         `num_unique[1]`, `sorted_token_idx[M*K]`, `sorted_slot_idx[M*K]` with ascending expert
         order and deterministic ascending `(token_idx, k_slot)` order inside every expert bin.
       - Optional zero-sync `slot_lut[E]` remapping natively filters Wave 38C Stage-1 / Stage-2 /
         Warm-FP8 tiers without any host sync or extra pass.
  2. `hlx_grouped_lut2_moe_coalesced_f32`:
       - Each CTA column `ctaid.y` owns one unique active expert `e = unique_experts[ctaid.y]`
         (inactive CTAs `ctaid.y >= num_unique[0]` retire immediately with zero DRAM reads).
       - Loads each packed 2-bit `v4.u32` (64 weights) / `u32` (16 weights) word, warp-register
         centroid LUT (`shfl.sync.idx.b32`, both FP32 and packed FP16x2 LUTs), and group scale
         EXACTLY ONCE from GDDR7/LPDDR5X and broadcasts the decoded weights across up to
         `TILE_M = 8` routed tokens simultaneously in registers (`0 B` spill!).
       - Supports exact hardware `red.global.add.f32` weighted scatter-add into `out[M, D_out]`
         as well as direct per-slot store (`FLAG_WRITE_PER_SLOT`, e.g. `W_gate`/`W_up`) and
         per-slot input (`FLAG_X_PER_SLOT`, e.g. `W_down` after SwiGLU).
  3. `hlx_grouped_fp8_moe_coalesced_f32`:
       - Sibling grouped `M`-token coalesced OCP FP8 E4M3fn MoE `.cubin` using native Blackwell
         `cvt.rn.f16x2.e4m3x2` with 128-bit `v4.u32` weight streaming and `TILE_M = 8` register
         broadcast (`0 B` spill!).

Strictly zero eager heavy imports (`torch`, `triton`, `transformers`, `numpy`) at module import.
Strict LF (`CR=0`) line endings and deterministic CPU reference paths when `CUDA_VISIBLE_DEVICES=""`.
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

# =============================================================================
# Constants & Silicon Specs (Strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave41c-blackwell-batched-moe-expert-coalescer-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

COALESCE_KERNEL_NAME: str = "hlx_moe_radix_coalesce_u32"
GROUPED_LUT2_KERNEL_NAME: str = "hlx_grouped_lut2_moe_coalesced_f32"
GROUPED_FP8_KERNEL_NAME: str = "hlx_grouped_fp8_moe_coalesced_f32"

MOE_COALESCER_KERNELS: tuple[str, ...] = (
    COALESCE_KERNEL_NAME,
    GROUPED_LUT2_KERNEL_NAME,
    GROUPED_FP8_KERNEL_NAME,
)
_MOE_COALESCER_KERNEL_SET: frozenset[str] = frozenset(MOE_COALESCER_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)

# Hardware coalescer bounds (1-CTA 256-bin SMEM radix coalescer)
MAX_EXPERTS: int = 256
MAX_TOKENS: int = 32
MAX_TOP_K: int = 8
MAX_PAIRS: int = 256
TOKEN_TILE_M: int = 8
ROWS_PER_WARP: int = 2
CODEBOOK_SIZE: int = 16
CODEBOOK_DIM: int = 2
PAIRS_PER_U32: int = 8
WEIGHTS_PER_U32: int = 16
DEFAULT_GROUP_SIZE: int = 256
NOMINAL_LUT2_BPW: float = 2.0625
FP8_BPW: float = 8.0

# Shared control flags for grouped LUT2 / FP8 kernels
FLAG_IO_BF16: int = 1 << 0
FLAG_SCALE_F16: int = 1 << 1
FLAG_IO_F16: int = 1 << 2
FLAG_CODEBOOK_PER_EXPERT: int = 1 << 3
FLAG_PER_ROW_SCALE: int = 1 << 4
FLAG_VEC64_ALIGNED: int = 1 << 5
FLAG_LUT_F16X2: int = 1 << 6
FLAG_X_PER_SLOT: int = 1 << 7
FLAG_WRITE_PER_SLOT: int = 1 << 8
FLAG_HAS_WEIGHTS: int = 1 << 9
FLAG_HAS_BIAS: int = 1 << 10
FLAG_U32_ALIGNED: int = 1 << 11

# GPU-side atomic telemetry counter length: [total_pairs, total_unique, coalesce_launches]
GPU_TELEMETRY_WORDS: int = 4

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None
_FP8_E4M3_DECODE_LUT: Any = None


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


def _to_f32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def _to_f64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float64).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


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


def _get_fp8_e4m3_decode_lut() -> "np.ndarray":
    """Exact 256-entry OCP IEEE FP8 E4M3fn -> float32 decode LUT (bit-exact with `cvt.rn.f16x2.e4m3x2`)."""
    global _FP8_E4M3_DECODE_LUT
    if _FP8_E4M3_DECODE_LUT is None:
        np = _get_numpy()
        lut = np.zeros((256,), dtype=np.float32)
        for code in range(256):
            sign = -1.0 if (code & 0x80) else 1.0
            exp = (code >> 3) & 0x0F
            mant = code & 0x07
            if exp == 0:
                val = sign * (2.0 ** -6) * (mant / 8.0)
            elif exp == 15 and mant == 7:
                val = float("nan")
            else:
                val = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
            lut[code] = np.float32(val)
        _FP8_E4M3_DECODE_LUT = lut
    return _FP8_E4M3_DECODE_LUT


def _unpack_pair_indices_u32(codes_u32: "np.ndarray", n_pairs: int) -> "np.ndarray":
    """Unpack `(..., K_u32)` uint32 packed 4-bit centroid indices into `(..., n_pairs)` uint8."""
    np = _get_numpy()
    u = _to_u32_np(codes_u32)
    shifts = np.arange(PAIRS_PER_U32, dtype=np.uint32) * np.uint32(4)
    unpacked = ((u[..., None] >> shifts) & np.uint32(0xF)).astype(np.uint8)
    flat_pairs = unpacked.reshape(*u.shape[:-1], u.shape[-1] * PAIRS_PER_U32)
    return np.ascontiguousarray(flat_pairs[..., : int(n_pairs)])


def _unpack_codebook_f16x2_to_f64(codebook_f16x2: "np.ndarray") -> "np.ndarray":
    """Unpack `(..., 16)` uint32 packed `(f16(c0), f16(c1))` into `(..., 16, 2)` float64."""
    np = _get_numpy()
    u32 = _to_u32_np(codebook_f16x2)
    lo = (u32 & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = ((u32 >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    return np.stack([lo, hi], axis=-1)


def _quantize_x_as_dtype_f64(x: Any) -> "np.ndarray":
    """Convert `x` to float64 preserving its exact BF16/FP16/FP32 runtime precision."""
    np = _get_numpy()
    if _is_torch_tensor(x):
        torch = _get_torch()
        if x.dtype == torch.bfloat16:
            return x.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().astype(np.float64)
        if x.dtype == torch.float16:
            return x.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().astype(np.float64)
        return x.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    arr = np.asarray(x)
    if arr.dtype == np.float16:
        return np.ascontiguousarray(arr.astype(np.float32)).astype(np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


# =============================================================================
# Section 1: Dual-Silicon Tuning Profiles (`sm_120a` RTX 5090 & `sm_121a` DGX Spark)
# =============================================================================
@dataclass(frozen=True)
class MoECoalescerSiliconProfile:
    """Hardware-specific tuning knobs for RTX 5090 GDDR7 (`sm_120a`) & DGX Spark LPDDR5X (`sm_121a`)."""

    profile_name: str
    arch: str
    ptx_version: str
    memory_tech: str
    sm_count: int
    hbm_bandwidth_gb_s: float
    l2_cache_mb: float
    warps_per_cta_lut2: int
    warps_per_cta_fp8: int
    rows_per_warp: int
    token_tile_m: int
    max_grid_z: int
    min_tokens_to_coalesce: int
    prefer_f16x2_lut: bool
    prefer_lut2_over_fp8: bool
    enable_l2_resident_tile_reuse: bool
    max_registers_hint: int | None = None

    @property
    def block_x_lut2(self) -> int:
        return int(self.warps_per_cta_lut2) * 32

    @property
    def block_x_fp8(self) -> int:
        return int(self.warps_per_cta_fp8) * 32

    @property
    def rows_per_cta_lut2(self) -> int:
        return int(self.warps_per_cta_lut2) * int(self.rows_per_warp)

    @property
    def rows_per_cta_fp8(self) -> int:
        return int(self.warps_per_cta_fp8) * int(self.rows_per_warp)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "arch": self.arch,
            "ptx_version": self.ptx_version,
            "memory_tech": self.memory_tech,
            "sm_count": self.sm_count,
            "hbm_bandwidth_gb_s": self.hbm_bandwidth_gb_s,
            "l2_cache_mb": self.l2_cache_mb,
            "warps_per_cta_lut2": self.warps_per_cta_lut2,
            "warps_per_cta_fp8": self.warps_per_cta_fp8,
            "rows_per_warp": self.rows_per_warp,
            "rows_per_cta_lut2": self.rows_per_cta_lut2,
            "rows_per_cta_fp8": self.rows_per_cta_fp8,
            "block_x_lut2": self.block_x_lut2,
            "block_x_fp8": self.block_x_fp8,
            "token_tile_m": self.token_tile_m,
            "max_grid_z": self.max_grid_z,
            "min_tokens_to_coalesce": self.min_tokens_to_coalesce,
            "prefer_f16x2_lut": self.prefer_f16x2_lut,
            "prefer_lut2_over_fp8": self.prefer_lut2_over_fp8,
            "enable_l2_resident_tile_reuse": self.enable_l2_resident_tile_reuse,
            "max_registers_hint": self.max_registers_hint,
        }


def select_moe_coalescer_profile(
    arch: str | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> MoECoalescerSiliconProfile:
    """Select tuned launch geometry and memory policy for RTX 5090 (`sm_120a`) vs DGX Spark (`sm_121a`).

    - **RTX 5090 (`sm_120a`, 170 SMs, 1,792 GB/s GDDR7, 96 MB L2):**
      Uses `4` warps/CTA (`block=128`) for high CTA parallelism across 170 SMs so even small
      active-expert counts saturate the GPU, with `TILE_M=8` register broadcast and `f16x2` LUT.
    - **DGX Spark GB10 (`sm_121a`, 48 SMs, 273 GB/s LPDDR5X, 24 MB L2):**
      Uses `8` warps/CTA (`block=256`) to maximize warp-level latency hiding over higher-latency
      unified LPDDR5X, aggressively prefers `2.0625 bpw` LUT2 over FP8 (`3.88x` lower traffic),
      and activates coalescing at `M >= 2` to protect scarce LPDDR5X bandwidth.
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
    if eff_arch in (ARCH_DGX_SPARK, "sm_121"):
        return MoECoalescerSiliconProfile(
            profile_name="dgx_spark_sm121a_lpddr5x",
            arch=eff_arch,
            ptx_version=ptx_ver,
            memory_tech="LPDDR5X-Unified",
            sm_count=48,
            hbm_bandwidth_gb_s=273.0,
            l2_cache_mb=24.0,
            warps_per_cta_lut2=8,
            warps_per_cta_fp8=8,
            rows_per_warp=ROWS_PER_WARP,
            token_tile_m=TOKEN_TILE_M,
            max_grid_z=1,
            min_tokens_to_coalesce=2,
            prefer_f16x2_lut=True,
            prefer_lut2_over_fp8=True,
            enable_l2_resident_tile_reuse=True,
            max_registers_hint=None,
        )

    return MoECoalescerSiliconProfile(
        profile_name="rtx5090_sm120a_gddr7",
        arch=eff_arch,
        ptx_version=ptx_ver,
        memory_tech="GDDR7",
        sm_count=170,
        hbm_bandwidth_gb_s=1792.0,
        l2_cache_mb=96.0,
        warps_per_cta_lut2=8,
        warps_per_cta_fp8=8,
        rows_per_warp=ROWS_PER_WARP,
        token_tile_m=TOKEN_TILE_M,
        max_grid_z=4,
        min_tokens_to_coalesce=2,
        prefer_f16x2_lut=True,
        prefer_lut2_over_fp8=False,
        enable_l2_resident_tile_reuse=True,
        max_registers_hint=None,
    )


# =============================================================================
# Section 2: Fixed-Shape Zero-Sync Scratch Buffers & Plan/Benchmark Dataclasses
# =============================================================================
@dataclass
class CoalescedExpertPlan:
    """Zero-sync fixed-shape coalesced MoE dispatch plan (`CUDAGraph`-capture safe)."""

    unique_experts: Any      # [max_pairs] int32 (-1 for unused slots >= num_unique)
    expert_offsets: Any      # [max_pairs + 1] int32 (prefix sums; padded with total_valid)
    num_unique: Any          # [1] int32 GPU/CPU scalar
    sorted_token_idx: Any    # [max_pairs] int32 (-1 for unused slots >= total_valid)
    sorted_slot_idx: Any     # [max_pairs] int32 (-1 for unused slots >= total_valid)
    m_tokens: int
    top_k: int
    num_experts: int
    max_pairs: int
    max_unique_ctas: int
    is_cuda: bool = False
    cpu_num_unique: int | None = None
    cpu_total_valid: int | None = None

    @property
    def dedup_factor_cpu(self) -> float | None:
        """Exact deduplication factor `(total_valid / num_unique)` when known on CPU (0 GPU syncs)."""
        if self.cpu_num_unique is None or self.cpu_total_valid is None:
            return None
        if self.cpu_num_unique <= 0:
            return 1.0
        return float(self.cpu_total_valid) / float(self.cpu_num_unique)


@dataclass
class CoalescedMoEScratchBuffers:
    """Reusable fixed-shape GPU/CPU buffers for zero-allocation `CUDAGraph` coalesced MoE."""

    unique_experts: Any      # [max_pairs] int32
    expert_offsets: Any      # [max_pairs + 1] int32
    num_unique: Any          # [1] int32
    sorted_token_idx: Any    # [max_pairs] int32
    sorted_slot_idx: Any     # [max_pairs] int32
    gpu_telemetry: Any       # [4] int32 ([total_pairs, total_unique, launches, reserved])
    max_pairs: int
    out_f32: Any | None = None  # optional [max_tokens, d_out] float32 scratch for BF16/FP16 casts

    @property
    def vram_bytes(self) -> int:
        total = 0
        for t in (
            self.unique_experts,
            self.expert_offsets,
            self.num_unique,
            self.sorted_token_idx,
            self.sorted_slot_idx,
            self.gpu_telemetry,
            self.out_f32,
        ):
            if t is not None and _is_torch_tensor(t):
                total += int(t.numel()) * int(t.element_size())
        return total

    @classmethod
    def allocate(
        cls,
        *,
        max_pairs: int = MAX_PAIRS,
        device: Any = "cuda:0",
        out_f32_shape: tuple[int, ...] | None = None,
    ) -> "CoalescedMoEScratchBuffers":
        """Allocate fixed-shape zero-sync buffers (`~4.1 KB` for `max_pairs=256`)."""
        torch = _get_torch()
        mp = max(1, min(MAX_PAIRS, int(max_pairs)))
        dev = torch.device(device)
        out_buf = (
            torch.zeros(tuple(int(d) for d in out_f32_shape), dtype=torch.float32, device=dev)
            if out_f32_shape is not None
            else None
        )
        return cls(
            unique_experts=torch.empty((mp,), dtype=torch.int32, device=dev),
            expert_offsets=torch.empty((mp + 1,), dtype=torch.int32, device=dev),
            num_unique=torch.empty((1,), dtype=torch.int32, device=dev),
            sorted_token_idx=torch.empty((mp,), dtype=torch.int32, device=dev),
            sorted_slot_idx=torch.empty((mp,), dtype=torch.int32, device=dev),
            gpu_telemetry=torch.zeros((GPU_TELEMETRY_WORDS,), dtype=torch.int32, device=dev),
            max_pairs=mp,
            out_f32=out_buf,
        )


@dataclass(frozen=True)
class MoECoalescerBenchmarkResult:
    """Structured live RTX 5090 / Blackwell benchmark report for Wave 41C."""

    arch: str
    profile_name: str
    distribution: str
    m_tokens: int
    top_k: int
    num_experts: int
    shape: tuple[int, int]  # (d_out, d_in)
    num_unique: int
    total_pairs: int
    dedup_factor: float
    dram_bytes_saved_pct: float
    coalesce_us: float
    grouped_lut2_us: float
    naive_lut2_us: float
    speedup_lut2: float
    grouped_fp8_us: float | None
    naive_fp8_us: float | None
    speedup_fp8: float | None
    max_abs_err_lut2: float
    max_abs_err_fp8: float | None
    peak_vram_mb: float
    zero_spill_verified: bool
    coalesce_registers: int
    grouped_lut2_registers: int
    grouped_fp8_registers: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "profile_name": self.profile_name,
            "distribution": self.distribution,
            "m_tokens": self.m_tokens,
            "top_k": self.top_k,
            "num_experts": self.num_experts,
            "shape": list(self.shape),
            "num_unique": self.num_unique,
            "total_pairs": self.total_pairs,
            "dedup_factor": round(self.dedup_factor, 4),
            "dram_bytes_saved_pct": round(self.dram_bytes_saved_pct, 2),
            "coalesce_us": round(self.coalesce_us, 3),
            "grouped_lut2_us": round(self.grouped_lut2_us, 3),
            "naive_lut2_us": round(self.naive_lut2_us, 3),
            "speedup_lut2": round(self.speedup_lut2, 3),
            "grouped_fp8_us": round(self.grouped_fp8_us, 3) if self.grouped_fp8_us is not None else None,
            "naive_fp8_us": round(self.naive_fp8_us, 3) if self.naive_fp8_us is not None else None,
            "speedup_fp8": round(self.speedup_fp8, 3) if self.speedup_fp8 is not None else None,
            "max_abs_err_lut2": float(self.max_abs_err_lut2),
            "max_abs_err_fp8": float(self.max_abs_err_fp8) if self.max_abs_err_fp8 is not None else None,
            "peak_vram_mb": round(self.peak_vram_mb, 3),
            "zero_spill_verified": self.zero_spill_verified,
            "coalesce_registers": self.coalesce_registers,
            "grouped_lut2_registers": self.grouped_lut2_registers,
            "grouped_fp8_registers": self.grouped_fp8_registers,
        }


def compute_dedup_savings(
    total_pairs: int,
    num_unique: int,
    *,
    weight_bytes_per_expert: int = 0,
) -> dict[str, Any]:
    """Compute exact deduplication ratio and GDDR7/LPDDR5X weight-traffic savings."""
    pairs = max(0, int(total_pairs))
    uniq = max(0, int(num_unique))
    if pairs == 0 or uniq == 0:
        return {
            "total_pairs": pairs,
            "num_unique": uniq,
            "dedup_factor": 1.0,
            "dram_bytes_saved_pct": 0.0,
            "naive_dram_bytes": 0,
            "coalesced_dram_bytes": 0,
            "dram_bytes_saved": 0,
        }
    dedup = float(pairs) / float(uniq)
    saved_pct = max(0.0, (1.0 - (float(uniq) / float(pairs))) * 100.0)
    w_b = max(0, int(weight_bytes_per_expert))
    naive_b = pairs * w_b
    coal_b = uniq * w_b
    return {
        "total_pairs": pairs,
        "num_unique": uniq,
        "dedup_factor": dedup,
        "dram_bytes_saved_pct": saved_pct,
        "naive_dram_bytes": naive_b,
        "coalesced_dram_bytes": coal_b,
        "dram_bytes_saved": max(0, naive_b - coal_b),
    }


def generate_speculative_tree_routing(
    m_tokens: int,
    top_k: int = 8,
    num_experts: int = 256,
    *,
    distribution: str = "zipf_tree",
    zipf_alpha: float = 1.35,
    tree_coherence: float = 0.72,
    seed: int = 42,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Generate realistic speculative-tree MoE routing `(topk_ids[M, K], topk_weights[M, K])`.

    Distributions:
      - `zipf_tree`: Zipf power-law popularity + parent-child speculative tree coherence
        (models Qwen4 tree verification where sibling/child draft tokens share 60%-80% of experts!).
      - `zipf`: Pure Zipfian popularity across `E` experts without duplicate experts per token.
      - `all_single`: Edge case where every token hits the exact same `top_k` experts (or 1 expert
        when `distribution == "single_expert"`).
      - `single_expert`: Extreme edge case where EVERY `(m, k)` pair routes to expert `0`.
      - `all_disjoint`: Edge case where every `(m, k)` pair hits a distinct expert (`num_unique == min(E, M*K)`).
      - `uniform`: Uniform random distinct top-k experts per token.
    """
    np = _get_numpy()
    m = int(m_tokens)
    k = int(top_k)
    e = int(num_experts)
    if m < 1 or m > MAX_TOKENS:
        raise ValueError(f"m_tokens must be in [1, {MAX_TOKENS}], got {m}")
    if k < 1 or k > MAX_TOP_K:
        raise ValueError(f"top_k must be in [1, {MAX_TOP_K}], got {k}")
    if e < 1 or e > MAX_EXPERTS:
        raise ValueError(f"num_experts must be in [1, {MAX_EXPERTS}], got {e}")

    rng = np.random.default_rng(int(seed))
    dist = str(distribution).strip().lower()
    ids = np.zeros((m, k), dtype=np.int32)

    if dist == "single_expert":
        ids.fill(0)
    elif dist == "all_single":
        base = np.arange(k, dtype=np.int32) % e
        ids[:] = base[None, :]
    elif dist == "all_disjoint":
        total = m * k
        if total <= e:
            perm = rng.permutation(e)[:total].astype(np.int32)
        else:
            perm = (np.arange(total, dtype=np.int32) % e)
        ids = perm.reshape(m, k)
    elif dist == "uniform":
        for i in range(m):
            if k <= e:
                ids[i] = rng.choice(e, size=k, replace=False).astype(np.int32)
            else:
                ids[i] = rng.integers(0, e, size=k, dtype=np.int32)
    elif dist in ("zipf", "zipf_tree"):
        ranks = np.arange(1, e + 1, dtype=np.float64)
        probs = 1.0 / (ranks ** float(zipf_alpha))
        probs /= float(np.sum(probs))
        # Permute expert IDs so hot experts aren't just 0..7
        expert_perm = rng.permutation(e).astype(np.int32)

        def _sample_distinct() -> "np.ndarray":
            if k <= e:
                picks = rng.choice(e, size=k, replace=False, p=probs)
                return expert_perm[picks]
            picks = rng.choice(e, size=k, replace=True, p=probs)
            return expert_perm[picks]

        ids[0] = _sample_distinct()
        for i in range(1, m):
            if dist == "zipf" or tree_coherence <= 0.0:
                ids[i] = _sample_distinct()
            else:
                # Speculative tree child inherits subset of parent/root experts + Zipf mutations
                parent = ids[max(0, (i - 1) // 2)]
                cand = list(int(x) for x in parent if rng.random() < float(tree_coherence))
                seen = set(cand)
                fresh = _sample_distinct()
                for x in fresh:
                    xi = int(x)
                    if xi not in seen or len(seen) >= e:
                        cand.append(xi)
                        seen.add(xi)
                    if len(cand) >= k:
                        break
                while len(cand) < k:
                    xi = int(expert_perm[int(rng.choice(e, p=probs))])
                    if xi not in seen or len(seen) >= e:
                        cand.append(xi)
                        seen.add(xi)
                ids[i] = np.asarray(cand[:k], dtype=np.int32)
    else:
        raise ValueError(
            f"Unsupported distribution {distribution!r}; expected one of "
            "'zipf_tree', 'zipf', 'single_expert', 'all_single', 'all_disjoint', 'uniform'"
        )

    logits = rng.standard_normal((m, k)).astype(np.float64) * 0.75
    logits -= np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits)
    weights = (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)
    return np.ascontiguousarray(ids), np.ascontiguousarray(weights)


# =============================================================================
# Section 3: Native Blackwell PTX 8.7 / 8.8 Emitters (0 B Spill, sm_120a + sm_121a)
# =============================================================================
def emit_moe_radix_coalesce_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit zero-spill PTX for `hlx_moe_radix_coalesce_u32` (1 CTA, `block=256`, `9,288 B` SMEM).

    Deterministic atomic-free radix histogram + 2-level warp-shuffle exclusive prefix scan:
      - Supports `E <= 256`, `M <= 32`, `K <= 8`, `P = M * K <= 256` pairs.
      - Optional `p_slot_lut` remaps logical expert IDs to Wave 38C tier-local pool indices (`< 0` skipped).
      - Optional `p_gpu_telemetry` atomically updates `[total_pairs, total_unique, launches]` on-GPU
        with zero host syncs so `/health` telemetry stays exact across `CUDAGraph` replays.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 41C Kernel 1: Zero-Sync 1-CTA SMEM Radix Expert Coalescer (0 B lmem spill)",
        f".visible .entry {COALESCE_KERNEL_NAME}(",
        "    .param .u64 p_topk_ids,",
        "    .param .u64 p_slot_lut,",
        "    .param .u64 p_unique_experts,",
        "    .param .u64 p_expert_offsets,",
        "    .param .u64 p_num_unique,",
        "    .param .u64 p_sorted_token_idx,",
        "    .param .u64 p_sorted_slot_idx,",
        "    .param .u64 p_gpu_telemetry,",
        "    .param .u64 p_zero_out_f32,",
        "    .param .u32 p_zero_out_elems,",
        "    .param .u32 p_m,",
        "    .param .u32 p_k,",
        "    .param .u32 p_e,",
        "    .param .u32 p_slot_e_limit",
        ")",
        "{",
        "    .shared .align 4 .u32 s_whist[2048];",
        "    .shared .align 4 .u32 s_off[256];",
        "    .shared .align 4 .u32 s_wsum[8];",
        "    .shared .align 4 .u32 s_wusum[8];",
        "    .shared .align 4 .u32 s_totals[2];",
        "",
        "    .reg .pred %p<10>;",
        "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_m, %r_k, %r_e, %r_elim, %r_p, %r_znum, %r_zf4;",
        "    .reg .b32 %r_raw, %r_eid, %r_match, %r_lt, %r_prev, %r_irank, %r_wcnt;",
        "    .reg .b32 %r_pref, %r_c, %r_mycnt, %r_mypres, %r_v, %r_u, %r_vex, %r_uex;",
        "    .reg .b32 %r_peer, %r_ws, %r_wus, %r_ws0, %r_wus0, %r_woff, %r_wuoff;",
        "    .reg .b32 %r_offex, %r_totv, %r_totu, %r_dst, %r_tok, %r_slot, %r_t0, %r_t1;",
        "    .reg .b64 %rd_ids, %rd_lut, %rd_uniq, %rd_offs, %rd_nuniq, %rd_st, %rd_ss, %rd_tel, %rd_zout;",
        "    .reg .b64 %rd_s0, %rd_s1, %rd_t0, %rd_t1;",
        "    .reg .f32 %fz;",
        "",
        "    ld.param.u64 %rd_ids, [p_topk_ids];",
        "    ld.param.u64 %rd_lut, [p_slot_lut];",
        "    ld.param.u64 %rd_uniq, [p_unique_experts];",
        "    ld.param.u64 %rd_offs, [p_expert_offsets];",
        "    ld.param.u64 %rd_nuniq, [p_num_unique];",
        "    ld.param.u64 %rd_st, [p_sorted_token_idx];",
        "    ld.param.u64 %rd_ss, [p_sorted_slot_idx];",
        "    ld.param.u64 %rd_tel, [p_gpu_telemetry];",
        "    ld.param.u64 %rd_zout, [p_zero_out_f32];",
        "    ld.param.u32 %r_znum, [p_zero_out_elems];",
        "    ld.param.u32 %r_m, [p_m];",
        "    ld.param.u32 %r_k, [p_k];",
        "    ld.param.u32 %r_e, [p_e];",
        "    ld.param.u32 %r_elim, [p_slot_e_limit];",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mul.lo.u32 %r_p, %r_m, %r_k;",
        "",
        "    // 1. Zero 8 x 256 warp histogram in shared memory (coalesced, 0 bank conflicts)",
        "    mov.u64 %rd_s1, s_whist;",
        "    mul.wide.u32 %rd_t0, %r_tid, 4;",
        "    add.u64 %rd_s0, %rd_s1, %rd_t0;",
    ]
    for w_idx in range(8):
        lines.append(f"    st.shared.u32 [%rd_s0 + {w_idx * 1024}], 0;")

    lines.extend(
        [
            "    bar.sync 0;",
            "",
            "    // 2. Load topk_ids[tid] and apply optional Wave 38C tier slot_lut",
            "    mov.u32 %r_eid, 0xffffffff;",
            "    setp.lt.u32 %p0, %r_tid, %r_p;",
            "    setp.ne.u32 %p1, 0, 0;",  # %p1 = p_valid = False
            "    @!%p0 bra L_LOAD_DONE;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    add.u64 %rd_t0, %rd_ids, %rd_t0;",
            "    ld.global.s32 %r_raw, [%rd_t0];",
            "    setp.lt.s32 %p2, %r_raw, 0;",
            "    @%p2 bra L_LOAD_DONE;",
            "    setp.ge.u32 %p2, %r_raw, %r_e;",
            "    @%p2 bra L_LOAD_DONE;",
            "    setp.ne.u64 %p3, %rd_lut, 0;",
            "    @!%p3 bra L_CHECK_ELIM;",
            "    mul.wide.u32 %rd_t0, %r_raw, 4;",
            "    add.u64 %rd_t0, %rd_lut, %rd_t0;",
            "    ld.global.s32 %r_raw, [%rd_t0];",
            "    setp.lt.s32 %p2, %r_raw, 0;",
            "    @%p2 bra L_LOAD_DONE;",
            "L_CHECK_ELIM:",
            "    setp.ge.u32 %p2, %r_raw, %r_elim;",
            "    @%p2 bra L_LOAD_DONE;",
            "    setp.ge.u32 %p2, %r_raw, 256;",
            "    @%p2 bra L_LOAD_DONE;",
            "    mov.u32 %r_eid, %r_raw;",
            "    setp.eq.u32 %p1, 0, 0;",  # %p1 = p_valid = True
            "L_LOAD_DONE:",
            "",
            "    // 3. Atomic-free warp match + deterministic intra-warp rank (`match.any.sync.b32`)",
            "    match.any.sync.b32 %r_match, %r_eid, 0xffffffff;",
            "    mov.u32 %r_lt, %lanemask_lt;",
            "    and.b32 %r_prev, %r_match, %r_lt;",
            "    popc.b32 %r_irank, %r_prev;",
            "    popc.b32 %r_wcnt, %r_match;",
            "    setp.eq.u32 %p2, %r_irank, 0;",
            "    and.pred %p2, %p2, %p1;",
            "    @!%p2 bra L_AFTER_WHIST;",
            "    shl.b32 %r_t0, %r_warp, 8;",
            "    add.u32 %r_t0, %r_t0, %r_eid;",
            "    mul.wide.u32 %rd_t0, %r_t0, 4;",
            "    add.u64 %rd_s0, %rd_s1, %rd_t0;",
            "    st.shared.u32 [%rd_s0], %r_wcnt;",
            "L_AFTER_WHIST:",
            "    bar.sync 0;",
            "",
            "    // 4. Per-expert scan across 8 warps (thread tid owns expert bin e = tid)",
            "    mov.u32 %r_pref, 0;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    add.u64 %rd_s0, %rd_s1, %rd_t0;",
        ]
    )
    for w_idx in range(8):
        off_b = w_idx * 1024
        lines.extend(
            [
                f"    ld.shared.u32 %r_c, [%rd_s0 + {off_b}];",
                f"    st.shared.u32 [%rd_s0 + {off_b}], %r_pref;",
                "    add.u32 %r_pref, %r_pref, %r_c;",
            ]
        )

    lines.extend(
        [
            "    mov.u32 %r_mycnt, %r_pref;",
            "    setp.gt.u32 %p4, %r_mycnt, 0;",
            "    selp.u32 %r_mypres, 1, 0, %p4;",
            "",
            "    // 5. 2-level warp-shuffle exclusive prefix sum over counts & unique-presence flags",
            "    mov.u32 %r_v, %r_mycnt;",
            "    mov.u32 %r_u, %r_mypres;",
        ]
    )
    for step in (1, 2, 4, 8, 16):
        lines.extend(
            [
                f"    shfl.sync.up.b32 %r_peer, %r_v, {step}, 0x0, 0xffffffff;",
                f"    setp.ge.u32 %p5, %r_lane, {step};",
                "    @%p5 add.u32 %r_v, %r_v, %r_peer;",
                f"    shfl.sync.up.b32 %r_peer, %r_u, {step}, 0x0, 0xffffffff;",
                "    @%p5 add.u32 %r_u, %r_u, %r_peer;",
            ]
        )

    lines.extend(
        [
            "    sub.u32 %r_vex, %r_v, %r_mycnt;",
            "    sub.u32 %r_uex, %r_u, %r_mypres;",
            "    setp.eq.u32 %p5, %r_lane, 31;",
            "    @!%p5 bra L_AFTER_WSUM_ST;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    mov.u64 %rd_s0, s_wsum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    st.shared.u32 [%rd_s0], %r_v;",
            "    mov.u64 %rd_s0, s_wusum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    st.shared.u32 [%rd_s0], %r_u;",
            "L_AFTER_WSUM_ST:",
            "    bar.sync 0;",
            "",
            "    // Warp 0 scans the 8 warp totals in 3 shfl steps",
            "    setp.eq.u32 %p5, %r_warp, 0;",
            "    @!%p5 bra L_AFTER_W0_SCAN;",
            "    mov.u32 %r_ws, 0;",
            "    mov.u32 %r_wus, 0;",
            "    setp.lt.u32 %p6, %r_lane, 8;",
            "    @!%p6 bra L_W0_DO_SCAN;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    mov.u64 %rd_s0, s_wsum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    ld.shared.u32 %r_ws, [%rd_s0];",
            "    mov.u64 %rd_s0, s_wusum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    ld.shared.u32 %r_wus, [%rd_s0];",
            "L_W0_DO_SCAN:",
            "    mov.u32 %r_ws0, %r_ws;",
            "    mov.u32 %r_wus0, %r_wus;",
        ]
    )
    for step in (1, 2, 4):
        lines.extend(
            [
                f"    shfl.sync.up.b32 %r_peer, %r_ws, {step}, 0x0, 0xffffffff;",
                f"    setp.ge.u32 %p7, %r_lane, {step};",
                "    @%p7 add.u32 %r_ws, %r_ws, %r_peer;",
                f"    shfl.sync.up.b32 %r_peer, %r_wus, {step}, 0x0, 0xffffffff;",
                "    @%p7 add.u32 %r_wus, %r_wus, %r_peer;",
            ]
        )

    lines.extend(
        [
            "    @!%p6 bra L_AFTER_W0_SCAN;",
            "    sub.u32 %r_t0, %r_ws, %r_ws0;",
            "    sub.u32 %r_t1, %r_wus, %r_wus0;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    mov.u64 %rd_s0, s_wsum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    st.shared.u32 [%rd_s0], %r_t0;",
            "    mov.u64 %rd_s0, s_wusum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    st.shared.u32 [%rd_s0], %r_t1;",
            "    setp.eq.u32 %p7, %r_lane, 7;",
            "    @!%p7 bra L_AFTER_W0_SCAN;",
            "    mov.u64 %rd_s0, s_totals;",
            "    st.shared.u32 [%rd_s0 + 0], %r_ws;",
            "    st.shared.u32 [%rd_s0 + 4], %r_wus;",
            "L_AFTER_W0_SCAN:",
            "    bar.sync 0;",
            "",
            "    // 6. Write compact unique_experts[u_idx] and expert_offsets[u_idx] + SMEM s_off[e]",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    mov.u64 %rd_s0, s_wsum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    ld.shared.u32 %r_woff, [%rd_s0];",
            "    mov.u64 %rd_s0, s_wusum;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    ld.shared.u32 %r_wuoff, [%rd_s0];",
            "    add.u32 %r_offex, %r_vex, %r_woff;",
            "    add.u32 %r_t0, %r_uex, %r_wuoff;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    mov.u64 %rd_s0, s_off;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    st.shared.u32 [%rd_s0], %r_offex;",
            "    @!%p4 bra L_AFTER_UNIQ_ST;",
            "    mul.wide.u32 %rd_t0, %r_t0, 4;",
            "    add.u64 %rd_t1, %rd_uniq, %rd_t0;",
            "    st.global.s32 [%rd_t1], %r_tid;",
            "    add.u64 %rd_t1, %rd_offs, %rd_t0;",
            "    st.global.s32 [%rd_t1], %r_offex;",
            "L_AFTER_UNIQ_ST:",
            "    bar.sync 0;",
            "",
            "    // 7. Write totals, fixed-shape sentinel padding, GPU telemetry, and deterministic scatter",
            "    mov.u64 %rd_s0, s_totals;",
            "    ld.shared.u32 %r_totv, [%rd_s0 + 0];",
            "    ld.shared.u32 %r_totu, [%rd_s0 + 4];",
            "",
            "    setp.eq.u32 %p5, %r_tid, 0;",
            "    @!%p5 bra L_AFTER_T0_META;",
            "    st.global.s32 [%rd_nuniq], %r_totu;",
            "    mul.wide.u32 %rd_t0, %r_totu, 4;",
            "    add.u64 %rd_t0, %rd_offs, %rd_t0;",
            "    st.global.s32 [%rd_t0], %r_totv;",
            "    setp.ne.u64 %p6, %rd_tel, 0;",
            "    @!%p6 bra L_AFTER_T0_META;",
            "    atom.global.add.u32 %r_t0, [%rd_tel + 0], %r_totv;",
            "    atom.global.add.u32 %r_t0, [%rd_tel + 4], %r_totu;",
            "    atom.global.add.u32 %r_t0, [%rd_tel + 8], 1;",
            "L_AFTER_T0_META:",
            "",
            "    @!%p0 bra L_ZERO_OUT;",
            "    // Pad unused unique_experts[tid] = -1 and expert_offsets[tid+1] = tot_valid",
            "    setp.ge.u32 %p5, %r_tid, %r_totu;",
            "    @!%p5 bra L_CHECK_PAD_PAIR;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    add.u64 %rd_t1, %rd_uniq, %rd_t0;",
            "    st.global.s32 [%rd_t1], -1;",
            "    add.u64 %rd_t1, %rd_offs, %rd_t0;",
            "    st.global.s32 [%rd_t1 + 4], %r_totv;",
            "L_CHECK_PAD_PAIR:",
            "    setp.ge.u32 %p5, %r_tid, %r_totv;",
            "    @!%p5 bra L_DO_SCATTER;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    add.u64 %rd_t1, %rd_st, %rd_t0;",
            "    st.global.s32 [%rd_t1], -1;",
            "    add.u64 %rd_t1, %rd_ss, %rd_t0;",
            "    st.global.s32 [%rd_t1], -1;",
            "L_DO_SCATTER:",
            "    @!%p1 bra L_ZERO_OUT;",
            "    mul.wide.u32 %rd_t0, %r_eid, 4;",
            "    mov.u64 %rd_s0, s_off;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    ld.shared.u32 %r_t0, [%rd_s0];",
            "    shl.b32 %r_t1, %r_warp, 8;",
            "    add.u32 %r_t1, %r_t1, %r_eid;",
            "    mul.wide.u32 %rd_t0, %r_t1, 4;",
            "    add.u64 %rd_s0, %rd_s1, %rd_t0;",
            "    ld.shared.u32 %r_t1, [%rd_s0];",
            "    add.u32 %r_dst, %r_t0, %r_t1;",
            "    add.u32 %r_dst, %r_dst, %r_irank;",
            "    div.u32 %r_tok, %r_tid, %r_k;",
            "    rem.u32 %r_slot, %r_tid, %r_k;",
            "    mul.wide.u32 %rd_t0, %r_dst, 4;",
            "    add.u64 %rd_t1, %rd_st, %rd_t0;",
            "    st.global.s32 [%rd_t1], %r_tok;",
            "    add.u64 %rd_t1, %rd_ss, %rd_t0;",
            "    st.global.s32 [%rd_t1], %r_slot;",
            "L_ZERO_OUT:",
            "    // Optional fused output zeroing (eliminates extra PyTorch zero_() launch!)",
            "    setp.eq.u64 %p5, %rd_zout, 0;",
            "    @%p5 bra L_EXIT;",
            "    setp.eq.u32 %p5, %r_znum, 0;",
            "    @%p5 bra L_EXIT;",
            f"    mov.f32 %fz, {_f32_hex(0.0)};",
            "    shr.u32 %r_zf4, %r_znum, 2;",
            "    mov.u32 %r_t0, %r_tid;",
            "L_Z4_LOOP:",
            "    setp.ge.u32 %p5, %r_t0, %r_zf4;",
            "    @%p5 bra L_Z1_TAIL;",
            "    mul.wide.u32 %rd_t0, %r_t0, 16;",
            "    add.u64 %rd_t1, %rd_zout, %rd_t0;",
            "    st.global.v4.f32 [%rd_t1], {%fz, %fz, %fz, %fz};",
            "    add.u32 %r_t0, %r_t0, 256;",
            "    bra L_Z4_LOOP;",
            "L_Z1_TAIL:",
            "    shl.b32 %r_t1, %r_zf4, 2;",
            "    add.u32 %r_t0, %r_t1, %r_tid;",
            "    setp.ge.u32 %p5, %r_t0, %r_znum;",
            "    @%p5 bra L_EXIT;",
            "    mul.wide.u32 %rd_t0, %r_t0, 4;",
            "    add.u64 %rd_t1, %rd_zout, %rd_t0;",
            "    st.global.f32 [%rd_t1], %fz;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _emit_load_sx_tile(
    lbl: str,
    *,
    q_bits: int,
    tok_shift: int,
    is_k128: bool = False,
) -> list[str]:
    """Cooperatively load `t_cnt * (32 << (q_bits - 5))` `float4`s of `X` into conflict-free SMEM `s_x`.

    - `q_bits = 7` (`K_TILE = 512`, `128` float4s/token): stores into `s_x[(tok << 11) + (c << 9) + (l << 4)]`
      (`16,384 B` exact, hardware-optimal 4-wavefront SMEM write & read!).
    - `q_bits = 5` (`K_TILE = 128`, `32` float4s/token): stores into `s_x[(tok << 9) + (l << 4)]`
      (`4,096 B` exact, 100% coalesced!).
    Converts BF16 / FP16 activations to FP32 ONCE per CTA so all warps execute pure FP32 FMAs!
    """
    q_mask = (1 << q_bits) - 1
    lines: list[str] = [
        f"    shl.b32 %r_t0, %r_tcnt, {q_bits};",  # total float4s = t_cnt << q_bits
        "    mov.u32 %r_wi, %r_tid;",
        f"{lbl}_LOOP:",
        "    setp.ge.u32 %p0, %r_wi, %r_t0;",
        f"    @%p0 bra {lbl}_DONE;",
        f"    shr.u32 %r_t1, %r_wi, {q_bits};",  # tok_local (0..t_cnt-1)
        f"    and.b32 %r_t2, %r_wi, {q_mask};",  # q (0..127 or 0..31)
        "    // Resolve global row offset of token (t_base + tok_local) from SMEM s_tok / s_slot",
        "    add.u32 %r_t3, %r_tbase, %r_t1;",
        "    mul.wide.u32 %rd_t0, %r_t3, 4;",
        "    mov.u64 %rd_s0, s_tok;",
        "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
        "    ld.shared.u32 %r_ci, [%rd_s0];",
        f"    @!%p9 bra {lbl}_TOK_ROW;",
        "    mov.u64 %rd_s0, s_slot;",
        "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
        "    ld.shared.u32 %r_g, [%rd_s0];",
        "    mad.lo.u32 %r_ci, %r_ci, %r_kslots, %r_g;",
        f"{lbl}_TOK_ROW:",
        "    mul.wide.u32 %rd_off, %r_ci, %r_din;",
        "    shl.b32 %r_sub, %r_t2, 2;",
        "    add.u32 %r_sub, %r_kcur, %r_sub;",
        "    cvt.u64.u32 %rd_t1, %r_sub;",
        "    add.u64 %rd_off, %rd_off, %rd_t1;",
        "    @%p4 shl.b64 %rd_off, %rd_off, 1;",
        "    @!%p4 shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_xcur, %rd_x, %rd_off;",
        f"    @%p4 bra {lbl}_16B;",
        "    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xcur];",
        f"    bra {lbl}_STORE;",
        f"{lbl}_16B:",
        "    ld.global.v2.u32 {%r_xb0, %r_xb1}, [%rd_xcur];",
        f"    @%p3 bra {lbl}_F16;",
        "    shl.b32 %r_ci, %r_xb0, 16;",
        "    and.b32 %r_g, %r_xb0, 0xffff0000;",
        "    mov.b32 %fx0, %r_ci;",
        "    mov.b32 %fx1, %r_g;",
        "    shl.b32 %r_ci, %r_xb1, 16;",
        "    and.b32 %r_g, %r_xb1, 0xffff0000;",
        "    mov.b32 %fx2, %r_ci;",
        "    mov.b32 %fx3, %r_g;",
        f"    bra {lbl}_STORE;",
        f"{lbl}_F16:",
        "    mov.b32 {%h0, %h1}, %r_xb0;",
        "    cvt.f32.f16 %fx0, %h0;",
        "    cvt.f32.f16 %fx1, %h1;",
        "    mov.b32 {%h0, %h1}, %r_xb1;",
        "    cvt.f32.f16 %fx2, %h0;",
        "    cvt.f32.f16 %fx3, %h1;",
        f"{lbl}_STORE:",
    ]
    if is_k128:
        lines.extend(
            [
                f"    shl.b32 %r_t1, %r_t1, {tok_shift};",
                "    shl.b32 %r_t2, %r_t2, 4;",
                "    add.u32 %r_t1, %r_t1, %r_t2;",
            ]
        )
    else:
        lines.extend(
            [
                f"    shl.b32 %r_t1, %r_t1, {tok_shift};",
                "    and.b32 %r_ci, %r_t2, 3;",
                "    shl.b32 %r_ci, %r_ci, 9;",
                "    shr.u32 %r_t2, %r_t2, 2;",
                "    shl.b32 %r_t2, %r_t2, 4;",
                "    add.u32 %r_t1, %r_t1, %r_ci;",
                "    add.u32 %r_t1, %r_t1, %r_t2;",
            ]
        )
    lines.extend(
        [
            "    cvt.u64.u32 %rd_t0, %r_t1;",
            "    mov.u64 %rd_s0, s_x;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    st.shared.v4.f32 [%rd_s0], {%fx0, %fx1, %fx2, %fx3};",
            "    add.u32 %r_wi, %r_wi, %r_ntid;",
            f"    bra {lbl}_LOOP;",
            f"{lbl}_DONE:",
            "    bar.sync 0;",
        ]
    )
    return lines


def _emit_smem_fma_tokens(
    lbl: str,
    *,
    acc_prefix: str = "%fa0_",
    tok_stride_bytes: int,
    base_off_bytes: int = 0,
) -> list[str]:
    """Emit 5-instruction-per-token zero-branch SMEM `v4.f32` load + 4 FMAs directly into `%fa`."""
    lines: list[str] = []
    for j in range(TOKEN_TILE_M):
        if j > 0:
            lines.append(f"    @!%p_t{j} bra {lbl}_DONE;")
        off = int(base_off_bytes) + j * int(tok_stride_bytes)
        lines.extend(
            [
                f"    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_s_x + {off}];",
                f"    fma.rn.f32 {acc_prefix}{j}, %fw0, %fx0, {acc_prefix}{j};",
                f"    fma.rn.f32 {acc_prefix}{j}, %fw1, %fx1, {acc_prefix}{j};",
                f"    fma.rn.f32 {acc_prefix}{j}, %fw2, %fx2, {acc_prefix}{j};",
                f"    fma.rn.f32 {acc_prefix}{j}, %fw3, %fx3, {acc_prefix}{j};",
            ]
        )
    lines.append(f"{lbl}_DONE:")
    return lines


def _emit_decode_lut4_weights(
    rw_reg: str,
    lbl: str,
    *,
    bit_off: int = 0,
    p_lut_f16x2: str = "%p8",
) -> list[str]:
    """Decode 8 bits at `bit_off` (2 pair indices -> 4 weights) via warp `shfl.sync.idx.b32`."""
    b0 = int(bit_off)
    b1 = b0 + 4
    ext0 = f"    and.b32 %r_i0, {rw_reg}, 15;" if b0 == 0 else f"    bfe.u32 %r_i0, {rw_reg}, {b0}, 4;"
    return [
        ext0,
        f"    bfe.u32 %r_i1, {rw_reg}, {b1}, 4;",
        f"    @{p_lut_f16x2} bra {lbl}_F16;",
        "    shfl.sync.idx.b32 %r_sh0, %r_c0, %r_i0, 0x1f, 0xffffffff;",
        "    shfl.sync.idx.b32 %r_sh1, %r_c1, %r_i0, 0x1f, 0xffffffff;",
        "    shfl.sync.idx.b32 %r_sh2, %r_c0, %r_i1, 0x1f, 0xffffffff;",
        "    shfl.sync.idx.b32 %r_sh3, %r_c1, %r_i1, 0x1f, 0xffffffff;",
        "    mov.b32 %fw0, %r_sh0;",
        "    mov.b32 %fw1, %r_sh1;",
        "    mov.b32 %fw2, %r_sh2;",
        "    mov.b32 %fw3, %r_sh3;",
        f"    bra {lbl}_DONE;",
        f"{lbl}_F16:",
        "    shfl.sync.idx.b32 %r_sh0, %r_c01, %r_i0, 0x1f, 0xffffffff;",
        "    shfl.sync.idx.b32 %r_sh1, %r_c01, %r_i1, 0x1f, 0xffffffff;",
        "    mov.b32 {%h0, %h1}, %r_sh0;",
        "    cvt.f32.f16 %fw0, %h0;",
        "    cvt.f32.f16 %fw1, %h1;",
        "    mov.b32 {%h0, %h1}, %r_sh1;",
        "    cvt.f32.f16 %fw2, %h0;",
        "    cvt.f32.f16 %fw3, %h1;",
        f"{lbl}_DONE:",
    ]


def _emit_load_group_scale(
    rd_scrow: str,
    r_g: str,
    p_scale_f16: str,
    f_out: str,
    lbl: str,
) -> list[str]:
    """Load `scales[e, row, g]` as FP32 (from FP16 when `p_scale_f16`, else FP32)."""
    return [
        f"    @{p_scale_f16} bra {lbl}_F16;",
        f"    mul.wide.u32 %rd_t0, {r_g}, 4;",
        f"    add.u64 %rd_t0, {rd_scrow}, %rd_t0;",
        f"    ld.global.f32 {f_out}, [%rd_t0];",
        f"    bra {lbl}_OK;",
        f"{lbl}_F16:",
        f"    mul.wide.u32 %rd_t0, {r_g}, 2;",
        f"    add.u64 %rd_t0, {rd_scrow}, %rd_t0;",
        "    ld.global.u16 %h4, [%rd_t0];",
        f"    cvt.f32.f16 {f_out}, %h4;",
        f"{lbl}_OK:",
    ]


def _emit_apply_block_scale_to_tokens(
    lbl: str,
    *,
    acc_prefix: str = "%fa0_",
    p_per_row: str = "%p6",
) -> list[str]:
    """Fold `%fb0..%fb{t_cnt-1}` into `{acc_prefix}0..{acc_prefix}{t_cnt-1}` using `%f_sc`."""
    lines: list[str] = [
        f"    @{p_per_row} bra {lbl}_UNSCALED;",
    ]
    for j in range(TOKEN_TILE_M):
        if j > 0:
            lines.append(f"    @!%p_t{j} bra {lbl}_DONE;")
        lines.append(f"    fma.rn.f32 {acc_prefix}{j}, %fb{j}, %f_sc, {acc_prefix}{j};")
    lines.append(f"    bra {lbl}_DONE;")
    lines.append(f"{lbl}_UNSCALED:")
    for j in range(TOKEN_TILE_M):
        if j > 0:
            lines.append(f"    @!%p_t{j} bra {lbl}_DONE;")
        lines.append(f"    add.f32 {acc_prefix}{j}, {acc_prefix}{j}, %fb{j};")
    lines.append(f"{lbl}_DONE:")
    return lines


def _emit_tile_epilogue_scatter_row(lbl: str, *, r_idx: int) -> list[str]:
    """Emit warp-shuffle reduction, bias/weight, and scatter-add/store for local row `r_idx`."""
    acc = f"%fa{r_idx}_"
    lines: list[str] = [
        f"    @!%p_r{r_idx} bra {lbl}_EP_DONE;",
        f"    @!%p6 bra {lbl}_REDUCE;",
    ]
    if r_idx == 0:
        lines.append("    mov.u64 %rd_t1, %rd_scrow;")
    else:
        lines.append(f"    mul.lo.u64 %rd_t1, %rd_scstr, {r_idx};")
        lines.append("    add.u64 %rd_t1, %rd_scrow, %rd_t1;")
    lines.extend(_emit_load_group_scale("%rd_t1", "0", "%p2", "%f_sc", f"{lbl}_ROWSC"))
    for j in range(TOKEN_TILE_M):
        if j > 0:
            lines.append(f"    @!%p_t{j} bra {lbl}_REDUCE;")
        lines.append(f"    mul.f32 {acc}{j}, {acc}{j}, %f_sc;")

    lines.append(f"{lbl}_REDUCE:")
    for j in range(TOKEN_TILE_M):
        if j > 0:
            lines.append(f"    @!%p_t{j} bra {lbl}_RED_DONE;")
        for offset in (16, 8, 4, 2, 1):
            lines.extend(
                [
                    f"    mov.b32 %r_t0, {acc}{j};",
                    f"    shfl.sync.bfly.b32 %r_t1, %r_t0, {offset}, 0x1f, 0xffffffff;",
                    "    mov.b32 %f_peer, %r_t1;",
                    f"    add.f32 {acc}{j}, {acc}{j}, %f_peer;",
                ]
            )
    lines.append(f"{lbl}_RED_DONE:")

    lines.extend(
        [
            "    setp.eq.u32 %p0, %r_lane, 0;",
            f"    @!%p0 bra {lbl}_EP_DONE;",
            f"    add.u32 %r_rcur, %r_row, {r_idx};",
            f"    mov.f32 %f_bval, {_f32_hex(0.0)};",
            f"    @!%p12 bra {lbl}_NO_BIAS;",
            "    mul.wide.u32 %rd_t0, %r_rcur, 4;",
            "    add.u64 %rd_t0, %rd_bias, %rd_t0;",
            "    ld.global.f32 %f_bval, [%rd_t0];",
            f"{lbl}_NO_BIAS:",
        ]
    )
    for j in range(TOKEN_TILE_M):
        if j > 0:
            lines.append(f"    @!%p_t{j} bra {lbl}_EP_DONE;")
        lines.extend(
            [
                f"    @%p12 add.f32 {acc}{j}, {acc}{j}, %f_bval;",
                f"    add.u32 %r_t0, %r_tbase, {j};",
                "    mul.wide.u32 %rd_t0, %r_t0, 4;",
                "    mov.u64 %rd_s0, s_wt;",
                "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
                "    ld.shared.f32 %f_wt, [%rd_s0];",
                f"    @%p11 mul.f32 {acc}{j}, {acc}{j}, %f_wt;",
                "    mov.u64 %rd_s0, s_tok;",
                "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
                "    ld.shared.u32 %r_t1, [%rd_s0];",
                f"    @!%p10 bra {lbl}_SCAT_{j};",
                "    mov.u64 %rd_s0, s_slot;",
                "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
                "    ld.shared.u32 %r_t2, [%rd_s0];",
                "    mad.lo.u32 %r_t1, %r_t1, %r_kslots, %r_t2;",
                "    mul.wide.u32 %rd_off, %r_t1, %r_dout;",
                "    cvt.u64.u32 %rd_t1, %r_rcur;",
                "    add.u64 %rd_off, %rd_off, %rd_t1;",
                "    shl.b64 %rd_off, %rd_off, 2;",
                "    add.u64 %rd_t1, %rd_out, %rd_off;",
                f"    st.global.f32 [%rd_t1], {acc}{j};",
                f"    bra {lbl}_WR_{j}_OK;",
                f"{lbl}_SCAT_{j}:",
                "    mul.wide.u32 %rd_off, %r_t1, %r_dout;",
                "    cvt.u64.u32 %rd_t1, %r_rcur;",
                "    add.u64 %rd_off, %rd_off, %rd_t1;",
                "    shl.b64 %rd_off, %rd_off, 2;",
                "    add.u64 %rd_t1, %rd_out, %rd_off;",
                f"    red.global.add.f32 [%rd_t1], {acc}{j};",
                f"{lbl}_WR_{j}_OK:",
            ]
        )
    lines.append(f"{lbl}_EP_DONE:")
    return lines


def _emit_cta_prologue_and_smem(
    *,
    entry_name: str,
    extra_params: list[str],
    extra_param_loads: list[str],
    extra_regs: list[str],
    comment: str,
    arch: str,
    ptx_version: str,
) -> list[str]:
    """Emit shared CTA prologue: zero-sync `ctaid.y/z` gate, `s_x` SMEM decl, & 2-row warp setup."""
    c_one = _f32_hex(1.0)
    fa_decls = [
        "    .reg .f32 " + ", ".join(f"%fa{r}_{j}" for j in range(TOKEN_TILE_M)) + ";"
        for r in range(ROWS_PER_WARP)
    ]
    lines: list[str] = [
        f".version {ptx_version}",
        f".target {arch}",
        ".address_size 64",
        "",
        f"// {comment}",
        f".visible .entry {entry_name}(",
        *extra_params,
        "    .param .u64 p_unique_experts,",
        "    .param .u64 p_expert_offsets,",
        "    .param .u64 p_num_unique,",
        "    .param .u64 p_sorted_token_idx,",
        "    .param .u64 p_sorted_slot_idx,",
        "    .param .u64 p_topk_weights,",
        "    .param .u64 p_bias,",
        "    .param .u64 p_out,",
        "    .param .u32 p_d_out,",
        "    .param .u32 p_d_in,",
        "    .param .u32 p_k_slots,",
        "    .param .u32 p_group_size,",
        "    .param .u32 p_group_shift,",
        "    .param .u32 p_n_groups,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 16 .f32 s_x[4096];",
        "    .shared .align 4 .u32 s_tok[256];",
        "    .shared .align 4 .u32 s_slot[256];",
        "    .shared .align 4 .f32 s_wt[256];",
        "",
        "    .reg .pred %p<16>;",
        "    .reg .pred %p_t<8>;",
        f"    .reg .pred %p_r<{ROWS_PER_WARP}>;",
        "    .reg .b16 %h<6>;",
        "    .reg .b32 %r_dout, %r_din, %r_kslots, %r_gs, %r_gsh, %r_ng, %r_fl;",
        "    .reg .b32 %r_tid, %r_ntid, %r_warp, %r_lane, %r_wpc, %r_row, %r_rcur;",
        "    .reg .b32 %r_uidx, %r_nuniq, %r_eid, %r_beg, %r_end, %r_me;",
        "    .reg .b32 %r_tbase, %r_tstep, %r_tcnt, %r_kcur, %r_knext, %r_klane, %r_sub, %r_wi, %r_ci, %r_g;",
        "    .reg .b32 %rw0, %rw1, %rw2, %rw3, %r_xb0, %r_xb1;",
        "    .reg .b32 %r_t0, %r_t1, %r_t2, %r_t3;",
        "    .reg .b64 %rd_x, %rd_w, %rd_sc, %rd_uniq, %rd_offs, %rd_nuniq, %rd_st, %rd_ss;",
        "    .reg .b64 %rd_wts, %rd_bias, %rd_out;",
        "    .reg .b64 %rd_wrow, %rd_scrow, %rd_wstr, %rd_scstr, %rd_wcur, %rd_sccur;",
        "    .reg .b64 %rd_xk, %rd_xcur, %rd_off, %rd_t0, %rd_t1, %rd_s0, %rd_s_x;",
        *fa_decls,
        "    .reg .f32 %fw0, %fw1, %fw2, %fw3, %fx0, %fx1, %fx2, %fx3;",
        "    .reg .f32 %f_sc, %f_sc0, %f_sc1, %f_peer, %f_wt, %f_bval;",
        *extra_regs,
        "",
        *extra_param_loads,
        "    ld.param.u64 %rd_uniq, [p_unique_experts];",
        "    ld.param.u64 %rd_offs, [p_expert_offsets];",
        "    ld.param.u64 %rd_nuniq, [p_num_unique];",
        "    ld.param.u64 %rd_st, [p_sorted_token_idx];",
        "    ld.param.u64 %rd_ss, [p_sorted_slot_idx];",
        "    ld.param.u64 %rd_wts, [p_topk_weights];",
        "    ld.param.u64 %rd_bias, [p_bias];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %r_dout, [p_d_out];",
        "    ld.param.u32 %r_din, [p_d_in];",
        "    ld.param.u32 %r_kslots, [p_k_slots];",
        "    ld.param.u32 %r_gs, [p_group_size];",
        "    ld.param.u32 %r_gsh, [p_group_shift];",
        "    ld.param.u32 %r_ng, [p_n_groups];",
        "    ld.param.u32 %r_fl, [p_flags];",
        "",
        "    // 1. Zero-sync active-expert & grid.z token-tile gate (inactive CTAs retire in ~15 cycles!)",
        "    mov.u32 %r_uidx, %ctaid.y;",
        "    ld.global.u32 %r_nuniq, [%rd_nuniq];",
        "    setp.ge.u32 %p0, %r_uidx, %r_nuniq;",
        "    @%p0 bra L_EXIT;",
        "",
        "    mul.wide.u32 %rd_t0, %r_uidx, 4;",
        "    add.u64 %rd_t1, %rd_uniq, %rd_t0;",
        "    ld.global.s32 %r_eid, [%rd_t1];",
        "    setp.lt.s32 %p0, %r_eid, 0;",
        "    @%p0 bra L_EXIT;",
        "    add.u64 %rd_t1, %rd_offs, %rd_t0;",
        "    ld.global.u32 %r_beg, [%rd_t1 + 0];",
        "    ld.global.u32 %r_end, [%rd_t1 + 4];",
        "    setp.le.u32 %p0, %r_end, %r_beg;",
        "    @%p0 bra L_EXIT;",
        "    sub.u32 %r_me, %r_end, %r_beg;",
        "    mov.u32 %r_tbase, %ctaid.z;",
        "    shl.b32 %r_tbase, %r_tbase, 3;",
        "    setp.ge.u32 %p0, %r_tbase, %r_me;",
        "    @%p0 bra L_EXIT;",
        "    mov.u32 %r_tstep, %nctaid.z;",
        "    shl.b32 %r_tstep, %r_tstep, 3;",
        "",
        "    // Unpack CTA-uniform control flags",
        f"    and.b32 %r_t0, %r_fl, {FLAG_IO_BF16};",
        "    setp.ne.u32 %p1, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_SCALE_F16};",
        "    setp.ne.u32 %p2, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_IO_F16};",
        "    setp.ne.u32 %p3, %r_t0, 0;",
        "    or.pred %p4, %p1, %p3;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_CODEBOOK_PER_EXPERT};",
        "    setp.ne.u32 %p5, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_PER_ROW_SCALE};",
        "    setp.ne.u32 %p6, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_VEC64_ALIGNED};",
        "    setp.ne.u32 %p7, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_LUT_F16X2};",
        "    setp.ne.u32 %p8, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_X_PER_SLOT};",
        "    setp.ne.u32 %p9, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_WRITE_PER_SLOT};",
        "    setp.ne.u32 %p10, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_HAS_WEIGHTS};",
        "    setp.ne.u32 %p11, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_HAS_BIAS};",
        "    setp.ne.u32 %p12, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {FLAG_U32_ALIGNED};",
        "    setp.ne.u32 %p13, %r_t0, 0;",
        "    setp.lt.u32 %p14, %r_gsh, 32;",
        "",
        "    // 2. Cooperatively stage all m_e routed (tok, slot, wt) for expert e in SMEM",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mov.u32 %r_t0, %r_tid;",
        "L_STAGE_SMEM:",
        "    setp.ge.u32 %p0, %r_t0, %r_me;",
        "    @%p0 bra L_STAGE_DONE;",
        "    add.u32 %r_t1, %r_beg, %r_t0;",
        "    mul.wide.u32 %rd_t0, %r_t1, 4;",
        "    add.u64 %rd_t1, %rd_st, %rd_t0;",
        "    ld.global.u32 %r_t2, [%rd_t1];",
        "    add.u64 %rd_t1, %rd_ss, %rd_t0;",
        "    ld.global.u32 %r_t3, [%rd_t1];",
        "    mul.wide.u32 %rd_off, %r_t0, 4;",
        "    mov.u64 %rd_s0, s_tok;",
        "    add.u64 %rd_s0, %rd_s0, %rd_off;",
        "    st.shared.u32 [%rd_s0], %r_t2;",
        "    mov.u64 %rd_s0, s_slot;",
        "    add.u64 %rd_s0, %rd_s0, %rd_off;",
        "    st.shared.u32 [%rd_s0], %r_t3;",
        f"    mov.f32 %f_wt, {c_one};",
        "    @!%p11 bra L_STAGE_WT_ST;",
        "    mad.lo.u32 %r_t1, %r_t2, %r_kslots, %r_t3;",
        "    mul.wide.u32 %rd_t0, %r_t1, 4;",
        "    add.u64 %rd_t1, %rd_wts, %rd_t0;",
        "    ld.global.f32 %f_wt, [%rd_t1];",
        "L_STAGE_WT_ST:",
        "    mov.u64 %rd_s0, s_wt;",
        "    add.u64 %rd_s0, %rd_s0, %rd_off;",
        "    st.shared.f32 [%rd_s0], %f_wt;",
        "    add.u32 %r_t0, %r_t0, %r_ntid;",
        "    bra L_STAGE_SMEM;",
        "L_STAGE_DONE:",
        "    bar.sync 0;",
        "",
        "    // 3. Assign 2 output rows per warp (`8` or `16` rows/CTA sharing 1 s_x tile, <= 64 regs!)",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_wpc, %r_ntid, 5;",
        "    mov.u32 %r_t0, %ctaid.x;",
        "    mad.lo.u32 %r_row, %r_t0, %r_wpc, %r_warp;",
        "    shl.b32 %r_row, %r_row, 1;",
        "    setp.lt.u32 %p_r0, %r_row, %r_dout;",
        "    add.u32 %r_t0, %r_row, 1;",
        "    setp.lt.u32 %p_r1, %r_t0, %r_dout;",
        "    shl.b32 %r_t0, %r_lane, 4;",
        "    cvt.u64.u32 %rd_t0, %r_t0;",
        "    mov.u64 %rd_s_x, s_x;",
        "    add.u64 %rd_s_x, %rd_s_x, %rd_t0;",
        "",
        "    // Optional per-expert bias pointer offset = eid * D_out * 4",
        "    @!%p12 bra L_BIAS_DONE;",
        "    mul.wide.u32 %rd_off, %r_eid, %r_dout;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_bias, %rd_bias, %rd_off;",
        "L_BIAS_DONE:",
    ]
    return lines


def _emit_token_tile_setup(lbl: str) -> list[str]:
    """Initialize predicates `%p_t1..%p_t7` and zero all 2x8 row accumulators `%fa{r}_{j}`."""
    c_zero = _f32_hex(0.0)
    lines: list[str] = [
        f"{lbl}_TILE_LOOP:",
        "    setp.ge.u32 %p0, %r_tbase, %r_me;",
        "    @%p0 bra L_EXIT;",
        "    sub.u32 %r_tcnt, %r_me, %r_tbase;",
        f"    min.u32 %r_tcnt, %r_tcnt, {TOKEN_TILE_M};",
    ]
    for j in range(1, TOKEN_TILE_M):
        lines.append(f"    setp.gt.u32 %p_t{j}, %r_tcnt, {j};")
    for r in range(ROWS_PER_WARP):
        for j in range(TOKEN_TILE_M):
            lines.append(f"    mov.f32 %fa{r}_{j}, {c_zero};")
    return lines


def _emit_tail_tok_xptr(lbl: str, j: int) -> list[str]:
    """Compute `%rd_xcur` for token `t_base + j` from SMEM `s_tok`/`s_slot` (0 `%r_xoff` regs!)."""
    return [
        f"    add.u32 %r_t0, %r_tbase, {j};",
        "    mul.wide.u32 %rd_t0, %r_t0, 4;",
        "    mov.u64 %rd_s0, s_tok;",
        "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
        "    ld.shared.u32 %r_t1, [%rd_s0];",
        f"    @!%p9 bra {lbl}_TOK_{j};",
        "    mov.u64 %rd_s0, s_slot;",
        "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
        "    ld.shared.u32 %r_t2, [%rd_s0];",
        "    mad.lo.u32 %r_t1, %r_t1, %r_kslots, %r_t2;",
        f"{lbl}_TOK_{j}:",
        "    mul.wide.u32 %rd_xcur, %r_t1, %r_din;",
        "    @%p4 shl.b64 %rd_xcur, %rd_xcur, 1;",
        "    @!%p4 shl.b64 %rd_xcur, %rd_xcur, 2;",
        "    add.u64 %rd_xcur, %rd_xk, %rd_xcur;",
    ]


def emit_grouped_lut2_moe_coalesced_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit zero-spill PTX for `hlx_grouped_lut2_moe_coalesced_f32` (`sm_120a` + `sm_121a`).

    High-occupancy `<= 64`-register `(8/16 rows x 8 tokens x 512 K)` Blackwell microkernel:
      - Cooperatively stages `X[tok_0..tok_7, k..k+511]` ONCE per CTA into conflict-free FP32 SMEM
        `s_x[8][4][32]` (`16 KB`), reused across ALL `2 * warps_per_cta` output rows!
      - Issues both rows' 128-byte coalesced `u32` weight words + group scales back-to-back in
        flight, scales decoded weights ONCE (`4` muls amortized over `8` tokens, eliminating `%fb0..7`!),
        and executes branch-free `ld.shared.v4.f32` + 4 FMAs directly into `%fa{r}_{j}`!
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)

    lines = _emit_cta_prologue_and_smem(
        entry_name=GROUPED_LUT2_KERNEL_NAME,
        extra_params=[
            "    .param .u64 p_x,",
            "    .param .u64 p_codes_u32,",
            "    .param .u64 p_scales,",
            "    .param .u64 p_codebook,",
            "    .param .u32 p_k_u32,",
        ],
        extra_param_loads=[
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_w, [p_codes_u32];",
            "    ld.param.u64 %rd_sc, [p_scales];",
            "    ld.param.u64 %rd_cb, [p_codebook];",
            "    ld.param.u32 %r_ku32, [p_k_u32];",
        ],
        extra_regs=[
            "    .reg .b32 %r_ku32, %r_c0, %r_c1, %r_c01, %r_cidx, %r_coff;",
            "    .reg .b32 %r_i0, %r_i1, %r_sh0, %r_sh1, %r_sh2, %r_sh3;",
            "    .reg .b64 %rd_cb;",
        ],
        comment="Wave 41C Kernel 2: 2-Row/Warp <=64-Reg SMEM-Tiled Grouped LUT2 MoE (0 B spill)",
        arch=eff_arch,
        ptx_version=ver,
    )

    lines.extend(
        [
            "",
            "    // 4. Advance codes_u32, scales, strides, and codebook for active warps (%p_r0)",
            "    @!%p_r0 bra L_CB_DONE;",
            "    mul.wide.u32 %rd_wstr, %r_ku32, 4;",
            "    mul.wide.u32 %rd_off, %r_dout, %r_ku32;",
            "    cvt.u64.u32 %rd_t1, %r_eid;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_w, %rd_w, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_row, %r_ku32;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_wrow, %rd_w, %rd_off;",
            "",
            "    cvt.u64.u32 %rd_scstr, %r_ng;",
            "    @%p2 shl.b64 %rd_scstr, %rd_scstr, 1;",
            "    @!%p2 shl.b64 %rd_scstr, %rd_scstr, 2;",
            "    mul.wide.u32 %rd_off, %r_dout, %r_ng;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p2 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p2 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sc, %rd_sc, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_row, %r_ng;",
            "    @%p2 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p2 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_scrow, %rd_sc, %rd_off;",
            "",
            "    // Load 16-entry 2D codebook ONCE into warp register file (lanes 0..15)",
            "    and.b32 %r_cidx, %r_lane, 15;",
            "    @%p8 bra L_LOAD_CB_F16X2;",
            "    @%p5 mul.wide.u32 %rd_off, %r_eid, 128;",
            "    @%p5 add.u64 %rd_cb, %rd_cb, %rd_off;",
            "    shl.b32 %r_coff, %r_cidx, 3;",
            "    cvt.u64.u32 %rd_t0, %r_coff;",
            "    add.u64 %rd_t0, %rd_cb, %rd_t0;",
            "    ld.global.v2.u32 {%r_c0, %r_c1}, [%rd_t0];",
            "    bra L_CB_DONE;",
            "L_LOAD_CB_F16X2:",
            "    @%p5 mul.wide.u32 %rd_off, %r_eid, 64;",
            "    @%p5 add.u64 %rd_cb, %rd_cb, %rd_off;",
            "    shl.b32 %r_coff, %r_cidx, 2;",
            "    cvt.u64.u32 %rd_t0, %r_coff;",
            "    add.u64 %rd_t0, %rd_cb, %rd_t0;",
            "    ld.global.u32 %r_c01, [%rd_t0];",
            "L_CB_DONE:",
            "",
            "    // 5. Outer token-tile loop (`t_base = ctaid.z * 8`, stride `nctaid.z * 8`)",
        ]
    )

    lines.extend(_emit_token_tile_setup("L_LUT2"))

    lines.extend(
        [
            "    mov.u32 %r_kcur, 0;",
            "    @!%p13 bra L_LUT2_TRY_TAIL;",
            "",
            "    // === PATH A: SMEM-Tiled K=512 Loop (2 rows/warp x 8 tokens, <= 64 regs!) ===",
            "L_U32_LOOP:",
            "    add.u32 %r_knext, %r_kcur, 512;",
            "    setp.gt.u32 %p0, %r_knext, %r_din;",
            "    @%p0 bra L_LUT2_TRY_TAIL;",
        ]
    )
    lines.extend(_emit_load_sx_tile("L_LUT2_SX", q_bits=7, tok_shift=11, is_k128=False))
    lines.extend(
        [
            "    @!%p_r0 bra L_U32_SYNC_NEXT;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    shr.u32 %r_t0, %r_klane, 2;",
            "    cvt.u64.u32 %rd_off, %r_t0;",
            "    add.u64 %rd_wcur, %rd_wrow, %rd_off;",
            "    ld.global.u32 %rw0, [%rd_wcur];",
            "    add.u64 %rd_wcur, %rd_wcur, %rd_wstr;",
            "    @%p_r1 ld.global.u32 %rw1, [%rd_wcur];",
            f"    mov.f32 %f_sc0, {_f32_hex(1.0)};",
            f"    mov.f32 %f_sc1, {_f32_hex(1.0)};",
            "    @%p6 bra L_U32_ROWS_BEGIN;",
            "    @%p14 shr.u32 %r_g, %r_klane, %r_gsh;",
            "    @!%p14 div.u32 %r_g, %r_klane, %r_gs;",
        ]
    )
    lines.extend(_emit_load_group_scale("%rd_scrow", "%r_g", "%p2", "%f_sc0", "L_U32_SC0"))
    lines.extend(
        [
            "    @!%p_r1 bra L_U32_ROWS_BEGIN;",
            "    add.u64 %rd_sccur, %rd_scrow, %rd_scstr;",
        ]
    )
    lines.extend(_emit_load_group_scale("%rd_sccur", "%r_g", "%p2", "%f_sc1", "L_U32_SC1"))
    lines.append("L_U32_ROWS_BEGIN:")

    for r_idx in range(ROWS_PER_WARP):
        rw = f"%rw{r_idx}"
        fsc = f"%f_sc{r_idx}"
        if r_idx > 0:
            lines.append(f"    @!%p_r{r_idx} bra L_U32_SYNC_NEXT;")
        for c_idx in range(4):
            lines.extend(_emit_decode_lut4_weights(rw, f"L_U32_R{r_idx}_D{c_idx}", bit_off=c_idx * 8))
            lines.extend(
                [
                    f"    @!%p6 mul.f32 %fw0, %fw0, {fsc};",
                    f"    @!%p6 mul.f32 %fw1, %fw1, {fsc};",
                    f"    @!%p6 mul.f32 %fw2, %fw2, {fsc};",
                    f"    @!%p6 mul.f32 %fw3, %fw3, {fsc};",
                ]
            )
            lines.extend(
                _emit_smem_fma_tokens(
                    f"L_U32_R{r_idx}_F{c_idx}",
                    acc_prefix=f"%fa{r_idx}_",
                    tok_stride_bytes=2048,
                    base_off_bytes=c_idx * 512,
                )
            )

    lines.extend(
        [
            "L_U32_SYNC_NEXT:",
            "    bar.sync 0;",
            "    mov.u32 %r_kcur, %r_knext;",
            "    bra L_U32_LOOP;",
            "",
            "    // === PATH B: Exact Pair Tail (2 weights/lane, any even D_in >= 2) ===",
            "L_LUT2_TRY_TAIL:",
            "    @!%p_r0 bra L_LUT2_NEXT_TILE;",
            "L_TAIL_LOOP:",
            "    setp.ge.u32 %p0, %r_kcur, %r_din;",
            "    @%p0 bra L_TILE_EPILOGUE;",
            "    shl.b32 %r_klane, %r_lane, 1;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    setp.lt.u32 %p15, %r_klane, %r_din;",
            "    shr.u32 %r_t0, %r_klane, 4;",
            "    mul.wide.u32 %rd_off, %r_t0, 4;",
            "    add.u64 %rd_wcur, %rd_wrow, %rd_off;",
            "    mov.u64 %rd_sccur, %rd_scrow;",
            "    cvt.u64.u32 %rd_off, %r_klane;",
            "    @%p4 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p4 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_xk, %rd_x, %rd_off;",
        ]
    )

    for r_idx in range(ROWS_PER_WARP):
        if r_idx > 0:
            lines.append(f"    @!%p_r{r_idx} bra L_TAIL_NEXT;")
        lines.extend(
            [
                "    mov.u32 %r_i0, 0;",
                f"    @!%p15 bra L_TAIL_R{r_idx}_SHFL;",
                "    ld.global.u32 %rw0, [%rd_wcur];",
                "    shr.u32 %r_t1, %r_klane, 1;",
                "    and.b32 %r_t1, %r_t1, 7;",
                "    shl.b32 %r_t1, %r_t1, 2;",
                "    shr.u32 %r_i0, %rw0, %r_t1;",
                "    and.b32 %r_i0, %r_i0, 15;",
                f"L_TAIL_R{r_idx}_SHFL:",
                f"    @%p8 bra L_TAIL_R{r_idx}_F16;",
                "    shfl.sync.idx.b32 %r_sh0, %r_c0, %r_i0, 0x1f, 0xffffffff;",
                "    shfl.sync.idx.b32 %r_sh1, %r_c1, %r_i0, 0x1f, 0xffffffff;",
                "    mov.b32 %fw0, %r_sh0;",
                "    mov.b32 %fw1, %r_sh1;",
                f"    bra L_TAIL_R{r_idx}_ACC;",
                f"L_TAIL_R{r_idx}_F16:",
                "    shfl.sync.idx.b32 %r_sh0, %r_c01, %r_i0, 0x1f, 0xffffffff;",
                "    mov.b32 {%h0, %h1}, %r_sh0;",
                "    cvt.f32.f16 %fw0, %h0;",
                "    cvt.f32.f16 %fw1, %h1;",
                f"L_TAIL_R{r_idx}_ACC:",
                f"    @!%p15 bra L_TAIL_R{r_idx}_STEP;",
                f"    mov.f32 %f_sc, {_f32_hex(1.0)};",
                f"    @%p6 bra L_TAIL_R{r_idx}_SCD;",
                "    @%p14 shr.u32 %r_g, %r_klane, %r_gsh;",
                "    @!%p14 div.u32 %r_g, %r_klane, %r_gs;",
            ]
        )
        lines.extend(_emit_load_group_scale("%rd_sccur", "%r_g", "%p2", "%f_sc", f"L_TAIL_R{r_idx}_SC"))
        lines.extend(
            [
                f"L_TAIL_R{r_idx}_SCD:",
                "    mul.f32 %fw0, %fw0, %f_sc;",
                "    mul.f32 %fw1, %fw1, %f_sc;",
            ]
        )
        for j in range(TOKEN_TILE_M):
            if j > 0:
                lines.append(f"    @!%p_t{j} bra L_TAIL_R{r_idx}_STEP;")
            lines.extend(_emit_tail_tok_xptr(f"L_TAIL_R{r_idx}", j))
            lines.extend(
                [
                    f"    @%p4 bra L_TAIL_R{r_idx}_T{j}_16B;",
                    "    ld.global.f32 %fx0, [%rd_xcur + 0];",
                    "    ld.global.f32 %fx1, [%rd_xcur + 4];",
                    f"    bra L_TAIL_R{r_idx}_T{j}_FMA;",
                    f"L_TAIL_R{r_idx}_T{j}_16B:",
                    f"    @%p3 bra L_TAIL_R{r_idx}_T{j}_F16;",
                    "    ld.global.u16 %r_t0, [%rd_xcur + 0];",
                    "    ld.global.u16 %r_t1, [%rd_xcur + 2];",
                    "    shl.b32 %r_t0, %r_t0, 16;",
                    "    shl.b32 %r_t1, %r_t1, 16;",
                    "    mov.b32 %fx0, %r_t0;",
                    "    mov.b32 %fx1, %r_t1;",
                    f"    bra L_TAIL_R{r_idx}_T{j}_FMA;",
                    f"L_TAIL_R{r_idx}_T{j}_F16:",
                    "    ld.global.u16 %h0, [%rd_xcur + 0];",
                    "    ld.global.u16 %h1, [%rd_xcur + 2];",
                    "    cvt.f32.f16 %fx0, %h0;",
                    "    cvt.f32.f16 %fx1, %h1;",
                    f"L_TAIL_R{r_idx}_T{j}_FMA:",
                    f"    fma.rn.f32 %fa{r_idx}_{j}, %fw0, %fx0, %fa{r_idx}_{j};",
                    f"    fma.rn.f32 %fa{r_idx}_{j}, %fw1, %fx1, %fa{r_idx}_{j};",
                ]
            )
        lines.append(f"L_TAIL_R{r_idx}_STEP:")
        if r_idx + 1 < ROWS_PER_WARP:
            lines.append("    add.u64 %rd_wcur, %rd_wcur, %rd_wstr;")
            lines.append("    add.u64 %rd_sccur, %rd_sccur, %rd_scstr;")

    lines.extend(
        [
            "L_TAIL_NEXT:",
            "    add.u32 %r_kcur, %r_kcur, 64;",
            "    bra L_TAIL_LOOP;",
            "",
            "L_TILE_EPILOGUE:",
        ]
    )
    for r_idx in range(ROWS_PER_WARP):
        lines.extend(_emit_tile_epilogue_scatter_row(f"L_LUT2_EP{r_idx}", r_idx=r_idx))
    lines.extend(
        [
            "L_LUT2_NEXT_TILE:",
            "    bar.sync 0;",
            "    add.u32 %r_tbase, %r_tbase, %r_tstep;",
            "    bra L_LUT2_TILE_LOOP;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_grouped_fp8_moe_coalesced_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit zero-spill PTX for `hlx_grouped_fp8_moe_coalesced_f32` (`sm_120a` + `sm_121a`).

    High-occupancy `<= 64`-register `(8/16 rows x 8 tokens)` OCP FP8 E4M3fn MoE (`0 B` spill):
      - Path A (`K_TILE = 512`): 128-bit `v4.u32` (16 FP8 weights/lane) + `16 KB` SMEM `s_x` reuse!
      - Path B (`K_TILE = 128`): 2x in-flight `u32` loads (4 FP8 weights/lane) + `4 KB` SMEM `s_x`!
      - Path C (scalar tail): exact byte-granularity fallback for arbitrary `D_in >= 1`.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)

    lines = _emit_cta_prologue_and_smem(
        entry_name=GROUPED_FP8_KERNEL_NAME,
        extra_params=[
            "    .param .u64 p_x,",
            "    .param .u64 p_weights_fp8_u8,",
            "    .param .u64 p_scales,",
        ],
        extra_param_loads=[
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_w, [p_weights_fp8_u8];",
            "    ld.param.u64 %rd_sc, [p_scales];",
        ],
        extra_regs=[
            "    .reg .b32 %r_h01, %r_h23;",
        ],
        comment="Wave 41C Kernel 3: 2-Row/Warp <=64-Reg SMEM-Tiled Grouped FP8 MoE (0 B spill)",
        arch=eff_arch,
        ptx_version=ver,
    )

    lines.extend(
        [
            "",
            "    // 4. Advance FP8 weights [E, D_out, D_in], scales, and row strides for %p_r0",
            "    @!%p_r0 bra L_FP8_PTR_DONE;",
            "    cvt.u64.u32 %rd_wstr, %r_din;",
            "    mul.wide.u32 %rd_off, %r_dout, %r_din;",
            "    cvt.u64.u32 %rd_t1, %r_eid;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    add.u64 %rd_w, %rd_w, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_row, %r_din;",
            "    add.u64 %rd_wrow, %rd_w, %rd_off;",
            "",
            "    cvt.u64.u32 %rd_scstr, %r_ng;",
            "    @%p2 shl.b64 %rd_scstr, %rd_scstr, 1;",
            "    @!%p2 shl.b64 %rd_scstr, %rd_scstr, 2;",
            "    mul.wide.u32 %rd_off, %r_dout, %r_ng;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_t1;",
            "    @%p2 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p2 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_sc, %rd_sc, %rd_off;",
            "    mul.wide.u32 %rd_off, %r_row, %r_ng;",
            "    @%p2 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p2 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_scrow, %rd_sc, %rd_off;",
            "L_FP8_PTR_DONE:",
            "",
            "    // 5. Outer token-tile loop (`t_base = ctaid.z * 8`, stride `nctaid.z * 8`)",
        ]
    )

    lines.extend(_emit_token_tile_setup("L_FP8"))

    lines.extend(
        [
            "    mov.u32 %r_kcur, 0;",
            "    @!%p7 bra L_FP8_TRY_TAIL;",
            "",
            "    // === PATH A: SMEM-Tiled K=512 Loop (2 rows/warp x 128-bit v4.u32 FP8 loads) ===",
            "L_FP8_V16_LOOP:",
            "    add.u32 %r_knext, %r_kcur, 512;",
            "    setp.gt.u32 %p0, %r_knext, %r_din;",
            "    @%p0 bra L_FP8_V4_LOOP;",
        ]
    )
    lines.extend(_emit_load_sx_tile("L_FP8_SX512", q_bits=7, tok_shift=11, is_k128=False))
    lines.extend(
        [
            "    @!%p_r0 bra L_FP8_V16_SYNC;",
            "    shl.b32 %r_klane, %r_lane, 4;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    cvt.u64.u32 %rd_off, %r_klane;",
            "    add.u64 %rd_wcur, %rd_wrow, %rd_off;",
            f"    mov.f32 %f_sc0, {_f32_hex(1.0)};",
            f"    mov.f32 %f_sc1, {_f32_hex(1.0)};",
            "    @%p6 bra L_FP8_V16_ROWS;",
            "    @%p14 shr.u32 %r_g, %r_klane, %r_gsh;",
            "    @!%p14 div.u32 %r_g, %r_klane, %r_gs;",
        ]
    )
    lines.extend(_emit_load_group_scale("%rd_scrow", "%r_g", "%p2", "%f_sc0", "L_FP8_V16_SC0"))
    lines.extend(
        [
            "    @!%p_r1 bra L_FP8_V16_ROWS;",
            "    add.u64 %rd_sccur, %rd_scrow, %rd_scstr;",
        ]
    )
    lines.extend(_emit_load_group_scale("%rd_sccur", "%r_g", "%p2", "%f_sc1", "L_FP8_V16_SC1"))
    lines.append("L_FP8_V16_ROWS:")

    for r_idx in range(ROWS_PER_WARP):
        fsc = f"%f_sc{r_idx}"
        if r_idx > 0:
            lines.append(f"    @!%p_r{r_idx} bra L_FP8_V16_SYNC;")
        lines.append("    ld.global.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd_wcur];")
        for w_i, rw in enumerate(("%rw0", "%rw1", "%rw2", "%rw3")):
            lines.extend(
                [
                    f"    mov.b32 {{%h0, %h1}}, {rw};",
                    "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
                    "    cvt.rn.f16x2.e4m3x2 %r_h23, %h1;",
                    "    mov.b32 {%h0, %h1}, %r_h01;",
                    "    cvt.f32.f16 %fw0, %h0;",
                    "    cvt.f32.f16 %fw1, %h1;",
                    "    mov.b32 {%h0, %h1}, %r_h23;",
                    "    cvt.f32.f16 %fw2, %h0;",
                    "    cvt.f32.f16 %fw3, %h1;",
                    f"    @!%p6 mul.f32 %fw0, %fw0, {fsc};",
                    f"    @!%p6 mul.f32 %fw1, %fw1, {fsc};",
                    f"    @!%p6 mul.f32 %fw2, %fw2, {fsc};",
                    f"    @!%p6 mul.f32 %fw3, %fw3, {fsc};",
                ]
            )
            lines.extend(
                _emit_smem_fma_tokens(
                    f"L_FP8_R{r_idx}_W{w_i}",
                    acc_prefix=f"%fa{r_idx}_",
                    tok_stride_bytes=2048,
                    base_off_bytes=w_i * 512,
                )
            )
        if r_idx + 1 < ROWS_PER_WARP:
            lines.append("    add.u64 %rd_wcur, %rd_wcur, %rd_wstr;")

    lines.extend(
        [
            "L_FP8_V16_SYNC:",
            "    bar.sync 0;",
            "    mov.u32 %r_kcur, %r_knext;",
            "    bra L_FP8_V16_LOOP;",
            "",
            "    // === PATH B: SMEM-Tiled K=128 Loop (2 rows/warp x 2x in-flight u32 FP8 loads!) ===",
            "L_FP8_V4_LOOP:",
            "    add.u32 %r_knext, %r_kcur, 128;",
            "    setp.gt.u32 %p0, %r_knext, %r_din;",
            "    @%p0 bra L_FP8_TRY_TAIL;",
        ]
    )
    lines.extend(_emit_load_sx_tile("L_FP8_SX128", q_bits=5, tok_shift=9, is_k128=True))
    lines.extend(
        [
            "    @!%p_r0 bra L_FP8_V4_SYNC;",
            "    shl.b32 %r_klane, %r_lane, 2;",
            "    add.u32 %r_klane, %r_kcur, %r_klane;",
            "    cvt.u64.u32 %rd_off, %r_klane;",
            "    add.u64 %rd_wcur, %rd_wrow, %rd_off;",
            "    ld.global.u32 %rw0, [%rd_wcur];",
            "    add.u64 %rd_wcur, %rd_wcur, %rd_wstr;",
            "    @%p_r1 ld.global.u32 %rw1, [%rd_wcur];",
            f"    mov.f32 %f_sc0, {_f32_hex(1.0)};",
            f"    mov.f32 %f_sc1, {_f32_hex(1.0)};",
            "    @%p6 bra L_FP8_V4_ROWS;",
            "    @%p14 shr.u32 %r_g, %r_klane, %r_gsh;",
            "    @!%p14 div.u32 %r_g, %r_klane, %r_gs;",
        ]
    )
    lines.extend(_emit_load_group_scale("%rd_scrow", "%r_g", "%p2", "%f_sc0", "L_FP8_K128_SC0"))
    lines.extend(
        [
            "    @!%p_r1 bra L_FP8_V4_ROWS;",
            "    add.u64 %rd_sccur, %rd_scrow, %rd_scstr;",
        ]
    )
    lines.extend(_emit_load_group_scale("%rd_sccur", "%r_g", "%p2", "%f_sc1", "L_FP8_K128_SC1"))
    lines.append("L_FP8_V4_ROWS:")

    for r_idx in range(ROWS_PER_WARP):
        rw = f"%rw{r_idx}"
        fsc = f"%f_sc{r_idx}"
        if r_idx > 0:
            lines.append(f"    @!%p_r{r_idx} bra L_FP8_V4_SYNC;")
        lines.extend(
            [
                f"    mov.b32 {{%h0, %h1}}, {rw};",
                "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h23, %h1;",
                "    mov.b32 {%h0, %h1}, %r_h01;",
                "    cvt.f32.f16 %fw0, %h0;",
                "    cvt.f32.f16 %fw1, %h1;",
                "    mov.b32 {%h0, %h1}, %r_h23;",
                "    cvt.f32.f16 %fw2, %h0;",
                "    cvt.f32.f16 %fw3, %h1;",
                f"    @!%p6 mul.f32 %fw0, %fw0, {fsc};",
                f"    @!%p6 mul.f32 %fw1, %fw1, {fsc};",
                f"    @!%p6 mul.f32 %fw2, %fw2, {fsc};",
                f"    @!%p6 mul.f32 %fw3, %fw3, {fsc};",
            ]
        )
        lines.extend(
            _emit_smem_fma_tokens(
                f"L_FP8_K128_R{r_idx}",
                acc_prefix=f"%fa{r_idx}_",
                tok_stride_bytes=512,
                base_off_bytes=0,
            )
        )

    lines.extend(
        [
            "L_FP8_V4_SYNC:",
            "    bar.sync 0;",
            "    mov.u32 %r_kcur, %r_knext;",
            "    bra L_FP8_V4_LOOP;",
            "",
            "    // === PATH C: Exact Scalar FP8 Tail (1 weight/lane, any D_in >= 1) ===",
            "L_FP8_TRY_TAIL:",
            "    @!%p_r0 bra L_FP8_NEXT_TILE;",
            "L_FP8_TAIL:",
            "    setp.ge.u32 %p0, %r_kcur, %r_din;",
            "    @%p0 bra L_FP8_EPILOGUE;",
            "    add.u32 %r_klane, %r_kcur, %r_lane;",
            "    setp.lt.u32 %p15, %r_klane, %r_din;",
            "    @!%p15 bra L_FP8_TAIL_NEXT;",
            "    cvt.u64.u32 %rd_off, %r_klane;",
            "    add.u64 %rd_wcur, %rd_wrow, %rd_off;",
            "    mov.u64 %rd_sccur, %rd_scrow;",
            "    cvt.u64.u32 %rd_off, %r_klane;",
            "    @%p4 shl.b64 %rd_off, %rd_off, 1;",
            "    @!%p4 shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_xk, %rd_x, %rd_off;",
        ]
    )
    for r_idx in range(ROWS_PER_WARP):
        if r_idx > 0:
            lines.append(f"    @!%p_r{r_idx} bra L_FP8_TAIL_NEXT;")
        lines.extend(
            [
                "    ld.global.u8 %r_t0, [%rd_wcur];",
                "    cvt.u16.u32 %h0, %r_t0;",
                "    cvt.rn.f16x2.e4m3x2 %r_h01, %h0;",
                "    mov.b32 {%h0, %h1}, %r_h01;",
                "    cvt.f32.f16 %fw0, %h0;",
                f"    mov.f32 %f_sc, {_f32_hex(1.0)};",
                f"    @%p6 bra L_FP8_T_R{r_idx}_SCD;",
                "    @%p14 shr.u32 %r_g, %r_klane, %r_gsh;",
                "    @!%p14 div.u32 %r_g, %r_klane, %r_gs;",
            ]
        )
        lines.extend(_emit_load_group_scale("%rd_sccur", "%r_g", "%p2", "%f_sc", f"L_FP8_T_R{r_idx}_SC"))
        lines.extend(
            [
                f"L_FP8_T_R{r_idx}_SCD:",
                "    mul.f32 %fw0, %fw0, %f_sc;",
            ]
        )
        for j in range(TOKEN_TILE_M):
            if j > 0:
                lines.append(f"    @!%p_t{j} bra L_FP8_T_R{r_idx}_STEP;")
            lines.extend(_emit_tail_tok_xptr(f"L_FP8_T_R{r_idx}", j))
            lines.extend(
                [
                    f"    @%p4 bra L_FP8_T_R{r_idx}_T{j}_16B;",
                    "    ld.global.f32 %fx0, [%rd_xcur];",
                    f"    bra L_FP8_T_R{r_idx}_T{j}_FMA;",
                    f"L_FP8_T_R{r_idx}_T{j}_16B:",
                    f"    @%p3 bra L_FP8_T_R{r_idx}_T{j}_F16;",
                    "    ld.global.u16 %r_t0, [%rd_xcur];",
                    "    shl.b32 %r_t0, %r_t0, 16;",
                    "    mov.b32 %fx0, %r_t0;",
                    f"    bra L_FP8_T_R{r_idx}_T{j}_FMA;",
                    f"L_FP8_T_R{r_idx}_T{j}_F16:",
                    "    ld.global.u16 %h0, [%rd_xcur];",
                    "    cvt.f32.f16 %fx0, %h0;",
                    f"L_FP8_T_R{r_idx}_T{j}_FMA:",
                    f"    fma.rn.f32 %fa{r_idx}_{j}, %fw0, %fx0, %fa{r_idx}_{j};",
                ]
            )
        lines.append(f"L_FP8_T_R{r_idx}_STEP:")
        if r_idx + 1 < ROWS_PER_WARP:
            lines.append("    add.u64 %rd_wcur, %rd_wcur, %rd_wstr;")
            lines.append("    add.u64 %rd_sccur, %rd_sccur, %rd_scstr;")

    lines.extend(
        [
            "L_FP8_TAIL_NEXT:",
            "    add.u32 %r_kcur, %r_kcur, 32;",
            "    bra L_FP8_TAIL;",
            "",
            "L_FP8_EPILOGUE:",
        ]
    )
    for r_idx in range(ROWS_PER_WARP):
        lines.extend(_emit_tile_epilogue_scatter_row(f"L_FP8_EP{r_idx}", r_idx=r_idx))
    lines.extend(
        [
            "L_FP8_NEXT_TILE:",
            "    bar.sync 0;",
            "    add.u32 %r_tbase, %r_tbase, %r_tstep;",
            "    bra L_FP8_TILE_LOOP;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_moe_coalescer_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit PTX source for any Wave 41C `.cubin` kernel by name."""
    if kernel_name == COALESCE_KERNEL_NAME:
        return emit_moe_radix_coalesce_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == GROUPED_LUT2_KERNEL_NAME:
        return emit_grouped_lut2_moe_coalesced_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == GROUPED_FP8_KERNEL_NAME:
        return emit_grouped_fp8_moe_coalesced_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown Wave 41C kernel {kernel_name!r}; expected one of {MOE_COALESCER_KERNELS}"
    )


# =============================================================================
# Section 4: Bit-Faithful Deterministic CPU / Uncoalesced Reference Paths
# =============================================================================
def ref_moe_radix_coalesce_u32(
    topk_ids: Any,
    num_experts: int,
    *,
    slot_lut: Any | None = None,
    slot_e_limit: int | None = None,
) -> CoalescedExpertPlan:
    """Exact bit-identical CPU reference for `hlx_moe_radix_coalesce_u32`.

    Deterministic ordering:
      - `unique_experts[0..num_unique-1]` strictly ascending.
      - Pairs inside each expert bin strictly ascending in `(token_idx, k_slot)` order.
      - Fixed-shape padding (`-1` for unused unique/token/slot entries, `total_valid` for tail offsets).
    """
    np = _get_numpy()
    ids = _to_i32_np(topk_ids)
    if ids.ndim != 2:
        raise ValueError(f"topk_ids must be 2D (M, K), got shape {ids.shape}")
    m, k = int(ids.shape[0]), int(ids.shape[1])
    e = int(num_experts)
    if m < 1 or m > MAX_TOKENS:
        raise ValueError(f"M={m} out of supported range [1, {MAX_TOKENS}]")
    if k < 1 or k > MAX_TOP_K:
        raise ValueError(f"K={k} out of supported range [1, {MAX_TOP_K}]")
    if e < 1 or e > MAX_EXPERTS:
        raise ValueError(f"E={e} out of supported range [1, {MAX_EXPERTS}]")

    lut_np = _to_i32_np(slot_lut).reshape(-1) if slot_lut is not None else None
    if lut_np is not None and int(lut_np.shape[0]) < e:
        raise ValueError(f"slot_lut length {lut_np.shape[0]} < num_experts {e}")
    eff_limit = min(MAX_EXPERTS, int(slot_e_limit) if slot_e_limit is not None else e)

    max_pairs = m * k
    bins: list[list[tuple[int, int]]] = [[] for _ in range(eff_limit)]
    for tok in range(m):
        for slot in range(k):
            raw = int(ids[tok, slot])
            if raw < 0 or raw >= e:
                continue
            mapped = int(lut_np[raw]) if lut_np is not None else raw
            if 0 <= mapped < eff_limit:
                bins[mapped].append((tok, slot))

    uniq_arr = np.full((max_pairs,), -1, dtype=np.int32)
    offs_arr = np.zeros((max_pairs + 1,), dtype=np.int32)
    st_arr = np.full((max_pairs,), -1, dtype=np.int32)
    ss_arr = np.full((max_pairs,), -1, dtype=np.int32)

    u_cnt = 0
    cursor = 0
    for eid in range(eff_limit):
        items = bins[eid]
        if not items:
            continue
        uniq_arr[u_cnt] = eid
        offs_arr[u_cnt] = cursor
        for tok, slot in items:
            st_arr[cursor] = tok
            ss_arr[cursor] = slot
            cursor += 1
        u_cnt += 1
    offs_arr[u_cnt:] = cursor
    nuniq_arr = np.asarray([u_cnt], dtype=np.int32)

    if _is_torch_tensor(topk_ids):
        torch = _get_torch()
        dev = topk_ids.device
        return CoalescedExpertPlan(
            unique_experts=torch.from_numpy(uniq_arr.copy()).to(device=dev),
            expert_offsets=torch.from_numpy(offs_arr.copy()).to(device=dev),
            num_unique=torch.from_numpy(nuniq_arr.copy()).to(device=dev),
            sorted_token_idx=torch.from_numpy(st_arr.copy()).to(device=dev),
            sorted_slot_idx=torch.from_numpy(ss_arr.copy()).to(device=dev),
            m_tokens=m,
            top_k=k,
            num_experts=e,
            max_pairs=max_pairs,
            max_unique_ctas=min(eff_limit, max_pairs),
            is_cuda=bool(topk_ids.is_cuda),
            cpu_num_unique=u_cnt,
            cpu_total_valid=cursor,
        )

    return CoalescedExpertPlan(
        unique_experts=uniq_arr,
        expert_offsets=offs_arr,
        num_unique=nuniq_arr,
        sorted_token_idx=st_arr,
        sorted_slot_idx=ss_arr,
        m_tokens=m,
        top_k=k,
        num_experts=e,
        max_pairs=max_pairs,
        max_unique_ctas=min(eff_limit, max_pairs),
        is_cuda=False,
        cpu_num_unique=u_cnt,
        cpu_total_valid=cursor,
    )


def _dequantize_lut2_expert_f64(
    codes_u32_e: Any,
    scales_e: Any,
    codebook_e: Any,
    *,
    d_out: int,
    d_in: int,
    group_size: int,
    use_f16x2_lut: bool,
) -> "np.ndarray":
    """Exact FP64 dequantization of one LUT2 expert `(d_out, d_in)`."""
    np = _get_numpy()
    idx = _unpack_pair_indices_u32(codes_u32_e, d_in // 2)
    cb = (
        _unpack_codebook_f16x2_to_f64(codebook_e)
        if use_f16x2_lut
        else _to_f64_np(codebook_e)
    )
    w_unit = cb[idx].reshape(d_out, d_in)
    sc = _to_f64_np(scales_e)
    if sc.ndim == 1:
        sc = sc[:, None]
    n_groups = int(sc.shape[1])
    if n_groups == 1:
        return w_unit * sc[:, 0:1]
    w_out = np.empty((d_out, d_in), dtype=np.float64)
    for g in range(n_groups):
        c0 = g * group_size
        c1 = min(c0 + group_size, d_in)
        w_out[:, c0:c1] = w_unit[:, c0:c1] * sc[:, g : g + 1]
    return w_out


def ref_uncoalesced_lut2_moe_f32(
    x: Any,
    pool: Any,
    topk_ids: Any,
    topk_weights: Any | None = None,
    *,
    bias: Any | None = None,
    slot_lut: Any | None = None,
    use_f16x2_lut: bool = False,
    x_per_slot: bool = False,
    write_per_slot: bool = False,
) -> "np.ndarray":
    """Uncoalesced per-token FP64-accumulated LUT2 MoE reference (exact ground truth!)."""
    np = _get_numpy()
    x64 = _quantize_x_as_dtype_f64(x)
    ids = _to_i32_np(topk_ids)
    if ids.ndim != 2:
        raise ValueError(f"topk_ids must be 2D (M, K), got {ids.shape}")
    m, k_slots = int(ids.shape[0]), int(ids.shape[1])
    d_out = int(pool.n_rows)
    d_in = int(pool.k_cols)
    e_pool = int(pool.num_experts)

    if x_per_slot:
        if x64.shape != (m, k_slots, d_in):
            raise ValueError(f"x_per_slot=True requires x shape ({m}, {k_slots}, {d_in}), got {x64.shape}")
    else:
        if x64.shape != (m, d_in):
            raise ValueError(f"x shape must be ({m}, {d_in}), got {x64.shape}")

    wts = _to_f64_np(topk_weights) if topk_weights is not None else None
    if wts is not None and wts.shape != (m, k_slots):
        raise ValueError(f"topk_weights shape must be ({m}, {k_slots}), got {wts.shape}")
    b64 = _to_f64_np(bias) if bias is not None else None
    lut_np = _to_i32_np(slot_lut).reshape(-1) if slot_lut is not None else None

    out = np.zeros((m, k_slots, d_out) if write_per_slot else (m, d_out), dtype=np.float64)
    w_cache: dict[int, Any] = {}

    for tok in range(m):
        for slot in range(k_slots):
            raw_e = int(ids[tok, slot])
            if raw_e < 0:
                continue
            eid = int(lut_np[raw_e]) if (lut_np is not None and raw_e < int(lut_np.shape[0])) else raw_e
            if eid < 0 or eid >= e_pool:
                continue
            w_e = w_cache.get(eid)
            if w_e is None:
                cb_src = pool.codebooks_f16x2 if use_f16x2_lut else pool.codebooks
                cb_e = cb_src[eid] if pool.codebook_per_expert else cb_src[0]
                w_e = _dequantize_lut2_expert_f64(
                    pool.codes_u32[eid],
                    pool.scales[eid],
                    cb_e,
                    d_out=d_out,
                    d_in=d_in,
                    group_size=int(pool.group_size),
                    use_f16x2_lut=use_f16x2_lut,
                )
                w_cache[eid] = w_e
            x_vec = x64[tok, slot] if x_per_slot else x64[tok]
            y_vec = w_e @ x_vec
            if b64 is not None:
                y_vec = y_vec + b64[eid]
            if wts is not None:
                y_vec = y_vec * float(wts[tok, slot])
            if write_per_slot:
                out[tok, slot] = y_vec
            else:
                out[tok] += y_vec
    return out.astype(np.float32)


def ref_uncoalesced_fp8_moe_f32(
    x: Any,
    weights_fp8_u8: Any,
    scales: Any,
    topk_ids: Any,
    topk_weights: Any | None = None,
    *,
    group_size: int | None = None,
    bias: Any | None = None,
    slot_lut: Any | None = None,
    x_per_slot: bool = False,
    write_per_slot: bool = False,
) -> "np.ndarray":
    """Uncoalesced per-token FP64-accumulated OCP FP8 E4M3fn MoE reference."""
    np = _get_numpy()
    x64 = _quantize_x_as_dtype_f64(x)
    w_u8 = _to_u8_np(weights_fp8_u8)
    sc64 = _to_f64_np(scales)
    ids = _to_i32_np(topk_ids)
    if w_u8.ndim != 3:
        raise ValueError(f"weights_fp8_u8 must be 3D (E, D_out, D_in), got {w_u8.shape}")
    e_pool, d_out, d_in = int(w_u8.shape[0]), int(w_u8.shape[1]), int(w_u8.shape[2])
    m, k_slots = int(ids.shape[0]), int(ids.shape[1])

    if sc64.ndim == 2:
        sc64 = sc64[:, :, None]
    n_groups = int(sc64.shape[2])
    eff_gs = d_in if (group_size is None or n_groups == 1) else int(group_size)
    wts = _to_f64_np(topk_weights) if topk_weights is not None else None
    b64 = _to_f64_np(bias) if bias is not None else None
    lut_np = _to_i32_np(slot_lut).reshape(-1) if slot_lut is not None else None
    fp8_lut = _get_fp8_e4m3_decode_lut().astype(np.float64)

    out = np.zeros((m, k_slots, d_out) if write_per_slot else (m, d_out), dtype=np.float64)
    w_cache: dict[int, Any] = {}

    for tok in range(m):
        for slot in range(k_slots):
            raw_e = int(ids[tok, slot])
            if raw_e < 0:
                continue
            eid = int(lut_np[raw_e]) if (lut_np is not None and raw_e < int(lut_np.shape[0])) else raw_e
            if eid < 0 or eid >= e_pool:
                continue
            w_e = w_cache.get(eid)
            if w_e is None:
                w_unit = fp8_lut[w_u8[eid]]
                if n_groups == 1:
                    w_e = w_unit * sc64[eid, :, 0:1]
                else:
                    w_e = np.empty((d_out, d_in), dtype=np.float64)
                    for g in range(n_groups):
                        c0 = g * eff_gs
                        c1 = min(c0 + eff_gs, d_in)
                        w_e[:, c0:c1] = w_unit[:, c0:c1] * sc64[eid, :, g : g + 1]
                w_cache[eid] = w_e
            x_vec = x64[tok, slot] if x_per_slot else x64[tok]
            y_vec = w_e @ x_vec
            if b64 is not None:
                y_vec = y_vec + b64[eid]
            if wts is not None:
                y_vec = y_vec * float(wts[tok, slot])
            if write_per_slot:
                out[tok, slot] = y_vec
            else:
                out[tok] += y_vec
    return out.astype(np.float32)


def _silu_f64_np(x: "np.ndarray") -> "np.ndarray":
    np = _get_numpy()
    xc = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-xc))


def ref_swiglu_lut2_moe_f32(
    x: Any,
    gate_pool: Any,
    up_pool: Any,
    down_pool: Any,
    topk_ids: Any,
    topk_weights: Any,
    *,
    use_f16x2_lut: bool = False,
) -> "np.ndarray":
    """Exact uncoalesced per-token SwiGLU LUT2 MoE reference (`SiLU(x W_g^T) * (x W_u^T) @ W_d^T`)."""
    np = _get_numpy()
    h_gate = ref_uncoalesced_lut2_moe_f32(
        x, gate_pool, topk_ids, None, use_f16x2_lut=use_f16x2_lut, write_per_slot=True
    )
    h_up = ref_uncoalesced_lut2_moe_f32(
        x, up_pool, topk_ids, None, use_f16x2_lut=use_f16x2_lut, write_per_slot=True
    )
    h_mid = (_silu_f64_np(h_gate.astype(np.float64)) * h_up.astype(np.float64)).astype(np.float32)
    return ref_uncoalesced_lut2_moe_f32(
        h_mid,
        down_pool,
        topk_ids,
        topk_weights,
        use_f16x2_lut=use_f16x2_lut,
        x_per_slot=True,
        write_per_slot=False,
    )


# =============================================================================
# Section 5: BatchedMoEExpertCoalescerEngine (Zero-Sync GPU + CPU + Runtime Hook)
# =============================================================================
class BatchedMoEExpertCoalescerEngine:
    """Zero-sync GPU Radix Expert Coalescer + Grouped `M`-Token LUT2/FP8 MoE `.cubin` Engine.

    Features:
      - Zero host syncs on CUDA (`CUDAGraph`-capture and replay safe!).
      - Fail-closed `0 B` local-memory spill enforcement on both `sm_120a` and `sm_121a`.
      - Direct compatibility with Wave 37F `PackedLUT2BitMoEExpertPool` and Wave 38C `.hlx_lut2`
        `DualStageLUT2ProjectionPool` (Stage-1 LUT2 + Stage-2 LUT2 + Warm FP8).
      - Automatic bit-faithful CPU reference fallback when `CUDA_VISIBLE_DEVICES=""` or tensors on CPU.
      - Live telemetry (`mean_dedup_factor`, `dram_bytes_saved_pct`, `cubin_launches`) and drop-in
        `attach_to_qwen4_runtime(runtime)` wiring adapter.
    """

    def __init__(
        self,
        *,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        default_arch: str = ARCH_RTX5090,
        profile: MoECoalescerSiliconProfile | None = None,
        enforce_zero_spill: bool = True,
    ) -> None:
        self.profile: MoECoalescerSiliconProfile = (
            profile if profile is not None else select_moe_coalescer_profile(default_arch)
        )
        self.default_arch: str = self.profile.arch
        self.enforce_zero_spill: bool = bool(enforce_zero_spill)
        self.assembler = BlackwellPTXAssembler(
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
            default_arch=self.default_arch,
        )
        self.executor = DirectCUDADriverExecutor(assembler=self.assembler)

        self._lock = threading.Lock()
        self._compiled: dict[tuple[str, str], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str], LoadedCubinKernel] = {}
        self._scratch_by_device: dict[str, CoalescedMoEScratchBuffers] = {}

        # Telemetry counters (CPU counters + optional GPU atomic mirror polled outside hot loop)
        self._cubin_launches: int = 0
        self._coalesce_launches: int = 0
        self._grouped_lut2_launches: int = 0
        self._grouped_fp8_launches: int = 0
        self._cpu_fallback_calls: int = 0
        self._cpu_pairs_total: int = 0
        self._cpu_unique_total: int = 0
        self._naive_dram_bytes: int = 0
        self._coalesced_dram_bytes: int = 0
        self._last_weight_bytes_per_expert: int = 0
        self._attached_runtime_info: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # Architecture Resolution, Compilation, & Loading
    # -------------------------------------------------------------------------
    def resolve_runtime_arch(self, *, device_ordinal: int = 0) -> str:
        """Detect live GPU compute capability (`sm_120a` vs `sm_121a`), falling back to `default_arch`."""
        try:
            if self.executor.is_cuda_execution_allowed():
                info = self.executor.probe_driver(query_devices=True)
                if info.compute_capability is not None:
                    return select_moe_coalescer_profile(
                        compute_capability=info.compute_capability
                    ).arch
        except Exception:
            pass
        return self.default_arch

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool | None = None,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Assemble one Wave 41C kernel via `ptxas` with fail-closed zero-spill verification."""
        if kernel_name not in _MOE_COALESCER_KERNEL_SET:
            raise ValueError(
                f"Unknown kernel {kernel_name!r}; expected one of {MOE_COALESCER_KERNELS}"
            )
        eff_arch = str(arch or self.default_arch).strip().lower()
        eff_zero_spill = (
            self.enforce_zero_spill if enforce_zero_spill is None else bool(enforce_zero_spill)
        )
        key = (kernel_name, eff_arch)
        if use_cache:
            with self._lock:
                cached = self._compiled.get(key)
                if cached is not None:
                    return cached

        prof = select_moe_coalescer_profile(eff_arch)
        ptx_src = emit_moe_coalescer_kernel_ptx(
            kernel_name,
            arch=eff_arch,
            ptx_version=prof.ptx_version,
        )
        art = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            arch=eff_arch,
            kernel_name=kernel_name,
            max_registers=prof.max_registers_hint,
            enforce_zero_spill=eff_zero_spill,
            use_cache=use_cache,
        )
        with self._lock:
            self._compiled[key] = art
        return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool | None = None,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile and zero-spill verify all 3 Wave 41C `.cubin` kernels for `arch`."""
        return {
            name: self.compile_kernel(
                name,
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            for name in MOE_COALESCER_KERNELS
        }

    def ensure_loaded(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        device_ordinal: int = 0,
    ) -> LoadedCubinKernel:
        """Compile (with SHA-256 disk cache) and load `kernel_name` via native CUDA Driver API."""
        eff_arch = str(arch or self.resolve_runtime_arch(device_ordinal=device_ordinal)).strip().lower()
        key = (kernel_name, eff_arch)
        with self._lock:
            existing = self._loaded.get(key)
            if existing is not None:
                return existing
        art = self.compile_kernel(kernel_name, arch=eff_arch)
        loaded = self.executor.load_cubin(art, kernel_name=kernel_name, device_ordinal=device_ordinal)
        with self._lock:
            self._loaded[key] = loaded
        return loaded

    def warmup(
        self,
        *,
        device_ordinal: int = 0,
        arch: str | None = None,
    ) -> dict[str, Any]:
        """Pre-compile and (if CUDA is active) load all 3 `.cubin` kernels and allocate scratch."""
        eff_arch = str(arch or self.resolve_runtime_arch(device_ordinal=device_ordinal)).strip().lower()
        self.profile = select_moe_coalescer_profile(eff_arch)
        self.default_arch = eff_arch
        artifacts = self.compile_all(arch=eff_arch)
        loaded_ok = False
        if self.executor.is_cuda_execution_allowed():
            torch = _get_torch()
            if torch.cuda.is_available():
                for name in MOE_COALESCER_KERNELS:
                    self.ensure_loaded(name, arch=eff_arch, device_ordinal=device_ordinal)
                self._get_or_alloc_scratch(torch.device(f"cuda:{device_ordinal}"))
                loaded_ok = True
        return {
            "arch": eff_arch,
            "profile": self.profile.to_dict(),
            "cuda_loaded": loaded_ok,
            "zero_spill_verified": all(a.stats.zero_spill for a in artifacts.values()),
            "kernels": {k: v.summary() for k, v in artifacts.items()},
        }

    def _get_or_alloc_scratch(
        self,
        device: Any,
        *,
        min_out_f32_shape: tuple[int, ...] | None = None,
    ) -> CoalescedMoEScratchBuffers:
        dev_key = str(device)
        with self._lock:
            sc = self._scratch_by_device.get(dev_key)
            if sc is None:
                sc = CoalescedMoEScratchBuffers.allocate(
                    max_pairs=MAX_PAIRS,
                    device=device,
                    out_f32_shape=min_out_f32_shape,
                )
                self._scratch_by_device[dev_key] = sc
                return sc
        if min_out_f32_shape is not None:
            torch = _get_torch()
            need_numel = 1
            for d in min_out_f32_shape:
                need_numel *= int(d)
            if sc.out_f32 is None or int(sc.out_f32.numel()) < need_numel:
                sc.out_f32 = torch.empty((need_numel,), dtype=torch.float32, device=device)
        return sc

    # -------------------------------------------------------------------------
    # Kernel 1: Zero-Sync GPU Radix Expert Coalescer (`hlx_moe_radix_coalesce_u32`)
    # -------------------------------------------------------------------------
    def coalesce_experts(
        self,
        topk_ids: Any,
        num_experts: int,
        *,
        slot_lut: Any | None = None,
        slot_e_limit: int | None = None,
        zero_out_f32: Any | None = None,
        scratch: CoalescedMoEScratchBuffers | None = None,
        record_gpu_telemetry: bool = True,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> CoalescedExpertPlan:
        """Coalesce `topk_ids[M, K]` into compact unique experts & sorted `(tok, slot)` lists.

        100% ZERO host syncs on CUDA (`CUDAGraph`-capturable!). Optionally fuses FP32 output
        buffer zeroing (`zero_out_f32`) right inside the same `.cubin` launch!
        """
        e = int(num_experts)
        if e < 1 or e > MAX_EXPERTS:
            raise ValueError(f"num_experts must be in [1, {MAX_EXPERTS}], got {e}")

        if not self.executor._should_dispatch_cuda(topk_ids, slot_lut, backend=backend):
            if zero_out_f32 is not None:
                if _is_torch_tensor(zero_out_f32):
                    zero_out_f32.zero_()
                else:
                    zero_out_f32.fill(0)
            plan = ref_moe_radix_coalesce_u32(
                topk_ids,
                e,
                slot_lut=slot_lut,
                slot_e_limit=slot_e_limit,
            )
            self._cpu_fallback_calls += 1
            self._coalesce_launches += 1
            if plan.cpu_total_valid is not None and plan.cpu_num_unique is not None:
                self._cpu_pairs_total += int(plan.cpu_total_valid)
                self._cpu_unique_total += int(plan.cpu_num_unique)
            return plan

        torch = _get_torch()
        if topk_ids.ndim != 2:
            raise ValueError(f"topk_ids must be 2D (M, K), got {tuple(topk_ids.shape)}")
        m, k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
        if m < 1 or m > MAX_TOKENS:
            raise ValueError(f"M={m} out of supported range [1, {MAX_TOKENS}]")
        if k < 1 or k > MAX_TOP_K:
            raise ValueError(f"K={k} out of supported range [1, {MAX_TOP_K}]")
        max_pairs = m * k

        dev = topk_ids.device
        ids_i32 = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(device=dev, dtype=torch.int32).contiguous()
        )
        lut_ptr = 0
        eff_limit = min(MAX_EXPERTS, int(slot_e_limit) if slot_e_limit is not None else e)
        if slot_lut is not None:
            lut_t = (
                slot_lut
                if (_is_torch_tensor(slot_lut) and slot_lut.device == dev and slot_lut.dtype == torch.int32 and slot_lut.is_contiguous())
                else torch.as_tensor(slot_lut, device=dev, dtype=torch.int32).contiguous()
            )
            if int(lut_t.numel()) < e:
                raise ValueError(f"slot_lut numel {int(lut_t.numel())} < num_experts {e}")
            lut_ptr = int(lut_t.data_ptr())
        else:
            lut_t = None

        z_ptr = 0
        z_elems = 0
        if zero_out_f32 is not None:
            if not (
                _is_torch_tensor(zero_out_f32)
                and zero_out_f32.device == dev
                and zero_out_f32.dtype == torch.float32
                and zero_out_f32.is_contiguous()
            ):
                raise ValueError("zero_out_f32 must be a contiguous CUDA float32 tensor on the same device")
            z_ptr = int(zero_out_f32.data_ptr())
            z_elems = int(zero_out_f32.numel())

        sc = scratch if scratch is not None else self._get_or_alloc_scratch(dev)
        if sc.max_pairs < max_pairs:
            raise ValueError(f"scratch.max_pairs ({sc.max_pairs}) < M*K ({max_pairs})")

        uniq_v = sc.unique_experts[:max_pairs]
        offs_v = sc.expert_offsets[: max_pairs + 1]
        nuniq_v = sc.num_unique
        st_v = sc.sorted_token_idx[:max_pairs]
        ss_v = sc.sorted_slot_idx[:max_pairs]
        tel_ptr = int(sc.gpu_telemetry.data_ptr()) if record_gpu_telemetry else 0

        loaded = self.ensure_loaded(COALESCE_KERNEL_NAME, device_ordinal=dev.index or 0)
        args = (
            ctypes.c_uint64(int(ids_i32.data_ptr())),
            ctypes.c_uint64(lut_ptr),
            ctypes.c_uint64(int(uniq_v.data_ptr())),
            ctypes.c_uint64(int(offs_v.data_ptr())),
            ctypes.c_uint64(int(nuniq_v.data_ptr())),
            ctypes.c_uint64(int(st_v.data_ptr())),
            ctypes.c_uint64(int(ss_v.data_ptr())),
            ctypes.c_uint64(tel_ptr),
            ctypes.c_uint64(z_ptr),
            ctypes.c_uint32(z_elems),
            ctypes.c_uint32(m),
            ctypes.c_uint32(k),
            ctypes.c_uint32(e),
            ctypes.c_uint32(eff_limit),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(1, 1, 1),
            block=(256, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=synchronize,
        )
        self._cubin_launches += 1
        self._coalesce_launches += 1
        # Keep temporary references alive until launch completes
        _ = lut_t

        return CoalescedExpertPlan(
            unique_experts=uniq_v,
            expert_offsets=offs_v,
            num_unique=nuniq_v,
            sorted_token_idx=st_v,
            sorted_slot_idx=ss_v,
            m_tokens=m,
            top_k=k,
            num_experts=e,
            max_pairs=max_pairs,
            max_unique_ctas=min(eff_limit, max_pairs),
            is_cuda=True,
        )

    # -------------------------------------------------------------------------
    # Kernel 2: Grouped M-Token Coalesced LUT2 MoE (`hlx_grouped_lut2_moe_coalesced_f32`)
    # -------------------------------------------------------------------------
    def grouped_lut2_moe_forward(
        self,
        x: Any,
        pool: Any,
        topk_ids: Any,
        topk_weights: Any | None = None,
        *,
        plan: CoalescedExpertPlan | None = None,
        slot_lut: Any | None = None,
        num_logical_experts: int | None = None,
        bias: Any | None = None,
        out: Any | None = None,
        use_f16x2_lut: bool | None = None,
        x_per_slot: bool = False,
        write_per_slot: bool = False,
        accum_out: bool = False,
        warps_per_cta: int | None = None,
        scratch: CoalescedMoEScratchBuffers | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute grouped `M`-token coalesced LUT2 MoE with single-load weight reuse across tokens."""
        eff_f16x2 = self.profile.prefer_f16x2_lut if use_f16x2_lut is None else bool(use_f16x2_lut)
        d_out = int(pool.n_rows)
        d_in = int(pool.k_cols)
        k_u32 = int(pool.k_u32)
        group_size = int(pool.group_size)
        n_groups = int(pool.n_groups)
        e_pool = int(pool.num_experts)
        e_logical = int(num_logical_experts) if num_logical_experts is not None else e_pool

        scale_elem = 2 if str(pool.scale_dtype).lower() == "fp16" else 4
        w_bytes_per_exp = d_out * k_u32 * 4 + d_out * n_groups * scale_elem + (64 if eff_f16x2 else 128)
        self._last_weight_bytes_per_expert = w_bytes_per_exp

        if not self.executor._should_dispatch_cuda(x, pool.codes_u32, topk_ids, backend=backend):
            if plan is None:
                plan = self.coalesce_experts(
                    topk_ids,
                    e_logical,
                    slot_lut=slot_lut,
                    slot_e_limit=e_pool,
                    backend="cpu",
                )
            y_np = ref_uncoalesced_lut2_moe_f32(
                x,
                pool,
                topk_ids,
                topk_weights,
                bias=bias,
                slot_lut=slot_lut,
                use_f16x2_lut=eff_f16x2,
                x_per_slot=x_per_slot,
                write_per_slot=write_per_slot,
            )
            if plan.cpu_total_valid is not None and plan.cpu_num_unique is not None:
                self._naive_dram_bytes += int(plan.cpu_total_valid) * w_bytes_per_exp
                self._coalesced_dram_bytes += int(plan.cpu_num_unique) * w_bytes_per_exp
            self._grouped_lut2_launches += 1
            if _is_torch_tensor(x):
                torch = _get_torch()
                y_t = torch.from_numpy(y_np.copy()).to(device=x.device, dtype=torch.float32)
                if out is not None:
                    if accum_out:
                        out.add_(y_t.to(dtype=out.dtype))
                    else:
                        out.copy_(y_t.to(dtype=out.dtype))
                    return out
                return y_t.to(dtype=x.dtype) if x.dtype in (torch.float16, torch.bfloat16) else y_t
            if out is not None:
                if accum_out:
                    out[...] = out + y_np
                else:
                    out[...] = y_np
                return out
            return y_np

        torch = _get_torch()
        dev = x.device if _is_torch_tensor(x) else pool.codes_u32.device
        m, k_slots = int(topk_ids.shape[0]), int(topk_ids.shape[1])

        if x_per_slot:
            if tuple(x.shape) != (m, k_slots, d_in):
                raise ValueError(f"x_per_slot=True requires x shape ({m}, {k_slots}, {d_in}), got {tuple(x.shape)}")
        else:
            if tuple(x.shape) != (m, d_in):
                raise ValueError(f"x shape must be ({m}, {d_in}), got {tuple(x.shape)}")

        sc = scratch if scratch is not None else self._get_or_alloc_scratch(dev)
        out_shape = (m, k_slots, d_out) if write_per_slot else (m, d_out)
        need_cast = False
        need_zero_out = False
        if out is not None:
            if tuple(out.shape) != out_shape:
                raise ValueError(f"out shape {tuple(out.shape)} must match {out_shape}")
            if out.dtype == torch.float32 and out.is_contiguous() and out.device == dev:
                out_f32 = out
                need_zero_out = not accum_out and not write_per_slot
            else:
                need_cast = True
                need_n = 1
                for d in out_shape:
                    need_n *= d
                if sc.out_f32 is None or int(sc.out_f32.numel()) < need_n:
                    sc.out_f32 = torch.empty((need_n,), dtype=torch.float32, device=dev)
                out_f32 = sc.out_f32[:need_n].view(*out_shape)
                if accum_out:
                    out_f32.copy_(out.to(dtype=torch.float32))
                else:
                    need_zero_out = not write_per_slot
        else:
            out_f32 = torch.empty(out_shape, dtype=torch.float32, device=dev)
            need_zero_out = not write_per_slot
            if _is_torch_tensor(x) and x.dtype in (torch.bfloat16, torch.float16):
                out = torch.empty(out_shape, dtype=x.dtype, device=dev)
                need_cast = True
            else:
                out = out_f32

        if plan is None:
            plan = self.coalesce_experts(
                topk_ids,
                e_logical,
                slot_lut=slot_lut,
                slot_e_limit=e_pool,
                zero_out_f32=out_f32 if need_zero_out else None,
                scratch=sc,
                backend="cuda",
                stream=stream,
                synchronize=False,
            )
            need_zero_out = False

        if need_zero_out:
            out_f32.zero_()

        x_c = x.contiguous() if x.device == dev else x.to(device=dev).contiguous()
        if x_c.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            x_c = x_c.to(dtype=torch.float32).contiguous()

        if d_in < 2 or (d_in % 2) != 0:
            raise ValueError(f"LUT2 kernel requires even d_in >= 2, got {d_in}")
        codes_c = pool.codes_u32 if pool.codes_u32.is_contiguous() else pool.codes_u32.contiguous()
        scales_c = pool.scales if pool.scales.is_contiguous() else pool.scales.contiguous()
        cb_raw = pool.codebooks_f16x2 if eff_f16x2 else pool.codebooks
        cb_c = cb_raw if cb_raw.is_contiguous() else cb_raw.contiguous()
        if codes_c.device != dev or scales_c.device != dev or cb_c.device != dev:
            raise ValueError(
                f"Pool tensors must reside on {dev}; got codes={codes_c.device}, scales={scales_c.device}, cb={cb_c.device}"
            )
        if not plan.is_cuda or plan.unique_experts.device != dev:
            raise ValueError(f"CoalescedExpertPlan must reside on {dev}")

        flags = 0
        if x_c.dtype == torch.bfloat16:
            flags |= FLAG_IO_BF16
        elif x_c.dtype == torch.float16:
            flags |= FLAG_IO_F16
        if scales_c.dtype == torch.float16:
            flags |= FLAG_SCALE_F16
        if pool.codebook_per_expert:
            flags |= FLAG_CODEBOOK_PER_EXPERT
        if n_groups == 1:
            flags |= FLAG_PER_ROW_SCALE
        if (d_in % 64) == 0 and ((group_size % 64) == 0 or n_groups == 1):
            flags |= FLAG_VEC64_ALIGNED
        if (d_in % 16) == 0 and ((group_size % 16) == 0 or n_groups == 1):
            flags |= FLAG_U32_ALIGNED
        if eff_f16x2:
            flags |= FLAG_LUT_F16X2
        if x_per_slot:
            flags |= FLAG_X_PER_SLOT
        if write_per_slot:
            flags |= FLAG_WRITE_PER_SLOT

        wts_ptr = 0
        wts_c = None
        if topk_weights is not None:
            wts_c = (
                topk_weights
                if (_is_torch_tensor(topk_weights) and topk_weights.device == dev and topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
                else torch.as_tensor(topk_weights, device=dev, dtype=torch.float32).contiguous()
            )
            if tuple(wts_c.shape) != (m, k_slots):
                raise ValueError(f"topk_weights shape must be ({m}, {k_slots}), got {tuple(wts_c.shape)}")
            wts_ptr = int(wts_c.data_ptr())
            flags |= FLAG_HAS_WEIGHTS

        bias_ptr = 0
        bias_c = None
        if bias is not None:
            bias_c = (
                bias
                if (_is_torch_tensor(bias) and bias.device == dev and bias.dtype == torch.float32 and bias.is_contiguous())
                else torch.as_tensor(bias, device=dev, dtype=torch.float32).contiguous()
            )
            bias_ptr = int(bias_c.data_ptr())
            flags |= FLAG_HAS_BIAS

        if warps_per_cta is not None:
            wpc = int(warps_per_cta)
        else:
            wpc = int(self.profile.warps_per_cta_lut2)
            if d_out <= 256 and wpc > 4 and self.profile.sm_count >= 100:
                wpc = 4
        wpc = max(1, min(8, wpc))
        rows_per_cta = wpc * ROWS_PER_WARP
        grid_x = (d_out + rows_per_cta - 1) // rows_per_cta
        grid_y = max(1, int(plan.max_unique_ctas))
        z_cap = min(int(self.profile.max_grid_z), 2 if grid_y >= 64 else 4)
        grid_z = min(max(1, z_cap), max(1, (m + TOKEN_TILE_M - 1) // TOKEN_TILE_M))
        loaded = self.ensure_loaded(GROUPED_LUT2_KERNEL_NAME, device_ordinal=dev.index or 0)
        g_shift = _pow2_shift_or_sentinel(group_size)

        args = (
            ctypes.c_uint64(int(x_c.data_ptr())),
            ctypes.c_uint64(int(codes_c.data_ptr())),
            ctypes.c_uint64(int(scales_c.data_ptr())),
            ctypes.c_uint64(int(cb_c.data_ptr())),
            ctypes.c_uint32(k_u32),
            ctypes.c_uint64(int(plan.unique_experts.data_ptr())),
            ctypes.c_uint64(int(plan.expert_offsets.data_ptr())),
            ctypes.c_uint64(int(plan.num_unique.data_ptr())),
            ctypes.c_uint64(int(plan.sorted_token_idx.data_ptr())),
            ctypes.c_uint64(int(plan.sorted_slot_idx.data_ptr())),
            ctypes.c_uint64(wts_ptr),
            ctypes.c_uint64(bias_ptr),
            ctypes.c_uint64(int(out_f32.data_ptr())),
            ctypes.c_uint32(d_out),
            ctypes.c_uint32(d_in),
            ctypes.c_uint32(k_slots),
            ctypes.c_uint32(group_size),
            ctypes.c_uint32(g_shift),
            ctypes.c_uint32(n_groups),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, grid_z),
            block=(wpc * 32, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=synchronize and not need_cast,
        )
        self._cubin_launches += 1
        self._grouped_lut2_launches += 1

        if need_cast and out is not None:
            out.copy_(out_f32)
            if synchronize:
                self.executor.synchronize_stream(stream)
        _ = (wts_c, bias_c)
        return out

    # -------------------------------------------------------------------------
    # Kernel 3: Grouped M-Token Coalesced FP8 E4M3fn MoE (`hlx_grouped_fp8_moe_coalesced_f32`)
    # -------------------------------------------------------------------------
    def grouped_fp8_moe_forward(
        self,
        x: Any,
        weights_fp8_u8: Any,
        scales: Any,
        topk_ids: Any,
        topk_weights: Any | None = None,
        *,
        plan: CoalescedExpertPlan | None = None,
        slot_lut: Any | None = None,
        num_logical_experts: int | None = None,
        group_size: int | None = None,
        bias: Any | None = None,
        out: Any | None = None,
        x_per_slot: bool = False,
        write_per_slot: bool = False,
        accum_out: bool = False,
        warps_per_cta: int | None = None,
        scratch: CoalescedMoEScratchBuffers | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute grouped `M`-token coalesced OCP FP8 E4M3fn MoE with single-load weight reuse."""
        e_pool = int(weights_fp8_u8.shape[0])
        d_out = int(weights_fp8_u8.shape[1])
        d_in = int(weights_fp8_u8.shape[2])
        e_logical = int(num_logical_experts) if num_logical_experts is not None else e_pool
        n_groups = 1 if len(scales.shape) == 2 else int(scales.shape[2])
        eff_gs = d_in if (group_size is None or n_groups == 1) else int(group_size)
        scale_elem = 2 if (getattr(scales, "dtype", None) is not None and "16" in str(scales.dtype)) else 4
        w_bytes_per_exp = d_out * d_in + d_out * n_groups * scale_elem
        self._last_weight_bytes_per_expert = w_bytes_per_exp

        if not self.executor._should_dispatch_cuda(x, weights_fp8_u8, topk_ids, backend=backend):
            if plan is None:
                plan = self.coalesce_experts(
                    topk_ids,
                    e_logical,
                    slot_lut=slot_lut,
                    slot_e_limit=e_pool,
                    backend="cpu",
                )
            y_np = ref_uncoalesced_fp8_moe_f32(
                x,
                weights_fp8_u8,
                scales,
                topk_ids,
                topk_weights,
                group_size=eff_gs,
                bias=bias,
                slot_lut=slot_lut,
                x_per_slot=x_per_slot,
                write_per_slot=write_per_slot,
            )
            if plan.cpu_total_valid is not None and plan.cpu_num_unique is not None:
                self._naive_dram_bytes += int(plan.cpu_total_valid) * w_bytes_per_exp
                self._coalesced_dram_bytes += int(plan.cpu_num_unique) * w_bytes_per_exp
            self._grouped_fp8_launches += 1
            if _is_torch_tensor(x):
                torch = _get_torch()
                y_t = torch.from_numpy(y_np.copy()).to(device=x.device, dtype=torch.float32)
                if out is not None:
                    if accum_out:
                        out.add_(y_t.to(dtype=out.dtype))
                    else:
                        out.copy_(y_t.to(dtype=out.dtype))
                    return out
                return y_t.to(dtype=x.dtype) if x.dtype in (torch.float16, torch.bfloat16) else y_t
            if out is not None:
                if accum_out:
                    out[...] = out + y_np
                else:
                    out[...] = y_np
                return out
            return y_np

        torch = _get_torch()
        dev = x.device if _is_torch_tensor(x) else weights_fp8_u8.device
        m, k_slots = int(topk_ids.shape[0]), int(topk_ids.shape[1])

        sc = scratch if scratch is not None else self._get_or_alloc_scratch(dev)
        out_shape = (m, k_slots, d_out) if write_per_slot else (m, d_out)
        need_cast = False
        need_zero_out = False
        if out is not None:
            if tuple(out.shape) != out_shape:
                raise ValueError(f"out shape {tuple(out.shape)} must match {out_shape}")
            if out.dtype == torch.float32 and out.is_contiguous() and out.device == dev:
                out_f32 = out
                need_zero_out = not accum_out and not write_per_slot
            else:
                need_cast = True
                need_n = 1
                for d in out_shape:
                    need_n *= d
                if sc.out_f32 is None or int(sc.out_f32.numel()) < need_n:
                    sc.out_f32 = torch.empty((need_n,), dtype=torch.float32, device=dev)
                out_f32 = sc.out_f32[:need_n].view(*out_shape)
                if accum_out:
                    out_f32.copy_(out.to(dtype=torch.float32))
                else:
                    need_zero_out = not write_per_slot
        else:
            out_f32 = torch.empty(out_shape, dtype=torch.float32, device=dev)
            need_zero_out = not write_per_slot
            if _is_torch_tensor(x) and x.dtype in (torch.bfloat16, torch.float16):
                out = torch.empty(out_shape, dtype=x.dtype, device=dev)
                need_cast = True
            else:
                out = out_f32

        if plan is None:
            plan = self.coalesce_experts(
                topk_ids,
                e_logical,
                slot_lut=slot_lut,
                slot_e_limit=e_pool,
                zero_out_f32=out_f32 if need_zero_out else None,
                scratch=sc,
                backend="cuda",
                stream=stream,
                synchronize=False,
            )
            need_zero_out = False

        if need_zero_out:
            out_f32.zero_()

        if x_per_slot:
            if tuple(x.shape) != (m, k_slots, d_in):
                raise ValueError(f"x_per_slot=True requires x shape ({m}, {k_slots}, {d_in}), got {tuple(x.shape)}")
        else:
            if tuple(x.shape) != (m, d_in):
                raise ValueError(f"x shape must be ({m}, {d_in}), got {tuple(x.shape)}")

        x_c = x.contiguous() if x.device == dev else x.to(device=dev).contiguous()
        if x_c.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            x_c = x_c.to(dtype=torch.float32).contiguous()

        w_c = (
            weights_fp8_u8.view(torch.uint8).contiguous()
            if weights_fp8_u8.dtype != torch.uint8
            else weights_fp8_u8.contiguous()
        )
        sc_c = scales.contiguous()
        if sc_c.dtype not in (torch.float16, torch.float32):
            sc_c = sc_c.to(dtype=torch.float32).contiguous()
        if w_c.device != dev or sc_c.device != dev or not plan.is_cuda or plan.unique_experts.device != dev:
            raise ValueError(f"FP8 weights, scales, and plan must reside on {dev}")

        flags = 0
        if x_c.dtype == torch.bfloat16:
            flags |= FLAG_IO_BF16
        elif x_c.dtype == torch.float16:
            flags |= FLAG_IO_F16
        if sc_c.dtype == torch.float16:
            flags |= FLAG_SCALE_F16
        if n_groups == 1:
            flags |= FLAG_PER_ROW_SCALE
        if (d_in % 16) == 0 and ((eff_gs % 16) == 0 or n_groups == 1):
            flags |= FLAG_VEC64_ALIGNED
        if x_per_slot:
            flags |= FLAG_X_PER_SLOT
        if write_per_slot:
            flags |= FLAG_WRITE_PER_SLOT

        wts_ptr = 0
        wts_c = None
        if topk_weights is not None:
            wts_c = (
                topk_weights
                if (_is_torch_tensor(topk_weights) and topk_weights.device == dev and topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
                else torch.as_tensor(topk_weights, device=dev, dtype=torch.float32).contiguous()
            )
            wts_ptr = int(wts_c.data_ptr())
            flags |= FLAG_HAS_WEIGHTS

        bias_ptr = 0
        bias_c = None
        if bias is not None:
            bias_c = (
                bias
                if (_is_torch_tensor(bias) and bias.device == dev and bias.dtype == torch.float32 and bias.is_contiguous())
                else torch.as_tensor(bias, device=dev, dtype=torch.float32).contiguous()
            )
            bias_ptr = int(bias_c.data_ptr())
            flags |= FLAG_HAS_BIAS

        if warps_per_cta is not None:
            wpc = int(warps_per_cta)
        else:
            wpc = int(self.profile.warps_per_cta_fp8)
            if d_out <= 256 and wpc > 4 and self.profile.sm_count >= 100:
                wpc = 4
        wpc = max(1, min(8, wpc))
        rows_per_cta = wpc * ROWS_PER_WARP
        grid_x = (d_out + rows_per_cta - 1) // rows_per_cta
        grid_y = max(1, int(plan.max_unique_ctas))
        z_cap = min(int(self.profile.max_grid_z), 2 if grid_y >= 64 else 4)
        grid_z = min(max(1, z_cap), max(1, (m + TOKEN_TILE_M - 1) // TOKEN_TILE_M))
        loaded = self.ensure_loaded(GROUPED_FP8_KERNEL_NAME, device_ordinal=dev.index or 0)
        g_shift = _pow2_shift_or_sentinel(eff_gs)

        args = (
            ctypes.c_uint64(int(x_c.data_ptr())),
            ctypes.c_uint64(int(w_c.data_ptr())),
            ctypes.c_uint64(int(sc_c.data_ptr())),
            ctypes.c_uint64(int(plan.unique_experts.data_ptr())),
            ctypes.c_uint64(int(plan.expert_offsets.data_ptr())),
            ctypes.c_uint64(int(plan.num_unique.data_ptr())),
            ctypes.c_uint64(int(plan.sorted_token_idx.data_ptr())),
            ctypes.c_uint64(int(plan.sorted_slot_idx.data_ptr())),
            ctypes.c_uint64(wts_ptr),
            ctypes.c_uint64(bias_ptr),
            ctypes.c_uint64(int(out_f32.data_ptr())),
            ctypes.c_uint32(d_out),
            ctypes.c_uint32(d_in),
            ctypes.c_uint32(k_slots),
            ctypes.c_uint32(eff_gs),
            ctypes.c_uint32(g_shift),
            ctypes.c_uint32(n_groups),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, grid_z),
            block=(wpc * 32, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=synchronize and not need_cast,
        )
        self._cubin_launches += 1
        self._grouped_fp8_launches += 1

        if need_cast and out is not None:
            out.copy_(out_f32)
            if synchronize:
                self.executor.synchronize_stream(stream)
        _ = (wts_c, bias_c)
        return out

    # -------------------------------------------------------------------------
    # Wave 38C `.hlx_lut2` Dual-Stage + Warm FP8 Multi-Tier Coalesced Forward
    # -------------------------------------------------------------------------
    def grouped_dual_stage_lut2_pool_forward(
        self,
        x: Any,
        dual_pool: Any,
        topk_ids: Any,
        topk_weights: Any | None = None,
        *,
        out: Any | None = None,
        use_f16x2_lut: bool | None = None,
        x_per_slot: bool = False,
        write_per_slot: bool = False,
        scratch: CoalescedMoEScratchBuffers | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Zero-sync coalesced forward over Wave 38C `DualStageLUT2ProjectionPool` (S1 + S2 + FP8)."""
        e_logical = int(dual_pool.num_experts)
        has_s1 = dual_pool.stage1_pool is not None and int(dual_pool.stage1_pool.num_experts) > 0
        has_s2 = dual_pool.stage2_pool is not None and int(dual_pool.stage2_pool.num_experts) > 0
        has_fp8 = (
            dual_pool.warm_fp8_weights_u8 is not None
            and int(dual_pool.warm_fp8_weights_u8.shape[0]) > 0
        )

        acc = out
        accum = False
        if has_s1:
            acc = self.grouped_lut2_moe_forward(
                x,
                dual_pool.stage1_pool,
                topk_ids,
                topk_weights,
                slot_lut=dual_pool.stage1_slot_lut,
                num_logical_experts=e_logical,
                out=acc,
                use_f16x2_lut=use_f16x2_lut,
                x_per_slot=x_per_slot,
                write_per_slot=write_per_slot,
                accum_out=False,
                scratch=scratch,
                backend=backend,
                stream=stream,
                synchronize=synchronize and not has_s2 and not has_fp8,
            )
            accum = True

        if has_s2:
            acc = self.grouped_lut2_moe_forward(
                x,
                dual_pool.stage2_pool,
                topk_ids,
                topk_weights,
                slot_lut=dual_pool.stage2_slot_lut,
                num_logical_experts=e_logical,
                out=acc,
                use_f16x2_lut=use_f16x2_lut,
                x_per_slot=x_per_slot,
                write_per_slot=write_per_slot,
                accum_out=accum,
                scratch=scratch,
                backend=backend,
                stream=stream,
                synchronize=synchronize and not has_fp8,
            )
            accum = True

        if has_fp8:
            acc = self.grouped_fp8_moe_forward(
                x,
                dual_pool.warm_fp8_weights_u8,
                dual_pool.warm_fp8_scales_f32,
                topk_ids,
                topk_weights,
                slot_lut=dual_pool.warm_fp8_slot_lut,
                num_logical_experts=e_logical,
                out=acc,
                x_per_slot=x_per_slot,
                write_per_slot=write_per_slot,
                accum_out=accum,
                scratch=scratch,
                backend=backend,
                stream=stream,
                synchronize=synchronize,
            )
        return acc

    def grouped_swiglu_moe_forward(
        self,
        x: Any,
        gate_pool: Any,
        up_pool: Any,
        down_pool: Any,
        topk_ids: Any,
        topk_weights: Any,
        *,
        use_f16x2_lut: bool | None = None,
        out: Any | None = None,
        scratch: CoalescedMoEScratchBuffers | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Full SwiGLU MoE layer: 1 shared coalesce -> `W_gate` + `W_up` -> `SiLU*up` -> `W_down`."""
        e_num = int(gate_pool.num_experts)
        plan = self.coalesce_experts(
            topk_ids,
            e_num,
            scratch=scratch,
            backend=backend,
            stream=stream,
            synchronize=False,
        )
        h_gate = self.grouped_lut2_moe_forward(
            x,
            gate_pool,
            topk_ids,
            None,
            plan=plan,
            use_f16x2_lut=use_f16x2_lut,
            x_per_slot=False,
            write_per_slot=True,
            scratch=scratch,
            backend=backend,
            stream=stream,
            synchronize=False,
        )
        h_up = self.grouped_lut2_moe_forward(
            x,
            up_pool,
            topk_ids,
            None,
            plan=plan,
            use_f16x2_lut=use_f16x2_lut,
            x_per_slot=False,
            write_per_slot=True,
            scratch=scratch,
            backend=backend,
            stream=stream,
            synchronize=False,
        )
        if _is_torch_tensor(h_gate):
            torch = _get_torch()
            h_mid = torch.nn.functional.silu(h_gate) * h_up
        else:
            np = _get_numpy()
            h_mid = (_silu_f64_np(h_gate.astype(np.float64)) * h_up.astype(np.float64)).astype(np.float32)

        return self.grouped_lut2_moe_forward(
            h_mid,
            down_pool,
            topk_ids,
            topk_weights,
            plan=plan,
            use_f16x2_lut=use_f16x2_lut,
            x_per_slot=True,
            write_per_slot=False,
            out=out,
            scratch=scratch,
            backend=backend,
            stream=stream,
            synchronize=synchronize,
        )

    # -------------------------------------------------------------------------
    # Drop-In Adapter & Telemetry for `Qwen4E8NativeRuntime` (`@speed-wiring`)
    # -------------------------------------------------------------------------
    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach this Wave 41C coalesced MoE engine cleanly onto a `Qwen4E8NativeRuntime` instance.

        Inspects runtime hardware profile (`sm_120a` vs `sm_121a`), `text_config` (`num_experts`,
        `num_experts_per_tok`, `hidden_size`, `moe_intermediate_size`), and attached MoE expert
        modules without mutating model weights or introducing host syncs.
        """
        rt_dev = getattr(runtime, "device", "cpu")
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.default_arch).strip().lower()
        if rt_arch in _SUPPORTED_ARCH_SET:
            self.profile = select_moe_coalescer_profile(rt_arch)
            self.default_arch = self.profile.arch

        text_cfg = getattr(runtime, "text_config", None)
        rt_experts = int(getattr(text_cfg, "num_experts", MAX_EXPERTS) or MAX_EXPERTS)
        rt_topk = int(getattr(text_cfg, "num_experts_per_tok", MAX_TOP_K) or MAX_TOP_K)
        rt_hidden = int(getattr(text_cfg, "hidden_size", 2048) or 2048)
        rt_inter = int(
            getattr(text_cfg, "moe_intermediate_size", getattr(text_cfg, "intermediate_size", 1024))
            or 1024
        )

        # Count MoE layers on runtime (if model is already materialized)
        moe_layers_found = 0
        lut2_layers_found = 0
        model_obj = getattr(runtime, "model", None)
        if model_obj is not None and hasattr(model_obj, "modules"):
            try:
                for mod in model_obj.modules():
                    if hasattr(mod, "num_experts") and (
                        hasattr(mod, "cold_e8_up") or hasattr(mod, "hero_up") or hasattr(mod, "lut2_layer")
                    ):
                        moe_layers_found += 1
                        if getattr(mod, "lut2_layer", None) is not None or getattr(mod, "_lut2_converted_layer", None) is not None:
                            lut2_layers_found += 1
            except Exception:
                pass

        setattr(runtime, "_batched_moe_coalescer", self)
        if bind_telemetry_method and not hasattr(runtime, "batched_moe_coalescer_telemetry"):
            setattr(runtime, "batched_moe_coalescer_telemetry", self.telemetry)

        warm_res: dict[str, Any] = {}
        if auto_warmup:
            warm_res = self.warmup(arch=self.default_arch)

        info = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "arch": self.default_arch,
            "profile": self.profile.profile_name,
            "num_experts": rt_experts,
            "top_k": rt_topk,
            "hidden_size": rt_hidden,
            "moe_intermediate_size": rt_inter,
            "coalescer_eligible": bool(rt_experts <= MAX_EXPERTS and rt_topk <= MAX_TOP_K),
            "moe_layers_discovered": moe_layers_found,
            "lut2_layers_discovered": lut2_layers_found,
            "auto_warmed_up": bool(auto_warmup),
            "warmup_summary": warm_res,
        }
        self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Detach this coalescer cleanly from a `Qwen4E8NativeRuntime` instance."""
        if getattr(runtime, "_batched_moe_coalescer", None) is self:
            setattr(runtime, "_batched_moe_coalescer", None)
        self._attached_runtime_info = {}

    def reset_telemetry(self) -> None:
        """Zero both CPU and GPU telemetry accumulators (never called inside graph capture)."""
        self._cubin_launches = 0
        self._coalesce_launches = 0
        self._grouped_lut2_launches = 0
        self._grouped_fp8_launches = 0
        self._cpu_fallback_calls = 0
        self._cpu_pairs_total = 0
        self._cpu_unique_total = 0
        self._naive_dram_bytes = 0
        self._coalesced_dram_bytes = 0
        t_mod = sys.modules.get("torch")
        capturing = False
        if t_mod is not None and t_mod.cuda.is_available() and t_mod.cuda.is_initialized():
            try:
                capturing = bool(t_mod.cuda.is_current_stream_capturing())
            except Exception:
                capturing = False
        if not capturing:
            for sc in self._scratch_by_device.values():
                if _is_torch_tensor(sc.gpu_telemetry):
                    sc.gpu_telemetry.zero_()

    def _read_gpu_telemetry_totals(self) -> tuple[int, int, int]:
        """Safely poll GPU-side atomic counters outside `CUDAGraph` capture."""
        t_mod = sys.modules.get("torch")
        if t_mod is None or not self._scratch_by_device:
            return 0, 0, 0
        try:
            if t_mod.cuda.is_available() and t_mod.cuda.is_initialized():
                if t_mod.cuda.is_current_stream_capturing():
                    return 0, 0, 0
        except Exception:
            return 0, 0, 0

        tot_pairs = 0
        tot_uniq = 0
        tot_gpu_coal = 0
        for sc in self._scratch_by_device.values():
            if _is_torch_tensor(sc.gpu_telemetry):
                vals = sc.gpu_telemetry.detach().to(device="cpu").tolist()
                tot_pairs += int(vals[0])
                tot_uniq += int(vals[1])
                tot_gpu_coal += int(vals[2])
        return tot_pairs, tot_uniq, tot_gpu_coal

    def telemetry(self) -> dict[str, Any]:
        """Return `/health`-ready telemetry (`mean_dedup_factor`, `dram_bytes_saved_pct`, `cubin_launches`)."""
        gpu_pairs, gpu_uniq, gpu_coal = self._read_gpu_telemetry_totals()
        total_pairs = self._cpu_pairs_total + gpu_pairs
        total_uniq = self._cpu_unique_total + gpu_uniq

        if total_pairs > 0 and total_uniq > 0:
            mean_dedup = float(total_pairs) / float(total_uniq)
            saved_pct = max(0.0, (1.0 - (float(total_uniq) / float(total_pairs))) * 100.0)
        else:
            mean_dedup = 1.0
            saved_pct = 0.0

        est_naive_b = self._naive_dram_bytes + gpu_pairs * self._last_weight_bytes_per_expert
        est_coal_b = self._coalesced_dram_bytes + gpu_uniq * self._last_weight_bytes_per_expert
        kernel_stats = {
            f"{k}@{a}": art.summary() for (k, a), art in sorted(self._compiled.items())
        }
        zero_spill_ok = bool(self._compiled) and all(
            art.stats.zero_spill for art in self._compiled.values()
        )
        return {
            "version": VERSION,
            "arch": self.default_arch,
            "profile": self.profile.to_dict(),
            "mean_dedup_factor": round(mean_dedup, 4),
            "dram_bytes_saved_pct": round(saved_pct, 2),
            "cubin_launches": int(self._cubin_launches),
            "coalesce_launches": int(self._coalesce_launches),
            "gpu_coalesce_events": int(gpu_coal),
            "grouped_lut2_launches": int(self._grouped_lut2_launches),
            "grouped_fp8_launches": int(self._grouped_fp8_launches),
            "cpu_fallback_calls": int(self._cpu_fallback_calls),
            "total_pairs_processed": int(total_pairs),
            "total_unique_experts_processed": int(total_uniq),
            "estimated_naive_dram_bytes": int(est_naive_b),
            "estimated_coalesced_dram_bytes": int(est_coal_b),
            "estimated_dram_bytes_saved": max(0, int(est_naive_b - est_coal_b)),
            "zero_spill_verified": zero_spill_ok,
            "kernel_stats": kernel_stats,
            "attached_runtime": dict(self._attached_runtime_info),
        }

    # -------------------------------------------------------------------------
    # Live RTX 5090 / Blackwell Benchmark & Parity Suite (< 12 MB PEAK VRAM!)
    # -------------------------------------------------------------------------
    def benchmark_live_gpu(
        self,
        *,
        m_values: Sequence[int] = (8, 16),
        top_k: int = 8,
        num_experts: int = 256,
        lut2_shape: tuple[int, int] = (256, 512),
        fp8_shape: tuple[int, int] | None = (128, 256),
        group_size: int = 256,
        distribution: str = "zipf_tree",
        zipf_alpha: float = 1.35,
        tree_coherence: float = 0.72,
        use_f16x2_lut: bool = True,
        graph_reps: int = 30,
        replay_iters: int = 10,
        seed: int = 42,
    ) -> list[MoECoalescerBenchmarkResult]:
        """Run live Blackwell parity (`max_abs_err <= 1e-5`) & `CUDAGraph` latency benchmarks
        strictly under `< 12 MB` peak GPU VRAM!

        Compares Wave 41C `hlx_moe_radix_coalesce_u32` + `hlx_grouped_lut2_moe_coalesced_f32`
        directly against uncoalesced per-token Wave 37F `hlx_lut2bit_shfl_f16x2_gemv_f32`
        (plus optional grouped vs uncoalesced FP8 comparison).
        """
        if not self.executor.is_cuda_execution_allowed():
            raise CUDADriverError("benchmark_live_gpu", 100, detail="CUDA unavailable or disabled")
        torch = _get_torch()
        np = _get_numpy()
        if not torch.cuda.is_available():
            raise CUDADriverError("benchmark_live_gpu", 100, detail="torch.cuda.is_available() is False")

        from .blackwell_lut_tensorcore_gemm import (
            PackedLUT2BitMoEExpertPool,
            get_blackwell_lut_tensorcore_engine,
            _pack_codebook_f16x2_u32,
        )

        dev = torch.device("cuda:0")
        eff_arch = self.resolve_runtime_arch(device_ordinal=0)
        warm = self.warmup(device_ordinal=0, arch=eff_arch)
        lut37 = get_blackwell_lut_tensorcore_engine(default_arch=eff_arch)
        lut37.warmup(device_ordinal=0, arch=eff_arch)

        art_coal = self._compiled[(COALESCE_KERNEL_NAME, eff_arch)]
        art_lut2 = self._compiled[(GROUPED_LUT2_KERNEL_NAME, eff_arch)]
        art_fp8 = self._compiled[(GROUPED_FP8_KERNEL_NAME, eff_arch)]

        def _time_graph_us(fn: Any) -> float:
            torch.cuda.synchronize(dev)
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                for _ in range(3):
                    fn(int(s.cuda_stream))
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                for _ in range(graph_reps):
                    fn(int(s.cuda_stream))
            torch.cuda.synchronize(dev)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(replay_iters):
                g.replay()
            ev1.record()
            torch.cuda.synchronize(dev)
            del g, s
            return (float(ev0.elapsed_time(ev1)) * 1000.0) / float(replay_iters * graph_reps)

        d_out, d_in = int(lut2_shape[0]), int(lut2_shape[1])
        k_u32 = (d_in // 2 + PAIRS_PER_U32 - 1) // PAIRS_PER_U32
        eff_gs = min(int(group_size), d_in)
        n_groups = (d_in + eff_gs - 1) // eff_gs
        e_num = int(num_experts)

        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        vram_base = int(torch.cuda.memory_allocated(dev))
        peak_vram = vram_base

        # Synthesize compact realistic LUT2 pool directly (< 9 MB VRAM for E=256, 256x512!)
        rng = np.random.default_rng(int(seed))
        codes_np = rng.integers(0, 0xFFFFFFFF, size=(e_num, d_out, k_u32), dtype=np.uint32)
        scales_np = (rng.uniform(0.02, 0.08, size=(e_num, d_out, n_groups))).astype(np.float16)
        cb_np = (rng.standard_normal((e_num, CODEBOOK_SIZE, CODEBOOK_DIM)) * 0.7).astype(np.float32)
        cb16_np = _pack_codebook_f16x2_u32(cb_np)

        pool_cpu = PackedLUT2BitMoEExpertPool(
            codes_u32=codes_np,
            scales=scales_np,
            codebooks=cb_np,
            codebooks_f16x2=cb16_np,
            num_experts=e_num,
            n_rows=d_out,
            k_cols=d_in,
            k_u32=k_u32,
            group_size=eff_gs,
            n_groups=n_groups,
            scale_dtype="fp16",
            codebook_per_expert=True,
        )
        pool_gpu = pool_cpu.to_torch(dev)
        sc = CoalescedMoEScratchBuffers.allocate(max_pairs=MAX_PAIRS, device=dev)
        peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))

        results: list[MoECoalescerBenchmarkResult] = []
        lut2_records: list[dict[str, Any]] = []

        for m_tok in m_values:
            m = int(m_tok)
            ids_np, wts_np = generate_speculative_tree_routing(
                m,
                top_k,
                e_num,
                distribution=distribution,
                zipf_alpha=zipf_alpha,
                tree_coherence=tree_coherence,
                seed=int(seed) + m * 31,
            )
            x_np = (rng.standard_normal((m, d_in)) * 0.35).astype(np.float32)

            ids_gpu = torch.from_numpy(ids_np.copy()).to(device=dev, dtype=torch.int32).contiguous()
            wts_gpu = torch.from_numpy(wts_np.copy()).to(device=dev, dtype=torch.float32).contiguous()
            x_gpu = torch.from_numpy(x_np.copy()).to(device=dev, dtype=torch.float32).contiguous()
            out_grouped = torch.zeros((m, d_out), dtype=torch.float32, device=dev)
            flat_eids = ids_gpu.reshape(-1).contiguous()
            flat_tids = (
                torch.arange(m, device=dev, dtype=torch.int32)
                .unsqueeze(1)
                .expand(m, top_k)
                .reshape(-1)
                .contiguous()
            )
            naive_pair_out = torch.empty((m * top_k, d_out), dtype=torch.float32, device=dev)
            naive_out = torch.empty((m, d_out), dtype=torch.float32, device=dev)
            peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))

            # 1. Exact parity check vs uncoalesced FP64-accumulated LUT2 reference
            y_ref = ref_uncoalesced_lut2_moe_f32(
                x_np,
                pool_cpu,
                ids_np,
                wts_np,
                use_f16x2_lut=use_f16x2_lut,
            )
            plan = self.coalesce_experts(
                ids_gpu, e_num, scratch=sc, record_gpu_telemetry=False, synchronize=True
            )
            num_uniq = int(plan.num_unique.item())
            self.grouped_lut2_moe_forward(
                x_gpu,
                pool_gpu,
                ids_gpu,
                wts_gpu,
                plan=plan,
                out=out_grouped,
                use_f16x2_lut=use_f16x2_lut,
                scratch=sc,
                synchronize=True,
            )
            err_lut2 = float(np.max(np.abs(out_grouped.cpu().numpy() - y_ref)))

            # 2. CUDAGraph GPU-only timing: coalescer alone, grouped MoE (coalesce + grouped), naive MoE
            coal_us = _time_graph_us(
                lambda st: self.coalesce_experts(
                    ids_gpu, e_num, scratch=sc, record_gpu_telemetry=False, stream=st
                )
            )

            def _run_grouped(st: int) -> None:
                p = self.coalesce_experts(
                    ids_gpu,
                    e_num,
                    zero_out_f32=out_grouped,
                    scratch=sc,
                    record_gpu_telemetry=False,
                    stream=st,
                )
                self.grouped_lut2_moe_forward(
                    x_gpu,
                    pool_gpu,
                    ids_gpu,
                    wts_gpu,
                    plan=p,
                    out=out_grouped,
                    accum_out=True,
                    use_f16x2_lut=use_f16x2_lut,
                    scratch=sc,
                    stream=st,
                )

            grouped_lut2_us = _time_graph_us(_run_grouped)

            def _run_naive(st: int) -> None:
                lut37.gemv_batched_experts(
                    x_gpu,
                    pool_gpu,
                    flat_eids,
                    token_ids=flat_tids,
                    out=naive_pair_out,
                    use_f16x2_lut=use_f16x2_lut,
                    stream=st,
                )
                torch.sum(
                    naive_pair_out.view(m, top_k, d_out) * wts_gpu.unsqueeze(-1),
                    dim=1,
                    out=naive_out,
                )

            naive_lut2_us = _time_graph_us(_run_naive)
            peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))

            lut2_records.append(
                {
                    "m": m,
                    "ids_np": ids_np,
                    "wts_np": wts_np,
                    "num_uniq": num_uniq,
                    "coal_us": coal_us,
                    "grouped_lut2_us": grouped_lut2_us,
                    "naive_lut2_us": naive_lut2_us,
                    "err_lut2": err_lut2,
                }
            )
            del ids_gpu, wts_gpu, x_gpu, out_grouped, flat_eids, flat_tids, naive_pair_out, naive_out

        # Free LUT2 pool BEFORE allocating FP8 pool so peak VRAM stays strictly < 12 MB!
        del pool_gpu
        torch.cuda.empty_cache()

        fp8_metrics: dict[int, tuple[float, float, float]] = {}
        if fp8_shape is not None:
            fd_out, fd_in = int(fp8_shape[0]), int(fp8_shape[1])
            # Valid finite OCP FP8 E4M3fn bytes (avoid 0x7F/0xFF NaN codepoints)
            fp8_u8_np = rng.integers(0, 120, size=(e_num, fd_out, fd_in), dtype=np.uint8)
            sign_flip = rng.integers(0, 2, size=(e_num, fd_out, fd_in), dtype=np.uint8) << np.uint8(7)
            fp8_u8_np = np.ascontiguousarray(fp8_u8_np | sign_flip)
            fp8_sc_np = rng.uniform(0.01, 0.05, size=(e_num, fd_out)).astype(np.float32)

            fp8_w_gpu = torch.from_numpy(fp8_u8_np.copy()).to(device=dev)
            fp8_sc_gpu = torch.from_numpy(fp8_sc_np.copy()).to(device=dev)
            peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))

            for rec in lut2_records:
                m = int(rec["m"])
                ids_np = rec["ids_np"]
                wts_np = rec["wts_np"]
                x_np = (rng.standard_normal((m, fd_in)) * 0.35).astype(np.float32)
                ids_gpu = torch.from_numpy(ids_np.copy()).to(device=dev, dtype=torch.int32).contiguous()
                wts_gpu = torch.from_numpy(wts_np.copy()).to(device=dev, dtype=torch.float32).contiguous()
                x_gpu = torch.from_numpy(x_np.copy()).to(device=dev, dtype=torch.float32).contiguous()
                out_fp8 = torch.zeros((m, fd_out), dtype=torch.float32, device=dev)

                y_ref_fp8 = ref_uncoalesced_fp8_moe_f32(
                    x_np, fp8_u8_np, fp8_sc_np, ids_np, wts_np
                )
                self.grouped_fp8_moe_forward(
                    x_gpu,
                    fp8_w_gpu,
                    fp8_sc_gpu,
                    ids_gpu,
                    wts_gpu,
                    out=out_fp8,
                    scratch=sc,
                    synchronize=True,
                )
                err_fp8 = float(np.max(np.abs(out_fp8.cpu().numpy() - y_ref_fp8)))

                def _run_grouped_fp8(st: int) -> None:
                    p = self.coalesce_experts(
                        ids_gpu,
                        e_num,
                        zero_out_f32=out_fp8,
                        scratch=sc,
                        record_gpu_telemetry=False,
                        stream=st,
                    )
                    self.grouped_fp8_moe_forward(
                        x_gpu,
                        fp8_w_gpu,
                        fp8_sc_gpu,
                        ids_gpu,
                        wts_gpu,
                        plan=p,
                        out=out_fp8,
                        accum_out=True,
                        scratch=sc,
                        stream=st,
                    )

                grouped_fp8_us = _time_graph_us(_run_grouped_fp8)

                # Uncoalesced FP8 baseline: execute each (tok, slot) pair as its own unique entry (m_e=1!)
                naive_uniq = ids_gpu.reshape(-1).contiguous()
                naive_offs = torch.arange(0, m * top_k + 1, dtype=torch.int32, device=dev)
                naive_nuniq = torch.tensor([m * top_k], dtype=torch.int32, device=dev)
                naive_st = (
                    torch.arange(m, dtype=torch.int32, device=dev)
                    .unsqueeze(1)
                    .expand(m, top_k)
                    .reshape(-1)
                    .contiguous()
                )
                naive_ss = (
                    torch.arange(top_k, dtype=torch.int32, device=dev)
                    .unsqueeze(0)
                    .expand(m, top_k)
                    .reshape(-1)
                    .contiguous()
                )
                naive_plan = CoalescedExpertPlan(
                    unique_experts=naive_uniq,
                    expert_offsets=naive_offs,
                    num_unique=naive_nuniq,
                    sorted_token_idx=naive_st,
                    sorted_slot_idx=naive_ss,
                    m_tokens=m,
                    top_k=top_k,
                    num_experts=e_num,
                    max_pairs=m * top_k,
                    max_unique_ctas=m * top_k,
                    is_cuda=True,
                )
                naive_fp8_us = _time_graph_us(
                    lambda st: self.grouped_fp8_moe_forward(
                        x_gpu,
                        fp8_w_gpu,
                        fp8_sc_gpu,
                        ids_gpu,
                        wts_gpu,
                        plan=naive_plan,
                        out=out_fp8,
                        scratch=sc,
                        stream=st,
                    )
                )
                peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated(dev)))
                fp8_metrics[m] = (grouped_fp8_us, naive_fp8_us, err_fp8)
                del (
                    ids_gpu,
                    wts_gpu,
                    x_gpu,
                    out_fp8,
                    naive_uniq,
                    naive_offs,
                    naive_nuniq,
                    naive_st,
                    naive_ss,
                )

            del fp8_w_gpu, fp8_sc_gpu
            torch.cuda.empty_cache()

        peak_delta_mb = max(0.0, float(peak_vram - vram_base) / float(1024 * 1024))
        for rec in lut2_records:
            m = int(rec["m"])
            tot_pairs = m * top_k
            uniq = int(rec["num_uniq"])
            sav = compute_dedup_savings(tot_pairs, uniq)
            fp8_tuple = fp8_metrics.get(m)
            results.append(
                MoECoalescerBenchmarkResult(
                    arch=eff_arch,
                    profile_name=self.profile.profile_name,
                    distribution=distribution,
                    m_tokens=m,
                    top_k=top_k,
                    num_experts=e_num,
                    shape=(d_out, d_in),
                    num_unique=uniq,
                    total_pairs=tot_pairs,
                    dedup_factor=float(sav["dedup_factor"]),
                    dram_bytes_saved_pct=float(sav["dram_bytes_saved_pct"]),
                    coalesce_us=float(rec["coal_us"]),
                    grouped_lut2_us=float(rec["grouped_lut2_us"]),
                    naive_lut2_us=float(rec["naive_lut2_us"]),
                    speedup_lut2=float(rec["naive_lut2_us"]) / max(float(rec["grouped_lut2_us"]), 1e-6),
                    grouped_fp8_us=fp8_tuple[0] if fp8_tuple is not None else None,
                    naive_fp8_us=fp8_tuple[1] if fp8_tuple is not None else None,
                    speedup_fp8=(
                        fp8_tuple[1] / max(fp8_tuple[0], 1e-6) if fp8_tuple is not None else None
                    ),
                    max_abs_err_lut2=float(rec["err_lut2"]),
                    max_abs_err_fp8=fp8_tuple[2] if fp8_tuple is not None else None,
                    peak_vram_mb=peak_delta_mb,
                    zero_spill_verified=bool(warm["zero_spill_verified"]),
                    coalesce_registers=int(art_coal.stats.registers),
                    grouped_lut2_registers=int(art_lut2.stats.registers),
                    grouped_fp8_registers=int(art_fp8.stats.registers),
                )
            )

        del sc
        torch.cuda.empty_cache()
        return results

    def close(self) -> None:
        """Release cached scratch buffers and CUDA driver handles."""
        with self._lock:
            self._scratch_by_device.clear()
            self._loaded.clear()
        self.executor.close()


# =============================================================================
# Section 6: Process Singleton & Convenience Functional Wrappers
# =============================================================================
_DEFAULT_ENGINE_LOCK = threading.Lock()
_DEFAULT_ENGINE: BatchedMoEExpertCoalescerEngine | None = None


def get_batched_moe_coalescer_engine(
    *,
    ptxas_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    default_arch: str = ARCH_RTX5090,
) -> BatchedMoEExpertCoalescerEngine:
    """Return lazily initialized singleton `BatchedMoEExpertCoalescerEngine`."""
    global _DEFAULT_ENGINE
    if ptxas_path is not None or cache_dir is not None or default_arch != ARCH_RTX5090:
        return BatchedMoEExpertCoalescerEngine(
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
            default_arch=default_arch,
        )
    if _DEFAULT_ENGINE is None:
        with _DEFAULT_ENGINE_LOCK:
            if _DEFAULT_ENGINE is None:
                _DEFAULT_ENGINE = BatchedMoEExpertCoalescerEngine()
    return _DEFAULT_ENGINE


def hlx_moe_radix_coalesce(
    topk_ids: Any,
    num_experts: int,
    *,
    slot_lut: Any | None = None,
    slot_e_limit: int | None = None,
    backend: str = "auto",
    stream: int | None = None,
    synchronize: bool = False,
) -> CoalescedExpertPlan:
    """Drop-in zero-sync GPU radix expert coalescer (`hlx_moe_radix_coalesce_u32`)."""
    return get_batched_moe_coalescer_engine().coalesce_experts(
        topk_ids,
        num_experts,
        slot_lut=slot_lut,
        slot_e_limit=slot_e_limit,
        backend=backend,
        stream=stream,
        synchronize=synchronize,
    )


def hlx_grouped_lut2_moe_coalesced(
    x: Any,
    pool: Any,
    topk_ids: Any,
    topk_weights: Any | None = None,
    *,
    bias: Any | None = None,
    out: Any | None = None,
    use_f16x2_lut: bool | None = None,
    x_per_slot: bool = False,
    write_per_slot: bool = False,
    accum_out: bool = False,
    backend: str = "auto",
    stream: int | None = None,
    synchronize: bool = False,
) -> Any:
    """Drop-in grouped `M`-token coalesced LUT2 MoE (`hlx_grouped_lut2_moe_coalesced_f32`)."""
    return get_batched_moe_coalescer_engine().grouped_lut2_moe_forward(
        x,
        pool,
        topk_ids,
        topk_weights,
        bias=bias,
        out=out,
        use_f16x2_lut=use_f16x2_lut,
        x_per_slot=x_per_slot,
        write_per_slot=write_per_slot,
        accum_out=accum_out,
        backend=backend,
        stream=stream,
        synchronize=synchronize,
    )


def hlx_grouped_fp8_moe_coalesced(
    x: Any,
    weights_fp8_u8: Any,
    scales: Any,
    topk_ids: Any,
    topk_weights: Any | None = None,
    *,
    group_size: int | None = None,
    bias: Any | None = None,
    out: Any | None = None,
    x_per_slot: bool = False,
    write_per_slot: bool = False,
    accum_out: bool = False,
    backend: str = "auto",
    stream: int | None = None,
    synchronize: bool = False,
) -> Any:
    """Drop-in grouped `M`-token coalesced FP8 E4M3fn MoE (`hlx_grouped_fp8_moe_coalesced_f32`)."""
    return get_batched_moe_coalescer_engine().grouped_fp8_moe_forward(
        x,
        weights_fp8_u8,
        scales,
        topk_ids,
        topk_weights,
        group_size=group_size,
        bias=bias,
        out=out,
        x_per_slot=x_per_slot,
        write_per_slot=write_per_slot,
        accum_out=accum_out,
        backend=backend,
        stream=stream,
        synchronize=synchronize,
    )


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BatchedMoEExpertCoalescerEngine",
    "BlackwellCubinError",
    "BlackwellPTXAssembler",
    "COALESCE_KERNEL_NAME",
    "CODEBOOK_DIM",
    "CODEBOOK_SIZE",
    "CUDA_SUCCESS",
    "CUDADriverError",
    "CoalescedExpertPlan",
    "CoalescedMoEScratchBuffers",
    "CompiledCubinArtifact",
    "DEFAULT_ARCH",
    "DEFAULT_GROUP_SIZE",
    "DEFAULT_PTX_VERSION",
    "DirectCUDADriverExecutor",
    "DriverDeviceInfo",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "FLAG_CODEBOOK_PER_EXPERT",
    "FLAG_HAS_BIAS",
    "FLAG_HAS_WEIGHTS",
    "FLAG_IO_BF16",
    "FLAG_IO_F16",
    "FLAG_LUT_F16X2",
    "FLAG_PER_ROW_SCALE",
    "FLAG_SCALE_F16",
    "FLAG_U32_ALIGNED",
    "FLAG_VEC64_ALIGNED",
    "FLAG_WRITE_PER_SLOT",
    "FLAG_X_PER_SLOT",
    "FP8_BPW",
    "GPU_TELEMETRY_WORDS",
    "GROUPED_FP8_KERNEL_NAME",
    "GROUPED_LUT2_KERNEL_NAME",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "MAX_EXPERTS",
    "MAX_PAIRS",
    "MAX_TOKENS",
    "MAX_TOP_K",
    "MOE_COALESCER_KERNELS",
    "MoECoalescerBenchmarkResult",
    "MoECoalescerSiliconProfile",
    "NOMINAL_LUT2_BPW",
    "PAIRS_PER_U32",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "SUPPORTED_SM_ARCHS",
    "TOKEN_TILE_M",
    "VERSION",
    "WEIGHTS_PER_U32",
    "compute_dedup_savings",
    "discover_ptxas",
    "emit_grouped_fp8_moe_coalesced_ptx",
    "emit_grouped_lut2_moe_coalesced_ptx",
    "emit_moe_coalescer_kernel_ptx",
    "emit_moe_radix_coalesce_ptx",
    "generate_speculative_tree_routing",
    "get_batched_moe_coalescer_engine",
    "hlx_grouped_fp8_moe_coalesced",
    "hlx_grouped_lut2_moe_coalesced",
    "hlx_moe_radix_coalesce",
    "is_cuda_visible_env_enabled",
    "parse_ptxas_verbose_log",
    "probe_ptxas_version",
    "ref_moe_radix_coalesce_u32",
    "ref_swiglu_lut2_moe_f32",
    "ref_uncoalesced_fp8_moe_f32",
    "ref_uncoalesced_lut2_moe_f32",
    "select_moe_coalescer_profile",
    "select_ptx_version_for_arch",
    "validate_cubin_elf",
]
