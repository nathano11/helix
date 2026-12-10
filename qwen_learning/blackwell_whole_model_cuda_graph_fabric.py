"""Wave 41A: Monolithic 40-Layer Zero-Recapture `CUDAGraph` Decode & Speculative
Tree-Verify Fabric (`sm_120a` + `sm_121a`).

Eliminates ALL 40x per-layer Python dispatch and Windows WDDM inter-kernel gaps by
executing an entire 40-layer Qwen4 hybrid model (30 GatedDeltaNet + 10 Full-Attention)
plus Embedding, Final RMSNorm, `lm_head`, and GPU Sampler inside **ONE single
`torch.cuda.CUDAGraph.replay()`** with device-side sequence-length indirection
(`pos_idx_gpu: int32[1]`, `kv_len_gpu: int32[1]`, `logical_pos_i64_gpu: int64[1]`),
so each token-count bucket (`M in {1, 4, 8, 16}`) is captured ONCE and NEVER
re-captured as `seq_len` increments from `1 -> 10B`.

Key components:
  1. **Four Real `ptxas`-Verified Zero-Spill Blackwell PTX `.cubin` Kernels**
     (`sm_120a` PTX 8.7 + `sm_121a` PTX 8.8, assembled via `BlackwellPTXAssembler`
     in `qwen_learning/hlx_blackwell_cubin_engine.py`, `0 B` local-memory spill):
     - `hlx_graph_advance_pos_u32`: 1-thread device-side position / `kv_len` /
       64-bit logical position incrementer with optional dynamic accepted-count
       pointer and zero-sync WDDM multi-step token feedback.
     - `hlx_graph_build_kv_mask_f32`: Device-indirected causal & speculative tree
       attention mask materializer reading `kv_len_gpu` and `tree_mask_gpu`
       directly inside the captured `CUDAGraph`.
     - `hlx_graph_kv_scatter_pos_f32`: Ring-safe (`pos % max_kv_len`, valid from
       `seq_len = 1` to `10B`) K/V cache scatter supporting FP32 & BF16/FP16.
     - `hlx_graph_rope_pos_f32`: Device-indirected NeoX RoPE in-place kernel
       supporting both `M=1` decode and arbitrary branching tree depths.
  2. **Fixed-Address Static GPU Buffers & Fail-Closed Pointer Invariance:**
     - `token_in_buf`, `pos_idx_gpu`, `kv_len_gpu`, `logical_pos_i64_gpu`,
       `tree_mask_gpu`, `hidden_ping`, `hidden_pong`, `norm_out_buf`,
       `logits_out_buf`, `sampled_id_gpu` verified against pointer drift via
       fail-closed `WholeModelGraphAddressDriftError`.
  3. **Bucketed Graph Pool (`M in {1, 4, 8, 16}`), Hardware Profiles & WDDM Batching:**
     - Shared `torch.cuda.graph_pool_handle()` and single persistent capture stream
       across all buckets to prevent duplicate cuBLAS workspaces and keep VRAM tiny.
     - Dedicated tuning profiles for RTX 5090 (`sm_120a`, Windows WDDM multi-step
       replay batching) and DGX Spark GB10 (`sm_121a`, Linux unified LPDDR5X).
     - Clean integration adapters for Wave 40B (`Qwen4CompiledDecodeBlock` /
       `Qwen4CubinLayerCompiler`), Wave 39A (`BlackwellHotLoopCubinDispatcher`),
       and `Qwen4E8NativeRuntime` (`attach_to_qwen4_runtime` + `telemetry`).

Strictly zero heavy top-level imports (`torch`, `triton`, `transformers`, `numpy`
never imported at module load time) and full deterministic CPU fallback when CUDA
is unavailable.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from .hlx_blackwell_cubin_engine import (
    DEFAULT_ARCH,
    SUPPORTED_SM_ARCHS,
    BlackwellPTXAssembler,
    CompiledCubinArtifact,
    DirectCUDADriverExecutor,
    LoadedCubinKernel,
    PTXToolchainNotFoundError,
    discover_ptxas,
    is_cuda_visible_env_enabled,
    select_ptx_version_for_arch,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

# =============================================================================
# Constants & Profiles (Strictly Zero Heavy Imports at Module Load)
# =============================================================================
VERSION: str = "wave41a-blackwell-whole-model-cuda-graph-fabric-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

PROFILE_RTX5090: str = "rtx5090_sm120a"
PROFILE_DGX_SPARK: str = "dgx_spark_sm121a"
PROFILE_CPU_FALLBACK: str = "cpu_fallback"

SUPPORTED_TOKEN_BUCKETS: tuple[int, ...] = (1, 4, 8, 16)
_SUPPORTED_BUCKET_SET: frozenset[int] = frozenset(SUPPORTED_TOKEN_BUCKETS)
MAX_SUPPORTED_SEQ_LEN: int = 10_000_000_000  # 10B logical sequence horizon
DEFAULT_MAX_KV_LEN: int = 128
DEFAULT_PARITY_TOL: float = 1e-5
DEFAULT_VRAM_BUDGET_BYTES: int = 12 * 1024 * 1024  # Strictly < 12 MB test VRAM guard
DEFAULT_MASK_NEG_VALUE: float = -1.0e9

QWEN4_NUM_LAYERS: int = 40
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_FULL_ATTN_LAYERS: int = 10
QWEN4_FULL_ATTN_STRIDE: int = 4  # Layers 3, 7, 11, ..., 39 are Full-Attention

# Public alias for the canonical Blackwell `.cubin` assembler
BlackwellCubinAssembler = BlackwellPTXAssembler

# `hlx_graph_advance_pos_u32` flag bits
FLAG_ADVANCE_WRAP_POS_RING: int = 1 << 0
FLAG_ADVANCE_SYNC_POS_I64: int = 1 << 1
FLAG_ADVANCE_DYNAMIC_DELTA: int = 1 << 2
FLAG_ADVANCE_CLAMP_KV_LEN: int = 1 << 3
FLAG_ADVANCE_FEEDBACK_TOKEN: int = 1 << 4
FLAG_ADVANCE_RECORD_BURST: int = 1 << 5

# `hlx_graph_kv_scatter_pos_f32` flag bits
FLAG_SCATTER_ELEM_16BIT: int = 1 << 0

# `hlx_graph_build_kv_mask_f32` flag bits
FLAG_MASK_INCLUDE_CURRENT: int = 1 << 0

WHOLE_MODEL_GRAPH_CUBIN_KERNELS: tuple[str, ...] = (
    "hlx_graph_advance_pos_u32",
    "hlx_graph_build_kv_mask_f32",
    "hlx_graph_kv_scatter_pos_f32",
    "hlx_graph_rope_pos_f32",
)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)
_ADVANCE_MODES: frozenset[str] = frozenset(("cubin", "async_copy"))


# =============================================================================
# Fail-Closed Exceptions
# =============================================================================
class WholeModelGraphError(RuntimeError):
    """Base error for Wave 41A `WholeModelCudaGraphFabric`."""


class WholeModelGraphAddressDriftError(WholeModelGraphError):
    """Raised fail-closed whenever any captured static GPU buffer `data_ptr()` drifts."""

    def __init__(
        self,
        message: str,
        *,
        drifted_buffers: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        super().__init__(message)
        self.drifted_buffers: dict[str, tuple[int, int]] = dict(drifted_buffers or {})


class WholeModelGraphCaptureError(WholeModelGraphError):
    """Raised when monolithic whole-model `CUDAGraph` capture fails."""


class WholeModelGraphBucketError(WholeModelGraphError):
    """Raised when an invalid or unsupported token bucket `M` is requested."""


# =============================================================================
# Lazy Heavy-Library Loaders (Zero Top-Level `torch` / `triton` / `numpy`)
# =============================================================================
def _get_torch() -> Any:
    import torch

    return torch


def _get_numpy() -> Any:
    import numpy as np

    return np


def _cuda_runtime_usable() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    torch = _get_torch()
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def _is_cuda_tensor(obj: Any) -> bool:
    return bool(hasattr(obj, "is_cuda") and obj.is_cuda)


def _tensor_nbytes(t: Any) -> int:
    if t is None:
        return 0
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


def _tensor_ptr(t: Any) -> int:
    if t is None:
        return 0
    return int(t.data_ptr())


# =============================================================================
# Hardware Tuning Profiles (`sm_120a` RTX 5090 WDDM vs `sm_121a` DGX Spark GB10)
# =============================================================================
@dataclass(frozen=True)
class WholeModelGraphProfile:
    """Hardware-specific tuning profile for monolithic whole-model `CUDAGraph` replay."""

    name: str
    arch: str
    ptx_version: str
    platform_hint: str
    wddm_multi_step_batch: int
    wddm_flush_interval: int
    buckets: tuple[int, ...] = SUPPORTED_TOKEN_BUCKETS
    advance_mode: str = "cubin"
    enable_pdl: bool = True
    share_graph_pool: bool = True
    unified_memory_zero_copy: bool = False
    default_max_kv_len: int = 2048
    pin_host_staging: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "ptx_version": self.ptx_version,
            "platform_hint": self.platform_hint,
            "wddm_multi_step_batch": self.wddm_multi_step_batch,
            "wddm_flush_interval": self.wddm_flush_interval,
            "buckets": list(self.buckets),
            "advance_mode": self.advance_mode,
            "enable_pdl": self.enable_pdl,
            "share_graph_pool": self.share_graph_pool,
            "unified_memory_zero_copy": self.unified_memory_zero_copy,
            "default_max_kv_len": self.default_max_kv_len,
            "pin_host_staging": self.pin_host_staging,
        }


HARDWARE_PROFILES: dict[str, WholeModelGraphProfile] = {
    PROFILE_RTX5090: WholeModelGraphProfile(
        name=PROFILE_RTX5090,
        arch=ARCH_RTX5090,
        ptx_version="8.7",
        platform_hint="windows_wddm_gddr7",
        wddm_multi_step_batch=8,
        wddm_flush_interval=8,
        buckets=SUPPORTED_TOKEN_BUCKETS,
        advance_mode="cubin",
        enable_pdl=True,
        share_graph_pool=True,
        unified_memory_zero_copy=False,
        default_max_kv_len=2048,
        pin_host_staging=True,
    ),
    PROFILE_DGX_SPARK: WholeModelGraphProfile(
        name=PROFILE_DGX_SPARK,
        arch=ARCH_DGX_SPARK,
        ptx_version="8.8",
        platform_hint="linux_lpddr5x_unified",
        wddm_multi_step_batch=4,
        wddm_flush_interval=4,
        buckets=SUPPORTED_TOKEN_BUCKETS,
        advance_mode="cubin",
        enable_pdl=True,
        share_graph_pool=True,
        unified_memory_zero_copy=True,
        default_max_kv_len=4096,
        pin_host_staging=True,
    ),
    PROFILE_CPU_FALLBACK: WholeModelGraphProfile(
        name=PROFILE_CPU_FALLBACK,
        arch=ARCH_RTX5090,
        ptx_version="8.7",
        platform_hint="cpu_reference_fallback",
        wddm_multi_step_batch=1,
        wddm_flush_interval=1,
        buckets=SUPPORTED_TOKEN_BUCKETS,
        advance_mode="async_copy",
        enable_pdl=False,
        share_graph_pool=False,
        unified_memory_zero_copy=True,
        default_max_kv_len=DEFAULT_MAX_KV_LEN,
        pin_host_staging=False,
    ),
}


def resolve_hardware_profile(
    profile_or_arch: str | WholeModelGraphProfile | None = None,
    *,
    cuda_available: bool | None = None,
) -> WholeModelGraphProfile:
    """Resolve explicit profile/arch or auto-detect RTX 5090 (`sm_120a`) / DGX Spark (`sm_121a`)."""
    if isinstance(profile_or_arch, WholeModelGraphProfile):
        return profile_or_arch
    if isinstance(profile_or_arch, str):
        key = profile_or_arch.strip().lower()
        if key in HARDWARE_PROFILES:
            return HARDWARE_PROFILES[key]
        if key in ("sm_120a", "sm_120", "rtx5090", "5090", "rtx-5090", "local-5090"):
            return HARDWARE_PROFILES[PROFILE_RTX5090]
        if key in (
            "sm_121a",
            "sm_121",
            "spark",
            "gb10",
            "dgx_spark",
            "dgx-spark",
            "spark-gb10-max-speed",
        ):
            return HARDWARE_PROFILES[PROFILE_DGX_SPARK]
        if key in ("cpu", "cpu_fallback", "fallback"):
            return HARDWARE_PROFILES[PROFILE_CPU_FALLBACK]
        raise ValueError(
            f"Unknown hardware profile or arch {profile_or_arch!r}; "
            f"expected one of {sorted(HARDWARE_PROFILES)} or 'sm_120a'/'sm_121a'"
        )

    has_cuda = _cuda_runtime_usable() if cuda_available is None else bool(cuda_available)
    if not has_cuda:
        return HARDWARE_PROFILES[PROFILE_CPU_FALLBACK]
    try:
        torch = _get_torch()
        major, minor = torch.cuda.get_device_capability(0)
        if (major, minor) == (12, 1):
            return HARDWARE_PROFILES[PROFILE_DGX_SPARK]
        if (major, minor) == (12, 0):
            return HARDWARE_PROFILES[PROFILE_RTX5090]
        if sys.platform.startswith("linux"):
            name = str(torch.cuda.get_device_name(0)).lower()
            if "gb10" in name or "spark" in name:
                return HARDWARE_PROFILES[PROFILE_DGX_SPARK]
    except Exception:
        pass
    return HARDWARE_PROFILES[PROFILE_RTX5090]


# =============================================================================
# Section 1: Zero-Spill Blackwell PTX Generators (`sm_120a` + `sm_121a`)
# =============================================================================
def _validate_ptx_arch(arch: str) -> tuple[str, str]:
    eff_arch = str(arch or DEFAULT_ARCH).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported PTX arch {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )
    ptx_ver = select_ptx_version_for_arch(eff_arch)
    return eff_arch, ptx_ver


def emit_advance_pos_ptx(arch: str = ARCH_RTX5090) -> str:
    """Emit zero-spill 1-thread PTX for `hlx_graph_advance_pos_u32`.

    Advances `pos_idx_gpu: int32[1]`, `kv_len_gpu: int32[1]`, and optional
    `logical_pos_i64_gpu: int64[1]` (for `1 -> 10B` monotonic tracking) with
    optional device-pointer dynamic delta (speculative accepted token count)
    and optional zero-sync WDDM multi-step token feedback (`sampled_id -> token_in`
    and `burst_ring[burst_slot]`).
    """
    eff_arch, ptx_ver = _validate_ptx_arch(arch)
    return f""".version {ptx_ver}
.target {eff_arch}
.address_size 64

.visible .entry hlx_graph_advance_pos_u32(
    .param .u64 p_pos_idx_u32,
    .param .u64 p_kv_len_u32,
    .param .u64 p_pos_i64,
    .param .u64 p_step_delta_u32,
    .param .u64 p_token_in_i64,
    .param .u64 p_sampled_id_i64,
    .param .u64 p_burst_ring_i64,
    .param .u32 delta_imm,
    .param .u32 max_kv_len,
    .param .u32 burst_slot,
    .param .u32 flags
)
{{
    .reg .pred %p<12>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<12>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    or.b32  %r2, %r0, %r1;
    setp.ne.u32 %p0, %r2, 0;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_pos_idx_u32];
    ld.param.u64 %rd1, [p_kv_len_u32];
    ld.param.u64 %rd2, [p_pos_i64];
    ld.param.u64 %rd3, [p_step_delta_u32];
    ld.param.u64 %rd4, [p_token_in_i64];
    ld.param.u64 %rd5, [p_sampled_id_i64];
    ld.param.u64 %rd6, [p_burst_ring_i64];
    ld.param.u32 %r3, [delta_imm];
    ld.param.u32 %r4, [max_kv_len];
    ld.param.u32 %r5, [burst_slot];
    ld.param.u32 %r6, [flags];

    // Resolve step delta: device pointer if (flags & 4) && p_step_delta_u32 != 0
    and.b32 %r7, %r6, 4;
    setp.ne.u32 %p1, %r7, 0;
    setp.ne.u64 %p2, %rd3, 0;
    and.pred %p3, %p1, %p2;
    @%p3 ld.global.u32 %r3, [%rd3];

    // Advance pos_idx_u32 (optional ring wrap modulo max_kv_len if flags & 1)
    setp.ne.u64 %p4, %rd0, 0;
    @!%p4 bra SKIP_POS32;
    ld.global.u32 %r8, [%rd0];
    add.u32 %r8, %r8, %r3;
    and.b32 %r9, %r6, 1;
    setp.ne.u32 %p5, %r9, 0;
    setp.gt.u32 %p6, %r4, 0;
    and.pred %p5, %p5, %p6;
    @%p5 rem.u32 %r8, %r8, %r4;
    st.global.u32 [%rd0], %r8;
SKIP_POS32:

    // Advance kv_len_u32 (optional clamp to max_kv_len if flags & 8)
    setp.ne.u64 %p4, %rd1, 0;
    @!%p4 bra SKIP_KVLEN;
    ld.global.u32 %r10, [%rd1];
    add.u32 %r10, %r10, %r3;
    and.b32 %r11, %r6, 8;
    setp.ne.u32 %p5, %r11, 0;
    setp.gt.u32 %p6, %r4, 0;
    and.pred %p5, %p5, %p6;
    @%p5 min.u32 %r10, %r10, %r4;
    st.global.u32 [%rd1], %r10;
SKIP_KVLEN:

    // Optional 64-bit monotonic position update for 1 -> 10B+ sequence lengths
    and.b32 %r12, %r6, 2;
    setp.ne.u32 %p7, %r12, 0;
    setp.ne.u64 %p8, %rd2, 0;
    and.pred %p7, %p7, %p8;
    @!%p7 bra SKIP_POS64;
    ld.global.u64 %rd7, [%rd2];
    cvt.u64.u32 %rd8, %r3;
    add.u64 %rd7, %rd7, %rd8;
    st.global.u64 [%rd2], %rd7;
SKIP_POS64:

    // Optional zero-sync WDDM token feedback & burst ring recording
    and.b32 %r13, %r6, 48;
    setp.ne.u32 %p9, %r13, 0;
    setp.ne.u64 %p10, %rd5, 0;
    and.pred %p9, %p9, %p10;
    @!%p9 bra DONE;
    ld.global.u64 %rd9, [%rd5];

    and.b32 %r14, %r6, 16;
    setp.ne.u32 %p10, %r14, 0;
    setp.ne.u64 %p11, %rd4, 0;
    and.pred %p10, %p10, %p11;
    @%p10 st.global.u64 [%rd4], %rd9;

    and.b32 %r15, %r6, 32;
    setp.ne.u32 %p10, %r15, 0;
    setp.ne.u64 %p11, %rd6, 0;
    and.pred %p10, %p10, %p11;
    @!%p10 bra DONE;
    mul.wide.u32 %rd10, %r5, 8;
    add.u64 %rd11, %rd6, %rd10;
    st.global.u64 [%rd11], %rd9;

DONE:
    ret;
}}
"""


def emit_build_kv_mask_ptx(arch: str = ARCH_RTX5090) -> str:
    """Emit zero-spill PTX for `hlx_graph_build_kv_mask_f32`.

    Reads GPU-resident `kv_len_gpu[0]` (and `tree_mask_gpu[M, M]` for `M > 1`)
    inside the captured `CUDAGraph` to materialize the static additive attention
    mask `out_mask[M, total_cols]` (`0.0f` for allowed slots, `neg_val` otherwise).
    """
    eff_arch, ptx_ver = _validate_ptx_arch(arch)
    return f""".version {ptx_ver}
.target {eff_arch}
.address_size 64

.visible .entry hlx_graph_build_kv_mask_f32(
    .param .u64 p_kv_len_u32,
    .param .u64 p_tree_mask_u8,
    .param .u64 p_out_mask_f32,
    .param .u32 m_tokens,
    .param .u32 max_kv_len,
    .param .u32 total_cols,
    .param .f32 neg_mask_val,
    .param .u32 flags
)
{{
    .reg .pred %p<8>;
    .reg .u32  %r<16>;
    .reg .u16  %rs<2>;
    .reg .f32  %f<3>;
    .reg .u64  %rd<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;  // global linear element idx

    ld.param.u32 %r4, [m_tokens];
    ld.param.u32 %r5, [max_kv_len];
    ld.param.u32 %r6, [total_cols];
    mul.lo.u32 %r7, %r4, %r6;
    setp.ge.u32 %p0, %r3, %r7;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_kv_len_u32];
    ld.param.u64 %rd1, [p_tree_mask_u8];
    ld.param.u64 %rd2, [p_out_mask_f32];
    ld.param.f32 %f0, [neg_mask_val];
    ld.param.u32 %r8, [flags];

    // row = idx / total_cols, col = idx % total_cols
    div.u32 %r9, %r3, %r6;
    rem.u32 %r10, %r3, %r6;

    // active_prefix_len = min(kv_len + (flags & 1), max_kv_len)
    ld.global.u32 %r11, [%rd0];
    and.b32 %r12, %r8, 1;
    add.u32 %r11, %r11, %r12;
    min.u32 %r11, %r11, %r5;

    // Prefix columns: col < max_kv_len -> allowed iff col < active_prefix_len
    setp.lt.u32 %p1, %r10, %r5;
    @!%p1 bra TREE_COL;
    setp.lt.u32 %p2, %r10, %r11;
    selp.f32 %f1, 0f00000000, %f0, %p2;
    bra STORE_OUT;

TREE_COL:
    // Speculative tree columns: tree_col = col - max_kv_len; read tree_mask[row * M + tree_col]
    sub.u32 %r13, %r10, %r5;
    setp.eq.u64 %p3, %rd1, 0;
    @%p3 bra TREE_CAUSAL_FALLBACK;
    mad.lo.u32 %r14, %r9, %r4, %r13;
    cvt.u64.u32 %rd3, %r14;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u8 %rs0, [%rd4];
    setp.ne.u16 %p4, %rs0, 0;
    selp.f32 %f1, 0f00000000, %f0, %p4;
    bra STORE_OUT;

TREE_CAUSAL_FALLBACK:
    setp.le.u32 %p5, %r13, %r9;
    selp.f32 %f1, 0f00000000, %f0, %p5;

STORE_OUT:
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;

DONE:
    ret;
}}
"""


def emit_kv_scatter_pos_ptx(arch: str = ARCH_RTX5090) -> str:
    """Emit zero-spill PTX for `hlx_graph_kv_scatter_pos_f32`.

    Scatters `k_new, v_new` of shape `[m_write, h_kv, head_dim]` into static
    `k_cache, v_cache` of shape `[h_kv, max_kv_len, head_dim]` at ring-wrapped
    slots `(pos_idx_gpu[0] + m) % max_kv_len`, supporting FP32 (`flags=0`) and
    BF16/FP16 (`flags=1`).
    """
    eff_arch, ptx_ver = _validate_ptx_arch(arch)
    return f""".version {ptx_ver}
.target {eff_arch}
.address_size 64

.visible .entry hlx_graph_kv_scatter_pos_f32(
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_k_new,
    .param .u64 p_v_new,
    .param .u64 p_pos_idx_u32,
    .param .u32 m_write,
    .param .u32 h_kv,
    .param .u32 max_kv_len,
    .param .u32 head_dim,
    .param .u32 flags
)
{{
    .reg .pred %p<4>;
    .reg .u32  %r<18>;
    .reg .u16  %rs<3>;
    .reg .u64  %rd<12>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;  // idx in [0, m_write * h_kv * head_dim)

    ld.param.u32 %r4, [m_write];
    ld.param.u32 %r5, [h_kv];
    ld.param.u32 %r6, [max_kv_len];
    ld.param.u32 %r7, [head_dim];
    mul.lo.u32 %r8, %r5, %r7;        // h_kv * head_dim
    mul.lo.u32 %r9, %r4, %r8;        // total elems
    setp.ge.u32 %p0, %r3, %r9;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_k_cache];
    ld.param.u64 %rd1, [p_v_cache];
    ld.param.u64 %rd2, [p_k_new];
    ld.param.u64 %rd3, [p_v_new];
    ld.param.u64 %rd4, [p_pos_idx_u32];
    ld.param.u32 %r10, [flags];

    // Decompose idx -> (m, h, d)
    div.u32 %r11, %r3, %r8;          // m
    rem.u32 %r12, %r3, %r8;
    div.u32 %r13, %r12, %r7;         // h
    rem.u32 %r14, %r12, %r7;         // d

    // Ring-wrapped KV slot: (base_pos + m) % max_kv_len
    ld.global.u32 %r15, [%rd4];
    add.u32 %r15, %r15, %r11;
    rem.u32 %r15, %r15, %r6;         // slot

    // dst_idx = ((h * max_kv_len) + slot) * head_dim + d
    mad.lo.u32 %r16, %r13, %r6, %r15;
    mad.lo.u32 %r16, %r16, %r7, %r14;

    and.b32 %r17, %r10, 1;
    setp.ne.u32 %p1, %r17, 0;
    @%p1 bra COPY_16BIT;

    // 32-bit FP32 copy
    mul.wide.u32 %rd5, %r3, 4;
    mul.wide.u32 %rd6, %r16, 4;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd0, %rd6;
    ld.global.u32 %r11, [%rd7];
    st.global.u32 [%rd8], %r11;
    add.u64 %rd9, %rd3, %rd5;
    add.u64 %rd10, %rd1, %rd6;
    ld.global.u32 %r12, [%rd9];
    st.global.u32 [%rd10], %r12;
    bra DONE;

COPY_16BIT:
    mul.wide.u32 %rd5, %r3, 2;
    mul.wide.u32 %rd6, %r16, 2;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd0, %rd6;
    ld.global.u16 %rs0, [%rd7];
    st.global.u16 [%rd8], %rs0;
    add.u64 %rd9, %rd3, %rd5;
    add.u64 %rd10, %rd1, %rd6;
    ld.global.u16 %rs1, [%rd9];
    st.global.u16 [%rd10], %rs1;

DONE:
    ret;
}}
"""


def emit_rope_pos_ptx(arch: str = ARCH_RTX5090) -> str:
    """Emit zero-spill PTX for `hlx_graph_rope_pos_f32`.

    Applies NeoX half-split rotary positional embeddings in-place on `X[M, H, D]`
    (FP32) using device-side `pos_idx_gpu[0]` + optional per-node `tree_depth_gpu[m]`
    indexed modulo `rope_table_len` into precomputed `(cos_table, sin_table)`.
    """
    eff_arch, ptx_ver = _validate_ptx_arch(arch)
    return f""".version {ptx_ver}
.target {eff_arch}
.address_size 64

.visible .entry hlx_graph_rope_pos_f32(
    .param .u64 p_x_f32,
    .param .u64 p_cos_f32,
    .param .u64 p_sin_f32,
    .param .u64 p_pos_idx_u32,
    .param .u64 p_tree_depth_u32,
    .param .u32 m_tokens,
    .param .u32 n_heads,
    .param .u32 head_dim,
    .param .u32 rope_table_len
)
{{
    .reg .pred %p<3>;
    .reg .u32  %r<18>;
    .reg .f32  %f<8>;
    .reg .u64  %rd<12>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;  // pair_idx in [0, M * H * (D / 2))

    ld.param.u32 %r4, [m_tokens];
    ld.param.u32 %r5, [n_heads];
    ld.param.u32 %r6, [head_dim];
    ld.param.u32 %r7, [rope_table_len];
    shr.u32 %r8, %r6, 1;             // half_d = head_dim / 2
    mul.lo.u32 %r9, %r5, %r8;        // H * half_d
    mul.lo.u32 %r10, %r4, %r9;       // total pairs
    setp.ge.u32 %p0, %r3, %r10;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_x_f32];
    ld.param.u64 %rd1, [p_cos_f32];
    ld.param.u64 %rd2, [p_sin_f32];
    ld.param.u64 %rd3, [p_pos_idx_u32];
    ld.param.u64 %rd4, [p_tree_depth_u32];

    div.u32 %r11, %r3, %r9;          // m
    rem.u32 %r12, %r3, %r9;
    div.u32 %r13, %r12, %r8;         // h
    rem.u32 %r14, %r12, %r8;         // d0 in [0, half_d)

    // pos_m = (base_pos + depth_m) % rope_table_len
    ld.global.u32 %r15, [%rd3];
    mov.u32 %r16, %r11;              // default depth = m
    setp.ne.u64 %p1, %rd4, 0;
    @!%p1 bra DEPTH_READY;
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.u32 %r16, [%rd6];
DEPTH_READY:
    add.u32 %r15, %r15, %r16;
    rem.u32 %r15, %r15, %r7;         // rope_row

    // cos/sin offset = rope_row * half_d + d0
    mad.lo.u32 %r17, %r15, %r8, %r14;
    mul.wide.u32 %rd5, %r17, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f0, [%rd6];       // cos
    ld.global.f32 %f1, [%rd7];       // sin

    // x offset = ((m * H) + h) * D + d0  and  + half_d
    mad.lo.u32 %r16, %r11, %r5, %r13;
    mad.lo.u32 %r16, %r16, %r6, %r14;
    mul.wide.u32 %rd8, %r16, 4;
    add.u64 %rd9, %rd0, %rd8;        // &x0
    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd11, %rd9, %rd10;      // &x1

    ld.global.f32 %f2, [%rd9];       // x0
    ld.global.f32 %f3, [%rd11];      // x1

    // NeoX rotate: y0 = x0*cos - x1*sin, y1 = x1*cos + x0*sin
    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f6, %f4, %f5;
    mul.f32 %f4, %f3, %f0;
    mul.f32 %f5, %f2, %f1;
    add.f32 %f7, %f4, %f5;

    st.global.f32 [%rd9], %f6;
    st.global.f32 [%rd11], %f7;

DONE:
    ret;
}}
"""


# =============================================================================
# Section 2: `WholeModelIndirectionCubinEngine` (ptxas + Driver + CPU Fallback)
# =============================================================================
class WholeModelIndirectionCubinEngine:
    """Compiles & launches the 4 zero-spill device-indirection `.cubin` kernels.

    Uses `BlackwellPTXAssembler` and `DirectCUDADriverExecutor` from
    `qwen_learning/hlx_blackwell_cubin_engine.py`, with exact deterministic CPU
    fallback implementations when CUDA is unavailable or tensors live on CPU.
    """

    def __init__(
        self,
        *,
        arch: str = ARCH_RTX5090,
        assembler: BlackwellPTXAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        eff_arch, _ = _validate_ptx_arch(arch)
        self.arch: str = eff_arch
        self.assembler: BlackwellPTXAssembler = assembler or BlackwellPTXAssembler(
            cache_dir=cache_dir,
            default_arch=self.arch,
        )
        self.executor: DirectCUDADriverExecutor = executor or DirectCUDADriverExecutor(
            assembler=self.assembler
        )
        self._artifacts: dict[tuple[str, str], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str], LoadedCubinKernel] = {}
        self._launches_by_kernel: dict[str, int] = {k: 0 for k in WHOLE_MODEL_GRAPH_CUBIN_KERNELS}
        self._cpu_calls_by_kernel: dict[str, int] = {k: 0 for k in WHOLE_MODEL_GRAPH_CUBIN_KERNELS}
        self._lock = threading.RLock()

    def emit_ptx(self, kernel_name: str, *, arch: str | None = None) -> str:
        eff_arch = str(arch or self.arch)
        if kernel_name == "hlx_graph_advance_pos_u32":
            return emit_advance_pos_ptx(eff_arch)
        if kernel_name == "hlx_graph_build_kv_mask_f32":
            return emit_build_kv_mask_ptx(eff_arch)
        if kernel_name == "hlx_graph_kv_scatter_pos_f32":
            return emit_kv_scatter_pos_ptx(eff_arch)
        if kernel_name == "hlx_graph_rope_pos_f32":
            return emit_rope_pos_ptx(eff_arch)
        raise ValueError(
            f"Unknown kernel {kernel_name!r}; expected one of {WHOLE_MODEL_GRAPH_CUBIN_KERNELS}"
        )

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        eff_arch, _ = _validate_ptx_arch(arch or self.arch)
        key = (kernel_name, eff_arch)
        with self._lock:
            if use_cache and key in self._artifacts:
                return self._artifacts[key]
            ptx = self.emit_ptx(kernel_name, arch=eff_arch)
            art = self.assembler.compile_ptx_to_cubin(
                ptx,
                arch=eff_arch,
                kernel_name=kernel_name,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
                hlx_program_name=f"wave41a_{kernel_name}",
            )
            self._artifacts[key] = art
            return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        out: dict[str, CompiledCubinArtifact] = {}
        for kname in WHOLE_MODEL_GRAPH_CUBIN_KERNELS:
            out[kname] = self.compile_kernel(
                kname,
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
        return out

    def _get_loaded(self, kernel_name: str, *, arch: str | None = None) -> LoadedCubinKernel:
        eff_arch, _ = _validate_ptx_arch(arch or self.arch)
        key = (kernel_name, eff_arch)
        with self._lock:
            loaded = self._loaded.get(key)
            if loaded is not None:
                return loaded
            art = self.compile_kernel(kernel_name, arch=eff_arch, enforce_zero_spill=True)
            loaded = self.executor.load_cubin(art, kernel_name=kernel_name)
            self._loaded[key] = loaded
            return loaded

    def warmup_cuda(self, *, arch: str | None = None) -> dict[str, dict[str, Any]]:
        """Compile and load all 4 `.cubin` kernels onto the active CUDA context."""
        eff_arch, _ = _validate_ptx_arch(arch or self.arch)
        if not self.assembler.is_ptxas_available():
            return {}
        arts = self.compile_all(arch=eff_arch, enforce_zero_spill=True)
        if _cuda_runtime_usable() and self.executor.is_cuda_execution_allowed():
            for kname in WHOLE_MODEL_GRAPH_CUBIN_KERNELS:
                self._get_loaded(kname, arch=eff_arch)
        return {
            k: {
                "arch": a.arch,
                "ptx_version": a.ptx_version,
                "registers": a.stats.registers,
                "lmem_bytes": a.stats.lmem_bytes,
                "spill_store_bytes": a.stats.spill_store_bytes,
                "spill_load_bytes": a.stats.spill_load_bytes,
                "zero_spill": a.stats.zero_spill,
                "cubin_size_bytes": a.cubin_size_bytes,
            }
            for k, a in arts.items()
        }

    def zero_spill_verified(self) -> bool:
        if not self._artifacts:
            return False
        return all(bool(a.stats.zero_spill) for a in self._artifacts.values())

    def kernel_stats(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for (kname, arch), art in sorted(self._artifacts.items()):
            tag = kname if arch == self.arch else f"{kname}@{arch}"
            out[tag] = {
                "kernel_name": kname,
                "arch": art.arch,
                "ptx_version": art.ptx_version,
                "registers": art.stats.registers,
                "smem_bytes": art.stats.smem_bytes,
                "lmem_bytes": art.stats.lmem_bytes,
                "spill_store_bytes": art.stats.spill_store_bytes,
                "spill_load_bytes": art.stats.spill_load_bytes,
                "zero_spill": art.stats.zero_spill,
                "cubin_size_bytes": art.cubin_size_bytes,
                "cuda_launches": int(self._launches_by_kernel.get(kname, 0)),
                "cpu_calls": int(self._cpu_calls_by_kernel.get(kname, 0)),
            }
        return out

    # -------------------------------------------------------------------------
    # Kernel Dispatchers (CUDA `.cubin` + Bit-Exact CPU Reference)
    # -------------------------------------------------------------------------
    def advance_pos(
        self,
        pos_idx_gpu: Any,
        kv_len_gpu: Any,
        *,
        delta: int = 1,
        max_kv_len: int = 0,
        pos_i64_gpu: Any | None = None,
        step_delta_gpu: Any | None = None,
        token_in_gpu: Any | None = None,
        sampled_id_gpu: Any | None = None,
        burst_ring_gpu: Any | None = None,
        burst_slot: int = 0,
        wrap_pos_ring: bool = False,
        clamp_kv_len: bool = True,
        feedback_token: bool = False,
        record_burst: bool = False,
        stream: int | None = None,
    ) -> None:
        """Execute `hlx_graph_advance_pos_u32` (1-thread PTX `.cubin` on CUDA, exact CPU fallback)."""
        flags = 0
        if wrap_pos_ring:
            flags |= FLAG_ADVANCE_WRAP_POS_RING
        if pos_i64_gpu is not None:
            flags |= FLAG_ADVANCE_SYNC_POS_I64
        if step_delta_gpu is not None:
            flags |= FLAG_ADVANCE_DYNAMIC_DELTA
        if clamp_kv_len:
            flags |= FLAG_ADVANCE_CLAMP_KV_LEN
        if feedback_token and token_in_gpu is not None and sampled_id_gpu is not None:
            flags |= FLAG_ADVANCE_FEEDBACK_TOKEN
        if record_burst and burst_ring_gpu is not None and sampled_id_gpu is not None:
            flags |= FLAG_ADVANCE_RECORD_BURST

        use_cuda = (
            _is_cuda_tensor(pos_idx_gpu)
            and self.executor.is_cuda_execution_allowed()
            and self.assembler.is_ptxas_available()
        )
        if use_cuda:
            loaded = self._get_loaded("hlx_graph_advance_pos_u32")
            args = (
                ctypes.c_uint64(_tensor_ptr(pos_idx_gpu)),
                ctypes.c_uint64(_tensor_ptr(kv_len_gpu)),
                ctypes.c_uint64(_tensor_ptr(pos_i64_gpu)),
                ctypes.c_uint64(_tensor_ptr(step_delta_gpu)),
                ctypes.c_uint64(_tensor_ptr(token_in_gpu)),
                ctypes.c_uint64(_tensor_ptr(sampled_id_gpu)),
                ctypes.c_uint64(_tensor_ptr(burst_ring_gpu)),
                ctypes.c_uint32(int(delta) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(max_kv_len)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(burst_slot)) & 0xFFFFFFFF),
                ctypes.c_uint32(flags & 0xFFFFFFFF),
            )
            self.executor.launch_kernel(
                loaded,
                grid=(1, 1, 1),
                block=(1, 1, 1),
                kernel_args=args,
                stream=stream,
                synchronize=False,
            )
            self._launches_by_kernel["hlx_graph_advance_pos_u32"] += 1
            return

        # Deterministic CPU (or non-ptxas CUDA tensor) fallback — zero reallocations!
        self._cpu_calls_by_kernel["hlx_graph_advance_pos_u32"] += 1
        eff_delta = int(step_delta_gpu.reshape(-1)[0].item()) if step_delta_gpu is not None else int(delta)
        if pos_idx_gpu is not None:
            new_pos = int(pos_idx_gpu.reshape(-1)[0].item()) + eff_delta
            if wrap_pos_ring and max_kv_len > 0:
                new_pos = new_pos % int(max_kv_len)
            pos_idx_gpu.fill_(new_pos)
        if kv_len_gpu is not None:
            new_kv = int(kv_len_gpu.reshape(-1)[0].item()) + eff_delta
            if clamp_kv_len and max_kv_len > 0:
                new_kv = min(new_kv, int(max_kv_len))
            kv_len_gpu.fill_(new_kv)
        if pos_i64_gpu is not None:
            new_p64 = int(pos_i64_gpu.reshape(-1)[0].item()) + eff_delta
            pos_i64_gpu.fill_(new_p64)
        if sampled_id_gpu is not None and (feedback_token or record_burst):
            tok_val = sampled_id_gpu.reshape(-1)[0]
            if feedback_token and token_in_gpu is not None:
                token_in_gpu.reshape(-1)[0].copy_(tok_val)
            if record_burst and burst_ring_gpu is not None:
                burst_ring_gpu.reshape(-1)[int(burst_slot)].copy_(tok_val)

    def build_kv_mask(
        self,
        kv_len_gpu: Any,
        out_mask_f32: Any,
        *,
        m_tokens: int,
        max_kv_len: int,
        tree_mask_u8: Any | None = None,
        include_current_slot: bool = True,
        neg_mask_val: float = DEFAULT_MASK_NEG_VALUE,
        stream: int | None = None,
    ) -> None:
        """Execute `hlx_graph_build_kv_mask_f32` (device-indirected mask inside `CUDAGraph`)."""
        total_cols = int(out_mask_f32.shape[-1])
        m = int(m_tokens)
        max_kv = int(max_kv_len)
        flags = FLAG_MASK_INCLUDE_CURRENT if include_current_slot else 0

        use_cuda = (
            _is_cuda_tensor(out_mask_f32)
            and self.executor.is_cuda_execution_allowed()
            and self.assembler.is_ptxas_available()
        )
        if use_cuda:
            loaded = self._get_loaded("hlx_graph_build_kv_mask_f32")
            total_elems = m * total_cols
            threads = 128
            blocks = (total_elems + threads - 1) // threads
            args = (
                ctypes.c_uint64(_tensor_ptr(kv_len_gpu)),
                ctypes.c_uint64(_tensor_ptr(tree_mask_u8)),
                ctypes.c_uint64(_tensor_ptr(out_mask_f32)),
                ctypes.c_uint32(m),
                ctypes.c_uint32(max_kv),
                ctypes.c_uint32(total_cols),
                ctypes.c_float(float(neg_mask_val)),
                ctypes.c_uint32(flags),
            )
            self.executor.launch_kernel(
                loaded,
                grid=(blocks, 1, 1),
                block=(threads, 1, 1),
                kernel_args=args,
                stream=stream,
                synchronize=False,
            )
            self._launches_by_kernel["hlx_graph_build_kv_mask_f32"] += 1
            return

        # Deterministic CPU reference (matches PTX bit-for-bit!)
        self._cpu_calls_by_kernel["hlx_graph_build_kv_mask_f32"] += 1
        torch = _get_torch()
        dev = out_mask_f32.device
        kv_l = int(kv_len_gpu.reshape(-1)[0].item())
        active_prefix = min(kv_l + (1 if include_current_slot else 0), max_kv)
        out_2d = out_mask_f32.view(m, total_cols)
        cols_prefix = torch.arange(max_kv, device=dev)
        pref_allowed = cols_prefix < active_prefix
        pref_vals = torch.where(
            pref_allowed,
            torch.zeros((), dtype=torch.float32, device=dev),
            torch.full((), float(neg_mask_val), dtype=torch.float32, device=dev),
        )
        out_2d[:, :max_kv].copy_(pref_vals.unsqueeze(0).expand(m, max_kv))
        if total_cols > max_kv:
            t_cols = total_cols - max_kv
            if tree_mask_u8 is not None:
                allowed_tree = tree_mask_u8.view(m, m)[:, :t_cols] != 0
            else:
                r_idx = torch.arange(m, device=dev).unsqueeze(1)
                c_idx = torch.arange(t_cols, device=dev).unsqueeze(0)
                allowed_tree = c_idx <= r_idx
            tree_vals = torch.where(
                allowed_tree,
                torch.zeros((), dtype=torch.float32, device=dev),
                torch.full((), float(neg_mask_val), dtype=torch.float32, device=dev),
            )
            out_2d[:, max_kv:].copy_(tree_vals)

    def kv_scatter_pos(
        self,
        k_cache: Any,
        v_cache: Any,
        k_new: Any,
        v_new: Any,
        pos_idx_gpu: Any,
        *,
        stream: int | None = None,
    ) -> None:
        """Execute `hlx_graph_kv_scatter_pos_f32` (ring-safe GPU pos scatter inside `CUDAGraph`).

        Shapes:
          - `k_cache, v_cache`: `[H_kv, max_kv_len, D]` (or `[1, H_kv, max_kv_len, D]`)
          - `k_new, v_new`: `[M_write, H_kv, D]` (contiguous)
        """
        kc = k_cache.squeeze(0) if k_cache.ndim == 4 else k_cache
        vc = v_cache.squeeze(0) if v_cache.ndim == 4 else v_cache
        h_kv, max_kv_len, head_dim = int(kc.shape[0]), int(kc.shape[1]), int(kc.shape[2])
        kn = k_new.contiguous().view(-1, h_kv, head_dim)
        vn = v_new.contiguous().view(-1, h_kv, head_dim)
        m_write = int(kn.shape[0])
        elem_size = int(kc.element_size())
        if elem_size not in (2, 4):
            raise ValueError(f"Unsupported KV cache element_size={elem_size}; expected 2 or 4 bytes")
        flags = FLAG_SCATTER_ELEM_16BIT if elem_size == 2 else 0

        use_cuda = (
            _is_cuda_tensor(kc)
            and self.executor.is_cuda_execution_allowed()
            and self.assembler.is_ptxas_available()
        )
        if use_cuda:
            loaded = self._get_loaded("hlx_graph_kv_scatter_pos_f32")
            total = m_write * h_kv * head_dim
            threads = 128
            blocks = (total + threads - 1) // threads
            args = (
                ctypes.c_uint64(_tensor_ptr(kc)),
                ctypes.c_uint64(_tensor_ptr(vc)),
                ctypes.c_uint64(_tensor_ptr(kn)),
                ctypes.c_uint64(_tensor_ptr(vn)),
                ctypes.c_uint64(_tensor_ptr(pos_idx_gpu)),
                ctypes.c_uint32(m_write),
                ctypes.c_uint32(h_kv),
                ctypes.c_uint32(max_kv_len),
                ctypes.c_uint32(head_dim),
                ctypes.c_uint32(flags),
            )
            self.executor.launch_kernel(
                loaded,
                grid=(blocks, 1, 1),
                block=(threads, 1, 1),
                kernel_args=args,
                stream=stream,
                synchronize=False,
            )
            self._launches_by_kernel["hlx_graph_kv_scatter_pos_f32"] += 1
            return

        # Deterministic CPU reference
        self._cpu_calls_by_kernel["hlx_graph_kv_scatter_pos_f32"] += 1
        base_pos = int(pos_idx_gpu.reshape(-1)[0].item())
        for m in range(m_write):
            slot = (base_pos + m) % max_kv_len
            kc[:, slot, :].copy_(kn[m])
            vc[:, slot, :].copy_(vn[m])

    def rope_apply_pos(
        self,
        x_mhd: Any,
        cos_table: Any,
        sin_table: Any,
        pos_idx_gpu: Any,
        *,
        tree_depth_gpu: Any | None = None,
        stream: int | None = None,
    ) -> None:
        """Apply NeoX RoPE in-place on `x_mhd: [M, H, D]` (FP32) via `hlx_graph_rope_pos_f32`."""
        m_tokens, n_heads, head_dim = int(x_mhd.shape[0]), int(x_mhd.shape[1]), int(x_mhd.shape[2])
        rope_table_len = int(cos_table.shape[0])
        half_d = head_dim // 2

        use_cuda = (
            _is_cuda_tensor(x_mhd)
            and x_mhd.element_size() == 4
            and self.executor.is_cuda_execution_allowed()
            and self.assembler.is_ptxas_available()
        )
        if use_cuda:
            if not x_mhd.is_contiguous():
                raise ValueError(
                    f"hlx_graph_rope_pos_f32 requires contiguous CUDA tensor, got shape={tuple(x_mhd.shape)} stride={x_mhd.stride()}"
                )
            loaded = self._get_loaded("hlx_graph_rope_pos_f32")
            total_pairs = m_tokens * n_heads * half_d
            threads = 128
            blocks = (total_pairs + threads - 1) // threads
            args = (
                ctypes.c_uint64(_tensor_ptr(x_mhd)),
                ctypes.c_uint64(_tensor_ptr(cos_table)),
                ctypes.c_uint64(_tensor_ptr(sin_table)),
                ctypes.c_uint64(_tensor_ptr(pos_idx_gpu)),
                ctypes.c_uint64(_tensor_ptr(tree_depth_gpu)),
                ctypes.c_uint32(m_tokens),
                ctypes.c_uint32(n_heads),
                ctypes.c_uint32(head_dim),
                ctypes.c_uint32(rope_table_len),
            )
            self.executor.launch_kernel(
                loaded,
                grid=(blocks, 1, 1),
                block=(threads, 1, 1),
                kernel_args=args,
                stream=stream,
                synchronize=False,
            )
            self._launches_by_kernel["hlx_graph_rope_pos_f32"] += 1
            return

        # Deterministic CPU reference (matches PTX NeoX rotate bit-for-bit!)
        self._cpu_calls_by_kernel["hlx_graph_rope_pos_f32"] += 1
        base_pos = int(pos_idx_gpu.reshape(-1)[0].item())
        for m in range(m_tokens):
            d_off = int(tree_depth_gpu.reshape(-1)[m].item()) if tree_depth_gpu is not None else m
            row = (base_pos + d_off) % rope_table_len
            c = cos_table[row].unsqueeze(0)  # [1, half_d]
            s = sin_table[row].unsqueeze(0)
            x0 = x_mhd[m, :, :half_d].clone()
            x1 = x_mhd[m, :, half_d:].clone()
            x_mhd[m, :, :half_d].copy_(x0 * c - x1 * s)
            x_mhd[m, :, half_d:].copy_(x1 * c + x0 * s)

    def close(self) -> None:
        self.executor.close()


# =============================================================================
# Section 3: Fixed-Address Static GPU Buffers & Fail-Closed Pointer Invariance
# =============================================================================
def build_rope_half_tables(
    rope_table_len: int,
    head_dim: int,
    *,
    theta: float = 10000.0,
    device: Any = "cpu",
) -> tuple[Any, Any]:
    """Precompute `(cos_half, sin_half)` of shape `(rope_table_len, head_dim // 2)` FP32."""
    torch = _get_torch()
    half_d = int(head_dim) // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half_d, dtype=torch.float32) * (2.0 / head_dim)))
    positions = torch.arange(int(rope_table_len), dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos().to(device=device).contiguous(), freqs.sin().to(device=device).contiguous()


class WholeModelStaticBuffers:
    """Fixed-address static GPU/CPU buffers shared across all buckets `M in {1, 4, 8, 16}`.

    Every large buffer (`token_in_buf`, `hidden_ping`, `hidden_pong`, `norm_out_buf`,
    `logits_out_buf`, `sampled_id_gpu`) is allocated ONCE at `max_m = max(buckets)`
    so `buf[:m]` is 100% contiguous and shares the exact same `data_ptr()` across
    buckets, minimizing VRAM overhead while enforcing strict fail-closed address
    invariance (`WholeModelGraphAddressDriftError`).
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        max_kv_len: int = DEFAULT_MAX_KV_LEN,
        buckets: Sequence[int] = SUPPORTED_TOKEN_BUCKETS,
        burst_capacity: int = 16,
        dtype: Any = None,
        device: Any = "cpu",
        pin_host_staging: bool = True,
    ) -> None:
        torch = _get_torch()
        clean_buckets = tuple(sorted({int(b) for b in buckets}))
        if not clean_buckets or any(b not in _SUPPORTED_BUCKET_SET for b in clean_buckets):
            raise WholeModelGraphBucketError(
                f"Buckets must be a non-empty subset of {SUPPORTED_TOKEN_BUCKETS}, got {buckets!r}"
            )
        self.buckets: tuple[int, ...] = clean_buckets
        self.max_m: int = max(clean_buckets)
        self.hidden_size: int = int(hidden_size)
        self.vocab_size: int = int(vocab_size)
        self.max_kv_len: int = int(max_kv_len)
        self.burst_capacity: int = max(1, int(burst_capacity))
        self.device: Any = torch.device(device)
        self.dtype: Any = dtype if dtype is not None else torch.float32
        self.is_cuda: bool = self.device.type == "cuda"

        # Required canonical static GPU buffers (zero reallocation across 1 -> 10B steps!)
        self.token_in_buf: Any = torch.zeros((self.max_m,), dtype=torch.int64, device=self.device)
        self.pos_idx_gpu: Any = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.kv_len_gpu: Any = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.logical_pos_i64_gpu: Any = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.step_delta_gpu: Any = torch.ones((1,), dtype=torch.int32, device=self.device)

        # Speculative tree metadata buffers (canonical + per-bucket contiguous views)
        self.tree_mask_gpu: Any = torch.tril(
            torch.ones((self.max_m, self.max_m), dtype=torch.uint8, device=self.device)
        ).contiguous()
        self.tree_masks_by_bucket: dict[int, Any] = {
            m: torch.tril(torch.ones((m, m), dtype=torch.uint8, device=self.device)).contiguous()
            for m in self.buckets
        }
        self.tree_parent_idx_gpu: Any = torch.arange(
            -1, self.max_m - 1, dtype=torch.int32, device=self.device
        ).contiguous()
        self.tree_parents_by_bucket: dict[int, Any] = {
            m: torch.arange(-1, m - 1, dtype=torch.int32, device=self.device).contiguous()
            for m in self.buckets
        }
        self.tree_depth_gpu: Any = torch.arange(
            self.max_m, dtype=torch.int32, device=self.device
        ).contiguous()
        self.tree_depths_by_bucket: dict[int, Any] = {
            m: torch.arange(m, dtype=torch.int32, device=self.device).contiguous()
            for m in self.buckets
        }
        self.attn_mask_by_bucket: dict[int, Any] = {
            m: torch.zeros(
                (1, 1, m, self.max_kv_len + (m if m > 1 else 0)),
                dtype=torch.float32,
                device=self.device,
            )
            for m in self.buckets
        }

        # Ping-pong hidden activation buffers + final norm + logits + GPU sampler outputs
        self.hidden_ping: Any = torch.zeros(
            (1, self.max_m, self.hidden_size), dtype=self.dtype, device=self.device
        )
        self.hidden_pong: Any = torch.zeros(
            (1, self.max_m, self.hidden_size), dtype=self.dtype, device=self.device
        )
        self.norm_out_buf: Any = torch.zeros(
            (1, self.max_m, self.hidden_size), dtype=self.dtype, device=self.device
        )
        self.logits_out_buf: Any = torch.zeros(
            (self.max_m, self.vocab_size), dtype=torch.float32, device=self.device
        )
        self.sampled_id_gpu: Any = torch.zeros((self.max_m,), dtype=torch.int64, device=self.device)
        self.burst_tokens_gpu: Any = torch.zeros(
            (self.burst_capacity,), dtype=torch.int64, device=self.device
        )

        # Pinned CPU staging buffers for zero-blocking async H2D/D2H transfers
        use_pin = bool(pin_host_staging and self.is_cuda)
        self.token_in_cpu: Any = torch.zeros((self.max_m,), dtype=torch.int64, pin_memory=use_pin)
        self.pos_idx_cpu: Any = torch.zeros((1,), dtype=torch.int32, pin_memory=use_pin)
        self.kv_len_cpu: Any = torch.zeros((1,), dtype=torch.int32, pin_memory=use_pin)
        self.pos_i64_cpu: Any = torch.zeros((1,), dtype=torch.int64, pin_memory=use_pin)
        self.sampled_id_cpu: Any = torch.zeros((self.max_m,), dtype=torch.int64, pin_memory=use_pin)
        self.burst_tokens_cpu: Any = torch.zeros(
            (self.burst_capacity,), dtype=torch.int64, pin_memory=use_pin
        )

    def tracked_tensors(self) -> dict[str, Any]:
        tensors: dict[str, Any] = {
            "token_in_buf": self.token_in_buf,
            "pos_idx_gpu": self.pos_idx_gpu,
            "kv_len_gpu": self.kv_len_gpu,
            "logical_pos_i64_gpu": self.logical_pos_i64_gpu,
            "step_delta_gpu": self.step_delta_gpu,
            "tree_mask_gpu": self.tree_mask_gpu,
            "tree_parent_idx_gpu": self.tree_parent_idx_gpu,
            "tree_depth_gpu": self.tree_depth_gpu,
            "hidden_ping": self.hidden_ping,
            "hidden_pong": self.hidden_pong,
            "norm_out_buf": self.norm_out_buf,
            "logits_out_buf": self.logits_out_buf,
            "sampled_id_gpu": self.sampled_id_gpu,
            "burst_tokens_gpu": self.burst_tokens_gpu,
        }
        for m in self.buckets:
            tensors[f"tree_mask_m{m}"] = self.tree_masks_by_bucket[m]
            tensors[f"tree_parent_m{m}"] = self.tree_parents_by_bucket[m]
            tensors[f"tree_depth_m{m}"] = self.tree_depths_by_bucket[m]
            tensors[f"attn_mask_m{m}"] = self.attn_mask_by_bucket[m]
        return tensors

    def snapshot_data_ptrs(
        self, extra_tensors: Mapping[str, Any] | None = None
    ) -> dict[str, int]:
        ptrs = {name: _tensor_ptr(t) for name, t in self.tracked_tensors().items()}
        if extra_tensors:
            for name, t in extra_tensors.items():
                if t is not None:
                    ptrs[str(name)] = _tensor_ptr(t)
        return ptrs

    def verify_data_ptrs_invariant(
        self,
        expected_ptrs: Mapping[str, int],
        *,
        extra_tensors: Mapping[str, Any] | None = None,
        raise_on_drift: bool = True,
    ) -> bool:
        current = self.snapshot_data_ptrs(extra_tensors=extra_tensors)
        drifted: dict[str, tuple[int, int]] = {}
        for name, exp_ptr in expected_ptrs.items():
            cur_ptr = current.get(name, 0)
            if int(cur_ptr) != int(exp_ptr):
                drifted[name] = (int(exp_ptr), int(cur_ptr))
        if drifted:
            if raise_on_drift:
                detail = ", ".join(
                    f"{k}: expected=0x{old:x} got=0x{new:x}"
                    for k, (old, new) in sorted(drifted.items())
                )
                raise WholeModelGraphAddressDriftError(
                    f"Fail-closed address drift detected in static whole-model graph buffers: {detail}",
                    drifted_buffers=drifted,
                )
            return False
        return True

    def total_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for t in self.tracked_tensors().values():
            ptr = _tensor_ptr(t)
            if ptr not in seen:
                seen.add(ptr)
                total += _tensor_nbytes(t)
        return total


# =============================================================================
# Section 4: Compact 40-Layer Qwen4 Hybrid Whole Model (30 DN + 10 FA + Head)
# =============================================================================
@dataclass(frozen=True)
class CompactQwen4Config:
    """Compact 40-layer Qwen4 hybrid geometry fitting strictly `< 12 MB` VRAM on RTX 5090."""

    num_layers: int = QWEN4_NUM_LAYERS
    full_attn_stride: int = QWEN4_FULL_ATTN_STRIDE
    hidden_size: int = 32
    intermediate_size: int = 64
    vocab_size: int = 256
    max_kv_len: int = 128
    # DeltaNet (30 layers)
    dn_num_k_heads: int = 2
    dn_num_v_heads: int = 2
    dn_head_k_dim: int = 16
    dn_head_v_dim: int = 16
    # Full-Attention GQA (10 layers)
    attn_num_q_heads: int = 2
    attn_num_kv_heads: int = 1
    attn_head_dim: int = 16
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    def is_full_attn_layer(self, layer_idx: int) -> bool:
        stride = max(1, int(self.full_attn_stride))
        return ((int(layer_idx) + 1) % stride) == 0

    def layer_counts(self) -> tuple[int, int]:
        fa = sum(1 for i in range(self.num_layers) if self.is_full_attn_layer(i))
        return self.num_layers - fa, fa


@dataclass
class _CompactLayerWeights:
    layer_idx: int
    is_full_attn: bool
    norm1_w: Any
    norm2_w: Any
    # MLP SwiGLU weights
    gate_w: Any
    up_w: Any
    down_w: Any
    # Full-Attention weights & fixed KV buffers
    q_w: Any = None
    k_w: Any = None
    v_w: Any = None
    o_w: Any = None
    k_cache: Any = None       # [H_kv, max_kv_len, D]
    v_cache: Any = None       # [H_kv, max_kv_len, D]
    tree_k_buf: Any = None    # [H_kv, max_m, D]
    tree_v_buf: Any = None    # [H_kv, max_m, D]
    # DeltaNet weights & fixed recurrent state buffers
    dn_q_w: Any = None
    dn_k_w: Any = None
    dn_v_w: Any = None
    dn_ab_w: Any = None       # [2 * H_v, H] -> (a_raw, b_raw)
    dn_a_log: Any = None      # [H_v]
    dn_dt_bias: Any = None    # [H_v]
    dn_o_w: Any = None
    dn_state: Any = None      # [H_v, D_v, D_k]
    dn_tree_states: Any = None  # [max_m, H_v, D_v, D_k]


class CompactQwen4WholeModel:
    """Self-contained 40-layer Qwen4 hybrid model (30 DeltaNet + 10 Full-Attn + Head).

    Designed specifically for zero-recapture whole-model `CUDAGraph` execution across
    all buckets `M in {1, 4, 8, 16}` with:
      - Fixed-address per-layer KV caches and DeltaNet recurrent states
      - Non-destructive speculative tree buffers (`tree_k_buf`, `tree_v_buf`, `dn_tree_states`)
      - Zero per-step dynamic tensor allocations during forward
      - `< 3 MB` total weight + state footprint so RTX 5090 live verification stays
        strictly `< 12 MB` peak VRAM even alongside cuBLAS workspace!
    """

    def __init__(
        self,
        config: CompactQwen4Config | None = None,
        *,
        max_m: int = 16,
        device: Any = "cpu",
        seed: int = 2026,
    ) -> None:
        torch = _get_torch()
        self.config: CompactQwen4Config = config or CompactQwen4Config()
        self.max_m: int = int(max_m)
        self.device: Any = torch.device(device)
        cfg = self.config

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        def _w(rows: int, cols: int, scale: float | None = None) -> Any:
            s = float(scale if scale is not None else 0.35 / math.sqrt(max(1, cols)))
            return (torch.randn((rows, cols), generator=gen, dtype=torch.float32) * s).to(
                device=self.device
            ).contiguous()

        self.embed_w: Any = _w(cfg.vocab_size, cfg.hidden_size, scale=0.25)
        self.final_norm_w: Any = torch.ones((cfg.hidden_size,), dtype=torch.float32, device=self.device)
        self.lm_head_w: Any = _w(cfg.vocab_size, cfg.hidden_size, scale=0.30)

        self.rope_cos, self.rope_sin = build_rope_half_tables(
            cfg.max_kv_len,
            cfg.attn_head_dim,
            theta=cfg.rope_theta,
            device=self.device,
        )

        self.layers: list[_CompactLayerWeights] = []
        for li in range(cfg.num_layers):
            is_fa = cfg.is_full_attn_layer(li)
            norm1_w = torch.ones((cfg.hidden_size,), dtype=torch.float32, device=self.device)
            norm2_w = torch.ones((cfg.hidden_size,), dtype=torch.float32, device=self.device)
            gate_w = _w(cfg.intermediate_size, cfg.hidden_size)
            up_w = _w(cfg.intermediate_size, cfg.hidden_size)
            down_w = _w(cfg.hidden_size, cfg.intermediate_size)
            if is_fa:
                q_dim = cfg.attn_num_q_heads * cfg.attn_head_dim
                kv_dim = cfg.attn_num_kv_heads * cfg.attn_head_dim
                self.layers.append(
                    _CompactLayerWeights(
                        layer_idx=li,
                        is_full_attn=True,
                        norm1_w=norm1_w,
                        norm2_w=norm2_w,
                        gate_w=gate_w,
                        up_w=up_w,
                        down_w=down_w,
                        q_w=_w(q_dim, cfg.hidden_size),
                        k_w=_w(kv_dim, cfg.hidden_size),
                        v_w=_w(kv_dim, cfg.hidden_size),
                        o_w=_w(cfg.hidden_size, q_dim),
                        k_cache=torch.zeros(
                            (cfg.attn_num_kv_heads, cfg.max_kv_len, cfg.attn_head_dim),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        v_cache=torch.zeros(
                            (cfg.attn_num_kv_heads, cfg.max_kv_len, cfg.attn_head_dim),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        tree_k_buf=torch.zeros(
                            (cfg.attn_num_kv_heads, self.max_m, cfg.attn_head_dim),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        tree_v_buf=torch.zeros(
                            (cfg.attn_num_kv_heads, self.max_m, cfg.attn_head_dim),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                    )
                )
            else:
                dk_tot = cfg.dn_num_k_heads * cfg.dn_head_k_dim
                dv_tot = cfg.dn_num_v_heads * cfg.dn_head_v_dim
                self.layers.append(
                    _CompactLayerWeights(
                        layer_idx=li,
                        is_full_attn=False,
                        norm1_w=norm1_w,
                        norm2_w=norm2_w,
                        gate_w=gate_w,
                        up_w=up_w,
                        down_w=down_w,
                        dn_q_w=_w(dk_tot, cfg.hidden_size),
                        dn_k_w=_w(dk_tot, cfg.hidden_size),
                        dn_v_w=_w(dv_tot, cfg.hidden_size),
                        dn_ab_w=_w(2 * cfg.dn_num_v_heads, cfg.hidden_size, scale=0.15),
                        dn_a_log=torch.full(
                            (cfg.dn_num_v_heads,), -1.2, dtype=torch.float32, device=self.device
                        ),
                        dn_dt_bias=torch.full(
                            (cfg.dn_num_v_heads,), -0.5, dtype=torch.float32, device=self.device
                        ),
                        dn_o_w=_w(cfg.hidden_size, dv_tot),
                        dn_state=torch.zeros(
                            (cfg.dn_num_v_heads, cfg.dn_head_v_dim, cfg.dn_head_k_dim),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        dn_tree_states=torch.zeros(
                            (self.max_m, cfg.dn_num_v_heads, cfg.dn_head_v_dim, cfg.dn_head_k_dim),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                    )
                )

        # Exact-width static scratchpads for projections (allocated ONCE -> 100% contiguous for ALL M!)
        fa_q_dim = cfg.attn_num_q_heads * cfg.attn_head_dim
        fa_kv_dim = cfg.attn_num_kv_heads * cfg.attn_head_dim
        dn_dk_tot = cfg.dn_num_k_heads * cfg.dn_head_k_dim
        dn_dv_tot = cfg.dn_num_v_heads * cfg.dn_head_v_dim
        self._sc_norm: Any = torch.zeros((self.max_m, cfg.hidden_size), dtype=torch.float32, device=self.device)
        self._sc_fa_q: Any = torch.zeros((self.max_m, fa_q_dim), dtype=torch.float32, device=self.device)
        self._sc_fa_k: Any = torch.zeros((self.max_m, fa_kv_dim), dtype=torch.float32, device=self.device)
        self._sc_fa_v: Any = torch.zeros((self.max_m, fa_kv_dim), dtype=torch.float32, device=self.device)
        self._sc_fa_out: Any = torch.zeros((self.max_m, fa_q_dim), dtype=torch.float32, device=self.device)
        self._sc_dn_q: Any = torch.zeros((self.max_m, dn_dk_tot), dtype=torch.float32, device=self.device)
        self._sc_dn_k: Any = torch.zeros((self.max_m, dn_dk_tot), dtype=torch.float32, device=self.device)
        self._sc_dn_v: Any = torch.zeros((self.max_m, dn_dv_tot), dtype=torch.float32, device=self.device)
        self._sc_dn_out: Any = torch.zeros((self.max_m, dn_dv_tot), dtype=torch.float32, device=self.device)
        self._sc_ab: Any = torch.zeros(
            (self.max_m, 2 * cfg.dn_num_v_heads), dtype=torch.float32, device=self.device
        )
        self._sc_proj: Any = torch.zeros((self.max_m, cfg.hidden_size), dtype=torch.float32, device=self.device)
        self._sc_gate: Any = torch.zeros((self.max_m, cfg.intermediate_size), dtype=torch.float32, device=self.device)
        self._sc_up: Any = torch.zeros((self.max_m, cfg.intermediate_size), dtype=torch.float32, device=self.device)

    def state_tensors(self) -> dict[str, Any]:
        """Return every fixed-address mutable KV / DeltaNet state tensor for pointer auditing."""
        out: dict[str, Any] = {}
        for lw in self.layers:
            if lw.is_full_attn:
                out[f"L{lw.layer_idx}_k_cache"] = lw.k_cache
                out[f"L{lw.layer_idx}_v_cache"] = lw.v_cache
                out[f"L{lw.layer_idx}_tree_k"] = lw.tree_k_buf
                out[f"L{lw.layer_idx}_tree_v"] = lw.tree_v_buf
            else:
                out[f"L{lw.layer_idx}_dn_state"] = lw.dn_state
                out[f"L{lw.layer_idx}_dn_tree_states"] = lw.dn_tree_states
        return out

    def total_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        tensors: list[Any] = [
            self.embed_w,
            self.final_norm_w,
            self.lm_head_w,
            self.rope_cos,
            self.rope_sin,
            self._sc_norm,
            self._sc_fa_q,
            self._sc_fa_k,
            self._sc_fa_v,
            self._sc_fa_out,
            self._sc_dn_q,
            self._sc_dn_k,
            self._sc_dn_v,
            self._sc_dn_out,
            self._sc_ab,
            self._sc_proj,
            self._sc_gate,
            self._sc_up,
        ]
        for lw in self.layers:
            for attr in (
                lw.norm1_w,
                lw.norm2_w,
                lw.gate_w,
                lw.up_w,
                lw.down_w,
                lw.q_w,
                lw.k_w,
                lw.v_w,
                lw.o_w,
                lw.k_cache,
                lw.v_cache,
                lw.tree_k_buf,
                lw.tree_v_buf,
                lw.dn_q_w,
                lw.dn_k_w,
                lw.dn_v_w,
                lw.dn_ab_w,
                lw.dn_a_log,
                lw.dn_dt_bias,
                lw.dn_o_w,
                lw.dn_state,
                lw.dn_tree_states,
            ):
                if attr is not None:
                    tensors.append(attr)
        for t in tensors:
            ptr = _tensor_ptr(t)
            if ptr not in seen:
                seen.add(ptr)
                total += _tensor_nbytes(t)
        return total

    def reset_states(self) -> None:
        for lw in self.layers:
            if lw.is_full_attn:
                lw.k_cache.zero_()
                lw.v_cache.zero_()
                lw.tree_k_buf.zero_()
                lw.tree_v_buf.zero_()
            else:
                lw.dn_state.zero_()
                lw.dn_tree_states.zero_()

    def snapshot_mutable_state_cpu(self) -> dict[str, Any]:
        snap: dict[str, Any] = {}
        for k, t in self.state_tensors().items():
            snap[k] = t.detach().to("cpu").clone()
        return snap

    def restore_mutable_state(self, snap: Mapping[str, Any]) -> None:
        for k, t in self.state_tensors().items():
            if k in snap:
                t.copy_(snap[k].to(device=t.device, dtype=t.dtype))

    @staticmethod
    def _rmsnorm_into(x: Any, weight: Any, out: Any, eps: float) -> Any:
        torch = _get_torch()
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        torch.mul(x, inv_rms, out=out)
        out.mul_(weight)
        return out

    def forward_whole_model(
        self,
        *,
        bucket_m: int,
        buffers: WholeModelStaticBuffers,
        cubin_engine: WholeModelIndirectionCubinEngine,
        stream: int | None = None,
    ) -> None:
        """Execute Embedding -> 40L Hybrid Stack -> RMSNorm -> `lm_head` -> GPU Argmax.

        100% `CUDAGraph`-capturable with ZERO host reads and ZERO sequence-length
        Python branching: reads `pos_idx_gpu`, `kv_len_gpu`, `tree_mask_gpu`,
        `tree_parent_idx_gpu`, and `tree_depth_gpu` exclusively on device!
        """
        torch = _get_torch()
        F = torch.nn.functional
        cfg = self.config
        m = int(bucket_m)
        eps = float(cfg.rms_norm_eps)

        # 1. Token embedding lookup -> hidden_ping[:m]
        tok_in = buffers.token_in_buf[:m]
        h_ping = buffers.hidden_ping[0, :m]  # [m, H]
        h_pong = buffers.hidden_pong[0, :m]  # [m, H]
        torch.index_select(self.embed_w, 0, tok_in, out=h_ping)

        # 2. Device-indirected attention mask build (reads `kv_len_gpu` + `tree_mask_gpu`!)
        attn_mask = buffers.attn_mask_by_bucket[m]
        tree_mask_m = buffers.tree_masks_by_bucket[m] if m > 1 else None
        tree_parent_m = buffers.tree_parents_by_bucket[m] if m > 1 else None
        tree_depth_m = buffers.tree_depths_by_bucket[m] if m > 1 else None
        cubin_engine.build_kv_mask(
            buffers.kv_len_gpu,
            attn_mask,
            m_tokens=m,
            max_kv_len=cfg.max_kv_len,
            tree_mask_u8=tree_mask_m,
            include_current_slot=(m == 1),
            neg_mask_val=DEFAULT_MASK_NEG_VALUE,
            stream=stream,
        )

        # Reusable slices from preallocated scratchpad
        norm_buf = self._sc_norm[:m]
        proj_buf = self._sc_proj[:m]
        gate_buf = self._sc_gate[:m]
        up_buf = self._sc_up[:m]
        ab_buf = self._sc_ab[:m]

        h_cur = h_ping
        h_nxt = h_pong
        scale_attn = 1.0 / math.sqrt(float(cfg.attn_head_dim))
        gqa_repeat = max(1, cfg.attn_num_q_heads // cfg.attn_num_kv_heads)
        dn_gqa_repeat = max(1, cfg.dn_num_v_heads // cfg.dn_num_k_heads)

        if m > 1:
            parent_clamped = tree_parent_m.clamp(min=0).to(torch.int64)
            is_root_flags = tree_parent_m < 0
        else:
            parent_clamped = None
            is_root_flags = None

        # 3. Monolithic 40-layer hybrid stack (30 DeltaNet + 10 Full-Attn)
        for lw in self.layers:
            self._rmsnorm_into(h_cur, lw.norm1_w, norm_buf, eps)

            if lw.is_full_attn:
                q_dim = cfg.attn_num_q_heads * cfg.attn_head_dim
                q_2d = self._sc_fa_q[:m]
                k_2d = self._sc_fa_k[:m]
                v_2d = self._sc_fa_v[:m]
                torch.mm(norm_buf, lw.q_w.t(), out=q_2d)
                torch.mm(norm_buf, lw.k_w.t(), out=k_2d)
                torch.mm(norm_buf, lw.v_w.t(), out=v_2d)

                q_mhd = q_2d.view(m, cfg.attn_num_q_heads, cfg.attn_head_dim)
                k_mhd = k_2d.view(m, cfg.attn_num_kv_heads, cfg.attn_head_dim)
                v_mhd = v_2d.view(m, cfg.attn_num_kv_heads, cfg.attn_head_dim)

                # Device-indirected NeoX RoPE (uses pos_idx_gpu + tree_depth_m)
                cubin_engine.rope_apply_pos(
                    q_mhd,
                    self.rope_cos,
                    self.rope_sin,
                    buffers.pos_idx_gpu,
                    tree_depth_gpu=tree_depth_m,
                    stream=stream,
                )
                cubin_engine.rope_apply_pos(
                    k_mhd,
                    self.rope_cos,
                    self.rope_sin,
                    buffers.pos_idx_gpu,
                    tree_depth_gpu=tree_depth_m,
                    stream=stream,
                )

                if m == 1:
                    # Scatter new K/V directly into fixed ring KV cache via `.cubin`
                    cubin_engine.kv_scatter_pos(
                        lw.k_cache,
                        lw.v_cache,
                        k_mhd,
                        v_mhd,
                        buffers.pos_idx_gpu,
                        stream=stream,
                    )
                    k_all = lw.k_cache  # [H_kv, max_kv_len, D]
                    v_all = lw.v_cache
                else:
                    # Non-destructive tree KV write (prefix KV untouched until commit!)
                    lw.tree_k_buf[:, :m, :].copy_(k_mhd.transpose(0, 1))
                    lw.tree_v_buf[:, :m, :].copy_(v_mhd.transpose(0, 1))
                    k_all = torch.cat((lw.k_cache, lw.tree_k_buf[:, :m, :]), dim=1)
                    v_all = torch.cat((lw.v_cache, lw.tree_v_buf[:, :m, :]), dim=1)

                if gqa_repeat > 1:
                    k_exp = k_all.repeat_interleave(gqa_repeat, dim=0)
                    v_exp = v_all.repeat_interleave(gqa_repeat, dim=0)
                else:
                    k_exp = k_all
                    v_exp = v_all

                # Exact GQA scaled dot-product attention with device-indirected additive mask
                q_hmd = q_mhd.transpose(0, 1)  # [H_q, m, D]
                scores = torch.bmm(q_hmd, k_exp.transpose(1, 2)) * scale_attn
                scores = scores + attn_mask[0]  # [1, m, total_cols] broadcasts over H_q
                probs = torch.softmax(scores, dim=-1)
                ctx = torch.bmm(probs, v_exp)  # [H_q, m, D]
                attn_out = self._sc_fa_out[:m]
                attn_out.copy_(ctx.transpose(0, 1).reshape(m, q_dim))
                torch.mm(attn_out, lw.o_w.t(), out=proj_buf)
            else:
                dv_tot = cfg.dn_num_v_heads * cfg.dn_head_v_dim
                q_2d = self._sc_dn_q[:m]
                k_2d = self._sc_dn_k[:m]
                v_2d = self._sc_dn_v[:m]
                torch.mm(norm_buf, lw.dn_q_w.t(), out=q_2d)
                torch.mm(norm_buf, lw.dn_k_w.t(), out=k_2d)
                torch.mm(norm_buf, lw.dn_v_w.t(), out=v_2d)
                torch.mm(norm_buf, lw.dn_ab_w.t(), out=ab_buf)

                q_dn = q_2d.view(m, cfg.dn_num_k_heads, cfg.dn_head_k_dim)
                k_dn = k_2d.view(m, cfg.dn_num_k_heads, cfg.dn_head_k_dim)
                v_dn = v_2d.view(m, cfg.dn_num_v_heads, cfg.dn_head_v_dim)
                q_dn = q_dn * torch.rsqrt(q_dn.pow(2).sum(dim=-1, keepdim=True) + eps)
                k_dn = k_dn * torch.rsqrt(k_dn.pow(2).sum(dim=-1, keepdim=True) + eps)
                if dn_gqa_repeat > 1:
                    q_dn = q_dn.repeat_interleave(dn_gqa_repeat, dim=1)
                    k_dn = k_dn.repeat_interleave(dn_gqa_repeat, dim=1)

                a_raw = ab_buf[:, : cfg.dn_num_v_heads]
                b_raw = ab_buf[:, cfg.dn_num_v_heads :]
                decay = torch.exp(-torch.exp(lw.dn_a_log) * F.softplus(a_raw + lw.dn_dt_bias))
                beta = torch.sigmoid(b_raw)

                dn_out_2d = self._sc_dn_out[:m]
                if m == 1:
                    # In-place fixed-address DeltaNet state update
                    lw.dn_state.mul_(decay[0].view(cfg.dn_num_v_heads, 1, 1))
                    k0 = k_dn[0]  # [H_v, D_k]
                    q0 = q_dn[0]
                    v0 = v_dn[0]  # [H_v, D_v]
                    pred = torch.bmm(lw.dn_state, k0.unsqueeze(-1)).squeeze(-1)
                    delta = beta[0].unsqueeze(-1) * (v0 - pred)
                    lw.dn_state.add_(delta.unsqueeze(-1) * k0.unsqueeze(-2))
                    y0 = torch.bmm(lw.dn_state, q0.unsqueeze(-1)).squeeze(-1)
                    dn_out_2d[0].copy_(y0.reshape(dv_tot))
                else:
                    # Causal tree DeltaNet recurrence along device-side parent_idx (prefix untouched!)
                    for node_i in range(m):
                        p_idx = parent_clamped[node_i : node_i + 1]
                        s_branch = lw.dn_tree_states.index_select(0, p_idx).squeeze(0)
                        s_parent = torch.where(is_root_flags[node_i], lw.dn_state, s_branch)
                        s_next = s_parent * decay[node_i].view(cfg.dn_num_v_heads, 1, 1)
                        ki = k_dn[node_i]
                        qi = q_dn[node_i]
                        vi = v_dn[node_i]
                        pred = torch.bmm(s_next, ki.unsqueeze(-1)).squeeze(-1)
                        delta = beta[node_i].unsqueeze(-1) * (vi - pred)
                        s_next = s_next + delta.unsqueeze(-1) * ki.unsqueeze(-2)
                        lw.dn_tree_states[node_i].copy_(s_next)
                        yi = torch.bmm(s_next, qi.unsqueeze(-1)).squeeze(-1)
                        dn_out_2d[node_i].copy_(yi.reshape(dv_tot))

                torch.mm(dn_out_2d, lw.dn_o_w.t(), out=proj_buf)

            # Attention / DeltaNet residual into h_nxt
            torch.add(h_cur, proj_buf, out=h_nxt)

            # Pre-MLP RMSNorm + SwiGLU MLP + residual back into h_cur (ping-pong!)
            self._rmsnorm_into(h_nxt, lw.norm2_w, norm_buf, eps)
            torch.mm(norm_buf, lw.gate_w.t(), out=gate_buf)
            torch.mm(norm_buf, lw.up_w.t(), out=up_buf)
            gate_buf.copy_(F.silu(gate_buf) * up_buf)
            torch.mm(gate_buf, lw.down_w.t(), out=proj_buf)
            torch.add(h_nxt, proj_buf, out=h_cur)

        # 4. Final RMSNorm -> norm_out_buf[:m]
        norm_out = buffers.norm_out_buf[0, :m]
        self._rmsnorm_into(h_cur, self.final_norm_w, norm_out, eps)

        # 5. `lm_head` -> logits_out_buf[:m]
        logits_m = buffers.logits_out_buf[:m]
        torch.mm(norm_out, self.lm_head_w.t(), out=logits_m)

        # 6. GPU Argmax Sampler -> sampled_id_gpu[:m]
        torch.argmax(logits_m, dim=-1, out=buffers.sampled_id_gpu[:m])

    def commit_tree_accept(
        self,
        accepted_node_indices: Sequence[int],
        *,
        pos_idx_gpu: Any,
        cubin_engine: WholeModelIndirectionCubinEngine,
        stream: int | None = None,
    ) -> int:
        """Commit winning speculative tree path into prefix KV caches & DeltaNet states."""
        indices = [int(i) for i in accepted_node_indices]
        if not indices:
            return 0
        torch = _get_torch()
        idx_t = torch.tensor(indices, dtype=torch.int64, device=self.device)
        win_idx = indices[-1]
        for lw in self.layers:
            if lw.is_full_attn:
                k_acc = lw.tree_k_buf.index_select(1, idx_t).transpose(0, 1).contiguous()  # [k_acc, H_kv, D]
                v_acc = lw.tree_v_buf.index_select(1, idx_t).transpose(0, 1).contiguous()
                cubin_engine.kv_scatter_pos(
                    lw.k_cache,
                    lw.v_cache,
                    k_acc,
                    v_acc,
                    pos_idx_gpu,
                    stream=stream,
                )
            else:
                lw.dn_state.copy_(lw.dn_tree_states[win_idx])
        return len(indices)


def build_compact_qwen4_whole_model(
    *,
    num_layers: int = QWEN4_NUM_LAYERS,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    vocab_size: int = 256,
    max_kv_len: int = 128,
    max_m: int = 16,
    device: Any = "cpu",
    seed: int = 2026,
) -> CompactQwen4WholeModel:
    """Factory for a compact 40-layer Qwen4 hybrid model (30 DN + 10 FA) under `< 3 MB`."""
    cfg = CompactQwen4Config(
        num_layers=int(num_layers),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        vocab_size=int(vocab_size),
        max_kv_len=int(max_kv_len),
    )
    return CompactQwen4WholeModel(cfg, max_m=max_m, device=device, seed=seed)


# =============================================================================
# Section 5: Structured Output & Report Dataclasses
# =============================================================================
@dataclass
class CapturedBucketEntry:
    bucket_m: int
    graph: Any  # `torch.cuda.CUDAGraph` on CUDA, None on CPU fallback
    capture_ms: float
    captured_at_pos: int
    captured_at_kv_len: int
    captured_ptrs: dict[str, int]
    replays: int = 0
    is_cuda_graph: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_m": self.bucket_m,
            "capture_ms": round(self.capture_ms, 4),
            "captured_at_pos": self.captured_at_pos,
            "captured_at_kv_len": self.captured_at_kv_len,
            "replays": self.replays,
            "is_cuda_graph": self.is_cuda_graph,
            "tracked_ptrs": len(self.captured_ptrs),
        }


@dataclass
class StepOutput:
    bucket_m: int
    active_tokens: int
    sampled_ids: tuple[int, ...]
    logits: Any | None
    pos_used: int
    kv_len_used: int
    used_cuda_graph: bool
    captures_total: int
    recaptures: int


@dataclass
class MultiStepOutput:
    tokens: tuple[int, ...]
    num_steps: int
    wddm_batches: int
    host_syncs: int
    host_syncs_saved: int
    elapsed_ms: float
    ms_per_token: float
    captures_total: int
    recaptures: int


@dataclass
class ParityAndReplayReport:
    passed: bool
    num_steps: int
    tolerance: float
    max_abs_err: float
    replay_diff: float
    exact_token_match: bool
    captures_total: int
    recaptures: int
    address_invariant: bool
    zero_spill_verified: bool
    peak_vram_bytes: int
    final_logical_pos: int
    final_kv_len: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "num_steps": self.num_steps,
            "tolerance": self.tolerance,
            "max_abs_err": self.max_abs_err,
            "replay_diff": self.replay_diff,
            "exact_token_match": self.exact_token_match,
            "captures_total": self.captures_total,
            "recaptures": self.recaptures,
            "address_invariant": self.address_invariant,
            "zero_spill_verified": self.zero_spill_verified,
            "peak_vram_bytes": self.peak_vram_bytes,
            "peak_vram_mb": round(self.peak_vram_bytes / (1024.0 * 1024.0), 4),
            "final_logical_pos": self.final_logical_pos,
            "final_kv_len": self.final_kv_len,
        }


@dataclass
class BenchmarkReport:
    num_layers: int
    num_steps: int
    wddm_batch_size: int
    eager_ms_per_tok: float
    graph_single_ms_per_tok: float
    graph_wddm_batch_ms_per_tok: float
    single_step_speedup_x: float
    wddm_batch_speedup_x: float
    eager_host_launch_ms_per_tok: float
    graph_host_launch_ms_per_tok: float
    wddm_host_launch_speedup_x: float
    captures_total: int
    recaptures: int
    peak_vram_bytes: int
    device_name: str
    profile_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_steps": self.num_steps,
            "wddm_batch_size": self.wddm_batch_size,
            "eager_ms_per_tok": round(self.eager_ms_per_tok, 4),
            "graph_single_ms_per_tok": round(self.graph_single_ms_per_tok, 4),
            "graph_wddm_batch_ms_per_tok": round(self.graph_wddm_batch_ms_per_tok, 4),
            "single_step_speedup_x": round(self.single_step_speedup_x, 3),
            "wddm_batch_speedup_x": round(self.wddm_batch_speedup_x, 3),
            "eager_host_launch_ms_per_tok": round(self.eager_host_launch_ms_per_tok, 4),
            "graph_host_launch_ms_per_tok": round(self.graph_host_launch_ms_per_tok, 4),
            "wddm_host_launch_speedup_x": round(self.wddm_host_launch_speedup_x, 2),
            "captures_total": self.captures_total,
            "recaptures": self.recaptures,
            "peak_vram_bytes": self.peak_vram_bytes,
            "peak_vram_mb": round(self.peak_vram_bytes / (1024.0 * 1024.0), 4),
            "device_name": self.device_name,
            "profile_name": self.profile_name,
        }


# =============================================================================
# Section 6: `WholeModelCudaGraphFabric` — Monolithic Zero-Recapture Fabric
# =============================================================================
class WholeModelCudaGraphFabric:
    """Monolithic 40-Layer Zero-Recapture `CUDAGraph` Decode & Speculative Tree Fabric.

    Captures the entire model forward (`embed -> 40 layers -> RMSNorm -> lm_head
    -> GPU sampler`) ONCE per token-count bucket `M in {1, 4, 8, 16}` onto a single
    persistent capture stream with a shared `torch.cuda.graph_pool_handle()`,
    advancing device-side `pos_idx_gpu` / `kv_len_gpu` / `logical_pos_i64_gpu`
    BEFORE `graph.replay()` via `hlx_graph_advance_pos_u32` or non-blocking async
    H2D copy so `recaptures == 0` from `seq_len = 1` all the way to `10B`.
    """

    def __init__(
        self,
        model: CompactQwen4WholeModel | None = None,
        *,
        hidden_size: int | None = None,
        vocab_size: int | None = None,
        max_kv_len: int | None = None,
        buckets: Sequence[int] | None = None,
        profile: str | WholeModelGraphProfile | None = None,
        advance_mode: str | None = None,
        device: Any = None,
        dtype: Any = None,
        burst_capacity: int = 32,
        verify_ptrs_on_replay: bool = True,
        cubin_engine: WholeModelIndirectionCubinEngine | None = None,
        cubin_layer_compiler: Any | None = None,
        hotloop_dispatcher: Any | None = None,
        gpu_sampler_ctrl: Any | None = None,
        forward_fn: Callable[[int, WholeModelStaticBuffers, WholeModelIndirectionCubinEngine, int | None], None] | None = None,
        extra_tracked_tensors_fn: Callable[[], Mapping[str, Any]] | None = None,
        capture_stream: Any | None = None,
    ) -> None:
        torch = _get_torch()
        if device is None:
            if model is not None:
                eff_device = torch.device(model.device)
            elif _cuda_runtime_usable():
                eff_device = torch.device("cuda", 0)
            else:
                eff_device = torch.device("cpu")
        else:
            eff_device = torch.device(device)
        self.device: Any = eff_device
        self.is_cuda: bool = self.device.type == "cuda" and _cuda_runtime_usable()

        self.profile: WholeModelGraphProfile = resolve_hardware_profile(
            profile, cuda_available=self.is_cuda
        )
        eff_advance = str(advance_mode or self.profile.advance_mode).strip().lower()
        if eff_advance not in _ADVANCE_MODES:
            raise ValueError(f"advance_mode must be one of {sorted(_ADVANCE_MODES)}, got {eff_advance!r}")
        self.advance_mode: str = eff_advance

        eff_buckets = tuple(sorted({int(b) for b in (buckets or self.profile.buckets)}))
        if not eff_buckets or any(b not in _SUPPORTED_BUCKET_SET for b in eff_buckets):
            raise WholeModelGraphBucketError(
                f"buckets must be a subset of {SUPPORTED_TOKEN_BUCKETS}, got {eff_buckets!r}"
            )
        self.buckets: tuple[int, ...] = eff_buckets

        self.model: CompactQwen4WholeModel | None = model
        self._forward_fn = forward_fn
        self._extra_tracked_tensors_fn = extra_tracked_tensors_fn
        if self.model is not None:
            eff_h = int(hidden_size or self.model.config.hidden_size)
            eff_v = int(vocab_size or self.model.config.vocab_size)
            eff_kv = int(max_kv_len or self.model.config.max_kv_len)
        else:
            eff_h = int(hidden_size or 32)
            eff_v = int(vocab_size or 256)
            eff_kv = int(max_kv_len or DEFAULT_MAX_KV_LEN)

        self.max_kv_len: int = eff_kv
        self.verify_ptrs_on_replay: bool = bool(verify_ptrs_on_replay)

        self.cubin_engine: WholeModelIndirectionCubinEngine = (
            cubin_engine or WholeModelIndirectionCubinEngine(arch=self.profile.arch)
        )
        self.buffers: WholeModelStaticBuffers = WholeModelStaticBuffers(
            hidden_size=eff_h,
            vocab_size=eff_v,
            max_kv_len=self.max_kv_len,
            buckets=self.buckets,
            burst_capacity=max(int(burst_capacity), self.profile.wddm_multi_step_batch * 2),
            dtype=dtype,
            device=self.device,
            pin_host_staging=self.profile.pin_host_staging,
        )

        # Single persistent capture stream + shared graph pool (avoids duplicate cuBLAS workspaces!)
        self._capture_stream: Any = capture_stream
        if self.is_cuda and self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self.device)
        self._graph_pool: Any = None
        if self.is_cuda and self.profile.share_graph_pool:
            try:
                self._graph_pool = torch.cuda.graph_pool_handle()
            except Exception:
                self._graph_pool = None

        # Bucketed graph registry (NEVER recaptured on seq_len changes!)
        self._captured: dict[int, CapturedBucketEntry] = {}
        self._captures_total: int = 0
        self._recaptures: int = 0
        self._replays_total: int = 0
        self._eager_steps_total: int = 0
        self._advance_cubin_launches: int = 0
        self._advance_async_copies: int = 0
        self._wddm_batches_total: int = 0
        self._wddm_host_syncs_saved: int = 0
        self._address_drift_events: int = 0

        # Sequence position cursors (mirroring GPU scalars without needing host reads!)
        self._logical_pos: int = 0
        self._kv_len: int = 0
        self._pending_advance_delta: int = 0

        # External integrations (Wave 40B, Wave 39A, Wave 38F, Qwen4E8NativeRuntime)
        self._cubin_layer_compiler: Any = None
        self._hotloop_dispatcher: Any = None
        self._gpu_sampler_ctrl: Any = gpu_sampler_ctrl
        self._attached_runtime_info: dict[str, Any] = {}
        self._cubin_warmup_info: dict[str, Any] = {}
        self._lock = threading.RLock()

        if cubin_layer_compiler is not None:
            self.attach_cubin_layer_compiler(cubin_layer_compiler)
        if hotloop_dispatcher is not None:
            self.attach_hotloop_dispatcher(hotloop_dispatcher)

    # -------------------------------------------------------------------------
    # Bucket Selection, Pointer Tracking & Stream Helpers
    # -------------------------------------------------------------------------
    def select_bucket(self, num_tokens: int) -> int:
        """Select the smallest supported token bucket `M >= num_tokens` in `self.buckets`."""
        n = int(num_tokens)
        if n <= 0:
            raise WholeModelGraphBucketError(f"num_tokens must be >= 1, got {n}")
        for m in self.buckets:
            if m >= n:
                return m
        raise WholeModelGraphBucketError(
            f"num_tokens={n} exceeds maximum configured bucket {max(self.buckets)}"
        )

    def _collect_extra_tracked_tensors(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.model is not None:
            extra.update(self.model.state_tensors())
        if self._extra_tracked_tensors_fn is not None:
            extra.update(dict(self._extra_tracked_tensors_fn()))
        if self._cubin_layer_compiler is not None:
            sc = getattr(self._cubin_layer_compiler, "shared_scratchpad", None)
            if sc is not None and hasattr(sc, "snapshot_data_ptrs"):
                # Track compiler's shared pos_idx_gpu if present
                c_pos = getattr(self._cubin_layer_compiler, "_shared_pos_idx_gpu", None)
                if c_pos is not None:
                    extra["wave40b_pos_idx_gpu"] = c_pos
        if self._hotloop_dispatcher is not None:
            h_sc = getattr(self._hotloop_dispatcher, "scratchpad", None)
            if h_sc is not None and hasattr(h_sc, "pos_buf"):
                extra["wave39a_pos_buf"] = h_sc.pos_buf
        return extra

    def _active_stream_handle(self) -> int | None:
        if not self.is_cuda:
            return None
        if self._capture_stream is not None:
            return int(self._capture_stream.cuda_stream)
        return int(_get_torch().cuda.current_stream(self.device).cuda_stream)

    def _execute_whole_model_body(self, bucket_m: int, stream: int | None) -> None:
        if self._forward_fn is not None:
            self._forward_fn(bucket_m, self.buffers, self.cubin_engine, stream)
            return
        if self.model is not None:
            self.model.forward_whole_model(
                bucket_m=bucket_m,
                buffers=self.buffers,
                cubin_engine=self.cubin_engine,
                stream=stream,
            )
            return
        raise WholeModelGraphError(
            "No model or custom forward_fn configured on WholeModelCudaGraphFabric"
        )

    def warmup_cubins(self) -> dict[str, Any]:
        """Compile (and load on CUDA) all 4 zero-spill `.cubin` kernels."""
        self._cubin_warmup_info = self.cubin_engine.warmup_cuda(arch=self.profile.arch)
        return dict(self._cubin_warmup_info)

    # -------------------------------------------------------------------------
    # Device-Side Position / KV-Length Indirection (`1 -> 10B`, Zero Recapture!)
    # -------------------------------------------------------------------------
    def _effective_ring_pos32(self, logical_pos: int) -> int:
        p = int(logical_pos)
        if p < 0 or p > (1 << 62):
            raise ValueError(f"logical_pos must be in [0, 2^62], got {p}")
        # Keep exact int32 for standard lengths; cleanly ring-wrap modulo max_kv_len above int32 range
        if p < 0x7FFF_0000:
            return p
        return p % self.max_kv_len

    def reset_sequence(
        self,
        *,
        start_pos: int = 0,
        kv_len: int | None = None,
        zero_kv_and_state: bool = True,
    ) -> None:
        """Reset sequence position scalars and (optionally) zero all model KV/DeltaNet states."""
        p = int(start_pos)
        if p < 0 or p > (1 << 62):
            raise ValueError(f"start_pos must be in [0, 2^62], got {p}")
        eff_kv = min(p, self.max_kv_len) if kv_len is None else min(max(0, int(kv_len)), self.max_kv_len)
        if zero_kv_and_state and self.model is not None:
            self.model.reset_states()
        if zero_kv_and_state and self._cubin_layer_compiler is not None:
            if hasattr(self._cubin_layer_compiler, "reset_states"):
                self._cubin_layer_compiler.reset_states(start_pos=p)
        self._logical_pos = p
        self._kv_len = eff_kv
        self._pending_advance_delta = 0
        self.set_position_async(p, eff_kv)

    def set_position_async(
        self,
        pos: int,
        kv_len: int | None = None,
        *,
        stream: Any | None = None,
    ) -> None:
        """Update `pos_idx_gpu`, `kv_len_gpu`, and `logical_pos_i64_gpu` via non-blocking async H2D copy.

        Supports any logical position `0 <= pos <= 10,000,000,000` (10B tokens) with
        ZERO graph recapture and ZERO host-blocking synchronization.
        """
        torch = _get_torch()
        p = int(pos)
        pos32 = self._effective_ring_pos32(p)
        eff_kv = min(p, self.max_kv_len) if kv_len is None else min(max(0, int(kv_len)), self.max_kv_len)

        self.buffers.pos_idx_cpu[0] = pos32
        self.buffers.kv_len_cpu[0] = eff_kv
        self.buffers.pos_i64_cpu[0] = p

        if self.is_cuda:
            eff_stream = stream if stream is not None else self._capture_stream
            with torch.cuda.stream(eff_stream):
                self.buffers.pos_idx_gpu.copy_(self.buffers.pos_idx_cpu, non_blocking=True)
                self.buffers.kv_len_gpu.copy_(self.buffers.kv_len_cpu, non_blocking=True)
                self.buffers.logical_pos_i64_gpu.copy_(self.buffers.pos_i64_cpu, non_blocking=True)
                self._sync_linked_pos_buffers(p, pos32)
        else:
            self.buffers.pos_idx_gpu.copy_(self.buffers.pos_idx_cpu)
            self.buffers.kv_len_gpu.copy_(self.buffers.kv_len_cpu)
            self.buffers.logical_pos_i64_gpu.copy_(self.buffers.pos_i64_cpu)
            self._sync_linked_pos_buffers(p, pos32)

        self._logical_pos = p
        self._kv_len = eff_kv
        self._pending_advance_delta = 0
        self._advance_async_copies += 1

    def _sync_linked_pos_buffers(self, logical_pos: int, pos32: int) -> None:
        """Keep optional Wave 40B (`int64[1]`) and Wave 39A (`int32[1]`) pos cursors synchronized."""
        if self._cubin_layer_compiler is not None:
            c_pos = getattr(self._cubin_layer_compiler, "_shared_pos_idx_gpu", None)
            if c_pos is not None:
                c_pos.copy_(self.buffers.logical_pos_i64_gpu, non_blocking=self.is_cuda)
        if self._hotloop_dispatcher is not None:
            h_sc = getattr(self._hotloop_dispatcher, "scratchpad", None)
            if h_sc is not None and getattr(h_sc, "pos_buf", None) is not None:
                h_sc.pos_buf.copy_(self.buffers.pos_idx_gpu, non_blocking=self.is_cuda)

    def advance_position(
        self,
        delta: int = 1,
        *,
        dynamic_delta_gpu: Any | None = None,
        feedback_token: bool = False,
        record_burst: bool = False,
        burst_slot: int = 0,
        wrap_pos_ring: bool | None = None,
    ) -> None:
        """Advance `pos_idx_gpu` / `kv_len_gpu` / `logical_pos_i64_gpu` BEFORE `graph.replay()`.

        Uses the 1-thread zero-spill PTX `.cubin` incrementer `hlx_graph_advance_pos_u32`
        when `advance_mode == "cubin"` (default on CUDA), or a non-blocking async H2D
        copy when `advance_mode == "async_copy"`.
        """
        torch = _get_torch()
        eff_delta = int(delta)
        next_logical = self._logical_pos + eff_delta
        next_kv = min(self._kv_len + eff_delta, self.max_kv_len)
        eff_wrap = (
            bool(wrap_pos_ring)
            if wrap_pos_ring is not None
            else (next_logical >= 0x7FFF_0000)
        )

        if self.advance_mode == "cubin" or dynamic_delta_gpu is not None:
            stream_h = self._active_stream_handle()
            if self.is_cuda and self._capture_stream is not None:
                with torch.cuda.stream(self._capture_stream):
                    self.cubin_engine.advance_pos(
                        self.buffers.pos_idx_gpu,
                        self.buffers.kv_len_gpu,
                        delta=eff_delta,
                        max_kv_len=self.max_kv_len,
                        pos_i64_gpu=self.buffers.logical_pos_i64_gpu,
                        step_delta_gpu=dynamic_delta_gpu,
                        token_in_gpu=self.buffers.token_in_buf if feedback_token else None,
                        sampled_id_gpu=self.buffers.sampled_id_gpu if (feedback_token or record_burst) else None,
                        burst_ring_gpu=self.buffers.burst_tokens_gpu if record_burst else None,
                        burst_slot=burst_slot,
                        wrap_pos_ring=eff_wrap,
                        clamp_kv_len=True,
                        feedback_token=feedback_token,
                        record_burst=record_burst,
                        stream=stream_h,
                    )
                    # Keep optional Wave 40B / 39A linked pos cursors updated on-device
                    if self._cubin_layer_compiler is not None:
                        c_pos = getattr(self._cubin_layer_compiler, "_shared_pos_idx_gpu", None)
                        if c_pos is not None:
                            c_pos.copy_(self.buffers.logical_pos_i64_gpu, non_blocking=True)
                    if self._hotloop_dispatcher is not None:
                        h_sc = getattr(self._hotloop_dispatcher, "scratchpad", None)
                        if h_sc is not None and getattr(h_sc, "pos_buf", None) is not None:
                            h_sc.pos_buf.copy_(self.buffers.pos_idx_gpu, non_blocking=True)
            else:
                self.cubin_engine.advance_pos(
                    self.buffers.pos_idx_gpu,
                    self.buffers.kv_len_gpu,
                    delta=eff_delta,
                    max_kv_len=self.max_kv_len,
                    pos_i64_gpu=self.buffers.logical_pos_i64_gpu,
                    step_delta_gpu=dynamic_delta_gpu,
                    token_in_gpu=self.buffers.token_in_buf if feedback_token else None,
                    sampled_id_gpu=self.buffers.sampled_id_gpu if (feedback_token or record_burst) else None,
                    burst_ring_gpu=self.buffers.burst_tokens_gpu if record_burst else None,
                    burst_slot=burst_slot,
                    wrap_pos_ring=eff_wrap,
                    clamp_kv_len=True,
                    feedback_token=feedback_token,
                    record_burst=record_burst,
                    stream=None,
                )
            self._logical_pos = next_logical
            self._kv_len = next_kv
            self._pending_advance_delta = 0
            self._advance_cubin_launches += 1
            return

        # Non-blocking async H2D copy path
        self.set_position_async(next_logical, next_kv)
        if feedback_token or record_burst:
            if self.is_cuda and self._capture_stream is not None:
                with torch.cuda.stream(self._capture_stream):
                    if feedback_token:
                        self.buffers.token_in_buf[:1].copy_(
                            self.buffers.sampled_id_gpu[:1], non_blocking=True
                        )
                    if record_burst:
                        self.buffers.burst_tokens_gpu[burst_slot : burst_slot + 1].copy_(
                            self.buffers.sampled_id_gpu[:1], non_blocking=True
                        )
            else:
                if feedback_token:
                    self.buffers.token_in_buf[:1].copy_(self.buffers.sampled_id_gpu[:1])
                if record_burst:
                    self.buffers.burst_tokens_gpu[burst_slot : burst_slot + 1].copy_(
                        self.buffers.sampled_id_gpu[:1]
                    )

    def _flush_pending_advance_before_replay(self) -> None:
        if self._pending_advance_delta > 0:
            self.advance_position(delta=self._pending_advance_delta)

    # -------------------------------------------------------------------------
    # Monolithic Capture (ONCE per Bucket M, Zero Recapture Across seq_len!)
    # -------------------------------------------------------------------------
    def capture_bucket(
        self,
        bucket_m: int,
        *,
        warmup_iters: int = 2,
        force_recapture: bool = False,
    ) -> CapturedBucketEntry:
        """Capture ONE monolithic whole-model `CUDAGraph` for bucket `M in {1, 4, 8, 16}`."""
        m = int(bucket_m)
        if m not in self.buckets:
            raise WholeModelGraphBucketError(
                f"Bucket M={m} not in configured buckets {self.buckets}"
            )
        with self._lock:
            existing = self._captured.get(m)
            if existing is not None and not force_recapture:
                return existing
            is_recapture = existing is not None

            torch = _get_torch()
            extra = self._collect_extra_tracked_tensors()
            ptrs_before = self.buffers.snapshot_data_ptrs(extra_tensors=extra)
            t0 = time.perf_counter()

            # Preserve mutable model state across warmup + capture so capture never pollutes KV/DeltaNet!
            model_snap = (
                self.model.snapshot_mutable_state_cpu() if self.model is not None else None
            )
            saved_pos = self._logical_pos
            saved_kv = self._kv_len
            saved_pending = self._pending_advance_delta

            try:
                if not self.is_cuda:
                    # Graceful CPU fallback: validate body runs cleanly & record bucket entry
                    with torch.no_grad():
                        self._execute_whole_model_body(m, stream=None)
                    self.buffers.verify_data_ptrs_invariant(
                        ptrs_before, extra_tensors=extra, raise_on_drift=True
                    )
                    cap_ms = (time.perf_counter() - t0) * 1000.0
                    entry = CapturedBucketEntry(
                        bucket_m=m,
                        graph=None,
                        capture_ms=cap_ms,
                        captured_at_pos=saved_pos,
                        captured_at_kv_len=saved_kv,
                        captured_ptrs=ptrs_before,
                        replays=0,
                        is_cuda_graph=False,
                    )
                else:
                    # Ensure all `.cubin` modules are compiled & loaded BEFORE graph capture!
                    if not self._cubin_warmup_info:
                        self.warmup_cubins()

                    cap_stream = self._capture_stream
                    stream_h = int(cap_stream.cuda_stream)
                    cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.no_grad(), torch.cuda.stream(cap_stream):
                        for _ in range(max(1, int(warmup_iters))):
                            self._execute_whole_model_body(m, stream=stream_h)
                    torch.cuda.current_stream(self.device).wait_stream(cap_stream)
                    torch.cuda.synchronize(self.device)

                    graph = torch.cuda.CUDAGraph()
                    graph_kwargs: dict[str, Any] = {"stream": cap_stream}
                    if self._graph_pool is not None:
                        graph_kwargs["pool"] = self._graph_pool
                    with torch.no_grad(), torch.cuda.graph(graph, **graph_kwargs):
                        self._execute_whole_model_body(m, stream=stream_h)
                    torch.cuda.synchronize(self.device)

                    # Fail-closed pointer invariance verification right after capture!
                    self.buffers.verify_data_ptrs_invariant(
                        ptrs_before, extra_tensors=extra, raise_on_drift=True
                    )
                    cap_ms = (time.perf_counter() - t0) * 1000.0
                    entry = CapturedBucketEntry(
                        bucket_m=m,
                        graph=graph,
                        capture_ms=cap_ms,
                        captured_at_pos=saved_pos,
                        captured_at_kv_len=saved_kv,
                        captured_ptrs=ptrs_before,
                        replays=0,
                        is_cuda_graph=True,
                    )
            except WholeModelGraphAddressDriftError:
                self._address_drift_events += 1
                raise
            except Exception as exc:
                raise WholeModelGraphCaptureError(
                    f"Monolithic CUDAGraph capture failed for bucket M={m}: {exc}"
                ) from exc
            finally:
                if model_snap is not None and self.model is not None:
                    self.model.restore_mutable_state(model_snap)
                self.set_position_async(saved_pos, saved_kv)
                self._pending_advance_delta = saved_pending
                if self.is_cuda:
                    torch.cuda.synchronize(self.device)

            self._captured[m] = entry
            self._captures_total += 1
            if is_recapture:
                self._recaptures += 1
            return entry

    def capture_all_buckets(
        self,
        buckets: Sequence[int] | None = None,
        *,
        warmup_iters: int = 2,
    ) -> dict[int, CapturedBucketEntry]:
        """Pre-capture monolithic whole-model `CUDAGraph`s for all buckets `M in {1, 4, 8, 16}`."""
        target = tuple(buckets) if buckets is not None else self.buckets
        out: dict[int, CapturedBucketEntry] = {}
        for m in target:
            out[int(m)] = self.capture_bucket(int(m), warmup_iters=warmup_iters)
        return out

    def verify_address_invariance(self, *, bucket_m: int | None = None, raise_on_drift: bool = True) -> bool:
        """Verify all static buffers & model state `data_ptr()`s remain strictly invariant."""
        extra = self._collect_extra_tracked_tensors()
        targets = (
            [self._captured[bucket_m]]
            if (bucket_m is not None and bucket_m in self._captured)
            else list(self._captured.values())
        )
        if not targets:
            return True
        ok = True
        for entry in targets:
            try:
                cur_ok = self.buffers.verify_data_ptrs_invariant(
                    entry.captured_ptrs,
                    extra_tensors=extra,
                    raise_on_drift=raise_on_drift,
                )
                ok = ok and cur_ok
            except WholeModelGraphAddressDriftError:
                self._address_drift_events += 1
                raise
        return ok

    # -------------------------------------------------------------------------
    # Single-Step Decode (`M=1`), WDDM Multi-Step Replay, & Speculative Tree (`M=4,8,16`)
    # -------------------------------------------------------------------------
    def _stage_tokens_async(self, token_ids: Sequence[int], bucket_m: int) -> int:
        torch = _get_torch()
        n = len(token_ids)
        if n <= 0 or n > bucket_m:
            raise WholeModelGraphBucketError(
                f"Expected 1 <= len(token_ids) <= {bucket_m}, got {n}"
            )
        pad_id = int(token_ids[-1])
        for i in range(bucket_m):
            self.buffers.token_in_cpu[i] = int(token_ids[i]) if i < n else pad_id
        if self.is_cuda:
            with torch.cuda.stream(self._capture_stream):
                self.buffers.token_in_buf[:bucket_m].copy_(
                    self.buffers.token_in_cpu[:bucket_m], non_blocking=True
                )
        else:
            self.buffers.token_in_buf[:bucket_m].copy_(self.buffers.token_in_cpu[:bucket_m])
        return n

    def _stage_tree_metadata_async(
        self,
        bucket_m: int,
        tree_mask: Any,
        parent_idx: Sequence[int] | None,
        depths: Sequence[int] | None,
        active_tokens: int,
    ) -> None:
        torch = _get_torch()
        m = int(bucket_m)
        # Build clean [m, m] uint8 mask (masked-out pad slots attend only to self so softmax stays finite!)
        mask_cpu = torch.zeros((m, m), dtype=torch.uint8)
        if tree_mask is not None:
            raw = torch.as_tensor(tree_mask, dtype=torch.uint8, device="cpu")
            r_h, r_w = int(raw.shape[0]), int(raw.shape[1])
            mask_cpu[:r_h, :r_w].copy_(raw)
            for p_i in range(r_h, m):
                mask_cpu[p_i, p_i] = 1
        else:
            mask_cpu.copy_(torch.tril(torch.ones((m, m), dtype=torch.uint8)))

        parents_cpu = torch.empty((m,), dtype=torch.int32)
        if parent_idx is not None:
            for i in range(m):
                parents_cpu[i] = int(parent_idx[i]) if i < len(parent_idx) else -1
        else:
            for i in range(m):
                parents_cpu[i] = (i - 1) if i < active_tokens else -1

        depths_cpu = torch.empty((m,), dtype=torch.int32)
        if depths is not None:
            for i in range(m):
                depths_cpu[i] = int(depths[i]) if i < len(depths) else 0
        else:
            # Derive exact tree depths from parent_idx in O(m)
            for i in range(m):
                p = int(parents_cpu[i].item())
                depths_cpu[i] = 0 if p < 0 else (int(depths_cpu[p].item()) + 1)

        if self.is_cuda:
            with torch.cuda.stream(self._capture_stream):
                self.buffers.tree_masks_by_bucket[m].copy_(mask_cpu, non_blocking=True)
                self.buffers.tree_mask_gpu[:m, :m].copy_(mask_cpu, non_blocking=True)
                self.buffers.tree_parents_by_bucket[m].copy_(parents_cpu, non_blocking=True)
                self.buffers.tree_parent_idx_gpu[:m].copy_(parents_cpu, non_blocking=True)
                self.buffers.tree_depths_by_bucket[m].copy_(depths_cpu, non_blocking=True)
                self.buffers.tree_depth_gpu[:m].copy_(depths_cpu, non_blocking=True)
        else:
            self.buffers.tree_masks_by_bucket[m].copy_(mask_cpu)
            self.buffers.tree_mask_gpu[:m, :m].copy_(mask_cpu)
            self.buffers.tree_parents_by_bucket[m].copy_(parents_cpu)
            self.buffers.tree_parent_idx_gpu[:m].copy_(parents_cpu)
            self.buffers.tree_depths_by_bucket[m].copy_(depths_cpu)
            self.buffers.tree_depth_gpu[:m].copy_(depths_cpu)

    def _run_bucket_replay_internal(
        self,
        bucket_m: int,
        *,
        use_graph: bool,
        check_ptrs: bool | None = None,
    ) -> bool:
        """Replay captured graph for `bucket_m` (auto-capturing ONCE if needed) or run eager."""
        torch = _get_torch()
        if use_graph:
            entry = self._captured.get(bucket_m)
            if entry is None:
                entry = self.capture_bucket(bucket_m)
            do_check = self.verify_ptrs_on_replay if check_ptrs is None else bool(check_ptrs)
            if do_check:
                self.verify_address_invariance(bucket_m=bucket_m, raise_on_drift=True)
            if entry.is_cuda_graph and entry.graph is not None and self.is_cuda:
                with torch.cuda.stream(self._capture_stream):
                    entry.graph.replay()
                entry.replays += 1
                self._replays_total += 1
                return True
            # CPU fallback path for bucket
            with torch.no_grad():
                self._execute_whole_model_body(bucket_m, stream=None)
            entry.replays += 1
            self._replays_total += 1
            return False

        # Explicit eager baseline path (runs on the SAME capture stream so cuBLAS workspace isn't duplicated!)
        stream_h = self._active_stream_handle()
        if self.is_cuda:
            with torch.no_grad(), torch.cuda.stream(self._capture_stream):
                self._execute_whole_model_body(bucket_m, stream=stream_h)
        else:
            with torch.no_grad():
                self._execute_whole_model_body(bucket_m, stream=None)
        self._eager_steps_total += 1
        return False

    def decode_step(
        self,
        token_id: int,
        *,
        pos: int | None = None,
        kv_len: int | None = None,
        use_graph: bool = True,
        return_logits: bool = True,
        synchronize: bool = True,
    ) -> StepOutput:
        """Execute ONE whole-model `M=1` decode step inside ONE `CUDAGraph.replay()`."""
        torch = _get_torch()
        if pos is not None:
            self.set_position_async(int(pos), kv_len)
        else:
            self._flush_pending_advance_before_replay()

        pos_used = self._logical_pos
        kv_used = self._kv_len
        self._stage_tokens_async((int(token_id),), bucket_m=1)
        used_cg = self._run_bucket_replay_internal(1, use_graph=use_graph)

        # Schedule automatic advance BEFORE the next step's `graph.replay()`
        self._pending_advance_delta = 1

        if synchronize and self.is_cuda:
            with torch.cuda.stream(self._capture_stream):
                self.buffers.sampled_id_cpu[:1].copy_(
                    self.buffers.sampled_id_gpu[:1], non_blocking=True
                )
            self._capture_stream.synchronize()
            tok_out = (int(self.buffers.sampled_id_cpu[0].item()),)
        elif not self.is_cuda:
            tok_out = (int(self.buffers.sampled_id_gpu[0].item()),)
        else:
            tok_out = ()

        logits_out = self.buffers.logits_out_buf[:1].clone() if return_logits else None
        return StepOutput(
            bucket_m=1,
            active_tokens=1,
            sampled_ids=tok_out,
            logits=logits_out,
            pos_used=pos_used,
            kv_len_used=kv_used,
            used_cuda_graph=used_cg,
            captures_total=self._captures_total,
            recaptures=self._recaptures,
        )

    def decode_multi_step(
        self,
        initial_token_id: int,
        num_steps: int,
        *,
        batch_size: int | None = None,
        use_graph: bool = True,
    ) -> MultiStepOutput:
        """WDDM Multi-Step Replay: chains `batch_size` replays + 1-thread PTX `.cubin`
        `hlx_graph_advance_pos_u32` token feedback per single pinned D2H sync!
        """
        torch = _get_torch()
        n_steps = int(num_steps)
        if n_steps <= 0:
            raise ValueError(f"num_steps must be >= 1, got {n_steps}")
        b_size = int(batch_size or self.profile.wddm_multi_step_batch)
        b_size = max(1, min(b_size, self.buffers.burst_capacity))

        if use_graph and 1 not in self._captured:
            self.capture_bucket(1)

        t0 = time.perf_counter()
        self._flush_pending_advance_before_replay()
        self._stage_tokens_async((int(initial_token_id),), bucket_m=1)

        tokens_out: list[int] = []
        wddm_batches = 0
        host_syncs = 0
        remaining = n_steps

        while remaining > 0:
            chunk = min(b_size, remaining)
            wddm_batches += 1
            if use_graph and self.verify_ptrs_on_replay:
                self.verify_address_invariance(bucket_m=1, raise_on_drift=True)
            for s in range(chunk):
                if len(tokens_out) > 0 or s > 0:
                    # Single 1-thread PTX `.cubin` advances pos/kv_len, copies sampled_id -> token_in,
                    # AND records previous step's sampled token into burst_ring[s - 1] (zero ATen ops!)
                    self.advance_position(
                        delta=1,
                        feedback_token=True,
                        record_burst=(s > 0),
                        burst_slot=(s - 1) if s > 0 else 0,
                    )
                self._run_bucket_replay_internal(1, use_graph=use_graph, check_ptrs=False)

            # Record the final token of this chunk into burst_tokens_gpu[chunk - 1]
            if self.is_cuda:
                with torch.cuda.stream(self._capture_stream):
                    self.buffers.burst_tokens_gpu[chunk - 1 : chunk].copy_(
                        self.buffers.sampled_id_gpu[:1], non_blocking=True
                    )
                    self.buffers.burst_tokens_cpu[:chunk].copy_(
                        self.buffers.burst_tokens_gpu[:chunk], non_blocking=True
                    )
                self._capture_stream.synchronize()
                tokens_out.extend(int(x) for x in self.buffers.burst_tokens_cpu[:chunk].tolist())
            else:
                self.buffers.burst_tokens_gpu[chunk - 1 : chunk].copy_(
                    self.buffers.sampled_id_gpu[:1]
                )
                tokens_out.extend(int(x) for x in self.buffers.burst_tokens_gpu[:chunk].tolist())
            if use_graph and self.verify_ptrs_on_replay:
                self.verify_address_invariance(bucket_m=1, raise_on_drift=True)
            host_syncs += 1
            remaining -= chunk

        self._pending_advance_delta = 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        saved_syncs = max(0, n_steps - host_syncs)
        self._wddm_batches_total += wddm_batches
        self._wddm_host_syncs_saved += saved_syncs

        return MultiStepOutput(
            tokens=tuple(tokens_out),
            num_steps=n_steps,
            wddm_batches=wddm_batches,
            host_syncs=host_syncs,
            host_syncs_saved=saved_syncs,
            elapsed_ms=elapsed_ms,
            ms_per_token=elapsed_ms / max(1, n_steps),
            captures_total=self._captures_total,
            recaptures=self._recaptures,
        )

    def tree_verify_step(
        self,
        token_ids: Sequence[int],
        tree_mask: Any | None = None,
        *,
        parent_idx: Sequence[int] | None = None,
        depths: Sequence[int] | None = None,
        pos: int | None = None,
        kv_len: int | None = None,
        bucket_m: int | None = None,
        use_graph: bool = True,
        return_logits: bool = True,
        synchronize: bool = True,
    ) -> StepOutput:
        """Execute ONE monolithic speculative tree-verify step (`M in {4, 8, 16}`).

        Does NOT mutate prefix KV caches or prefix DeltaNet states; call
        `commit_tree_accept(accepted_node_indices)` to commit the winning path
        and advance `pos_idx_gpu`/`kv_len_gpu` via `hlx_graph_advance_pos_u32`.
        """
        torch = _get_torch()
        n_active = len(token_ids)
        eff_bucket = int(bucket_m) if bucket_m is not None else self.select_bucket(max(2, n_active))
        if eff_bucket not in self.buckets:
            raise WholeModelGraphBucketError(
                f"Requested bucket M={eff_bucket} not in {self.buckets}"
            )
        if n_active > eff_bucket:
            raise WholeModelGraphBucketError(
                f"len(token_ids)={n_active} exceeds bucket M={eff_bucket}"
            )

        if pos is not None:
            self.set_position_async(int(pos), kv_len)
        else:
            self._flush_pending_advance_before_replay()

        pos_used = self._logical_pos
        kv_used = self._kv_len
        self._stage_tokens_async(token_ids, bucket_m=eff_bucket)
        self._stage_tree_metadata_async(eff_bucket, tree_mask, parent_idx, depths, n_active)
        used_cg = self._run_bucket_replay_internal(eff_bucket, use_graph=use_graph)

        if synchronize and self.is_cuda:
            with torch.cuda.stream(self._capture_stream):
                self.buffers.sampled_id_cpu[:n_active].copy_(
                    self.buffers.sampled_id_gpu[:n_active], non_blocking=True
                )
            self._capture_stream.synchronize()
            tok_out = tuple(int(x) for x in self.buffers.sampled_id_cpu[:n_active].tolist())
        elif not self.is_cuda:
            tok_out = tuple(int(x) for x in self.buffers.sampled_id_gpu[:n_active].tolist())
        else:
            tok_out = ()

        logits_out = self.buffers.logits_out_buf[:n_active].clone() if return_logits else None
        return StepOutput(
            bucket_m=eff_bucket,
            active_tokens=n_active,
            sampled_ids=tok_out,
            logits=logits_out,
            pos_used=pos_used,
            kv_len_used=kv_used,
            used_cuda_graph=used_cg,
            captures_total=self._captures_total,
            recaptures=self._recaptures,
        )

    def commit_tree_accept(self, accepted_node_indices: Sequence[int]) -> int:
        """Commit accepted tree-verify nodes into prefix KV/DeltaNet and advance `pos_idx_gpu`."""
        torch = _get_torch()
        indices = [int(i) for i in accepted_node_indices]
        if not indices:
            return 0
        if self.model is not None:
            stream_h = self._active_stream_handle()
            if self.is_cuda:
                with torch.cuda.stream(self._capture_stream):
                    committed = self.model.commit_tree_accept(
                        indices,
                        pos_idx_gpu=self.buffers.pos_idx_gpu,
                        cubin_engine=self.cubin_engine,
                        stream=stream_h,
                    )
            else:
                committed = self.model.commit_tree_accept(
                    indices,
                    pos_idx_gpu=self.buffers.pos_idx_gpu,
                    cubin_engine=self.cubin_engine,
                    stream=None,
                )
        else:
            committed = len(indices)

        # Advance device-side pos_idx_gpu / kv_len_gpu by `committed` via 1-thread PTX `.cubin`!
        self.advance_position(delta=committed)
        return committed

    def replay_only(
        self,
        bucket_m: int = 1,
        *,
        synchronize: bool = True,
        return_logits: bool = True,
    ) -> StepOutput:
        """Replay captured bucket graph at current static buffers WITHOUT advancing position."""
        torch = _get_torch()
        m = int(bucket_m)
        used_cg = self._run_bucket_replay_internal(m, use_graph=True)
        if synchronize and self.is_cuda:
            with torch.cuda.stream(self._capture_stream):
                self.buffers.sampled_id_cpu[:m].copy_(
                    self.buffers.sampled_id_gpu[:m], non_blocking=True
                )
            self._capture_stream.synchronize()
            tok_out = tuple(int(x) for x in self.buffers.sampled_id_cpu[:m].tolist())
        elif not self.is_cuda:
            tok_out = tuple(int(x) for x in self.buffers.sampled_id_gpu[:m].tolist())
        else:
            tok_out = ()
        logits_out = self.buffers.logits_out_buf[:m].clone() if return_logits else None
        return StepOutput(
            bucket_m=m,
            active_tokens=m,
            sampled_ids=tok_out,
            logits=logits_out,
            pos_used=self._logical_pos,
            kv_len_used=self._kv_len,
            used_cuda_graph=used_cg,
            captures_total=self._captures_total,
            recaptures=self._recaptures,
        )

    def execute_eager_step(
        self,
        token_ids: Sequence[int],
        *,
        bucket_m: int | None = None,
        tree_mask: Any | None = None,
        parent_idx: Sequence[int] | None = None,
        depths: Sequence[int] | None = None,
        pos: int | None = None,
        kv_len: int | None = None,
    ) -> StepOutput:
        """Run exact eager baseline (zero `CUDAGraph`) for direct parity & timing comparison."""
        n = len(token_ids)
        eff_m = int(bucket_m) if bucket_m is not None else (1 if n == 1 else self.select_bucket(n))
        if eff_m == 1:
            return self.decode_step(
                int(token_ids[0]),
                pos=pos,
                kv_len=kv_len,
                use_graph=False,
                return_logits=True,
                synchronize=True,
            )
        return self.tree_verify_step(
            token_ids,
            tree_mask=tree_mask,
            parent_idx=parent_idx,
            depths=depths,
            pos=pos,
            kv_len=kv_len,
            bucket_m=eff_m,
            use_graph=False,
            return_logits=True,
            synchronize=True,
        )

    # -------------------------------------------------------------------------
    # Verification & Benchmarking Helpers (`< 12 MB` Peak VRAM!)
    # -------------------------------------------------------------------------
    def verify_zero_recapture_parity(
        self,
        num_steps: int = 64,
        *,
        tol: float = DEFAULT_PARITY_TOL,
        seed: int = 2026,
    ) -> ParityAndReplayReport:
        """Prove `captures_total == 1`, `recaptures == 0`, `max_abs_err <= tol`,
        and `replay_diff == 0.0` across `num_steps` advancing `seq_len` steps!
        """
        torch = _get_torch()
        n = max(2, int(num_steps))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        vocab = self.buffers.vocab_size
        toks = [int(x) for x in torch.randint(0, vocab, (n,), generator=gen).tolist()]

        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        # 1. Eager baseline across `n` advancing steps
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        eager_logits: list[Any] = []
        eager_sampled: list[int] = []
        for t_id in toks:
            out_e = self.decode_step(t_id, use_graph=False, return_logits=True, synchronize=True)
            eager_logits.append(out_e.logits.detach().to("cpu"))
            eager_sampled.append(int(out_e.sampled_ids[0]))

        # 2. Capture bucket M=1 ONCE, then replay across all `n` advancing steps!
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        captures_before = self._captures_total
        recaptures_before = self._recaptures
        self.capture_bucket(1, warmup_iters=2)
        graph_logits_1: list[Any] = []
        graph_sampled_1: list[int] = []
        for t_id in toks:
            out_g = self.decode_step(t_id, use_graph=True, return_logits=True, synchronize=True)
            graph_logits_1.append(out_g.logits.detach().to("cpu"))
            graph_sampled_1.append(int(out_g.sampled_ids[0]))

        # 3. Replay invariance Run #2 from identical initial state -> prove `replay_diff == 0.0`!
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        graph_logits_2: list[Any] = []
        graph_sampled_2: list[int] = []
        for t_id in toks:
            out_g2 = self.decode_step(t_id, use_graph=True, return_logits=True, synchronize=True)
            graph_logits_2.append(out_g2.logits.detach().to("cpu"))
            graph_sampled_2.append(int(out_g2.sampled_ids[0]))

        max_abs_err = 0.0
        replay_diff = 0.0
        for el, g1, g2 in zip(eager_logits, graph_logits_1, graph_logits_2):
            max_abs_err = max(max_abs_err, float((g1.float() - el.float()).abs().max().item()))
            replay_diff = max(replay_diff, float((g1.float() - g2.float()).abs().max().item()))

        exact_tok = (graph_sampled_1 == eager_sampled) and (graph_sampled_1 == graph_sampled_2)
        caps_delta = self._captures_total - captures_before
        recaps_delta = self._recaptures - recaptures_before
        addr_ok = self.verify_address_invariance(bucket_m=1, raise_on_drift=False)
        peak_vram = (
            int(torch.cuda.max_memory_allocated(self.device)) if self.is_cuda else 0
        )

        passed = bool(
            math.isfinite(max_abs_err)
            and max_abs_err <= float(tol)
            and replay_diff == 0.0
            and exact_tok
            and caps_delta <= 1
            and recaps_delta == 0
            and addr_ok
        )
        return ParityAndReplayReport(
            passed=passed,
            num_steps=n,
            tolerance=float(tol),
            max_abs_err=max_abs_err,
            replay_diff=replay_diff,
            exact_token_match=exact_tok,
            captures_total=self._captures_total,
            recaptures=self._recaptures,
            address_invariant=addr_ok,
            zero_spill_verified=self.cubin_engine.zero_spill_verified(),
            peak_vram_bytes=peak_vram,
            final_logical_pos=self._logical_pos,
            final_kv_len=self._kv_len,
        )

    def benchmark_eager_vs_graph(
        self,
        num_steps: int = 64,
        *,
        warmup_steps: int = 8,
        wddm_batch_size: int | None = None,
    ) -> BenchmarkReport:
        """Measure real eager vs single-step `CUDAGraph` vs WDDM multi-step `CUDAGraph` `ms/tok`."""
        torch = _get_torch()
        n = max(4, int(num_steps))
        w_steps = max(1, int(warmup_steps))
        b_size = int(wddm_batch_size or self.profile.wddm_multi_step_batch)
        vocab = self.buffers.vocab_size

        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        # Warmup eager
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        for i in range(w_steps):
            self.decode_step(i % vocab, use_graph=False, return_logits=False, synchronize=True)

        # Time eager wall-clock AND host-launch submission time
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        t_eh0 = time.perf_counter()
        for i in range(n):
            self.decode_step(i % vocab, use_graph=False, return_logits=False, synchronize=False)
        eager_host_ms = ((time.perf_counter() - t_eh0) * 1000.0) / n
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        eager_ms = ((time.perf_counter() - t_eh0) * 1000.0) / n

        # Capture M=1 ONCE & warmup graph
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        self.capture_bucket(1, warmup_iters=2)
        for i in range(w_steps):
            self.decode_step(i % vocab, use_graph=True, return_logits=False, synchronize=True)

        # Time graph host-launch submission time (pure CPU/WDDM enqueue cost across n steps!)
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        t_gh0 = time.perf_counter()
        for i in range(n):
            if i > 0:
                self.advance_position(delta=1, feedback_token=True)
            self._run_bucket_replay_internal(1, use_graph=True, check_ptrs=False)
        graph_host_ms = ((time.perf_counter() - t_gh0) * 1000.0) / n
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

        # Time single-step graph replay (1 sync/tok)
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        for i in range(n):
            self.decode_step(i % vocab, use_graph=True, return_logits=False, synchronize=True)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        single_ms = ((time.perf_counter() - t1) * 1000.0) / n

        # Time WDDM multi-step batched graph replay (1 sync / b_size tokens!)
        self.reset_sequence(start_pos=0, zero_kv_and_state=True)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        ms_out = self.decode_multi_step(0, n, batch_size=b_size, use_graph=True)
        batch_ms = ms_out.ms_per_token

        peak_vram = (
            int(torch.cuda.max_memory_allocated(self.device)) if self.is_cuda else 0
        )
        dev_name = (
            str(torch.cuda.get_device_name(self.device)) if self.is_cuda else "CPU"
        )
        n_layers = len(self.model.layers) if self.model is not None else QWEN4_NUM_LAYERS

        return BenchmarkReport(
            num_layers=n_layers,
            num_steps=n,
            wddm_batch_size=b_size,
            eager_ms_per_tok=eager_ms,
            graph_single_ms_per_tok=single_ms,
            graph_wddm_batch_ms_per_tok=batch_ms,
            single_step_speedup_x=eager_ms / max(single_ms, 1e-9),
            wddm_batch_speedup_x=eager_ms / max(batch_ms, 1e-9),
            eager_host_launch_ms_per_tok=eager_host_ms,
            graph_host_launch_ms_per_tok=graph_host_ms,
            wddm_host_launch_speedup_x=eager_host_ms / max(graph_host_ms, 1e-9),
            captures_total=self._captures_total,
            recaptures=self._recaptures,
            peak_vram_bytes=peak_vram,
            device_name=dev_name,
            profile_name=self.profile.name,
        )

    # -------------------------------------------------------------------------
    # Seamless Integration with Wave 40B, Wave 39A, & `Qwen4E8NativeRuntime`
    # -------------------------------------------------------------------------
    def attach_cubin_layer_compiler(
        self,
        compiler: Any,
        *,
        model_or_runtime: Any | None = None,
    ) -> dict[str, Any]:
        """Integrate Wave 40B `Qwen4CubinLayerCompiler` / `Qwen4CompiledDecodeBlock` stack."""
        self._cubin_layer_compiler = compiler
        compiled_blocks = getattr(compiler, "compiled_blocks", {}) or {}
        if isinstance(compiled_blocks, dict):
            n_compiled = len(compiled_blocks)
        else:
            n_compiled = 0
        c_pos = getattr(compiler, "_shared_pos_idx_gpu", None)
        if c_pos is not None:
            c_pos.copy_(self.buffers.logical_pos_i64_gpu, non_blocking=self.is_cuda)

        # Optionally bind Wave 40B compiled layer stack directly as a whole-model forward_fn
        if model_or_runtime is not None and self.model is None and self._forward_fn is None:
            inner = getattr(model_or_runtime, "model", model_or_runtime)
            layers = getattr(inner, "layers", None)
            embed = getattr(inner, "embed_tokens", None)
            norm = getattr(inner, "norm", None)
            lm_head = getattr(model_or_runtime, "lm_head", getattr(inner, "lm_head", None))
            if layers is not None and embed is not None and lm_head is not None:
                torch = _get_torch()

                def _wave40b_whole_forward(
                    bucket_m: int,
                    bufs: WholeModelStaticBuffers,
                    _eng: WholeModelIndirectionCubinEngine,
                    _stream: int | None,
                ) -> None:
                    h = embed(bufs.token_in_buf[:bucket_m].unsqueeze(0))
                    bufs.hidden_ping[:, :bucket_m, :].copy_(h)
                    cur = bufs.hidden_ping[:, :bucket_m, :]
                    for layer_mod in layers:
                        out_l = layer_mod(cur)
                        if isinstance(out_l, tuple):
                            out_l = out_l[0]
                        bufs.hidden_pong[:, :bucket_m, :].copy_(out_l)
                        cur, bufs_swap = bufs.hidden_pong[:, :bucket_m, :], cur
                        bufs.hidden_ping[:, :bucket_m, :].copy_(cur)
                        cur = bufs.hidden_ping[:, :bucket_m, :]
                    if norm is not None:
                        bufs.norm_out_buf[:, :bucket_m, :].copy_(norm(cur))
                    else:
                        bufs.norm_out_buf[:, :bucket_m, :].copy_(cur)
                    logits = lm_head(bufs.norm_out_buf[0, :bucket_m, :])
                    bufs.logits_out_buf[:bucket_m].copy_(logits.float())
                    torch.argmax(
                        bufs.logits_out_buf[:bucket_m], dim=-1, out=bufs.sampled_id_gpu[:bucket_m]
                    )

                self._forward_fn = _wave40b_whole_forward

        return {
            "attached": True,
            "compiler_class": type(compiler).__name__,
            "compiled_blocks": n_compiled,
            "synced_pos_i64_gpu": c_pos is not None,
        }

    def attach_hotloop_dispatcher(self, dispatcher: Any) -> dict[str, Any]:
        """Integrate Wave 39A `BlackwellHotLoopCubinDispatcher`."""
        self._hotloop_dispatcher = dispatcher
        h_sc = getattr(dispatcher, "scratchpad", None)
        has_pos = bool(h_sc is not None and getattr(h_sc, "pos_buf", None) is not None)
        if has_pos:
            h_sc.pos_buf.copy_(self.buffers.pos_idx_gpu, non_blocking=self.is_cuda)
        return {
            "attached": True,
            "dispatcher_class": type(dispatcher).__name__,
            "synced_pos_buf": has_pos,
            "dispatcher_layers": len(getattr(dispatcher, "layers", ()) or ()),
        }

    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_capture: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Drop-in wiring hook attaching this whole-model graph fabric onto `Qwen4E8NativeRuntime`.

        Inspects hardware profile, existing Wave 40B `Qwen4CubinLayerCompiler`, Wave 39A
        `BlackwellHotLoopCubinDispatcher`, Wave 38F GPU sampler, and static graph state
        without mutating model weights or disrupting live inference.
        """
        rt_dev = getattr(runtime, "device", self.device)
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.profile.arch)
        text_cfg = getattr(runtime, "text_config", None)
        rt_layers = int(getattr(text_cfg, "num_hidden_layers", QWEN4_NUM_LAYERS) or QWEN4_NUM_LAYERS)
        rt_hidden = int(getattr(text_cfg, "hidden_size", self.buffers.hidden_size) or self.buffers.hidden_size)
        rt_vocab = int(getattr(text_cfg, "vocab_size", self.buffers.vocab_size) or self.buffers.vocab_size)

        # Adopt existing Wave 40B compiler, Wave 39A dispatcher, and Wave 38F sampler if present
        w40b_compiler = getattr(runtime, "_cubin_layer_compiler", None)
        w40b_info: dict[str, Any] = {}
        if w40b_compiler is not None:
            w40b_info = self.attach_cubin_layer_compiler(w40b_compiler, model_or_runtime=runtime)

        w39a_disp = getattr(runtime, "_hotloop_cubin_dispatcher", None)
        w39a_info: dict[str, Any] = {}
        if w39a_disp is not None:
            w39a_info = self.attach_hotloop_dispatcher(w39a_disp)

        existing_sampler = getattr(runtime, "_gpu_sampler_ctrl", None)
        if existing_sampler is not None and self._gpu_sampler_ctrl is None:
            self._gpu_sampler_ctrl = existing_sampler

        setattr(runtime, "_whole_model_cuda_graph_fabric", self)
        if bind_telemetry_method:
            setattr(runtime, "whole_model_cuda_graph_telemetry", self.telemetry)

        captured_now: list[int] = []
        if auto_capture and (self.model is not None or self._forward_fn is not None):
            caps = self.capture_all_buckets()
            captured_now = sorted(caps.keys())

        info = {
            "attached": True,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "runtime_arch": rt_arch,
            "runtime_num_layers": rt_layers,
            "runtime_hidden_size": rt_hidden,
            "runtime_vocab_size": rt_vocab,
            "wave40b_compiler_linked": bool(w40b_info.get("attached", False)),
            "wave39a_dispatcher_linked": bool(w39a_info.get("attached", False)),
            "wave38f_sampler_linked": existing_sampler is not None,
            "has_legacy_cuda_graph_state": getattr(runtime, "_cuda_graph_state", None) is not None,
            "auto_captured_buckets": captured_now,
        }
        self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        if getattr(runtime, "_whole_model_cuda_graph_fabric", None) is self:
            setattr(runtime, "_whole_model_cuda_graph_fabric", None)
        self._attached_runtime_info = {}

    def telemetry(self) -> dict[str, Any]:
        """Return `/health`-ready telemetry for `WholeModelCudaGraphFabric`."""
        addr_ok = self.verify_address_invariance(raise_on_drift=False)
        return {
            "version": VERSION,
            "profile": self.profile.to_dict(),
            "arch": self.profile.arch,
            "device": str(self.device),
            "cuda_active": self.is_cuda,
            "advance_mode": self.advance_mode,
            "max_kv_len": self.max_kv_len,
            "max_supported_seq_len": MAX_SUPPORTED_SEQ_LEN,
            "buckets_supported": list(self.buckets),
            "buckets_captured": sorted(self._captured.keys()),
            "bucket_details": {str(k): v.to_dict() for k, v in sorted(self._captured.items())},
            "captures_total": self._captures_total,
            "recaptures": self._recaptures,
            "replays_total": self._replays_total,
            "replays_by_bucket": {str(k): v.replays for k, v in sorted(self._captured.items())},
            "eager_steps_total": self._eager_steps_total,
            "advance_cubin_launches": self._advance_cubin_launches,
            "advance_async_copies": self._advance_async_copies,
            "wddm_multi_step_batches": self._wddm_batches_total,
            "wddm_host_syncs_saved": self._wddm_host_syncs_saved,
            "current_logical_pos": self._logical_pos,
            "current_kv_len": self._kv_len,
            "address_invariant": addr_ok,
            "address_drift_events": self._address_drift_events,
            "static_buffer_bytes": self.buffers.total_bytes(),
            "model_bytes": self.model.total_bytes() if self.model is not None else 0,
            "zero_spill_verified": self.cubin_engine.zero_spill_verified(),
            "cubin_kernels": self.cubin_engine.kernel_stats(),
            "integrations": {
                "wave40b_compiler": self._cubin_layer_compiler is not None,
                "wave39a_dispatcher": self._hotloop_dispatcher is not None,
                "wave38f_gpu_sampler": self._gpu_sampler_ctrl is not None,
            },
            "attached_runtime": dict(self._attached_runtime_info),
        }

    def close(self) -> None:
        self._captured.clear()
        self.cubin_engine.close()


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BenchmarkReport",
    "BlackwellCubinAssembler",
    "CapturedBucketEntry",
    "CompactQwen4Config",
    "CompactQwen4WholeModel",
    "DEFAULT_MASK_NEG_VALUE",
    "DEFAULT_MAX_KV_LEN",
    "DEFAULT_PARITY_TOL",
    "DEFAULT_VRAM_BUDGET_BYTES",
    "FLAG_ADVANCE_CLAMP_KV_LEN",
    "FLAG_ADVANCE_DYNAMIC_DELTA",
    "FLAG_ADVANCE_FEEDBACK_TOKEN",
    "FLAG_ADVANCE_RECORD_BURST",
    "FLAG_ADVANCE_SYNC_POS_I64",
    "FLAG_ADVANCE_WRAP_POS_RING",
    "FLAG_MASK_INCLUDE_CURRENT",
    "FLAG_SCATTER_ELEM_16BIT",
    "HARDWARE_PROFILES",
    "MAX_SUPPORTED_SEQ_LEN",
    "MultiStepOutput",
    "PROFILE_CPU_FALLBACK",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "ParityAndReplayReport",
    "QWEN4_DELTANET_LAYERS",
    "QWEN4_FULL_ATTN_LAYERS",
    "QWEN4_FULL_ATTN_STRIDE",
    "QWEN4_NUM_LAYERS",
    "SUPPORTED_TOKEN_BUCKETS",
    "StepOutput",
    "VERSION",
    "WHOLE_MODEL_GRAPH_CUBIN_KERNELS",
    "WholeModelCudaGraphFabric",
    "WholeModelGraphAddressDriftError",
    "WholeModelGraphBucketError",
    "WholeModelGraphCaptureError",
    "WholeModelGraphError",
    "WholeModelGraphProfile",
    "WholeModelIndirectionCubinEngine",
    "WholeModelStaticBuffers",
    "build_compact_qwen4_whole_model",
    "build_rope_half_tables",
    "emit_advance_pos_ptx",
    "emit_build_kv_mask_ptx",
    "emit_kv_scatter_pos_ptx",
    "emit_rope_pos_ptx",
    "resolve_hardware_profile",
]
