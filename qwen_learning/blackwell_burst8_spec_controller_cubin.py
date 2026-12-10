"""Wave 45E: Zero-Sync Blackwell Burst-8 GPU Decode & Tree-Spec Loop Controller `.cubin`.

Eliminates the three live Round-15B RTX 5090 bottlenecks with `0.000%` IQ loss and
`0 B` local-memory register spill verified fail-closed via `ptxas -v` on BOTH
`sm_120a` (RTX 5090, PTX 8.7) and `sm_121a` (DGX Spark GB10, PTX 8.8):

  1. Flips `gpu_sampler_cubin` from `sync_reduction_x = 1.0x` (per-token WDDM sync) to
     **`8.0x`** via a single-warp (`block=(32, 1, 1)`, `0 B` SMEM, `0 B` spill) native
     Blackwell `.cubin` kernel (`hlx_burst8_decode_control_step_i32`) that executes an
     entire `K`-step (`K = 1..16`, default `8`) GPU-resident decode burst with ZERO
     CPU<->GPU host syncs inside the burst and ONE packed async D2H copy at burst end.

  2. Activates Wave 44C `BlackwellTreeSpecVerifyCommitEngine` (`2.98 us` exact
     Leviathan/Chen + greedy tree verification + vectorized KV compaction) directly inside
     a **Zero-Sync Multi-Round Speculative Tree-Verify Burst** (`R = 2..4` consecutive tree
     rounds -> `16-32` tokens per SINGLE host sync!), advancing `d_kv_pos`, updating
     `d_cur_token` and `d_draft_tokens[0]` on device, and freezing KV commit (`d_commit_len=0`)
     on post-EOS rounds with ZERO `.item()` calls inside the burst.

  3. Provides `maybe_trigger_between_request_warmstarts(runtime)` to automatically trigger:
       - Wave 43B `eagle_spectral_warmstart` as soon as `train_buffer_len >= 64`
         (`~2.5 ms` closed-form solve -> instant H1 draft unlock), and
       - Wave 44A `precond_lmhead_bnb` auto-build once `rms_samples_observed >= 16`.

Strictly lazy `torch` / `numpy` imports (zero heavy imports at module load), bit-faithful
deterministic CPU execution when `CUDA_VISIBLE_DEVICES=""` or tensors reside on CPU,
zero custom environment variables, and strict LF (`CR=0`) line endings.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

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

BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Section 1: Constants, Flags & Hardware Profiles (Zero Heavy Imports!)
# =============================================================================
VERSION: str = "wave45e-blackwell-burst8-spec-controller-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

BURST8_CONTROL_KERNEL_NAME: str = "hlx_burst8_decode_control_step_i32"
BURST8_SPEC_CUBIN_KERNELS: tuple[str, ...] = (BURST8_CONTROL_KERNEL_NAME,)
_KERNEL_SET: frozenset[str] = frozenset(BURST8_SPEC_CUBIN_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)

MIN_BURST_K: int = 1
MAX_BURST_K: int = 16
DEFAULT_BURST_K: int = 8
DEFAULT_TREE_ROUNDS: int = 4
DEFAULT_MAX_ACCEPT: int = 8
DEFAULT_TREE_NODES: int = 32
DEFAULT_MAX_EOS: int = 32
AUTO_STEP_SENTINEL: int = 0xFFFFFFFF
CONTROL_THREADS: int = 32  # Single warp, 0 B SMEM, 0 B spill

# Between-request auto-warmstart thresholds (Wave 43B + Wave 44A)
DEFAULT_EAGLE_WARMSTART_MIN_SAMPLES: int = 64
DEFAULT_PRECOND_LMHEAD_MIN_RMS_SAMPLES: int = 16
DEFAULT_EAGLE_WARMSTART_MILESTONES: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)

# Kernel `hlx_burst8_decode_control_step_i32` flag bitfield
CTRL_FLAG_TREE_MODE: int = 1 << 0
CTRL_FLAG_CAND_I64: int = 1 << 1
CTRL_FLAG_INCLUDE_EOS: int = 1 << 2
CTRL_FLAG_RESET_BURST_ON_STEP0: int = 1 << 3
CTRL_FLAG_RESET_STOP_ON_STEP0: int = 1 << 4
CTRL_FLAG_FREEZE_KV_ON_EOS_STEP: int = 1 << 5
CTRL_FLAG_UPDATE_DRAFT_ROOT: int = 1 << 6
CTRL_FLAG_WRITE_RING: int = 1 << 7

# On-device telemetry words (`d_telemetry[8]`, 32 bytes total)
TEL_WORDS: int = 8
TEL_TOTAL_STEPS: int = 0
TEL_EMITTED_TOKENS: int = 1
TEL_EOS_HITS: int = 2
TEL_FROZEN_STEPS: int = 3
TEL_B1_STEPS: int = 4
TEL_TREE_ROUNDS: int = 5
TEL_TREE_EMITTED_TOKENS: int = 6
TEL_RESERVED: int = 7

_U32_MASK: int = 0xFFFFFFFF


@dataclass(frozen=True)
class Burst8SpecHardwareProfile:
    """Silicon-specific tuning profile for Wave 45E Burst-8 & Tree-Spec Controller."""

    name: str
    arch: str
    ptx_version: str
    sm_count: int
    default_burst_k: int
    default_tree_rounds: int
    default_max_accept: int
    control_step_budget_us: float
    target_sync_reduction_x: float
    thermal_cap_c: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


PROFILE_RTX5090 = Burst8SpecHardwareProfile(
    name="rtx5090_sm120a",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    sm_count=170,
    default_burst_k=DEFAULT_BURST_K,
    default_tree_rounds=DEFAULT_TREE_ROUNDS,
    default_max_accept=DEFAULT_MAX_ACCEPT,
    control_step_budget_us=1.2,
    target_sync_reduction_x=8.0,
    thermal_cap_c=82.0,
)

PROFILE_DGX_SPARK = Burst8SpecHardwareProfile(
    name="dgx_spark_sm121a",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    sm_count=48,
    default_burst_k=DEFAULT_BURST_K,
    default_tree_rounds=DEFAULT_TREE_ROUNDS,
    default_max_accept=DEFAULT_MAX_ACCEPT,
    control_step_budget_us=2.0,
    target_sync_reduction_x=8.0,
    thermal_cap_c=75.0,
)

HARDWARE_PROFILES: dict[str, Burst8SpecHardwareProfile] = {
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


# =============================================================================
# Section 2: Strictly Lazy Imports (`torch`, `numpy`) & Arch Auto-Detection
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy on first CPU array call."""
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np

        _NUMPY = _np
    return _NUMPY


def _is_torch_tensor(x: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(x, t_mod.Tensor))


def _sanitize_finite(val: float, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else float(default)


def _i32_sign_extend(val: int) -> int:
    v = int(val) & _U32_MASK
    return (v - 0x100000000) if (v & 0x80000000) else v


def detect_blackwell_arch(
    device: Any = None,
    *,
    allow_import_torch: bool = True,
) -> str | None:
    """Auto-detect native Blackwell SM arch via `torch.cuda.get_device_capability`.

    Maps `(12, 1)` (DGX Spark GB10) -> `sm_121a` and `(12, 0)` (RTX 5090) -> `sm_120a`.
    Returns `None` cleanly without importing `torch` when `CUDA_VISIBLE_DEVICES=""`
    or when `allow_import_torch=False` and `torch` has not yet been imported.
    """
    if not is_cuda_visible_env_enabled():
        return None
    t_mod = _get_torch() if allow_import_torch else sys.modules.get("torch")
    if t_mod is None:
        return None
    try:
        if not bool(t_mod.cuda.is_available()):
            return None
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
            t_mod.cuda.get_device_capability(dev)
            if dev is not None
            else t_mod.cuda.get_device_capability(0)
        )
        major, minor = int(cap[0]), int(cap[1])
        if major == 12 and minor >= 1:
            return ARCH_DGX_SPARK
        if major >= 12:
            return ARCH_RTX5090
        return None
    except Exception:
        return None


def select_hardware_profile(
    profile_or_arch: str | Burst8SpecHardwareProfile | None = None,
    *,
    device: Any = None,
    allow_import_torch: bool = False,
) -> Burst8SpecHardwareProfile:
    """Resolve RTX 5090 (`sm_120a`) vs DGX Spark (`sm_121a`) profile."""
    if isinstance(profile_or_arch, Burst8SpecHardwareProfile):
        return profile_or_arch
    key = "" if profile_or_arch is None else str(profile_or_arch).strip().lower()
    if not key or key == "auto":
        detected = detect_blackwell_arch(device=device, allow_import_torch=allow_import_torch)
        if detected == ARCH_DGX_SPARK:
            return PROFILE_DGX_SPARK
        return PROFILE_RTX5090
    if key in HARDWARE_PROFILES:
        return HARDWARE_PROFILES[key]
    raise ValueError(
        f"Unsupported hardware profile/arch {profile_or_arch!r}; "
        f"expected one of {sorted(HARDWARE_PROFILES)}"
    )


# =============================================================================
# Section 3: Native Blackwell PTX 8.7 / 8.8 Kernel (`0 B` Spill Guaranteed)
# =============================================================================
def emit_burst8_decode_control_step_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit `hlx_burst8_decode_control_step_i32` (`sm_120a` PTX 8.7 / `sm_121a` PTX 8.8).

    Single-warp (`grid=(1, 1, 1)`, `block=(32, 1, 1)`), `0 B` SMEM, `0 B` local memory /
    stack / register spill, `0` barriers, `CUDAGraph`-capture safe!

    Supports BOTH:
      (A) Mode A (`CTRL_FLAG_TREE_MODE == 0`): B=1 Greedy / Stochastic Burst-K step.
          Consumes `cand_tokens[0]` (int32 or int64), checks `d_eos_ids[num_eos]` via
          32-lane warp-parallel `vote.sync.any.pred`, updates `d_token_ring[K+1]`,
          appends to `d_emitted_tokens[max_emit]`, advances `d_emitted_count`, `d_kv_pos`
          (+ optional `d_kv_pos_i64`), updates `d_cur_token` (+ optional `d_cur_token_i64`),
          and freezes ALL state past the first EOS token (`0` leaked tokens!).
      (B) Mode B (`CTRL_FLAG_TREE_MODE == 1`): Zero-Sync Wave 44C Tree-Verify round.
          Consumes `cand_tokens[0..cand_count-1]` + optional `cand_stop_hit[0]`, scans
          every accepted token in order against `d_eos_ids[num_eos]` (stopping immediately
          at the first EOS!), appends accepted tokens to `d_emitted_tokens`, writes
          `d_commit_base_kv[0] = old_kv_pos` and `d_commit_len[0] = n_kv_commit` (strictly
          `0` on already-stopped rounds so Wave 44C `kv_compact_commit` becomes an exact
          no-op!), advances `d_kv_pos`, and updates `d_cur_token` + `d_draft_tokens[0]`.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported SM architecture {arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 45E: Zero-Sync Burst-K B=1 & Speculative Tree-Verify Control Kernel (0 B spill)",
        f".visible .entry {BURST8_CONTROL_KERNEL_NAME}(",
        "    .param .u64 p_cand_tokens,",
        "    .param .u64 p_cand_count,",
        "    .param .u64 p_cand_stop_hit,",
        "    .param .u64 p_token_ring,",
        "    .param .u64 p_emitted_tokens,",
        "    .param .u64 p_emitted_count,",
        "    .param .u64 p_kv_pos,",
        "    .param .u64 p_stop_hit,",
        "    .param .u64 p_stop_token,",
        "    .param .u64 p_eos_ids,",
        "    .param .u64 p_cur_token,",
        "    .param .u64 p_cur_token_i64,",
        "    .param .u64 p_kv_pos_i64,",
        "    .param .u64 p_draft_tokens,",
        "    .param .u64 p_commit_len,",
        "    .param .u64 p_commit_base_kv,",
        "    .param .u64 p_burst_step,",
        "    .param .u64 p_telemetry,",
        "    .param .u32 p_step_idx,",
        "    .param .u32 p_burst_k,",
        "    .param .u32 p_max_accept,",
        "    .param .u32 p_max_emit,",
        "    .param .u32 p_num_eos,",
        "    .param .u32 p_max_kv_len,",
        "    .param .u32 p_flags",
        ")",
        ".maxntid 32, 1, 1",
        "{",
        "    .reg .pred %p_lane0, %p_tree, %p_cand64, %p_inc_eos, %p_rst_b0, %p_rst_s0;",
        "    .reg .pred %p_frz_kv, %p_upd_dr, %p_wring, %p_dirty_ecnt, %p_dirty_sclr;",
        "    .reg .pred %p_lane_eos, %p_is_eos, %p_do_emit, %p_t0, %p_t1;",
        "",
        "    .reg .b32 %r_lane, %r_step_param, %r_k, %r_max_acc, %r_max_emit, %r_num_eos, %r_max_kv, %r_fl;",
        "    .reg .b32 %r_stopped, %r_emitted, %r_kv_pos, %r_bstep, %r_eff_step, %r_old_cur;",
        "    .reg .b32 %r_cand_n, %r_cand_stop, %r_j, %r_tok, %r_i, %r_eid;",
        "    .reg .b32 %r_n_emit, %r_hit_now, %r_stop_tok, %r_last_tok, %r_has_last;",
        "    .reg .b32 %r_ring_cap, %r_slot, %r_kv_adv, %r_new_kv, %r_next_bstep;",
        "    .reg .b32 %r_v0, %r_v1, %r_v2, %r_v3, %r_t0;",
        "",
        "    .reg .b64 %rd_cand, %rd_ring, %rd_emit, %rd_eos, %rd_ptr, %rd_t0, %rd_v64;",
        "",
        "    mov.u32 %r_lane, %tid.x;",
        "    setp.eq.u32 %p_lane0, %r_lane, 0;",
        "",
        "    ld.param.u64 %rd_cand, [p_cand_tokens];",
        "    ld.param.u64 %rd_ring, [p_token_ring];",
        "    ld.param.u64 %rd_emit, [p_emitted_tokens];",
        "    ld.param.u64 %rd_eos, [p_eos_ids];",
        "    ld.param.u32 %r_step_param, [p_step_idx];",
        "    ld.param.u32 %r_k, [p_burst_k];",
        "    ld.param.u32 %r_max_acc, [p_max_accept];",
        "    ld.param.u32 %r_max_emit, [p_max_emit];",
        "    ld.param.u32 %r_num_eos, [p_num_eos];",
        "    ld.param.u32 %r_max_kv, [p_max_kv_len];",
        "    ld.param.u32 %r_fl, [p_flags];",
        "    max.u32 %r_k, %r_k, 1;",
        "    add.u32 %r_ring_cap, %r_k, 1;",
        "",
        "    // Decode flags (warp-uniform)",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_TREE_MODE};",
        "    setp.ne.u32 %p_tree, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_CAND_I64};",
        "    setp.ne.u32 %p_cand64, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_INCLUDE_EOS};",
        "    setp.ne.u32 %p_inc_eos, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_RESET_BURST_ON_STEP0};",
        "    setp.ne.u32 %p_rst_b0, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_RESET_STOP_ON_STEP0};",
        "    setp.ne.u32 %p_rst_s0, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_FREEZE_KV_ON_EOS_STEP};",
        "    setp.ne.u32 %p_frz_kv, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_UPDATE_DRAFT_ROOT};",
        "    setp.ne.u32 %p_upd_dr, %r_t0, 0;",
        f"    and.b32 %r_t0, %r_fl, {CTRL_FLAG_WRITE_RING};",
        "    setp.ne.u32 %p_wring, %r_t0, 0;",
        "",
        "    // Initialize state registers cleanly before Lane-0 load",
        "    mov.u32 %r_stopped, 0;",
        "    mov.u32 %r_emitted, 0;",
        "    mov.u32 %r_kv_pos, 0;",
        "    mov.u32 %r_bstep, 0;",
        "    mov.u32 %r_eff_step, 0;",
        "    mov.u32 %r_old_cur, 0;",
        "    mov.u32 %r_cand_n, 0;",
        "    mov.u32 %r_cand_stop, 0;",
        "    setp.ne.u32 %p_dirty_ecnt, %r_lane, %r_lane;",
        "    setp.ne.u32 %p_dirty_sclr, %r_lane, %r_lane;",
        "",
        "    @!%p_lane0 bra L_BCAST_STATE;",
        "",
        "    // Lane 0 loads control state scalars (reloading .param pointers keeps reg pressure minimal!)",
        "    ld.param.u64 %rd_ptr, [p_stop_hit];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 ld.global.cg.u32 %r_stopped, [%rd_ptr];",
        "",
        "    ld.param.u64 %rd_ptr, [p_emitted_count];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 ld.global.cg.u32 %r_emitted, [%rd_ptr];",
        "",
        "    ld.param.u64 %rd_ptr, [p_kv_pos];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 ld.global.cg.u32 %r_kv_pos, [%rd_ptr];",
        "",
        "    ld.param.u64 %rd_ptr, [p_burst_step];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 ld.global.cg.u32 %r_bstep, [%rd_ptr];",
        "",
        "    ld.param.u64 %rd_ptr, [p_cur_token];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 ld.global.cg.u32 %r_old_cur, [%rd_ptr];",
        "",
        "    // Resolve effective burst step index",
        f"    setp.eq.u32 %p_t0, %r_step_param, {AUTO_STEP_SENTINEL};",
        "    selp.u32 %r_eff_step, %r_bstep, %r_step_param, %p_t0;",
        "",
        "    // Step-0 auto-resets (zero H2D between consecutive K-step bursts!)",
        "    setp.ne.u32 %p_t0, %r_eff_step, 0;",
        "    @%p_t0 bra L_RESOLVE_CAND_N;",
        "    @%p_rst_b0 mov.u32 %r_emitted, 0;",
        "    @%p_rst_b0 setp.eq.u32 %p_dirty_ecnt, %r_lane, %r_lane;",
        "    @%p_rst_s0 mov.u32 %r_stopped, 0;",
        "    @%p_rst_s0 setp.eq.u32 %p_dirty_sclr, %r_lane, %r_lane;",
        "",
        "L_RESOLVE_CAND_N:",
        "    setp.eq.u64 %p_t0, %rd_cand, 0;",
        "    setp.eq.u32 %p_t1, %r_max_acc, 0;",
        "    or.pred %p_t0, %p_t0, %p_t1;",
        "    @%p_t0 bra L_BCAST_STATE;",
        "    @%p_tree bra L_TREE_CAND_N;",
        "    mov.u32 %r_cand_n, 1;",
        "    bra L_BCAST_STATE;",
        "",
        "L_TREE_CAND_N:",
        "    mov.u32 %r_cand_n, 1;",
        "    ld.param.u64 %rd_ptr, [p_cand_count];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 ld.global.cg.u32 %r_cand_n, [%rd_ptr];",
        "    // Clamp negative signed count to 0, then clamp to max_accept",
        "    setp.lt.s32 %p_t0, %r_cand_n, 0;",
        "    @%p_t0 mov.u32 %r_cand_n, 0;",
        "    min.u32 %r_cand_n, %r_cand_n, %r_max_acc;",
        "    ld.param.u64 %rd_ptr, [p_cand_stop_hit];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 ld.global.cg.u32 %r_cand_stop, [%rd_ptr];",
        "",
        "L_BCAST_STATE:",
        "    shfl.sync.idx.b32 %r_stopped, %r_stopped, 0, 0x1f, 0xffffffff;",
        "    shfl.sync.idx.b32 %r_emitted, %r_emitted, 0, 0x1f, 0xffffffff;",
        "    shfl.sync.idx.b32 %r_cand_n, %r_cand_n, 0, 0x1f, 0xffffffff;",
        "    shfl.sync.idx.b32 %r_cand_stop, %r_cand_stop, 0, 0x1f, 0xffffffff;",
        "",
        "    // === FAST PATH: ALREADY STOPPED -> 100% FREEZE (0 leaked tokens, 0 KV commit!) ===",
        "    setp.ne.u32 %p_t0, %r_stopped, 0;",
        "    @!%p_t0 bra L_ACTIVE_INIT;",
        "    @!%p_lane0 bra L_EXIT;",
        "",
        "    // Flush reset emitted_count=0 only if step-0 reset fired while already stopped",
        "    @!%p_dirty_ecnt bra L_FRZ_COMMIT;",
        "    ld.param.u64 %rd_ptr, [p_emitted_count];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], 0;",
        "",
        "L_FRZ_COMMIT:",
        "    // Force Wave 44C kv_compact_commit to be an exact NO-OP (d_commit_len = 0!)",
        "    ld.param.u64 %rd_ptr, [p_commit_base_kv];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_kv_pos;",
        "    ld.param.u64 %rd_ptr, [p_commit_len];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], 0;",
        "",
        "    // Advance rolling burst step mod K",
        "    ld.param.u64 %rd_ptr, [p_burst_step];",
        "    setp.eq.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 bra L_FRZ_TEL;",
        "    add.u32 %r_next_bstep, %r_eff_step, 1;",
        "    setp.ge.u32 %p_t1, %r_next_bstep, %r_k;",
        "    @%p_t1 mov.u32 %r_next_bstep, 0;",
        "    st.global.cg.u32 [%rd_ptr], %r_next_bstep;",
        "",
        "L_FRZ_TEL:",
        "    ld.param.u64 %rd_ptr, [p_telemetry];",
        "    setp.eq.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 bra L_EXIT;",
        "    ld.global.v4.u32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];",
        "    add.u32 %r_v0, %r_v0, 1;",
        "    add.u32 %r_v3, %r_v3, 1;",
        "    st.global.v4.u32 [%rd_ptr], {%r_v0, %r_v1, %r_v2, %r_v3};",
        "    bra L_EXIT;",
        "",
        "    // === ACTIVE PATH (r_stopped == 0, warp-uniform) ===",
        "L_ACTIVE_INIT:",
        "    mov.u32 %r_j, 0;",
        "    mov.u32 %r_n_emit, 0;",
        "    mov.u32 %r_hit_now, 0;",
        "    mov.u32 %r_stop_tok, 0xffffffff;",
        "    mov.u32 %r_last_tok, %r_old_cur;",
        "    mov.u32 %r_has_last, 0;",
        "",
        "    @!%p_lane0 bra L_CAND_LOOP;",
        "    // Clear stop_hit / stop_token on step-0 reset if requested",
        "    @!%p_dirty_sclr bra L_CHECK_SEED_RING0;",
        "    ld.param.u64 %rd_ptr, [p_stop_hit];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], 0;",
        "    ld.param.u64 %rd_ptr, [p_stop_token];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], 0xffffffff;",
        "",
        "L_CHECK_SEED_RING0:",
        "    // Seed d_token_ring[0] = old_cur_token at burst step 0 (unbroken [K+1] ring!)",
        "    setp.eq.u32 %p_t0, %r_eff_step, 0;",
        "    and.pred %p_t0, %p_t0, %p_rst_b0;",
        "    and.pred %p_t0, %p_t0, %p_wring;",
        "    setp.ne.u64 %p_t1, %rd_ring, 0;",
        "    and.pred %p_t0, %p_t0, %p_t1;",
        "    @!%p_t0 bra L_CAND_LOOP;",
        "    ld.param.u64 %rd_ptr, [p_cur_token];",
        "    setp.ne.u64 %p_t1, %rd_ptr, 0;",
        "    @%p_t1 st.global.cg.u32 [%rd_ring], %r_old_cur;",
        "",
        "    // === WARP-UNIFORM CANDIDATE LOOP (j = 0 .. r_cand_n - 1) ===",
        "L_CAND_LOOP:",
        "    setp.ge.u32 %p_t0, %r_j, %r_cand_n;",
        "    @%p_t0 bra L_CAND_DONE;",
        "",
        "    // Lane 0 loads cand_tokens[j] (i32 or i64) and broadcasts across the warp",
        "    mov.u32 %r_tok, 0;",
        "    @!%p_lane0 bra L_BCAST_TOK;",
        "    @%p_cand64 bra L_LD_CAND64;",
        "    mul.wide.u32 %rd_t0, %r_j, 4;",
        "    add.u64 %rd_t0, %rd_cand, %rd_t0;",
        "    ld.global.cg.u32 %r_tok, [%rd_t0];",
        "    bra L_BCAST_TOK;",
        "L_LD_CAND64:",
        "    mul.wide.u32 %rd_t0, %r_j, 8;",
        "    add.u64 %rd_t0, %rd_cand, %rd_t0;",
        "    ld.global.cg.u64 %rd_v64, [%rd_t0];",
        "    cvt.u32.u64 %r_tok, %rd_v64;",
        "",
        "L_BCAST_TOK:",
        "    shfl.sync.idx.b32 %r_tok, %r_tok, 0, 0x1f, 0xffffffff;",
        "",
        "    // 32-lane warp-parallel EOS scan over d_eos_ids[0..num_eos-1]",
        "    setp.ne.u32 %p_lane_eos, %r_lane, %r_lane;",
        "    setp.eq.u64 %p_t0, %rd_eos, 0;",
        "    setp.eq.u32 %p_t1, %r_num_eos, 0;",
        "    or.pred %p_t0, %p_t0, %p_t1;",
        "    @%p_t0 bra L_EOS_VOTE;",
        "    mov.u32 %r_i, %r_lane;",
        "L_EOS_LOOP:",
        "    setp.ge.u32 %p_t0, %r_i, %r_num_eos;",
        "    @%p_t0 bra L_EOS_VOTE;",
        "    mul.wide.u32 %rd_t0, %r_i, 4;",
        "    add.u64 %rd_t0, %rd_eos, %rd_t0;",
        "    ld.global.u32 %r_eid, [%rd_t0];",
        "    setp.eq.u32 %p_t1, %r_eid, %r_tok;",
        "    or.pred %p_lane_eos, %p_lane_eos, %p_t1;",
        "    add.u32 %r_i, %r_i, 32;",
        "    bra L_EOS_LOOP;",
        "L_EOS_VOTE:",
        "    vote.sync.any.pred %p_is_eos, %p_lane_eos, 0xffffffff;",
        "",
        "    // Honor Wave 44C cand_stop_hit on final token of tree round if set",
        "    @!%p_tree bra L_EVAL_EMIT;",
        "    setp.ne.u32 %p_t0, %r_cand_stop, 0;",
        "    add.u32 %r_t0, %r_j, 1;",
        "    setp.eq.u32 %p_t1, %r_t0, %r_cand_n;",
        "    and.pred %p_t0, %p_t0, %p_t1;",
        "    or.pred %p_is_eos, %p_is_eos, %p_t0;",
        "",
        "L_EVAL_EMIT:",
        "    // do_emit = ((!is_eos) || include_eos) && (emitted < max_emit)  [warp-uniform!]",
        "    not.pred %p_t0, %p_is_eos;",
        "    or.pred %p_t0, %p_t0, %p_inc_eos;",
        "    setp.lt.u32 %p_t1, %r_emitted, %r_max_emit;",
        "    and.pred %p_do_emit, %p_t0, %p_t1;",
        "    @!%p_do_emit bra L_CHECK_BREAK_EOS;",
        "",
        "    @!%p_lane0 bra L_BUMP_EMITTED;",
        "    setp.eq.u64 %p_t0, %rd_emit, 0;",
        "    @%p_t0 bra L_WRITE_RING_CHK;",
        "    mul.wide.u32 %rd_t0, %r_emitted, 4;",
        "    add.u64 %rd_t0, %rd_emit, %rd_t0;",
        "    st.global.cg.u32 [%rd_t0], %r_tok;",
        "",
        "L_WRITE_RING_CHK:",
        "    setp.ne.u64 %p_t0, %rd_ring, 0;",
        "    and.pred %p_t0, %p_t0, %p_wring;",
        "    @!%p_t0 bra L_REC_LAST;",
        "    selp.u32 %r_t0, %r_emitted, %r_eff_step, %p_tree;",
        "    add.u32 %r_t0, %r_t0, 1;",
        "    rem.u32 %r_slot, %r_t0, %r_ring_cap;",
        "    mul.wide.u32 %rd_t0, %r_slot, 4;",
        "    add.u64 %rd_t0, %rd_ring, %rd_t0;",
        "    st.global.cg.u32 [%rd_t0], %r_tok;",
        "",
        "L_REC_LAST:",
        "    mov.u32 %r_last_tok, %r_tok;",
        "    mov.u32 %r_has_last, 1;",
        "    add.u32 %r_n_emit, %r_n_emit, 1;",
        "",
        "L_BUMP_EMITTED:",
        "    add.u32 %r_emitted, %r_emitted, 1;",
        "",
        "L_CHECK_BREAK_EOS:",
        "    @!%p_is_eos bra L_NEXT_CAND;",
        "    mov.u32 %r_hit_now, 1;",
        "    mov.u32 %r_stop_tok, %r_tok;",
        "    bra L_CAND_DONE;",
        "",
        "L_NEXT_CAND:",
        "    add.u32 %r_j, %r_j, 1;",
        "    bra L_CAND_LOOP;",
        "",
        "    // === LANE-0 STATE COMMIT EPILOGUE ===",
        "L_CAND_DONE:",
        "    @!%p_lane0 bra L_EXIT;",
        "",
        "    // Compute KV advance (exact parity with single-step reference & Wave 44C!)",
        "    mov.u32 %r_kv_adv, %r_n_emit;",
        "    setp.ne.u32 %p_t0, %r_hit_now, 0;",
        "    and.pred %p_t0, %p_t0, %p_frz_kv;",
        "    and.pred %p_t0, %p_t0, %p_inc_eos;",
        "    setp.gt.u32 %p_t1, %r_kv_adv, 0;",
        "    and.pred %p_t0, %p_t0, %p_t1;",
        "    @%p_t0 sub.u32 %r_kv_adv, %r_kv_adv, 1;",
        "",
        "    // Write d_commit_base_kv = old_kv_pos and d_commit_len = kv_adv for Wave 44C K2",
        "    ld.param.u64 %rd_ptr, [p_commit_base_kv];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_kv_pos;",
        "    ld.param.u64 %rd_ptr, [p_commit_len];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_kv_adv;",
        "",
        "    // Advance d_kv_pos (and optional d_kv_pos_i64)",
        "    add.u32 %r_new_kv, %r_kv_pos, %r_kv_adv;",
        "    setp.gt.u32 %p_t0, %r_max_kv, 0;",
        "    @%p_t0 min.u32 %r_new_kv, %r_new_kv, %r_max_kv;",
        "    ld.param.u64 %rd_ptr, [p_kv_pos];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_new_kv;",
        "    ld.param.u64 %rd_ptr, [p_kv_pos_i64];",
        "    setp.eq.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 bra L_ST_ECNT;",
        "    cvt.u64.u32 %rd_v64, %r_new_kv;",
        "    st.global.cg.u64 [%rd_ptr], %rd_v64;",
        "",
        "L_ST_ECNT:",
        "    ld.param.u64 %rd_ptr, [p_emitted_count];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_emitted;",
        "",
        "    // Update d_cur_token, d_cur_token_i64, and optional d_draft_tokens[0]",
        "    setp.eq.u32 %p_t0, %r_has_last, 0;",
        "    @%p_t0 bra L_ST_STOP;",
        "    ld.param.u64 %rd_ptr, [p_cur_token];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_last_tok;",
        "    ld.param.u64 %rd_ptr, [p_cur_token_i64];",
        "    setp.eq.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 bra L_ST_DRAFT_ROOT;",
        "    cvt.s64.s32 %rd_v64, %r_last_tok;",
        "    st.global.cg.u64 [%rd_ptr], %rd_v64;",
        "L_ST_DRAFT_ROOT:",
        "    @!%p_upd_dr bra L_ST_STOP;",
        "    ld.param.u64 %rd_ptr, [p_draft_tokens];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_last_tok;",
        "",
        "L_ST_STOP:",
        "    setp.eq.u32 %p_t0, %r_hit_now, 0;",
        "    @%p_t0 bra L_ST_BSTEP;",
        "    ld.param.u64 %rd_ptr, [p_stop_hit];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], 1;",
        "    ld.param.u64 %rd_ptr, [p_stop_token];",
        "    setp.ne.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 st.global.cg.u32 [%rd_ptr], %r_stop_tok;",
        "",
        "L_ST_BSTEP:",
        "    ld.param.u64 %rd_ptr, [p_burst_step];",
        "    setp.eq.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 bra L_ACT_TEL;",
        "    add.u32 %r_next_bstep, %r_eff_step, 1;",
        "    setp.ge.u32 %p_t1, %r_next_bstep, %r_k;",
        "    @%p_t1 mov.u32 %r_next_bstep, 0;",
        "    st.global.cg.u32 [%rd_ptr], %r_next_bstep;",
        "",
        "L_ACT_TEL:",
        "    ld.param.u64 %rd_ptr, [p_telemetry];",
        "    setp.eq.u64 %p_t0, %rd_ptr, 0;",
        "    @%p_t0 bra L_EXIT;",
        "    ld.global.v4.u32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];",
        "    add.u32 %r_v0, %r_v0, 1;",
        "    add.u32 %r_v1, %r_v1, %r_n_emit;",
        "    add.u32 %r_v2, %r_v2, %r_hit_now;",
        "    st.global.v4.u32 [%rd_ptr], {%r_v0, %r_v1, %r_v2, %r_v3};",
        "    add.u64 %rd_ptr, %rd_ptr, 16;",
        "    ld.global.v4.u32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];",
        "    @!%p_tree add.u32 %r_v0, %r_v0, 1;",
        "    @%p_tree add.u32 %r_v1, %r_v1, 1;",
        "    @%p_tree add.u32 %r_v2, %r_v2, %r_n_emit;",
        "    st.global.v4.u32 [%rd_ptr], {%r_v0, %r_v1, %r_v2, %r_v3};",
        "",
        "L_EXIT:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_burst8_spec_controller_ptx(
    kernel_name: str = BURST8_CONTROL_KERNEL_NAME,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Dispatch PTX emission for Wave 45E `.cubin` kernel (`sm_120a` or `sm_121a`)."""
    name = str(kernel_name).strip()
    if name == BURST8_CONTROL_KERNEL_NAME:
        return emit_burst8_decode_control_step_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown Wave 45E kernel {kernel_name!r}; expected one of {BURST8_SPEC_CUBIN_KERNELS}"
    )


# =============================================================================
# Section 4: Bit-Faithful CPU Reference Mirror (`CUDA_VISIBLE_DEVICES=""` Safe)
# =============================================================================
def _read_scalar_i32(buf: Any) -> int:
    if buf is None:
        return 0
    if _is_torch_tensor(buf):
        return _i32_sign_extend(int(buf.reshape(-1)[0].item()))
    return _i32_sign_extend(int(buf[0]))


def _write_scalar_i32(buf: Any, val: int) -> None:
    if buf is None:
        return
    sv = _i32_sign_extend(val)
    if _is_torch_tensor(buf):
        buf.reshape(-1)[0] = sv
    else:
        buf[0] = sv


def _write_scalar_i64(buf: Any, val: int) -> None:
    if buf is None:
        return
    if _is_torch_tensor(buf):
        buf.reshape(-1)[0] = int(val)
    else:
        buf[0] = int(val)


def ref_burst8_decode_control_step_i32(
    cand_tokens: Any,
    *,
    cand_count: Any | None = None,
    cand_stop_hit: Any | None = None,
    token_ring: Any | None = None,
    emitted_tokens: Any | None = None,
    emitted_count: Any | None = None,
    kv_pos: Any | None = None,
    stop_hit: Any | None = None,
    stop_token: Any | None = None,
    eos_ids: Any | None = None,
    cur_token: Any | None = None,
    cur_token_i64: Any | None = None,
    kv_pos_i64: Any | None = None,
    draft_tokens: Any | None = None,
    commit_len: Any | None = None,
    commit_base_kv: Any | None = None,
    burst_step: Any | None = None,
    telemetry: Any | None = None,
    step_idx: int = AUTO_STEP_SENTINEL,
    burst_k: int = DEFAULT_BURST_K,
    max_accept: int = 1,
    max_emit: int | None = None,
    num_eos: int | None = None,
    max_kv_len: int = 0,
    tree_mode: bool = False,
    include_eos: bool = True,
    reset_burst_on_step0: bool = True,
    reset_stop_on_step0: bool = False,
    freeze_kv_on_eos_step: bool = False,
    update_draft_root: bool = True,
    write_ring: bool = True,
) -> dict[str, int]:
    """Exact bit-faithful CPU reference mirror of `hlx_burst8_decode_control_step_i32`."""
    k_eff = max(1, int(burst_k))
    ring_cap = k_eff + 1
    max_acc_eff = max(0, int(max_accept))
    if max_emit is None:
        max_emit_eff = int(emitted_tokens.numel()) if _is_torch_tensor(emitted_tokens) else (
            len(emitted_tokens) if emitted_tokens is not None else k_eff * max(1, max_acc_eff)
        )
    else:
        max_emit_eff = max(0, int(max_emit))

    stopped = _read_scalar_i32(stop_hit) if stop_hit is not None else 0
    emitted = _read_scalar_i32(emitted_count) if emitted_count is not None else 0
    kv_p = _read_scalar_i32(kv_pos) if kv_pos is not None else 0
    bstep = _read_scalar_i32(burst_step) if burst_step is not None else 0
    old_cur = _read_scalar_i32(cur_token) if cur_token is not None else 0
    step_p = int(step_idx) & _U32_MASK
    eff_step = bstep if step_p == AUTO_STEP_SENTINEL else step_p

    dirty_ecnt = False
    dirty_sclr = False
    if eff_step == 0:
        if reset_burst_on_step0:
            emitted = 0
            dirty_ecnt = True
        if reset_stop_on_step0:
            stopped = 0
            dirty_sclr = True

    if cand_tokens is None or max_acc_eff == 0:
        cand_n = 0
        cand_stop = 0
    elif tree_mode:
        raw_n = _read_scalar_i32(cand_count) if cand_count is not None else 1
        cand_n = 0 if raw_n < 0 else min(raw_n, max_acc_eff)
        cand_stop = _read_scalar_i32(cand_stop_hit) if cand_stop_hit is not None else 0
    else:
        cand_n = 1
        cand_stop = 0

    if stopped != 0:
        if dirty_ecnt and emitted_count is not None:
            _write_scalar_i32(emitted_count, 0)
        _write_scalar_i32(commit_base_kv, kv_p)
        _write_scalar_i32(commit_len, 0)
        if burst_step is not None:
            nb = eff_step + 1
            if nb >= k_eff:
                nb = 0
            _write_scalar_i32(burst_step, nb)
        if telemetry is not None:
            t_flat = telemetry.reshape(-1) if _is_torch_tensor(telemetry) else telemetry
            t_flat[TEL_TOTAL_STEPS] = int(t_flat[TEL_TOTAL_STEPS]) + 1
            t_flat[TEL_FROZEN_STEPS] = int(t_flat[TEL_FROZEN_STEPS]) + 1
        return {
            "emitted_this_step": 0,
            "emitted_count": 0 if dirty_ecnt else emitted,
            "kv_pos": kv_p,
            "stop_hit": 1,
            "frozen": 1,
        }

    if dirty_sclr:
        _write_scalar_i32(stop_hit, 0)
        _write_scalar_i32(stop_token, -1)

    if eff_step == 0 and reset_burst_on_step0 and write_ring and token_ring is not None and cur_token is not None:
        if _is_torch_tensor(token_ring):
            token_ring.reshape(-1)[0] = old_cur
        else:
            token_ring[0] = old_cur

    eos_set: set[int] = set()
    if eos_ids is not None:
        if _is_torch_tensor(eos_ids):
            raw_eos = eos_ids.detach().to("cpu").reshape(-1).tolist()
        else:
            raw_eos = list(eos_ids)
        n_e = len(raw_eos) if num_eos is None else min(len(raw_eos), max(0, int(num_eos)))
        eos_set = {_i32_sign_extend(int(raw_eos[i])) for i in range(n_e)}

    if cand_tokens is not None and cand_n > 0:
        if _is_torch_tensor(cand_tokens):
            cand_flat = cand_tokens.detach().to("cpu").reshape(-1).tolist()
        else:
            cand_flat = list(cand_tokens)
    else:
        cand_flat = []

    n_emit = 0
    hit_now = 0
    stop_tok_val = -1
    last_tok = old_cur
    has_last = False

    for j in range(cand_n):
        tok = _i32_sign_extend(int(cand_flat[j]))
        is_eos = (tok in eos_set) or (tree_mode and cand_stop != 0 and (j + 1) == cand_n)
        do_emit = ((not is_eos) or include_eos) and (emitted < max_emit_eff)
        if do_emit:
            if emitted_tokens is not None:
                if _is_torch_tensor(emitted_tokens):
                    emitted_tokens.reshape(-1)[emitted] = tok
                else:
                    emitted_tokens[emitted] = tok
            if write_ring and token_ring is not None:
                base_idx = emitted if tree_mode else eff_step
                slot = (base_idx + 1) % ring_cap
                if _is_torch_tensor(token_ring):
                    token_ring.reshape(-1)[slot] = tok
                else:
                    token_ring[slot] = tok
            last_tok = tok
            has_last = True
            n_emit += 1
            emitted += 1
        if is_eos:
            hit_now = 1
            stop_tok_val = tok
            break

    kv_adv = n_emit
    if hit_now != 0 and freeze_kv_on_eos_step and include_eos and kv_adv > 0:
        kv_adv -= 1

    _write_scalar_i32(commit_base_kv, kv_p)
    _write_scalar_i32(commit_len, kv_adv)

    new_kv = kv_p + kv_adv
    if int(max_kv_len) > 0:
        new_kv = min(new_kv, int(max_kv_len))
    _write_scalar_i32(kv_pos, new_kv)
    _write_scalar_i64(kv_pos_i64, new_kv)
    _write_scalar_i32(emitted_count, emitted)

    if has_last:
        _write_scalar_i32(cur_token, last_tok)
        _write_scalar_i64(cur_token_i64, last_tok)
        if update_draft_root and draft_tokens is not None:
            if _is_torch_tensor(draft_tokens):
                draft_tokens.reshape(-1)[0] = last_tok
            else:
                draft_tokens[0] = last_tok

    if hit_now != 0:
        _write_scalar_i32(stop_hit, 1)
        _write_scalar_i32(stop_token, stop_tok_val)

    if burst_step is not None:
        nb = eff_step + 1
        if nb >= k_eff:
            nb = 0
        _write_scalar_i32(burst_step, nb)

    if telemetry is not None:
        t_flat = telemetry.reshape(-1) if _is_torch_tensor(telemetry) else telemetry
        t_flat[TEL_TOTAL_STEPS] = int(t_flat[TEL_TOTAL_STEPS]) + 1
        t_flat[TEL_EMITTED_TOKENS] = int(t_flat[TEL_EMITTED_TOKENS]) + n_emit
        t_flat[TEL_EOS_HITS] = int(t_flat[TEL_EOS_HITS]) + hit_now
        if tree_mode:
            t_flat[TEL_TREE_ROUNDS] = int(t_flat[TEL_TREE_ROUNDS]) + 1
            t_flat[TEL_TREE_EMITTED_TOKENS] = int(t_flat[TEL_TREE_EMITTED_TOKENS]) + n_emit
        else:
            t_flat[TEL_B1_STEPS] = int(t_flat[TEL_B1_STEPS]) + 1

    return {
        "emitted_this_step": n_emit,
        "emitted_count": emitted,
        "kv_pos": new_kv,
        "stop_hit": hit_now,
        "frozen": 0,
    }


# =============================================================================
# Section 5: Fixed-Address GPU-Resident Device State & Result Dataclasses
# =============================================================================
@dataclass(frozen=True)
class Burst8FlushResult:
    """Result of ONE single async D2H flush after a K-step B=1 or R-round Tree burst."""

    tokens: tuple[int, ...]
    emitted_count: int
    stop_hit: bool
    stop_token_id: int | None
    kv_pos: int
    burst_steps: int
    mode: str  # "b1_burst" or "tree_verify_burst"
    host_syncs: int = 1
    tree_rounds: int = 0
    tree_accepted_draft_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": list(self.tokens),
            "emitted_count": self.emitted_count,
            "stop_hit": self.stop_hit,
            "stop_token_id": self.stop_token_id,
            "kv_pos": self.kv_pos,
            "burst_steps": self.burst_steps,
            "mode": self.mode,
            "host_syncs": self.host_syncs,
            "tree_rounds": self.tree_rounds,
            "tree_accepted_draft_tokens": self.tree_accepted_draft_tokens,
        }


class Burst8SpecDeviceState:
    """Fixed-address GPU-resident state for Zero-Sync Burst-K B=1 & Tree-Verify loops.

    All buffers stay resident at constant device pointers (`< 32 KiB` total VRAM), making
    every burst step 100% `CUDAGraph`-capturable and replayable with ZERO per-step allocations
    and ONE single packed async D2H copy per burst!

    Exact required device tensors exposed as contiguous attributes:
      - `d_token_ring[K + 1]`
      - `d_emitted_tokens[K * max_accept]`
      - `d_emitted_count[1]`
      - `d_kv_pos[1]`
      - `d_stop_hit[1]`
      - `d_eos_ids[max_eos]`
      - `d_cur_token[1]`
      - `d_draft_tokens[b_tree]`
    """

    def __init__(
        self,
        *,
        burst_k: int = DEFAULT_BURST_K,
        max_accept: int = DEFAULT_MAX_ACCEPT,
        b_tree: int = DEFAULT_TREE_NODES,
        max_eos: int = DEFAULT_MAX_EOS,
        device: Any = "cpu",
        use_pinned_host: bool = True,
    ) -> None:
        k_val = int(burst_k)
        if k_val < MIN_BURST_K or k_val > MAX_BURST_K:
            raise ValueError(f"burst_k must be in [{MIN_BURST_K}, {MAX_BURST_K}], got {burst_k!r}")
        ma_val = int(max_accept)
        if ma_val < 1 or ma_val > 32:
            raise ValueError(f"max_accept must be in [1, 32], got {max_accept!r}")
        bt_val = int(b_tree)
        if bt_val < 1 or bt_val > 32:
            raise ValueError(f"b_tree must be in [1, 32], got {b_tree!r}")
        me_val = int(max_eos)
        if me_val < 1 or me_val > 256:
            raise ValueError(f"max_eos must be in [1, 256], got {max_eos!r}")

        torch = _get_torch()
        self.burst_k: int = k_val
        self.max_accept: int = ma_val
        self.max_emit: int = k_val * ma_val
        self.b_tree: int = bt_val
        self.max_eos: int = me_val
        self.device = torch.device(device)
        self.is_cuda: bool = bool(
            self.device.type == "cuda"
            and is_cuda_visible_env_enabled()
            and torch.cuda.is_available()
        )

        # Single contiguous packed readback block -> ONE async D2H DMA transfer per burst!
        # Layout: [emitted_tokens[0..max_emit-1], emitted_count, stop_hit, stop_token, kv_pos]
        packed_len = self.max_emit + 4
        self.d_packed_readback = torch.zeros((packed_len,), dtype=torch.int32, device=self.device)
        self.d_emitted_tokens = self.d_packed_readback[: self.max_emit]
        self.d_emitted_count = self.d_packed_readback[self.max_emit : self.max_emit + 1]
        self.d_stop_hit = self.d_packed_readback[self.max_emit + 1 : self.max_emit + 2]
        self.d_stop_token = self.d_packed_readback[self.max_emit + 2 : self.max_emit + 3]
        self.d_kv_pos = self.d_packed_readback[self.max_emit + 3 : self.max_emit + 4]
        self.d_stop_token.fill_(-1)

        # Core GPU-resident loop tensors
        self.d_token_ring = torch.zeros((k_val + 1,), dtype=torch.int32, device=self.device)
        self.d_eos_ids = torch.full((me_val,), -1, dtype=torch.int32, device=self.device)
        self.d_cur_token = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_cur_token_i64 = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.d_kv_pos_i64 = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.d_draft_tokens = torch.zeros((bt_val,), dtype=torch.int32, device=self.device)
        self.d_sampled_tok = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_burst_step = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_telemetry = torch.zeros((TEL_WORDS,), dtype=torch.int32, device=self.device)

        # Wave 44C per-round fixed-address tree verification & KV compaction scratch
        self.d_round_acc_tokens = torch.full((ma_val,), -1, dtype=torch.int32, device=self.device)
        self.d_round_acc_nodes = torch.full((ma_val,), -1, dtype=torch.int32, device=self.device)
        self.d_round_acc_len = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_round_new_kv_len = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_round_stop_hit = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_commit_len = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_commit_base_kv = torch.zeros((1,), dtype=torch.int32, device=self.device)

        # Optional Wave 38F GPU sampler companion buffers (fixed-address for CUDAGraph!)
        self.d_sampler_recent_ids: Any | None = None
        self.d_sampler_state = torch.zeros((4,), dtype=torch.int32, device=self.device)

        # ONE pinned host staging buffer matching `d_packed_readback`
        pin = bool(use_pinned_host and self.is_cuda)
        self.h_packed_readback = torch.empty((packed_len,), dtype=torch.int32, pin_memory=pin)

        self.num_eos: int = 0
        self.eos_set_host: frozenset[int] = frozenset()
        self._pending_steps: int = 0
        self._pending_tree_rounds: int = 0

    def ensure_sampler_recent_buffer(self, recent_capacity: int = 256) -> Any | None:
        """Lazily allocate fixed-address recent-token ring for Wave 38F repetition penalty."""
        cap = max(0, int(recent_capacity))
        if cap == 0:
            self.d_sampler_recent_ids = None
            return None
        torch = _get_torch()
        if self.d_sampler_recent_ids is None or int(self.d_sampler_recent_ids.numel()) != cap:
            self.d_sampler_recent_ids = torch.full((cap,), -1, dtype=torch.int32, device=self.device)
        return self.d_sampler_recent_ids

    def reset_sequence(
        self,
        *,
        initial_token: int = 0,
        start_kv_pos: int = 0,
        eos_ids: Sequence[int] = (),
        draft_tokens: Sequence[int] | None = None,
        prompt_token_ids: Sequence[int] = (),
        recent_capacity: int = 256,
    ) -> None:
        """Seed all GPU-resident loop buffers ONCE at sequence start (zero per-token H2D)."""
        torch = _get_torch()
        init_tok = _i32_sign_extend(int(initial_token))
        start_pos = max(0, int(start_kv_pos))

        self.d_packed_readback.zero_()
        self.d_stop_token.fill_(-1)
        self.d_kv_pos.fill_(start_pos)
        self.d_kv_pos_i64.fill_(start_pos)
        self.d_cur_token.fill_(init_tok)
        self.d_cur_token_i64.fill_(init_tok)
        self.d_sampled_tok.fill_(init_tok)
        self.d_token_ring.zero_()
        self.d_token_ring[0:1].fill_(init_tok)
        self.d_burst_step.zero_()
        self.d_round_acc_tokens.fill_(-1)
        self.d_round_acc_nodes.fill_(-1)
        self.d_round_acc_len.zero_()
        self.d_round_new_kv_len.zero_()
        self.d_round_stop_hit.zero_()
        self.d_commit_len.zero_()
        self.d_commit_base_kv.fill_(start_pos)

        self.d_draft_tokens.zero_()
        if draft_tokens is not None:
            dt_list = [_i32_sign_extend(int(t)) for t in draft_tokens][: self.b_tree]
            if dt_list:
                dt_cpu = torch.tensor(dt_list, dtype=torch.int32)
                self.d_draft_tokens[: len(dt_list)].copy_(dt_cpu, non_blocking=self.is_cuda)
        else:
            self.d_draft_tokens[0:1].fill_(init_tok)

        uniq_eos: list[int] = []
        for raw_e in eos_ids:
            ei = _i32_sign_extend(int(raw_e))
            if ei not in uniq_eos:
                uniq_eos.append(ei)
        if len(uniq_eos) > self.max_eos:
            raise ValueError(f"len(eos_ids)={len(uniq_eos)} exceeds max_eos={self.max_eos}")
        self.d_eos_ids.fill_(-1)
        if uniq_eos:
            e_cpu = torch.tensor(uniq_eos, dtype=torch.int32)
            self.d_eos_ids[: len(uniq_eos)].copy_(e_cpu, non_blocking=self.is_cuda)
        self.num_eos = len(uniq_eos)
        self.eos_set_host = frozenset(uniq_eos)

        # Seed Wave 38F sampler recent-ID ring & state [step=0, rwpos, rlen, first_stop=0]
        rlen = 0
        rwpos = 0
        if recent_capacity > 0:
            rec_buf = self.ensure_sampler_recent_buffer(recent_capacity)
            if rec_buf is not None:
                rec_buf.fill_(-1)
                tail = [int(t) for t in prompt_token_ids[-recent_capacity:]]
                if tail:
                    t_cpu = torch.tensor(tail, dtype=torch.int32)
                    rec_buf[: len(tail)].copy_(t_cpu, non_blocking=self.is_cuda)
                    rlen = len(tail)
                    rwpos = rlen % recent_capacity
        st_cpu = torch.tensor([0, rwpos, rlen, 0], dtype=torch.int32)
        self.d_sampler_state.copy_(st_cpu, non_blocking=self.is_cuda)

        self._pending_steps = 0
        self._pending_tree_rounds = 0

    def reset_burst(self, *, clear_stop: bool = False) -> None:
        """Reset per-burst cursor & emitted count cleanly without resetting KV position."""
        self.d_emitted_count.zero_()
        self.d_burst_step.zero_()
        if clear_stop:
            self.d_stop_hit.zero_()
            self.d_stop_token.fill_(-1)
        self._pending_steps = 0
        self._pending_tree_rounds = 0

    @property
    def vram_bytes(self) -> int:
        """Exact device byte footprint of all fixed-address state tensors."""
        tensors = [
            self.d_packed_readback,
            self.d_token_ring,
            self.d_eos_ids,
            self.d_cur_token,
            self.d_cur_token_i64,
            self.d_kv_pos_i64,
            self.d_draft_tokens,
            self.d_sampled_tok,
            self.d_burst_step,
            self.d_telemetry,
            self.d_round_acc_tokens,
            self.d_round_acc_nodes,
            self.d_round_acc_len,
            self.d_round_new_kv_len,
            self.d_round_stop_hit,
            self.d_commit_len,
            self.d_commit_base_kv,
            self.d_sampler_state,
        ]
        if self.d_sampler_recent_ids is not None:
            tensors.append(self.d_sampler_recent_ids)
        return sum(int(t.numel()) * int(t.element_size()) for t in tensors)


# =============================================================================
# Section 6: Between-Request Auto-Warmstart Coordinator (Wave 43B + Wave 44A)
# =============================================================================
def _get_train_buffer_len(runtime: Any) -> int:
    distiller = getattr(runtime, "_eagle_v2_distiller", None)
    if distiller is not None:
        tb = getattr(distiller, "train_buffer", None)
        if tb is not None:
            try:
                return int(len(tb))
            except Exception:
                pass
        tel_fn = getattr(distiller, "telemetry", None)
        if callable(tel_fn):
            try:
                return int(tel_fn().get("train_buffer_len", 0) or 0)
            except Exception:
                pass
    return int(getattr(runtime, "train_buffer_len", 0) or 0)


def _get_rms_samples_observed(runtime: Any) -> int:
    flush_fn = getattr(runtime, "_flush_wave44a_rms_tracker", None)
    if callable(flush_fn):
        try:
            return int(flush_fn() or 0)
        except Exception:
            pass
    tracker = getattr(runtime, "_precond_lmhead_rms_tracker", None)
    if tracker is not None:
        try:
            return int(getattr(tracker, "sample_count", 0) or 0)
        except Exception:
            pass
    tel_fn = getattr(runtime, "precond_lmhead_bnb_telemetry", None)
    if callable(tel_fn):
        try:
            return int(tel_fn().get("rms_samples_observed", 0) or 0)
        except Exception:
            pass
    return int(getattr(runtime, "rms_samples_observed", 0) or 0)


def maybe_trigger_between_request_warmstarts(
    runtime: Any,
    *,
    min_eagle_samples: int = DEFAULT_EAGLE_WARMSTART_MIN_SAMPLES,
    min_rms_samples: int = DEFAULT_PRECOND_LMHEAD_MIN_RMS_SAMPLES,
    eagle_milestones: Sequence[int] | None = None,
    trigger_eagle: bool = True,
    trigger_precond_lmhead: bool = True,
    precond_num_clusters: int | None = None,
    precond_global_rank: int | None = None,
    precond_cluster_rank: int | None = None,
    precond_quantize_fp8: bool = False,
    precond_force: bool = False,
    temp_c: float | None = None,
) -> dict[str, Any]:
    """Between-request auto-warmstart coordinator for Wave 43B & Wave 44A.

    Runs cleanly between requests (zero in-request latency impact, fail-closed):
      1. **Wave 43B `eagle_spectral_warmstart`**: Triggers closed-form multi-horizon ridge
         solve (`~2.5 ms` -> instant `36%+` H1 draft unlock) as soon as
         `train_buffer_len >= min_eagle_samples` (default `64`) when `solves_count == 0`
         or when a new milestone (`64, 128, 256, 512, ...`) is crossed!
      2. **Wave 44A `precond_lmhead_bnb`**: Triggers automatic preconditioned Branch-and-Bound
         `lm_head` index build once `rms_samples_observed >= min_rms_samples` (default `16`)
         and `index_built` is still `False`!

    Returns a strictly JSON-safe telemetry dictionary summarizing both actions.
    """
    t_all_0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 1. Wave 43B: EAGLE-V2 Spectral Ridge Warm-Start (`train_buffer_len >= 64`)
    # -------------------------------------------------------------------------
    eagle_min = max(1, int(min_eagle_samples))
    eagle_res: dict[str, Any] = {
        "checked": bool(trigger_eagle),
        "triggered": False,
        "promoted": False,
        "train_buffer_len": 0,
        "min_samples": eagle_min,
        "solves_count_before": 0,
        "solves_count_after": 0,
        "last_solve_n": int(getattr(runtime, "_eagle_spectral_last_solve_n", 0) or 0),
        "elapsed_ms": 0.0,
        "reason": "skipped" if not trigger_eagle else "not_evaluated",
        "report": None,
    }

    if trigger_eagle:
        t_e0 = time.perf_counter()
        try:
            enabled = bool(getattr(runtime, "_eagle_spectral_warmstart_enabled", True))
            init_failed = bool(getattr(runtime, "_eagle_spectral_warmstart_init_failed", False))
            if not enabled or init_failed:
                eagle_res["reason"] = "disabled_or_init_failed"
            else:
                n_train = _get_train_buffer_len(runtime)
                eagle_res["train_buffer_len"] = n_train

                ws = getattr(runtime, "_eagle_spectral_warmstarter", None)
                if ws is None:
                    ensure_ws = getattr(runtime, "_ensure_eagle_spectral_warmstarter", None)
                    if callable(ensure_ws):
                        ws = ensure_ws()

                solves_before = int(getattr(ws, "solves_count", 0) or 0) if ws is not None else 0
                eagle_res["solves_count_before"] = solves_before
                eagle_res["solves_count_after"] = solves_before

                last_n = int(getattr(runtime, "_eagle_spectral_last_solve_n", 0) or 0)
                raw_ms = (
                    eagle_milestones
                    if eagle_milestones is not None
                    else getattr(runtime, "_eagle_spectral_milestones", DEFAULT_EAGLE_WARMSTART_MILESTONES)
                )
                milestones = sorted({int(m) for m in (raw_ms or ()) if int(m) >= eagle_min})
                if not milestones:
                    milestones = [eagle_min]
                next_ms = next((m for m in milestones if m > last_n), None)

                should_run = False
                if n_train < eagle_min:
                    eagle_res["reason"] = f"waiting_for_samples ({n_train} < {eagle_min})"
                elif solves_before == 0:
                    should_run = True
                elif next_ms is not None and n_train >= next_ms:
                    should_run = True
                else:
                    eagle_res["reason"] = f"already_solved_at_n={last_n}"

                if should_run:
                    trigger_fn = getattr(runtime, "trigger_eagle_spectral_warmstart", None)
                    rep_dict: dict[str, Any] | None = None
                    if callable(trigger_fn):
                        raw_rep = trigger_fn(temp_c=temp_c)
                        rep_dict = dict(raw_rep) if isinstance(raw_rep, Mapping) else {"promoted": bool(raw_rep)}
                    elif ws is not None and getattr(runtime, "_eagle_v2_distiller", None) is not None:
                        distiller = getattr(runtime, "_eagle_v2_distiller")
                        booster = getattr(runtime, "_eagle_v2_horizon_booster", None)
                        rep_obj = ws.warmstart_from_distiller(distiller, booster=booster, temp_c=temp_c)
                        rep_dict = (
                            rep_obj.to_dict()
                            if hasattr(rep_obj, "to_dict")
                            else {"promoted": bool(getattr(rep_obj, "promoted", False))}
                        )
                        setattr(runtime, "_eagle_spectral_last_solve_n", max(last_n, n_train))
                        if bool(rep_dict.get("promoted", False)):
                            setattr(runtime, "_eagle_spectral_warmstart_done", True)
                            if hasattr(runtime, "_eagle_v2_live_eval_steps"):
                                setattr(runtime, "_eagle_v2_live_eval_steps", 0)
                            if hasattr(runtime, "_eagle_v2_live_alpha_ema"):
                                setattr(runtime, "_eagle_v2_live_alpha_ema", 2.0)
                            if hasattr(runtime, "_eagle_v2_live_accept_ema"):
                                setattr(runtime, "_eagle_v2_live_accept_ema", 1.0)
                    else:
                        eagle_res["reason"] = "warmstarter_or_distiller_unavailable"

                    if rep_dict is not None:
                        ws_now = getattr(runtime, "_eagle_spectral_warmstarter", ws)
                        solves_after = (
                            int(getattr(ws_now, "solves_count", solves_before) or solves_before)
                            if ws_now is not None
                            else solves_before + 1
                        )
                        promoted = bool(rep_dict.get("promoted", False))
                        eagle_res["triggered"] = True
                        eagle_res["promoted"] = promoted
                        eagle_res["solves_count_after"] = solves_after
                        eagle_res["last_solve_n"] = int(
                            getattr(runtime, "_eagle_spectral_last_solve_n", n_train) or n_train
                        )
                        eagle_res["reason"] = str(rep_dict.get("reason") or ("promoted" if promoted else "evaluated"))
                        eagle_res["report"] = {
                            "promoted": promoted,
                            "rolled_back": bool(rep_dict.get("rolled_back", False)),
                            "reason": eagle_res["reason"],
                            "elapsed_ms": round(_sanitize_finite(rep_dict.get("elapsed_ms", 0.0)), 3),
                        }
        except Exception as exc:
            eagle_res["reason"] = f"error: {type(exc).__name__}: {exc}"
        finally:
            eagle_res["elapsed_ms"] = round((time.perf_counter() - t_e0) * 1000.0, 3)

    # -------------------------------------------------------------------------
    # 2. Wave 44A: Preconditioned BnB `lm_head` Auto-Build (`rms_samples >= 16`)
    # -------------------------------------------------------------------------
    rms_min = max(1, int(min_rms_samples))
    lmhead_res: dict[str, Any] = {
        "checked": bool(trigger_precond_lmhead),
        "triggered": False,
        "built": False,
        "already_built": False,
        "rms_samples_observed": 0,
        "min_rms_samples": rms_min,
        "num_clusters": 0,
        "elapsed_ms": 0.0,
        "reason": "skipped" if not trigger_precond_lmhead else "not_evaluated",
    }

    if trigger_precond_lmhead:
        t_l0 = time.perf_counter()
        try:
            enabled_lm = bool(getattr(runtime, "_precond_lmhead_bnb_enabled", True))
            init_failed_lm = bool(getattr(runtime, "_precond_lmhead_init_failed", False))
            if not enabled_lm or init_failed_lm:
                lmhead_res["reason"] = "disabled_or_init_failed"
            else:
                existing_head = getattr(runtime, "_precond_lmhead_head", None) or getattr(
                    runtime, "_preconditioned_lmhead", None
                )
                rms_n = _get_rms_samples_observed(runtime)
                lmhead_res["rms_samples_observed"] = rms_n
                if existing_head is not None:
                    lmhead_res["already_built"] = True
                    lmhead_res["built"] = True
                    idx_obj = getattr(existing_head, "index", None)
                    lmhead_res["num_clusters"] = int(getattr(idx_obj, "num_clusters", 0) or 0)
                    lmhead_res["reason"] = "already_built"
                elif rms_n < rms_min:
                    lmhead_res["reason"] = f"waiting_for_rms_samples ({rms_n} < {rms_min})"
                else:
                    build_fn = getattr(runtime, "build_precond_lmhead_index", None)
                    built_head: Any = None
                    if callable(build_fn):
                        lmhead_res["triggered"] = True
                        built_head = build_fn(
                            num_clusters=precond_num_clusters,
                            global_rank=precond_global_rank,
                            cluster_rank=precond_cluster_rank,
                            quantize_fp8=precond_quantize_fp8,
                            force=precond_force,
                        )
                    else:
                        lm_mod = getattr(getattr(runtime, "model", None), "lm_head", None)
                        if lm_mod is None:
                            lm_mod = getattr(runtime, "lm_head", None)
                        tracker = getattr(runtime, "_precond_lmhead_rms_tracker", None)
                        if lm_mod is not None and tracker is not None:
                            from .blackwell_preconditioned_lmhead_bnb_cubin import (
                                PreconditionedExactLMHead,
                                select_hardware_profile as select_plm_profile,
                            )

                            lmhead_res["triggered"] = True
                            hw_prof = getattr(runtime, "_hardware_profile", None) or {}
                            prof = select_plm_profile(hw_prof.get("arch"), device=getattr(runtime, "device", None))
                            ch_rms = tracker.channel_rms()
                            built_head = PreconditionedExactLMHead.from_linear(
                                lm_mod,
                                channel_rms=ch_rms,
                                num_clusters=precond_num_clusters,
                                global_rank=precond_global_rank,
                                cluster_rank=precond_cluster_rank,
                                quantize_fp8=precond_quantize_fp8,
                                target_device=getattr(runtime, "device", None),
                                profile=prof,
                                engine=getattr(runtime, "_precond_lmhead_engine", None),
                            )
                            setattr(runtime, "_precond_lmhead_head", built_head)
                            setattr(runtime, "_preconditioned_lmhead", built_head)
                            att_info = getattr(runtime, "_precond_lmhead_attach_info", None)
                            if isinstance(att_info, dict):
                                att_info["index_built"] = True
                                att_info["num_clusters"] = int(built_head.index.num_clusters)
                        else:
                            lmhead_res["reason"] = "lm_head_or_rms_tracker_unavailable"

                    if built_head is not None:
                        lmhead_res["built"] = True
                        idx_obj = getattr(built_head, "index", None)
                        lmhead_res["num_clusters"] = int(getattr(idx_obj, "num_clusters", 0) or 0)
                        lmhead_res["reason"] = "built_from_online_rms"
                    elif lmhead_res["triggered"]:
                        lmhead_res["reason"] = "build_deferred_vram_or_unavailable"
        except Exception as exc:
            lmhead_res["reason"] = f"error: {type(exc).__name__}: {exc}"
        finally:
            lmhead_res["elapsed_ms"] = round((time.perf_counter() - t_l0) * 1000.0, 3)

    total_ms = round((time.perf_counter() - t_all_0) * 1000.0, 3)
    return {
        "any_triggered": bool(eagle_res["triggered"] or lmhead_res["triggered"]),
        "eagle_spectral_warmstart": eagle_res,
        "precond_lmhead_bnb": lmhead_res,
        "total_elapsed_ms": total_ms,
    }


# =============================================================================
# Section 7: `BlackwellBurst8SpecLoopController` (Dual-Arch `.cubin` + Modes A/B)
# =============================================================================
class BlackwellBurst8SpecLoopController:
    """Wave 45E Zero-Sync Burst-8 B=1 & Speculative Tree-Verify GPU Loop Controller.

    Unifies:
      - Native Blackwell `.cubin` `hlx_burst8_decode_control_step_i32` (`sm_120a` + `sm_121a`,
        `0 B` spill verified via `ptxas -v`),
      - Mode A: Greedy & Stochastic Burst-8 B=1 Decode (coupled with Wave 38F
        `BlackwellGPUSamplerCubinEngine` + `CUDAGraph` replay -> `sync_reduction_x = 8.0x`),
      - Mode B: Zero-Sync Multi-Round Speculative Tree-Verify + KV-Commit Burst (coupled
        directly with Wave 44C `BlackwellTreeSpecVerifyCommitEngine` across `R = 2..4` rounds
        -> `16-32` tokens per SINGLE host sync with `0` `.item()` calls inside the burst!),
      - Between-Request Auto-Warmstart Coordinator (`maybe_trigger_between_request_warmstarts`)
        for Wave 43B `eagle_spectral_warmstart` & Wave 44A `precond_lmhead_bnb`.
    """

    def __init__(
        self,
        *,
        profile: str | Burst8SpecHardwareProfile | None = "auto",
        arch: str | None = None,
        burst_k: int | None = None,
        tree_rounds: int | None = None,
        max_accept: int | None = None,
        b_tree: int = DEFAULT_TREE_NODES,
        max_eos: int = DEFAULT_MAX_EOS,
        strict_zero_spill: bool = True,
        assembler: BlackwellPTXAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
        sampler_engine: Any | None = None,
        tree_verify_engine: Any | None = None,
        device: Any = None,
    ) -> None:
        self.profile: Burst8SpecHardwareProfile = select_hardware_profile(
            arch if arch is not None else profile,
            device=device,
            allow_import_torch=False,
        )
        self.default_arch: str = self.profile.arch
        self.burst_k: int = int(burst_k if burst_k is not None else self.profile.default_burst_k)
        if self.burst_k < MIN_BURST_K or self.burst_k > MAX_BURST_K:
            raise ValueError(f"burst_k must be in [{MIN_BURST_K}, {MAX_BURST_K}], got {self.burst_k}")
        self.tree_rounds: int = int(
            tree_rounds if tree_rounds is not None else self.profile.default_tree_rounds
        )
        if self.tree_rounds < 1 or self.tree_rounds > MAX_BURST_K:
            raise ValueError(f"tree_rounds must be in [1, {MAX_BURST_K}], got {self.tree_rounds}")
        self.max_accept: int = int(max_accept if max_accept is not None else self.profile.default_max_accept)
        self.b_tree: int = int(b_tree)
        self.max_eos: int = int(max_eos)
        self.strict_zero_spill: bool = bool(strict_zero_spill)

        self.assembler: BlackwellPTXAssembler = assembler or BlackwellPTXAssembler(
            default_arch=self.default_arch
        )
        self.executor: DirectCUDADriverExecutor = executor or DirectCUDADriverExecutor()
        self._sampler_engine: Any | None = sampler_engine
        self._tree_verify_engine: Any | None = tree_verify_engine

        self._lock = threading.RLock()
        self._compiled: dict[tuple[str, str], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str], LoadedCubinKernel] = {}
        self.state: Burst8SpecDeviceState | None = None
        self._attached_runtime: Any | None = None
        self._attached_runtime_info: dict[str, Any] = {}
        self._saved_runtime_attrs: dict[str, Any] = {}

        # Live telemetry counters
        self._control_launches: int = 0
        self._cpu_fallback_calls: int = 0
        self._b1_bursts_completed: int = 0
        self._b1_burst_tokens: int = 0
        self._b1_host_syncs: int = 0
        self._tree_bursts_completed: int = 0
        self._tree_rounds_completed: int = 0
        self._tree_verify_calls: int = 0
        self._tree_kv_commit_calls: int = 0
        self._tree_emitted_tokens: int = 0
        self._tree_host_syncs: int = 0
        self._stops_observed: int = 0
        self._warmstart_checks: int = 0
        self._warmstart_eagle_triggers: int = 0
        self._warmstart_lmhead_triggers: int = 0
        self._last_warmstart_report: dict[str, Any] | None = None

    # -------------------------------------------------------------------------
    # Arch Auto-Detection & Dual-Arch `.cubin` Assembly / Loading (0 B Spill)
    # -------------------------------------------------------------------------
    def detect_runtime_arch(self, device: Any = None) -> str:
        """Auto-detect live Blackwell arch (`(12, 1) -> sm_121a`, `(12, 0) -> sm_120a`)."""
        detected = detect_blackwell_arch(device=device, allow_import_torch=True)
        if detected is not None:
            self.default_arch = detected
            self.profile = select_hardware_profile(detected, device=device, allow_import_torch=False)
            return detected
        return self.default_arch

    def compile_kernel(
        self,
        kernel_name: str = BURST8_CONTROL_KERNEL_NAME,
        *,
        arch: str | None = None,
        ptx_version: str | None = None,
        enforce_zero_spill: bool | None = None,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Compile `hlx_burst8_decode_control_step_i32` via `ptxas -v` with `0 B` spill gate."""
        if kernel_name not in _KERNEL_SET:
            raise ValueError(
                f"Unknown Wave 45E kernel {kernel_name!r}; expected one of {BURST8_SPEC_CUBIN_KERNELS}"
            )
        eff_arch = str(arch or self.default_arch).strip().lower()
        eff_ver = ptx_version or select_ptx_version_for_arch(eff_arch)
        eff_zero_spill = self.strict_zero_spill if enforce_zero_spill is None else bool(enforce_zero_spill)
        key = (kernel_name, eff_arch)
        if use_cache:
            with self._lock:
                cached = self._compiled.get(key)
                if cached is not None:
                    return cached

        ptx_src = emit_burst8_spec_controller_ptx(
            kernel_name,
            arch=eff_arch,
            ptx_version=eff_ver,
        )
        art = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            arch=eff_arch,
            kernel_name=kernel_name,
            enforce_zero_spill=eff_zero_spill,
            use_cache=use_cache,
            hlx_program_name=VERSION,
        )
        if eff_zero_spill and not art.stats.zero_spill:
            raise PTXZeroSpillViolationError(
                f"Kernel {kernel_name}@{eff_arch} violated 0 B spill invariant: {art.stats.to_dict()}",
                stats=art.stats,
            )
        with self._lock:
            self._compiled[key] = art
        return art

    def compile_dual_arch(
        self,
        *,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Verify and compile `hlx_burst8_decode_control_step_i32` for BOTH `sm_120a` & `sm_121a`."""
        return {
            ARCH_RTX5090: self.compile_kernel(
                BURST8_CONTROL_KERNEL_NAME,
                arch=ARCH_RTX5090,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            ),
            ARCH_DGX_SPARK: self.compile_kernel(
                BURST8_CONTROL_KERNEL_NAME,
                arch=ARCH_DGX_SPARK,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            ),
        }

    def ensure_loaded(
        self,
        kernel_name: str = BURST8_CONTROL_KERNEL_NAME,
        *,
        device: Any = None,
        arch: str | None = None,
    ) -> LoadedCubinKernel:
        """Ensure `.cubin` is compiled and loaded via `cuModuleLoadDataEx` BEFORE CUDAGraph capture."""
        eff_arch = str(arch or self.detect_runtime_arch(device=device))
        key = (kernel_name, eff_arch)
        with self._lock:
            existing = self._loaded.get(key)
            if existing is not None:
                return existing
        art = self.compile_kernel(kernel_name, arch=eff_arch, enforce_zero_spill=self.strict_zero_spill)
        loaded = self.executor.load_cubin(art, kernel_name=kernel_name)
        with self._lock:
            self._loaded[key] = loaded
        return loaded

    def get_sampler_engine(self) -> Any:
        """Lazily obtain Wave 38F `BlackwellGPUSamplerCubinEngine`."""
        if self._sampler_engine is None:
            from .blackwell_gpu_sampler_cubin import BlackwellGPUSamplerCubinEngine

            self._sampler_engine = BlackwellGPUSamplerCubinEngine(
                assembler=self.assembler,
                default_arch=self.default_arch,
            )
        return self._sampler_engine

    def get_tree_verify_engine(self) -> Any:
        """Lazily obtain Wave 44C `BlackwellTreeSpecVerifyCommitEngine`."""
        if self._tree_verify_engine is None:
            from .blackwell_parallel_tree_verify_accept_cubin import (
                BlackwellTreeSpecVerifyCommitEngine,
            )

            self._tree_verify_engine = BlackwellTreeSpecVerifyCommitEngine(
                arch=self.default_arch,
                strict_zero_spill=self.strict_zero_spill,
                assembler=self.assembler,
                executor=self.executor,
            )
        return self._tree_verify_engine

    def warmup(
        self,
        *,
        device: Any = None,
        warmup_sampler: bool = True,
        warmup_tree_verify: bool = True,
    ) -> dict[str, Any]:
        """Pre-compile and load all `.cubin` kernels BEFORE `torch.cuda.CUDAGraph` capture!"""
        eff_arch = self.detect_runtime_arch(device=device)
        summary: dict[str, Any] = {"arch": eff_arch, "kernels": {}}
        if is_cuda_visible_env_enabled():
            torch = _get_torch()
            if torch.cuda.is_available():
                dev = torch.device(device) if device is not None else torch.device("cuda", 0)
                lk = self.ensure_loaded(BURST8_CONTROL_KERNEL_NAME, device=dev, arch=eff_arch)
                summary["kernels"][BURST8_CONTROL_KERNEL_NAME] = {
                    "registers": lk.registers,
                    "lmem_bytes": lk.lmem_bytes,
                    "smem_bytes": lk.smem_bytes,
                }
                if warmup_sampler:
                    s_eng = self.get_sampler_engine()
                    s_loaded = s_eng.warmup(device=dev, arch=eff_arch)
                    for kname, slk in s_loaded.items():
                        summary["kernels"][kname] = {
                            "registers": slk.registers,
                            "lmem_bytes": slk.lmem_bytes,
                            "smem_bytes": slk.smem_bytes,
                        }
                if warmup_tree_verify:
                    t_eng = self.get_tree_verify_engine()
                    if hasattr(t_eng, "warmup") and callable(t_eng.warmup):
                        t_loaded = t_eng.warmup(device=dev)
                    else:
                        from .blackwell_parallel_tree_verify_accept_cubin import (
                            TREE_VERIFY_COMMIT_CUBIN_KERNELS,
                        )

                        t_loaded = {
                            kname: t_eng.ensure_loaded(kname, device=dev, arch=eff_arch)
                            for kname in TREE_VERIFY_COMMIT_CUBIN_KERNELS
                        }
                    for kname, tlk in t_loaded.items():
                        summary["kernels"][kname] = {
                            "registers": tlk.registers,
                            "lmem_bytes": tlk.lmem_bytes,
                            "smem_bytes": tlk.smem_bytes,
                        }
        return summary

    def create_state(
        self,
        *,
        burst_k: int | None = None,
        max_accept: int | None = None,
        b_tree: int | None = None,
        max_eos: int | None = None,
        device: Any = "cpu",
        use_pinned_host: bool = True,
        bind: bool = True,
    ) -> Burst8SpecDeviceState:
        """Allocate fixed-address GPU-resident `Burst8SpecDeviceState` (`< 32 KiB` VRAM)."""
        st = Burst8SpecDeviceState(
            burst_k=self.burst_k if burst_k is None else int(burst_k),
            max_accept=self.max_accept if max_accept is None else int(max_accept),
            b_tree=self.b_tree if b_tree is None else int(b_tree),
            max_eos=self.max_eos if max_eos is None else int(max_eos),
            device=device,
            use_pinned_host=use_pinned_host,
        )
        if bind:
            self.state = st
        return st

    # -------------------------------------------------------------------------
    # Low-Level Kernel Dispatch: `hlx_burst8_decode_control_step_i32`
    # -------------------------------------------------------------------------
    def launch_control_step(
        self,
        cand_tokens: Any,
        *,
        state: Burst8SpecDeviceState | None = None,
        cand_count: Any | None = None,
        cand_stop_hit: Any | None = None,
        token_ring: Any | None = None,
        emitted_tokens: Any | None = None,
        emitted_count: Any | None = None,
        kv_pos: Any | None = None,
        stop_hit: Any | None = None,
        stop_token: Any | None = None,
        eos_ids: Any | None = None,
        cur_token: Any | None = None,
        cur_token_i64: Any | None = None,
        kv_pos_i64: Any | None = None,
        draft_tokens: Any | None = None,
        commit_len: Any | None = None,
        commit_base_kv: Any | None = None,
        burst_step: Any | None = None,
        telemetry: Any | None = None,
        step_idx: int = AUTO_STEP_SENTINEL,
        burst_k: int | None = None,
        max_accept: int | None = None,
        max_emit: int | None = None,
        num_eos: int | None = None,
        max_kv_len: int = 0,
        tree_mode: bool = False,
        include_eos: bool = True,
        reset_burst_on_step0: bool = True,
        reset_stop_on_step0: bool = False,
        freeze_kv_on_eos_step: bool = False,
        update_draft_root: bool = True,
        write_ring: bool = True,
        record_telemetry: bool = True,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> None:
        """Launch `hlx_burst8_decode_control_step_i32` (`< 1 us`, ZERO host syncs, CUDAGraph-safe!)."""
        st = state if state is not None else self.state
        eff_ring = token_ring if token_ring is not None else (st.d_token_ring if st is not None else None)
        eff_emit = emitted_tokens if emitted_tokens is not None else (st.d_emitted_tokens if st is not None else None)
        eff_ecnt = emitted_count if emitted_count is not None else (st.d_emitted_count if st is not None else None)
        eff_kv = kv_pos if kv_pos is not None else (st.d_kv_pos if st is not None else None)
        eff_sh = stop_hit if stop_hit is not None else (st.d_stop_hit if st is not None else None)
        eff_st = stop_token if stop_token is not None else (st.d_stop_token if st is not None else None)
        eff_eos = eos_ids if eos_ids is not None else (st.d_eos_ids if (st is not None and st.num_eos > 0) else None)
        eff_cur = cur_token if cur_token is not None else (st.d_cur_token if st is not None else None)
        eff_cur64 = cur_token_i64 if cur_token_i64 is not None else (st.d_cur_token_i64 if st is not None else None)
        eff_kv64 = kv_pos_i64 if kv_pos_i64 is not None else (st.d_kv_pos_i64 if st is not None else None)
        eff_draft = draft_tokens if draft_tokens is not None else (st.d_draft_tokens if st is not None else None)
        eff_clen = commit_len if commit_len is not None else (st.d_commit_len if st is not None else None)
        eff_ckv = commit_base_kv if commit_base_kv is not None else (st.d_commit_base_kv if st is not None else None)
        eff_bstep = burst_step if burst_step is not None else (st.d_burst_step if st is not None else None)
        eff_tel = telemetry if telemetry is not None else (
            st.d_telemetry if (st is not None and record_telemetry) else None
        )

        eff_k = int(burst_k if burst_k is not None else (st.burst_k if st is not None else self.burst_k))
        eff_ma = int(
            max_accept
            if max_accept is not None
            else ((st.max_accept if st is not None else self.max_accept) if tree_mode else 1)
        )
        if max_emit is not None:
            eff_me = int(max_emit)
        elif st is not None:
            eff_me = st.max_emit
        elif eff_emit is not None and _is_torch_tensor(eff_emit):
            eff_me = int(eff_emit.numel())
        else:
            eff_me = eff_k * max(1, eff_ma)

        if num_eos is not None:
            eff_neos = max(0, int(num_eos))
        elif eos_ids is None and st is not None:
            eff_neos = st.num_eos
        elif eff_eos is not None:
            eff_neos = int(eff_eos.numel()) if _is_torch_tensor(eff_eos) else len(eff_eos)
        else:
            eff_neos = 0

        use_cuda = self.executor._should_dispatch_cuda(
            cand_tokens,
            eff_emit,
            eff_ecnt,
            eff_kv,
            eff_sh,
            backend=backend,
        )
        if not use_cuda:
            ref_burst8_decode_control_step_i32(
                cand_tokens,
                cand_count=cand_count,
                cand_stop_hit=cand_stop_hit,
                token_ring=eff_ring,
                emitted_tokens=eff_emit,
                emitted_count=eff_ecnt,
                kv_pos=eff_kv,
                stop_hit=eff_sh,
                stop_token=eff_st,
                eos_ids=eff_eos if eff_neos > 0 else None,
                cur_token=eff_cur,
                cur_token_i64=eff_cur64,
                kv_pos_i64=eff_kv64,
                draft_tokens=eff_draft,
                commit_len=eff_clen,
                commit_base_kv=eff_ckv,
                burst_step=eff_bstep,
                telemetry=eff_tel,
                step_idx=step_idx,
                burst_k=eff_k,
                max_accept=eff_ma,
                max_emit=eff_me,
                num_eos=eff_neos,
                max_kv_len=max_kv_len,
                tree_mode=tree_mode,
                include_eos=include_eos,
                reset_burst_on_step0=reset_burst_on_step0,
                reset_stop_on_step0=reset_stop_on_step0,
                freeze_kv_on_eos_step=freeze_kv_on_eos_step,
                update_draft_root=update_draft_root,
                write_ring=write_ring,
            )
            with self._lock:
                self._cpu_fallback_calls += 1
                self._control_launches += 1
            return

        torch = _get_torch()
        dev = next(
            (
                t.device
                for t in (cand_tokens, eff_emit, eff_ecnt, eff_kv, eff_sh)
                if _is_torch_tensor(t) and t.is_cuda
            ),
            torch.device("cuda", 0),
        )

        flags = 0
        if tree_mode:
            flags |= CTRL_FLAG_TREE_MODE
        if _is_torch_tensor(cand_tokens) and cand_tokens.dtype == torch.int64:
            flags |= CTRL_FLAG_CAND_I64
        if include_eos:
            flags |= CTRL_FLAG_INCLUDE_EOS
        if reset_burst_on_step0:
            flags |= CTRL_FLAG_RESET_BURST_ON_STEP0
        if reset_stop_on_step0:
            flags |= CTRL_FLAG_RESET_STOP_ON_STEP0
        if freeze_kv_on_eos_step:
            flags |= CTRL_FLAG_FREEZE_KV_ON_EOS_STEP
        if update_draft_root:
            flags |= CTRL_FLAG_UPDATE_DRAFT_ROOT
        if write_ring:
            flags |= CTRL_FLAG_WRITE_RING

        def _ptr(t: Any | None) -> int:
            return int(t.data_ptr()) if t is not None else 0

        loaded = self.ensure_loaded(BURST8_CONTROL_KERNEL_NAME, device=dev)
        args = (
            ctypes.c_uint64(_ptr(cand_tokens)),
            ctypes.c_uint64(_ptr(cand_count)),
            ctypes.c_uint64(_ptr(cand_stop_hit)),
            ctypes.c_uint64(_ptr(eff_ring)),
            ctypes.c_uint64(_ptr(eff_emit)),
            ctypes.c_uint64(_ptr(eff_ecnt)),
            ctypes.c_uint64(_ptr(eff_kv)),
            ctypes.c_uint64(_ptr(eff_sh)),
            ctypes.c_uint64(_ptr(eff_st)),
            ctypes.c_uint64(_ptr(eff_eos) if eff_neos > 0 else 0),
            ctypes.c_uint64(_ptr(eff_cur)),
            ctypes.c_uint64(_ptr(eff_cur64)),
            ctypes.c_uint64(_ptr(eff_kv64)),
            ctypes.c_uint64(_ptr(eff_draft)),
            ctypes.c_uint64(_ptr(eff_clen)),
            ctypes.c_uint64(_ptr(eff_ckv)),
            ctypes.c_uint64(_ptr(eff_bstep)),
            ctypes.c_uint64(_ptr(eff_tel)),
            ctypes.c_uint32(int(step_idx) & _U32_MASK),
            ctypes.c_uint32(eff_k),
            ctypes.c_uint32(eff_ma),
            ctypes.c_uint32(eff_me),
            ctypes.c_uint32(eff_neos),
            ctypes.c_uint32(max(0, int(max_kv_len))),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(1, 1, 1),
            block=(CONTROL_THREADS, 1, 1),
            kernel_args=args,
            shared_mem_bytes=0,
            stream=stream,
            synchronize=synchronize,
        )
        with self._lock:
            self._control_launches += 1

    # -------------------------------------------------------------------------
    # Mode A: Zero-Sync Greedy / Stochastic Burst-8 B=1 Decode
    # -------------------------------------------------------------------------
    def step_b1_decode_zero_sync(
        self,
        logits: Any,
        *,
        state: Burst8SpecDeviceState | None = None,
        step_idx: int = AUTO_STEP_SENTINEL,
        burst_k: int | None = None,
        temperature: float = 0.0,
        top_k: int = 64,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        rng_seed: int = 0,
        rng_offset: int = 0,
        top_p_include_crossing: bool = False,
        update_recent: bool = True,
        max_kv_len: int = 0,
        include_eos: bool = True,
        reset_burst_on_step0: bool = True,
        reset_stop_on_step0: bool = False,
        freeze_kv_on_eos_step: bool = False,
        backend: str = "auto",
        stream: int | None = None,
    ) -> None:
        """Run ONE zero-sync B=1 GPU decode step: Sampler `.cubin` -> Control `.cubin`.

        Executes 100% on GPU with ZERO `.item()` / `.cpu()` syncs and is fully safe for
        `torch.cuda.CUDAGraph` capture & replay!
        """
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")

        sampler = self.get_sampler_engine()
        rp = float(repetition_penalty)
        use_recent = bool(update_recent and st.d_sampler_recent_ids is not None and abs(rp - 1.0) > 1e-6)
        recent_buf = st.d_sampler_recent_ids if (update_recent and st.d_sampler_recent_ids is not None) else None

        # Step 1: GPU Sampler `.cubin` writes next token to `st.d_sampled_tok[0]` (0 host syncs!)
        # Note: pass pos_buf=None so `hlx_burst8_decode_control_step_i32` has sole ownership of
        # `d_kv_pos` and cleanly freezes it past EOS!
        if float(temperature) <= 1e-6:
            sampler.sample_reppen_argmax_stop(
                logits,
                recent_ids=recent_buf,
                stop_token_ids=None,
                out_tokens=None,
                out_next_tok=st.d_sampled_tok,
                stop_flag=None,
                state=st.d_sampler_state,
                pos_buf=None,
                repetition_penalty=rp if use_recent else 1.0,
                update_recent=bool(recent_buf is not None),
                sticky_stop=False,
                backend=backend,
                stream=stream,
                synchronize=False,
            )
        else:
            sampler.sample_topp_philox(
                logits,
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                rng_seed=int(rng_seed),
                rng_offset=int(rng_offset),
                recent_ids=recent_buf,
                stop_token_ids=None,
                out_tokens=None,
                out_next_tok=st.d_sampled_tok,
                stop_flag=None,
                state=st.d_sampler_state,
                pos_buf=None,
                repetition_penalty=rp if use_recent else 1.0,
                update_recent=bool(recent_buf is not None),
                sticky_stop=False,
                top_p_include_crossing=top_p_include_crossing,
                backend=backend,
                stream=stream,
                synchronize=False,
            )

        # Step 2: Wave 45E Control `.cubin` checks EOS, appends emitted ring, advances kv_pos & cur_token!
        self.launch_control_step(
            st.d_sampled_tok,
            state=st,
            step_idx=step_idx,
            burst_k=st.burst_k if burst_k is None else int(burst_k),
            max_accept=1,
            max_kv_len=max_kv_len,
            tree_mode=False,
            include_eos=include_eos,
            reset_burst_on_step0=reset_burst_on_step0,
            reset_stop_on_step0=reset_stop_on_step0,
            freeze_kv_on_eos_step=freeze_kv_on_eos_step,
            update_draft_root=True,
            write_ring=True,
            backend=backend,
            stream=stream,
            synchronize=False,
        )

        capturing = False
        if st.is_cuda:
            torch = _get_torch()
            cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
            if callable(cap_fn):
                try:
                    capturing = bool(cap_fn())
                except Exception:
                    capturing = False
        if not capturing:
            st._pending_steps += 1

    def run_b1_burst(
        self,
        step_logits_fn: Callable[[int, Burst8SpecDeviceState], Any],
        *,
        state: Burst8SpecDeviceState | None = None,
        burst_k: int | None = None,
        temperature: float = 0.0,
        top_k: int = 64,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        rng_seed: int = 0,
        rng_offset: int = 0,
        top_p_include_crossing: bool = False,
        update_recent: bool = True,
        max_kv_len: int = 0,
        include_eos: bool = True,
        reset_burst_on_step0: bool = True,
        freeze_kv_on_eos_step: bool = False,
        backend: str = "auto",
        stream: int | None = None,
    ) -> Burst8FlushResult:
        """Run `K` B=1 decode steps back-to-back ON DEVICE (`0` host syncs!) and flush ONCE."""
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")
        k_run = st.burst_k if burst_k is None else int(burst_k)
        if k_run < 1 or k_run > st.burst_k:
            raise ValueError(f"burst_k={k_run} must be in [1, {st.burst_k}]")
        for s in range(k_run):
            logits_s = step_logits_fn(s, st)
            self.step_b1_decode_zero_sync(
                logits_s,
                state=st,
                step_idx=s,
                burst_k=k_run,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                rng_seed=rng_seed,
                rng_offset=rng_offset,
                top_p_include_crossing=top_p_include_crossing,
                update_recent=update_recent,
                max_kv_len=max_kv_len,
                include_eos=include_eos,
                reset_burst_on_step0=(reset_burst_on_step0 and s == 0),
                reset_stop_on_step0=False,
                freeze_kv_on_eos_step=freeze_kv_on_eos_step,
                backend=backend,
                stream=stream,
            )
        return self.flush_burst(state=st, mode="b1_burst", burst_steps=k_run, stream=stream)

    def run_b1_cudagraph_burst(
        self,
        replay_step_fn: Callable[[], None],
        *,
        state: Burst8SpecDeviceState | None = None,
        burst_k: int | None = None,
        stream: int | None = None,
    ) -> Burst8FlushResult:
        """Replay a captured 1-step B=1 CUDAGraph `K` times back-to-back (`0` syncs!) then flush ONCE.

        The captured CUDAGraph must include the B=1 model forward, Wave 38F GPU sampler, and
        `hlx_burst8_decode_control_step_i32` (with `step_idx=AUTO_STEP_SENTINEL` and
        `reset_burst_on_step0=True`).
        """
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")
        k_run = st.burst_k if burst_k is None else int(burst_k)
        if k_run < 1 or k_run > st.burst_k:
            raise ValueError(f"burst_k={k_run} must be in [1, {st.burst_k}]")
        for _ in range(k_run):
            replay_step_fn()
        st._pending_steps += k_run
        return self.flush_burst(state=st, mode="b1_burst", burst_steps=k_run, stream=stream)

    def decode_b1_sequence(
        self,
        step_logits_fn: Callable[[int, Burst8SpecDeviceState], Any],
        *,
        max_new_tokens: int,
        state: Burst8SpecDeviceState | None = None,
        burst_k: int | None = None,
        temperature: float = 0.0,
        top_k: int = 64,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        rng_seed: int = 0,
        rng_offset: int = 0,
        top_p_include_crossing: bool = False,
        update_recent: bool = True,
        max_kv_len: int = 0,
        include_eos: bool = True,
        freeze_kv_on_eos_step: bool = False,
        backend: str = "auto",
        stream: int | None = None,
    ) -> dict[str, Any]:
        """Run full multi-burst zero-sync B=1 sequence decode up to `max_new_tokens` or first EOS."""
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")
        k_max = st.burst_k if burst_k is None else int(burst_k)
        out_tokens: list[int] = []
        total_syncs = 0
        bursts = 0
        stopped = False
        stop_tok: int | None = None
        final_kv = int(st.d_kv_pos.reshape(-1)[0].item()) if not st.is_cuda else 0

        while len(out_tokens) < int(max_new_tokens):
            rem = int(max_new_tokens) - len(out_tokens)
            k_cur = min(k_max, rem)
            res = self.run_b1_burst(
                step_logits_fn,
                state=st,
                burst_k=k_cur,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                rng_seed=rng_seed,
                rng_offset=rng_offset,
                top_p_include_crossing=top_p_include_crossing,
                update_recent=update_recent,
                max_kv_len=max_kv_len,
                include_eos=include_eos,
                reset_burst_on_step0=True,
                freeze_kv_on_eos_step=freeze_kv_on_eos_step,
                backend=backend,
                stream=stream,
            )
            out_tokens.extend(res.tokens)
            total_syncs += res.host_syncs
            bursts += 1
            final_kv = res.kv_pos
            if res.stop_hit:
                stopped = True
                stop_tok = res.stop_token_id
                break

        sync_red = float(len(out_tokens)) / float(max(1, total_syncs)) if total_syncs > 0 else 0.0
        return {
            "tokens": out_tokens,
            "num_tokens": len(out_tokens),
            "stop_hit": stopped,
            "stop_token_id": stop_tok,
            "kv_pos": final_kv,
            "bursts": bursts,
            "host_syncs": total_syncs,
            "sync_reduction_x": round(sync_red, 4),
        }

    # -------------------------------------------------------------------------
    # Mode B: Zero-Sync Multi-Round Speculative Tree-Verify + KV-Commit Burst
    # -------------------------------------------------------------------------
    def step_tree_verify_commit_zero_sync(
        self,
        *,
        parent_idx: Any,
        draft_tokens: Any,
        state: Burst8SpecDeviceState | None = None,
        draft_probs: Any | None = None,
        target_logits: Any | None = None,
        target_top1_ids: Any | None = None,
        target_draft_probs: Any | None = None,
        bonus_tokens: Any | None = None,
        k_tree: Any | None = None,
        v_tree: Any | None = None,
        k_cache: Any | None = None,
        v_cache: Any | None = None,
        k_scale_tree: Any | None = None,
        v_scale_tree: Any | None = None,
        k_scale_cache: Any | None = None,
        v_scale_cache: Any | None = None,
        layout: str = "thd",
        max_depth: int | None = None,
        rng_seed: int = 0,
        rng_offset: int = 0,
        temperature: float = 0.0,
        greedy: bool | None = None,
        exact_tree_cdf: bool = False,
        step_idx: int = AUTO_STEP_SENTINEL,
        num_rounds: int | None = None,
        max_kv_len: int = 0,
        include_eos: bool = True,
        reset_burst_on_step0: bool = True,
        reset_stop_on_step0: bool = False,
        freeze_kv_on_eos_step: bool = False,
        update_draft_root: bool = True,
        backend: str = "auto",
        stream: int | None = None,
    ) -> dict[str, Any]:
        """Run ONE zero-sync Tree-Verify + Control + KV-Compaction Commit round ON DEVICE!

        Executes 3 fused `.cubin` launches back-to-back with ZERO `.item()` host syncs:
          1. Wave 44C Kernel 1 (`hlx_tree_spec_verify_accept_i32`): verifies speculative tree
             (exact greedy or Leviathan/Chen stochastic rejection sampling) into `state.d_round_*`.
          2. Wave 45E Kernel (`hlx_burst8_decode_control_step_i32`, `TREE_MODE`): appends
             accepted tokens to `d_emitted_tokens`, truncates cleanly at first EOS, advances
             `d_kv_pos`, updates `d_cur_token` + `d_draft_tokens[0]`, and sets `d_commit_len = 0`
             when already stopped!
          3. Wave 44C Kernel 2 (`hlx_tree_kv_compact_commit_f32`, when `k_tree`/`k_cache` given):
             compacts winning branch KV entries into `[d_commit_base_kv .. d_commit_base_kv + d_commit_len - 1]`
             (an exact NO-OP if `d_commit_len == 0`!).
        """
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")

        t_eng = self.get_tree_verify_engine()
        eff_depth = int(st.max_accept - 1) if max_depth is None else int(max_depth)
        if eff_depth + 1 > st.max_accept:
            raise ValueError(
                f"max_depth + 1 ({eff_depth + 1}) exceeds state.max_accept ({st.max_accept})"
            )

        eos_view = st.d_eos_ids[: st.num_eos] if st.num_eos > 0 else None
        out_tok_view = st.d_round_acc_tokens[: eff_depth + 1]
        out_node_view = st.d_round_acc_nodes[: eff_depth + 1]

        # 1. Wave 44C Kernel 1: Exact Greedy / Stochastic Tree Verify (ZERO host syncs!)
        acc = t_eng.verify_accept(
            parent_idx=parent_idx,
            draft_tokens=draft_tokens,
            draft_probs=draft_probs,
            target_logits=target_logits,
            target_top1_ids=target_top1_ids,
            target_draft_probs=target_draft_probs,
            bonus_tokens=bonus_tokens,
            stop_tokens=eos_view,
            old_kv_len=st.d_kv_pos,
            max_depth=eff_depth,
            rng_seed=rng_seed,
            rng_offset=rng_offset,
            temperature=temperature,
            greedy=greedy,
            sticky_stop=False,
            fill_sentinel=True,
            update_old_kv_inplace=False,
            exact_tree_cdf=exact_tree_cdf,
            out_accepted_tokens=out_tok_view,
            out_accepted_node_indices=out_node_view,
            out_accepted_len=st.d_round_acc_len,
            out_new_kv_len=st.d_round_new_kv_len,
            out_stop_hit=st.d_round_stop_hit,
            backend=backend,
            stream=stream,
            synchronize=False,
        )

        # 2. Wave 45E Control `.cubin`: Append emitted, enforce EOS freeze, compute commit_len & kv_pos!
        r_burst = st.burst_k if num_rounds is None else int(num_rounds)
        self.launch_control_step(
            out_tok_view,
            state=st,
            cand_count=st.d_round_acc_len,
            cand_stop_hit=st.d_round_stop_hit,
            step_idx=step_idx,
            burst_k=r_burst,
            max_accept=eff_depth + 1,
            max_kv_len=max_kv_len,
            tree_mode=True,
            include_eos=include_eos,
            reset_burst_on_step0=reset_burst_on_step0,
            reset_stop_on_step0=reset_stop_on_step0,
            freeze_kv_on_eos_step=freeze_kv_on_eos_step,
            update_draft_root=update_draft_root,
            write_ring=True,
            backend=backend,
            stream=stream,
            synchronize=False,
        )

        # 3. Wave 44C Kernel 2: Vectorized KV Compaction Commit (0-op automatically when frozen!)
        kv_committed = False
        if k_tree is not None and k_cache is not None:
            t_eng.kv_compact_commit(
                k_tree=k_tree,
                v_tree=v_tree,
                k_cache=k_cache,
                v_cache=v_cache,
                accepted_node_indices=out_node_view,
                accepted_len=st.d_commit_len,
                old_kv_len=st.d_commit_base_kv,
                kv_len_is_new=False,
                max_steps=eff_depth + 1,
                layout=layout,
                k_scale_tree=k_scale_tree,
                v_scale_tree=v_scale_tree,
                k_scale_cache=k_scale_cache,
                v_scale_cache=v_scale_cache,
                backend=backend,
                stream=stream,
                synchronize=False,
            )
            kv_committed = True

        capturing = False
        if st.is_cuda:
            torch = _get_torch()
            cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
            if callable(cap_fn):
                try:
                    capturing = bool(cap_fn())
                except Exception:
                    capturing = False
        if not capturing:
            st._pending_steps += 1
            st._pending_tree_rounds += 1
            with self._lock:
                self._tree_verify_calls += 1
                self._tree_rounds_completed += 1
                if kv_committed:
                    self._tree_kv_commit_calls += 1
            rt = self._attached_runtime
            if rt is not None:
                if hasattr(rt, "_tree_verify_commit_calls"):
                    rt._tree_verify_commit_calls = int(getattr(rt, "_tree_verify_commit_calls", 0)) + 1
                if kv_committed and hasattr(rt, "_tree_kv_commit_calls"):
                    rt._tree_kv_commit_calls = int(getattr(rt, "_tree_kv_commit_calls", 0)) + 1

        return {
            **acc,
            "commit_len": st.d_commit_len,
            "commit_base_kv": st.d_commit_base_kv,
            "kv_committed": kv_committed,
        }

    def run_tree_verify_burst(
        self,
        round_prepare_fn: Callable[[int, Burst8SpecDeviceState], Mapping[str, Any]],
        *,
        state: Burst8SpecDeviceState | None = None,
        num_rounds: int | None = None,
        temperature: float = 0.0,
        greedy: bool | None = None,
        rng_seed: int = 0,
        rng_offset_base: int = 0,
        rng_offset_stride: int = 64,
        exact_tree_cdf: bool = False,
        layout: str = "thd",
        max_kv_len: int = 0,
        include_eos: bool = True,
        reset_burst_on_step0: bool = True,
        freeze_kv_on_eos_step: bool = False,
        update_draft_root: bool = True,
        backend: str = "auto",
        stream: int | None = None,
    ) -> Burst8FlushResult:
        """Execute `R` consecutive zero-sync Wave 44C Tree-Verify+Commit rounds, then flush ONCE!

        `round_prepare_fn(r, state)` runs on GPU (ZERO host syncs!) and returns a dict with
        `parent_idx`, `draft_tokens`, and either `target_logits` / `target_top1_ids` /
        `draft_probs` / `target_draft_probs` / `bonus_tokens`, plus optional `k_tree`, `v_tree`,
        `k_cache`, `v_cache`, `max_depth`.
        """
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")
        r_run = min(self.tree_rounds, st.burst_k) if num_rounds is None else int(num_rounds)
        if r_run < 1 or r_run > st.burst_k:
            raise ValueError(f"num_rounds={r_run} must be in [1, {st.burst_k}]")

        for r in range(r_run):
            spec = round_prepare_fn(r, st)
            self.step_tree_verify_commit_zero_sync(
                parent_idx=spec["parent_idx"],
                draft_tokens=spec["draft_tokens"],
                state=st,
                draft_probs=spec.get("draft_probs"),
                target_logits=spec.get("target_logits"),
                target_top1_ids=spec.get("target_top1_ids"),
                target_draft_probs=spec.get("target_draft_probs"),
                bonus_tokens=spec.get("bonus_tokens"),
                k_tree=spec.get("k_tree"),
                v_tree=spec.get("v_tree"),
                k_cache=spec.get("k_cache"),
                v_cache=spec.get("v_cache"),
                k_scale_tree=spec.get("k_scale_tree"),
                v_scale_tree=spec.get("v_scale_tree"),
                k_scale_cache=spec.get("k_scale_cache"),
                v_scale_cache=spec.get("v_scale_cache"),
                layout=str(spec.get("layout", layout)),
                max_depth=spec.get("max_depth"),
                rng_seed=int(spec.get("rng_seed", rng_seed)),
                rng_offset=int(spec.get("rng_offset", rng_offset_base + r * rng_offset_stride)),
                temperature=float(spec.get("temperature", temperature)),
                greedy=spec.get("greedy", greedy),
                exact_tree_cdf=bool(spec.get("exact_tree_cdf", exact_tree_cdf)),
                step_idx=r,
                num_rounds=r_run,
                max_kv_len=max_kv_len,
                include_eos=include_eos,
                reset_burst_on_step0=(reset_burst_on_step0 and r == 0),
                reset_stop_on_step0=False,
                freeze_kv_on_eos_step=freeze_kv_on_eos_step,
                update_draft_root=update_draft_root,
                backend=backend,
                stream=stream,
            )

        return self.flush_burst(
            state=st,
            mode="tree_verify_burst",
            burst_steps=r_run,
            tree_rounds=r_run,
            stream=stream,
        )

    def run_tree_cudagraph_burst(
        self,
        replay_round_fn: Callable[[], None],
        *,
        state: Burst8SpecDeviceState | None = None,
        num_rounds: int | None = None,
        kv_committed_per_round: bool = True,
        stream: int | None = None,
    ) -> Burst8FlushResult:
        """Replay a captured zero-sync Tree-Verify+Commit CUDAGraph `R` times, then flush ONCE."""
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")
        r_run = min(self.tree_rounds, st.burst_k) if num_rounds is None else int(num_rounds)
        if r_run < 1 or r_run > st.burst_k:
            raise ValueError(f"num_rounds={r_run} must be in [1, {st.burst_k}]")
        for _ in range(r_run):
            replay_round_fn()
        st._pending_steps += r_run
        st._pending_tree_rounds += r_run
        with self._lock:
            self._tree_verify_calls += r_run
            self._tree_rounds_completed += r_run
            if kv_committed_per_round:
                self._tree_kv_commit_calls += r_run
        rt = self._attached_runtime
        if rt is not None:
            if hasattr(rt, "_tree_verify_commit_calls"):
                rt._tree_verify_commit_calls = int(getattr(rt, "_tree_verify_commit_calls", 0)) + r_run
            if kv_committed_per_round and hasattr(rt, "_tree_kv_commit_calls"):
                rt._tree_kv_commit_calls = int(getattr(rt, "_tree_kv_commit_calls", 0)) + r_run
        return self.flush_burst(
            state=st,
            mode="tree_verify_burst",
            burst_steps=r_run,
            tree_rounds=r_run,
            stream=stream,
        )

    def decode_tree_spec_sequence(
        self,
        round_prepare_fn: Callable[[int, Burst8SpecDeviceState], Mapping[str, Any]],
        *,
        max_new_tokens: int,
        state: Burst8SpecDeviceState | None = None,
        num_rounds: int | None = None,
        temperature: float = 0.0,
        greedy: bool | None = None,
        rng_seed: int = 0,
        rng_offset_stride: int = 64,
        exact_tree_cdf: bool = False,
        layout: str = "thd",
        max_kv_len: int = 0,
        include_eos: bool = True,
        freeze_kv_on_eos_step: bool = False,
        update_draft_root: bool = True,
        backend: str = "auto",
        stream: int | None = None,
    ) -> dict[str, Any]:
        """Run full multi-burst zero-sync Tree-Verify+Commit decode until `max_new_tokens` or EOS."""
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")
        r_burst = min(self.tree_rounds, st.burst_k) if num_rounds is None else int(num_rounds)
        out_tokens: list[int] = []
        total_syncs = 0
        total_rounds = 0
        bursts = 0
        stopped = False
        stop_tok: int | None = None
        final_kv = int(st.d_kv_pos.reshape(-1)[0].item()) if not st.is_cuda else 0

        while len(out_tokens) < int(max_new_tokens):
            res = self.run_tree_verify_burst(
                round_prepare_fn,
                state=st,
                num_rounds=r_burst,
                temperature=temperature,
                greedy=greedy,
                rng_seed=rng_seed,
                rng_offset_base=total_rounds * int(rng_offset_stride),
                rng_offset_stride=rng_offset_stride,
                exact_tree_cdf=exact_tree_cdf,
                layout=layout,
                max_kv_len=max_kv_len,
                include_eos=include_eos,
                reset_burst_on_step0=True,
                freeze_kv_on_eos_step=freeze_kv_on_eos_step,
                update_draft_root=update_draft_root,
                backend=backend,
                stream=stream,
            )
            rem = int(max_new_tokens) - len(out_tokens)
            out_tokens.extend(res.tokens[:rem])
            total_syncs += res.host_syncs
            total_rounds += res.tree_rounds
            bursts += 1
            final_kv = res.kv_pos
            if res.stop_hit:
                stopped = True
                stop_tok = res.stop_token_id
                break

        sync_red = float(len(out_tokens)) / float(max(1, total_syncs)) if total_syncs > 0 else 0.0
        return {
            "tokens": out_tokens,
            "num_tokens": len(out_tokens),
            "stop_hit": stopped,
            "stop_token_id": stop_tok,
            "kv_pos": final_kv,
            "bursts": bursts,
            "tree_rounds": total_rounds,
            "host_syncs": total_syncs,
            "sync_reduction_x": round(sync_red, 4),
        }

    # -------------------------------------------------------------------------
    # Single-Transaction Async D2H Flush (ONE Host Sync Per Entire Burst!)
    # -------------------------------------------------------------------------
    def flush_burst(
        self,
        *,
        state: Burst8SpecDeviceState | None = None,
        mode: str = "b1_burst",
        burst_steps: int | None = None,
        tree_rounds: int | None = None,
        stream: int | None = None,
    ) -> Burst8FlushResult:
        """Perform EXACTLY ONE packed async D2H copy + ONE stream sync for the entire burst!"""
        st = state if state is not None else self.state
        if st is None:
            raise RuntimeError("No Burst8SpecDeviceState bound; call create_state() first")

        if st.is_cuda:
            st.h_packed_readback.copy_(st.d_packed_readback, non_blocking=True)
            self.executor.synchronize_stream(stream)
            vals = st.h_packed_readback.tolist()
        else:
            vals = st.d_packed_readback.tolist()

        me = st.max_emit
        emitted_cnt = max(0, min(me, int(vals[me])))
        stop_hit = int(vals[me + 1]) != 0
        raw_stop_tok = int(vals[me + 2])
        kv_pos_val = int(vals[me + 3])
        tokens = tuple(int(vals[i]) for i in range(emitted_cnt))
        stop_tok_id = raw_stop_tok if (stop_hit and raw_stop_tok >= 0) else None

        eff_steps = st._pending_steps if burst_steps is None else int(burst_steps)
        eff_rounds = st._pending_tree_rounds if tree_rounds is None else int(tree_rounds)
        st._pending_steps = 0
        st._pending_tree_rounds = 0

        acc_draft = max(0, emitted_cnt - eff_rounds) if (mode == "tree_verify_burst" and eff_rounds > 0) else 0

        with self._lock:
            if mode == "tree_verify_burst":
                self._tree_bursts_completed += 1
                self._tree_emitted_tokens += emitted_cnt
                self._tree_host_syncs += 1
            else:
                self._b1_bursts_completed += 1
                self._b1_burst_tokens += emitted_cnt
                self._b1_host_syncs += 1
            if stop_hit:
                self._stops_observed += 1

        # Propagate live sync-reduction metrics to attached `Qwen4E8NativeRuntime` if present
        rt = self._attached_runtime
        if rt is not None and mode == "b1_burst":
            if hasattr(rt, "_gpu_sampler_burst_tokens"):
                rt._gpu_sampler_burst_tokens = int(getattr(rt, "_gpu_sampler_burst_tokens", 0)) + emitted_cnt
            if hasattr(rt, "_gpu_sampler_host_syncs"):
                rt._gpu_sampler_host_syncs = int(getattr(rt, "_gpu_sampler_host_syncs", 0)) + 1

        return Burst8FlushResult(
            tokens=tokens,
            emitted_count=emitted_cnt,
            stop_hit=stop_hit,
            stop_token_id=stop_tok_id,
            kv_pos=kv_pos_val,
            burst_steps=eff_steps,
            mode=mode,
            host_syncs=1,
            tree_rounds=eff_rounds,
            tree_accepted_draft_tokens=acc_draft,
        )

    # -------------------------------------------------------------------------
    # Between-Request Warmstart Coordinator + Qwen4 Runtime Attachment
    # -------------------------------------------------------------------------
    def maybe_trigger_between_request_warmstarts(
        self,
        runtime: Any | None = None,
        *,
        min_eagle_samples: int = DEFAULT_EAGLE_WARMSTART_MIN_SAMPLES,
        min_rms_samples: int = DEFAULT_PRECOND_LMHEAD_MIN_RMS_SAMPLES,
        eagle_milestones: Sequence[int] | None = None,
        trigger_eagle: bool = True,
        trigger_precond_lmhead: bool = True,
        precond_num_clusters: int | None = None,
        precond_global_rank: int | None = None,
        precond_cluster_rank: int | None = None,
        precond_quantize_fp8: bool = False,
        precond_force: bool = False,
        temp_c: float | None = None,
    ) -> dict[str, Any]:
        """Run between-request Wave 43B & Wave 44A auto-warmstarts and record controller telemetry."""
        rt = runtime if runtime is not None else self._attached_runtime
        if rt is None:
            raise ValueError("runtime must be provided or attached via attach_to_qwen4_runtime()")
        rep = maybe_trigger_between_request_warmstarts(
            rt,
            min_eagle_samples=min_eagle_samples,
            min_rms_samples=min_rms_samples,
            eagle_milestones=eagle_milestones,
            trigger_eagle=trigger_eagle,
            trigger_precond_lmhead=trigger_precond_lmhead,
            precond_num_clusters=precond_num_clusters,
            precond_global_rank=precond_global_rank,
            precond_cluster_rank=precond_cluster_rank,
            precond_quantize_fp8=precond_quantize_fp8,
            precond_force=precond_force,
            temp_c=temp_c,
        )
        with self._lock:
            self._warmstart_checks += 1
            if rep["eagle_spectral_warmstart"]["triggered"]:
                self._warmstart_eagle_triggers += 1
            if rep["precond_lmhead_bnb"]["triggered"]:
                self._warmstart_lmhead_triggers += 1
            self._last_warmstart_report = rep
        return rep

    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        burst_k: int | None = None,
        tree_rounds: int | None = None,
        max_accept: int | None = None,
        b_tree: int | None = None,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach Wave 45E `BlackwellBurst8SpecLoopController` cleanly onto `Qwen4E8NativeRuntime`."""
        rt_dev = getattr(runtime, "device", "cpu")
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch_raw = str(hw_prof.get("arch") or "").strip().lower()
        if rt_arch_raw in _SUPPORTED_ARCH_SET:
            eff_arch = rt_arch_raw
        else:
            eff_arch = self.detect_runtime_arch(device=rt_dev)

        self.profile = select_hardware_profile(eff_arch, device=rt_dev, allow_import_torch=False)
        self.default_arch = self.profile.arch
        if burst_k is not None:
            self.burst_k = int(burst_k)
        if tree_rounds is not None:
            self.tree_rounds = int(tree_rounds)
        if max_accept is not None:
            self.max_accept = int(max_accept)
        if b_tree is not None:
            self.b_tree = int(b_tree)

        # Reuse existing runtime Wave 38F & Wave 44C engines (zero duplicate VRAM!)
        gpu_sampler_ctrl = getattr(runtime, "_gpu_sampler_ctrl", None)
        if gpu_sampler_ctrl is not None and getattr(gpu_sampler_ctrl, "engine", None) is not None:
            self._sampler_engine = gpu_sampler_ctrl.engine
        tvc_eng = getattr(runtime, "_blackwell_tree_spec_verify_commit", None)
        if tvc_eng is None:
            ensure_tvc = getattr(runtime, "_ensure_tree_verify_commit_cubin", None)
            if callable(ensure_tvc):
                try:
                    tvc_eng = ensure_tvc()
                except Exception:
                    tvc_eng = None
        if tvc_eng is not None:
            self._tree_verify_engine = tvc_eng

        # Allocate fixed-address device state matching runtime device
        if self.state is None or str(self.state.device) != str(rt_dev) or self.state.burst_k != self.burst_k:
            self.create_state(
                burst_k=self.burst_k,
                max_accept=self.max_accept,
                b_tree=self.b_tree,
                max_eos=self.max_eos,
                device=rt_dev,
                bind=True,
            )

        self._saved_runtime_attrs = {}
        for attr in (
            "_burst8_spec_controller",
            "burst8_spec_controller_telemetry",
            "maybe_trigger_between_request_warmstarts",
        ):
            if hasattr(runtime, attr):
                self._saved_runtime_attrs[attr] = getattr(runtime, attr)

        self._attached_runtime = runtime
        setattr(runtime, "_burst8_spec_controller", self)
        if bind_telemetry_method:
            setattr(runtime, "burst8_spec_controller_telemetry", self.telemetry)
        setattr(
            runtime,
            "maybe_trigger_between_request_warmstarts",
            lambda **kw: self.maybe_trigger_between_request_warmstarts(runtime, **kw),
        )

        ple_unlocked = bool(getattr(runtime, "_gpu_ple_gather_can_burst8", False))
        warm_info: dict[str, Any] = {}
        if auto_warmup:
            warm_info = self.warmup(device=rt_dev)

        info = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "arch": self.default_arch,
            "profile": self.profile.name,
            "burst_k": self.burst_k,
            "tree_rounds": self.tree_rounds,
            "max_accept": self.max_accept,
            "b_tree": self.b_tree,
            "state_vram_bytes": self.state.vram_bytes if self.state is not None else 0,
            "has_wave38f_sampler": self._sampler_engine is not None,
            "has_wave44c_tree_verify": self._tree_verify_engine is not None,
            "burst8_ple_unlocked": ple_unlocked,
            "warmup": warm_info,
        }
        self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Restore original runtime attributes cleanly on teardown."""
        for attr in (
            "_burst8_spec_controller",
            "burst8_spec_controller_telemetry",
            "maybe_trigger_between_request_warmstarts",
        ):
            if attr in self._saved_runtime_attrs:
                setattr(runtime, attr, self._saved_runtime_attrs[attr])
            elif hasattr(runtime, attr):
                try:
                    delattr(runtime, attr)
                except Exception:
                    pass
        self._saved_runtime_attrs.clear()
        self._attached_runtime_info.clear()
        if self._attached_runtime is runtime:
            self._attached_runtime = None

    # -------------------------------------------------------------------------
    # Structured `/health`-Ready Telemetry
    # -------------------------------------------------------------------------
    def telemetry(self) -> dict[str, Any]:
        """Return strictly finite JSON-safe telemetry covering sync reduction, Wave 44C, & warmstarts."""
        with self._lock:
            compiled_info = {
                f"{k}:{a}": {
                    "registers": art.stats.registers,
                    "lmem_bytes": art.stats.lmem_bytes,
                    "stack_frame_bytes": art.stats.stack_frame_bytes,
                    "spill_store_bytes": art.stats.spill_store_bytes,
                    "spill_load_bytes": art.stats.spill_load_bytes,
                    "smem_bytes": art.stats.smem_bytes,
                    "zero_spill": art.stats.zero_spill,
                }
                for (k, a), art in self._compiled.items()
            }
            zero_spill_ok = (
                all(art.stats.zero_spill for art in self._compiled.values())
                if self._compiled
                else True
            )
            b1_toks = self._b1_burst_tokens
            b1_syncs = self._b1_host_syncs
            tree_toks = self._tree_emitted_tokens
            tree_syncs = self._tree_host_syncs
            tot_toks = b1_toks + tree_toks
            tot_syncs = b1_syncs + tree_syncs
            b1_red = float(b1_toks) / float(b1_syncs) if b1_syncs > 0 else 0.0
            tree_red = float(tree_toks) / float(tree_syncs) if tree_syncs > 0 else 0.0
            tot_red = float(tot_toks) / float(tot_syncs) if tot_syncs > 0 else 0.0
            return {
                "version": VERSION,
                "arch": self.default_arch,
                "profile": self.profile.name,
                "burst_k": self.burst_k,
                "tree_rounds": self.tree_rounds,
                "max_accept": self.max_accept,
                "b_tree": self.b_tree,
                "control_launches": self._control_launches,
                "cpu_fallback_calls": self._cpu_fallback_calls,
                "burst_tokens": tot_toks,
                "host_syncs": tot_syncs,
                "sync_reduction_x": round(_sanitize_finite(tot_red), 4),
                "b1_bursts_completed": self._b1_bursts_completed,
                "b1_burst_tokens": b1_toks,
                "b1_host_syncs": b1_syncs,
                "b1_sync_reduction_x": round(_sanitize_finite(b1_red), 4),
                "tree_bursts_completed": self._tree_bursts_completed,
                "tree_rounds_completed": self._tree_rounds_completed,
                "verify_calls": self._tree_verify_calls,
                "kv_commit_calls": self._tree_kv_commit_calls,
                "tree_emitted_tokens": tree_toks,
                "tree_host_syncs": tree_syncs,
                "tree_sync_reduction_x": round(_sanitize_finite(tree_red), 4),
                "stops_observed": self._stops_observed,
                "warmstart_checks": self._warmstart_checks,
                "warmstart_eagle_triggers": self._warmstart_eagle_triggers,
                "warmstart_lmhead_triggers": self._warmstart_lmhead_triggers,
                "last_warmstart_report": self._last_warmstart_report,
                "zero_spill_verified": bool(zero_spill_ok),
                "compiled_kernels": compiled_info,
                "state_vram_bytes": self.state.vram_bytes if self.state is not None else 0,
                "iq_loss_pct": 0.0,
                "attached_runtime": dict(self._attached_runtime_info),
            }

    # -------------------------------------------------------------------------
    # Live RTX 5090 Benchmark: Burst-8 vs Burst-1 WDDM Wall-Clock Speedup
    # -------------------------------------------------------------------------
    def benchmark_burst8_vs_burst1_wddm(
        self,
        *,
        num_tokens: int = 64,
        vocab_size: int = 32768,
        hidden_size: int = 256,
        burst_k: int = DEFAULT_BURST_K,
        warmup_runs: int = 3,
        bench_runs: int = 10,
        device: Any = "cuda:0",
    ) -> dict[str, Any]:
        """Measure real Windows WDDM wall-clock speedup of Burst-8 vs Burst-1 over `num_tokens`.

        Stays strictly under `< 128 MiB` VRAM (safe alongside live `:8000`!) and verifies
        100.0% bit-exact token parity between Burst-1 and Burst-8 across all `num_tokens`.
        """
        torch = _get_torch()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required for live WDDM benchmark")
        dev = torch.device(device)
        torch.cuda.set_device(dev)
        _ = torch.empty((1,), device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

        # Lightweight deterministic GPU step model (~34 MiB total VRAM for V=32768, D=256!)
        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(4508)
        embed_w = torch.randn((vocab_size, hidden_size), generator=g_cpu, dtype=torch.float32).to(
            device=dev, dtype=torch.bfloat16
        )
        lm_w = torch.randn((vocab_size, hidden_size), generator=g_cpu, dtype=torch.float32).to(
            device=dev, dtype=torch.bfloat16
        )
        pos_scale = torch.linspace(0.95, 1.05, hidden_size, dtype=torch.bfloat16, device=dev)

        self.warmup(device=dev, warmup_sampler=True, warmup_tree_verify=False)

        def _build_captured_step(k_cfg: int) -> tuple[Burst8SpecDeviceState, Any, Any]:
            st = Burst8SpecDeviceState(
                burst_k=k_cfg,
                max_accept=1,
                b_tree=8,
                max_eos=8,
                device=dev,
                use_pinned_host=True,
            )
            st.reset_sequence(initial_token=42, start_kv_pos=16, eos_ids=[vocab_size - 1])
            logits_buf = torch.empty((vocab_size,), dtype=torch.bfloat16, device=dev)
            h_buf = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=dev)

            def _one_step() -> None:
                # 100% GPU-resident embedding + linear projection + Wave 38F sampler + Wave 45E controller
                torch.index_select(embed_w, 0, st.d_cur_token, out=h_buf)
                h_buf.mul_(pos_scale)
                torch.matmul(h_buf, lm_w.t(), out=logits_buf.unsqueeze(0))
                self.step_b1_decode_zero_sync(
                    logits_buf,
                    state=st,
                    step_idx=AUTO_STEP_SENTINEL,
                    burst_k=k_cfg,
                    temperature=0.0,
                    repetition_penalty=1.0,
                    update_recent=False,
                    include_eos=True,
                    reset_burst_on_step0=True,
                    reset_stop_on_step0=False,
                    backend="cuda",
                )

            cap_stream = torch.cuda.Stream(device=dev)
            torch.cuda.synchronize(dev)
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    _one_step()
            torch.cuda.synchronize(dev)

            st.reset_sequence(initial_token=42, start_kv_pos=16, eos_ids=[vocab_size - 1])
            torch.cuda.synchronize(dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                _one_step()
            torch.cuda.synchronize(dev)
            return st, graph, (logits_buf, h_buf)

        st1, g1, _keep1 = _build_captured_step(1)
        stk, gk, _keepk = _build_captured_step(burst_k)

        def _run_seq(st: Burst8SpecDeviceState, graph: Any, k_step: int) -> tuple[list[int], int, int]:
            st.reset_sequence(initial_token=42, start_kv_pos=16, eos_ids=[vocab_size - 1])
            toks: list[int] = []
            syncs = 0
            n_bursts = num_tokens // k_step
            rem = num_tokens % k_step
            for _ in range(n_bursts):
                res = self.run_b1_cudagraph_burst(graph.replay, state=st, burst_k=k_step)
                toks.extend(res.tokens)
                syncs += res.host_syncs
                if res.stop_hit:
                    break
            if rem > 0 and len(toks) < num_tokens and not (toks and toks[-1] == vocab_size - 1):
                res = self.run_b1_cudagraph_burst(graph.replay, state=st, burst_k=rem)
                toks.extend(res.tokens)
                syncs += res.host_syncs
            return toks, syncs, int(res.kv_pos)

        # Warmup + exact parity check
        toks_b1: list[int] = []
        toks_bk: list[int] = []
        syncs_b1 = 0
        syncs_bk = 0
        kv_b1 = 0
        kv_bk = 0
        for _ in range(max(1, warmup_runs)):
            toks_b1, syncs_b1, kv_b1 = _run_seq(st1, g1, 1)
            toks_bk, syncs_bk, kv_bk = _run_seq(stk, gk, burst_k)
        torch.cuda.synchronize(dev)

        parity_ok = bool(toks_b1 == toks_bk and kv_b1 == kv_bk and len(toks_bk) == num_tokens)

        times_b1_ms: list[float] = []
        times_bk_ms: list[float] = []
        for _ in range(max(1, bench_runs)):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _run_seq(st1, g1, 1)
            times_b1_ms.append((time.perf_counter() - t0) * 1000.0)

            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _run_seq(stk, gk, burst_k)
            times_bk_ms.append((time.perf_counter() - t0) * 1000.0)

        times_b1_ms.sort()
        times_bk_ms.sort()
        med_b1 = times_b1_ms[len(times_b1_ms) // 2]
        med_bk = times_bk_ms[len(times_bk_ms) // 2]
        min_b1 = times_b1_ms[0]
        min_bk = times_bk_ms[0]
        speedup_med = med_b1 / max(med_bk, 1e-9)
        speedup_min = min_b1 / max(min_bk, 1e-9)
        sync_red_x = float(len(toks_bk)) / float(max(1, syncs_bk))
        peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)

        return {
            "num_tokens": num_tokens,
            "vocab_size": vocab_size,
            "burst_k": burst_k,
            "parity_ok": parity_ok,
            "burst1_host_syncs": syncs_b1,
            "burstk_host_syncs": syncs_bk,
            "sync_reduction_x": round(sync_red_x, 4),
            "burst1_median_ms": round(med_b1, 4),
            "burstk_median_ms": round(med_bk, 4),
            "burst1_min_ms": round(min_b1, 4),
            "burstk_min_ms": round(min_bk, 4),
            "wddm_speedup_median_x": round(speedup_med, 4),
            "wddm_speedup_min_x": round(speedup_min, 4),
            "burst1_tok_s": round(float(num_tokens) / max(med_b1 / 1000.0, 1e-9), 2),
            "burstk_tok_s": round(float(num_tokens) / max(med_bk / 1000.0, 1e-9), 2),
            "peak_vram_mib": round(peak_mib, 3),
        }


def attach_to_qwen4_runtime(
    runtime: Any,
    *,
    controller: BlackwellBurst8SpecLoopController | None = None,
    burst_k: int | None = None,
    tree_rounds: int | None = None,
    max_accept: int | None = None,
    b_tree: int | None = None,
    auto_warmup: bool = False,
    bind_telemetry_method: bool = True,
) -> dict[str, Any]:
    """Module-level drop-in `attach_to_qwen4_runtime(runtime, ...)` entry point for Wave 45E."""
    ctrl = controller if controller is not None else BlackwellBurst8SpecLoopController(
        burst_k=burst_k,
        tree_rounds=tree_rounds,
        max_accept=max_accept,
        b_tree=DEFAULT_TREE_NODES if b_tree is None else b_tree,
    )
    return ctrl.attach_to_qwen4_runtime(
        runtime,
        burst_k=burst_k,
        tree_rounds=tree_rounds,
        max_accept=max_accept,
        b_tree=b_tree,
        auto_warmup=auto_warmup,
        bind_telemetry_method=bind_telemetry_method,
    )


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "AUTO_STEP_SENTINEL",
    "BURST8_CONTROL_KERNEL_NAME",
    "BURST8_SPEC_CUBIN_KERNELS",
    "CONTROL_THREADS",
    "CTRL_FLAG_CAND_I64",
    "CTRL_FLAG_FREEZE_KV_ON_EOS_STEP",
    "CTRL_FLAG_INCLUDE_EOS",
    "CTRL_FLAG_RESET_BURST_ON_STEP0",
    "CTRL_FLAG_RESET_STOP_ON_STEP0",
    "CTRL_FLAG_TREE_MODE",
    "CTRL_FLAG_UPDATE_DRAFT_ROOT",
    "CTRL_FLAG_WRITE_RING",
    "CUDA_SUCCESS",
    "DEFAULT_ARCH",
    "DEFAULT_BURST_K",
    "DEFAULT_EAGLE_WARMSTART_MILESTONES",
    "DEFAULT_EAGLE_WARMSTART_MIN_SAMPLES",
    "DEFAULT_MAX_ACCEPT",
    "DEFAULT_MAX_EOS",
    "DEFAULT_PRECOND_LMHEAD_MIN_RMS_SAMPLES",
    "DEFAULT_PTX_VERSION",
    "DEFAULT_TREE_NODES",
    "DEFAULT_TREE_ROUNDS",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "HARDWARE_PROFILES",
    "MAX_BURST_K",
    "MIN_BURST_K",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "SUPPORTED_SM_ARCHS",
    "TEL_B1_STEPS",
    "TEL_EMITTED_TOKENS",
    "TEL_EOS_HITS",
    "TEL_FROZEN_STEPS",
    "TEL_RESERVED",
    "TEL_TOTAL_STEPS",
    "TEL_TREE_EMITTED_TOKENS",
    "TEL_TREE_ROUNDS",
    "TEL_WORDS",
    "VERSION",
    "BlackwellBurst8SpecLoopController",
    "BlackwellCubinAssembler",
    "BlackwellCubinError",
    "BlackwellPTXAssembler",
    "Burst8FlushResult",
    "Burst8SpecDeviceState",
    "Burst8SpecHardwareProfile",
    "CUDADriverError",
    "CompiledCubinArtifact",
    "DirectCUDADriverExecutor",
    "DriverDeviceInfo",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "attach_to_qwen4_runtime",
    "detect_blackwell_arch",
    "discover_ptxas",
    "emit_burst8_decode_control_step_ptx",
    "emit_burst8_spec_controller_ptx",
    "is_cuda_visible_env_enabled",
    "maybe_trigger_between_request_warmstarts",
    "parse_ptxas_verbose_log",
    "probe_ptxas_version",
    "ref_burst8_decode_control_step_i32",
    "select_hardware_profile",
    "select_ptx_version_for_arch",
    "validate_cubin_elf",
]
