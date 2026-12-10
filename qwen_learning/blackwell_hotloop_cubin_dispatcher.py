"""Wave 39A: Unified Zero-Python-Overhead `CUDAGraph`-Native 40-Layer Blackwell
Hot-Loop Super-Dispatcher (`BlackwellHotLoopCubinDispatcher`).

Chains ALL zero-spill (`0 B` local memory) `sm_120a` / `sm_121a` `.cubin`
super-kernels from Waves 35A, 37A (`.hlxb` superoptimized receipts), 37F, 38A
(Blackwell PDL `griddepcontrol`), 38C (Dual-Stage `FLAG_ACCUM_OUT` LUT-2Bit),
and 38F (Burst-8 `ZeroSyncTokenBurstController`) end-to-end inside ONE single
capture-safe CUDA stream and ONE captured `torch.cuda.CUDAGraph` with ZERO
per-step allocations, ZERO Python branches on GPU tensors, and ZERO host syncs
between tokens:

  - **Stage 1 (HC 4-Stream RMSNorm + Router + Softmax + Top-K + Tier LUT):**
      Wave 38A `hlx_fused_hc_norm_router_topk_f32` (single-launch SMEM ping-pong
      + PDL), or `"split_superopt"` mode chaining Wave 37A `.hlxb`
      `hlx_evo_hc_4stream_rmsnorm_f32` + Wave 37A `.hlxb` `hlx_evo_fp8_splitk_gemv_f32`
      + Wave 35A `hlx_fused_moe_router_topk_f32`.
  - **Stage 2 (Hybrid Sequence Mixer — 30 DeltaNet + 10 Full-Attn Layers):**
      * 30 DeltaNet layers: Wave 37A `.hlxb` superoptimized `hlx_evo_deltanet_step_f32`
        (in-place recurrent state update on fixed-address GPU state).
      * 10 Full-Attn layers: Wave 35A `hlx_fused_qk_rope_kv_scatter_f32` (per-head
        Q/K RMSNorm + NeoX RoPE indexed by GPU `pos_buf[0]` + static KV ring scatter).
  - **Stage 3 (Cold MoE `3.41 TB/s` LUT-2Bit + `FLAG_ACCUM_OUT` Stage-2 + Warm FP8):**
      * Wave 37F/38C `BlackwellLUTTensorCoreEngine` (`hlx_lut2bit_shfl_f16x2_gemv_f32`)
        for Cold MoE `gate`, `up`, and optional Cold `down` with zero-sync GPU
        `expert_ids` and fused in-place `FLAG_ACCUM_OUT` Stage-2 residual refinement.
      * Wave 37A `.hlxb` superoptimized `hlx_evo_fp8_splitk_gemv_f32` for Warm/Hero
        shared-expert projections (`shared_up` + `shared_down`) and final LM head.
  - **Stage 4 (PDL-Chained SwiGLU + Down-Proj + 4-Stream HC Residual):**
      * Wave 38A PDL-chained (`griddepcontrol.wait` / `launch_dependents`)
        `hlx_fused_swiglu_down_residual_f32` fusing `SiLU(gate) * up` (SMEM ping-pong)
        + weighted `K=8` FP8 `down_proj` + `shared_out` + 4-stream HC residual writeback
        into ping-ponged static `hc_buf_a` / `hc_buf_b`.
      * Optional `"lut2_cold_down"` layer mode chaining Wave 37A `.hlxb`
        `hlx_evo_fused_silu_mul_f32` + Wave 37F/38C `hlx_lut2bit_shfl_f16x2_gemv_f32`
        Cold `down` (Stage-1 + `FLAG_ACCUM_OUT` Stage-2) + zero-alloc residual combine.
  - **Stage 5 (Burst-8 Zero-Sync GPU Sampler):**
      * Wave 38F `ZeroSyncTokenBurstController` (`hlx_fused_reppen_argmax_stop_f32`
        or `hlx_fused_topp_philox_sample_f32`) captured directly inside the SAME
        `CUDAGraph`, auto-incrementing GPU `pos_buf[0]` and `state_gpu[4]`, writing
        `out_tokens[step % 8]` with 1 single async pinned D2H flush per 8 tokens.

Strictly lazy `torch` / `numpy` / `triton` imports verified in fresh subprocesses,
bit-faithful independent FP64 CPU reference paths when CUDA is disabled or tensors
reside on CPU, and drop-in adapter methods (`attach_to_qwen4_runtime`,
`capture_decode_graph`, `telemetry`) for runtime integration.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np
    import torch

# =============================================================================
# Constants & Exact Qwen4 Blackwell Defaults (Zero Heavy Imports at Load)
# =============================================================================
VERSION: str = "wave39a-blackwell-hotloop-cubin-dispatcher-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"
PROFILE_RTX5090: str = "rtx5090_sm120a"
PROFILE_DGX_SPARK: str = "dgx_spark_sm121a"

# Exact Qwen4-27B / 40-Layer Hybrid Architecture Geometry
QWEN4_NUM_LAYERS: int = 40
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_FULL_ATTN_LAYERS: int = 10
QWEN4_FULL_ATTN_STRIDE: int = 4  # Layers 3, 7, 11, ..., 39 are Full-Attn (10 total)
QWEN4_HIDDEN_SIZE: int = 2048
QWEN4_HC_STREAMS: int = 4
QWEN4_NUM_EXPERTS: int = 256
QWEN4_TOP_K: int = 8
QWEN4_MOE_INTERMEDIATE: int = 512
QWEN4_SHARED_INTERMEDIATE: int = 512
QWEN4_DN_H_K: int = 16
QWEN4_DN_H_V: int = 32
QWEN4_DN_D_K: int = 128
QWEN4_DN_D_V: int = 128
QWEN4_ATTN_H_Q: int = 16
QWEN4_ATTN_H_KV: int = 4
QWEN4_ATTN_HEAD_DIM: int = 128
QWEN4_ATTN_ROT_DIM: int = 128
DEFAULT_MAX_KV_LEN: int = 128
DEFAULT_MICRO_VOCAB_SIZE: int = 512
DEFAULT_BURST_SIZE: int = 8
DEFAULT_RECENT_CAPACITY: int = 64
DEFAULT_BENCH_VRAM_BUDGET_BYTES: int = 16 * 1024 * 1024  # Strictly < 16 MB VRAM guard
DEFAULT_PARITY_TOL: float = 1e-4

STAGE1_MODE_FUSED_PDL: str = "fused_pdl"
STAGE1_MODE_SPLIT_SUPEROPT: str = "split_superopt"
_STAGE1_MODES: frozenset[str] = frozenset((STAGE1_MODE_FUSED_PDL, STAGE1_MODE_SPLIT_SUPEROPT))

DOWN_MODE_PDL_SWIGLU: str = "pdl_swiglu_down_residual"
DOWN_MODE_LUT2_COLD: str = "lut2_cold_down"
_DOWN_MODES: frozenset[str] = frozenset((DOWN_MODE_PDL_SWIGLU, DOWN_MODE_LUT2_COLD))

LAYER_KIND_DELTANET: str = "deltanet"
LAYER_KIND_FULL_ATTN: str = "full_attn"
_LAYER_KINDS: frozenset[str] = frozenset((LAYER_KIND_DELTANET, LAYER_KIND_FULL_ATTN))

DEFAULT_RECEIPT_SEARCH_DIRS: tuple[Path, ...] = (
    Path(__file__).resolve().parents[1] / "state" / "local-5090" / "ptx_superopt",
    Path("state") / "local-5090" / "ptx_superopt",
)


# =============================================================================
# Fail-Closed Exceptions
# =============================================================================
class HotLoopDispatcherError(RuntimeError):
    """Base error for Wave 39A `BlackwellHotLoopCubinDispatcher`."""


class HotLoopVRAMBudgetError(HotLoopDispatcherError):
    """Raised fail-closed when a micro-benchmark or fixture exceeds the VRAM budget."""


class HotLoopAddressDriftError(HotLoopDispatcherError):
    """Raised fail-closed when any static scratchpad `data_ptr()` mutates across capture/replay."""


class HotLoopParityError(HotLoopDispatcherError):
    """Raised when end-to-end FP64 parity or bit-exact replay invariance fails."""


# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None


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


def _to_f64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        torch = _get_torch()
        return x.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def _to_f32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        torch = _get_torch()
        return x.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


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


def _to_u8_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().uint8).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.uint8))


def _tensor_nbytes(t: Any) -> int:
    if t is None:
        return 0
    if _is_torch_tensor(t):
        return int(t.numel()) * int(t.element_size())
    if hasattr(t, "nbytes"):
        return int(t.nbytes)
    return 0


def _profile_for_arch(arch: str) -> str:
    a = str(arch).strip().lower()
    if a in ("sm_121a", "sm_121"):
        return PROFILE_DGX_SPARK
    return PROFILE_RTX5090


def _discover_receipt_dir(explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_dir() else None
    for cand in DEFAULT_RECEIPT_SEARCH_DIRS:
        if cand.is_dir():
            return cand
    return None


def _default_layer_kind(layer_idx: int, full_attn_stride: int = QWEN4_FULL_ATTN_STRIDE) -> str:
    """Qwen4 hybrid layout: 3 DeltaNet layers followed by 1 Full-Attn layer (30 DN + 10 FA)."""
    if full_attn_stride <= 0:
        return LAYER_KIND_DELTANET
    return LAYER_KIND_FULL_ATTN if ((int(layer_idx) + 1) % int(full_attn_stride) == 0) else LAYER_KIND_DELTANET


# =============================================================================
# Section 1: Configuration, Layer Plan & Zero-Alloc Static Scratchpad
# =============================================================================
@dataclass(frozen=True)
class HotLoopConfig:
    """Complete architectural geometry & kernel-chain settings for the 40-layer hot loop."""

    num_layers: int = QWEN4_NUM_LAYERS
    hidden_size: int = QWEN4_HIDDEN_SIZE
    hc_streams: int = QWEN4_HC_STREAMS
    num_experts: int = QWEN4_NUM_EXPERTS
    top_k: int = QWEN4_TOP_K
    moe_intermediate: int = QWEN4_MOE_INTERMEDIATE
    shared_intermediate: int = QWEN4_SHARED_INTERMEDIATE
    dn_h_k: int = QWEN4_DN_H_K
    dn_h_v: int = QWEN4_DN_H_V
    dn_d_k: int = QWEN4_DN_D_K
    dn_d_v: int = QWEN4_DN_D_V
    attn_h_q: int = QWEN4_ATTN_H_Q
    attn_h_kv: int = QWEN4_ATTN_H_KV
    attn_head_dim: int = QWEN4_ATTN_HEAD_DIM
    attn_rot_dim: int = QWEN4_ATTN_ROT_DIM
    max_kv_len: int = DEFAULT_MAX_KV_LEN
    vocab_size: int = DEFAULT_MICRO_VOCAB_SIZE
    burst_size: int = DEFAULT_BURST_SIZE
    recent_capacity: int = DEFAULT_RECENT_CAPACITY
    max_stop_tokens: int = 16
    stage1_mode: str = STAGE1_MODE_FUSED_PDL
    enable_pdl: bool = True
    use_f16x2_lut: bool = True
    eps: float = 1e-6
    add_one: bool = True
    renormalize: bool = True
    full_attn_stride: int = QWEN4_FULL_ATTN_STRIDE
    arch: str = ARCH_RTX5090
    receipt_dir: str | None = None

    def __post_init__(self) -> None:
        if int(self.num_layers) < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers!r}")
        if int(self.hidden_size) < 2 or (int(self.hidden_size) % 2) != 0:
            raise ValueError(f"hidden_size must be positive and even, got {self.hidden_size!r}")
        if int(self.hc_streams) < 1:
            raise ValueError(f"hc_streams must be >= 1, got {self.hc_streams!r}")
        if int(self.num_experts) < 1 or int(self.top_k) < 1 or int(self.top_k) > int(self.num_experts):
            raise ValueError(
                f"Invalid MoE routing: top_k={self.top_k!r}, num_experts={self.num_experts!r}"
            )
        if int(self.moe_intermediate) < 2 or (int(self.moe_intermediate) % 2) != 0:
            raise ValueError(
                f"moe_intermediate must be positive and even, got {self.moe_intermediate!r}"
            )
        if int(self.dn_h_v) < int(self.dn_h_k) or (int(self.dn_h_v) % int(self.dn_h_k)) != 0:
            raise ValueError(f"dn_h_v ({self.dn_h_v}) must be a multiple of dn_h_k ({self.dn_h_k})")
        if int(self.attn_rot_dim) > int(self.attn_head_dim) or (int(self.attn_rot_dim) % 2) != 0:
            raise ValueError(
                f"attn_rot_dim ({self.attn_rot_dim}) must be even and <= attn_head_dim ({self.attn_head_dim})"
            )
        if self.stage1_mode not in _STAGE1_MODES:
            raise ValueError(f"stage1_mode must be in {sorted(_STAGE1_MODES)}, got {self.stage1_mode!r}")
        if not math.isfinite(float(self.eps)) or float(self.eps) <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {self.eps!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": int(self.num_layers),
            "hidden_size": int(self.hidden_size),
            "hc_streams": int(self.hc_streams),
            "num_experts": int(self.num_experts),
            "top_k": int(self.top_k),
            "moe_intermediate": int(self.moe_intermediate),
            "shared_intermediate": int(self.shared_intermediate),
            "dn_h_k": int(self.dn_h_k),
            "dn_h_v": int(self.dn_h_v),
            "dn_d_k": int(self.dn_d_k),
            "dn_d_v": int(self.dn_d_v),
            "attn_h_q": int(self.attn_h_q),
            "attn_h_kv": int(self.attn_h_kv),
            "attn_head_dim": int(self.attn_head_dim),
            "attn_rot_dim": int(self.attn_rot_dim),
            "max_kv_len": int(self.max_kv_len),
            "vocab_size": int(self.vocab_size),
            "burst_size": int(self.burst_size),
            "stage1_mode": str(self.stage1_mode),
            "enable_pdl": bool(self.enable_pdl),
            "use_f16x2_lut": bool(self.use_f16x2_lut),
            "arch": str(self.arch),
        }


@dataclass
class HotLoopLayerPlan:
    """Static, zero-alloc per-layer weight, state, and `.cubin` dispatch plan."""

    layer_idx: int
    layer_kind: str
    stage1_mode: str = STAGE1_MODE_FUSED_PDL
    down_mode: str = DOWN_MODE_PDL_SWIGLU

    # Stage 1: HC 4-stream RMSNorm + Router Top-K + Tier LUT
    norm_weight: Any = None             # (S * D,) or (S, D) float32
    router_weight: Any = None           # (E, D) bfloat16 or float32
    router_bias: Any | None = None      # (E,) optional
    router_fp8_weight: Any | None = None  # (E, D) uint8 for split_superopt Stage 1
    router_fp8_scale: Any | None = None   # (E,) float32 for split_superopt Stage 1
    tier_lut: Any | None = None         # (E,) int32
    hc_mix_weights: Any | None = None
    hc_mix_mode: int = 0

    # Stage 2a: DeltaNet (`layer_kind == "deltanet"`)
    dn_k: Any | None = None             # (1, H_k, D_k) float32
    dn_v: Any | None = None             # (1, H_v, D_v) float32
    dn_g: Any | None = None             # (1, H_v) float32
    dn_beta: Any | None = None          # (1, H_v) float32
    dn_z: Any | None = None             # (1, H_v, D_v) float32
    dn_state: Any | None = None         # (1, H_v, D_v, D_k) float32 (mutated in-place)
    dn_scale: float = 1.0

    # Stage 2b: Full-Attn (`layer_kind == "full_attn"`)
    attn_k_in: Any | None = None        # (1, 1, H_kv, D_head) float32
    attn_v_in: Any | None = None        # (1, 1, H_kv, D_head) float32
    attn_q_norm_w: Any | None = None    # (D_head,) float32
    attn_k_norm_w: Any | None = None    # (D_head,) float32
    rope_cos: Any | None = None         # (max_kv_len, rot_dim) float32
    rope_sin: Any | None = None         # (max_kv_len, rot_dim) float32
    k_cache: Any | None = None          # (1, H_kv, max_kv_len, D_head) float32 (in-place)
    v_cache: Any | None = None          # (1, H_kv, max_kv_len, D_head) float32 (in-place)

    # Stage 3a: Cold MoE LUT-2Bit (Wave 37F/38C) + optional FLAG_ACCUM_OUT Stage-2
    gate_stage1: Any | None = None          # PackedLUT2BitMoEExpertPool
    gate_stage2: Any | None = None          # PackedLUT2BitMoEExpertPool | None
    up_stage1: Any | None = None            # PackedLUT2BitMoEExpertPool
    up_stage2: Any | None = None            # PackedLUT2BitMoEExpertPool | None
    down_lut2_stage1: Any | None = None     # PackedLUT2BitMoEExpertPool | None
    down_lut2_stage2: Any | None = None     # PackedLUT2BitMoEExpertPool | None
    stage1_slot_lut: Any | None = None      # (E,) int32, None = identity
    stage2_slot_lut: Any | None = None      # (E,) int32, -1 = Stage-1 only (instant L_EXIT)

    # Stage 3b: Warm/Hero FP8 Split-K (Wave 37A `.hlxb` `hlx_evo_fp8_splitk_gemv_f32`)
    shared_up_fp8: Any | None = None        # (I_shared, D) uint8
    shared_up_scale: Any | None = None      # (I_shared,) float32
    shared_up_bias: Any | None = None       # (I_shared,) float32 | None
    shared_down_fp8: Any | None = None      # (D, I_shared) uint8
    shared_down_scale: Any | None = None    # (D,) float32
    shared_down_bias: Any | None = None     # (D,) float32 | None

    # Stage 4: Wave 38A PDL `hlx_fused_swiglu_down_residual_f32`
    down_fp8_weights: Any | None = None     # (E_bank, D, I) uint8
    down_fp8_scales: Any | None = None      # (E_bank, D) float32
    down_slot_lut: Any | None = None        # (E,) int32, None = identity
    res_gate: Any | None = None             # optional (S,) float32
    res_gate_mode: int = 0                  # RES_GATE_DIRECT

    def __post_init__(self) -> None:
        if self.layer_kind not in _LAYER_KINDS:
            raise ValueError(f"layer_kind must be in {sorted(_LAYER_KINDS)}, got {self.layer_kind!r}")
        if self.stage1_mode not in _STAGE1_MODES:
            raise ValueError(f"stage1_mode must be in {sorted(_STAGE1_MODES)}, got {self.stage1_mode!r}")
        if self.down_mode not in _DOWN_MODES:
            raise ValueError(f"down_mode must be in {sorted(_DOWN_MODES)}, got {self.down_mode!r}")

    def unique_tensor_bytes(self, seen_ptrs: set[int] | None = None) -> int:
        """Return exact unique device/host bytes owned by this layer (deduplicating shared weights)."""
        seen = seen_ptrs if seen_ptrs is not None else set()
        total = 0

        def _acc_tensor(t: Any) -> None:
            nonlocal total
            if t is None:
                return
            if _is_torch_tensor(t):
                ptr = int(t.data_ptr())
                if ptr not in seen:
                    seen.add(ptr)
                    total += _tensor_nbytes(t)
            elif hasattr(t, "nbytes"):
                tid = id(t)
                if tid not in seen:
                    seen.add(tid)
                    total += int(t.nbytes)

        def _acc_pool(p: Any) -> None:
            if p is None:
                return
            for attr in ("codes_u32", "scales", "codebooks", "codebooks_f16x2"):
                _acc_tensor(getattr(p, attr, None))

        for attr in (
            "norm_weight",
            "router_weight",
            "router_bias",
            "router_fp8_weight",
            "router_fp8_scale",
            "tier_lut",
            "hc_mix_weights",
            "dn_k",
            "dn_v",
            "dn_g",
            "dn_beta",
            "dn_z",
            "dn_state",
            "attn_k_in",
            "attn_v_in",
            "attn_q_norm_w",
            "attn_k_norm_w",
            "rope_cos",
            "rope_sin",
            "k_cache",
            "v_cache",
            "stage1_slot_lut",
            "stage2_slot_lut",
            "shared_up_fp8",
            "shared_up_scale",
            "shared_up_bias",
            "shared_down_fp8",
            "shared_down_scale",
            "shared_down_bias",
            "down_fp8_weights",
            "down_fp8_scales",
            "down_slot_lut",
            "res_gate",
        ):
            _acc_tensor(getattr(self, attr, None))
        for p_attr in (
            "gate_stage1",
            "gate_stage2",
            "up_stage1",
            "up_stage2",
            "down_lut2_stage1",
            "down_lut2_stage2",
        ):
            _acc_pool(getattr(self, p_attr, None))
        return total


class HotLoopScratchpad:
    """Zero-allocation static activation scratchpad with 100.0% `data_ptr()` invariance.

    Preallocates EVERY intermediate buffer across Stages 1..5 ONCE before `CUDAGraph`
    capture so every kernel launch inside the captured 40-layer loop reads and writes
    compile-time-fixed device addresses with ZERO heap allocations and ZERO address drift.
    """

    def __init__(
        self,
        config: HotLoopConfig,
        *,
        device: Any = "cpu",
        max_fp8_split_k: int = 16,
    ) -> None:
        torch = _get_torch()
        self.config = config
        self.device = torch.device(device)
        d = int(config.hidden_size)
        s = int(config.hc_streams)
        e = int(config.num_experts)
        k = int(config.top_k)
        i_moe = int(config.moe_intermediate)
        i_sh = int(config.shared_intermediate)
        v = int(config.vocab_size)
        max_sk = max(1, int(max_fp8_split_k))
        max_fp8_n = max(d, i_sh, v, e)

        # Stage 1 & 4 ping-pong 4-stream HC buffers (16-byte aligned for v4.f32)
        self.hc_buf_a = torch.zeros((1, s, d), dtype=torch.float32, device=self.device).contiguous()
        self.hc_buf_b = torch.zeros((1, s, d), dtype=torch.float32, device=self.device).contiguous()
        self.hc_normed = torch.zeros((1, s, d), dtype=torch.float32, device=self.device).contiguous()
        self.normed_hidden = torch.zeros((1, d), dtype=torch.float32, device=self.device).contiguous()
        self.router_logits = torch.zeros((1, e), dtype=torch.float32, device=self.device).contiguous()
        self.topk_weights = torch.zeros((1, k), dtype=torch.float32, device=self.device).contiguous()
        self.topk_indices = torch.zeros((1, k), dtype=torch.int32, device=self.device).contiguous()
        self.topk_tiers = torch.zeros((1, k), dtype=torch.int32, device=self.device).contiguous()

        # Stage 2 DeltaNet & Full-Attn static activation buffers + shared GPU position cursor
        self.dn_q_scratch = torch.zeros(
            (1, int(config.dn_h_k), int(config.dn_d_k)), dtype=torch.float32, device=self.device
        ).contiguous()
        self.dn_out = torch.zeros(
            (1, int(config.dn_h_v), int(config.dn_d_v)), dtype=torch.float32, device=self.device
        ).contiguous()
        self.attn_q_in_scratch = torch.zeros(
            (1, 1, int(config.attn_h_q), int(config.attn_head_dim)),
            dtype=torch.float32,
            device=self.device,
        ).contiguous()
        self.attn_q_out = torch.zeros(
            (1, int(config.attn_h_q), 1, int(config.attn_head_dim)),
            dtype=torch.float32,
            device=self.device,
        ).contiguous()
        self.pos_buf = torch.zeros((1,), dtype=torch.int64, device=self.device).contiguous()

        # Stage 3 Cold MoE LUT-2Bit & slot-mapped GPU expert IDs (zero-alloc index_select targets)
        self.s1_expert_ids = torch.zeros((k,), dtype=torch.int32, device=self.device).contiguous()
        self.s2_expert_ids = torch.full((k,), -1, dtype=torch.int32, device=self.device).contiguous()
        self.down_expert_ids = torch.zeros((1, k), dtype=torch.int32, device=self.device).contiguous()
        self.moe_token_ids = torch.zeros((k,), dtype=torch.int32, device=self.device).contiguous()
        self.moe_down_token_ids = torch.arange(k, dtype=torch.int32, device=self.device).contiguous()
        self.moe_gate = torch.zeros((k, i_moe), dtype=torch.float32, device=self.device).contiguous()
        self.moe_up = torch.zeros((k, i_moe), dtype=torch.float32, device=self.device).contiguous()
        self.moe_act = torch.zeros((k, i_moe), dtype=torch.float32, device=self.device).contiguous()
        self.moe_down_out = torch.zeros((k, d), dtype=torch.float32, device=self.device).contiguous()
        self.moe_down_weighted = torch.zeros((k, d), dtype=torch.float32, device=self.device).contiguous()
        self.moe_combined = torch.zeros((1, d), dtype=torch.float32, device=self.device).contiguous()

        # Stage 3b Warm/Hero FP8 Split-K scratch + self-resetting atomic counters (initialized ONCE)
        self.shared_mid = torch.zeros((1, i_sh), dtype=torch.float32, device=self.device).contiguous()
        self.shared_out = torch.zeros((1, d), dtype=torch.float32, device=self.device).contiguous()
        self.fp8_partials = torch.zeros(
            (1, max_sk, max_fp8_n), dtype=torch.float32, device=self.device
        ).contiguous()
        self.fp8_counters = torch.zeros(
            (1, max_fp8_n), dtype=torch.int32, device=self.device
        ).contiguous()

        # Stage 5 Final Hidden & LM-Head Logits
        self.final_hidden = torch.zeros((1, d), dtype=torch.float32, device=self.device).contiguous()
        self.logits = torch.zeros((1, v), dtype=torch.float32, device=self.device).contiguous()

        self._buffer_names: tuple[str, ...] = (
            "hc_buf_a",
            "hc_buf_b",
            "hc_normed",
            "normed_hidden",
            "router_logits",
            "topk_weights",
            "topk_indices",
            "topk_tiers",
            "dn_q_scratch",
            "dn_out",
            "attn_q_in_scratch",
            "attn_q_out",
            "pos_buf",
            "s1_expert_ids",
            "s2_expert_ids",
            "down_expert_ids",
            "moe_token_ids",
            "moe_down_token_ids",
            "moe_gate",
            "moe_up",
            "moe_act",
            "moe_down_out",
            "moe_down_weighted",
            "moe_combined",
            "shared_mid",
            "shared_out",
            "fp8_partials",
            "fp8_counters",
            "final_hidden",
            "logits",
        )

    def snapshot_data_ptrs(self) -> dict[str, int]:
        """Return `{buffer_name: data_ptr()}` for every static scratchpad tensor."""
        return {name: int(getattr(self, name).data_ptr()) for name in self._buffer_names}

    def verify_data_ptrs_invariant(
        self,
        expected: Mapping[str, int],
        *,
        raise_on_drift: bool = True,
    ) -> bool:
        """Verify 100.0% `data_ptr()` invariance against `expected` (fail-closed if requested)."""
        current = self.snapshot_data_ptrs()
        drifted: dict[str, tuple[int, int]] = {}
        for name, old_ptr in expected.items():
            cur_ptr = current.get(name, -1)
            if int(cur_ptr) != int(old_ptr):
                drifted[name] = (int(old_ptr), int(cur_ptr))
        if drifted:
            if raise_on_drift:
                raise HotLoopAddressDriftError(
                    f"Scratchpad data_ptr() drift detected across capture/replay: {drifted}"
                )
            return False
        return True

    @property
    def total_bytes(self) -> int:
        """Total device/host bytes occupied by this static scratchpad."""
        return sum(_tensor_nbytes(getattr(self, name)) for name in self._buffer_names)


# =============================================================================
# Section 2: Wave 37A `.hlxb` Superoptimized Kernel Registry & Fast Launcher
# =============================================================================
@dataclass(frozen=True)
class LoadedSuperoptKernelRecord:
    """Metadata for one Wave 37A `.hlxb`-compiled zero-spill Blackwell `.cubin`."""

    kernel_name: str
    entry_name: str
    arch: str
    genome_label: str
    registers: int
    smem_bytes: int
    lmem_bytes: int
    zero_spill: bool
    receipt_path: str | None
    receipt_speedup_x: float
    from_hlxb_receipt: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "entry_name": self.entry_name,
            "arch": self.arch,
            "genome_label": self.genome_label,
            "registers": self.registers,
            "smem_bytes": self.smem_bytes,
            "lmem_bytes": self.lmem_bytes,
            "zero_spill": self.zero_spill,
            "receipt_path": self.receipt_path,
            "receipt_speedup_x": round(float(self.receipt_speedup_x), 3),
            "from_hlxb_receipt": self.from_hlxb_receipt,
        }


class SuperoptHLXBRegistry:
    """Loads tamper-evident Wave 37A `.hlxb` receipts and dispatches zero-alloc `.cubin` kernels."""

    def __init__(
        self,
        *,
        arch: str = ARCH_RTX5090,
        receipt_dir: str | Path | None = None,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.arch: str = str(arch).strip().lower()
        self.silicon_profile: str = _profile_for_arch(self.arch)
        self.receipt_dir: Path | None = _discover_receipt_dir(receipt_dir)
        self._ptxas_path = ptxas_path
        self._cache_dir = cache_dir
        self._lock = threading.RLock()
        self._superopt: Any = None
        self._executor: Any = None
        self._genomes: dict[str, Any] = {}
        self._receipt_meta: dict[str, tuple[str | None, float, bool]] = {}
        self._compiled: dict[tuple[str, str], Any] = {}
        self._loaded: dict[tuple[str, str, int], Any] = {}
        self._records: dict[str, LoadedSuperoptKernelRecord] = {}
        self._arg_packs: dict[str, tuple[tuple[Any, ...], Any]] = {}

    def _ensure_tools(self) -> tuple[Any, Any]:
        if self._superopt is None or self._executor is None:
            from .hlx_blackwell_fused_transformer_cubins import DualOSFastDriverExecutor
            from .hlx_evolutionary_ptx_superopt import HLXEvolutionaryPTXSuperoptimizer

            self._superopt = HLXEvolutionaryPTXSuperoptimizer(
                ptxas_path=self._ptxas_path,
                cache_dir=self._cache_dir,
                receipt_dir=self.receipt_dir,
                default_arch=self.arch,
            )
            self._executor = DualOSFastDriverExecutor(assembler=self._superopt.assembler)
        return self._superopt, self._executor

    def _get_arg_pack(self, key: str, types: Sequence[Any]) -> tuple[tuple[Any, ...], Any]:
        pack = self._arg_packs.get(key)
        if pack is not None:
            return pack
        cells = tuple(tp(0) for tp in types)
        ptrs = (ctypes.c_void_p * len(cells))(
            *(ctypes.c_void_p(ctypes.addressof(c)) for c in cells)
        )
        pack = (cells, ptrs)
        self._arg_packs[key] = pack
        return pack

    def resolve_genome(self, kernel_name: str, *, arch: str | None = None) -> Any:
        """Load winning `PTXScheduleGenome` from `.hlxb` receipt if present, else tuned Blackwell fallback."""
        from .hlx_evolutionary_ptx_superopt import (
            PTXScheduleGenome,
            canonicalize_kernel_name,
            decode_schedule_receipt_hlxb,
        )

        canon = canonicalize_kernel_name(kernel_name)
        with self._lock:
            if canon in self._genomes:
                return self._genomes[canon]

        eff_arch = str(arch or self.arch).strip().lower()
        prof = _profile_for_arch(eff_arch)
        found_genome: Any = None
        found_path: str | None = None
        found_speedup: float = 1.0
        from_receipt = False

        if self.receipt_dir is not None:
            prof_dir = self.receipt_dir / prof
            if prof_dir.is_dir():
                for cand in sorted(prof_dir.glob(f"{canon}__*.hlxb")):
                    try:
                        rec = decode_schedule_receipt_hlxb(
                            cand.read_bytes(), expected_silicon_profile=prof
                        )
                        found_genome = rec.winning_genome
                        found_path = str(cand)
                        found_speedup = float(rec.speedup_x)
                        from_receipt = True
                        break
                    except Exception:
                        continue

        if found_genome is None:
            # Proven RTX 5090 / DGX Spark zero-spill fallback schedules
            if canon == "deltanet_step":
                found_genome = PTXScheduleGenome(
                    kernel_name="deltanet_step",
                    unroll_factor=2,
                    vec_width=4,
                    split_k=1,
                    threads_per_block=256,
                    maxrregcount=None,
                    cache_op="cs",
                    l2_prefetch="256B",
                )
            elif canon == "fp8_splitk_gemv":
                found_genome = PTXScheduleGenome(
                    kernel_name="fp8_splitk_gemv",
                    unroll_factor=2,
                    vec_width=4,
                    split_k=8 if eff_arch in ("sm_120a", "sm_120") else 4,
                    threads_per_block=128,
                    maxrregcount=None,
                    cache_op="ca",
                    l2_prefetch="128B",
                )
            elif canon == "hc_4stream_rmsnorm":
                found_genome = PTXScheduleGenome(
                    kernel_name="hc_4stream_rmsnorm",
                    unroll_factor=2,
                    vec_width=4,
                    split_k=1,
                    threads_per_block=256,
                    maxrregcount=None,
                    cache_op="cs",
                    l2_prefetch="256B",
                )
            else:
                found_genome = PTXScheduleGenome(
                    kernel_name="fused_silu_mul",
                    unroll_factor=1,
                    vec_width=1,
                    split_k=1,
                    threads_per_block=256,
                    maxrregcount=64,
                    cache_op="cg",
                    l2_prefetch="none",
                )

        with self._lock:
            self._genomes[canon] = found_genome
            self._receipt_meta[canon] = (found_path, found_speedup, from_receipt)
        return found_genome

    def ensure_loaded(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        device_ordinal: int = 0,
    ) -> tuple[Any, Any]:
        """Compile (with 0 B spill gate) & load the Wave 37A `.hlxb` kernel; returns `(genome, loaded)`."""
        from .hlx_evolutionary_ptx_superopt import canonicalize_kernel_name

        canon = canonicalize_kernel_name(kernel_name)
        eff_arch = str(arch or self.arch).strip().lower()
        key = (canon, eff_arch, int(device_ordinal))
        genome = self.resolve_genome(canon, arch=eff_arch)
        with self._lock:
            existing = self._loaded.get(key)
            if existing is not None:
                return genome, existing

        superopt, executor = self._ensure_tools()
        ckey = (canon, eff_arch)
        with self._lock:
            art = self._compiled.get(ckey)
        if art is None:
            art = superopt.compile_genome(
                genome, arch=eff_arch, enforce_zero_spill=True, use_cache=True
            )
            with self._lock:
                self._compiled[ckey] = art
        loaded = executor.load_cubin(art, kernel_name=genome.entry_name, device_ordinal=int(device_ordinal))
        r_path, r_spd, from_rec = self._receipt_meta.get(canon, (None, 1.0, False))
        record = LoadedSuperoptKernelRecord(
            kernel_name=canon,
            entry_name=genome.entry_name,
            arch=eff_arch,
            genome_label=genome.short_label(),
            registers=int(art.stats.registers),
            smem_bytes=int(art.stats.smem_bytes),
            lmem_bytes=int(art.stats.lmem_bytes),
            zero_spill=bool(art.stats.zero_spill),
            receipt_path=r_path,
            receipt_speedup_x=r_spd,
            from_hlxb_receipt=from_rec,
        )
        with self._lock:
            self._loaded[key] = loaded
            self._records[canon] = record
        return genome, loaded

    def warmup_all(self, *, device_ordinal: int = 0, arch: str | None = None) -> dict[str, LoadedSuperoptKernelRecord]:
        """Pre-compile and load all 4 Wave 37A `.hlxb` superoptimized `.cubin` kernels before capture."""
        for name in ("deltanet_step", "fp8_splitk_gemv", "hc_4stream_rmsnorm", "fused_silu_mul"):
            self.ensure_loaded(name, arch=arch, device_ordinal=device_ordinal)
        with self._lock:
            return dict(self._records)

    def records_summary(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: v.to_dict() for k, v in self._records.items()}

    def _stream_handle(self, stream: int | None) -> int:
        if stream is not None:
            return int(stream)
        _, executor = self._ensure_tools()
        return executor.resolve_active_cuda_stream(None)

    def launch_deltanet_step(
        self,
        q: Any,
        k: Any,
        v: Any,
        g: Any,
        beta: Any,
        z: Any,
        state: Any,
        out: Any,
        *,
        eps: float = 1e-6,
        scale: float = 1.0,
        stream: int | None = None,
        synchronize: bool = False,
    ) -> None:
        """Zero-alloc direct `cuLaunchKernel` dispatch of Wave 37A `.hlxb` `hlx_evo_deltanet_step_f32`."""
        _, executor = self._ensure_tools()
        dev_ord = int(q.device.index or 0)
        genome, loaded = self.ensure_loaded("deltanet_step", device_ordinal=dev_ord)
        b_d, h_k, d_k = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        h_v, d_v = int(v.shape[1]), int(v.shape[2])
        rows_per_cta = int(genome.warps_per_cta) * int(genome.split_k)
        grid_x = max(1, (d_v + rows_per_cta - 1) // rows_per_cta)

        cells, ptrs = self._get_arg_pack(
            "evo_deltanet_step",
            (
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
            ),
        )
        cells[0].value = int(q.data_ptr())
        cells[1].value = int(k.data_ptr())
        cells[2].value = int(v.data_ptr())
        cells[3].value = int(g.data_ptr())
        cells[4].value = int(beta.data_ptr())
        cells[5].value = int(z.data_ptr())
        cells[6].value = int(state.data_ptr())
        cells[7].value = int(out.data_ptr())
        cells[8].value = b_d
        cells[9].value = h_k
        cells[10].value = h_v
        cells[11].value = d_k
        cells[12].value = d_v
        cells[13].value = float(eps)
        cells[14].value = float(scale)

        executor.launch_fast(
            loaded,
            grid_x,
            b_d * h_v,
            1,
            int(genome.threads_per_block),
            1,
            1,
            ptrs,
            self._stream_handle(stream),
            synchronize=synchronize,
        )

    def launch_fp8_splitk_gemv(
        self,
        x: Any,
        w_fp8: Any,
        w_scale: Any,
        bias: Any | None,
        partials: Any,
        counters: Any,
        y: Any,
        *,
        stream: int | None = None,
        synchronize: bool = False,
    ) -> None:
        """Zero-alloc direct `cuLaunchKernel` dispatch of Wave 37A `.hlxb` `hlx_evo_fp8_splitk_gemv_f32`."""
        _, executor = self._ensure_tools()
        dev_ord = int(x.device.index or 0)
        genome, loaded = self.ensure_loaded("fp8_splitk_gemv", device_ordinal=dev_ord)
        n_d, k_d = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        m_d = int(x.numel()) // k_d
        sk = int(genome.split_k)
        req_align = 16 if genome.vec_width == 4 else (8 if genome.vec_width == 2 else 1)
        raw_chunk = (k_d + sk - 1) // sk
        k_chunk = (
            ((raw_chunk + req_align - 1) // req_align) * req_align
            if req_align > 1
            else max(1, raw_chunk)
        )
        vec_aligned = (
            1
            if (
                req_align <= 1
                or (
                    (k_d % req_align) == 0
                    and (k_chunk % req_align) == 0
                    and (int(x.data_ptr()) & 15) == 0
                    and (int(w_fp8.data_ptr()) & 15) == 0
                )
            )
            else 0
        )
        grid_n = max(1, (n_d + int(genome.warps_per_cta) - 1) // int(genome.warps_per_cta))

        cells, ptrs = self._get_arg_pack(
            "evo_fp8_splitk_gemv",
            (
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ),
        )
        cells[0].value = int(x.data_ptr())
        cells[1].value = int(w_fp8.data_ptr())
        cells[2].value = int(w_scale.data_ptr())
        cells[3].value = int(bias.data_ptr()) if bias is not None else 0
        cells[4].value = int(partials.data_ptr())
        cells[5].value = int(counters.data_ptr())
        cells[6].value = int(y.data_ptr())
        cells[7].value = m_d
        cells[8].value = n_d
        cells[9].value = k_d
        cells[10].value = sk
        cells[11].value = k_chunk
        cells[12].value = vec_aligned

        executor.launch_fast(
            loaded,
            grid_n,
            sk,
            m_d,
            int(genome.threads_per_block),
            1,
            1,
            ptrs,
            self._stream_handle(stream),
            synchronize=synchronize,
        )

    def launch_hc_4stream_rmsnorm(
        self,
        x: Any,
        weight: Any,
        out: Any,
        *,
        eps: float = 1e-6,
        add_one: bool = True,
        w_per_stream: bool = True,
        stream: int | None = None,
        synchronize: bool = False,
    ) -> None:
        """Zero-alloc direct `cuLaunchKernel` dispatch of Wave 37A `.hlxb` `hlx_evo_hc_4stream_rmsnorm_f32`."""
        _, executor = self._ensure_tools()
        dev_ord = int(x.device.index or 0)
        genome, loaded = self.ensure_loaded("hc_4stream_rmsnorm", device_ordinal=dev_ord)
        n_t, n_s, h_d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        grid_y = max(1, (n_t + int(genome.split_k) - 1) // int(genome.split_k))

        cells, ptrs = self._get_arg_pack(
            "evo_hc_4stream_rmsnorm",
            (
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
            ),
        )
        cells[0].value = int(x.data_ptr())
        cells[1].value = int(weight.data_ptr())
        cells[2].value = int(out.data_ptr())
        cells[3].value = n_t
        cells[4].value = n_s
        cells[5].value = h_d
        cells[6].value = float(eps)
        cells[7].value = 1 if add_one else 0
        cells[8].value = 1 if w_per_stream else 0

        executor.launch_fast(
            loaded,
            n_s,
            grid_y,
            1,
            int(genome.threads_per_block),
            1,
            1,
            ptrs,
            self._stream_handle(stream),
            synchronize=synchronize,
        )

    def launch_fused_silu_mul(
        self,
        gate: Any,
        up: Any,
        out: Any,
        *,
        stream: int | None = None,
        synchronize: bool = False,
    ) -> None:
        """Zero-alloc direct `cuLaunchKernel` dispatch of Wave 37A `.hlxb` `hlx_evo_fused_silu_mul_f32`."""
        _, executor = self._ensure_tools()
        dev_ord = int(gate.device.index or 0)
        genome, loaded = self.ensure_loaded("fused_silu_mul", device_ordinal=dev_ord)
        n_d = int(gate.numel())
        n_vec = max(1, n_d // int(genome.vec_width))
        work_items = (n_vec + int(genome.unroll_factor) - 1) // int(genome.unroll_factor)
        denom = int(genome.threads_per_block) * int(genome.split_k)
        grid_x = max(1, (work_items + denom - 1) // denom)

        cells, ptrs = self._get_arg_pack(
            "evo_fused_silu_mul",
            (ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32),
        )
        cells[0].value = int(gate.data_ptr())
        cells[1].value = int(up.data_ptr())
        cells[2].value = int(out.data_ptr())
        cells[3].value = n_d

        executor.launch_fast(
            loaded,
            grid_x,
            1,
            1,
            int(genome.threads_per_block),
            1,
            1,
            ptrs,
            self._stream_handle(stream),
            synchronize=synchronize,
        )

    def close(self) -> None:
        if self._executor is not None and hasattr(self._executor, "close"):
            self._executor.close()
        if self._superopt is not None and hasattr(self._superopt, "close"):
            self._superopt.close()


# =============================================================================
# Section 3: Independent End-to-End FP64 Reference Engine (Zero-IQ-Loss Oracle)
# =============================================================================
def _fp64_silu(x: "np.ndarray") -> "np.ndarray":
    np = _get_numpy()
    xc = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-xc))


def _dequant_lut2_pool_fp64(pool: Any, *, use_f16_codebook: bool = True) -> "np.ndarray":
    """Exact FP64 dequantization of an entire `(E, N, K)` `PackedLUT2BitMoEExpertPool`."""
    from .blackwell_lut_tensorcore_gemm import (
        _unpack_codebook_f16x2_to_f64,
        unpack_pair_indices_u32,
    )

    np = _get_numpy()
    e_cnt = int(pool.num_experts)
    n_rows = int(pool.n_rows)
    k_cols = int(pool.k_cols)
    n_pairs = k_cols // 2
    g_sz = int(pool.group_size)
    n_groups = int(pool.n_groups)
    w_all = np.empty((e_cnt, n_rows, k_cols), dtype=np.float64)
    sc_all = _to_f64_np(pool.scales)
    cb_src = pool.codebooks_f16x2 if use_f16_codebook else pool.codebooks
    cb_all = _unpack_codebook_f16x2_to_f64(cb_src) if use_f16_codebook else _to_f64_np(cb_src)
    for eid in range(e_cnt):
        cb_e = cb_all[eid] if pool.codebook_per_expert else cb_all[0]
        idx = unpack_pair_indices_u32(pool.codes_u32[eid], n_pairs)
        w_unit = cb_e[idx].reshape(n_rows, k_cols)
        sc_e = sc_all[eid]
        for g in range(n_groups):
            c0 = g * g_sz
            c1 = min(c0 + g_sz, k_cols)
            w_all[eid, :, c0:c1] = w_unit[:, c0:c1] * sc_e[:, g : g + 1]
    return w_all


def _fp64_lut2_batched_pool(
    x_2d: "np.ndarray",
    pool: Any,
    expert_ids: "np.ndarray",
    token_ids: "np.ndarray",
    *,
    use_f16_codebook: bool = True,
    dequant_cache: dict[Any, Any] | None = None,
) -> "np.ndarray":
    """Independent FP64 batched LUT-2Bit GEMV for `(M_slots, N)` with `-1 -> 0` skipping."""
    np = _get_numpy()
    m_slots = int(expert_ids.shape[0])
    n_rows = int(pool.n_rows)
    out = np.zeros((m_slots, n_rows), dtype=np.float64)
    valid_mask = (expert_ids >= 0) & (token_ids >= 0)
    if not bool(np.any(valid_mask)):
        return out

    cache_key = ("lut2", id(pool.codes_u32), bool(use_f16_codebook))
    if dequant_cache is not None and cache_key in dequant_cache:
        w_all = dequant_cache[cache_key]
    else:
        w_all = _dequant_lut2_pool_fp64(pool, use_f16_codebook=use_f16_codebook)
        if dequant_cache is not None:
            dequant_cache[cache_key] = w_all

    x64 = np.asarray(x_2d, dtype=np.float64)
    if x64.ndim == 1:
        x64 = x64[None, :]
    for slot_i in range(m_slots):
        eid = int(expert_ids[slot_i])
        tid = int(token_ids[slot_i])
        if eid >= 0 and tid >= 0:
            out[slot_i] = w_all[eid] @ x64[tid]
    return out


def _fp64_fp8_gemv_cached(
    x_2d: "np.ndarray",
    w_fp8: Any,
    w_scale: Any,
    bias: Any | None,
    *,
    dequant_cache: dict[Any, Any] | None = None,
) -> "np.ndarray":
    """Exact FP64 FP8 E4M3fn GEMV with optional per-bank decode caching across virtual hops."""
    from .hlx_evolutionary_ptx_superopt import _get_fp8_e4m3fn_lut

    np = _get_numpy()
    cache_key = ("fp8_2d", id(w_fp8), id(w_scale))
    if dequant_cache is not None and cache_key in dequant_cache:
        w_eff = dequant_cache[cache_key]
    else:
        lut = _get_fp8_e4m3fn_lut().astype(np.float64)
        w_eff = lut[_to_u8_np(w_fp8)] * _to_f64_np(w_scale)[:, None]
        if dequant_cache is not None:
            dequant_cache[cache_key] = w_eff
    x64 = np.asarray(x_2d, dtype=np.float64)
    if x64.ndim == 1:
        x64 = x64[None, :]
    y = x64 @ w_eff.T
    if bias is not None:
        y = y + _to_f64_np(bias)[None, :]
    return y.astype(np.float32)


def reference_hotloop_step_fp64(
    hc_init: Any,
    layers: Sequence[HotLoopLayerPlan],
    config: HotLoopConfig,
    *,
    lm_head_fp8: Any,
    lm_head_scale: Any,
    lm_head_bias: Any | None = None,
    dn_states_in: Mapping[int, "np.ndarray"] | None = None,
    k_caches_in: Mapping[int, "np.ndarray"] | None = None,
    v_caches_in: Mapping[int, "np.ndarray"] | None = None,
    pos_init: int = 0,
    sampler_recent: list[int] | None = None,
    stop_token_ids: Sequence[int] = (),
    repetition_penalty: float = 1.0,
    dequant_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Independent pure-NumPy FP64 end-to-end reference for ALL `L` layers + LM head + sampler."""
    from .blackwell_gpu_sampler_cubin import ref_fused_reppen_argmax_stop_f32
    from .blackwell_persistent_layer_cubin import (
        DOWN_W_FP8_E4M3FN,
        ref_fused_hc_norm_router_topk_f32,
        ref_fused_swiglu_down_residual_f32,
    )
    from .hlx_blackwell_cubin_engine import ref_deltanet_step_f32
    from .hlx_blackwell_fused_transformer_cubins import (
        ref_fused_moe_router_topk_f32,
        ref_fused_qk_rope_kv_scatter_f32,
    )
    from .hlx_evolutionary_ptx_superopt import (
        _get_fp8_e4m3fn_lut,
        ref_hc_4stream_rmsnorm_fp64,
    )

    np = _get_numpy()
    cache = dequant_cache if dequant_cache is not None else {}
    hc_cur = _to_f32_np(hc_init).copy()
    d = int(config.hidden_size)
    k = int(config.top_k)

    # Track mutable states by unique buffer identity so shared virtual hops mirror GPU exactly!
    dn_state_map: dict[int, "np.ndarray"] = {}
    k_cache_map: dict[int, "np.ndarray"] = {}
    v_cache_map: dict[int, "np.ndarray"] = {}
    if dn_states_in is not None:
        dn_state_map.update({int(bid): arr.copy() for bid, arr in dn_states_in.items()})
    if k_caches_in is not None:
        k_cache_map.update({int(bid): arr.copy() for bid, arr in k_caches_in.items()})
    if v_caches_in is not None:
        v_cache_map.update({int(bid): arr.copy() for bid, arr in v_caches_in.items()})

    def _cached_np(tag: str, obj: Any, conv: Any) -> Any:
        if obj is None:
            return None
        key = (tag, id(obj))
        val = cache.get(key)
        if val is None:
            val = conv(obj)
            cache[key] = val
        return val

    last_dn_out: "np.ndarray | None" = None
    last_attn_q_out: "np.ndarray | None" = None
    last_topk_indices: "np.ndarray | None" = None
    per_layer_topk: list["np.ndarray"] = []
    pos_arr = np.array([int(pos_init)], dtype=np.int64)

    for lp in layers:
        nw_np = _cached_np("f32", lp.norm_weight, _to_f32_np)
        rw_np = _cached_np("f32", lp.router_weight, _to_f32_np)
        rb_np = _cached_np("f32", lp.router_bias, _to_f32_np)
        tlut_np = _cached_np("i32", lp.tier_lut, _to_i32_np)

        # ---- Stage 1 ----
        if lp.stage1_mode == STAGE1_MODE_SPLIT_SUPEROPT and lp.router_fp8_weight is not None:
            hc_norm = ref_hc_4stream_rmsnorm_fp64(
                hc_cur,
                nw_np,
                eps=config.eps,
                add_one=config.add_one,
                w_per_stream=int(nw_np.size) == int(config.hc_streams) * d,
            )
            normed_hidden = np.mean(hc_norm.astype(np.float64), axis=1).astype(np.float32)  # (1, D)
            r_logits = _fp64_fp8_gemv_cached(
                normed_hidden,
                lp.router_fp8_weight,
                lp.router_fp8_scale,
                lp.router_bias,
                dequant_cache=cache,
            )
            tw, tidx, _ttier = ref_fused_moe_router_topk_f32(
                r_logits,
                top_k=k,
                renormalize=config.renormalize,
                tier_lut=tlut_np,
                idx_dtype="int32",
            )
        else:
            tw, tidx, _ttier, normed_hidden = ref_fused_hc_norm_router_topk_f32(
                hc_cur,
                nw_np,
                rw_np,
                num_streams=config.hc_streams,
                mix_weights=_cached_np("f32", lp.hc_mix_weights, _to_f32_np),
                mix_mode=lp.hc_mix_mode,
                router_bias=rb_np,
                tier_lut=tlut_np,
                top_k=k,
                eps=config.eps,
                add_one=config.add_one,
                renormalize=config.renormalize,
                idx_dtype="int32",
                return_hidden=True,
            )
        tw_np = _to_f32_np(tw)
        tidx_np = _to_i32_np(tidx)
        nh_np = _to_f32_np(normed_hidden).reshape(1, d)
        last_topk_indices = tidx_np.copy()
        per_layer_topk.append(tidx_np.reshape(-1).copy())

        # ---- Stage 2 ----
        if lp.layer_kind == LAYER_KIND_DELTANET and lp.dn_state is not None:
            st_key = int(lp.dn_state.data_ptr()) if _is_torch_tensor(lp.dn_state) else id(lp.dn_state)
            if st_key not in dn_state_map:
                dn_state_map[st_key] = _to_f32_np(lp.dn_state).copy()
            dn_need = int(config.dn_h_k) * int(config.dn_d_k)
            if dn_need <= d:
                q_dn = nh_np[:, :dn_need].reshape(1, int(config.dn_h_k), int(config.dn_d_k))
            else:
                q_dn = np.zeros((1, int(config.dn_h_k), int(config.dn_d_k)), dtype=np.float32)
            dn_y, dn_st_new = ref_deltanet_step_f32(
                q_dn,
                _cached_np("f32", lp.dn_k, _to_f32_np),
                _cached_np("f32", lp.dn_v, _to_f32_np),
                _cached_np("f32", lp.dn_g, _to_f32_np),
                _cached_np("f32", lp.dn_beta, _to_f32_np),
                _cached_np("f32", lp.dn_z, _to_f32_np),
                dn_state_map[st_key],
                eps=config.eps,
                scale=lp.dn_scale,
                in_place=True,
            )
            dn_state_map[st_key] = dn_st_new
            last_dn_out = dn_y
        elif lp.layer_kind == LAYER_KIND_FULL_ATTN and lp.k_cache is not None:
            kc_key = int(lp.k_cache.data_ptr()) if _is_torch_tensor(lp.k_cache) else id(lp.k_cache)
            if kc_key not in k_cache_map:
                k_cache_map[kc_key] = _to_f32_np(lp.k_cache).copy()
            vc_arr = None
            if lp.v_cache is not None:
                vc_key = int(lp.v_cache.data_ptr()) if _is_torch_tensor(lp.v_cache) else id(lp.v_cache)
                if vc_key not in v_cache_map:
                    v_cache_map[vc_key] = _to_f32_np(lp.v_cache).copy()
                vc_arr = v_cache_map[vc_key]
            q_need = int(config.attn_h_q) * int(config.attn_head_dim)
            if q_need <= d:
                q_att = nh_np[:, :q_need].reshape(1, 1, int(config.attn_h_q), int(config.attn_head_dim))
            else:
                q_att = np.zeros((1, 1, int(config.attn_h_q), int(config.attn_head_dim)), dtype=np.float32)
            q_out_ref = ref_fused_qk_rope_kv_scatter_f32(
                q_att,
                _cached_np("f32", lp.attn_k_in, _to_f32_np),
                _cached_np("f32", lp.rope_cos, _to_f32_np),
                _cached_np("f32", lp.rope_sin, _to_f32_np),
                pos_arr,
                k_cache_map[kc_key],
                v_in=_cached_np("f32", lp.attn_v_in, _to_f32_np),
                v_cache=vc_arr,
                q_norm_weight=_cached_np("f32", lp.attn_q_norm_w, _to_f32_np),
                k_norm_weight=_cached_np("f32", lp.attn_k_norm_w, _to_f32_np),
                eps=config.eps,
                add_one=config.add_one,
                layout="bthd",
            )
            last_attn_q_out = _to_f32_np(q_out_ref)

        # ---- Stage 3: Cold MoE LUT-2Bit (gate + up + Stage-2 FLAG_ACCUM_OUT) + Warm FP8 ----
        eids_1d = tidx_np.reshape(-1)
        s1_lut_np = _cached_np("i32", lp.stage1_slot_lut, _to_i32_np)
        s2_lut_np = _cached_np("i32", lp.stage2_slot_lut, _to_i32_np)
        s1_eids = s1_lut_np[eids_1d] if s1_lut_np is not None else eids_1d
        s2_eids = s2_lut_np[eids_1d] if s2_lut_np is not None else np.full_like(eids_1d, -1)
        tok_zeros = np.zeros((k,), dtype=np.int32)

        gate_64 = _fp64_lut2_batched_pool(
            nh_np,
            lp.gate_stage1,
            s1_eids,
            tok_zeros,
            use_f16_codebook=config.use_f16x2_lut,
            dequant_cache=cache,
        )
        if lp.gate_stage2 is not None:
            gate_64 = gate_64 + _fp64_lut2_batched_pool(
                nh_np,
                lp.gate_stage2,
                s2_eids,
                tok_zeros,
                use_f16_codebook=config.use_f16x2_lut,
                dequant_cache=cache,
            )
        up_64 = _fp64_lut2_batched_pool(
            nh_np,
            lp.up_stage1,
            s1_eids,
            tok_zeros,
            use_f16_codebook=config.use_f16x2_lut,
            dequant_cache=cache,
        )
        if lp.up_stage2 is not None:
            up_64 = up_64 + _fp64_lut2_batched_pool(
                nh_np,
                lp.up_stage2,
                s2_eids,
                tok_zeros,
                use_f16_codebook=config.use_f16x2_lut,
                dequant_cache=cache,
            )
        gate_32 = gate_64.astype(np.float32)
        up_32 = up_64.astype(np.float32)

        # Warm/Hero shared-expert FP8 Split-K projections
        shared_out_np: "np.ndarray | None" = None
        if lp.shared_up_fp8 is not None and lp.shared_down_fp8 is not None:
            sh_mid = _fp64_fp8_gemv_cached(
                nh_np,
                lp.shared_up_fp8,
                lp.shared_up_scale,
                lp.shared_up_bias,
                dequant_cache=cache,
            )
            shared_out_np = _fp64_fp8_gemv_cached(
                sh_mid,
                lp.shared_down_fp8,
                lp.shared_down_scale,
                lp.shared_down_bias,
                dequant_cache=cache,
            )

        # ---- Stage 4: PDL SwiGLU+Down+HC Residual OR Cold LUT-2Bit Down ----
        if lp.down_mode == DOWN_MODE_LUT2_COLD and lp.down_lut2_stage1 is not None:
            act_64 = _fp64_silu(gate_32.astype(np.float64)) * up_32.astype(np.float64)
            act_32 = act_64.astype(np.float32)
            slot_seq = np.arange(k, dtype=np.int32)
            down_64 = _fp64_lut2_batched_pool(
                act_32,
                lp.down_lut2_stage1,
                s1_eids,
                slot_seq,
                use_f16_codebook=config.use_f16x2_lut,
                dequant_cache=cache,
            )
            if lp.down_lut2_stage2 is not None:
                down_64 = down_64 + _fp64_lut2_batched_pool(
                    act_32,
                    lp.down_lut2_stage2,
                    s2_eids,
                    slot_seq,
                    use_f16_codebook=config.use_f16x2_lut,
                    dequant_cache=cache,
                )
            moe_comb = np.sum(down_64 * tw_np.reshape(k, 1).astype(np.float64), axis=0, keepdims=True)
            if shared_out_np is not None:
                moe_comb = moe_comb + shared_out_np.astype(np.float64)
            hc_cur = (hc_cur.astype(np.float64) + moe_comb[:, None, :]).astype(np.float32)
        else:
            d_lut_np = _cached_np("i32", lp.down_slot_lut, _to_i32_np)
            d_eids = (
                d_lut_np[eids_1d].reshape(1, k)
                if d_lut_np is not None
                else tidx_np.reshape(1, k)
            )
            # Cache decoded FP8 down bank in FP64 so 320 hops take < 50 ms total
            dw_key = ("fp8_3d_down", id(lp.down_fp8_weights), id(lp.down_fp8_scales))
            if dw_key in cache:
                dw_eff = cache[dw_key]
            else:
                lut = _get_fp8_e4m3fn_lut().astype(np.float64)
                dw_raw = lut[_to_u8_np(lp.down_fp8_weights)]
                if lp.down_fp8_scales is not None:
                    dw_eff = dw_raw * _to_f64_np(lp.down_fp8_scales)[:, :, None]
                else:
                    dw_eff = dw_raw
                cache[dw_key] = dw_eff
            if lp.res_gate is None:
                act_64 = _fp64_silu(gate_32.astype(np.float64)) * up_32.astype(np.float64)
                y_moe = np.zeros((1, d), dtype=np.float64)
                for ki in range(k):
                    eid = int(d_eids[0, ki])
                    if eid >= 0:
                        y_moe[0] += dw_eff[eid] @ (act_64[ki] * float(tw_np[0, ki]))
                if shared_out_np is not None:
                    y_moe = y_moe + shared_out_np.astype(np.float64)
                hc_cur = (hc_cur.astype(np.float64) + y_moe[:, None, :]).astype(np.float32)
            else:
                hc_cur = _to_f32_np(
                    ref_fused_swiglu_down_residual_f32(
                        gate_32.reshape(1, k, int(config.moe_intermediate)),
                        up_32.reshape(1, k, int(config.moe_intermediate)),
                        lp.down_fp8_weights,
                        tw_np,
                        hc_cur,
                        top_k_indices=d_eids,
                        down_scales=lp.down_fp8_scales,
                        down_weight_dtype=DOWN_W_FP8_E4M3FN,
                        num_streams=config.hc_streams,
                        res_gate=lp.res_gate,
                        res_gate_mode=lp.res_gate_mode,
                        shared_out=shared_out_np,
                    )
                )

    # ---- Stage 5: Final Hidden Collapse -> LM Head -> GPU Sampler Reference ----
    final_hidden = np.mean(hc_cur.astype(np.float64), axis=1).astype(np.float32)  # (1, D)
    logits_raw = _fp64_fp8_gemv_cached(
        final_hidden,
        lm_head_fp8,
        lm_head_scale,
        lm_head_bias,
        dequant_cache=cache,
    )
    logits_post = logits_raw.copy()
    logits_1d = logits_post.reshape(-1)

    recent_arr = (
        np.array(sampler_recent, dtype=np.int32)
        if sampler_recent
        else None
    )
    stops_arr = (
        np.array(list(stop_token_ids), dtype=np.int32)
        if stop_token_ids
        else None
    )
    tok_id, hit_stop = ref_fused_reppen_argmax_stop_f32(
        logits_1d,
        recent_ids=recent_arr,
        stop_token_ids=stops_arr,
        repetition_penalty=repetition_penalty,
        update_recent=False,
        in_place=True,
    )
    if sampler_recent is not None:
        sampler_recent.append(int(tok_id))
        if len(sampler_recent) > int(config.recent_capacity):
            del sampler_recent[:-int(config.recent_capacity)]

    return {
        "hc_final": hc_cur,
        "final_hidden": final_hidden,
        "logits": logits_post,
        "logits_raw": logits_raw,
        "dn_out": last_dn_out,
        "attn_q_out": last_attn_q_out,
        "dn_states": dn_state_map,
        "k_caches": k_cache_map,
        "v_caches": v_cache_map,
        "last_topk_indices": last_topk_indices,
        "per_layer_topk": per_layer_topk,
        "token_id": int(tok_id),
        "hit_stop": bool(hit_stop),
        "next_pos": int(pos_init) + 1,
    }


# =============================================================================
# Section 4: Launch-Count & HBM-Traffic Accounting
# =============================================================================
@dataclass(frozen=True)
class HotLoopEfficiencyEstimate:
    """Analytical per-token launch-count & HBM traffic comparison vs unfused eager decode."""

    num_layers: int
    deltanet_layers: int
    full_attn_layers: int
    launches_unfused_per_token: int
    launches_fused_per_token: int
    launches_eliminated_per_token: int
    hbm_bytes_unfused_per_token: int
    hbm_bytes_fused_per_token: int
    hbm_bytes_saved_per_token: int
    host_syncs_unfused_per_burst: int
    host_syncs_fused_per_burst: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "deltanet_layers": self.deltanet_layers,
            "full_attn_layers": self.full_attn_layers,
            "launches_unfused_per_token": self.launches_unfused_per_token,
            "launches_fused_per_token": self.launches_fused_per_token,
            "launches_eliminated_per_token": self.launches_eliminated_per_token,
            "hbm_bytes_unfused_per_token": self.hbm_bytes_unfused_per_token,
            "hbm_bytes_fused_per_token": self.hbm_bytes_fused_per_token,
            "hbm_bytes_saved_per_token": self.hbm_bytes_saved_per_token,
            "host_syncs_unfused_per_burst": self.host_syncs_unfused_per_burst,
            "host_syncs_fused_per_burst": self.host_syncs_fused_per_burst,
        }


def estimate_hotloop_efficiency(
    config: HotLoopConfig,
    layers: Sequence[HotLoopLayerPlan] | None = None,
) -> HotLoopEfficiencyEstimate:
    """Compute exact per-token kernel-launch elimination & HBM intermediate-activation bytes saved."""
    l_cnt = len(layers) if layers is not None else int(config.num_layers)
    d = int(config.hidden_size)
    s = int(config.hc_streams)
    e = int(config.num_experts)
    k = int(config.top_k)
    i_moe = int(config.moe_intermediate)
    v = int(config.vocab_size)
    b_elem = 4  # FP32 scratchpad intermediate tensors

    dn_layers = 0
    fa_layers = 0
    launches_unfused = 0
    launches_fused = 0
    hbm_unfused = 0
    hbm_fused = 0

    for idx in range(l_cnt):
        lp = layers[idx] if layers is not None else None
        kind = lp.layer_kind if lp is not None else _default_layer_kind(idx, config.full_attn_stride)
        s1_mode = lp.stage1_mode if lp is not None else config.stage1_mode
        d_mode = lp.down_mode if lp is not None else DOWN_MODE_PDL_SWIGLU
        has_s2 = bool(lp is not None and (lp.gate_stage2 is not None or lp.up_stage2 is not None))

        # Stage 1 unfused: RMSNorm (4 ops) + stream mean (1) + router linear (1) + softmax (1) + topk (1) + renorm (2) + tier LUT (1) = 11 launches
        launches_unfused += 11
        # Unfused writes+reads hc_normed (S*D), normed_hidden (D), router_logits (E), probs (E), topk_w/i/t
        hbm_unfused += (2 * s * d + 2 * d + 4 * e + 6 * k) * b_elem
        if s1_mode == STAGE1_MODE_FUSED_PDL:
            launches_fused += 1
            hbm_fused += (d + 3 * k) * b_elem
        else:
            launches_fused += 4
            hbm_fused += (2 * s * d + 2 * d + 2 * e + 3 * k) * b_elem

        # Stage 2
        if kind == LAYER_KIND_DELTANET:
            dn_layers += 1
            # Unfused DeltaNet: L2 norm q/k (6) + decay/state/pred/delta/update/out/silu-gate (10) = 16 launches
            launches_unfused += 16
            launches_fused += 1
            hbm_unfused += (6 * config.dn_h_k * config.dn_d_k + 8 * config.dn_h_v * config.dn_d_v) * b_elem
            hbm_fused += (config.dn_h_v * config.dn_d_v) * b_elem
        else:
            fa_layers += 1
            # Unfused QK-norm + RoPE + transpose + KV scatter = 18 launches
            launches_unfused += 18
            launches_fused += 1
            h_tot = config.attn_h_q + config.attn_h_kv
            hbm_unfused += (6 * h_tot * config.attn_head_dim) * b_elem
            hbm_fused += (h_tot * config.attn_head_dim) * b_elem

        # Stage 3 Cold LUT-2Bit (gate + up + Stage-2) + Warm/Hero FP8 shared_up + shared_down
        # Unfused: dequant LUT per expert + gate/up matmuls (2*K + 4 = 20) + shared (2)
        launches_unfused += 2 * k + 6
        # Fused: 1 launch gate S1 + 1 up S1 (+ 2 S2 if present) + 2 FP8 Split-K (+ up to 2 index_select)
        launches_fused += 4 + (2 if has_s2 else 0) + (
            (1 if (lp is not None and lp.stage1_slot_lut is not None) else 0)
            + (1 if (lp is not None and lp.stage2_slot_lut is not None) else 0)
        )
        # LUT-2Bit vs BF16 weight HBM savings on gate+up: K * 2 * (I*D) * (2.0 B BF16 - 0.258 B LUT2)
        moe_elems_gu = k * 2 * i_moe * d
        hbm_unfused += int(moe_elems_gu * 2.0)  # BF16 weight traffic
        hbm_fused += int(moe_elems_gu * (2.0625 / 8.0) * (1.25 if has_s2 else 1.0))

        # Stage 4: SwiGLU + DownProj + Residual
        # Unfused: SiLU (2) + mul (1) + K down matmuls (K) + weight mul (1) + sum (1) + shared add (1) + HC residual add (1) = K + 7
        launches_unfused += k + 7
        # Unfused writes+reads SwiGLU act (K*I) + K*D down outputs + combined D + HC residual S*D
        hbm_unfused += (2 * k * i_moe + 2 * k * d + 2 * d + 2 * s * d) * b_elem
        if d_mode == DOWN_MODE_PDL_SWIGLU:
            launches_fused += 1 + (1 if (lp is not None and lp.down_slot_lut is not None) else 0)
            # Zero HBM write/read of SwiGLU act or K*D intermediate down outputs!
            hbm_fused += (2 * s * d) * b_elem
        else:
            launches_fused += 6 + (1 if (lp is not None and lp.down_lut2_stage2 is not None) else 0)
            hbm_fused += (2 * k * i_moe + 2 * k * d + 2 * s * d) * b_elem

    # Stage 5: Final collapse + LM head + Sampler (unfused = mean + lm_head + reppen + argmax + stop + D2H = 6; fused = 3)
    launches_unfused += 6
    launches_fused += 3
    hbm_unfused += (3 * v) * b_elem
    hbm_fused += (v) * b_elem

    return HotLoopEfficiencyEstimate(
        num_layers=l_cnt,
        deltanet_layers=dn_layers,
        full_attn_layers=fa_layers,
        launches_unfused_per_token=launches_unfused,
        launches_fused_per_token=launches_fused,
        launches_eliminated_per_token=max(0, launches_unfused - launches_fused),
        hbm_bytes_unfused_per_token=hbm_unfused,
        hbm_bytes_fused_per_token=hbm_fused,
        hbm_bytes_saved_per_token=max(0, hbm_unfused - hbm_fused),
        host_syncs_unfused_per_burst=int(config.burst_size),
        host_syncs_fused_per_burst=1,
    )


# =============================================================================
# Section 5: Structured Receipts & Reports
# =============================================================================
@dataclass(frozen=True)
class CaptureGraphReceipt:
    """Result of capturing the full `L`-layer + Burst-8 sampler chain into ONE `CUDAGraph`."""

    captured: bool
    graph_mode: str
    arch: str
    num_layers: int
    deltanet_layers: int
    full_attn_layers: int
    pdl_enabled: bool
    pdl_captured: bool
    kernels_chained: tuple[str, ...]
    hlxb_receipts_active: int
    scratchpad_bytes: int
    address_invariant: bool
    capture_ms: float
    warmup_iters: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured": self.captured,
            "graph_mode": self.graph_mode,
            "arch": self.arch,
            "num_layers": self.num_layers,
            "deltanet_layers": self.deltanet_layers,
            "full_attn_layers": self.full_attn_layers,
            "pdl_enabled": self.pdl_enabled,
            "pdl_captured": self.pdl_captured,
            "kernels_chained": list(self.kernels_chained),
            "hlxb_receipts_active": self.hlxb_receipts_active,
            "scratchpad_bytes": self.scratchpad_bytes,
            "address_invariant": self.address_invariant,
            "capture_ms": round(float(self.capture_ms), 3),
            "warmup_iters": self.warmup_iters,
        }


@dataclass(frozen=True)
class ParityVerificationReport:
    """Exact end-to-end FP64 parity & bit-exact `CUDAGraph` replay invariance proof."""

    passed: bool
    tolerance: float
    hc_final_max_abs_err: float
    logits_max_abs_err: float
    dn_out_max_abs_err: float
    dn_state_max_abs_err: float
    attn_q_out_max_abs_err: float
    kv_cache_max_abs_err: float
    overall_max_abs_err: float
    topk_exact_match_layers: int
    total_layers: int
    burst_steps: int
    gpu_tokens: tuple[int, ...]
    ref_tokens: tuple[int, ...]
    tokens_bit_exact: bool
    replay_bit_exact: bool
    replay_max_diff: float
    address_invariant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "hc_final_max_abs_err": self.hc_final_max_abs_err,
            "logits_max_abs_err": self.logits_max_abs_err,
            "dn_out_max_abs_err": self.dn_out_max_abs_err,
            "dn_state_max_abs_err": self.dn_state_max_abs_err,
            "attn_q_out_max_abs_err": self.attn_q_out_max_abs_err,
            "kv_cache_max_abs_err": self.kv_cache_max_abs_err,
            "overall_max_abs_err": self.overall_max_abs_err,
            "topk_exact_match_layers": self.topk_exact_match_layers,
            "total_layers": self.total_layers,
            "burst_steps": self.burst_steps,
            "gpu_tokens": list(self.gpu_tokens),
            "ref_tokens": list(self.ref_tokens),
            "tokens_bit_exact": self.tokens_bit_exact,
            "replay_bit_exact": self.replay_bit_exact,
            "replay_max_diff": self.replay_max_diff,
            "address_invariant": self.address_invariant,
        }


@dataclass(frozen=True)
class HotLoopBenchmarkReport:
    """Live RTX 5090 / Blackwell end-to-end 40-layer + Burst-8 benchmark report."""

    arch: str
    device_name: str
    num_layers: int
    deltanet_layers: int
    full_attn_layers: int
    burst_size: int
    eager_unfused_ms_per_tok: float
    eager_unfused_no_sync_ms_per_tok: float
    fused_cubin_eager_ms_per_tok: float
    fused_cudagraph_ms_per_tok: float
    fused_cudagraph_gpu_only_ms_per_tok: float
    speedup_vs_unfused_eager_x: float
    speedup_gpu_only_x: float
    launches_unfused_per_tok: int
    launches_fused_per_tok: int
    launches_eliminated_per_tok: int
    hbm_bytes_saved_per_tok: int
    vram_delta_mb: float
    vram_budget_mb: float
    pdl_captured: bool
    hlxb_receipts_active: int
    zero_spill_verified: bool
    parity: ParityVerificationReport
    kernels_chained: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "device_name": self.device_name,
            "num_layers": self.num_layers,
            "deltanet_layers": self.deltanet_layers,
            "full_attn_layers": self.full_attn_layers,
            "burst_size": self.burst_size,
            "eager_unfused_ms_per_tok": round(self.eager_unfused_ms_per_tok, 4),
            "eager_unfused_no_sync_ms_per_tok": round(self.eager_unfused_no_sync_ms_per_tok, 4),
            "fused_cubin_eager_ms_per_tok": round(self.fused_cubin_eager_ms_per_tok, 4),
            "fused_cudagraph_ms_per_tok": round(self.fused_cudagraph_ms_per_tok, 4),
            "fused_cudagraph_gpu_only_ms_per_tok": round(self.fused_cudagraph_gpu_only_ms_per_tok, 4),
            "speedup_vs_unfused_eager_x": round(self.speedup_vs_unfused_eager_x, 3),
            "speedup_gpu_only_x": round(self.speedup_gpu_only_x, 3),
            "launches_unfused_per_tok": self.launches_unfused_per_tok,
            "launches_fused_per_tok": self.launches_fused_per_tok,
            "launches_eliminated_per_tok": self.launches_eliminated_per_tok,
            "hbm_bytes_saved_per_tok": self.hbm_bytes_saved_per_tok,
            "vram_delta_mb": round(self.vram_delta_mb, 3),
            "vram_budget_mb": round(self.vram_budget_mb, 3),
            "pdl_captured": self.pdl_captured,
            "hlxb_receipts_active": self.hlxb_receipts_active,
            "zero_spill_verified": self.zero_spill_verified,
            "parity": self.parity.to_dict(),
            "kernels_chained": list(self.kernels_chained),
        }


# =============================================================================
# Section 6: `BlackwellHotLoopCubinDispatcher`
# =============================================================================
class BlackwellHotLoopCubinDispatcher:
    """Unified Zero-Python-Overhead `CUDAGraph`-Native 40-Layer Blackwell Super-Dispatcher.

    Composes Wave 35A, 37A (`.hlxb`), 37F/38C, 38A (PDL), and 38F (Burst-8 GPU Sampler)
    into ONE zero-allocation static scratchpad and ONE captured `torch.cuda.CUDAGraph`.
    """

    def __init__(
        self,
        config: HotLoopConfig | None = None,
        *,
        layers: Sequence[HotLoopLayerPlan] = (),
        lm_head_fp8: Any | None = None,
        lm_head_scale: Any | None = None,
        lm_head_bias: Any | None = None,
        device: Any = "cpu",
        persistent_engine: Any | None = None,
        fused_engine: Any | None = None,
        lut_engine: Any | None = None,
        superopt_registry: SuperoptHLXBRegistry | None = None,
        sampler_engine: Any | None = None,
        burst_controller: Any | None = None,
        use_pinned_host: bool = True,
    ) -> None:
        torch = _get_torch()
        from .hlx_blackwell_cubin_engine import is_cuda_visible_env_enabled

        self.config: HotLoopConfig = config or HotLoopConfig()
        self.device = torch.device(device)
        self.is_cuda: bool = bool(
            self.device.type == "cuda"
            and is_cuda_visible_env_enabled()
            and torch.cuda.is_available()
        )
        self.layers: list[HotLoopLayerPlan] = list(layers)
        self.lm_head_fp8 = lm_head_fp8
        self.lm_head_scale = lm_head_scale
        self.lm_head_bias = lm_head_bias
        self._use_pinned_host = bool(use_pinned_host)

        # Sub-engines (lazily constructed if not injected)
        self._persistent_engine = persistent_engine
        self._fused_engine = fused_engine
        self._lut_engine = lut_engine
        self._superopt_registry = superopt_registry
        self._sampler_engine = sampler_engine
        self._burst_controller = burst_controller

        # Preallocated static scratchpad (100% invariant `data_ptr()`)
        self.scratchpad: HotLoopScratchpad = HotLoopScratchpad(
            self.config, device=self.device, max_fp8_split_k=16
        )
        self._initial_ptrs: dict[str, int] = self.scratchpad.snapshot_data_ptrs()

        # CUDAGraph & runtime state
        self._cuda_graph: Any = None
        self._capture_stream: Any = None
        self._capture_receipt: CaptureGraphReceipt | None = None
        self._pdl_active_in_graph: bool = False
        self._warmed_up: bool = False
        self._zero_spill_verified: bool = False
        self._kernels_chained: tuple[str, ...] = ()
        self._graph_replays: int = 0
        self._eager_steps: int = 0
        self._burst_flushes: int = 0
        self._total_tokens_decoded: int = 0
        self._attached_runtime_info: dict[str, Any] = {}
        self._lock = threading.RLock()

    # -------------------------------------------------------------------------
    # Lazy Sub-Engine Accessors
    # -------------------------------------------------------------------------
    def _ensure_engines(self) -> None:
        eff_arch = self.config.arch
        if self._persistent_engine is None:
            from .blackwell_persistent_layer_cubin import BlackwellPersistentLayerCubinEngine

            self._persistent_engine = BlackwellPersistentLayerCubinEngine(
                default_arch=eff_arch,
                enable_pdl=bool(self.config.enable_pdl),
            )
        if self._fused_engine is None:
            from .hlx_blackwell_fused_transformer_cubins import HLXFusedTransformerCubinEngine

            self._fused_engine = HLXFusedTransformerCubinEngine(default_arch=eff_arch)
        if self._lut_engine is None:
            from .blackwell_lut_tensorcore_gemm import BlackwellLUTTensorCoreEngine

            self._lut_engine = BlackwellLUTTensorCoreEngine(default_arch=eff_arch)
        if self._superopt_registry is None:
            self._superopt_registry = SuperoptHLXBRegistry(
                arch=eff_arch,
                receipt_dir=self.config.receipt_dir,
            )
        if self._sampler_engine is None:
            from .blackwell_gpu_sampler_cubin import BlackwellGPUSamplerCubinEngine

            self._sampler_engine = BlackwellGPUSamplerCubinEngine(default_arch=eff_arch)
        if self._burst_controller is None:
            from .blackwell_gpu_sampler_cubin import ZeroSyncTokenBurstController

            self._burst_controller = ZeroSyncTokenBurstController(
                engine=self._sampler_engine,
                burst_size=int(self.config.burst_size),
                recent_capacity=int(self.config.recent_capacity),
                max_stop_tokens=int(self.config.max_stop_tokens),
                device=self.device,
                use_pinned_host=self._use_pinned_host,
            )

    @property
    def burst_controller(self) -> Any:
        self._ensure_engines()
        return self._burst_controller

    @property
    def superopt_registry(self) -> SuperoptHLXBRegistry:
        self._ensure_engines()
        assert self._superopt_registry is not None
        return self._superopt_registry

    def bind_layers(
        self,
        layers: Sequence[HotLoopLayerPlan],
        *,
        lm_head_fp8: Any | None = None,
        lm_head_scale: Any | None = None,
        lm_head_bias: Any | None = None,
    ) -> None:
        """Bind or replace the static layer plan & LM head (invalidates any prior captured graph)."""
        with self._lock:
            self.layers = list(layers)
            if lm_head_fp8 is not None:
                self.lm_head_fp8 = lm_head_fp8
            if lm_head_scale is not None:
                self.lm_head_scale = lm_head_scale
            if lm_head_bias is not None:
                self.lm_head_bias = lm_head_bias
            self._cuda_graph = None
            self._capture_receipt = None

    def reset_sequence(
        self,
        *,
        prompt_token_ids: Sequence[int] = (),
        stop_token_ids: Sequence[int] = (),
        start_pos: int = 0,
    ) -> None:
        """Reset Stage-5 Burst-8 controller and Stage-2 GPU position cursor at sequence start."""
        self._ensure_engines()
        self._burst_controller.reset_sequence(
            prompt_token_ids=prompt_token_ids,
            stop_token_ids=stop_token_ids,
            start_pos=int(start_pos),
        )
        self.scratchpad.pos_buf.fill_(int(start_pos))

    # -------------------------------------------------------------------------
    # Pre-Capture Warmup (Compiles, Zero-Spill Verifies & Loads ALL `.cubin`s)
    # -------------------------------------------------------------------------
    def warmup(self, *, device_ordinal: int | None = None) -> dict[str, Any]:
        """Compile (with 0 B spill gate), load ALL Wave 35A-38F `.cubin`s, and pre-alloc workspaces."""
        self._ensure_engines()
        if not self.is_cuda:
            self._warmed_up = True
            return {
                "cuda_active": False,
                "arch": self.config.arch,
                "zero_spill_verified": False,
                "kernels_loaded": [],
            }

        dev_ord = int(
            device_ordinal
            if device_ordinal is not None
            else (self.device.index if self.device.index is not None else 0)
        )
        eff_arch = self._persistent_engine.resolve_runtime_arch(device_ordinal=dev_ord)

        # 1. Wave 38A persistent PDL multi-stage kernels + Split-E workspace
        w38a_arts = self._persistent_engine.compile_all(
            arch=eff_arch, enable_pdl=bool(self.config.enable_pdl), enforce_zero_spill=True
        )
        for kname in w38a_arts:
            self._persistent_engine._ensure_loaded(
                kname, device_ordinal=dev_ord, enable_pdl=bool(self.config.enable_pdl)
            )
            if self.config.enable_pdl:
                # Also pre-load non-PDL fallback just in case a driver disallows PDL inside CUDAGraph
                self._persistent_engine._ensure_loaded(
                    kname, device_ordinal=dev_ord, enable_pdl=False
                )
        self._persistent_engine._get_router_split_workspace(
            self.device, max(2048, int(self.config.num_experts)), 16
        )

        # 2. Wave 35A fused transformer kernels
        w35a_loaded = self._fused_engine.warmup(device_ordinal=dev_ord)

        # 3. Wave 37A `.hlxb` superoptimized kernels
        w37a_records = self._superopt_registry.warmup_all(device_ordinal=dev_ord, arch=eff_arch)

        # 4. Wave 37F/38C LUT-2Bit register-shuffle kernels
        w37f_loaded = self._lut_engine.warmup(device_ordinal=dev_ord, arch=eff_arch)

        # 5. Wave 38F GPU sampler kernels + fixed scratch
        w38f_loaded = self._burst_controller.warmup()

        all_zero_spill = (
            all(a.stats.zero_spill for a in w38a_arts.values())
            and all(r.zero_spill for r in w37a_records.values())
            and all(int(lk.lmem_bytes) == 0 for lk in w35a_loaded.values())
            and all(int(lk.lmem_bytes) == 0 for lk in w37f_loaded.values())
            and all(int(lk.lmem_bytes) == 0 for lk in w38f_loaded.values())
        )
        self._zero_spill_verified = bool(all_zero_spill)
        self._warmed_up = True

        loaded_names = sorted(
            set(w38a_arts.keys())
            | set(w35a_loaded.keys())
            | {r.entry_name for r in w37a_records.values()}
            | set(w37f_loaded.keys())
            | set(w38f_loaded.keys())
        )
        return {
            "cuda_active": True,
            "arch": eff_arch,
            "zero_spill_verified": self._zero_spill_verified,
            "hlxb_records": {k: v.to_dict() for k, v in w37a_records.items()},
            "kernels_loaded": loaded_names,
        }

    # -------------------------------------------------------------------------
    # Zero-Alloc Per-Layer Execution (Stages 1 -> 2 -> 3 -> 4)
    # -------------------------------------------------------------------------
    def _resolve_active_kernels_list(self) -> tuple[str, ...]:
        names: list[str] = []

        def _add(k: str) -> None:
            if k not in names:
                names.append(k)

        for lp in self.layers:
            if lp.stage1_mode == STAGE1_MODE_FUSED_PDL:
                _add("hlx_fused_hc_norm_router_topk_f32")
            else:
                _add("hlx_evo_hc_4stream_rmsnorm_f32")
                _add("hlx_evo_fp8_splitk_gemv_f32")
                _add("hlx_fused_moe_router_topk_f32")
            if lp.layer_kind == LAYER_KIND_DELTANET and lp.dn_state is not None:
                _add("hlx_evo_deltanet_step_f32")
            elif lp.layer_kind == LAYER_KIND_FULL_ATTN and lp.k_cache is not None:
                _add("hlx_fused_qk_rope_kv_scatter_f32")
            if lp.gate_stage1 is not None or lp.up_stage1 is not None:
                _add(
                    "hlx_lut2bit_shfl_f16x2_gemv_f32"
                    if self.config.use_f16x2_lut
                    else "hlx_lut2bit_shfl_gemv_f32"
                )
            if lp.shared_up_fp8 is not None and lp.shared_down_fp8 is not None:
                _add("hlx_evo_fp8_splitk_gemv_f32")
            if lp.down_mode == DOWN_MODE_LUT2_COLD and lp.down_lut2_stage1 is not None:
                _add("hlx_evo_fused_silu_mul_f32")
                _add(
                    "hlx_lut2bit_shfl_f16x2_gemv_f32"
                    if self.config.use_f16x2_lut
                    else "hlx_lut2bit_shfl_gemv_f32"
                )
            elif lp.down_fp8_weights is not None:
                _add("hlx_fused_swiglu_down_residual_f32")

        if self.lm_head_fp8 is not None:
            _add("hlx_evo_fp8_splitk_gemv_f32")
        _add("hlx_fused_reppen_argmax_stop_f32")
        return tuple(names)

    def _run_fp8_gemv(
        self,
        x: Any,
        w_fp8: Any,
        w_scale: Any,
        bias: Any | None,
        y_out: Any,
        *,
        use_cuda: bool,
        stream: int | None = None,
    ) -> None:
        if use_cuda:
            self._superopt_registry.launch_fp8_splitk_gemv(
                x,
                w_fp8,
                w_scale,
                bias,
                self.scratchpad.fp8_partials,
                self.scratchpad.fp8_counters,
                y_out,
                stream=stream,
                synchronize=False,
            )
        else:
            from .hlx_evolutionary_ptx_superopt import ref_fp8_splitk_gemv_fp64

            torch = _get_torch()
            res_np = ref_fp8_splitk_gemv_fp64(
                _to_f32_np(x),
                _to_u8_np(w_fp8),
                _to_f32_np(w_scale),
                _to_f32_np(bias) if bias is not None else None,
            )
            y_out.copy_(torch.from_numpy(res_np).to(device=y_out.device, dtype=y_out.dtype))

    def execute_layer_eager(
        self,
        lp: HotLoopLayerPlan,
        hc_in: Any,
        hc_out: Any,
        *,
        is_first_layer: bool = False,
        allow_pdl_wait: bool | None = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> None:
        """Execute ALL 4 intra-layer stages for `lp` with ZERO allocations & ZERO host syncs."""
        torch = _get_torch()
        self._ensure_engines()
        sc = self.scratchpad
        cfg = self.config
        use_cuda = bool(
            backend != "cpu" and self.is_cuda and _is_torch_tensor(hc_in) and hc_in.is_cuda
        )
        eff_backend = "cuda" if use_cuda else "cpu"
        eff_pdl_wait = (
            bool(allow_pdl_wait)
            if allow_pdl_wait is not None
            else bool(cfg.enable_pdl and use_cuda)
        )
        d = int(cfg.hidden_size)
        k = int(cfg.top_k)

        # ---- STAGE 1: HC 4-Stream RMSNorm + Router + Top-K + Tier LUT ----
        if lp.stage1_mode == STAGE1_MODE_SPLIT_SUPEROPT and lp.router_fp8_weight is not None:
            nw_per_stream = int(lp.norm_weight.numel()) == int(cfg.hc_streams) * d
            if use_cuda:
                self._superopt_registry.launch_hc_4stream_rmsnorm(
                    hc_in,
                    lp.norm_weight,
                    sc.hc_normed,
                    eps=cfg.eps,
                    add_one=cfg.add_one,
                    w_per_stream=nw_per_stream,
                    stream=stream,
                    synchronize=False,
                )
            else:
                self._fused_engine.run_hc_4stream_rmsnorm(
                    hc_in,
                    lp.norm_weight,
                    num_streams=None,
                    eps=cfg.eps,
                    add_one=cfg.add_one,
                    out=sc.hc_normed,
                    backend="cpu",
                )
            torch.mean(sc.hc_normed, dim=1, out=sc.normed_hidden)
            self._run_fp8_gemv(
                sc.normed_hidden,
                lp.router_fp8_weight,
                lp.router_fp8_scale,
                lp.router_bias,
                sc.router_logits,
                use_cuda=use_cuda,
                stream=stream,
            )
            self._fused_engine.run_moe_router_topk(
                sc.router_logits,
                top_k=k,
                renormalize=cfg.renormalize,
                tier_lut=lp.tier_lut,
                idx_dtype="int32",
                out_weights=sc.topk_weights,
                out_indices=sc.topk_indices,
                out_tiers=sc.topk_tiers,
                backend=eff_backend,
                stream=stream,
                synchronize=False,
            )
        else:
            self._persistent_engine.run_hc_norm_router_topk(
                hc_in,
                lp.norm_weight,
                lp.router_weight,
                num_streams=cfg.hc_streams,
                mix_weights=lp.hc_mix_weights,
                mix_mode=lp.hc_mix_mode,
                router_bias=lp.router_bias,
                tier_lut=lp.tier_lut,
                top_k=k,
                eps=cfg.eps,
                add_one=cfg.add_one,
                renormalize=cfg.renormalize,
                idx_dtype="int32",
                return_hidden=True,
                out_weights=sc.topk_weights,
                out_indices=sc.topk_indices,
                out_tiers=sc.topk_tiers,
                out_hidden=sc.normed_hidden,
                pdl_wait_previous=bool(eff_pdl_wait and not is_first_layer),
                enable_pdl=bool(eff_pdl_wait),
                backend=eff_backend,
                stream=stream,
                synchronize=False,
            )

        # ---- STAGE 2: 30 DeltaNet (`.hlxb`) / 10 Full-Attn (Wave 35A QK-RoPE-KV) ----
        if lp.layer_kind == LAYER_KIND_DELTANET and lp.dn_state is not None:
            dn_need = int(cfg.dn_h_k) * int(cfg.dn_d_k)
            if dn_need == d:
                q_dn = sc.normed_hidden.view(1, int(cfg.dn_h_k), int(cfg.dn_d_k))
            elif dn_need < d:
                q_dn = sc.normed_hidden[:, :dn_need].view(1, int(cfg.dn_h_k), int(cfg.dn_d_k))
            else:
                q_dn = sc.dn_q_scratch
            if use_cuda:
                self._superopt_registry.launch_deltanet_step(
                    q_dn,
                    lp.dn_k,
                    lp.dn_v,
                    lp.dn_g,
                    lp.dn_beta,
                    lp.dn_z,
                    lp.dn_state,
                    sc.dn_out,
                    eps=cfg.eps,
                    scale=lp.dn_scale,
                    stream=stream,
                    synchronize=False,
                )
            else:
                from .hlx_blackwell_cubin_engine import ref_deltanet_step_f32

                y_dn, st_dn = ref_deltanet_step_f32(
                    _to_f32_np(q_dn),
                    _to_f32_np(lp.dn_k),
                    _to_f32_np(lp.dn_v),
                    _to_f32_np(lp.dn_g),
                    _to_f32_np(lp.dn_beta),
                    _to_f32_np(lp.dn_z),
                    _to_f32_np(lp.dn_state),
                    eps=cfg.eps,
                    scale=lp.dn_scale,
                    in_place=False,
                )
                sc.dn_out.copy_(torch.from_numpy(y_dn).to(device=sc.dn_out.device))
                lp.dn_state.copy_(torch.from_numpy(st_dn).to(device=lp.dn_state.device))
        elif lp.layer_kind == LAYER_KIND_FULL_ATTN and lp.k_cache is not None:
            q_need = int(cfg.attn_h_q) * int(cfg.attn_head_dim)
            if q_need == d:
                q_att = sc.normed_hidden.view(1, 1, int(cfg.attn_h_q), int(cfg.attn_head_dim))
            elif q_need < d:
                q_att = sc.normed_hidden[:, :q_need].view(
                    1, 1, int(cfg.attn_h_q), int(cfg.attn_head_dim)
                )
            else:
                q_att = sc.attn_q_in_scratch
            self._fused_engine.run_qk_rope_kv_scatter(
                q_att,
                lp.attn_k_in,
                lp.rope_cos,
                lp.rope_sin,
                sc.pos_buf,
                lp.k_cache,
                v_in=lp.attn_v_in,
                v_cache=lp.v_cache,
                q_norm_weight=lp.attn_q_norm_w,
                k_norm_weight=lp.attn_k_norm_w,
                eps=cfg.eps,
                add_one=cfg.add_one,
                layout="bthd",
                q_out=sc.attn_q_out,
                backend=eff_backend,
                stream=stream,
                synchronize=False,
            )

        # ---- STAGE 3: Cold MoE `3.41 TB/s` LUT-2Bit (+ Stage-2 FLAG_ACCUM_OUT) + Warm FP8 ----
        eids_1d = sc.topk_indices.view(-1)
        if lp.stage1_slot_lut is not None:
            torch.index_select(lp.stage1_slot_lut, 0, eids_1d, out=sc.s1_expert_ids)
            s1_eids = sc.s1_expert_ids
        else:
            s1_eids = eids_1d

        s2_eids: Any = None
        if lp.gate_stage2 is not None or lp.up_stage2 is not None or lp.down_lut2_stage2 is not None:
            if lp.stage2_slot_lut is not None:
                torch.index_select(lp.stage2_slot_lut, 0, eids_1d, out=sc.s2_expert_ids)
                s2_eids = sc.s2_expert_ids
            else:
                s2_eids = eids_1d

        use_f16x2 = bool(cfg.use_f16x2_lut)

        def _dispatch_pool(
            x_in: Any,
            pool: Any,
            expert_ids: Any,
            tok_ids: Any,
            out_buf: Any,
            accum: bool,
        ) -> None:
            if not use_cuda:
                res_np = _fp64_lut2_batched_pool(
                    _to_f32_np(x_in),
                    pool,
                    _to_i32_np(expert_ids),
                    _to_i32_np(tok_ids),
                    use_f16_codebook=use_f16x2,
                ).astype(_get_numpy().float32)
                res_t = torch.from_numpy(res_np).to(device=out_buf.device, dtype=out_buf.dtype)
                if accum:
                    out_buf.add_(res_t)
                else:
                    out_buf.copy_(res_t)
                return
            cb = pool.codebooks_f16x2 if use_f16x2 else pool.codebooks
            self._lut_engine._dispatch_gemv_stage(
                x_in,
                pool.codes_u32,
                pool.scales,
                cb,
                k_cols=int(pool.k_cols),
                group_size=int(pool.group_size),
                n_groups=int(pool.n_groups),
                scale_dtype=str(pool.scale_dtype),
                expert_ids=expert_ids,
                token_ids=tok_ids,
                codebook_per_expert=bool(pool.codebook_per_expert),
                out=out_buf,
                accum_out=accum,
                use_f16x2_lut=use_f16x2,
                backend="cuda",
                stream=stream,
                synchronize=False,
            )

        if lp.gate_stage1 is not None:
            _dispatch_pool(
                sc.normed_hidden, lp.gate_stage1, s1_eids, sc.moe_token_ids, sc.moe_gate, False
            )
        if lp.gate_stage2 is not None and s2_eids is not None:
            _dispatch_pool(
                sc.normed_hidden, lp.gate_stage2, s2_eids, sc.moe_token_ids, sc.moe_gate, True
            )

        if lp.up_stage1 is not None:
            _dispatch_pool(
                sc.normed_hidden, lp.up_stage1, s1_eids, sc.moe_token_ids, sc.moe_up, False
            )
        if lp.up_stage2 is not None and s2_eids is not None:
            _dispatch_pool(
                sc.normed_hidden, lp.up_stage2, s2_eids, sc.moe_token_ids, sc.moe_up, True
            )

        # Warm/Hero FP8 shared-expert projections (`shared_up` + `shared_down`)
        has_shared = lp.shared_up_fp8 is not None and lp.shared_down_fp8 is not None
        if has_shared:
            self._run_fp8_gemv(
                sc.normed_hidden,
                lp.shared_up_fp8,
                lp.shared_up_scale,
                lp.shared_up_bias,
                sc.shared_mid,
                use_cuda=use_cuda,
                stream=stream,
            )
            self._run_fp8_gemv(
                sc.shared_mid,
                lp.shared_down_fp8,
                lp.shared_down_scale,
                lp.shared_down_bias,
                sc.shared_out,
                use_cuda=use_cuda,
                stream=stream,
            )

        # ---- STAGE 4: Wave 38A PDL SwiGLU+Down+HC Residual OR Cold LUT-2Bit Down ----
        if lp.down_mode == DOWN_MODE_LUT2_COLD and lp.down_lut2_stage1 is not None:
            if use_cuda:
                self._superopt_registry.launch_fused_silu_mul(
                    sc.moe_gate, sc.moe_up, sc.moe_act, stream=stream, synchronize=False
                )
            else:
                from .hlx_blackwell_cubin_engine import ref_fused_silu_mul_f32

                act_np = ref_fused_silu_mul_f32(_to_f32_np(sc.moe_gate), _to_f32_np(sc.moe_up))
                sc.moe_act.copy_(torch.from_numpy(act_np).to(device=sc.moe_act.device))

            _dispatch_pool(
                sc.moe_act,
                lp.down_lut2_stage1,
                s1_eids,
                sc.moe_down_token_ids,
                sc.moe_down_out,
                False,
            )
            if lp.down_lut2_stage2 is not None and s2_eids is not None:
                _dispatch_pool(
                    sc.moe_act,
                    lp.down_lut2_stage2,
                    s2_eids,
                    sc.moe_down_token_ids,
                    sc.moe_down_out,
                    True,
                )
            # Zero-alloc, zero-cuBLAS-workspace weighted expert reduction + residual injection
            torch.mul(sc.moe_down_out, sc.topk_weights.view(k, 1), out=sc.moe_down_weighted)
            torch.sum(sc.moe_down_weighted, dim=0, keepdim=True, out=sc.moe_combined)
            if has_shared:
                sc.moe_combined.add_(sc.shared_out)
            torch.add(hc_in, sc.moe_combined.view(1, 1, d), out=hc_out)
        else:
            from .blackwell_persistent_layer_cubin import DOWN_W_FP8_E4M3FN

            if lp.down_slot_lut is not None:
                torch.index_select(lp.down_slot_lut, 0, eids_1d, out=sc.down_expert_ids.view(-1))
                d_eids = sc.down_expert_ids
            else:
                d_eids = sc.topk_indices

            self._persistent_engine.run_swiglu_down_residual(
                sc.moe_gate.view(1, k, int(cfg.moe_intermediate)),
                sc.moe_up.view(1, k, int(cfg.moe_intermediate)),
                lp.down_fp8_weights,
                sc.topk_weights,
                hc_in,
                top_k_indices=d_eids,
                down_scales=lp.down_fp8_scales,
                down_weight_dtype=DOWN_W_FP8_E4M3FN,
                num_streams=cfg.hc_streams,
                res_gate=lp.res_gate,
                res_gate_mode=lp.res_gate_mode,
                shared_out=sc.shared_out if has_shared else None,
                out_hc=hc_out,
                fast_silu=False,
                pdl_wait_previous=bool(eff_pdl_wait),
                enable_pdl=bool(eff_pdl_wait),
                backend=eff_backend,
                stream=stream,
                synchronize=False,
            )

    # -------------------------------------------------------------------------
    # Full 40-Layer + LM Head + Stage-5 Burst-8 Sampler Execution
    # -------------------------------------------------------------------------
    def execute_full_step_eager(
        self,
        *,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
        top_k: int = 64,
        top_p: float = 1.0,
        rng_seed: int = 0,
        rng_offset: int = 0,
        run_sampler: bool = True,
        allow_pdl_wait: bool | None = None,
        stream: int | None = None,
        backend: str = "auto",
    ) -> Any:
        """Execute ALL `L` layers + LM head + Stage-5 zero-sync GPU sampler in ONE linear stream."""
        torch = _get_torch()
        self._ensure_engines()
        sc = self.scratchpad
        use_cuda = bool(backend != "cpu" and self.is_cuda)

        # Ping-pong hc_buf_a <-> hc_buf_b across all L hops (ZERO copies!)
        hc_cur = sc.hc_buf_a
        hc_nxt = sc.hc_buf_b
        for i, lp in enumerate(self.layers):
            self.execute_layer_eager(
                lp,
                hc_cur,
                hc_nxt,
                is_first_layer=(i == 0),
                allow_pdl_wait=allow_pdl_wait,
                stream=stream,
                backend=backend,
            )
            hc_cur, hc_nxt = hc_nxt, hc_cur

        # If num_layers is odd, copy final state into hc_buf_a so consecutive graph replays read hc_buf_a
        if hc_cur is not sc.hc_buf_a:
            sc.hc_buf_a.copy_(hc_cur)

        # Stage 5: Collapse 4-stream HC -> FP8 Split-K LM head -> Wave 38F GPU Sampler
        torch.mean(sc.hc_buf_a, dim=1, out=sc.final_hidden)
        if self.lm_head_fp8 is not None and self.lm_head_scale is not None:
            self._run_fp8_gemv(
                sc.final_hidden,
                self.lm_head_fp8,
                self.lm_head_scale,
                self.lm_head_bias,
                sc.logits,
                use_cuda=use_cuda,
                stream=stream,
            )

        if run_sampler:
            self._burst_controller.step_zero_sync(
                sc.logits.view(-1),
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                rng_seed=rng_seed,
                rng_offset=rng_offset,
                pos_buf=sc.pos_buf,
                stream=stream,
            )

        capturing = False
        if use_cuda:
            cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
            if callable(cap_fn):
                try:
                    capturing = bool(cap_fn())
                except Exception:
                    capturing = False
        if not capturing:
            self._eager_steps += 1
        return sc.logits

    # -------------------------------------------------------------------------
    # State Snapshot/Restore Helpers (Keep Capture Clean Without Mutating Caller)
    # -------------------------------------------------------------------------
    def _snapshot_mutable_state_cpu(self) -> dict[str, Any]:
        sc = self.scratchpad
        bc = self.burst_controller
        dn_states: dict[int, tuple[Any, Any]] = {}
        k_caches: dict[int, tuple[Any, Any]] = {}
        v_caches: dict[int, tuple[Any, Any]] = {}
        for lp in self.layers:
            if lp.dn_state is not None:
                key = int(lp.dn_state.data_ptr())
                if key not in dn_states:
                    dn_states[key] = (lp.dn_state, lp.dn_state.detach().to(device="cpu").clone())
            if lp.k_cache is not None:
                key = int(lp.k_cache.data_ptr())
                if key not in k_caches:
                    k_caches[key] = (lp.k_cache, lp.k_cache.detach().to(device="cpu").clone())
            if lp.v_cache is not None:
                key = int(lp.v_cache.data_ptr())
                if key not in v_caches:
                    v_caches[key] = (lp.v_cache, lp.v_cache.detach().to(device="cpu").clone())
        return {
            "hc_buf_a": sc.hc_buf_a.detach().to(device="cpu").clone(),
            "pos_buf": sc.pos_buf.detach().to(device="cpu").clone(),
            "dn_states": dn_states,
            "k_caches": k_caches,
            "v_caches": v_caches,
            "out_tokens_gpu": bc.out_tokens_gpu.detach().to(device="cpu").clone(),
            "out_next_tok_gpu": bc.out_next_tok_gpu.detach().to(device="cpu").clone(),
            "recent_ids_gpu": (
                bc.recent_ids_gpu.detach().to(device="cpu").clone()
                if bc.recent_ids_gpu is not None
                else None
            ),
            "stop_flag_gpu": bc.stop_flag_gpu.detach().to(device="cpu").clone(),
            "state_gpu": bc.state_gpu.detach().to(device="cpu").clone(),
            "pending_steps": int(bc._pending_steps),
            "flushed_step": int(bc._flushed_step),
        }

    def _restore_mutable_state(self, snap: Mapping[str, Any]) -> None:
        sc = self.scratchpad
        bc = self.burst_controller
        sc.hc_buf_a.copy_(snap["hc_buf_a"])
        sc.pos_buf.copy_(snap["pos_buf"])
        for t_ref, t_copy in snap["dn_states"].values():
            t_ref.copy_(t_copy)
        for t_ref, t_copy in snap["k_caches"].values():
            t_ref.copy_(t_copy)
        for t_ref, t_copy in snap["v_caches"].values():
            t_ref.copy_(t_copy)
        bc.out_tokens_gpu.copy_(snap["out_tokens_gpu"])
        bc.out_next_tok_gpu.copy_(snap["out_next_tok_gpu"])
        if bc.recent_ids_gpu is not None and snap["recent_ids_gpu"] is not None:
            bc.recent_ids_gpu.copy_(snap["recent_ids_gpu"])
        bc.stop_flag_gpu.copy_(snap["stop_flag_gpu"])
        bc.state_gpu.copy_(snap["state_gpu"])
        bc._pending_steps = int(snap["pending_steps"])
        bc._flushed_step = int(snap["flushed_step"])

    # -------------------------------------------------------------------------
    # Single-Graph Capture & Zero-Sync Burst-8 Replay
    # -------------------------------------------------------------------------
    def capture_decode_graph(
        self,
        *,
        warmup_iters: int = 3,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
        top_k: int = 64,
        top_p: float = 1.0,
        rng_seed: int = 0,
        rng_offset: int = 0,
        run_sampler: bool = True,
        capture_stream: Any | None = None,
    ) -> CaptureGraphReceipt:
        """Capture the ENTIRE `L`-layer + LM-head + Burst-8 GPU sampler chain into ONE `CUDAGraph`."""
        t0 = time.perf_counter()
        self._ensure_engines()
        if not self._warmed_up:
            self.warmup()

        kernels_chained = self._resolve_active_kernels_list()
        self._kernels_chained = kernels_chained
        dn_cnt = sum(1 for lp in self.layers if lp.layer_kind == LAYER_KIND_DELTANET)
        fa_cnt = len(self.layers) - dn_cnt
        hlxb_active = sum(
            1 for r in self._superopt_registry.records_summary().values() if r.get("from_hlxb_receipt")
        )

        if not self.is_cuda:
            addr_ok = self.scratchpad.verify_data_ptrs_invariant(self._initial_ptrs)
            rec = CaptureGraphReceipt(
                captured=False,
                graph_mode="cpu_reference",
                arch=self.config.arch,
                num_layers=len(self.layers),
                deltanet_layers=dn_cnt,
                full_attn_layers=fa_cnt,
                pdl_enabled=bool(self.config.enable_pdl),
                pdl_captured=False,
                kernels_chained=kernels_chained,
                hlxb_receipts_active=hlxb_active,
                scratchpad_bytes=self.scratchpad.total_bytes,
                address_invariant=addr_ok,
                capture_ms=(time.perf_counter() - t0) * 1000.0,
                warmup_iters=int(warmup_iters),
            )
            self._capture_receipt = rec
            return rec

        torch = _get_torch()
        snap = self._snapshot_mutable_state_cpu()
        self.scratchpad.fp8_counters.zero_()

        cap_s = capture_stream if capture_stream is not None else torch.cuda.Stream(device=self.device)
        st_h = int(cap_s.cuda_stream)

        def _try_capture(use_pdl: bool) -> Any:
            cap_s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(cap_s):
                for _ in range(max(1, int(warmup_iters))):
                    self.execute_full_step_eager(
                        repetition_penalty=repetition_penalty,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        rng_seed=rng_seed,
                        rng_offset=rng_offset,
                        run_sampler=run_sampler,
                        allow_pdl_wait=use_pdl,
                        stream=st_h,
                        backend="cuda",
                    )
            torch.cuda.synchronize(self.device)
            self._restore_mutable_state(snap)
            self.scratchpad.fp8_counters.zero_()
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_s):
                self.execute_full_step_eager(
                    repetition_penalty=repetition_penalty,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    rng_seed=rng_seed,
                    rng_offset=rng_offset,
                    run_sampler=run_sampler,
                    allow_pdl_wait=use_pdl,
                    stream=st_h,
                    backend="cuda",
                )
            torch.cuda.synchronize(self.device)
            return g

        pdl_requested = bool(self.config.enable_pdl)
        pdl_captured = False
        graph_obj: Any = None
        if pdl_requested:
            try:
                graph_obj = _try_capture(True)
                pdl_captured = True
            except Exception:
                # Fail-safe fallback if host CUDA driver/WDDM disallows PDL attr inside graph capture
                self._restore_mutable_state(snap)
                graph_obj = _try_capture(False)
                pdl_captured = False
        else:
            graph_obj = _try_capture(False)
            pdl_captured = False

        # Restore caller's clean pre-capture state so first replay starts cleanly from t=0!
        self._restore_mutable_state(snap)
        self.scratchpad.fp8_counters.zero_()
        torch.cuda.synchronize(self.device)

        addr_ok = self.scratchpad.verify_data_ptrs_invariant(self._initial_ptrs)
        self._cuda_graph = graph_obj
        self._capture_stream = cap_s
        self._pdl_active_in_graph = pdl_captured

        eff_arch = self._persistent_engine.resolve_runtime_arch(
            device_ordinal=int(self.device.index or 0)
        )
        rec = CaptureGraphReceipt(
            captured=True,
            graph_mode="cuda_graph",
            arch=eff_arch,
            num_layers=len(self.layers),
            deltanet_layers=dn_cnt,
            full_attn_layers=fa_cnt,
            pdl_enabled=pdl_requested,
            pdl_captured=pdl_captured,
            kernels_chained=kernels_chained,
            hlxb_receipts_active=hlxb_active,
            scratchpad_bytes=self.scratchpad.total_bytes,
            address_invariant=addr_ok,
            capture_ms=(time.perf_counter() - t0) * 1000.0,
            warmup_iters=int(warmup_iters),
        )
        self._capture_receipt = rec
        return rec

    def replay_decode_step(
        self,
        *,
        run_sampler: bool = True,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
        synchronize: bool = False,
    ) -> None:
        """Replay the captured 40-layer `CUDAGraph` ONCE with ZERO Python layer overhead & ZERO syncs."""
        if self._cuda_graph is not None and self.is_cuda:
            self._cuda_graph.replay()
            if run_sampler:
                self._burst_controller.note_replayed_steps(1)
            self._graph_replays += 1
            if synchronize:
                _get_torch().cuda.synchronize(self.device)
        else:
            self.execute_full_step_eager(
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                run_sampler=run_sampler,
                backend="cpu" if not self.is_cuda else "cuda",
            )

    def run_burst_decode(
        self,
        burst_size: int | None = None,
        *,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
        stream: int | None = None,
    ) -> Any:
        """Execute `K_burst` (default 8) zero-sync 40-layer `CUDAGraph` replays + 1 single D2H flush."""
        self._ensure_engines()
        k_b = int(self.config.burst_size if burst_size is None else burst_size)
        if k_b < 1 or k_b > int(self.config.burst_size):
            raise ValueError(f"burst_size must be in [1, {self.config.burst_size}], got {k_b!r}")

        for _ in range(k_b):
            self.replay_decode_step(
                run_sampler=True,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                synchronize=False,
            )
        res = self._burst_controller.flush_burst(num_steps=k_b, stream=stream)
        self.scratchpad.verify_data_ptrs_invariant(self._initial_ptrs)
        self._burst_flushes += 1
        self._total_tokens_decoded += len(res.tokens)
        return res

    # -------------------------------------------------------------------------
    # Exact End-to-End FP64 Parity & Bit-Exact Replay Invariance Verification
    # -------------------------------------------------------------------------
    def verify_fp64_parity(
        self,
        *,
        tol: float = DEFAULT_PARITY_TOL,
        burst_steps: int = 8,
        repetition_penalty: float = 1.0,
        prompt_token_ids: Sequence[int] = (),
        stop_token_ids: Sequence[int] = (),
        start_pos: int = 0,
    ) -> ParityVerificationReport:
        """Prove exact end-to-end FP64 parity (`<= tol`) + bit-exact `CUDAGraph` replay invariance."""
        np = _get_numpy()
        torch = _get_torch()
        self._ensure_engines()
        k_steps = max(1, min(int(burst_steps), int(self.config.burst_size)))

        # Save initial state so we can run GPU Burst -> FP64 Reference -> Replay-Invariance cleanly
        self.reset_sequence(
            prompt_token_ids=prompt_token_ids,
            stop_token_ids=stop_token_ids,
            start_pos=start_pos,
        )
        base_snap = self._snapshot_mutable_state_cpu()
        hc_init_np = _to_f32_np(base_snap["hc_buf_a"]).copy()
        dn_init_map = {k_ptr: _to_f32_np(v_copy).copy() for k_ptr, (_, v_copy) in base_snap["dn_states"].items()}
        kc_init_map = {k_ptr: _to_f32_np(v_copy).copy() for k_ptr, (_, v_copy) in base_snap["k_caches"].items()}
        vc_init_map = {k_ptr: _to_f32_np(v_copy).copy() for k_ptr, (_, v_copy) in base_snap["v_caches"].items()}

        # 1. Capture graph (if CUDA and not yet captured) & execute Run #1 (`k_steps` burst)
        if self.is_cuda and self._cuda_graph is None:
            self.capture_decode_graph(
                warmup_iters=2,
                repetition_penalty=repetition_penalty,
                temperature=0.0,
                run_sampler=True,
            )
        self._restore_mutable_state(base_snap)
        self.reset_sequence(
            prompt_token_ids=prompt_token_ids,
            stop_token_ids=stop_token_ids,
            start_pos=start_pos,
        )
        burst1 = self.run_burst_decode(burst_size=k_steps, repetition_penalty=repetition_penalty)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

        hc_run1 = _to_f32_np(self.scratchpad.hc_buf_a).copy()
        logits_run1 = _to_f32_np(self.scratchpad.logits).copy()
        dn_out_run1 = _to_f32_np(self.scratchpad.dn_out).copy()
        attn_q_run1 = _to_f32_np(self.scratchpad.attn_q_out).copy()
        dn_states_run1 = {
            k_ptr: _to_f32_np(t_ref).copy() for k_ptr, (t_ref, _) in base_snap["dn_states"].items()
        }
        kc_run1 = {
            k_ptr: _to_f32_np(t_ref).copy() for k_ptr, (t_ref, _) in base_snap["k_caches"].items()
        }
        vc_run1 = {
            k_ptr: _to_f32_np(t_ref).copy() for k_ptr, (t_ref, _) in base_snap["v_caches"].items()
        }

        # 2. Bit-Exact Replay Invariance Check (Run #2 from exact same initial state)
        self._restore_mutable_state(base_snap)
        self.reset_sequence(
            prompt_token_ids=prompt_token_ids,
            stop_token_ids=stop_token_ids,
            start_pos=start_pos,
        )
        burst2 = self.run_burst_decode(burst_size=k_steps, repetition_penalty=repetition_penalty)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        hc_run2 = _to_f32_np(self.scratchpad.hc_buf_a).copy()
        logits_run2 = _to_f32_np(self.scratchpad.logits).copy()
        replay_max_diff = max(
            float(np.max(np.abs(hc_run1.astype(np.float64) - hc_run2.astype(np.float64)))),
            float(np.max(np.abs(logits_run1.astype(np.float64) - logits_run2.astype(np.float64)))),
        )
        replay_bit_exact = bool(
            np.array_equal(hc_run1, hc_run2)
            and np.array_equal(logits_run1, logits_run2)
            and tuple(burst1.tokens) == tuple(burst2.tokens)
        )

        # 3. Independent FP64 CPU Reference across all `k_steps` (shared dequant cache -> < 1s!)
        deq_cache: dict[Any, Any] = {}
        ref_hc = hc_init_np.copy()
        ref_dn_states = {k_ptr: arr.copy() for k_ptr, arr in dn_init_map.items()}
        ref_kc = {k_ptr: arr.copy() for k_ptr, arr in kc_init_map.items()}
        ref_vc = {k_ptr: arr.copy() for k_ptr, arr in vc_init_map.items()}
        ref_recent = [int(t) for t in prompt_token_ids[-int(self.config.recent_capacity) :]]
        ref_tokens_raw: list[int] = []
        ref_stopped = False
        ref_last: dict[str, Any] = {}
        ref_step0_topk: list["np.ndarray"] = []
        cur_pos = int(start_pos)
        for _step in range(k_steps):
            ref_last = reference_hotloop_step_fp64(
                ref_hc,
                self.layers,
                self.config,
                lm_head_fp8=self.lm_head_fp8,
                lm_head_scale=self.lm_head_scale,
                lm_head_bias=self.lm_head_bias,
                dn_states_in=ref_dn_states,
                k_caches_in=ref_kc,
                v_caches_in=ref_vc,
                pos_init=cur_pos,
                sampler_recent=ref_recent,
                stop_token_ids=stop_token_ids,
                repetition_penalty=repetition_penalty,
                dequant_cache=deq_cache,
            )
            if _step == 0:
                ref_step0_topk = list(ref_last["per_layer_topk"])
            ref_hc = ref_last["hc_final"]
            ref_dn_states = ref_last["dn_states"]
            ref_kc = ref_last["k_caches"]
            ref_vc = ref_last["v_caches"]
            cur_pos = int(ref_last["next_pos"])
            if not ref_stopped:
                ref_tokens_raw.append(int(ref_last["token_id"]))
                if ref_last["hit_stop"]:
                    ref_stopped = True

        # Check single-step per-layer top-k exact agreement on step 0
        self._restore_mutable_state(base_snap)
        topk_match_layers = 0
        hc_cur = self.scratchpad.hc_buf_a
        hc_nxt = self.scratchpad.hc_buf_b
        for idx, lp in enumerate(self.layers):
            self.execute_layer_eager(
                lp, hc_cur, hc_nxt, is_first_layer=(idx == 0), allow_pdl_wait=self._pdl_active_in_graph
            )
            if self.is_cuda:
                torch.cuda.synchronize(self.device)
            gpu_idx = _to_i32_np(self.scratchpad.topk_indices).reshape(-1)
            if np.array_equal(gpu_idx, ref_step0_topk[idx]):
                topk_match_layers += 1
            hc_cur, hc_nxt = hc_nxt, hc_cur

        # Restore original base state cleanly
        self._restore_mutable_state(base_snap)

        hc_err = float(np.max(np.abs(hc_run1.astype(np.float64) - ref_hc.astype(np.float64))))
        logits_err = float(
            np.max(np.abs(logits_run1.astype(np.float64) - ref_last["logits"].astype(np.float64)))
        )
        dn_out_err = (
            float(np.max(np.abs(dn_out_run1.astype(np.float64) - ref_last["dn_out"].astype(np.float64))))
            if ref_last.get("dn_out") is not None
            else 0.0
        )
        dn_st_err = 0.0
        for k_ptr, g_st in dn_states_run1.items():
            if k_ptr in ref_dn_states:
                dn_st_err = max(
                    dn_st_err,
                    float(np.max(np.abs(g_st.astype(np.float64) - ref_dn_states[k_ptr].astype(np.float64)))),
                )
        attn_q_err = (
            float(
                np.max(np.abs(attn_q_run1.astype(np.float64) - ref_last["attn_q_out"].astype(np.float64)))
            )
            if ref_last.get("attn_q_out") is not None
            else 0.0
        )
        kv_err = 0.0
        for k_ptr, g_kc in kc_run1.items():
            if k_ptr in ref_kc:
                kv_err = max(
                    kv_err,
                    float(np.max(np.abs(g_kc.astype(np.float64) - ref_kc[k_ptr].astype(np.float64)))),
                )
        for k_ptr, g_vc in vc_run1.items():
            if k_ptr in ref_vc:
                kv_err = max(
                    kv_err,
                    float(np.max(np.abs(g_vc.astype(np.float64) - ref_vc[k_ptr].astype(np.float64)))),
                )

        overall_err = max(hc_err, logits_err, dn_out_err, dn_st_err, attn_q_err, kv_err)
        gpu_toks = tuple(int(t) for t in burst1.tokens)
        ref_toks = tuple(int(t) for t in ref_tokens_raw)
        toks_exact = gpu_toks == ref_toks
        addr_ok = self.scratchpad.verify_data_ptrs_invariant(self._initial_ptrs, raise_on_drift=False)
        passed = bool(
            math.isfinite(overall_err)
            and overall_err <= float(tol)
            and toks_exact
            and replay_bit_exact
            and addr_ok
            and topk_match_layers == len(self.layers)
        )

        return ParityVerificationReport(
            passed=passed,
            tolerance=float(tol),
            hc_final_max_abs_err=hc_err,
            logits_max_abs_err=logits_err,
            dn_out_max_abs_err=dn_out_err,
            dn_state_max_abs_err=dn_st_err,
            attn_q_out_max_abs_err=attn_q_err,
            kv_cache_max_abs_err=kv_err,
            overall_max_abs_err=overall_err,
            topk_exact_match_layers=topk_match_layers,
            total_layers=len(self.layers),
            burst_steps=k_steps,
            gpu_tokens=gpu_toks,
            ref_tokens=ref_toks,
            tokens_bit_exact=toks_exact,
            replay_bit_exact=replay_bit_exact,
            replay_max_diff=replay_max_diff,
            address_invariant=addr_ok,
        )

    # -------------------------------------------------------------------------
    # Drop-In Adapter Methods for `@speed-wiring` (`Qwen4E8NativeRuntime`)
    # -------------------------------------------------------------------------
    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach this hot-loop super-dispatcher cleanly onto a `Qwen4E8NativeRuntime` instance.

        Inspects runtime hardware profile, text config, existing Wave 38F sampler, and static
        `CUDAGraph` state without mutating model weights or disrupting live inference endpoints.
        """
        rt_dev = getattr(runtime, "device", self.device)
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.config.arch)
        text_cfg = getattr(runtime, "text_config", None)
        rt_layers = int(getattr(text_cfg, "num_hidden_layers", self.config.num_layers) or self.config.num_layers)
        rt_hidden = int(getattr(text_cfg, "hidden_size", self.config.hidden_size) or self.config.hidden_size)
        rt_experts = int(getattr(text_cfg, "num_experts", self.config.num_experts) or self.config.num_experts)
        rt_topk = int(getattr(text_cfg, "num_experts_per_tok", self.config.top_k) or self.config.top_k)

        # Adopt existing Wave 38F Burst controller if present on runtime
        existing_sampler = getattr(runtime, "_gpu_sampler_ctrl", None)
        if existing_sampler is not None and self._burst_controller is None:
            self._burst_controller = existing_sampler

        setattr(runtime, "_hotloop_cubin_dispatcher", self)
        if bind_telemetry_method and not hasattr(runtime, "hotloop_cubin_telemetry"):
            setattr(runtime, "hotloop_cubin_telemetry", self.telemetry)

        warm_res: dict[str, Any] = {}
        if auto_warmup:
            warm_res = self.warmup()

        info = {
            "attached": True,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "runtime_arch": rt_arch,
            "runtime_num_layers": rt_layers,
            "runtime_hidden_size": rt_hidden,
            "runtime_num_experts": rt_experts,
            "runtime_top_k": rt_topk,
            "shared_gpu_sampler_ctrl": existing_sampler is not None,
            "has_static_cuda_graph_state": getattr(runtime, "_cuda_graph_state", None) is not None,
            "auto_warmed_up": bool(auto_warmup),
            "warmup_summary": warm_res,
        }
        self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Detach this dispatcher cleanly from a `Qwen4E8NativeRuntime` instance."""
        if getattr(runtime, "_hotloop_cubin_dispatcher", None) is self:
            setattr(runtime, "_hotloop_cubin_dispatcher", None)
        self._attached_runtime_info = {}

    def total_model_bytes(self) -> int:
        """Exact deduplicated weight + state + scratchpad + sampler VRAM footprint."""
        seen: set[int] = set()
        total = self.scratchpad.total_bytes
        for lp in self.layers:
            total += lp.unique_tensor_bytes(seen)
        for extra in (self.lm_head_fp8, self.lm_head_scale, self.lm_head_bias):
            if extra is not None and _is_torch_tensor(extra):
                ptr = int(extra.data_ptr())
                if ptr not in seen:
                    seen.add(ptr)
                    total += _tensor_nbytes(extra)
        if self._burst_controller is not None:
            total += int(self._burst_controller.vram_bytes)
        return total

    def telemetry(self) -> dict[str, Any]:
        """Return structured `/health`-ready telemetry for `BlackwellHotLoopCubinDispatcher`."""
        eff = estimate_hotloop_efficiency(self.config, self.layers if self.layers else None)
        addr_ok = self.scratchpad.verify_data_ptrs_invariant(self._initial_ptrs, raise_on_drift=False)
        pdl_ex_launches = 0
        if self._persistent_engine is not None and hasattr(self._persistent_engine, "executor"):
            pdl_ex_launches = int(getattr(self._persistent_engine.executor, "pdl_ex_launches", 0))
        hlxb_records = (
            self._superopt_registry.records_summary() if self._superopt_registry is not None else {}
        )
        sampler_metrics = (
            self._burst_controller.metrics() if self._burst_controller is not None else {}
        )
        host_syncs = int(sampler_metrics.get("total_host_syncs", 0))
        emitted = int(sampler_metrics.get("total_tokens_emitted", self._total_tokens_decoded))
        sync_red = float(emitted) / float(host_syncs) if host_syncs > 0 else 0.0

        return {
            "version": VERSION,
            "arch": self.config.arch,
            "device": str(self.device),
            "is_cuda": self.is_cuda,
            "warmed_up": self._warmed_up,
            "captured": self._cuda_graph is not None,
            "graph_mode": (
                self._capture_receipt.graph_mode
                if self._capture_receipt is not None
                else ("cuda_eager" if self.is_cuda else "cpu_reference")
            ),
            "num_layers": len(self.layers) if self.layers else int(self.config.num_layers),
            "deltanet_layers": eff.deltanet_layers,
            "full_attn_layers": eff.full_attn_layers,
            "stage1_mode": self.config.stage1_mode,
            "pdl_enabled": bool(self.config.enable_pdl),
            "pdl_captured": bool(self._pdl_active_in_graph),
            "pdl_ex_launches": pdl_ex_launches,
            "zero_spill_verified": self._zero_spill_verified,
            "kernels_chained": list(self._kernels_chained or self._resolve_active_kernels_list()),
            "hlxb_records": hlxb_records,
            "hlxb_receipts_active": sum(
                1 for r in hlxb_records.values() if r.get("from_hlxb_receipt")
            ),
            "scratchpad_bytes": self.scratchpad.total_bytes,
            "total_vram_bytes": self.total_model_bytes(),
            "address_invariant": addr_ok,
            "graph_replays": self._graph_replays,
            "eager_steps": self._eager_steps,
            "burst_flushes": self._burst_flushes,
            "total_tokens_decoded": emitted,
            "host_syncs": host_syncs,
            "sync_reduction_x": round(sync_red, 2),
            "launches_unfused_per_token": eff.launches_unfused_per_token,
            "launches_fused_per_token": eff.launches_fused_per_token,
            "launches_eliminated_per_token": eff.launches_eliminated_per_token,
            "hbm_bytes_saved_per_token": eff.hbm_bytes_saved_per_token,
            "attached_runtime": dict(self._attached_runtime_info),
            "capture_receipt": (
                self._capture_receipt.to_dict() if self._capture_receipt is not None else None
            ),
        }

    def close(self) -> None:
        """Release captured graph and underlying CUDA driver handles."""
        self._cuda_graph = None
        self._capture_stream = None
        if self._superopt_registry is not None:
            self._superopt_registry.close()


# =============================================================================
# Section 7: Exact Qwen4-Dimensioned 40-Layer Micro-Stack Builder (< 16 MB VRAM!)
# =============================================================================
def _build_fast_packed_lut2_pool(
    num_experts_phys: int,
    n_rows: int,
    k_cols: int,
    *,
    group_size: int = 256,
    scale_std: float = 0.04,
    rng: Any,
    device: Any,
) -> Any:
    """Build a valid, zero-NaN `PackedLUT2BitMoEExpertPool` with exact `2.0625 bpw` layout in < 5 ms."""
    from .blackwell_lut_tensorcore_gemm import (
        CODEBOOK_SIZE,
        PAIRS_PER_U32,
        PackedLUT2BitMoEExpertPool,
        _pack_codebook_f16x2_u32,
    )

    np = _get_numpy()
    eff_g = min(int(group_size), int(k_cols))
    n_groups = (int(k_cols) + eff_g - 1) // eff_g
    n_pairs = int(k_cols) // 2
    k_u32 = (n_pairs + PAIRS_PER_U32 - 1) // PAIRS_PER_U32

    # Well-conditioned 16-entry asymmetric 2D pair codebook (exact FP16-representable grid)
    cb_1d = np.linspace(-1.5, 1.5, 4, dtype=np.float32)
    cb_pairs = np.array([(a, b) for a in cb_1d for b in cb_1d], dtype=np.float32)  # (16, 2)
    codebooks = np.stack(
        [cb_pairs * (1.0 + 0.05 * e) for e in range(int(num_experts_phys))], axis=0
    ).astype(np.float32)
    codebooks_f16x2 = _pack_codebook_f16x2_u32(codebooks)

    # Pack random 4-bit pair indices directly into uint32 words (8 nibbles/word)
    codes_u32 = rng.integers(
        0, 0xFFFFFFFF, size=(int(num_experts_phys), int(n_rows), k_u32), dtype=np.uint32
    )
    scales = rng.uniform(0.5 * scale_std, 1.5 * scale_std, size=(int(num_experts_phys), int(n_rows), n_groups)).astype(
        np.float16
    )

    pool_cpu = PackedLUT2BitMoEExpertPool(
        codes_u32=codes_u32,
        scales=scales,
        codebooks=codebooks,
        codebooks_f16x2=codebooks_f16x2,
        num_experts=int(num_experts_phys),
        n_rows=int(n_rows),
        k_cols=int(k_cols),
        k_u32=int(k_u32),
        group_size=int(eff_g),
        n_groups=int(n_groups),
        scale_dtype="fp16",
        codebook_per_expert=True,
    )
    return pool_cpu.to_torch(device)


def _sample_valid_fp8_u8(shape: tuple[int, ...], rng: Any, device: Any) -> Any:
    """Sample finite, moderate-exponent IEEE FP8 E4M3fn weight bytes (zero NaN/Inf)."""
    np = _get_numpy()
    torch = _get_torch()
    valid_codes = np.array(
        [b for b in range(256) if ((b & 0x7F) != 0x7F) and (((b >> 3) & 0xF) <= 9)],
        dtype=np.uint8,
    )
    arr = rng.choice(valid_codes, size=shape).astype(np.uint8)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.uint8).contiguous()


def build_qwen4_micro_stack(
    config: HotLoopConfig | None = None,
    *,
    device: Any = "cpu",
    seed: int = 42,
    e_phys_stage1: int = 2,
    e_phys_stage2: int = 2,
    e_phys_down: int = 2,
    stage2_active_stride: int = 4,
    cold_lut2_down_stride: int = 8,
    vram_budget_bytes: int = DEFAULT_BENCH_VRAM_BUDGET_BYTES,
) -> BlackwellHotLoopCubinDispatcher:
    """Build a realistic Qwen4-dimensioned 40-layer micro-stack strictly under `< 16 MB` VRAM.

    Shares compact physical weight banks across all `num_layers` (40) virtual replay hops so
    exact Qwen4 dimensions (`D=2048, S=4, E=256, K=8, I=512`, `30` DeltaNet + `10` Full-Attn
    + Cold LUT-2Bit `up/gate/down` + `FLAG_ACCUM_OUT` Stage-2 + Warm/Hero FP8 Split-K +
    PDL `swiglu_down_residual` + Burst-8 GPU sampler) fit inside `~10-12 MB` GPU VRAM!
    """
    torch = _get_torch()
    np = _get_numpy()
    cfg = config or HotLoopConfig()
    dev = torch.device(device)
    is_cuda = bool(dev.type == "cuda" and torch.cuda.is_available())
    vram_before = int(torch.cuda.memory_allocated(dev)) if is_cuda else 0

    rng = np.random.default_rng(int(seed))
    d = int(cfg.hidden_size)
    s = int(cfg.hc_streams)
    e = int(cfg.num_experts)
    k = int(cfg.top_k)
    i_moe = int(cfg.moe_intermediate)
    i_sh = int(cfg.shared_intermediate)
    v = int(cfg.vocab_size)

    # Stage 1 shared weights (router BF16 = 1.0 MB at E=256, D=2048!)
    norm_w_np = (rng.standard_normal((s, d)) * 0.12).astype(np.float32)
    norm_w = torch.from_numpy(norm_w_np).to(device=dev, dtype=torch.float32).contiguous()

    # Give router weights clear spectral spread across experts so top-K rank margin >> 1e-3
    # (prevents degenerate 1e-7 tie flips between FP32 GPU & FP64 CPU over 40 chained hops!)
    rw_np = (rng.standard_normal((e, d)) * 0.18).astype(np.float32)
    rb_np = np.linspace(-0.8, 0.8, e, dtype=np.float32)
    rng.shuffle(rb_np)
    router_dt = torch.bfloat16 if (is_cuda and d >= 512) else torch.float32
    router_w = torch.from_numpy(rw_np).to(device=dev, dtype=router_dt).contiguous()
    router_b = torch.from_numpy(rb_np).to(device=dev, dtype=router_dt).contiguous()

    router_fp8_w = None
    router_fp8_s = None
    if cfg.stage1_mode == STAGE1_MODE_SPLIT_SUPEROPT:
        router_fp8_w = _sample_valid_fp8_u8((e, d), rng, dev)
        router_fp8_s = torch.full((e,), 0.05, dtype=torch.float32, device=dev).contiguous()

    tier_lut_np = np.array([(idx % 3) for idx in range(e)], dtype=np.int32)
    tier_lut = torch.from_numpy(tier_lut_np).to(device=dev, dtype=torch.int32).contiguous()

    # Stage 2a shared DeltaNet state/params (2.0 MB state at Qwen4 H_v=32, D_v=128, D_k=128)
    dn_k = torch.from_numpy((rng.standard_normal((1, cfg.dn_h_k, cfg.dn_d_k)) * 0.35).astype(np.float32)).to(dev).contiguous()
    dn_v = torch.from_numpy((rng.standard_normal((1, cfg.dn_h_v, cfg.dn_d_v)) * 0.35).astype(np.float32)).to(dev).contiguous()
    dn_g = torch.from_numpy((-rng.uniform(0.10, 0.45, size=(1, cfg.dn_h_v))).astype(np.float32)).to(dev).contiguous()
    dn_beta = torch.from_numpy(rng.uniform(0.15, 0.65, size=(1, cfg.dn_h_v)).astype(np.float32)).to(dev).contiguous()
    dn_z = torch.from_numpy((rng.standard_normal((1, cfg.dn_h_v, cfg.dn_d_v)) * 0.35).astype(np.float32)).to(dev).contiguous()
    dn_state = torch.from_numpy(
        (rng.standard_normal((1, cfg.dn_h_v, cfg.dn_d_v, cfg.dn_d_k)) * 0.05).astype(np.float32)
    ).to(dev).contiguous()

    # Stage 2b shared Full-Attn QK-RoPE-KV buffers (~0.63 MB at max_kv=128, H_kv=4, D=128)
    attn_k_in = torch.from_numpy(
        (rng.standard_normal((1, 1, cfg.attn_h_kv, cfg.attn_head_dim)) * 0.4).astype(np.float32)
    ).to(dev).contiguous()
    attn_v_in = torch.from_numpy(
        (rng.standard_normal((1, 1, cfg.attn_h_kv, cfg.attn_head_dim)) * 0.4).astype(np.float32)
    ).to(dev).contiguous()
    attn_q_nw = torch.from_numpy((rng.standard_normal((cfg.attn_head_dim,)) * 0.1).astype(np.float32)).to(dev).contiguous()
    attn_k_nw = torch.from_numpy((rng.standard_normal((cfg.attn_head_dim,)) * 0.1).astype(np.float32)).to(dev).contiguous()
    pos_grid = np.arange(cfg.max_kv_len, dtype=np.float64)[:, None]
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, cfg.attn_rot_dim, 2, dtype=np.float64) / cfg.attn_rot_dim))
    angles = pos_grid * inv_freq[None, :]
    cos_np = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1).astype(np.float32)
    sin_np = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1).astype(np.float32)
    rope_cos = torch.from_numpy(np.ascontiguousarray(cos_np)).to(dev).contiguous()
    rope_sin = torch.from_numpy(np.ascontiguousarray(sin_np)).to(dev).contiguous()
    k_cache = torch.zeros(
        (1, cfg.attn_h_kv, cfg.max_kv_len, cfg.attn_head_dim), dtype=torch.float32, device=dev
    ).contiguous()
    v_cache = torch.zeros(
        (1, cfg.attn_h_kv, cfg.max_kv_len, cfg.attn_head_dim), dtype=torch.float32, device=dev
    ).contiguous()

    # Stage 3 Cold MoE LUT-2Bit banks (Stage-1 + FLAG_ACCUM_OUT Stage-2 + optional Cold LUT-2Bit Down!)
    ep1 = max(1, min(int(e_phys_stage1), e))
    ep2 = max(1, min(int(e_phys_stage2), e))
    epd = max(1, min(int(e_phys_down), e))
    s1_lut_np = np.array([idx % ep1 for idx in range(e)], dtype=np.int32)
    s2_lut_np = np.array(
        [
            (idx % ep2) if (stage2_active_stride > 0 and (idx % int(stage2_active_stride)) == 0) else -1
            for idx in range(e)
        ],
        dtype=np.int32,
    )
    down_lut_np = np.array([idx % epd for idx in range(e)], dtype=np.int32)
    s1_slot_lut = torch.from_numpy(s1_lut_np).to(device=dev, dtype=torch.int32).contiguous()
    s2_slot_lut = torch.from_numpy(s2_lut_np).to(device=dev, dtype=torch.int32).contiguous()
    down_slot_lut = torch.from_numpy(down_lut_np).to(device=dev, dtype=torch.int32).contiguous()

    # Scale weights gently by 1/sqrt(D) so 40 sequential residual hops remain O(1) and well-conditioned
    gu_scale = 0.65 / math.sqrt(float(d))
    dn_scale_lut = 0.18 / math.sqrt(float(i_moe) * float(cfg.num_layers))
    gate_s1 = _build_fast_packed_lut2_pool(ep1, i_moe, d, scale_std=gu_scale, rng=rng, device=dev)
    up_s1 = _build_fast_packed_lut2_pool(ep1, i_moe, d, scale_std=gu_scale, rng=rng, device=dev)
    gate_s2 = _build_fast_packed_lut2_pool(ep2, i_moe, d, scale_std=0.25 * gu_scale, rng=rng, device=dev)
    up_s2 = _build_fast_packed_lut2_pool(ep2, i_moe, d, scale_std=0.25 * gu_scale, rng=rng, device=dev)

    use_cold_down = int(cold_lut2_down_stride) > 0
    down_lut2_s1 = (
        _build_fast_packed_lut2_pool(ep1, d, i_moe, scale_std=dn_scale_lut, rng=rng, device=dev)
        if use_cold_down
        else None
    )
    down_lut2_s2 = (
        _build_fast_packed_lut2_pool(ep2, d, i_moe, scale_std=0.25 * dn_scale_lut, rng=rng, device=dev)
        if use_cold_down
        else None
    )

    # Stage 3b Warm/Hero FP8 shared-expert MLP (`D -> I_shared -> D`)
    sh_up_fp8 = _sample_valid_fp8_u8((i_sh, d), rng, dev)
    sh_up_sc = torch.full((i_sh,), float(0.18 / math.sqrt(float(d))), dtype=torch.float32, device=dev).contiguous()
    sh_dn_fp8 = _sample_valid_fp8_u8((d, i_sh), rng, dev)
    sh_dn_sc = torch.full(
        (d,), float(0.08 / math.sqrt(float(i_sh) * float(cfg.num_layers))), dtype=torch.float32, device=dev
    ).contiguous()

    # Stage 4 Wave 38A PDL FP8 down_proj bank `(epd, D, I_moe)`
    down_fp8_w = _sample_valid_fp8_u8((epd, d, i_moe), rng, dev)
    down_fp8_sc = torch.full(
        (epd, d), float(0.10 / math.sqrt(float(i_moe) * float(cfg.num_layers))), dtype=torch.float32, device=dev
    ).contiguous()

    # Stage 5 LM head `(V, D)` FP8 + distinct bias so argmax has crisp margin for exact parity
    lm_head_fp8 = _sample_valid_fp8_u8((v, d), rng, dev)
    lm_head_sc = torch.full((v,), float(0.25 / math.sqrt(float(d))), dtype=torch.float32, device=dev).contiguous()
    lm_bias_np = (rng.standard_normal((v,)) * 0.45).astype(np.float32)
    lm_head_bias = torch.from_numpy(lm_bias_np).to(device=dev, dtype=torch.float32).contiguous()

    # Assemble all `num_layers` (40) virtual replay hops sharing the compact physical weight banks
    layers: list[HotLoopLayerPlan] = []
    for li in range(int(cfg.num_layers)):
        kind = _default_layer_kind(li, cfg.full_attn_stride)
        d_mode = (
            DOWN_MODE_LUT2_COLD
            if (use_cold_down and ((li + 1) % int(cold_lut2_down_stride) == 0))
            else DOWN_MODE_PDL_SWIGLU
        )
        layers.append(
            HotLoopLayerPlan(
                layer_idx=li,
                layer_kind=kind,
                stage1_mode=cfg.stage1_mode,
                down_mode=d_mode,
                norm_weight=norm_w,
                router_weight=router_w,
                router_bias=router_b,
                router_fp8_weight=router_fp8_w,
                router_fp8_scale=router_fp8_s,
                tier_lut=tier_lut,
                dn_k=dn_k if kind == LAYER_KIND_DELTANET else None,
                dn_v=dn_v if kind == LAYER_KIND_DELTANET else None,
                dn_g=dn_g if kind == LAYER_KIND_DELTANET else None,
                dn_beta=dn_beta if kind == LAYER_KIND_DELTANET else None,
                dn_z=dn_z if kind == LAYER_KIND_DELTANET else None,
                dn_state=dn_state if kind == LAYER_KIND_DELTANET else None,
                attn_k_in=attn_k_in if kind == LAYER_KIND_FULL_ATTN else None,
                attn_v_in=attn_v_in if kind == LAYER_KIND_FULL_ATTN else None,
                attn_q_norm_w=attn_q_nw if kind == LAYER_KIND_FULL_ATTN else None,
                attn_k_norm_w=attn_k_nw if kind == LAYER_KIND_FULL_ATTN else None,
                rope_cos=rope_cos if kind == LAYER_KIND_FULL_ATTN else None,
                rope_sin=rope_sin if kind == LAYER_KIND_FULL_ATTN else None,
                k_cache=k_cache if kind == LAYER_KIND_FULL_ATTN else None,
                v_cache=v_cache if kind == LAYER_KIND_FULL_ATTN else None,
                gate_stage1=gate_s1,
                gate_stage2=gate_s2,
                up_stage1=up_s1,
                up_stage2=up_s2,
                down_lut2_stage1=down_lut2_s1 if d_mode == DOWN_MODE_LUT2_COLD else None,
                down_lut2_stage2=down_lut2_s2 if d_mode == DOWN_MODE_LUT2_COLD else None,
                stage1_slot_lut=s1_slot_lut,
                stage2_slot_lut=s2_slot_lut,
                shared_up_fp8=sh_up_fp8,
                shared_up_scale=sh_up_sc,
                shared_down_fp8=sh_dn_fp8,
                shared_down_scale=sh_dn_sc,
                down_fp8_weights=down_fp8_w if d_mode == DOWN_MODE_PDL_SWIGLU else None,
                down_fp8_scales=down_fp8_sc if d_mode == DOWN_MODE_PDL_SWIGLU else None,
                down_slot_lut=down_slot_lut if d_mode == DOWN_MODE_PDL_SWIGLU else None,
            )
        )

    dispatcher = BlackwellHotLoopCubinDispatcher(
        cfg,
        layers=layers,
        lm_head_fp8=lm_head_fp8,
        lm_head_scale=lm_head_sc,
        lm_head_bias=lm_head_bias,
        device=dev,
    )
    # Seed initial 4-stream HC activation
    hc0_np = (rng.standard_normal((1, s, d)) * 0.65).astype(np.float32)
    dispatcher.scratchpad.hc_buf_a.copy_(torch.from_numpy(hc0_np).to(device=dev))

    if is_cuda:
        vram_delta = int(torch.cuda.memory_allocated(dev)) - vram_before
        if vram_delta > int(vram_budget_bytes):
            raise HotLoopVRAMBudgetError(
                f"Qwen4 micro-stack VRAM ({vram_delta / (1024 * 1024):.2f} MB) exceeded "
                f"strict budget ({vram_budget_bytes / (1024 * 1024):.2f} MB)"
            )
    return dispatcher


# =============================================================================
# Section 8: Unfused Eager PyTorch Baseline & Live RTX 5090 Benchmark Harness
# =============================================================================
def _prepare_unfused_eager_cache(dispatcher: BlackwellHotLoopCubinDispatcher) -> dict[int, Any]:
    """Pre-decode compact weight tables on device for zero-extra-VRAM unfused eager timing.

    Stays strictly inside `< 16 MB` VRAM by avoiding PyTorch cuBLASLt 8.5 MB workspaces
    and caching only small dequantized views shared across virtual hops.
    """
    torch = _get_torch()
    dev = dispatcher.device
    fp8_dt = getattr(torch, "float8_e4m3fn", None)

    def _decode_fp8_to_bf16(w_u8: Any, scale: Any) -> Any:
        if fp8_dt is not None:
            w_f = w_u8.view(fp8_dt).to(dtype=torch.float32)
        else:
            from .hlx_blackwell_fused_transformer_cubins import _get_fp8_e4m3fn_lut

            lut = torch.from_numpy(_get_fp8_e4m3fn_lut().copy()).to(device=dev)
            w_f = lut[w_u8.to(dtype=torch.long)]
        return (w_f * scale.unsqueeze(-1)).to(dtype=torch.bfloat16).contiguous()

    # Keep only tiny metadata (no large FP32 duplicates -> stays well inside < 16 MB VRAM!)
    return {
        "fp8_dt": fp8_dt,
        "decode_fn": _decode_fp8_to_bf16,
    }


def execute_unfused_eager_step(
    dispatcher: BlackwellHotLoopCubinDispatcher,
    *,
    do_host_sync_sample: bool = True,
    recent_ids: list[int] | None = None,
    repetition_penalty: float = 1.0,
) -> int:
    """Execute the exact same 40-layer Qwen4 decode step via unfused eager PyTorch ops.

    Reproduces the pre-Wave-35/38 eager decode path (separate RMSNorm, mean, router linear,
    softmax, topk, renormalize, unfused DeltaNet / QK-RoPE-KV, per-expert MoE gate/up/SiLU/down,
    shared expert, HC residual, LM head, and per-token WDDM host `.item()` sampler sync) while
    staying strictly within the `< 16 MB` VRAM budget (no cuBLASLt workspace explosion).
    """
    torch = _get_torch()
    F = torch.nn.functional
    cfg = dispatcher.config
    sc = dispatcher.scratchpad
    dev = dispatcher.device
    d = int(cfg.hidden_size)
    s = int(cfg.hc_streams)
    k = int(cfg.top_k)
    fp8_dt = getattr(torch, "float8_e4m3fn", None)

    def _fp8_mv(x_1k: Any, w_u8: Any, w_sc: Any, bias: Any | None = None) -> Any:
        # Unfused per-row FP8 dequant + dot product (0 B cuBLAS workspace!)
        if fp8_dt is not None:
            w_f = w_u8.view(fp8_dt).to(dtype=torch.float32)
        else:
            w_f = w_u8.to(dtype=torch.float32)
        y = (w_f * x_1k).sum(dim=-1) * w_sc
        if bias is not None:
            y = y + bias
        return y.unsqueeze(0)

    def _lut2_unpack_mv(x_row: Any, pool: Any, slot_id: Any) -> Any:
        # Unfused PyTorch nibble unpack + codebook gather + group scale + dot product
        codes = pool.codes_u32.index_select(0, slot_id.view(1)).squeeze(0)  # (N, K_u32) int32
        sc_g = pool.scales.index_select(0, slot_id.view(1)).squeeze(0).to(dtype=torch.float32)
        cb = pool.codebooks.index_select(0, slot_id.view(1)).squeeze(0)  # (16, 2)
        n_rows, k_u32 = int(codes.shape[0]), int(codes.shape[1])
        # Unpack 8 nibbles -> (N, K_u32, 8)
        shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32)
        nib = ((codes.unsqueeze(-1) >> shifts) & 0xF).to(dtype=torch.long)  # (N, K_u32, 8)
        w_unit = cb[nib].reshape(n_rows, k_u32 * 16)[:, : int(pool.k_cols)]
        w_dec = (
            w_unit.reshape(n_rows, int(pool.n_groups), int(pool.group_size)) * sc_g.unsqueeze(-1)
        ).reshape(n_rows, int(pool.k_cols))
        return (w_dec * x_row).sum(dim=-1)

    hc = sc.hc_buf_a
    for lp in dispatcher.layers:
        # Stage 1: Unfused 4-stream RMSNorm -> mean -> router -> softmax -> topk -> renorm -> tier LUT
        inv_rms = torch.rsqrt(hc.pow(2).mean(dim=-1, keepdim=True) + float(cfg.eps))
        nw = lp.norm_weight.view(1, s, d)
        hc_n = hc * inv_rms * (nw + 1.0 if cfg.add_one else nw)
        h_mix = hc_n.mean(dim=1)  # (1, D)
        rw_f = lp.router_weight.to(dtype=torch.float32)
        r_logits = (rw_f * h_mix).sum(dim=-1).unsqueeze(0)
        if lp.router_bias is not None:
            r_logits = r_logits + lp.router_bias.to(dtype=torch.float32).unsqueeze(0)
        probs = F.softmax(r_logits, dim=-1)
        tw, tidx = torch.topk(probs, k=k, dim=-1)
        if cfg.renormalize:
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        tidx_i32 = tidx.to(dtype=torch.int32)
        if lp.tier_lut is not None:
            _tiers = lp.tier_lut.index_select(0, tidx.view(-1))

        # Stage 2: Unfused DeltaNet or Full-Attn QK-RoPE-KV
        if lp.layer_kind == LAYER_KIND_DELTANET and lp.dn_state is not None:
            q_dn = h_mix[:, : int(cfg.dn_h_k) * int(cfg.dn_d_k)].view(1, cfg.dn_h_k, cfg.dn_d_k)
            q_hat = q_dn * torch.rsqrt((q_dn * q_dn).sum(dim=-1, keepdim=True) + cfg.eps * cfg.eps)
            k_hat = lp.dn_k * torch.rsqrt((lp.dn_k * lp.dn_k).sum(dim=-1, keepdim=True) + cfg.eps * cfg.eps)
            gqa = int(cfg.dn_h_v) // int(cfg.dn_h_k)
            q_rep = q_hat.repeat_interleave(gqa, dim=1)
            k_rep = k_hat.repeat_interleave(gqa, dim=1)
            dec = torch.exp(lp.dn_g.clamp(max=0.0)).view(1, cfg.dn_h_v, 1, 1)
            s_dec = lp.dn_state * dec
            pred = (s_dec * k_rep.unsqueeze(2)).sum(dim=-1)
            delta = (lp.dn_v - pred) * lp.dn_beta.unsqueeze(-1)
            lp.dn_state.copy_(s_dec + delta.unsqueeze(-1) * k_rep.unsqueeze(2))
            y_dn = (lp.dn_state * q_rep.unsqueeze(2)).sum(dim=-1) * F.silu(lp.dn_z)
            sc.dn_out.copy_(y_dn)
        elif lp.layer_kind == LAYER_KIND_FULL_ATTN and lp.k_cache is not None:
            q_in = h_mix[:, : int(cfg.attn_h_q) * int(cfg.attn_head_dim)].view(
                1, 1, cfg.attn_h_q, cfg.attn_head_dim
            )
            q_rms = torch.rsqrt(q_in.pow(2).mean(dim=-1, keepdim=True) + cfg.eps)
            k_rms = torch.rsqrt(lp.attn_k_in.pow(2).mean(dim=-1, keepdim=True) + cfg.eps)
            qn = q_in * q_rms * (lp.attn_q_norm_w + 1.0)
            kn = lp.attn_k_in * k_rms * (lp.attn_k_norm_w + 1.0)
            pos_i = (sc.pos_buf[0] % int(cfg.max_kv_len)).view(1)
            c = lp.rope_cos.index_select(0, pos_i).view(1, 1, 1, cfg.attn_rot_dim)
            sn = lp.rope_sin.index_select(0, pos_i).view(1, 1, 1, cfg.attn_rot_dim)
            half = int(cfg.attn_rot_dim) // 2
            q_rot = torch.cat((-qn[..., half:], qn[..., :half]), dim=-1)
            k_rot = torch.cat((-kn[..., half:], kn[..., :half]), dim=-1)
            q_final = (qn * c + q_rot * sn).transpose(1, 2)
            k_final = (kn * c + k_rot * sn).transpose(1, 2)
            sc.attn_q_out.copy_(q_final)
            lp.k_cache.index_copy_(2, pos_i, k_final)
            if lp.v_cache is not None and lp.attn_v_in is not None:
                lp.v_cache.index_copy_(2, pos_i, lp.attn_v_in.transpose(1, 2))

        # Stage 3 + 4: Unfused per-expert MoE gate/up + SwiGLU + down + shared + HC residual
        eids_1d = tidx_i32.view(-1)
        s1_e = lp.stage1_slot_lut.index_select(0, eids_1d) if lp.stage1_slot_lut is not None else eids_1d
        s2_e = lp.stage2_slot_lut.index_select(0, eids_1d) if lp.stage2_slot_lut is not None else None
        gate_rows = []
        up_rows = []
        for ki in range(k):
            sl1 = s1_e[ki].to(dtype=torch.long)
            g_r = _lut2_unpack_mv(h_mix, lp.gate_stage1, sl1)
            u_r = _lut2_unpack_mv(h_mix, lp.up_stage1, sl1)
            if lp.gate_stage2 is not None and s2_e is not None:
                sl2 = s2_e[ki].clamp_min(0).to(dtype=torch.long)
                mask2 = (s2_e[ki] >= 0).to(dtype=torch.float32)
                g_r = g_r + mask2 * _lut2_unpack_mv(h_mix, lp.gate_stage2, sl2)
                u_r = u_r + mask2 * _lut2_unpack_mv(h_mix, lp.up_stage2, sl2)
            gate_rows.append(g_r)
            up_rows.append(u_r)
        g_mat = torch.stack(gate_rows, dim=0)
        u_mat = torch.stack(up_rows, dim=0)
        act = F.silu(g_mat) * u_mat  # (K, I)

        moe_y = torch.zeros((1, d), dtype=torch.float32, device=dev)
        if lp.down_mode == DOWN_MODE_LUT2_COLD and lp.down_lut2_stage1 is not None:
            for ki in range(k):
                sl1 = s1_e[ki].to(dtype=torch.long)
                d_r = _lut2_unpack_mv(act[ki : ki + 1], lp.down_lut2_stage1, sl1)
                if lp.down_lut2_stage2 is not None and s2_e is not None:
                    sl2 = s2_e[ki].clamp_min(0).to(dtype=torch.long)
                    mask2 = (s2_e[ki] >= 0).to(dtype=torch.float32)
                    d_r = d_r + mask2 * _lut2_unpack_mv(act[ki : ki + 1], lp.down_lut2_stage2, sl2)
                moe_y = moe_y + tw[0, ki] * d_r.unsqueeze(0)
        else:
            d_e = lp.down_slot_lut.index_select(0, eids_1d) if lp.down_slot_lut is not None else eids_1d
            for ki in range(k):
                de = d_e[ki].to(dtype=torch.long)
                dw_u8 = lp.down_fp8_weights.index_select(0, de.view(1)).squeeze(0)
                dw_sc = lp.down_fp8_scales.index_select(0, de.view(1)).squeeze(0)
                moe_y = moe_y + tw[0, ki] * _fp8_mv(act[ki : ki + 1], dw_u8, dw_sc)

        if lp.shared_up_fp8 is not None and lp.shared_down_fp8 is not None:
            sh_m = _fp8_mv(h_mix, lp.shared_up_fp8, lp.shared_up_scale, lp.shared_up_bias)
            sh_o = _fp8_mv(sh_m, lp.shared_down_fp8, lp.shared_down_scale, lp.shared_down_bias)
            moe_y = moe_y + sh_o

        hc = hc + moe_y.view(1, 1, d)

    sc.hc_buf_a.copy_(hc)
    final_h = hc.mean(dim=1)
    logits = _fp8_mv(final_h, dispatcher.lm_head_fp8, dispatcher.lm_head_scale, dispatcher.lm_head_bias)
    sc.logits.copy_(logits)

    # Unfused Stage 5: per-token repetition penalty + argmax + WDDM host `.item()` sync!
    lg_1d = sc.logits.view(-1)
    if recent_ids and abs(float(repetition_penalty) - 1.0) > 1e-6:
        idx_t = torch.tensor(sorted(set(int(r) for r in recent_ids if 0 <= int(r) < lg_1d.numel())), device=dev, dtype=torch.long)
        if idx_t.numel() > 0:
            vals = lg_1d.index_select(0, idx_t)
            pen = torch.where(vals < 0.0, vals * float(repetition_penalty), vals / float(repetition_penalty))
            lg_1d.index_copy_(0, idx_t, pen)
    tok_t = torch.argmax(lg_1d)
    sc.pos_buf.add_(1)
    if do_host_sync_sample:
        return int(tok_t.item())
    return 0


def benchmark_hotloop_vs_unfused_eager(
    config: HotLoopConfig | None = None,
    *,
    device: Any = "cuda:0",
    seed: int = 42,
    burst_iters: int = 4,
    eager_iters: int = 3,
    vram_budget_bytes: int = DEFAULT_BENCH_VRAM_BUDGET_BYTES,
    parity_tol: float = DEFAULT_PARITY_TOL,
) -> HotLoopBenchmarkReport:
    """Run live RTX 5090 / Blackwell 40-layer + Burst-8 benchmark strictly under `< 16 MB` VRAM."""
    torch = _get_torch()
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise HotLoopDispatcherError("benchmark_hotloop_vs_unfused_eager requires an active CUDA GPU")

    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    vram_before = int(torch.cuda.memory_allocated(dev))
    vram_peak = vram_before

    cfg = config or HotLoopConfig()
    dispatcher = build_qwen4_micro_stack(
        cfg, device=dev, seed=seed, vram_budget_bytes=vram_budget_bytes
    )
    try:
        warm_info = dispatcher.warmup()
        vram_peak = max(vram_peak, int(torch.cuda.memory_allocated(dev)))

        # Capture the ENTIRE 40-layer + Burst-8 sampler chain into ONE CUDAGraph
        cap_rec = dispatcher.capture_decode_graph(
            warmup_iters=2, repetition_penalty=1.05, temperature=0.0, run_sampler=True
        )
        vram_peak = max(vram_peak, int(torch.cuda.memory_allocated(dev)))

        # Verify exact FP64 parity & bit-exact CUDAGraph replay invariance BEFORE timing!
        parity = dispatcher.verify_fp64_parity(
            tol=parity_tol,
            burst_steps=int(cfg.burst_size),
            repetition_penalty=1.05,
            prompt_token_ids=(3, 7, 19, 42),
            stop_token_ids=(),
            start_pos=0,
        )
        vram_peak = max(vram_peak, int(torch.cuda.memory_allocated(dev)))

        # Save clean initial state for apples-to-apples timing
        base_snap = dispatcher._snapshot_mutable_state_cpu()
        n_burst_iters = max(1, int(burst_iters))
        k_burst = int(cfg.burst_size)

        # 1. Timed CUDAGraph Burst-8 end-to-end wall time (includes 1 flush_burst per 8 tokens!)
        dispatcher._restore_mutable_state(base_snap)
        dispatcher.reset_sequence(prompt_token_ids=(3, 7, 19, 42), start_pos=0)
        dispatcher.run_burst_decode(burst_size=k_burst, repetition_penalty=1.05)  # warmup burst
        torch.cuda.synchronize(dev)

        dispatcher._restore_mutable_state(base_snap)
        dispatcher.reset_sequence(prompt_token_ids=(3, 7, 19, 42), start_pos=0)
        torch.cuda.synchronize(dev)
        t_cg_start = time.perf_counter()
        for _ in range(n_burst_iters):
            dispatcher.run_burst_decode(burst_size=k_burst, repetition_penalty=1.05)
        torch.cuda.synchronize(dev)
        cg_wall_ms = ((time.perf_counter() - t_cg_start) * 1000.0) / float(n_burst_iters * k_burst)

        # 2. Pure GPU-only CUDA-event time per token inside CUDAGraph (median of 3 repeats!)
        gpu_samples_ms: list[float] = []
        for _rep in range(3):
            dispatcher._restore_mutable_state(base_snap)
            dispatcher.reset_sequence(prompt_token_ids=(3, 7, 19, 42), start_pos=0)
            dispatcher._cuda_graph.replay()  # 1 untimed warmup replay
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(dev)
            ev0.record()
            for _ in range(n_burst_iters * k_burst):
                dispatcher._cuda_graph.replay()
            ev1.record()
            torch.cuda.synchronize(dev)
            gpu_samples_ms.append(float(ev0.elapsed_time(ev1)) / float(n_burst_iters * k_burst))
        gpu_samples_ms.sort()
        cg_gpu_only_ms = gpu_samples_ms[len(gpu_samples_ms) // 2]

        # 3. Fused .cubin chain launched eagerly (without CUDAGraph)
        n_eager = max(1, int(eager_iters))
        dispatcher._restore_mutable_state(base_snap)
        dispatcher.reset_sequence(prompt_token_ids=(3, 7, 19, 42), start_pos=0)
        dispatcher.execute_full_step_eager(
            repetition_penalty=1.05,
            run_sampler=True,
            allow_pdl_wait=cap_rec.pdl_captured,
            backend="cuda",
        )
        torch.cuda.synchronize(dev)
        t_fe0 = time.perf_counter()
        for _ in range(n_eager):
            dispatcher.execute_full_step_eager(
                repetition_penalty=1.05,
                run_sampler=True,
                allow_pdl_wait=cap_rec.pdl_captured,
                backend="cuda",
            )
        torch.cuda.synchronize(dev)
        fused_eager_ms = ((time.perf_counter() - t_fe0) * 1000.0) / float(n_eager)

        # 4. Unfused eager PyTorch baseline (with real per-token `.item()` host sync)
        dispatcher._restore_mutable_state(base_snap)
        execute_unfused_eager_step(
            dispatcher, do_host_sync_sample=True, recent_ids=[3, 7, 19, 42], repetition_penalty=1.05
        )
        torch.cuda.synchronize(dev)
        vram_peak = max(vram_peak, int(torch.cuda.memory_allocated(dev)))

        t_ue0 = time.perf_counter()
        for _ in range(n_eager):
            execute_unfused_eager_step(
                dispatcher,
                do_host_sync_sample=True,
                recent_ids=[3, 7, 19, 42],
                repetition_penalty=1.05,
            )
        torch.cuda.synchronize(dev)
        eager_sync_ms = ((time.perf_counter() - t_ue0) * 1000.0) / float(n_eager)

        # 5. Unfused eager PyTorch baseline (GPU-event time without host sync)
        ev_u0 = torch.cuda.Event(enable_timing=True)
        ev_u1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(dev)
        ev_u0.record()
        for _ in range(n_eager):
            execute_unfused_eager_step(
                dispatcher,
                do_host_sync_sample=False,
                recent_ids=[3, 7, 19, 42],
                repetition_penalty=1.05,
            )
        ev_u1.record()
        torch.cuda.synchronize(dev)
        eager_nosync_ms = float(ev_u0.elapsed_time(ev_u1)) / float(n_eager)
        vram_peak = max(vram_peak, int(torch.cuda.memory_allocated(dev)))

        vram_delta_mb = max(0.0, float(vram_peak - vram_before) / (1024.0 * 1024.0))
        budget_mb = float(vram_budget_bytes) / (1024.0 * 1024.0)
        if (vram_peak - vram_before) > int(vram_budget_bytes):
            raise HotLoopVRAMBudgetError(
                f"Benchmark peak VRAM delta ({vram_delta_mb:.2f} MB) exceeded {budget_mb:.2f} MB guard"
            )

        eff = estimate_hotloop_efficiency(cfg, dispatcher.layers)
        dev_name = str(torch.cuda.get_device_name(dev))

        return HotLoopBenchmarkReport(
            arch=cap_rec.arch,
            device_name=dev_name,
            num_layers=len(dispatcher.layers),
            deltanet_layers=eff.deltanet_layers,
            full_attn_layers=eff.full_attn_layers,
            burst_size=k_burst,
            eager_unfused_ms_per_tok=eager_sync_ms,
            eager_unfused_no_sync_ms_per_tok=eager_nosync_ms,
            fused_cubin_eager_ms_per_tok=fused_eager_ms,
            fused_cudagraph_ms_per_tok=cg_wall_ms,
            fused_cudagraph_gpu_only_ms_per_tok=cg_gpu_only_ms,
            speedup_vs_unfused_eager_x=eager_sync_ms / max(cg_wall_ms, 1e-6),
            speedup_gpu_only_x=eager_nosync_ms / max(cg_gpu_only_ms, 1e-6),
            launches_unfused_per_tok=eff.launches_unfused_per_token,
            launches_fused_per_tok=eff.launches_fused_per_token,
            launches_eliminated_per_tok=eff.launches_eliminated_per_token,
            hbm_bytes_saved_per_tok=eff.hbm_bytes_saved_per_token,
            vram_delta_mb=vram_delta_mb,
            vram_budget_mb=budget_mb,
            pdl_captured=cap_rec.pdl_captured,
            hlxb_receipts_active=cap_rec.hlxb_receipts_active,
            zero_spill_verified=bool(warm_info.get("zero_spill_verified", False)),
            parity=parity,
            kernels_chained=cap_rec.kernels_chained,
        )
    finally:
        dispatcher.close()
        del dispatcher
        torch.cuda.empty_cache()


# =============================================================================
# Section 9: Process Singleton & Clean Public Exports
# =============================================================================
_DEFAULT_DISPATCHER_LOCK = threading.Lock()
_DEFAULT_DISPATCHER: BlackwellHotLoopCubinDispatcher | None = None


def get_blackwell_hotloop_cubin_dispatcher(
    config: HotLoopConfig | None = None,
    *,
    device: Any = "cpu",
    force_new: bool = False,
) -> BlackwellHotLoopCubinDispatcher:
    """Return process-scoped (or fresh) `BlackwellHotLoopCubinDispatcher`."""
    global _DEFAULT_DISPATCHER
    if force_new:
        return BlackwellHotLoopCubinDispatcher(config=config, device=device)
    with _DEFAULT_DISPATCHER_LOCK:
        if _DEFAULT_DISPATCHER is None:
            _DEFAULT_DISPATCHER = BlackwellHotLoopCubinDispatcher(config=config, device=device)
        return _DEFAULT_DISPATCHER


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BlackwellHotLoopCubinDispatcher",
    "CaptureGraphReceipt",
    "DEFAULT_BENCH_VRAM_BUDGET_BYTES",
    "DEFAULT_BURST_SIZE",
    "DEFAULT_MAX_KV_LEN",
    "DEFAULT_MICRO_VOCAB_SIZE",
    "DEFAULT_PARITY_TOL",
    "DOWN_MODE_LUT2_COLD",
    "DOWN_MODE_PDL_SWIGLU",
    "HotLoopAddressDriftError",
    "HotLoopBenchmarkReport",
    "HotLoopConfig",
    "HotLoopDispatcherError",
    "HotLoopEfficiencyEstimate",
    "HotLoopLayerPlan",
    "HotLoopParityError",
    "HotLoopScratchpad",
    "HotLoopVRAMBudgetError",
    "LAYER_KIND_DELTANET",
    "LAYER_KIND_FULL_ATTN",
    "LoadedSuperoptKernelRecord",
    "ParityVerificationReport",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "QWEN4_ATTN_HEAD_DIM",
    "QWEN4_ATTN_H_KV",
    "QWEN4_ATTN_H_Q",
    "QWEN4_ATTN_ROT_DIM",
    "QWEN4_DELTANET_LAYERS",
    "QWEN4_DN_D_K",
    "QWEN4_DN_D_V",
    "QWEN4_DN_H_K",
    "QWEN4_DN_H_V",
    "QWEN4_FULL_ATTN_LAYERS",
    "QWEN4_FULL_ATTN_STRIDE",
    "QWEN4_HC_STREAMS",
    "QWEN4_HIDDEN_SIZE",
    "QWEN4_MOE_INTERMEDIATE",
    "QWEN4_NUM_EXPERTS",
    "QWEN4_NUM_LAYERS",
    "QWEN4_SHARED_INTERMEDIATE",
    "QWEN4_TOP_K",
    "STAGE1_MODE_FUSED_PDL",
    "STAGE1_MODE_SPLIT_SUPEROPT",
    "SuperoptHLXBRegistry",
    "VERSION",
    "benchmark_hotloop_vs_unfused_eager",
    "build_qwen4_micro_stack",
    "estimate_hotloop_efficiency",
    "execute_unfused_eager_step",
    "get_blackwell_hotloop_cubin_dispatcher",
    "reference_hotloop_step_fp64",
]
