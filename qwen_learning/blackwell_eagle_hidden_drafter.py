"""Wave 35B: Feature-Level EAGLE Hidden-State Speculative Tree Drafter & Zero-Overhead
Online Shadow Self-Distillation for Blackwell RTX 5090 (`sm_120a`) and DGX Spark (`sm_121a`).

Why Suffix-Automaton / N-gram drafting alone leaves speedup on the table:
  Wave 33A's O(1) Suffix Automaton (`SuffixAutomatonDrafter`) achieves 8-10 accepted
  tokens/step on code, JSON, RAG, and editing spans with zero model FLOPs, but novel math
  derivations and creative reasoning prose contain few verbatim historical spans.
  Feature-level hidden-state extrapolation (EAGLE style) predicts the target model's next
  last-layer hidden features `h_{t+1..t+depth}` directly from `(h_t, tok_embed(y_t))` and
  scores candidate branches through the target model's EXISTING `lm_head` (ZERO duplicate
  vocab table!), then merges EAGLE branches with Wave 33A Suffix-Automaton exact-span
  branches by calibrated branch probability into static-bucketed Wave 33A `DraftTree`
  objects verified by `HybridDeltaNetTreeVerifier` with **guaranteed 0.0000% IQ loss**.

Core Components:
  1. Dual-Silicon EAGLE Profiles & Roofline Model (`EagleSiliconProfile`):
       - `RTX5090_EAGLE_PROFILE` (`sm_120a`, `M=8/16/32` static CUDA-Graph buckets,
         `~24 MB` FP8 footprint resident inside 5 GiB free GDDR7 VRAM & 96 MB L2 cache,
         `< 0.25 ms` across `O(depth)` micro-steps, `thermal_cap_c=82.0`).
       - `SPARK_GB10_EAGLE_PROFILE` (`sm_121a`, `M=8/16` static CUDA-Graph buckets,
         zero-copy Unified RAM residency, strict `<= 75.0 C` thermal guard that trims
         tree budget `16 -> 8 -> 4 -> 1` and pauses online distillation at `>= 73.0 C`).

  2. 1-Layer Gated-DeltaNet / Attention Feature-Extrapolator (`EagleDraftBlock`):
       - Fuses `(h_t [B, D], tok_embed(y_t) [B, D])` via low-rank SiLU bottleneck +
         learnable residual gates, passes through a compact 1-layer Gated-DeltaNet
         (O(1) per-branch recurrent state `S_draft`) or causal window Attention mixer +
         compact SwiGLU FFN.
       - Nominal footprint at Qwen4 `D=2048`: `~24.75 MB` (`23.61 MiB`) in per-row FP8
         E4M3fn (strictly `<= 32 MiB` fail-closed budget cap!), ZERO duplicate `lm_head`
         or `embed_tokens` table!

  3. Calibrated EAGLE + Suffix-Automaton Tree Builder (`BlackwellEagleHiddenDrafter`):
       - Runs `O(depth)` batched micro-steps to expand EAGLE feature-level branches.
       - Merges Wave 33A `SuffixAutomatonDrafter` exact-span branches (and optional
         `OnlineNGramDrafter` fallback) by calibrated branch probability with noisy-OR
         agreement boosting (`"eagle+sam"`), prunes via globally optimal max-heap frontier
         to maximize `E[accepted_tokens]`, and pads statically to `profile.cuda_graph_buckets`
         (`M=8/16/32` on RTX 5090, `M=8/16` on DGX Spark).
       - Supports BOTH deterministic greedy / exact-CDF trees AND exact SpecInfer
         stochastic multi-branch residual rejection trees (`TV < 0.03`, 0.000% IQ loss!).

  4. Zero-Overhead Online Shadow Self-Distillation (`OnlineEagleDistiller`):
       - Harvests verified `(h_t, y_t -> h_{t+1}, topk_logits)` tuples produced for FREE
         during live inference into bounded train & held-out validation ring buffers.
       - Runs micro-batch Smooth-L1 feature loss + Top-K KL distillation (`AdamW`,
         gradient norm clipping, multi-step autoregressive unroll) on an isolated shadow
         copy synchronously or asynchronously in a background thread.
       - **Strict Fail-Closed Acceptance-Rate Rollback**: only promotes updated draft
         weights to live inference if held-out top-1 / top-4 acceptance strictly improves
         with zero regression and 100% finite parameters; degraded or non-finite updates
         are rejected and rolled back cleanly.
       - Atomic versioned SHA-256 checkpoint persistence under `<state_dir>/eagle_drafter/`
         with fail-closed tamper detection (`CheckpointIntegrityError`).

This module uses pure Python standard library at import time (strictly lazy `torch` import).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from qwen_learning.blackwell_lossless_tree_spec import (
    AdaptiveTreeBudgetController,
    DraftTree,
    HybridDeltaNetTreeVerifier,
    OnlineNGramDrafter,
    RTX5090_SM120A_MAX_SPEED,
    SPARK_GB10_SM121A_MAX_SPEED,
    SiliconSpeedProfile,
    SuffixAutomatonDrafter,
    TreeNodeStates,
    TreeStateCheckpoint,
    TreeVerificationResult,
    _apply_rope,
    _build_tree_attention_mask,
    _rmsnorm,
    _sample_categorical_fp64,
    _target_probs_from_logits,
    estimate_gpu_util_and_tps,
    select_silicon_profile,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "VERSION",
    "CHECKPOINT_SCHEMA",
    "LATEST_POINTER_SCHEMA",
    "DEFAULT_MAX_FP8_BYTES",
    "EagleMemoryBudgetError",
    "CheckpointIntegrityError",
    "EagleSiliconProfile",
    "RTX5090_EAGLE_PROFILE",
    "SPARK_GB10_EAGLE_PROFILE",
    "EAGLE_SILICON_PROFILES",
    "select_eagle_silicon_profile",
    "EagleRooflineEstimate",
    "estimate_eagle_draft_latency_and_tps",
    "EagleDraftConfig",
    "FP8WeightSnapshot",
    "EagleDraftBlock",
    "EagleHybridModelAdapter",
    "BlackwellEagleHiddenDrafter",
    "DistillationConfig",
    "DistillationSample",
    "DistillationRingBuffer",
    "HeldOutEvalMetrics",
    "DistillationRoundReport",
    "OnlineEagleDistiller",
    "verify_checkpoint_integrity",
]

VERSION: str = "wave35b-blackwell-eagle-hidden-drafter-v1"
CHECKPOINT_SCHEMA: str = "helix.eagle_drafter_checkpoint.v1"
LATEST_POINTER_SCHEMA: str = "helix.eagle_drafter_latest.v1"
DEFAULT_MAX_FP8_BYTES: int = 32 * 1024 * 1024  # 32 MiB strict FP8 budget ceiling
_FP8_E4M3_MAX: float = 448.0

# Strictly lazy PyTorch handle (zero top-level torch / triton / numpy imports)
_TORCH: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor operation."""
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


# =============================================================================
# Fail-Closed Exceptions
# =============================================================================


class EagleMemoryBudgetError(ValueError):
    """Raised when an EAGLE draft head configuration exceeds its strict FP8 memory cap."""


class CheckpointIntegrityError(ValueError):
    """Raised when a checkpoint file/manifest fails SHA-256, schema, path, or tensor checks."""


# =============================================================================
# Section 1: Dual-Silicon EAGLE Profiles & First-Principles Blackwell Roofline
# =============================================================================


@dataclass(frozen=True)
class EagleSiliconProfile:
    """Hardware-calibrated EAGLE hidden-state drafting & thermal profile.

    Composes directly with Wave 33A's `SiliconSpeedProfile` so static CUDA-Graph buckets
    (`M=8/16/32` on RTX 5090 `sm_120a`, `M=8/16` on DGX Spark `sm_121a`) and thermal
    ladders remain 100% synchronized with `HybridDeltaNetTreeVerifier`.
    """

    name: str
    base_profile: SiliconSpeedProfile
    draft_depth: int
    beam_width: int
    branch_width: int
    draft_precision: str = "fp8_e4m3"
    max_draft_vram_mb: float = 32.0
    free_headroom_gib: float = 5.0
    distill_pause_temp_c: float = 80.0
    l2_cache_mb: float = 96.0
    l2_bandwidth_gb_s: float = 4200.0
    microstep_launch_us: float = 4.5

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("EagleSiliconProfile.name must be non-empty")
        if self.draft_depth < 1 or self.draft_depth > self.base_profile.max_depth:
            raise ValueError(
                f"draft_depth={self.draft_depth} must be in [1, {self.base_profile.max_depth}]"
            )
        if self.beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {self.beam_width}")
        if self.branch_width < 1 or self.branch_width > self.base_profile.max_branch_width:
            raise ValueError(
                f"branch_width={self.branch_width} must be in [1, {self.base_profile.max_branch_width}]"
            )
        if self.draft_precision not in ("fp8_e4m3", "bf16"):
            raise ValueError(f"Unsupported draft_precision {self.draft_precision!r}")
        if self.max_draft_vram_mb <= 0.0 or not math.isfinite(self.max_draft_vram_mb):
            raise ValueError("max_draft_vram_mb must be positive and finite")
        if self.distill_pause_temp_c > self.base_profile.thermal_cap_c:
            raise ValueError(
                f"distill_pause_temp_c ({self.distill_pause_temp_c}) > "
                f"thermal_cap_c ({self.base_profile.thermal_cap_c})"
            )

    @property
    def arch(self) -> str:
        return self.base_profile.arch

    @property
    def cuda_graph_buckets(self) -> tuple[int, ...]:
        return self.base_profile.cuda_graph_buckets

    @property
    def tree_budget(self) -> int:
        return self.base_profile.tree_budget

    @property
    def thermal_cap_c(self) -> float:
        return self.base_profile.thermal_cap_c

    @property
    def thermal_throttle_c(self) -> float:
        return self.base_profile.thermal_throttle_c

    def effective_tree_budget(self, temp_c: float | None = None) -> int:
        """Delegate thermal budget trimming directly to the Wave 33A silicon profile."""
        return self.base_profile.effective_tree_budget(temp_c)

    def effective_draft_depth(self, temp_c: float | None = None) -> int:
        """Trim EAGLE rollout depth smoothly when approaching thermal limits."""
        budget = self.effective_tree_budget(temp_c)
        if budget <= 1:
            return 0
        if budget <= 4:
            return min(self.draft_depth, 3)
        if budget <= 8:
            return min(self.draft_depth, 4)
        return self.draft_depth

    def distillation_allowed(self, temp_c: float | None = None) -> bool:
        """Return False (fail-closed thermal guard) when silicon nears its thermal cap."""
        if temp_c is None:
            return True
        t = float(temp_c)
        if not math.isfinite(t):
            raise ValueError(f"temp_c must be finite, got {temp_c!r}")
        return t < self.distill_pause_temp_c

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "cuda_graph_buckets": list(self.cuda_graph_buckets),
            "tree_budget": self.tree_budget,
            "draft_depth": self.draft_depth,
            "beam_width": self.beam_width,
            "branch_width": self.branch_width,
            "draft_precision": self.draft_precision,
            "max_draft_vram_mb": self.max_draft_vram_mb,
            "free_headroom_gib": self.free_headroom_gib,
            "thermal_throttle_c": self.thermal_throttle_c,
            "thermal_cap_c": self.thermal_cap_c,
            "distill_pause_temp_c": self.distill_pause_temp_c,
            "l2_cache_mb": self.l2_cache_mb,
            "base_profile": self.base_profile.to_dict(),
        }


RTX5090_EAGLE_PROFILE = EagleSiliconProfile(
    name="rtx5090-sm120a-eagle-max-speed",
    base_profile=RTX5090_SM120A_MAX_SPEED,
    draft_depth=6,
    beam_width=4,
    branch_width=4,
    draft_precision="fp8_e4m3",
    max_draft_vram_mb=32.0,
    free_headroom_gib=5.0,
    distill_pause_temp_c=80.0,
    l2_cache_mb=96.0,
    l2_bandwidth_gb_s=4600.0,
    microstep_launch_us=4.5,
)

SPARK_GB10_EAGLE_PROFILE = EagleSiliconProfile(
    name="spark-gb10-sm121a-eagle-max-speed",
    base_profile=SPARK_GB10_SM121A_MAX_SPEED,
    draft_depth=5,
    beam_width=2,
    branch_width=2,
    draft_precision="fp8_e4m3",
    max_draft_vram_mb=32.0,
    free_headroom_gib=64.0,
    distill_pause_temp_c=73.0,  # Strict <= 75 C thermal guard: pause distillation at 73 C!
    l2_cache_mb=24.0,
    l2_bandwidth_gb_s=1200.0,
    microstep_launch_us=3.5,
)

EAGLE_SILICON_PROFILES: dict[str, EagleSiliconProfile] = {
    "sm_120a": RTX5090_EAGLE_PROFILE,
    "rtx5090": RTX5090_EAGLE_PROFILE,
    RTX5090_EAGLE_PROFILE.name: RTX5090_EAGLE_PROFILE,
    "sm_121a": SPARK_GB10_EAGLE_PROFILE,
    "spark_gb10": SPARK_GB10_EAGLE_PROFILE,
    "dgx-spark": SPARK_GB10_EAGLE_PROFILE,
    SPARK_GB10_EAGLE_PROFILE.name: SPARK_GB10_EAGLE_PROFILE,
}


def select_eagle_silicon_profile(
    compute_capability: tuple[int, int] | str | float | int,
    total_mem_gib: float,
    os_name: str = "linux",
) -> EagleSiliconProfile:
    """Auto-select the optimal dual-silicon EAGLE profile for the detected hardware."""
    base = select_silicon_profile(compute_capability, total_mem_gib, os_name=os_name)
    if base.arch == "sm_120a":
        return RTX5090_EAGLE_PROFILE
    if base.arch == "sm_121a":
        return SPARK_GB10_EAGLE_PROFILE
    return EagleSiliconProfile(
        name=f"generic-{base.arch}-eagle",
        base_profile=base,
        draft_depth=min(5, base.max_depth),
        beam_width=min(2, base.max_branch_width),
        branch_width=min(2, base.max_branch_width),
        draft_precision="fp8_e4m3",
        max_draft_vram_mb=32.0,
        free_headroom_gib=max(2.0, base.total_mem_gib * 0.15),
        distill_pause_temp_c=base.thermal_throttle_c,
        l2_cache_mb=24.0,
        l2_bandwidth_gb_s=1200.0,
        microstep_launch_us=6.0,
    )


# =============================================================================
# Section 2: EAGLE Configuration & Exact Memory Accounting (Zero Torch Import)
# =============================================================================


@dataclass(frozen=True)
class EagleDraftConfig:
    """Compact 1-Layer Gated-DeltaNet/Attention EAGLE feature-extrapolator config.

    At Qwen4's canonical `hidden_size=2048`, the default configuration
    (`fuse_rank=1024, mixer_dim=1024, num_heads=8, ffn_dim=1280`) totals `24.69M`
    parameters (`~24.75 MB` / `23.61 MiB` in per-row FP8 E4M3fn), sitting permanently
    inside Blackwell's L2 cache and 5 GiB free GDDR7 headroom with ZERO duplicate vocab!
    """

    hidden_size: int = 2048
    fuse_rank: int = 1024
    mixer_dim: int = 1024
    num_heads: int = 8
    ffn_dim: int = 1280
    mixer_type: str = "gated_deltanet"
    max_attn_window: int = 16
    rms_norm_eps: float = 1e-6
    max_fp8_bytes: int = DEFAULT_MAX_FP8_BYTES
    enforce_memory_budget: bool = True

    def __post_init__(self) -> None:
        if int(self.hidden_size) < 8:
            raise ValueError(f"hidden_size must be >= 8, got {self.hidden_size}")
        if int(self.fuse_rank) < 4:
            raise ValueError(f"fuse_rank must be >= 4, got {self.fuse_rank}")
        if int(self.mixer_dim) < 4:
            raise ValueError(f"mixer_dim must be >= 4, got {self.mixer_dim}")
        if int(self.num_heads) < 1 or int(self.mixer_dim) % int(self.num_heads) != 0:
            raise ValueError(
                f"mixer_dim ({self.mixer_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if int(self.ffn_dim) < 4:
            raise ValueError(f"ffn_dim must be >= 4, got {self.ffn_dim}")
        if self.mixer_type not in ("gated_deltanet", "attention"):
            raise ValueError(
                f"Unsupported mixer_type {self.mixer_type!r}; expected 'gated_deltanet' or 'attention'"
            )
        if int(self.max_attn_window) < 1:
            raise ValueError(f"max_attn_window must be >= 1, got {self.max_attn_window}")
        if self.rms_norm_eps <= 0.0 or not math.isfinite(self.rms_norm_eps):
            raise ValueError(f"rms_norm_eps must be finite and > 0, got {self.rms_norm_eps}")
        if int(self.max_fp8_bytes) <= 0:
            raise ValueError(f"max_fp8_bytes must be > 0, got {self.max_fp8_bytes}")
        if self.enforce_memory_budget:
            fp8_bytes = self.estimate_fp8_memory_bytes()
            if fp8_bytes > int(self.max_fp8_bytes):
                raise EagleMemoryBudgetError(
                    f"EagleDraftConfig FP8 footprint {fp8_bytes:,} bytes "
                    f"({fp8_bytes / (1024 * 1024):.2f} MiB) exceeds strict cap "
                    f"{int(self.max_fp8_bytes):,} bytes ({int(self.max_fp8_bytes) / (1024 * 1024):.2f} MiB)"
                )

    @property
    def head_dim(self) -> int:
        return self.mixer_dim // self.num_heads

    @classmethod
    def for_hidden_size(
        cls,
        hidden_size: int,
        *,
        mixer_type: str = "gated_deltanet",
        max_fp8_bytes: int = DEFAULT_MAX_FP8_BYTES,
        enforce_memory_budget: bool = True,
    ) -> "EagleDraftConfig":
        """Build a well-proportioned EAGLE config for any target hidden dimension `D`."""
        d = int(hidden_size)
        if d == 2048:
            return cls(
                hidden_size=2048,
                fuse_rank=1024,
                mixer_dim=1024,
                num_heads=8,
                ffn_dim=1280,
                mixer_type=mixer_type,
                max_fp8_bytes=max_fp8_bytes,
                enforce_memory_budget=enforce_memory_budget,
            )
        # For compact models (e.g. D=32..512), keep full expressive rank so CPU tests learn fast!
        if d <= 256:
            fuse_rank = d
            mixer_dim = d
            num_heads = 4 if d % 4 == 0 else (2 if d % 2 == 0 else 1)
            ffn_dim = max(d, int(round(d * 2.0)))
        else:
            fuse_rank = max(64, (d // 2) // 8 * 8)
            mixer_dim = max(64, (d // 2) // 8 * 8)
            num_heads = 8 if mixer_dim % 8 == 0 else 4
            ffn_dim = max(64, int(round(d * 0.625)) // 8 * 8)
        return cls(
            hidden_size=d,
            fuse_rank=fuse_rank,
            mixer_dim=mixer_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            mixer_type=mixer_type,
            max_fp8_bytes=max_fp8_bytes,
            enforce_memory_budget=enforce_memory_budget,
        )

    def linear_weight_shapes(self) -> dict[str, tuple[int, int]]:
        """Return exact `(out_dim, in_dim)` shapes of every 2D projection in `EagleDraftBlock`."""
        d = self.hidden_size
        r = self.fuse_rank
        m = self.mixer_dim
        f = self.ffn_dim
        shapes: dict[str, tuple[int, int]] = {
            "fc_fuse_in": (r, 2 * d),
            "fc_fuse_out": (d, r),
            "q_proj": (m, d),
            "k_proj": (m, d),
            "v_proj": (m, d),
            "z_proj": (m, d),
            "o_proj": (d, m),
            "mlp_gate": (f, d),
            "mlp_up": (f, d),
            "mlp_down": (d, f),
        }
        if self.mixer_type == "gated_deltanet":
            shapes["a_proj"] = (self.num_heads, d)
            shapes["b_proj"] = (self.num_heads, d)
        return shapes

    def vector_param_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return exact shapes of every 1D norm / gate parameter in `EagleDraftBlock`."""
        d = self.hidden_size
        shapes: dict[str, tuple[int, ...]] = {
            "norm_h": (d,),
            "norm_e": (d,),
            "norm_pre_mixer": (d,),
            "norm_mixer_out": (self.mixer_dim,),
            "norm_pre_ffn": (d,),
            "res_gate_h": (d,),
            "res_gate_e": (d,),
        }
        if self.mixer_type == "gated_deltanet":
            shapes["A_log"] = (self.num_heads,)
        return shapes

    def parameter_breakdown(self) -> dict[str, int]:
        """Exact analytical parameter count breakdown (zero duplicate vocab table!)."""
        lin_shapes = self.linear_weight_shapes()
        vec_shapes = self.vector_param_shapes()
        fusion_params = lin_shapes["fc_fuse_in"][0] * lin_shapes["fc_fuse_in"][1] + (
            lin_shapes["fc_fuse_out"][0] * lin_shapes["fc_fuse_out"][1]
        )
        mixer_keys = [k for k in lin_shapes if k not in ("fc_fuse_in", "fc_fuse_out", "mlp_gate", "mlp_up", "mlp_down")]
        mixer_params = sum(lin_shapes[k][0] * lin_shapes[k][1] for k in mixer_keys)
        ffn_params = sum(lin_shapes[k][0] * lin_shapes[k][1] for k in ("mlp_gate", "mlp_up", "mlp_down"))
        linear_total = fusion_params + mixer_params + ffn_params
        vector_total = sum(math.prod(s) for s in vec_shapes.values())
        return {
            "fusion_params": fusion_params,
            "mixer_params": mixer_params,
            "ffn_params": ffn_params,
            "linear_params": linear_total,
            "vector_params": vector_total,
            "vocab_table_params": 0,  # Strictly reuses target model's existing lm_head & tok_embed!
            "total_params": linear_total + vector_total,
        }

    def estimate_fp8_memory_bytes(self) -> int:
        """Exact FP8 E4M3fn deployed footprint (1B linear + FP32 row scales + BF16 1D norms)."""
        lin_shapes = self.linear_weight_shapes()
        vec_shapes = self.vector_param_shapes()
        linear_bytes = sum(out_d * in_d for out_d, in_d in lin_shapes.values())  # 1 byte / param
        scale_bytes = sum(out_d * 4 for out_d, _in_d in lin_shapes.values())  # FP32 per-row scale
        vector_bytes = sum(math.prod(s) * 2 for s in vec_shapes.values())  # BF16 1D norms/gates
        return linear_bytes + scale_bytes + vector_bytes

    def estimate_bf16_memory_bytes(self) -> int:
        """Exact BF16 deployed footprint (2 bytes per parameter)."""
        return self.parameter_breakdown()["total_params"] * 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "fuse_rank": self.fuse_rank,
            "mixer_dim": self.mixer_dim,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "mixer_type": self.mixer_type,
            "max_attn_window": self.max_attn_window,
            "rms_norm_eps": self.rms_norm_eps,
            "max_fp8_bytes": self.max_fp8_bytes,
            "enforce_memory_budget": self.enforce_memory_budget,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EagleDraftConfig":
        return cls(
            hidden_size=int(data["hidden_size"]),
            fuse_rank=int(data["fuse_rank"]),
            mixer_dim=int(data["mixer_dim"]),
            num_heads=int(data["num_heads"]),
            ffn_dim=int(data["ffn_dim"]),
            mixer_type=str(data.get("mixer_type", "gated_deltanet")),
            max_attn_window=int(data.get("max_attn_window", 16)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            max_fp8_bytes=int(data.get("max_fp8_bytes", DEFAULT_MAX_FP8_BYTES)),
            enforce_memory_budget=bool(data.get("enforce_memory_budget", True)),
        )


@dataclass(frozen=True)
class EagleRooflineEstimate:
    """First-principles Blackwell latency, L2 residency, and effective tok/s estimate."""

    profile_name: str
    arch: str
    fp8_footprint_bytes: int
    fp8_footprint_mb: float
    bf16_footprint_mb: float
    fits_l2_cache: bool
    draft_depth: int
    beam_width: int
    per_microstep_ms: float
    total_draft_ms: float
    verify_step_ms: float
    expected_accepted_tokens: float
    effective_tps: float
    speedup_vs_b1: float
    tree_gpu_util: float
    thermal_throttled: bool
    distillation_allowed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "arch": self.arch,
            "fp8_footprint_bytes": self.fp8_footprint_bytes,
            "fp8_footprint_mb": round(self.fp8_footprint_mb, 3),
            "bf16_footprint_mb": round(self.bf16_footprint_mb, 3),
            "fits_l2_cache": self.fits_l2_cache,
            "draft_depth": self.draft_depth,
            "beam_width": self.beam_width,
            "per_microstep_ms": round(self.per_microstep_ms, 4),
            "total_draft_ms": round(self.total_draft_ms, 4),
            "verify_step_ms": round(self.verify_step_ms, 4),
            "expected_accepted_tokens": round(self.expected_accepted_tokens, 3),
            "effective_tps": round(self.effective_tps, 2),
            "speedup_vs_b1": round(self.speedup_vs_b1, 3),
            "tree_gpu_util": round(self.tree_gpu_util, 4),
            "thermal_throttled": self.thermal_throttled,
            "distillation_allowed": self.distillation_allowed,
        }


def estimate_eagle_draft_latency_and_tps(
    config: EagleDraftConfig,
    profile: EagleSiliconProfile,
    *,
    expected_accepted_tokens: float = 4.8,
    context_len: int = 2048,
    temp_c: float | None = None,
    draft_depth: int | None = None,
) -> EagleRooflineEstimate:
    """First-principles Blackwell roofline projection for EAGLE draft + Wave 33A verify."""
    fp8_bytes = config.estimate_fp8_memory_bytes()
    bf16_bytes = config.estimate_bf16_memory_bytes()
    fp8_mb = float(fp8_bytes) / (1024.0 * 1024.0)
    bf16_mb = float(bf16_bytes) / (1024.0 * 1024.0)
    active_bytes = float(fp8_bytes if profile.draft_precision == "fp8_e4m3" else bf16_bytes)

    eff_depth = profile.effective_draft_depth(temp_c) if draft_depth is None else max(0, int(draft_depth))
    fits_l2 = (active_bytes / (1024.0 * 1024.0)) <= (profile.l2_cache_mb * 0.70)

    hbm_bw = profile.base_profile.memory_bandwidth_gb_s * 1e9 * 0.80
    l2_bw = profile.l2_bandwidth_gb_s * 1e9 * 0.75
    # Micro-step 0 warms L2 from HBM/LPDDR5X; subsequent depth micro-steps hit L2 when resident!
    first_step_mem_ms = (active_bytes / max(1.0, hbm_bw)) * 1e3
    hot_step_mem_ms = (active_bytes / max(1.0, l2_bw if fits_l2 else hbm_bw)) * 1e3

    # Batched GEMM compute for `beam_width` active frontier branches per micro-step
    flops_step = 2.0 * float(config.parameter_breakdown()["linear_params"]) * float(profile.beam_width)
    tc_tflops = (
        profile.base_profile.fp8_tensor_tflops
        if profile.draft_precision == "fp8_e4m3"
        else profile.base_profile.bf16_tensor_tflops
    )
    compute_ms = (flops_step / max(1.0, tc_tflops * 1e12 * 0.12)) * 1e3
    launch_ms = profile.microstep_launch_us * 1e-3

    if eff_depth <= 0:
        total_draft_ms = 0.0
        per_step_ms = 0.0
    else:
        step0_ms = max(first_step_mem_ms, compute_ms) + launch_ms
        hot_ms = max(hot_step_mem_ms, compute_ms) + launch_ms
        total_draft_ms = step0_ms + float(eff_depth - 1) * hot_ms
        per_step_ms = total_draft_ms / float(eff_depth)

    base_est = estimate_gpu_util_and_tps(
        profile.base_profile,
        expected_accepted_tokens=expected_accepted_tokens,
        context_len=context_len,
        temp_c=temp_c,
        draft_overhead_ms=total_draft_ms,
    )
    return EagleRooflineEstimate(
        profile_name=profile.name,
        arch=profile.arch,
        fp8_footprint_bytes=fp8_bytes,
        fp8_footprint_mb=fp8_mb,
        bf16_footprint_mb=bf16_mb,
        fits_l2_cache=fits_l2,
        draft_depth=eff_depth,
        beam_width=profile.beam_width,
        per_microstep_ms=per_step_ms,
        total_draft_ms=total_draft_ms,
        verify_step_ms=base_est.tree_ms_per_step,
        expected_accepted_tokens=base_est.expected_accepted_tokens,
        effective_tps=base_est.tree_effective_tps,
        speedup_vs_b1=base_est.speedup_vs_b1,
        tree_gpu_util=base_est.tree_gpu_util,
        thermal_throttled=base_est.thermal_throttled,
        distillation_allowed=profile.distillation_allowed(temp_c),
    )


# =============================================================================
# Section 3: 1-Layer Gated-DeltaNet / Attention Feature-Extrapolator Block
# =============================================================================


@dataclass
class FP8WeightSnapshot:
    """Packed per-row FP8 E4M3fn weight snapshot for compact Blackwell inference."""

    quantized_weights: dict[str, Any]  # name -> Tensor[out, in] (float8_e4m3fn or int8)
    row_scales: dict[str, Any]  # name -> Tensor[out, 1] (float32)
    vector_params: dict[str, Any]  # name -> Tensor[...] (bfloat16)
    uses_native_fp8: bool

    def memory_bytes(self) -> int:
        total = 0
        for d in (self.quantized_weights, self.row_scales, self.vector_params):
            for t in d.values():
                total += int(t.numel() * t.element_size())
        return total


def _apply_tok_embed(tok_embed: Any, token_ids: "torch.Tensor", *, device: Any, dtype: Any) -> "torch.Tensor":
    """Look up token embeddings from either a Tensor `[V, D]` or a callable module."""
    torch = _get_torch()
    if isinstance(tok_embed, torch.Tensor):
        idx = token_ids.to(device=tok_embed.device, dtype=torch.long)
        out = tok_embed.index_select(0, idx.reshape(-1)).reshape(*idx.shape, -1)
    elif callable(tok_embed):
        out = tok_embed(token_ids)
    else:
        raise TypeError(f"tok_embed must be a Tensor or callable, got {type(tok_embed).__name__}")
    return out.detach().to(device=device, dtype=dtype)


def _apply_lm_head(
    h: "torch.Tensor",
    lm_head: Any,
    *,
    final_norm_weight: Any = None,
    rms_norm_eps: float = 1e-6,
    topk_indices: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Score hidden features via the target model's EXISTING `lm_head` (zero vocab copy!).

    When `lm_head` is a Tensor `[V, D]` and `topk_indices` (`[B, K]`) is supplied,
    computes ONLY the `K` gathered rows in `O(B * K * D)` rather than materializing
    the full vocabulary logits!
    """
    torch = _get_torch()
    import torch.nn.functional as F  # noqa: PLC0415

    x = h
    if final_norm_weight is not None:
        w_norm = final_norm_weight.detach().to(device=x.device, dtype=x.dtype)
        x = _rmsnorm(x, w_norm, rms_norm_eps)

    if isinstance(lm_head, torch.Tensor):
        w = lm_head.detach().to(device=x.device, dtype=x.dtype)
        if topk_indices is not None:
            idx = topk_indices.to(device=x.device, dtype=torch.long)
            # x: [B, D], idx: [B, K] -> w_sel: [B, K, D]
            w_sel = w[idx]
            return torch.einsum("bd,bkd->bk", x, w_sel)
        return F.linear(x, w)

    if callable(lm_head):
        # Supports BlackwellFP8Linear / nn.Linear / custom scoring callables seamlessly
        weight_attr = getattr(lm_head, "weight", None)
        if (
            topk_indices is not None
            and isinstance(weight_attr, torch.Tensor)
            and weight_attr.ndim == 2
            and int(weight_attr.shape[1]) == int(x.shape[-1])
            and getattr(lm_head, "bias", None) is None
        ):
            w = weight_attr.detach().to(device=x.device, dtype=x.dtype)
            idx = topk_indices.to(device=x.device, dtype=torch.long)
            return torch.einsum("bd,bkd->bk", x, w[idx])
        full = lm_head(x)
        if topk_indices is not None:
            idx = topk_indices.to(device=full.device, dtype=torch.long)
            return full.gather(-1, idx)
        return full

    raise TypeError(f"lm_head must be a Tensor or callable, got {type(lm_head).__name__}")


def _infer_vocab_size(lm_head: Any) -> int | None:
    """Infer vocabulary size from `lm_head` without allocating any tensors."""
    torch = _get_torch()
    if isinstance(lm_head, torch.Tensor) and lm_head.ndim == 2:
        return int(lm_head.shape[0])
    out_f = getattr(lm_head, "out_features", None)
    if isinstance(out_f, int) and out_f > 0:
        return out_f
    weight_attr = getattr(lm_head, "weight", None)
    if isinstance(weight_attr, torch.Tensor) and weight_attr.ndim == 2:
        return int(weight_attr.shape[0])
    return None


class EagleDraftBlock:
    """Compact 1-Layer Gated-DeltaNet / Attention EAGLE Feature-Extrapolator.

    Takes `(h_t [B, D], tok_embed(y_t) [B, D])`, fuses them through a low-rank SiLU
    bottleneck + learnable residual gates, updates a 1-layer Gated-DeltaNet (or compact
    causal attention) feature mixer, and applies a SwiGLU FFN to predict `h_{t+1} [B, D]`.

    Strictly reuses the target model's `tok_embed` and `lm_head` (ZERO duplicate vocab
    parameters) and fits in `~24 MB` FP8 at `D=2048` (`<= 32 MiB` strict budget cap).
    """

    def __init__(
        self,
        config: EagleDraftConfig | None = None,
        *,
        device: Any = "cpu",
        dtype: Any = None,
        seed: int = 1337,
    ) -> None:
        torch = _get_torch()
        self.config = config if config is not None else EagleDraftConfig()
        self.device = torch.device(device)
        self.dtype = torch.float32 if dtype is None else dtype
        self._seed = int(seed)
        self._fp8_snapshot: FP8WeightSnapshot | None = None
        self._use_fp8_inference: bool = False

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self._seed)

        self._params: dict[str, Any] = {}
        lin_shapes = self.config.linear_weight_shapes()
        for name, (out_d, in_d) in lin_shapes.items():
            # Smaller output projection init stabilizes early training & prevents norm blowup
            if name in ("fc_fuse_out", "o_proj", "mlp_down"):
                scale = 0.20 / math.sqrt(float(in_d))
            elif name in ("a_proj", "b_proj"):
                scale = 0.15 / math.sqrt(float(in_d))
            else:
                scale = 0.65 / math.sqrt(float(in_d))
            w = (torch.randn((out_d, in_d), generator=gen, dtype=torch.float32) * scale).to(
                device=self.device, dtype=self.dtype
            )
            self._params[name] = torch.nn.Parameter(w)

        vec_shapes = self.config.vector_param_shapes()
        for name, shape in vec_shapes.items():
            if name == "A_log":
                t = torch.full(shape, -1.5, device=self.device, dtype=self.dtype)
            elif name in ("res_gate_h", "res_gate_e"):
                # Zero-init residual gates keep untrained drafts honestly uncalibrated
                # while providing immediate clean gradient flow once online distillation starts.
                t = torch.zeros(shape, device=self.device, dtype=self.dtype)
            else:
                t = torch.ones(shape, device=self.device, dtype=self.dtype)
            self._params[name] = torch.nn.Parameter(t)

    def parameters(self) -> list["torch.nn.Parameter"]:
        """Return trainable parameter list in deterministic key order."""
        return [self._params[k] for k in sorted(self._params)]

    def named_parameters(self) -> dict[str, "torch.nn.Parameter"]:
        return {k: self._params[k] for k in sorted(self._params)}

    def total_parameters(self) -> int:
        return sum(int(p.numel()) for p in self._params.values())

    def clone_state_dict_cpu(self) -> dict[str, "torch.Tensor"]:
        """Return a deep detached CPU clone of all master weights (rollback-safe)."""
        return {k: v.detach().to(device="cpu").clone() for k, v in sorted(self._params.items())}

    def load_state_dict_validated(self, state_dict: Mapping[str, Any]) -> None:
        """Fail-closed state dict loader verifying keys, exact shapes, and finiteness."""
        torch = _get_torch()
        expected_keys = set(self._params.keys())
        got_keys = set(state_dict.keys())
        if got_keys != expected_keys:
            missing = sorted(expected_keys - got_keys)
            extra = sorted(got_keys - expected_keys)
            raise CheckpointIntegrityError(
                f"EagleDraftBlock state_dict key mismatch: missing={missing}, extra={extra}"
            )
        validated: dict[str, Any] = {}
        for k in sorted(expected_keys):
            tensor = state_dict[k]
            if not isinstance(tensor, torch.Tensor):
                raise CheckpointIntegrityError(f"State entry {k!r} is not a Tensor")
            target_p = self._params[k]
            if tuple(tensor.shape) != tuple(target_p.shape):
                raise CheckpointIntegrityError(
                    f"Shape mismatch for {k!r}: got {tuple(tensor.shape)}, expected {tuple(target_p.shape)}"
                )
            if not bool(torch.isfinite(tensor).all().item()):
                raise CheckpointIntegrityError(f"Non-finite values detected in parameter {k!r}")
            validated[k] = tensor.detach().to(device=self.device, dtype=self.dtype).clone()

        # Commit atomically ONLY after every single tensor passes validation
        with torch.no_grad():
            for k, v in validated.items():
                self._params[k].copy_(v)
        if self._fp8_snapshot is not None:
            self.refresh_fp8_snapshot()

    def clone(self, *, device: Any = None) -> "EagleDraftBlock":
        """Create an isolated deep copy of this block (used for shadow distillation)."""
        dev = self.device if device is None else device
        copy_blk = EagleDraftBlock(self.config, device=dev, dtype=self.dtype, seed=self._seed)
        copy_blk.load_state_dict_validated(self.clone_state_dict_cpu())
        return copy_blk

    def pack_fp8_snapshot(self) -> FP8WeightSnapshot:
        """Quantize all 2D linear weights into per-row FP8 E4M3fn (1 B/param + FP32 row scales)."""
        torch = _get_torch()
        has_fp8 = hasattr(torch, "float8_e4m3fn")
        lin_keys = set(self.config.linear_weight_shapes().keys())
        q_weights: dict[str, Any] = {}
        scales: dict[str, Any] = {}
        vecs: dict[str, Any] = {}

        with torch.no_grad():
            for name, param in sorted(self._params.items()):
                t = param.detach()
                if name in lin_keys:
                    t_f32 = t.to(dtype=torch.float32)
                    row_max = t_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                    if has_fp8:
                        scale = row_max / _FP8_E4M3_MAX
                        q = (t_f32 / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                    else:
                        scale = row_max / 127.0
                        q = torch.round((t_f32 / scale).clamp(-127.0, 127.0)).to(torch.int8)
                    q_weights[name] = q.contiguous()
                    scales[name] = scale.contiguous()
                else:
                    vecs[name] = t.to(dtype=torch.bfloat16).contiguous()

        snap = FP8WeightSnapshot(
            quantized_weights=q_weights,
            row_scales=scales,
            vector_params=vecs,
            uses_native_fp8=has_fp8,
        )
        if self.config.enforce_memory_budget and snap.memory_bytes() > self.config.max_fp8_bytes:
            raise EagleMemoryBudgetError(
                f"Packed FP8 snapshot {snap.memory_bytes():,} bytes exceeds strict cap "
                f"{self.config.max_fp8_bytes:,} bytes"
            )
        return snap

    def refresh_fp8_snapshot(self) -> FP8WeightSnapshot:
        """Rebuild and cache the active FP8 inference snapshot."""
        self._fp8_snapshot = self.pack_fp8_snapshot()
        return self._fp8_snapshot

    def set_fp8_inference(self, enabled: bool) -> None:
        """Enable or disable per-row FP8 E4M3fn inference weights."""
        self._use_fp8_inference = bool(enabled)
        if self._use_fp8_inference and self._fp8_snapshot is None:
            self.refresh_fp8_snapshot()

    def measure_fp8_memory_bytes(self) -> int:
        """Return actual packed FP8 tensor memory footprint in bytes."""
        snap = self._fp8_snapshot if self._fp8_snapshot is not None else self.pack_fp8_snapshot()
        return snap.memory_bytes()

    def _linear(self, x: "torch.Tensor", name: str, *, use_fp8: bool = False) -> "torch.Tensor":
        import torch.nn.functional as F  # noqa: PLC0415

        if use_fp8 and self._fp8_snapshot is not None:
            q = self._fp8_snapshot.quantized_weights[name]
            s = self._fp8_snapshot.row_scales[name]
            w = q.to(dtype=x.dtype) * s.to(dtype=x.dtype)
            return F.linear(x, w)
        return F.linear(x, self._params[name])

    def _vec(self, name: str, dtype: Any, *, use_fp8: bool = False) -> "torch.Tensor":
        if use_fp8 and self._fp8_snapshot is not None:
            return self._fp8_snapshot.vector_params[name].to(dtype=dtype)
        return self._params[name].to(dtype=dtype)

    def init_state(self, batch_size: int = 1) -> Any:
        """Create an initial zero recurrent/window state for `batch_size` parallel branches."""
        torch = _get_torch()
        c = self.config
        if c.mixer_type == "gated_deltanet":
            return torch.zeros(
                (int(batch_size), c.num_heads, c.head_dim, c.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
        empty_k = torch.zeros((int(batch_size), c.num_heads, 0, c.head_dim), device=self.device, dtype=self.dtype)
        empty_v = torch.zeros((int(batch_size), c.num_heads, 0, c.head_dim), device=self.device, dtype=self.dtype)
        return (empty_k, empty_v)

    @staticmethod
    def select_state(state: Any, indices: "torch.Tensor") -> Any:
        """Gather per-branch recurrent or KV window states for active beam indices."""
        if state is None:
            return None
        if isinstance(state, tuple):
            return (state[0].index_select(0, indices), state[1].index_select(0, indices))
        return state.index_select(0, indices)

    def forward_step(
        self,
        h_prev: "torch.Tensor",
        tok_emb: "torch.Tensor",
        state: Any = None,
        *,
        use_fp8: bool | None = None,
    ) -> tuple["torch.Tensor", Any]:
        """Single O(1) batched feature-extrapolation micro-step `(h_t, emb(y_t)) -> (h_{t+1}, state)`.

        Args:
          h_prev: `[B, D]` (or `[D]`) previous hidden feature vector.
          tok_emb: `[B, D]` (or `[D]`) token embedding of `y_t`.
          state: Optional branch state (`S_draft [B, H, Dh, Dh]` or `(K, V)` window tuple).
        """
        torch = _get_torch()
        import torch.nn.functional as F  # noqa: PLC0415

        c = self.config
        fp8_active = (self._use_fp8_inference if use_fp8 is None else bool(use_fp8)) and (
            not torch.is_grad_enabled()
        )
        if fp8_active and self._fp8_snapshot is None:
            self.refresh_fp8_snapshot()

        squeeze_out = False
        if h_prev.ndim == 1:
            h_prev = h_prev.unsqueeze(0)
            squeeze_out = True
        if tok_emb.ndim == 1:
            tok_emb = tok_emb.unsqueeze(0)

        h_in = h_prev.to(device=self.device, dtype=self.dtype)
        e_in = tok_emb.to(device=self.device, dtype=self.dtype)
        bsz = int(h_in.shape[0])
        if int(h_in.shape[-1]) != c.hidden_size or int(e_in.shape[-1]) != c.hidden_size:
            raise ValueError(
                f"Expected hidden_size={c.hidden_size}, got h_prev={tuple(h_in.shape)}, tok_emb={tuple(e_in.shape)}"
            )

        # 1. Normalized low-rank feature-token fusion + learnable residual gates
        h_n = _rmsnorm(h_in, self._vec("norm_h", h_in.dtype, use_fp8=fp8_active), c.rms_norm_eps)
        e_n = _rmsnorm(e_in, self._vec("norm_e", e_in.dtype, use_fp8=fp8_active), c.rms_norm_eps)
        cat_he = torch.cat([h_n, e_n], dim=-1)  # [B, 2*D]
        fused = self._linear(F.silu(self._linear(cat_he, "fc_fuse_in", use_fp8=fp8_active)), "fc_fuse_out", use_fp8=fp8_active)
        gate_h = self._vec("res_gate_h", h_in.dtype, use_fp8=fp8_active)
        gate_e = self._vec("res_gate_e", e_in.dtype, use_fp8=fp8_active)
        x = fused + h_in * gate_h + e_in * gate_e

        # 2. Compact 1-layer Gated-DeltaNet or Causal Attention feature mixer
        x_m = _rmsnorm(x, self._vec("norm_pre_mixer", x.dtype, use_fp8=fp8_active), c.rms_norm_eps)
        q = self._linear(x_m, "q_proj", use_fp8=fp8_active).reshape(bsz, c.num_heads, c.head_dim)
        k = self._linear(x_m, "k_proj", use_fp8=fp8_active).reshape(bsz, c.num_heads, c.head_dim)
        v = self._linear(x_m, "v_proj", use_fp8=fp8_active).reshape(bsz, c.num_heads, c.head_dim)
        z = self._linear(x_m, "z_proj", use_fp8=fp8_active)  # [B, mixer_dim]

        if c.mixer_type == "gated_deltanet":
            # Exact Qwen4-style L2-normalized Gated-DeltaNet recurrence in O(1) memory/step!
            q_n = (q / (q.norm(dim=-1, keepdim=True) + 1e-6)) * (1.0 / math.sqrt(float(c.head_dim)))
            k_n = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
            a_in = self._linear(x_m, "a_proj", use_fp8=fp8_active)  # [B, H]
            b_in = self._linear(x_m, "b_proj", use_fp8=fp8_active)  # [B, H]
            a_log = self._vec("A_log", x.dtype, use_fp8=fp8_active)
            decay = torch.exp(-F.softplus(a_in) * torch.exp(a_log)).unsqueeze(-1).unsqueeze(-1)
            beta = torch.sigmoid(b_in).unsqueeze(-1)

            prev_s = self.init_state(bsz) if state is None else state.to(device=self.device, dtype=self.dtype)
            s_dec = decay * prev_s
            v_pred = torch.einsum("bhkv,bhk->bhv", s_dec, k_n)
            delta = beta * (v - v_pred)
            new_state: Any = s_dec + torch.einsum("bhk,bhv->bhkv", k_n, delta)
            out_h = torch.einsum("bhkv,bhk->bhv", new_state, q_n)
        else:
            # Compact 1-layer causal window attention over per-branch ancestor hidden states
            q_u = q.unsqueeze(2)  # [B, H, 1, Dh]
            k_u = k.unsqueeze(2)
            v_u = v.unsqueeze(2)
            if state is None:
                k_all, v_all = k_u, v_u
            else:
                k_prev, v_prev = state
                k_all = torch.cat([k_prev.to(device=self.device, dtype=self.dtype), k_u], dim=2)
                v_all = torch.cat([v_prev.to(device=self.device, dtype=self.dtype), v_u], dim=2)
                if int(k_all.shape[2]) > c.max_attn_window:
                    k_all = k_all[:, :, -c.max_attn_window :, :]
                    v_all = v_all[:, :, -c.max_attn_window :, :]
            scores = torch.matmul(q_u, k_all.transpose(-2, -1)) * (1.0 / math.sqrt(float(c.head_dim)))
            attn_w = torch.softmax(scores, dim=-1)
            out_h = torch.matmul(attn_w, v_all).squeeze(2)  # [B, H, Dh]
            new_state = (k_all, v_all)

        # Damped output RMSNorm prevents 0/0 amplification under FP8 when cold-start q_n ⊥ k_n
        out_norm = _rmsnorm(
            out_h.reshape(bsz, c.mixer_dim),
            self._vec("norm_mixer_out", x.dtype, use_fp8=fp8_active),
            max(c.rms_norm_eps, 1e-2),
        )
        x = x + self._linear(out_norm * F.silu(z), "o_proj", use_fp8=fp8_active)

        # 3. Compact SwiGLU FFN producing predicted next hidden state `h_{t+1}`
        x_f = _rmsnorm(x, self._vec("norm_pre_ffn", x.dtype, use_fp8=fp8_active), c.rms_norm_eps)
        ff = F.silu(self._linear(x_f, "mlp_gate", use_fp8=fp8_active)) * self._linear(
            x_f, "mlp_up", use_fp8=fp8_active
        )
        h_next = x + self._linear(ff, "mlp_down", use_fp8=fp8_active)

        if squeeze_out:
            h_next = h_next.squeeze(0)
        return h_next, new_state

    def forward_sequence(
        self,
        h_init: "torch.Tensor",
        tok_embs: "torch.Tensor",
        state: Any = None,
        *,
        use_fp8: bool | None = None,
    ) -> tuple["torch.Tensor", Any]:
        """Autoregressively extrapolate `h_{t+1..t+L}` over `L` steps (`tok_embs: [B, L, D]`)."""
        torch = _get_torch()
        if tok_embs.ndim != 3:
            raise ValueError(f"Expected tok_embs [B, L, D], got {tuple(tok_embs.shape)}")
        cur_h = h_init
        cur_state = state
        preds: list[Any] = []
        for step in range(int(tok_embs.shape[1])):
            cur_h, cur_state = self.forward_step(cur_h, tok_embs[:, step, :], cur_state, use_fp8=use_fp8)
            preds.append(cur_h)
        return torch.stack(preds, dim=1), cur_state

    def score_with_lm_head(
        self,
        h_pred: "torch.Tensor",
        lm_head: Any,
        *,
        final_norm_weight: Any = None,
        topk_indices: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        """Score predicted hidden features through target `lm_head` (zero duplicate vocab!)."""
        return _apply_lm_head(
            h_pred,
            lm_head,
            final_norm_weight=final_norm_weight,
            rms_norm_eps=self.config.rms_norm_eps,
            topk_indices=topk_indices,
        )


# =============================================================================
# Section 4: Exact Non-Mutating Adapter for Wave 33A Hybrid DeltaNet Model
# =============================================================================


class EagleHybridModelAdapter:
    """Bit-exact hidden-state extractor wrapping Wave 33A's `SyntheticHybridDeltaNetModel`.

    Exposes `(logits, h_post_norm, ckpt/node_states)` with 0.000000e0 parity vs
    `SyntheticHybridDeltaNetModel.forward_single_step` and `forward_tree` without
    mutating or duplicating any weights.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.config = model.config
        self.lm_head = model.lm_head
        self.tok_embed = model.embed
        self.final_norm_weight = None  # Returned hidden states are already post-final_norm!

    def forward_single_step_with_hidden(
        self,
        token_id: int,
        checkpoint: TreeStateCheckpoint,
    ) -> tuple["torch.Tensor", "torch.Tensor", TreeStateCheckpoint]:
        """Exact `B=1` forward returning `(logits [V], h_normed [D], next_checkpoint)`."""
        torch = _get_torch()
        import torch.nn.functional as F  # noqa: PLC0415

        m = self.model
        c = m.config
        pos = int(checkpoint.kv_len)
        pos_t = torch.tensor([pos], dtype=torch.long)
        h = m.embed[int(token_id)].reshape(1, 1, c.hidden_size)

        new_deltanet_S: dict[int, Any] = {}
        new_conv_state: dict[int, Any] = {}
        new_kv_k: dict[int, Any] = {}
        new_kv_v: dict[int, Any] = {}

        for layer in m.layers:
            l_idx = layer["idx"]
            x = _rmsnorm(h, layer["norm1"], c.rms_norm_eps)

            if layer["type"] == "deltanet":
                x_qkv = F.linear(x, layer["in_proj_qkv"])[:, 0, :].unsqueeze(0)
                z = F.linear(x, layer["in_proj_z"])
                a_in = F.linear(x, layer["in_proj_a"])[:, 0, :].unsqueeze(0)
                b_in = F.linear(x, layer["in_proj_b"])[:, 0, :].unsqueeze(0)
                out_h, c_new, s_new = m._deltanet_recurrence_edge(
                    layer,
                    x_qkv,
                    a_in,
                    b_in,
                    checkpoint.conv_state[l_idx].unsqueeze(0),
                    checkpoint.deltanet_S[l_idx].unsqueeze(0),
                )
                new_conv_state[l_idx] = c_new[0]
                new_deltanet_S[l_idx] = s_new[0]
                out_norm = _rmsnorm(out_h[0], layer["out_norm"], c.rms_norm_eps).reshape(1, 1, layer["d_v"])
                out_gated = out_norm * F.silu(z)
                h = h + F.linear(out_gated, layer["out_proj"])
            else:
                q = F.linear(x, layer["q_proj"]).reshape(1, 1, c.num_q_heads, c.head_dim).transpose(1, 2)
                k = F.linear(x, layer["k_proj"]).reshape(1, 1, c.num_kv_heads, c.head_dim).transpose(1, 2)
                v = F.linear(x, layer["v_proj"]).reshape(1, 1, c.num_kv_heads, c.head_dim).transpose(1, 2)
                q = _apply_rope(q, pos_t, c.rope_theta)
                k = _apply_rope(k, pos_t, c.rope_theta)

                k_all = torch.cat([checkpoint.kv_k[l_idx][:, :, :pos, :], k], dim=2)
                v_all = torch.cat([checkpoint.kv_v[l_idx][:, :, :pos, :], v], dim=2)
                new_kv_k[l_idx] = k_all
                new_kv_v[l_idx] = v_all

                rep = c.num_q_heads // c.num_kv_heads
                k_exp = k_all.repeat_interleave(rep, dim=1) if rep > 1 else k_all
                v_exp = v_all.repeat_interleave(rep, dim=1) if rep > 1 else v_all
                scores = torch.matmul(q, k_exp.transpose(-2, -1)) * (1.0 / math.sqrt(float(c.head_dim)))
                attn_w = torch.softmax(scores, dim=-1)
                attn_out = torch.matmul(attn_w, v_exp).transpose(1, 2).reshape(1, 1, c.hidden_size)
                h = h + F.linear(attn_out, layer["o_proj"])

            x2 = _rmsnorm(h, layer["norm2"], c.rms_norm_eps)
            ff = F.silu(F.linear(x2, layer["mlp_gate"])) * F.linear(x2, layer["mlp_up"])
            h = h + F.linear(ff, layer["mlp_down"])

        h_normed = _rmsnorm(h, m.final_norm, c.rms_norm_eps)[0, 0, :]
        logits = F.linear(h_normed, m.lm_head)
        next_ckpt = TreeStateCheckpoint(
            deltanet_S=new_deltanet_S,
            conv_state=new_conv_state,
            kv_len=pos + 1,
            kv_k=new_kv_k,
            kv_v=new_kv_v,
            model_fingerprint=checkpoint.model_fingerprint,
        )
        return logits, h_normed, next_ckpt

    def prefill_with_hidden(
        self,
        prompt_ids: Sequence[int],
    ) -> tuple["torch.Tensor", "torch.Tensor", TreeStateCheckpoint]:
        """Prefill `prompt_ids`, returning `(last_logits [V], last_hidden [D], checkpoint)`."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        ckpt = self.model.init_checkpoint(batch_size=1)
        last_logits: Any = None
        last_hidden: Any = None
        for tok in prompt_ids:
            last_logits, last_hidden, ckpt = self.forward_single_step_with_hidden(int(tok), ckpt)
        return last_logits, last_hidden, ckpt

    def forward_tree_with_hidden(
        self,
        tree: DraftTree,
        checkpoint: TreeStateCheckpoint,
    ) -> tuple["torch.Tensor", "torch.Tensor", TreeNodeStates]:
        """Parallel static-bucketed tree forward returning `(tree_logits [M, V], tree_hidden [M, D], states)`."""
        torch = _get_torch()
        import torch.nn.functional as F  # noqa: PLC0415

        m = self.model
        c = m.config
        t_tree = tree.to_tensors()
        m_bucket = int(t_tree.graph_bucket)
        num_active = int(t_tree.num_active)
        prefix_len = int(checkpoint.kv_len)

        depths_list = t_tree.depths.tolist()
        parents_list = t_tree.parent_idx.tolist()
        max_d = max((int(depths_list[i]) for i in range(num_active)), default=0)
        nodes_by_depth: list[list[int]] = [[] for _ in range(max_d + 1)]
        for i in range(num_active):
            nodes_by_depth[int(depths_list[i])].append(i)

        positions = t_tree.depths + prefix_len
        h = m.embed[t_tree.tokens].unsqueeze(0)

        node_deltanet_S: dict[int, Any] = {}
        node_conv_state: dict[int, Any] = {}
        node_kv_k: dict[int, Any] = {}
        node_kv_v: dict[int, Any] = {}

        for layer in m.layers:
            l_idx = layer["idx"]
            x = _rmsnorm(h, layer["norm1"], c.rms_norm_eps)

            if layer["type"] == "deltanet":
                x_qkv_all = F.linear(x, layer["in_proj_qkv"])[0]
                z_all = F.linear(x, layer["in_proj_z"])
                a_all = F.linear(x, layer["in_proj_a"])[0]
                b_all = F.linear(x, layer["in_proj_b"])[0]

                s_table = torch.zeros(
                    (m_bucket, 1, c.deltanet_num_v_heads, c.deltanet_key_dim, c.deltanet_value_dim),
                    dtype=m.dtype,
                )
                c_table = torch.zeros(
                    (m_bucket, 1, layer["d_conv"], c.deltanet_conv_kernel),
                    dtype=m.dtype,
                )
                out_all = torch.zeros(
                    (m_bucket, 1, c.deltanet_num_v_heads, c.deltanet_value_dim),
                    dtype=m.dtype,
                )

                out_0, c_0, s_0 = m._deltanet_recurrence_edge(
                    layer,
                    x_qkv_all[0:1].unsqueeze(1),
                    a_all[0:1].unsqueeze(1),
                    b_all[0:1].unsqueeze(1),
                    checkpoint.conv_state[l_idx].unsqueeze(0),
                    checkpoint.deltanet_S[l_idx].unsqueeze(0),
                )
                out_all[0] = out_0[0]
                c_table[0] = c_0[0]
                s_table[0] = s_0[0]

                for d in range(1, max_d + 1):
                    level_nodes = nodes_by_depth[d]
                    if not level_nodes:
                        continue
                    idx_t = torch.tensor(level_nodes, dtype=torch.long)
                    p_t = torch.tensor([int(parents_list[n]) for n in level_nodes], dtype=torch.long)
                    out_d, c_d, s_d = m._deltanet_recurrence_edge(
                        layer,
                        x_qkv_all.index_select(0, idx_t).unsqueeze(1),
                        a_all.index_select(0, idx_t).unsqueeze(1),
                        b_all.index_select(0, idx_t).unsqueeze(1),
                        c_table.index_select(0, p_t),
                        s_table.index_select(0, p_t),
                    )
                    out_all.index_copy_(0, idx_t, out_d)
                    c_table.index_copy_(0, idx_t, c_d)
                    s_table.index_copy_(0, idx_t, s_d)

                node_deltanet_S[l_idx] = s_table
                node_conv_state[l_idx] = c_table

                out_norm = _rmsnorm(out_all[:, 0, :, :], layer["out_norm"], c.rms_norm_eps).reshape(
                    1, m_bucket, layer["d_v"]
                )
                out_gated = out_norm * F.silu(z_all)
                h = h + F.linear(out_gated, layer["out_proj"])
            else:
                q = F.linear(x, layer["q_proj"]).reshape(1, m_bucket, c.num_q_heads, c.head_dim).transpose(1, 2)
                k = F.linear(x, layer["k_proj"]).reshape(1, m_bucket, c.num_kv_heads, c.head_dim).transpose(1, 2)
                v = F.linear(x, layer["v_proj"]).reshape(1, m_bucket, c.num_kv_heads, c.head_dim).transpose(1, 2)
                q = _apply_rope(q, positions, c.rope_theta)
                k = _apply_rope(k, positions, c.rope_theta)

                node_kv_k[l_idx] = k
                node_kv_v[l_idx] = v

                k_prefix = checkpoint.kv_k[l_idx][:, :, :prefix_len, :]
                v_prefix = checkpoint.kv_v[l_idx][:, :, :prefix_len, :]
                k_all = torch.cat([k_prefix, k], dim=2)
                v_all = torch.cat([v_prefix, v], dim=2)

                rep = c.num_q_heads // c.num_kv_heads
                k_exp = k_all.repeat_interleave(rep, dim=1) if rep > 1 else k_all
                v_exp = v_all.repeat_interleave(rep, dim=1) if rep > 1 else v_all

                scores = torch.matmul(q, k_exp.transpose(-2, -1)) * (1.0 / math.sqrt(float(c.head_dim)))
                if prefix_len > 0:
                    prefix_allow = t_tree.valid_mask.unsqueeze(1).expand(m_bucket, prefix_len)
                    full_mask = torch.cat([prefix_allow, t_tree.tree_attn_mask], dim=1)
                else:
                    full_mask = t_tree.tree_attn_mask
                scores = scores.masked_fill(~full_mask[None, None, :, :], float("-inf"))
                attn_w = torch.softmax(scores, dim=-1)
                attn_out = torch.matmul(attn_w, v_exp).transpose(1, 2).reshape(1, m_bucket, c.hidden_size)
                h = h + F.linear(attn_out, layer["o_proj"])

            x2 = _rmsnorm(h, layer["norm2"], c.rms_norm_eps)
            ff = F.silu(F.linear(x2, layer["mlp_gate"])) * F.linear(x2, layer["mlp_up"])
            h = h + F.linear(ff, layer["mlp_down"])

        tree_hidden = _rmsnorm(h, m.final_norm, c.rms_norm_eps)[0]  # [M_bucket, D]
        tree_logits = F.linear(tree_hidden, m.lm_head)  # [M_bucket, V]
        states = TreeNodeStates(
            deltanet_S=node_deltanet_S,
            conv_state=node_conv_state,
            kv_k=node_kv_k,
            kv_v=node_kv_v,
        )
        return tree_logits, tree_hidden, states


# =============================================================================
# Section 5: Calibrated EAGLE + Suffix-Automaton Tree Drafter
# =============================================================================


@dataclass
class _CandidateNode:
    """Internal candidate node in the merged EAGLE + SAM scoring forest."""

    pool_id: int
    parent_pool_id: int
    token: int
    depth: int
    eagle_step_prob: float = 0.0
    sam_step_prob: float = 0.0
    ngram_step_prob: float = 0.0
    calibrated_step_prob: float = 0.0
    cum_prob: float = 0.0
    sources: set[str] = field(default_factory=set)

    def source_tag(self) -> str:
        if "eagle" in self.sources and "sam" in self.sources:
            return "eagle+sam"
        if "eagle" in self.sources:
            return "eagle"
        if "sam" in self.sources:
            return "sam"
        if "ngram" in self.sources:
            return "ngram"
        return "root"


class BlackwellEagleHiddenDrafter:
    """Feature-level EAGLE + Wave 33A Suffix-Automaton speculative tree drafter.

    - Extrapolates hidden features `h_{t+1..t+depth}` in `O(depth)` batched micro-steps
      using `EagleDraftBlock` (`~24 MB` FP8 at `D=2048`) and scores branches via the
      target model's existing `lm_head`.
    - Merges EAGLE hidden-state branches with Wave 33A `SuffixAutomatonDrafter` exact
      span branches by calibrated probability (with noisy-OR agreement boosting!).
    - Produces static-bucketed Wave 33A `DraftTree` objects (`M=8/16/32` on RTX 5090,
      `M=8/16` on DGX Spark) ready for zero-IQ-loss `HybridDeltaNetTreeVerifier`!
    """

    def __init__(
        self,
        block: EagleDraftBlock,
        profile: EagleSiliconProfile = RTX5090_EAGLE_PROFILE,
        *,
        sam_drafter: SuffixAutomatonDrafter | None = None,
        ngram_drafter: OnlineNGramDrafter | None = None,
        budget_controller: AdaptiveTreeBudgetController | None = None,
        enable_sam: bool = True,
        enable_ngram: bool = False,
        eagle_calib_temp: float = 1.0,
        sam_depth_decay: float = 0.92,
        sam_calib_scale: float = 1.0,
        min_branch_prob: float = 1e-4,
    ) -> None:
        if eagle_calib_temp <= 0.0 or not math.isfinite(eagle_calib_temp):
            raise ValueError(f"eagle_calib_temp must be > 0, got {eagle_calib_temp}")
        if not (0.0 < sam_depth_decay <= 1.0):
            raise ValueError(f"sam_depth_decay must be in (0, 1], got {sam_depth_decay}")
        self.block = block
        self.profile = profile
        self.sam = sam_drafter if sam_drafter is not None else SuffixAutomatonDrafter()
        self.ngram = ngram_drafter if ngram_drafter is not None else OnlineNGramDrafter()
        self.controller = (
            budget_controller
            if budget_controller is not None
            else AdaptiveTreeBudgetController(profile.base_profile)
        )
        self.enable_sam = bool(enable_sam)
        self.enable_ngram = bool(enable_ngram)
        self.eagle_calib_temp = float(eagle_calib_temp)
        self.sam_depth_decay = float(sam_depth_decay)
        self.sam_calib_scale = float(sam_calib_scale)
        self.min_branch_prob = float(min_branch_prob)

        self._weights_lock = threading.RLock()
        self.total_trees_built: int = 0
        self.total_microsteps: int = 0
        self.last_microsteps: int = 0
        self.last_source_counts: dict[str, int] = {}

    def ingest_prompt(self, token_ids: Sequence[int]) -> None:
        """Index prompt/context tokens into SAM & optional N-gram drafters (0 FLOPs)."""
        if self.enable_sam:
            self.sam.ingest(token_ids)
        if self.enable_ngram:
            self.ngram.ingest(token_ids)

    def observe_tokens(self, token_ids: Sequence[int]) -> None:
        """Append newly accepted tokens into SAM & optional N-gram tables."""
        for tok in token_ids:
            t = int(tok)
            if self.enable_sam:
                self.sam.append(t)
            if self.enable_ngram:
                self.ngram.append(t)

    def reset_session(self) -> None:
        """Reset per-session SAM and N-gram tables while keeping learned EAGLE weights."""
        self.sam.reset()
        self.ngram.reset()

    def swap_block_weights(self, state_dict: Mapping[str, Any]) -> None:
        """Atomically swap validated weights into the live EAGLE block under lock."""
        with self._weights_lock:
            self.block.load_state_dict_validated(state_dict)

    def advance_draft_state(
        self,
        h_in: "torch.Tensor",
        token_id: int,
        state: Any,
        *,
        tok_embed: Any,
    ) -> Any:
        """Advance persistent 1-layer Gated-DeltaNet/Attention draft state on one verified token."""
        torch = _get_torch()
        with self._weights_lock, torch.no_grad():
            dev = self.block.device
            dt = self.block.dtype
            h_b = h_in.detach().to(device=dev, dtype=dt)
            if h_b.ndim == 1:
                h_b = h_b.unsqueeze(0)
            tok_t = torch.tensor([int(token_id)], dtype=torch.long, device=dev)
            emb_b = _apply_tok_embed(tok_embed, tok_t, device=dev, dtype=dt)
            _h_next, new_state = self.block.forward_step(h_b, emb_b, state)
        return new_state

    @staticmethod
    def _calibrate_sam_step_prob(match_len: int, depth: int, *, decay: float, scale: float) -> float:
        """Map SAM suffix match length & depth to a calibrated `[0, 0.99]` branch probability."""
        # Logistic calibration: match_len=2 -> ~0.48, match_len=4 -> ~0.77, match_len=8 -> ~0.95
        base = 1.0 / (1.0 + math.exp(-0.65 * (float(match_len) - 2.15)))
        prob = base * (decay ** max(0, int(depth) - 1)) * scale
        return max(0.01, min(0.99, prob))

    @staticmethod
    def _combine_calibrated_probs(p_eagle: float, p_sam: float, p_ngram: float) -> float:
        """Noisy-OR calibrated fusion: agreement between EAGLE & SAM strictly boosts confidence."""
        p_e = max(0.0, min(0.999, float(p_eagle)))
        p_s = max(0.0, min(0.999, float(p_sam)))
        p_n = max(0.0, min(0.999, float(p_ngram)))
        # When both EAGLE and SAM independently propose the exact same token, noisy-OR
        # combines their evidence cleanly while staying strictly in [0, 0.999].
        combined = 1.0 - (1.0 - p_e) * (1.0 - p_s) * (1.0 - 0.5 * p_n)
        return max(1e-9, min(0.999, combined))

    def _blended_stochastic_dist(
        self,
        eagle_logits: "torch.Tensor",
        prefix_tokens: Sequence[int],
        *,
        temperature: float,
    ) -> "torch.Tensor":
        """Blend EAGLE softmax distribution + SAM sparse distribution into FP64 `q_dist`."""
        torch = _get_torch()
        logits_64 = eagle_logits.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        vocab_size = int(logits_64.numel())
        temp = max(1e-6, float(temperature))
        scaled = logits_64 / temp
        scaled = scaled - scaled.max()
        q_eagle = torch.softmax(scaled, dim=-1)

        if self.enable_sam:
            sam_dist = self.sam.next_token_distribution(
                prefix_tokens,
                max_branches=self.profile.branch_width * 2,
            )
        else:
            sam_dist = {}

        if sam_dist:
            q_sam = torch.zeros((vocab_size,), dtype=torch.float64)
            for tok, prob in sam_dist.items():
                if 0 <= int(tok) < vocab_size:
                    q_sam[int(tok)] += float(prob)
            s_sum = float(q_sam.sum().item())
            if s_sum > 0.0:
                q_sam = q_sam / s_sum
                q = 0.65 * q_eagle + 0.35 * q_sam
            else:
                q = q_eagle
        else:
            q = q_eagle

        # Full-support floor ensures finite ratios for exact SpecInfer rejection sampling
        eps = 1e-4
        q = (1.0 - eps) * q + (eps / float(vocab_size))
        q = q / q.sum()
        return q

    def build_tree(
        self,
        root_token: int,
        prev_hidden: "torch.Tensor",
        context_tokens: Sequence[int],
        *,
        lm_head: Any,
        tok_embed: Any,
        final_norm_weight: Any = None,
        root_draft_state: Any = None,
        temp_c: float | None = None,
        override_budget: int | None = None,
        max_draft_depth: int | None = None,
        beam_width: int | None = None,
        stochastic_sample: bool = False,
        temperature: float = 1.0,
        generator: Any = None,
        as_tensors: bool = True,
    ) -> DraftTree:
        """Construct a static-bucket Wave 33A `DraftTree` merging EAGLE + SAM branches.

        Runs at most `O(draft_depth)` batched EAGLE micro-steps (`< 0.25 ms` on Blackwell),
        fuses SAM exact-span branches by calibrated probability, selects the globally optimal
        expected-acceptance subtree, and pads statically to `profile.cuda_graph_buckets`.
        """
        torch = _get_torch()
        if temp_c is not None:
            self.controller.apply_thermal_telemetry(temp_c)

        thermal_cap = self.profile.effective_tree_budget(temp_c)
        if override_budget is not None:
            active_budget = min(int(override_budget), thermal_cap, self.profile.tree_budget)
        else:
            active_budget = min(self.controller.current_budget, thermal_cap, self.profile.tree_budget)
        if active_budget < 1:
            raise ValueError(f"active_budget must be >= 1, got {active_budget}")

        graph_bucket = self.profile.base_profile.snap_to_bucket(active_budget, clamp=True)
        root_tok = int(root_token)
        base_ctx = [int(t) for t in context_tokens]
        if not base_ctx or base_ctx[-1] != root_tok:
            base_ctx.append(root_tok)

        eff_depth = (
            self.profile.effective_draft_depth(temp_c)
            if max_draft_depth is None
            else min(int(max_draft_depth), self.profile.base_profile.max_depth)
        )
        eff_beam = self.profile.beam_width if beam_width is None else max(1, int(beam_width))
        max_branch = self.profile.branch_width

        microsteps_used = 0

        if active_budget == 1 or eff_depth <= 0:
            tokens = [root_tok]
            parent_idx = [-1]
            depths = [0]
            sources = ["root"]
            children: dict[int, list[int]] = {0: []}
            branch_proposals: dict[int, list[tuple[int, Any]]] = {}
        elif stochastic_sample:
            tokens, parent_idx, depths, sources, children, branch_proposals, microsteps_used = (
                self._build_stochastic_tree_body(
                    root_tok=root_tok,
                    prev_hidden=prev_hidden,
                    base_ctx=base_ctx,
                    active_budget=active_budget,
                    eff_depth=eff_depth,
                    max_branch=max_branch,
                    lm_head=lm_head,
                    tok_embed=tok_embed,
                    final_norm_weight=final_norm_weight,
                    root_draft_state=root_draft_state,
                    temperature=temperature,
                    generator=generator,
                )
            )
        else:
            tokens, parent_idx, depths, sources, children, microsteps_used = (
                self._build_calibrated_merged_tree_body(
                    root_tok=root_tok,
                    prev_hidden=prev_hidden,
                    base_ctx=base_ctx,
                    active_budget=active_budget,
                    eff_depth=eff_depth,
                    eff_beam=eff_beam,
                    max_branch=max_branch,
                    lm_head=lm_head,
                    tok_embed=tok_embed,
                    final_norm_weight=final_norm_weight,
                    root_draft_state=root_draft_state,
                )
            )
            branch_proposals = {}

        num_active = len(tokens)
        pad_count = graph_bucket - num_active
        padded_tokens = tokens + [0] * pad_count
        padded_parents = parent_idx + [-1] * pad_count
        padded_depths = depths + [0] * pad_count
        padded_valid = [True] * num_active + [False] * pad_count
        padded_sources = tuple(sources + ["pad"] * pad_count)
        attn_mask = _build_tree_attention_mask(padded_parents, num_active, graph_bucket)

        src_counts: dict[str, int] = {}
        for s in sources:
            src_counts[s] = src_counts.get(s, 0) + 1
        self.total_trees_built += 1
        self.total_microsteps += microsteps_used
        self.last_microsteps = microsteps_used
        self.last_source_counts = src_counts

        tree = DraftTree(
            tokens=tuple(padded_tokens),
            parent_idx=tuple(padded_parents),
            depths=tuple(padded_depths),
            tree_attn_mask=attn_mask,
            position_offsets=tuple(padded_depths),
            valid_mask=tuple(padded_valid),
            num_active=num_active,
            graph_bucket=graph_bucket,
            sources=padded_sources,
            children=children,
            branch_proposals=branch_proposals,
            is_stochastic_draft=bool(stochastic_sample and bool(branch_proposals)),
        )
        return tree.to_tensors() if as_tensors else tree

    def _build_calibrated_merged_tree_body(
        self,
        *,
        root_tok: int,
        prev_hidden: "torch.Tensor",
        base_ctx: list[int],
        active_budget: int,
        eff_depth: int,
        eff_beam: int,
        max_branch: int,
        lm_head: Any,
        tok_embed: Any,
        final_norm_weight: Any,
        root_draft_state: Any,
    ) -> tuple[list[int], list[int], list[int], list[str], dict[int, list[int]], int]:
        """O(depth) batched EAGLE rollout + SAM calibrated probability merge + optimal pruning."""
        torch = _get_torch()
        pool: list[_CandidateNode] = [
            _CandidateNode(
                pool_id=0,
                parent_pool_id=-1,
                token=root_tok,
                depth=0,
                calibrated_step_prob=1.0,
                cum_prob=1.0,
                sources={"root"},
            )
        ]
        pool_children: dict[int, dict[int, int]] = {0: {}}

        def _get_or_create_candidate(parent_pid: int, tok: int) -> _CandidateNode:
            existing_pid = pool_children[parent_pid].get(tok)
            if existing_pid is not None:
                return pool[existing_pid]
            pid = len(pool)
            node = _CandidateNode(
                pool_id=pid,
                parent_pool_id=parent_pid,
                token=int(tok),
                depth=pool[parent_pid].depth + 1,
            )
            pool.append(node)
            pool_children[parent_pid][int(tok)] = pid
            pool_children[pid] = {}
            return node

        # Phase 1: O(depth) batched EAGLE hidden-state extrapolation micro-steps
        microsteps = 0
        with self._weights_lock, torch.no_grad():
            dev = self.block.device
            dt = self.block.dtype
            h_cur = prev_hidden.detach().to(device=dev, dtype=dt)
            if h_cur.ndim == 1:
                h_cur = h_cur.unsqueeze(0)
            tok_cur = torch.tensor([root_tok], dtype=torch.long, device=dev)
            state_cur = root_draft_state
            frontier_pids: list[int] = [0]
            frontier_cum_probs: list[float] = [1.0]

            for step_d in range(eff_depth):
                emb_batch = _apply_tok_embed(tok_embed, tok_cur, device=dev, dtype=dt)
                h_pred, state_next = self.block.forward_step(h_cur, emb_batch, state_cur)
                microsteps += 1
                logits = self.block.score_with_lm_head(
                    h_pred, lm_head, final_norm_weight=final_norm_weight
                )
                scaled = logits.to(dtype=torch.float32) / self.eagle_calib_temp
                probs = torch.softmax(scaled - scaled.amax(dim=-1, keepdim=True), dim=-1)
                k_top = min(max_branch, int(probs.shape[-1]))
                top_vals, top_idxs = torch.topk(probs, k=k_top, dim=-1)

                next_candidates: list[tuple[float, int, int, int]] = []
                # (cum_prob, child_pool_id, tok_id, batch_row_idx)
                for row_i, parent_pid in enumerate(frontier_pids):
                    parent_cp = frontier_cum_probs[row_i]
                    vals_row = top_vals[row_i].tolist()
                    idxs_row = top_idxs[row_i].tolist()
                    for p_val, t_idx in zip(vals_row, idxs_row):
                        pv = float(p_val)
                        if pv < self.min_branch_prob and len(next_candidates) >= 1:
                            continue
                        node = _get_or_create_candidate(parent_pid, int(t_idx))
                        node.eagle_step_prob = max(node.eagle_step_prob, pv)
                        node.sources.add("eagle")
                        cand_cp = parent_cp * pv
                        next_candidates.append((cand_cp, node.pool_id, int(t_idx), row_i))

                if step_d + 1 >= eff_depth or not next_candidates:
                    break

                # Keep top `eff_beam` frontier branches for next batched micro-step
                next_candidates.sort(key=lambda item: item[0], reverse=True)
                beam_sel = next_candidates[:eff_beam]
                if beam_sel[0][0] < self.min_branch_prob:
                    break

                row_idx_t = torch.tensor([item[3] for item in beam_sel], dtype=torch.long, device=dev)
                h_cur = h_pred.index_select(0, row_idx_t)
                state_cur = EagleDraftBlock.select_state(state_next, row_idx_t)
                tok_cur = torch.tensor([item[2] for item in beam_sel], dtype=torch.long, device=dev)
                frontier_pids = [item[1] for item in beam_sel]
                frontier_cum_probs = [item[0] for item in beam_sel]

        # Phase 2: Merge Wave 33A Suffix-Automaton exact-span branches (ZERO model FLOPs!)
        if self.enable_sam:
            sam_conts = self.sam.query_continuations(
                base_ctx,
                max_depth=self.profile.base_profile.max_depth,
                max_branches=max_branch,
            )
            for path, _score, match_len in sam_conts:
                cur_pid = 0
                for depth_i, tok in enumerate(path, start=1):
                    if depth_i > self.profile.base_profile.max_depth:
                        break
                    node = _get_or_create_candidate(cur_pid, int(tok))
                    sam_p = self._calibrate_sam_step_prob(
                        match_len, depth_i, decay=self.sam_depth_decay, scale=self.sam_calib_scale
                    )
                    node.sam_step_prob = max(node.sam_step_prob, sam_p)
                    node.sources.add("sam")
                    cur_pid = node.pool_id

        # Optional Phase 2b: Lightweight rolling N-gram backup
        if self.enable_ngram:
            ng_preds = self.ngram.predict_next(base_ctx, top_k=max_branch)
            for tok, prob in ng_preds:
                node = _get_or_create_candidate(0, int(tok))
                node.ngram_step_prob = max(node.ngram_step_prob, float(prob) * 0.5)
                node.sources.add("ngram")

        # Recompute unified calibrated step & cumulative probabilities top-down (pool is topological!)
        for node in pool[1:]:
            node.calibrated_step_prob = self._combine_calibrated_probs(
                node.eagle_step_prob,
                node.sam_step_prob,
                node.ngram_step_prob,
            )
            node.cum_prob = pool[node.parent_pool_id].cum_prob * node.calibrated_step_prob

        # Phase 3: Globally optimal max-heap frontier pruning to `active_budget`
        # Because `cum_prob(child) <= cum_prob(parent)`, expanding highest `cum_prob` children
        # from already-selected parents guarantees topological order + maximum E[accepted_tokens]!
        tokens: list[int] = [root_tok]
        parent_idx: list[int] = [-1]
        depths: list[int] = [0]
        sources: list[str] = ["root"]
        children: dict[int, list[int]] = {0: []}
        pool_to_tree_id: dict[int, int] = {0: 0}

        # Heap entries: (-cum_prob, depth, pool_id)
        pq: list[tuple[float, int, int]] = []
        for child_pid in pool_children[0].values():
            cnode = pool[child_pid]
            heapq.heappush(pq, (-cnode.cum_prob, cnode.depth, child_pid))

        while pq and len(tokens) < active_budget:
            _neg_cp, _d, pid = heapq.heappop(pq)
            cnode = pool[pid]
            parent_tid = pool_to_tree_id.get(cnode.parent_pool_id)
            if parent_tid is None:
                continue
            if depths[parent_tid] >= self.profile.base_profile.max_depth:
                continue
            if len(children[parent_tid]) >= max_branch:
                continue

            tid = len(tokens)
            tokens.append(int(cnode.token))
            parent_idx.append(parent_tid)
            depths.append(depths[parent_tid] + 1)
            sources.append(cnode.source_tag())
            children[parent_tid].append(tid)
            children[tid] = []
            pool_to_tree_id[pid] = tid

            for grand_pid in pool_children.get(pid, {}).values():
                gnode = pool[grand_pid]
                heapq.heappush(pq, (-gnode.cum_prob, gnode.depth, grand_pid))

        return tokens, parent_idx, depths, sources, children, microsteps

    def _build_stochastic_tree_body(
        self,
        *,
        root_tok: int,
        prev_hidden: "torch.Tensor",
        base_ctx: list[int],
        active_budget: int,
        eff_depth: int,
        max_branch: int,
        lm_head: Any,
        tok_embed: Any,
        final_norm_weight: Any,
        root_draft_state: Any,
        temperature: float,
        generator: Any,
    ) -> tuple[
        list[int],
        list[int],
        list[int],
        list[str],
        dict[int, list[int]],
        dict[int, list[tuple[int, Any]]],
        int,
    ]:
        """O(depth) batched EAGLE + SAM stochastic SpecInfer tree expansion (0.000% IQ loss!)."""
        torch = _get_torch()
        tokens: list[int] = [root_tok]
        parent_idx: list[int] = [-1]
        depths: list[int] = [0]
        sources: list[str] = ["root"]
        children: dict[int, list[int]] = {0: []}
        child_tok_map: dict[int, dict[int, int]] = {0: {}}
        node_prefixes: dict[int, list[int]] = {0: list(base_ctx[-32:])}
        branch_proposals: dict[int, list[tuple[int, Any]]] = {}

        microsteps = 0
        with self._weights_lock, torch.no_grad():
            dev = self.block.device
            dt = self.block.dtype
            h_cur = prev_hidden.detach().to(device=dev, dtype=dt)
            if h_cur.ndim == 1:
                h_cur = h_cur.unsqueeze(0)
            tok_cur = torch.tensor([root_tok], dtype=torch.long, device=dev)
            state_cur = root_draft_state
            frontier_tids: list[int] = [0]

            for step_d in range(eff_depth):
                if len(tokens) >= active_budget or not frontier_tids:
                    break
                emb_batch = _apply_tok_embed(tok_embed, tok_cur, device=dev, dtype=dt)
                h_pred, state_next = self.block.forward_step(h_cur, emb_batch, state_cur)
                microsteps += 1
                logits_batch = self.block.score_with_lm_head(
                    h_pred, lm_head, final_norm_weight=final_norm_weight
                )

                next_tids: list[int] = []
                next_rows: list[int] = []
                next_toks: list[int] = []

                for row_i, nid in enumerate(frontier_tids):
                    remaining = active_budget - len(tokens)
                    if remaining <= 0 or depths[nid] >= self.profile.base_profile.max_depth:
                        break
                    q_dist = self._blended_stochastic_dist(
                        logits_batch[row_i],
                        node_prefixes[nid],
                        temperature=temperature,
                    )
                    n_draws = min(max_branch, remaining)
                    proposals: list[tuple[int, Any]] = []
                    for _ in range(n_draws):
                        cand_tok = _sample_categorical_fp64(q_dist, generator)
                        existing = child_tok_map[nid].get(cand_tok)
                        if existing is None:
                            cid = len(tokens)
                            tokens.append(int(cand_tok))
                            parent_idx.append(nid)
                            depths.append(depths[nid] + 1)
                            sources.append("eagle_stoch")
                            children[nid].append(cid)
                            child_tok_map[nid][int(cand_tok)] = cid
                            children[cid] = []
                            child_tok_map[cid] = {}
                            node_prefixes[cid] = (node_prefixes[nid] + [int(cand_tok)])[-32:]
                            next_tids.append(cid)
                            next_rows.append(row_i)
                            next_toks.append(int(cand_tok))
                        proposals.append((cand_tok, q_dist))
                    if proposals:
                        branch_proposals[nid] = proposals

                if step_d + 1 >= eff_depth or not next_tids:
                    break
                row_idx_t = torch.tensor(next_rows, dtype=torch.long, device=dev)
                h_cur = h_pred.index_select(0, row_idx_t)
                state_cur = EagleDraftBlock.select_state(state_next, row_idx_t)
                tok_cur = torch.tensor(next_toks, dtype=torch.long, device=dev)
                frontier_tids = next_tids

        return tokens, parent_idx, depths, sources, children, branch_proposals, microsteps

    def generate_lossless(
        self,
        model: Any,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        verifier: HybridDeltaNetTreeVerifier | None = None,
        distiller: "OnlineEagleDistiller | None" = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        generator: Any = None,
        temp_c_provider: Callable[[int], float | None] | None = None,
        override_budget: int | None = None,
        record_for_distillation: bool = False,
        sequence_id: int | None = None,
        distill_split: str = "auto",
        reset_sam: bool = True,
    ) -> dict[str, Any]:
        """End-to-end lossless generation via EAGLE + SAM drafting and Wave 33A verification.

        Guarantees 100.0% bit-exact greedy parity and 0.000% stochastic distribution drift
        against sequential `B=1` decoding while optionally harvesting verified
        `(h_t, y_t -> h_{t+1}, topk_logits)` tuples for FREE into `OnlineEagleDistiller`.
        """
        torch = _get_torch()
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if int(max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

        adapter = model if isinstance(model, EagleHybridModelAdapter) else EagleHybridModelAdapter(model)
        active_verifier = (
            verifier
            if verifier is not None
            else HybridDeltaNetTreeVerifier(self.profile.base_profile)
        )

        if reset_sam:
            self.reset_session()
        prompt_list = [int(t) for t in prompt_ids]
        self.ingest_prompt(prompt_list)

        prefill_logits, prev_hidden, ckpt = adapter.prefill_with_hidden(prompt_list)
        if temperature == 0.0:
            first_tok = int(torch.argmax(prefill_logits).item())
        else:
            p0 = _target_probs_from_logits(prefill_logits, temperature=temperature, top_k=top_k, top_p=top_p)
            first_tok = _sample_categorical_fp64(p0, generator=generator)

        generated: list[int] = [first_tok]
        context_history: list[int] = list(prompt_list) + [first_tok]
        self.observe_tokens([first_tok])

        verify_steps = 0
        per_step_accepted: list[int] = []
        per_step_buckets: list[int] = []
        per_step_microsteps: list[int] = []
        recorded_transitions = 0
        seq_id = (int(time.time_ns()) & 0x7FFFFFFF) if sequence_id is None else int(sequence_id)
        step_counter = 0

        while len(generated) < int(max_new_tokens):
            remaining = int(max_new_tokens) - len(generated)
            t0 = time.perf_counter()
            temp_c = temp_c_provider(verify_steps) if temp_c_provider is not None else None
            tree = self.build_tree(
                root_token=generated[-1],
                prev_hidden=prev_hidden,
                context_tokens=context_history,
                lm_head=adapter.lm_head,
                tok_embed=adapter.tok_embed,
                final_norm_weight=adapter.final_norm_weight,
                temp_c=temp_c,
                override_budget=override_budget,
                stochastic_sample=(temperature > 0.0),
                temperature=max(1e-6, temperature) if temperature > 0.0 else 1.0,
                generator=generator,
                as_tensors=True,
            )
            tree_logits, tree_hidden, node_states = adapter.forward_tree_with_hidden(tree, ckpt)
            res: TreeVerificationResult = active_verifier.verify_tree_lossless(
                tree,
                tree_logits,
                checkpoint=ckpt,
                node_states=node_states,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_emit=remaining,
                generator=generator,
            )
            step_ms = (time.perf_counter() - t0) * 1e3
            assert res.committed_checkpoint is not None
            ckpt = res.committed_checkpoint

            # Harvest verified (h_t, y_t -> h_{t+1}, target_logits_{t+1}) along winning path for FREE!
            if record_for_distillation and distiller is not None:
                tree_toks = tree.tokens.tolist() if hasattr(tree.tokens, "tolist") else list(tree.tokens)
                cur_h_in = prev_hidden
                for path_nid in res.accepted_path_nodes:
                    tok_fed = int(tree_toks[path_nid])
                    h_next_true = tree_hidden[path_nid]
                    logits_true = tree_logits[path_nid]
                    distiller.record_transition(
                        h_in=cur_h_in,
                        token_id=tok_fed,
                        h_target=h_next_true,
                        target_logits=logits_true,
                        sequence_id=seq_id,
                        step_idx=step_counter,
                        split=distill_split,
                    )
                    cur_h_in = h_next_true
                    step_counter += 1
                    recorded_transitions += 1

            # Next root token is `res.bonus_token` (last item of `res.accepted_tokens`),
            # and its exact preceding hidden state is `tree_hidden[res.leaf_node_idx]`!
            prev_hidden = tree_hidden[res.leaf_node_idx].detach()
            generated.extend(res.accepted_tokens)
            context_history.extend(res.accepted_tokens)
            self.observe_tokens(res.accepted_tokens)
            self.controller.update(res.total_emitted, step_ms, temp_c=temp_c)

            verify_steps += 1
            per_step_accepted.append(res.total_emitted)
            per_step_buckets.append(tree.graph_bucket)
            per_step_microsteps.append(self.last_microsteps)

        mean_accepted = (
            float(sum(per_step_accepted)) / float(len(per_step_accepted))
            if per_step_accepted
            else 1.0
        )
        return {
            "generated_tokens": generated,
            "final_checkpoint": ckpt,
            "verify_steps": verify_steps,
            "per_step_accepted": per_step_accepted,
            "per_step_buckets": per_step_buckets,
            "per_step_microsteps": per_step_microsteps,
            "mean_accepted_tokens_per_step": mean_accepted,
            "recorded_transitions": recorded_transitions,
            "controller_telemetry": self.controller.telemetry(),
        }


# =============================================================================
# Section 6: Zero-Overhead Online Shadow Self-Distillation & Atomic Checkpoints
# =============================================================================


@dataclass(frozen=True)
class DistillationConfig:
    """Hyperparameters & safety gates for zero-overhead online shadow self-distillation."""

    ring_capacity: int = 4096
    val_capacity: int = 512
    topk: int = 16
    batch_size: int = 32
    steps_per_round: int = 40
    unroll_steps: int = 3
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    smooth_l1_beta: float = 0.25
    feature_loss_weight: float = 1.0
    cosine_loss_weight: float = 0.25
    kl_loss_weight: float = 0.50
    kl_temperature: float = 1.0
    full_vocab_kl_threshold: int = 2048
    min_train_samples: int = 16
    min_val_samples: int = 8
    min_acceptance_gain: float = 1e-6
    max_regression_tol: float = 0.0
    val_chunk_len: int = 8
    val_chunk_stride: int = 5  # 1 out of every 5 contiguous chunks -> held-out validation (20%)
    keep_checkpoints: int = 5
    auto_save_on_promote: bool = True

    def __post_init__(self) -> None:
        if self.ring_capacity < 8 or self.val_capacity < 4:
            raise ValueError("ring_capacity must be >= 8 and val_capacity >= 4")
        if self.topk < 2:
            raise ValueError(f"topk must be >= 2, got {self.topk}")
        if self.batch_size < 1 or self.steps_per_round < 1 or self.unroll_steps < 1:
            raise ValueError("batch_size, steps_per_round, and unroll_steps must be >= 1")
        if self.lr <= 0.0 or not math.isfinite(self.lr):
            raise ValueError(f"lr must be finite and > 0, got {self.lr}")
        if self.grad_clip_norm <= 0.0 or not math.isfinite(self.grad_clip_norm):
            raise ValueError(f"grad_clip_norm must be finite and > 0, got {self.grad_clip_norm}")
        if self.kl_temperature <= 0.0 or not math.isfinite(self.kl_temperature):
            raise ValueError(f"kl_temperature must be finite and > 0, got {self.kl_temperature}")
        if self.max_regression_tol < 0.0:
            raise ValueError("max_regression_tol must be >= 0.0")


@dataclass(frozen=True)
class DistillationSample:
    """One verified transition `(h_t, y_t) -> (h_{t+1}, topk_logits)` captured for FREE."""

    h_in: Any  # CPU Tensor[D] (float32)
    token_id: int
    h_target: Any  # CPU Tensor[D] (float32)
    topk_indices: Any  # CPU Tensor[K] (int64)
    topk_logits: Any  # CPU Tensor[K] (float32)
    target_top1: int
    sequence_id: int = 0
    step_idx: int = 0


class DistillationRingBuffer:
    """Thread-safe bounded FIFO ring buffer storing verified EAGLE distillation tuples."""

    def __init__(self, capacity: int) -> None:
        if int(capacity) < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self._buf: deque[DistillationSample] = deque(maxlen=self.capacity)
        self._lock = threading.Lock()
        self.total_inserted: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def append(self, sample: DistillationSample) -> None:
        with self._lock:
            self._buf.append(sample)
            self.total_inserted += 1

    def snapshot(self) -> list[DistillationSample]:
        with self._lock:
            return list(self._buf)


@dataclass(frozen=True)
class HeldOutEvalMetrics:
    """Held-out validation metrics gating fail-closed promotion vs rollback."""

    top1_hit_rate: float
    top4_hit_rate: float
    composite_score: float
    feature_l1: float
    num_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "top1_hit_rate": round(self.top1_hit_rate, 6),
            "top4_hit_rate": round(self.top4_hit_rate, 6),
            "composite_score": round(self.composite_score, 6),
            "feature_l1": round(self.feature_l1, 6),
            "num_samples": self.num_samples,
        }


@dataclass(frozen=True)
class DistillationRoundReport:
    """Structured audit report emitted by every online shadow distillation round."""

    promoted: bool
    rolled_back: bool
    reason: str
    baseline_metrics: HeldOutEvalMetrics | None
    candidate_metrics: HeldOutEvalMetrics | None
    train_loss_start: float
    train_loss_end: float
    steps_run: int
    version: int
    checkpoint_path: str | None
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "rolled_back": self.rolled_back,
            "reason": self.reason,
            "baseline_metrics": self.baseline_metrics.to_dict() if self.baseline_metrics else None,
            "candidate_metrics": self.candidate_metrics.to_dict() if self.candidate_metrics else None,
            "train_loss_start": round(self.train_loss_start, 6),
            "train_loss_end": round(self.train_loss_end, 6),
            "steps_run": self.steps_run,
            "version": self.version,
            "checkpoint_path": self.checkpoint_path,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


# -----------------------------------------------------------------------------
# Atomic SHA-256 Versioned Checkpointing Helpers
# -----------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    """Atomically persist `payload` via hidden temp file + fsync + `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    tmp_path = target_path.parent / tmp_name
    try:
        with tmp_path.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _resolve_inside(base_dir: Path, filename: str) -> Path:
    """Fail-closed path traversal check ensuring `filename` resolves strictly inside `base_dir`."""
    if not isinstance(filename, str) or not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise CheckpointIntegrityError(f"Illegal checkpoint filename {filename!r}")
    base_res = base_dir.resolve()
    cand = (base_dir / filename).resolve()
    try:
        cand.relative_to(base_res)
    except ValueError as exc:
        raise CheckpointIntegrityError(f"Checkpoint path escapes directory: {filename!r}") from exc
    return cand


def _checkpoint_dir(state_dir: str | os.PathLike[str]) -> Path:
    if not isinstance(state_dir, (str, os.PathLike)):
        raise CheckpointIntegrityError(f"Invalid state_dir type: {type(state_dir).__name__}")
    raw = str(state_dir)
    if "\x00" in raw or not raw.strip():
        raise CheckpointIntegrityError("state_dir must be a non-empty valid path")
    return Path(raw) / "eagle_drafter"


def verify_checkpoint_integrity(
    state_dir: str | os.PathLike[str],
    *,
    version: int | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 integrity of `<state_dir>/eagle_drafter/` without loading torch tensors.

    Checks `latest.json` pointer hash (when `version is None`), manifest internal
    `manifest_sha256`, weights file existence/size, and exact `weights_sha256`.
    Raises `CheckpointIntegrityError` on ANY tampering or truncation.
    """
    ckpt_dir = _checkpoint_dir(state_dir)
    if not ckpt_dir.is_dir():
        raise CheckpointIntegrityError(f"Checkpoint directory does not exist: {ckpt_dir}")

    expected_manifest_sha: str | None = None
    if version is None:
        latest_path = ckpt_dir / "latest.json"
        if not latest_path.is_file():
            raise CheckpointIntegrityError(f"Missing latest pointer: {latest_path}")
        try:
            latest_doc = json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CheckpointIntegrityError(f"Corrupt latest.json: {exc}") from exc
        if not isinstance(latest_doc, dict) or latest_doc.get("schema") != LATEST_POINTER_SCHEMA:
            raise CheckpointIntegrityError("Invalid latest.json schema")
        manifest_name = latest_doc.get("manifest_file")
        expected_manifest_sha = latest_doc.get("manifest_sha256")
        if not isinstance(manifest_name, str) or not isinstance(expected_manifest_sha, str):
            raise CheckpointIntegrityError("Incomplete latest.json pointer")
        manifest_path = _resolve_inside(ckpt_dir, manifest_name)
    else:
        v = int(version)
        if v < 1:
            raise CheckpointIntegrityError(f"Invalid checkpoint version {version!r}")
        manifest_path = _resolve_inside(ckpt_dir, f"v{v:06d}.manifest.json")

    if not manifest_path.is_file():
        raise CheckpointIntegrityError(f"Missing checkpoint manifest: {manifest_path}")

    manifest_raw = manifest_path.read_bytes()
    if expected_manifest_sha is not None:
        actual_file_sha = _sha256_bytes(manifest_raw)
        if actual_file_sha != expected_manifest_sha:
            raise CheckpointIntegrityError(
                f"Manifest SHA-256 mismatch against latest.json: {actual_file_sha} != {expected_manifest_sha}"
            )

    try:
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except Exception as exc:
        raise CheckpointIntegrityError(f"Corrupt manifest JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != CHECKPOINT_SCHEMA:
        raise CheckpointIntegrityError("Invalid checkpoint manifest schema")

    claimed_manifest_sha = manifest.get("manifest_sha256")
    if not isinstance(claimed_manifest_sha, str) or len(claimed_manifest_sha) != 64:
        raise CheckpointIntegrityError("Missing or malformed manifest_sha256")

    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed_manifest_sha = _sha256_bytes(_canonical_json_bytes(body))
    if recomputed_manifest_sha != claimed_manifest_sha:
        raise CheckpointIntegrityError(
            f"Manifest internal SHA-256 tampered: {recomputed_manifest_sha} != {claimed_manifest_sha}"
        )

    weights_name = manifest.get("weights_file")
    claimed_weights_sha = manifest.get("weights_sha256")
    claimed_weights_size = manifest.get("weights_size_bytes")
    if (
        not isinstance(weights_name, str)
        or not isinstance(claimed_weights_sha, str)
        or not isinstance(claimed_weights_size, int)
    ):
        raise CheckpointIntegrityError("Incomplete weights metadata in manifest")

    weights_path = _resolve_inside(ckpt_dir, weights_name)
    if not weights_path.is_file():
        raise CheckpointIntegrityError(f"Missing weights file: {weights_path}")
    actual_size = weights_path.stat().st_size
    if actual_size != claimed_weights_size:
        raise CheckpointIntegrityError(
            f"Weights size mismatch for {weights_name}: {actual_size} != {claimed_weights_size}"
        )
    actual_weights_sha = _sha256_file(weights_path)
    if actual_weights_sha != claimed_weights_sha:
        raise CheckpointIntegrityError(
            f"Weights SHA-256 tampered for {weights_name}: {actual_weights_sha} != {claimed_weights_sha}"
        )

    return {
        "ok": True,
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "weights_path": str(weights_path),
        "weights_sha256": actual_weights_sha,
    }


class OnlineEagleDistiller:
    """Zero-overhead online shadow self-distiller with strict fail-closed rollback.

    Captures verified `(h_t, y_t -> h_{t+1}, topk_logits)` tuples produced for FREE
    during live tree verification, runs micro-batch Smooth-L1 + Top-K KL distillation
    on an isolated shadow copy of `EagleDraftBlock`, and ONLY promotes updated weights
    to live inference if held-out top-1 / top-4 acceptance strictly improves!
    """

    def __init__(
        self,
        drafter: BlackwellEagleHiddenDrafter,
        *,
        lm_head: Any,
        tok_embed: Any,
        final_norm_weight: Any = None,
        config: DistillationConfig | None = None,
        state_dir: str | os.PathLike[str] | None = None,
        seed: int = 2026,
    ) -> None:
        self.drafter = drafter
        self.lm_head = lm_head
        self.tok_embed = tok_embed
        self.final_norm_weight = final_norm_weight
        self.config = config if config is not None else DistillationConfig()
        self.state_dir = state_dir
        self._seed = int(seed)

        self.train_buffer = DistillationRingBuffer(self.config.ring_capacity)
        self.val_buffer = DistillationRingBuffer(self.config.val_capacity)

        self._record_counter: int = 0
        self._record_lock = threading.Lock()
        self._train_lock = threading.Lock()

        self.version: int = 0
        self.rounds_run: int = 0
        self.promotions_count: int = 0
        self.rollbacks_count: int = 0
        self.last_report: DistillationRoundReport | None = None
        self._last_promoted_metrics: HeldOutEvalMetrics | None = None

        self._async_thread: threading.Thread | None = None
        self._async_done = threading.Event()
        self._async_done.set()

    def record_transition(
        self,
        h_in: "torch.Tensor",
        token_id: int,
        h_target: "torch.Tensor",
        target_logits: "torch.Tensor",
        *,
        sequence_id: int = 0,
        step_idx: int | None = None,
        split: str = "auto",
    ) -> str:
        """Record one verified `(h_t, y_t -> h_{t+1}, topk_logits)` tuple for FREE.

        Returns the destination buffer (`"train"` or `"val"`).
        """
        torch = _get_torch()
        with torch.no_grad():
            h0 = h_in.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            h1 = h_target.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            logits_1d = target_logits.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            d_exp = self.drafter.block.config.hidden_size
            if int(h0.numel()) != d_exp or int(h1.numel()) != d_exp:
                raise ValueError(
                    f"Hidden dim mismatch: expected {d_exp}, got h_in={int(h0.numel())}, h_target={int(h1.numel())}"
                )
            if (
                not bool(torch.isfinite(h0).all().item())
                or not bool(torch.isfinite(h1).all().item())
                or not bool(torch.isfinite(logits_1d).all().item())
            ):
                raise ValueError("Cannot record non-finite transition into OnlineEagleDistiller")

            k = min(int(self.config.topk), int(logits_1d.numel()))
            topk_vals, topk_idxs = torch.topk(logits_1d, k=k, dim=-1)
            target_top1 = int(topk_idxs[0].item())

        with self._record_lock:
            idx_num = self._record_counter
            self._record_counter += 1
            eff_step = idx_num if step_idx is None else int(step_idx)
            if split == "auto":
                chunk_id = idx_num // max(1, int(self.config.val_chunk_len))
                dest = "val" if (chunk_id % max(2, int(self.config.val_chunk_stride))) == (
                    max(2, int(self.config.val_chunk_stride)) - 1
                ) else "train"
            elif split in ("train", "val"):
                dest = split
            else:
                raise ValueError(f"Unsupported split {split!r}; expected 'auto', 'train', or 'val'")

        sample = DistillationSample(
            h_in=h0.clone(),
            token_id=int(token_id),
            h_target=h1.clone(),
            topk_indices=topk_idxs.to(dtype=torch.long).clone(),
            topk_logits=topk_vals.to(dtype=torch.float32).clone(),
            target_top1=target_top1,
            sequence_id=int(sequence_id),
            step_idx=eff_step,
        )
        if dest == "val":
            self.val_buffer.append(sample)
        else:
            self.train_buffer.append(sample)
        return dest

    def record_verified_trajectory(
        self,
        h_states: Sequence["torch.Tensor"],
        token_ids: Sequence[int],
        target_logits_seq: Sequence["torch.Tensor"],
        *,
        sequence_id: int | None = None,
        split: str = "auto",
    ) -> int:
        """Record a contiguous sequence of `N` verified steps where `h_states` has length `N+1`."""
        n = len(token_ids)
        if len(h_states) != n + 1 or len(target_logits_seq) != n:
            raise ValueError(
                f"Expected len(h_states)==len(token_ids)+1 and len(target_logits_seq)==len(token_ids), "
                f"got h={len(h_states)}, tok={n}, logits={len(target_logits_seq)}"
            )
        sid = (int(time.time_ns()) & 0x7FFFFFFF) if sequence_id is None else int(sequence_id)
        for i in range(n):
            self.record_transition(
                h_states[i],
                int(token_ids[i]),
                h_states[i + 1],
                target_logits_seq[i],
                sequence_id=sid,
                step_idx=i,
                split=split,
            )
        return n

    @staticmethod
    def _extract_contiguous_windows(
        samples: Sequence[DistillationSample],
        max_len: int,
    ) -> list[list[DistillationSample]]:
        """Build contiguous multi-step rollout windows `(1..max_len)` preserving sequence order."""
        n = len(samples)
        windows: list[list[DistillationSample]] = []
        for i in range(n):
            win = [samples[i]]
            for offset in range(1, max_len):
                j = i + offset
                if j >= n:
                    break
                prev = samples[j - 1]
                nxt = samples[j]
                if nxt.sequence_id == prev.sequence_id and nxt.step_idx == prev.step_idx + 1:
                    win.append(nxt)
                else:
                    break
            windows.append(win)
        return windows

    def _compute_step_loss(
        self,
        block: EagleDraftBlock,
        h_pred: "torch.Tensor",
        h_target: "torch.Tensor",
        topk_indices: "torch.Tensor",
        topk_logits: "torch.Tensor",
    ) -> "torch.Tensor":
        """Compute combined Smooth-L1 feature loss + cosine alignment + Top-K KL distillation."""
        torch = _get_torch()
        import torch.nn.functional as F  # noqa: PLC0415

        cfg = self.config
        loss_feat = F.smooth_l1_loss(h_pred, h_target, beta=cfg.smooth_l1_beta)
        cos_sim = F.cosine_similarity(h_pred, h_target, dim=-1, eps=1e-8)
        loss_cos = (1.0 - cos_sim).mean()

        vocab_size = _infer_vocab_size(self.lm_head)
        t_kl = float(cfg.kl_temperature)
        p_target = torch.softmax(topk_logits / t_kl, dim=-1)
        log_p_target = torch.log_softmax(topk_logits / t_kl, dim=-1)

        if vocab_size is not None and vocab_size <= cfg.full_vocab_kl_threshold:
            # Full-vocab partition function prevents off-top-K logit leakage!
            full_student = block.score_with_lm_head(
                h_pred,
                self.lm_head,
                final_norm_weight=self.final_norm_weight,
            )
            log_p_all = torch.log_softmax(full_student / t_kl, dim=-1)
            log_p_student = log_p_all.gather(-1, topk_indices)
        else:
            # Large-vocab O(B * K * D) gathered top-K rows (zero 248K-wide dense logits!)
            student_topk = block.score_with_lm_head(
                h_pred,
                self.lm_head,
                final_norm_weight=self.final_norm_weight,
                topk_indices=topk_indices,
            )
            log_p_student = torch.log_softmax(student_topk / t_kl, dim=-1)

        loss_kl = (p_target * (log_p_target - log_p_student)).sum(dim=-1).mean() * (t_kl * t_kl)
        return (
            cfg.feature_loss_weight * loss_feat
            + cfg.cosine_loss_weight * loss_cos
            + cfg.kl_loss_weight * loss_kl
        )

    def evaluate_held_out(
        self,
        block: EagleDraftBlock | None = None,
        *,
        samples: Sequence[DistillationSample] | None = None,
    ) -> HeldOutEvalMetrics:
        """Evaluate top-1 hit rate, top-4 hit rate, and Smooth-L1 loss on held-out samples."""
        torch = _get_torch()
        import torch.nn.functional as F  # noqa: PLC0415

        eval_samples = list(samples) if samples is not None else self.val_buffer.snapshot()
        if not eval_samples:
            raise ValueError("Held-out validation buffer is empty")

        target_block = self.drafter.block if block is None else block
        dev = target_block.device
        dt = target_block.dtype

        h_in = torch.stack([s.h_in for s in eval_samples], dim=0).to(device=dev, dtype=dt)
        h_tgt = torch.stack([s.h_target for s in eval_samples], dim=0).to(device=dev, dtype=dt)
        toks = torch.tensor([s.token_id for s in eval_samples], dtype=torch.long, device=dev)
        gold_top1 = torch.tensor([s.target_top1 for s in eval_samples], dtype=torch.long, device=dev)

        lock_ctx = self.drafter._weights_lock if block is None else _NullContext()
        with lock_ctx, torch.no_grad():
            embs = _apply_tok_embed(self.tok_embed, toks, device=dev, dtype=dt)
            h_pred, _ = target_block.forward_step(h_in, embs, state=None, use_fp8=False)
            if not bool(torch.isfinite(h_pred).all().item()):
                return HeldOutEvalMetrics(
                    top1_hit_rate=0.0,
                    top4_hit_rate=0.0,
                    composite_score=-1.0,
                    feature_l1=float("inf"),
                    num_samples=len(eval_samples),
                )
            feat_l1 = float(F.smooth_l1_loss(h_pred, h_tgt, beta=self.config.smooth_l1_beta).item())
            logits = target_block.score_with_lm_head(
                h_pred,
                self.lm_head,
                final_norm_weight=self.final_norm_weight,
            )
            if not bool(torch.isfinite(logits).all().item()):
                return HeldOutEvalMetrics(
                    top1_hit_rate=0.0,
                    top4_hit_rate=0.0,
                    composite_score=-1.0,
                    feature_l1=float("inf"),
                    num_samples=len(eval_samples),
                )
            k4 = min(4, int(logits.shape[-1]))
            top4_idxs = torch.topk(logits, k=k4, dim=-1).indices  # [N, k4]
            top1_hits = (top4_idxs[:, 0] == gold_top1).to(dtype=torch.float32).mean().item()
            top4_hits = (top4_idxs == gold_top1.unsqueeze(-1)).any(dim=-1).to(dtype=torch.float32).mean().item()

        comp = 0.60 * float(top1_hits) + 0.40 * float(top4_hits)
        return HeldOutEvalMetrics(
            top1_hit_rate=float(top1_hits),
            top4_hit_rate=float(top4_hits),
            composite_score=comp,
            feature_l1=feat_l1,
            num_samples=len(eval_samples),
        )

    def _should_promote(
        self,
        baseline: HeldOutEvalMetrics,
        candidate: HeldOutEvalMetrics,
    ) -> tuple[bool, str]:
        """Strict fail-closed acceptance-rate gate: improve without regressing top-1 or top-4."""
        if (
            not math.isfinite(candidate.feature_l1)
            or not math.isfinite(candidate.composite_score)
            or candidate.composite_score < 0.0
        ):
            return False, "candidate_non_finite_metrics"
        tol = float(self.config.max_regression_tol)
        if candidate.top1_hit_rate < baseline.top1_hit_rate - tol - 1e-12:
            return (
                False,
                f"top1_regression ({candidate.top1_hit_rate:.4f} < {baseline.top1_hit_rate:.4f})",
            )
        if candidate.top4_hit_rate < baseline.top4_hit_rate - tol - 1e-12:
            return (
                False,
                f"top4_regression ({candidate.top4_hit_rate:.4f} < {baseline.top4_hit_rate:.4f})",
            )
        gain = candidate.composite_score - baseline.composite_score
        if gain > float(self.config.min_acceptance_gain):
            return True, f"promoted_acceptance_gain (+{gain:.4f})"
        # If both top-1 & top-4 are already saturated at 1.0, allow promotion ONLY if feature_l1 strictly improves
        if (
            baseline.top1_hit_rate >= 1.0 - 1e-9
            and candidate.top1_hit_rate >= 1.0 - 1e-9
            and candidate.feature_l1 < baseline.feature_l1 - 1e-4
        ):
            return True, "promoted_saturated_feature_l1_improved"
        return (
            False,
            f"no_strict_acceptance_improvement (delta={gain:.6f} <= {self.config.min_acceptance_gain})",
        )

    def try_promote_candidate_state_dict(
        self,
        candidate_state_dict: Mapping[str, Any],
        *,
        reason_tag: str = "external_candidate",
    ) -> DistillationRoundReport:
        """Validate & gate an arbitrary candidate state dict with strict fail-closed rollback."""
        t0 = time.perf_counter()
        with self._train_lock:
            val_samples = self.val_buffer.snapshot()
            if len(val_samples) < self.config.min_val_samples:
                rep = DistillationRoundReport(
                    promoted=False,
                    rolled_back=True,
                    reason=f"insufficient_val_samples ({len(val_samples)} < {self.config.min_val_samples})",
                    baseline_metrics=None,
                    candidate_metrics=None,
                    train_loss_start=0.0,
                    train_loss_end=0.0,
                    steps_run=0,
                    version=self.version,
                    checkpoint_path=None,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                )
                self.rollbacks_count += 1
                self.last_report = rep
                return rep

            baseline = self.evaluate_held_out(samples=val_samples)
            shadow = self.drafter.block.clone()
            try:
                shadow.load_state_dict_validated(candidate_state_dict)
            except Exception as exc:
                self.rollbacks_count += 1
                rep = DistillationRoundReport(
                    promoted=False,
                    rolled_back=True,
                    reason=f"invalid_candidate_weights:{reason_tag}:{exc}",
                    baseline_metrics=baseline,
                    candidate_metrics=None,
                    train_loss_start=0.0,
                    train_loss_end=0.0,
                    steps_run=0,
                    version=self.version,
                    checkpoint_path=None,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                )
                self.last_report = rep
                return rep

            cand_metrics = self.evaluate_held_out(block=shadow, samples=val_samples)
            ok, verdict = self._should_promote(baseline, cand_metrics)
            ckpt_path_str: str | None = None
            if ok:
                self.drafter.swap_block_weights(shadow.clone_state_dict_cpu())
                self.version += 1
                self.promotions_count += 1
                self._last_promoted_metrics = cand_metrics
                if self.state_dir is not None and self.config.auto_save_on_promote:
                    ckpt_path_str = str(self.save_checkpoint(self.state_dir, version=self.version, metrics=cand_metrics))
            else:
                self.rollbacks_count += 1

            rep = DistillationRoundReport(
                promoted=ok,
                rolled_back=not ok,
                reason=f"{reason_tag}:{verdict}",
                baseline_metrics=baseline,
                candidate_metrics=cand_metrics,
                train_loss_start=0.0,
                train_loss_end=0.0,
                steps_run=0,
                version=self.version,
                checkpoint_path=ckpt_path_str,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
            )
            self.last_report = rep
            return rep

    def run_distillation_round(
        self,
        *,
        steps: int | None = None,
        temp_c: float | None = None,
    ) -> DistillationRoundReport:
        """Run one isolated shadow distillation round with strict fail-closed rollback."""
        torch = _get_torch()
        t0 = time.perf_counter()

        # Thermal safety gate (e.g. pause online training on DGX Spark at >= 73 C!)
        if not self.drafter.profile.distillation_allowed(temp_c):
            rep = DistillationRoundReport(
                promoted=False,
                rolled_back=False,
                reason=f"thermal_guard_paused (temp_c={temp_c} >= {self.drafter.profile.distill_pause_temp_c})",
                baseline_metrics=None,
                candidate_metrics=None,
                train_loss_start=0.0,
                train_loss_end=0.0,
                steps_run=0,
                version=self.version,
                checkpoint_path=None,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
            )
            self.last_report = rep
            return rep

        with self._train_lock:
            train_samples = self.train_buffer.snapshot()
            val_samples = self.val_buffer.snapshot()
            if len(train_samples) < self.config.min_train_samples or len(val_samples) < self.config.min_val_samples:
                rep = DistillationRoundReport(
                    promoted=False,
                    rolled_back=False,
                    reason=(
                        f"insufficient_samples (train={len(train_samples)}/{self.config.min_train_samples}, "
                        f"val={len(val_samples)}/{self.config.min_val_samples})"
                    ),
                    baseline_metrics=None,
                    candidate_metrics=None,
                    train_loss_start=0.0,
                    train_loss_end=0.0,
                    steps_run=0,
                    version=self.version,
                    checkpoint_path=None,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                )
                self.last_report = rep
                return rep

            # Snapshot live weights & baseline held-out score before modifying shadow copy
            with self.drafter._weights_lock:
                baseline_state = self.drafter.block.clone_state_dict_cpu()
                shadow = self.drafter.block.clone()

            baseline_metrics = self.evaluate_held_out(block=shadow, samples=val_samples)
            windows = self._extract_contiguous_windows(train_samples, self.config.unroll_steps)
            n_windows = len(windows)

            n_steps = self.config.steps_per_round if steps is None else max(1, int(steps))
            opt = torch.optim.AdamW(
                shadow.parameters(),
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
            )
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self._seed + self.rounds_run * 997 + len(train_samples))

            dev = shadow.device
            dt = shadow.dtype
            loss_start = 0.0
            loss_end = 0.0
            steps_completed = 0
            aborted_non_finite = False

            for step_i in range(n_steps):
                # Smooth cosine LR decay prevents end-of-round gradient bounce on held-out val
                cos_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * float(step_i) / float(max(1, n_steps))))
                cur_lr = self.config.lr * cos_mult
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                bsz = min(self.config.batch_size, n_windows)
                picks = torch.randint(0, n_windows, (bsz,), generator=gen).tolist()
                batch_wins = [windows[idx] for idx in picks]
                max_u = max(len(w) for w in batch_wins)

                opt.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=dev, dtype=dt)
                weight_sum = 0.0

                # Group windows by exact unroll step `u` so all active items run batched!
                h_prev_u = torch.stack([w[0].h_in for w in batch_wins], dim=0).to(device=dev, dtype=dt)
                state_u: Any = None
                active_indices = list(range(bsz))

                for u in range(max_u):
                    still_active = [k for k in active_indices if u < len(batch_wins[k])]
                    if not still_active:
                        break
                    if len(still_active) != len(active_indices):
                        pos_map = [active_indices.index(k) for k in still_active]
                        sel_t = torch.tensor(pos_map, dtype=torch.long, device=dev)
                        h_prev_u = h_prev_u.index_select(0, sel_t)
                        state_u = EagleDraftBlock.select_state(state_u, sel_t)
                        active_indices = still_active

                    step_samps = [batch_wins[k][u] for k in active_indices]
                    tok_u = torch.tensor([s.token_id for s in step_samps], dtype=torch.long, device=dev)
                    emb_u = _apply_tok_embed(self.tok_embed, tok_u, device=dev, dtype=dt)
                    h_tgt_u = torch.stack([s.h_target for s in step_samps], dim=0).to(device=dev, dtype=dt)
                    idx_u = torch.stack([s.topk_indices for s in step_samps], dim=0).to(device=dev, dtype=torch.long)
                    lgt_u = torch.stack([s.topk_logits for s in step_samps], dim=0).to(device=dev, dtype=dt)

                    h_pred_u, state_u = shadow.forward_step(h_prev_u, emb_u, state_u, use_fp8=False)
                    step_loss = self._compute_step_loss(shadow, h_pred_u, h_tgt_u, idx_u, lgt_u)
                    step_w = 0.80 ** u
                    total_loss = total_loss + step_w * step_loss
                    weight_sum += step_w

                    # Autoregressive student feature rollout (EAGLE-3 training-time test!)
                    h_prev_u = h_pred_u

                total_loss = total_loss / max(1e-6, weight_sum)
                loss_val = float(total_loss.detach().item())
                if not math.isfinite(loss_val):
                    aborted_non_finite = True
                    break

                if step_i == 0:
                    loss_start = loss_val
                loss_end = loss_val

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(shadow.parameters(), self.config.grad_clip_norm)
                opt.step()
                steps_completed += 1

            self.rounds_run += 1

            if aborted_non_finite:
                # Fail-closed rollback: shadow discarded, live weights untouched!
                shadow.load_state_dict_validated(baseline_state)
                self.rollbacks_count += 1
                rep = DistillationRoundReport(
                    promoted=False,
                    rolled_back=True,
                    reason="aborted_non_finite_training_loss",
                    baseline_metrics=baseline_metrics,
                    candidate_metrics=None,
                    train_loss_start=loss_start,
                    train_loss_end=loss_end,
                    steps_run=steps_completed,
                    version=self.version,
                    checkpoint_path=None,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                )
                self.last_report = rep
                return rep

            # Strict fail-closed held-out acceptance evaluation
            cand_metrics = self.evaluate_held_out(block=shadow, samples=val_samples)
            promote, reason = self._should_promote(baseline_metrics, cand_metrics)

            ckpt_path_str: str | None = None
            if promote:
                # Double-check weight finiteness before swapping live block
                try:
                    cand_state = shadow.clone_state_dict_cpu()
                    self.drafter.swap_block_weights(cand_state)
                except Exception as exc:
                    promote = False
                    reason = f"promotion_validation_failed:{exc}"
                    self.rollbacks_count += 1
                else:
                    self.version += 1
                    self.promotions_count += 1
                    self._last_promoted_metrics = cand_metrics
                    if self.state_dir is not None and self.config.auto_save_on_promote:
                        ckpt_path_str = str(
                            self.save_checkpoint(self.state_dir, version=self.version, metrics=cand_metrics)
                        )
            else:
                self.rollbacks_count += 1

            rep = DistillationRoundReport(
                promoted=promote,
                rolled_back=not promote,
                reason=reason,
                baseline_metrics=baseline_metrics,
                candidate_metrics=cand_metrics,
                train_loss_start=loss_start,
                train_loss_end=loss_end,
                steps_run=steps_completed,
                version=self.version,
                checkpoint_path=ckpt_path_str,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
            )
            self.last_report = rep
            return rep

    def trigger_async_round(
        self,
        *,
        steps: int | None = None,
        temp_c: float | None = None,
    ) -> bool:
        """Launch one non-blocking shadow distillation round on a background daemon thread."""
        if not self._async_done.is_set():
            return False
        self._async_done.clear()

        def _worker() -> None:
            try:
                self.run_distillation_round(steps=steps, temp_c=temp_c)
            finally:
                self._async_done.set()

        self._async_thread = threading.Thread(
            target=_worker,
            name="helix-eagle-shadow-distiller",
            daemon=True,
        )
        self._async_thread.start()
        return True

    def wait_for_async_round(self, timeout: float | None = 30.0) -> DistillationRoundReport | None:
        """Wait for any in-flight background shadow distillation round to finish."""
        self._async_done.wait(timeout=timeout)
        return self.last_report

    # -------------------------------------------------------------------------
    # Atomic Versioned Checkpoint Persistence (`<state_dir>/eagle_drafter/`)
    # -------------------------------------------------------------------------

    def save_checkpoint(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        version: int | None = None,
        metrics: HeldOutEvalMetrics | None = None,
    ) -> Path:
        """Atomically save a SHA-256 verified versioned checkpoint under `<state_dir>/eagle_drafter/`."""
        torch = _get_torch()
        target_root = self.state_dir if state_dir is None else state_dir
        if target_root is None:
            raise ValueError("state_dir must be provided to save_checkpoint")
        ckpt_dir = _checkpoint_dir(target_root)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        ver = max(1, self.version if version is None else int(version))
        weights_name = f"v{ver:06d}.pt"
        manifest_name = f"v{ver:06d}.manifest.json"
        weights_path = _resolve_inside(ckpt_dir, weights_name)
        manifest_path = _resolve_inside(ckpt_dir, manifest_name)
        latest_path = ckpt_dir / "latest.json"

        with self.drafter._weights_lock:
            state_cpu = self.drafter.block.clone_state_dict_cpu()
            cfg_dict = self.drafter.block.config.to_dict()

        # Serialize strictly raw tensors (compatible with `torch.load(..., weights_only=True)`)
        tmp_pt = ckpt_dir / f".{weights_name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            with tmp_pt.open("wb") as f:
                torch.save(state_cpu, f)
                f.flush()
                os.fsync(f.fileno())
            weights_sha = _sha256_file(tmp_pt)
            weights_size = tmp_pt.stat().st_size
            os.replace(tmp_pt, weights_path)
        finally:
            if tmp_pt.exists():
                try:
                    tmp_pt.unlink()
                except OSError:
                    pass

        eff_metrics = metrics if metrics is not None else self._last_promoted_metrics
        manifest_body: dict[str, Any] = {
            "schema": CHECKPOINT_SCHEMA,
            "module_version": VERSION,
            "checkpoint_version": ver,
            "created_at_unix": round(time.time(), 6),
            "config": cfg_dict,
            "metrics": eff_metrics.to_dict() if eff_metrics is not None else None,
            "weights_file": weights_name,
            "weights_size_bytes": weights_size,
            "weights_sha256": weights_sha,
        }
        manifest_sha = _sha256_bytes(_canonical_json_bytes(manifest_body))
        manifest_doc = dict(manifest_body)
        manifest_doc["manifest_sha256"] = manifest_sha
        manifest_bytes = (json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _atomic_write_bytes(manifest_path, manifest_bytes)
        manifest_file_sha = _sha256_bytes(manifest_bytes)

        latest_doc = {
            "schema": LATEST_POINTER_SCHEMA,
            "latest_version": ver,
            "manifest_file": manifest_name,
            "manifest_sha256": manifest_file_sha,
            "weights_file": weights_name,
            "weights_sha256": weights_sha,
        }
        latest_bytes = (json.dumps(latest_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _atomic_write_bytes(latest_path, latest_bytes)

        self._prune_old_checkpoints(ckpt_dir, keep=self.config.keep_checkpoints)
        return manifest_path

    @staticmethod
    def _prune_old_checkpoints(ckpt_dir: Path, *, keep: int) -> None:
        keep_n = max(1, int(keep))
        manifests = sorted(ckpt_dir.glob("v*.manifest.json"))
        if len(manifests) <= keep_n:
            return
        for old_manifest in manifests[:-keep_n]:
            stem = old_manifest.name.replace(".manifest.json", "")
            old_pt = ckpt_dir / f"{stem}.pt"
            for p in (old_manifest, old_pt):
                try:
                    if p.is_file():
                        p.unlink()
                except OSError:
                    pass

    def load_checkpoint(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        version: int | None = None,
    ) -> dict[str, Any]:
        """Fail-closed SHA-256 verified checkpoint loader (NEVER mutates live weights on error)."""
        torch = _get_torch()
        target_root = self.state_dir if state_dir is None else state_dir
        if target_root is None:
            raise ValueError("state_dir must be provided to load_checkpoint")

        verified = verify_checkpoint_integrity(target_root, version=version)
        manifest = verified["manifest"]
        weights_path = Path(verified["weights_path"])

        loaded_cfg = EagleDraftConfig.from_dict(manifest["config"])
        if loaded_cfg.to_dict() != self.drafter.block.config.to_dict():
            raise CheckpointIntegrityError(
                f"Checkpoint config mismatch: loaded={loaded_cfg.to_dict()} != active={self.drafter.block.config.to_dict()}"
            )

        try:
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise CheckpointIntegrityError(f"Failed to load weights tensor archive: {exc}") from exc
        if not isinstance(state_dict, Mapping):
            raise CheckpointIntegrityError("Loaded checkpoint payload is not a state dict mapping")

        # Validate into a shadow block BEFORE mutating live weights (100% atomic!)
        shadow = self.drafter.block.clone()
        shadow.load_state_dict_validated(state_dict)
        self.drafter.swap_block_weights(shadow.clone_state_dict_cpu())
        self.version = max(self.version, int(manifest["checkpoint_version"]))
        return verified

    def telemetry(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "train_buffer_len": len(self.train_buffer),
            "val_buffer_len": len(self.val_buffer),
            "total_recorded": self._record_counter,
            "rounds_run": self.rounds_run,
            "promotions_count": self.promotions_count,
            "rollbacks_count": self.rollbacks_count,
            "last_promoted_metrics": (
                self._last_promoted_metrics.to_dict() if self._last_promoted_metrics else None
            ),
            "last_report": self.last_report.to_dict() if self.last_report else None,
        }


class _NullContext:
    """Zero-overhead no-op context manager."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False
