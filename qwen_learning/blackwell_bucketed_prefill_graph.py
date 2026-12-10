"""Wave 39C: Static-Bucketed `T=16/64/256` `CUDAGraph` Prefill + Zero-Copy Async Prefix Snapshot
+ Composable Wave 38D Koopman DeltaNet Cache Bypass Engine.

Eliminates eager-Python prefill kernel-launch overhead on Blackwell (`sm_120a` RTX 5090 &
`sm_121a` DGX Spark) for hybrid Qwen4 architectures (30 GatedDeltaNet `linear_attention`
layers with causal `K=4` Conv1D + 10 Full-Attention GQA+RoPE layers), slashing short-prompt
TTFT (`39` tokens: `226 ms -> ~25 ms`) and pushing long prefill past `> 3,000 tok/s` IN.

Core Pillars:
  1. **Static-Bucketed `CUDAGraph` Prefill (`PrefillGraphBucketPool`):**
       - Partitions ANY arbitrary unaligned prompt delta length `T` (e.g. `7, 16, 23, 39,
         64, 137, 256, 300, 512+`) into exact chunk calls over static `CUDAGraph`-captured
         buckets (`(16, 64, 256)` on RTX 5090 `sm_120a` `<= 256 MiB` static scratch;
         `(16, 64, 128)` on DGX Spark `sm_121a` `<= 75 C` thermal guard).
       - Exact zero-leakage causal + valid-length masking (`valid_mask [B, T_bucket]`):
           * GatedDeltaNet recurrent states `S_t`: masked `(g=0 -> exp(0)=1, beta=0, k=v=0)`
             makes every padded token the exact affine identity `(I, 0)` inside pure-`bmm`
             Compact-WY + Blelloch scan (ZERO `solve_triangular` / cuSOLVER host syncs!).
           * Causal Conv1D (`K=4`) shift registers: exact static-shape `gather` at
             `valid_len + [0..K-1]` so padded tail tokens NEVER enter `conv_state`.
           * Full-Attention KV caches: static `(max_seq_len + 1)` pad-sink slot at index
             `max_seq_len` + exact causal & valid-length mask so padded writes never touch
             `[0..max_seq_len - 1]` and never enter valid softmax denominators.
       - Strict `data_ptr()` invariance across all buckets and replays via
         `assert_pointer_invariants()` (fail-closed `PrefillPointerInvariantError`).

  2. **Wave 38D Koopman Book Prefix Bypass + Async Zero-Stall Prefix Snapshot:**
       - `BlackwellBucketedPrefillGraphEngine` checks Wave 38D
         `BlackwellKoopmanChunkPrefillEngine` cached book/prefix operators FIRST, skipping
         `100%` of cached book prefill FLOPs, injects composed states strictly in-place
         (preserving all `data_ptr()`!), and executes ONLY the uncached user-tail delta
         through the static `CUDAGraph` prefill buckets.
       - `AsyncPrefixSnapshotManager` clones prefix checkpoints asynchronously on a
         dedicated CUDA copy stream (`non_blocking=True` pinned DMA + event handoff) with
         background SHA-256 verification so decode token 0 starts IMMEDIATELY without
         waiting for CPU prefix snapshot copies or hashing.

  3. **Strictly Lazy Imports & Falsifiable Verification:**
       - Importing this module loads ONLY the Python standard library (zero top-level
         `torch`, `triton`, `numpy`, or `transformers` imports).
       - Includes `benchmark_bucketed_prefill_graph` proving `< 1e-4` parity (logits,
         DeltaNet `S_t`, Conv1D state, KV cache, `0.0` pad leakage), pointer invariance,
         and measured eager vs `CUDAGraph` TTFT speedup within `< 12 MB` VRAM.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import queue
import struct
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import torch

__all__ = [
    "VERSION",
    "QWEN4_TOTAL_LAYERS",
    "QWEN4_DELTANET_LAYERS",
    "QWEN4_FULL_ATTN_LAYERS",
    "RTX5090_BUCKETS",
    "SPARK_GB10_BUCKETS",
    "RTX5090_MAX_SCRATCH_BYTES",
    "SPARK_GB10_MAX_SCRATCH_BYTES",
    "SPARK_THERMAL_CAP_C",
    "LIVE_RTX5090_EAGER_PREFILL_BASELINE",
    "BucketedPrefillError",
    "PrefillPointerInvariantError",
    "PrefillScratchBudgetError",
    "PrefillThermalGuardError",
    "PrefillCapacityError",
    "PrefillSnapshotIntegrityError",
    "is_triton_available",
    "triton_version",
    "PrefillSiliconProfile",
    "RTX5090_PREFILL_PROFILE",
    "SPARK_GB10_PREFILL_PROFILE",
    "PREFILL_SILICON_PROFILES",
    "select_prefill_silicon_profile",
    "PrefillChunkPlan",
    "partition_prefill_length",
    "PrefillTTFTRooflineEstimate",
    "estimate_prefill_ttft_roofline",
    "invert_unit_lower_triangular_pow2",
    "masked_causal_conv1d_prefill_step",
    "masked_deltanet_chunk_prefill_step",
    "masked_full_attention_prefill_step",
    "BucketedPrefillConfig",
    "HybridPrefillStaticState",
    "PrefillBucketBuffers",
    "HybridQwen4PrefillModel",
    "PrefillBucketReplayResult",
    "PrefillExecutionResult",
    "PrefillGraphBucketPool",
    "AsyncPrefixSnapshotRecord",
    "SnapshotTicket",
    "AsyncPrefixSnapshotManager",
    "BucketedPrefillResult",
    "BlackwellBucketedPrefillGraphEngine",
    "benchmark_bucketed_prefill_graph",
]

# =============================================================================
# Section 1: Constants, Exceptions, Silicon Profiles & Roofline (0 Heavy Imports)
# =============================================================================

VERSION: str = "wave39c-blackwell-bucketed-prefill-graph-v1"

QWEN4_TOTAL_LAYERS: int = 40
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_FULL_ATTN_LAYERS: int = 10

RTX5090_BUCKETS: tuple[int, ...] = (16, 64, 256)
SPARK_GB10_BUCKETS: tuple[int, ...] = (16, 64, 128)

RTX5090_MAX_SCRATCH_BYTES: int = 256 * 1024 * 1024   # <= 256 MiB strict static scratch cap
SPARK_GB10_MAX_SCRATCH_BYTES: int = 128 * 1024 * 1024  # <= 128 MiB unified LPDDR5X cap
SPARK_THERMAL_CAP_C: float = 75.0

# Exact measured live RTX 5090 (:8000) eager Python prefill baseline
LIVE_RTX5090_EAGER_PREFILL_BASELINE: dict[str, float | int] = {
    "short_prompt_tokens": 39,
    "short_prompt_ttft_ms": 226.0,
    "long_prompt_tokens": 1163,
    "long_prompt_ttft_ms": 1010.0,
    "long_prompt_tok_s": 1138.0,
    "num_layers": 40,
    "eager_launches_per_chunk": 1400,
    "active_weight_bytes_e8": int(14.8 * (1024 ** 3)),  # Qwen4-35B-A3B-E8 active sweep
}

# Strictly lazy module caches (ZERO top-level heavy imports!)
_TORCH: Any = None
_TRITON: Any = None
_TL: Any = None
_TRITON_PROBED: bool = False
_TRITON_AVAILABLE: bool = False
_TRITON_VERSION: str | None = None
_KOOPMAN_MOD: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor operation."""
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


def _get_triton() -> tuple[Any, Any]:
    """Lazily probe Triton + triton.language when installed."""
    global _TRITON, _TL, _TRITON_PROBED, _TRITON_AVAILABLE, _TRITON_VERSION
    if not _TRITON_PROBED:
        _TRITON_PROBED = True
        try:
            import triton as _tr  # type: ignore[import-not-found]  # noqa: PLC0415
            import triton.language as _tr_tl  # type: ignore[import-not-found]  # noqa: PLC0415

            _TRITON = _tr
            _TL = _tr_tl
            _TRITON_AVAILABLE = True
            _TRITON_VERSION = str(getattr(_tr, "__version__", "unknown"))
        except Exception:
            _TRITON = None
            _TL = None
            _TRITON_AVAILABLE = False
            _TRITON_VERSION = None
    return _TRITON, _TL


def is_triton_available() -> bool:
    """Return True iff Triton is installed and importable."""
    _get_triton()
    return _TRITON_AVAILABLE


def triton_version() -> str | None:
    """Return Triton version string if available, else None."""
    _get_triton()
    return _TRITON_VERSION


def _get_koopman_module() -> Any:
    """Lazily import Wave 38D `blackwell_koopman_chunk_prefill` (also strictly lazy)."""
    global _KOOPMAN_MOD
    if _KOOPMAN_MOD is None:
        from . import blackwell_koopman_chunk_prefill as _km  # noqa: PLC0415

        _KOOPMAN_MOD = _km
    return _KOOPMAN_MOD


# =============================================================================
# Fail-Closed Exceptions
# =============================================================================


class BucketedPrefillError(ValueError):
    """Base exception for static-bucketed CUDAGraph prefill errors."""


class PrefillPointerInvariantError(RuntimeError):
    """Raised fail-closed if ANY static prefill/state buffer `data_ptr()` drifts after capture."""


class PrefillScratchBudgetError(BucketedPrefillError):
    """Raised fail-closed when static bucket scratch exceeds silicon budget."""


class PrefillThermalGuardError(BucketedPrefillError):
    """Raised fail-closed when silicon temperature exceeds the thermal ceiling."""


class PrefillCapacityError(BucketedPrefillError):
    """Raised fail-closed when `past_len + delta_len` exceeds `max_seq_len`."""


class PrefillSnapshotIntegrityError(BucketedPrefillError):
    """Raised fail-closed when an async prefix snapshot fails SHA-256 or metadata validation."""


# =============================================================================
# Dual-Silicon Profiles (RTX 5090 sm_120a vs DGX Spark sm_121a)
# =============================================================================


@dataclass(frozen=True)
class PrefillSiliconProfile:
    """Tuned static-bucket CUDAGraph prefill profile for Blackwell silicon."""

    name: str
    arch: str
    device_label: str
    buckets: tuple[int, ...]
    max_scratch_mib: float
    thermal_throttle_c: float
    thermal_cap_c: float
    is_unified_memory: bool
    hbm_bandwidth_gb_s: float
    bf16_tensor_tflops: float
    sm_count: int
    eager_launch_overhead_us: float = 115.0
    graph_launch_overhead_us: float = 18.0
    achieved_bw_efficiency: float = 0.78

    def __post_init__(self) -> None:
        if not self.name or not self.arch:
            raise ValueError("name and arch must be non-empty")
        if not self.buckets:
            raise ValueError("buckets must be non-empty")
        sorted_b = tuple(sorted(set(int(b) for b in self.buckets)))
        if len(sorted_b) != len(self.buckets) or sorted_b != tuple(self.buckets):
            raise ValueError(f"buckets must be strictly ascending unique ints, got {self.buckets!r}")
        if any(b <= 0 for b in sorted_b):
            raise ValueError(f"all bucket sizes must be > 0, got {self.buckets!r}")
        if self.max_scratch_mib <= 0.0 or not math.isfinite(self.max_scratch_mib):
            raise ValueError(f"max_scratch_mib must be positive & finite, got {self.max_scratch_mib!r}")
        if not math.isfinite(self.thermal_throttle_c) or not math.isfinite(self.thermal_cap_c):
            raise ValueError("thermal thresholds must be finite")
        if self.thermal_throttle_c > self.thermal_cap_c:
            raise ValueError(
                f"thermal_throttle_c ({self.thermal_throttle_c}) > thermal_cap_c ({self.thermal_cap_c})"
            )
        if self.hbm_bandwidth_gb_s <= 0.0 or self.bf16_tensor_tflops <= 0.0 or self.sm_count <= 0:
            raise ValueError("silicon roofline metrics must be positive")

    @property
    def max_scratch_bytes(self) -> int:
        return int(round(self.max_scratch_mib * float(1024 * 1024)))

    @property
    def min_bucket(self) -> int:
        return int(self.buckets[0])

    @property
    def max_bucket(self) -> int:
        return int(self.buckets[-1])

    @property
    def descending_buckets(self) -> tuple[int, ...]:
        return tuple(reversed(self.buckets))

    def thermal_state(self, temp_c: float | None = None) -> dict[str, Any]:
        """Evaluate fail-closed thermal guard & allowed bucket schedule."""
        if temp_c is None:
            return {
                "profile": self.name,
                "arch": self.arch,
                "temp_c": None,
                "thermal_cap_c": self.thermal_cap_c,
                "status": "nominal",
                "allowed_buckets": self.buckets,
                "prefill_allowed": True,
            }
        t = float(temp_c)
        if not math.isfinite(t):
            raise ValueError(f"temp_c must be finite, got {temp_c!r}")
        if t < self.thermal_throttle_c:
            return {
                "profile": self.name,
                "arch": self.arch,
                "temp_c": t,
                "thermal_cap_c": self.thermal_cap_c,
                "status": "nominal",
                "allowed_buckets": self.buckets,
                "prefill_allowed": True,
            }
        if t < self.thermal_cap_c:
            # Drop top bucket under thermal throttle to reduce peak power draw
            throttled = self.buckets[:-1] if len(self.buckets) > 1 else self.buckets
            return {
                "profile": self.name,
                "arch": self.arch,
                "temp_c": t,
                "thermal_cap_c": self.thermal_cap_c,
                "status": "throttled",
                "allowed_buckets": throttled,
                "prefill_allowed": True,
            }
        return {
            "profile": self.name,
            "arch": self.arch,
            "temp_c": t,
            "thermal_cap_c": self.thermal_cap_c,
            "status": "halted",
            "allowed_buckets": (),
            "prefill_allowed": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "device_label": self.device_label,
            "buckets": list(self.buckets),
            "max_scratch_mib": self.max_scratch_mib,
            "max_scratch_bytes": self.max_scratch_bytes,
            "thermal_throttle_c": self.thermal_throttle_c,
            "thermal_cap_c": self.thermal_cap_c,
            "is_unified_memory": self.is_unified_memory,
            "hbm_bandwidth_gb_s": self.hbm_bandwidth_gb_s,
            "bf16_tensor_tflops": self.bf16_tensor_tflops,
            "sm_count": self.sm_count,
        }


RTX5090_PREFILL_PROFILE = PrefillSiliconProfile(
    name="rtx5090_sm120a",
    arch="sm_120a",
    device_label="NVIDIA GeForce RTX 5090 (Blackwell sm_120a)",
    buckets=RTX5090_BUCKETS,
    max_scratch_mib=256.0,
    thermal_throttle_c=78.0,
    thermal_cap_c=82.0,
    is_unified_memory=False,
    hbm_bandwidth_gb_s=1792.0,
    bf16_tensor_tflops=419.0,
    sm_count=170,
    eager_launch_overhead_us=120.0,  # Windows WDDM Python + driver dispatch
    graph_launch_overhead_us=18.0,
    achieved_bw_efficiency=0.78,
)

SPARK_GB10_PREFILL_PROFILE = PrefillSiliconProfile(
    name="dgx_spark_sm121a",
    arch="sm_121a",
    device_label="NVIDIA DGX Spark GB10 (Blackwell sm_121a)",
    buckets=SPARK_GB10_BUCKETS,
    max_scratch_mib=128.0,
    thermal_throttle_c=70.0,
    thermal_cap_c=SPARK_THERMAL_CAP_C,
    is_unified_memory=True,
    hbm_bandwidth_gb_s=273.0,
    bf16_tensor_tflops=125.0,
    sm_count=48,
    eager_launch_overhead_us=35.0,
    graph_launch_overhead_us=10.0,
    achieved_bw_efficiency=0.80,
)

PREFILL_SILICON_PROFILES: dict[str, PrefillSiliconProfile] = {
    "sm_120a": RTX5090_PREFILL_PROFILE,
    "rtx5090": RTX5090_PREFILL_PROFILE,
    "rtx5090_sm120a": RTX5090_PREFILL_PROFILE,
    "sm_121a": SPARK_GB10_PREFILL_PROFILE,
    "spark": SPARK_GB10_PREFILL_PROFILE,
    "dgx_spark": SPARK_GB10_PREFILL_PROFILE,
    "dgx_spark_sm121a": SPARK_GB10_PREFILL_PROFILE,
}


def select_prefill_silicon_profile(arch_or_name: str | None = None) -> PrefillSiliconProfile:
    """Select tuned Blackwell prefill silicon profile without eager GPU imports when named."""
    if arch_or_name is not None:
        key = str(arch_or_name).strip().lower()
        if key in PREFILL_SILICON_PROFILES:
            return PREFILL_SILICON_PROFILES[key]
        raise BucketedPrefillError(
            f"Unknown silicon profile {arch_or_name!r}; expected one of {sorted(PREFILL_SILICON_PROFILES)}"
        )
    # Auto-detect only when no explicit name was passed
    try:
        torch = _get_torch()
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            if major == 12 and minor == 1:
                return SPARK_GB10_PREFILL_PROFILE
            return RTX5090_PREFILL_PROFILE
    except Exception:
        pass
    return RTX5090_PREFILL_PROFILE


# =============================================================================
# Exact Static-Bucket Partitioner & Roofline Estimator (Pure Python)
# =============================================================================


@dataclass(frozen=True)
class PrefillChunkPlan:
    """One static-bucket chunk invocation within a partitioned prefill delta."""

    chunk_idx: int
    bucket_size: int
    offset: int
    valid_len: int
    pad_len: int

    def to_dict(self) -> dict[str, int]:
        return {
            "chunk_idx": self.chunk_idx,
            "bucket_size": self.bucket_size,
            "offset": self.offset,
            "valid_len": self.valid_len,
            "pad_len": self.pad_len,
        }


def partition_prefill_length(
    seq_len: int,
    buckets: Sequence[int] = RTX5090_BUCKETS,
    *,
    policy: str = "min_replays",
) -> tuple[PrefillChunkPlan, ...]:
    """Partition ANY prompt delta length `seq_len` into exact static-bucket chunk calls.

    Policies:
      - `"min_replays"` (default, optimal for TTFT & weight-read minimization):
          Consumes `max_bucket` full chunks while `rem >= max_bucket`, then picks the
          smallest bucket `b >= rem` for the final unaligned tail so short prompts
          (`T <= max_bucket`) always complete in EXACTLY 1 `CUDAGraph` replay!
      - `"greedy_tight"` (minimal pad tokens):
          Consumes largest `b <= rem` greedily, finishing any final tail `< min_bucket`
          with `min_bucket`.

    Invariants guaranteed:
      - `sum(p.valid_len for p in plan) == seq_len`
      - `p.offset` partitions `[0, seq_len)` contiguously with zero gaps or overlaps
      - `1 <= p.valid_len <= p.bucket_size` and `p.pad_len == p.bucket_size - p.valid_len`.
    """
    n = int(seq_len)
    if n < 0:
        raise BucketedPrefillError(f"seq_len must be >= 0, got {seq_len!r}")
    if policy not in ("min_replays", "greedy_tight"):
        raise BucketedPrefillError(f"Unsupported partition policy {policy!r}; expected 'min_replays' or 'greedy_tight'")
    if not buckets:
        raise BucketedPrefillError("buckets must be non-empty")
    asc = tuple(sorted(set(int(b) for b in buckets)))
    if any(b <= 0 for b in asc):
        raise BucketedPrefillError(f"All bucket sizes must be > 0, got {buckets!r}")
    if n == 0:
        return ()

    max_b = asc[-1]
    min_b = asc[0]
    desc = tuple(reversed(asc))
    plans: list[PrefillChunkPlan] = []
    offset = 0
    rem = n
    idx = 0

    if policy == "min_replays":
        while rem >= max_b:
            plans.append(
                PrefillChunkPlan(
                    chunk_idx=idx,
                    bucket_size=max_b,
                    offset=offset,
                    valid_len=max_b,
                    pad_len=0,
                )
            )
            offset += max_b
            rem -= max_b
            idx += 1
        if rem > 0:
            chosen = next(b for b in asc if b >= rem)
            plans.append(
                PrefillChunkPlan(
                    chunk_idx=idx,
                    bucket_size=chosen,
                    offset=offset,
                    valid_len=rem,
                    pad_len=chosen - rem,
                )
            )
    else:
        while rem > 0:
            if rem >= min_b:
                chosen = next(b for b in desc if b <= rem)
                valid = chosen
            else:
                chosen = min_b
                valid = rem
            plans.append(
                PrefillChunkPlan(
                    chunk_idx=idx,
                    bucket_size=chosen,
                    offset=offset,
                    valid_len=valid,
                    pad_len=chosen - valid,
                )
            )
            offset += valid
            rem -= valid
            idx += 1

    return tuple(plans)


@dataclass(frozen=True)
class PrefillTTFTRooflineEstimate:
    """First-principles TTFT & prefill throughput roofline anchored on live RTX 5090 telemetry."""

    profile_name: str
    arch: str
    total_prompt_tokens: int
    cached_prefix_tokens: int
    delta_tokens: int
    policy: str
    chunk_plan: tuple[PrefillChunkPlan, ...]
    num_graph_replays: int
    total_padded_tokens: int
    pad_overhead_ratio: float
    eager_est_ttft_ms: float
    bucketed_graph_est_ttft_ms: float
    ttft_speedup_x: float
    eager_est_tok_s: float
    bucketed_graph_est_tok_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "arch": self.arch,
            "total_prompt_tokens": self.total_prompt_tokens,
            "cached_prefix_tokens": self.cached_prefix_tokens,
            "delta_tokens": self.delta_tokens,
            "policy": self.policy,
            "chunk_plan": [c.to_dict() for c in self.chunk_plan],
            "num_graph_replays": self.num_graph_replays,
            "total_padded_tokens": self.total_padded_tokens,
            "pad_overhead_ratio": self.pad_overhead_ratio,
            "eager_est_ttft_ms": self.eager_est_ttft_ms,
            "bucketed_graph_est_ttft_ms": self.bucketed_graph_est_ttft_ms,
            "ttft_speedup_x": self.ttft_speedup_x,
            "eager_est_tok_s": self.eager_est_tok_s,
            "bucketed_graph_est_tok_s": self.bucketed_graph_est_tok_s,
        }


def estimate_prefill_ttft_roofline(
    seq_len: int,
    *,
    profile: PrefillSiliconProfile = RTX5090_PREFILL_PROFILE,
    policy: str = "min_replays",
    cached_prefix_tokens: int = 0,
    active_weight_bytes: int = int(LIVE_RTX5090_EAGER_PREFILL_BASELINE["active_weight_bytes_e8"]),
    active_flops_per_token: float = 6.2e9,  # ~3.1B active params * 2 FLOPs/param (Qwen4-35B-A3B)
    koopman_compose_ms: float = 0.45,
) -> PrefillTTFTRooflineEstimate:
    """Estimate eager vs static-bucket `CUDAGraph` TTFT & prefill tok/s for Qwen4-35B-A3B.

    Anchored directly on live RTX 5090 `:8000` telemetry:
      - `39` tokens eager = `226 ms` (dominated by ~1,400 eager Python/WDDM kernel launches)
      - `1,163` tokens eager = `1,010 ms` (`1,138 tok/s`)
    """
    tot = int(seq_len)
    cached = int(cached_prefix_tokens)
    if tot <= 0:
        raise BucketedPrefillError(f"seq_len must be > 0, got {seq_len!r}")
    if cached < 0 or cached > tot:
        raise BucketedPrefillError(f"cached_prefix_tokens must be in [0, {tot}], got {cached!r}")

    delta = tot - cached
    plan = partition_prefill_length(delta, profile.buckets, policy=policy)
    num_replays = len(plan)
    total_padded = sum(c.bucket_size for c in plan)

    # Eager baseline calibrated to live RTX 5090 (:8000): 226 ms at 39 tok, 1010 ms at 1163 tok
    # Linear fit on live telemetry: base_eager_launch_ms = 198.8 ms, per_tok_eager_ms = 0.6975 ms/tok
    bw_scale = RTX5090_PREFILL_PROFILE.hbm_bandwidth_gb_s / profile.hbm_bandwidth_gb_s
    launch_scale = profile.eager_launch_overhead_us / RTX5090_PREFILL_PROFILE.eager_launch_overhead_us
    eager_base_ms = 198.8 * launch_scale
    eager_per_tok_ms = 0.6975 * (0.45 + 0.55 * bw_scale)
    eager_ms = eager_base_ms + float(tot) * eager_per_tok_ms

    # Bucketed CUDAGraph prefill: 1 graph submit per chunk + weight-bandwidth + BF16 TC compute
    eff_bw_bytes_per_ms = profile.hbm_bandwidth_gb_s * profile.achieved_bw_efficiency * 1e6
    eff_flops_per_ms = profile.bf16_tensor_tflops * 0.55 * 1e9  # realistic 55% MoE TC util
    graph_submit_ms = profile.graph_launch_overhead_us / 1000.0
    # E8/MoE weight read per chunk (amortized across active experts; small chunks touch fewer routed experts)
    chunk_ms_total = 0.0
    for ch in plan:
        # Active routed experts grow sublinearly for tiny chunks (T=16/64 touch ~40-65% of experts vs T=256 ~95%)
        expert_frac = min(1.0, 0.38 + 0.62 * (float(ch.bucket_size) / 256.0) ** 0.5)
        weight_ms = (float(active_weight_bytes) * expert_frac) / eff_bw_bytes_per_ms
        compute_ms = (float(ch.bucket_size) * active_flops_per_token) / eff_flops_per_ms
        # Blackwell async TMA/WGMMA overlaps memory & compute cleanly; add small kernel/sync floor
        chunk_ms_total += graph_submit_ms + max(weight_ms, compute_ms) + 0.35 * min(weight_ms, compute_ms) + 1.8

    if cached > 0:
        chunk_ms_total += float(koopman_compose_ms)
    if delta == 0:
        chunk_ms_total = max(0.25, float(koopman_compose_ms))

    # Add lightweight H2D input prep + final logit handoff
    graph_ms = chunk_ms_total + 1.2

    eager_tok_s = float(tot) / (eager_ms / 1000.0)
    graph_tok_s = float(tot) / (graph_ms / 1000.0)

    return PrefillTTFTRooflineEstimate(
        profile_name=profile.name,
        arch=profile.arch,
        total_prompt_tokens=tot,
        cached_prefix_tokens=cached,
        delta_tokens=delta,
        policy=policy,
        chunk_plan=plan,
        num_graph_replays=num_replays,
        total_padded_tokens=total_padded,
        pad_overhead_ratio=round(float(total_padded) / float(max(1, delta)), 4) if delta > 0 else 1.0,
        eager_est_ttft_ms=round(eager_ms, 3),
        bucketed_graph_est_ttft_ms=round(graph_ms, 3),
        ttft_speedup_x=round(eager_ms / max(1e-6, graph_ms), 2),
        eager_est_tok_s=round(eager_tok_s, 1),
        bucketed_graph_est_tok_s=round(graph_tok_s, 1),
    )


# =============================================================================
# Section 2: Zero-Leakage Static-Shape `CUDAGraph`-Safe Primitives
# =============================================================================


def _resolve_dtype(dtype_name: str) -> Any:
    torch = _get_torch()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float64": torch.float64,
        "fp64": torch.float64,
    }
    key = str(dtype_name).strip().lower()
    if key not in mapping:
        raise BucketedPrefillError(f"Unsupported dtype {dtype_name!r}; expected one of {tuple(mapping)}")
    return mapping[key]


def _tensor_nbytes(t: Any) -> int:
    return int(t.numel() * t.element_size())


def _tensor_content_digest(hasher: "hashlib._Hash", label: str, t: Any) -> None:
    """Update SHA-256 hasher with tensor shape, dtype, and exact raw bytes."""
    torch = _get_torch()
    cpu_t = t.detach().to("cpu").contiguous()
    header = f"{label}:{tuple(int(x) for x in cpu_t.shape)}:{cpu_t.dtype}:".encode("utf-8")
    hasher.update(header)
    if cpu_t.numel() == 0:
        hasher.update(b"<empty>")
        return
    raw_u8 = cpu_t.view(torch.uint8).reshape(-1)
    hasher.update(raw_u8.numpy().tobytes() if raw_u8.numel() > 4096 else bytes(raw_u8.tolist()))


def invert_unit_lower_triangular_pow2(lhs: "torch.Tensor") -> "torch.Tensor":
    """Compute EXACT inverse `L^{-1}` of a batched unit lower-triangular matrix `(M, C, C)`.

    Uses `log2(C)` pure batched `matmul` stages via block-recursive Schur complement:
        [[A, 0], [C, D]]^{-1} = [[A^{-1}, 0], [-D^{-1} @ C @ A^{-1}, D^{-1}]].

    Properties:
      - Exact algebraic inverse (zero approximation error; `< 1e-6` in FP32, `< 1e-14` in FP64).
      - ZERO `torch.linalg.solve_triangular` / cuSOLVER calls, ZERO host syncs.
      - 100% static-shape & `torch.cuda.CUDAGraph`-capturable on Blackwell `sm_120a`/`sm_121a`.
    """
    torch = _get_torch()
    if lhs.ndim != 3 or lhs.shape[-1] != lhs.shape[-2]:
        raise BucketedPrefillError(f"lhs must have shape (M, C, C), got {tuple(lhs.shape)}")
    m_sz, c_sz, _ = (int(x) for x in lhs.shape)
    if c_sz < 1 or (c_sz & (c_sz - 1)) != 0:
        raise BucketedPrefillError(f"C must be a power of 2 >= 1, got {c_sz}")
    if c_sz == 1:
        return torch.ones((m_sz, 1, 1), dtype=lhs.dtype, device=lhs.device)

    # Start at 1x1 diagonal blocks: every diagonal entry of a unit lower-triangular matrix is 1.
    inv_blocks = torch.ones((m_sz, c_sz, 1, 1), dtype=lhs.dtype, device=lhs.device)
    k = 1
    while k < c_sz:
        two_k = 2 * k
        n_pairs = c_sz // two_k
        a_inv = inv_blocks[:, 0::2, :, :]  # (M, n_pairs, k, k)
        d_inv = inv_blocks[:, 1::2, :, :]  # (M, n_pairs, k, k)

        # Zero-copy diagonal view extracts each (2k x 2k) diagonal block's lower-left (k x k) C block
        diag_2k = (
            lhs.view(m_sz, n_pairs, two_k, n_pairs, two_k)
            .diagonal(dim1=1, dim2=3)
            .permute(0, 3, 1, 2)
        )
        c_blk = diag_2k[:, :, k:, :k]  # (M, n_pairs, k, k)

        bottom_left = -torch.matmul(d_inv, torch.matmul(c_blk, a_inv))
        zeros_blk = torch.zeros_like(a_inv)
        top_row = torch.cat([a_inv, zeros_blk], dim=-1)
        bot_row = torch.cat([bottom_left, d_inv], dim=-1)
        inv_blocks = torch.cat([top_row, bot_row], dim=-2)
        k = two_k

    return inv_blocks.squeeze(1)


def masked_causal_conv1d_prefill_step(
    x_bucket: "torch.Tensor",
    conv_state: "torch.Tensor",
    weight: "torch.Tensor",
    bias: "torch.Tensor | None",
    valid_mask: "torch.Tensor",
    valid_len: "torch.Tensor",
    conv_k_arange: "torch.Tensor | None" = None,
    *,
    apply_silu: bool = True,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Exact zero-leakage causal depthwise Conv1D prefill + state update (`CUDAGraph`-safe).

    Shapes:
      - `x_bucket`: `(B, T_bucket, C)`
      - `conv_state`: `(B, C, K)` holding `[h_0, ..., h_{K-1}]` (`h_{K-1}` most recent)
      - `weight`: `(C, K)` or `(C, 1, K)`
      - `bias`: optional `(C,)`
      - `valid_mask`: `(B, T_bucket)` bool/float prefix mask `[1..1, 0..0]`
      - `valid_len`: `(B,)` int64 valid token count in `[0, T_bucket]`

    Returns:
      - `y_out`: `(B, T_bucket, C)` (strictly `0.0` on padded tail tokens)
      - `new_conv_state`: `(B, C, K)` updated strictly by valid tokens ONLY (`0.000000` pad leakage!)
    """
    torch = _get_torch()
    f_nn = torch.nn.functional

    b_sz, t_bucket, c_dim = (int(x) for x in x_bucket.shape)
    k_sz = int(conv_state.shape[-1])
    m_f = valid_mask.to(dtype=x_bucket.dtype)

    x_c = (x_bucket * m_f.unsqueeze(-1)).transpose(1, 2)  # (B, C, T_bucket)
    full_seq = torch.cat([conv_state.to(dtype=x_bucket.dtype), x_c], dim=-1)  # (B, C, K + T_bucket)
    conv_in = full_seq[:, :, 1:]  # (B, C, (K - 1) + T_bucket)

    w_3d = weight.unsqueeze(1) if weight.ndim == 2 else weight
    y_c = f_nn.conv1d(conv_in, w_3d.to(dtype=x_bucket.dtype), bias=(bias.to(dtype=x_bucket.dtype) if bias is not None else None), groups=c_dim)
    if apply_silu:
        y_c = f_nn.silu(y_c)
    y_out = y_c.transpose(1, 2) * m_f.unsqueeze(-1)

    # Exact zero-leakage shift-register gather at `valid_len + [0..K-1]` (ZERO host sync!)
    k_offs = (
        conv_k_arange
        if conv_k_arange is not None
        else torch.arange(k_sz, device=x_bucket.device, dtype=torch.int64)
    )
    gather_idx = (valid_len.to(dtype=torch.int64).unsqueeze(-1) + k_offs.unsqueeze(0)).clamp(
        0, t_bucket + k_sz - 1
    )
    new_conv_state = full_seq.gather(
        dim=-1, index=gather_idx.unsqueeze(1).expand(b_sz, c_dim, k_sz)
    ).to(dtype=conv_state.dtype)
    return y_out, new_conv_state


def masked_deltanet_chunk_prefill_step(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    g: "torch.Tensor",
    beta: "torch.Tensor",
    s_in: "torch.Tensor",
    valid_mask: "torch.Tensor",
    *,
    z: "torch.Tensor | None" = None,
    chunk_size: int = 16,
    l2_normalize: bool = True,
    l2_eps: float = 1e-6,
    q_scale: float | None = None,
    state_layout: str = "kv",
    lower_eq_mask: "torch.Tensor | None" = None,
    strict_lower_mask: "torch.Tensor | None" = None,
    eye_c: "torch.Tensor | None" = None,
    eye_dk: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Exact zero-leakage `CUDAGraph`-safe Compact-WY + Blelloch GatedDeltaNet bucket prefill.

    Matches Wave 38D `AssociativeDeltaNetChunkScanner` and exact FP64 sequential recurrence:
        S_t = exp(g_t) * (I - beta_t k_t k_t^T) @ S_{t-1} + beta_t k_t v_t^T
        o_t = q_t^T @ S_t  (optionally gated by sigmoid(z_t))

    Zero-leakage guarantee:
      Padded positions (`valid_mask == False`) are masked to `g=0.0 (exp(0)=1.0)`, `beta=0.0`,
      `q=0.0`, `k=0.0`, `v=0.0`, producing the exact affine identity `(A_t=I, B_t=0)` so padded
      tokens contribute `0.000000` to `s_final` and valid outputs!
    """
    torch = _get_torch()
    b_sz, t_bucket, h_k, d_k = (int(x) for x in k.shape)
    _, _, h_v, d_v = (int(x) for x in v.shape)
    gqa = h_v // h_k
    dev = k.device
    orig_dtype = v.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    c = int(chunk_size)
    if c < 1 or (c & (c - 1)) != 0:
        raise BucketedPrefillError(f"deltanet chunk_size must be a power of 2, got {chunk_size!r}")
    if t_bucket % c != 0:
        raise BucketedPrefillError(
            f"T_bucket={t_bucket} must be divisible by chunk_size={c} for zero-pad static WY"
        )
    n_chunks = t_bucket // c

    q_w = q.to(dtype=work_dtype)
    k_w = k.to(dtype=work_dtype)
    v_w = v.to(dtype=work_dtype)
    g_w = g.to(dtype=work_dtype).clamp_max(0.0)
    beta_w = beta.to(dtype=work_dtype).clamp(0.0, 2.0)

    scale = (1.0 / math.sqrt(float(d_k))) if q_scale is None else float(q_scale)
    if l2_normalize:
        eps_sq = float(l2_eps) * float(l2_eps)
        k_w = k_w * torch.rsqrt((k_w * k_w).sum(dim=-1, keepdim=True) + eps_sq)
        q_w = q_w * (torch.rsqrt((q_w * q_w).sum(dim=-1, keepdim=True) + eps_sq) * scale)
    elif scale != 1.0:
        q_w = q_w * scale

    if gqa > 1:
        k_w = k_w.repeat_interleave(gqa, dim=2)
        q_w = q_w.repeat_interleave(gqa, dim=2)

    # Zero-leakage identity masking on padded positions: g=0 (alpha=1), beta=0, q=k=v=0
    m_f = valid_mask.to(dtype=work_dtype)
    m_4d = m_f.unsqueeze(-1).unsqueeze(-1)
    m_3d = m_f.unsqueeze(-1)
    q_w = q_w * m_4d
    k_w = k_w * m_4d
    v_w = v_w * m_4d
    g_w = g_w * m_3d
    beta_w = beta_w * m_3d

    # State layout normalization into internal 'kv': (B, H_v, D_k, D_v)
    layout = state_layout.strip().lower()
    if layout == "vk":
        s0_kv = s_in.to(dtype=work_dtype).transpose(-1, -2).contiguous()
    elif layout == "kv":
        s0_kv = s_in.to(dtype=work_dtype)
    else:
        raise BucketedPrefillError(f"Unsupported state_layout {state_layout!r}; expected 'kv' or 'vk'")

    # Pass 1: Parallel Compact-WY across all N_chunks chunks using pure-bmm Schur inversion
    m_tot = b_sz * n_chunks * h_v
    q_c = q_w.view(b_sz, n_chunks, c, h_v, d_k).permute(0, 1, 3, 2, 4).reshape(m_tot, c, d_k)
    k_c = k_w.view(b_sz, n_chunks, c, h_v, d_k).permute(0, 1, 3, 2, 4).reshape(m_tot, c, d_k)
    v_c = v_w.view(b_sz, n_chunks, c, h_v, d_v).permute(0, 1, 3, 2, 4).reshape(m_tot, c, d_v)
    g_c = g_w.view(b_sz, n_chunks, c, h_v).permute(0, 1, 3, 2).reshape(m_tot, c)
    beta_c = beta_w.view(b_sz, n_chunks, c, h_v).permute(0, 1, 3, 2).reshape(m_tot, c)

    g_cum = torch.cumsum(g_c, dim=-1)  # (M, C) <= 0
    gamma_prev = torch.exp(g_cum)      # (M, C) in (0, 1]

    if lower_eq_mask is None or strict_lower_mask is None:
        idx = torch.arange(c, device=dev)
        lower_eq_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)
        strict_lower_mask = idx.unsqueeze(1) > idx.unsqueeze(0)
    zero_s = torch.zeros((), dtype=work_dtype, device=dev)

    g_diff_raw = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    g_diff_safe = torch.where(lower_eq_mask, g_diff_raw.clamp_min(-80.0), zero_s)
    gamma_mat = torch.where(lower_eq_mask, torch.exp(g_diff_safe), zero_s)

    kk = torch.bmm(k_c, k_c.transpose(-1, -2))
    m_strict = torch.where(strict_lower_mask, beta_c.unsqueeze(-1) * gamma_mat * kk, zero_s)
    eye_c_w = (
        eye_c.to(dtype=work_dtype)
        if eye_c is not None
        else torch.eye(c, dtype=work_dtype, device=dev).unsqueeze(0)
    )
    lhs = eye_c_w + m_strict  # unit lower-triangular, det == 1

    # Exact block-recursive Schur inverse (ZERO solve_triangular / cuSOLVER!)
    lhs_inv = invert_unit_lower_triangular_pow2(lhs)
    rhs_a = (beta_c * gamma_prev).unsqueeze(-1) * k_c
    rhs_b = beta_c.unsqueeze(-1) * v_c
    w_ab = torch.bmm(lhs_inv, torch.cat([rhs_a, rhs_b], dim=-1))
    w_a = w_ab[..., :d_k]
    w_b = w_ab[..., d_k:]

    g_end = g_cum[:, -1]
    alpha_chunk = torch.exp(g_end)
    decay_end = torch.exp((g_end.unsqueeze(-1) - g_cum).clamp_min(-80.0))
    k_tilde_t = (k_c * decay_end.unsqueeze(-1)).transpose(-1, -2)

    eye_dk_w = (
        eye_dk.to(dtype=work_dtype)
        if eye_dk is not None
        else torch.eye(d_k, dtype=work_dtype, device=dev).unsqueeze(0)
    )
    a_m = alpha_chunk.view(m_tot, 1, 1) * eye_dk_w - torch.bmm(k_tilde_t, w_a)
    b_m = torch.bmm(k_tilde_t, w_b)

    # Pass 2: Work-efficient Blelloch parallel scan across N_chunks (0/2/3/4 levels for T=16/64/128/256!)
    if n_chunks == 1:
        entry_states = s0_kv.unsqueeze(1)  # (B, 1, H_v, D_k, D_v)
        a0 = a_m.view(b_sz, h_v, d_k, d_k)
        b0 = b_m.view(b_sz, h_v, d_k, d_v)
        s_final_kv = torch.matmul(a0, s0_kv) + b0
    else:
        cur_a = a_m.view(b_sz, n_chunks, h_v, d_k, d_k).permute(1, 0, 2, 3, 4).contiguous()
        cur_b = b_m.view(b_sz, n_chunks, h_v, d_k, d_v).permute(1, 0, 2, 3, 4).contiguous()
        stack: list[tuple[int, int, Any, Any]] = []
        while int(cur_a.shape[0]) > 1:
            m_len = int(cur_a.shape[0])
            pairs = m_len // 2
            left_a = cur_a[0 : 2 * pairs : 2]
            left_b = cur_b[0 : 2 * pairs : 2]
            right_a = cur_a[1 : 2 * pairs : 2]
            right_b = cur_b[1 : 2 * pairs : 2]
            stack.append((m_len, pairs, left_a, left_b))
            comp_a = torch.matmul(right_a, left_a)
            comp_b = torch.matmul(right_a, left_b) + right_b
            if m_len % 2 == 1:
                cur_a = torch.cat([comp_a, cur_a[-1:]], dim=0)
                cur_b = torch.cat([comp_b, cur_b[-1:]], dim=0)
            else:
                cur_a = comp_a
                cur_b = comp_b

        s_final_kv = torch.matmul(cur_a[0], s0_kv) + cur_b[0]
        cur_s = s0_kv.unsqueeze(0)  # (1, B, H_v, D_k, D_v)
        for m_len, pairs, left_a, left_b in reversed(stack):
            s_par = cur_s[:pairs]
            s_odd = torch.matmul(left_a, s_par) + left_b
            inter = torch.stack([s_par, s_odd], dim=1).reshape(2 * pairs, b_sz, h_v, d_k, d_v)
            if m_len % 2 == 1:
                cur_s = torch.cat([inter, cur_s[pairs : pairs + 1]], dim=0)
            else:
                cur_s = inter
        entry_states = cur_s.permute(1, 0, 2, 3, 4).contiguous()  # (B, N_chunks, H_v, D_k, D_v)

    # Pass 3: Parallel intra-chunk output readout
    s_in_m = entry_states.reshape(m_tot, d_k, d_v)
    u_c = w_b - torch.bmm(w_a, s_in_m)
    qk = torch.bmm(q_c, k_c.transpose(-1, -2))
    o_m = gamma_prev.unsqueeze(-1) * torch.bmm(q_c, s_in_m) + torch.bmm(qk * gamma_mat, u_c)
    out_w = (
        o_m.view(b_sz, n_chunks, h_v, c, d_v)
        .permute(0, 1, 3, 2, 4)
        .reshape(b_sz, t_bucket, h_v, d_v)
    )
    if z is not None:
        out_w = out_w * torch.sigmoid(z.to(dtype=work_dtype))
    out_w = out_w * m_4d

    s_final_out = s_final_kv.transpose(-1, -2).contiguous() if layout == "vk" else s_final_kv
    return out_w.to(dtype=orig_dtype), s_final_out.to(dtype=s_in.dtype)


def _apply_rope(x: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor") -> "torch.Tensor":
    """Apply rotary positional embeddings (`x: (B, H, T, D)`, `cos/sin: (B, 1, T, D)`)."""
    torch = _get_torch()
    half = int(x.shape[-1]) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos) + (rotated * sin)


def masked_full_attention_prefill_step(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    past_len: "torch.Tensor",
    valid_mask: "torch.Tensor",
    valid_len: "torch.Tensor",
    rope_cos: "torch.Tensor",
    rope_sin: "torch.Tensor",
    kv_arange: "torch.Tensor",
    q_arange: "torch.Tensor",
    *,
    max_seq_len: int,
) -> "torch.Tensor":
    """Exact zero-leakage `CUDAGraph`-safe GQA+RoPE Full-Attention prefill step.

    Writes valid `(k, v)` into `k_cache/v_cache[:, :, past_len : past_len + valid_len, :]`
    strictly IN-PLACE (`scatter_`), routes ALL padded tokens to the pad-trash sink slot
    `max_seq_len` (index `max_seq_len` of length `max_seq_len + 1` buffer) with `0.0`,
    and applies exact causal + valid-length masking so padded tokens contribute `0.000000`
    to both KV slots `[0..max_seq_len - 1]` and valid queries!
    """
    torch = _get_torch()
    b_sz, h_q, t_bucket, head_dim = (int(x) for x in q.shape)
    h_kv = int(k.shape[1])
    gqa = h_q // h_kv
    sink_idx = int(max_seq_len)

    m_bool = valid_mask.to(dtype=torch.bool)  # (B, T_bucket)
    m_f = m_bool.to(dtype=q.dtype)

    # On-device slot mapping: valid -> past_len + t, pad -> sink_idx (0 host sync, never OOB!)
    q_pos = past_len.unsqueeze(-1) + q_arange.unsqueeze(0)  # (B, T_bucket)
    slot_idx = torch.where(m_bool, q_pos, torch.full_like(q_pos, sink_idx)).clamp(0, sink_idx)

    # Position-exact RoPE using static tables
    cos_t = rope_cos[slot_idx].unsqueeze(1).to(dtype=q.dtype)  # (B, 1, T_bucket, D)
    sin_t = rope_sin[slot_idx].unsqueeze(1).to(dtype=q.dtype)
    q_rot = _apply_rope(q, cos_t, sin_t) * m_f[:, None, :, None]
    k_rot = _apply_rope(k, cos_t, sin_t) * m_f[:, None, :, None]
    v_masked = v * m_f[:, None, :, None]

    # Zero-leakage in-place scatter into static KV buffers (data_ptr() 100% invariant!)
    scatter_idx = slot_idx[:, None, :, None].expand(b_sz, h_kv, t_bucket, head_dim)
    k_cache.scatter_(dim=2, index=scatter_idx, src=k_rot.to(dtype=k_cache.dtype))
    v_cache.scatter_(dim=2, index=scatter_idx, src=v_masked.to(dtype=v_cache.dtype))

    # Exact causal + valid-length attention mask over [0 .. max_seq_len] (including sink slot)
    total_valid = (past_len + valid_len).unsqueeze(-1)  # (B, 1)
    kv_pos = kv_arange.view(1, 1, sink_idx + 1)
    valid_attend = (kv_pos <= q_pos.unsqueeze(-1)) & (kv_pos < total_valid.unsqueeze(-1))
    pad_attend = (~m_bool.unsqueeze(-1)) & (kv_pos == sink_idx)
    attn_mask = torch.where(m_bool.unsqueeze(-1), valid_attend, pad_attend).unsqueeze(1)  # (B, 1, T_b, S+1)

    k_full = k_cache.to(dtype=q.dtype)
    v_full = v_cache.to(dtype=q.dtype)
    if gqa > 1:
        k_full = k_full.repeat_interleave(gqa, dim=1)
        v_full = v_full.repeat_interleave(gqa, dim=1)

    f_nn = torch.nn.functional
    attn_out = f_nn.scaled_dot_product_attention(
        q_rot.to(dtype=torch.float32),
        k_full.to(dtype=torch.float32),
        v_full.to(dtype=torch.float32),
        attn_mask=attn_mask,
    ).to(dtype=q.dtype)
    return attn_out * m_f[:, None, :, None]


# =============================================================================
# Section 3: Hybrid Qwen4 Static-State Buffers & Reference/Graph Model
# =============================================================================


@dataclass(frozen=True)
class BucketedPrefillConfig:
    """Configuration for the static-bucketed Hybrid Qwen4 CUDAGraph prefill engine."""

    num_layers: int = 12
    hidden_size: int = 64
    intermediate_size: int = 128
    vocab_size: int = 256
    deltanet_h_k: int = 2
    deltanet_h_v: int = 4
    deltanet_d_k: int = 16
    deltanet_d_v: int = 16
    deltanet_conv_kernel: int = 4
    deltanet_chunk_size: int = 16
    deltanet_state_layout: str = "kv"
    attn_num_heads: int = 4
    attn_num_kv_heads: int = 2
    attn_head_dim: int = 16
    max_seq_len: int = 640
    batch_size: int = 1
    buckets: tuple[int, ...] = RTX5090_BUCKETS
    dtype: str = "float32"
    device: str = "cpu"
    compile_mode: str = "auto"  # "auto" | "cuda_graph" | "static_inplace"
    model_fingerprint: str = "helix/qwen4-bucketed-prefill-v1"
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise BucketedPrefillError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.hidden_size < 4 or self.intermediate_size < 4 or self.vocab_size < 4:
            raise BucketedPrefillError("hidden_size, intermediate_size, vocab_size must be >= 4")
        if self.deltanet_h_v % self.deltanet_h_k != 0:
            raise BucketedPrefillError("deltanet_h_v must be divisible by deltanet_h_k")
        if self.attn_num_heads % self.attn_num_kv_heads != 0:
            raise BucketedPrefillError("attn_num_heads must be divisible by attn_num_kv_heads")
        if self.attn_head_dim % 2 != 0:
            raise BucketedPrefillError("attn_head_dim must be even for RoPE")
        if self.deltanet_conv_kernel < 2:
            raise BucketedPrefillError("deltanet_conv_kernel must be >= 2")
        if self.deltanet_chunk_size < 1 or (self.deltanet_chunk_size & (self.deltanet_chunk_size - 1)) != 0:
            raise BucketedPrefillError("deltanet_chunk_size must be a power of 2")
        if self.deltanet_state_layout not in ("kv", "vk"):
            raise BucketedPrefillError(f"deltanet_state_layout must be 'kv' or 'vk', got {self.deltanet_state_layout!r}")
        if self.max_seq_len < 1 or self.batch_size < 1:
            raise BucketedPrefillError("max_seq_len and batch_size must be >= 1")
        if self.compile_mode not in ("auto", "cuda_graph", "static_inplace"):
            raise BucketedPrefillError(f"Unsupported compile_mode {self.compile_mode!r}")
        asc = tuple(sorted(set(int(b) for b in self.buckets)))
        if not asc or asc != tuple(self.buckets) or any(b <= 0 for b in asc):
            raise BucketedPrefillError(f"buckets must be strictly ascending positive ints, got {self.buckets!r}")
        for b in asc:
            if b % self.deltanet_chunk_size != 0:
                raise BucketedPrefillError(
                    f"bucket {b} must be divisible by deltanet_chunk_size={self.deltanet_chunk_size}"
                )

    @property
    def layer_types(self) -> tuple[str, ...]:
        """Canonical Qwen4 3:1 hybrid layout (3 DeltaNet : 1 Full-Attention)."""
        if self.num_layers < 4:
            # Ensure at least 1 DeltaNet and 1 Full-Attention when num_layers >= 2
            return tuple("full_attention" if (i == self.num_layers - 1 and self.num_layers >= 2) else "linear_attention" for i in range(self.num_layers))
        return tuple("full_attention" if ((i + 1) % 4 == 0) else "linear_attention" for i in range(self.num_layers))

    @property
    def deltanet_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, lt in enumerate(self.layer_types) if lt == "linear_attention")

    @property
    def full_attn_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, lt in enumerate(self.layer_types) if lt == "full_attention")

    @property
    def num_deltanet_layers(self) -> int:
        return len(self.deltanet_layer_indices)

    @property
    def num_full_attn_layers(self) -> int:
        return len(self.full_attn_layer_indices)

    @property
    def deltanet_conv_channels(self) -> int:
        return 2 * (self.deltanet_h_k * self.deltanet_d_k) + (self.deltanet_h_v * self.deltanet_d_v)

    @property
    def max_bucket(self) -> int:
        return int(self.buckets[-1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_deltanet_layers": self.num_deltanet_layers,
            "num_full_attn_layers": self.num_full_attn_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "deltanet_h_k": self.deltanet_h_k,
            "deltanet_h_v": self.deltanet_h_v,
            "deltanet_d_k": self.deltanet_d_k,
            "deltanet_d_v": self.deltanet_d_v,
            "deltanet_conv_kernel": self.deltanet_conv_kernel,
            "deltanet_chunk_size": self.deltanet_chunk_size,
            "deltanet_state_layout": self.deltanet_state_layout,
            "attn_num_heads": self.attn_num_heads,
            "attn_num_kv_heads": self.attn_num_kv_heads,
            "attn_head_dim": self.attn_head_dim,
            "max_seq_len": self.max_seq_len,
            "batch_size": self.batch_size,
            "buckets": list(self.buckets),
            "dtype": self.dtype,
            "device": self.device,
            "compile_mode": self.compile_mode,
            "model_fingerprint": self.model_fingerprint,
        }


def _build_rope_tables(max_seq_len: int, head_dim: int, theta: float, device: Any, dtype: Any) -> tuple[Any, Any]:
    torch = _get_torch()
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim)))
    # Length max_seq_len + 1 (last slot is sink slot, angle 0 -> cos=1, sin=0)
    pos = torch.arange(max_seq_len + 1, device=device, dtype=torch.float32)
    pos[-1] = 0.0
    freqs = torch.outer(pos, inv_freq)  # (max_seq_len + 1, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)
    return torch.cos(emb).to(dtype=dtype), torch.sin(emb).to(dtype=dtype)


@dataclass
class HybridPrefillStaticState:
    """Fixed-address shared GPU/CPU state buffers shared across ALL prefill buckets & decode."""

    config: BucketedPrefillConfig
    kv_k_cache: Any               # (N_attn, B, H_kv, max_seq_len + 1, head_dim)
    kv_v_cache: Any               # (N_attn, B, H_kv, max_seq_len + 1, head_dim)
    deltanet_conv_state: Any      # (N_dn, B, conv_channels, K)
    deltanet_recurrent_state: Any # (N_dn, B, H_v, D_k, D_v) or (..., D_v, D_k)
    past_len: Any                 # (B,) int64
    out_last_logits: Any          # (B, vocab_size) float32
    out_next_token: Any           # (B,) int64
    rope_cos: Any                 # (max_seq_len + 1, head_dim)
    rope_sin: Any                 # (max_seq_len + 1, head_dim)
    kv_arange: Any                # (max_seq_len + 1,) int64
    conv_k_arange: Any            # (K,) int64
    wy_lower_eq: Any              # (C, C) bool
    wy_strict_lower: Any          # (C, C) bool
    wy_eye_c: Any                 # (1, C, C) float32
    wy_eye_dk: Any                # (1, D_k, D_k) float32

    @classmethod
    def allocate(cls, config: BucketedPrefillConfig) -> "HybridPrefillStaticState":
        torch = _get_torch()
        dev = torch.device(config.device)
        dt = _resolve_dtype(config.dtype)
        state_dt = torch.float64 if dt == torch.float64 else torch.float32
        b = config.batch_size
        n_attn = config.num_full_attn_layers
        n_dn = config.num_deltanet_layers
        s_len = config.max_seq_len + 1  # +1 pad-trash sink slot

        rec_tail = (
            (config.deltanet_d_v, config.deltanet_d_k)
            if config.deltanet_state_layout == "vk"
            else (config.deltanet_d_k, config.deltanet_d_v)
        )
        rope_cos, rope_sin = _build_rope_tables(config.max_seq_len, config.attn_head_dim, config.rope_theta, dev, dt)
        c = config.deltanet_chunk_size
        idx_c = torch.arange(c, device=dev)

        return cls(
            config=config,
            kv_k_cache=torch.zeros((n_attn, b, config.attn_num_kv_heads, s_len, config.attn_head_dim), dtype=dt, device=dev),
            kv_v_cache=torch.zeros((n_attn, b, config.attn_num_kv_heads, s_len, config.attn_head_dim), dtype=dt, device=dev),
            deltanet_conv_state=torch.zeros((n_dn, b, config.deltanet_conv_channels, config.deltanet_conv_kernel), dtype=state_dt, device=dev),
            deltanet_recurrent_state=torch.zeros((n_dn, b, config.deltanet_h_v, rec_tail[0], rec_tail[1]), dtype=state_dt, device=dev),
            past_len=torch.zeros((b,), dtype=torch.int64, device=dev),
            out_last_logits=torch.zeros((b, config.vocab_size), dtype=torch.float32, device=dev),
            out_next_token=torch.zeros((b,), dtype=torch.int64, device=dev),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            kv_arange=torch.arange(s_len, dtype=torch.int64, device=dev),
            conv_k_arange=torch.arange(config.deltanet_conv_kernel, dtype=torch.int64, device=dev),
            wy_lower_eq=(idx_c.unsqueeze(1) >= idx_c.unsqueeze(0)),
            wy_strict_lower=(idx_c.unsqueeze(1) > idx_c.unsqueeze(0)),
            wy_eye_c=torch.eye(c, dtype=state_dt, device=dev).unsqueeze(0),
            wy_eye_dk=torch.eye(config.deltanet_d_k, dtype=state_dt, device=dev).unsqueeze(0),
        )

    def named_tensors(self) -> dict[str, Any]:
        return {
            "state.kv_k_cache": self.kv_k_cache,
            "state.kv_v_cache": self.kv_v_cache,
            "state.deltanet_conv_state": self.deltanet_conv_state,
            "state.deltanet_recurrent_state": self.deltanet_recurrent_state,
            "state.past_len": self.past_len,
            "state.out_last_logits": self.out_last_logits,
            "state.out_next_token": self.out_next_token,
            "state.rope_cos": self.rope_cos,
            "state.rope_sin": self.rope_sin,
            "state.kv_arange": self.kv_arange,
            "state.conv_k_arange": self.conv_k_arange,
        }

    def buffer_ptrs(self) -> dict[str, int]:
        return {name: int(t.data_ptr()) for name, t in self.named_tensors().items()}

    def state_bytes(self) -> int:
        return sum(_tensor_nbytes(t) for t in self.named_tensors().values())

    def reset_state(self) -> None:
        """Reset all mutable cache & output buffers strictly in-place (preserves `data_ptr()`)."""
        self.kv_k_cache.zero_()
        self.kv_v_cache.zero_()
        self.deltanet_conv_state.zero_()
        self.deltanet_recurrent_state.zero_()
        self.past_len.zero_()
        self.out_last_logits.zero_()
        self.out_next_token.zero_()

    def export_to_decode_views(self) -> dict[str, Any]:
        """Zero-copy views of live state for immediate decode handoff (`@speed-wiring` contract)."""
        s = self.config.max_seq_len
        return {
            "kv_k_cache": self.kv_k_cache[:, :, :, :s, :],
            "kv_v_cache": self.kv_v_cache[:, :, :, :s, :],
            "deltanet_conv_state": self.deltanet_conv_state,
            "deltanet_recurrent_state": self.deltanet_recurrent_state,
            "past_len": self.past_len,
            "out_last_logits": self.out_last_logits,
            "out_next_token": self.out_next_token,
        }


@dataclass
class PrefillBucketBuffers:
    """Fixed-address static I/O buffers for one captured prefill bucket `T_bucket`."""

    bucket_size: int
    input_ids: Any                # (B, T_bucket) int64
    valid_mask: Any               # (B, T_bucket) bool
    valid_len: Any                # (B,) int64
    q_arange: Any                 # (T_bucket,) int64
    out_logits: Any               # (B, T_bucket, vocab_size) float32
    pinned_input_ids: Any = None  # Optional pinned CPU staging (B, T_bucket) int64
    pinned_valid_mask: Any = None # Optional pinned CPU staging (B, T_bucket) bool
    pinned_valid_len: Any = None  # Optional pinned CPU staging (B,) int64

    def named_tensors(self) -> dict[str, Any]:
        pfx = f"bucket_{self.bucket_size}"
        return {
            f"{pfx}.input_ids": self.input_ids,
            f"{pfx}.valid_mask": self.valid_mask,
            f"{pfx}.valid_len": self.valid_len,
            f"{pfx}.q_arange": self.q_arange,
            f"{pfx}.out_logits": self.out_logits,
        }

    def buffer_ptrs(self) -> dict[str, int]:
        return {name: int(t.data_ptr()) for name, t in self.named_tensors().items()}


class HybridQwen4PrefillModel:
    """Compact Hybrid Qwen4 model (3:1 GatedDeltaNet+Conv1D : Full-Attention+RoPE + SwiGLU).

    Provides BOTH:
      1. `eager_prefill_reference(...)`: exact UNPADDED token-by-token reference oracle.
      2. `static_bucket_prefill_step(state, bucket_io)`: 100% static-shape, zero-sync,
         zero-pad-leakage `CUDAGraph`-capturable bucket step!
      3. `extract_deltanet_projections_for_book(...)`: extracts exact per-layer DeltaNet
         `(k, v, g, beta)` for Wave 38D `BlackwellKoopmanChunkPrefillEngine` book compilation.
    """

    def __init__(self, config: BucketedPrefillConfig, *, seed: int = 2026) -> None:
        torch = _get_torch()
        self.config = config
        self.seed = int(seed)
        dev = torch.device(config.device)
        dt = _resolve_dtype(config.dtype)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)

        def _w(shape: tuple[int, ...], scale: float) -> Any:
            return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(device=dev, dtype=dt)

        h = config.hidden_size
        inter = config.intermediate_size
        v = config.vocab_size
        inv_h = 1.0 / math.sqrt(float(h))
        inv_i = 1.0 / math.sqrt(float(inter))

        self.embed_tokens = _w((v, h), 0.15)
        self.final_norm_w = torch.ones((h,), dtype=dt, device=dev)
        self.lm_head_w = _w((v, h), inv_h * 0.5)

        self.layers: list[dict[str, Any]] = []
        dn_slot = 0
        attn_slot = 0
        for l_idx, l_type in enumerate(config.layer_types):
            layer: dict[str, Any] = {
                "layer_idx": l_idx,
                "layer_type": l_type,
                "in_norm_w": torch.ones((h,), dtype=dt, device=dev),
                "post_norm_w": torch.ones((h,), dtype=dt, device=dev),
                "w_gate": _w((inter, h), inv_h * 0.45),
                "w_up": _w((inter, h), inv_h * 0.45),
                "w_down": _w((h, inter), inv_i * 0.45),
            }
            if l_type == "linear_attention":
                q_dim = config.deltanet_h_k * config.deltanet_d_k
                k_dim = config.deltanet_h_k * config.deltanet_d_k
                v_dim = config.deltanet_h_v * config.deltanet_d_v
                c_dim = q_dim + k_dim + v_dim
                layer.update(
                    {
                        "dn_slot": dn_slot,
                        "q_dim": q_dim,
                        "k_dim": k_dim,
                        "v_dim": v_dim,
                        "in_proj_qkv": _w((c_dim, h), inv_h * 0.45),
                        "conv_w": _w((c_dim, config.deltanet_conv_kernel), 0.35),
                        "conv_b": _w((c_dim,), 0.02),
                        "in_proj_g": _w((config.deltanet_h_v, h), inv_h * 0.25),
                        "g_bias": torch.full((config.deltanet_h_v,), -1.8, dtype=dt, device=dev),
                        "in_proj_beta": _w((config.deltanet_h_v, h), inv_h * 0.25),
                        "beta_bias": torch.full((config.deltanet_h_v,), -0.4, dtype=dt, device=dev),
                        "in_proj_z": _w((v_dim, h), inv_h * 0.35),
                        "out_proj": _w((h, v_dim), 1.0 / math.sqrt(float(v_dim)) * 0.45),
                    }
                )
                dn_slot += 1
            else:
                q_dim = config.attn_num_heads * config.attn_head_dim
                kv_dim = config.attn_num_kv_heads * config.attn_head_dim
                layer.update(
                    {
                        "attn_slot": attn_slot,
                        "w_q": _w((q_dim, h), inv_h * 0.45),
                        "w_k": _w((kv_dim, h), inv_h * 0.45),
                        "w_v": _w((kv_dim, h), inv_h * 0.45),
                        "w_o": _w((h, q_dim), 1.0 / math.sqrt(float(q_dim)) * 0.45),
                    }
                )
                attn_slot += 1
            self.layers.append(layer)

    def parameter_bytes(self) -> int:
        torch = _get_torch()
        tot = _tensor_nbytes(self.embed_tokens) + _tensor_nbytes(self.final_norm_w) + _tensor_nbytes(self.lm_head_w)
        for layer in self.layers:
            for val in layer.values():
                if isinstance(val, torch.Tensor):
                    tot += _tensor_nbytes(val)
        return tot

    def _rmsnorm(self, x: Any, w: Any) -> Any:
        torch = _get_torch()
        xf = x.to(dtype=torch.float32)
        rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.config.rms_norm_eps)
        return (xf * rms).to(dtype=x.dtype) * w

    def _swiglu(self, x: Any, layer: dict[str, Any]) -> Any:
        torch = _get_torch()
        f_nn = torch.nn.functional
        gate = f_nn.linear(x, layer["w_gate"])
        up = f_nn.linear(x, layer["w_up"])
        return f_nn.linear(f_nn.silu(gate) * up, layer["w_down"])

    def static_bucket_prefill_step(
        self,
        state: HybridPrefillStaticState,
        bucket_io: PrefillBucketBuffers,
    ) -> None:
        """Execute ONE static-bucket prefill step strictly in-place (`CUDAGraph`-capturable, 0 sync!)."""
        torch = _get_torch()
        f_nn = torch.nn.functional
        cfg = self.config
        b_sz = cfg.batch_size
        t_bucket = bucket_io.bucket_size

        valid_mask = bucket_io.valid_mask  # (B, T_bucket) bool
        valid_len = bucket_io.valid_len    # (B,) int64
        m_f = valid_mask.to(dtype=self.embed_tokens.dtype).unsqueeze(-1)  # (B, T_bucket, 1)

        # Masked embedding lookup
        safe_ids = torch.where(valid_mask, bucket_io.input_ids, torch.zeros_like(bucket_io.input_ids))
        hidden = f_nn.embedding(safe_ids, self.embed_tokens) * m_f  # (B, T_bucket, H)

        for layer in self.layers:
            normed = self._rmsnorm(hidden, layer["in_norm_w"]) * m_f
            if layer["layer_type"] == "linear_attention":
                dn_i = layer["dn_slot"]
                qkv_raw = f_nn.linear(normed, layer["in_proj_qkv"])
                qkv_conv, new_conv = masked_causal_conv1d_prefill_step(
                    qkv_raw,
                    state.deltanet_conv_state[dn_i],
                    layer["conv_w"],
                    layer["conv_b"],
                    valid_mask,
                    valid_len,
                    state.conv_k_arange,
                    apply_silu=True,
                )
                state.deltanet_conv_state[dn_i].copy_(new_conv)

                q_dim = layer["q_dim"]
                k_dim = layer["k_dim"]
                q_t = qkv_conv[..., :q_dim].view(b_sz, t_bucket, cfg.deltanet_h_k, cfg.deltanet_d_k)
                k_t = qkv_conv[..., q_dim : q_dim + k_dim].view(b_sz, t_bucket, cfg.deltanet_h_k, cfg.deltanet_d_k)
                v_t = qkv_conv[..., q_dim + k_dim :].view(b_sz, t_bucket, cfg.deltanet_h_v, cfg.deltanet_d_v)

                # Stable log-decay g <= 0 and step beta in (0, 1)
                g_t = -f_nn.softplus(f_nn.linear(normed, layer["in_proj_g"], layer["g_bias"])) * 0.15
                beta_t = torch.sigmoid(f_nn.linear(normed, layer["in_proj_beta"], layer["beta_bias"]))
                z_t = f_nn.linear(normed, layer["in_proj_z"]).view(b_sz, t_bucket, cfg.deltanet_h_v, cfg.deltanet_d_v)

                dn_out, new_rec = masked_deltanet_chunk_prefill_step(
                    q_t,
                    k_t,
                    v_t,
                    g_t,
                    beta_t,
                    state.deltanet_recurrent_state[dn_i],
                    valid_mask,
                    z=z_t,
                    chunk_size=cfg.deltanet_chunk_size,
                    l2_normalize=True,
                    l2_eps=1e-6,
                    state_layout=cfg.deltanet_state_layout,
                    lower_eq_mask=state.wy_lower_eq,
                    strict_lower_mask=state.wy_strict_lower,
                    eye_c=state.wy_eye_c,
                    eye_dk=state.wy_eye_dk,
                )
                state.deltanet_recurrent_state[dn_i].copy_(new_rec)
                proj_out = f_nn.linear(dn_out.reshape(b_sz, t_bucket, layer["v_dim"]), layer["out_proj"])
                hidden = (hidden + proj_out) * m_f
            else:
                at_i = layer["attn_slot"]
                q_t = (
                    f_nn.linear(normed, layer["w_q"])
                    .view(b_sz, t_bucket, cfg.attn_num_heads, cfg.attn_head_dim)
                    .transpose(1, 2)
                )
                k_t = (
                    f_nn.linear(normed, layer["w_k"])
                    .view(b_sz, t_bucket, cfg.attn_num_kv_heads, cfg.attn_head_dim)
                    .transpose(1, 2)
                )
                v_t = (
                    f_nn.linear(normed, layer["w_v"])
                    .view(b_sz, t_bucket, cfg.attn_num_kv_heads, cfg.attn_head_dim)
                    .transpose(1, 2)
                )
                attn_out = masked_full_attention_prefill_step(
                    q_t,
                    k_t,
                    v_t,
                    state.kv_k_cache[at_i],
                    state.kv_v_cache[at_i],
                    state.past_len,
                    valid_mask,
                    valid_len,
                    state.rope_cos,
                    state.rope_sin,
                    state.kv_arange,
                    bucket_io.q_arange,
                    max_seq_len=cfg.max_seq_len,
                )
                attn_flat = attn_out.transpose(1, 2).contiguous().view(b_sz, t_bucket, cfg.attn_num_heads * cfg.attn_head_dim)
                hidden = (hidden + f_nn.linear(attn_flat, layer["w_o"])) * m_f

            mlp_out = self._swiglu(self._rmsnorm(hidden, layer["post_norm_w"]) * m_f, layer)
            hidden = (hidden + mlp_out) * m_f

        # Output logits + zero-sync last-valid-token extraction for immediate decode token 0
        final_h = self._rmsnorm(hidden, self.final_norm_w) * m_f
        logits = f_nn.linear(final_h, self.lm_head_w).to(dtype=torch.float32)
        logits = logits * valid_mask.to(dtype=torch.float32).unsqueeze(-1)
        bucket_io.out_logits.copy_(logits)

        last_idx = (valid_len - 1).clamp(0, t_bucket - 1)  # (B,)
        gather_idx = last_idx.view(b_sz, 1, 1).expand(b_sz, 1, cfg.vocab_size)
        last_logits = logits.gather(dim=1, index=gather_idx).squeeze(1)  # (B, V)
        has_valid = (valid_len > 0).unsqueeze(-1)
        state.out_last_logits.copy_(torch.where(has_valid, last_logits, state.out_last_logits))
        state.out_next_token.copy_(torch.argmax(state.out_last_logits, dim=-1))
        state.past_len.add_(valid_len)

    def eager_prefill_reference(
        self,
        token_ids: Any,
        *,
        initial_kv_k: Any | None = None,
        initial_kv_v: Any | None = None,
        initial_conv_state: Any | None = None,
        initial_recurrent_state: Any | None = None,
        past_len: int = 0,
        sequential_deltanet: bool = True,
    ) -> dict[str, Any]:
        """Exact UNPADDED eager Python reference prefill (ground-truth parity & TTFT baseline).

        Runs directly on the exact unpadded length `T` (NO bucket padding, NO sink slots!)
        using standard sequential Conv1D, exact token-by-token GatedDeltaNet recurrence,
        and standard causal GQA+RoPE attention.
        """
        torch = _get_torch()
        f_nn = torch.nn.functional
        cfg = self.config
        dev = torch.device(cfg.device)
        dt = _resolve_dtype(cfg.dtype)
        state_dt = torch.float64 if dt == torch.float64 else torch.float32

        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.to(device=dev, dtype=torch.int64)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([int(t) for t in token_ids], dtype=torch.int64, device=dev).unsqueeze(0)

        b_sz, t_len = (int(x) for x in ids.shape)
        if b_sz != cfg.batch_size:
            raise BucketedPrefillError(f"batch_size mismatch: expected {cfg.batch_size}, got {b_sz}")
        if past_len + t_len > cfg.max_seq_len:
            raise PrefillCapacityError(f"past_len ({past_len}) + T ({t_len}) > max_seq_len ({cfg.max_seq_len})")

        rope_cos, rope_sin = _build_rope_tables(cfg.max_seq_len, cfg.attn_head_dim, cfg.rope_theta, dev, dt)
        n_dn = cfg.num_deltanet_layers
        n_attn = cfg.num_full_attn_layers
        rec_tail = (
            (cfg.deltanet_d_v, cfg.deltanet_d_k)
            if cfg.deltanet_state_layout == "vk"
            else (cfg.deltanet_d_k, cfg.deltanet_d_v)
        )

        conv_states = (
            initial_conv_state.clone().to(device=dev, dtype=state_dt)
            if initial_conv_state is not None
            else torch.zeros((n_dn, b_sz, cfg.deltanet_conv_channels, cfg.deltanet_conv_kernel), dtype=state_dt, device=dev)
        )
        rec_states = (
            initial_recurrent_state.clone().to(device=dev, dtype=state_dt)
            if initial_recurrent_state is not None
            else torch.zeros((n_dn, b_sz, cfg.deltanet_h_v, rec_tail[0], rec_tail[1]), dtype=state_dt, device=dev)
        )
        kv_k_list: list[Any] = [
            (
                initial_kv_k[i].clone().to(device=dev, dtype=dt)
                if initial_kv_k is not None
                else torch.empty((b_sz, cfg.attn_num_kv_heads, 0, cfg.attn_head_dim), dtype=dt, device=dev)
            )
            for i in range(n_attn)
        ]
        kv_v_list: list[Any] = [
            (
                initial_kv_v[i].clone().to(device=dev, dtype=dt)
                if initial_kv_v is not None
                else torch.empty((b_sz, cfg.attn_num_kv_heads, 0, cfg.attn_head_dim), dtype=dt, device=dev)
            )
            for i in range(n_attn)
        ]

        if t_len == 0:
            kv_k_out = torch.stack(kv_k_list, dim=0) if n_attn > 0 else torch.empty((0,), device=dev, dtype=dt)
            kv_v_out = torch.stack(kv_v_list, dim=0) if n_attn > 0 else torch.empty((0,), device=dev, dtype=dt)
            return {
                "logits": torch.empty((b_sz, 0, cfg.vocab_size), dtype=torch.float32, device=dev),
                "last_logits": torch.zeros((b_sz, cfg.vocab_size), dtype=torch.float32, device=dev),
                "kv_k_cache": kv_k_out,
                "kv_v_cache": kv_v_out,
                "deltanet_conv_state": conv_states,
                "deltanet_recurrent_state": rec_states,
                "past_len": int(past_len),
            }

        hidden = f_nn.embedding(ids, self.embed_tokens)
        pos_ids = torch.arange(past_len, past_len + t_len, device=dev, dtype=torch.int64)
        cos_t = rope_cos[pos_ids].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
        sin_t = rope_sin[pos_ids].unsqueeze(0).unsqueeze(0)
        total_len = past_len + t_len
        kv_pos = torch.arange(total_len, device=dev, dtype=torch.int64)
        causal_mask = (kv_pos.unsqueeze(0) <= pos_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # (1, 1, T, total)

        for layer in self.layers:
            normed = self._rmsnorm(hidden, layer["in_norm_w"])
            if layer["layer_type"] == "linear_attention":
                dn_i = layer["dn_slot"]
                qkv_raw = f_nn.linear(normed, layer["in_proj_qkv"])  # (B, T, C)
                # Exact causal conv1d without padding
                x_c = qkv_raw.transpose(1, 2)
                full_seq = torch.cat([conv_states[dn_i].to(dtype=dt), x_c], dim=-1)
                w_3d = layer["conv_w"].unsqueeze(1)
                y_c = f_nn.silu(f_nn.conv1d(full_seq[:, :, 1:], w_3d, bias=layer["conv_b"], groups=cfg.deltanet_conv_channels))
                conv_states[dn_i] = full_seq[:, :, t_len : t_len + cfg.deltanet_conv_kernel].to(dtype=state_dt)
                qkv_conv = y_c.transpose(1, 2)

                q_dim = layer["q_dim"]
                k_dim = layer["k_dim"]
                q_t = qkv_conv[..., :q_dim].view(b_sz, t_len, cfg.deltanet_h_k, cfg.deltanet_d_k).to(dtype=state_dt)
                k_t = qkv_conv[..., q_dim : q_dim + k_dim].view(b_sz, t_len, cfg.deltanet_h_k, cfg.deltanet_d_k).to(dtype=state_dt)
                v_t = qkv_conv[..., q_dim + k_dim :].view(b_sz, t_len, cfg.deltanet_h_v, cfg.deltanet_d_v).to(dtype=state_dt)
                g_t = (-f_nn.softplus(f_nn.linear(normed, layer["in_proj_g"], layer["g_bias"])) * 0.15).to(dtype=state_dt)
                beta_t = torch.sigmoid(f_nn.linear(normed, layer["in_proj_beta"], layer["beta_bias"])).to(dtype=state_dt)
                z_t = f_nn.linear(normed, layer["in_proj_z"]).view(b_sz, t_len, cfg.deltanet_h_v, cfg.deltanet_d_v).to(dtype=state_dt)

                eps_sq = 1e-12
                q_scale = 1.0 / math.sqrt(float(cfg.deltanet_d_k))
                k_hat = k_t * torch.rsqrt((k_t * k_t).sum(dim=-1, keepdim=True) + eps_sq)
                q_hat = q_t * (torch.rsqrt((q_t * q_t).sum(dim=-1, keepdim=True) + eps_sq) * q_scale)
                gqa = cfg.deltanet_h_v // cfg.deltanet_h_k
                if gqa > 1:
                    k_hat = k_hat.repeat_interleave(gqa, dim=2)
                    q_hat = q_hat.repeat_interleave(gqa, dim=2)

                s_cur = (
                    rec_states[dn_i].transpose(-1, -2).contiguous()
                    if cfg.deltanet_state_layout == "vk"
                    else rec_states[dn_i].clone()
                )
                outs = torch.empty((b_sz, t_len, cfg.deltanet_h_v, cfg.deltanet_d_v), dtype=state_dt, device=dev)
                if sequential_deltanet:
                    for t in range(t_len):
                        kt = k_hat[:, t]
                        vt = v_t[:, t]
                        at = torch.exp(g_t[:, t]).unsqueeze(-1).unsqueeze(-1)
                        bt = beta_t[:, t].unsqueeze(-1)
                        s_cur = s_cur * at
                        v_pred = torch.einsum("bhk,bhkv->bhv", kt, s_cur)
                        err = (vt - v_pred) * bt
                        s_cur = s_cur + kt.unsqueeze(-1) * err.unsqueeze(-2)
                        yt = torch.einsum("bhk,bhkv->bhv", q_hat[:, t], s_cur) * torch.sigmoid(z_t[:, t])
                        outs[:, t] = yt
                else:
                    km = _get_koopman_module()
                    sc = km.AssociativeDeltaNetChunkScanner(chunk_size=cfg.deltanet_chunk_size, l2_normalize=False)
                    res = sc.forward_parallel_scan(q_hat, k_hat, v_t, g=g_t, beta=beta_t, s0=s_cur, z=z_t, q_scale=1.0)
                    outs = res.outputs
                    s_cur = res.final_state

                rec_states[dn_i] = (
                    s_cur.transpose(-1, -2).contiguous() if cfg.deltanet_state_layout == "vk" else s_cur
                )
                proj_out = f_nn.linear(outs.to(dtype=dt).reshape(b_sz, t_len, layer["v_dim"]), layer["out_proj"])
                hidden = hidden + proj_out
            else:
                at_i = layer["attn_slot"]
                q_t = f_nn.linear(normed, layer["w_q"]).view(b_sz, t_len, cfg.attn_num_heads, cfg.attn_head_dim).transpose(1, 2)
                k_t = f_nn.linear(normed, layer["w_k"]).view(b_sz, t_len, cfg.attn_num_kv_heads, cfg.attn_head_dim).transpose(1, 2)
                v_t = f_nn.linear(normed, layer["w_v"]).view(b_sz, t_len, cfg.attn_num_kv_heads, cfg.attn_head_dim).transpose(1, 2)
                q_rot = _apply_rope(q_t, cos_t, sin_t)
                k_rot = _apply_rope(k_t, cos_t, sin_t)
                kv_k_list[at_i] = torch.cat([kv_k_list[at_i], k_rot], dim=2)
                kv_v_list[at_i] = torch.cat([kv_v_list[at_i], v_t], dim=2)

                k_full = kv_k_list[at_i]
                v_full = kv_v_list[at_i]
                gqa = cfg.attn_num_heads // cfg.attn_num_kv_heads
                if gqa > 1:
                    k_full = k_full.repeat_interleave(gqa, dim=1)
                    v_full = v_full.repeat_interleave(gqa, dim=1)
                if past_len == 0:
                    attn_out = f_nn.scaled_dot_product_attention(
                        q_rot.to(dtype=torch.float32),
                        k_full.to(dtype=torch.float32),
                        v_full.to(dtype=torch.float32),
                        is_causal=True,
                    ).to(dtype=dt)
                else:
                    attn_out = f_nn.scaled_dot_product_attention(
                        q_rot.to(dtype=torch.float32),
                        k_full.to(dtype=torch.float32),
                        v_full.to(dtype=torch.float32),
                        attn_mask=causal_mask,
                    ).to(dtype=dt)
                attn_flat = attn_out.transpose(1, 2).contiguous().view(b_sz, t_len, cfg.attn_num_heads * cfg.attn_head_dim)
                hidden = hidden + f_nn.linear(attn_flat, layer["w_o"])

            hidden = hidden + self._swiglu(self._rmsnorm(hidden, layer["post_norm_w"]), layer)

        logits = f_nn.linear(self._rmsnorm(hidden, self.final_norm_w), self.lm_head_w).to(dtype=torch.float32)
        kv_k_out = torch.stack(kv_k_list, dim=0) if n_attn > 0 else torch.empty((0,), device=dev, dtype=dt)
        kv_v_out = torch.stack(kv_v_list, dim=0) if n_attn > 0 else torch.empty((0,), device=dev, dtype=dt)
        return {
            "logits": logits,
            "last_logits": logits[:, -1, :],
            "next_token_id": torch.argmax(logits[:, -1, :], dim=-1),
            "kv_k_cache": kv_k_out,
            "kv_v_cache": kv_v_out,
            "deltanet_conv_state": conv_states,
            "deltanet_recurrent_state": rec_states,
            "past_len": int(total_len),
        }

    def extract_deltanet_projections_for_book(
        self,
        token_ids: Sequence[int] | Any,
        *,
        initial_kv_k: Any | None = None,
        initial_kv_v: Any | None = None,
        initial_conv_state: Any | None = None,
        initial_recurrent_state: Any | None = None,
        past_len: int = 0,
    ) -> dict[str, Any]:
        """Run a book ONCE and extract per-DeltaNet-layer `(k, v, g, beta)` + boundary states.

        Allows compiling exact Wave 38D `BookSpec` operators into `BlackwellKoopmanChunkPrefillEngine`
        so subsequent queries sharing the book skip 100% of book prefill FLOPs!
        """
        torch = _get_torch()
        f_nn = torch.nn.functional
        cfg = self.config
        dev = torch.device(cfg.device)
        dt = _resolve_dtype(cfg.dtype)
        state_dt = torch.float64 if dt == torch.float64 else torch.float32

        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.to(device=dev, dtype=torch.int64)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
        else:
            ids = torch.tensor([int(t) for t in token_ids], dtype=torch.int64, device=dev).unsqueeze(0)

        b_sz, t_len = (int(x) for x in ids.shape)
        if b_sz != 1:
            raise BucketedPrefillError(f"Book compilation expects batch_size=1, got {b_sz}")

        rope_cos, rope_sin = _build_rope_tables(cfg.max_seq_len, cfg.attn_head_dim, cfg.rope_theta, dev, dt)
        n_dn = cfg.num_deltanet_layers
        n_attn = cfg.num_full_attn_layers
        rec_tail = (
            (cfg.deltanet_d_v, cfg.deltanet_d_k)
            if cfg.deltanet_state_layout == "vk"
            else (cfg.deltanet_d_k, cfg.deltanet_d_v)
        )
        conv_states = (
            initial_conv_state.clone().to(device=dev, dtype=state_dt)
            if initial_conv_state is not None
            else torch.zeros((n_dn, b_sz, cfg.deltanet_conv_channels, cfg.deltanet_conv_kernel), dtype=state_dt, device=dev)
        )
        rec_states = (
            initial_recurrent_state.clone().to(device=dev, dtype=state_dt)
            if initial_recurrent_state is not None
            else torch.zeros((n_dn, b_sz, cfg.deltanet_h_v, rec_tail[0], rec_tail[1]), dtype=state_dt, device=dev)
        )
        kv_k_list = [
            (
                initial_kv_k[i].clone().to(device=dev, dtype=dt)
                if initial_kv_k is not None
                else torch.empty((b_sz, cfg.attn_num_kv_heads, 0, cfg.attn_head_dim), dtype=dt, device=dev)
            )
            for i in range(n_attn)
        ]
        kv_v_list = [
            (
                initial_kv_v[i].clone().to(device=dev, dtype=dt)
                if initial_kv_v is not None
                else torch.empty((b_sz, cfg.attn_num_kv_heads, 0, cfg.attn_head_dim), dtype=dt, device=dev)
            )
            for i in range(n_attn)
        ]

        per_layer_proj: dict[int, dict[str, Any]] = {}
        hidden = f_nn.embedding(ids, self.embed_tokens)
        pos_ids = torch.arange(past_len, past_len + t_len, device=dev, dtype=torch.int64)
        cos_t = rope_cos[pos_ids].unsqueeze(0).unsqueeze(0)
        sin_t = rope_sin[pos_ids].unsqueeze(0).unsqueeze(0)
        total_len = past_len + t_len
        kv_pos = torch.arange(total_len, device=dev, dtype=torch.int64)
        causal_mask = (kv_pos.unsqueeze(0) <= pos_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

        for layer in self.layers:
            normed = self._rmsnorm(hidden, layer["in_norm_w"])
            if layer["layer_type"] == "linear_attention":
                dn_i = layer["dn_slot"]
                l_idx = int(layer["layer_idx"])
                qkv_raw = f_nn.linear(normed, layer["in_proj_qkv"])
                x_c = qkv_raw.transpose(1, 2)
                full_seq = torch.cat([conv_states[dn_i].to(dtype=dt), x_c], dim=-1)
                w_3d = layer["conv_w"].unsqueeze(1)
                y_c = f_nn.silu(f_nn.conv1d(full_seq[:, :, 1:], w_3d, bias=layer["conv_b"], groups=cfg.deltanet_conv_channels))
                conv_states[dn_i] = full_seq[:, :, t_len : t_len + cfg.deltanet_conv_kernel].to(dtype=state_dt)
                qkv_conv = y_c.transpose(1, 2)

                q_dim = layer["q_dim"]
                k_dim = layer["k_dim"]
                q_t = qkv_conv[..., :q_dim].view(b_sz, t_len, cfg.deltanet_h_k, cfg.deltanet_d_k).to(dtype=state_dt)
                k_t = qkv_conv[..., q_dim : q_dim + k_dim].view(b_sz, t_len, cfg.deltanet_h_k, cfg.deltanet_d_k).to(dtype=state_dt)
                v_t = qkv_conv[..., q_dim + k_dim :].view(b_sz, t_len, cfg.deltanet_h_v, cfg.deltanet_d_v).to(dtype=state_dt)
                g_t = (-f_nn.softplus(f_nn.linear(normed, layer["in_proj_g"], layer["g_bias"])) * 0.15).to(dtype=state_dt)
                beta_t = torch.sigmoid(f_nn.linear(normed, layer["in_proj_beta"], layer["beta_bias"])).to(dtype=state_dt)
                z_t = f_nn.linear(normed, layer["in_proj_z"]).view(b_sz, t_len, cfg.deltanet_h_v, cfg.deltanet_d_v).to(dtype=state_dt)

                # Store unbatched (T, H, D) tensors compatible with Wave 38D BookSpec
                per_layer_proj[l_idx] = {
                    "k": k_t.squeeze(0).detach(),
                    "v": v_t.squeeze(0).detach(),
                    "g": g_t.squeeze(0).detach(),
                    "beta": beta_t.squeeze(0).detach(),
                }

                km = _get_koopman_module()
                sc = km.AssociativeDeltaNetChunkScanner(chunk_size=cfg.deltanet_chunk_size, l2_normalize=True, l2_eps=1e-6)
                s_in_kv = (
                    rec_states[dn_i].transpose(-1, -2).contiguous()
                    if cfg.deltanet_state_layout == "vk"
                    else rec_states[dn_i]
                )
                res = sc.forward_parallel_scan(q_t, k_t, v_t, g=g_t, beta=beta_t, s0=s_in_kv, z=z_t)
                rec_states[dn_i] = (
                    res.final_state.transpose(-1, -2).contiguous()
                    if cfg.deltanet_state_layout == "vk"
                    else res.final_state
                )
                proj_out = f_nn.linear(res.outputs.to(dtype=dt).reshape(b_sz, t_len, layer["v_dim"]), layer["out_proj"])
                hidden = hidden + proj_out
            else:
                at_i = layer["attn_slot"]
                q_t = f_nn.linear(normed, layer["w_q"]).view(b_sz, t_len, cfg.attn_num_heads, cfg.attn_head_dim).transpose(1, 2)
                k_t = f_nn.linear(normed, layer["w_k"]).view(b_sz, t_len, cfg.attn_num_kv_heads, cfg.attn_head_dim).transpose(1, 2)
                v_t = f_nn.linear(normed, layer["w_v"]).view(b_sz, t_len, cfg.attn_num_kv_heads, cfg.attn_head_dim).transpose(1, 2)
                q_rot = _apply_rope(q_t, cos_t, sin_t)
                k_rot = _apply_rope(k_t, cos_t, sin_t)
                kv_k_list[at_i] = torch.cat([kv_k_list[at_i], k_rot], dim=2)
                kv_v_list[at_i] = torch.cat([kv_v_list[at_i], v_t], dim=2)
                k_full = kv_k_list[at_i]
                v_full = kv_v_list[at_i]
                gqa = cfg.attn_num_heads // cfg.attn_num_kv_heads
                if gqa > 1:
                    k_full = k_full.repeat_interleave(gqa, dim=1)
                    v_full = v_full.repeat_interleave(gqa, dim=1)
                if past_len == 0:
                    attn_out = f_nn.scaled_dot_product_attention(
                        q_rot.to(dtype=torch.float32),
                        k_full.to(dtype=torch.float32),
                        v_full.to(dtype=torch.float32),
                        is_causal=True,
                    ).to(dtype=dt)
                else:
                    attn_out = f_nn.scaled_dot_product_attention(
                        q_rot.to(dtype=torch.float32),
                        k_full.to(dtype=torch.float32),
                        v_full.to(dtype=torch.float32),
                        attn_mask=causal_mask,
                    ).to(dtype=dt)
                attn_flat = attn_out.transpose(1, 2).contiguous().view(b_sz, t_len, cfg.attn_num_heads * cfg.attn_head_dim)
                hidden = hidden + f_nn.linear(attn_flat, layer["w_o"])

            hidden = hidden + self._swiglu(self._rmsnorm(hidden, layer["post_norm_w"]), layer)

        kv_k_out = torch.stack(kv_k_list, dim=0) if n_attn > 0 else torch.empty((0,), device=dev, dtype=dt)
        kv_v_out = torch.stack(kv_v_list, dim=0) if n_attn > 0 else torch.empty((0,), device=dev, dtype=dt)
        return {
            "per_layer_deltanet": per_layer_proj,
            "kv_k_cache": kv_k_out,
            "kv_v_cache": kv_v_out,
            "deltanet_conv_state": conv_states,
            "deltanet_recurrent_state": rec_states,
            "past_len": int(total_len),
        }


# =============================================================================
# Section 4: `PrefillGraphBucketPool` (Static CUDAGraph Buckets + Pointer Guard)
# =============================================================================


@dataclass
class PrefillBucketReplayResult:
    """Telemetry & output handles for one static-bucket replay."""

    bucket_size: int
    valid_len: int
    pad_len: int
    elapsed_ms: float
    backend: str
    out_logits_valid: Any | None


@dataclass
class PrefillExecutionResult:
    """Result of executing an arbitrary-length prompt delta through `PrefillGraphBucketPool`."""

    tokens_prefilled: int
    chunk_plan: tuple[PrefillChunkPlan, ...]
    num_graph_replays: int
    total_padded_tokens: int
    last_logits: Any
    next_token_id: Any
    all_logits: Any | None
    past_len_after: int
    elapsed_ms: float
    prefill_tok_s: float
    backend: str
    pointer_invariants_ok: bool
    thermal_status: dict[str, Any]


class PrefillGraphBucketPool:
    """Static-Bucketed `CUDAGraph` Prefill Pool (`buckets=(16, 64, 256)` / `(16, 64, 128)`).

    Allocates ONE shared master static I/O scratch slab sized to `max_bucket`, exposing
    fixed-address views for every bucket `(16, 64, 256)` that all share ONE fixed-address
    `HybridPrefillStaticState` and ONE shared `torch.cuda.graph_pool_handle()`.

    Guarantees:
      - Zero dynamic reallocation of static buffers across warmup, capture, and replay.
      - Strict `data_ptr()` invariance enforced via `assert_pointer_invariants()`.
      - Strict static scratch budget enforced against `profile.max_scratch_bytes`.
      - Descending-order `CUDAGraph` capture `(256 -> 64 -> 16)` so smaller graphs reuse
        the largest graph's private CUDA graph memory pool with zero duplicate workspace.
    """

    def __init__(
        self,
        config: BucketedPrefillConfig,
        *,
        step_fn: Callable[[HybridPrefillStaticState, PrefillBucketBuffers], None],
        state: HybridPrefillStaticState | None = None,
        profile: PrefillSiliconProfile | None = None,
    ) -> None:
        torch = _get_torch()
        self.config = config
        self.profile = profile if profile is not None else select_prefill_silicon_profile("sm_120a")
        self._step_fn = step_fn
        self.state: HybridPrefillStaticState = (
            state if state is not None else HybridPrefillStaticState.allocate(config)
        )

        # Validate configured buckets against silicon scratch budget
        dev = torch.device(config.device)
        b_sz = config.batch_size
        max_b = config.max_bucket
        use_pin = dev.type == "cuda" and torch.cuda.is_available()

        # Master static scratch slab shared across buckets via fixed views (zero redundant scratch!)
        self._master_input_ids = torch.zeros((b_sz, max_b), dtype=torch.int64, device=dev)
        self._master_valid_mask = torch.zeros((b_sz, max_b), dtype=torch.bool, device=dev)
        self._master_valid_len = torch.zeros((b_sz,), dtype=torch.int64, device=dev)
        self._master_q_arange = torch.arange(max_b, dtype=torch.int64, device=dev)
        self._master_out_logits = torch.zeros((b_sz, max_b, config.vocab_size), dtype=torch.float32, device=dev)

        self._master_pin_ids = (
            torch.zeros((b_sz, max_b), dtype=torch.int64, pin_memory=True) if use_pin else None
        )
        self._master_pin_mask = (
            torch.zeros((b_sz, max_b), dtype=torch.bool, pin_memory=True) if use_pin else None
        )
        self._master_pin_vlen = (
            torch.zeros((b_sz,), dtype=torch.int64, pin_memory=True) if use_pin else None
        )

        self._scratch_bytes = (
            _tensor_nbytes(self._master_input_ids)
            + _tensor_nbytes(self._master_valid_mask)
            + _tensor_nbytes(self._master_valid_len)
            + _tensor_nbytes(self._master_q_arange)
            + _tensor_nbytes(self._master_out_logits)
        )
        if self._scratch_bytes > self.profile.max_scratch_bytes:
            raise PrefillScratchBudgetError(
                f"Static prefill scratch ({self._scratch_bytes} B) exceeds {self.profile.name} "
                f"budget ({self.profile.max_scratch_bytes} B = {self.profile.max_scratch_mib} MiB)"
            )

        self.buckets: tuple[int, ...] = tuple(config.buckets)
        self.bucket_buffers: dict[int, PrefillBucketBuffers] = {}
        for b_len in self.buckets:
            self.bucket_buffers[b_len] = PrefillBucketBuffers(
                bucket_size=b_len,
                input_ids=self._master_input_ids[:, :b_len],
                valid_mask=self._master_valid_mask[:, :b_len],
                valid_len=self._master_valid_len,
                q_arange=self._master_q_arange[:b_len],
                out_logits=self._master_out_logits[:, :b_len, :],
                pinned_input_ids=self._master_pin_ids[:, :b_len] if self._master_pin_ids is not None else None,
                pinned_valid_mask=self._master_pin_mask[:, :b_len] if self._master_pin_mask is not None else None,
                pinned_valid_len=self._master_pin_vlen,
            )

        self._cuda_graphs: dict[int, Any] = {}
        self._cuda_graph_pool: Any = None
        self._capture_stream: Any = None
        self._captured: bool = False
        self._backend: str = "uncaptured"
        self._baseline_ptrs: dict[str, int] = self.buffer_ptrs()
        self._replays_per_bucket: dict[int, int] = {b_len: 0 for b_len in self.buckets}
        self._total_replays: int = 0
        self._total_tokens_prefilled: int = 0
        self._total_replay_ms: float = 0.0
        self._capture_ms: float = 0.0

    @classmethod
    def from_hybrid_model(
        cls,
        model: HybridQwen4PrefillModel,
        *,
        config: BucketedPrefillConfig | None = None,
        profile: PrefillSiliconProfile | None = None,
    ) -> "PrefillGraphBucketPool":
        cfg = config if config is not None else model.config
        return cls(cfg, step_fn=model.static_bucket_prefill_step, profile=profile)

    @classmethod
    def from_step_fn(
        cls,
        config: BucketedPrefillConfig,
        step_fn: Callable[[HybridPrefillStaticState, PrefillBucketBuffers], None],
        *,
        state: HybridPrefillStaticState | None = None,
        profile: PrefillSiliconProfile | None = None,
    ) -> "PrefillGraphBucketPool":
        return cls(config, step_fn=step_fn, state=state, profile=profile)

    @property
    def scratch_bytes(self) -> int:
        return self._scratch_bytes

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def capture_stream(self) -> Any:
        return self._capture_stream

    def buffer_ptrs(self) -> dict[str, int]:
        """Return exact `data_ptr()` map for EVERY shared state buffer and per-bucket static buffer."""
        ptrs = self.state.buffer_ptrs()
        ptrs["master.input_ids"] = int(self._master_input_ids.data_ptr())
        ptrs["master.valid_mask"] = int(self._master_valid_mask.data_ptr())
        ptrs["master.valid_len"] = int(self._master_valid_len.data_ptr())
        ptrs["master.q_arange"] = int(self._master_q_arange.data_ptr())
        ptrs["master.out_logits"] = int(self._master_out_logits.data_ptr())
        for b_len in self.buckets:
            ptrs.update(self.bucket_buffers[b_len].buffer_ptrs())
        return ptrs

    def verify_pointer_invariance(self) -> bool:
        """Return True iff every static buffer has the exact same `data_ptr()` as at capture time."""
        return self.buffer_ptrs() == self._baseline_ptrs

    def assert_pointer_invariants(self) -> dict[str, Any]:
        """Fail-closed check guaranteeing strict `data_ptr()` invariance across all replays."""
        current = self.buffer_ptrs()
        drifted: dict[str, tuple[int | None, int | None]] = {}
        all_keys = sorted(set(self._baseline_ptrs.keys()) | set(current.keys()))
        for key in all_keys:
            base_ptr = self._baseline_ptrs.get(key)
            cur_ptr = current.get(key)
            if base_ptr != cur_ptr:
                drifted[key] = (base_ptr, cur_ptr)
        if drifted:
            raise PrefillPointerInvariantError(
                f"Static prefill buffer data_ptr() invariance violated for {len(drifted)} buffer(s): "
                f"{drifted!r}"
            )
        return {
            "ok": True,
            "tracked_buffers": len(current),
            "replays_verified": self._total_replays,
            "captured": self._captured,
            "backend": self._backend,
        }

    def _snapshot_state_raw(self) -> dict[str, Any]:
        return {
            "kv_k_cache": self.state.kv_k_cache.clone(),
            "kv_v_cache": self.state.kv_v_cache.clone(),
            "deltanet_conv_state": self.state.deltanet_conv_state.clone(),
            "deltanet_recurrent_state": self.state.deltanet_recurrent_state.clone(),
            "past_len": self.state.past_len.clone(),
            "out_last_logits": self.state.out_last_logits.clone(),
            "out_next_token": self.state.out_next_token.clone(),
        }

    def _restore_state_raw(self, snap: Mapping[str, Any]) -> None:
        self.state.kv_k_cache.copy_(snap["kv_k_cache"])
        self.state.kv_v_cache.copy_(snap["kv_v_cache"])
        self.state.deltanet_conv_state.copy_(snap["deltanet_conv_state"])
        self.state.deltanet_recurrent_state.copy_(snap["deltanet_recurrent_state"])
        self.state.past_len.copy_(snap["past_len"])
        self.state.out_last_logits.copy_(snap["out_last_logits"])
        self.state.out_next_token.copy_(snap["out_next_token"])

    def capture(self, *, warmup_steps: int = 3) -> dict[str, Any]:
        """Warm up and capture static `CUDAGraph`s for ALL buckets in descending order."""
        torch = _get_torch()
        if int(warmup_steps) < 1:
            raise BucketedPrefillError(f"warmup_steps must be >= 1, got {warmup_steps!r}")

        dev = torch.device(self.config.device)
        use_cuda_graph = (
            dev.type == "cuda"
            and torch.cuda.is_available()
            and self.config.compile_mode in ("auto", "cuda_graph")
        )
        if self.config.compile_mode == "cuda_graph" and not (dev.type == "cuda" and torch.cuda.is_available()):
            raise RuntimeError("compile_mode='cuda_graph' requires an active CUDA device")

        saved = self._snapshot_state_raw()
        self._cuda_graphs.clear()
        self._cuda_graph_pool = None
        t0 = time.perf_counter()

        # Capture descending (256 -> 64 -> 16) with ONE shared graph memory pool
        desc_buckets = tuple(reversed(self.buckets))
        with torch.no_grad():
            if use_cuda_graph:
                self._cuda_graph_pool = torch.cuda.graph_pool_handle()
                warmup_stream = torch.cuda.Stream(device=dev)
                self._capture_stream = warmup_stream
                warmup_stream.wait_stream(torch.cuda.current_stream(device=dev))
                with torch.cuda.stream(warmup_stream):
                    for b_len in desc_buckets:
                        bio = self.bucket_buffers[b_len]
                        cap_vlen = min(b_len, self.config.max_seq_len)
                        for _ in range(int(warmup_steps)):
                            self.state.reset_state()
                            bio.input_ids.fill_(1)
                            bio.valid_mask.zero_()
                            if cap_vlen > 0:
                                bio.valid_mask[:, :cap_vlen].fill_(True)
                            bio.valid_len.fill_(cap_vlen)
                            self._step_fn(self.state, bio)
                torch.cuda.current_stream(device=dev).wait_stream(warmup_stream)
                torch.cuda.synchronize(device=dev)

                for b_len in desc_buckets:
                    bio = self.bucket_buffers[b_len]
                    cap_vlen = min(b_len, self.config.max_seq_len)
                    self.state.reset_state()
                    bio.input_ids.fill_(1)
                    bio.valid_mask.zero_()
                    if cap_vlen > 0:
                        bio.valid_mask[:, :cap_vlen].fill_(True)
                    bio.valid_len.fill_(cap_vlen)
                    g = torch.cuda.CUDAGraph()
                    # Reuse warmup_stream so PyTorch shares 1 cuBLAS workspace (saves 8+ MiB VRAM!)
                    with torch.cuda.graph(g, pool=self._cuda_graph_pool, stream=warmup_stream):
                        self._step_fn(self.state, bio)
                    self._cuda_graphs[b_len] = g
                torch.cuda.synchronize(device=dev)
                self._backend = "cuda_graph"
            else:
                for b_len in desc_buckets:
                    bio = self.bucket_buffers[b_len]
                    cap_vlen = min(b_len, self.config.max_seq_len)
                    for _ in range(int(warmup_steps)):
                        self.state.reset_state()
                        bio.input_ids.fill_(1)
                        bio.valid_mask.zero_()
                        if cap_vlen > 0:
                            bio.valid_mask[:, :cap_vlen].fill_(True)
                        bio.valid_len.fill_(cap_vlen)
                        self._step_fn(self.state, bio)
                self._backend = "cpu_static_inplace"

        self._restore_state_raw(saved)
        del saved
        self._baseline_ptrs = self.buffer_ptrs()
        self._captured = True
        self._capture_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        inv = self.assert_pointer_invariants()

        return {
            "captured": True,
            "backend": self._backend,
            "buckets": list(self.buckets),
            "profile": self.profile.name,
            "warmup_steps": int(warmup_steps),
            "capture_ms": self._capture_ms,
            "scratch_bytes": self._scratch_bytes,
            "state_bytes": self.state.state_bytes(),
            "pointer_invariants": inv,
        }

    def reset_state(self) -> None:
        """Reset shared prefill state strictly in-place without disturbing `data_ptr()`."""
        self.state.reset_state()

    def _stage_bucket_inputs(
        self,
        bio: PrefillBucketBuffers,
        chunk_ids: Any,
        valid_len: int,
        *,
        pad_fill_token_id: int = 0,
    ) -> None:
        """Stage chunk tokens + valid_mask + valid_len into static bucket I/O (pinned async H2D on CUDA)."""
        torch = _get_torch()
        b_len = bio.bucket_size
        vlen = int(valid_len)
        if vlen < 0 or vlen > b_len:
            raise BucketedPrefillError(f"valid_len={vlen} out of range for bucket_size={b_len}")

        if isinstance(chunk_ids, torch.Tensor):
            t_in = chunk_ids.to(dtype=torch.int64)
            if t_in.ndim == 1:
                t_in = t_in.unsqueeze(0)
            if t_in.device == bio.input_ids.device:
                bio.input_ids.fill_(int(pad_fill_token_id))
                if vlen > 0:
                    bio.input_ids[:, :vlen].copy_(t_in[:, :vlen])
                bio.valid_mask.zero_()
                if vlen > 0:
                    bio.valid_mask[:, :vlen].fill_(True)
                bio.valid_len.fill_(vlen)
                return
            t_cpu = t_in.to(device="cpu")
        else:
            t_cpu = torch.tensor([int(x) for x in chunk_ids], dtype=torch.int64).unsqueeze(0)

        if bio.pinned_input_ids is not None and bio.pinned_valid_mask is not None and bio.pinned_valid_len is not None:
            bio.pinned_input_ids.fill_(int(pad_fill_token_id))
            if vlen > 0:
                bio.pinned_input_ids[:, :vlen].copy_(t_cpu[:, :vlen])
            bio.pinned_valid_mask.zero_()
            if vlen > 0:
                bio.pinned_valid_mask[:, :vlen].fill_(True)
            bio.pinned_valid_len.fill_(vlen)
            bio.input_ids.copy_(bio.pinned_input_ids, non_blocking=True)
            bio.valid_mask.copy_(bio.pinned_valid_mask, non_blocking=True)
            bio.valid_len.copy_(bio.pinned_valid_len, non_blocking=True)
        else:
            bio.input_ids.fill_(int(pad_fill_token_id))
            if vlen > 0:
                bio.input_ids[:, :vlen].copy_(t_cpu[:, :vlen].to(device=bio.input_ids.device))
            bio.valid_mask.zero_()
            if vlen > 0:
                bio.valid_mask[:, :vlen].fill_(True)
            bio.valid_len.fill_(vlen)

    def replay_bucket(
        self,
        bucket_size: int,
        chunk_ids: Any,
        valid_len: int,
        *,
        return_logits: bool = True,
        pad_fill_token_id: int = 0,
        verify_ptrs: bool = False,
    ) -> PrefillBucketReplayResult:
        """Replay ONE static prefill bucket (`CUDAGraph` on CUDA, static in-place on CPU)."""
        torch = _get_torch()
        if not self._captured:
            raise RuntimeError("PrefillGraphBucketPool.capture() must be called before replay_bucket()")
        b_len = int(bucket_size)
        if b_len not in self.bucket_buffers:
            raise BucketedPrefillError(f"Bucket {b_len} not in captured pool {self.buckets}")
        bio = self.bucket_buffers[b_len]

        t0 = time.perf_counter()
        with torch.no_grad():
            self._stage_bucket_inputs(bio, chunk_ids, valid_len, pad_fill_token_id=pad_fill_token_id)
            if b_len in self._cuda_graphs:
                self._cuda_graphs[b_len].replay()
            else:
                self._step_fn(self.state, bio)
            out_valid = bio.out_logits[:, :valid_len, :].clone() if return_logits else None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._replays_per_bucket[b_len] += 1
        self._total_replays += 1
        self._total_tokens_prefilled += int(valid_len)
        self._total_replay_ms += elapsed_ms
        if verify_ptrs:
            self.assert_pointer_invariants()

        return PrefillBucketReplayResult(
            bucket_size=b_len,
            valid_len=int(valid_len),
            pad_len=b_len - int(valid_len),
            elapsed_ms=elapsed_ms,
            backend=self._backend,
            out_logits_valid=out_valid,
        )

    def prefill_tokens(
        self,
        token_ids: Sequence[int] | Any,
        *,
        policy: str = "min_replays",
        return_all_logits: bool = True,
        temp_c: float | None = None,
        pad_fill_token_id: int = 0,
        verify_ptrs: bool = True,
        sync_cuda_for_timing: bool = False,
    ) -> PrefillExecutionResult:
        """Prefill an arbitrary-length delta `token_ids` across static `CUDAGraph` buckets."""
        torch = _get_torch()
        if not self._captured:
            raise RuntimeError("PrefillGraphBucketPool.capture() must be called before prefill_tokens()")

        thermal = self.profile.thermal_state(temp_c)
        if not thermal["prefill_allowed"]:
            raise PrefillThermalGuardError(
                f"{self.profile.name} temperature {thermal['temp_c']} C exceeds fail-closed "
                f"thermal cap {self.profile.thermal_cap_c} C"
            )
        allowed_buckets = tuple(b for b in thermal["allowed_buckets"] if b in self.bucket_buffers)
        if not allowed_buckets:
            allowed_buckets = (self.buckets[0],)

        if isinstance(token_ids, torch.Tensor):
            t_in = token_ids.to(dtype=torch.int64)
            if t_in.ndim == 1:
                t_in = t_in.unsqueeze(0)
            b_sz, seq_len = (int(x) for x in t_in.shape)
            if b_sz != self.config.batch_size:
                raise BucketedPrefillError(f"batch_size mismatch: expected {self.config.batch_size}, got {b_sz}")
        else:
            seq = [int(x) for x in token_ids]
            seq_len = len(seq)
            t_in = torch.tensor(seq, dtype=torch.int64).unsqueeze(0)

        cur_past = int(self.state.past_len[0].item())
        if cur_past + seq_len > self.config.max_seq_len:
            raise PrefillCapacityError(
                f"Prefill overflow: past_len ({cur_past}) + delta_len ({seq_len}) "
                f"> max_seq_len ({self.config.max_seq_len})"
            )

        plan = partition_prefill_length(seq_len, allowed_buckets, policy=policy)
        dev = torch.device(self.config.device)
        if sync_cuda_for_timing and dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device=dev)
        t0 = time.perf_counter()

        logits_chunks: list[Any] = []
        for ch in plan:
            chunk_slice = t_in[:, ch.offset : ch.offset + ch.valid_len]
            rep = self.replay_bucket(
                ch.bucket_size,
                chunk_slice,
                ch.valid_len,
                return_logits=return_all_logits,
                pad_fill_token_id=pad_fill_token_id,
                verify_ptrs=False,
            )
            if return_all_logits and rep.out_logits_valid is not None:
                logits_chunks.append(rep.out_logits_valid)

        if sync_cuda_for_timing and dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device=dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        all_logits: Any | None = None
        if return_all_logits:
            if logits_chunks:
                all_logits = torch.cat(logits_chunks, dim=1)
            else:
                all_logits = torch.empty((self.config.batch_size, 0, self.config.vocab_size), dtype=torch.float32, device=dev)

        ptr_ok = True
        if verify_ptrs:
            self.assert_pointer_invariants()

        tok_s = float(seq_len) / max(1e-6, elapsed_ms / 1000.0) if seq_len > 0 else 0.0
        return PrefillExecutionResult(
            tokens_prefilled=seq_len,
            chunk_plan=plan,
            num_graph_replays=len(plan),
            total_padded_tokens=sum(c.bucket_size for c in plan),
            last_logits=self.state.out_last_logits.clone(),
            next_token_id=self.state.out_next_token.clone(),
            all_logits=all_logits,
            past_len_after=cur_past + seq_len,
            elapsed_ms=elapsed_ms,
            prefill_tok_s=tok_s,
            backend=self._backend,
            pointer_invariants_ok=ptr_ok,
            thermal_status=thermal,
        )

    def telemetry(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "profile": self.profile.name,
            "arch": self.profile.arch,
            "buckets": list(self.buckets),
            "captured": self._captured,
            "backend": self._backend,
            "capture_ms": self._capture_ms,
            "scratch_bytes": self._scratch_bytes,
            "max_scratch_bytes": self.profile.max_scratch_bytes,
            "state_bytes": self.state.state_bytes(),
            "replays_per_bucket": dict(self._replays_per_bucket),
            "total_replays": self._total_replays,
            "total_tokens_prefilled": self._total_tokens_prefilled,
            "total_replay_ms": round(self._total_replay_ms, 4),
            "pointer_invariants_ok": self.verify_pointer_invariance(),
        }


# =============================================================================
# Section 5: `AsyncPrefixSnapshotManager` (Dedicated CUDA Copy Stream + Zero Stall)
# =============================================================================


def compute_prefix_snapshot_key(model_fingerprint: str, prefix_token_ids: Sequence[int]) -> str:
    """Deterministic content-addressed SHA-256 key for a verified prefix checkpoint."""
    h = hashlib.sha256()
    h.update(f"{VERSION}|fp={model_fingerprint}|len={len(prefix_token_ids)}|".encode("utf-8"))
    if prefix_token_ids:
        h.update(struct.pack(f"<{len(prefix_token_ids)}q", *(int(t) for t in prefix_token_ids)))
    return h.hexdigest()


@dataclass
class AsyncPrefixSnapshotRecord:
    """Tamper-evident CPU-resident hybrid prefix checkpoint (KV + DeltaNet Conv1D + Recurrent)."""

    prefix_key: str
    prefix_token_ids: tuple[int, ...]
    prefix_len: int
    model_fingerprint: str
    kv_k_cpu: Any
    kv_v_cpu: Any
    deltanet_conv_cpu: Any
    deltanet_recurrent_cpu: Any
    state_sha256: str = ""
    created_at_s: float = field(default_factory=time.time)
    enqueue_ms: float = 0.0
    d2h_commit_ms: float = 0.0
    used_cuda_copy_stream: bool = False
    used_non_blocking_dma: bool = False

    @property
    def nbytes(self) -> int:
        return (
            _tensor_nbytes(self.kv_k_cpu)
            + _tensor_nbytes(self.kv_v_cpu)
            + _tensor_nbytes(self.deltanet_conv_cpu)
            + _tensor_nbytes(self.deltanet_recurrent_cpu)
        )

    def compute_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(f"{VERSION}|key={self.prefix_key}|fp={self.model_fingerprint}|len={self.prefix_len}|".encode("utf-8"))
        _tensor_content_digest(h, "kv_k", self.kv_k_cpu)
        _tensor_content_digest(h, "kv_v", self.kv_v_cpu)
        _tensor_content_digest(h, "dn_conv", self.deltanet_conv_cpu)
        _tensor_content_digest(h, "dn_rec", self.deltanet_recurrent_cpu)
        return h.hexdigest()

    def verify_integrity(self, expected_fingerprint: str) -> tuple[bool, str]:
        torch = _get_torch()
        if self.model_fingerprint != expected_fingerprint:
            return False, "model_fingerprint_mismatch"
        if self.prefix_len != len(self.prefix_token_ids):
            return False, "prefix_len_mismatch"
        for name, ten in (
            ("kv_k_cpu", self.kv_k_cpu),
            ("kv_v_cpu", self.kv_v_cpu),
            ("deltanet_conv_cpu", self.deltanet_conv_cpu),
            ("deltanet_recurrent_cpu", self.deltanet_recurrent_cpu),
        ):
            if ten.numel() > 0 and not bool(torch.isfinite(ten).all().item()):
                return False, f"non_finite_{name}"
        if self.compute_sha256() != self.state_sha256:
            return False, "sha256_mismatch"
        return True, "ok"


@dataclass
class SnapshotTicket:
    """Non-blocking handle returned IMMEDIATELY so first decode token never stalls on D2H."""

    prefix_key: str
    prefix_len: int
    enqueue_ms: float
    used_cuda_copy_stream: bool
    used_non_blocking_dma: bool
    done_event: threading.Event
    _record_box: list[AsyncPrefixSnapshotRecord | None] = field(default_factory=list, repr=False)
    _error_box: list[BaseException] = field(default_factory=list, repr=False)

    @property
    def is_committed(self) -> bool:
        return self.done_event.is_set()

    def wait(self, timeout: float = 10.0) -> AsyncPrefixSnapshotRecord | None:
        if not self.done_event.wait(timeout=max(0.0, float(timeout))):
            return None
        if self._error_box:
            raise self._error_box[0]
        return self._record_box[0] if self._record_box else None


class AsyncPrefixSnapshotManager:
    """Zero-stall async prefix checkpoint cloner on a dedicated CUDA copy stream.

    Protocol (zero CPU stall + zero decode mutation race):
      1. Records `prefill_done_ev` on the active compute stream.
      2. Dedicated `copy_stream` waits on `prefill_done_ev`, performs an ultra-fast GPU-to-GPU
         staging clone of `[0:prefix_len]` KV + DeltaNet conv/recurrent states, and records
         `gpu_clone_done_ev`.
      3. Active compute stream issues GPU-side `wait_event(gpu_clone_done_ev)` (ZERO CPU stall,
         ZERO wait for PCIe D2H or SHA-256!) so decode token 0 starts IMMEDIATELY without
         corrupting the snapshot.
      4. `copy_stream` issues `non_blocking=True` DMA copies from GPU staging into pinned CPU
         memory and records `d2h_done_ev`.
      5. Background worker thread waits on `d2h_done_ev.synchronize()`, computes SHA-256 digest,
         releases GPU staging references, and commits into bounded LRU cache.
    """

    def __init__(
        self,
        *,
        model_fingerprint: str = "helix/qwen4-bucketed-prefill-v1",
        max_entries: int = 32,
        max_host_bytes: int = 512 * 1024 * 1024,
        background_commit_delay_s: float = 0.0,
    ) -> None:
        if int(max_entries) < 1:
            raise BucketedPrefillError(f"max_entries must be >= 1, got {max_entries!r}")
        if int(max_host_bytes) < 1024:
            raise BucketedPrefillError(f"max_host_bytes must be >= 1024, got {max_host_bytes!r}")
        self.model_fingerprint = str(model_fingerprint)
        self.max_entries = int(max_entries)
        self.max_host_bytes = int(max_host_bytes)
        self._background_commit_delay_s = max(0.0, float(background_commit_delay_s))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._records: OrderedDict[str, AsyncPrefixSnapshotRecord] = OrderedDict()
        self._current_bytes: int = 0
        self._inflight: int = 0
        self._enqueued_count: int = 0
        self._committed_count: int = 0
        self._failed_count: int = 0
        self._evictions: int = 0
        self._tamper_rejections: int = 0
        self._cuda_stream_copies: int = 0

        self._copy_streams: dict[int, Any] = {}
        self._queue: queue.Queue[Any] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._closed: bool = False

    def _get_copy_stream(self, device: Any) -> Any:
        torch = _get_torch()
        idx = int(device.index if device.index is not None else torch.cuda.current_device())
        stream = self._copy_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._copy_streams[idx] = stream
        return stream

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="helix-async-prefix-snap",
            daemon=True,
        )
        self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            (
                ticket,
                prefix_tuple,
                kv_k_cpu,
                kv_v_cpu,
                dn_conv_cpu,
                dn_rec_cpu,
                gpu_keepalive,
                d2h_event,
                enqueue_t0,
                on_commit_cb,
            ) = item
            try:
                if d2h_event is not None:
                    d2h_event.synchronize()
                if self._background_commit_delay_s > 0.0:
                    time.sleep(self._background_commit_delay_s)

                rec = AsyncPrefixSnapshotRecord(
                    prefix_key=ticket.prefix_key,
                    prefix_token_ids=prefix_tuple,
                    prefix_len=len(prefix_tuple),
                    model_fingerprint=self.model_fingerprint,
                    kv_k_cpu=kv_k_cpu,
                    kv_v_cpu=kv_v_cpu,
                    deltanet_conv_cpu=dn_conv_cpu,
                    deltanet_recurrent_cpu=dn_rec_cpu,
                    enqueue_ms=ticket.enqueue_ms,
                    d2h_commit_ms=round((time.perf_counter() - enqueue_t0) * 1000.0, 4),
                    used_cuda_copy_stream=ticket.used_cuda_copy_stream,
                    used_non_blocking_dma=ticket.used_non_blocking_dma,
                )
                rec.state_sha256 = rec.compute_sha256()
                self._commit_record(rec)
                if callable(on_commit_cb):
                    on_commit_cb(rec)
                ticket._record_box.append(rec)
            except BaseException as exc:  # noqa: BLE001
                ticket._error_box.append(exc)
                with self._cond:
                    self._failed_count += 1
            finally:
                # Release GPU staging references only AFTER d2h_event.synchronize()!
                del gpu_keepalive, d2h_event
                ticket.done_event.set()
                with self._cond:
                    self._inflight = max(0, self._inflight - 1)
                    if self._inflight == 0:
                        self._cond.notify_all()
                self._queue.task_done()

    def _commit_record(self, rec: AsyncPrefixSnapshotRecord) -> None:
        with self._cond:
            if rec.prefix_key in self._records:
                old = self._records.pop(rec.prefix_key)
                self._current_bytes -= old.nbytes
            while self._records and (
                len(self._records) >= self.max_entries
                or (self._current_bytes + rec.nbytes > self.max_host_bytes)
            ):
                _, evicted = self._records.popitem(last=False)
                self._current_bytes -= evicted.nbytes
                self._evictions += 1
            self._records[rec.prefix_key] = rec
            self._current_bytes += rec.nbytes
            self._committed_count += 1

    def enqueue_snapshot(
        self,
        state: HybridPrefillStaticState,
        prefix_token_ids: Sequence[int],
        *,
        prefix_len: int | None = None,
        on_commit_callback: Callable[[AsyncPrefixSnapshotRecord], None] | None = None,
    ) -> SnapshotTicket:
        """Clone prefix state asynchronously on a dedicated CUDA copy stream (`non_blocking=True`).

        Returns a `SnapshotTicket` IMMEDIATELY so decode token 0 starts with ZERO stall!
        """
        torch = _get_torch()
        if self._closed:
            raise RuntimeError("AsyncPrefixSnapshotManager has been shut down")

        prefix_tuple = tuple(int(t) for t in prefix_token_ids)
        p_len = int(len(prefix_tuple) if prefix_len is None else prefix_len)
        if p_len != len(prefix_tuple):
            raise BucketedPrefillError(f"prefix_len ({p_len}) != len(prefix_token_ids) ({len(prefix_tuple)})")
        if p_len < 0 or p_len > state.config.max_seq_len:
            raise BucketedPrefillError(f"prefix_len ({p_len}) out of bounds [0, {state.config.max_seq_len}]")

        t0 = time.perf_counter()
        pkey = compute_prefix_snapshot_key(self.model_fingerprint, prefix_tuple)

        kv_k_view = state.kv_k_cache[:, :, :, :p_len, :]
        kv_v_view = state.kv_v_cache[:, :, :, :p_len, :]
        dn_conv_view = state.deltanet_conv_state
        dn_rec_view = state.deltanet_recurrent_state

        is_cuda = bool(dn_rec_view.is_cuda and torch.cuda.is_available())
        gpu_keepalive: tuple[Any, ...] = ()
        d2h_event: Any = None
        used_cuda_stream = False
        used_non_blocking = False

        if is_cuda:
            dev = dn_rec_view.device
            compute_stream = torch.cuda.current_stream(device=dev)
            copy_stream = self._get_copy_stream(dev)

            # Stage 1: Order GPU staging clone strictly after prefill on compute_stream
            prefill_done_ev = torch.cuda.Event()
            prefill_done_ev.record(compute_stream)

            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(prefill_done_ev)
                kv_k_gpu = kv_k_view.detach().clone()
                kv_v_gpu = kv_v_view.detach().clone()
                dn_conv_gpu = dn_conv_view.detach().clone()
                dn_rec_gpu = dn_rec_view.detach().clone()

                # Compute stream waits ONLY on the fast ~30 us GDDR7 clone (NEVER on PCIe D2H!)
                gpu_clone_done_ev = torch.cuda.Event()
                gpu_clone_done_ev.record(copy_stream)
                compute_stream.wait_event(gpu_clone_done_ev)

                # Stage 2: True async pinned DMA D2H transfer on dedicated copy_stream!
                kv_k_cpu = torch.empty(kv_k_gpu.shape, dtype=kv_k_gpu.dtype, pin_memory=True)
                kv_v_cpu = torch.empty(kv_v_gpu.shape, dtype=kv_v_gpu.dtype, pin_memory=True)
                dn_conv_cpu = torch.empty(dn_conv_gpu.shape, dtype=dn_conv_gpu.dtype, pin_memory=True)
                dn_rec_cpu = torch.empty(dn_rec_gpu.shape, dtype=dn_rec_gpu.dtype, pin_memory=True)

                kv_k_cpu.copy_(kv_k_gpu, non_blocking=True)
                kv_v_cpu.copy_(kv_v_gpu, non_blocking=True)
                dn_conv_cpu.copy_(dn_conv_gpu, non_blocking=True)
                dn_rec_cpu.copy_(dn_rec_gpu, non_blocking=True)

                d2h_event = torch.cuda.Event()
                d2h_event.record(copy_stream)

            gpu_keepalive = (kv_k_gpu, kv_v_gpu, dn_conv_gpu, dn_rec_gpu)
            used_cuda_stream = True
            used_non_blocking = True
        else:
            # CPU path: fast race-free clone, offload SHA-256 + commit to background worker
            kv_k_cpu = kv_k_view.detach().clone()
            kv_v_cpu = kv_v_view.detach().clone()
            dn_conv_cpu = dn_conv_view.detach().clone()
            dn_rec_cpu = dn_rec_view.detach().clone()

        enqueue_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        ticket = SnapshotTicket(
            prefix_key=pkey,
            prefix_len=p_len,
            enqueue_ms=enqueue_ms,
            used_cuda_copy_stream=used_cuda_stream,
            used_non_blocking_dma=used_non_blocking,
            done_event=threading.Event(),
        )

        with self._cond:
            self._ensure_worker_locked()
            self._inflight += 1
            self._enqueued_count += 1
            if used_cuda_stream:
                self._cuda_stream_copies += 1
            self._queue.put(
                (
                    ticket,
                    prefix_tuple,
                    kv_k_cpu,
                    kv_v_cpu,
                    dn_conv_cpu,
                    dn_rec_cpu,
                    gpu_keepalive,
                    d2h_event,
                    t0,
                    on_commit_callback,
                )
            )
        return ticket

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until all queued async snapshots have completed D2H + SHA-256 commit."""
        deadline = time.perf_counter() + max(0.0, float(timeout))
        with self._cond:
            while self._inflight > 0:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def get_snapshot(
        self,
        prefix_token_ids: Sequence[int],
        *,
        flush_pending: bool = True,
        verify: bool = True,
        raise_on_tamper: bool = False,
    ) -> AsyncPrefixSnapshotRecord | None:
        if flush_pending:
            self.flush()
        pkey = compute_prefix_snapshot_key(self.model_fingerprint, prefix_token_ids)
        with self._cond:
            rec = self._records.get(pkey)
            if rec is None:
                return None
            self._records.move_to_end(pkey)
        if verify:
            ok, reason = rec.verify_integrity(self.model_fingerprint)
            if not ok:
                with self._cond:
                    self._tamper_rejections += 1
                if raise_on_tamper:
                    raise PrefillSnapshotIntegrityError(f"Prefix snapshot tamper detected: {reason}")
                return None
        return rec

    def match_longest_prefix(
        self,
        token_ids: Sequence[int],
        *,
        min_delta_tokens: int = 1,
        flush_pending: bool = True,
    ) -> tuple[int, AsyncPrefixSnapshotRecord | None]:
        """Find longest verified cached prefix strictly shorter by at least `min_delta_tokens`."""
        if flush_pending:
            self.flush()
        toks = tuple(int(t) for t in token_ids)
        max_p = len(toks) - max(0, int(min_delta_tokens))
        if max_p <= 0:
            return 0, None

        with self._cond:
            candidates = [
                rec
                for rec in self._records.values()
                if 0 < rec.prefix_len <= max_p and toks[: rec.prefix_len] == rec.prefix_token_ids
            ]
        if not candidates:
            return 0, None
        candidates.sort(key=lambda r: r.prefix_len, reverse=True)
        for cand in candidates:
            ok, _ = cand.verify_integrity(self.model_fingerprint)
            if ok:
                with self._cond:
                    if cand.prefix_key in self._records:
                        self._records.move_to_end(cand.prefix_key)
                return cand.prefix_len, cand
            with self._cond:
                self._tamper_rejections += 1
        return 0, None

    def restore_into_state(
        self,
        record: AsyncPrefixSnapshotRecord,
        state: HybridPrefillStaticState,
        *,
        non_blocking: bool = True,
    ) -> dict[str, Any]:
        """Restore a verified prefix snapshot strictly IN-PLACE into `state` (`data_ptr()` invariant!)."""
        ok, reason = record.verify_integrity(self.model_fingerprint)
        if not ok:
            with self._cond:
                self._tamper_rejections += 1
            raise PrefillSnapshotIntegrityError(f"Refusing to restore invalid prefix snapshot: {reason}")
        if record.prefix_len > state.config.max_seq_len:
            raise PrefillCapacityError(
                f"Snapshot prefix_len ({record.prefix_len}) > state.max_seq_len ({state.config.max_seq_len})"
            )

        t0 = time.perf_counter()
        state.reset_state()
        p_len = record.prefix_len
        if p_len > 0 and state.kv_k_cache.numel() > 0:
            state.kv_k_cache[:, :, :, :p_len, :].copy_(record.kv_k_cpu, non_blocking=non_blocking)
            state.kv_v_cache[:, :, :, :p_len, :].copy_(record.kv_v_cpu, non_blocking=non_blocking)
        state.deltanet_conv_state.copy_(record.deltanet_conv_cpu, non_blocking=non_blocking)
        state.deltanet_recurrent_state.copy_(record.deltanet_recurrent_cpu, non_blocking=non_blocking)
        state.past_len.fill_(p_len)
        return {
            "restored_prefix_len": p_len,
            "prefix_key": record.prefix_key,
            "restore_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def shutdown(self, timeout: float = 5.0) -> None:
        self.flush(timeout=timeout)
        with self._cond:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
        if worker is not None and worker.is_alive():
            self._queue.put(None)
            worker.join(timeout=max(0.1, float(timeout)))

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "model_fingerprint": self.model_fingerprint,
                "resident_snapshots": len(self._records),
                "current_host_bytes": self._current_bytes,
                "max_host_bytes": self.max_host_bytes,
                "inflight": self._inflight,
                "enqueued_count": self._enqueued_count,
                "committed_count": self._committed_count,
                "failed_count": self._failed_count,
                "evictions": self._evictions,
                "tamper_rejections": self._tamper_rejections,
                "cuda_stream_copies": self._cuda_stream_copies,
            }


# =============================================================================
# Section 6: Unified `BlackwellBucketedPrefillGraphEngine`
# =============================================================================


@dataclass
class BucketedPrefillResult:
    """End-to-end result combining Wave 38D Koopman bypass + static `CUDAGraph` buckets + async snapshot."""

    last_logits: Any
    next_token_id: Any
    all_logits: Any | None
    total_prompt_tokens: int
    prefix_tokens_skipped: int
    koopman_tokens_skipped: int
    koopman_flop_skip_ratio: float
    delta_tokens_prefilled: int
    chunk_plan: tuple[PrefillChunkPlan, ...]
    num_graph_replays: int
    total_padded_tokens: int
    past_len_after: int
    elapsed_ms: float
    prefill_tok_s: float
    backend: str
    pointer_invariants_ok: bool
    thermal_status: dict[str, Any]
    snapshot_ticket: SnapshotTicket | None = None
    koopman_bypass_ms: float = 0.0
    prefix_source: str = "cold"  # "cold" | "koopman_books" | "async_snapshot"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "prefix_tokens_skipped": self.prefix_tokens_skipped,
            "koopman_tokens_skipped": self.koopman_tokens_skipped,
            "koopman_flop_skip_ratio": self.koopman_flop_skip_ratio,
            "delta_tokens_prefilled": self.delta_tokens_prefilled,
            "chunk_plan": [c.to_dict() for c in self.chunk_plan],
            "num_graph_replays": self.num_graph_replays,
            "total_padded_tokens": self.total_padded_tokens,
            "past_len_after": self.past_len_after,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "prefill_tok_s": round(self.prefill_tok_s, 1),
            "backend": self.backend,
            "pointer_invariants_ok": self.pointer_invariants_ok,
            "prefix_source": self.prefix_source,
            "koopman_bypass_ms": round(self.koopman_bypass_ms, 4),
            "snapshot_enqueued": self.snapshot_ticket is not None,
            "snapshot_enqueue_ms": self.snapshot_ticket.enqueue_ms if self.snapshot_ticket is not None else 0.0,
        }


class BlackwellBucketedPrefillGraphEngine:
    """Unified Wave 39C Static-Bucket `CUDAGraph` Prefill + Koopman Bypass + Async Snapshot Engine.

    Execution order on every `prefill(...)` request:
      1. **Wave 38D Koopman Book Prefix Bypass FIRST**: checks `BlackwellKoopmanChunkPrefillEngine`
         for cached book/prefix operators `(A_book, B_book)`, skipping `100%` of cached book
         prefill FLOPs and injecting exact composed DeltaNet recurrent states in-place.
      2. **Async Prefix Snapshot Match**: if no explicit books were passed (or for boundary KV +
         Conv1D restoration), restores longest verified checkpoint in-place (`data_ptr()` invariant!).
      3. **Static-Bucketed `CUDAGraph` Tail Prefill**: executes ONLY the uncached user-tail delta
         across static `CUDAGraph`-captured buckets `(256, 64, 16)` (RTX 5090) or `(128, 64, 16)`
         (DGX Spark, `<= 75 C`) with exact zero-leakage masking.
      4. **Zero-Stall Async Prefix Snapshot**: enqueues checkpoint clone on dedicated CUDA copy
         stream (`non_blocking=True`) so decode token 0 starts IMMEDIATELY.
    """

    def __init__(
        self,
        bucket_pool: PrefillGraphBucketPool,
        *,
        koopman_engine: Any | None = None,
        snapshot_manager: AsyncPrefixSnapshotManager | None = None,
        model: HybridQwen4PrefillModel | None = None,
    ) -> None:
        self.bucket_pool = bucket_pool
        self.config = bucket_pool.config
        self.profile = bucket_pool.profile
        self.model = model

        if koopman_engine is not None:
            self.koopman_engine = koopman_engine
        else:
            km = _get_koopman_module()
            km_prof = (
                km.SPARK_GB10_KOOPMAN_PROFILE
                if self.profile.arch == "sm_121a"
                else km.RTX5090_KOOPMAN_PROFILE
            )
            self.koopman_engine = km.BlackwellKoopmanChunkPrefillEngine(
                model_fingerprint=self.config.model_fingerprint,
                profile=km_prof,
                chunk_size=self.config.deltanet_chunk_size,
                deltanet_layer_indices=self.config.deltanet_layer_indices,
            )

        self.snapshot_manager = (
            snapshot_manager
            if snapshot_manager is not None
            else AsyncPrefixSnapshotManager(model_fingerprint=self.config.model_fingerprint)
        )
        # Map global layer_idx -> slot in state.deltanet_recurrent_state
        self._dn_layer_to_slot: dict[int, int] = {
            l_idx: slot for slot, l_idx in enumerate(self.config.deltanet_layer_indices)
        }
        # Optional boundary metadata cache for compiled hybrid books
        self._book_boundary_records: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_hybrid_model(
        cls,
        model: HybridQwen4PrefillModel,
        *,
        profile: PrefillSiliconProfile | None = None,
        koopman_engine: Any | None = None,
        snapshot_manager: AsyncPrefixSnapshotManager | None = None,
    ) -> "BlackwellBucketedPrefillGraphEngine":
        pool = PrefillGraphBucketPool.from_hybrid_model(model, profile=profile)
        return cls(
            pool,
            koopman_engine=koopman_engine,
            snapshot_manager=snapshot_manager,
            model=model,
        )

    @classmethod
    def from_step_fn(
        cls,
        config: BucketedPrefillConfig,
        step_fn: Callable[[HybridPrefillStaticState, PrefillBucketBuffers], None],
        *,
        state: HybridPrefillStaticState | None = None,
        profile: PrefillSiliconProfile | None = None,
        koopman_engine: Any | None = None,
        snapshot_manager: AsyncPrefixSnapshotManager | None = None,
    ) -> "BlackwellBucketedPrefillGraphEngine":
        pool = PrefillGraphBucketPool.from_step_fn(config, step_fn, state=state, profile=profile)
        return cls(pool, koopman_engine=koopman_engine, snapshot_manager=snapshot_manager)

    @staticmethod
    def describe_runtime_contract() -> dict[str, Any]:
        """Versioned integration contract for `@speed-wiring` / `qwen4_e8_native_runtime.py`."""
        return {
            "contract_version": VERSION,
            "engine_class": "BlackwellBucketedPrefillGraphEngine",
            "pool_class": "PrefillGraphBucketPool",
            "snapshot_manager_class": "AsyncPrefixSnapshotManager",
            "profiles": {
                "sm_120a": RTX5090_PREFILL_PROFILE.to_dict(),
                "sm_121a": SPARK_GB10_PREFILL_PROFILE.to_dict(),
            },
            "step_fn_signature": "step_fn(state: HybridPrefillStaticState, bucket_io: PrefillBucketBuffers) -> None",
            "lifecycle": (
                "capture(warmup_steps=3)",
                "register_hybrid_book_prefix(book_id, token_ids)",
                "prefill(token_ids, books=..., async_snapshot=True)",
                "assert_pointer_invariants()",
                "export_decode_state_views()",
                "shutdown()",
            ),
            "invariants": (
                "zero pad-token leakage into DeltaNet S_t, Conv1D state, and Full-Attn KV cache",
                "strict data_ptr() invariance across all buckets and replays",
                "Wave 38D Koopman cached book operators bypass 100% of cached book prefill FLOPs",
                "dedicated CUDA copy stream non_blocking=True snapshot never stalls decode token 0",
            ),
        }

    def capture(self, *, warmup_steps: int = 3) -> dict[str, Any]:
        return self.bucket_pool.capture(warmup_steps=warmup_steps)

    def assert_pointer_invariants(self) -> dict[str, Any]:
        return self.bucket_pool.assert_pointer_invariants()

    def reset_state(self) -> None:
        self.bucket_pool.reset_state()

    def export_decode_state_views(self) -> dict[str, Any]:
        """Return zero-copy views of live KV + DeltaNet + Conv1D + last logits for decode."""
        return self.bucket_pool.state.export_to_decode_views()

    def register_hybrid_book_prefix(
        self,
        book_id: str,
        book_token_ids: Sequence[int],
        *,
        persist_to_disk: bool = False,
        temp_c: float | None = None,
    ) -> dict[str, Any]:
        """Compile & cache a hybrid Library book into Wave 38D Koopman engine + boundary snapshot."""
        if self.model is None:
            raise RuntimeError("register_hybrid_book_prefix requires an attached HybridQwen4PrefillModel")
        km = _get_koopman_module()
        extracted = self.model.extract_deltanet_projections_for_book(book_token_ids)
        tok_tuple = tuple(int(t) for t in book_token_ids)

        compiled_layers = 0
        for l_idx, proj in extracted["per_layer_deltanet"].items():
            bspec = km.BookSpec(
                book_id=book_id,
                token_ids=tok_tuple,
                k=proj["k"],
                v=proj["v"],
                g=proj["g"],
                beta=proj["beta"],
                persist_to_disk=persist_to_disk,
            )
            self.koopman_engine.compile_book_operator(bspec, layer_idx=l_idx, temp_c=temp_c)
            compiled_layers += 1

        # Store lightweight boundary Conv1D & Full-Attn KV tensors on CPU for instant restore
        self._book_boundary_records[book_id] = {
            "book_id": book_id,
            "token_ids": tok_tuple,
            "num_tokens": len(tok_tuple),
            "kv_k_cpu": extracted["kv_k_cache"].detach().to("cpu").clone(),
            "kv_v_cpu": extracted["kv_v_cache"].detach().to("cpu").clone(),
            "conv_state_cpu": extracted["deltanet_conv_state"].detach().to("cpu").clone(),
        }
        return {
            "book_id": book_id,
            "num_tokens": len(tok_tuple),
            "compiled_deltanet_layers": compiled_layers,
        }

    def _inject_deltanet_states_inplace(self, layer_states: Mapping[int, Any], *, src_layout: str = "kv") -> None:
        """Copy Koopman-composed DeltaNet recurrent states strictly IN-PLACE (`data_ptr()` preserved!)."""
        km = _get_koopman_module()
        state = self.bucket_pool.state
        dst_layout = self.config.deltanet_state_layout
        for l_idx, s_tensor in layer_states.items():
            if l_idx not in self._dn_layer_to_slot or s_tensor is None:
                continue
            slot = self._dn_layer_to_slot[l_idx]
            s_conv = km.convert_deltanet_state_layout(s_tensor, src_layout, dst_layout)
            if s_conv.ndim == 3:
                s_conv = s_conv.unsqueeze(0)
            state.deltanet_recurrent_state[slot].copy_(
                s_conv.to(device=state.deltanet_recurrent_state.device, dtype=state.deltanet_recurrent_state.dtype),
                non_blocking=True,
            )

    def prefill(
        self,
        token_ids: Sequence[int] | Any,
        *,
        books: Sequence[Any] | Mapping[int, Sequence[Any]] | None = None,
        book_ids: Sequence[str] | None = None,
        boundary_conv_states: Any | None = None,
        boundary_kv: tuple[Any, Any] | None = None,
        boundary_past_len: int | None = None,
        policy: str = "min_replays",
        return_all_logits: bool = True,
        async_snapshot: bool = True,
        use_snapshot_prefix_cache: bool = True,
        temp_c: float | None = None,
        pad_fill_token_id: int = 0,
        verify_ptrs: bool = True,
        sync_cuda_for_timing: bool = False,
    ) -> BucketedPrefillResult:
        """Execute full Wave 39C prefill: Koopman book bypass -> static `CUDAGraph` delta -> async snapshot."""
        torch = _get_torch()
        km = _get_koopman_module()
        t_start = time.perf_counter()

        # Fail-closed thermal guard BEFORE touching state or caches
        thermal = self.profile.thermal_state(temp_c)
        if not thermal["prefill_allowed"]:
            raise PrefillThermalGuardError(
                f"{self.profile.name} temperature {thermal['temp_c']} C exceeds fail-closed "
                f"thermal cap {self.profile.thermal_cap_c} C"
            )

        if isinstance(token_ids, torch.Tensor):
            tail_list = [int(x) for x in token_ids.reshape(-1).tolist()]
        else:
            tail_list = [int(x) for x in token_ids]

        state = self.bucket_pool.state
        koopman_tokens_skipped = 0
        koopman_tokens_total = 0
        koopman_flop_skip_ratio = 0.0
        koopman_bypass_ms = 0.0
        prefix_tokens_skipped = 0
        prefix_source = "cold"
        full_prompt_tokens: list[int] = list(tail_list)
        delta_tokens: list[int] = list(tail_list)

        # Stage 1A: Check Wave 38D Koopman Book Prefix Bypass FIRST!
        if book_ids is not None and books is None:
            # Resolve registered hybrid books into per-layer BookSpecs (no tensors needed on cache hit!)
            per_layer_books: dict[int, list[Any]] = {l_idx: [] for l_idx in self.config.deltanet_layer_indices}
            prefix_tok_acc: list[int] = []
            last_boundary: dict[str, Any] | None = None
            for bid in book_ids:
                if bid not in self._book_boundary_records:
                    raise BucketedPrefillError(f"Unknown registered book_id {bid!r}")
                brec = self._book_boundary_records[bid]
                prefix_tok_acc.extend(brec["token_ids"])
                last_boundary = brec
                for l_idx in self.config.deltanet_layer_indices:
                    per_layer_books[l_idx].append(km.BookSpec(book_id=bid, token_ids=brec["token_ids"]))
            books = per_layer_books
            if len(book_ids) == 1 and last_boundary is not None:
                if boundary_conv_states is None:
                    boundary_conv_states = last_boundary["conv_state_cpu"]
                if boundary_kv is None:
                    boundary_kv = (last_boundary["kv_k_cpu"], last_boundary["kv_v_cpu"])
                if boundary_past_len is None:
                    boundary_past_len = int(last_boundary["num_tokens"])
            full_prompt_tokens = prefix_tok_acc + tail_list

        if books is not None:
            t_km0 = time.perf_counter()
            state.reset_state()
            if isinstance(books, Mapping):
                per_layer_map = books
            else:
                book_seq = list(books)
                per_layer_map = {l_idx: book_seq for l_idx in self.config.deltanet_layer_indices}

            ml_res = self.koopman_engine.compose_multi_layer_library(
                per_layer_map,
                state_layout="kv",
                temp_c=temp_c,
            )
            self._inject_deltanet_states_inplace(ml_res.layer_states, src_layout="kv")
            n_dn_used = max(1, len(ml_res.layer_results))
            # Tokens per sequence (divide aggregated across layers by layer count)
            first_lr = next(iter(ml_res.layer_results.values())) if ml_res.layer_results else None
            koopman_tokens_total = int(first_lr.tokens_total) if first_lr is not None else 0
            koopman_tokens_skipped = int(first_lr.tokens_skipped) if first_lr is not None else 0
            koopman_flop_skip_ratio = float(ml_res.flop_skip_ratio)
            prefix_tokens_skipped = koopman_tokens_skipped
            prefix_source = "koopman_books"

            # Restore boundary Conv1D + Full-Attention KV strictly in-place if supplied
            if boundary_conv_states is not None:
                state.deltanet_conv_state.copy_(
                    boundary_conv_states.to(device=state.deltanet_conv_state.device, dtype=state.deltanet_conv_state.dtype),
                    non_blocking=True,
                )
            p_len_eff = int(boundary_past_len) if boundary_past_len is not None else koopman_tokens_total
            if boundary_kv is not None:
                bk, bv = boundary_kv
                kv_t = int(bk.shape[3]) if bk.ndim >= 4 else 0
                if kv_t > self.config.max_seq_len:
                    raise PrefillCapacityError(f"boundary_kv seq len {kv_t} > max_seq_len {self.config.max_seq_len}")
                if kv_t > 0 and state.kv_k_cache.numel() > 0:
                    state.kv_k_cache[:, :, :, :kv_t, :].copy_(
                        bk.to(device=state.kv_k_cache.device, dtype=state.kv_k_cache.dtype), non_blocking=True
                    )
                    state.kv_v_cache[:, :, :, :kv_t, :].copy_(
                        bv.to(device=state.kv_v_cache.device, dtype=state.kv_v_cache.dtype), non_blocking=True
                    )
                p_len_eff = kv_t
            state.past_len.fill_(p_len_eff)
            koopman_bypass_ms = (time.perf_counter() - t_km0) * 1000.0
            if book_ids is None:
                # Reconstruct full prompt token length from books + tail
                if first_lr is not None and per_layer_map:
                    first_books = next(iter(per_layer_map.values()))
                    b_toks = [int(t) for b in first_books for t in b.token_ids]
                    full_prompt_tokens = b_toks + tail_list
        else:
            # Stage 1B: Check verified AsyncPrefixSnapshotManager for longest matched prefix
            matched_len = 0
            matched_rec: AsyncPrefixSnapshotRecord | None = None
            if use_snapshot_prefix_cache and len(tail_list) >= 2:
                matched_len, matched_rec = self.snapshot_manager.match_longest_prefix(
                    tail_list, min_delta_tokens=1, flush_pending=True
                )
            if matched_rec is not None and matched_len > 0:
                self.snapshot_manager.restore_into_state(matched_rec, state, non_blocking=True)
                prefix_tokens_skipped = matched_len
                delta_tokens = tail_list[matched_len:]
                prefix_source = "async_snapshot"
            else:
                state.reset_state()

        # Stage 2: Execute ONLY the uncached user-tail delta via static `CUDAGraph` buckets!
        exec_res = self.bucket_pool.prefill_tokens(
            delta_tokens,
            policy=policy,
            return_all_logits=return_all_logits,
            temp_c=temp_c,
            pad_fill_token_id=pad_fill_token_id,
            verify_ptrs=verify_ptrs,
            sync_cuda_for_timing=sync_cuda_for_timing,
        )

        # Stage 3: Enqueue zero-stall async prefix snapshot on dedicated CUDA copy stream!
        ticket: SnapshotTicket | None = None
        if async_snapshot and len(full_prompt_tokens) > 0 and exec_res.past_len_after == len(full_prompt_tokens):
            ticket = self.snapshot_manager.enqueue_snapshot(
                state,
                full_prompt_tokens,
                prefix_len=exec_res.past_len_after,
            )

        total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        total_toks = len(full_prompt_tokens)
        eff_tok_s = float(total_toks) / max(1e-6, total_elapsed_ms / 1000.0) if total_toks > 0 else 0.0

        return BucketedPrefillResult(
            last_logits=exec_res.last_logits,
            next_token_id=exec_res.next_token_id,
            all_logits=exec_res.all_logits,
            total_prompt_tokens=total_toks,
            prefix_tokens_skipped=prefix_tokens_skipped,
            koopman_tokens_skipped=koopman_tokens_skipped,
            koopman_flop_skip_ratio=koopman_flop_skip_ratio,
            delta_tokens_prefilled=exec_res.tokens_prefilled,
            chunk_plan=exec_res.chunk_plan,
            num_graph_replays=exec_res.num_graph_replays,
            total_padded_tokens=exec_res.total_padded_tokens,
            past_len_after=exec_res.past_len_after,
            elapsed_ms=total_elapsed_ms,
            prefill_tok_s=eff_tok_s,
            backend=exec_res.backend,
            pointer_invariants_ok=exec_res.pointer_invariants_ok,
            thermal_status=exec_res.thermal_status,
            snapshot_ticket=ticket,
            koopman_bypass_ms=koopman_bypass_ms,
            prefix_source=prefix_source,
        )

    def shutdown(self, timeout: float = 5.0) -> None:
        self.snapshot_manager.shutdown(timeout=timeout)

    def telemetry(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "profile": self.profile.to_dict(),
            "bucket_pool": self.bucket_pool.telemetry(),
            "koopman_cache": self.koopman_engine.cache.stats(),
            "async_snapshots": self.snapshot_manager.stats(),
            "registered_hybrid_books": sorted(self._book_boundary_records.keys()),
        }


# =============================================================================
# Section 7: Live RTX 5090 / CPU Parity & TTFT Benchmark Harness (< 12 MB VRAM!)
# =============================================================================


def benchmark_bucketed_prefill_graph(
    *,
    device: str = "auto",
    parity_lengths: Sequence[int] = (7, 16, 23, 39, 64, 137, 256, 300),
    speed_lengths: Sequence[int] = (23, 39, 256, 512),
    num_layers: int = 8,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    vocab_size: int = 128,
    max_seq_len: int = 512,
    timing_iters: int = 20,
    warmup_iters: int = 5,
    seed: int = 2026,
) -> dict[str, Any]:
    """Falsifiable parity + zero-pad-leakage + TTFT speedup benchmark (`< 12 MB` VRAM on RTX 5090!).

    Verifies across ALL unaligned lengths `T in parity_lengths`:
      - `max_logits_abs_err <= 1e-4` vs exact unpadded eager reference
      - `max_deltanet_state_abs_err <= 1e-4`
      - `max_conv_state_abs_err <= 1e-4`
      - `max_kv_cache_abs_err <= 1e-4`
      - `max_pad_slot_leakage == 0.0` (slots `[T .. max_seq_len - 1]` identically zero!)
      - Strict `data_ptr()` invariance via `assert_pointer_invariants()`
    Measures BOTH exact eager vectorized TTFT (same kernels, NO `CUDAGraph`) AND eager
    sequential TTFT vs static-bucketed `CUDAGraph` TTFT on `speed_lengths` (`T=23/39/256/512`).
    """
    torch = _get_torch()
    if device == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev_str = str(device)
    is_cuda = dev_str.startswith("cuda") and torch.cuda.is_available()
    profile = select_prefill_silicon_profile(None if is_cuda else "sm_120a")

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_alloc_bytes = int(torch.cuda.memory_allocated())
    else:
        base_alloc_bytes = 0

    cfg = BucketedPrefillConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        deltanet_h_k=2,
        deltanet_h_v=4,
        deltanet_d_k=8,
        deltanet_d_v=8,
        attn_num_heads=2,
        attn_num_kv_heads=1,
        attn_head_dim=8,
        max_seq_len=max(int(max_seq_len), max(max(parity_lengths), max(speed_lengths))),
        buckets=profile.buckets,
        dtype="float32",
        device=dev_str,
        compile_mode="cuda_graph" if is_cuda else "static_inplace",
    )
    model = HybridQwen4PrefillModel(cfg, seed=seed)
    engine = BlackwellBucketedPrefillGraphEngine.from_hybrid_model(model, profile=profile)
    capture_info = engine.capture(warmup_steps=3)

    # Reuse the single capture stream on CUDA so PyTorch shares 1 cuBLAS workspace (< 12 MB VRAM!)
    stream_ctx = (
        torch.cuda.stream(engine.bucket_pool.capture_stream)
        if (is_cuda and engine.bucket_pool.capture_stream is not None)
        else contextlib.nullcontext()
    )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 99)

    parity_rows: list[dict[str, Any]] = []
    worst_logits_err = 0.0
    worst_dn_err = 0.0
    worst_conv_err = 0.0
    worst_kv_err = 0.0
    worst_pad_leak = 0.0

    with torch.no_grad(), stream_ctx:
        for t_len in parity_lengths:
            toks = torch.randint(1, vocab_size, (int(t_len),), generator=gen, dtype=torch.int64).tolist()
            # Run exact unpadded eager oracle
            ref = model.eager_prefill_reference(toks, sequential_deltanet=True)
            # Run static-bucketed CUDAGraph engine with adversarial non-zero pad poison token=vocab_size-1!
            res = engine.prefill(
                toks,
                return_all_logits=True,
                async_snapshot=False,
                use_snapshot_prefix_cache=False,
                pad_fill_token_id=vocab_size - 1,
                verify_ptrs=True,
            )
            if is_cuda:
                torch.cuda.synchronize()

            st = engine.bucket_pool.state
            logits_err = float((res.all_logits - ref["logits"]).abs().max().item())
            last_err = float((res.last_logits - ref["last_logits"]).abs().max().item())
            dn_err = float((st.deltanet_recurrent_state - ref["deltanet_recurrent_state"]).abs().max().item())
            conv_err = float((st.deltanet_conv_state - ref["deltanet_conv_state"]).abs().max().item())
            kv_k_err = float((st.kv_k_cache[:, :, :, :t_len, :] - ref["kv_k_cache"]).abs().max().item())
            kv_v_err = float((st.kv_v_cache[:, :, :, :t_len, :] - ref["kv_v_cache"]).abs().max().item())
            kv_err = max(kv_k_err, kv_v_err)

            # Check ZERO leakage into unwritten KV slots [t_len .. max_seq_len - 1]
            if t_len < cfg.max_seq_len and st.kv_k_cache.numel() > 0:
                tail_k = float(st.kv_k_cache[:, :, :, t_len : cfg.max_seq_len, :].abs().max().item())
                tail_v = float(st.kv_v_cache[:, :, :, t_len : cfg.max_seq_len, :].abs().max().item())
                pad_leak = max(tail_k, tail_v)
            else:
                pad_leak = 0.0

            worst_logits_err = max(worst_logits_err, logits_err, last_err)
            worst_dn_err = max(worst_dn_err, dn_err)
            worst_conv_err = max(worst_conv_err, conv_err)
            worst_kv_err = max(worst_kv_err, kv_err)
            worst_pad_leak = max(worst_pad_leak, pad_leak)

            parity_rows.append(
                {
                    "T": int(t_len),
                    "buckets_used": [c.bucket_size for c in res.chunk_plan],
                    "num_replays": res.num_graph_replays,
                    "logits_max_abs_err": logits_err,
                    "last_logits_max_abs_err": last_err,
                    "deltanet_state_max_abs_err": dn_err,
                    "conv1d_state_max_abs_err": conv_err,
                    "kv_cache_max_abs_err": kv_err,
                    "kv_pad_slot_leakage": pad_leak,
                    "ptrs_ok": res.pointer_invariants_ok,
                }
            )
            del ref, res

        # Speedup measurement: BOTH eager vectorized (same kernels, NO CUDAGraph!) AND eager sequential
        speed_rows: list[dict[str, Any]] = []
        pool = engine.bucket_pool
        for t_len in speed_lengths:
            toks_list = torch.randint(1, vocab_size, (int(t_len),), generator=gen, dtype=torch.int64).tolist()
            toks_dev = torch.tensor(toks_list, dtype=torch.int64, device=dev_str).unsqueeze(0)
            plan = partition_prefill_length(int(t_len), profile.buckets, policy="min_replays")

            def _run_eager_vec_once() -> None:
                pool.reset_state()
                for ch in plan:
                    bio = pool.bucket_buffers[ch.bucket_size]
                    pool._stage_bucket_inputs(bio, toks_dev[:, ch.offset : ch.offset + ch.valid_len], ch.valid_len)
                    model.static_bucket_prefill_step(pool.state, bio)

            # Warmup all 3 paths
            for _ in range(int(warmup_iters)):
                _ = model.eager_prefill_reference(toks_dev, sequential_deltanet=True)
                _run_eager_vec_once()
                pool.reset_state()
                _ = pool.prefill_tokens(toks_dev, return_all_logits=False, verify_ptrs=False)
            if is_cuda:
                torch.cuda.synchronize()

            # 1. Time eager vectorized (EXACT same Compact-WY + SDPA kernels, NO CUDAGraph!)
            t_ev0 = time.perf_counter()
            for _ in range(int(timing_iters)):
                _run_eager_vec_once()
            if is_cuda:
                torch.cuda.synchronize()
            eager_vec_ms = ((time.perf_counter() - t_ev0) * 1000.0) / float(timing_iters)

            # 2. Time eager unpadded sequential reference (fewer iters for large T to stay snappy)
            seq_iters = max(3, int(timing_iters) // 4) if int(t_len) >= 256 else int(timing_iters)
            t_es0 = time.perf_counter()
            for _ in range(seq_iters):
                _ = model.eager_prefill_reference(toks_dev, sequential_deltanet=True)
            if is_cuda:
                torch.cuda.synchronize()
            eager_seq_ms = ((time.perf_counter() - t_es0) * 1000.0) / float(seq_iters)

            # 3. Time static-bucketed CUDAGraph prefill (return_all_logits=False mirrors TTFT decode handoff!)
            t_g0 = time.perf_counter()
            last_exec: PrefillExecutionResult | None = None
            for _ in range(int(timing_iters)):
                pool.reset_state()
                last_exec = pool.prefill_tokens(toks_dev, return_all_logits=False, verify_ptrs=False)
            if is_cuda:
                torch.cuda.synchronize()
            graph_ms = ((time.perf_counter() - t_g0) * 1000.0) / float(timing_iters)

            speed_rows.append(
                {
                    "T": int(t_len),
                    "buckets_used": [c.bucket_size for c in (last_exec.chunk_plan if last_exec else ())],
                    "num_replays": last_exec.num_graph_replays if last_exec else 0,
                    "eager_vec_ttft_ms": round(eager_vec_ms, 4),
                    "eager_seq_ttft_ms": round(eager_seq_ms, 4),
                    "graph_ttft_ms": round(graph_ms, 4),
                    "pure_cudagraph_speedup_x": round(eager_vec_ms / max(1e-6, graph_ms), 2),
                    "total_speedup_vs_eager_seq_x": round(eager_seq_ms / max(1e-6, graph_ms), 2),
                    "eager_vec_tok_s": round(float(t_len) / max(1e-6, eager_vec_ms / 1000.0), 1),
                    "graph_tok_s": round(float(t_len) / max(1e-6, graph_ms / 1000.0), 1),
                }
            )

        # Verify async zero-stall snapshot under immediate state mutation
        snap_toks = torch.randint(1, vocab_size, (39,), generator=gen, dtype=torch.int64).tolist()
        snap_res = engine.prefill(
            snap_toks,
            return_all_logits=False,
            async_snapshot=True,
            use_snapshot_prefix_cache=False,
            verify_ptrs=True,
        )
        # Immediately mutate live GPU state (simulating decode token 0!) before snapshot worker finishes
        expected_rec = engine.bucket_pool.state.deltanet_recurrent_state.detach().to("cpu").clone()
        expected_conv = engine.bucket_pool.state.deltanet_conv_state.detach().to("cpu").clone()
        expected_k = engine.bucket_pool.state.kv_k_cache[:, :, :, :39, :].detach().to("cpu").clone()
        engine.bucket_pool.state.deltanet_recurrent_state.add_(99.0)
        engine.bucket_pool.state.deltanet_conv_state.add_(99.0)
        engine.bucket_pool.state.kv_k_cache.add_(99.0)
        if is_cuda:
            torch.cuda.synchronize()

        snap_rec = snap_res.snapshot_ticket.wait(timeout=10.0) if snap_res.snapshot_ticket is not None else None
        snap_drift = 0.0
        if snap_rec is not None:
            snap_drift = max(
                float((snap_rec.deltanet_recurrent_cpu - expected_rec).abs().max().item()),
                float((snap_rec.deltanet_conv_cpu - expected_conv).abs().max().item()),
                float((snap_rec.kv_k_cpu - expected_k).abs().max().item()),
            )
        else:
            snap_drift = float("inf")

    inv_final = engine.assert_pointer_invariants()
    peak_vram_delta_bytes = (
        max(0, int(torch.cuda.max_memory_allocated()) - base_alloc_bytes) if is_cuda else 0
    )
    device_name = torch.cuda.get_device_name(0) if is_cuda else "CPU"
    engine.shutdown()

    return {
        "version": VERSION,
        "device": dev_str,
        "device_name": device_name,
        "profile": profile.name,
        "arch": profile.arch,
        "backend": capture_info["backend"],
        "capture_ms": capture_info["capture_ms"],
        "model_param_bytes": model.parameter_bytes(),
        "static_scratch_bytes": engine.bucket_pool.scratch_bytes,
        "static_state_bytes": engine.bucket_pool.state.state_bytes(),
        "peak_vram_delta_bytes": peak_vram_delta_bytes,
        "peak_vram_delta_mb": round(float(peak_vram_delta_bytes) / float(1024 * 1024), 3),
        "vram_under_12mb": peak_vram_delta_bytes < (12 * 1024 * 1024),
        "worst_logits_abs_err": worst_logits_err,
        "worst_deltanet_state_abs_err": worst_dn_err,
        "worst_conv1d_state_abs_err": worst_conv_err,
        "worst_kv_cache_abs_err": worst_kv_err,
        "worst_kv_pad_slot_leakage": worst_pad_leak,
        "parity_all_under_1e4": (
            worst_logits_err <= 1e-4
            and worst_dn_err <= 1e-4
            and worst_conv_err <= 1e-4
            and worst_kv_err <= 1e-4
            and worst_pad_leak == 0.0
        ),
        "async_snapshot_enqueue_ms": snap_res.snapshot_ticket.enqueue_ms if snap_res.snapshot_ticket else 0.0,
        "async_snapshot_d2h_commit_ms": snap_rec.d2h_commit_ms if snap_rec else 0.0,
        "async_snapshot_used_cuda_stream": bool(snap_rec.used_cuda_copy_stream) if snap_rec else False,
        "async_snapshot_mutation_drift": snap_drift,
        "pointer_invariants": inv_final,
        "parity_rows": parity_rows,
        "speed_rows": speed_rows,
        "rtx5090_roofline_39": estimate_prefill_ttft_roofline(39, profile=RTX5090_PREFILL_PROFILE).to_dict(),
        "rtx5090_roofline_1163": estimate_prefill_ttft_roofline(1163, profile=RTX5090_PREFILL_PROFILE).to_dict(),
    }


if __name__ == "__main__":
    report = benchmark_bucketed_prefill_graph()
    print(json.dumps(report, indent=2))
