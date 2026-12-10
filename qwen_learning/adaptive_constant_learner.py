"""Unified Online Adaptive Constant Learner for HELIX.

Replaces hardcoded magic constants across SIGIL `(K-1)+1` compression, TAURUS /
KV compaction budgets, conversation & library folding, the 1-second lagged loop
checker, and dual-Blackwell (`rtx5090_sm120a` vs `dgx_spark_sm121a`) runtime
knobs with empirically learned, profile-scoped champions guarded by hard
IQ / VRAM / numerical-parity rollback gates.

Design guarantees:
  1. Pure Python stdlib + lazy NumPy only (zero `torch` imports).
  2. O(1) lock-free hot-path reads (`learner.get(name, context=None)` and
     `get_learned_constant(...)`) so inference never pays tuning overhead.
  3. Contextual Discounted UCB1 + Coordinate / CMA-lite perturbation search
     optimizing composite `(speed_gain, compression_gain)` reward.
  4. Hard fail-closed IQ, VRAM, and parity-error rollback gates: any candidate
     violating safety is immediately rejected (`rollback_count += 1`), and new
     champions are promoted ONLY on strict measured improvement.
  5. Atomic per-silicon JSON persistence (`learned_constants_<profile>.json`)
     plus append-only JSONL audit trail (`learned_constants_audit.jsonl`).
  6. Fast empirical self-calibration (`run_fast_calibration`) sweeping real
     `(K-1)+1` softmax attention error vs compression, looping vs clean trace
     precision/recall, and dual-silicon memory/bandwidth roofline models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import threading
import time
from typing import Any, Mapping, Sequence

VERSION = "adaptive-constant-learner-v1"

PROFILE_RTX5090 = "rtx5090_sm120a"
PROFILE_DGX_SPARK = "dgx_spark_sm121a"
SUPPORTED_PROFILES: tuple[str, ...] = (PROFILE_RTX5090, PROFILE_DGX_SPARK)

_PROFILE_ALIASES: dict[str, str] = {
    "rtx5090_sm120a": PROFILE_RTX5090,
    "rtx5090": PROFILE_RTX5090,
    "5090": PROFILE_RTX5090,
    "sm_120a": PROFILE_RTX5090,
    "sm120a": PROFILE_RTX5090,
    "dgx_spark_sm121a": PROFILE_DGX_SPARK,
    "dgx_spark": PROFILE_DGX_SPARK,
    "spark": PROFILE_DGX_SPARK,
    "gb10": PROFILE_DGX_SPARK,
    "sm_121a": PROFILE_DGX_SPARK,
    "sm121a": PROFILE_DGX_SPARK,
}

_TOKEN_RE = re.compile(r"<[^>]+>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

_NP: Any = None


def _np() -> Any:
    """Lazy NumPy loader so module import stays pure-stdlib and instant."""
    global _NP
    if _NP is None:
        import numpy as np

        _NP = np
    return _NP


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


# =============================================================================
# 1. Silicon Hardware Profiles & Detection
# =============================================================================


@dataclass(frozen=True)
class SiliconSpec:
    """Physical memory/bandwidth/compute parameters for a Blackwell target."""

    profile: str
    sm_arch: str
    display_name: str
    bandwidth_gb_s: float
    l2_cache_mb: float
    vram_gb: float
    is_unified_memory: bool
    uva_transfer_gb_s: float
    compute_tflops_fp8: float
    sm_count: int
    nominal_decode_tok_s: float
    kv_budget_soft_gb: float


SILICON_SPECS: dict[str, SiliconSpec] = {
    PROFILE_RTX5090: SiliconSpec(
        profile=PROFILE_RTX5090,
        sm_arch="sm_120a",
        display_name="RTX 5090 (Blackwell discrete GDDR7)",
        bandwidth_gb_s=1792.0,
        l2_cache_mb=96.0,
        vram_gb=32.0,
        is_unified_memory=False,
        uva_transfer_gb_s=64.0,
        compute_tflops_fp8=1676.0,
        sm_count=170,
        nominal_decode_tok_s=145.0,
        kv_budget_soft_gb=4.5,
    ),
    PROFILE_DGX_SPARK: SiliconSpec(
        profile=PROFILE_DGX_SPARK,
        sm_arch="sm_121a",
        display_name="DGX Spark GB10 (Blackwell UMA)",
        bandwidth_gb_s=273.0,
        l2_cache_mb=24.0,
        vram_gb=128.0,
        is_unified_memory=True,
        uva_transfer_gb_s=273.0,
        compute_tflops_fp8=500.0,
        sm_count=48,
        nominal_decode_tok_s=34.0,
        kv_budget_soft_gb=24.0,
    ),
}


def detect_silicon_profile(
    profile: str = "auto",
    *,
    device_name: str | None = None,
) -> str:
    """Resolve a canonical silicon profile (`rtx5090_sm120a` or `dgx_spark_sm121a`).

    Pure-Python, zero-subprocess, zero-torch detection safe on CPU-only hosts.
    """
    if profile and profile.strip().lower() != "auto":
        key = profile.strip().lower().replace("-", "_")
        if key in _PROFILE_ALIASES:
            return _PROFILE_ALIASES[key]
        raise ValueError(
            f"Unknown silicon profile {profile!r}; expected 'auto' or one of {SUPPORTED_PROFILES}"
        )

    if device_name:
        dn = device_name.lower()
        if any(tok in dn for tok in ("spark", "gb10", "sm_121", "sm121", "grace")):
            return PROFILE_DGX_SPARK
        if any(tok in dn for tok in ("5090", "sm_120", "sm120")):
            return PROFILE_RTX5090

    mach = platform.machine().lower()
    sys_name = platform.system().lower()
    if sys_name == "linux" and mach in ("aarch64", "arm64"):
        return PROFILE_DGX_SPARK
    return PROFILE_RTX5090


def get_silicon_spec(profile: str) -> SiliconSpec:
    """Return physical `SiliconSpec` for a resolved profile name."""
    resolved = detect_silicon_profile(profile)
    return SILICON_SPECS[resolved]


# =============================================================================
# 2. Bounded ConstantSpec Registry
# =============================================================================


@dataclass(frozen=True)
class ConstantSpec:
    """Bounded schema for one learnable runtime constant."""

    name: str
    domain: str
    kind: str  # "int" | "float" | "choice"
    default: int | float
    min_val: int | float | None = None
    max_val: int | float | None = None
    choices: tuple[int | float, ...] | None = None
    step: int | float | None = None
    unit: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("int", "float", "choice"):
            raise ValueError(f"Unsupported constant kind {self.kind!r} for {self.name}")
        if self.kind == "choice":
            if not self.choices or len(self.choices) < 2:
                raise ValueError(f"Choice constant {self.name} requires >= 2 choices")
            if self.default not in self.choices:
                raise ValueError(f"Default {self.default!r} not in choices for {self.name}")
        else:
            if self.min_val is None or self.max_val is None:
                raise ValueError(f"Range constant {self.name} requires min_val and max_val")
            if float(self.min_val) >= float(self.max_val):
                raise ValueError(f"Invalid bounds [{self.min_val}, {self.max_val}] for {self.name}")
            if not (float(self.min_val) <= float(self.default) <= float(self.max_val)):
                raise ValueError(f"Default {self.default} out of bounds for {self.name}")

    def clamp(self, value: int | float) -> int | float:
        """Clamp and coerce `value` into this constant's valid domain."""
        if not _is_finite_number(value):
            raise ValueError(f"Constant {self.name} requires a finite number, got {value!r}")
        fv = float(value)
        if self.kind == "choice":
            assert self.choices is not None
            return min(self.choices, key=lambda c: (abs(float(c) - fv), float(c)))
        assert self.min_val is not None and self.max_val is not None
        clamped = min(max(fv, float(self.min_val)), float(self.max_val))
        if self.step is not None and float(self.step) > 0.0:
            step_f = float(self.step)
            steps = round((clamped - float(self.min_val)) / step_f)
            clamped = float(self.min_val) + steps * step_f
            clamped = min(max(clamped, float(self.min_val)), float(self.max_val))
        if self.kind == "int":
            return int(round(clamped))
        return round(float(clamped), 6)

    def is_valid(self, value: Any) -> bool:
        """Return True iff `value` lies strictly inside the allowed bounds/choices."""
        if not _is_finite_number(value):
            return False
        fv = float(value)
        if self.kind == "choice":
            assert self.choices is not None
            return any(abs(float(c) - fv) <= 1e-9 for c in self.choices)
        assert self.min_val is not None and self.max_val is not None
        if not (float(self.min_val) - 1e-9 <= fv <= float(self.max_val) + 1e-9):
            return False
        if self.kind == "int":
            return abs(fv - round(fv)) <= 1e-9
        return True

    def span(self) -> float:
        """Numeric span of the constant's valid range."""
        if self.kind == "choice":
            assert self.choices is not None
            return float(max(self.choices) - min(self.choices))
        assert self.min_val is not None and self.max_val is not None
        return float(self.max_val) - float(self.min_val)

    def anchor_arms(self, max_arms: int = 7) -> list[int | float]:
        """Return a deterministic sorted list of representative arms for UCB1."""
        if self.kind == "choice":
            assert self.choices is not None
            return list(self.choices)
        assert self.min_val is not None and self.max_val is not None
        lo = float(self.min_val)
        hi = float(self.max_val)
        n = max(3, int(max_arms))
        arms: list[int | float] = []
        for idx in range(n):
            frac = idx / float(n - 1)
            raw = lo + frac * (hi - lo)
            val = self.clamp(raw)
            if val not in arms:
                arms.append(val)
        if self.default not in arms:
            arms.append(self.default)
        return sorted(arms)


_SPECS_LIST: tuple[ConstantSpec, ...] = (
    # --- SIGIL (K-1)+1 frame sizes ---
    ConstantSpec(
        name="sigil_k_low_entropy",
        domain="sigil",
        kind="int",
        default=13,
        min_val=9,
        max_val=33,
        step=2,
        unit="tokens/frame",
        description="SIGIL (K-1)+1 frame size K for low-entropy coherent spans",
    ),
    ConstantSpec(
        name="sigil_k_high_entropy",
        domain="sigil",
        kind="int",
        default=9,
        min_val=5,
        max_val=13,
        step=2,
        unit="tokens/frame",
        description="SIGIL (K-1)+1 frame size K for high-entropy dense spans",
    ),
    ConstantSpec(
        name="sigil_entropy_split",
        domain="sigil",
        kind="float",
        default=0.55,
        min_val=0.20,
        max_val=0.90,
        step=0.05,
        unit="normalized_entropy",
        description="Normalized token-frame entropy threshold routing low vs high K",
    ),
    # --- KV compaction & TAURUSGraph budgets ---
    ConstantSpec(
        name="kv_sink_tokens",
        domain="kv_taurus",
        kind="int",
        default=64,
        min_val=32,
        max_val=256,
        step=32,
        unit="tokens",
        description="Attention sink prefix tokens kept verbatim during KV compaction",
    ),
    ConstantSpec(
        name="kv_recent_tokens",
        domain="kv_taurus",
        kind="int",
        default=2048,
        min_val=1024,
        max_val=4096,
        step=256,
        unit="tokens",
        description="Verbatim recent sliding window preserved before SIGIL folding",
    ),
    ConstantSpec(
        name="kv_target_len",
        domain="kv_taurus",
        kind="int",
        default=6144,
        min_val=4096,
        max_val=7168,
        step=512,
        unit="tokens",
        description="Post-compaction target KV length inside fast CUDAGraph bucket",
    ),
    ConstantSpec(
        name="kv_rolling_trigger_margin",
        domain="kv_taurus",
        kind="int",
        default=256,
        min_val=64,
        max_val=1024,
        step=64,
        unit="tokens",
        description="Headroom tokens before bucket limit that triggers rolling KV compaction",
    ),
    # --- Convo & Library folding thresholds ---
    ConstantSpec(
        name="convo_fold_min_tokens",
        domain="convo_library",
        kind="int",
        default=2500,
        min_val=1500,
        max_val=8000,
        step=500,
        unit="tokens",
        description="Minimum conversation token count before level-1 SIGIL folding engages",
    ),
    ConstantSpec(
        name="convo_z2_trigger_tokens",
        domain="convo_library",
        kind="int",
        default=5500,
        min_val=3500,
        max_val=9000,
        step=500,
        unit="tokens",
        description="Token threshold that escalates conversation folding to 2-level z2",
    ),
    ConstantSpec(
        name="library_inline_max_tokens",
        domain="convo_library",
        kind="int",
        default=2500,
        min_val=1000,
        max_val=6000,
        step=500,
        unit="tokens",
        description="Maximum active context-library tokens inlined before catalog digesting",
    ),
    # --- 1-second lagged checker thresholds ---
    ConstantSpec(
        name="checker_lag_seconds",
        domain="lagged_checker",
        kind="float",
        default=1.0,
        min_val=0.4,
        max_val=2.5,
        step=0.1,
        unit="seconds",
        description="Lagged self-critic polling cadence in seconds",
    ),
    ConstantSpec(
        name="checker_ngram_n",
        domain="lagged_checker",
        kind="int",
        default=8,
        min_val=4,
        max_val=16,
        step=1,
        unit="tokens",
        description="Token n-gram window size for degenerate loop detection",
    ),
    ConstantSpec(
        name="checker_repeat_limit",
        domain="lagged_checker",
        kind="int",
        default=4,
        min_val=3,
        max_val=8,
        step=1,
        unit="repeats",
        description="Minimum repeated n-gram occurrences required to trigger loop intervention",
    ),
    # --- Blackwell runtime throughput knobs ---
    ConstantSpec(
        name="prefill_chunk_size",
        domain="blackwell_runtime",
        kind="choice",
        default=512,
        choices=(128, 256, 512, 1024),
        unit="tokens",
        description="Chunked prefill ingestion tile size",
    ),
    ConstantSpec(
        name="burst_decode_k",
        domain="blackwell_runtime",
        kind="choice",
        default=4,
        choices=(1, 4, 8),
        unit="tokens/burst",
        description="Speculative burst decode step count per CUDA graph launch",
    ),
    ConstantSpec(
        name="tree_spec_budget",
        domain="blackwell_runtime",
        kind="choice",
        default=4,
        choices=(1, 2, 4, 8, 16),
        unit="nodes",
        description="Lossless tree speculation verification node budget",
    ),
    ConstantSpec(
        name="taurus_uva_prefetch_mb",
        domain="blackwell_runtime",
        kind="int",
        default=16,
        min_val=4,
        max_val=64,
        step=4,
        unit="MB",
        description="Async UVA prefetch staging window in megabytes",
    ),
    ConstantSpec(
        name="l2_pin_fraction",
        domain="blackwell_runtime",
        kind="float",
        default=0.25,
        min_val=0.10,
        max_val=0.45,
        step=0.05,
        unit="fraction",
        description="Fraction of L2 cache reserved for persistent hot weight/KV pinning",
    ),
)

CONSTANT_REGISTRY: dict[str, ConstantSpec] = {spec.name: spec for spec in _SPECS_LIST}


def get_constant_spec(name: str) -> ConstantSpec:
    """Lookup a registered `ConstantSpec` by name."""
    if name not in CONSTANT_REGISTRY:
        raise KeyError(f"Unknown learnable constant {name!r}")
    return CONSTANT_REGISTRY[name]


def list_constant_specs(domain: str | None = None) -> list[ConstantSpec]:
    """Return all registered `ConstantSpec` entries, optionally filtered by domain."""
    if domain is None:
        return list(_SPECS_LIST)
    return [spec for spec in _SPECS_LIST if spec.domain == domain]


# =============================================================================
# 3. Context Bucketing, Trials, Outcomes & Bandit/CMA-Lite State
# =============================================================================


def canonicalize_context(context: str | Mapping[str, Any] | None) -> str:
    """Convert an arbitrary optional runtime context into a deterministic bucket key."""
    if context is None:
        return "default"
    if isinstance(context, str):
        cleaned = context.strip().lower()
        return cleaned if cleaned else "default"
    if isinstance(context, Mapping):
        if not context:
            return "default"
        parts: list[str] = []
        for key in sorted(context.keys(), key=str):
            val = context[key]
            if isinstance(val, bool):
                v_str = "1" if val else "0"
            elif isinstance(val, float) and math.isfinite(val):
                v_str = f"{round(val, 2):.2f}"
            else:
                v_str = str(val).strip().lower()
            parts.append(f"{str(key).strip().lower()}={v_str}")
        return "|".join(parts)
    return str(context).strip().lower() or "default"


def _arm_key(val: int | float) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    fv = float(val)
    if abs(fv - round(fv)) <= 1e-9:
        return str(int(round(fv)))
    return f"{fv:.6f}".rstrip("0").rstrip(".")


@dataclass
class TrialProposal:
    """One candidate constant value proposed by the learner for evaluation."""

    trial_id: str
    name: str
    candidate_value: int | float
    champion_value: int | float
    context_key: str
    strategy: str
    profile: str
    proposed_at: float


@dataclass
class TrialOutcome:
    """Measured outcome of evaluating a candidate constant value."""

    speed_gain: float = 0.0
    compression_gain: float = 0.0
    iq_ok: bool = True
    vram_ok: bool = True
    parity_err: float = 0.0
    parity_tol: float = 1e-2
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservationResult:
    """Structured decision returned by `AdaptiveConstantLearner.observe_outcome`."""

    name: str
    context_key: str
    candidate_value: int | float
    champion_value: int | float
    accepted: bool
    promoted: bool
    rolled_back: bool
    reward: float
    champion_reward: float
    rollback_count: int
    promotion_count: int
    reason: str


@dataclass
class _ArmStats:
    value: int | float
    discounted_pulls: float = 0.0
    discounted_reward: float = 0.0
    raw_pulls: int = 0
    safety_failures: int = 0
    cooldown_until_step: int = 0

    @property
    def mean_reward(self) -> float:
        if self.discounted_pulls <= 1e-12:
            return 0.0
        return self.discounted_reward / self.discounted_pulls

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "discounted_pulls": round(self.discounted_pulls, 6),
            "discounted_reward": round(self.discounted_reward, 6),
            "raw_pulls": self.raw_pulls,
            "safety_failures": self.safety_failures,
            "cooldown_until_step": self.cooldown_until_step,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], spec: ConstantSpec) -> _ArmStats:
        return cls(
            value=spec.clamp(data["value"]),
            discounted_pulls=max(0.0, float(data.get("discounted_pulls", 0.0))),
            discounted_reward=float(data.get("discounted_reward", 0.0)),
            raw_pulls=max(0, int(data.get("raw_pulls", 0))),
            safety_failures=max(0, int(data.get("safety_failures", 0))),
            cooldown_until_step=max(0, int(data.get("cooldown_until_step", 0))),
        )


@dataclass
class _ConstantCell:
    """Per-(constant, context) online bandit + CMA-lite search state."""

    champion_value: int | float
    champion_reward: float = 0.0
    champion_calibrated: bool = False
    step_count: int = 0
    rollback_count: int = 0
    promotion_count: int = 0
    # 1D CMA-lite / coordinate perturbation state
    cma_mean: float = 0.0
    cma_sigma: float = 0.25
    cma_path: float = 0.0
    coord_sign: int = 1
    arms: dict[str, _ArmStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "champion_value": self.champion_value,
            "champion_reward": round(self.champion_reward, 6),
            "champion_calibrated": self.champion_calibrated,
            "step_count": self.step_count,
            "rollback_count": self.rollback_count,
            "promotion_count": self.promotion_count,
            "cma_mean": round(self.cma_mean, 6),
            "cma_sigma": round(self.cma_sigma, 6),
            "cma_path": round(self.cma_path, 6),
            "coord_sign": self.coord_sign,
            "arms": {k: v.to_dict() for k, v in self.arms.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], spec: ConstantSpec) -> _ConstantCell:
        champ = spec.clamp(data.get("champion_value", spec.default))
        arms: dict[str, _ArmStats] = {}
        raw_arms = data.get("arms", {})
        if isinstance(raw_arms, Mapping):
            for k, v in raw_arms.items():
                if isinstance(v, Mapping) and "value" in v:
                    try:
                        arms[str(k)] = _ArmStats.from_dict(v, spec)
                    except (ValueError, TypeError):
                        continue
        return cls(
            champion_value=champ,
            champion_reward=float(data.get("champion_reward", 0.0)),
            champion_calibrated=bool(data.get("champion_calibrated", False)),
            step_count=max(0, int(data.get("step_count", 0))),
            rollback_count=max(0, int(data.get("rollback_count", 0))),
            promotion_count=max(0, int(data.get("promotion_count", 0))),
            cma_mean=float(data.get("cma_mean", float(champ))),
            cma_sigma=max(1e-4, float(data.get("cma_sigma", max(0.05 * spec.span(), 1e-3)))),
            cma_path=float(data.get("cma_path", 0.0)),
            coord_sign=1 if int(data.get("coord_sign", 1)) >= 0 else -1,
            arms=arms,
        )


# =============================================================================
# 4. Real Empirical Benchmarks for Fast Self-Calibration
# =============================================================================


def sigil_k_minus_1_plus_1_fold_np(
    k_mat: Any,
    v_mat: Any,
    frame_size: int,
) -> tuple[Any, Any, Any]:
    """Exact NumPy `(K-1)+1` SIGIL KV fold with Boltzmann `ln(K-1)` softmax bias.

    Given `k_mat`, `v_mat` of shape `[seq_len, dim]`, splits full frames of
    length `K = frame_size` (preserving any short trailing remainder verbatim)
    and replaces each frame with 2 rows:
      - centroid of the `K - 1` similar tokens with bias `ln(K - 1)`
      - verbatim max-residual outlier `j*` with bias `0.0`
    """
    np = _np()
    k_arr = np.asarray(k_mat, dtype=np.float64)
    v_arr = np.asarray(v_mat, dtype=np.float64)
    if k_arr.ndim != 2 or v_arr.shape != k_arr.shape:
        raise ValueError("k_mat and v_mat must share 2D shape [seq_len, dim]")
    if frame_size < 3:
        raise ValueError(f"frame_size must be >= 3, got {frame_size}")

    seq_len, dim = k_arr.shape
    n_frames = seq_len // frame_size
    rem = seq_len % frame_size

    out_k_list: list[Any] = []
    out_v_list: list[Any] = []
    out_b_list: list[Any] = []

    if n_frames > 0:
        kf = k_arr[: n_frames * frame_size].reshape(n_frames, frame_size, dim)
        vf = v_arr[: n_frames * frame_size].reshape(n_frames, frame_size, dim)
        frame_mean = kf.mean(axis=1, keepdims=True)
        diff = kf - frame_mean
        sq_res = np.sum(diff * diff, axis=2)  # [n_frames, K]
        # Deterministic smallest-j tie-break via argmax
        j_star = np.argmax(sq_res, axis=1)  # [n_frames]
        rows = np.arange(n_frames)
        k_out = kf[rows, j_star]  # [n_frames, dim]
        v_out = vf[rows, j_star]  # [n_frames, dim]
        k_sim = (kf.sum(axis=1) - k_out) / float(frame_size - 1)
        v_sim = (vf.sum(axis=1) - v_out) / float(frame_size - 1)

        comp_k = np.empty((n_frames * 2, dim), dtype=np.float64)
        comp_v = np.empty((n_frames * 2, dim), dtype=np.float64)
        comp_b = np.empty((n_frames * 2,), dtype=np.float64)
        comp_k[0::2] = k_sim
        comp_k[1::2] = k_out
        comp_v[0::2] = v_sim
        comp_v[1::2] = v_out
        comp_b[0::2] = math.log(float(frame_size - 1))
        comp_b[1::2] = 0.0

        out_k_list.append(comp_k)
        out_v_list.append(comp_v)
        out_b_list.append(comp_b)

    if rem > 0:
        out_k_list.append(k_arr[n_frames * frame_size :])
        out_v_list.append(v_arr[n_frames * frame_size :])
        out_b_list.append(np.zeros((rem,), dtype=np.float64))

    return (
        np.concatenate(out_k_list, axis=0),
        np.concatenate(out_v_list, axis=0),
        np.concatenate(out_b_list, axis=0),
    )


def _exact_attention_output_np(q_mat: Any, k_mat: Any, v_mat: Any, bias: Any | None = None) -> Any:
    np = _np()
    inv_sqrt_d = 1.0 / math.sqrt(float(q_mat.shape[1]))
    logits = (q_mat @ k_mat.T) * inv_sqrt_d
    if bias is not None:
        logits = logits + bias[None, :]
    logits = logits - np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    return weights @ v_mat


def _synthesize_sigil_regime_np(
    *,
    rng: Any,
    seq_len: int,
    dim: int,
    n_queries: int,
    within_cluster_std: float,
    drift_period: float,
    outlier_scale: float,
    outlier_period: int = 11,
    secondary_outlier_prob: float = 0.0,
) -> tuple[Any, Any, Any, float]:
    """Synthesize realistic low- or high-entropy attention `(Q, K, V)` streams.

    Returns `(q, k, v, normalized_entropy)` where `normalized_entropy in [0, 1]`
    measures local token diversity within a window.
    """
    np = _np()
    t = np.linspace(0.0, 2.0 * math.pi * (seq_len / drift_period), seq_len)
    # Smooth low-rank semantic manifold
    basis_k = rng.normal(0.0, 0.7, size=(4, dim))
    basis_v = rng.normal(0.0, 0.7, size=(4, dim))
    coeffs = np.stack([np.sin(t), np.cos(t), np.sin(0.5 * t), np.cos(0.5 * t)], axis=1)
    k_mat = coeffs @ basis_k + rng.normal(0.0, within_cluster_std, size=(seq_len, dim))
    v_mat = coeffs @ basis_v + rng.normal(0.0, within_cluster_std, size=(seq_len, dim))

    # Inject 1 primary outlier every `outlier_period` tokens (entities/anchors)
    step = max(3, int(outlier_period))
    for idx in range(step // 2, seq_len, step):
        k_mat[idx] += rng.normal(0.0, outlier_scale, size=(dim,))
        v_mat[idx] += rng.normal(0.0, outlier_scale, size=(dim,))

    # High-entropy regimes have extra unaligned salient tokens that large frames blur
    if secondary_outlier_prob > 0.0:
        mask = rng.random(seq_len) < secondary_outlier_prob
        n_sec = int(np.sum(mask))
        if n_sec > 0:
            k_mat[mask] += rng.normal(0.0, outlier_scale * 0.85, size=(n_sec, dim))
            v_mat[mask] += rng.normal(0.0, outlier_scale * 0.85, size=(n_sec, dim))

    # Queries attend to both manifold and salient tokens
    q_mat = rng.normal(0.0, 0.85, size=(n_queries, dim)) + 0.35 * k_mat[
        rng.integers(0, seq_len, size=n_queries)
    ]

    # Measure normalized local spectral/variance entropy in [0, 1]
    diffs = np.diff(k_mat, axis=0)
    step_rms = float(np.sqrt(np.mean(diffs * diffs)))
    total_rms = float(np.sqrt(np.mean(k_mat * k_mat))) + 1e-12
    norm_entropy = min(0.98, max(0.05, step_rms / (1.5 * total_rms)))
    return q_mat, k_mat, v_mat, norm_entropy


def detect_ngram_loop(text: str, ngram_n: int, repeat_limit: int) -> tuple[bool, int]:
    """Deterministic sliding-window token n-gram loop detector.

    Returns `(detected, trigger_token_index)`. When no loop is detected,
    `trigger_token_index` equals `len(tokens)`.
    """
    tokens = _TOKEN_RE.findall(text)
    if ngram_n < 1 or repeat_limit < 2 or len(tokens) < ngram_n:
        return False, len(tokens)

    counts: dict[tuple[str, ...], int] = {}
    for end_idx in range(ngram_n, len(tokens) + 1):
        gram = tuple(tokens[end_idx - ngram_n : end_idx])
        c = counts.get(gram, 0) + 1
        counts[gram] = c
        if c >= repeat_limit:
            return True, end_idx
    return False, len(tokens)


def _build_loop_checker_corpus() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Build realistic looping (positive) vs clean prose/code (negative) traces."""
    looping: list[tuple[str, str]] = [
        (
            "tool_call_dot_spam",
            "Checking workspace files now. "
            + "<tool_call>.<tool_call>.<tool_call>.<tool_call>.<tool_call>.<tool_call>."
            + "<tool_call>.<tool_call>.<tool_call>.<tool_call>.",
        ),
        (
            "tool_call_identical_json",
            "Reading config: "
            + (
                '<tool_call>{"name":"read_file","path":"qwen_learning/settings.py"}</tool_call>\n'
                * 6
            ),
        ),
        (
            "prose_stall_loop",
            "Let me double check the memory budget before answering. "
            + (
                "Wait, let me verify the exact cache alignment and recompute the offset. "
                * 6
            ),
        ),
        (
            "two_step_oscillation",
            "Starting diagnostic pass. "
            + (
                "Step A: inspect tensor stride on lane zero. "
                "Step B: reset staging buffer and retry. "
                * 5
            ),
        ),
        (
            "short_phrase_degenerate",
            "The final proof shows that "
            + ("we can reduce the bound directly, therefore " * 7),
        ),
    ]

    clean: list[tuple[str, str]] = [
        (
            "python_code_boilerplate",
            "\n".join(
                [
                    "def compute_tile_layout(rows: int, cols: int, tile: int = 128) -> tuple[int, int]:",
                    "    if rows <= 0 or cols <= 0:",
                    "        raise ValueError('dimensions must be positive')",
                    "    grid_m = (rows + tile - 1) // tile",
                    "    grid_n = (cols + tile - 1) // tile",
                    "    return grid_m, grid_n",
                    "",
                    "def validate_stride(stride_a: int, stride_b: int) -> bool:",
                    "    if stride_a <= 0 or stride_b <= 0:",
                    "        raise ValueError('strides must be positive')",
                    "    return (stride_a % 16 == 0) and (stride_b % 16 == 0)",
                    "",
                    "def estimate_l2_bytes(tokens: int, hidden: int, dtype_bytes: int = 2) -> int:",
                    "    if tokens <= 0 or hidden <= 0:",
                    "        raise ValueError('shape must be positive')",
                    "    return tokens * hidden * dtype_bytes",
                    "",
                    "def clamp_budget(val: int, lo: int, hi: int) -> int:",
                    "    if val < lo:",
                    "        return lo",
                    "    if val > hi:",
                    "        return hi",
                    "    return val",
                ]
            ),
        ),
        (
            "multi_tool_distinct_calls",
            "\n".join(
                [
                    '<tool_call>{"name":"read_file","path":"qwen_learning/sigil_12plus1_shortcut.py"}</tool_call>',
                    "Found 12+1 kernel definitions and log(12) mass scaling.",
                    '<tool_call>{"name":"read_file","path":"qwen_learning/context_budget.py"}</tool_call>',
                    "Verified fill ratio and output margin calculations.",
                    '<tool_call>{"name":"read_file","path":"qwen_learning/baked_lagged_self_critic.py"}</tool_call>',
                    "Checked Spin(8) Cayley steering thresholds.",
                    '<tool_call>{"name":"run_command","cmd":"python -m pytest -q tests/test_sigil.py"}</tool_call>',
                    "All 24 unit tests passed in 0.42 seconds.",
                    '<tool_call>{"name":"edit_file","path":"qwen_learning/adaptive_constant_learner.py"}</tool_call>',
                    "Updated registry bounds and calibration runner cleanly.",
                ]
            ),
        ),
        (
            "markdown_benchmark_table",
            "\n".join(
                [
                    "| Silicon | Bandwidth | L2 Cache | VRAM | Prefill Chunk | Burst K |",
                    "| --- | --- | --- | --- | --- | --- |",
                    "| RTX 5090 sm_120a | 1792 GB/s | 96 MB | 32 GB GDDR7 | 512 | 8 |",
                    "| DGX Spark sm_121a | 273 GB/s | 24 MB | 128 GB UMA | 256 | 4 |",
                    "",
                    "Summary of findings:",
                    "- RTX 5090 achieves high throughput with aggressive L2 pinning.",
                    "- DGX Spark prioritizes low L2 pressure and compact UMA prefetching.",
                    "- Both targets enforce zero false positives on the lagged checker.",
                    "- Both targets enforce strict rollback on parity violations.",
                ]
            ),
        ),
        (
            "technical_prose_architecture",
            (
                "Blackwell GPUs separate discrete desktop GDDR7 bandwidth from unified memory "
                "architectures. On RTX 5090, the 96 MB L2 cache absorbs repeated attention sink "
                "reads and hot MoE routing tables, while PCIe Gen5 UVA prefetching hides host "
                "transfer latency. On DGX Spark, the 128 GB unified memory pool eliminates PCIe "
                "copies completely, but the 273 GB/s LPDDR5x bus requires careful KV compaction "
                "and moderate chunk sizes so the 24 MB L2 cache does not thrash during decode. "
                "When SIGIL applies (K-1)+1 outlier folding, preserving the highest-residual "
                "key-value pair verbatim alongside the ln(K-1) weighted centroid keeps softmax "
                "output parity tight while cutting memory traffic sharply."
            ),
        ),
        (
            "math_derivation_repeated_symbols",
            (
                "Let x_1, x_2, ..., x_K be the key vectors in frame f, with mean mu_K = (1/K) sum_j x_j. "
                "Choose j* = argmax_j ||x_j - mu_K||_2^2 and define the centroid mu_{K-1} over j != j*. "
                "Then sum_{j != j*} exp(q . x_j) approximates (K - 1) exp(q . mu_{K-1}) = "
                "exp(q . mu_{K-1} + ln(K - 1)). By Jensen's inequality and second-order Taylor expansion "
                "around mu_{K-1}, the approximation residual scales with the within-cluster variance "
                "sigma^2 / d, which remains tiny on low-entropy spans and grows on high-entropy spans."
            ),
        ),
    ]
    return looping, clean


def evaluate_silicon_cost_model(
    profile: str,
    config: Mapping[str, int | float],
) -> dict[str, float | bool]:
    """Analytical roofline + memory-hierarchy cost model for RTX 5090 vs DGX Spark.

    Evaluates throughput, compression efficiency, VRAM safety, and numerical/IQ
    safety for a candidate runtime + KV + folding configuration on `profile`.
    """
    spec = get_silicon_spec(profile)

    # Extract knobs with registry defaults
    prefill_chunk = int(config.get("prefill_chunk_size", CONSTANT_REGISTRY["prefill_chunk_size"].default))
    burst_k = int(config.get("burst_decode_k", CONSTANT_REGISTRY["burst_decode_k"].default))
    tree_budget = int(config.get("tree_spec_budget", CONSTANT_REGISTRY["tree_spec_budget"].default))
    uva_mb = float(config.get("taurus_uva_prefetch_mb", CONSTANT_REGISTRY["taurus_uva_prefetch_mb"].default))
    l2_pin = float(config.get("l2_pin_fraction", CONSTANT_REGISTRY["l2_pin_fraction"].default))

    kv_sink = int(config.get("kv_sink_tokens", CONSTANT_REGISTRY["kv_sink_tokens"].default))
    kv_recent = int(config.get("kv_recent_tokens", CONSTANT_REGISTRY["kv_recent_tokens"].default))
    kv_target = int(config.get("kv_target_len", CONSTANT_REGISTRY["kv_target_len"].default))
    kv_margin = int(config.get("kv_rolling_trigger_margin", CONSTANT_REGISTRY["kv_rolling_trigger_margin"].default))

    convo_min = int(config.get("convo_fold_min_tokens", CONSTANT_REGISTRY["convo_fold_min_tokens"].default))
    convo_z2 = int(config.get("convo_z2_trigger_tokens", CONSTANT_REGISTRY["convo_z2_trigger_tokens"].default))
    lib_max = int(config.get("library_inline_max_tokens", CONSTANT_REGISTRY["library_inline_max_tokens"].default))

    # --- 1. Prefill tile efficiency (compute utilization vs L2 working-set fit) ---
    # Working set of a prefill tile (activations + QKV tile in FP16/FP8 ~ 0.048 MB/token)
    tile_ws_mb = prefill_chunk * 0.048
    effective_l2_mb = max(4.0, spec.l2_cache_mb * (1.0 - l2_pin))
    # Utilization rises with tile size (saturating around 512 on 5090, 256 on Spark)
    tile_sat = 220.0 if spec.sm_count >= 120 else 95.0
    compute_util = prefill_chunk / (prefill_chunk + tile_sat)
    # L2 spill penalty kicks in sharply once tile working set exceeds ~75% of unpinned L2
    l2_spill_ratio = max(0.0, (tile_ws_mb / (0.75 * effective_l2_mb)) - 1.0)
    prefill_score = compute_util / (1.0 + 0.65 * l2_spill_ratio)

    # --- 2. Burst decode + speculative tree verification (roofline model) ---
    # Base weight read per decode step (~8.0 GB active FP4/FP8 MoE footprint per step)
    active_weights_gb = 7.5
    base_step_ms = (active_weights_gb / spec.bandwidth_gb_s) * 1000.0
    # Launch/host overhead amortized across burst_k tokens
    launch_overhead_ms = 0.42 if not spec.is_unified_memory else 0.25
    # Speculative burst acceptance decays gently with burst_k (more steeply when slow draft)
    accept_per_step = 0.86 if not spec.is_unified_memory else 0.78
    expected_burst_tokens = sum(accept_per_step**i for i in range(burst_k))
    # On bandwidth-starved UMA, drafting too far ahead adds linear draft+sync overhead
    draft_step_ms = 0.55 * (active_weights_gb * 0.07 / spec.bandwidth_gb_s) * 1000.0
    burst_total_ms = (
        base_step_ms
        + launch_overhead_ms
        + (burst_k - 1) * (draft_step_ms + 0.22 * base_step_ms * (0.35 if spec.bandwidth_gb_s > 1000 else 0.85))
    )
    burst_tok_s = (expected_burst_tokens / max(1e-6, burst_total_ms)) * 1000.0

    # Tree speculation: expected accepted tokens grows sublinearly with log2(tree_budget)
    tree_gain_tokens = 1.0 + 0.72 * math.log2(float(tree_budget))
    # Verification cost: compute + KV cache traffic + L2 spill for tree nodes
    tree_kv_mb = tree_budget * (kv_target * 0.0022)
    tree_l2_spill = max(0.0, (tree_kv_mb / max(1.0, effective_l2_mb)) - 0.85)
    tree_verify_ms = (
        base_step_ms
        + (tree_budget * 0.35 / spec.compute_tflops_fp8) * 1000.0
        + (tree_kv_mb / 1024.0 / spec.bandwidth_gb_s) * 1000.0 * (1.0 + 1.8 * tree_l2_spill)
        + 0.12 * tree_budget * (0.18 if spec.bandwidth_gb_s > 1000 else 0.65)
    )
    tree_tok_s = (tree_gain_tokens / max(1e-6, tree_verify_ms)) * 1000.0

    # --- 3. UVA prefetch & L2 pinning efficiency ---
    if spec.is_unified_memory:
        # On UMA (DGX Spark), zero PCIe copy exists; large prefetch buffers only waste BW/L2
        uva_eff = 1.0 / (1.0 + 0.018 * max(0.0, uva_mb - 6.0))
        # Optimal L2 pin fraction is smaller on 24 MB L2 (~0.15)
        l2_hit_gain = 0.22 * (1.0 - math.exp(-l2_pin / 0.10))
        l2_starve_pen = 0.95 * max(0.0, l2_pin - 0.16) ** 1.35
    else:
        # On discrete RTX 5090 (PCIe 64 GB/s vs GDDR7 1792 GB/s), larger prefetch hides DMA latency
        # up to ~32-40 MB before diminishing returns and VRAM contention
        dma_hide = 1.0 - math.exp(-uva_mb / 14.0)
        staging_pen = 0.0045 * max(0.0, uva_mb - 36.0)
        uva_eff = max(0.2, dma_hide - staging_pen)
        # Optimal L2 pin fraction is larger on 96 MB L2 (~0.30-0.35)
        l2_hit_gain = 0.34 * (1.0 - math.exp(-l2_pin / 0.16))
        l2_starve_pen = 0.85 * max(0.0, l2_pin - 0.34) ** 1.4

    l2_eff = max(0.5, 1.0 + l2_hit_gain - l2_starve_pen)

    # --- 4. KV compaction & Convo/Library folding budgets ---
    # Estimated KV footprint at kv_target (FP8 KV ~ 0.32 MB/token for full 32B/70B class model)
    kv_gb = (kv_target + kv_margin) * 0.00034 + (uva_mb / 1024.0) * 4.0
    vram_ok = kv_gb <= spec.kv_budget_soft_gb

    # Structural validity & IQ guardrails
    iq_ok = True
    if kv_sink + kv_recent > kv_target - 256:
        iq_ok = False
    if convo_z2 <= convo_min + 500:
        iq_ok = False
    if kv_sink < 32 or kv_recent < 1024:
        iq_ok = False

    # KV read latency per token scales with kv_target / bandwidth
    kv_read_ms = ((kv_target * 0.00034) / spec.bandwidth_gb_s) * 1000.0
    # Compaction overhead grows when rolling margin is tiny (frequent compaction),
    # while oversized margin wastes fast CUDAGraph bucket headroom before compacting.
    compaction_freq_pen = 0.08 * (256.0 / max(64.0, float(kv_margin)))
    margin_slack_pen = 0.16 * (float(kv_margin) / 1024.0)
    # Context retention quality improves with kv_sink (up to ~64 on 5090, ~128 on Spark)
    # and kv_recent (up to ~2048-3072), while excess target_len hurts decode speed
    sink_opt = 64.0 if not spec.is_unified_memory else 128.0
    sink_util = 1.0 - 0.08 * abs(math.log2(max(32.0, float(kv_sink)) / sink_opt))
    recent_opt = 2048.0 if not spec.is_unified_memory else 3072.0
    recent_util = 1.0 - 0.10 * abs((kv_recent - recent_opt) / 2048.0)

    # Folding thresholds: earlier folding compresses better on tight-VRAM 5090;
    # on 128 GB Spark, keeping more verbatim before folding preserves nuance while staying bounded
    convo_opt = 2500.0 if not spec.is_unified_memory else 4000.0
    z2_opt = 5000.0 if not spec.is_unified_memory else 7000.0
    lib_opt = 2000.0 if not spec.is_unified_memory else 3500.0

    fold_compression_gain = (
        0.35 * max(0.0, 1.0 - (kv_target + 0.5 * kv_margin) / 8192.0)
        + 0.25 * max(0.0, 1.0 - abs(convo_min - convo_opt) / 6000.0)
        + 0.20 * max(0.0, 1.0 - abs(convo_z2 - z2_opt) / 6000.0)
        + 0.20 * max(0.0, 1.0 - abs(lib_max - lib_opt) / 5000.0)
    )

    # Normalize decode throughput relative to nominal silicon rate
    norm_decode = (
        0.45 * (burst_tok_s / max(1.0, spec.nominal_decode_tok_s))
        + 0.55 * (tree_tok_s / max(1.0, spec.nominal_decode_tok_s))
    )
    kv_speed_factor = 1.0 / (1.0 + 0.14 * kv_read_ms + compaction_freq_pen + margin_slack_pen)
    speed_gain = (
        0.32 * prefill_score
        + 0.34 * norm_decode
        + 0.16 * uva_eff
        + 0.18 * (l2_eff * kv_speed_factor * sink_util * recent_util)
    )

    # Synthetic parity error reflects excessive compaction / starving sink or recent window
    parity_err = 0.002 + 0.004 * max(0.0, (1536.0 - kv_recent) / 1536.0) + 0.003 * max(
        0.0, (64.0 - kv_sink) / 64.0
    )

    return {
        "speed_gain": round(float(speed_gain), 6),
        "compression_gain": round(float(fold_compression_gain), 6),
        "iq_ok": bool(iq_ok),
        "vram_ok": bool(vram_ok),
        "parity_err": round(float(parity_err), 6),
        "kv_gb": round(float(kv_gb), 4),
        "burst_tok_s": round(float(burst_tok_s), 3),
        "tree_tok_s": round(float(tree_tok_s), 3),
        "prefill_score": round(float(prefill_score), 6),
        "uva_eff": round(float(uva_eff), 6),
        "l2_eff": round(float(l2_eff), 6),
    }


# =============================================================================
# 5. Unified Online AdaptiveConstantLearner Engine
# =============================================================================


class AdaptiveConstantLearner:
    """Fast-learning online optimizer for HELIX constants with hard rollback gates.

    Features:
      - O(1) zero-overhead hot reads via flat in-memory champion caches.
      - Contextual Discounted UCB1 + Coordinate/CMA-lite perturbation search.
      - Hard IQ / VRAM / parity-error rollback gate (`rollback_count += 1`).
      - Strict measured improvement promotion rule (`promotion_count += 1`).
      - Atomic profile-scoped JSON persistence + append-only JSONL audit log.
      - Fast real empirical self-calibration (`run_fast_calibration`).
    """

    def __init__(
        self,
        state_dir: str | Path | None = None,
        *,
        profile: str = "auto",
        device_name: str | None = None,
        speed_weight: float = 0.60,
        compression_weight: float = 0.40,
        discount_gamma: float = 0.95,
        exploration_c: float = 0.65,
        promote_min_delta: float = 1e-6,
        safety_cooldown_steps: int = 3,
        seed: int = 20261210,
        auto_load: bool = True,
    ) -> None:
        self.profile: str = detect_silicon_profile(profile, device_name=device_name)
        self.silicon: SiliconSpec = get_silicon_spec(self.profile)
        self.state_dir: Path | None = Path(state_dir) if state_dir is not None else None

        self.speed_weight: float = float(speed_weight)
        self.compression_weight: float = float(compression_weight)
        self.discount_gamma: float = min(0.999, max(0.5, float(discount_gamma)))
        self.exploration_c: float = max(0.05, float(exploration_c))
        self.promote_min_delta: float = max(0.0, float(promote_min_delta))
        self.safety_cooldown_steps: int = max(1, int(safety_cooldown_steps))

        self._rng = random.Random(seed)
        self._lock = threading.RLock()

        # Hot-path O(1) caches (plain dicts for zero-overhead reads)
        self._hot_cache: dict[str, int | float] = {
            spec.name: spec.default for spec in _SPECS_LIST
        }
        self._ctx_cache: dict[tuple[str, str], int | float] = {}

        # Per-(name, context_key) bandit + CMA-lite cells
        self._cells: dict[tuple[str, str], _ConstantCell] = {}
        self._pending_trials: dict[str, TrialProposal] = {}

        # Global counters & metadata
        self.rollback_count: int = 0
        self.promotion_count: int = 0
        self.total_observations: int = 0
        self.last_calibration: dict[str, Any] | None = None

        self._trial_seq: int = 0

        if auto_load and self.state_dir is not None:
            self.load()

    # -------------------------------------------------------------------------
    # Persistence paths
    # -------------------------------------------------------------------------

    @property
    def state_path(self) -> Path | None:
        if self.state_dir is None:
            return None
        return self.state_dir / f"learned_constants_{self.profile}.json"

    @property
    def audit_path(self) -> Path | None:
        if self.state_dir is None:
            return None
        return self.state_dir / "learned_constants_audit.jsonl"

    # -------------------------------------------------------------------------
    # O(1) Hot Read API
    # -------------------------------------------------------------------------

    def get(self, name: str, context: str | Mapping[str, Any] | None = None) -> int | float:
        """O(1) zero-overhead hot read of the current champion value."""
        if context is None:
            val = self._hot_cache.get(name)
            if val is not None:
                return val
            raise KeyError(f"Unknown learnable constant {name!r}")

        ctx_key = context if isinstance(context, str) else canonicalize_context(context)
        if ctx_key != "default":
            ctx_val = self._ctx_cache.get((name, ctx_key))
            if ctx_val is not None:
                return ctx_val
            if isinstance(context, str):
                norm_key = canonicalize_context(context)
                ctx_val = self._ctx_cache.get((name, norm_key))
                if ctx_val is not None:
                    return ctx_val
        val = self._hot_cache.get(name)
        if val is not None:
            return val
        raise KeyError(f"Unknown learnable constant {name!r}")

    def snapshot(self, context: str | Mapping[str, Any] | None = None) -> dict[str, int | float]:
        """Return a shallow dict of all current champion constants for `context`."""
        if context is None:
            return dict(self._hot_cache)
        ctx_key = canonicalize_context(context)
        out = dict(self._hot_cache)
        if ctx_key != "default":
            for (name, ck), val in self._ctx_cache.items():
                if ck == ctx_key:
                    out[name] = val
        return out

    # -------------------------------------------------------------------------
    # Cell management & Composite Reward
    # -------------------------------------------------------------------------

    def _get_or_create_cell(self, name: str, context_key: str) -> _ConstantCell:
        spec = get_constant_spec(name)
        key = (name, context_key)
        cell = self._cells.get(key)
        if cell is None:
            base_val = self._hot_cache.get(name, spec.default)
            init_sigma = max(0.15 * spec.span(), float(spec.step or 1e-3))
            cell = _ConstantCell(
                champion_value=base_val,
                champion_reward=0.0,
                cma_mean=float(base_val),
                cma_sigma=init_sigma,
            )
            self._cells[key] = cell
        return cell

    def compute_reward(self, speed_gain: float, compression_gain: float) -> float:
        """Compute scalar composite reward from `(speed_gain, compression_gain)`."""
        return (
            self.speed_weight * float(speed_gain)
            + self.compression_weight * float(compression_gain)
        )

    def _set_champion(self, name: str, context_key: str, value: int | float) -> None:
        if context_key == "default":
            self._hot_cache[name] = value
        else:
            self._ctx_cache[(name, context_key)] = value

    # -------------------------------------------------------------------------
    # Contextual Discounted UCB1 + Coordinate/CMA-lite Proposal
    # -------------------------------------------------------------------------

    def propose_trial(
        self,
        name: str,
        context: str | Mapping[str, Any] | None = None,
    ) -> TrialProposal:
        """Propose the next bounded candidate value via Discounted UCB1 + CMA-lite."""
        spec = get_constant_spec(name)
        ctx_key = canonicalize_context(context)

        with self._lock:
            cell = self._get_or_create_cell(name, ctx_key)
            step = cell.step_count
            anchors = spec.anchor_arms()

            # Ensure all anchor arms exist in the cell's bandit table
            for arm_val in anchors:
                ak = _arm_key(arm_val)
                if ak not in cell.arms:
                    cell.arms[ak] = _ArmStats(value=arm_val)

            # Decide strategy:
            # 1. Discrete choices -> pure Contextual Discounted UCB1
            # 2. Range constants -> explore unvisited anchors first, then alternate
            #    between UCB1 global search and Coordinate/CMA-lite local refinement
            unvisited = [
                a
                for a in cell.arms.values()
                if a.raw_pulls == 0 and a.cooldown_until_step <= step
            ]

            strategy = "ucb1"
            candidate: int | float = cell.champion_value

            if unvisited:
                # Explore unvisited anchor closest to champion or deterministic order
                chosen = unvisited[0]
                candidate = chosen.value
                strategy = "ucb1"
            elif spec.kind != "choice" and (step % 2 == 1):
                # Coordinate + CMA-lite local perturbation around cma_mean / champion
                strategy = "cma_perturb"
                center = 0.5 * float(cell.champion_value) + 0.5 * cell.cma_mean
                z = self._rng.gauss(0.0, 1.0)
                if abs(z) < 0.25:
                    z = float(cell.coord_sign) * 0.75
                raw_cand = center + z * cell.cma_sigma
                candidate = spec.clamp(raw_cand)

                # If clamped onto champion, take an explicit coordinate step
                if candidate == cell.champion_value:
                    step_delta = float(spec.step) if spec.step else max(0.05 * spec.span(), 1e-3)
                    alt = spec.clamp(float(cell.champion_value) + cell.coord_sign * step_delta)
                    if alt == cell.champion_value:
                        alt = spec.clamp(float(cell.champion_value) - cell.coord_sign * step_delta)
                    candidate = alt
                    strategy = "coord_step"
                cell.coord_sign *= -1

                # Respect safety cooldown if this perturbed value was recently rolled back
                ak = _arm_key(candidate)
                arm_stat = cell.arms.get(ak)
                if arm_stat is not None and arm_stat.cooldown_until_step > step:
                    strategy = "ucb1"
                    candidate = self._select_ucb1_arm(cell, step)
            else:
                strategy = "ucb1"
                candidate = self._select_ucb1_arm(cell, step)

            candidate = spec.clamp(candidate)
            self._trial_seq += 1
            trial_id = f"{self.profile}:{name}:{ctx_key}:{self._trial_seq}"
            proposal = TrialProposal(
                trial_id=trial_id,
                name=name,
                candidate_value=candidate,
                champion_value=cell.champion_value,
                context_key=ctx_key,
                strategy=strategy,
                profile=self.profile,
                proposed_at=time.time(),
            )
            self._pending_trials[trial_id] = proposal
            return proposal

    def _select_ucb1_arm(self, cell: _ConstantCell, step: int) -> int | float:
        eligible = [
            arm for arm in cell.arms.values() if arm.cooldown_until_step <= step
        ]
        if not eligible:
            return cell.champion_value

        total_pulls = sum(max(0.0, arm.discounted_pulls) for arm in eligible)
        log_total = math.log(max(1.0, total_pulls) + 1.0)

        best_arm = eligible[0]
        best_score = -float("inf")
        for arm in eligible:
            if arm.discounted_pulls <= 1e-9:
                score = float("inf")
            else:
                bonus = self.exploration_c * math.sqrt(log_total / arm.discounted_pulls)
                safety_pen = 0.25 * arm.safety_failures
                score = arm.mean_reward + bonus - safety_pen
            if score > best_score:
                best_score = score
                best_arm = arm
        return best_arm.value

    # -------------------------------------------------------------------------
    # Outcome Observation & Hard IQ/Safety Rollback Gate
    # -------------------------------------------------------------------------

    def observe_outcome(
        self,
        proposal_or_name: TrialProposal | str,
        outcome: TrialOutcome | None = None,
        *,
        candidate_value: int | float | None = None,
        context: str | Mapping[str, Any] | None = None,
        speed_gain: float = 0.0,
        compression_gain: float = 0.0,
        iq_ok: bool = True,
        vram_ok: bool = True,
        parity_err: float = 0.0,
        parity_tol: float = 1e-2,
        notes: str = "",
        persist: bool = True,
    ) -> ObservationResult:
        """Record a trial outcome, enforcing hard IQ/VRAM/parity rollback gates."""
        if isinstance(proposal_or_name, TrialProposal):
            name = proposal_or_name.name
            cand_raw = (
                proposal_or_name.candidate_value
                if candidate_value is None
                else candidate_value
            )
            ctx_key = (
                proposal_or_name.context_key
                if context is None
                else canonicalize_context(context)
            )
            trial_id = proposal_or_name.trial_id
        else:
            name = str(proposal_or_name)
            if candidate_value is None:
                raise ValueError("candidate_value is required when observing by constant name")
            cand_raw = candidate_value
            ctx_key = canonicalize_context(context)
            trial_id = ""

        spec = get_constant_spec(name)
        if outcome is not None:
            speed_gain = outcome.speed_gain
            compression_gain = outcome.compression_gain
            iq_ok = outcome.iq_ok
            vram_ok = outcome.vram_ok
            parity_err = outcome.parity_err
            parity_tol = outcome.parity_tol
            notes = outcome.notes or notes

        # Validate bounds & numeric finiteness (fail-closed!)
        bound_ok = spec.is_valid(cand_raw)
        cand_val = spec.clamp(cand_raw) if _is_finite_number(cand_raw) else spec.default

        metrics_finite = (
            _is_finite_number(speed_gain)
            and _is_finite_number(compression_gain)
            and _is_finite_number(parity_err)
            and _is_finite_number(parity_tol)
            and float(parity_err) >= 0.0
            and float(parity_tol) >= 0.0
        )

        # Hard IQ/safety gate check
        safety_reasons: list[str] = []
        if not bound_ok:
            safety_reasons.append("out_of_bounds")
        if not metrics_finite:
            safety_reasons.append("non_finite_metrics")
        if not bool(iq_ok):
            safety_reasons.append("iq_gate_failed")
        if not bool(vram_ok):
            safety_reasons.append("vram_gate_failed")
        if metrics_finite and float(parity_err) > float(parity_tol):
            safety_reasons.append(f"parity_err({parity_err:.6g}>{parity_tol:.6g})")

        with self._lock:
            if trial_id:
                self._pending_trials.pop(trial_id, None)

            cell = self._get_or_create_cell(name, ctx_key)
            cell.step_count += 1
            self.total_observations += 1

            ak = _arm_key(cand_val)
            if ak not in cell.arms:
                cell.arms[ak] = _ArmStats(value=cand_val)
            arm = cell.arms[ak]

            if safety_reasons:
                # IMMEDIATE REJECT & ROLLBACK — champion is untouched!
                cell.rollback_count += 1
                self.rollback_count += 1
                arm.raw_pulls += 1
                arm.safety_failures += 1
                arm.cooldown_until_step = cell.step_count + self.safety_cooldown_steps
                # Contract CMA step size toward safe champion
                min_sig = max(0.02 * spec.span(), float(spec.step or 1e-4))
                cell.cma_sigma = max(min_sig, cell.cma_sigma * 0.72)
                cell.cma_mean = 0.8 * float(cell.champion_value) + 0.2 * cell.cma_mean
                reason = "rollback:" + ",".join(safety_reasons)
                res = ObservationResult(
                    name=name,
                    context_key=ctx_key,
                    candidate_value=cand_val,
                    champion_value=cell.champion_value,
                    accepted=False,
                    promoted=False,
                    rolled_back=True,
                    reward=float("-inf"),
                    champion_reward=cell.champion_reward,
                    rollback_count=self.rollback_count,
                    promotion_count=self.promotion_count,
                    reason=reason,
                )
                self._append_audit(
                    event="reject_safety_rollback",
                    name=name,
                    context_key=ctx_key,
                    candidate_value=cand_val,
                    champion_value=cell.champion_value,
                    reward=None,
                    champion_reward=cell.champion_reward,
                    iq_ok=bool(iq_ok),
                    vram_ok=bool(vram_ok),
                    parity_err=float(parity_err) if _is_finite_number(parity_err) else None,
                    parity_tol=float(parity_tol) if _is_finite_number(parity_tol) else None,
                    reason=reason,
                    notes=notes,
                )
                if persist and self.state_dir is not None:
                    self.save()
                return res

            # Safe observation: discount existing arm stats and update selected arm
            reward = self.compute_reward(float(speed_gain), float(compression_gain))
            for other_arm in cell.arms.values():
                other_arm.discounted_pulls *= self.discount_gamma
                other_arm.discounted_reward *= self.discount_gamma

            arm.discounted_pulls += 1.0
            arm.discounted_reward += reward
            arm.raw_pulls += 1

            # If evaluating the current champion itself, update baseline reward honestly
            promoted = False
            reason = "observed_below_champion"
            if cand_val == cell.champion_value:
                if not cell.champion_calibrated:
                    cell.champion_reward = arm.mean_reward
                    cell.champion_calibrated = True
                    reason = "champion_baseline_calibrated"
                else:
                    cell.champion_reward = arm.mean_reward
                    reason = "champion_refreshed"
            else:
                # Promote ONLY on strict measured improvement over champion
                # (or when replacing an uncalibrated default that failed safety).
                effective_score = min(reward, arm.mean_reward) if arm.raw_pulls > 1 else reward
                champ_arm = cell.arms.get(_arm_key(cell.champion_value))
                replacing_unsafe_default = (
                    not cell.champion_calibrated
                    and champ_arm is not None
                    and champ_arm.safety_failures > 0
                )
                if replacing_unsafe_default or (
                    effective_score > cell.champion_reward + self.promote_min_delta
                ):
                    old_champ = cell.champion_value
                    cell.champion_value = cand_val
                    cell.champion_reward = arm.mean_reward
                    cell.champion_calibrated = True
                    cell.promotion_count += 1
                    self.promotion_count += 1
                    self._set_champion(name, ctx_key, cand_val)
                    promoted = True
                    reason = f"promoted:{old_champ}->{cand_val}"

                    # CMA-lite update: shift mean toward winning step & adapt sigma
                    delta = float(cand_val) - cell.cma_mean
                    cell.cma_mean = 0.65 * float(cand_val) + 0.35 * cell.cma_mean
                    norm_delta = delta / max(cell.cma_sigma, 1e-6)
                    cell.cma_path = 0.6 * cell.cma_path + 0.4 * norm_delta
                    max_sig = max(0.35 * spec.span(), float(spec.step or 1e-3))
                    min_sig = max(0.02 * spec.span(), float(spec.step or 1e-4))
                    if abs(cell.cma_path) > 0.7:
                        cell.cma_sigma = min(max_sig, cell.cma_sigma * 1.15)
                    else:
                        cell.cma_sigma = max(min_sig, cell.cma_sigma * 0.92)
                else:
                    # Slight CMA contraction when perturbation did not improve
                    min_sig = max(0.02 * spec.span(), float(spec.step or 1e-4))
                    cell.cma_sigma = max(min_sig, cell.cma_sigma * 0.90)

            self._append_audit(
                event="promote" if promoted else "observe",
                name=name,
                context_key=ctx_key,
                candidate_value=cand_val,
                champion_value=cell.champion_value,
                reward=round(reward, 6),
                champion_reward=round(cell.champion_reward, 6),
                iq_ok=True,
                vram_ok=True,
                parity_err=float(parity_err),
                parity_tol=float(parity_tol),
                reason=reason,
                notes=notes,
            )

            if persist and self.state_dir is not None and (promoted or reason == "champion_baseline_calibrated"):
                self.save()

            return ObservationResult(
                name=name,
                context_key=ctx_key,
                candidate_value=cand_val,
                champion_value=cell.champion_value,
                accepted=True,
                promoted=promoted,
                rolled_back=False,
                reward=reward,
                champion_reward=cell.champion_reward,
                rollback_count=self.rollback_count,
                promotion_count=self.promotion_count,
                reason=reason,
            )

    # -------------------------------------------------------------------------
    # Fast Empirical Self-Calibration (Real Math + Traces + Silicon Roofline)
    # -------------------------------------------------------------------------

    def run_fast_calibration(
        self,
        *,
        seed: int = 20261210,
        sigil_parity_tol: float = 0.045,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Run all 3 fast empirical calibration sweeps directly in Python.

        1. Sweeps `(K-1)+1` frame sizes `K in {5, 7, 9, 13, 17, 25, 33}` on real
           synthetic low-entropy vs high-entropy attention signals (measuring
           EXACT softmax output error with `ln(K-1)` bias vs compression ratio)
           to learn optimal `sigil_k_low_entropy`, `sigil_k_high_entropy`, and
           `sigil_entropy_split`.
        2. Sweeps loop-checker `(ngram_n, repeat_limit)` across looping vs clean
           normal prose/code traces to learn 100% precision / 100% recall
           zero-false-positive constants + profile-optimal `checker_lag_seconds`.
        3. Sweeps dual-silicon analytical memory/bandwidth cost models for
           `rtx5090_sm120a` vs `dgx_spark_sm121a` to learn optimal distinct
           runtime, KV compaction, and convo/library folding constants.
        """
        t0 = time.perf_counter()
        naive_snapshot = {spec.name: spec.default for spec in _SPECS_LIST}

        sigil_report = self._calibrate_sigil_frames(
            seed=seed,
            parity_tol=sigil_parity_tol,
        )
        checker_report = self._calibrate_lagged_checker()
        silicon_report = self._calibrate_silicon_knobs()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        learned_snapshot = self.snapshot()

        summary: dict[str, Any] = {
            "version": VERSION,
            "profile": self.profile,
            "silicon": self.silicon.display_name,
            "elapsed_ms": elapsed_ms,
            "sigil": sigil_report,
            "lagged_checker": checker_report,
            "silicon_model": silicon_report,
            "naive_defaults": naive_snapshot,
            "learned_constants": learned_snapshot,
            "objective_naive": round(
                sigil_report["naive_objective"]
                + checker_report["naive_objective"]
                + silicon_report["naive_objective"],
                6,
            ),
            "objective_learned": round(
                sigil_report["learned_objective"]
                + checker_report["learned_objective"]
                + silicon_report["learned_objective"],
                6,
            ),
            "promotion_count": self.promotion_count,
            "rollback_count": self.rollback_count,
        }
        summary["objective_improvement"] = round(
            summary["objective_learned"] - summary["objective_naive"], 6
        )

        with self._lock:
            self.last_calibration = summary
            self._append_audit(
                event="calibrate",
                name="*",
                context_key="default",
                candidate_value=None,
                champion_value=None,
                reward=summary["objective_learned"],
                champion_reward=summary["objective_naive"],
                iq_ok=True,
                vram_ok=True,
                parity_err=0.0,
                parity_tol=sigil_parity_tol,
                reason=f"fast_calibration_delta={summary['objective_improvement']:+.6f}",
                notes=f"elapsed_ms={elapsed_ms}",
            )
            if persist and self.state_dir is not None:
                self.save()
        return summary

    def _calibrate_sigil_frames(
        self,
        *,
        seed: int,
        parity_tol: float,
    ) -> dict[str, Any]:
        """Benchmark 1: Exact `(K-1)+1` softmax error vs compression sweep."""
        np = _np()
        rng = np.random.default_rng(seed)
        seq_len = 264  # cleanly tests K up to 33
        dim = 32
        n_queries = 16

        # Low-entropy coherent span (tight clusters + sparse outlier every ~19 tokens)
        q_lo, k_lo, v_lo, ent_lo = _synthesize_sigil_regime_np(
            rng=rng,
            seq_len=seq_len,
            dim=dim,
            n_queries=n_queries,
            within_cluster_std=0.035,
            drift_period=320.0,
            outlier_scale=1.10,
            outlier_period=19,
            secondary_outlier_prob=0.0,
        )
        exact_lo = _exact_attention_output_np(q_lo, k_lo, v_lo)
        exact_lo_norm = float(np.linalg.norm(exact_lo)) + 1e-12

        # High-entropy dense code/math span (faster local shift + denser outliers every ~7 tokens)
        q_hi, k_hi, v_hi, ent_hi = _synthesize_sigil_regime_np(
            rng=rng,
            seq_len=seq_len,
            dim=dim,
            n_queries=n_queries,
            within_cluster_std=0.085,
            drift_period=76.0,
            outlier_scale=1.15,
            outlier_period=7,
            secondary_outlier_prob=0.02,
        )
        exact_hi = _exact_attention_output_np(q_hi, k_hi, v_hi)
        exact_hi_norm = float(np.linalg.norm(exact_hi)) + 1e-12

        all_k = (5, 7, 9, 13, 17, 25, 33)
        low_sweep: dict[int, dict[str, Any]] = {}
        high_sweep: dict[int, dict[str, Any]] = {}

        def _eval_k(q_m: Any, k_m: Any, v_m: Any, ref_o: Any, ref_norm: float, k_val: int) -> dict[str, Any]:
            ck, cv, cb = sigil_k_minus_1_plus_1_fold_np(k_m, v_m, k_val)
            out_sigil = _exact_attention_output_np(q_m, ck, cv, cb)
            rel_err = float(np.linalg.norm(out_sigil - ref_o) / ref_norm)
            comp_ratio = float(k_m.shape[0]) / float(ck.shape[0])
            compression_gain = 1.0 - (1.0 / comp_ratio)
            # Speed gain from KV attention reduction minus tiny parity quality tax
            speed_gain = compression_gain * (1.0 - 2.0 * rel_err)
            return {
                "k": k_val,
                "parity_err": round(rel_err, 6),
                "compression_ratio": round(comp_ratio, 4),
                "compression_gain": round(compression_gain, 6),
                "speed_gain": round(speed_gain, 6),
                "passes_parity": rel_err <= parity_tol,
            }

        # Evaluate baseline defaults first so champion_reward reflects naive default
        lo_spec = CONSTANT_REGISTRY["sigil_k_low_entropy"]
        hi_spec = CONSTANT_REGISTRY["sigil_k_high_entropy"]
        naive_lo_m = _eval_k(q_lo, k_lo, v_lo, exact_lo, exact_lo_norm, int(lo_spec.default))
        naive_hi_m = _eval_k(q_hi, k_hi, v_hi, exact_hi, exact_hi_norm, int(hi_spec.default))

        # Calibrate low-entropy K (valid range 9..33)
        self.observe_outcome(
            "sigil_k_low_entropy",
            candidate_value=int(lo_spec.default),
            speed_gain=naive_lo_m["speed_gain"],
            compression_gain=naive_lo_m["compression_gain"],
            iq_ok=naive_lo_m["passes_parity"],
            vram_ok=True,
            parity_err=naive_lo_m["parity_err"],
            parity_tol=parity_tol,
            notes="sigil_low_entropy_baseline",
            persist=False,
        )
        for k_val in all_k:
            metrics = _eval_k(q_lo, k_lo, v_lo, exact_lo, exact_lo_norm, k_val)
            low_sweep[k_val] = metrics
            if lo_spec.is_valid(k_val) and k_val != int(lo_spec.default):
                self.observe_outcome(
                    "sigil_k_low_entropy",
                    candidate_value=k_val,
                    speed_gain=metrics["speed_gain"],
                    compression_gain=metrics["compression_gain"],
                    iq_ok=metrics["passes_parity"],
                    vram_ok=True,
                    parity_err=metrics["parity_err"],
                    parity_tol=parity_tol,
                    notes=f"sigil_low_entropy_sweep_K={k_val}",
                    persist=False,
                )

        # Calibrate high-entropy K (valid range 5..13)
        self.observe_outcome(
            "sigil_k_high_entropy",
            candidate_value=int(hi_spec.default),
            speed_gain=naive_hi_m["speed_gain"],
            compression_gain=naive_hi_m["compression_gain"],
            iq_ok=naive_hi_m["passes_parity"],
            vram_ok=True,
            parity_err=naive_hi_m["parity_err"],
            parity_tol=parity_tol,
            notes="sigil_high_entropy_baseline",
            persist=False,
        )
        for k_val in all_k:
            metrics = _eval_k(q_hi, k_hi, v_hi, exact_hi, exact_hi_norm, k_val)
            high_sweep[k_val] = metrics
            if hi_spec.is_valid(k_val) and k_val != int(hi_spec.default):
                self.observe_outcome(
                    "sigil_k_high_entropy",
                    candidate_value=k_val,
                    speed_gain=metrics["speed_gain"],
                    compression_gain=metrics["compression_gain"],
                    iq_ok=metrics["passes_parity"],
                    vram_ok=True,
                    parity_err=metrics["parity_err"],
                    parity_tol=parity_tol,
                    notes=f"sigil_high_entropy_sweep_K={k_val}",
                    persist=False,
                )

        # Calibrate sigil_entropy_split at midpoint between measured low/high entropy regimes
        split_spec = CONSTANT_REGISTRY["sigil_entropy_split"]
        ideal_split = 0.5 * (ent_lo + ent_hi)

        def _eval_split(thresh: float) -> tuple[float, float, bool]:
            # Separation margin + routing accuracy across low/high entropy distributions
            lo_ok = ent_lo < thresh
            hi_ok = ent_hi >= thresh
            margin = min(abs(thresh - ent_lo), abs(ent_hi - thresh))
            dist_from_mid = abs(thresh - ideal_split)
            iq = lo_ok and hi_ok
            sg = max(0.0, 0.80 - 1.2 * dist_from_mid + 0.5 * margin)
            cg = max(0.0, 0.70 - 1.0 * dist_from_mid)
            return sg, cg, iq

        base_sg, base_cg, base_iq = _eval_split(float(split_spec.default))
        self.observe_outcome(
            "sigil_entropy_split",
            candidate_value=float(split_spec.default),
            speed_gain=base_sg,
            compression_gain=base_cg,
            iq_ok=base_iq,
            vram_ok=True,
            parity_err=0.0,
            parity_tol=parity_tol,
            notes="sigil_entropy_split_baseline",
            persist=False,
        )
        for step_i in range(15):
            cand_s = split_spec.clamp(0.20 + 0.05 * step_i)
            if cand_s == split_spec.default:
                continue
            sg, cg, iq = _eval_split(float(cand_s))
            self.observe_outcome(
                "sigil_entropy_split",
                candidate_value=cand_s,
                speed_gain=sg,
                compression_gain=cg,
                iq_ok=iq,
                vram_ok=True,
                parity_err=0.0,
                parity_tol=parity_tol,
                notes=f"sigil_entropy_split_sweep={cand_s}",
                persist=False,
            )

        best_lo_k = int(self.get("sigil_k_low_entropy"))
        best_hi_k = int(self.get("sigil_k_high_entropy"))
        best_split = float(self.get("sigil_entropy_split"))

        naive_obj = (
            (self.compute_reward(naive_lo_m["speed_gain"], naive_lo_m["compression_gain"]) if naive_lo_m["passes_parity"] else -0.5)
            + (self.compute_reward(naive_hi_m["speed_gain"], naive_hi_m["compression_gain"]) if naive_hi_m["passes_parity"] else -0.5)
            + (self.compute_reward(base_sg, base_cg) if base_iq else -0.5)
        )
        learned_lo_m = low_sweep[best_lo_k]
        learned_hi_m = high_sweep[best_hi_k]
        lsg, lcg, _ = _eval_split(best_split)
        learned_obj = (
            self.compute_reward(learned_lo_m["speed_gain"], learned_lo_m["compression_gain"])
            + self.compute_reward(learned_hi_m["speed_gain"], learned_hi_m["compression_gain"])
            + self.compute_reward(lsg, lcg)
        )

        return {
            "measured_low_entropy": round(ent_lo, 4),
            "measured_high_entropy": round(ent_hi, 4),
            "parity_tol": parity_tol,
            "learned_k_low_entropy": best_lo_k,
            "learned_k_high_entropy": best_hi_k,
            "learned_entropy_split": best_split,
            "low_entropy_sweep": {str(k): v for k, v in low_sweep.items()},
            "high_entropy_sweep": {str(k): v for k, v in high_sweep.items()},
            "naive_objective": round(naive_obj, 6),
            "learned_objective": round(learned_obj, 6),
        }

    def _calibrate_lagged_checker(self) -> dict[str, Any]:
        """Benchmark 2: 100% precision / 100% recall loop-checker sweep."""
        looping_traces, clean_traces = _build_loop_checker_corpus()
        ngram_candidates = (4, 5, 6, 7, 8, 10, 12, 16)
        repeat_candidates = (3, 4, 5, 6, 7, 8)

        def _eval_pair(n_val: int, r_val: int) -> dict[str, Any]:
            tp = 0
            fn = 0
            fp = 0
            tn = 0
            detect_tokens: list[int] = []
            for _label, text in looping_traces:
                hit, trig_pos = detect_ngram_loop(text, n_val, r_val)
                if hit:
                    tp += 1
                    detect_tokens.append(trig_pos)
                else:
                    fn += 1
            for _label, text in clean_traces:
                hit, _ = detect_ngram_loop(text, n_val, r_val)
                if hit:
                    fp += 1
                else:
                    tn += 1

            precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            mean_trig = sum(detect_tokens) / float(len(detect_tokens)) if detect_tokens else 500.0
            # Faster detection (smaller mean_trig) -> higher speed_gain (fewer wasted tokens)
            speed_gain = max(0.0, 1.0 - mean_trig / 220.0)
            # Moderate n-gram + repeat margin provides robust safety buffer against false triggers
            margin_bonus = 0.04 * min(n_val, 8) / 8.0 + 0.04 * min(r_val, 5) / 5.0
            comp_gain = max(0.0, speed_gain * 0.75 + margin_bonus)
            perfect = (fp == 0) and (fn == 0)
            return {
                "ngram_n": n_val,
                "repeat_limit": r_val,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "fp": fp,
                "fn": fn,
                "mean_trigger_tokens": round(mean_trig, 2),
                "speed_gain": round(speed_gain, 6),
                "compression_gain": round(comp_gain, 6),
                "perfect": perfect,
            }

        naive_n = int(CONSTANT_REGISTRY["checker_ngram_n"].default)
        naive_r = int(CONSTANT_REGISTRY["checker_repeat_limit"].default)
        naive_pair = _eval_pair(naive_n, naive_r)

        best_pair: dict[str, Any] | None = None
        best_score = -float("inf")
        perfect_pairs: list[dict[str, Any]] = []

        for n_val in ngram_candidates:
            for r_val in repeat_candidates:
                m = _eval_pair(n_val, r_val)
                if m["perfect"]:
                    perfect_pairs.append(m)
                    sc = self.compute_reward(m["speed_gain"], m["compression_gain"])
                    if sc > best_score:
                        best_score = sc
                        best_pair = m

        # Feed baseline + best pair + representative unsafe control through learner gates
        self.observe_outcome(
            "checker_ngram_n",
            candidate_value=naive_n,
            speed_gain=naive_pair["speed_gain"],
            compression_gain=naive_pair["compression_gain"],
            iq_ok=naive_pair["perfect"],
            vram_ok=True,
            parity_err=0.0 if naive_pair["perfect"] else 1.0,
            parity_tol=0.0,
            notes="checker_ngram_baseline",
            persist=False,
        )
        self.observe_outcome(
            "checker_repeat_limit",
            candidate_value=naive_r,
            speed_gain=naive_pair["speed_gain"],
            compression_gain=naive_pair["compression_gain"],
            iq_ok=naive_pair["perfect"],
            vram_ok=True,
            parity_err=0.0 if naive_pair["perfect"] else 1.0,
            parity_tol=0.0,
            notes="checker_repeat_baseline",
            persist=False,
        )

        if best_pair is not None:
            for n_val in ngram_candidates:
                m = _eval_pair(n_val, best_pair["repeat_limit"])
                if n_val != naive_n:
                    self.observe_outcome(
                        "checker_ngram_n",
                        candidate_value=n_val,
                        speed_gain=m["speed_gain"],
                        compression_gain=m["compression_gain"],
                        iq_ok=m["perfect"],
                        vram_ok=True,
                        parity_err=0.0 if m["perfect"] else 1.0,
                        parity_tol=0.0,
                        notes=f"checker_ngram_sweep={n_val}",
                        persist=False,
                    )
            chosen_n = int(self.get("checker_ngram_n"))
            for r_val in repeat_candidates:
                m = _eval_pair(chosen_n, r_val)
                if r_val != naive_r:
                    self.observe_outcome(
                        "checker_repeat_limit",
                        candidate_value=r_val,
                        speed_gain=m["speed_gain"],
                        compression_gain=m["compression_gain"],
                        iq_ok=m["perfect"],
                        vram_ok=True,
                        parity_err=0.0 if m["perfect"] else 1.0,
                        parity_tol=0.0,
                        notes=f"checker_repeat_sweep={r_val}",
                        persist=False,
                    )

        # Calibrate checker_lag_seconds based on silicon nominal decode token rate:
        # target ~90-100 tokens per check window so loop checks amortize overhead
        # while catching stalls quickly (RTX 5090 ~145 tok/s -> ~0.6-0.7s, Spark ~34 tok/s -> ~1.6-1.8s)
        lag_spec = CONSTANT_REGISTRY["checker_lag_seconds"]
        target_tokens_per_check = 95.0 if not self.silicon.is_unified_memory else 58.0
        ideal_lag = lag_spec.clamp(target_tokens_per_check / self.silicon.nominal_decode_tok_s)

        def _eval_lag(lag_s: float) -> tuple[float, float, bool]:
            tokens_window = lag_s * self.silicon.nominal_decode_tok_s
            # Too few tokens (< 24) means wasted checks before n-grams even form
            if tokens_window < 24.0:
                return 0.0, 0.0, False
            # Balance quick catch latency vs low CPU polling overhead
            overhead_pen = 0.14 / max(0.4, lag_s)
            delay_pen = 0.0028 * max(0.0, tokens_window - target_tokens_per_check)
            under_pen = 0.0045 * max(0.0, target_tokens_per_check - tokens_window)
            sg = max(0.0, 0.92 - overhead_pen - delay_pen - under_pen)
            cg = max(0.0, 0.85 - 0.5 * delay_pen - 0.5 * under_pen)
            return sg, cg, True

        naive_lag = float(lag_spec.default)
        n_lsg, n_lcg, n_liq = _eval_lag(naive_lag)
        self.observe_outcome(
            "checker_lag_seconds",
            candidate_value=naive_lag,
            speed_gain=n_lsg,
            compression_gain=n_lcg,
            iq_ok=n_liq,
            vram_ok=True,
            parity_err=0.0,
            parity_tol=0.01,
            notes="checker_lag_baseline",
            persist=False,
        )
        for idx in range(22):
            cand_lag = lag_spec.clamp(0.4 + 0.1 * idx)
            if cand_lag == naive_lag:
                continue
            lsg, lcg, liq = _eval_lag(float(cand_lag))
            self.observe_outcome(
                "checker_lag_seconds",
                candidate_value=cand_lag,
                speed_gain=lsg,
                compression_gain=lcg,
                iq_ok=liq,
                vram_ok=True,
                parity_err=0.0,
                parity_tol=0.01,
                notes=f"checker_lag_sweep={cand_lag}",
                persist=False,
            )

        learned_n = int(self.get("checker_ngram_n"))
        learned_r = int(self.get("checker_repeat_limit"))
        learned_lag = float(self.get("checker_lag_seconds"))
        learned_pair = _eval_pair(learned_n, learned_r)
        l_lsg, l_lcg, _ = _eval_lag(learned_lag)

        naive_obj = (
            (self.compute_reward(naive_pair["speed_gain"], naive_pair["compression_gain"]) if naive_pair["perfect"] else -1.0)
            + (self.compute_reward(n_lsg, n_lcg) if n_liq else -1.0)
        )
        learned_obj = (
            self.compute_reward(learned_pair["speed_gain"], learned_pair["compression_gain"])
            + self.compute_reward(l_lsg, l_lcg)
        )

        return {
            "learned_ngram_n": learned_n,
            "learned_repeat_limit": learned_r,
            "learned_lag_seconds": learned_lag,
            "ideal_lag_seconds": ideal_lag,
            "precision": learned_pair["precision"],
            "recall": learned_pair["recall"],
            "false_positives": learned_pair["fp"],
            "false_negatives": learned_pair["fn"],
            "mean_trigger_tokens": learned_pair["mean_trigger_tokens"],
            "perfect_candidate_count": len(perfect_pairs),
            "naive_objective": round(naive_obj, 6),
            "learned_objective": round(learned_obj, 6),
        }

    def _calibrate_silicon_knobs(self) -> dict[str, Any]:
        """Benchmark 3: Coordinate sweep over dual-silicon analytical roofline model."""
        knob_order: tuple[str, ...] = (
            "prefill_chunk_size",
            "burst_decode_k",
            "tree_spec_budget",
            "taurus_uva_prefetch_mb",
            "l2_pin_fraction",
            "kv_sink_tokens",
            "kv_recent_tokens",
            "kv_target_len",
            "kv_rolling_trigger_margin",
            "convo_fold_min_tokens",
            "convo_z2_trigger_tokens",
            "library_inline_max_tokens",
        )

        naive_cfg = {k: CONSTANT_REGISTRY[k].default for k in knob_order}
        naive_eval = evaluate_silicon_cost_model(self.profile, naive_cfg)
        naive_obj = (
            self.compute_reward(float(naive_eval["speed_gain"]), float(naive_eval["compression_gain"]))
            if (naive_eval["iq_ok"] and naive_eval["vram_ok"])
            else -1.0
        )

        working_cfg = dict(naive_cfg)
        # 2 coordinate-ascent passes so coupled knobs (e.g. l2_pin_fraction <-> prefill_chunk_size,
        # kv_recent_tokens <-> kv_target_len, convo_fold_min <-> convo_z2) converge cleanly.
        for pass_idx in range(2):
            for name in knob_order:
                spec = CONSTANT_REGISTRY[name]
                if spec.kind == "choice":
                    assert spec.choices is not None
                    candidates: list[int | float] = list(spec.choices)
                else:
                    assert spec.min_val is not None and spec.max_val is not None
                    step = float(spec.step) if spec.step else (spec.span() / 8.0)
                    candidates = []
                    val = float(spec.min_val)
                    while val <= float(spec.max_val) + 1e-9:
                        c = spec.clamp(val)
                        if c not in candidates:
                            candidates.append(c)
                        val += step

                # Record current baseline first on pass 0
                cur_val = working_cfg[name]
                if pass_idx == 0:
                    cur_eval = evaluate_silicon_cost_model(self.profile, working_cfg)
                    self.observe_outcome(
                        name,
                        candidate_value=cur_val,
                        speed_gain=float(cur_eval["speed_gain"]),
                        compression_gain=float(cur_eval["compression_gain"]),
                        iq_ok=bool(cur_eval["iq_ok"]),
                        vram_ok=bool(cur_eval["vram_ok"]),
                        parity_err=float(cur_eval["parity_err"]),
                        parity_tol=0.015,
                        notes=f"silicon_baseline_{self.profile}",
                        persist=False,
                    )

                for cand in candidates:
                    if cand == working_cfg[name]:
                        continue
                    trial_cfg = dict(working_cfg)
                    trial_cfg[name] = cand
                    ev = evaluate_silicon_cost_model(self.profile, trial_cfg)
                    res = self.observe_outcome(
                        name,
                        candidate_value=cand,
                        speed_gain=float(ev["speed_gain"]),
                        compression_gain=float(ev["compression_gain"]),
                        iq_ok=bool(ev["iq_ok"]),
                        vram_ok=bool(ev["vram_ok"]),
                        parity_err=float(ev["parity_err"]),
                        parity_tol=0.015,
                        notes=f"silicon_sweep_p{pass_idx}_{self.profile}",
                        persist=False,
                    )
                    if res.promoted:
                        working_cfg[name] = res.champion_value

        final_cfg = {k: self.get(k) for k in knob_order}
        final_eval = evaluate_silicon_cost_model(self.profile, final_cfg)
        learned_obj = self.compute_reward(
            float(final_eval["speed_gain"]), float(final_eval["compression_gain"])
        )

        return {
            "profile": self.profile,
            "naive_metrics": naive_eval,
            "learned_metrics": final_eval,
            "learned_knobs": final_cfg,
            "naive_objective": round(naive_obj, 6),
            "learned_objective": round(learned_obj, 6),
        }

    # -------------------------------------------------------------------------
    # Atomic JSON Persistence & Append-Only Audit Log
    # -------------------------------------------------------------------------

    def save(self) -> Path | None:
        """Atomically persist learned state to `<state_dir>/learned_constants_<profile>.json`."""
        target = self.state_path
        if target is None:
            return None

        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": VERSION,
                "profile": self.profile,
                "saved_at": round(time.time(), 6),
                "rollback_count": self.rollback_count,
                "promotion_count": self.promotion_count,
                "total_observations": self.total_observations,
                "champions": dict(self._hot_cache),
                "context_champions": {
                    f"{name}::{ctx_key}": val
                    for (name, ctx_key), val in sorted(self._ctx_cache.items())
                },
                "cells": {
                    f"{name}::{ctx_key}": cell.to_dict()
                    for (name, ctx_key), cell in sorted(self._cells.items())
                },
                "last_calibration": self.last_calibration,
            }
            encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            tmp_name = f"{target.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            tmp_path = target.parent / tmp_name
            try:
                with open(tmp_path, "wb") as fh:
                    fh.write(encoded)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, target)
            except Exception:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                raise
            # Keep process-wide drop-in reader cache synchronized with saved state
            if self.state_dir is not None:
                cache_key = (str(self.state_dir.resolve()), self.profile)
                with _LEARNER_CACHE_LOCK:
                    _LEARNER_CACHE[cache_key] = self
            return target

    def load(self) -> bool:
        """Load persisted profile state if present. Returns True if loaded cleanly."""
        target = self.state_path
        if target is None or not target.is_file():
            return False

        try:
            raw = target.read_text(encoding="utf-8")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                return False
        except (OSError, ValueError):
            return False

        with self._lock:
            self.rollback_count = max(0, int(payload.get("rollback_count", 0)))
            self.promotion_count = max(0, int(payload.get("promotion_count", 0)))
            self.total_observations = max(0, int(payload.get("total_observations", 0)))
            self.last_calibration = (
                payload.get("last_calibration")
                if isinstance(payload.get("last_calibration"), dict)
                else None
            )

            champions = payload.get("champions", {})
            if isinstance(champions, Mapping):
                for name, spec in CONSTANT_REGISTRY.items():
                    if name in champions:
                        try:
                            self._hot_cache[name] = spec.clamp(champions[name])
                        except (ValueError, TypeError):
                            self._hot_cache[name] = spec.default

            self._ctx_cache.clear()
            ctx_champs = payload.get("context_champions", {})
            if isinstance(ctx_champs, Mapping):
                for compound, val in ctx_champs.items():
                    if "::" not in str(compound):
                        continue
                    name, ctx_key = str(compound).split("::", 1)
                    spec = CONSTANT_REGISTRY.get(name)
                    if spec is None:
                        continue
                    try:
                        self._ctx_cache[(name, ctx_key)] = spec.clamp(val)
                    except (ValueError, TypeError):
                        continue

            self._cells.clear()
            cells_raw = payload.get("cells", {})
            if isinstance(cells_raw, Mapping):
                for compound, cdata in cells_raw.items():
                    if "::" not in str(compound) or not isinstance(cdata, Mapping):
                        continue
                    name, ctx_key = str(compound).split("::", 1)
                    spec = CONSTANT_REGISTRY.get(name)
                    if spec is None:
                        continue
                    cell = _ConstantCell.from_dict(cdata, spec)
                    self._cells[(name, ctx_key)] = cell
                    self._set_champion(name, ctx_key, cell.champion_value)

            return True

    def _append_audit(
        self,
        *,
        event: str,
        name: str,
        context_key: str,
        candidate_value: int | float | None,
        champion_value: int | float | None,
        reward: float | None,
        champion_reward: float | None,
        iq_ok: bool,
        vram_ok: bool,
        parity_err: float | None,
        parity_tol: float | None,
        reason: str,
        notes: str = "",
    ) -> None:
        audit = self.audit_path
        if audit is None:
            return
        try:
            audit.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "ts": round(time.time(), 6),
                "profile": self.profile,
                "event": event,
                "name": name,
                "context_key": context_key,
                "candidate": candidate_value,
                "champion": champion_value,
                "reward": reward,
                "champion_reward": champion_reward,
                "iq_ok": iq_ok,
                "vram_ok": vram_ok,
                "parity_err": parity_err,
                "parity_tol": parity_tol,
                "rollback_count": self.rollback_count,
                "promotion_count": self.promotion_count,
                "reason": reason,
                "notes": notes,
            }
            line = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
            with open(audit, "ab") as fh:
                fh.write(line)
                fh.flush()
        except OSError:
            # Never break runtime inference if audit disk is read-only
            pass


# =============================================================================
# 6. Drop-In 1-Line Helper (`get_learned_constant`)
# =============================================================================

_LEARNER_CACHE_LOCK = threading.Lock()
_LEARNER_CACHE: dict[tuple[str, str], AdaptiveConstantLearner] = {}


def clear_learned_constant_cache() -> None:
    """Clear the in-process cached `AdaptiveConstantLearner` instances."""
    with _LEARNER_CACHE_LOCK:
        _LEARNER_CACHE.clear()


def _get_cached_learner(
    state_dir: str | Path | None,
    profile: str,
) -> AdaptiveConstantLearner:
    resolved_profile = detect_silicon_profile(profile)
    dir_key = str(Path(state_dir).resolve()) if state_dir is not None else ""
    cache_key = (dir_key, resolved_profile)

    learner = _LEARNER_CACHE.get(cache_key)
    if learner is not None:
        return learner

    with _LEARNER_CACHE_LOCK:
        learner = _LEARNER_CACHE.get(cache_key)
        if learner is None:
            learner = AdaptiveConstantLearner(
                state_dir=state_dir,
                profile=resolved_profile,
                auto_load=True,
            )
            _LEARNER_CACHE[cache_key] = learner
        return learner


def get_learned_constant(
    name: str,
    *,
    default: int | float | None = None,
    state_dir: str | Path | None = None,
    profile: str = "auto",
    context: str | Mapping[str, Any] | None = None,
) -> int | float:
    """Drop-in 1-line O(1) reader for any learned HELIX constant.

    Reads the profile-scoped learned champion if persisted under `state_dir`,
    falling back safely to `default` (if supplied) or the registry default.
    Never raises on I/O errors or corrupt state files.
    """
    if name not in CONSTANT_REGISTRY:
        if default is not None:
            return default
        raise KeyError(f"Unknown learnable constant {name!r}")

    try:
        learner = _get_cached_learner(state_dir, profile)
        if state_dir is None and default is not None:
            # No state_dir configured -> honor caller's explicit fallback if provided
            return CONSTANT_REGISTRY[name].clamp(default)
        # If state_dir was passed but no persisted state exists yet and caller supplied default,
        # honor caller's default while still clamping to spec bounds
        if (
            state_dir is not None
            and default is not None
            and learner.state_path is not None
            and not learner.state_path.is_file()
        ):
            return CONSTANT_REGISTRY[name].clamp(default)
        return learner.get(name, context=context)
    except (OSError, ValueError, TypeError):
        if default is not None:
            return default
        return CONSTANT_REGISTRY[name].default


__all__ = [
    "AdaptiveConstantLearner",
    "CONSTANT_REGISTRY",
    "ConstantSpec",
    "ObservationResult",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "SILICON_SPECS",
    "SUPPORTED_PROFILES",
    "SiliconSpec",
    "TrialOutcome",
    "TrialProposal",
    "VERSION",
    "canonicalize_context",
    "clear_learned_constant_cache",
    "detect_ngram_loop",
    "detect_silicon_profile",
    "evaluate_silicon_cost_model",
    "get_constant_spec",
    "get_learned_constant",
    "get_silicon_spec",
    "list_constant_specs",
    "sigil_k_minus_1_plus_1_fold_np",
]
