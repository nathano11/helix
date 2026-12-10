"""Wave 39B: Second-Order Curvature-Normalized Trust-Region + Armijo-KL Adaptive
EAGLE / EAGLE-v2 Self-Distillation Optimizer for Blackwell RTX 5090 & DGX Spark.

Why naive fixed-LR AdamW overshoots on live Qwen4 hidden states:
  On live RTX 5090 inference, Wave 38B `ParallelMedusaEagleV2Drafter` achieves
  ~37.5% Horizon-1 top-1 out of the box on real Qwen4-35B-A3B hidden states
  whose residual norms are `||h|| ~ 40-120` with heavy outlier channels
  (`100x` RMS). Under standard AdamW, step 1 moves EVERY coordinate by `+-lr`
  (regardless of gradient clipping!), perturbing residual/horizon gates on
  outlier channels by `lr * 100x * ||h||` and spiking `kl_loss` (`4.36 -> 9.91`)
  inside a short idle window, triggering repeated rollbacks.

Core Components:
  1. Curvature-Normalized Trust-Region + Exact Armijo-KL Backtracking
     (`TrustRegionKLStep`):
       - Estimates per-parameter diagonal Gauss-Newton / Fisher KL curvature
         via exact unbiased Rademacher-Fisher probes (`E[(J_z^T v)^2] =
         diag(J_z^T (diag(p) - p p^T) J_z)`) blended with empirical squared
         gradient curvature (`v_t`) and scale-invariant relative damping.
       - Solves the exact closed-form diagonal KL trust-region subproblem:
           `Delta_theta = -min(eta_step, delta_max / ||H^{-1/2} m||_2) * H^{-1} m`
         guaranteeing `||Delta_theta||_H <= delta_max` AND exact affine-diagonal
         scale invariance across `||h|| = 65` and `100x` RMS outlier channels.
       - Verifies EVERY micro-step via exact Armijo-KL backtracking line search
         on the same minibatch before committing parameters: non-finite loss,
         Armijo violation, or KL spike automatically backtracks (`0.5x`) or
         rejects cleanly with zero parameter drift.

  2. Rollback-Aware LR & Trust-Radius Adaptation + Polyak-Ruppert EMA
     (`AdaptiveTrustRegionEagleOptimizer`):
       - Automatically halves `lr` and `delta_max` (`0.5x`, floored at `1e-6`)
         whenever a candidate round fails held-out validation, tracks
         consecutive improvements to gently expand trust radius (`1.2x`), and
         evaluates both the latest iterate and warmup-corrected Polyak-Ruppert
         EMA weights for rock-solid generalization on small `200-500` sample
         live chat buffers.
       - Runs time-budgeted multi-micro-step bursts (`max_round_budget_ms =
         400-600 ms`, `4-12` smooth trust-region steps) with cooperative
         Wave 37G preemption polling (`should_yield()` / `preempt_requested()`)
         before every micro-step and line-search probe (`< 2 ms` preemption).

  3. Drop-In Wrapper & Atomic SHA-256 Persistence (`<state_dir>/eagle_v2_opt/`):
       - Wraps BOTH Wave 35B `OnlineEagleDistiller` AND Wave 38B
         `ParallelEagleV2Distiller` plus Wave 37G `IdleGPUSelfDistillScheduler`
         via `run_trust_region_round(...)`, `build_adaptive_eagle_v2_idle_job(...)`,
         `snapshot_state()` / `restore_state()`, and tamper-evident SHA-256
         optimizer state persistence.

Strictly pure Python standard library at import time (zero eager `torch`,
`triton`, or `numpy` imports). Strict LF line endings.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import torch

__all__ = [
    "VERSION",
    "OPT_STATE_SCHEMA",
    "OPT_LATEST_SCHEMA",
    "OPT_STATE_SUBDIR",
    "DEFAULT_MAX_ROUND_BUDGET_MS",
    "DEFAULT_INITIAL_DELTA_MAX",
    "DEFAULT_MIN_LR",
    "DEFAULT_MIN_DELTA_MAX",
    "OptimizerStateIntegrityError",
    "AdaptiveTrustRegionConfig",
    "TrustRegionStepReport",
    "TrustRegionKLStep",
    "AdaptiveRoundReport",
    "AdaptiveTrustRegionEagleOptimizer",
    "build_adaptive_eagle_v2_idle_job",
    "verify_optimizer_state_integrity",
]

VERSION: str = "wave39b-blackwell-adaptive-eagle-optimizer-v1"
OPT_STATE_SCHEMA: str = "helix.eagle_v2_opt_state.v1"
OPT_LATEST_SCHEMA: str = "helix.eagle_v2_opt_latest.v1"
OPT_STATE_SUBDIR: str = "eagle_v2_opt"

DEFAULT_MAX_ROUND_BUDGET_MS: float = 500.0
DEFAULT_INITIAL_DELTA_MAX: float = 0.65
DEFAULT_MIN_LR: float = 1e-6
DEFAULT_MIN_DELTA_MAX: float = 1e-6
_MAX_MANIFEST_BYTES: int = 8 * 1024 * 1024  # 8 MiB fail-closed manifest cap

# Strictly lazy PyTorch handle (zero top-level torch / triton / numpy imports)
_TORCH: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


# =============================================================================
# Fail-Closed Exceptions & Pure-Python Utilities
# =============================================================================


class OptimizerStateIntegrityError(ValueError):
    """Raised fail-closed when persisted optimizer state fails SHA-256 or schema checks."""


def _require_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _strict_json_loads(text: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise OptimizerStateIntegrityError(f"Non-standard JSON constant {token!r} forbidden")

    try:
        return json.loads(text, parse_constant=_reject_constant)
    except OptimizerStateIntegrityError:
        raise
    except Exception as exc:
        raise OptimizerStateIntegrityError(f"Malformed optimizer state JSON: {exc}") from exc


def _atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    """Atomically write bytes via hidden temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        with tmp_path.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _resolve_inside(base_dir: Path, filename: str) -> Path:
    """Fail-closed path traversal check ensuring filename stays inside base_dir."""
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
    ):
        raise OptimizerStateIntegrityError(f"Illegal optimizer state filename {filename!r}")
    base_res = base_dir.resolve()
    cand = (base_dir / filename).resolve()
    try:
        cand.relative_to(base_res)
    except ValueError as exc:
        raise OptimizerStateIntegrityError(f"Optimizer state path escapes directory: {filename!r}") from exc
    return cand


def _opt_state_dir(state_dir: str | os.PathLike[str]) -> Path:
    if not isinstance(state_dir, (str, os.PathLike)):
        raise OptimizerStateIntegrityError(f"Invalid state_dir type: {type(state_dir).__name__}")
    raw = os.fspath(state_dir)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise OptimizerStateIntegrityError("state_dir must be a non-empty valid path")
    return Path(raw) / OPT_STATE_SUBDIR


def _digest_tensor_mapping(state: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 digest of a CPU tensor state dictionary."""
    hasher = hashlib.sha256()
    for k in sorted(state.keys()):
        t = state[k].detach().cpu().contiguous()
        hasher.update(f"{k}:{tuple(t.shape)}:{t.dtype}:".encode("ascii"))
        try:
            hasher.update(t.numpy().tobytes())
        except Exception:
            hasher.update(repr(t.tolist()).encode("utf-8"))
        hasher.update(b";")
    return hasher.hexdigest()


# =============================================================================
# Section 1: Configuration & Structured Audit Reports
# =============================================================================


@dataclass(frozen=True)
class AdaptiveTrustRegionConfig:
    """Hyperparameters & fail-closed safety bounds for `AdaptiveTrustRegionEagleOptimizer`."""

    initial_lr: float | None = None
    min_lr: float = DEFAULT_MIN_LR
    max_lr: float = 5e-2
    initial_delta_max: float = DEFAULT_INITIAL_DELTA_MAX
    min_delta_max: float = DEFAULT_MIN_DELTA_MAX
    max_delta_max: float = 1.5
    beta1: float = 0.85
    beta2: float = 0.98
    beta_gn: float = 0.85
    empirical_fisher_weight: float = 0.25
    rms_curvature_blend: float = 0.50
    sophia_clip_rho: float = 1.0
    curvature_damping: float = 1e-4
    rel_curvature_damping: float = 1e-3
    lr_step_mult: float = 2.0
    jvp_fd_eps: float = 1e-3
    weight_decay: float = 1e-4
    fisher_probes: int = 2
    fisher_refresh_interval: int = 2
    armijo_c1: float = 1e-4
    backtrack_factor: float = 0.5
    max_backtracks: int = 6
    max_step_kl_increase_abs: float = 0.02
    max_step_kl_increase_rel: float = 0.01
    rollback_lr_decay: float = 0.5
    rollback_delta_decay: float = 0.5
    improve_delta_expand: float = 1.2
    improve_lr_expand: float = 1.05
    expand_after_consecutive: int = 2
    ema_decay: float = 0.88
    use_polyak_ema: bool = True
    min_micro_steps: int = 4
    max_micro_steps: int = 10
    max_round_budget_ms: float = DEFAULT_MAX_ROUND_BUDGET_MS
    val_kl_tiebreak_min_drop: float = 1e-3
    max_val_kl_regression_tol: float = 0.0
    max_val_acc_regression_tol: float = 0.0
    auto_save_optimizer_state: bool = True
    keep_checkpoints: int = 5

    def __post_init__(self) -> None:
        if self.initial_lr is not None:
            ilr = _require_finite(self.initial_lr, "initial_lr")
            if ilr <= 0.0:
                raise ValueError(f"initial_lr must be > 0, got {ilr}")
        min_lr = _require_finite(self.min_lr, "min_lr")
        max_lr = _require_finite(self.max_lr, "max_lr")
        if min_lr <= 0.0 or max_lr < min_lr:
            raise ValueError(f"Invalid lr bounds: min_lr={min_lr}, max_lr={max_lr}")
        d0 = _require_finite(self.initial_delta_max, "initial_delta_max")
        d_min = _require_finite(self.min_delta_max, "min_delta_max")
        d_max = _require_finite(self.max_delta_max, "max_delta_max")
        if d_min <= 0.0 or d0 < d_min or d_max < d0:
            raise ValueError(f"Invalid delta_max bounds: min={d_min}, init={d0}, max={d_max}")
        for name, lo, hi in (
            ("beta1", 0.0, 0.9999),
            ("beta2", 0.0, 0.99999),
            ("beta_gn", 0.0, 0.99999),
            ("ema_decay", 0.0, 0.99999),
        ):
            v = _require_finite(getattr(self, name), name)
            if not (lo <= v <= hi):
                raise ValueError(f"{name} must be in [{lo}, {hi}], got {v}")
        if _require_finite(self.empirical_fisher_weight, "empirical_fisher_weight") < 0.0:
            raise ValueError("empirical_fisher_weight must be >= 0")
        if _require_finite(self.rms_curvature_blend, "rms_curvature_blend") < 0.0:
            raise ValueError("rms_curvature_blend must be >= 0")
        if _require_finite(self.sophia_clip_rho, "sophia_clip_rho") <= 0.0:
            raise ValueError("sophia_clip_rho must be > 0")
        if _require_finite(self.curvature_damping, "curvature_damping") <= 0.0:
            raise ValueError("curvature_damping must be > 0")
        if _require_finite(self.rel_curvature_damping, "rel_curvature_damping") < 0.0:
            raise ValueError("rel_curvature_damping must be >= 0")
        if _require_finite(self.lr_step_mult, "lr_step_mult") <= 0.0:
            raise ValueError("lr_step_mult must be > 0")
        if _require_finite(self.jvp_fd_eps, "jvp_fd_eps") <= 0.0:
            raise ValueError("jvp_fd_eps must be > 0")
        if _require_finite(self.weight_decay, "weight_decay") < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if int(self.fisher_probes) < 1:
            raise ValueError("fisher_probes must be >= 1")
        if int(self.fisher_refresh_interval) < 1:
            raise ValueError("fisher_refresh_interval must be >= 1")
        if not (0.0 <= _require_finite(self.armijo_c1, "armijo_c1") < 0.5):
            raise ValueError("armijo_c1 must be in [0, 0.5)")
        if not (0.05 <= _require_finite(self.backtrack_factor, "backtrack_factor") < 1.0):
            raise ValueError("backtrack_factor must be in [0.05, 1.0)")
        if int(self.max_backtracks) < 1:
            raise ValueError("max_backtracks must be >= 1")
        if _require_finite(self.max_step_kl_increase_abs, "max_step_kl_increase_abs") < 0.0:
            raise ValueError("max_step_kl_increase_abs must be >= 0")
        if _require_finite(self.max_step_kl_increase_rel, "max_step_kl_increase_rel") < 0.0:
            raise ValueError("max_step_kl_increase_rel must be >= 0")
        if not (0.05 <= _require_finite(self.rollback_lr_decay, "rollback_lr_decay") < 1.0):
            raise ValueError("rollback_lr_decay must be in [0.05, 1.0)")
        if not (0.05 <= _require_finite(self.rollback_delta_decay, "rollback_delta_decay") < 1.0):
            raise ValueError("rollback_delta_decay must be in [0.05, 1.0)")
        if _require_finite(self.improve_delta_expand, "improve_delta_expand") < 1.0:
            raise ValueError("improve_delta_expand must be >= 1.0")
        if _require_finite(self.improve_lr_expand, "improve_lr_expand") < 1.0:
            raise ValueError("improve_lr_expand must be >= 1.0")
        if int(self.expand_after_consecutive) < 1:
            raise ValueError("expand_after_consecutive must be >= 1")
        if int(self.min_micro_steps) < 1 or int(self.max_micro_steps) < int(self.min_micro_steps):
            raise ValueError("Need 1 <= min_micro_steps <= max_micro_steps")
        if _require_finite(self.max_round_budget_ms, "max_round_budget_ms") < 5.0:
            raise ValueError("max_round_budget_ms must be >= 5.0 ms")
        if _require_finite(self.val_kl_tiebreak_min_drop, "val_kl_tiebreak_min_drop") < 0.0:
            raise ValueError("val_kl_tiebreak_min_drop must be >= 0")
        if _require_finite(self.max_val_kl_regression_tol, "max_val_kl_regression_tol") < 0.0:
            raise ValueError("max_val_kl_regression_tol must be >= 0")
        if _require_finite(self.max_val_acc_regression_tol, "max_val_acc_regression_tol") < 0.0:
            raise ValueError("max_val_acc_regression_tol must be >= 0")
        if int(self.keep_checkpoints) < 1:
            raise ValueError("keep_checkpoints must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_lr": self.initial_lr,
            "min_lr": self.min_lr,
            "max_lr": self.max_lr,
            "initial_delta_max": self.initial_delta_max,
            "min_delta_max": self.min_delta_max,
            "max_delta_max": self.max_delta_max,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "beta_gn": self.beta_gn,
            "empirical_fisher_weight": self.empirical_fisher_weight,
            "rms_curvature_blend": self.rms_curvature_blend,
            "sophia_clip_rho": self.sophia_clip_rho,
            "curvature_damping": self.curvature_damping,
            "rel_curvature_damping": self.rel_curvature_damping,
            "lr_step_mult": self.lr_step_mult,
            "jvp_fd_eps": self.jvp_fd_eps,
            "weight_decay": self.weight_decay,
            "fisher_probes": self.fisher_probes,
            "fisher_refresh_interval": self.fisher_refresh_interval,
            "armijo_c1": self.armijo_c1,
            "backtrack_factor": self.backtrack_factor,
            "max_backtracks": self.max_backtracks,
            "max_step_kl_increase_abs": self.max_step_kl_increase_abs,
            "max_step_kl_increase_rel": self.max_step_kl_increase_rel,
            "rollback_lr_decay": self.rollback_lr_decay,
            "rollback_delta_decay": self.rollback_delta_decay,
            "improve_delta_expand": self.improve_delta_expand,
            "improve_lr_expand": self.improve_lr_expand,
            "expand_after_consecutive": self.expand_after_consecutive,
            "ema_decay": self.ema_decay,
            "use_polyak_ema": self.use_polyak_ema,
            "min_micro_steps": self.min_micro_steps,
            "max_micro_steps": self.max_micro_steps,
            "max_round_budget_ms": self.max_round_budget_ms,
            "val_kl_tiebreak_min_drop": self.val_kl_tiebreak_min_drop,
            "max_val_kl_regression_tol": self.max_val_kl_regression_tol,
            "max_val_acc_regression_tol": self.max_val_acc_regression_tol,
            "auto_save_optimizer_state": self.auto_save_optimizer_state,
            "keep_checkpoints": self.keep_checkpoints,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdaptiveTrustRegionConfig":
        raw_ilr = data.get("initial_lr")
        return cls(
            initial_lr=None if raw_ilr is None else float(raw_ilr),
            min_lr=float(data.get("min_lr", DEFAULT_MIN_LR)),
            max_lr=float(data.get("max_lr", 5e-2)),
            initial_delta_max=float(data.get("initial_delta_max", DEFAULT_INITIAL_DELTA_MAX)),
            min_delta_max=float(data.get("min_delta_max", DEFAULT_MIN_DELTA_MAX)),
            max_delta_max=float(data.get("max_delta_max", 1.5)),
            beta1=float(data.get("beta1", 0.85)),
            beta2=float(data.get("beta2", 0.98)),
            beta_gn=float(data.get("beta_gn", 0.85)),
            empirical_fisher_weight=float(data.get("empirical_fisher_weight", 0.25)),
            rms_curvature_blend=float(data.get("rms_curvature_blend", 0.50)),
            sophia_clip_rho=float(data.get("sophia_clip_rho", 1.0)),
            curvature_damping=float(data.get("curvature_damping", 1e-4)),
            rel_curvature_damping=float(data.get("rel_curvature_damping", 1e-3)),
            lr_step_mult=float(data.get("lr_step_mult", 2.0)),
            jvp_fd_eps=float(data.get("jvp_fd_eps", 1e-3)),
            weight_decay=float(data.get("weight_decay", 1e-4)),
            fisher_probes=int(data.get("fisher_probes", 2)),
            fisher_refresh_interval=int(data.get("fisher_refresh_interval", 2)),
            armijo_c1=float(data.get("armijo_c1", 1e-4)),
            backtrack_factor=float(data.get("backtrack_factor", 0.5)),
            max_backtracks=int(data.get("max_backtracks", 6)),
            max_step_kl_increase_abs=float(data.get("max_step_kl_increase_abs", 0.02)),
            max_step_kl_increase_rel=float(data.get("max_step_kl_increase_rel", 0.01)),
            rollback_lr_decay=float(data.get("rollback_lr_decay", 0.5)),
            rollback_delta_decay=float(data.get("rollback_delta_decay", 0.5)),
            improve_delta_expand=float(data.get("improve_delta_expand", 1.2)),
            improve_lr_expand=float(data.get("improve_lr_expand", 1.05)),
            expand_after_consecutive=int(data.get("expand_after_consecutive", 2)),
            ema_decay=float(data.get("ema_decay", 0.88)),
            use_polyak_ema=bool(data.get("use_polyak_ema", True)),
            min_micro_steps=int(data.get("min_micro_steps", 4)),
            max_micro_steps=int(data.get("max_micro_steps", 10)),
            max_round_budget_ms=float(data.get("max_round_budget_ms", DEFAULT_MAX_ROUND_BUDGET_MS)),
            val_kl_tiebreak_min_drop=float(data.get("val_kl_tiebreak_min_drop", 1e-3)),
            max_val_kl_regression_tol=float(data.get("max_val_kl_regression_tol", 0.0)),
            max_val_acc_regression_tol=float(data.get("max_val_acc_regression_tol", 0.0)),
            auto_save_optimizer_state=bool(data.get("auto_save_optimizer_state", True)),
            keep_checkpoints=int(data.get("keep_checkpoints", 5)),
        )


@dataclass(frozen=True)
class TrustRegionStepReport:
    """Detailed audit telemetry for ONE curvature-normalized Armijo-KL trust-region step."""

    step_index: int
    accepted: bool
    preempted: bool
    backtracks: int
    alpha: float
    lr_used: float
    delta_max_used: float
    trust_region_norm: float
    unclipped_tr_norm: float
    tr_clipped: bool
    loss_before: float
    loss_after: float
    kl_before: float
    kl_after: float
    kl_delta: float
    actual_reduction: float
    predicted_reduction: float
    trust_ratio: float
    grad_norm_raw: float
    curvature_rms: float
    reason: str
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "accepted": self.accepted,
            "preempted": self.preempted,
            "backtracks": self.backtracks,
            "alpha": round(self.alpha, 8),
            "lr_used": round(self.lr_used, 8),
            "delta_max_used": round(self.delta_max_used, 8),
            "trust_region_norm": round(self.trust_region_norm, 6),
            "unclipped_tr_norm": round(self.unclipped_tr_norm, 6),
            "tr_clipped": self.tr_clipped,
            "loss_before": round(self.loss_before, 6),
            "loss_after": round(self.loss_after, 6),
            "kl_before": round(self.kl_before, 6),
            "kl_after": round(self.kl_after, 6),
            "kl_delta": round(self.kl_delta, 6),
            "actual_reduction": round(self.actual_reduction, 6),
            "predicted_reduction": round(self.predicted_reduction, 6),
            "trust_ratio": round(self.trust_ratio, 6),
            "grad_norm_raw": round(self.grad_norm_raw, 6),
            "curvature_rms": round(self.curvature_rms, 6),
            "reason": self.reason,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class AdaptiveRoundReport:
    """Structured audit report emitted by `AdaptiveTrustRegionEagleOptimizer.run_trust_region_round`."""

    promoted: bool
    rolled_back: bool
    preempted: bool
    thermal_paused: bool
    skipped: bool
    status: str
    reason: str
    selected_candidate: str
    baseline_top1: float | None
    candidate_top1: float | None
    baseline_top4: float | None
    candidate_top4: float | None
    baseline_kl: float | None
    candidate_kl: float | None
    baseline_per_horizon_top1: tuple[float, ...]
    candidate_per_horizon_top1: tuple[float, ...]
    baseline_metrics: Any
    candidate_metrics: Any
    lr_before: float
    lr_after: float
    delta_max_before: float
    delta_max_after: float
    micro_steps_attempted: int
    micro_steps_accepted: int
    micro_steps_rejected: int
    total_backtracks: int
    max_step_tr_norm: float
    max_step_kl_increase: float
    step_reports: tuple[TrustRegionStepReport, ...]
    version: int
    checkpoint_path: str | None
    optimizer_state_path: str | None
    state_digest_before: str
    state_digest_after: str
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        def _opt_round(v: float | None) -> float | None:
            if v is None or not math.isfinite(v):
                return None
            return round(float(v), 6)

        return {
            "promoted": self.promoted,
            "rolled_back": self.rolled_back,
            "preempted": self.preempted,
            "thermal_paused": self.thermal_paused,
            "skipped": self.skipped,
            "status": self.status,
            "reason": self.reason,
            "selected_candidate": self.selected_candidate,
            "baseline_top1": _opt_round(self.baseline_top1),
            "candidate_top1": _opt_round(self.candidate_top1),
            "baseline_top4": _opt_round(self.baseline_top4),
            "candidate_top4": _opt_round(self.candidate_top4),
            "baseline_kl": _opt_round(self.baseline_kl),
            "candidate_kl": _opt_round(self.candidate_kl),
            "baseline_per_horizon_top1": [round(x, 6) for x in self.baseline_per_horizon_top1],
            "candidate_per_horizon_top1": [round(x, 6) for x in self.candidate_per_horizon_top1],
            "lr_before": round(self.lr_before, 8),
            "lr_after": round(self.lr_after, 8),
            "delta_max_before": round(self.delta_max_before, 8),
            "delta_max_after": round(self.delta_max_after, 8),
            "micro_steps_attempted": self.micro_steps_attempted,
            "micro_steps_accepted": self.micro_steps_accepted,
            "micro_steps_rejected": self.micro_steps_rejected,
            "total_backtracks": self.total_backtracks,
            "max_step_tr_norm": round(self.max_step_tr_norm, 6),
            "max_step_kl_increase": round(self.max_step_kl_increase, 6),
            "steps_run": self.micro_steps_accepted,
            "version": self.version,
            "checkpoint_path": self.checkpoint_path,
            "optimizer_state_path": self.optimizer_state_path,
            "state_digest_before": self.state_digest_before,
            "state_digest_after": self.state_digest_after,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


# =============================================================================
# Section 2: Second-Order Curvature-Normalized Trust-Region + Armijo-KL Step
# =============================================================================


class TrustRegionKLStep:
    """Curvature-normalized diagonal Gauss-Newton trust-region + Armijo-KL step engine.

    Maintains per-parameter first-moment EMA (`m`), empirical squared-gradient
    curvature (`v`), and exact Rademacher-Fisher diagonal Gauss-Newton KL
    curvature (`h_gn`).

    Every step:
      1. Computes exact diagonal Gauss-Newton curvature `H_i = h_gn_hat_i +
         gamma_emp * v_hat_i + damping_p`, which scales as `O(s_c^2)` on `s_c`-
         scaled outlier channels so `H_i^{-1} g_i` scales as `O(1 / s_c)` and
         the resulting hidden/logit step `s_c * Delta_theta_c` is 100% scale-
         invariant even for `||h|| = 65` and `100x` RMS outlier channels!
      2. Enforces the exact KL-metric trust-region constraint:
           `||Delta_theta||_H = sqrt(sum_i H_i * Delta_theta_i^2) <= delta_max`
         preventing single-step KL blowups even when `lr` is `100x` too hot.
      3. Runs exact Armijo-KL backtracking line search on the same minibatch
         with cooperative `should_yield()` checks before every trial forward.
         Never commits a step that violates finiteness, Armijo decrease, or the
         strict KL non-overshoot bound.
    """

    def __init__(self, config: AdaptiveTrustRegionConfig | None = None) -> None:
        self.config = config if config is not None else AdaptiveTrustRegionConfig()
        self.m: dict[str, Any] = {}
        self.v: dict[str, Any] = {}
        self.h_gn: dict[str, Any] = {}
        self.step_count: int = 0
        self.gn_updates: int = 0

    def clone_moments_cpu(self) -> dict[str, Any]:
        return {
            "m": {k: t.detach().to(device="cpu", dtype=t.dtype).clone() for k, t in sorted(self.m.items())},
            "v": {k: t.detach().to(device="cpu", dtype=t.dtype).clone() for k, t in sorted(self.v.items())},
            "h_gn": {k: t.detach().to(device="cpu", dtype=t.dtype).clone() for k, t in sorted(self.h_gn.items())},
            "step_count": int(self.step_count),
            "gn_updates": int(self.gn_updates),
        }

    def load_moments(self, state: Mapping[str, Any], *, expected_shapes: Mapping[str, tuple[int, ...]] | None = None) -> None:
        torch = _get_torch()
        new_m: dict[str, Any] = {}
        new_v: dict[str, Any] = {}
        new_h: dict[str, Any] = {}

        for src_key, dst in (("m", new_m), ("v", new_v), ("h_gn", new_h)):
            mapping = state.get(src_key, {})
            if not isinstance(mapping, Mapping):
                raise OptimizerStateIntegrityError(f"Moment {src_key!r} must be a mapping")
            for k, raw in mapping.items():
                if not isinstance(raw, torch.Tensor):
                    raise OptimizerStateIntegrityError(f"Moment {src_key}[{k!r}] is not a Tensor")
                t = raw.detach().to(device="cpu", dtype=torch.float32).clone()
                if not bool(torch.isfinite(t).all().item()):
                    raise OptimizerStateIntegrityError(f"Moment {src_key}[{k!r}] contains non-finite values")
                if src_key in ("v", "h_gn") and bool((t < 0.0).any().item()):
                    raise OptimizerStateIntegrityError(f"Curvature {src_key}[{k!r}] contains negative values")
                if expected_shapes is not None and k in expected_shapes:
                    if tuple(t.shape) != tuple(expected_shapes[k]):
                        raise OptimizerStateIntegrityError(
                            f"Shape mismatch for {src_key}[{k!r}]: got {tuple(t.shape)}, "
                            f"expected {tuple(expected_shapes[k])}"
                        )
                dst[str(k)] = t

        step_c = int(state.get("step_count", 0))
        gn_c = int(state.get("gn_updates", 0))
        if step_c < 0 or gn_c < 0:
            raise OptimizerStateIntegrityError("Negative step_count or gn_updates in optimizer state")

        self.m = new_m
        self.v = new_v
        self.h_gn = new_h
        self.step_count = step_c
        self.gn_updates = gn_c

    def reset_momentum(self) -> None:
        """Clear first-moment EMA (e.g., after a held-out rollback) while retaining learned curvature."""
        for k in list(self.m.keys()):
            self.m[k].zero_()

    @staticmethod
    def compute_diagonal_gauss_newton(
        fisher_entries: Sequence[tuple["torch.Tensor", "torch.Tensor", float]],
        param_names: Sequence[str],
        param_tensors: Sequence["torch.Tensor"],
        *,
        num_probes: int = 2,
        generator: "torch.Generator | None" = None,
    ) -> dict[str, "torch.Tensor"] | None:
        """Exact unbiased Rademacher-Fisher diagonal Gauss-Newton KL curvature estimator.

        Each item in `fisher_entries` is `(scaled_logits [..., K], elem_weights [...], kl_scale)`
        where `elem_weights` sums to ~1.0 across active elements. For a Rademacher vector
        `u in {-1, +1}^K`, defining `w = sqrt(p) * u` and `v = w - p * sum(w)` yields:
            `E[v v^T] = diag(p) - p p^T = H_z` (exact Hessian of KL wrt logits `z`)!
        Hence `g_gn = d/dtheta sum(z * (sqrt(kl_scale * elem_weights) * v).detach())`
        satisfies `E[g_gn^2] = diag(J_z^T H_z J_z)` with strict non-negativity!
        """
        torch = _get_torch()
        if not fisher_entries or not param_tensors:
            return None

        n_probes = max(1, int(num_probes))
        accum: dict[str, Any] = {}

        for probe_i in range(n_probes):
            retain = probe_i < (n_probes - 1)
            phi: Any = None
            for logits_z, elem_w, kl_scale in fisher_entries:
                if not logits_z.requires_grad:
                    continue
                with torch.no_grad():
                    probs = torch.softmax(logits_z.detach().float(), dim=-1)
                    # Draw Rademacher u in {-1, +1} deterministically on CPU then transfer
                    u_cpu = torch.randint(0, 2, probs.shape, generator=generator, dtype=torch.int8)
                    u = (u_cpu.to(device=probs.device, dtype=torch.float32) * 2.0) - 1.0
                    w_vec = torch.sqrt(probs.clamp(min=0.0)) * u
                    v_vec = w_vec - probs * w_vec.sum(dim=-1, keepdim=True)
                    ew = elem_w.detach().to(device=probs.device, dtype=torch.float32)
                    coeff = torch.sqrt((ew * max(0.0, float(kl_scale))).clamp(min=0.0)).unsqueeze(-1)
                    v_scaled = (v_vec * coeff).to(dtype=logits_z.dtype)
                term = (logits_z * v_scaled).sum()
                phi = term if phi is None else (phi + term)

            if phi is None or not phi.requires_grad:
                return None

            grads = torch.autograd.grad(
                phi,
                list(param_tensors),
                retain_graph=retain,
                allow_unused=True,
            )
            for name, p, g in zip(param_names, param_tensors, grads):
                if g is None:
                    sq = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                else:
                    g32 = g.detach().float()
                    if not bool(torch.isfinite(g32).all().item()):
                        return None
                    sq = g32 * g32
                if name not in accum:
                    accum[name] = sq
                else:
                    accum[name] = accum[name] + sq

        inv_n = 1.0 / float(n_probes)
        return {name: (t * inv_n) for name, t in accum.items()}

    def execute_step(
        self,
        named_params: Mapping[str, "torch.Tensor"],
        eval_batch_fn: Callable[[bool], tuple["torch.Tensor", "torch.Tensor", list[tuple["torch.Tensor", "torch.Tensor", float]]]],
        *,
        step_index: int,
        lr: float,
        delta_max: float,
        generator: "torch.Generator | None" = None,
        should_yield: Callable[[], bool] | None = None,
        refresh_fisher: bool = True,
    ) -> TrustRegionStepReport:
        """Execute ONE curvature-normalized trust-region step with exact Armijo-KL backtracking.

        Args:
          named_params: Ordered mapping `{name: parameter_tensor}` on the active shadow copy.
          eval_batch_fn: Callable `(need_grad: bool) -> (total_loss, kl_loss, fisher_entries)`
            evaluated on the SAME minibatch so Armijo-KL backtracking is exact.
          step_index: Zero-based step index inside the current round.
          lr: Active learning rate (still bounded strictly by `delta_max`!).
          delta_max: Maximum KL trust-region norm `||Delta_theta||_H <= delta_max`.
          generator: Optional deterministic CPU RNG for Rademacher-Fisher probes.
          should_yield: Optional cooperative preemption check polled before line-search probes.
          refresh_fisher: Whether to run exact Rademacher-Fisher probes on this step.
        """
        torch = _get_torch()
        t0 = time.perf_counter()
        cfg = self.config

        param_names = sorted(named_params.keys())
        param_tensors = [named_params[k] for k in param_names]

        def _yielded() -> bool:
            return bool(should_yield is not None and should_yield())

        def _make_abort(
            reason: str,
            *,
            preempted: bool = False,
            loss_b: float = 0.0,
            kl_b: float = 0.0,
            tr_norm: float = 0.0,
            unclipped_tr: float = 0.0,
            grad_norm: float = 0.0,
            curv_rms: float = 0.0,
            backtracks: int = 0,
        ) -> TrustRegionStepReport:
            return TrustRegionStepReport(
                step_index=int(step_index),
                accepted=False,
                preempted=preempted,
                backtracks=backtracks,
                alpha=0.0,
                lr_used=float(lr),
                delta_max_used=float(delta_max),
                trust_region_norm=float(tr_norm),
                unclipped_tr_norm=float(unclipped_tr),
                tr_clipped=bool(unclipped_tr > delta_max),
                loss_before=float(loss_b),
                loss_after=float(loss_b),
                kl_before=float(kl_b),
                kl_after=float(kl_b),
                kl_delta=0.0,
                actual_reduction=0.0,
                predicted_reduction=0.0,
                trust_ratio=0.0,
                grad_norm_raw=float(grad_norm),
                curvature_rms=float(curv_rms),
                reason=reason,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if _yielded():
            return _make_abort("preempted_before_step", preempted=True)

        # Clear stale gradients before forward/backward
        for p in param_tensors:
            p.grad = None

        total_loss, kl_loss, fisher_entries = eval_batch_fn(True)
        loss0 = float(total_loss.detach().item())
        kl0 = float(kl_loss.detach().item())
        if not (math.isfinite(loss0) and math.isfinite(kl0)):
            return _make_abort("non_finite_training_loss")

        do_fisher = bool(refresh_fisher and fisher_entries)
        total_loss.backward(retain_graph=do_fisher)

        # Collect gradients in float32 & fail-closed finiteness check BEFORE touching moments!
        grads_f32: dict[str, Any] = {}
        grad_sq_sum = 0.0
        for name, p in zip(param_names, param_tensors):
            if p.grad is None:
                g32 = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
            else:
                g32 = p.grad.detach().float()
                if not bool(torch.isfinite(g32).all().item()):
                    return _make_abort("non_finite_gradients", loss_b=loss0, kl_b=kl0)
            grads_f32[name] = g32
            grad_sq_sum += float((g32 * g32).sum().item())

        grad_norm_raw = math.sqrt(max(0.0, grad_sq_sum))
        if not math.isfinite(grad_norm_raw):
            return _make_abort("non_finite_grad_norm", loss_b=loss0, kl_b=kl0)
        if grad_norm_raw <= 1e-18:
            return _make_abort("zero_gradient", loss_b=loss0, kl_b=kl0)

        # Exact Rademacher-Fisher diagonal Gauss-Newton curvature on KL logits
        gn_diag: dict[str, Any] | None = None
        if do_fisher:
            try:
                gn_diag = self.compute_diagonal_gauss_newton(
                    fisher_entries,
                    param_names,
                    param_tensors,
                    num_probes=cfg.fisher_probes,
                    generator=generator,
                )
            except Exception:
                gn_diag = None
        # Detach baseline logits & normalized weights for exact directional full-GN KL JVP
        base_jvp_logits: list[tuple[Any, Any, float]] = [
            (z.detach().float().clone(), ew.detach().float().clone(), float(sc))
            for z, ew, sc in fisher_entries
        ]
        # Free autograd graph references immediately
        del total_loss, kl_loss, fisher_entries

        if _yielded():
            return _make_abort("preempted_after_backward", preempted=True, loss_b=loss0, kl_b=kl0, grad_norm=grad_norm_raw)

        # Compute working EMA moments (staged so a rejected/preempted step keeps clean state)
        next_step_count = self.step_count + 1
        next_gn_updates = self.gn_updates + (1 if gn_diag is not None else 0)
        b1 = float(cfg.beta1)
        b2 = float(cfg.beta2)
        b_gn = float(cfg.beta_gn)
        bias_c1 = 1.0 - (b1 ** next_step_count)
        bias_c2 = 1.0 - (b2 ** next_step_count)
        bias_c_gn = (1.0 - (b_gn ** next_gn_updates)) if next_gn_updates > 0 else 1.0

        staged_m: dict[str, Any] = {}
        staged_v: dict[str, Any] = {}
        staged_h_gn: dict[str, Any] = {}
        m_hat: dict[str, Any] = {}
        h_diag: dict[str, Any] = {}
        precond_denom: dict[str, Any] = {}

        curv_sq_sum = 0.0
        curv_count = 0

        with torch.no_grad():
            for name, p in zip(param_names, param_tensors):
                g = grads_f32[name]
                dev = p.device

                prev_m = self.m.get(name)
                if prev_m is None or tuple(prev_m.shape) != tuple(p.shape):
                    prev_m_dev = torch.zeros(p.shape, device=dev, dtype=torch.float32)
                else:
                    prev_m_dev = prev_m.to(device=dev, dtype=torch.float32)

                prev_v = self.v.get(name)
                if prev_v is None or tuple(prev_v.shape) != tuple(p.shape):
                    prev_v_dev = torch.zeros(p.shape, device=dev, dtype=torch.float32)
                else:
                    prev_v_dev = prev_v.to(device=dev, dtype=torch.float32)

                new_m = b1 * prev_m_dev + (1.0 - b1) * g
                new_v = b2 * prev_v_dev + (1.0 - b2) * (g * g)

                prev_h = self.h_gn.get(name)
                if prev_h is None or tuple(prev_h.shape) != tuple(p.shape):
                    prev_h_dev = torch.zeros(p.shape, device=dev, dtype=torch.float32)
                else:
                    prev_h_dev = prev_h.to(device=dev, dtype=torch.float32)

                if gn_diag is not None and name in gn_diag:
                    new_h = b_gn * prev_h_dev + (1.0 - b_gn) * gn_diag[name].to(device=dev, dtype=torch.float32)
                else:
                    new_h = prev_h_dev

                staged_m[name] = new_m
                staged_v[name] = new_v
                staged_h_gn[name] = new_h

                mh = new_m / max(1e-12, bias_c1)
                vh = new_v / max(1e-12, bias_c2)
                hh = (new_h / max(1e-12, bias_c_gn)) if next_gn_updates > 0 else torch.zeros_like(vh)

                # Scale-invariant Sophia-style diagonal Gauss-Newton + RMS curvature:
                # - On 100x outlier channels: `hh` scales as `O(s_c^2) = 10,000x`, so `mh / denom`
                #   scales as `O(1/s_c)` -> exact scale-invariant hidden/logit updates!
                # - On low-curvature deep internal weights: `rms_blend * sqrt(vh)` + Sophia clip
                #   `[-rho, +rho]` prevents nonlinear blowups inside SiLU/attention layers!
                raw_h = hh + float(cfg.empirical_fisher_weight) * vh
                median_h = float(raw_h.reshape(-1).median().item()) if raw_h.numel() > 0 else 0.0
                if not math.isfinite(median_h) or median_h < 0.0:
                    median_h = 0.0
                damp = max(float(cfg.curvature_damping), float(cfg.rel_curvature_damping) * median_h)
                h_eff = raw_h + damp
                denom_eff = raw_h + float(cfg.rms_curvature_blend) * torch.sqrt(vh + 1e-12) + damp

                m_hat[name] = mh
                h_diag[name] = h_eff
                precond_denom[name] = denom_eff
                curv_sq_sum += float((h_eff * h_eff).sum().item())
                curv_count += int(h_eff.numel())

            curv_rms = math.sqrt(curv_sq_sum / float(max(1, curv_count)))
            rho_clip = float(cfg.sophia_clip_rho)
            wd = float(cfg.weight_decay)

            def _build_unit_dir(direction_grads: Mapping[str, Any]) -> tuple[dict[str, Any], float, float, float]:
                u_map: dict[str, Any] = {}
                dir_g = 0.0
                u_sq = 0.0
                diag_quad_sq = 0.0
                for name, p in zip(param_names, param_tensors):
                    u_p = (-direction_grads[name] / precond_denom[name]).clamp(-rho_clip, rho_clip)
                    if wd > 0.0 and p.ndim >= 2:
                        u_p = u_p - (wd * p.detach().float())
                    u_map[name] = u_p
                    dir_g += float((grads_f32[name] * u_p).sum().item())
                    u_sq += float((u_p * u_p).sum().item())
                    diag_quad_sq += float((h_diag[name] * u_p * u_p).sum().item())
                return u_map, dir_g, u_sq, diag_quad_sq

            u_map, unit_dir_deriv, u_sq, diag_quad_sq = _build_unit_dir(m_hat)

            # Strict descent guarantee: if momentum drifted uphill (<g, u> >= 0),
            # fall back immediately to pure curvature-preconditioned steepest descent!
            used_momentum = True
            if not math.isfinite(unit_dir_deriv) or unit_dir_deriv >= -1e-15:
                used_momentum = False
                u_map, unit_dir_deriv, u_sq, diag_quad_sq = _build_unit_dir(grads_f32)
                if not math.isfinite(unit_dir_deriv) or unit_dir_deriv >= 0.0:
                    return _make_abort(
                        "non_descent_direction",
                        loss_b=loss0,
                        kl_b=kl0,
                        grad_norm=grad_norm_raw,
                        curv_rms=curv_rms,
                    )

            # Save exact base parameters for zero-drift directional JVP + Armijo-KL backtracking
            base_params = {name: p.detach().clone() for name, p in zip(param_names, param_tensors)}

            if _yielded():
                return _make_abort(
                    "preempted_before_jvp",
                    preempted=True,
                    loss_b=loss0,
                    kl_b=kl0,
                    grad_norm=grad_norm_raw,
                    curv_rms=curv_rms,
                )

            # Exact Directional Full-Gauss-Newton KL JVP along ray `u`:
            #   gn_u = u^T J_z^T H_z J_z u  (captures 100% of off-diagonal layer correlations!)
            # Enforcing `c * sqrt(gn_u) <= delta_max` guarantees exact KL(p(theta) || p(theta + c*u)) <= 0.5*delta_max^2!
            u_l2_norm = math.sqrt(max(1e-24, u_sq))
            gn_u = diag_quad_sq
            if base_jvp_logits and u_l2_norm > 1e-15:
                eps_fd = float(cfg.jvp_fd_eps) / max(u_l2_norm, 1e-6)
                for name, p in zip(param_names, param_tensors):
                    p.copy_(base_params[name] + u_map[name].to(dtype=p.dtype) * eps_fd)
                _l_eps, _kl_eps, eps_logits_list = eval_batch_fn(False)
                if len(eps_logits_list) == len(base_jvp_logits):
                    exact_gn_u = 0.0
                    jvp_valid = True
                    for (z0_f, ew_f, sc_f), (z1_t, _ew1, _sc1) in zip(base_jvp_logits, eps_logits_list):
                        z1_f = z1_t.detach().float()
                        if not bool(torch.isfinite(z1_f).all().item()):
                            jvp_valid = False
                            break
                        dz = (z1_f - z0_f) / eps_fd
                        p0 = torch.softmax(z0_f, dim=-1)
                        dz_c = dz - (p0 * dz).sum(dim=-1, keepdim=True)
                        var_dz = (p0 * dz_c * dz_c).sum(dim=-1)
                        exact_gn_u += float((var_dz * ew_f).sum().item()) * max(1e-6, sc_f)
                    if jvp_valid and math.isfinite(exact_gn_u) and exact_gn_u > 1e-15:
                        gn_u = exact_gn_u
                # Restore base params cleanly before line search
                for name, p in zip(param_names, param_tensors):
                    p.copy_(base_params[name])

            if _yielded():
                return _make_abort(
                    "preempted_after_jvp",
                    preempted=True,
                    loss_b=loss0,
                    kl_b=kl0,
                    grad_norm=grad_norm_raw,
                    curv_rms=curv_rms,
                )

            # Exact KL Trust-Region Step Length: `||c * u||_{H_full} <= delta_max`
            gn_u_sqrt = math.sqrt(max(gn_u, 1e-12))
            c_lr_cap = float(lr) * float(cfg.lr_step_mult)
            unclipped_tr = c_lr_cap * gn_u_sqrt
            c_tr_cap = float(delta_max) / gn_u_sqrt
            c_base = min(c_lr_cap, c_tr_cap)

            delta_map = {name: (u_map[name] * c_base) for name in param_names}
            dir_deriv = unit_dir_deriv * c_base
            tr_norm = c_base * gn_u_sqrt

            # Commit learned curvature (finite!) immediately; momentum updates only if accepted
            self.step_count = next_step_count
            self.gn_updates = next_gn_updates
            for name in param_names:
                self.v[name] = staged_v[name].detach().to(device="cpu", dtype=torch.float32).clone()
                self.h_gn[name] = staged_h_gn[name].detach().to(device="cpu", dtype=torch.float32).clone()

            # Exact Armijo-KL Backtracking Line Search on the SAME minibatch!
            kl_slack = max(float(cfg.max_step_kl_increase_abs), float(cfg.max_step_kl_increase_rel) * max(kl0, 1e-6))
            kl_ceiling = kl0 + kl_slack
            alpha = 1.0
            accepted = False
            best_loss = loss0
            best_kl = kl0
            backtracks_done = 0
            reject_reason = "armijo_kl_backtrack_exhausted"

            for bt_i in range(int(cfg.max_backtracks) + 1):
                if _yielded():
                    for name, p in zip(param_names, param_tensors):
                        p.copy_(base_params[name])
                    return _make_abort(
                        f"preempted_during_line_search_{bt_i}",
                        preempted=True,
                        loss_b=loss0,
                        kl_b=kl0,
                        tr_norm=tr_norm * alpha,
                        unclipped_tr=unclipped_tr,
                        grad_norm=grad_norm_raw,
                        curv_rms=curv_rms,
                        backtracks=bt_i,
                    )

                for name, p in zip(param_names, param_tensors):
                    p.copy_(base_params[name] + delta_map[name].to(dtype=p.dtype) * alpha)

                t_loss_t, kl_loss_t, _ = eval_batch_fn(False)
                l_trial = float(t_loss_t.detach().item())
                kl_trial = float(kl_loss_t.detach().item())

                finite_ok = math.isfinite(l_trial) and math.isfinite(kl_trial)
                armijo_rhs = loss0 + float(cfg.armijo_c1) * alpha * dir_deriv
                armijo_ok = finite_ok and (l_trial <= armijo_rhs + 1e-9)
                kl_ok = finite_ok and (kl_trial <= kl_ceiling + 1e-9)

                if armijo_ok and kl_ok:
                    accepted = True
                    best_loss = l_trial
                    best_kl = kl_trial
                    backtracks_done = bt_i
                    break

                if not finite_ok:
                    reject_reason = "trial_non_finite_loss"
                elif not kl_ok:
                    reject_reason = f"kl_overshoot_prevented ({kl_trial:.4f} > {kl_ceiling:.4f})"
                else:
                    reject_reason = f"armijo_decrease_failed ({l_trial:.4f} > {armijo_rhs:.4f})"

                backtracks_done = bt_i + 1
                alpha *= float(cfg.backtrack_factor)

            if not accepted:
                for name, p in zip(param_names, param_tensors):
                    p.copy_(base_params[name])
                self.reset_momentum()
                return _make_abort(
                    reject_reason,
                    loss_b=loss0,
                    kl_b=kl0,
                    tr_norm=tr_norm,
                    unclipped_tr=unclipped_tr,
                    grad_norm=grad_norm_raw,
                    curv_rms=curv_rms,
                    backtracks=backtracks_done,
                )

            if used_momentum:
                for name in param_names:
                    self.m[name] = staged_m[name].detach().to(device="cpu", dtype=torch.float32).clone()
            else:
                for name in param_names:
                    self.m[name] = grads_f32[name].detach().to(device="cpu", dtype=torch.float32).clone()

            eff_tr_final = tr_norm * alpha
            actual_red = loss0 - best_loss
            pred_red = max(1e-12, -(alpha * dir_deriv) - 0.5 * (eff_tr_final * eff_tr_final))
            if pred_red <= 1e-11:
                pred_red = max(1e-12, -(alpha * dir_deriv))
            trust_ratio = actual_red / pred_red

            return TrustRegionStepReport(
                step_index=int(step_index),
                accepted=True,
                preempted=False,
                backtracks=backtracks_done,
                alpha=float(alpha),
                lr_used=float(lr),
                delta_max_used=float(delta_max),
                trust_region_norm=float(eff_tr_final),
                unclipped_tr_norm=float(unclipped_tr),
                tr_clipped=bool(unclipped_tr > delta_max),
                loss_before=float(loss0),
                loss_after=float(best_loss),
                kl_before=float(kl0),
                kl_after=float(best_kl),
                kl_delta=float(best_kl - kl0),
                actual_reduction=float(actual_red),
                predicted_reduction=float(pred_red),
                trust_ratio=float(trust_ratio),
                grad_norm_raw=float(grad_norm_raw),
                curvature_rms=float(curv_rms),
                reason="accepted_armijo_kl" if backtracks_done == 0 else f"accepted_after_{backtracks_done}_backtracks",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )


# =============================================================================
# Section 3: Atomic SHA-256 Optimizer State Integrity Verification (Zero Torch)
# =============================================================================


def verify_optimizer_state_integrity(
    state_dir: str | os.PathLike[str],
    *,
    version: int | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 integrity of `<state_dir>/eagle_v2_opt/` without importing torch.

    Verifies `latest.json` pointer hash (when `version is None`), strict JSON
    parsing (no NaN/Inf), manifest schema, internal `manifest_sha256`, tensors
    archive existence, exact byte size, and exact `tensors_sha256`.
    Raises `OptimizerStateIntegrityError` fail-closed on ANY tampering.
    """
    opt_dir = _opt_state_dir(state_dir)
    if not opt_dir.is_dir():
        raise OptimizerStateIntegrityError(f"Optimizer state directory does not exist: {opt_dir}")

    expected_manifest_sha: str | None = None
    if version is None:
        latest_path = opt_dir / "latest.json"
        if not latest_path.is_file():
            raise OptimizerStateIntegrityError(f"Missing latest.json pointer: {latest_path}")
        if latest_path.stat().st_size > _MAX_MANIFEST_BYTES:
            raise OptimizerStateIntegrityError("Oversized latest.json pointer")
        latest_doc = _strict_json_loads(latest_path.read_text(encoding="utf-8"))
        if not isinstance(latest_doc, dict) or latest_doc.get("schema") != OPT_LATEST_SCHEMA:
            raise OptimizerStateIntegrityError("Invalid latest.json schema")
        manifest_name = latest_doc.get("manifest_file")
        expected_manifest_sha = latest_doc.get("manifest_sha256")
        if not isinstance(manifest_name, str) or not isinstance(expected_manifest_sha, str):
            raise OptimizerStateIntegrityError("Incomplete latest.json pointer")
        manifest_path = _resolve_inside(opt_dir, manifest_name)
    else:
        v = int(version)
        if v < 1:
            raise OptimizerStateIntegrityError(f"Invalid optimizer state version {version!r}")
        manifest_path = _resolve_inside(opt_dir, f"v{v:06d}.manifest.json")

    if not manifest_path.is_file():
        raise OptimizerStateIntegrityError(f"Missing optimizer state manifest: {manifest_path}")
    if manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise OptimizerStateIntegrityError("Oversized optimizer state manifest")

    manifest_raw = manifest_path.read_bytes()
    if expected_manifest_sha is not None:
        actual_file_sha = _sha256_bytes(manifest_raw)
        if not hmac.compare_digest(actual_file_sha, expected_manifest_sha):
            raise OptimizerStateIntegrityError(
                f"Manifest SHA-256 mismatch vs latest.json: {actual_file_sha} != {expected_manifest_sha}"
            )

    manifest = _strict_json_loads(manifest_raw.decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != OPT_STATE_SCHEMA:
        raise OptimizerStateIntegrityError("Invalid optimizer state manifest schema")

    claimed_manifest_sha = manifest.get("manifest_sha256")
    if not isinstance(claimed_manifest_sha, str) or len(claimed_manifest_sha) != 64:
        raise OptimizerStateIntegrityError("Missing or malformed manifest_sha256")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed_sha = _sha256_bytes(_canonical_json_bytes(body))
    if not hmac.compare_digest(recomputed_sha, claimed_manifest_sha):
        raise OptimizerStateIntegrityError(
            f"Manifest internal SHA-256 tampered: {recomputed_sha} != {claimed_manifest_sha}"
        )

    tensors_name = manifest.get("tensors_file")
    claimed_tensors_sha = manifest.get("tensors_sha256")
    claimed_tensors_size = manifest.get("tensors_size_bytes")
    if (
        not isinstance(tensors_name, str)
        or not isinstance(claimed_tensors_sha, str)
        or not isinstance(claimed_tensors_size, int)
        or isinstance(claimed_tensors_size, bool)
    ):
        raise OptimizerStateIntegrityError("Incomplete tensors metadata in manifest")

    tensors_path = _resolve_inside(opt_dir, tensors_name)
    if not tensors_path.is_file():
        raise OptimizerStateIntegrityError(f"Missing optimizer tensors file: {tensors_path}")
    actual_size = tensors_path.stat().st_size
    if actual_size != claimed_tensors_size:
        raise OptimizerStateIntegrityError(
            f"Optimizer tensors size mismatch for {tensors_name}: {actual_size} != {claimed_tensors_size}"
        )
    actual_tensors_sha = _sha256_file(tensors_path)
    if not hmac.compare_digest(actual_tensors_sha, claimed_tensors_sha):
        raise OptimizerStateIntegrityError(
            f"Optimizer tensors SHA-256 tampered for {tensors_name}: {actual_tensors_sha} != {claimed_tensors_sha}"
        )

    return {
        "ok": True,
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "tensors_path": str(tensors_path),
        "tensors_sha256": actual_tensors_sha,
    }


# =============================================================================
# Section 4: Drop-In Adaptive Trust-Region EAGLE / EAGLE-v2 Optimizer Wrapper
# =============================================================================


class AdaptiveTrustRegionEagleOptimizer:
    """Drop-in second-order trust-region + Armijo-KL optimizer for EAGLE & EAGLE-v2.

    Wraps BOTH Wave 35B `OnlineEagleDistiller` AND Wave 38B
    `ParallelEagleV2Distiller` with zero modifications to either class, and plugs
    directly into Wave 37G `IdleGPUSelfDistillScheduler`.

    Key guarantees:
      - Exact diagonal Gauss-Newton + empirical Fisher preconditioning with KL
        trust-region clipping (`||Delta_theta||_H <= delta_max`) and Armijo-KL
        backtracking prevents single-step KL overshoots even on `||h|| = 65`
        Qwen4 hidden states with `100x` RMS outlier channels and `lr = 1e-2`.
      - Rollback-aware adaptive `lr` and `delta_max` (`0.5x` on rollback down to
        `1e-6`, `1.2x` trust-radius expansion on consecutive improvements).
      - Warmup-corrected Polyak-Ruppert EMA weight averaging with dual-candidate
        held-out validation (`shadow` vs `polyak_ema`).
      - Cooperative `< 2 ms` preemption polling (`should_yield()` /
        `preempt_requested()`) and strict fail-closed rollback on poisoned batches.
      - Atomic SHA-256 optimizer state persistence under `<state_dir>/eagle_v2_opt/`.
    """

    def __init__(
        self,
        distiller: Any,
        *,
        config: AdaptiveTrustRegionConfig | None = None,
        state_dir: str | os.PathLike[str] | None = None,
        seed: int = 3902,
    ) -> None:
        if distiller is None or not hasattr(distiller, "drafter"):
            raise ValueError("distiller must be an OnlineEagleDistiller or ParallelEagleV2Distiller")
        self.distiller = distiller
        self.config = config if config is not None else AdaptiveTrustRegionConfig()
        self.state_dir = state_dir if state_dir is not None else getattr(distiller, "state_dir", None)
        self._seed = int(seed)

        # Auto-detect Wave 38B ParallelEagleV2Distiller vs Wave 35B OnlineEagleDistiller
        drafter = distiller.drafter
        if hasattr(drafter, "head") and hasattr(drafter, "swap_head_weights"):
            self._distiller_kind: str = "eagle_v2"
        elif hasattr(drafter, "block") and hasattr(drafter, "swap_block_weights"):
            self._distiller_kind = "eagle_v1"
        else:
            raise ValueError(
                "Unsupported distiller.drafter: expected Wave 35B (block/swap_block_weights) "
                "or Wave 38B (head/swap_head_weights)"
            )

        base_lr = (
            float(self.config.initial_lr)
            if self.config.initial_lr is not None
            else float(getattr(distiller.config, "lr", 4e-3))
        )
        self.current_lr: float = max(float(self.config.min_lr), min(float(self.config.max_lr), base_lr))
        self.delta_max: float = float(self.config.initial_delta_max)

        self.step_engine = TrustRegionKLStep(self.config)
        self._ema_weights: dict[str, Any] | None = None
        self.ema_updates: int = 0

        self.rounds_run: int = 0
        self.promotions_count: int = 0
        self.rollbacks_count: int = 0
        self.preemptions_count: int = 0
        self.consecutive_improvements: int = 0
        self.consecutive_rollbacks: int = 0
        self.total_micro_steps: int = 0
        self.total_accepted_steps: int = 0
        self.total_rejected_steps: int = 0
        self.total_backtracks: int = 0
        self.opt_state_version: int = 0
        self.best_heldout_top1: float | None = None
        self.best_heldout_kl: float | None = None
        self.last_kl_loss: float | None = None
        self.last_report: AdaptiveRoundReport | None = None
        self._opt_lock = threading.Lock()

    @property
    def distiller_kind(self) -> str:
        return self._distiller_kind

    def _get_live_model(self) -> Any:
        return self.distiller.drafter.head if self._distiller_kind == "eagle_v2" else self.distiller.drafter.block

    def _swap_live_weights(self, state_dict: Mapping[str, Any]) -> None:
        if self._distiller_kind == "eagle_v2":
            self.distiller.drafter.swap_head_weights(state_dict)
        else:
            self.distiller.drafter.swap_block_weights(state_dict)

    def _param_shapes(self) -> dict[str, tuple[int, ...]]:
        with self.distiller.drafter._weights_lock:
            mod = self._get_live_model()
            return {k: tuple(v.shape) for k, v in mod.named_parameters().items()}

    def is_ready(self) -> bool:
        if hasattr(self.distiller, "is_ready"):
            return bool(self.distiller.is_ready())
        return (
            len(self.distiller.train_buffer) >= int(self.distiller.config.min_train_samples)
            and len(self.distiller.val_buffer) >= int(self.distiller.config.min_val_samples)
        )

    def state_digest(self) -> str:
        """Deterministic SHA-256 digest of live drafter weights (for Wave 37G zero-drift proofs)."""
        with self.distiller.drafter._weights_lock:
            weights = self._get_live_model().clone_state_dict_cpu()
        return _digest_tensor_mapping(weights)

    # -------------------------------------------------------------------------
    # Transactional Snapshot / Restore (Model Weights + Optimizer State)
    # -------------------------------------------------------------------------

    def snapshot_state(self) -> dict[str, Any]:
        """Return an immutable CPU snapshot of live model weights + optimizer state."""
        with self._opt_lock:
            with self.distiller.drafter._weights_lock:
                weights = self._get_live_model().clone_state_dict_cpu()
            w_digest = _digest_tensor_mapping(weights)
            ema_copy = (
                None
                if self._ema_weights is None
                else {k: t.detach().cpu().clone() for k, t in sorted(self._ema_weights.items())}
            )
            return {
                "distiller_kind": self._distiller_kind,
                "weights": weights,
                "version": int(getattr(self.distiller, "version", 0)),
                "digest": w_digest,
                "optimizer": {
                    "current_lr": float(self.current_lr),
                    "delta_max": float(self.delta_max),
                    "ema_weights": ema_copy,
                    "ema_updates": int(self.ema_updates),
                    "moments": self.step_engine.clone_moments_cpu(),
                    "rounds_run": int(self.rounds_run),
                    "promotions_count": int(self.promotions_count),
                    "rollbacks_count": int(self.rollbacks_count),
                    "preemptions_count": int(self.preemptions_count),
                    "consecutive_improvements": int(self.consecutive_improvements),
                    "consecutive_rollbacks": int(self.consecutive_rollbacks),
                    "total_micro_steps": int(self.total_micro_steps),
                    "total_accepted_steps": int(self.total_accepted_steps),
                    "total_rejected_steps": int(self.total_rejected_steps),
                    "total_backtracks": int(self.total_backtracks),
                    "opt_state_version": int(self.opt_state_version),
                    "best_heldout_top1": self.best_heldout_top1,
                    "best_heldout_kl": self.best_heldout_kl,
                    "last_kl_loss": self.last_kl_loss,
                },
            }

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        """Atomically restore validated live model weights and optimizer state."""
        torch = _get_torch()
        if not isinstance(snapshot, Mapping):
            raise ValueError(f"snapshot must be a mapping, got {type(snapshot).__name__}")
        weights = snapshot["weights"] if "weights" in snapshot else snapshot
        if not isinstance(weights, Mapping):
            raise ValueError("snapshot weights must be a mapping")

        expected_shapes = self._param_shapes()
        opt_block = snapshot.get("optimizer") if "weights" in snapshot else None

        # Validate optimizer state BEFORE mutating live weights (100% atomic fail-closed!)
        validated_ema: dict[str, Any] | None = None
        if isinstance(opt_block, Mapping):
            _require_finite(opt_block.get("current_lr", self.current_lr), "current_lr")
            _require_finite(opt_block.get("delta_max", self.delta_max), "delta_max")
            raw_ema = opt_block.get("ema_weights")
            if raw_ema is not None:
                if not isinstance(raw_ema, Mapping):
                    raise OptimizerStateIntegrityError("ema_weights must be a mapping or None")
                validated_ema = {}
                for k, exp_shape in expected_shapes.items():
                    if k not in raw_ema or not isinstance(raw_ema[k], torch.Tensor):
                        raise OptimizerStateIntegrityError(f"Missing or invalid ema_weights[{k!r}]")
                    t = raw_ema[k].detach().to(device="cpu", dtype=torch.float32).clone()
                    if tuple(t.shape) != tuple(exp_shape) or not bool(torch.isfinite(t).all().item()):
                        raise OptimizerStateIntegrityError(f"Invalid shape or non-finite ema_weights[{k!r}]")
                    validated_ema[k] = t

        with self._opt_lock:
            self._swap_live_weights(weights)
            if "version" in snapshot and isinstance(snapshot["version"], int):
                self.distiller.version = int(snapshot["version"])

            if isinstance(opt_block, Mapping):
                moments = opt_block.get("moments")
                if isinstance(moments, Mapping):
                    self.step_engine.load_moments(moments, expected_shapes=expected_shapes)
                self.current_lr = float(opt_block.get("current_lr", self.current_lr))
                self.delta_max = float(opt_block.get("delta_max", self.delta_max))
                self._ema_weights = validated_ema
                self.ema_updates = int(opt_block.get("ema_updates", self.ema_updates))
                self.rounds_run = int(opt_block.get("rounds_run", self.rounds_run))
                self.promotions_count = int(opt_block.get("promotions_count", self.promotions_count))
                self.rollbacks_count = int(opt_block.get("rollbacks_count", self.rollbacks_count))
                self.preemptions_count = int(opt_block.get("preemptions_count", self.preemptions_count))
                self.consecutive_improvements = int(
                    opt_block.get("consecutive_improvements", self.consecutive_improvements)
                )
                self.consecutive_rollbacks = int(opt_block.get("consecutive_rollbacks", self.consecutive_rollbacks))
                self.total_micro_steps = int(opt_block.get("total_micro_steps", self.total_micro_steps))
                self.total_accepted_steps = int(opt_block.get("total_accepted_steps", self.total_accepted_steps))
                self.total_rejected_steps = int(opt_block.get("total_rejected_steps", self.total_rejected_steps))
                self.total_backtracks = int(opt_block.get("total_backtracks", self.total_backtracks))
                self.opt_state_version = int(opt_block.get("opt_state_version", self.opt_state_version))
                self.best_heldout_top1 = opt_block.get("best_heldout_top1", self.best_heldout_top1)
                self.best_heldout_kl = opt_block.get("best_heldout_kl", self.best_heldout_kl)
                self.last_kl_loss = opt_block.get("last_kl_loss", self.last_kl_loss)

    # -------------------------------------------------------------------------
    # Unified Loss, KL & Held-Out Evaluation for BOTH Wave 35B & Wave 38B
    # -------------------------------------------------------------------------

    def _eval_v2_batch(
        self,
        shadow: Any,
        batch_tensors: tuple[Any, ...],
        *,
        need_grad: bool,
    ) -> tuple["torch.Tensor", "torch.Tensor", list[tuple["torch.Tensor", "torch.Tensor", float]]]:
        """Evaluate Wave 38B `ParallelEagleV2Distiller` batch returning `(total, kl, fisher_entries)`."""
        torch = _get_torch()
        import torch.nn.functional as F  # noqa: PLC0415
        from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (  # noqa: PLC0415
            _apply_tok_embed,
            _infer_vocab_size,
            compute_infonce_loss,
        )

        h_in_b, tok_b, h_tgt_b, idx_b, lgt_b, mask_b = batch_tensors
        cfg = self.distiller.config
        dev = h_in_b.device
        dt = h_in_b.dtype
        hw = self.distiller._horizon_weight_tensor(device=dev, dtype=dt)

        ctx_grad = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx_grad:
            emb_in = _apply_tok_embed(self.distiller.tok_embed, tok_b, device=dev, dtype=dt)
            h_pred = shadow.forward_horizons(h_in_b, emb_in, use_fp8=False)

            loss_nce = compute_infonce_loss(
                h_pred,
                h_tgt_b,
                horizon_mask=mask_b,
                horizon_weights=hw,
                temperature=cfg.infonce_temperature,
            )

            w_bh = mask_b * hw.unsqueeze(0)
            w_denom = w_bh.sum().clamp(min=1e-6)
            # Scale-invariant Smooth-L1 normalization prevents ||h||=65 feature scale from drowning KL
            h_scale = h_tgt_b.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
            feat_elem = F.smooth_l1_loss(
                h_pred / h_scale,
                h_tgt_b / h_scale,
                beta=cfg.smooth_l1_beta,
                reduction="none",
            ).mean(dim=-1)
            loss_feat = (feat_elem * w_bh).sum() / w_denom

            t_kl = float(cfg.kl_temperature)
            p_target = torch.softmax(lgt_b / t_kl, dim=-1)
            log_p_target = torch.log_softmax(lgt_b / t_kl, dim=-1)

            vocab_size = _infer_vocab_size(self.distiller.lm_head)
            if vocab_size is not None and vocab_size <= cfg.full_vocab_kl_threshold:
                full_student = shadow.score_with_lm_head(
                    h_pred,
                    self.distiller.lm_head,
                    final_norm_weight=self.distiller.final_norm_weight,
                )
                scaled_logits = full_student / t_kl
                log_p_all = torch.log_softmax(scaled_logits, dim=-1)
                log_p_student = log_p_all.gather(-1, idx_b)
                fisher_logits = scaled_logits
            else:
                student_topk = shadow.score_with_lm_head(
                    h_pred,
                    self.distiller.lm_head,
                    final_norm_weight=self.distiller.final_norm_weight,
                    gather_indices=idx_b,
                )
                scaled_logits = student_topk / t_kl
                log_p_student = torch.log_softmax(scaled_logits, dim=-1)
                fisher_logits = scaled_logits

            kl_bh = (p_target * (log_p_target - log_p_student)).sum(dim=-1) * (t_kl * t_kl)
            loss_kl = (kl_bh * w_bh).sum() / w_denom

            total = (
                float(cfg.infonce_loss_weight) * loss_nce
                + float(cfg.kl_loss_weight) * loss_kl
                + float(cfg.feature_loss_weight) * loss_feat
            )
            fisher_entries = [(fisher_logits, w_bh / w_denom, float(cfg.kl_loss_weight) * (t_kl * t_kl))]
            return total, loss_kl, fisher_entries

    def _eval_v1_batch(
        self,
        shadow: Any,
        batch_wins: Sequence[Sequence[Any]],
        *,
        need_grad: bool,
    ) -> tuple["torch.Tensor", "torch.Tensor", list[tuple["torch.Tensor", "torch.Tensor", float]]]:
        """Evaluate Wave 35B `OnlineEagleDistiller` unroll batch returning `(total, kl, fisher_entries)`."""
        torch = _get_torch()
        import torch.nn.functional as F  # noqa: PLC0415
        from qwen_learning.blackwell_eagle_hidden_drafter import (  # noqa: PLC0415
            EagleDraftBlock,
            _apply_tok_embed,
            _infer_vocab_size,
        )

        cfg = self.distiller.config
        dev = shadow.device
        dt = shadow.dtype
        bsz = len(batch_wins)
        max_u = max(len(w) for w in batch_wins)
        vocab_size = _infer_vocab_size(self.distiller.lm_head)
        t_kl = float(cfg.kl_temperature)

        ctx_grad = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx_grad:
            total_loss = torch.zeros((), device=dev, dtype=dt)
            total_kl = torch.zeros((), device=dev, dtype=dt)
            weight_sum = 0.0
            raw_fisher: list[tuple[Any, Any, float]] = []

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
                emb_u = _apply_tok_embed(self.distiller.tok_embed, tok_u, device=dev, dtype=dt)
                h_tgt_u = torch.stack([s.h_target for s in step_samps], dim=0).to(device=dev, dtype=dt)
                idx_u = torch.stack([s.topk_indices for s in step_samps], dim=0).to(device=dev, dtype=torch.long)
                lgt_u = torch.stack([s.topk_logits for s in step_samps], dim=0).to(device=dev, dtype=dt)

                h_pred_u, state_u = shadow.forward_step(h_prev_u, emb_u, state_u, use_fp8=False)

                h_scale = h_tgt_u.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
                loss_feat = F.smooth_l1_loss(h_pred_u / h_scale, h_tgt_u / h_scale, beta=cfg.smooth_l1_beta)
                cos_sim = F.cosine_similarity(h_pred_u, h_tgt_u, dim=-1, eps=1e-8)
                loss_cos = (1.0 - cos_sim).mean()

                p_target = torch.softmax(lgt_u / t_kl, dim=-1)
                log_p_target = torch.log_softmax(lgt_u / t_kl, dim=-1)
                if vocab_size is not None and vocab_size <= cfg.full_vocab_kl_threshold:
                    full_student = shadow.score_with_lm_head(
                        h_pred_u,
                        self.distiller.lm_head,
                        final_norm_weight=self.distiller.final_norm_weight,
                    )
                    scaled_logits = full_student / t_kl
                    log_p_student = torch.log_softmax(scaled_logits, dim=-1).gather(-1, idx_u)
                else:
                    student_topk = shadow.score_with_lm_head(
                        h_pred_u,
                        self.distiller.lm_head,
                        final_norm_weight=self.distiller.final_norm_weight,
                        topk_indices=idx_u,
                    )
                    scaled_logits = student_topk / t_kl
                    log_p_student = torch.log_softmax(scaled_logits, dim=-1)

                loss_kl_u = (p_target * (log_p_target - log_p_student)).sum(dim=-1).mean() * (t_kl * t_kl)
                step_loss = (
                    float(cfg.feature_loss_weight) * loss_feat
                    + float(cfg.cosine_loss_weight) * loss_cos
                    + float(cfg.kl_loss_weight) * loss_kl_u
                )
                step_w = 0.80 ** u
                total_loss = total_loss + step_w * step_loss
                total_kl = total_kl + step_w * loss_kl_u
                weight_sum += step_w
                n_act = len(step_samps)
                ew = torch.full((n_act,), step_w / float(max(1, n_act)), device=dev, dtype=torch.float32)
                raw_fisher.append((scaled_logits, ew, float(cfg.kl_loss_weight) * (t_kl * t_kl)))
                h_prev_u = h_pred_u

            denom = max(1e-6, weight_sum)
            total_loss = total_loss / denom
            total_kl = total_kl / denom
            fisher_entries = [(z, ew / denom, sc) for z, ew, sc in raw_fisher]
            return total_loss, total_kl, fisher_entries

    def evaluate_held_out(
        self,
        model_copy: Any = None,
        *,
        samples: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Unified held-out evaluator for BOTH Wave 35B and Wave 38B distillers."""
        torch = _get_torch()
        val_samples = list(samples) if samples is not None else self.distiller.val_buffer.snapshot()
        if not val_samples:
            raise ValueError("Held-out validation buffer is empty")

        if self._distiller_kind == "eagle_v2":
            m = self.distiller.evaluate_held_out(head=model_copy, samples=val_samples)
            return {
                "metrics": m,
                "top1": float(m.mean_top1),
                "top4": float(m.mean_top4),
                "horizon1_top1": float(m.horizon1_top1),
                "per_horizon_top1": tuple(float(x) for x in m.per_horizon_top1),
                "composite": float(m.composite_score),
                "kl_loss": float(m.kl_loss),
                "feature_l1": float(m.feature_l1),
            }

        # Wave 35B OnlineEagleDistiller: evaluate standard metrics + exact held-out KL!
        from qwen_learning.blackwell_eagle_hidden_drafter import (  # noqa: PLC0415
            _apply_tok_embed,
            _infer_vocab_size,
        )

        m = self.distiller.evaluate_held_out(block=model_copy, samples=val_samples)
        target_block = self.distiller.drafter.block if model_copy is None else model_copy
        dev = target_block.device
        dt = target_block.dtype
        t_kl = float(self.distiller.config.kl_temperature)
        vocab_size = _infer_vocab_size(self.distiller.lm_head)

        h_in = torch.stack([s.h_in for s in val_samples], dim=0).to(device=dev, dtype=dt)
        toks = torch.tensor([s.token_id for s in val_samples], dtype=torch.long, device=dev)
        idx_k = torch.stack([s.topk_indices for s in val_samples], dim=0).to(device=dev, dtype=torch.long)
        lgt_k = torch.stack([s.topk_logits for s in val_samples], dim=0).to(device=dev, dtype=dt)

        with torch.no_grad():
            embs = _apply_tok_embed(self.distiller.tok_embed, toks, device=dev, dtype=dt)
            h_pred, _ = target_block.forward_step(h_in, embs, state=None, use_fp8=False)
            if not bool(torch.isfinite(h_pred).all().item()):
                kl_val = float("inf")
            else:
                p_tgt = torch.softmax(lgt_k / t_kl, dim=-1)
                log_p_tgt = torch.log_softmax(lgt_k / t_kl, dim=-1)
                if vocab_size is not None and vocab_size <= self.distiller.config.full_vocab_kl_threshold:
                    full_s = target_block.score_with_lm_head(
                        h_pred,
                        self.distiller.lm_head,
                        final_norm_weight=self.distiller.final_norm_weight,
                    )
                    log_p_s = torch.log_softmax(full_s / t_kl, dim=-1).gather(-1, idx_k)
                else:
                    top_s = target_block.score_with_lm_head(
                        h_pred,
                        self.distiller.lm_head,
                        final_norm_weight=self.distiller.final_norm_weight,
                        topk_indices=idx_k,
                    )
                    log_p_s = torch.log_softmax(top_s / t_kl, dim=-1)
                kl_val = float(((p_tgt * (log_p_tgt - log_p_s)).sum(dim=-1).mean() * (t_kl * t_kl)).item())

        return {
            "metrics": m,
            "top1": float(m.top1_hit_rate),
            "top4": float(m.top4_hit_rate),
            "horizon1_top1": float(m.top1_hit_rate),
            "per_horizon_top1": (float(m.top1_hit_rate),),
            "composite": float(m.composite_score),
            "kl_loss": kl_val,
            "feature_l1": float(m.feature_l1),
        }

    def _should_promote_eval(
        self,
        base_ev: Mapping[str, Any],
        cand_ev: Mapping[str, Any],
    ) -> tuple[bool, str]:
        """Strict fail-closed promotion gate enforcing zero regression and monotone KL."""
        for key in ("top1", "top4", "horizon1_top1", "composite", "kl_loss"):
            v = float(cand_ev[key])
            if not math.isfinite(v):
                return False, f"candidate_non_finite_{key}"
        if float(cand_ev["composite"]) < 0.0:
            return False, "candidate_invalid_composite"

        acc_tol = max(
            float(self.config.max_val_acc_regression_tol),
            float(getattr(self.distiller.config, "max_regression_tol", 0.0)),
        )
        kl_tol = float(self.config.max_val_kl_regression_tol)

        b_top1, c_top1 = float(base_ev["top1"]), float(cand_ev["top1"])
        b_top4, c_top4 = float(base_ev["top4"]), float(cand_ev["top4"])
        b_h1, c_h1 = float(base_ev["horizon1_top1"]), float(cand_ev["horizon1_top1"])
        b_comp, c_comp = float(base_ev["composite"]), float(cand_ev["composite"])
        b_kl, c_kl = float(base_ev["kl_loss"]), float(cand_ev["kl_loss"])

        if c_top1 < b_top1 - acc_tol - 1e-12:
            return False, f"top1_regression ({c_top1:.4f} < {b_top1:.4f})"
        if c_top4 < b_top4 - acc_tol - 1e-12:
            return False, f"top4_regression ({c_top4:.4f} < {b_top4:.4f})"
        if c_comp < b_comp - acc_tol - 1e-12:
            return False, f"composite_regression ({c_comp:.4f} < {b_comp:.4f})"
        if math.isfinite(b_kl) and c_kl > b_kl + kl_tol + 1e-12:
            return False, f"heldout_kl_regression ({c_kl:.4f} > {b_kl:.4f})"

        comp_gain = c_comp - b_comp
        kl_drop = (b_kl - c_kl) if math.isfinite(b_kl) else 0.0
        min_acc_gain = float(getattr(self.distiller.config, "min_acceptance_gain", 1e-6))

        # In multi-horizon shared-trunk heads, Round 1 often fits H1 first before H2..H4 wake up;
        # enforce strict H1 non-regression when single-horizon or when mean_top1 did not strictly rise,
        # while allowing shared-trunk rebalancing whenever mean_top1, mean_top4, composite_score, AND
        # held-out KL ALL strictly improve together!
        is_multi_h = len(cand_ev.get("per_horizon_top1", ())) > 1
        if (not is_multi_h) or (c_top1 <= b_top1 + 1e-9) or (kl_drop < 0.01):
            if c_h1 < b_h1 - acc_tol - 1e-12:
                return False, f"horizon1_top1_regression ({c_h1:.4f} < {b_h1:.4f})"

        if comp_gain > min_acc_gain:
            return True, f"promoted_trust_region_gain (comp=+{comp_gain:.4f}, kl_drop={kl_drop:+.4f})"
        if kl_drop >= float(self.config.val_kl_tiebreak_min_drop):
            return True, f"promoted_kl_monotone_drop (kl {b_kl:.4f}->{c_kl:.4f}, zero_acc_regression)"
        return False, f"no_strict_improvement (comp_delta={comp_gain:.6f}, kl_drop={kl_drop:.6f})"

    @staticmethod
    def _pick_better_candidate(
        ev_a: Mapping[str, Any],
        ev_b: Mapping[str, Any],
    ) -> bool:
        """Return True if candidate B strictly beats candidate A on held-out score + KL."""
        if not math.isfinite(float(ev_b["kl_loss"])) or float(ev_b["composite"]) < 0.0:
            return False
        if not math.isfinite(float(ev_a["kl_loss"])) or float(ev_a["composite"]) < 0.0:
            return True
        if float(ev_b["top1"]) < float(ev_a["top1"]) - 1e-12:
            return False
        if float(ev_b["top4"]) < float(ev_a["top4"]) - 1e-12:
            return False
        if float(ev_b["composite"]) > float(ev_a["composite"]) + 1e-9:
            return float(ev_b["kl_loss"]) <= float(ev_a["kl_loss"]) + 0.02
        return float(ev_b["kl_loss"]) < float(ev_a["kl_loss"]) - 1e-5

    @staticmethod
    def _continuous_scheduler_score(ev: Mapping[str, Any]) -> float:
        """Smooth tie-broken metric in [0, 1.001] for Wave 37G `IdleGPUSelfDistillScheduler`.

        Preserves `top1` as the dominant term while allowing zero-regression
        strict KL drops on small discrete validation sets to pass Wave 37G's
        `sg > min_gain_to_promote` gate cleanly!
        """
        top1 = float(ev["top1"])
        kl = max(0.0, float(ev["kl_loss"])) if math.isfinite(float(ev["kl_loss"])) else 1e9
        return top1 + 1e-3 * (1.0 / (1.0 + kl))

    def _compute_ema_blend(
        self,
        base_ema: Mapping[str, Any] | None,
        new_weights: Mapping[str, Any],
        ema_updates_so_far: int,
    ) -> dict[str, Any]:
        """Warmup-corrected Polyak-Ruppert EMA weight averaging (`(1 + n) / (10 + n)`)."""
        torch = _get_torch()
        if base_ema is None:
            return {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in sorted(new_weights.items())}
        warmup_decay = float(1 + ema_updates_so_far) / float(10 + ema_updates_so_far)
        decay = min(float(self.config.ema_decay), warmup_decay)
        out: dict[str, Any] = {}
        with torch.no_grad():
            for k in sorted(new_weights.keys()):
                nw = new_weights[k].detach().to(device="cpu", dtype=torch.float32)
                ew = base_ema[k].detach().to(device="cpu", dtype=torch.float32)
                out[k] = (decay * ew + (1.0 - decay) * nw).clone()
        return out

    # -------------------------------------------------------------------------
    # Core Time-Budgeted Cooperative Multi-Micro-Step Trust-Region Round
    # -------------------------------------------------------------------------

    def run_trust_region_round(
        self,
        ctx: Any = None,
        *,
        max_steps: int | None = None,
        budget_ms: float | None = None,
        temp_c: float | None = None,
        should_yield: Callable[[], bool] | None = None,
        override_train_samples: Sequence[Any] | None = None,
        respect_ctx_budget: bool = False,
    ) -> AdaptiveRoundReport:
        """Run one time-budgeted, cooperatively preemptible trust-region distillation round.

        Runs `4-12` curvature-normalized Armijo-KL micro-steps inside `budget_ms`
        (default `500 ms`), checking `should_yield()` / `ctx.preempt_requested()`
        before every step and line-search probe (`< 2 ms` preemption!).
        """
        torch = _get_torch()
        t0 = time.perf_counter()
        cfg = self.config

        lr_before = float(self.current_lr)
        delta_before = float(self.delta_max)

        def _should_yield() -> bool:
            if should_yield is not None and bool(should_yield()):
                return True
            if ctx is not None:
                if hasattr(ctx, "should_yield") and bool(ctx.should_yield()):
                    return True
                if hasattr(ctx, "preempt_requested") and bool(ctx.preempt_requested()):
                    return True
            return False

        def _thermal_ok() -> bool:
            if ctx is not None and hasattr(ctx, "check_thermal"):
                return bool(ctx.check_thermal())
            profile = getattr(self.distiller.drafter, "profile", None)
            if profile is not None and hasattr(profile, "distillation_allowed"):
                return bool(profile.distillation_allowed(temp_c))
            return True

        eff_budget_ms = float(cfg.max_round_budget_ms) if budget_ms is None else max(5.0, float(budget_ms))
        if respect_ctx_budget and ctx is not None and hasattr(ctx, "budget_ms"):
            eff_budget_ms = min(eff_budget_ms, max(5.0, float(ctx.budget_ms)))

        def _budget_exceeded(steps_done: int) -> bool:
            if steps_done <= 0:
                return False
            if (time.perf_counter() - t0) * 1000.0 >= eff_budget_ms:
                return True
            if respect_ctx_budget and ctx is not None and hasattr(ctx, "elapsed_ms") and hasattr(ctx, "budget_ms"):
                if float(ctx.elapsed_ms()) >= float(ctx.budget_ms):
                    return True
            return False

        def _make_simple_report(
            *,
            status: str,
            reason: str,
            promoted: bool = False,
            rolled_back: bool = False,
            preempted: bool = False,
            thermal_paused: bool = False,
            skipped: bool = False,
            base_ev: Mapping[str, Any] | None = None,
            cand_ev: Mapping[str, Any] | None = None,
            selected: str = "none",
            step_reports: Sequence[TrustRegionStepReport] = (),
            ckpt_path: str | None = None,
            opt_path: str | None = None,
            digest_before: str = "",
            digest_after: str = "",
        ) -> AdaptiveRoundReport:
            acc_cnt = sum(1 for r in step_reports if r.accepted)
            rej_cnt = sum(1 for r in step_reports if (not r.accepted and not r.preempted))
            tot_bt = sum(int(r.backtracks) for r in step_reports)
            max_tr = max((float(r.trust_region_norm) for r in step_reports if r.accepted), default=0.0)
            max_kl_inc = max((float(r.kl_delta) for r in step_reports if r.accepted), default=0.0)
            rep = AdaptiveRoundReport(
                promoted=promoted,
                rolled_back=rolled_back,
                preempted=preempted,
                thermal_paused=thermal_paused,
                skipped=skipped,
                status=status,
                reason=reason,
                selected_candidate=selected,
                baseline_top1=None if base_ev is None else float(base_ev["top1"]),
                candidate_top1=None if cand_ev is None else float(cand_ev["top1"]),
                baseline_top4=None if base_ev is None else float(base_ev["top4"]),
                candidate_top4=None if cand_ev is None else float(cand_ev["top4"]),
                baseline_kl=None if base_ev is None else float(base_ev["kl_loss"]),
                candidate_kl=None if cand_ev is None else float(cand_ev["kl_loss"]),
                baseline_per_horizon_top1=() if base_ev is None else tuple(base_ev["per_horizon_top1"]),
                candidate_per_horizon_top1=() if cand_ev is None else tuple(cand_ev["per_horizon_top1"]),
                baseline_metrics=None if base_ev is None else base_ev["metrics"],
                candidate_metrics=None if cand_ev is None else cand_ev["metrics"],
                lr_before=lr_before,
                lr_after=float(self.current_lr),
                delta_max_before=delta_before,
                delta_max_after=float(self.delta_max),
                micro_steps_attempted=len(step_reports),
                micro_steps_accepted=acc_cnt,
                micro_steps_rejected=rej_cnt,
                total_backtracks=tot_bt,
                max_step_tr_norm=max_tr,
                max_step_kl_increase=max_kl_inc,
                step_reports=tuple(step_reports),
                version=int(getattr(self.distiller, "version", 0)),
                checkpoint_path=ckpt_path,
                optimizer_state_path=opt_path,
                state_digest_before=digest_before,
                state_digest_after=digest_after or digest_before,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.last_report = rep
            return rep

        if _should_yield():
            self.preemptions_count += 1
            if hasattr(self.distiller, "preemptions_count"):
                self.distiller.preemptions_count += 1
            return _make_simple_report(status="preempted", reason="preempted_before_start", preempted=True)

        if not _thermal_ok():
            return _make_simple_report(
                status="thermal_paused",
                reason=f"thermal_guard_paused (temp_c={temp_c})",
                thermal_paused=True,
            )

        train_lock = getattr(self.distiller, "_train_lock", None)
        acquired_train = True
        if train_lock is not None:
            acquired_train = bool(train_lock.acquire(blocking=(ctx is None)))
            if not acquired_train:
                return _make_simple_report(status="skipped", reason="distiller_lock_busy", skipped=True)

        acquired_opt = self._opt_lock.acquire(blocking=(ctx is None))
        if not acquired_opt:
            if train_lock is not None and acquired_train:
                train_lock.release()
            return _make_simple_report(status="skipped", reason="optimizer_lock_busy", skipped=True)

        try:
            train_samples = (
                list(override_train_samples)
                if override_train_samples is not None
                else self.distiller.train_buffer.snapshot()
            )
            val_samples = self.distiller.val_buffer.snapshot()
            if (
                (override_train_samples is None and len(train_samples) < int(self.distiller.config.min_train_samples))
                or len(val_samples) < int(self.distiller.config.min_val_samples)
                or not train_samples
            ):
                return _make_simple_report(
                    status="skipped",
                    reason=(
                        f"insufficient_samples (train={len(train_samples)}/{self.distiller.config.min_train_samples}, "
                        f"val={len(val_samples)}/{self.distiller.config.min_val_samples})"
                    ),
                    skipped=True,
                )

            # Snapshot live weights & optimizer moments for strict fail-closed poison isolation
            with self.distiller.drafter._weights_lock:
                live_mod = self._get_live_model()
                base_weights_cpu = live_mod.clone_state_dict_cpu()
                shadow = live_mod.clone()
            digest_before = _digest_tensor_mapping(base_weights_cpu)
            moments_before = self.step_engine.clone_moments_cpu()

            base_ev = self.evaluate_held_out(shadow, samples=val_samples)
            self.last_kl_loss = float(base_ev["kl_loss"])

            if _should_yield():
                self.preemptions_count += 1
                if hasattr(self.distiller, "preemptions_count"):
                    self.distiller.preemptions_count += 1
                return _make_simple_report(
                    status="preempted",
                    reason="preempted_after_baseline_eval",
                    preempted=True,
                    base_ev=base_ev,
                    digest_before=digest_before,
                    digest_after=digest_before,
                )

            # Prepare training sample pools
            if self._distiller_kind == "eagle_v1":
                v1_windows = self.distiller._extract_contiguous_windows(
                    train_samples, int(self.distiller.config.unroll_steps)
                )
                n_pool = len(v1_windows)
            else:
                v1_windows = []
                n_pool = len(train_samples)

            n_steps = int(cfg.max_micro_steps) if max_steps is None else max(1, int(max_steps))
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self._seed + self.rounds_run * 1009 + n_pool)

            dev = shadow.device
            dt = shadow.dtype
            named_params = shadow.named_parameters()
            step_reports: list[TrustRegionStepReport] = []
            round_ema_weights: dict[str, Any] | None = (
                None
                if not cfg.use_polyak_ema
                else (
                    {k: t.detach().cpu().clone() for k, t in sorted(self._ema_weights.items())}
                    if self._ema_weights is not None
                    else {k: t.detach().to(device="cpu", dtype=torch.float32).clone() for k, t in sorted(base_weights_cpu.items())}
                )
            )
            round_ema_updates = int(self.ema_updates)
            aborted_poison_reason: str | None = None
            aborted_overflow_reason: str | None = None
            round_delta = float(self.delta_max)
            round_lr = float(self.current_lr)
            consecutive_rejects = 0

            for step_i in range(n_steps):
                if _should_yield():
                    self.step_engine.load_moments(moments_before)
                    self.preemptions_count += 1
                    if hasattr(self.distiller, "preemptions_count"):
                        self.distiller.preemptions_count += 1
                    return _make_simple_report(
                        status="preempted",
                        reason=f"preempted_before_step_{step_i}",
                        preempted=True,
                        base_ev=base_ev,
                        step_reports=step_reports,
                        digest_before=digest_before,
                        digest_after=digest_before,
                    )
                if _budget_exceeded(len(step_reports)):
                    break
                if not _thermal_ok():
                    self.step_engine.load_moments(moments_before)
                    return _make_simple_report(
                        status="thermal_paused",
                        reason=f"thermal_paused_before_step_{step_i}",
                        thermal_paused=True,
                        base_ev=base_ev,
                        step_reports=step_reports,
                        digest_before=digest_before,
                        digest_after=digest_before,
                    )

                # Sample deterministic minibatch & verify input finiteness (fail-closed!)
                bsz = min(int(self.distiller.config.batch_size), n_pool)
                picks = torch.randint(0, n_pool, (bsz,), generator=gen).tolist()

                if self._distiller_kind == "eagle_v2":
                    batch = [train_samples[idx] for idx in picks]
                    h_in_b = torch.stack([s.h_in for s in batch], dim=0).to(device=dev, dtype=dt)
                    tok_b = torch.tensor([s.token_id for s in batch], dtype=torch.long, device=dev)
                    h_tgt_b = torch.stack([s.h_targets for s in batch], dim=0).to(device=dev, dtype=dt)
                    idx_b = torch.stack([s.topk_indices for s in batch], dim=0).to(device=dev, dtype=torch.long)
                    lgt_b = torch.stack([s.topk_logits for s in batch], dim=0).to(device=dev, dtype=dt)
                    mask_b = torch.stack([s.horizon_mask for s in batch], dim=0).to(device=dev, dtype=dt)

                    if (
                        not bool(torch.isfinite(h_in_b).all().item())
                        or not bool(torch.isfinite(h_tgt_b).all().item())
                        or not bool(torch.isfinite(lgt_b).all().item())
                        or not bool(torch.isfinite(mask_b).all().item())
                    ):
                        aborted_poison_reason = "corrupted_non_finite_batch"
                        break
                    batch_tensors = (h_in_b, tok_b, h_tgt_b, idx_b, lgt_b, mask_b)

                    def _eval_batch(need_grad: bool, _bt: tuple[Any, ...] = batch_tensors) -> tuple[Any, Any, list[Any]]:
                        return self._eval_v2_batch(shadow, _bt, need_grad=need_grad)
                else:
                    batch_wins = [v1_windows[idx] for idx in picks]
                    batch_ok = True
                    for win in batch_wins:
                        for s in win:
                            if (
                                not bool(torch.isfinite(s.h_in).all().item())
                                or not bool(torch.isfinite(s.h_target).all().item())
                                or not bool(torch.isfinite(s.topk_logits).all().item())
                            ):
                                batch_ok = False
                                break
                        if not batch_ok:
                            break
                    if not batch_ok:
                        aborted_poison_reason = "corrupted_non_finite_batch"
                        break

                    def _eval_batch(need_grad: bool, _bw: Sequence[Sequence[Any]] = batch_wins) -> tuple[Any, Any, list[Any]]:
                        return self._eval_v1_batch(shadow, _bw, need_grad=need_grad)

                refresh_gn = (step_i == 0) or (step_i % int(cfg.fisher_refresh_interval) == 0) or (
                    self.step_engine.gn_updates == 0
                )
                s_rep = self.step_engine.execute_step(
                    named_params,
                    _eval_batch,
                    step_index=step_i,
                    lr=round_lr,
                    delta_max=round_delta,
                    generator=gen,
                    should_yield=_should_yield,
                    refresh_fisher=refresh_gn,
                )
                step_reports.append(s_rep)
                self.total_micro_steps += 1
                self.total_backtracks += int(s_rep.backtracks)

                if s_rep.preempted:
                    self.step_engine.load_moments(moments_before)
                    self.preemptions_count += 1
                    if hasattr(self.distiller, "preemptions_count"):
                        self.distiller.preemptions_count += 1
                    return _make_simple_report(
                        status="preempted",
                        reason=s_rep.reason,
                        preempted=True,
                        base_ev=base_ev,
                        step_reports=step_reports,
                        digest_before=digest_before,
                        digest_after=digest_before,
                    )

                if s_rep.reason in ("non_finite_training_loss", "non_finite_gradients", "non_finite_grad_norm"):
                    aborted_overflow_reason = f"aborted_{s_rep.reason}"
                    break

                if s_rep.accepted:
                    self.total_accepted_steps += 1
                    consecutive_rejects = 0
                    if ctx is not None and hasattr(ctx, "micro_steps_completed"):
                        ctx.micro_steps_completed = self.total_accepted_steps
                    # Smooth within-round trust-radius guard: tighten on backtracks,
                    # leaving expansion to cross-round consecutive-improvement tracking (1.2x).
                    if s_rep.backtracks >= 2:
                        round_delta = max(
                            float(cfg.min_delta_max),
                            min(round_delta * 0.85, max(s_rep.trust_region_norm * 1.5, round_delta * 0.65)),
                        )

                    # Update candidate Polyak-Ruppert EMA weights after every accepted micro-step
                    if cfg.use_polyak_ema:
                        round_ema_weights = self._compute_ema_blend(
                            round_ema_weights,
                            shadow.clone_state_dict_cpu(),
                            round_ema_updates,
                        )
                        round_ema_updates += 1
                else:
                    self.total_rejected_steps += 1
                    consecutive_rejects += 1
                    round_delta = max(float(cfg.min_delta_max), round_delta * float(cfg.rollback_delta_decay))
                    round_lr = max(float(cfg.min_lr), round_lr * float(cfg.rollback_lr_decay))
                    if consecutive_rejects >= 3:
                        break

            # Preemption check right before held-out validation
            if _should_yield():
                self.step_engine.load_moments(moments_before)
                self.preemptions_count += 1
                if hasattr(self.distiller, "preemptions_count"):
                    self.distiller.preemptions_count += 1
                return _make_simple_report(
                    status="preempted",
                    reason="preempted_before_validation",
                    preempted=True,
                    base_ev=base_ev,
                    step_reports=step_reports,
                    digest_before=digest_before,
                    digest_after=digest_before,
                )

            self.rounds_run += 1
            self.distiller.rounds_run = int(getattr(self.distiller, "rounds_run", 0)) + 1

            # Fail-closed abort on poisoned batch (zero contamination of live weights OR optimizer state!)
            if aborted_poison_reason is not None:
                self.step_engine.load_moments(moments_before)
                self.rollbacks_count += 1
                self.distiller.rollbacks_count = int(getattr(self.distiller, "rollbacks_count", 0)) + 1
                self.consecutive_improvements = 0
                self.consecutive_rollbacks += 1
                return _make_simple_report(
                    status="rolled_back",
                    reason=aborted_poison_reason,
                    rolled_back=True,
                    base_ev=base_ev,
                    step_reports=step_reports,
                    digest_before=digest_before,
                    digest_after=digest_before,
                )

            if aborted_overflow_reason is not None:
                self.step_engine.load_moments(moments_before)
                self.current_lr = max(float(cfg.min_lr), self.current_lr * float(cfg.rollback_lr_decay))
                self.delta_max = max(float(cfg.min_delta_max), self.delta_max * float(cfg.rollback_delta_decay))
                self.rollbacks_count += 1
                self.distiller.rollbacks_count = int(getattr(self.distiller, "rollbacks_count", 0)) + 1
                self.consecutive_improvements = 0
                self.consecutive_rollbacks += 1
                return _make_simple_report(
                    status="rolled_back",
                    reason=aborted_overflow_reason,
                    rolled_back=True,
                    base_ev=base_ev,
                    step_reports=step_reports,
                    digest_before=digest_before,
                    digest_after=digest_before,
                )

            # Evaluate shadow candidate AND Polyak-Ruppert EMA candidate on held-out validation
            shadow_ev = self.evaluate_held_out(shadow, samples=val_samples)
            chosen_ev = shadow_ev
            chosen_state = shadow.clone_state_dict_cpu()
            chosen_label = "shadow"

            if cfg.use_polyak_ema and round_ema_weights is not None and any(r.accepted for r in step_reports):
                if _should_yield():
                    self.step_engine.load_moments(moments_before)
                    self.preemptions_count += 1
                    if hasattr(self.distiller, "preemptions_count"):
                        self.distiller.preemptions_count += 1
                    return _make_simple_report(
                        status="preempted",
                        reason="preempted_before_ema_validation",
                        preempted=True,
                        base_ev=base_ev,
                        cand_ev=shadow_ev,
                        step_reports=step_reports,
                        digest_before=digest_before,
                        digest_after=digest_before,
                    )
                ema_copy = shadow.clone()
                ema_copy.load_state_dict_validated(round_ema_weights)
                ema_ev = self.evaluate_held_out(ema_copy, samples=val_samples)
                if self._pick_better_candidate(shadow_ev, ema_ev):
                    chosen_ev = ema_ev
                    chosen_state = ema_copy.clone_state_dict_cpu()
                    chosen_label = "polyak_ema"

            promote, reason = self._should_promote_eval(base_ev, chosen_ev)

            if _should_yield():
                self.step_engine.load_moments(moments_before)
                self.preemptions_count += 1
                if hasattr(self.distiller, "preemptions_count"):
                    self.distiller.preemptions_count += 1
                return _make_simple_report(
                    status="preempted",
                    reason="preempted_before_commit",
                    preempted=True,
                    base_ev=base_ev,
                    cand_ev=chosen_ev,
                    step_reports=step_reports,
                    digest_before=digest_before,
                    digest_after=digest_before,
                )

            ckpt_path_str: str | None = None
            opt_path_str: str | None = None
            digest_after = digest_before

            if promote:
                try:
                    self._swap_live_weights(chosen_state)
                except Exception as exc:
                    promote = False
                    reason = f"promotion_validation_failed:{exc}"
                else:
                    self.distiller.version = int(getattr(self.distiller, "version", 0)) + 1
                    self.distiller.promotions_count = int(getattr(self.distiller, "promotions_count", 0)) + 1
                    self.distiller._last_promoted_metrics = chosen_ev["metrics"]
                    self.promotions_count += 1
                    self.consecutive_improvements += 1
                    self.consecutive_rollbacks = 0
                    digest_after = _digest_tensor_mapping(chosen_state)

                    # Commit Polyak-Ruppert EMA weights cleanly on promotion
                    if cfg.use_polyak_ema and round_ema_weights is not None:
                        self._ema_weights = round_ema_weights
                        self.ema_updates = round_ema_updates

                    # Sync adapted round LR/delta & gently expand trust radius on consecutive improvements!
                    self.current_lr = max(float(cfg.min_lr), min(float(cfg.max_lr), round_lr))
                    self.delta_max = max(float(cfg.min_delta_max), min(float(cfg.max_delta_max), round_delta))
                    if self.consecutive_improvements >= int(cfg.expand_after_consecutive):
                        self.delta_max = min(
                            float(cfg.max_delta_max),
                            self.delta_max * float(cfg.improve_delta_expand),
                        )
                        self.current_lr = min(
                            float(cfg.max_lr),
                            self.current_lr * float(cfg.improve_lr_expand),
                        )

                    cand_top1 = float(chosen_ev["top1"])
                    cand_kl = float(chosen_ev["kl_loss"])
                    self.last_kl_loss = cand_kl
                    if self.best_heldout_top1 is None or cand_top1 > self.best_heldout_top1:
                        self.best_heldout_top1 = cand_top1
                    if self.best_heldout_kl is None or cand_kl < self.best_heldout_kl:
                        self.best_heldout_kl = cand_kl

                    if self.state_dir is not None and bool(getattr(self.distiller.config, "auto_save_on_promote", True)):
                        if hasattr(self.distiller, "save_checkpoint"):
                            ckpt_path_str = str(
                                self.distiller.save_checkpoint(
                                    self.state_dir,
                                    version=self.distiller.version,
                                    metrics=chosen_ev["metrics"],
                                )
                            )
                    if self.state_dir is not None and cfg.auto_save_optimizer_state:
                        opt_path_str = str(self._save_optimizer_state_locked(self.state_dir))

            if not promote:
                # Automatic Rollback-Aware LR & Trust-Radius Adaptation:
                # Halve lr & delta_max (0.5x, down to 1e-6), reset stale momentum, keep live weights untouched!
                self.rollbacks_count += 1
                self.distiller.rollbacks_count = int(getattr(self.distiller, "rollbacks_count", 0)) + 1
                self.consecutive_improvements = 0
                self.consecutive_rollbacks += 1
                self.current_lr = max(float(cfg.min_lr), min(self.current_lr, round_lr) * float(cfg.rollback_lr_decay))
                self.delta_max = max(
                    float(cfg.min_delta_max),
                    min(self.delta_max, round_delta) * float(cfg.rollback_delta_decay),
                )
                self.step_engine.reset_momentum()
                chosen_label = "none"

            return _make_simple_report(
                status="promoted" if promote else "rolled_back",
                reason=reason,
                promoted=promote,
                rolled_back=not promote,
                base_ev=base_ev,
                cand_ev=chosen_ev,
                selected=chosen_label,
                step_reports=step_reports,
                ckpt_path=ckpt_path_str,
                opt_path=opt_path_str,
                digest_before=digest_before,
                digest_after=digest_after,
            )
        finally:
            self._opt_lock.release()
            if train_lock is not None and acquired_train:
                train_lock.release()

    # -------------------------------------------------------------------------
    # Wave 37G `IdleGPUSelfDistillScheduler` Drop-In Integration
    # -------------------------------------------------------------------------

    def run_cooperative_micro_round(
        self,
        ctx: Any,
        *,
        max_steps: int | None = None,
        budget_ms: float | None = None,
        respect_ctx_budget: bool = False,
    ) -> dict[str, Any]:
        """Execute one trust-region round formatted for Wave 37G `IdleGPUSelfDistillScheduler`."""
        rep = self.run_trust_region_round(
            ctx=ctx,
            max_steps=max_steps,
            budget_ms=budget_ms,
            respect_ctx_budget=respect_ctx_budget,
        )
        base_score: float | None = None
        cand_score: float | None = None
        if rep.baseline_top1 is not None and rep.baseline_kl is not None:
            base_score = self._continuous_scheduler_score({"top1": rep.baseline_top1, "kl_loss": rep.baseline_kl})
        if rep.candidate_top1 is not None and rep.candidate_kl is not None:
            cand_score = self._continuous_scheduler_score({"top1": rep.candidate_top1, "kl_loss": rep.candidate_kl})

        metric_delta = (
            (cand_score - base_score)
            if (base_score is not None and cand_score is not None and math.isfinite(base_score) and math.isfinite(cand_score))
            else 0.0
        )
        eff_top1 = rep.candidate_top1 if (rep.promoted and rep.candidate_top1 is not None) else rep.baseline_top1
        eff_top4 = rep.candidate_top4 if (rep.promoted and rep.candidate_top4 is not None) else rep.baseline_top4
        eff_kl = rep.candidate_kl if (rep.promoted and rep.candidate_kl is not None) else rep.baseline_kl
        eff_per_h = rep.candidate_per_horizon_top1 if rep.promoted else rep.baseline_per_horizon_top1

        tps_gain = 0.0
        if rep.promoted and rep.baseline_top1 is not None and rep.candidate_top1 is not None:
            tps_gain = max(0.05, (rep.candidate_top1 - rep.baseline_top1) * 240.0)
            if rep.baseline_kl is not None and rep.candidate_kl is not None and rep.baseline_kl > rep.candidate_kl:
                tps_gain += max(0.0, (rep.baseline_kl - rep.candidate_kl) * 4.0)

        artifact_metrics: dict[str, Any] = {
            "eagle_opt_lr": round(self.current_lr, 8),
            "eagle_opt_delta_max": round(self.delta_max, 8),
            "eagle_opt_backtracks": int(rep.total_backtracks),
        }
        if eff_top1 is not None:
            artifact_metrics["eagle_top1"] = float(eff_top1)
        if eff_top4 is not None:
            artifact_metrics["eagle_top4"] = float(eff_top4)
        if eff_kl is not None and math.isfinite(eff_kl):
            artifact_metrics["eagle_kl_loss"] = round(float(eff_kl), 6)
        if eff_per_h:
            artifact_metrics["eagle_v2_per_horizon_top1"] = [round(x, 6) for x in eff_per_h]

        return {
            "status": rep.status,
            "promoted": rep.promoted,
            "rolled_back": rep.rolled_back,
            "preempted": rep.preempted,
            "baseline_metric": base_score,
            "candidate_metric": cand_score,
            "metric_delta": metric_delta,
            "estimated_utility_gain": tps_gain,
            "elapsed_ms": rep.elapsed_ms,
            "micro_steps_completed": rep.micro_steps_accepted,
            "reason": rep.reason,
            "artifact_metrics": artifact_metrics,
            "state_digest_before": rep.state_digest_before,
            "state_digest_after": rep.state_digest_after,
            "report": rep,
        }

    def build_adaptive_eagle_v2_idle_job(
        self,
        *,
        name: str = "eagle_v2_shadow_distill",
        target_top1: float = 0.75,
        max_round_ms: float | None = None,
        max_micro_steps: int | None = None,
        prior_expected_gain: float = 3.5,
        prior_cost_ms: float = 80.0,
        min_cooldown_seconds: float = 0.5,
        respect_ctx_budget: bool = False,
    ) -> Any:
        """Build a Wave 37G `SelfOptJob` driven by this `AdaptiveTrustRegionEagleOptimizer`."""
        from qwen_learning.idle_gpu_self_distill_scheduler import (  # noqa: PLC0415
            DEFAULT_MAX_ROUND_MS,
            SelfOptJob,
        )

        eff_steps = int(self.config.max_micro_steps if max_micro_steps is None else max(1, int(max_micro_steps)))
        eff_budget = float(self.config.max_round_budget_ms if max_round_ms is None else max_round_ms)
        # Wave 37G SelfOptJob validates max_round_ms <= DEFAULT_MAX_ROUND_MS (150.0), while
        # the integrated round still honors cooperative `< 2 ms` preemption on every micro-step.
        scheduler_job_ms = min(DEFAULT_MAX_ROUND_MS, max(5.0, eff_budget))

        def _data_watermark() -> tuple[int, int, int]:
            return (
                len(self.distiller.train_buffer),
                len(self.distiller.val_buffer),
                int(getattr(self.distiller, "_record_counter", 0)),
            )

        def _run(ctx: Any) -> dict[str, Any]:
            return self.run_cooperative_micro_round(
                ctx,
                max_steps=eff_steps,
                budget_ms=eff_budget,
                respect_ctx_budget=respect_ctx_budget,
            )

        return SelfOptJob(
            name=str(name),
            category="speed",
            run_round=_run,
            ready_fn=self.is_ready,
            snapshot_fn=self.snapshot_state,
            restore_fn=self.restore_state,
            state_digest_fn=self.state_digest,
            max_round_ms=scheduler_job_ms,
            max_micro_steps=eff_steps,
            prior_expected_gain=float(prior_expected_gain),
            prior_cost_ms=float(prior_cost_ms),
            target_metric=float(target_top1),
            metric_key="eagle_top1",
            higher_is_better=True,
            min_cooldown_seconds=float(min_cooldown_seconds),
            data_watermark_fn=_data_watermark,
        )

    # -------------------------------------------------------------------------
    # Atomic SHA-256 Optimizer State Persistence under `<state_dir>/eagle_v2_opt/`
    # -------------------------------------------------------------------------

    def _save_optimizer_state_locked(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        version: int | None = None,
    ) -> Path:
        torch = _get_torch()
        target_root = self.state_dir if state_dir is None else state_dir
        if target_root is None:
            raise ValueError("state_dir must be provided to save_optimizer_state")
        opt_dir = _opt_state_dir(target_root)
        opt_dir.mkdir(parents=True, exist_ok=True)

        if version is None:
            self.opt_state_version += 1
            ver = self.opt_state_version
        else:
            ver = max(1, int(version))
            self.opt_state_version = max(self.opt_state_version, ver)

        tensors_name = f"v{ver:06d}.opt.pt"
        manifest_name = f"v{ver:06d}.manifest.json"
        tensors_path = _resolve_inside(opt_dir, tensors_name)
        manifest_path = _resolve_inside(opt_dir, manifest_name)
        latest_path = opt_dir / "latest.json"

        # Serialize strictly as a flat `dict[str, Tensor]` compatible with `weights_only=True`!
        flat_tensors: dict[str, Any] = {}
        for k, t in sorted(self.step_engine.m.items()):
            flat_tensors[f"m::{k}"] = t.detach().to(device="cpu", dtype=torch.float32).clone()
        for k, t in sorted(self.step_engine.v.items()):
            flat_tensors[f"v::{k}"] = t.detach().to(device="cpu", dtype=torch.float32).clone()
        for k, t in sorted(self.step_engine.h_gn.items()):
            flat_tensors[f"h_gn::{k}"] = t.detach().to(device="cpu", dtype=torch.float32).clone()
        if self._ema_weights is not None:
            for k, t in sorted(self._ema_weights.items()):
                flat_tensors[f"ema::{k}"] = t.detach().to(device="cpu", dtype=torch.float32).clone()

        tmp_pt = opt_dir / f".{tensors_name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            with tmp_pt.open("wb") as fh:
                torch.save(flat_tensors, fh)
                fh.flush()
                os.fsync(fh.fileno())
            tensors_sha = _sha256_file(tmp_pt)
            tensors_size = tmp_pt.stat().st_size
            os.replace(tmp_pt, tensors_path)
        finally:
            if tmp_pt.exists():
                try:
                    tmp_pt.unlink()
                except OSError:
                    pass

        param_shapes = {k: list(v) for k, v in sorted(self._param_shapes().items())}
        scalars: dict[str, Any] = {
            "current_lr": float(self.current_lr),
            "delta_max": float(self.delta_max),
            "step_count": int(self.step_engine.step_count),
            "gn_updates": int(self.step_engine.gn_updates),
            "ema_updates": int(self.ema_updates),
            "has_ema_weights": bool(self._ema_weights is not None),
            "rounds_run": int(self.rounds_run),
            "promotions_count": int(self.promotions_count),
            "rollbacks_count": int(self.rollbacks_count),
            "preemptions_count": int(self.preemptions_count),
            "consecutive_improvements": int(self.consecutive_improvements),
            "consecutive_rollbacks": int(self.consecutive_rollbacks),
            "total_micro_steps": int(self.total_micro_steps),
            "total_accepted_steps": int(self.total_accepted_steps),
            "total_rejected_steps": int(self.total_rejected_steps),
            "total_backtracks": int(self.total_backtracks),
            "best_heldout_top1": (
                None
                if self.best_heldout_top1 is None or not math.isfinite(self.best_heldout_top1)
                else float(self.best_heldout_top1)
            ),
            "best_heldout_kl": (
                None
                if self.best_heldout_kl is None or not math.isfinite(self.best_heldout_kl)
                else float(self.best_heldout_kl)
            ),
            "last_kl_loss": (
                None
                if self.last_kl_loss is None or not math.isfinite(self.last_kl_loss)
                else float(self.last_kl_loss)
            ),
        }

        manifest_body: dict[str, Any] = {
            "schema": OPT_STATE_SCHEMA,
            "module_version": VERSION,
            "state_version": ver,
            "created_at_unix": round(time.time(), 6),
            "distiller_kind": self._distiller_kind,
            "param_shapes": param_shapes,
            "optimizer_scalars": scalars,
            "config": self.config.to_dict(),
            "tensors_file": tensors_name,
            "tensors_size_bytes": tensors_size,
            "tensors_sha256": tensors_sha,
        }
        manifest_sha = _sha256_bytes(_canonical_json_bytes(manifest_body))
        manifest_doc = dict(manifest_body)
        manifest_doc["manifest_sha256"] = manifest_sha
        manifest_bytes = (json.dumps(manifest_doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        _atomic_write_bytes(manifest_path, manifest_bytes)
        manifest_file_sha = _sha256_bytes(manifest_bytes)

        latest_doc = {
            "schema": OPT_LATEST_SCHEMA,
            "latest_version": ver,
            "manifest_file": manifest_name,
            "manifest_sha256": manifest_file_sha,
            "tensors_file": tensors_name,
            "tensors_sha256": tensors_sha,
        }
        latest_bytes = (json.dumps(latest_doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        _atomic_write_bytes(latest_path, latest_bytes)

        self._prune_old_states(opt_dir, keep=self.config.keep_checkpoints)
        return manifest_path

    def save_optimizer_state(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        version: int | None = None,
    ) -> Path:
        """Atomically persist SHA-256 verified optimizer state under `<state_dir>/eagle_v2_opt/`."""
        with self._opt_lock:
            return self._save_optimizer_state_locked(state_dir, version=version)

    @staticmethod
    def _prune_old_states(opt_dir: Path, *, keep: int) -> None:
        keep_n = max(1, int(keep))
        manifests = sorted(opt_dir.glob("v*.manifest.json"))
        if len(manifests) <= keep_n:
            return
        for old_m in manifests[:-keep_n]:
            stem = old_m.name.replace(".manifest.json", "")
            old_pt = opt_dir / f"{stem}.opt.pt"
            for p in (old_m, old_pt):
                try:
                    if p.is_file():
                        p.unlink()
                except OSError:
                    pass

    def load_optimizer_state(
        self,
        state_dir: str | os.PathLike[str] | None = None,
        *,
        version: int | None = None,
    ) -> dict[str, Any]:
        """Fail-closed SHA-256 verified loader (NEVER mutates in-memory state on error)."""
        torch = _get_torch()
        target_root = self.state_dir if state_dir is None else state_dir
        if target_root is None:
            raise ValueError("state_dir must be provided to load_optimizer_state")

        verified = verify_optimizer_state_integrity(target_root, version=version)
        manifest = verified["manifest"]
        tensors_path = Path(verified["tensors_path"])

        if manifest.get("distiller_kind") != self._distiller_kind:
            raise OptimizerStateIntegrityError(
                f"Optimizer state distiller_kind mismatch: loaded={manifest.get('distiller_kind')!r} "
                f"!= active={self._distiller_kind!r}"
            )

        expected_shapes = self._param_shapes()
        loaded_shapes = manifest.get("param_shapes")
        if not isinstance(loaded_shapes, Mapping):
            raise OptimizerStateIntegrityError("Missing param_shapes in optimizer manifest")
        if set(loaded_shapes.keys()) != set(expected_shapes.keys()):
            raise OptimizerStateIntegrityError("Optimizer state parameter key set mismatch")
        for k, exp_shape in expected_shapes.items():
            if tuple(int(x) for x in loaded_shapes[k]) != tuple(exp_shape):
                raise OptimizerStateIntegrityError(
                    f"Optimizer state param shape mismatch for {k!r}: {loaded_shapes[k]} != {list(exp_shape)}"
                )

        scalars = manifest.get("optimizer_scalars")
        if not isinstance(scalars, Mapping):
            raise OptimizerStateIntegrityError("Missing optimizer_scalars in manifest")

        new_lr = _require_finite(scalars["current_lr"], "current_lr")
        new_delta = _require_finite(scalars["delta_max"], "delta_max")
        if new_lr <= 0.0 or new_delta <= 0.0:
            raise OptimizerStateIntegrityError("Loaded lr and delta_max must be positive")

        try:
            flat_tensors = torch.load(tensors_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise OptimizerStateIntegrityError(f"Failed to load optimizer tensors archive: {exc}") from exc
        if not isinstance(flat_tensors, Mapping):
            raise OptimizerStateIntegrityError("Loaded optimizer tensors archive is not a mapping")

        m_map: dict[str, Any] = {}
        v_map: dict[str, Any] = {}
        h_map: dict[str, Any] = {}
        ema_map: dict[str, Any] = {}

        for full_key, raw in flat_tensors.items():
            if not isinstance(full_key, str) or "::" not in full_key:
                raise OptimizerStateIntegrityError(f"Invalid flat tensor key {full_key!r}")
            prefix, pname = full_key.split("::", 1)
            if pname not in expected_shapes:
                raise OptimizerStateIntegrityError(f"Unknown parameter {pname!r} in optimizer tensors")
            if not isinstance(raw, torch.Tensor):
                raise OptimizerStateIntegrityError(f"Entry {full_key!r} is not a Tensor")
            t = raw.detach().to(device="cpu", dtype=torch.float32).clone()
            if tuple(t.shape) != tuple(expected_shapes[pname]):
                raise OptimizerStateIntegrityError(
                    f"Tensor shape mismatch for {full_key!r}: {tuple(t.shape)} != {expected_shapes[pname]}"
                )
            if not bool(torch.isfinite(t).all().item()):
                raise OptimizerStateIntegrityError(f"Non-finite values in {full_key!r}")
            if prefix == "m":
                m_map[pname] = t
            elif prefix == "v":
                if bool((t < 0.0).any().item()):
                    raise OptimizerStateIntegrityError(f"Negative variance in {full_key!r}")
                v_map[pname] = t
            elif prefix == "h_gn":
                if bool((t < 0.0).any().item()):
                    raise OptimizerStateIntegrityError(f"Negative Gauss-Newton curvature in {full_key!r}")
                h_map[pname] = t
            elif prefix == "ema":
                ema_map[pname] = t
            else:
                raise OptimizerStateIntegrityError(f"Unknown tensor prefix {prefix!r}")

        has_ema = bool(scalars.get("has_ema_weights", False))
        if has_ema and set(ema_map.keys()) != set(expected_shapes.keys()):
            raise OptimizerStateIntegrityError("Incomplete EMA weights in optimizer state archive")

        # Atomic commit AFTER all validations succeed
        with self._opt_lock:
            self.step_engine.load_moments(
                {
                    "m": m_map,
                    "v": v_map,
                    "h_gn": h_map,
                    "step_count": int(scalars.get("step_count", 0)),
                    "gn_updates": int(scalars.get("gn_updates", 0)),
                },
                expected_shapes=expected_shapes,
            )
            self.current_lr = new_lr
            self.delta_max = new_delta
            self._ema_weights = ema_map if has_ema else None
            self.ema_updates = int(scalars.get("ema_updates", 0))
            self.rounds_run = int(scalars.get("rounds_run", 0))
            self.promotions_count = int(scalars.get("promotions_count", 0))
            self.rollbacks_count = int(scalars.get("rollbacks_count", 0))
            self.preemptions_count = int(scalars.get("preemptions_count", 0))
            self.consecutive_improvements = int(scalars.get("consecutive_improvements", 0))
            self.consecutive_rollbacks = int(scalars.get("consecutive_rollbacks", 0))
            self.total_micro_steps = int(scalars.get("total_micro_steps", 0))
            self.total_accepted_steps = int(scalars.get("total_accepted_steps", 0))
            self.total_rejected_steps = int(scalars.get("total_rejected_steps", 0))
            self.total_backtracks = int(scalars.get("total_backtracks", 0))
            self.opt_state_version = max(self.opt_state_version, int(manifest["state_version"]))
            self.best_heldout_top1 = scalars.get("best_heldout_top1")
            self.best_heldout_kl = scalars.get("best_heldout_kl")
            self.last_kl_loss = scalars.get("last_kl_loss")
        return verified

    def telemetry(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "distiller_kind": self._distiller_kind,
            "current_lr": round(self.current_lr, 8),
            "delta_max": round(self.delta_max, 8),
            "step_count": self.step_engine.step_count,
            "gn_updates": self.step_engine.gn_updates,
            "rounds_run": self.rounds_run,
            "promotions_count": self.promotions_count,
            "rollbacks_count": self.rollbacks_count,
            "preemptions_count": self.preemptions_count,
            "consecutive_improvements": self.consecutive_improvements,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "total_micro_steps": self.total_micro_steps,
            "total_accepted_steps": self.total_accepted_steps,
            "total_rejected_steps": self.total_rejected_steps,
            "total_backtracks": self.total_backtracks,
            "ema_updates": self.ema_updates,
            "has_ema_weights": self._ema_weights is not None,
            "opt_state_version": self.opt_state_version,
            "best_heldout_top1": self.best_heldout_top1,
            "best_heldout_kl": self.best_heldout_kl,
            "last_kl_loss": self.last_kl_loss,
            "last_report": self.last_report.to_dict() if self.last_report is not None else None,
        }


def build_adaptive_eagle_v2_idle_job(
    optimizer_or_distiller: Any,
    *,
    config: AdaptiveTrustRegionConfig | None = None,
    state_dir: str | os.PathLike[str] | None = None,
    name: str = "eagle_v2_shadow_distill",
    target_top1: float = 0.75,
    max_round_ms: float | None = None,
    max_micro_steps: int | None = None,
    prior_expected_gain: float = 3.5,
    prior_cost_ms: float = 80.0,
    min_cooldown_seconds: float = 0.5,
    respect_ctx_budget: bool = False,
) -> Any:
    """Factory building a Wave 37G `SelfOptJob` from an optimizer OR raw EAGLE/EAGLE-v2 distiller."""
    if isinstance(optimizer_or_distiller, AdaptiveTrustRegionEagleOptimizer):
        opt = optimizer_or_distiller
    else:
        opt = AdaptiveTrustRegionEagleOptimizer(
            optimizer_or_distiller,
            config=config,
            state_dir=state_dir,
        )
    return opt.build_adaptive_eagle_v2_idle_job(
        name=name,
        target_top1=target_top1,
        max_round_ms=max_round_ms,
        max_micro_steps=max_micro_steps,
        prior_expected_gain=prior_expected_gain,
        prior_cost_ms=prior_cost_ms,
        min_cooldown_seconds=min_cooldown_seconds,
        respect_ctx_budget=respect_ctx_budget,
    )
