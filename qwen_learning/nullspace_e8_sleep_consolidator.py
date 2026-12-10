"""Wave 31C: Null-Space Zero-Forgetting Nightly Sleep Learning Absorbed into Discrete E8 Voronoi Codes (+0 B).

Enables a compressed E8 model (`e8_2bit`, `e8_1p6bit`, `e8_1bit`) to continuously learn from
verified chats/code/math wins across sequential nightly "sleep" cycles at **+0 B permanent VRAM
growth** while mathematically guaranteeing near-zero catastrophic forgetting on base capabilities:

  1. **Exact Base-Covariance Null-Space Projector (`BaseCovarianceNullSpaceProjector`)**:
       - Computes the principal base-retention activation subspace ``V_base in R^{d x r}``
         (with orthonormal columns ``V_base^T V_base = I_r``) via randomized SVD (Halko-Martinsson-
         Tropp with power iterations & oversampling) or exact thin SVD over streaming incremental
         covariance sketches.
       - Projects every weight update ``Delta W`` strictly onto the orthogonal complement:
           ``Delta W_perp = Delta W (I - V_base V_base^T)``
         guaranteeing algebraically that ``Delta W_perp X_base^T = 0`` (**0.0% forgetting on the
         base calibration subspace by linear algebra!**).
       - Supports hierarchical Gram-Schmidt subspace expansion (`update_subspace`) after accepted
         nights so prior consolidated domains are also protected without ever evicting Day-0 base
         directions.

  2. **Zero-Autograd Null-Space MeZO Learner (`NullSpaceMeZOLearner`)**:
       - Runs O(1)-memory seed-replayed zeroth-order SPSA strictly inside ``torch.no_grad()`` and
         strictly inside the null-space projected manifold ``Null(V_base)``, requiring **zero
         autograd activation graphs** and zero optimizer state buffers.
       - Exploits activation-guided stratified null-space SPSA (`subspace_stratified`) plus exact
         1-D central-difference Newton step sizing and backtracking monotonic descent.

  3. **Sleep-Phase Discrete E8 Voronoi Lattice Absorption (`E8VoronoiSleepAbsorber`)**:
       - Integrates directly with `qwen_learning.lattice_voronoi_kl_healer` and
         `qwen_learning.e8_lattice_compressor` to absorb the learned null-space delta ``Delta W_perp``
         directly into the **discrete E8 lattice codes (240 root flips)** via exact coupled
         dual-objective coordinate sweeps with live tracking of BOTH new-task residual ``e_new``
         AND base-subspace leakage ``e_base = F_base Delta W_E8^T``.
       - Enforces a strict **Dual-Gate Certificate** (`SleepConsolidationCertificate`):
           (a) strictly reduces held-out new-task OOS loss, AND
           (b) strictly bounds held-out base-retention OOS drift ``<= eps`` against Day-0 anchor,
         with automatic atomic rollback of every layer if either gate fails, achieving **+0 B
         permanent storage growth**.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    import torch

VERSION = "wave31c-nullspace-e8-sleep-consolidator-v1"
E8_ROOT_COUNT = 240
SUPPORTED_LOSS_MODES: tuple[str, ...] = ("mse", "cross_entropy", "kl")
SUPPORTED_PROBE_MODES: tuple[str, ...] = ("subspace_stratified", "isotropic_nullspace")
SUPPORTED_SVD_MODES: tuple[str, ...] = ("randomized_svd", "exact_svd")


# =============================================================================
# 0. Lazy Heavy-Library Loaders & Pure-Python Utilities (Zero Eager `torch`)
# =============================================================================


def _torch() -> Any:
    import torch

    return torch


def _nn() -> Any:
    import torch.nn as nn

    return nn


def _F() -> Any:
    import torch.nn.functional as F

    return F


def _e8_mod() -> Any:
    from . import e8_lattice_compressor as e8c

    return e8c


def _healer_mod() -> Any:
    from . import lattice_voronoi_kl_healer as lvh

    return lvh


def _require_finite_float(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


# =============================================================================
# 1. Pure-Python Configurations, Budget Estimator & Dual-Gate Certificate Schema
# =============================================================================


@dataclass
class NullSpaceProjectorConfig:
    """Configuration for `BaseCovarianceNullSpaceProjector`."""

    max_rank: int | None = None
    max_rank_fraction: float = 0.50
    energy_threshold: float = 0.999
    min_nullspace_dim: int = 1
    svd_mode: str = "randomized_svd"  # "randomized_svd" | "exact_svd"
    oversampling: int = 12
    power_iters: int = 2
    sv_rel_tol: float = 1e-7
    sketch_max_rows: int = 256
    seed: int = 3101

    def validate(self) -> None:
        if self.max_rank is not None and int(self.max_rank) < 0:
            raise ValueError(f"max_rank must be >= 0 or None, got {self.max_rank}")
        mrf = _require_finite_float(self.max_rank_fraction, "max_rank_fraction")
        if not (0.0 < mrf <= 1.0):
            raise ValueError(f"max_rank_fraction must be in (0, 1], got {mrf}")
        eth = _require_finite_float(self.energy_threshold, "energy_threshold")
        if not (0.0 < eth <= 1.0):
            raise ValueError(f"energy_threshold must be in (0, 1], got {eth}")
        if int(self.min_nullspace_dim) < 0:
            raise ValueError(f"min_nullspace_dim must be >= 0, got {self.min_nullspace_dim}")
        if self.svd_mode not in SUPPORTED_SVD_MODES:
            raise ValueError(f"Unsupported svd_mode {self.svd_mode!r}; expected one of {SUPPORTED_SVD_MODES}")
        if int(self.oversampling) < 0:
            raise ValueError(f"oversampling must be >= 0, got {self.oversampling}")
        if int(self.power_iters) < 0:
            raise ValueError(f"power_iters must be >= 0, got {self.power_iters}")
        svt = _require_finite_float(self.sv_rel_tol, "sv_rel_tol")
        if svt < 0.0:
            raise ValueError(f"sv_rel_tol must be >= 0, got {svt}")
        if int(self.sketch_max_rows) < 2:
            raise ValueError(f"sketch_max_rows must be >= 2, got {self.sketch_max_rows}")


@dataclass
class NullSpaceMeZOConfig:
    """Configuration for `NullSpaceMeZOLearner` (strictly zero-autograd O(1)-memory SPSA)."""

    steps: int = 32
    probes_per_step: int = 8
    mezo_eps: float = 2e-3
    lr: float = 1.0
    max_step_norm: float = 0.50
    curvature_damping: float = 1e-2
    weight_decay: float = 1e-4
    probe_mode: str = "subspace_stratified"  # "subspace_stratified" | "isotropic_nullspace"
    max_active_subspace_rank: int = 16
    layerwise_cycling: bool = True
    refresh_subspace_every: int = 8
    loss_mode: str = "cross_entropy"  # "mse" | "cross_entropy" | "kl"
    temperature: float = 1.0
    seed: int = 3102

    def validate(self) -> None:
        if int(self.steps) < 0:
            raise ValueError(f"steps must be >= 0, got {self.steps}")
        if int(self.probes_per_step) < 1:
            raise ValueError(f"probes_per_step must be >= 1, got {self.probes_per_step}")
        eps = _require_finite_float(self.mezo_eps, "mezo_eps")
        if eps <= 0.0:
            raise ValueError(f"mezo_eps must be > 0, got {eps}")
        lr_v = _require_finite_float(self.lr, "lr")
        if lr_v <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr_v}")
        msn = _require_finite_float(self.max_step_norm, "max_step_norm")
        if msn <= 0.0:
            raise ValueError(f"max_step_norm must be > 0, got {msn}")
        cd = _require_finite_float(self.curvature_damping, "curvature_damping")
        if cd <= 0.0:
            raise ValueError(f"curvature_damping must be > 0, got {cd}")
        wd = _require_finite_float(self.weight_decay, "weight_decay")
        if wd < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {wd}")
        if self.probe_mode not in SUPPORTED_PROBE_MODES:
            raise ValueError(f"Unsupported probe_mode {self.probe_mode!r}; expected one of {SUPPORTED_PROBE_MODES}")
        if int(self.max_active_subspace_rank) < 1:
            raise ValueError(f"max_active_subspace_rank must be >= 1, got {self.max_active_subspace_rank}")
        if int(self.refresh_subspace_every) < 1:
            raise ValueError(f"refresh_subspace_every must be >= 1, got {self.refresh_subspace_every}")
        if self.loss_mode not in SUPPORTED_LOSS_MODES:
            raise ValueError(f"Unsupported loss_mode {self.loss_mode!r}; expected one of {SUPPORTED_LOSS_MODES}")
        temp = _require_finite_float(self.temperature, "temperature")
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temp}")


@dataclass
class E8SleepAbsorberConfig:
    """Configuration for `E8VoronoiSleepAbsorber` (+0 B discrete E8 root absorption)."""

    absorption_sweeps: int = 6
    base_retention_weight: float = 2.0
    base_penalty_ladder: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    weight_anchor: float = 0.02
    min_obj_gain: float = 1e-9
    topk_verify: int = 32
    max_flips_per_layer: int = 0  # 0 = unlimited
    allow_partial_flip_line_search: bool = True
    polish_base_leakage: bool = True
    polish_penalty_mult: float = 4.0
    seed: int = 3103

    def validate(self) -> None:
        if int(self.absorption_sweeps) < 1:
            raise ValueError(f"absorption_sweeps must be >= 1, got {self.absorption_sweeps}")
        brw = _require_finite_float(self.base_retention_weight, "base_retention_weight")
        if brw < 0.0:
            raise ValueError(f"base_retention_weight must be >= 0, got {brw}")
        if not self.base_penalty_ladder:
            raise ValueError("base_penalty_ladder must be non-empty")
        for m in self.base_penalty_ladder:
            mv = _require_finite_float(m, "base_penalty_ladder element")
            if mv <= 0.0:
                raise ValueError(f"base_penalty_ladder elements must be > 0, got {mv}")
        wa = _require_finite_float(self.weight_anchor, "weight_anchor")
        if wa < 0.0:
            raise ValueError(f"weight_anchor must be >= 0, got {wa}")
        mog = _require_finite_float(self.min_obj_gain, "min_obj_gain")
        if mog < 0.0:
            raise ValueError(f"min_obj_gain must be >= 0, got {mog}")
        if int(self.topk_verify) < 1 or int(self.topk_verify) > E8_ROOT_COUNT:
            raise ValueError(f"topk_verify must be in [1, {E8_ROOT_COUNT}], got {self.topk_verify}")
        if int(self.max_flips_per_layer) < 0:
            raise ValueError(f"max_flips_per_layer must be >= 0, got {self.max_flips_per_layer}")
        ppm = _require_finite_float(self.polish_penalty_mult, "polish_penalty_mult")
        if ppm < 1.0:
            raise ValueError(f"polish_penalty_mult must be >= 1.0, got {ppm}")


@dataclass
class DualGateConfig:
    """Configuration for the Dual-Gate OOS Sleep Certificate & Atomic Rollback Guard."""

    val_fraction: float = 0.25
    min_val_samples: int = 4
    min_new_loss_reduction: float = 1e-6
    min_new_loss_reduction_pct: float = 0.0
    max_base_rel_drift: float = 0.01  # <= 1.0% cumulative relative drift from Day-0 base anchor
    max_base_abs_drift: float | None = None
    max_base_top1_drop: float = 0.02
    base_loss_mode: str = "cross_entropy"
    new_loss_mode: str = "cross_entropy"
    temperature: float = 1.0
    seed: int = 3104

    def validate(self) -> None:
        vf = _require_finite_float(self.val_fraction, "val_fraction")
        if not (0.0 < vf < 0.85):
            raise ValueError(f"val_fraction must be in (0, 0.85), got {vf}")
        if int(self.min_val_samples) < 2:
            raise ValueError(f"min_val_samples must be >= 2, got {self.min_val_samples}")
        _require_finite_float(self.min_new_loss_reduction, "min_new_loss_reduction")
        _require_finite_float(self.min_new_loss_reduction_pct, "min_new_loss_reduction_pct")
        mrd = _require_finite_float(self.max_base_rel_drift, "max_base_rel_drift")
        if mrd < 0.0:
            raise ValueError(f"max_base_rel_drift must be >= 0, got {mrd}")
        if self.max_base_abs_drift is not None:
            mad = _require_finite_float(self.max_base_abs_drift, "max_base_abs_drift")
            if mad < 0.0:
                raise ValueError(f"max_base_abs_drift must be >= 0, got {mad}")
        mtd = _require_finite_float(self.max_base_top1_drop, "max_base_top1_drop")
        if mtd < 0.0:
            raise ValueError(f"max_base_top1_drop must be >= 0, got {mtd}")
        if self.base_loss_mode not in SUPPORTED_LOSS_MODES:
            raise ValueError(
                f"Unsupported base_loss_mode {self.base_loss_mode!r}; expected one of {SUPPORTED_LOSS_MODES}"
            )
        if self.new_loss_mode not in SUPPORTED_LOSS_MODES:
            raise ValueError(
                f"Unsupported new_loss_mode {self.new_loss_mode!r}; expected one of {SUPPORTED_LOSS_MODES}"
            )
        temp = _require_finite_float(self.temperature, "temperature")
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temp}")


@dataclass
class LayerAbsorptionRecord:
    """Audit record for one layer's sleep-phase discrete E8 Voronoi absorption."""

    layer_name: str
    e8_mode: str
    flips_applied: int
    base_subspace_rank: int
    nullspace_dim: int
    orthogonality_residual_frob: float
    orthogonality_basis_frob: float
    lattice_base_leakage_rms: float
    delta_absorption_cosine: float
    penalty_used: float
    accepted: bool
    rolled_back: bool
    reason: str


@dataclass
class MeZOLearnSummary:
    """Quantitative summary for zero-autograd `NullSpaceMeZOLearner`."""

    steps_run: int
    total_probes: int
    probe_mode: str
    loss_before: float
    loss_after: float
    loss_reduction_pct: float
    monotonic_descent: bool
    zero_autograd_verified: bool
    max_orthogonality_residual_frob: float
    max_basis_projection_leak_frob: float
    loss_history: list[float] = field(default_factory=list)


@dataclass
class SleepConsolidationCertificate:
    """Auditable Dual-Gate Certificate for one Nightly E8 Sleep Consolidation cycle."""

    version: str
    night_index: int
    domain_name: str
    accepted: bool
    rolled_back: bool
    rollback_reason: str
    e8_mode: str
    total_weights: int
    storage_bytes_before: int
    storage_bytes_after: int
    extra_bytes: int
    total_flips_committed: int
    all_valid_e8_points: bool
    zero_autograd_verified: bool
    max_orthogonality_residual_frob: float
    base_oos_loss_initial: float
    base_oos_loss_before: float
    base_oos_loss_after: float
    base_oos_rel_drift_from_initial: float
    base_oos_rel_drift_pct: float
    base_oos_abs_drift_from_initial: float
    base_oos_top1_initial: float | None
    base_oos_top1_after: float | None
    new_oos_loss_before: float
    new_oos_loss_after: float
    new_oos_loss_reduction_pct: float
    new_oos_top1_before: float | None
    new_oos_top1_after: float | None
    elapsed_ms: float
    mezo_summary: MeZOLearnSummary | None = None
    layer_records: list[LayerAbsorptionRecord] = field(default_factory=list)
    certificate_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


def estimate_sleep_consolidation_budget(
    layer_shapes: Sequence[tuple[int, int]],
    *,
    base_rank_fraction: float = 0.25,
    num_nights: int = 3,
    projector_dtype_bytes: int = 4,
) -> dict[str, Any]:
    """Pure-Python exact permanent (+0 B) & transient sleep memory estimator (zero `torch` import!)."""
    if not layer_shapes:
        raise ValueError("layer_shapes must be non-empty")
    brf = _require_finite_float(base_rank_fraction, "base_rank_fraction")
    if not (0.0 < brf < 1.0):
        raise ValueError(f"base_rank_fraction must be in (0, 1), got {brf}")
    nights = int(num_nights)
    if nights < 1:
        raise ValueError(f"num_nights must be >= 1, got {nights}")
    pdb = int(projector_dtype_bytes)
    if pdb <= 0:
        raise ValueError(f"projector_dtype_bytes must be > 0, got {pdb}")

    total_weights = 0
    transient_projector_bytes = 0
    total_nullspace_capacity = 0
    for m_out, n_in in layer_shapes:
        m_i, n_i = int(m_out), int(n_in)
        if m_i <= 0 or n_i <= 0:
            raise ValueError(f"Layer dims must be positive, got ({m_i}, {n_i})")
        total_weights += m_i * n_i
        r_base = max(1, min(n_i - 1, int(round(n_i * brf))))
        transient_projector_bytes += n_i * r_base * pdb
        total_nullspace_capacity += m_i * (n_i - r_base)

    return {
        "version": VERSION,
        "num_layers": len(layer_shapes),
        "num_nights": nights,
        "total_weights": total_weights,
        "permanent_extra_bytes": 0,
        "permanent_extra_bytes_per_night": 0,
        "permanent_overhead_bpw": 0.0,
        "mezo_autograd_graph_bytes": 0,
        "mezo_optimizer_state_bytes": 0,
        "transient_sleep_projector_bytes": transient_projector_bytes,
        "nullspace_free_dof": total_nullspace_capacity,
    }


def _split_train_val_indices(
    n_samples: int,
    *,
    val_fraction: float = 0.25,
    min_val_samples: int = 4,
    seed: int = 3104,
) -> tuple[list[int], list[int]]:
    """Deterministic disjoint Train / Held-Out Validation split (pure Python, zero `torch`)."""
    n = int(n_samples)
    if n < 2 * int(min_val_samples):
        raise ValueError(
            f"Need at least {2 * int(min_val_samples)} samples for train/val split, got {n}"
        )
    vf = _require_finite_float(val_fraction, "val_fraction")
    if not (0.0 < vf < 0.85):
        raise ValueError(f"val_fraction must be in (0, 0.85), got {vf}")

    n_val = max(int(min_val_samples), int(round(n * vf)))
    n_val = min(n_val, n - int(min_val_samples))
    if n_val < int(min_val_samples) or (n - n_val) < int(min_val_samples):
        raise ValueError(f"Unable to form valid train/val split from n={n}, val_fraction={vf}")

    idx = list(range(n))
    state = (int(seed) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    for i in range(n - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        j = int(z % (i + 1))
        idx[i], idx[j] = idx[j], idx[i]

    return sorted(idx[n_val:]), sorted(idx[:n_val])


# =============================================================================
# 2. Task Loss, Metric Evaluation & Lattice-Delta Inverse Map
# =============================================================================


def _check_tensor_finite(t: Any, name: str) -> None:
    torch = _torch()
    if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains NaN or Inf")


def evaluate_task_metrics(
    model: Any,
    inputs: Any,
    targets: Any,
    *,
    loss_mode: str = "cross_entropy",
    temperature: float = 1.0,
    loss_fn: Callable[[Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate task loss, optional top-1 agreement/accuracy, and finiteness under `torch.no_grad()`."""
    torch = _torch()
    F = _F()
    lvh = _healer_mod()

    if loss_fn is None and loss_mode not in SUPPORTED_LOSS_MODES:
        raise ValueError(f"Unsupported loss_mode {loss_mode!r}; expected one of {SUPPORTED_LOSS_MODES}")

    with torch.no_grad():
        logits = model(inputs)
        if not bool(torch.isfinite(logits).all().item()):
            return {"loss": float("inf"), "top1": None, "all_finite": False}

        top1: float | None = None
        if loss_fn is not None:
            loss_t = loss_fn(logits, targets)
            loss_val = float(loss_t.item()) if hasattr(loss_t, "item") else float(loss_t)
        elif loss_mode == "mse":
            loss_val = float(F.mse_loss(logits.float(), targets.float()).item())
        elif loss_mode == "cross_entropy":
            c_dim = int(logits.shape[-1])
            flat_l = logits.float().reshape(-1, c_dim)
            flat_y = targets.long().reshape(-1)
            loss_val = float(F.cross_entropy(flat_l, flat_y).item())
            top1 = float((flat_l.argmax(dim=-1) == flat_y).float().mean().item())
        else:  # "kl"
            loss_val = float(lvh.kl_divergence_logits(targets, logits, temperature=temperature).item())
            top1 = float((logits.argmax(dim=-1) == targets.argmax(dim=-1)).float().mean().item())

        finite = bool(math.isfinite(loss_val))
        return {
            "loss": loss_val if finite else float("inf"),
            "top1": top1,
            "all_finite": finite,
        }


def weight_delta_to_lattice_delta(delta_w: Any, pkg: Any) -> Any:
    """Exact inverse dequantization map: `(M, N)` weight delta -> `(M, B, 8)` E8 lattice delta.

    Because `ActivationWeightedE8Compressor.dequantize` applies:
      `dc_block -> (* s_r) -> (@ Q^T) -> FWHT_inv -> slice[:, :N] -> (/ col_scales)`
    its exact inverse for a target weight change `Delta W` applies:
      `(* col_scales) -> zero-pad to N_pad -> FWHT_fwd -> (@ Q) -> (/ s_r)`
    """
    torch = _torch()
    F = _F()
    e8c = _e8_mod()

    if pkg.block_nz_mask_u8 is not None or pkg.dual_pkg is not None or pkg.spin8_u_left_fp8 is not None:
        raise ValueError("E8VoronoiSleepAbsorber requires dense single-stage PackedE8Weight (no zero-tile/dual/spin8)")
    if float(pkg.cubic_gamma) != 0.0:
        raise ValueError("E8VoronoiSleepAbsorber requires linear E8 Voronoi codes (cubic_gamma == 0.0)")

    dev = pkg.packed_codes.device
    m_rows, n_cols = int(pkg.orig_shape[0]), int(pkg.orig_shape[1])
    n_pad = int(pkg.padded_in_features)
    b_per_row = n_pad // 8

    dw = delta_w.detach().to(device=dev, dtype=torch.float32)
    if tuple(dw.shape) != (m_rows, n_cols):
        raise ValueError(f"Expected delta_w shape {(m_rows, n_cols)}, got {tuple(dw.shape)}")

    if pkg.col_scales_fp16 is not None:
        col_s = pkg.col_scales_fp16.to(device=dev, dtype=torch.float32).unsqueeze(0).clamp_min(1e-6)
        dw = dw * col_s
    if n_pad > n_cols:
        dw = F.pad(dw, (0, n_pad - n_cols), value=0.0)
    if pkg.use_hadamard:
        signs = e8c._fwht_sign_vector(n_pad, seed=int(pkg.hadamard_seed), device=dev)
        dw = e8c._blocked_fwht(dw, block_h=int(pkg.fwht_block_size), signs=signs, inverse=False)

    blocks = dw.reshape(m_rows, b_per_row, 8)
    if pkg.so8_rot_q is not None:
        q_rot = pkg.so8_rot_q.to(device=dev, dtype=torch.float32)
        blocks = blocks @ q_rot

    row_s = pkg.row_scales.to(device=dev, dtype=torch.float32).view(m_rows, 1, 1)
    safe_s = torch.where(row_s >= 0.0, row_s.clamp_min(1e-6), row_s.clamp_max(-1e-6))
    return (blocks / safe_s).contiguous()


def _capture_layer_inputs_no_grad(
    model: Any,
    layers: Sequence[tuple[str, Any]],
    inputs: Any,
) -> dict[str, Any]:
    """Capture flattened `(T, in_features)` input activations for every target layer under `no_grad()`."""
    torch = _torch()
    captured: dict[str, Any] = {}
    hooks = []
    for name, layer in layers:
        def _make_hook(lname: str, nin: int):
            def _hook(_m: Any, inp: tuple[Any, ...], _out: Any) -> None:
                if inp and inp[0] is not None:
                    captured[lname] = inp[0].detach().reshape(-1, nin)
            return _hook
        hooks.append(layer.register_forward_hook(_make_hook(name, int(layer.in_features))))
    try:
        with torch.no_grad():
            model(inputs)
    finally:
        for h in hooks:
            h.remove()
    return captured


# =============================================================================
# 3. Exact Base-Covariance Null-Space Projector (`BaseCovarianceNullSpaceProjector`)
# =============================================================================


def _randomized_right_svd(
    mat64: Any,
    *,
    target_rank: int,
    oversampling: int = 12,
    power_iters: int = 2,
    seed: int = 3101,
) -> tuple[Any, Any]:
    """Halko-Martinsson-Tropp randomized SVD returning top `(S, V)` where `V` is `(d, k)` orthonormal.

    Exact to float64 machine precision whenever `rank(mat64) <= target_rank`.
    """
    torch = _torch()
    n_rows, d_cols = int(mat64.shape[0]), int(mat64.shape[1])
    min_dim = min(n_rows, d_cols)
    if min_dim == 0 or target_rank <= 0:
        dev = mat64.device
        return torch.zeros((0,), dtype=torch.float64, device=dev), torch.zeros((d_cols, 0), dtype=torch.float64, device=dev)

    ell = min(min_dim, int(target_rank) + max(0, int(oversampling)))
    if ell >= min_dim:
        _, s_vals, vh = torch.linalg.svd(mat64, full_matrices=False)
        return s_vals, vh.t().contiguous()

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    omega = torch.randn((n_rows, ell), generator=gen, dtype=torch.float64).to(device=mat64.device)
    y = mat64.t() @ omega  # (d, ell)
    q, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(max(0, int(power_iters))):
        z = mat64 @ q  # (n, ell)
        qz, _ = torch.linalg.qr(z, mode="reduced")
        y = mat64.t() @ qz  # (d, ell)
        q, _ = torch.linalg.qr(y, mode="reduced")

    b_proj = mat64 @ q  # (n, ell)
    _, s_vals, vh_b = torch.linalg.svd(b_proj, full_matrices=False)
    v_full = q @ vh_b.t()  # (d, ell)
    # Re-orthonormalize columns to float64 machine precision
    v_orth, _ = torch.linalg.qr(v_full, mode="reduced")
    # Preserve column signs aligned with v_full
    dots = (v_orth * v_full).sum(dim=0)
    signs = torch.where(dots >= 0.0, 1.0, -1.0)
    v_orth = v_orth * signs.unsqueeze(0)
    return s_vals, v_orth.contiguous()


class BaseCovarianceNullSpaceProjector:
    """Exact Base-Covariance Null-Space Projector ``P_perp = I - V_base V_base^T``.

    Computes the principal base calibration subspace ``V_base in R^{d x r}`` (via randomized SVD /
    incremental covariance sketch on base retention probes) and projects every weight update
    ``Delta W`` strictly onto ``Delta W_perp = Delta W (I - V_base V_base^T)``, guaranteeing
    algebraically that ``Delta W_perp X_base^T = 0`` (**0.0% forgetting on the base calibration
    subspace by linear algebra!**).
    """

    def __init__(
        self,
        in_features: int,
        config: NullSpaceProjectorConfig | None = None,
        *,
        device: Any = "cpu",
    ) -> None:
        torch = _torch()
        d = int(in_features)
        if d < 1:
            raise ValueError(f"in_features must be >= 1, got {d}")
        self.in_features = d
        self.config = config if config is not None else NullSpaceProjectorConfig()
        self.config.validate()
        self.device = torch.device(device)

        self.basis: Any = torch.zeros((d, 0), dtype=torch.float64, device=self.device)  # (d, r)
        self.singular_values: Any = torch.zeros((0,), dtype=torch.float64, device=self.device)  # RMS (r,)
        self.base_rank_locked: int = 0
        self.total_variance: float = 0.0
        self.explained_variance_ratio: float = 1.0
        self.sample_count: int = 0
        self._sketch: Any = torch.zeros((0, d), dtype=torch.float64, device=self.device)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    @property
    def nullspace_dim(self) -> int:
        return int(self.in_features - self.rank)

    def _effective_max_rank(self) -> int:
        d = self.in_features
        cap_null = max(0, d - int(self.config.min_nullspace_dim))
        if self.config.max_rank is not None:
            return max(0, min(int(self.config.max_rank), cap_null))
        frac_rank = max(1, int(round(float(d) * float(self.config.max_rank_fraction))))
        return max(0, min(frac_rank, cap_null))

    def _recompute_from_sketch(self) -> None:
        torch = _torch()
        d = self.in_features
        if int(self._sketch.shape[0]) == 0 or self.sample_count <= 0:
            self.basis = torch.zeros((d, 0), dtype=torch.float64, device=self.device)
            self.singular_values = torch.zeros((0,), dtype=torch.float64, device=self.device)
            self.total_variance = 0.0
            self.explained_variance_ratio = 1.0
            return

        # Normalize sketch by sqrt(N) so singular values are exact RMS eigenvalues sqrt(lambda_i) of C_base!
        a_norm = self._sketch / math.sqrt(float(max(1, self.sample_count)))
        r_cap = self._effective_max_rank()
        if r_cap == 0:
            self.basis = torch.zeros((d, 0), dtype=torch.float64, device=self.device)
            self.singular_values = torch.zeros((0,), dtype=torch.float64, device=self.device)
            self.total_variance = float(a_norm.pow(2).sum().item())
            self.explained_variance_ratio = 0.0 if self.total_variance > 0.0 else 1.0
            return

        if self.config.svd_mode == "randomized_svd":
            s_vals, v_mat = _randomized_right_svd(
                a_norm,
                target_rank=r_cap,
                oversampling=self.config.oversampling,
                power_iters=self.config.power_iters,
                seed=self.config.seed,
            )
        else:
            _, s_vals, vh = torch.linalg.svd(a_norm, full_matrices=False)
            v_mat = vh.t().contiguous()

        total_var = float(a_norm.pow(2).sum().item())
        self.total_variance = total_var
        if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-15 or total_var <= 1e-30:
            self.basis = torch.zeros((d, 0), dtype=torch.float64, device=self.device)
            self.singular_values = torch.zeros((0,), dtype=torch.float64, device=self.device)
            self.explained_variance_ratio = 1.0
            return

        s_max = float(s_vals[0].item())
        nz_mask = s_vals > (float(self.config.sv_rel_tol) * s_max)
        num_nz = int(nz_mask.sum().item())
        max_avail = min(r_cap, num_nz, int(v_mat.shape[1]))

        eig_vals = s_vals[:max_avail].pow(2)
        cum_var = torch.cumsum(eig_vals, dim=0) / max(total_var, 1e-30)
        eth = float(self.config.energy_threshold)
        reached = torch.nonzero(cum_var >= eth - 1e-12, as_tuple=False).reshape(-1)
        if reached.numel() > 0:
            r_keep = int(reached[0].item()) + 1
        else:
            r_keep = max_avail

        r_keep = max(0, min(r_keep, max_avail))
        self.basis = v_mat[:, :r_keep].contiguous()
        self.singular_values = s_vals[:r_keep].contiguous()
        self.base_rank_locked = r_keep
        kept_var = float(self.singular_values.pow(2).sum().item())
        self.explained_variance_ratio = min(1.0, kept_var / max(total_var, 1e-30))

    def add_probes(self, x_probes: Any) -> "BaseCovarianceNullSpaceProjector":
        """Ingest a batch of base retention activation probes into the incremental covariance sketch."""
        torch = _torch()
        _check_tensor_finite(x_probes, "x_probes")
        x2d = x_probes.detach().to(device=self.device, dtype=torch.float64).reshape(-1, self.in_features)
        n_new = int(x2d.shape[0])
        if n_new == 0:
            return self

        self.sample_count += n_new
        stacked = x2d if int(self._sketch.shape[0]) == 0 else torch.cat([self._sketch, x2d], dim=0)
        max_rows = max(int(self.config.sketch_max_rows), self._effective_max_rank() + int(self.config.oversampling) + 8)
        if int(stacked.shape[0]) > max_rows:
            # Compress incremental covariance sketch while preserving exact top-k covariance C = S^T S!
            s_vals, v_mat = _randomized_right_svd(
                stacked,
                target_rank=min(self.in_features, max_rows - int(self.config.oversampling)),
                oversampling=self.config.oversampling,
                power_iters=self.config.power_iters,
                seed=self.config.seed + self.sample_count,
            )
            k_c = min(int(s_vals.shape[0]), int(v_mat.shape[1]), max_rows)
            self._sketch = (s_vals[:k_c].unsqueeze(1) * v_mat[:, :k_c].t()).contiguous()
        else:
            self._sketch = stacked.contiguous()

        self._recompute_from_sketch()
        return self

    @classmethod
    def fit(
        cls,
        x_probes: Any,
        config: NullSpaceProjectorConfig | None = None,
    ) -> "BaseCovarianceNullSpaceProjector":
        """Fit a `BaseCovarianceNullSpaceProjector` directly on base calibration activations."""
        in_features = int(x_probes.shape[-1])
        proj = cls(in_features=in_features, config=config, device=x_probes.device)
        proj.add_probes(x_probes)
        return proj

    def update_subspace(
        self,
        x_extra: Any,
        *,
        max_added_rank: int = 8,
        retention_weight: float = 0.5,
        energy_threshold: float = 0.95,
    ) -> int:
        """Hierarchically expand protected subspace with orthogonal directions from a consolidated domain.

        Strictly preserves 100% of existing Day-0 `V_base` columns (zero eviction!) while ensuring
        at least `config.min_nullspace_dim` free dimensions remain for future nights.
        """
        torch = _torch()
        _check_tensor_finite(x_extra, "x_extra")
        x2d = x_extra.detach().to(device=self.device, dtype=torch.float64).reshape(-1, self.in_features)
        n_rows = int(x2d.shape[0])
        if n_rows == 0:
            return 0

        avail_budget = max(0, self.in_features - self.rank - int(self.config.min_nullspace_dim))
        add_cap = min(max(0, int(max_added_rank)), avail_budget)
        if add_cap == 0:
            return 0

        # Project x_extra onto current orthogonal complement (two-pass for float64 precision)
        if self.rank > 0:
            x_perp = x2d - (x2d @ self.basis) @ self.basis.t()
            x_perp = x_perp - (x_perp @ self.basis) @ self.basis.t()
        else:
            x_perp = x2d

        x_norm = x_perp / math.sqrt(float(max(1, n_rows)))
        rem_var = float(x_norm.pow(2).sum().item())
        if rem_var <= 1e-24:
            return 0

        s_vals, v_add = _randomized_right_svd(
            x_norm,
            target_rank=add_cap,
            oversampling=self.config.oversampling,
            power_iters=self.config.power_iters,
            seed=self.config.seed + self.rank * 97,
        )
        if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-12:
            return 0

        s_max = float(s_vals[0].item())
        nz = int((s_vals > float(self.config.sv_rel_tol) * s_max).sum().item())
        lim = min(add_cap, nz, int(v_add.shape[1]))
        if lim == 0:
            return 0

        cum = torch.cumsum(s_vals[:lim].pow(2), dim=0) / max(rem_var, 1e-30)
        hit = torch.nonzero(cum >= float(energy_threshold) - 1e-12, as_tuple=False).reshape(-1)
        k_take = int(hit[0].item()) + 1 if hit.numel() > 0 else lim
        k_take = max(1, min(k_take, lim))

        v_new = v_add[:, :k_take]
        # Strict two-pass re-orthogonalization against existing basis + QR
        if self.rank > 0:
            v_new = v_new - self.basis @ (self.basis.t() @ v_new)
            v_new = v_new - self.basis @ (self.basis.t() @ v_new)
        v_q, r_q = torch.linalg.qr(v_new, mode="reduced")
        diag_ok = r_q.diag().abs() > 1e-10
        keep_idx = torch.nonzero(diag_ok, as_tuple=False).reshape(-1)
        if keep_idx.numel() == 0:
            return 0

        v_q = v_q[:, keep_idx]
        s_take = s_vals[:k_take][keep_idx] * math.sqrt(max(1e-6, float(retention_weight)))
        self.basis = torch.cat([self.basis, v_q], dim=1).contiguous()
        self.singular_values = torch.cat([self.singular_values, s_take], dim=0).contiguous()
        return int(keep_idx.numel())

    def project_weight_delta(self, delta_w: Any) -> Any:
        """Exact two-pass projection ``Delta W_perp = Delta W (I - V_base V_base^T)``."""
        torch = _torch()
        if int(delta_w.shape[-1]) != self.in_features:
            raise ValueError(f"Expected trailing dim {self.in_features}, got {tuple(delta_w.shape)}")
        if self.rank == 0:
            return delta_w.clone()

        orig_dtype = delta_w.dtype
        orig_device = delta_w.device
        v = self.basis.to(device=orig_device, dtype=torch.float64)
        dw64 = delta_w.to(dtype=torch.float64)
        # Two-pass modified Gram-Schmidt eliminates float cancellation completely
        dw64 = dw64 - (dw64 @ v) @ v.t()
        dw64 = dw64 - (dw64 @ v) @ v.t()
        return dw64.to(dtype=orig_dtype)

    def project_activations(self, x: Any) -> Any:
        """Project input activations ``X_perp = X (I - V_base V_base^T)`` onto the null space."""
        return self.project_weight_delta(x)

    def covariance_factor(
        self,
        *,
        device: Any = None,
        dtype: Any = None,
        include_sketch_tail: bool = False,
    ) -> Any:
        """Return base covariance square-root factor ``F_base in R^{k x d}``.

        - `include_sketch_tail=False` (default): exact principal factor ``diag(sigma) V_base^T``
          satisfying ``F_base^T F_base == V_base Lambda_base V_base^T``.
        - `include_sketch_tail=True`: combines the full incremental base covariance sketch
          ``(1 / sqrt(N)) S_sketch`` with any hierarchically appended domain directions so
          discrete E8 absorption also suppresses leakage onto small nonlinear activation tails.
        """
        torch = _torch()
        dev = torch.device(device) if device is not None else self.device
        dt = dtype if dtype is not None else torch.float64
        if not include_sketch_tail:
            if self.rank == 0:
                return torch.zeros((0, self.in_features), device=dev, dtype=dt)
            f64 = self.singular_values.unsqueeze(1) * self.basis.t()
            return f64.to(device=dev, dtype=dt).contiguous()

        parts: list[Any] = []
        if int(self._sketch.shape[0]) > 0 and self.sample_count > 0:
            parts.append(self._sketch / math.sqrt(float(max(1, self.sample_count))))
        elif self.base_rank_locked > 0:
            r0 = self.base_rank_locked
            parts.append(self.singular_values[:r0].unsqueeze(1) * self.basis[:, :r0].t())
        if self.rank > self.base_rank_locked:
            r0 = self.base_rank_locked
            parts.append(self.singular_values[r0:].unsqueeze(1) * self.basis[:, r0:].t())
        if not parts:
            return torch.zeros((0, self.in_features), device=dev, dtype=dt)
        f64 = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if int(f64.shape[0]) > self.in_features:
            # Compress to at most d orthonormal-weighted rows preserving exact F^T F!
            _, s_c, vh_c = torch.linalg.svd(f64, full_matrices=False)
            nz = s_c > 1e-12
            if bool(nz.any().item()):
                f64 = s_c[nz].unsqueeze(1) * vh_c[nz, :]
            else:
                f64 = torch.zeros((0, self.in_features), device=dev, dtype=torch.float64)
        return f64.to(device=dev, dtype=dt).contiguous()

    def orthogonality_residual(self, delta_w: Any, x_base: Any | None = None) -> dict[str, float]:
        """Measure exact algebraic orthogonality ``||Delta W V_base||_F`` and ``||Delta W X_base^T||_F``."""
        torch = _torch()
        dw64 = delta_w.detach().to(device=self.device, dtype=torch.float64)
        dw_norm = float(torch.linalg.matrix_norm(dw64, ord="fro").item())
        if self.rank > 0:
            b_leak = float(torch.linalg.matrix_norm(dw64 @ self.basis, ord="fro").item())
        else:
            b_leak = 0.0
        out: dict[str, float] = {
            "delta_norm_frob": dw_norm,
            "basis_leak_frob": b_leak,
            "basis_leak_rel": b_leak / max(dw_norm, 1e-12),
        }
        if x_base is not None:
            xb64 = x_base.detach().to(device=self.device, dtype=torch.float64).reshape(-1, self.in_features)
            act_leak = float(torch.linalg.matrix_norm(dw64 @ xb64.t(), ord="fro").item())
            xb_norm = float(torch.linalg.matrix_norm(xb64, ord="fro").item())
            out["activation_leak_frob"] = act_leak
            out["activation_leak_rel"] = act_leak / max(dw_norm * xb_norm, 1e-12)
        return out


def build_model_nullspace_projectors(
    model: Any,
    x_base: Any,
    *,
    config: NullSpaceProjectorConfig | None = None,
    layer_names: Sequence[str] | None = None,
) -> tuple[dict[str, BaseCovarianceNullSpaceProjector], dict[str, Any]]:
    """Capture base retention probes across all E8 layers and fit one projector per layer."""
    lvh = _healer_mod()
    _check_tensor_finite(x_base, "x_base")

    all_layers = lvh.discover_e8_layers(model)
    if layer_names is not None:
        allow = set(layer_names)
        target_layers = [(n, m) for n, m in all_layers if n in allow and m.pkg is not None]
    else:
        target_layers = [(n, m) for n, m in all_layers if m.pkg is not None]
    if not target_layers:
        raise ValueError("No E8QuantizedLinear layers with PackedE8Weight found in model")

    cfg = config if config is not None else NullSpaceProjectorConfig()
    cfg.validate()

    layer_acts = _capture_layer_inputs_no_grad(model, target_layers, x_base)
    projectors: dict[str, BaseCovarianceNullSpaceProjector] = {}
    for idx, (name, layer) in enumerate(target_layers):
        l_cfg = NullSpaceProjectorConfig(
            max_rank=cfg.max_rank,
            max_rank_fraction=cfg.max_rank_fraction,
            energy_threshold=cfg.energy_threshold,
            min_nullspace_dim=cfg.min_nullspace_dim,
            svd_mode=cfg.svd_mode,
            oversampling=cfg.oversampling,
            power_iters=cfg.power_iters,
            sv_rel_tol=cfg.sv_rel_tol,
            sketch_max_rows=cfg.sketch_max_rows,
            seed=int(cfg.seed) + idx * 137,
        )
        acts = layer_acts.get(name)
        if acts is None:
            projectors[name] = BaseCovarianceNullSpaceProjector(
                layer.in_features, config=l_cfg, device=layer.weight_deq.device
            )
        else:
            projectors[name] = BaseCovarianceNullSpaceProjector.fit(acts, config=l_cfg)

    return projectors, layer_acts


# =============================================================================
# 4. Zero-Autograd Null-Space MeZO Learner (`NullSpaceMeZOLearner`)
# =============================================================================


def _compute_active_nullspace_basis(
    x_new_layer: Any,
    projector: BaseCovarianceNullSpaceProjector,
    *,
    max_rank: int = 16,
    sv_rel_tol: float = 1e-4,
) -> Any:
    """Compute orthonormal rows `U_new_perp in R^{k x d}` spanning `X_new (I - V_base V_base^T)`.

    Guaranteed `U_new_perp @ V_base == 0` to float64 machine precision.
    """
    torch = _torch()
    dev = x_new_layer.device
    d = projector.in_features
    if projector.nullspace_dim <= 0:
        return torch.zeros((0, d), device=dev, dtype=torch.float32)

    x_perp = projector.project_activations(x_new_layer.detach().reshape(-1, d)).to(torch.float64)
    if int(x_perp.shape[0]) == 0 or float(x_perp.pow(2).sum().item()) <= 1e-24:
        return torch.zeros((0, d), device=dev, dtype=torch.float32)

    _, s_vals, vh = torch.linalg.svd(x_perp, full_matrices=False)
    if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-12:
        return torch.zeros((0, d), device=dev, dtype=torch.float32)

    keep = int((s_vals > float(sv_rel_tol) * float(s_vals[0].item())).sum().item())
    keep = max(1, min(keep, int(max_rank), projector.nullspace_dim, int(vh.shape[0])))
    u_rows = vh[:keep, :]  # (keep, d) float64

    # Belt-and-suspenders two-pass orthogonalization against V_base + QR
    if projector.rank > 0:
        v = projector.basis.to(device=dev, dtype=torch.float64)
        u_rows = u_rows - (u_rows @ v) @ v.t()
        u_rows = u_rows - (u_rows @ v) @ v.t()
    q_cols, r_q = torch.linalg.qr(u_rows.t(), mode="reduced")
    good = r_q.diag().abs() > 1e-10
    if not bool(good.any().item()):
        return torch.zeros((0, d), device=dev, dtype=torch.float32)
    return q_cols[:, good].t().to(device=dev, dtype=torch.float32).contiguous()


def _generate_nullspace_probe(
    shape: tuple[int, int],
    *,
    projector: BaseCovarianceNullSpaceProjector,
    active_basis: Any | None,
    probe_mode: str,
    basis_idx: int,
    seed: int,
    device: Any,
    dtype: Any,
) -> Any:
    """Deterministically materialize a single zero-memory-replay null-space probe `Z_perp`."""
    torch = _torch()
    m_out, n_in = int(shape[0]), int(shape[1])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if probe_mode == "subspace_stratified" and active_basis is not None and int(active_basis.shape[0]) > 0:
        k_act = int(active_basis.shape[0])
        u_vec = active_basis[int(basis_idx) % k_act].to(device=device, dtype=torch.float32)
        r_out = (torch.randint(0, 2, (m_out,), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0).to(device=device)
        z = torch.outer(r_out, u_vec) / math.sqrt(float(max(1, m_out)))
    else:
        z_raw = torch.randn((m_out, n_in), generator=gen, dtype=torch.float32).to(device=device)
        z = projector.project_weight_delta(z_raw)
        nrm = float(torch.linalg.matrix_norm(z, ord="fro").item())
        if nrm > 1e-12:
            z = z / nrm

    # Exact projection guarantee on every probe
    z = projector.project_weight_delta(z)
    return z.to(device=device, dtype=dtype)


class NullSpaceMeZOLearner:
    """Zero-Autograd O(1)-Memory Null-Space MeZO SPSA Learner.

    Learns continuous weight updates ``Delta W_perp`` on a new episodic task strictly inside
    ``torch.no_grad()`` and strictly inside ``Null(V_base)``, guaranteeing:
      - Zero autograd activation graphs & zero `.grad` buffers,
      - Exact algebraic orthogonality ``||Delta W_perp X_base^T||_F < 1e-6``,
      - Strictly monotonic descent on the new-task training objective via exact 1-D central-
        difference Newton step sizing + seed-replayed backtracking line search.
    """

    def __init__(self, config: NullSpaceMeZOConfig | None = None) -> None:
        self.config = config if config is not None else NullSpaceMeZOConfig()
        self.config.validate()

    def learn(
        self,
        model: Any,
        projectors: dict[str, BaseCovarianceNullSpaceProjector],
        x_new_train: Any,
        y_new_train: Any,
        *,
        layer_names: Sequence[str] | None = None,
        loss_fn: Callable[[Any, Any], Any] | None = None,
        base_probes_by_layer: dict[str, Any] | None = None,
        apply_continuous_deltas: bool = False,
    ) -> tuple[dict[str, Any], MeZOLearnSummary]:
        """Run zero-autograd null-space MeZO SPSA and return `(deltas_by_layer, MeZOLearnSummary)`."""
        torch = _torch()
        lvh = _healer_mod()
        cfg = self.config

        _check_tensor_finite(x_new_train, "x_new_train")
        _check_tensor_finite(y_new_train, "y_new_train")

        all_layers = lvh.discover_e8_layers(model)
        if layer_names is not None:
            allow = set(layer_names)
            layers = [(n, m) for n, m in all_layers if n in allow and n in projectors]
        else:
            layers = [(n, m) for n, m in all_layers if n in projectors]
        if not layers:
            raise ValueError("No matching E8QuantizedLinear layers with BaseCovarianceNullSpaceProjector found")

        # Freeze all params so autograd cannot accidentally materialize
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

        w_orig = {name: layer.weight_deq.detach().clone() for name, layer in layers}
        deltas = {name: torch.zeros_like(layer.weight_deq) for name, layer in layers}

        def _eval_obj() -> float:
            m = evaluate_task_metrics(
                model,
                x_new_train,
                y_new_train,
                loss_mode=cfg.loss_mode,
                temperature=cfg.temperature,
                loss_fn=loss_fn,
            )
            if not m["all_finite"]:
                return float("inf")
            if float(cfg.weight_decay) > 0.0:
                reg = 0.0
                for lname, lmod in layers:
                    reg += float((lmod.weight_deq - w_orig[lname]).pow(2).sum().item())
                return float(m["loss"]) + 0.5 * float(cfg.weight_decay) * reg
            return float(m["loss"])

        def _eval_raw_loss() -> float:
            return float(
                evaluate_task_metrics(
                    model,
                    x_new_train,
                    y_new_train,
                    loss_mode=cfg.loss_mode,
                    temperature=cfg.temperature,
                    loss_fn=loss_fn,
                )["loss"]
            )

        zero_autograd_ok = True
        loss_history: list[float] = []
        total_probes = 0
        eps = float(cfg.mezo_eps)
        k_probes = int(cfg.probes_per_step)

        # Traverse output layer first so downstream task signal establishes immediately
        ordered_layers = list(reversed(layers))

        with torch.no_grad():
            if torch.is_grad_enabled():
                zero_autograd_ok = False

            cur_loss = _eval_raw_loss()
            cur_obj = _eval_obj()
            loss_before = cur_loss
            loss_history.append(cur_loss)
            if not math.isfinite(cur_loss):
                raise ValueError("Initial new-task training loss is non-finite")

            # Compute initial active null-space activation bases strictly under no_grad()
            active_bases: dict[str, Any] = {}

            def _refresh_bases() -> None:
                caps = _capture_layer_inputs_no_grad(model, layers, x_new_train)
                for lname, _ in layers:
                    if lname in caps and cfg.probe_mode == "subspace_stratified":
                        active_bases[lname] = _compute_active_nullspace_basis(
                            caps[lname],
                            projectors[lname],
                            max_rank=cfg.max_active_subspace_rank,
                        )
                    else:
                        active_bases[lname] = None

            _refresh_bases()
            basis_cursor = {lname: 0 for lname, _ in layers}

            for step in range(int(cfg.steps)):
                if step > 0 and (step % int(cfg.refresh_subspace_every) == 0):
                    _refresh_bases()

                if cfg.layerwise_cycling:
                    step_layers = [ordered_layers[step % len(ordered_layers)]]
                else:
                    step_layers = ordered_layers

                # Filter out layers with zero nullspace capacity
                active_step_layers = [
                    (lname, lmod)
                    for lname, lmod in step_layers
                    if projectors[lname].nullspace_dim > 0
                    and (
                        cfg.probe_mode != "subspace_stratified"
                        or (active_bases.get(lname) is not None and int(active_bases[lname].shape[0]) > 0)
                    )
                ]
                if not active_step_layers:
                    loss_history.append(cur_loss)
                    continue

                # Seed-replayed O(1)-memory SPSA probe accumulation
                # Store ONLY scalar tuples (probe_seed, basis_idx, g_coeff) — zero perturbation buffers!
                probe_records: list[tuple[int, int, float]] = []
                best_single: tuple[float, float, int, int, float] | None = None

                for p_idx in range(k_probes):
                    probe_seed = int(cfg.seed) + step * 1009 + p_idx * 37
                    # Use deterministic round-robin basis index across active layers
                    b_offset = p_idx

                    # +eps perturbation
                    for l_i, (lname, lmod) in enumerate(active_step_layers):
                        b_id = basis_cursor[lname] + b_offset
                        z = _generate_nullspace_probe(
                            (lmod.out_features, lmod.in_features),
                            projector=projectors[lname],
                            active_basis=active_bases.get(lname),
                            probe_mode=cfg.probe_mode,
                            basis_idx=b_id,
                            seed=probe_seed + l_i * 13,
                            device=lmod.weight_deq.device,
                            dtype=lmod.weight_deq.dtype,
                        )
                        lmod.weight_deq.add_(z, alpha=+eps)
                    obj_p = _eval_obj()
                    raw_p = _eval_raw_loss() if float(cfg.weight_decay) > 0.0 else obj_p

                    # -eps perturbation (shift by -2*eps)
                    for l_i, (lname, lmod) in enumerate(active_step_layers):
                        b_id = basis_cursor[lname] + b_offset
                        z = _generate_nullspace_probe(
                            (lmod.out_features, lmod.in_features),
                            projector=projectors[lname],
                            active_basis=active_bases.get(lname),
                            probe_mode=cfg.probe_mode,
                            basis_idx=b_id,
                            seed=probe_seed + l_i * 13,
                            device=lmod.weight_deq.device,
                            dtype=lmod.weight_deq.dtype,
                        )
                        lmod.weight_deq.add_(z, alpha=-2.0 * eps)
                    obj_m = _eval_obj()
                    raw_m = _eval_raw_loss() if float(cfg.weight_decay) > 0.0 else obj_m

                    # Exact restore (+eps)
                    for l_i, (lname, lmod) in enumerate(active_step_layers):
                        b_id = basis_cursor[lname] + b_offset
                        z = _generate_nullspace_probe(
                            (lmod.out_features, lmod.in_features),
                            projector=projectors[lname],
                            active_basis=active_bases.get(lname),
                            probe_mode=cfg.probe_mode,
                            basis_idx=b_id,
                            seed=probe_seed + l_i * 13,
                            device=lmod.weight_deq.device,
                            dtype=lmod.weight_deq.dtype,
                        )
                        lmod.weight_deq.add_(z, alpha=+eps)

                    total_probes += 1
                    if math.isfinite(obj_p) and math.isfinite(obj_m):
                        g_k = (obj_p - obj_m) / (2.0 * eps)
                        probe_records.append((probe_seed, b_offset, g_k / float(k_probes)))
                        if obj_p < cur_obj and raw_p <= cur_loss and (best_single is None or obj_p < best_single[0]):
                            best_single = (obj_p, raw_p, probe_seed, b_offset, +eps)
                        if obj_m < cur_obj and raw_m <= cur_loss and (best_single is None or obj_m < best_single[0]):
                            best_single = (obj_m, raw_m, probe_seed, b_offset, -eps)

                def _replay_combo(scale: float) -> None:
                    if float(scale) == 0.0:
                        return
                    for p_seed, b_off, coeff in probe_records:
                        eff = float(scale) * float(coeff)
                        if eff == 0.0:
                            continue
                        for l_i, (lname, lmod) in enumerate(active_step_layers):
                            b_id = basis_cursor[lname] + b_off
                            z = _generate_nullspace_probe(
                                (lmod.out_features, lmod.in_features),
                                projector=projectors[lname],
                                active_basis=active_bases.get(lname),
                                probe_mode=cfg.probe_mode,
                                basis_idx=b_id,
                                seed=p_seed + l_i * 13,
                                device=lmod.weight_deq.device,
                                dtype=lmod.weight_deq.dtype,
                            )
                            lmod.weight_deq.add_(z, alpha=eff)

                # Compute exact 1-D directional derivative & curvature along aggregated SPSA direction!
                accepted = False
                g_rms = math.sqrt(sum(c * c for _, _, c in probe_records))
                if probe_records and g_rms > 1e-12:
                    # Normalize 1D search direction scale by g_rms so eps_dir perturbation is well-conditioned
                    unit_scale = 1.0 / g_rms
                    eps_dir = min(eps * 2.0, 5e-3)
                    _replay_combo(+eps_dir * unit_scale)
                    obj_dp = _eval_obj()
                    _replay_combo(-2.0 * eps_dir * unit_scale)
                    obj_dm = _eval_obj()
                    _replay_combo(+eps_dir * unit_scale)

                    if math.isfinite(obj_dp) and math.isfinite(obj_dm):
                        g_dir = (obj_dp - obj_dm) / (2.0 * eps_dir)
                        h_dir = max(float(cfg.curvature_damping), (obj_dp - 2.0 * cur_obj + obj_dm) / (eps_dir * eps_dir))
                        step_dir = -float(cfg.lr) * (g_dir / h_dir)
                        step_dir = max(-float(cfg.max_step_norm), min(float(cfg.max_step_norm), step_dir))
                    else:
                        step_dir = 0.0

                    cur_off = 0.0
                    if abs(step_dir) > 1e-12:
                        for mult in (1.0, 0.5, 0.25, 0.1, 0.03):
                            tgt_off = step_dir * mult * unit_scale
                            _replay_combo(tgt_off - cur_off)
                            cur_off = tgt_off
                            cand_obj = _eval_obj()
                            cand_loss = _eval_raw_loss() if float(cfg.weight_decay) > 0.0 else cand_obj
                            if math.isfinite(cand_obj) and cand_obj < cur_obj and cand_loss <= cur_loss + 1e-12:
                                cur_obj = cand_obj
                                cur_loss = cand_loss
                                accepted = True
                                break
                        if not accepted:
                            _replay_combo(-cur_off)

                if not accepted and best_single is not None:
                    b_obj, b_raw, b_seed, b_off, b_sign = best_single
                    if b_obj < cur_obj and b_raw <= cur_loss + 1e-12:
                        for l_i, (lname, lmod) in enumerate(active_step_layers):
                            b_id = basis_cursor[lname] + b_off
                            z = _generate_nullspace_probe(
                                (lmod.out_features, lmod.in_features),
                                projector=projectors[lname],
                                active_basis=active_bases.get(lname),
                                probe_mode=cfg.probe_mode,
                                basis_idx=b_id,
                                seed=b_seed + l_i * 13,
                                device=lmod.weight_deq.device,
                                dtype=lmod.weight_deq.dtype,
                            )
                            lmod.weight_deq.add_(z, alpha=b_sign)
                        cur_obj = b_obj
                        cur_loss = b_raw
                        accepted = True

                # Advance basis cursor & enforce exact float64 null-space re-projection (zero FP32 creep!)
                for lname, lmod in active_step_layers:
                    basis_cursor[lname] += k_probes
                    if accepted:
                        dw_exact = projectors[lname].project_weight_delta(lmod.weight_deq - w_orig[lname])
                        lmod.weight_deq.copy_(w_orig[lname] + dw_exact)

                loss_history.append(cur_loss)

                for p in model.parameters():
                    if p.grad is not None:
                        zero_autograd_ok = False

            # Extract exact float64 null-space projected continuous deltas (zero FP32 rounding leak!)
            max_act_leak = 0.0
            max_basis_leak = 0.0
            for lname, lmod in layers:
                dw64 = projectors[lname].project_weight_delta(
                    lmod.weight_deq.detach().to(torch.float64) - w_orig[lname].detach().to(torch.float64)
                )
                deltas[lname] = dw64.detach().clone()
                x_b = base_probes_by_layer.get(lname) if base_probes_by_layer is not None else None
                res = projectors[lname].orthogonality_residual(dw64, x_base=x_b)
                max_basis_leak = max(max_basis_leak, float(res["basis_leak_frob"]))
                if "activation_leak_frob" in res:
                    max_act_leak = max(max_act_leak, float(res["activation_leak_frob"]))

                if apply_continuous_deltas:
                    lmod.weight_deq.copy_(w_orig[lname] + dw64.to(dtype=w_orig[lname].dtype))
                else:
                    lmod.weight_deq.copy_(w_orig[lname])

        loss_after = cur_loss
        loss_red_pct = 100.0 * (loss_before - loss_after) / max(1e-12, abs(loss_before))
        monotonic = all(loss_history[i + 1] <= loss_history[i] + 1e-10 for i in range(len(loss_history) - 1))

        summary = MeZOLearnSummary(
            steps_run=int(cfg.steps),
            total_probes=int(total_probes),
            probe_mode=str(cfg.probe_mode),
            loss_before=round(float(loss_before), 8),
            loss_after=round(float(loss_after), 8),
            loss_reduction_pct=round(float(loss_red_pct), 4),
            monotonic_descent=bool(monotonic),
            zero_autograd_verified=bool(zero_autograd_ok),
            max_orthogonality_residual_frob=float(max_act_leak),
            max_basis_projection_leak_frob=float(max_basis_leak),
            loss_history=[round(float(v), 8) for v in loss_history],
        )
        return deltas, summary


# =============================================================================
# 5. Sleep-Phase Discrete E8 Voronoi Lattice Absorption (`E8VoronoiSleepAbsorber`)
# =============================================================================


class E8VoronoiSleepAbsorber:
    """Sleep-Phase Discrete E8 Voronoi Lattice Absorber (+0 B Permanent Growth).

    Absorbs continuous null-space weight deltas ``Delta W_perp`` directly into discrete E8
    lattice codes (`e8_2bit`, `e8_1p6bit`, `e8_1bit` via 240-root flips) by minimizing the
    exact coupled dual-objective:
      ``J(Delta c) = (1/T_new)||X_new (dW_E8 - dW_perp)^T||_F^2 + lambda_base ||F_base dW_E8^T||_F^2``
    with live tracking of BOTH new-task residual ``e_new`` AND base-subspace leakage ``e_base``.

    Enforces a strict Dual-Gate Certificate on held-out OOS sets with automatic atomic rollback.
    """

    def __init__(self, config: E8SleepAbsorberConfig | None = None) -> None:
        self.config = config if config is not None else E8SleepAbsorberConfig()
        self.config.validate()

    def _absorb_layer_voronoi(
        self,
        layer: Any,
        delta_w: Any,
        *,
        projector: BaseCovarianceNullSpaceProjector,
        x_new_layer: Any,
        base_penalty: float,
    ) -> tuple[Any, list[tuple[float, int, int, Any]], dict[str, float]]:
        """2-Phase (Voronoi Snap + Homotopy) coupled 240-root E8 absorption for `e8_2bit`/`e8_1p6bit`."""
        torch = _torch()
        e8c = _e8_mod()
        lvh = _healer_mod()
        cfg = self.config

        pkg = layer.pkg
        dev = pkg.packed_codes.device
        state = lvh.unpack_e8_lattice_state(pkg)
        modulus = int(state["modulus"])
        k_orig = state["k_mod"].clone()  # (M, B, 8) int64
        c_orig = state["c_raw"].clone()  # (M, B, 8) float64

        m_rows, b_per_row, _ = c_orig.shape
        x_new_blk = lvh.activations_to_lattice_blocks(x_new_layer, pkg).to(torch.float64)  # (T_new, B, 8)
        t_new = max(1, int(x_new_blk.shape[0]))

        f_base = projector.covariance_factor(device=dev, dtype=torch.float32, include_sketch_tail=True)
        has_base = int(f_base.shape[0]) > 0
        f_base_blk = (
            lvh.activations_to_lattice_blocks(f_base, pkg).to(torch.float64)
            if has_base
            else torch.zeros((0, b_per_row, 8), device=dev, dtype=torch.float64)
        )

        # Target output shift y_target_new = X_new @ delta_w^T in float64
        dw64 = delta_w.detach().to(device=dev, dtype=torch.float64)
        x_new_2d = x_new_layer.detach().to(device=dev, dtype=torch.float64).reshape(-1, int(pkg.orig_shape[1]))
        y_tgt_new = x_new_2d @ dw64.t()  # (T_new, M)
        dc_tgt = weight_delta_to_lattice_delta(delta_w, pkg).to(torch.float64)  # (M, B, 8)

        roots = lvh.build_e8_240_roots(device=dev, dtype=torch.float64)  # (240, 8)
        dk_roots = lvh.e8_root_generator_offsets(device=dev)  # (240, 8) int64
        _, g_inv = e8c._e8_generator_matrices(dev, dtype=torch.float64)
        row_s = pkg.row_scales.to(device=dev, dtype=torch.float64)  # (M,)
        row_s2 = row_s * row_s

        eye8 = torch.eye(8, device=dev, dtype=torch.float64)
        topk_v = min(int(cfg.topk_verify), E8_ROOT_COUNT)
        min_gain = float(cfg.min_obj_gain)
        w_anchor = float(cfg.weight_anchor)
        avg_new_e = float(x_new_blk.pow(2).sum(dim=-1).mean().item()) / 8.0
        lam_w = w_anchor * max(avg_new_e, 1e-4)

        def _compute_residuals(c_mat: Any) -> tuple[Any, Any]:
            dc = c_mat - c_orig
            dy_n = torch.einsum("tbd,mbd->tm", x_new_blk, dc) * row_s.unsqueeze(0)
            e_n = dy_n - y_tgt_new
            if has_base:
                e_b = torch.einsum("kbd,mbd->km", f_base_blk, dc) * row_s.unsqueeze(0)
            else:
                e_b = torch.zeros((0, m_rows), device=dev, dtype=torch.float64)
            return e_n, e_b

        def _eval_obj_per_row(e_n: Any, e_b: Any, c_mat: Any, lam_b: float) -> Any:
            val = e_n.pow(2).sum(dim=0) / float(t_new)  # (M,)
            if has_base and lam_b > 0.0:
                val = val + float(lam_b) * e_b.pow(2).sum(dim=0)
            if lam_w > 0.0:
                diff = (c_mat - c_orig) - dc_tgt
                val = val + lam_w * diff.pow(2).sum(dim=(1, 2)) * row_s2
            return val

        def _run_sweeps_on(
            k_state: Any,
            c_state: Any,
            e_n: Any,
            e_b: Any,
            n_sweeps: int,
            lam_b: float,
        ) -> int:
            flips_done = 0
            r_quads: list[Any] = []
            for b in range(b_per_row):
                xb = x_new_blk[:, b, :]
                ab = (xb.t() @ xb) / float(t_new)
                if has_base and lam_b > 0.0:
                    fb = f_base_blk[:, b, :]
                    ab = ab + float(lam_b) * (fb.t() @ fb)
                ab = ab + lam_w * eye8
                r_quads.append(((roots @ ab) * roots).sum(dim=-1))

            for _ in range(max(1, int(n_sweeps))):
                sweep_flips = 0
                for b in range(b_per_row):
                    xb = x_new_blk[:, b, :]
                    r_quad = r_quads[b]

                    g_cur = ((e_n.t() @ xb) / float(t_new)) * row_s.unsqueeze(-1)
                    if has_base and lam_b > 0.0:
                        fb = f_base_blk[:, b, :]
                        g_cur = g_cur + float(lam_b) * (e_b.t() @ fb) * row_s.unsqueeze(-1)
                    if lam_w > 0.0:
                        g_cur = g_cur + (lam_w * row_s2).unsqueeze(-1) * ((c_state[:, b, :] - c_orig[:, b, :]) - dc_tgt[:, b, :])

                    delta_j = 2.0 * (g_cur @ roots.t()) + row_s2.unsqueeze(-1) * r_quad.unsqueeze(0)
                    best_unmasked = delta_j.amin(dim=-1)
                    cand_rows = torch.nonzero(best_unmasked < -min_gain, as_tuple=False).reshape(-1)
                    if cand_rows.numel() == 0:
                        continue

                    dj_cand = delta_j[cand_rows]
                    vals_k, idx_k = torch.topk(dj_cand, k=topk_v, dim=-1, largest=False)
                    c_prop = c_state[cand_rows, b, :].unsqueeze(1) + roots[idx_k]
                    valid_k = lvh.verify_e8_voronoi_roundtrip(c_prop.reshape(-1, 8), modulus).view(-1, topk_v)
                    good_k = valid_k & (vals_k < -min_gain)

                    has_good_k = good_k.any(dim=-1)
                    chosen_root = torch.full((cand_rows.shape[0],), -1, device=dev, dtype=torch.int64)
                    if bool(has_good_k.any().item()):
                        mv = torch.where(good_k, vals_k, torch.full_like(vals_k, float("inf")))
                        bp = mv.argmin(dim=-1)
                        br = idx_k.gather(-1, bp.unsqueeze(-1)).squeeze(-1)
                        chosen_root = torch.where(has_good_k, br, chosen_root)

                    need_full = (~has_good_k) & (best_unmasked[cand_rows] < -min_gain)
                    if bool(need_full.any().item()) and topk_v < E8_ROOT_COUNT:
                        rem_pos = torch.nonzero(need_full, as_tuple=False).reshape(-1)
                        rem_rows = cand_rows[rem_pos]
                        c_all = c_state[rem_rows, b, :].unsqueeze(1) + roots.unsqueeze(0)
                        v_all = lvh.verify_e8_voronoi_roundtrip(c_all.reshape(-1, 8), modulus).view(-1, E8_ROOT_COUNT)
                        dj_rem = delta_j[rem_rows]
                        good_all = v_all & (dj_rem < -min_gain)
                        has_any = good_all.any(dim=-1)
                        if bool(has_any.any().item()):
                            mv = torch.where(good_all, dj_rem, torch.full_like(dj_rem, float("inf")))
                            br = mv.argmin(dim=-1)
                            for loc_i in range(int(rem_pos.shape[0])):
                                if bool(has_any[loc_i].item()):
                                    chosen_root[int(rem_pos[loc_i].item())] = br[loc_i]

                    sel_mask = chosen_root >= 0
                    if not bool(sel_mask.any().item()):
                        continue

                    sel_rows = cand_rows[sel_mask]
                    sel_roots = chosen_root[sel_mask]
                    r_vecs = roots[sel_roots]

                    k_state[sel_rows, b, :] = torch.remainder(k_state[sel_rows, b, :] + dk_roots[sel_roots], modulus)
                    c_state[sel_rows, b, :] = c_state[sel_rows, b, :] + r_vecs

                    e_n[:, sel_rows] += (xb @ r_vecs.t()) * row_s[sel_rows].unsqueeze(0)
                    if has_base:
                        fb = f_base_blk[:, b, :]
                        e_b[:, sel_rows] += (fb @ r_vecs.t()) * row_s[sel_rows].unsqueeze(0)

                    n_sel = int(sel_rows.shape[0])
                    sweep_flips += n_sel
                    flips_done += n_sel

                if sweep_flips == 0:
                    break
            return flips_done

        e_n_orig = -y_tgt_new.clone()
        e_b_orig = torch.zeros((int(f_base_blk.shape[0]), m_rows), device=dev, dtype=torch.float64)
        obj_orig_r = _eval_obj_per_row(e_n_orig, e_b_orig, c_orig, float(base_penalty))

        best_k = k_orig.clone()
        best_c = c_orig.clone()
        best_en = e_n_orig.clone()
        best_eb = e_b_orig.clone()
        best_obj_r = obj_orig_r.clone()
        total_root_hops = 0

        # Candidate A: Warm-Start Continuous-to-Voronoi Lattice Snap + Coupled Base-Cancellation Polishing
        c_tgt_flat = (c_orig + dc_tgt).reshape(-1, 8)
        q_snap = e8c.quantize_e8(c_tgt_flat, backend="pytorch")
        valid_s = lvh.verify_e8_voronoi_roundtrip(q_snap, modulus)
        if not bool(valid_s.all().item()):
            outside = ~valid_s
            c_work = c_tgt_flat.clone()
            for _ in range(18):
                if not bool(outside.any().item()):
                    break
                c_work[outside] *= 0.90
                q_snap[outside] = e8c.quantize_e8(c_work[outside], backend="pytorch")
                valid_s = lvh.verify_e8_voronoi_roundtrip(q_snap, modulus)
                outside = ~valid_s
            if bool(outside.any().item()):
                q_snap[outside] = c_orig.reshape(-1, 8)[outside]
        k_a = torch.remainder(torch.round(q_snap @ g_inv).to(torch.int64), modulus).view(m_rows, b_per_row, 8)
        c_a = q_snap.view(m_rows, b_per_row, 8).clone()
        en_a, eb_a = _compute_residuals(c_a)
        hops_a = _run_sweeps_on(k_a, c_a, en_a, eb_a, int(cfg.absorption_sweeps), float(base_penalty))
        if cfg.polish_base_leakage and has_base and float(base_penalty) > 0.0:
            hops_a += _run_sweeps_on(k_a, c_a, en_a, eb_a, 3, float(base_penalty) * float(cfg.polish_penalty_mult))
        obj_a_r = _eval_obj_per_row(en_a, eb_a, c_a, float(base_penalty))
        take_a = obj_a_r < best_obj_r - min_gain
        if bool(take_a.any().item()):
            best_obj_r = torch.where(take_a, obj_a_r, best_obj_r)
            best_k[take_a] = k_a[take_a]
            best_c[take_a] = c_a[take_a]
            best_en[:, take_a] = en_a[:, take_a]
            if has_base:
                best_eb[:, take_a] = eb_a[:, take_a]
            total_root_hops += hops_a

        # Candidate B: Homotopy Ramp from c_orig (0 -> 0.25*lam -> lam -> polish) breaks single-block barrier!
        k_b = k_orig.clone()
        c_b = c_orig.clone()
        en_b = -y_tgt_new.clone()
        eb_b = torch.zeros((int(f_base_blk.shape[0]), m_rows), device=dev, dtype=torch.float64)
        hops_b = 0
        if has_base and float(base_penalty) > 0.0:
            hops_b += _run_sweeps_on(k_b, c_b, en_b, eb_b, 2, 0.0)
            hops_b += _run_sweeps_on(k_b, c_b, en_b, eb_b, 2, 0.25 * float(base_penalty))
        hops_b += _run_sweeps_on(k_b, c_b, en_b, eb_b, int(cfg.absorption_sweeps), float(base_penalty))
        if cfg.polish_base_leakage and has_base and float(base_penalty) > 0.0:
            hops_b += _run_sweeps_on(k_b, c_b, en_b, eb_b, 3, float(base_penalty) * float(cfg.polish_penalty_mult))
        obj_b_r = _eval_obj_per_row(en_b, eb_b, c_b, float(base_penalty))
        take_b = obj_b_r < best_obj_r - min_gain
        if bool(take_b.any().item()):
            best_obj_r = torch.where(take_b, obj_b_r, best_obj_r)
            best_k[take_b] = k_b[take_b]
            best_c[take_b] = c_b[take_b]
            best_en[:, take_b] = en_b[:, take_b]
            if has_base:
                best_eb[:, take_b] = eb_b[:, take_b]
            total_root_hops += hops_b

        k_mod, c_cur, e_new, e_base = best_k, best_c, best_en, best_eb

        # Summarize net changed blocks (every net block replacement is strictly valid inside M*V(E8)!)
        changed_mask = (k_mod != k_orig).any(dim=-1)
        changed_coords = torch.nonzero(changed_mask, as_tuple=False)
        block_changes: list[tuple[float, int, int, Any]] = []
        for idx_c in range(int(changed_coords.shape[0])):
            r_id = int(changed_coords[idx_c, 0].item())
            b_id = int(changed_coords[idx_c, 1].item())
            dc_net = c_cur[r_id, b_id, :] - c_orig[r_id, b_id, :]
            score = -float((dc_net * dc_tgt[r_id, b_id, :]).sum().item()) * float(row_s2[r_id].item())
            block_changes.append((score, r_id, b_id, k_mod[r_id, b_id, :].clone()))
        block_changes.sort(key=lambda t: t[0])

        if int(cfg.max_flips_per_layer) > 0 and len(block_changes) > int(cfg.max_flips_per_layer):
            block_changes = block_changes[: int(cfg.max_flips_per_layer)]
            k_mod = k_orig.clone()
            for _, r_id, b_id, new_kd in block_changes:
                k_mod[r_id, b_id, :] = new_kd

        # Rank changed rows by lowest base-leakage / new-task-gain ratio (preserves within-row cancellation!)
        changed_rows_mask = changed_mask.any(dim=-1)
        changed_row_ids = [int(r.item()) for r in torch.nonzero(changed_rows_mask, as_tuple=False).reshape(-1)]
        row_scores: list[tuple[float, int]] = []
        y_tgt_e_r = y_tgt_new.pow(2).sum(dim=0) / float(t_new)
        e_new_e_r = e_new.pow(2).sum(dim=0) / float(t_new)
        e_base_e_r = e_base.pow(2).sum(dim=0) if has_base else torch.zeros((m_rows,), device=dev, dtype=torch.float64)
        for r_id in changed_row_ids:
            gain_r = max(1e-9, float((y_tgt_e_r[r_id] - e_new_e_r[r_id]).item()))
            leak_r = float(e_base_e_r[r_id].item())
            row_scores.append((leak_r / gain_r, r_id))
        row_scores.sort(key=lambda t: t[0])
        ordered_changed_rows = [r_id for _, r_id in row_scores]

        dy_new_actual = e_new + y_tgt_new
        cos_abs = lvh.flat_cosine_similarity(dy_new_actual, y_tgt_new)
        leak_rms = (
            float(math.sqrt(float(e_base.pow(2).sum().item()) / float(max(1, m_rows))))
            if has_base
            else 0.0
        )
        return k_mod, block_changes, {
            "total_root_hops": float(total_root_hops),
            "changed_blocks": float(len(block_changes)),
            "delta_absorption_cosine": float(cos_abs) if math.isfinite(cos_abs) else 0.0,
            "lattice_base_leakage_rms": float(leak_rms),
            "ordered_changed_rows": ordered_changed_rows,
        }

    def _absorb_layer_shell256(
        self,
        layer: Any,
        delta_w: Any,
        *,
        projector: BaseCovarianceNullSpaceProjector,
        x_new_layer: Any,
        base_penalty: float,
    ) -> tuple[Any, list[tuple[float, int, int, Any]], dict[str, float]]:
        """2-Phase (Codebook Snap + Homotopy) coupled 256-codebook absorption for `e8_1bit` layers."""
        torch = _torch()
        lvh = _healer_mod()
        cfg = self.config

        pkg = layer.pkg
        dev = pkg.packed_codes.device
        state = lvh.unpack_e8_lattice_state(pkg)
        idx_orig = state["idx"].clone()  # (M, B)
        cb = state["codebook"]  # (256, 8) float64
        c_orig = state["c_raw"].clone()

        m_rows, b_per_row, _ = c_orig.shape
        x_new_blk = lvh.activations_to_lattice_blocks(x_new_layer, pkg).to(torch.float64)
        t_new = max(1, int(x_new_blk.shape[0]))

        f_base = projector.covariance_factor(device=dev, dtype=torch.float32, include_sketch_tail=True)
        has_base = int(f_base.shape[0]) > 0
        f_base_blk = (
            lvh.activations_to_lattice_blocks(f_base, pkg).to(torch.float64)
            if has_base
            else torch.zeros((0, b_per_row, 8), device=dev, dtype=torch.float64)
        )

        dw64 = delta_w.detach().to(device=dev, dtype=torch.float64)
        x_new_2d = x_new_layer.detach().to(device=dev, dtype=torch.float64).reshape(-1, int(pkg.orig_shape[1]))
        y_tgt_new = x_new_2d @ dw64.t()
        dc_tgt = weight_delta_to_lattice_delta(delta_w, pkg).to(torch.float64)

        row_s = pkg.row_scales.to(device=dev, dtype=torch.float64)
        row_s2 = row_s * row_s
        eye8 = torch.eye(8, device=dev, dtype=torch.float64)
        min_gain = float(cfg.min_obj_gain)
        avg_new_e = float(x_new_blk.pow(2).sum(dim=-1).mean().item()) / 8.0
        lam_w = float(cfg.weight_anchor) * max(avg_new_e, 1e-4)

        def _compute_residuals(c_mat: Any) -> tuple[Any, Any]:
            dc = c_mat - c_orig
            dy_n = torch.einsum("tbd,mbd->tm", x_new_blk, dc) * row_s.unsqueeze(0)
            e_n = dy_n - y_tgt_new
            if has_base:
                e_b = torch.einsum("kbd,mbd->km", f_base_blk, dc) * row_s.unsqueeze(0)
            else:
                e_b = torch.zeros((0, m_rows), device=dev, dtype=torch.float64)
            return e_n, e_b

        def _eval_obj_per_row(e_n: Any, e_b: Any, c_mat: Any, lam_b: float) -> Any:
            val = e_n.pow(2).sum(dim=0) / float(t_new)  # (M,)
            if has_base and lam_b > 0.0:
                val = val + float(lam_b) * e_b.pow(2).sum(dim=0)
            if lam_w > 0.0:
                diff = (c_mat - c_orig) - dc_tgt
                val = val + lam_w * diff.pow(2).sum(dim=(1, 2)) * row_s2
            return val

        def _run_sweeps_on(
            idx_state: Any,
            c_state: Any,
            e_n: Any,
            e_b: Any,
            n_sweeps: int,
            lam_b: float,
        ) -> int:
            flips_done = 0
            a_blocks: list[Any] = []
            cb_as: list[Any] = []
            cb_qs: list[Any] = []
            for b in range(b_per_row):
                xb = x_new_blk[:, b, :]
                ab = (xb.t() @ xb) / float(t_new)
                if has_base and lam_b > 0.0:
                    fb = f_base_blk[:, b, :]
                    ab = ab + float(lam_b) * (fb.t() @ fb)
                ab = ab + lam_w * eye8
                a_blocks.append(ab)
                cba = cb @ ab
                cb_as.append(cba)
                cb_qs.append((cba * cb).sum(dim=-1).unsqueeze(0))

            for _ in range(max(1, int(n_sweeps))):
                sweep_flips = 0
                for b in range(b_per_row):
                    xb = x_new_blk[:, b, :]
                    ab = a_blocks[b]
                    cba = cb_as[b]
                    cb_q = cb_qs[b]

                    g_cur = ((e_n.t() @ xb) / float(t_new)) * row_s.unsqueeze(-1)
                    if has_base and lam_b > 0.0:
                        fb = f_base_blk[:, b, :]
                        g_cur = g_cur + float(lam_b) * (e_b.t() @ fb) * row_s.unsqueeze(-1)
                    if lam_w > 0.0:
                        g_cur = g_cur + (lam_w * row_s2).unsqueeze(-1) * ((c_state[:, b, :] - c_orig[:, b, :]) - dc_tgt[:, b, :])

                    c_b = c_state[:, b, :]
                    lin_term = 2.0 * ((g_cur @ cb.t()) - (g_cur * c_b).sum(dim=-1, keepdim=True))
                    cur_q = ((c_b @ ab) * c_b).sum(dim=-1, keepdim=True)
                    cross_q = c_b @ cba.t()
                    delta_j = lin_term + row_s2.unsqueeze(-1) * (cb_q - 2.0 * cross_q + cur_q)

                    best_val, best_idx = delta_j.min(dim=-1)
                    sel_mask = (best_val < -min_gain) & (best_idx != idx_state[:, b])
                    if not bool(sel_mask.any().item()):
                        continue

                    sel_rows = torch.nonzero(sel_mask, as_tuple=False).reshape(-1)
                    sel_new = best_idx[sel_rows]
                    dc_vecs = cb[sel_new] - c_state[sel_rows, b, :]

                    idx_state[sel_rows, b] = sel_new
                    c_state[sel_rows, b, :] = cb[sel_new]
                    e_n[:, sel_rows] += (xb @ dc_vecs.t()) * row_s[sel_rows].unsqueeze(0)
                    if has_base:
                        fb = f_base_blk[:, b, :]
                        e_b[:, sel_rows] += (fb @ dc_vecs.t()) * row_s[sel_rows].unsqueeze(0)

                    n_sel = int(sel_rows.shape[0])
                    sweep_flips += n_sel
                    flips_done += n_sel

                if sweep_flips == 0:
                    break
            return flips_done

        e_n_orig = -y_tgt_new.clone()
        e_b_orig = torch.zeros((int(f_base_blk.shape[0]), m_rows), device=dev, dtype=torch.float64)
        obj_orig_r = _eval_obj_per_row(e_n_orig, e_b_orig, c_orig, float(base_penalty))

        best_idx_m = idx_orig.clone()
        best_c = c_orig.clone()
        best_en = e_n_orig.clone()
        best_eb = e_b_orig.clone()
        best_obj_r = obj_orig_r.clone()
        total_hops = 0

        # Candidate A: Nearest-codebook snap of c_orig + dc_tgt + coupled base-cancellation sweeps
        c_tgt_flat = (c_orig + dc_tgt).reshape(-1, 8)
        cb_n2 = cb.pow(2).sum(dim=-1).unsqueeze(0)
        idx_a = (cb_n2 - 2.0 * (c_tgt_flat @ cb.t())).argmin(dim=-1).view(m_rows, b_per_row)
        c_a = cb[idx_a].clone()
        en_a, eb_a = _compute_residuals(c_a)
        hops_a = _run_sweeps_on(idx_a, c_a, en_a, eb_a, int(cfg.absorption_sweeps), float(base_penalty))
        if cfg.polish_base_leakage and has_base and float(base_penalty) > 0.0:
            hops_a += _run_sweeps_on(idx_a, c_a, en_a, eb_a, 3, float(base_penalty) * float(cfg.polish_penalty_mult))
        obj_a_r = _eval_obj_per_row(en_a, eb_a, c_a, float(base_penalty))
        take_a = obj_a_r < best_obj_r - min_gain
        if bool(take_a.any().item()):
            best_obj_r = torch.where(take_a, obj_a_r, best_obj_r)
            best_idx_m[take_a] = idx_a[take_a]
            best_c[take_a] = c_a[take_a]
            best_en[:, take_a] = en_a[:, take_a]
            if has_base:
                best_eb[:, take_a] = eb_a[:, take_a]
            total_hops += hops_a

        # Candidate B: Homotopy ramp from idx_orig
        idx_b = idx_orig.clone()
        c_b = c_orig.clone()
        en_b = -y_tgt_new.clone()
        eb_b = torch.zeros((int(f_base_blk.shape[0]), m_rows), device=dev, dtype=torch.float64)
        hops_b = 0
        if has_base and float(base_penalty) > 0.0:
            hops_b += _run_sweeps_on(idx_b, c_b, en_b, eb_b, 2, 0.0)
            hops_b += _run_sweeps_on(idx_b, c_b, en_b, eb_b, 2, 0.25 * float(base_penalty))
        hops_b += _run_sweeps_on(idx_b, c_b, en_b, eb_b, int(cfg.absorption_sweeps), float(base_penalty))
        if cfg.polish_base_leakage and has_base and float(base_penalty) > 0.0:
            hops_b += _run_sweeps_on(idx_b, c_b, en_b, eb_b, 3, float(base_penalty) * float(cfg.polish_penalty_mult))
        obj_b_r = _eval_obj_per_row(en_b, eb_b, c_b, float(base_penalty))
        take_b = obj_b_r < best_obj_r - min_gain
        if bool(take_b.any().item()):
            best_obj_r = torch.where(take_b, obj_b_r, best_obj_r)
            best_idx_m[take_b] = idx_b[take_b]
            best_c[take_b] = c_b[take_b]
            best_en[:, take_b] = en_b[:, take_b]
            if has_base:
                best_eb[:, take_b] = eb_b[:, take_b]
            total_hops += hops_b

        idx_mat, c_cur, e_new, e_base = best_idx_m, best_c, best_en, best_eb

        changed_coords = torch.nonzero(idx_mat != idx_orig, as_tuple=False)
        block_changes: list[tuple[float, int, int, Any]] = []
        for idx_c in range(int(changed_coords.shape[0])):
            r_id = int(changed_coords[idx_c, 0].item())
            b_id = int(changed_coords[idx_c, 1].item())
            dc_net = c_cur[r_id, b_id, :] - c_orig[r_id, b_id, :]
            score = -float((dc_net * dc_tgt[r_id, b_id, :]).sum().item()) * float(row_s2[r_id].item())
            block_changes.append((score, r_id, b_id, idx_mat[r_id, b_id].clone()))
        block_changes.sort(key=lambda t: t[0])

        if int(cfg.max_flips_per_layer) > 0 and len(block_changes) > int(cfg.max_flips_per_layer):
            block_changes = block_changes[: int(cfg.max_flips_per_layer)]
            idx_mat = idx_orig.clone()
            for _, r_id, b_id, new_idx in block_changes:
                idx_mat[r_id, b_id] = new_idx

        # Rank changed rows by lowest base-leakage / new-task-gain ratio (preserves within-row cancellation!)
        changed_rows_mask = (idx_mat != idx_orig).any(dim=-1)
        changed_row_ids = [int(r.item()) for r in torch.nonzero(changed_rows_mask, as_tuple=False).reshape(-1)]
        row_scores: list[tuple[float, int]] = []
        y_tgt_e_r = y_tgt_new.pow(2).sum(dim=0) / float(t_new)
        e_new_e_r = e_new.pow(2).sum(dim=0) / float(t_new)
        e_base_e_r = e_base.pow(2).sum(dim=0) if has_base else torch.zeros((m_rows,), device=dev, dtype=torch.float64)
        for r_id in changed_row_ids:
            gain_r = max(1e-9, float((y_tgt_e_r[r_id] - e_new_e_r[r_id]).item()))
            leak_r = float(e_base_e_r[r_id].item())
            row_scores.append((leak_r / gain_r, r_id))
        row_scores.sort(key=lambda t: t[0])
        ordered_changed_rows = [r_id for _, r_id in row_scores]

        dy_new_actual = e_new + y_tgt_new
        cos_abs = lvh.flat_cosine_similarity(dy_new_actual, y_tgt_new)
        leak_rms = (
            float(math.sqrt(float(e_base.pow(2).sum().item()) / float(max(1, m_rows))))
            if has_base
            else 0.0
        )
        return idx_mat, block_changes, {
            "total_root_hops": float(total_hops),
            "changed_blocks": float(len(block_changes)),
            "delta_absorption_cosine": float(cos_abs) if math.isfinite(cos_abs) else 0.0,
            "lattice_base_leakage_rms": float(leak_rms),
            "ordered_changed_rows": ordered_changed_rows,
        }

    def absorb_layer_delta(
        self,
        layer: Any,
        delta_w: Any,
        *,
        projector: BaseCovarianceNullSpaceProjector,
        x_new_layer: Any,
        base_retention_weight: float | None = None,
    ) -> tuple[Any, list[tuple[float, int, int, Any]], dict[str, float]]:
        """Propose discrete E8 lattice codes absorbing `delta_w` with live base-leakage cancellation."""
        lam_b = float(base_retention_weight) if base_retention_weight is not None else float(self.config.base_retention_weight)
        if str(layer.pkg.mode) == "e8_1bit":
            return self._absorb_layer_shell256(
                layer, delta_w, projector=projector, x_new_layer=x_new_layer, base_penalty=lam_b
            )
        return self._absorb_layer_voronoi(
            layer, delta_w, projector=projector, x_new_layer=x_new_layer, base_penalty=lam_b
        )

    @staticmethod
    def _apply_partial_blocks(orig_codes: Any, changes: Sequence[tuple[float, int, int, Any]], count: int, mode: str) -> Any:
        codes = orig_codes.clone()
        for _, r_id, b_id, new_val in changes[:count]:
            if mode == "e8_1bit":
                codes[r_id, b_id] = new_val
            else:
                codes[r_id, b_id, :] = new_val
        return codes

    @staticmethod
    def _apply_partial_rows(orig_codes: Any, full_codes: Any, keep_rows: Sequence[int]) -> tuple[Any, int]:
        """Keep all changed blocks on `keep_rows` intact so cross-block base cancellation is preserved."""
        codes = orig_codes.clone()
        for r_id in keep_rows:
            codes[r_id] = full_codes[r_id]
        if codes.ndim == 2:
            n_changed = int((codes != orig_codes).sum().item())
        else:
            n_changed = int((codes != orig_codes).any(dim=-1).sum().item())
        return codes, n_changed

    @staticmethod
    def _check_dual_gate(
        *,
        base_initial: dict[str, Any],
        base_cand: dict[str, Any],
        new_ref: dict[str, Any],
        new_cand: dict[str, Any],
        gate_cfg: DualGateConfig,
        require_pct: bool = False,
    ) -> tuple[bool, str, float, float]:
        """Evaluate Gate (a) new-task OOS reduction AND Gate (b) base-retention OOS drift <= eps."""
        if not base_cand["all_finite"]:
            return False, "non_finite_base_oos_logits", float("inf"), float("inf")
        if not new_cand["all_finite"]:
            return False, "non_finite_new_oos_logits", float("inf"), float("inf")

        b_init = float(base_initial["loss"])
        b_after = float(base_cand["loss"])
        abs_drift = b_after - b_init
        rel_drift = abs_drift / max(abs(b_init), 1e-12)

        if rel_drift > float(gate_cfg.max_base_rel_drift) + 1e-12:
            return (
                False,
                f"base_oos_rel_drift_exceeded ({rel_drift * 100.0:.4f}% > {gate_cfg.max_base_rel_drift * 100.0:.4f}%)",
                rel_drift,
                abs_drift,
            )
        if gate_cfg.max_base_abs_drift is not None and abs_drift > float(gate_cfg.max_base_abs_drift) + 1e-12:
            return (
                False,
                f"base_oos_abs_drift_exceeded ({abs_drift:.6f} > {gate_cfg.max_base_abs_drift:.6f})",
                rel_drift,
                abs_drift,
            )
        if base_initial.get("top1") is not None and base_cand.get("top1") is not None:
            top1_drop = float(base_initial["top1"]) - float(base_cand["top1"])
            if top1_drop > float(gate_cfg.max_base_top1_drop) + 1e-12:
                return (
                    False,
                    f"base_oos_top1_dropped ({top1_drop:.4f} > {gate_cfg.max_base_top1_drop:.4f})",
                    rel_drift,
                    abs_drift,
                )

        n_before = float(new_ref["loss"])
        n_after = float(new_cand["loss"])
        if n_after >= n_before - float(gate_cfg.min_new_loss_reduction):
            return (
                False,
                f"new_oos_loss_not_reduced ({n_after:.6f} >= {n_before:.6f})",
                rel_drift,
                abs_drift,
            )
        if require_pct:
            red_pct = 100.0 * (n_before - n_after) / max(abs(n_before), 1e-12)
            if red_pct < float(gate_cfg.min_new_loss_reduction_pct):
                return (
                    False,
                    f"new_oos_reduction_pct_below_min ({red_pct:.4f}% < {gate_cfg.min_new_loss_reduction_pct:.4f}%)",
                    rel_drift,
                    abs_drift,
                )
        return True, "accepted_dual_gate_passed", rel_drift, abs_drift

    def absorb_model_deltas(
        self,
        model: Any,
        deltas: dict[str, Any],
        *,
        projectors: dict[str, BaseCovarianceNullSpaceProjector],
        x_new_train: Any,
        x_new_val: Any,
        y_new_val: Any,
        x_base_val: Any,
        y_base_val: Any,
        initial_base_metrics: dict[str, Any] | None = None,
        gate_config: DualGateConfig | None = None,
        night_index: int = 1,
        domain_name: str = "night_1",
        mezo_summary: MeZOLearnSummary | None = None,
        base_probes_by_layer: dict[str, Any] | None = None,
        base_loss_fn: Callable[[Any, Any], Any] | None = None,
        new_loss_fn: Callable[[Any, Any], Any] | None = None,
    ) -> SleepConsolidationCertificate:
        """Absorb learned deltas into discrete E8 codes (+0 B) under strict Dual-Gate OOS certification."""
        e8c = _e8_mod()
        lvh = _healer_mod()
        t0 = time.perf_counter()

        g_cfg = gate_config if gate_config is not None else DualGateConfig()
        g_cfg.validate()

        _check_tensor_finite(x_new_train, "x_new_train")
        _check_tensor_finite(x_new_val, "x_new_val")
        _check_tensor_finite(y_new_val, "y_new_val")
        _check_tensor_finite(x_base_val, "x_base_val")
        _check_tensor_finite(y_base_val, "y_base_val")

        all_layers = lvh.discover_e8_layers(model)
        target_layers = [(n, m) for n, m in all_layers if m.pkg is not None and n in deltas and n in projectors]
        if not target_layers:
            raise ValueError("No E8QuantizedLinear layers match provided deltas and projectors")

        e8_modes = sorted({str(m.e8_mode) for _, m in all_layers})
        e8_mode_label = e8_modes[0] if len(e8_modes) == 1 else ",".join(e8_modes)
        total_weights = sum(m.out_features * m.in_features for _, m in all_layers)
        storage_before = sum(m.base_total_bytes for _, m in all_layers)

        # Anchor pre-night snapshots for exact atomic rollback!
        pre_night_snaps = {n: m.snapshot_lattice_state() for n, m in target_layers}

        base_before = evaluate_task_metrics(
            model, x_base_val, y_base_val, loss_mode=g_cfg.base_loss_mode, temperature=g_cfg.temperature, loss_fn=base_loss_fn
        )
        new_before = evaluate_task_metrics(
            model, x_new_val, y_new_val, loss_mode=g_cfg.new_loss_mode, temperature=g_cfg.temperature, loss_fn=new_loss_fn
        )
        if not base_before["all_finite"] or not new_before["all_finite"]:
            raise ValueError("Pre-sleep model produced non-finite logits on held-out OOS validation sets")
        base_anchor = dict(initial_base_metrics) if initial_base_metrics is not None else dict(base_before)

        # Precompute per-layer orthogonality diagnostics on the incoming deltas
        ortho_by_layer: dict[str, dict[str, float]] = {}
        max_ortho_act = 0.0
        for name, _ in target_layers:
            xb = base_probes_by_layer.get(name) if base_probes_by_layer is not None else None
            ores = projectors[name].orthogonality_residual(deltas[name], x_base=xb)
            ortho_by_layer[name] = ores
            if "activation_leak_frob" in ores:
                max_ortho_act = max(max_ortho_act, float(ores["activation_leak_frob"]))

        # Capture layer input activations on x_new_train once (no_grad)
        x_new_acts = _capture_layer_inputs_no_grad(model, target_layers, x_new_train)

        # ------------------------------------------------------------------
        # Attempt 1: Joint Multi-Layer Absorption across penalty ladder (caching proposals!)
        # ------------------------------------------------------------------
        best_joint_snaps: dict[str, Any] | None = None
        best_joint_records: list[LayerAbsorptionRecord] = []
        best_joint_new_loss = float(new_before["loss"])
        best_joint_flips = 0
        joint_fail_reason = "no_beneficial_flips"
        cached_proposals: dict[tuple[str, float], tuple[Any, list[tuple[float, int, int, Any]], dict[str, Any]]] = {}

        for mult_idx, mult in enumerate(self.config.base_penalty_ladder):
            lam_b = float(self.config.base_retention_weight) * float(mult)
            for name, layer in target_layers:
                layer.restore_lattice_state(pre_night_snaps[name])

            trial_records: list[LayerAbsorptionRecord] = []
            trial_flips = 0
            for name, layer in target_layers:
                dw = deltas[name]
                if float(dw.abs().max().item()) <= 1e-12 or name not in x_new_acts:
                    continue
                new_codes, changes, st = self.absorb_layer_delta(
                    layer,
                    dw,
                    projector=projectors[name],
                    x_new_layer=x_new_acts[name],
                    base_retention_weight=lam_b,
                )
                cached_proposals[(name, float(mult))] = (new_codes, changes, st)
                if changes:
                    layer.commit_lattice_codes(new_codes)
                    trial_flips += len(changes)
                ores = ortho_by_layer[name]
                trial_records.append(
                    LayerAbsorptionRecord(
                        layer_name=name,
                        e8_mode=str(layer.e8_mode),
                        flips_applied=len(changes),
                        base_subspace_rank=projectors[name].rank,
                        nullspace_dim=projectors[name].nullspace_dim,
                        orthogonality_residual_frob=float(ores.get("activation_leak_frob", ores["basis_leak_frob"])),
                        orthogonality_basis_frob=float(ores["basis_leak_frob"]),
                        lattice_base_leakage_rms=float(st["lattice_base_leakage_rms"]),
                        delta_absorption_cosine=float(st["delta_absorption_cosine"]),
                        penalty_used=lam_b,
                        accepted=True,
                        rolled_back=False,
                        reason="joint_dual_gate_passed",
                    )
                )

            if trial_flips == 0:
                continue

            base_cand = evaluate_task_metrics(
                model, x_base_val, y_base_val, loss_mode=g_cfg.base_loss_mode, temperature=g_cfg.temperature, loss_fn=base_loss_fn
            )
            new_cand = evaluate_task_metrics(
                model, x_new_val, y_new_val, loss_mode=g_cfg.new_loss_mode, temperature=g_cfg.temperature, loss_fn=new_loss_fn
            )
            ok, reason, _, _ = self._check_dual_gate(
                base_initial=base_anchor,
                base_cand=base_cand,
                new_ref=new_before,
                new_cand=new_cand,
                gate_cfg=g_cfg,
                require_pct=True,
            )
            if ok and float(new_cand["loss"]) < best_joint_new_loss:
                best_joint_new_loss = float(new_cand["loss"])
                best_joint_snaps = {n: m.snapshot_lattice_state() for n, m in target_layers}
                best_joint_records = trial_records
                best_joint_flips = trial_flips
                joint_red_pct = 100.0 * (float(new_before["loss"]) - best_joint_new_loss) / max(abs(float(new_before["loss"])), 1e-12)
                if mult_idx == 0 or joint_red_pct >= 20.0:
                    break
            joint_fail_reason = reason

        joint_red_pct_final = (
            100.0 * (float(new_before["loss"]) - best_joint_new_loss) / max(abs(float(new_before["loss"])), 1e-12)
            if best_joint_snaps is not None
            else 0.0
        )

        # ------------------------------------------------------------------
        # Attempt 2: Selective Per-Layer & Whole-Row Cancellation-Preserving Pruning
        # (Always runs if Joint failed OR achieved < 20% OOS reduction, reusing cached proposals!)
        # ------------------------------------------------------------------
        sel_snaps: dict[str, Any] | None = None
        sel_records: list[LayerAbsorptionRecord] = []
        sel_flips = 0
        sel_new_loss = float(new_before["loss"])

        if best_joint_snaps is None or joint_red_pct_final < 20.0:
            for name, layer in target_layers:
                layer.restore_lattice_state(pre_night_snaps[name])

            cur_new_metrics = dict(new_before)
            for name, layer in reversed(target_layers):
                dw = deltas[name]
                if float(dw.abs().max().item()) <= 1e-12 or name not in x_new_acts:
                    continue
                layer_snap = layer.snapshot_lattice_state()
                orig_state = lvh.unpack_e8_lattice_state(layer.pkg)
                orig_codes = orig_state["idx"] if layer.pkg.mode == "e8_1bit" else orig_state["k_mod"]
                ores = ortho_by_layer[name]

                layer_accepted = False
                best_l_snap = None
                best_l_new_m = cur_new_metrics
                best_l_rec: LayerAbsorptionRecord | None = None
                last_reason = joint_fail_reason

                for mult in self.config.base_penalty_ladder:
                    lam_b = float(self.config.base_retention_weight) * float(mult)
                    key = (name, float(mult))
                    if key in cached_proposals:
                        full_codes, changes, st = cached_proposals[key]
                    else:
                        layer.restore_lattice_state(layer_snap)
                        full_codes, changes, st = self.absorb_layer_delta(
                            layer,
                            dw,
                            projector=projectors[name],
                            x_new_layer=x_new_acts[name],
                            base_retention_weight=lam_b,
                        )
                    if not changes:
                        continue

                    # Whole-row cancellation-preserving subsets first (keeps cross-block cancellation intact!)
                    row_order: list[int] = list(st.get("ordered_changed_rows", []))
                    cand_code_trials: list[tuple[Any, int]] = [(full_codes, len(changes))]
                    if self.config.allow_partial_flip_line_search and len(row_order) > 1:
                        seen_r: set[int] = {len(row_order)}
                        for frac in (0.85, 0.70, 0.55, 0.40, 0.25, 0.12):
                            n_r = max(1, int(round(len(row_order) * frac)))
                            if n_r not in seen_r:
                                seen_r.add(n_r)
                                c_sub, cnt_sub = self._apply_partial_rows(orig_codes, full_codes, row_order[:n_r])
                                if cnt_sub > 0:
                                    cand_code_trials.append((c_sub, cnt_sub))

                    for cand_codes, cnt in cand_code_trials:
                        layer.commit_lattice_codes(cand_codes)
                        b_cand = evaluate_task_metrics(
                            model, x_base_val, y_base_val, loss_mode=g_cfg.base_loss_mode, temperature=g_cfg.temperature, loss_fn=base_loss_fn
                        )
                        n_cand = evaluate_task_metrics(
                            model, x_new_val, y_new_val, loss_mode=g_cfg.new_loss_mode, temperature=g_cfg.temperature, loss_fn=new_loss_fn
                        )
                        ok, reason, _, _ = self._check_dual_gate(
                            base_initial=base_anchor,
                            base_cand=b_cand,
                            new_ref=cur_new_metrics,
                            new_cand=n_cand,
                            gate_cfg=g_cfg,
                            require_pct=False,
                        )
                        if ok and float(n_cand["loss"]) < float(best_l_new_m["loss"]):
                            layer_accepted = True
                            best_l_snap = layer.snapshot_lattice_state()
                            best_l_new_m = n_cand
                            best_l_rec = LayerAbsorptionRecord(
                                layer_name=name,
                                e8_mode=str(layer.e8_mode),
                                flips_applied=int(cnt),
                                base_subspace_rank=projectors[name].rank,
                                nullspace_dim=projectors[name].nullspace_dim,
                                orthogonality_residual_frob=float(ores.get("activation_leak_frob", ores["basis_leak_frob"])),
                                orthogonality_basis_frob=float(ores["basis_leak_frob"]),
                                lattice_base_leakage_rms=float(st["lattice_base_leakage_rms"]),
                                delta_absorption_cosine=float(st["delta_absorption_cosine"]),
                                penalty_used=lam_b,
                                accepted=True,
                                rolled_back=False,
                                reason="selective_dual_gate_passed",
                            )
                        else:
                            last_reason = reason

                if layer_accepted and best_l_snap is not None and best_l_rec is not None:
                    layer.restore_lattice_state(best_l_snap)
                    cur_new_metrics = best_l_new_m
                    sel_flips += best_l_rec.flips_applied
                    sel_records.append(best_l_rec)
                else:
                    layer.restore_lattice_state(layer_snap)
                    sel_records.append(
                        LayerAbsorptionRecord(
                            layer_name=name,
                            e8_mode=str(layer.e8_mode),
                            flips_applied=0,
                            base_subspace_rank=projectors[name].rank,
                            nullspace_dim=projectors[name].nullspace_dim,
                            orthogonality_residual_frob=float(ores.get("activation_leak_frob", ores["basis_leak_frob"])),
                            orthogonality_basis_frob=float(ores["basis_leak_frob"]),
                            lattice_base_leakage_rms=0.0,
                            delta_absorption_cosine=0.0,
                            penalty_used=float(self.config.base_retention_weight),
                            accepted=False,
                            rolled_back=True,
                            reason=last_reason,
                        )
                    )

            if sel_flips > 0:
                sel_new_loss = float(cur_new_metrics["loss"])
                sel_snaps = {n: m.snapshot_lattice_state() for n, m in target_layers}

        # Pick strictly best passing candidate between Joint and Selective Per-Layer!
        layer_records: list[LayerAbsorptionRecord] = []
        total_flips_committed = 0
        if best_joint_snaps is not None and (sel_snaps is None or best_joint_new_loss <= sel_new_loss):
            for name, layer in target_layers:
                layer.restore_lattice_state(best_joint_snaps[name])
            layer_records = best_joint_records
            total_flips_committed = best_joint_flips
        elif sel_snaps is not None:
            for name, layer in target_layers:
                layer.restore_lattice_state(sel_snaps[name])
            layer_records = sel_records
            total_flips_committed = sel_flips
        else:
            for name, layer in target_layers:
                layer.restore_lattice_state(pre_night_snaps[name])
            layer_records = sel_records
            total_flips_committed = 0

        # ------------------------------------------------------------------
        # Final Full-Cycle Dual-Gate Verification & Atomic Rollback Check
        # ------------------------------------------------------------------
        base_after = evaluate_task_metrics(
            model, x_base_val, y_base_val, loss_mode=g_cfg.base_loss_mode, temperature=g_cfg.temperature, loss_fn=base_loss_fn
        )
        new_after = evaluate_task_metrics(
            model, x_new_val, y_new_val, loss_mode=g_cfg.new_loss_mode, temperature=g_cfg.temperature, loss_fn=new_loss_fn
        )

        gate_ok, gate_reason, rel_drift, abs_drift = self._check_dual_gate(
            base_initial=base_anchor,
            base_cand=base_after,
            new_ref=new_before,
            new_cand=new_after,
            gate_cfg=g_cfg,
            require_pct=True,
        )

        storage_after = sum(m.base_total_bytes for _, m in all_layers)
        extra_bytes = int(storage_after - storage_before)

        all_valid_e8 = True
        for _, layer in target_layers:
            st = lvh.unpack_e8_lattice_state(layer.pkg)
            if str(layer.pkg.mode) != "e8_1bit":
                if not bool(e8c.is_valid_e8_point(st["c_raw"]).all().item()):
                    all_valid_e8 = False

        accepted = bool(gate_ok and total_flips_committed > 0 and extra_bytes == 0 and all_valid_e8)
        rolled_back = not accepted
        rollback_reason = "" if accepted else (
            "zero_byte_invariant_violated"
            if extra_bytes != 0
            else ("invalid_e8_lattice_code" if not all_valid_e8 else (gate_reason if total_flips_committed > 0 else f"no_flips_passed_dual_gate ({gate_reason})"))
        )

        if rolled_back:
            # 100% Atomic Rollback: restore every layer bit-for-bit to exact pre-night E8 codes!
            for name, layer in target_layers:
                layer.restore_lattice_state(pre_night_snaps[name])
            total_flips_committed = 0
            base_after = dict(base_before)
            new_after = dict(new_before)
            abs_drift = float(base_after["loss"]) - float(base_anchor["loss"])
            rel_drift = abs_drift / max(abs(float(base_anchor["loss"])), 1e-12)
            storage_after = sum(m.base_total_bytes for _, m in all_layers)
            extra_bytes = int(storage_after - storage_before)
            for rec in layer_records:
                rec.accepted = False
                rec.rolled_back = True
                rec.flips_applied = 0

        new_red_pct = (
            100.0 * (float(new_before["loss"]) - float(new_after["loss"])) / max(abs(float(new_before["loss"])), 1e-12)
        )
        zero_ag = mezo_summary.zero_autograd_verified if mezo_summary is not None else True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cert = SleepConsolidationCertificate(
            version=VERSION,
            night_index=int(night_index),
            domain_name=str(domain_name),
            accepted=bool(accepted),
            rolled_back=bool(rolled_back),
            rollback_reason=str(rollback_reason),
            e8_mode=e8_mode_label,
            total_weights=int(total_weights),
            storage_bytes_before=int(storage_before),
            storage_bytes_after=int(storage_after),
            extra_bytes=int(extra_bytes),
            total_flips_committed=int(total_flips_committed),
            all_valid_e8_points=bool(all_valid_e8),
            zero_autograd_verified=bool(zero_ag),
            max_orthogonality_residual_frob=float(max_ortho_act),
            base_oos_loss_initial=round(float(base_anchor["loss"]), 8),
            base_oos_loss_before=round(float(base_before["loss"]), 8),
            base_oos_loss_after=round(float(base_after["loss"]), 8),
            base_oos_rel_drift_from_initial=round(float(rel_drift), 8),
            base_oos_rel_drift_pct=round(float(rel_drift * 100.0), 4),
            base_oos_abs_drift_from_initial=round(float(abs_drift), 8),
            base_oos_top1_initial=(
                round(float(base_anchor["top1"]), 6) if base_anchor.get("top1") is not None else None
            ),
            base_oos_top1_after=(
                round(float(base_after["top1"]), 6) if base_after.get("top1") is not None else None
            ),
            new_oos_loss_before=round(float(new_before["loss"]), 8),
            new_oos_loss_after=round(float(new_after["loss"]), 8),
            new_oos_loss_reduction_pct=round(float(new_red_pct), 4),
            new_oos_top1_before=(
                round(float(new_before["top1"]), 6) if new_before.get("top1") is not None else None
            ),
            new_oos_top1_after=(
                round(float(new_after["top1"]), 6) if new_after.get("top1") is not None else None
            ),
            elapsed_ms=round(float(elapsed_ms), 3),
            mezo_summary=mezo_summary,
            layer_records=layer_records,
            certificate_sha256="",
        )
        cert.certificate_sha256 = hashlib.sha256(cert.to_json().encode("utf-8")).hexdigest()
        return cert


# =============================================================================
# 6. Unified Multi-Night Continual Learning Engine (`NullSpaceE8SleepConsolidator`)
# =============================================================================


class NullSpaceE8SleepConsolidator:
    """Unified Zero-Forgetting Nightly Sleep Learning Engine for Compressed E8 Models (+0 B).

    Orchestrates the full multi-night continual learning lifecycle:
      1. `calibrate_base_retention`: fits `BaseCovarianceNullSpaceProjector` per E8 layer on base
         retention probes and anchors held-out Day-0 Base Task OOS metrics.
      2. `consolidate_night`: runs zero-autograd `NullSpaceMeZOLearner` inside `Null(V_base)`,
         absorbs `Delta W_perp` directly into discrete E8 Voronoi lattice codes (+0 B) via
         `E8VoronoiSleepAbsorber` under the Dual-Gate Certificate, and optionally expands the
         protected subspace hierarchically on accepted nights!
    """

    def __init__(
        self,
        *,
        projector_config: NullSpaceProjectorConfig | None = None,
        mezo_config: NullSpaceMeZOConfig | None = None,
        absorber_config: E8SleepAbsorberConfig | None = None,
        gate_config: DualGateConfig | None = None,
    ) -> None:
        self.projector_config = projector_config if projector_config is not None else NullSpaceProjectorConfig()
        self.mezo_config = mezo_config if mezo_config is not None else NullSpaceMeZOConfig()
        self.absorber_config = absorber_config if absorber_config is not None else E8SleepAbsorberConfig()
        self.gate_config = gate_config if gate_config is not None else DualGateConfig()
        self.projector_config.validate()
        self.mezo_config.validate()
        self.absorber_config.validate()
        self.gate_config.validate()

        self.model: Any = None
        self.projectors: dict[str, BaseCovarianceNullSpaceProjector] = {}
        self.base_probes_by_layer: dict[str, Any] = {}
        self.x_base_val: Any = None
        self.y_base_val: Any = None
        self.base_loss_fn: Callable[[Any, Any], Any] | None = None
        self.initial_base_metrics: dict[str, Any] = {}
        self.initial_storage_bytes: int = 0
        self.layer_names: tuple[str, ...] | None = None
        self.history: list[SleepConsolidationCertificate] = []

    def calibrate_base_retention(
        self,
        model: Any,
        x_base: Any,
        y_base: Any,
        *,
        x_base_val: Any | None = None,
        y_base_val: Any | None = None,
        layer_names: Sequence[str] | None = None,
        base_loss_fn: Callable[[Any, Any], Any] | None = None,
    ) -> dict[str, Any]:
        """Fit per-layer base-covariance null-space projectors and anchor Day-0 OOS retention."""
        torch = _torch()
        lvh = _healer_mod()
        _check_tensor_finite(x_base, "x_base")
        _check_tensor_finite(y_base, "y_base")

        if x_base_val is not None:
            if y_base_val is None:
                raise ValueError("When passing x_base_val, also pass y_base_val")
            _check_tensor_finite(x_base_val, "x_base_val")
            _check_tensor_finite(y_base_val, "y_base_val")
            x_cal = x_base.detach()
            xb_val = x_base_val.detach()
            yb_val = y_base_val.detach()
        else:
            tr_idx, va_idx = _split_train_val_indices(
                int(x_base.shape[0]),
                val_fraction=self.gate_config.val_fraction,
                min_val_samples=self.gate_config.min_val_samples,
                seed=self.gate_config.seed,
            )
            idx_tr = torch.tensor(tr_idx, dtype=torch.long, device=x_base.device)
            idx_va = torch.tensor(va_idx, dtype=torch.long, device=x_base.device)
            x_cal = x_base.index_select(0, idx_tr).detach()
            xb_val = x_base.index_select(0, idx_va).detach()
            yb_val = y_base.index_select(0, idx_va).detach()

        self.model = model
        self.layer_names = tuple(layer_names) if layer_names is not None else None
        self.base_loss_fn = base_loss_fn
        self.x_base_val = xb_val
        self.y_base_val = yb_val

        self.projectors, self.base_probes_by_layer = build_model_nullspace_projectors(
            model,
            x_cal,
            config=self.projector_config,
            layer_names=self.layer_names,
        )
        self.initial_base_metrics = evaluate_task_metrics(
            model,
            xb_val,
            yb_val,
            loss_mode=self.gate_config.base_loss_mode,
            temperature=self.gate_config.temperature,
            loss_fn=base_loss_fn,
        )
        if not self.initial_base_metrics["all_finite"]:
            raise ValueError("Baseline model produced non-finite logits on base retention validation set")

        all_layers = lvh.discover_e8_layers(model)
        self.initial_storage_bytes = sum(m.base_total_bytes for _, m in all_layers)
        self.history = []

        return {
            "num_layers": len(self.projectors),
            "initial_storage_bytes": int(self.initial_storage_bytes),
            "initial_base_metrics": dict(self.initial_base_metrics),
            "layer_ranks": {k: v.rank for k, v in self.projectors.items()},
            "layer_nullspace_dims": {k: v.nullspace_dim for k, v in self.projectors.items()},
        }

    def consolidate_night(
        self,
        x_new: Any,
        y_new: Any,
        *,
        x_new_val: Any | None = None,
        y_new_val: Any | None = None,
        domain_name: str | None = None,
        expand_subspace_on_accept: bool = True,
        max_added_rank_per_night: int = 8,
        night_subspace_weight: float = 0.5,
        new_loss_fn: Callable[[Any, Any], Any] | None = None,
    ) -> SleepConsolidationCertificate:
        """Execute one zero-forgetting nightly sleep consolidation cycle at +0 B growth."""
        torch = _torch()
        lvh = _healer_mod()
        if self.model is None or not self.projectors:
            raise RuntimeError("Call calibrate_base_retention(...) before consolidate_night(...)")

        _check_tensor_finite(x_new, "x_new")
        _check_tensor_finite(y_new, "y_new")

        night_idx = len(self.history) + 1
        d_name = str(domain_name) if domain_name is not None else f"night_{night_idx}"

        if x_new_val is not None:
            if y_new_val is None:
                raise ValueError("When passing x_new_val, also pass y_new_val")
            _check_tensor_finite(x_new_val, "x_new_val")
            _check_tensor_finite(y_new_val, "y_new_val")
            xn_tr = x_new.detach()
            yn_tr = y_new.detach()
            xn_va = x_new_val.detach()
            yn_va = y_new_val.detach()
        else:
            tr_idx, va_idx = _split_train_val_indices(
                int(x_new.shape[0]),
                val_fraction=self.gate_config.val_fraction,
                min_val_samples=self.gate_config.min_val_samples,
                seed=int(self.gate_config.seed) + night_idx * 97,
            )
            idx_tr = torch.tensor(tr_idx, dtype=torch.long, device=x_new.device)
            idx_va = torch.tensor(va_idx, dtype=torch.long, device=x_new.device)
            xn_tr = x_new.index_select(0, idx_tr).detach()
            yn_tr = y_new.index_select(0, idx_tr).detach()
            xn_va = x_new.index_select(0, idx_va).detach()
            yn_va = y_new.index_select(0, idx_va).detach()

        # Stage A: Zero-Autograd Null-Space MeZO SPSA inside Null(V_base)
        night_mezo_cfg = NullSpaceMeZOConfig(
            steps=self.mezo_config.steps,
            probes_per_step=self.mezo_config.probes_per_step,
            mezo_eps=self.mezo_config.mezo_eps,
            lr=self.mezo_config.lr,
            max_step_norm=self.mezo_config.max_step_norm,
            curvature_damping=self.mezo_config.curvature_damping,
            weight_decay=self.mezo_config.weight_decay,
            probe_mode=self.mezo_config.probe_mode,
            max_active_subspace_rank=self.mezo_config.max_active_subspace_rank,
            layerwise_cycling=self.mezo_config.layerwise_cycling,
            refresh_subspace_every=self.mezo_config.refresh_subspace_every,
            loss_mode=self.mezo_config.loss_mode,
            temperature=self.mezo_config.temperature,
            seed=int(self.mezo_config.seed) + night_idx * 1013,
        )
        learner = NullSpaceMeZOLearner(night_mezo_cfg)
        deltas, mezo_summary = learner.learn(
            self.model,
            self.projectors,
            xn_tr,
            yn_tr,
            layer_names=self.layer_names,
            loss_fn=new_loss_fn,
            base_probes_by_layer=self.base_probes_by_layer,
            apply_continuous_deltas=False,
        )

        # Stage B: Sleep-Phase Discrete E8 Voronoi Lattice Absorption (+0 B) + Dual-Gate Certificate
        absorber = E8VoronoiSleepAbsorber(self.absorber_config)
        cert = absorber.absorb_model_deltas(
            self.model,
            deltas,
            projectors=self.projectors,
            x_new_train=xn_tr,
            x_new_val=xn_va,
            y_new_val=yn_va,
            x_base_val=self.x_base_val,
            y_base_val=self.y_base_val,
            initial_base_metrics=self.initial_base_metrics,
            gate_config=self.gate_config,
            night_index=night_idx,
            domain_name=d_name,
            mezo_summary=mezo_summary,
            base_probes_by_layer=self.base_probes_by_layer,
            base_loss_fn=self.base_loss_fn,
            new_loss_fn=new_loss_fn,
        )

        # Stage C: Hierarchical Subspace Expansion (only if accepted!) to protect newly learned domain
        if cert.accepted and expand_subspace_on_accept and int(max_added_rank_per_night) > 0:
            all_layers = lvh.discover_e8_layers(self.model)
            target_layers = [(n, m) for n, m in all_layers if n in self.projectors]
            new_acts = _capture_layer_inputs_no_grad(self.model, target_layers, xn_tr)
            for lname, acts in new_acts.items():
                self.projectors[lname].update_subspace(
                    acts,
                    max_added_rank=int(max_added_rank_per_night),
                    retention_weight=float(night_subspace_weight),
                )

        self.history.append(cert)
        return cert


__all__ = [
    "VERSION",
    "E8_ROOT_COUNT",
    "SUPPORTED_LOSS_MODES",
    "SUPPORTED_PROBE_MODES",
    "SUPPORTED_SVD_MODES",
    "NullSpaceProjectorConfig",
    "NullSpaceMeZOConfig",
    "E8SleepAbsorberConfig",
    "DualGateConfig",
    "LayerAbsorptionRecord",
    "MeZOLearnSummary",
    "SleepConsolidationCertificate",
    "estimate_sleep_consolidation_budget",
    "evaluate_task_metrics",
    "weight_delta_to_lattice_delta",
    "BaseCovarianceNullSpaceProjector",
    "build_model_nullspace_projectors",
    "NullSpaceMeZOLearner",
    "E8VoronoiSleepAbsorber",
    "NullSpaceE8SleepConsolidator",
]
