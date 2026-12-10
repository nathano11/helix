"""Wave 29B: Breaking the Sub-2-Bit Post-Quantization Intelligence Wall via Discrete E8 Voronoi
Coordinate Flipping + Natural-Gradient / Zeroth-Order KL Self-Healing.

Static per-layer quantization minimizes ``||(W - W_hat) X||_F^2``, NOT end-to-end KL divergence
``D_KL(P_BF16 || P_E8)``. This module bridges that gap with a strict 3-stage post-quantization
learner:

  1. **Stage 1 — Discrete E8 Voronoi Lattice Flipping (`DiscreteE8VoronoiFlipper`)**:
       - Given end-to-end KL gradients ``g_W = grad_{W_hat} D_KL(P_teacher || P_student)``
         (computed via exact backprop OR zero-autograd MeZO SPSA!), pulls gradients back through
         the exact linear adjoint of FWHT / SO(8) / col-scale into 8-D E8 lattice coordinates.
       - Evaluates the exact first + second-order Gauss-Newton loss reduction ``Delta L(q -> q')``
         for flipping each 8-D block to its nearest **240 root neighbors** in the E8 root system
         ``Phi(E8)`` (``q' = q + s_r * r_i``, ``||r_i||^2 = 2``), masking out any Voronoi boundary
         wrap-around so every flipped code round-trips bit-exacly inside ``E8 / (M * E8)``.
       - Uses column-block coordinate sweeps with live output-residual ``Delta y`` tracking to
         eliminate cross-block overshoot, moving the discrete E8 lattice codes themselves at
         **0 extra storage bytes**.

  2. **Stage 2 — Memory-Zero MeZO / SPSA + K-FAC Spectral Affine Healing (`NaturalGradientE8Healer`)**:
       - Learns compact step-0-identity per-row/per-channel spectral affine corrections
         ``(gamma_out, gamma_in, beta_out)`` plus rank-``r`` (default ``r = 4``) residual factors
         ``U V`` on top of frozen E8 / NVFP4 weights.
       - Supports **Kronecker-Factored Fisher Natural Gradient (`kfac`)** with exact softmax-Hessian
         square-root Generalized Gauss-Newton output factors ``S_l`` and input covariances ``A_l``,
         OR **Zeroth-Order MeZO SPSA (`mezo`)** running strictly inside ``torch.no_grad()`` with
         ``O(1)`` seed-replay perturbation memory and guaranteed per-step monotonic KL descent.

  3. **Stage 3 — Out-of-Sample Generalization & Monotonic Rollback Gate (`KLHealingCertificate`)**:
       - Deterministically splits calibration data into disjoint Train and Held-Out Validation
         partitions (fail-closed on NaN/Inf or undersized batches).
       - Enforces strict OOS KL reduction + OOS top-1 agreement non-regression + OOS logit cosine
         non-regression on every layer/stage update, atomically rolling back any step that overfits
         or degrades held-out metrics.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import time
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

VERSION = "wave29b-lattice-voronoi-kl-healer-v1"
E8_ROOT_COUNT = 240
SUPPORTED_E8_MODES: tuple[str, ...] = ("e8_2bit", "e8_1p6bit", "e8_1bit")
SUPPORTED_GRAD_MODES: tuple[str, ...] = ("exact", "mezo")
SUPPORTED_STAGE2_OPTIMIZERS: tuple[str, ...] = ("kfac", "mezo")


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


def _require_finite_float(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _safe_float(val: float, default: float = 0.0) -> float:
    fv = float(val)
    return fv if math.isfinite(fv) else float(default)


# =============================================================================
# 1. Pure-Python Configurations, Footprint Estimator & Certificate Schema
# =============================================================================


@dataclass
class VoronoiFlipConfig:
    """Configuration for Stage 1 (`DiscreteE8VoronoiFlipper`)."""

    grad_mode: str = "exact"  # "exact" | "mezo"
    num_rounds: int = 2
    curvature_scale: float = 1.35
    hessian_damping: float = 0.02
    ggn_probes: int = 4
    mezo_probes: int = 48
    mezo_eps: float = 1e-3
    mezo_subspace_rank: int = 16
    min_delta_kl: float = 1e-7
    max_flips_per_layer_round: int = 0  # 0 = unlimited (all strictly beneficial flips)
    topk_verify: int = 32
    temperature: float = 1.0
    seed: int = 2901

    def validate(self) -> None:
        if self.grad_mode not in SUPPORTED_GRAD_MODES:
            raise ValueError(f"Unsupported grad_mode {self.grad_mode!r}; expected one of {SUPPORTED_GRAD_MODES}")
        if int(self.num_rounds) < 0:
            raise ValueError(f"num_rounds must be >= 0, got {self.num_rounds}")
        _require_finite_float(self.curvature_scale, "curvature_scale")
        if float(self.curvature_scale) <= 0.0:
            raise ValueError(f"curvature_scale must be > 0, got {self.curvature_scale}")
        _require_finite_float(self.hessian_damping, "hessian_damping")
        if float(self.hessian_damping) < 0.0:
            raise ValueError(f"hessian_damping must be >= 0, got {self.hessian_damping}")
        if int(self.ggn_probes) < 1:
            raise ValueError(f"ggn_probes must be >= 1, got {self.ggn_probes}")
        if int(self.mezo_probes) < 1:
            raise ValueError(f"mezo_probes must be >= 1, got {self.mezo_probes}")
        if float(self.mezo_eps) <= 0.0 or not math.isfinite(float(self.mezo_eps)):
            raise ValueError(f"mezo_eps must be finite and > 0, got {self.mezo_eps}")
        if float(self.temperature) <= 0.0 or not math.isfinite(float(self.temperature)):
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        if int(self.topk_verify) < 1 or int(self.topk_verify) > E8_ROOT_COUNT:
            raise ValueError(f"topk_verify must be in [1, {E8_ROOT_COUNT}], got {self.topk_verify}")


@dataclass
class NaturalGradientHealConfig:
    """Configuration for Stage 2 (`NaturalGradientE8Healer`)."""

    optimizer: str = "kfac"  # "kfac" | "mezo"
    rank: int = 4
    enable_row_scale: bool = True
    enable_col_scale: bool = True
    enable_bias_corr: bool = True
    steps: int = 30
    lr: float = 0.40
    kfac_damping: float = 0.02
    kfac_ema: float = 0.85
    kfac_inv_every: int = 5
    kfac_ggn_probes: int = 4
    trust_region_kl: float = 0.10
    logit_mse_weight: float = 0.02
    mezo_eps: float = 2e-3
    mezo_probes_per_step: int = 8
    mezo_max_step: float = 0.25
    mezo_layerwise: bool = True
    weight_decay: float = 1e-2
    eval_every: int = 2
    temperature: float = 1.0
    seed: int = 2902

    def validate(self) -> None:
        if self.optimizer not in SUPPORTED_STAGE2_OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer {self.optimizer!r}; expected one of {SUPPORTED_STAGE2_OPTIMIZERS}"
            )
        if int(self.rank) < 0:
            raise ValueError(f"rank must be >= 0, got {self.rank}")
        if int(self.steps) < 0:
            raise ValueError(f"steps must be >= 0, got {self.steps}")
        _require_finite_float(self.lr, "lr")
        if float(self.lr) <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        _require_finite_float(self.kfac_damping, "kfac_damping")
        if float(self.kfac_damping) <= 0.0:
            raise ValueError(f"kfac_damping must be > 0, got {self.kfac_damping}")
        if not (0.0 <= float(self.kfac_ema) < 1.0):
            raise ValueError(f"kfac_ema must be in [0, 1), got {self.kfac_ema}")
        if int(self.kfac_inv_every) < 1:
            raise ValueError(f"kfac_inv_every must be >= 1, got {self.kfac_inv_every}")
        if int(self.kfac_ggn_probes) < 1:
            raise ValueError(f"kfac_ggn_probes must be >= 1, got {self.kfac_ggn_probes}")
        if float(self.mezo_eps) <= 0.0 or not math.isfinite(float(self.mezo_eps)):
            raise ValueError(f"mezo_eps must be finite and > 0, got {self.mezo_eps}")
        if int(self.mezo_probes_per_step) < 1:
            raise ValueError(f"mezo_probes_per_step must be >= 1, got {self.mezo_probes_per_step}")
        _require_finite_float(self.logit_mse_weight, "logit_mse_weight")
        if float(self.logit_mse_weight) < 0.0:
            raise ValueError(f"logit_mse_weight must be >= 0, got {self.logit_mse_weight}")
        if float(self.temperature) <= 0.0 or not math.isfinite(float(self.temperature)):
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")


@dataclass
class OOSGateConfig:
    """Configuration for Stage 3 (`OOSValidationGate` / `KLHealingCertificate`)."""

    val_fraction: float = 0.25
    min_val_samples: int = 4
    min_kl_improvement: float = 1e-7
    max_top1_drop: float = 0.0
    max_cosine_drop: float = 0.0
    required_kl_reduction_pct: float = 0.0
    temperature: float = 1.0
    seed: int = 2903

    def validate(self) -> None:
        vf = _require_finite_float(self.val_fraction, "val_fraction")
        if not (0.0 < vf < 0.85):
            raise ValueError(f"val_fraction must be in (0, 0.85), got {vf}")
        if int(self.min_val_samples) < 2:
            raise ValueError(f"min_val_samples must be >= 2, got {self.min_val_samples}")
        _require_finite_float(self.min_kl_improvement, "min_kl_improvement")
        _require_finite_float(self.max_top1_drop, "max_top1_drop")
        _require_finite_float(self.max_cosine_drop, "max_cosine_drop")
        _require_finite_float(self.required_kl_reduction_pct, "required_kl_reduction_pct")
        if float(self.temperature) <= 0.0 or not math.isfinite(float(self.temperature)):
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")


@dataclass
class LayerGateDecision:
    """Audit record for one OOS-gated layer or stage candidate update."""

    stage: str
    layer_name: str
    round_idx: int
    accepted: bool
    rolled_back: bool
    reason: str
    flips_applied: int
    val_kl_before: float
    val_kl_after: float
    val_top1_before: float
    val_top1_after: float
    val_cosine_before: float
    val_cosine_after: float


@dataclass
class Stage1FlipSummary:
    """Quantitative summary for Stage 1 (Zero-Byte Discrete E8 Voronoi Lattice Flipping)."""

    grad_mode: str
    rounds_run: int
    total_flips: int
    extra_bytes: int
    layers_accepted: int
    layers_rolled_back: int
    train_kl_before: float
    train_kl_after: float
    val_kl_before: float
    val_kl_after: float
    val_kl_reduction_pct: float
    val_top1_before: float
    val_top1_after: float
    val_cosine_before: float
    val_cosine_after: float
    all_valid_e8_points: bool
    zero_autograd_verified: bool


@dataclass
class Stage2HealSummary:
    """Quantitative summary for Stage 2 (K-FAC / MeZO Spectral Affine + Rank-r Healing)."""

    optimizer: str
    rank: int
    steps_run: int
    adapter_bytes: int
    adapter_overhead_bpw: float
    zero_autograd_verified: bool
    monotonic_train_kl: bool
    train_kl_before: float
    train_kl_after: float
    train_kl_history: list[float] = field(default_factory=list)
    val_kl_before: float = 0.0
    val_kl_after: float = 0.0
    val_kl_reduction_pct: float = 0.0
    val_top1_before: float = 0.0
    val_top1_after: float = 0.0
    val_cosine_before: float = 0.0
    val_cosine_after: float = 0.0
    accepted: bool = False
    rolled_back: bool = False


@dataclass
class KLHealingCertificate:
    """Stage 3 auditable generalization certificate for Wave 29B post-quantization healing."""

    version: str
    passed: bool
    e8_mode: str
    stage1_grad_mode: str
    stage2_optimizer: str
    n_train_samples: int
    n_val_samples: int
    total_weights: int
    base_compressed_bytes: int
    stage1_extra_bytes: int
    stage2_adapter_bytes: int
    stage2_overhead_bpw: float
    baseline_val_kl: float
    baseline_val_top1_agreement: float
    baseline_val_logit_cosine: float
    stage1_val_kl: float
    stage1_val_top1_agreement: float
    stage1_val_logit_cosine: float
    stage1_kl_reduction_pct: float
    stage1_total_flips: int
    final_val_kl: float
    final_val_top1_agreement: float
    final_val_logit_cosine: float
    total_kl_reduction_pct: float
    top1_agreement_gain: float
    cosine_gain: float
    accepted_steps: int
    rolled_back_steps: int
    monotonic_oos_verified: bool
    zero_autograd_stage1_verified: bool
    zero_autograd_stage2_verified: bool
    all_valid_e8_points: bool
    elapsed_ms: float
    stage1_summary: Stage1FlipSummary | None = None
    stage2_summary: Stage2HealSummary | None = None
    layer_decisions: list[LayerGateDecision] = field(default_factory=list)
    rollback_reasons: list[str] = field(default_factory=list)
    certificate_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


def estimate_healing_overhead(
    layer_shapes: Sequence[tuple[int, int]],
    *,
    rank: int = 4,
    enable_row_scale: bool = True,
    enable_col_scale: bool = True,
    enable_bias_corr: bool = True,
    adapter_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Pure-Python exact byte & bits-per-weight footprint estimator (zero `torch` import!).

    Confirms Stage 1 discrete E8 Voronoi flipping adds strictly `0` extra bytes, and computes
    exact FP16/BF16 adapter bytes and effective b/w overhead for Stage 2 across any model scale.
    """
    if not layer_shapes:
        raise ValueError("layer_shapes must be non-empty")
    r_val = int(rank)
    if r_val < 0:
        raise ValueError(f"rank must be >= 0, got {r_val}")
    elem_b = int(adapter_dtype_bytes)
    if elem_b <= 0:
        raise ValueError(f"adapter_dtype_bytes must be > 0, got {elem_b}")

    total_weights = 0
    stage2_bytes = 0
    for m_out, n_in in layer_shapes:
        m_i, n_i = int(m_out), int(n_in)
        if m_i <= 0 or n_i <= 0:
            raise ValueError(f"Layer dims must be positive, got ({m_i}, {n_i})")
        total_weights += m_i * n_i
        params = 0
        if enable_row_scale:
            params += m_i
        if enable_col_scale:
            params += n_i
        if enable_bias_corr:
            params += m_i
        if r_val > 0:
            r_eff = min(r_val, min(m_i, n_i))
            params += r_eff * (m_i + n_i)
        stage2_bytes += params * elem_b

    bpw = (8.0 * float(stage2_bytes)) / float(max(1, total_weights))
    return {
        "version": VERSION,
        "num_layers": len(layer_shapes),
        "total_weights": total_weights,
        "stage1_extra_bytes": 0,
        "stage1_overhead_bpw": 0.0,
        "stage2_adapter_bytes": stage2_bytes,
        "stage2_overhead_bpw": round(bpw, 6),
        "mezo_activation_memory_bytes": 0,
        "mezo_optimizer_state_bytes": 0,
    }


def split_train_val_indices(
    n_samples: int,
    *,
    val_fraction: float = 0.25,
    min_val_samples: int = 4,
    seed: int = 2903,
) -> tuple[list[int], list[int]]:
    """Deterministic disjoint Train / Held-Out Validation split (pure Python, zero `torch`)."""
    n = int(n_samples)
    if n < 2 * int(min_val_samples):
        raise ValueError(
            f"Need at least {2 * int(min_val_samples)} calibration samples for train/val split, got {n}"
        )
    vf = _require_finite_float(val_fraction, "val_fraction")
    if not (0.0 < vf < 0.85):
        raise ValueError(f"val_fraction must be in (0, 0.85), got {vf}")

    n_val = max(int(min_val_samples), int(round(n * vf)))
    n_val = min(n_val, n - int(min_val_samples))
    if n_val < int(min_val_samples) or (n - n_val) < int(min_val_samples):
        raise ValueError(f"Unable to form valid train/val split from n={n}, val_fraction={vf}")

    # Deterministic Fisher-Yates permutation using splitmix64 PRNG (zero external deps)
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

    val_idx = sorted(idx[:n_val])
    train_idx = sorted(idx[n_val:])
    return train_idx, val_idx


# =============================================================================
# 2. Exact E8 240-Root System & Lattice-Coordinate Adjoint Geometry
# =============================================================================

_E8_240_ROOTS_CPU: Any = None
_E8_240_GEN_OFFSETS_CPU: Any = None


def build_e8_240_roots(device: Any = "cpu", dtype: Any = None) -> Any:
    """Build the exact 240 minimal root vectors ``Phi(E8)`` (``||r||_2^2 == 2``).

    - 112 Type-A integer roots: permutations of ``(+-1, +-1, 0^6)`` in ``D8``.
    - 128 Type-B half-integer roots: ``(+-1/2)^8`` with an even number of minus signs in ``D8 + 1/2``.
    """
    global _E8_240_ROOTS_CPU
    torch = _torch()
    if dtype is None:
        dtype = torch.float32
    if _E8_240_ROOTS_CPU is None:
        vecs: list[list[float]] = []
        for i in range(8):
            for j in range(i + 1, 8):
                for si in (-1.0, 1.0):
                    for sj in (-1.0, 1.0):
                        v = [0.0] * 8
                        v[i] = si
                        v[j] = sj
                        vecs.append(v)
        for mask in range(256):
            if bin(mask).count("1") % 2 == 0:
                vecs.append([-0.5 if ((mask >> b) & 1) else 0.5 for b in range(8)])
        assert len(vecs) == E8_ROOT_COUNT
        _E8_240_ROOTS_CPU = torch.tensor(vecs, dtype=torch.float64)
    return _E8_240_ROOTS_CPU.to(device=device, dtype=dtype)


def e8_root_generator_offsets(device: Any = "cpu") -> Any:
    """Precompute exact integer E8 generator offsets ``Delta k_i = round(r_i @ G^{-1}) in Z^8``."""
    global _E8_240_GEN_OFFSETS_CPU
    torch = _torch()
    e8c = _e8_mod()
    if _E8_240_GEN_OFFSETS_CPU is None:
        roots64 = build_e8_240_roots(device="cpu", dtype=torch.float64)
        _, g_inv = e8c._e8_generator_matrices(torch.device("cpu"), dtype=torch.float64)
        dk_f = roots64 @ g_inv
        dk_i = torch.round(dk_f).to(torch.int64)
        if float((dk_f - dk_i.to(torch.float64)).abs().max().item()) > 1e-9:
            raise RuntimeError("E8 root generator offset failed exact integrality check")
        _E8_240_GEN_OFFSETS_CPU = dk_i
    return _E8_240_GEN_OFFSETS_CPU.to(device=device)


def verify_e8_voronoi_roundtrip(c_raw: Any, modulus: int) -> Any:
    """Exact Voronoi cell membership mask: ``Phi_E8((c_raw + eps) / M) == 0``.

    For any ``c_raw in E8``, this condition is necessary and sufficient for its modular coset
    code ``k_mod = (c_raw @ G^{-1}) mod M`` to decode bit-exacly back to ``c_raw`` with zero
    Voronoi wrap-around.
    """
    torch = _torch()
    e8c = _e8_mod()
    c64 = c_raw.to(torch.float64)
    eps = torch.tensor(e8c._VORONOI_TIE_EPS, dtype=torch.float64, device=c64.device)
    q_cell = e8c.quantize_e8((c64 + eps) / float(modulus), backend="pytorch")
    return q_cell.abs().amax(dim=-1) < 1e-9


def unpack_e8_lattice_state(pkg: Any) -> dict[str, Any]:
    """Unpack discrete E8 lattice coordinates ``c_raw`` and integer codes from a `PackedE8Weight`."""
    torch = _torch()
    e8c = _e8_mod()
    if pkg.block_nz_mask_u8 is not None or pkg.dual_pkg is not None:
        raise ValueError("DiscreteE8VoronoiFlipper requires dense single-stage PackedE8Weight (no zero-tile/dual_pkg)")
    if float(pkg.cubic_gamma) != 0.0:
        raise ValueError("DiscreteE8VoronoiFlipper requires linear E8 Voronoi codes (cubic_gamma == 0.0)")

    m_rows = int(pkg.orig_shape[0])
    b_per_row = int(pkg.padded_in_features) // 8
    dev = pkg.packed_codes.device
    mode = str(pkg.mode)

    if mode == "e8_2bit":
        modulus = 4
        k_mod = e8c._unpack_u16_to_u2_8(pkg.packed_codes).view(m_rows, b_per_row, 8)
        eps = torch.tensor(e8c._VORONOI_TIE_EPS, dtype=torch.float64, device=dev)
        z = e8c._sparse_k_times_g(k_mod.reshape(-1, 8), dtype=torch.float64)
        c_raw = (z - float(modulus) * e8c.quantize_e8((z + eps) / float(modulus), backend="pytorch")).view(
            m_rows, b_per_row, 8
        )
        return {"mode": mode, "modulus": modulus, "k_mod": k_mod, "c_raw": c_raw}
    if mode == "e8_1p6bit":
        modulus = 3
        k_mod = e8c._unpack_trits_base3_u8(pkg.packed_codes, int(pkg.packed_trit_count)).view(m_rows, b_per_row, 8)
        eps = torch.tensor(e8c._VORONOI_TIE_EPS, dtype=torch.float64, device=dev)
        z = e8c._sparse_k_times_g(k_mod.reshape(-1, 8), dtype=torch.float64)
        c_raw = (z - float(modulus) * e8c.quantize_e8((z + eps) / float(modulus), backend="pytorch")).view(
            m_rows, b_per_row, 8
        )
        return {"mode": mode, "modulus": modulus, "k_mod": k_mod, "c_raw": c_raw}
    if mode == "e8_1bit":
        idx = pkg.packed_codes.to(torch.long).view(m_rows, b_per_row)
        cb = e8c.build_e8_shell_256_codebook(device=dev, dtype=torch.float64, shell_radii=pkg.shell_radii, cubic_gamma=0.0)
        c_raw = cb[idx]
        return {"mode": mode, "modulus": 0, "idx": idx, "codebook": cb, "c_raw": c_raw}
    raise ValueError(f"Unsupported PackedE8Weight mode {mode!r}")


def repack_e8_lattice_codes(pkg: Any, codes: Any) -> Any:
    """Bit-exact repack of updated discrete E8 codes into `pkg.packed_codes` (0 extra bytes!)."""
    torch = _torch()
    e8c = _e8_mod()
    mode = str(pkg.mode)
    orig_bytes = int(pkg.total_bytes)

    if mode == "e8_2bit":
        packed = e8c._pack_u2_8_to_u16(codes.reshape(-1, 8)).contiguous()
        trit_count = 0
    elif mode == "e8_1p6bit":
        packed, trit_count = e8c._pack_trits_base3_u8(codes.reshape(-1))
        packed = packed.contiguous()
    elif mode == "e8_1bit":
        packed = codes.reshape(-1).to(torch.uint8).contiguous()
        trit_count = 0
    else:
        raise ValueError(f"Unsupported PackedE8Weight mode {mode!r}")

    pkg.packed_codes = packed
    pkg.packed_trit_count = int(trit_count)
    if int(pkg.total_bytes) != orig_bytes:
        raise RuntimeError(
            f"Zero-byte invariant violated during repack: before={orig_bytes}, after={pkg.total_bytes}"
        )
    return pkg


def _transform_to_lattice_space(mat_2d: Any, pkg: Any, *, apply_row_scales: bool) -> Any:
    """Exact forward/adjoint map from `(R, N)` weight/activation space into `(R, B, 8)` E8 lattice blocks.

    Because `dequantize` applies:
      `c_block -> (* s_r) -> (@ Q^T or spin8_inv) -> FWHT_inv -> slice[:, :N] -> (/ col_scales)`
    its exact linear adjoint (for gradients `G_W`) AND exact input activation transform (for `X`)
    both perform:
      `(/ col_scales) -> zero-pad to N_pad -> FWHT_fwd -> (@ Q or spin8_fwd)`
    followed by `(* s_r)` for weight gradients only.
    """
    torch = _torch()
    F = _F()
    e8c = _e8_mod()

    dev = pkg.packed_codes.device
    m_rows, n_cols = int(pkg.orig_shape[0]), int(pkg.orig_shape[1])
    n_pad = int(pkg.padded_in_features)
    b_per_row = n_pad // 8

    x = mat_2d.detach().to(device=dev, dtype=torch.float32)
    if x.shape[-1] != n_cols:
        raise ValueError(f"Expected trailing dim {n_cols}, got {tuple(x.shape)}")
    r_rows = int(x.shape[0])

    if pkg.col_scales_fp16 is not None:
        col_s = pkg.col_scales_fp16.to(device=dev, dtype=torch.float32).unsqueeze(0).clamp_min(1e-6)
        x = x / col_s
    if n_pad > n_cols:
        x = F.pad(x, (0, n_pad - n_cols), value=0.0)
    if pkg.use_hadamard:
        signs = e8c._fwht_sign_vector(n_pad, seed=int(pkg.hadamard_seed), device=dev)
        x = e8c._blocked_fwht(x, block_h=int(pkg.fwht_block_size), signs=signs, inverse=False)

    blocks = x.reshape(r_rows, b_per_row, 8)

    if pkg.spin8_u_left_fp8 is not None:
        if not apply_row_scales:
            raise ValueError("Per-row-group Spin(8) rotors cannot share activation blocks across rows")
        ul_f = e8c.dequantize_unit_octonion_fp8(pkg.spin8_u_left_fp8, device=dev)
        ur_f = (
            e8c.dequantize_unit_octonion_fp8(pkg.spin8_u_right_fp8, device=dev)
            if pkg.spin8_u_right_fp8 is not None
            else None
        )
        rg = max(1, int(pkg.spin8_row_group_size))
        row_gid = torch.arange(m_rows, device=dev) // rg
        blocks = e8c.octonion_sandwich(
            ul_f[row_gid].unsqueeze(1),
            blocks,
            ur_f[row_gid].unsqueeze(1) if ur_f is not None else None,
        )
    elif pkg.so8_rot_q is not None:
        q_rot = pkg.so8_rot_q.to(device=dev, dtype=torch.float32)
        blocks = blocks @ q_rot

    if apply_row_scales:
        if r_rows != m_rows:
            raise ValueError(f"Gradient row count {r_rows} does not match weight rows {m_rows}")
        row_s = pkg.row_scales.to(device=dev, dtype=torch.float32).view(m_rows, 1, 1)
        blocks = blocks * row_s

    return blocks.contiguous()


def weight_grad_to_lattice_grad(grad_w: Any, pkg: Any) -> Any:
    """Exact adjoint pullback: ``g_{r,b} = grad_{c_{r,b}} L`` for every 8-D E8 block `(M, B, 8)`."""
    return _transform_to_lattice_space(grad_w, pkg, apply_row_scales=True)


def activations_to_lattice_blocks(x: Any, pkg: Any) -> Any:
    """Transform flattened layer inputs `(T, N)` into exact `(T, B, 8)` E8 lattice-space blocks."""
    x_2d = x.reshape(-1, int(pkg.orig_shape[1]))
    return _transform_to_lattice_space(x_2d, pkg, apply_row_scales=False)


# =============================================================================
# 3. KL Divergence & Evaluation Metrics
# =============================================================================


def kl_divergence_logits(
    teacher_logits: Any,
    student_logits: Any,
    *,
    temperature: float = 1.0,
) -> Any:
    """Exact forward KL divergence ``T^2 * KL(softmax(z_T / T) || softmax(z_S / T))``."""
    F = _F()
    t_val = max(1e-3, float(temperature))
    zt = teacher_logits.float() / t_val
    zs = student_logits.float() / t_val
    p_t = F.softmax(zt, dim=-1)
    log_p_t = F.log_softmax(zt, dim=-1)
    log_p_s = F.log_softmax(zs, dim=-1)
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
    return kl * (t_val * t_val)


def flat_cosine_similarity(a: Any, b: Any) -> float:
    """Exact float64 cosine similarity between two tensors."""
    torch = _torch()
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    if not (bool(torch.isfinite(af).all().item()) and bool(torch.isfinite(bf).all().item())):
        return float("nan")
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, float((torch.dot(af, bf) / (na * nb)).item())))


def evaluate_kl_metrics(
    student: Any,
    inputs: Any,
    teacher_logits: Any,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate forward KL, top-1 argmax agreement, logit cosine, and finiteness under `no_grad`."""
    torch = _torch()
    with torch.no_grad():
        s_logits = student(inputs)
        finite = bool(torch.isfinite(s_logits).all().item()) and bool(torch.isfinite(teacher_logits).all().item())
        if not finite:
            return {
                "kl": float("inf"),
                "top1_agreement": 0.0,
                "logit_cosine": 0.0,
                "all_finite": False,
            }
        kl_val = float(kl_divergence_logits(teacher_logits, s_logits, temperature=temperature).item())
        t_pred = teacher_logits.argmax(dim=-1)
        s_pred = s_logits.argmax(dim=-1)
        top1 = float((t_pred == s_pred).float().mean().item())
        cos = flat_cosine_similarity(teacher_logits, s_logits)
        return {
            "kl": kl_val if math.isfinite(kl_val) else float("inf"),
            "top1_agreement": top1,
            "logit_cosine": cos if math.isfinite(cos) else 0.0,
            "all_finite": bool(math.isfinite(kl_val) and math.isfinite(cos)),
        }


# =============================================================================
# 4. Lazy PEP 562 `E8QuantizedLinear` Module & Model Quantization Helper
# =============================================================================

_E8_QUANT_LINEAR_CLS: type | None = None


def _build_e8_quantized_linear_cls() -> type:
    global _E8_QUANT_LINEAR_CLS
    if _E8_QUANT_LINEAR_CLS is not None:
        return _E8_QUANT_LINEAR_CLS

    torch = _torch()
    nn = _nn()
    F = _F()
    e8c = _e8_mod()

    class E8QuantizedLinear(nn.Module):
        """Drop-in quantized E8/NVFP4 linear layer supporting Stage 1 discrete Voronoi flipping
        (0 extra bytes) and Stage 2 spectral affine + rank-`r` residual healing."""

        def __init__(
            self,
            *,
            pkg: Any | None = None,
            base_weight: Any | None = None,
            bias: Any | None = None,
            base_total_bytes: int | None = None,
        ) -> None:
            super().__init__()
            if pkg is None and base_weight is None:
                raise ValueError("Provide either pkg (PackedE8Weight) or base_weight tensor")

            self.pkg = pkg
            if pkg is not None:
                w_deq = e8c.ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch").detach().to(torch.float32)
                self.out_features, self.in_features = int(pkg.orig_shape[0]), int(pkg.orig_shape[1])
                self._base_bytes_fallback = int(pkg.total_bytes)
                self.e8_mode = str(pkg.mode)
            else:
                assert base_weight is not None
                if base_weight.ndim != 2:
                    raise ValueError(f"Expected 2D base_weight, got {tuple(base_weight.shape)}")
                w_deq = base_weight.detach().to(torch.float32).contiguous()
                self.out_features, self.in_features = int(w_deq.shape[0]), int(w_deq.shape[1])
                self._base_bytes_fallback = (
                    int(base_total_bytes)
                    if base_total_bytes is not None
                    else int((w_deq.numel() + 1) // 2)  # nominal NVFP4 4-bit payload
                )
                self.e8_mode = "frozen_quant"

            dev = w_deq.device
            self.register_buffer("weight_deq", w_deq.contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(device=dev, dtype=torch.float32).clone())
            else:
                self.bias = None

            # Stage 2 spectral affine + rank-r residual adapter (disabled until Stage 2)
            self.adapter_enabled: bool = False
            self.adapter_rank: int = 0
            self.enable_row_scale: bool = False
            self.enable_col_scale: bool = False
            self.enable_bias_corr: bool = False
            self.delta_out: Any = None
            self.delta_in: Any = None
            self.bias_corr: Any = None
            self.u_factor: Any = None
            self.v_factor: Any = None

            # Runtime hooks / temporary weight override for Stage 1 exact or MeZO probes
            self._weight_override: Any = None

        @property
        def base_total_bytes(self) -> int:
            if self.pkg is not None:
                return int(self.pkg.total_bytes)
            return int(self._base_bytes_fallback)

        def refresh_dequantized_weight(self) -> None:
            if self.pkg is not None:
                w_new = e8c.ActivationWeightedE8Compressor.dequantize(self.pkg, backend="pytorch")
                self.weight_deq.copy_(w_new.to(device=self.weight_deq.device, dtype=torch.float32))

        def snapshot_lattice_state(self) -> dict[str, Any]:
            if self.pkg is not None:
                return {
                    "packed_codes": self.pkg.packed_codes.detach().clone(),
                    "packed_trit_count": int(self.pkg.packed_trit_count),
                    "row_scales": self.pkg.row_scales.detach().clone(),
                    "weight_deq": self.weight_deq.detach().clone(),
                }
            return {"weight_deq": self.weight_deq.detach().clone()}

        def restore_lattice_state(self, snap: dict[str, Any]) -> None:
            if self.pkg is not None and "packed_codes" in snap:
                self.pkg.packed_codes = snap["packed_codes"].detach().clone()
                self.pkg.packed_trit_count = int(snap["packed_trit_count"])
                self.pkg.row_scales = snap["row_scales"].detach().clone()
            self.weight_deq.copy_(snap["weight_deq"])

        def commit_lattice_codes(self, new_codes: Any) -> None:
            if self.pkg is None:
                raise RuntimeError("Cannot commit discrete E8 codes on a layer without PackedE8Weight")
            repack_e8_lattice_codes(self.pkg, new_codes)
            self.refresh_dequantized_weight()

        def enable_adapter(
            self,
            *,
            rank: int = 4,
            enable_row_scale: bool = True,
            enable_col_scale: bool = True,
            enable_bias_corr: bool = True,
            calibration_inputs: Any | None = None,
            seed: int = 2902,
        ) -> None:
            """Attach step-0-identity spectral affine + rank-`r` residual parameters."""
            dev = self.weight_deq.device
            r_eff = max(0, min(int(rank), min(self.out_features, self.in_features)))
            self.adapter_enabled = True
            self.adapter_rank = r_eff
            self.enable_row_scale = bool(enable_row_scale)
            self.enable_col_scale = bool(enable_col_scale)
            self.enable_bias_corr = bool(enable_bias_corr)

            self.delta_out = (
                nn.Parameter(torch.zeros((self.out_features,), device=dev, dtype=torch.float32))
                if self.enable_row_scale
                else None
            )
            self.delta_in = (
                nn.Parameter(torch.zeros((self.in_features,), device=dev, dtype=torch.float32))
                if self.enable_col_scale
                else None
            )
            self.bias_corr = (
                nn.Parameter(torch.zeros((self.out_features,), device=dev, dtype=torch.float32))
                if self.enable_bias_corr
                else None
            )
            if r_eff > 0:
                # U = 0 guarantees EXACT 0.0 step-0 output drift while orthonormal V gives immediate
                # non-zero step-1 gradient along the highest-energy activation subspace!
                v_init = None
                if calibration_inputs is not None:
                    with torch.no_grad():
                        x2d = calibration_inputs.detach().to(device=dev, dtype=torch.float32).reshape(-1, self.in_features)
                        if int(x2d.shape[0]) >= r_eff:
                            try:
                                _, _, vh = torch.linalg.svd(x2d, full_matrices=False)
                                v_init = vh[:r_eff, :].contiguous()
                            except Exception:
                                v_init = None
                if v_init is None:
                    gen = torch.Generator(device="cpu").manual_seed(int(seed))
                    raw = torch.randn((r_eff, self.in_features), generator=gen, dtype=torch.float32).to(device=dev)
                    q_orth, _ = torch.linalg.qr(raw.t(), mode="reduced")
                    v_init = q_orth.t().contiguous()
                self.u_factor = nn.Parameter(torch.zeros((self.out_features, r_eff), device=dev, dtype=torch.float32))
                self.v_factor = nn.Parameter(v_init.clone())
            else:
                self.u_factor = None
                self.v_factor = None

        def adapter_parameters(self) -> list[Any]:
            params: list[Any] = []
            for p in (self.delta_out, self.delta_in, self.bias_corr, self.u_factor, self.v_factor):
                if p is not None:
                    params.append(p)
            return params

        def adapter_bytes(self, *, dtype_bytes: int = 2) -> int:
            if not self.adapter_enabled:
                return 0
            return sum(int(p.numel()) * int(dtype_bytes) for p in self.adapter_parameters())

        def adapter_bpw(self, *, dtype_bytes: int = 2) -> float:
            n_w = max(1, self.out_features * self.in_features)
            return (8.0 * float(self.adapter_bytes(dtype_bytes=dtype_bytes))) / float(n_w)

        def snapshot_adapter_state(self) -> dict[str, Any]:
            if not self.adapter_enabled:
                return {"adapter_enabled": False}
            return {
                "adapter_enabled": True,
                "delta_out": self.delta_out.detach().clone() if self.delta_out is not None else None,
                "delta_in": self.delta_in.detach().clone() if self.delta_in is not None else None,
                "bias_corr": self.bias_corr.detach().clone() if self.bias_corr is not None else None,
                "u_factor": self.u_factor.detach().clone() if self.u_factor is not None else None,
                "v_factor": self.v_factor.detach().clone() if self.v_factor is not None else None,
            }

        def restore_adapter_state(self, snap: dict[str, Any]) -> None:
            if not snap.get("adapter_enabled", False):
                self.adapter_enabled = False
                self.adapter_rank = 0
                self.delta_out = None
                self.delta_in = None
                self.bias_corr = None
                self.u_factor = None
                self.v_factor = None
                return
            with torch.no_grad():
                for attr in ("delta_out", "delta_in", "bias_corr", "u_factor", "v_factor"):
                    param = getattr(self, attr)
                    val = snap.get(attr)
                    if param is not None and val is not None:
                        param.copy_(val)

        def quantize_adapters_fp16_(self) -> None:
            """Snap learned Stage 2 adapters to deployable FP16 precision before OOS validation."""
            if not self.adapter_enabled:
                return
            with torch.no_grad():
                for p in self.adapter_parameters():
                    p.copy_(p.to(torch.float16).to(torch.float32))

        def effective_weight(self) -> Any:
            w = self._weight_override if self._weight_override is not None else self.weight_deq
            if self.adapter_enabled:
                if self.delta_in is not None:
                    w = w * (1.0 + self.delta_in).unsqueeze(0)
                if self.delta_out is not None:
                    w = w * (1.0 + self.delta_out).unsqueeze(1)
                if self.u_factor is not None and self.v_factor is not None:
                    w = w + (self.u_factor @ self.v_factor)
            return w

        def forward(self, x: Any) -> Any:
            w_base = self._weight_override if self._weight_override is not None else self.weight_deq
            if not self.adapter_enabled:
                return F.linear(x, w_base, self.bias)

            x_in = x * (1.0 + self.delta_in) if self.delta_in is not None else x
            y = F.linear(x_in, w_base, None)
            if self.delta_out is not None:
                y = y * (1.0 + self.delta_out)
            if self.u_factor is not None and self.v_factor is not None:
                y = y + F.linear(F.linear(x, self.v_factor, None), self.u_factor, None)
            if self.bias is not None:
                y = y + self.bias
            if self.bias_corr is not None:
                y = y + self.bias_corr
            return y

    _E8_QUANT_LINEAR_CLS = E8QuantizedLinear
    return E8QuantizedLinear


def get_e8_quantized_linear_class() -> type:
    """Return the lazily constructed `E8QuantizedLinear` (`nn.Module` subclass)."""
    return _build_e8_quantized_linear_cls()


def __getattr__(name: str) -> Any:
    if name == "E8QuantizedLinear":
        return _build_e8_quantized_linear_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def discover_e8_layers(model: Any) -> list[tuple[str, Any]]:
    """Return all `(qualified_name, E8QuantizedLinear)` modules inside `model` in traversal order."""
    cls = get_e8_quantized_linear_class()
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, cls)]


def compress_model_to_e8(
    teacher_model: Any,
    *,
    mode: str = "e8_1p6bit",
    calibration_inputs: Any | None = None,
    tower_rank: int = 0,
    use_hadamard: bool = True,
    seed: int = 2026,
    skip_layer_names: Sequence[str] = (),
) -> Any:
    """Clone `teacher_model` and quantize its `nn.Linear` layers into bit-exact `E8QuantizedLinear`."""
    torch = _torch()
    nn = _nn()
    e8c = _e8_mod()

    if mode not in SUPPORTED_E8_MODES:
        raise ValueError(f"Unsupported E8 mode {mode!r}; expected one of {SUPPORTED_E8_MODES}")

    student = copy.deepcopy(teacher_model)
    student.eval()
    skip_set = set(skip_layer_names)
    layer_acts: dict[str, Any] = {}

    if calibration_inputs is not None:
        hooks = []
        for name, mod in student.named_modules():
            if isinstance(mod, nn.Linear) and name not in skip_set:
                def _make_hook(lname: str):
                    def _hook(_m: Any, inp: tuple[Any, ...], _out: Any) -> None:
                        if inp and inp[0] is not None:
                            layer_acts[lname] = inp[0].detach().reshape(-1, int(inp[0].shape[-1]))
                    return _hook
                hooks.append(mod.register_forward_hook(_make_hook(name)))
        try:
            with torch.no_grad():
                student(calibration_inputs)
        finally:
            for h in hooks:
                h.remove()

    E8Lin = get_e8_quantized_linear_class()
    targets = [
        (name, mod)
        for name, mod in list(student.named_modules())
        if isinstance(mod, nn.Linear) and name not in skip_set
    ]
    for idx, (name, mod) in enumerate(targets):
        pkg = e8c.ActivationWeightedE8Compressor.compress(
            mod.weight.detach(),
            mode=mode,
            tower_rank=int(tower_rank),
            activations=layer_acts.get(name),
            use_hadamard=bool(use_hadamard),
            seed=int(seed) + idx * 131,
        )
        e8_layer = E8Lin(pkg=pkg, bias=mod.bias.detach() if mod.bias is not None else None)
        parts = name.split(".")
        parent = student
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], e8_layer)

    return student


# =============================================================================
# 5. Exact Generalized Gauss-Newton (GGN) & Input Capture Utilities
# =============================================================================


def _compute_exact_layer_grad_and_ggn(
    student: Any,
    target_layers: Sequence[tuple[str, Any]],
    x_train: Any,
    teacher_logits: Any,
    *,
    temperature: float = 1.0,
    ggn_probes: int = 4,
    need_full_s: bool = False,
    seed: int = 2901,
) -> dict[str, dict[str, Any]]:
    """Compute exact end-to-end KL weight gradients, input activations, and exact GGN curvature.

    Uses the exact softmax-Hessian square-root identity:
      ``v_tilde = sqrt(p) * v - p * <sqrt(p), v>``, ``v ~ N(0, I_V)``
    which satisfies ``E[v_tilde v_tilde^T] == diag(p) - p p^T == d^2 D_KL / dz^2`` identically!
    """
    torch = _torch()
    F = _F()

    captured_x: dict[str, Any] = {}
    captured_y: dict[str, Any] = {}
    weight_params: dict[str, Any] = {}

    # 1. Exact gradient pass w.r.t. each layer's active weight_deq
    hooks = []
    for name, layer in target_layers:
        w_leaf = layer.weight_deq.detach().clone().requires_grad_(True)
        layer._weight_override = w_leaf
        weight_params[name] = w_leaf

        def _make_fwd_hook(lname: str):
            def _hook(_m: Any, inp: tuple[Any, ...], out: Any) -> None:
                captured_x[lname] = inp[0].detach().reshape(-1, int(inp[0].shape[-1]))
                if out.requires_grad:
                    out.retain_grad()
                captured_y[lname] = out
            return _hook

        hooks.append(layer.register_forward_hook(_make_fwd_hook(name)))

    try:
        s_logits = student(x_train)
        kl_loss = kl_divergence_logits(teacher_logits, s_logits, temperature=temperature)
        kl_loss.backward()

        results: dict[str, dict[str, Any]] = {}
        for name, layer in target_layers:
            w_leaf = weight_params[name]
            g_w = (
                w_leaf.grad.detach().clone()
                if w_leaf.grad is not None
                else torch.zeros_like(layer.weight_deq)
            )
            results[name] = {
                "grad_w": g_w,
                "x": captured_x[name],
                "s_diag": torch.zeros((layer.out_features,), device=layer.weight_deq.device, dtype=torch.float64),
                "s_full": (
                    torch.zeros((layer.out_features, layer.out_features), device=layer.weight_deq.device, dtype=torch.float64)
                    if need_full_s
                    else None
                ),
            }
    finally:
        for h in hooks:
            h.remove()
        for _, layer in target_layers:
            layer._weight_override = None

    # 2. Exact Generalized Gauss-Newton output curvature via softmax-Hessian square-root probes
    t_val = max(1e-3, float(temperature))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    k_probes = max(1, int(ggn_probes))

    for _probe_idx in range(k_probes):
        probe_y: dict[str, Any] = {}
        probe_hooks = []
        for name, layer in target_layers:
            # Attach leaf override ONLY so autograd builds graph through outputs cleanly
            w_leaf = layer.weight_deq.detach().clone().requires_grad_(True)
            layer._weight_override = w_leaf

            def _make_y_hook(lname: str):
                def _hook(_m: Any, _inp: tuple[Any, ...], out: Any) -> None:
                    if out.requires_grad:
                        out.retain_grad()
                    probe_y[lname] = out
                return _hook

            probe_hooks.append(layer.register_forward_hook(_make_y_hook(name)))

        try:
            s_logits = student(x_train)
            logits_scaled = s_logits.float() / t_val
            p_s = F.softmax(logits_scaled.detach(), dim=-1)
            sqrt_p = p_s.sqrt()
            v = torch.randn(p_s.shape, generator=gen, dtype=torch.float32).to(device=p_s.device)
            dot_pv = (sqrt_p * v).sum(dim=-1, keepdim=True)
            # Note: D_KL = T^2 * KL(p_T || softmax(z/T)), so d^2 D_KL / dz^2 = diag(p) - p p^T (T^2 cancels 1/T^2!)
            v_tilde = sqrt_p * v - p_s * dot_pv
            n_logits = float(max(1, int(s_logits.reshape(-1, s_logits.shape[-1]).shape[0])))
            pseudo = (s_logits.float() * v_tilde).sum()
            pseudo.backward()

            for name, layer in target_layers:
                y_out = probe_y.get(name)
                if y_out is None or y_out.grad is None:
                    continue
                u = y_out.grad.detach().to(torch.float64).reshape(-1, layer.out_features)
                results[name]["s_diag"].add_(u.pow(2).sum(dim=0) / (n_logits * float(k_probes)))
                if need_full_s and results[name]["s_full"] is not None:
                    results[name]["s_full"].add_((u.t() @ u) / (n_logits * float(k_probes)))
        finally:
            for h in probe_hooks:
                h.remove()
            for _, layer in target_layers:
                layer._weight_override = None

    return results


def _compute_mezo_layer_grad_and_curvature(
    student: Any,
    layer: Any,
    x_train: Any,
    teacher_logits: Any,
    *,
    temperature: float = 1.0,
    mezo_probes: int = 48,
    mezo_eps: float = 1e-3,
    subspace_rank: int = 16,
    seed: int = 2901,
) -> dict[str, Any]:
    """Zero-autograd MeZO SPSA gradient & curvature estimator for a single layer (`torch.no_grad()`)."""
    torch = _torch()
    F = _F()
    dev = layer.weight_deq.device
    m_out, n_in = int(layer.out_features), int(layer.in_features)
    eps = float(mezo_eps)
    t_val = max(1e-3, float(temperature))

    # Capture input & output activations + baseline logits strictly under no_grad()
    x_cap: list[Any] = []
    y_cap: list[Any] = []

    def _cap_hook(_m: Any, inp: tuple[Any, ...], out: Any) -> None:
        x_cap.append(inp[0].detach().reshape(-1, n_in))
        y_cap.append(out.detach())

    handle = layer.register_forward_hook(_cap_hook)
    try:
        with torch.no_grad():
            z0 = student(x_train)
            kl0 = float(kl_divergence_logits(teacher_logits, z0, temperature=temperature).item())
    finally:
        handle.remove()

    x_in = x_cap[0]
    y_out = y_cap[0]

    # Exact closed-form zero-autograd output-layer gradient when layer emits the model logits directly!
    with torch.no_grad():
        if y_out.shape == z0.shape and float((y_out - z0).abs().max().item()) <= 1e-5:
            p_t = F.softmax(teacher_logits.float() / t_val, dim=-1)
            p_s = F.softmax(z0.float() / t_val, dim=-1)
            n_tok = float(max(1, int(p_s.reshape(-1, m_out).shape[0])))
            # d/dz [T^2 * KL(p_T || p_S)] = T * (p_S - p_T); d^2/dz^2 = diag(p_S) - p_S p_S^T
            dz = (t_val * (p_s - p_t)).reshape(-1, m_out) / n_tok
            grad_w = (dz.t() @ x_in.float()).to(dtype=torch.float32)
            s_diag = (p_s * (1.0 - p_s)).reshape(-1, m_out).to(torch.float64).mean(dim=0).clamp_min(1e-6)
            return {"grad_w": grad_w, "x": x_in, "s_diag": s_diag, "s_full": None}

        # General hidden layer: principal-activation-subspace MeZO SPSA (strictly zero autograd!)
        x_f = x_in.to(torch.float32)
        _, s_s, vh_s = torch.linalg.svd(x_f, full_matrices=False)
        keep_r = int((s_s > (1e-4 * float(s_s[0].item()) if s_s.numel() > 0 else 0.0)).sum().item())
        keep_r = max(1, min(keep_r, int(subspace_rank), int(vh_s.shape[0])))
        v_basis = vh_s[:keep_r, :]  # (keep_r, n_in) orthonormal rows

        grad_acc = torch.zeros((m_out, n_in), device=dev, dtype=torch.float32)
        curv_acc = 0.0
        w_orig = layer.weight_deq.detach().clone()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        k_probes = max(1, int(mezo_probes))

        for _ in range(k_probes):
            u_rad = (torch.randint(0, 2, (m_out,), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0).to(dev)
            c_rad = (torch.randint(0, 2, (keep_r,), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0).to(dev)
            v_vec = c_rad @ v_basis
            z_mat = torch.outer(u_rad, v_vec)

            layer.weight_deq.copy_(w_orig + eps * z_mat)
            kl_p = float(kl_divergence_logits(teacher_logits, student(x_train), temperature=temperature).item())
            layer.weight_deq.copy_(w_orig - eps * z_mat)
            kl_m = float(kl_divergence_logits(teacher_logits, student(x_train), temperature=temperature).item())

            d_proj = (kl_p - kl_m) / (2.0 * eps)
            h_proj = max(0.0, (kl_p - 2.0 * kl0 + kl_m) / (eps * eps))
            grad_acc.add_(z_mat, alpha=d_proj / float(k_probes))
            curv_acc += h_proj / float(k_probes)

        layer.weight_deq.copy_(w_orig)

        x_sub_energy = float((x_f @ v_basis.t()).pow(2).sum(dim=-1).mean().clamp_min(1e-6).item())
        s_scalar = max(1e-4, curv_acc / max(1e-6, float(m_out) * x_sub_energy))
        s_diag = torch.full((m_out,), s_scalar, device=dev, dtype=torch.float64)

    return {"grad_w": grad_acc, "x": x_in, "s_diag": s_diag, "s_full": None}


# =============================================================================
# 6. Stage 3 — Out-of-Sample Generalization & Monotonic Rollback Gate
# =============================================================================


class OOSValidationGate:
    """Stage 3 Out-of-Sample Generalization & Atomic Rollback Guard.

    Tracks the best accepted held-out validation metrics `(val_kl, val_top1, val_cosine)` and
    accepts a candidate step ONLY when OOS KL strictly decreases and neither OOS top-1 agreement
    nor OOS logit cosine regresses beyond configured tolerances.
    """

    def __init__(
        self,
        *,
        x_val: Any,
        teacher_val_logits: Any,
        config: OOSGateConfig | None = None,
    ) -> None:
        torch = _torch()
        self.config = config if config is not None else OOSGateConfig()
        self.config.validate()

        if not bool(torch.isfinite(x_val).all().item()):
            raise ValueError("Validation inputs contain NaN or Inf")
        if not bool(torch.isfinite(teacher_val_logits).all().item()):
            raise ValueError("Validation teacher logits contain NaN or Inf")

        self.x_val = x_val.detach()
        self.teacher_val_logits = teacher_val_logits.detach()
        self.decisions: list[LayerGateDecision] = []
        self.rollback_reasons: list[str] = []
        self.current_metrics: dict[str, Any] = {}
        self.baseline_metrics: dict[str, Any] = {}

    def initialize(self, student: Any) -> dict[str, Any]:
        metrics = evaluate_kl_metrics(
            student,
            self.x_val,
            self.teacher_val_logits,
            temperature=self.config.temperature,
        )
        if not metrics["all_finite"]:
            raise ValueError("Baseline student produced non-finite logits on held-out validation set")
        self.baseline_metrics = dict(metrics)
        self.current_metrics = dict(metrics)
        return dict(metrics)

    def evaluate_candidate(
        self,
        student: Any,
        *,
        stage: str,
        layer_name: str,
        round_idx: int,
        flips_applied: int = 0,
    ) -> tuple[bool, LayerGateDecision, dict[str, Any]]:
        """Evaluate candidate state on held-out validation and decide accept vs rollback."""
        prev = self.current_metrics
        cand = evaluate_kl_metrics(
            student,
            self.x_val,
            self.teacher_val_logits,
            temperature=self.config.temperature,
        )

        reason = "accepted_oos_improved"
        accepted = True
        if not cand["all_finite"]:
            accepted = False
            reason = "non_finite_val_logits"
        elif cand["kl"] > prev["kl"] - float(self.config.min_kl_improvement):
            accepted = False
            reason = f"oos_kl_not_improved ({cand['kl']:.6f} vs {prev['kl']:.6f})"
        elif cand["top1_agreement"] < prev["top1_agreement"] - float(self.config.max_top1_drop) - 1e-12:
            accepted = False
            reason = (
                f"oos_top1_regressed ({cand['top1_agreement']:.4f} < "
                f"{prev['top1_agreement']:.4f} - {self.config.max_top1_drop:.4f})"
            )
        elif cand["logit_cosine"] < prev["logit_cosine"] - float(self.config.max_cosine_drop) - 1e-12:
            accepted = False
            reason = (
                f"oos_cosine_regressed ({cand['logit_cosine']:.6f} < "
                f"{prev['logit_cosine']:.6f} - {self.config.max_cosine_drop:.6f})"
            )

        decision = LayerGateDecision(
            stage=str(stage),
            layer_name=str(layer_name),
            round_idx=int(round_idx),
            accepted=bool(accepted),
            rolled_back=bool(not accepted),
            reason=reason,
            flips_applied=int(flips_applied) if accepted else 0,
            val_kl_before=float(prev["kl"]),
            val_kl_after=float(cand["kl"]) if accepted else float(prev["kl"]),
            val_top1_before=float(prev["top1_agreement"]),
            val_top1_after=float(cand["top1_agreement"]) if accepted else float(prev["top1_agreement"]),
            val_cosine_before=float(prev["logit_cosine"]),
            val_cosine_after=float(cand["logit_cosine"]) if accepted else float(prev["logit_cosine"]),
        )
        self.decisions.append(decision)
        if accepted:
            self.current_metrics = dict(cand)
        else:
            self.rollback_reasons.append(f"[{stage}:{layer_name}:r{round_idx}] {reason}")
        return accepted, decision, cand


# =============================================================================
# 7. Stage 1 — Discrete E8 Voronoi Lattice Flipping (`DiscreteE8VoronoiFlipper`)
# =============================================================================


class DiscreteE8VoronoiFlipper:
    """Stage 1: Zero-Extra-Byte Discrete E8 Voronoi Coordinate Flipping.

    For each quantized E8 layer, computes exact first + second-order KL reduction across all
    **240 root neighbors** ``r_i in Phi(E8)`` (``||r_i||^2 = 2``) using column-block coordinate
    descent with live residual ``Delta y`` tracking, masking out boundary-wrapping points so
    every flipped discrete E8 code round-trips bit-exacly in ``E8 / (M * E8)`` at 0 extra bytes.
    """

    def __init__(self, config: VoronoiFlipConfig | None = None) -> None:
        self.config = config if config is not None else VoronoiFlipConfig()
        self.config.validate()

    def _propose_layer_flips_voronoi(
        self,
        layer: Any,
        grad_w: Any,
        x_in: Any,
        s_diag: Any,
    ) -> tuple[Any, list[tuple[float, int, int, Any]]]:
        """Compute optimal valid E8 root neighbor flips for an `e8_2bit` or `e8_1p6bit` layer.

        Returns `(best_k_mod_full, ordered_flips)` where each flip entry is
        `(delta_q, row_idx, block_idx, new_k_digit_8)` ordered by most negative `delta_q`.
        """
        torch = _torch()
        pkg = layer.pkg
        dev = pkg.packed_codes.device
        state = unpack_e8_lattice_state(pkg)
        modulus = int(state["modulus"])
        k_mod = state["k_mod"].clone()  # (M, B, 8) int64
        c_raw = state["c_raw"].clone()  # (M, B, 8) float64

        m_rows, b_per_row, _ = c_raw.shape
        g_lat = weight_grad_to_lattice_grad(grad_w, pkg).to(torch.float64)  # (M, B, 8)
        x_blk = activations_to_lattice_blocks(x_in, pkg).to(torch.float64)  # (T, B, 8)
        t_samples = max(1, int(x_blk.shape[0]))

        roots = build_e8_240_roots(device=dev, dtype=torch.float64)  # (240, 8)
        dk_roots = e8_root_generator_offsets(device=dev)  # (240, 8) int64
        row_s = pkg.row_scales.to(device=dev, dtype=torch.float64)  # (M,)
        s_curv = s_diag.to(device=dev, dtype=torch.float64).clamp_min(1e-8)  # (M,)
        row_quad_coeff = 0.5 * float(self.config.curvature_scale) * (row_s * row_s) * s_curv  # (M,)
        damp = float(self.config.hessian_damping)
        eye8 = torch.eye(8, device=dev, dtype=torch.float64)
        topk_v = min(int(self.config.topk_verify), E8_ROOT_COUNT)
        min_dkl = float(self.config.min_delta_kl)

        # Live output residual Delta y (T, M) eliminates cross-block overshoot across b = 0..B-1!
        delta_y = torch.zeros((t_samples, m_rows), device=dev, dtype=torch.float64)
        accepted_flips: list[tuple[float, int, int, Any]] = []

        for b in range(b_per_row):
            xb = x_blk[:, b, :]  # (T, 8)
            ab = (xb.t() @ xb) / float(t_samples)  # (8, 8)
            ab_trace = float(torch.trace(ab).item()) / 8.0
            ab_reg = ab + (damp * max(ab_trace, 1e-4)) * eye8

            # Quadratic term for all 240 roots on block b: r_i^T A_b r_i -> (240,)
            r_quad = ((roots @ ab_reg) * roots).sum(dim=-1)  # (240,)

            # Effective linear gradient updated by live residual Delta y:
            # g_eff[r] = g_lat[r, b] + s_r * S_rr * (1/T) * sum_t delta_y[t, r] * xb[t]
            res_grad = ((delta_y.t() @ xb) / float(t_samples)) * (row_s * s_curv).unsqueeze(-1)  # (M, 8)
            g_cur = g_lat[:, b, :] + res_grad  # (M, 8)

            # Exact first + second-order loss delta for all (M, 240) root neighbors
            delta_q = (g_cur @ roots.t()) + row_quad_coeff.unsqueeze(-1) * r_quad.unsqueeze(0)  # (M, 240)

            best_unmasked = delta_q.amin(dim=-1)  # (M,)
            cand_rows = torch.nonzero(best_unmasked < -min_dkl, as_tuple=False).reshape(-1)
            if cand_rows.numel() == 0:
                continue

            # Verify exact Voronoi boundary feasibility on top-K best root candidates first
            dq_cand = delta_q[cand_rows]  # (C, 240)
            vals_k, idx_k = torch.topk(dq_cand, k=topk_v, dim=-1, largest=False)  # (C, K)
            c_base = c_raw[cand_rows, b, :].unsqueeze(1)  # (C, 1, 8)
            c_prop = c_base + roots[idx_k]  # (C, K, 8)
            valid_k = verify_e8_voronoi_roundtrip(c_prop.reshape(-1, 8), modulus).view(-1, topk_v)
            good_k = valid_k & (vals_k < -min_dkl)

            # For any candidate row where none of top-K was valid inside Voronoi cell, check remaining roots
            has_good_k = good_k.any(dim=-1)
            chosen_root_idx = torch.full((cand_rows.shape[0],), -1, device=dev, dtype=torch.int64)
            chosen_dq = torch.zeros((cand_rows.shape[0],), device=dev, dtype=torch.float64)

            if bool(has_good_k.any().item()):
                masked_vals = torch.where(good_k, vals_k, torch.full_like(vals_k, float("inf")))
                best_pos = masked_vals.argmin(dim=-1)
                best_val = masked_vals.gather(-1, best_pos.unsqueeze(-1)).squeeze(-1)
                best_root = idx_k.gather(-1, best_pos.unsqueeze(-1)).squeeze(-1)
                chosen_root_idx = torch.where(has_good_k, best_root, chosen_root_idx)
                chosen_dq = torch.where(has_good_k, best_val, chosen_dq)

            need_full = (~has_good_k) & (best_unmasked[cand_rows] < -min_dkl)
            if bool(need_full.any().item()) and topk_v < E8_ROOT_COUNT:
                rem_pos = torch.nonzero(need_full, as_tuple=False).reshape(-1)
                rem_rows = cand_rows[rem_pos]
                c_all = c_raw[rem_rows, b, :].unsqueeze(1) + roots.unsqueeze(0)  # (R_rem, 240, 8)
                v_all = verify_e8_voronoi_roundtrip(c_all.reshape(-1, 8), modulus).view(-1, E8_ROOT_COUNT)
                dq_rem = delta_q[rem_rows]
                good_all = v_all & (dq_rem < -min_dkl)
                has_any = good_all.any(dim=-1)
                if bool(has_any.any().item()):
                    mv = torch.where(good_all, dq_rem, torch.full_like(dq_rem, float("inf")))
                    b_r = mv.argmin(dim=-1)
                    b_v = mv.gather(-1, b_r.unsqueeze(-1)).squeeze(-1)
                    for loc_i in range(int(rem_pos.shape[0])):
                        if bool(has_any[loc_i].item()):
                            p_idx = int(rem_pos[loc_i].item())
                            chosen_root_idx[p_idx] = b_r[loc_i]
                            chosen_dq[p_idx] = b_v[loc_i]

            sel_mask = chosen_root_idx >= 0
            if not bool(sel_mask.any().item()):
                continue

            sel_rows = cand_rows[sel_mask]
            sel_roots = chosen_root_idx[sel_mask]
            sel_dqs = chosen_dq[sel_mask]

            # Update lattice points, modular coset digits, and live residual Delta y!
            r_vecs = roots[sel_roots]  # (S, 8)
            new_k_digits = torch.remainder(k_mod[sel_rows, b, :] + dk_roots[sel_roots], modulus)
            k_mod[sel_rows, b, :] = new_k_digits
            c_raw[sel_rows, b, :] = c_raw[sel_rows, b, :] + r_vecs

            # Delta y[:, r] += s_r * (xb @ r_vec)
            dy_add = (xb @ r_vecs.t()) * row_s[sel_rows].unsqueeze(0)  # (T, S)
            delta_y[:, sel_rows] += dy_add

            for idx_s in range(int(sel_rows.shape[0])):
                r_id = int(sel_rows[idx_s].item())
                accepted_flips.append((float(sel_dqs[idx_s].item()), r_id, b, new_k_digits[idx_s].clone()))

        accepted_flips.sort(key=lambda t: t[0])
        if int(self.config.max_flips_per_layer_round) > 0 and len(accepted_flips) > int(self.config.max_flips_per_layer_round):
            accepted_flips = accepted_flips[: int(self.config.max_flips_per_layer_round)]
            k_mod = state["k_mod"].clone()
            for _, r_id, b_id, new_kd in accepted_flips:
                k_mod[r_id, b_id, :] = new_kd

        return k_mod, accepted_flips

    def _propose_layer_flips_shell256(
        self,
        layer: Any,
        grad_w: Any,
        x_in: Any,
        s_diag: Any,
    ) -> tuple[Any, list[tuple[float, int, int, Any]]]:
        """Compute optimal codebook index flips for an `e8_1bit` (256-entry E8 shell) layer."""
        torch = _torch()
        pkg = layer.pkg
        dev = pkg.packed_codes.device
        state = unpack_e8_lattice_state(pkg)
        idx_mat = state["idx"].clone()  # (M, B)
        cb = state["codebook"]  # (256, 8) float64
        c_raw = state["c_raw"].clone()  # (M, B, 8) float64

        m_rows, b_per_row, _ = c_raw.shape
        g_lat = weight_grad_to_lattice_grad(grad_w, pkg).to(torch.float64)
        x_blk = activations_to_lattice_blocks(x_in, pkg).to(torch.float64)
        t_samples = max(1, int(x_blk.shape[0]))

        row_s = pkg.row_scales.to(device=dev, dtype=torch.float64)
        s_curv = s_diag.to(device=dev, dtype=torch.float64).clamp_min(1e-8)
        row_quad_coeff = 0.5 * float(self.config.curvature_scale) * (row_s * row_s) * s_curv
        damp = float(self.config.hessian_damping)
        eye8 = torch.eye(8, device=dev, dtype=torch.float64)
        min_dkl = float(self.config.min_delta_kl)

        delta_y = torch.zeros((t_samples, m_rows), device=dev, dtype=torch.float64)
        accepted_flips: list[tuple[float, int, int, Any]] = []

        for b in range(b_per_row):
            xb = x_blk[:, b, :]
            ab = (xb.t() @ xb) / float(t_samples)
            ab_trace = float(torch.trace(ab).item()) / 8.0
            ab_reg = ab + (damp * max(ab_trace, 1e-4)) * eye8

            res_grad = ((delta_y.t() @ xb) / float(t_samples)) * (row_s * s_curv).unsqueeze(-1)
            g_cur = g_lat[:, b, :] + res_grad  # (M, 8)
            c_cur = c_raw[:, b, :]  # (M, 8)

            # Delta c = cb[j] - c_cur[r]; expand linear + quadratic efficiently:
            # g_cur^T (cb - c_cur) + coeff * ((cb A cb) - 2 (c_cur A cb) + (c_cur A c_cur))
            lin_term = (g_cur @ cb.t()) - (g_cur * c_cur).sum(dim=-1, keepdim=True)
            cb_a = cb @ ab_reg  # (256, 8)
            cb_q = (cb_a * cb).sum(dim=-1).unsqueeze(0)  # (1, 256)
            cur_q = ((c_cur @ ab_reg) * c_cur).sum(dim=-1, keepdim=True)  # (M, 1)
            cross_q = c_cur @ cb_a.t()  # (M, 256)
            delta_q = lin_term + row_quad_coeff.unsqueeze(-1) * (cb_q - 2.0 * cross_q + cur_q)

            best_val, best_idx = delta_q.min(dim=-1)
            sel_mask = (best_val < -min_dkl) & (best_idx != idx_mat[:, b])
            if not bool(sel_mask.any().item()):
                continue

            sel_rows = torch.nonzero(sel_mask, as_tuple=False).reshape(-1)
            sel_new_idx = best_idx[sel_rows]
            sel_dqs = best_val[sel_rows]
            dc_vecs = cb[sel_new_idx] - c_raw[sel_rows, b, :]

            idx_mat[sel_rows, b] = sel_new_idx
            c_raw[sel_rows, b, :] = cb[sel_new_idx]
            delta_y[:, sel_rows] += (xb @ dc_vecs.t()) * row_s[sel_rows].unsqueeze(0)

            for idx_s in range(int(sel_rows.shape[0])):
                r_id = int(sel_rows[idx_s].item())
                accepted_flips.append((float(sel_dqs[idx_s].item()), r_id, b, sel_new_idx[idx_s].clone()))

        accepted_flips.sort(key=lambda t: t[0])
        if int(self.config.max_flips_per_layer_round) > 0 and len(accepted_flips) > int(self.config.max_flips_per_layer_round):
            accepted_flips = accepted_flips[: int(self.config.max_flips_per_layer_round)]
            idx_mat = state["idx"].clone()
            for _, r_id, b_id, new_idx in accepted_flips:
                idx_mat[r_id, b_id] = new_idx

        return idx_mat, accepted_flips

    def _apply_partial_flips(self, orig_codes: Any, flips: Sequence[tuple[float, int, int, Any]], count: int, mode: str) -> Any:
        codes = orig_codes.clone()
        for _, r_id, b_id, new_val in flips[:count]:
            if mode == "e8_1bit":
                codes[r_id, b_id] = new_val
            else:
                codes[r_id, b_id, :] = new_val
        return codes

    def flip_model(
        self,
        student: Any,
        *,
        x_train: Any,
        teacher_train_logits: Any,
        oos_gate: OOSValidationGate,
        layer_names: Sequence[str] | None = None,
    ) -> Stage1FlipSummary:
        """Run multi-round discrete E8 Voronoi lattice flipping with Stage 3 OOS gating."""
        torch = _torch()
        e8c = _e8_mod()

        all_layers = discover_e8_layers(student)
        if layer_names is not None:
            allow = set(layer_names)
            target_layers = [(n, m) for n, m in all_layers if n in allow and m.pkg is not None]
        else:
            target_layers = [(n, m) for n, m in all_layers if m.pkg is not None]

        if not target_layers:
            raise ValueError("No E8QuantizedLinear layers with PackedE8Weight found in student model")

        orig_total_bytes = sum(m.base_total_bytes for _, m in target_layers)
        train_before = evaluate_kl_metrics(
            student, x_train, teacher_train_logits, temperature=self.config.temperature
        )["kl"]
        val_before_m = dict(oos_gate.current_metrics)

        total_flips = 0
        layers_accepted = 0
        layers_rolled_back = 0
        zero_autograd_ok = self.config.grad_mode == "mezo"

        # Traverse from output layer backward so downstream KL sensitivities align first
        ordered_layers = list(reversed(target_layers))

        for r_idx in range(int(self.config.num_rounds)):
            round_flips = 0
            for l_idx, (lname, layer) in enumerate(ordered_layers):
                step_seed = int(self.config.seed) + r_idx * 997 + l_idx * 37

                if self.config.grad_mode == "exact":
                    stats = _compute_exact_layer_grad_and_ggn(
                        student,
                        [(lname, layer)],
                        x_train,
                        teacher_train_logits,
                        temperature=self.config.temperature,
                        ggn_probes=self.config.ggn_probes,
                        need_full_s=False,
                        seed=step_seed,
                    )[lname]
                else:
                    # Strictly zero-autograd MeZO SPSA!
                    stats = _compute_mezo_layer_grad_and_curvature(
                        student,
                        layer,
                        x_train,
                        teacher_train_logits,
                        temperature=self.config.temperature,
                        mezo_probes=self.config.mezo_probes,
                        mezo_eps=self.config.mezo_eps,
                        subspace_rank=self.config.mezo_subspace_rank,
                        seed=step_seed,
                    )
                    for p in student.parameters():
                        if p.grad is not None:
                            zero_autograd_ok = False

                orig_state = unpack_e8_lattice_state(layer.pkg)
                orig_codes = orig_state["idx"] if layer.pkg.mode == "e8_1bit" else orig_state["k_mod"]
                snap = layer.snapshot_lattice_state()

                if layer.pkg.mode == "e8_1bit":
                    full_codes, flips = self._propose_layer_flips_shell256(
                        layer, stats["grad_w"], stats["x"], stats["s_diag"]
                    )
                else:
                    full_codes, flips = self._propose_layer_flips_voronoi(
                        layer, stats["grad_w"], stats["x"], stats["s_diag"]
                    )

                if not flips:
                    continue

                # Train-KL nonlinear line-search across flip fraction (prevents nonlinear/MeZO overshoot)
                cur_train_kl = evaluate_kl_metrics(
                    student, x_train, teacher_train_logits, temperature=self.config.temperature
                )["kl"]
                n_flips = len(flips)
                trial_counts = [n_flips]
                for frac in (0.5, 0.25, 0.125, 0.05):
                    cnt = max(1, int(round(n_flips * frac)))
                    if cnt < trial_counts[-1]:
                        trial_counts.append(cnt)

                best_train_kl = cur_train_kl
                best_codes = None
                best_flip_count = 0
                for cnt in trial_counts:
                    cand_codes = full_codes if cnt == n_flips else self._apply_partial_flips(
                        orig_codes, flips, cnt, str(layer.pkg.mode)
                    )
                    layer.commit_lattice_codes(cand_codes)
                    cand_train_kl = evaluate_kl_metrics(
                        student, x_train, teacher_train_logits, temperature=self.config.temperature
                    )["kl"]
                    if cand_train_kl < best_train_kl - float(self.config.min_delta_kl):
                        best_train_kl = cand_train_kl
                        best_codes = cand_codes
                        best_flip_count = cnt
                        # Stop early if full set already reduced train KL strongly
                        if cnt == n_flips:
                            break
                if best_codes is None:
                    layer.restore_lattice_state(snap)
                    continue

                layer.commit_lattice_codes(best_codes)

                # Stage 3 OOS Generalization Gate: accept ONLY if held-out validation improves!
                accepted, _decision, _ = oos_gate.evaluate_candidate(
                    student,
                    stage="stage1_voronoi_flip",
                    layer_name=lname,
                    round_idx=r_idx,
                    flips_applied=best_flip_count,
                )
                if accepted:
                    total_flips += best_flip_count
                    round_flips += best_flip_count
                    layers_accepted += 1
                else:
                    layer.restore_lattice_state(snap)
                    layers_rolled_back += 1

            if round_flips == 0:
                break

        # Verify zero extra bytes AND 100% valid E8 lattice points across every layer!
        new_total_bytes = sum(m.base_total_bytes for _, m in target_layers)
        extra_bytes = new_total_bytes - orig_total_bytes
        if extra_bytes != 0:
            raise RuntimeError(f"Stage 1 must add 0 extra bytes, observed {extra_bytes}")

        all_valid_e8 = True
        for _, layer in target_layers:
            st = unpack_e8_lattice_state(layer.pkg)
            if layer.pkg.mode != "e8_1bit":
                valid_mask = e8c.is_valid_e8_point(st["c_raw"])
                if not bool(valid_mask.all().item()):
                    all_valid_e8 = False

        train_after = evaluate_kl_metrics(
            student, x_train, teacher_train_logits, temperature=self.config.temperature
        )["kl"]
        val_after_m = dict(oos_gate.current_metrics)
        kl_red_pct = (
            100.0 * (val_before_m["kl"] - val_after_m["kl"]) / max(1e-12, val_before_m["kl"])
        )

        return Stage1FlipSummary(
            grad_mode=str(self.config.grad_mode),
            rounds_run=int(self.config.num_rounds),
            total_flips=int(total_flips),
            extra_bytes=0,
            layers_accepted=int(layers_accepted),
            layers_rolled_back=int(layers_rolled_back),
            train_kl_before=float(train_before),
            train_kl_after=float(train_after),
            val_kl_before=float(val_before_m["kl"]),
            val_kl_after=float(val_after_m["kl"]),
            val_kl_reduction_pct=round(float(kl_red_pct), 4),
            val_top1_before=float(val_before_m["top1_agreement"]),
            val_top1_after=float(val_after_m["top1_agreement"]),
            val_cosine_before=float(val_before_m["logit_cosine"]),
            val_cosine_after=float(val_after_m["logit_cosine"]),
            all_valid_e8_points=bool(all_valid_e8),
            zero_autograd_verified=bool(zero_autograd_ok),
        )


# =============================================================================
# 8. Stage 2 — K-FAC Natural Gradient & Memory-Zero MeZO Spectral Affine Healer
# =============================================================================


def _invert_spd_damped(mat: Any, damping: float, *, abs_floor: float = 1e-2) -> Any:
    """Invert symmetric positive-semidefinite K-FAC factor with Tikhonov sqrt-damping in float64."""
    torch = _torch()
    m64 = mat.to(torch.float64)
    d = int(m64.shape[0])
    m64 = 0.5 * (m64 + m64.t())
    tr_scale = float(torch.trace(m64).item()) / float(max(1, d))
    # Martens-Grosse factored Tikhonov damping: reg scales with sqrt(damping) & never vanishes in nullspace!
    reg = max(float(damping) * max(tr_scale, 1e-3), float(abs_floor))
    eye = torch.eye(d, device=m64.device, dtype=torch.float64)
    m_reg = m64 + reg * eye
    chol, info = torch.linalg.cholesky_ex(m_reg)
    if int(info.item()) == 0:
        return torch.cholesky_inverse(chol)
    # Eigendecomposition fallback if numerical non-PSD encountered
    eigvals, eigvecs = torch.linalg.eigh(m64)
    inv_eigs = 1.0 / (eigvals.clamp_min(0.0) + reg)
    return (eigvecs * inv_eigs.unsqueeze(0)) @ eigvecs.t()


def _perturb_params_inplace_seed(params: Sequence[Any], seed: int, scale: float) -> None:
    """In-place seed-replayed Gaussian perturbation (`O(1)` memory, zero tensor buffers!)."""
    torch = _torch()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    for p in params:
        z = torch.randn(p.shape, generator=gen, dtype=torch.float32).to(device=p.device, dtype=p.dtype)
        p.add_(z, alpha=float(scale))


def _apply_multi_seed_combo_inplace(
    params: Sequence[Any],
    seed_coeffs: Sequence[tuple[int, float]],
    scale: float,
) -> None:
    """Replay linear combination ``sum_k (scale * coeff_k) * z(seed_k)`` strictly in-place."""
    if float(scale) == 0.0:
        return
    for s_k, c_k in seed_coeffs:
        eff = float(scale) * float(c_k)
        if eff != 0.0:
            _perturb_params_inplace_seed(params, s_k, eff)


class NaturalGradientE8Healer:
    """Stage 2: K-FAC Fisher Natural Gradient OR Memory-Zero MeZO SPSA Spectral Affine Healer.

    Trains compact step-0-identity per-row/per-channel spectral affine corrections
    ``(gamma_out, gamma_in, beta_out)`` + rank-``r`` (`r = 4`) residual factors ``(U, V)``
    on top of frozen E8 / NVFP4 weights.
    """

    def __init__(self, config: NaturalGradientHealConfig | None = None) -> None:
        self.config = config if config is not None else NaturalGradientHealConfig()
        self.config.validate()

    def _capture_layer_inputs_no_grad(
        self,
        student: Any,
        layers: Sequence[tuple[str, Any]],
        x_train: Any,
    ) -> dict[str, Any]:
        torch = _torch()
        caps: dict[str, Any] = {}
        hooks = []
        for name, layer in layers:
            def _make_hook(lname: str, nin: int):
                def _hook(_m: Any, inp: tuple[Any, ...], _out: Any) -> None:
                    caps[lname] = inp[0].detach().reshape(-1, nin)
                return _hook
            hooks.append(layer.register_forward_hook(_make_hook(name, layer.in_features)))
        try:
            with torch.no_grad():
                student(x_train)
        finally:
            for h in hooks:
                h.remove()
        return caps

    def _compute_kfac_factors(
        self,
        student: Any,
        layers: Sequence[tuple[str, Any]],
        x_train: Any,
        teacher_logits: Any,
        *,
        seed: int,
    ) -> dict[str, dict[str, Any]]:
        """Capture exact input covariance `A_l`, base-output cov `C_z`, and exact GGN output `S_l`."""
        torch = _torch()
        F = _F()

        cap_x: dict[str, Any] = {}
        cap_zbase: dict[str, Any] = {}
        s_acc: dict[str, Any] = {
            name: torch.zeros((layer.out_features, layer.out_features), device=layer.weight_deq.device, dtype=torch.float64)
            for name, layer in layers
        }

        # Capture X and z_base once
        with torch.no_grad():
            hooks = []
            for name, layer in layers:
                def _make_cap(lname: str, lmod: Any):
                    def _hook(_m: Any, inp: tuple[Any, ...], _out: Any) -> None:
                        xf = inp[0].detach().reshape(-1, lmod.in_features)
                        cap_x[lname] = xf
                        x_sc = xf * (1.0 + lmod.delta_in.detach()) if lmod.delta_in is not None else xf
                        cap_zbase[lname] = F.linear(x_sc, lmod.weight_deq.detach(), None)
                    return _hook
                hooks.append(layer.register_forward_hook(_make_cap(name, layer)))
            try:
                student(x_train)
            finally:
                for h in hooks:
                    h.remove()

        # Exact softmax-Hessian square-root GGN probes for S_l (+ orthogonal nullspace mean anchor)
        t_val = max(1e-3, float(self.config.temperature))
        k_probes = max(1, int(self.config.kfac_ggn_probes))
        lmse_w = float(self.config.logit_mse_weight)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        for _ in range(k_probes):
            probe_y: dict[str, Any] = {}
            p_hooks = []
            for name, layer in layers:
                def _make_y(lname: str):
                    def _hook(_m: Any, _inp: tuple[Any, ...], out: Any) -> None:
                        if out.requires_grad:
                            out.retain_grad()
                        probe_y[lname] = out
                    return _hook
                p_hooks.append(layer.register_forward_hook(_make_y(name)))
            try:
                s_logits = student(x_train)
                p_s = F.softmax((s_logits.detach().float() / t_val), dim=-1)
                sqrt_p = p_s.sqrt()
                v = torch.randn(p_s.shape, generator=gen, dtype=torch.float32).to(device=p_s.device)
                v_tilde = sqrt_p * v - p_s * (sqrt_p * v).sum(dim=-1, keepdim=True)
                if lmse_w > 0.0:
                    vocab_dim = float(max(1, int(s_logits.shape[-1])))
                    w_scalar = torch.randn(p_s.shape[:-1] + (1,), generator=gen, dtype=torch.float32).to(device=p_s.device)
                    v_tilde = v_tilde + (math.sqrt(2.0 * lmse_w) / vocab_dim) * w_scalar
                n_logits = float(max(1, int(s_logits.reshape(-1, s_logits.shape[-1]).shape[0])))
                pseudo = (s_logits.float() * v_tilde).sum()
                pseudo.backward()
                # Clear parameter grads produced by pseudo-loss
                for _, layer in layers:
                    for p in layer.adapter_parameters():
                        p.grad = None
                for name, layer in layers:
                    yo = probe_y.get(name)
                    if yo is None or yo.grad is None:
                        continue
                    u = yo.grad.detach().to(torch.float64).reshape(-1, layer.out_features)
                    s_acc[name].add_((u.t() @ u) / (n_logits * float(k_probes)))
            finally:
                for h in p_hooks:
                    h.remove()

        out: dict[str, dict[str, Any]] = {}
        for name, layer in layers:
            xf64 = cap_x[name].to(torch.float64)
            zb64 = cap_zbase[name].to(torch.float64)
            t_n = float(max(1, int(xf64.shape[0])))
            out[name] = {
                "A": (xf64.t() @ xf64) / t_n,
                "Cz": (zb64.t() @ zb64) / t_n,
                "S": s_acc[name],
            }
        return out

    def _run_kfac(
        self,
        student: Any,
        layers: Sequence[tuple[str, Any]],
        x_train: Any,
        teacher_train_logits: Any,
        oos_gate: OOSValidationGate,
    ) -> tuple[list[float], dict[str, dict[str, Any]] | None, float]:
        """Run Kronecker-Factored Fisher Natural Gradient with KL trust region & OOS best-state tracking."""
        torch = _torch()
        cfg = self.config
        damp = float(cfg.kfac_damping)
        ema = float(cfg.kfac_ema)
        wd = float(cfg.weight_decay)

        ema_factors: dict[str, dict[str, Any]] = {}
        inv_factors: dict[str, dict[str, Any]] = {}
        train_history: list[float] = []

        best_val_kl = float(oos_gate.current_metrics["kl"])
        best_val_top1 = float(oos_gate.current_metrics["top1_agreement"])
        best_val_cos = float(oos_gate.current_metrics["logit_cosine"])
        best_snaps: dict[str, dict[str, Any]] | None = None

        for step in range(int(cfg.steps)):
            # 1. Refresh K-FAC Kronecker factors (A_l, S_l, C_z) periodically with EMA smoothing
            if step % int(cfg.kfac_inv_every) == 0:
                fresh = self._compute_kfac_factors(
                    student,
                    layers,
                    x_train,
                    teacher_train_logits,
                    seed=int(cfg.seed) + step * 73,
                )
                for name, layer in layers:
                    if name not in ema_factors:
                        ema_factors[name] = fresh[name]
                    else:
                        for k in ("A", "Cz", "S"):
                            ema_factors[name][k] = ema * ema_factors[name][k] + (1.0 - ema) * fresh[name][k]
                    a_m = ema_factors[name]["A"]
                    s_m = ema_factors[name]["S"]
                    cz_m = ema_factors[name]["Cz"]
                    # Martens-Grosse pi-balanced Tikhonov damping across Kronecker factors (S, A)
                    s_tr = max(float(torch.trace(s_m).item()) / float(max(1, s_m.shape[0])), 1e-4)
                    a_tr = max(float(torch.trace(a_m).item()) / float(max(1, a_m.shape[0])), 1e-4)
                    pi_bal = math.sqrt(max(s_tr, 1e-6) / max(a_tr, 1e-6))
                    damp_sqrt = math.sqrt(max(damp, 1e-6))
                    inv_factors[name] = {
                        "A": a_m,
                        "S": s_m,
                        "A_inv": _invert_spd_damped(a_m, damp, abs_floor=damp_sqrt / max(pi_bal, 1e-2)),
                        "S_inv": _invert_spd_damped(s_m, damp, abs_floor=damp_sqrt * max(pi_bal, 1e-2)),
                        "F_dout_inv": _invert_spd_damped(s_m * cz_m, damp, abs_floor=damp),
                    }
                    if layer.delta_in is not None:
                        w_eff = layer.weight_deq.detach().to(torch.float64)
                        if layer.delta_out is not None:
                            w_eff = w_eff * (1.0 + layer.delta_out.detach().to(torch.float64)).unsqueeze(1)
                        wsw = w_eff.t() @ s_m @ w_eff
                        inv_factors[name]["F_din_inv"] = _invert_spd_damped(wsw * a_m, damp, abs_floor=damp)

            # 2. Exact forward + backward KL (+ orthogonal softmax-nullspace mean anchor) w.r.t. adapters only
            for _, layer in layers:
                for p in layer.adapter_parameters():
                    p.grad = None

            s_logits = student(x_train)
            kl_loss = kl_divergence_logits(teacher_train_logits, s_logits, temperature=cfg.temperature)
            lmse_w = float(cfg.logit_mse_weight)
            if lmse_w > 0.0:
                mean_shift = (s_logits.float() - teacher_train_logits.float()).mean(dim=-1)
                obj_loss = kl_loss + lmse_w * mean_shift.pow(2).mean()
            else:
                obj_loss = kl_loss
            train_kl = float(kl_loss.item())
            train_obj = float(obj_loss.item())
            train_history.append(train_kl)
            if not math.isfinite(train_obj):
                break
            obj_loss.backward()

            # 3. Compute exact K-FAC preconditioned natural gradient direction for every adapter param
            nat_steps: list[tuple[Any, Any]] = []
            fisher_inner = 0.0

            with torch.no_grad():
                for name, layer in layers:
                    fac = inv_factors[name]
                    s_m = fac["S"]
                    a_m = fac["A"]
                    s_inv = fac["S_inv"]
                    a_inv = fac["A_inv"]

                    if layer.bias_corr is not None and layer.bias_corr.grad is not None:
                        g = layer.bias_corr.grad.to(torch.float64) + wd * layer.bias_corr.to(torch.float64)
                        ng = s_inv @ g
                        fisher_inner += float(torch.dot(g, ng).item())
                        nat_steps.append((layer.bias_corr, ng))

                    if layer.delta_out is not None and layer.delta_out.grad is not None:
                        g = layer.delta_out.grad.to(torch.float64) + wd * layer.delta_out.to(torch.float64)
                        ng = fac["F_dout_inv"] @ g
                        fisher_inner += float(torch.dot(g, ng).item())
                        nat_steps.append((layer.delta_out, ng))

                    if layer.delta_in is not None and layer.delta_in.grad is not None:
                        g = layer.delta_in.grad.to(torch.float64) + wd * layer.delta_in.to(torch.float64)
                        ng = fac["F_din_inv"] @ g
                        fisher_inner += float(torch.dot(g, ng).item())
                        nat_steps.append((layer.delta_in, ng))

                    if (
                        layer.u_factor is not None
                        and layer.v_factor is not None
                        and layer.u_factor.grad is not None
                        and layer.v_factor.grad is not None
                    ):
                        u64 = layer.u_factor.detach().to(torch.float64)
                        v64 = layer.v_factor.detach().to(torch.float64)
                        g_u = layer.u_factor.grad.to(torch.float64) + wd * u64
                        g_v = layer.v_factor.grad.to(torch.float64) + wd * v64

                        # Exact rank-r Kronecker blocks: A_V = V A V^T, S_U = U^T S U
                        av_inv = _invert_spd_damped(v64 @ a_m @ v64.t(), damp, abs_floor=math.sqrt(max(damp, 1e-6)))
                        su_inv = _invert_spd_damped(u64.t() @ s_m @ u64, damp, abs_floor=math.sqrt(max(damp, 1e-6)))

                        ng_u = s_inv @ g_u @ av_inv
                        ng_v = su_inv @ g_v @ a_inv
                        fisher_inner += float((g_u * ng_u).sum().item()) + float((g_v * ng_v).sum().item())
                        nat_steps.append((layer.u_factor, ng_u))
                        nat_steps.append((layer.v_factor, ng_v))

                # Martens-Grosse KL trust-region step size
                lr_eff = float(cfg.lr)
                if fisher_inner > 1e-12 and float(cfg.trust_region_kl) > 0.0:
                    tr_lr = math.sqrt((2.0 * float(cfg.trust_region_kl)) / fisher_inner)
                    lr_eff = min(lr_eff, tr_lr)

                # Backtracking line-search on train objective for guaranteed numerical stability
                saved_vals = [p.detach().clone() for p, _ in nat_steps]
                applied = False
                for scale_try in (1.0, 0.5, 0.25, 0.1, 0.03, 0.01):
                    for (p, ng), old_v in zip(nat_steps, saved_vals):
                        p.copy_(old_v - (lr_eff * scale_try) * ng.to(dtype=p.dtype))
                    s_try = student(x_train)
                    cand_kl_t = kl_divergence_logits(teacher_train_logits, s_try, temperature=cfg.temperature)
                    cand_obj = float(
                        (
                            cand_kl_t + lmse_w * (s_try.float() - teacher_train_logits.float()).mean(dim=-1).pow(2).mean()
                            if lmse_w > 0.0
                            else cand_kl_t
                        ).item()
                    )
                    if math.isfinite(cand_obj) and cand_obj <= train_obj + 1e-8:
                        applied = True
                        break
                if not applied:
                    for (p, _), old_v in zip(nat_steps, saved_vals):
                        p.copy_(old_v)

            # 4. Periodic OOS validation check (with FP16 deploy quantization preview) so we never overfit!
            if ((step + 1) % max(1, int(cfg.eval_every)) == 0) or (step == int(cfg.steps) - 1):
                cur_snaps = {name: layer.snapshot_adapter_state() for name, layer in layers}
                for _, layer in layers:
                    layer.quantize_adapters_fp16_()
                val_m = evaluate_kl_metrics(
                    student,
                    oos_gate.x_val,
                    oos_gate.teacher_val_logits,
                    temperature=oos_gate.config.temperature,
                )
                if (
                    val_m["all_finite"]
                    and val_m["kl"] < best_val_kl - float(oos_gate.config.min_kl_improvement)
                    and val_m["top1_agreement"] >= float(oos_gate.current_metrics["top1_agreement"]) - float(oos_gate.config.max_top1_drop) - 1e-12
                    and val_m["logit_cosine"] >= float(oos_gate.current_metrics["logit_cosine"]) - float(oos_gate.config.max_cosine_drop) - 1e-12
                ):
                    best_val_kl = float(val_m["kl"])
                    best_val_top1 = float(val_m["top1_agreement"])
                    best_val_cos = float(val_m["logit_cosine"])
                    best_snaps = {name: layer.snapshot_adapter_state() for name, layer in layers}
                # Restore FP32 working weights for remaining K-FAC steps
                for name, layer in layers:
                    layer.restore_adapter_state(cur_snaps[name])

        final_train_kl = evaluate_kl_metrics(
            student, x_train, teacher_train_logits, temperature=cfg.temperature
        )["kl"]
        train_history.append(final_train_kl)
        _ = (best_val_top1, best_val_cos)
        return train_history, best_snaps, final_train_kl

    def _run_mezo(
        self,
        student: Any,
        layers: Sequence[tuple[str, Any]],
        x_train: Any,
        teacher_train_logits: Any,
        oos_gate: OOSValidationGate,
    ) -> tuple[list[float], dict[str, dict[str, Any]] | None, float, bool]:
        """Run strictly zero-autograd, O(1)-memory curvature-adaptive monotonic MeZO SPSA."""
        torch = _torch()
        cfg = self.config
        eps = float(cfg.mezo_eps)
        k_probes = max(1, int(cfg.mezo_probes_per_step))
        max_step = float(cfg.mezo_max_step)

        # Build parameter groups: layer-wise block cycling shrinks effective dimension P_block!
        if cfg.mezo_layerwise:
            # Output layer first, then backward; cycle spectral affine + U before V (skip V while U == 0!)
            groups: list[tuple[list[Any], Any | None]] = []
            for _, layer in reversed(layers):
                aff = [p for p in (layer.delta_out, layer.bias_corr, layer.delta_in) if p is not None]
                if aff:
                    groups.append((aff, None))
                if layer.u_factor is not None:
                    groups.append(([layer.u_factor], None))
                if layer.v_factor is not None:
                    groups.append(([layer.v_factor], layer.u_factor))
        else:
            all_p = [p for _, layer in layers for p in layer.adapter_parameters()]
            groups = [(all_p, None)] if all_p else []

        if not groups:
            cur_kl = evaluate_kl_metrics(student, x_train, teacher_train_logits, temperature=cfg.temperature)["kl"]
            return [cur_kl], None, cur_kl, True

        train_history: list[float] = []
        zero_autograd_ok = True
        best_val_kl = float(oos_gate.current_metrics["kl"])
        best_snaps: dict[str, dict[str, Any]] | None = None

        lmse_w = float(cfg.logit_mse_weight)

        def _mezo_eval() -> tuple[float, float]:
            s_out = student(x_train)
            kl_v = float(kl_divergence_logits(teacher_train_logits, s_out, temperature=cfg.temperature).item())
            if lmse_w > 0.0:
                shift_v = float((s_out.float() - teacher_train_logits.float()).mean(dim=-1).pow(2).mean().item())
                return kl_v + lmse_w * shift_v, kl_v
            return kl_v, kl_v

        with torch.no_grad():
            if torch.is_grad_enabled():
                zero_autograd_ok = False
            cur_obj, cur_kl = _mezo_eval()
            train_history.append(cur_kl)

            grp_cursor = 0
            for step in range(int(cfg.steps)):
                params: list[Any] | None = None
                for _ in range(len(groups)):
                    cand_p, dep_u = groups[grp_cursor % len(groups)]
                    grp_cursor += 1
                    if dep_u is not None and float(dep_u.abs().max().item()) == 0.0:
                        continue
                    params = cand_p
                    break
                if params is None:
                    params = groups[0][0]
                seed_coeffs: list[tuple[int, float]] = []
                curv_sum = 0.0
                best_single: tuple[float, float, int, float] | None = None  # (obj, kl, seed, signed_eps)

                for p_idx in range(k_probes):
                    probe_seed = int(cfg.seed) + step * 1009 + p_idx * 31
                    _perturb_params_inplace_seed(params, probe_seed, +eps)
                    obj_p, kl_p = _mezo_eval()
                    _perturb_params_inplace_seed(params, probe_seed, -2.0 * eps)
                    obj_m, kl_m = _mezo_eval()
                    # Restore exact base point (zero parameter copies!)
                    _perturb_params_inplace_seed(params, probe_seed, +eps)

                    g_k = (obj_p - obj_m) / (2.0 * eps)
                    h_k = max(0.0, (obj_p - 2.0 * cur_obj + obj_m) / (eps * eps))
                    seed_coeffs.append((probe_seed, g_k / float(k_probes)))
                    curv_sum += h_k / float(k_probes)

                    if obj_p < cur_obj and kl_p <= cur_kl and (best_single is None or obj_p < best_single[0]):
                        best_single = (obj_p, kl_p, probe_seed, +eps)
                    if obj_m < cur_obj and kl_m <= cur_kl and (best_single is None or obj_m < best_single[0]):
                        best_single = (obj_m, kl_m, probe_seed, -eps)

                # Optimal curvature-adaptive step along aggregated SPSA direction d = (1/K) sum g_k z_k:
                # E[g^T d] / E[d^T H d] ~= K / mean(h_k)
                g_rms = math.sqrt(sum(c * c for _, c in seed_coeffs) + 1e-24)
                alpha_base = float(k_probes) / max(curv_sum, 1e-2)
                alpha_base = min(alpha_base, max_step / max(g_rms, 1e-6))

                # Strictly monotonic 1D seed-replayed line search (ZERO extra parameter memory!)
                cur_offset = 0.0
                accepted_step = False
                for mult in (1.0, 0.5, 0.25, 0.1):
                    target_offset = -alpha_base * mult
                    _apply_multi_seed_combo_inplace(params, seed_coeffs, target_offset - cur_offset)
                    cur_offset = target_offset
                    cand_obj, cand_kl = _mezo_eval()
                    if math.isfinite(cand_obj) and cand_obj < cur_obj and cand_kl <= cur_kl:
                        cur_obj = cand_obj
                        cur_kl = cand_kl
                        accepted_step = True
                        break

                if not accepted_step:
                    # Revert aggregated move exactly back to 0.0
                    _apply_multi_seed_combo_inplace(params, seed_coeffs, -cur_offset)
                    # Fallback to strictly improving single probe if any existed
                    if best_single is not None and best_single[0] < cur_obj and best_single[1] <= cur_kl:
                        _perturb_params_inplace_seed(params, best_single[2], best_single[3])
                        cur_obj = best_single[0]
                        cur_kl = best_single[1]

                train_history.append(cur_kl)

                # Verify zero autograd graph materialized on any parameter
                for p in student.parameters():
                    if p.grad is not None:
                        zero_autograd_ok = False

                if ((step + 1) % max(1, int(cfg.eval_every)) == 0) or (step == int(cfg.steps) - 1):
                    val_m = evaluate_kl_metrics(
                        student,
                        oos_gate.x_val,
                        oos_gate.teacher_val_logits,
                        temperature=oos_gate.config.temperature,
                    )
                    if (
                        val_m["all_finite"]
                        and val_m["kl"] < best_val_kl - float(oos_gate.config.min_kl_improvement)
                        and val_m["top1_agreement"] >= float(oos_gate.current_metrics["top1_agreement"]) - float(oos_gate.config.max_top1_drop) - 1e-12
                        and val_m["logit_cosine"] >= float(oos_gate.current_metrics["logit_cosine"]) - float(oos_gate.config.max_cosine_drop) - 1e-12
                    ):
                        best_val_kl = float(val_m["kl"])
                        best_snaps = {name: layer.snapshot_adapter_state() for name, layer in layers}

        return train_history, best_snaps, cur_kl, zero_autograd_ok

    def heal_model(
        self,
        student: Any,
        *,
        x_train: Any,
        teacher_train_logits: Any,
        oos_gate: OOSValidationGate,
        layer_names: Sequence[str] | None = None,
    ) -> Stage2HealSummary:
        """Enable adapters on frozen quantized weights and optimize via K-FAC or zero-autograd MeZO."""
        all_layers = discover_e8_layers(student)
        if layer_names is not None:
            allow = set(layer_names)
            layers = [(n, m) for n, m in all_layers if n in allow]
        else:
            layers = list(all_layers)

        if not layers:
            raise ValueError("No E8QuantizedLinear layers found in student model for Stage 2 healing")

        # Freeze all non-adapter parameters cleanly (base quantized weights remain strictly frozen!)
        for p in student.parameters():
            p.requires_grad_(False)

        pre_stage2_snaps = {name: layer.snapshot_adapter_state() for name, layer in layers}
        val_before_m = dict(oos_gate.current_metrics)
        train_before = evaluate_kl_metrics(
            student, x_train, teacher_train_logits, temperature=self.config.temperature
        )["kl"]

        # Capture layer input activations once (no_grad) for optimal spectral V initialization
        init_acts = self._capture_layer_inputs_no_grad(student, layers, x_train)
        for idx, (name, layer) in enumerate(layers):
            if not layer.adapter_enabled:
                layer.enable_adapter(
                    rank=self.config.rank,
                    enable_row_scale=self.config.enable_row_scale,
                    enable_col_scale=self.config.enable_col_scale,
                    enable_bias_corr=self.config.enable_bias_corr,
                    calibration_inputs=init_acts.get(name),
                    seed=int(self.config.seed) + idx * 53,
                )
            for p in layer.adapter_parameters():
                p.requires_grad_(self.config.optimizer == "kfac")

        zero_autograd_verified = False
        if self.config.optimizer == "kfac":
            train_hist, best_snaps, train_after = self._run_kfac(
                student, layers, x_train, teacher_train_logits, oos_gate
            )
            monotonic_train = all(
                train_hist[i + 1] <= train_hist[i] + 1e-6 for i in range(len(train_hist) - 1)
            )
        else:
            train_hist, best_snaps, train_after, zero_autograd_verified = self._run_mezo(
                student, layers, x_train, teacher_train_logits, oos_gate
            )
            monotonic_train = all(
                train_hist[i + 1] <= train_hist[i] + 1e-12 for i in range(len(train_hist) - 1)
            )

        # Restore best OOS-generalizing iterate if found during training, snap to deployable FP16,
        # and run the official Stage 3 OOS Gate (with automatic per-layer selective rollback if joint fails!).
        if best_snaps is not None:
            for name, layer in layers:
                layer.restore_adapter_state(best_snaps[name])
        for _, layer in layers:
            layer.quantize_adapters_fp16_()

        trained_snaps = {name: layer.snapshot_adapter_state() for name, layer in layers}
        accepted, _decision, _ = oos_gate.evaluate_candidate(
            student,
            stage=f"stage2_{self.config.optimizer}",
            layer_name="__all_layers__",
            round_idx=0,
            flips_applied=0,
        )
        if not accepted:
            # Joint commit overfit on at least one layer -> reset all layers and gate per-layer commits
            # (from output layer backward) so generalizing layers are kept and overfitting layers roll back!
            for name, layer in layers:
                layer.restore_adapter_state(pre_stage2_snaps[name])
            any_layer_accepted = False
            for name, layer in reversed(layers):
                # Re-attach adapter shell before restoring trained FP16 snapshot
                if not layer.adapter_enabled:
                    layer.enable_adapter(
                        rank=self.config.rank,
                        enable_row_scale=self.config.enable_row_scale,
                        enable_col_scale=self.config.enable_col_scale,
                        enable_bias_corr=self.config.enable_bias_corr,
                        calibration_inputs=init_acts.get(name),
                        seed=int(self.config.seed),
                    )
                layer.restore_adapter_state(trained_snaps[name])
                if self.config.optimizer == "mezo":
                    for p in layer.adapter_parameters():
                        p.requires_grad_(False)
                l_acc, _, _ = oos_gate.evaluate_candidate(
                    student,
                    stage=f"stage2_{self.config.optimizer}",
                    layer_name=name,
                    round_idx=1,
                    flips_applied=0,
                )
                if l_acc:
                    any_layer_accepted = True
                else:
                    layer.restore_adapter_state(pre_stage2_snaps[name])
            accepted = any_layer_accepted

        val_after_m = dict(oos_gate.current_metrics)
        total_w = sum(layer.out_features * layer.in_features for _, layer in layers)
        adapter_bytes = sum(layer.adapter_bytes(dtype_bytes=2) for _, layer in layers)
        adapter_bpw = (8.0 * float(adapter_bytes)) / float(max(1, total_w))
        kl_red_pct = (
            100.0 * (val_before_m["kl"] - val_after_m["kl"]) / max(1e-12, val_before_m["kl"])
        )

        return Stage2HealSummary(
            optimizer=str(self.config.optimizer),
            rank=int(self.config.rank),
            steps_run=int(self.config.steps),
            adapter_bytes=int(adapter_bytes),
            adapter_overhead_bpw=round(float(adapter_bpw), 6),
            zero_autograd_verified=bool(zero_autograd_verified),
            monotonic_train_kl=bool(monotonic_train),
            train_kl_before=float(train_before),
            train_kl_after=float(train_after) if accepted else float(train_before),
            train_kl_history=[round(float(v), 8) for v in train_hist],
            val_kl_before=float(val_before_m["kl"]),
            val_kl_after=float(val_after_m["kl"]),
            val_kl_reduction_pct=round(float(kl_red_pct), 4),
            val_top1_before=float(val_before_m["top1_agreement"]),
            val_top1_after=float(val_after_m["top1_agreement"]),
            val_cosine_before=float(val_before_m["logit_cosine"]),
            val_cosine_after=float(val_after_m["logit_cosine"]),
            accepted=bool(accepted),
            rolled_back=bool(not accepted),
        )


# =============================================================================
# 9. Unified 3-Stage Orchestrator (`LatticeVoronoiKLHealer`)
# =============================================================================


class LatticeVoronoiKLHealer:
    """Unified 3-Stage Wave 29B Post-Quantization Learner.

    Executes:
      - Stage 3 Split: Disjoint Train / Held-Out Validation partition.
      - Stage 1: Zero-byte discrete E8 Voronoi lattice flipping (`DiscreteE8VoronoiFlipper`).
      - Stage 2: K-FAC Fisher Natural Gradient or zero-autograd MeZO healing (`NaturalGradientE8Healer`).
      - Stage 3 Certificate: Auditable `KLHealingCertificate` with monotonic OOS verification.
    """

    def __init__(
        self,
        *,
        stage1_config: VoronoiFlipConfig | None = None,
        stage2_config: NaturalGradientHealConfig | None = None,
        oos_config: OOSGateConfig | None = None,
    ) -> None:
        self.stage1_config = stage1_config if stage1_config is not None else VoronoiFlipConfig()
        self.stage2_config = stage2_config if stage2_config is not None else NaturalGradientHealConfig()
        self.oos_config = oos_config if oos_config is not None else OOSGateConfig()
        self.stage1_config.validate()
        self.stage2_config.validate()
        self.oos_config.validate()

    def heal(
        self,
        student: Any,
        calibration_inputs: Any,
        *,
        teacher_model: Any | None = None,
        teacher_logits: Any | None = None,
        val_inputs: Any | None = None,
        val_teacher_logits: Any | None = None,
        run_stage1: bool = True,
        run_stage2: bool = True,
        layer_names: Sequence[str] | None = None,
    ) -> tuple[Any, KLHealingCertificate]:
        """Run full 3-stage post-quantization KL healing and return `(student, KLHealingCertificate)`."""
        torch = _torch()
        t0 = time.perf_counter()

        if teacher_model is None and teacher_logits is None:
            raise ValueError("Provide either teacher_model or teacher_logits")
        if not bool(torch.isfinite(calibration_inputs).all().item()):
            raise ValueError("calibration_inputs contains NaN or Inf")

        # Resolve Train / Held-Out Validation split
        if val_inputs is not None:
            x_train = calibration_inputs.detach()
            x_val = val_inputs.detach()
            if not bool(torch.isfinite(x_val).all().item()):
                raise ValueError("val_inputs contains NaN or Inf")
            if teacher_logits is not None:
                t_train = teacher_logits.detach()
            else:
                with torch.no_grad():
                    t_train = teacher_model(x_train).detach()
            if val_teacher_logits is not None:
                t_val = val_teacher_logits.detach()
            elif teacher_model is not None:
                with torch.no_grad():
                    t_val = teacher_model(x_val).detach()
            else:
                raise ValueError("When passing val_inputs without teacher_model, pass val_teacher_logits too")
        else:
            n_total = int(calibration_inputs.shape[0])
            train_idx, val_idx = split_train_val_indices(
                n_total,
                val_fraction=self.oos_config.val_fraction,
                min_val_samples=self.oos_config.min_val_samples,
                seed=self.oos_config.seed,
            )
            idx_tr = torch.tensor(train_idx, dtype=torch.long, device=calibration_inputs.device)
            idx_va = torch.tensor(val_idx, dtype=torch.long, device=calibration_inputs.device)
            x_train = calibration_inputs.index_select(0, idx_tr).detach()
            x_val = calibration_inputs.index_select(0, idx_va).detach()
            if teacher_logits is not None:
                if int(teacher_logits.shape[0]) != n_total:
                    raise ValueError(
                        f"teacher_logits batch dim {int(teacher_logits.shape[0])} != calibration_inputs {n_total}"
                    )
                t_train = teacher_logits.index_select(0, idx_tr).detach()
                t_val = teacher_logits.index_select(0, idx_va).detach()
            else:
                with torch.no_grad():
                    t_train = teacher_model(x_train).detach()
                    t_val = teacher_model(x_val).detach()

        if not bool(torch.isfinite(t_train).all().item()):
            raise ValueError("Training teacher logits contain NaN or Inf")
        if not bool(torch.isfinite(t_val).all().item()):
            raise ValueError("Validation teacher logits contain NaN or Inf")

        layers = discover_e8_layers(student)
        if not layers:
            raise ValueError("Student model contains no E8QuantizedLinear layers")

        e8_modes = sorted({str(m.e8_mode) for _, m in layers})
        e8_mode_label = e8_modes[0] if len(e8_modes) == 1 else ",".join(e8_modes)
        total_weights = sum(m.out_features * m.in_features for _, m in layers)
        base_bytes = sum(m.base_total_bytes for _, m in layers)

        # Stage 3: Initialize OOS Generalization Gate
        oos_gate = OOSValidationGate(x_val=x_val, teacher_val_logits=t_val, config=self.oos_config)
        base_m = oos_gate.initialize(student)

        # Stage 1: Discrete E8 Voronoi Lattice Flipping (0 extra bytes!)
        s1_summary: Stage1FlipSummary | None = None
        if run_stage1 and int(self.stage1_config.num_rounds) > 0:
            flipper = DiscreteE8VoronoiFlipper(self.stage1_config)
            s1_summary = flipper.flip_model(
                student,
                x_train=x_train,
                teacher_train_logits=t_train,
                oos_gate=oos_gate,
                layer_names=layer_names,
            )

        s1_m = dict(oos_gate.current_metrics)
        s1_kl_red = 100.0 * (base_m["kl"] - s1_m["kl"]) / max(1e-12, base_m["kl"])
        s1_flips = s1_summary.total_flips if s1_summary is not None else 0
        s1_extra_bytes = s1_summary.extra_bytes if s1_summary is not None else 0
        s1_valid_e8 = s1_summary.all_valid_e8_points if s1_summary is not None else True
        s1_zero_ag = s1_summary.zero_autograd_verified if s1_summary is not None else False

        # Stage 2: K-FAC Natural Gradient or Zero-Autograd MeZO Spectral Affine + Rank-r Healing
        s2_summary: Stage2HealSummary | None = None
        if run_stage2 and int(self.stage2_config.steps) > 0:
            healer = NaturalGradientE8Healer(self.stage2_config)
            s2_summary = healer.heal_model(
                student,
                x_train=x_train,
                teacher_train_logits=t_train,
                oos_gate=oos_gate,
                layer_names=layer_names,
            )

        final_m = dict(oos_gate.current_metrics)
        total_kl_red = 100.0 * (base_m["kl"] - final_m["kl"]) / max(1e-12, base_m["kl"])
        top1_gain = float(final_m["top1_agreement"]) - float(base_m["top1_agreement"])
        cos_gain = float(final_m["logit_cosine"]) - float(base_m["logit_cosine"])

        s2_bytes = s2_summary.adapter_bytes if s2_summary is not None else 0
        s2_bpw = s2_summary.adapter_overhead_bpw if s2_summary is not None else 0.0
        s2_zero_ag = s2_summary.zero_autograd_verified if s2_summary is not None else False

        accepted_steps = sum(1 for d in oos_gate.decisions if d.accepted)
        rolled_back_steps = sum(1 for d in oos_gate.decisions if d.rolled_back)

        # Verify strict OOS monotonicity across every accepted decision
        monotonic_oos = True
        prev_kl = float(base_m["kl"])
        for d in oos_gate.decisions:
            if d.accepted:
                if d.val_kl_after > prev_kl + 1e-12:
                    monotonic_oos = False
                prev_kl = d.val_kl_after
            else:
                if abs(d.val_kl_after - prev_kl) > 1e-12:
                    monotonic_oos = False

        passed = bool(
            final_m["all_finite"]
            and monotonic_oos
            and s1_extra_bytes == 0
            and s1_valid_e8
            and (final_m["kl"] < base_m["kl"] - float(self.oos_config.min_kl_improvement))
            and (total_kl_red >= float(self.oos_config.required_kl_reduction_pct))
            and (final_m["top1_agreement"] >= base_m["top1_agreement"] - float(self.oos_config.max_top1_drop) - 1e-12)
            and (final_m["logit_cosine"] >= base_m["logit_cosine"] - float(self.oos_config.max_cosine_drop) - 1e-12)
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cert = KLHealingCertificate(
            version=VERSION,
            passed=passed,
            e8_mode=e8_mode_label,
            stage1_grad_mode=str(self.stage1_config.grad_mode),
            stage2_optimizer=str(self.stage2_config.optimizer),
            n_train_samples=int(x_train.shape[0]),
            n_val_samples=int(x_val.shape[0]),
            total_weights=int(total_weights),
            base_compressed_bytes=int(base_bytes),
            stage1_extra_bytes=int(s1_extra_bytes),
            stage2_adapter_bytes=int(s2_bytes),
            stage2_overhead_bpw=round(float(s2_bpw), 6),
            baseline_val_kl=round(float(base_m["kl"]), 8),
            baseline_val_top1_agreement=round(float(base_m["top1_agreement"]), 6),
            baseline_val_logit_cosine=round(float(base_m["logit_cosine"]), 6),
            stage1_val_kl=round(float(s1_m["kl"]), 8),
            stage1_val_top1_agreement=round(float(s1_m["top1_agreement"]), 6),
            stage1_val_logit_cosine=round(float(s1_m["logit_cosine"]), 6),
            stage1_kl_reduction_pct=round(float(s1_kl_red), 4),
            stage1_total_flips=int(s1_flips),
            final_val_kl=round(float(final_m["kl"]), 8),
            final_val_top1_agreement=round(float(final_m["top1_agreement"]), 6),
            final_val_logit_cosine=round(float(final_m["logit_cosine"]), 6),
            total_kl_reduction_pct=round(float(total_kl_red), 4),
            top1_agreement_gain=round(float(top1_gain), 6),
            cosine_gain=round(float(cos_gain), 6),
            accepted_steps=int(accepted_steps),
            rolled_back_steps=int(rolled_back_steps),
            monotonic_oos_verified=bool(monotonic_oos),
            zero_autograd_stage1_verified=bool(s1_zero_ag),
            zero_autograd_stage2_verified=bool(s2_zero_ag),
            all_valid_e8_points=bool(s1_valid_e8),
            elapsed_ms=round(float(elapsed_ms), 3),
            stage1_summary=s1_summary,
            stage2_summary=s2_summary,
            layer_decisions=list(oos_gate.decisions),
            rollback_reasons=list(oos_gate.rollback_reasons),
            certificate_sha256="",
        )
        payload = cert.to_json().encode("utf-8")
        cert.certificate_sha256 = hashlib.sha256(payload).hexdigest()
        return student, cert


__all__ = [
    "VERSION",
    "E8_ROOT_COUNT",
    "SUPPORTED_E8_MODES",
    "SUPPORTED_GRAD_MODES",
    "SUPPORTED_STAGE2_OPTIMIZERS",
    "VoronoiFlipConfig",
    "NaturalGradientHealConfig",
    "OOSGateConfig",
    "LayerGateDecision",
    "Stage1FlipSummary",
    "Stage2HealSummary",
    "KLHealingCertificate",
    "estimate_healing_overhead",
    "split_train_val_indices",
    "build_e8_240_roots",
    "e8_root_generator_offsets",
    "verify_e8_voronoi_roundtrip",
    "unpack_e8_lattice_state",
    "repack_e8_lattice_codes",
    "weight_grad_to_lattice_grad",
    "activations_to_lattice_blocks",
    "kl_divergence_logits",
    "flat_cosine_similarity",
    "evaluate_kl_metrics",
    "get_e8_quantized_linear_class",
    "E8QuantizedLinear",
    "discover_e8_layers",
    "compress_model_to_e8",
    "OOSValidationGate",
    "DiscreteE8VoronoiFlipper",
    "NaturalGradientE8Healer",
    "LatticeVoronoiKLHealer",
]
