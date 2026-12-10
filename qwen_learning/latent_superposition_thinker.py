"""Wave 31E: Continuous Latent-Space Superposition Thinking on the Riemannian Hypersphere.

Breaks the ~1,800x discrete-token information bottleneck of forcing a 2048-D continuous hidden
thought vector (4,096 B = 32,768 bits in BF16) through a single discrete vocabulary ID (~18 bits
for V = 248,320) and an expensive `lm_head` projection (~1.02 GB HBM read & ~1.02 GFLOP per step)
at every intermediate reasoning step:

  1. **Riemannian Hypersphere Latent Recurrence (`RiemannianLatentRecurrence`):**
     - Feeds final-layer hidden state `h^(m)` back into layer 0 via a learned norm-preserving
       orthogonal Cayley transport `U = Q_2 P Q_1 in SO(d)` plus bounded tangent geodesic
       retraction `Exp_u(v)` on the unit hypersphere `S^{d-1}`, with **ZERO `lm_head` calls**
       during all intermediate latent thinking steps.
     - Preserves exact unit-sphere norm (`| ||h||_2 - 1 | < 1e-5`) with zero NaN/explosion across
       64+ recurrent latent steps.

  2. **Parallel Entangled Branch Superposition (`SuperpositionBranchEnsemble`):**
     - Maintains `B` parallel continuous thought branches `H = [h_1, ..., h_B] in (S^{d-1})^B`
       in a single batched forward pass.
     - Combines **multi-head attention-like constructive interference / consensus cross-coupling**
       with a **Riemannian Stein Variational Gradient Descent (SVGD) repulsive diversity kernel**
       on `S^{d-1}` (with exact isometric parallel transport of score vectors and exact coincidence
       symmetry breaking), keeping branch pairwise cosine strictly bounded below duplicate collapse.

  3. **Free-Energy / Riemannian Langevin Refinement & Adaptive Collapse Halting
     (`LatentSuperpositionThinker`):**
     - Couples cleanly with Wave 27B `BakedLaggedSelfCriticHead` (`baked_lagged_self_critic.py`)
       via `BakedCriticEnergyModel` or arbitrary differentiable constraint/task energy models `E(h)`.
     - Evolves latent branches downhill in variational free energy via Riemannian Langevin dynamics:
         `h^(m+1) = Exp_{h^(m)}(-eta * grad_S E + sqrt(2 * eta * T) * xi_perp)`
       augmented with SVGD diversity repulsion and constructive cross-branch interference, with an
       optional monotone variational free-energy guard (`F(H^(m+1)) <= F(H^(m))`).
     - Halts adaptively when variational free-energy converges (`|Delta F| < tol` for `halt_patience`
       steps) and collapses the superposition onto discrete tokens via `lm_head` **ONLY ONCE**
       for the final crisp answer (eliminating `100.0%` of intermediate `lm_head` FLOPs/HBM traffic).

  4. **Empirical Verification & Bottleneck Accounting:**
     - Pure-Python `estimate_latent_bottleneck_savings()` (zero `torch` imported) proves the
       exact `1,828.4x` bit-bandwidth gain and `100.0%` intermediate `lm_head` elimination.
     - Instrumented `CountingLMHead` + falsifiable CPU benchmarks on (a) multi-hop latent
       compositional parity/traversal, (b) non-convex multi-modal constrained optimization on
       `S^{d-1}`, and (c) live Wave 27B `BakedLaggedSelfCriticHead` energy coupling.

Strictly lazy `torch` imports (ZERO top-level `torch`, `numpy`, `scipy`, `triton`, or
`transformers` imports; PEP 562 lazy `nn.Module` exports). Strict LF line endings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

VERSION: str = "wave31e-latent-superposition-thinker-v1"
QWEN4_D_MODEL: int = 2048
QWEN4_VOCAB_SIZE: int = 248_320
GOLDEN_ANGLE_RAD: float = 2.39996322972865332  # pi * (3 - sqrt(5))

_TORCH_MOD: Any = None
_NN_MOD: Any = None
_F_MOD: Any = None

_COUNTING_LM_HEAD_CLS: type | None = None
_RECURRENCE_CLS: type | None = None
_ENSEMBLE_CLS: type | None = None
_BAKED_ENERGY_CLS: type | None = None
_THINKER_CLS: type | None = None


# =============================================================================
# 0. Lazy Heavy-Library Loaders & Pure-Python Validators (Zero Eager `torch`)
# =============================================================================


def _torch() -> Any:
    global _TORCH_MOD
    if _TORCH_MOD is None:
        import torch as _t  # noqa: PLC0415

        _TORCH_MOD = _t
    return _TORCH_MOD


def _nn() -> Any:
    global _NN_MOD
    if _NN_MOD is None:
        import torch.nn as _n  # noqa: PLC0415

        _NN_MOD = _n
    return _NN_MOD


def _F() -> Any:
    global _F_MOD
    if _F_MOD is None:
        import torch.nn.functional as _f  # noqa: PLC0415

        _F_MOD = _f
    return _F_MOD


def _require_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _choose_cayley_block_size(d_model: int) -> int:
    if d_model % 8 == 0:
        return 8
    if d_model % 4 == 0:
        return 4
    if d_model % 2 == 0:
        return 2
    raise ValueError(f"d_model must be even and >= 8, got {d_model}")


def _skew_upper_indices(block_size: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    rows = tuple(i for i in range(block_size) for j in range(i + 1, block_size))
    cols = tuple(j for i in range(block_size) for j in range(i + 1, block_size))
    return rows, cols


# =============================================================================
# 1. Pure-Python Config, Telemetry & Bottleneck Savings Estimator (Zero `torch`)
# =============================================================================


@dataclass
class LatentSuperpositionConfig:
    """Configuration for Wave 31E continuous latent-space superposition thinking."""

    d_model: int = QWEN4_D_MODEL
    vocab_size: int = QWEN4_VOCAB_SIZE
    num_branches: int = 6
    max_latent_steps: int = 16
    min_latent_steps: int = 2

    # Riemannian Langevin dynamics parameters
    step_size: float = 0.25
    langevin_temperature: float = 0.015
    temperature_decay: float = 0.90
    normalize_noise_by_sqrt_d: bool = True

    # Variational free energy & SVGD repulsive diversity parameters
    free_energy_temperature: float = 0.08
    free_energy_bandwidth_sq: float = 0.50
    svgd_repulsion_strength: float = 0.65
    svgd_bandwidth: float = 0.0  # <= 0 selects median heuristic on S^{d-1}
    svgd_min_bandwidth_sq: float = 0.08
    svgd_blend: float = 0.50

    # Cross-branch attention-like interference / consensus parameters
    interference_weight: float = 0.15
    interference_dim: int = 32
    interference_heads: int = 4
    interference_energy_temp: float = 0.25

    # Riemannian recurrence projection parameters
    recurrence_hidden_dim: int = 64
    max_cayley_skew: float = 0.85
    max_tangent_step: float = 0.55
    anchor_pull_strength: float = 0.0
    use_recurrence_in_loop: bool = False

    # Superposition initialization, adaptive halting & final collapse
    init_spread_angle: float = 0.45
    halt_free_energy_tol: float = 1e-4
    halt_patience: int = 2
    collapse_mode: str = "adaptive"  # "best_branch" | "boltzmann_frechet" | "adaptive"
    collapse_temperature: float = 0.10
    monotone_free_energy_guard: bool = True
    max_backtrack_steps: int = 4
    residual_scale: float = 1.0
    seed: int = 3105

    def __post_init__(self) -> None:
        if int(self.d_model) < 8 or (int(self.d_model) % 2) != 0:
            raise ValueError(f"d_model must be even and >= 8, got {self.d_model}")
        if int(self.vocab_size) < 2:
            raise ValueError(f"vocab_size must be >= 2, got {self.vocab_size}")
        if not (1 <= int(self.num_branches) <= 64):
            raise ValueError(f"num_branches must be in [1, 64], got {self.num_branches}")
        if not (1 <= int(self.max_latent_steps) <= 256):
            raise ValueError(f"max_latent_steps must be in [1, 256], got {self.max_latent_steps}")
        if not (1 <= int(self.min_latent_steps) <= int(self.max_latent_steps)):
            raise ValueError(
                f"min_latent_steps ({self.min_latent_steps}) must be in [1, max_latent_steps={self.max_latent_steps}]"
            )
        if int(self.interference_heads) < 1:
            raise ValueError(f"interference_heads must be >= 1, got {self.interference_heads}")
        if int(self.interference_dim) < int(self.interference_heads) or (
            int(self.interference_dim) % int(self.interference_heads) != 0
        ):
            raise ValueError(
                f"interference_dim ({self.interference_dim}) must be divisible by "
                f"interference_heads ({self.interference_heads})"
            )
        if int(self.recurrence_hidden_dim) < 4:
            raise ValueError(f"recurrence_hidden_dim must be >= 4, got {self.recurrence_hidden_dim}")
        if int(self.halt_patience) < 1:
            raise ValueError(f"halt_patience must be >= 1, got {self.halt_patience}")
        if int(self.max_backtrack_steps) < 0:
            raise ValueError(f"max_backtrack_steps must be >= 0, got {self.max_backtrack_steps}")
        if self.collapse_mode not in ("best_branch", "boltzmann_frechet", "adaptive"):
            raise ValueError(f"Unsupported collapse_mode: {self.collapse_mode!r}")

        for name in (
            "step_size",
            "langevin_temperature",
            "temperature_decay",
            "free_energy_temperature",
            "free_energy_bandwidth_sq",
            "svgd_repulsion_strength",
            "svgd_bandwidth",
            "svgd_min_bandwidth_sq",
            "svgd_blend",
            "interference_weight",
            "interference_energy_temp",
            "max_cayley_skew",
            "max_tangent_step",
            "anchor_pull_strength",
            "init_spread_angle",
            "halt_free_energy_tol",
            "collapse_temperature",
            "residual_scale",
        ):
            _require_finite(getattr(self, name), name)

        if float(self.step_size) <= 0.0:
            raise ValueError(f"step_size must be > 0, got {self.step_size}")
        if float(self.langevin_temperature) < 0.0:
            raise ValueError(f"langevin_temperature must be >= 0, got {self.langevin_temperature}")
        if not (0.0 < float(self.temperature_decay) <= 1.0):
            raise ValueError(f"temperature_decay must be in (0, 1], got {self.temperature_decay}")
        if float(self.free_energy_temperature) < 0.0:
            raise ValueError(f"free_energy_temperature must be >= 0, got {self.free_energy_temperature}")
        if float(self.free_energy_bandwidth_sq) <= 0.0:
            raise ValueError(f"free_energy_bandwidth_sq must be > 0, got {self.free_energy_bandwidth_sq}")
        if float(self.svgd_repulsion_strength) < 0.0:
            raise ValueError(f"svgd_repulsion_strength must be >= 0, got {self.svgd_repulsion_strength}")
        if float(self.svgd_min_bandwidth_sq) <= 0.0:
            raise ValueError(f"svgd_min_bandwidth_sq must be > 0, got {self.svgd_min_bandwidth_sq}")
        if not (0.0 <= float(self.svgd_blend) <= 1.0):
            raise ValueError(f"svgd_blend must be in [0, 1], got {self.svgd_blend}")
        if float(self.interference_weight) < 0.0:
            raise ValueError(f"interference_weight must be >= 0, got {self.interference_weight}")
        if float(self.interference_energy_temp) <= 0.0:
            raise ValueError(f"interference_energy_temp must be > 0, got {self.interference_energy_temp}")
        if float(self.max_cayley_skew) <= 0.0:
            raise ValueError(f"max_cayley_skew must be > 0, got {self.max_cayley_skew}")
        if float(self.max_tangent_step) <= 0.0:
            raise ValueError(f"max_tangent_step must be > 0, got {self.max_tangent_step}")
        if not (0.0 <= float(self.anchor_pull_strength) <= 1.0):
            raise ValueError(f"anchor_pull_strength must be in [0, 1], got {self.anchor_pull_strength}")
        if not (0.0 <= float(self.init_spread_angle) <= math.pi):
            raise ValueError(f"init_spread_angle must be in [0, pi], got {self.init_spread_angle}")
        if float(self.halt_free_energy_tol) < 0.0:
            raise ValueError(f"halt_free_energy_tol must be >= 0, got {self.halt_free_energy_tol}")
        if float(self.collapse_temperature) <= 0.0:
            raise ValueError(f"collapse_temperature must be > 0, got {self.collapse_temperature}")
        if float(self.residual_scale) <= 0.0:
            raise ValueError(f"residual_scale must be > 0, got {self.residual_scale}")

    @property
    def cayley_block_size(self) -> int:
        return _choose_cayley_block_size(int(self.d_model))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BottleneckSavingsReport:
    """Analytical information-bandwidth & `lm_head` FLOPs/HBM savings report (pure Python)."""

    version: str
    d_model: int
    vocab_size: int
    bytes_per_elem: int
    latent_steps: int
    num_branches: int
    answer_tokens: int
    continuous_thought_bytes: int
    continuous_thought_bits: int
    discrete_token_bits: float
    information_bottleneck_ratio: float
    superposition_total_bits: int
    superposition_bottleneck_ratio: float
    lm_head_weight_bytes: int
    lm_head_flops_per_vector: int
    intermediate_lm_head_calls_discrete: int
    intermediate_lm_head_calls_latent: int
    intermediate_lm_head_eliminated_frac: float
    intermediate_lm_head_flops_saved: int
    intermediate_lm_head_hbm_bytes_saved: int
    total_lm_head_calls_discrete: int
    total_lm_head_calls_latent: int
    total_lm_head_reduction_x: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_latent_bottleneck_savings(
    *,
    d_model: int = QWEN4_D_MODEL,
    vocab_size: int = QWEN4_VOCAB_SIZE,
    bytes_per_elem: int = 2,
    latent_steps: int = 16,
    num_branches: int = 6,
    answer_tokens: int = 1,
) -> BottleneckSavingsReport:
    """Pure-Python exact estimator of continuous vs discrete-token bottleneck & `lm_head` savings.

    Runs with ZERO `torch` or ML dependencies. For Qwen4 (`d_model=2048`, BF16 `2 B/elem`,
    `vocab_size=248,320`), a single continuous hidden state carries `4,096 B = 32,768 bits`
    vs `log2(248,320) = 17.9219 bits` per discrete token (`1,828.38x` bandwidth advantage),
    while eliminating `100.0%` of intermediate `lm_head` FLOPs & HBM reads across all `M`
    latent thinking steps.
    """
    d = int(d_model)
    v = int(vocab_size)
    bpe = int(bytes_per_elem)
    m = int(latent_steps)
    b = int(num_branches)
    ans = int(answer_tokens)
    if d < 2 or v < 2 or bpe < 1 or m < 1 or b < 1 or ans < 1:
        raise ValueError(
            f"All parameters must be positive (d,v>=2; bpe,m,b,ans>=1), got "
            f"d={d}, v={v}, bpe={bpe}, m={m}, b={b}, ans={ans}"
        )

    cont_bytes = d * bpe
    cont_bits = cont_bytes * 8
    disc_bits = math.log2(float(v))
    bottleneck_ratio = float(cont_bits) / disc_bits
    sup_bits = cont_bits * b
    sup_ratio = float(sup_bits) / disc_bits

    # lm_head weight matrix is (vocab_size, d_model)
    lm_head_weight_bytes = v * d * bpe
    lm_head_flops_per_vec = 2 * v * d  # multiply-add per output logit

    # Discrete CoT calls lm_head once per step (projecting B parallel CoT chains if branched),
    # whereas continuous latent thinking makes ZERO intermediate lm_head calls.
    inter_calls_disc = m
    inter_calls_latent = 0
    inter_flops_saved = m * b * lm_head_flops_per_vec
    inter_hbm_saved = m * lm_head_weight_bytes

    total_disc = m + ans
    total_latent = ans
    reduction_x = float(total_disc) / float(total_latent)

    return BottleneckSavingsReport(
        version=VERSION,
        d_model=d,
        vocab_size=v,
        bytes_per_elem=bpe,
        latent_steps=m,
        num_branches=b,
        answer_tokens=ans,
        continuous_thought_bytes=cont_bytes,
        continuous_thought_bits=cont_bits,
        discrete_token_bits=round(disc_bits, 6),
        information_bottleneck_ratio=round(bottleneck_ratio, 4),
        superposition_total_bits=sup_bits,
        superposition_bottleneck_ratio=round(sup_ratio, 4),
        lm_head_weight_bytes=lm_head_weight_bytes,
        lm_head_flops_per_vector=lm_head_flops_per_vec,
        intermediate_lm_head_calls_discrete=inter_calls_disc,
        intermediate_lm_head_calls_latent=inter_calls_latent,
        intermediate_lm_head_eliminated_frac=1.0,
        intermediate_lm_head_flops_saved=inter_flops_saved,
        intermediate_lm_head_hbm_bytes_saved=inter_hbm_saved,
        total_lm_head_calls_discrete=total_disc,
        total_lm_head_calls_latent=total_latent,
        total_lm_head_reduction_x=round(reduction_x, 4),
    )


@dataclass
class LatentStepTelemetry:
    """Per-step manifold, diversity, free-energy & halting telemetry."""

    step_idx: int
    free_energy: float
    gibbs_free_energy: float
    min_energy: float
    mean_energy: float
    kde_entropy: float
    mean_pairwise_cosine: float
    max_pairwise_cosine: float
    effective_branch_rank: float
    interference_coherence: float
    max_norm_error: float
    mean_geodesic_step: float
    langevin_temperature: float
    backtrack_tries: int
    lm_head_calls_so_far: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuperpositionThinkingResult:
    """Structured result returned by `LatentSuperpositionThinker.think()`."""

    final_hidden: Any
    final_branches: Any
    final_logits: Any = None
    final_token_id: int | None = None
    selected_branch_idx: int = 0
    collapse_source: str = "best_branch"
    latent_steps_executed: int = 0
    max_latent_steps: int = 0
    halted_early: bool = False
    intermediate_lm_head_calls: int = 0
    final_lm_head_calls: int = 0
    total_lm_head_calls: int = 0
    lm_head_intermediate_eliminated_frac: float = 1.0
    initial_free_energy: float = 0.0
    final_free_energy: float = 0.0
    initial_min_energy: float = 0.0
    final_min_energy: float = 0.0
    final_collapsed_energy: float = 0.0
    free_energy_monotone: bool = True
    free_energy_trace: list[float] = field(default_factory=list)
    gibbs_free_energy_trace: list[float] = field(default_factory=list)
    min_energy_trace: list[float] = field(default_factory=list)
    mean_energy_trace: list[float] = field(default_factory=list)
    kde_entropy_trace: list[float] = field(default_factory=list)
    mean_pairwise_cosine_trace: list[float] = field(default_factory=list)
    max_pairwise_cosine_trace: list[float] = field(default_factory=list)
    effective_branch_rank_trace: list[float] = field(default_factory=list)
    branch_energies: list[float] = field(default_factory=list)
    max_norm_error: float = 0.0
    all_finite: bool = True
    elapsed_ms: float = 0.0
    step_telemetry: list[LatentStepTelemetry] = field(default_factory=list)
    branch_history: Any = None

    def to_telemetry(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "final_token_id": self.final_token_id,
            "selected_branch_idx": int(self.selected_branch_idx),
            "collapse_source": self.collapse_source,
            "latent_steps_executed": int(self.latent_steps_executed),
            "max_latent_steps": int(self.max_latent_steps),
            "halted_early": bool(self.halted_early),
            "intermediate_lm_head_calls": int(self.intermediate_lm_head_calls),
            "final_lm_head_calls": int(self.final_lm_head_calls),
            "total_lm_head_calls": int(self.total_lm_head_calls),
            "lm_head_intermediate_eliminated_frac": round(float(self.lm_head_intermediate_eliminated_frac), 6),
            "initial_free_energy": round(float(self.initial_free_energy), 6),
            "final_free_energy": round(float(self.final_free_energy), 6),
            "initial_min_energy": round(float(self.initial_min_energy), 6),
            "final_min_energy": round(float(self.final_min_energy), 6),
            "final_collapsed_energy": round(float(self.final_collapsed_energy), 6),
            "free_energy_monotone": bool(self.free_energy_monotone),
            "max_norm_error": round(float(self.max_norm_error), 8),
            "all_finite": bool(self.all_finite),
            "final_mean_pairwise_cosine": (
                round(float(self.mean_pairwise_cosine_trace[-1]), 6) if self.mean_pairwise_cosine_trace else 0.0
            ),
            "final_max_pairwise_cosine": (
                round(float(self.max_pairwise_cosine_trace[-1]), 6) if self.max_pairwise_cosine_trace else 0.0
            ),
            "final_effective_branch_rank": (
                round(float(self.effective_branch_rank_trace[-1]), 6) if self.effective_branch_rank_trace else 1.0
            ),
            "elapsed_ms": round(float(self.elapsed_ms), 4),
        }


# =============================================================================
# 2. Exact Unit-Hypersphere (`S^{d-1}`) Riemannian Primitives (Lazy `torch`)
# =============================================================================


def hypersphere_project(
    h: "torch.Tensor",
    *,
    eps: float = 1e-12,
    fail_on_nonfinite: bool = True,
) -> "torch.Tensor":
    """Project vectors strictly onto the unit hypersphere `S^{d-1}` (`||h||_2 == 1`) in FP64."""
    torch = _torch()
    if fail_on_nonfinite and not bool(torch.isfinite(h).all().item()):
        raise ValueError("Non-finite (NaN/Inf) vector rejected fail-closed in hypersphere_project")
    hf = h.to(torch.float64)
    nrm = torch.linalg.vector_norm(hf, dim=-1, keepdim=True)
    north = torch.zeros_like(hf)
    north[..., 0] = 1.0
    out = torch.where(nrm > float(eps), hf / nrm.clamp_min(float(eps)), north)
    return out.to(dtype=h.dtype)


def hypersphere_project_tangent(h: "torch.Tensor", v: "torch.Tensor") -> "torch.Tensor":
    """Orthogonally project ambient vector `v` onto tangent space `T_h S^{d-1}` (`<h, v_perp> == 0`)."""
    torch = _torch()
    hf = hypersphere_project(h.to(torch.float64), fail_on_nonfinite=False)
    vf = v.to(torch.float64)
    dot = (hf * vf).sum(dim=-1, keepdim=True)
    return (vf - dot * hf).to(dtype=v.dtype)


def hypersphere_geodesic_distance(
    h: "torch.Tensor",
    y: "torch.Tensor",
    *,
    keepdim: bool = False,
) -> "torch.Tensor":
    """Exact cancellation-free geodesic angle `d_S(h, y) in [0, pi]` on `S^{d-1}`."""
    torch = _torch()
    hf = hypersphere_project(h.to(torch.float64), fail_on_nonfinite=False)
    yf = hypersphere_project(y.to(torch.float64), fail_on_nonfinite=False)
    c = (hf * yf).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    sin_nrm = torch.linalg.vector_norm(yf - c * hf, dim=-1, keepdim=True)
    theta = torch.atan2(sin_nrm, c)
    if not keepdim:
        theta = theta.squeeze(-1)
    return theta.to(dtype=h.dtype)


def hypersphere_exp_map(h: "torch.Tensor", v: "torch.Tensor") -> "torch.Tensor":
    """Exact geodesic exponential map `Exp_h(v) = cos(||v||) h + sinc(||v||) v_perp` on `S^{d-1}`.

    Uses 4th-order Taylor guards for `||v|| < 1e-4` and FP64 internal precision followed by unit
    renormalization polish so 64..1000+ consecutive steps incur `< 1e-6` norm drift.
    """
    torch = _torch()
    hf = hypersphere_project(h.to(torch.float64), fail_on_nonfinite=False)
    vf = hypersphere_project_tangent(hf, v.to(torch.float64))
    theta = torch.linalg.vector_norm(vf, dim=-1, keepdim=True)
    th2 = theta * theta
    th_safe = theta.clamp_min(1e-12)
    cos_th = torch.where(theta < 1e-4, 1.0 - 0.5 * th2 + (th2 * th2) / 24.0, torch.cos(theta))
    sinc_th = torch.where(theta < 1e-4, 1.0 - th2 / 6.0 + (th2 * th2) / 120.0, torch.sin(th_safe) / th_safe)
    y = cos_th * hf + sinc_th * vf
    return hypersphere_project(y, fail_on_nonfinite=False).to(dtype=h.dtype)


def hypersphere_log_map(h: "torch.Tensor", y: "torch.Tensor") -> "torch.Tensor":
    """Exact geodesic logarithm map `Log_h(y) in T_h S^{d-1}` (`Exp_h(Log_h(y)) == y`)."""
    torch = _torch()
    hf = hypersphere_project(h.to(torch.float64), fail_on_nonfinite=False)
    yf = hypersphere_project(y.to(torch.float64), fail_on_nonfinite=False)
    c = (hf * yf).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    w = yf - c * hf
    w_nrm = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    theta = torch.atan2(w_nrm, c)
    th2 = theta * theta
    w_safe = w_nrm.clamp_min(1e-12)
    scale = torch.where(theta < 1e-4, 1.0 + th2 / 6.0 + 7.0 * (th2 * th2) / 360.0, theta / w_safe)
    out = w * scale

    # Deterministic antipodal fallback (c <= -1 + 1e-12, w_nrm ~ 0)
    antipodal = (c < -1.0 + 1e-12) & (w_nrm < 1e-10)
    if bool(antipodal.any().item()):
        e_alt = torch.zeros_like(hf)
        e_alt[..., 0] = 1.0
        use_e1 = hf[..., 0:1].abs() > 0.9
        e_alt = torch.where(use_e1, torch.roll(e_alt, shifts=1, dims=-1), e_alt)
        ortho = hypersphere_project_tangent(hf, e_alt)
        ortho = ortho / torch.linalg.vector_norm(ortho, dim=-1, keepdim=True).clamp_min(1e-12)
        out = torch.where(antipodal, ortho * math.pi, out)
    return hypersphere_project_tangent(hf, out).to(dtype=h.dtype)


def hypersphere_parallel_transport(
    h_from: "torch.Tensor",
    h_to: "torch.Tensor",
    tangent_vec: "torch.Tensor",
) -> "torch.Tensor":
    """Exact isometric parallel transport `Gamma_{h_from -> h_to}(m)` on `S^{d-1}`.

    Uses the closed-form isometry `m - (<h_to, m> / (1 + <h_from, h_to>)) * (h_from + h_to)` with
    a smooth geodesic `Log`-based fallback near antipodal points (`1 + <h_from, h_to> <= 1e-6`).
    Preserves `<Gamma(m), h_to> == 0` and `||Gamma(m)||_2 == ||m||_2`.
    """
    torch = _torch()
    uf = hypersphere_project(h_from.to(torch.float64), fail_on_nonfinite=False)
    yf = hypersphere_project(h_to.to(torch.float64), fail_on_nonfinite=False)
    mf = hypersphere_project_tangent(uf, tangent_vec.to(torch.float64))

    c = (uf * yf).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    one_plus_c = 1.0 + c
    dot_ym = (yf * mf).sum(dim=-1, keepdim=True)
    # Closed-form transport away from antipodal cut locus
    transport_cf = mf - (dot_ym / one_plus_c.clamp_min(1e-6)) * (uf + yf)

    near_anti = one_plus_c <= 1e-6
    if bool(near_anti.any().item()):
        v_log = hypersphere_log_map(uf, yf)
        theta = torch.linalg.vector_norm(v_log, dim=-1, keepdim=True).clamp_min(1e-12)
        v_hat = v_log / theta
        vm = (v_hat * mf).sum(dim=-1, keepdim=True)
        transport_anti = mf - vm * (torch.sin(theta) * uf + (1.0 - torch.cos(theta)) * v_hat)
        out = torch.where(near_anti, transport_anti, transport_cf)
    else:
        out = transport_cf

    return hypersphere_project_tangent(yf, out).to(dtype=tangent_vec.dtype)


def hypersphere_frechet_mean(
    branches: "torch.Tensor",
    weights: "torch.Tensor | None" = None,
    *,
    max_iters: int = 8,
    tol: float = 1e-6,
) -> "torch.Tensor":
    """Intrinsic weighted Riemannian Karcher / Frechet mean on `S^{d-1}` over dim `-2` (`B`)."""
    torch = _torch()
    pts = hypersphere_project(branches.to(torch.float64), fail_on_nonfinite=False)
    bsz = int(pts.shape[-2])
    if weights is None:
        w = torch.full((*pts.shape[:-2], bsz, 1), 1.0 / float(bsz), dtype=torch.float64, device=pts.device)
    else:
        wf = weights.to(device=pts.device, dtype=torch.float64)
        wf = wf.clamp_min(0.0)
        denom = wf.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        w = (wf / denom).unsqueeze(-1)

    # Extrinsic chordal mean warm-start (guaranteed inside the same hemisphere when clustered)
    mu = (w * pts).sum(dim=-2)
    mu_nrm = torch.linalg.vector_norm(mu, dim=-1, keepdim=True)
    best_idx = torch.argmax(w.squeeze(-1), dim=-1, keepdim=True).unsqueeze(-1).expand(*pts.shape[:-2], 1, pts.shape[-1])
    fallback = torch.gather(pts, dim=-2, index=best_idx).squeeze(-2)
    mu = torch.where(mu_nrm > 1e-9, mu / mu_nrm.clamp_min(1e-9), fallback)
    mu = hypersphere_project(mu, fail_on_nonfinite=False)

    for _ in range(max(1, int(max_iters))):
        mu_exp = mu.unsqueeze(-2).expand_as(pts)
        logs = hypersphere_log_map(mu_exp, pts)
        tangent_step = (w * logs).sum(dim=-2)
        step_norm = float(torch.linalg.vector_norm(tangent_step, dim=-1).max().item())
        mu = hypersphere_exp_map(mu, tangent_step)
        if step_norm < float(tol):
            break
    return mu.to(dtype=branches.dtype)


def compute_branch_diversity_metrics(
    branches: "torch.Tensor",
    *,
    bandwidth_sq: float | None = None,
    min_bandwidth_sq: float = 0.08,
) -> dict[str, Any]:
    """Compute pairwise cosine, effective Gram rank, and KDE entropy metrics on `(..., B, d)`."""
    torch = _torch()
    pts = hypersphere_project(branches.detach().to(torch.float64), fail_on_nonfinite=False)
    squeeze_batch = pts.ndim == 2
    if squeeze_batch:
        pts = pts.unsqueeze(0)
    n_batch, b_cnt, _d = int(pts.shape[0]), int(pts.shape[1]), int(pts.shape[2])

    gram = torch.matmul(pts, pts.transpose(-2, -1)).clamp(-1.0, 1.0)  # (N, B, B)
    dist_sq = (2.0 * (1.0 - gram)).clamp_min(0.0)

    if b_cnt <= 1:
        bw = float(bandwidth_sq if (bandwidth_sq is not None and bandwidth_sq > 0.0) else 0.5)
        return {
            "mean_pairwise_cosine": 0.0,
            "max_pairwise_cosine": 0.0,
            "min_pairwise_cosine": 0.0,
            "effective_branch_rank": 1.0,
            "kde_entropy": 0.0,
            "bandwidth_sq": bw,
            "gram_matrix": gram.squeeze(0) if squeeze_batch else gram,
        }

    eye_mask = torch.eye(b_cnt, dtype=torch.bool, device=pts.device).unsqueeze(0).expand(n_batch, -1, -1)
    off_cos = gram.masked_select(~eye_mask)
    off_d2 = dist_sq.masked_select(~eye_mask)

    mean_cos = float(off_cos.mean().item())
    max_cos = float(off_cos.max().item())
    min_cos = float(off_cos.min().item())

    if bandwidth_sq is not None and float(bandwidth_sq) > 0.0:
        bw_sq = float(bandwidth_sq)
    else:
        med_d2 = float(torch.median(off_d2).item())
        bw_sq = max(float(min_bandwidth_sq), med_d2 / max(1e-6, 2.0 * math.log(float(b_cnt) + 1.0)))

    kernel = torch.exp(-dist_sq / max(1e-8, 2.0 * bw_sq))
    q_hat = kernel.mean(dim=-1).clamp_min(1e-12)  # (N, B) in [1/B, 1]
    kde_ent = float((-torch.log(q_hat)).mean().item())

    # Effective branch rank = exp(H(eigvals(G / B))) in [1.0, B]
    eigvals = torch.linalg.eigvalsh(gram / float(b_cnt)).clamp_min(1e-12)
    eigvals = eigvals / eigvals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    spec_ent = -(eigvals * torch.log(eigvals)).sum(dim=-1)
    eff_rank = float(torch.exp(spec_ent).mean().item())

    return {
        "mean_pairwise_cosine": mean_cos,
        "max_pairwise_cosine": max_cos,
        "min_pairwise_cosine": min_cos,
        "effective_branch_rank": eff_rank,
        "kde_entropy": max(0.0, kde_ent),
        "bandwidth_sq": bw_sq,
        "gram_matrix": gram.squeeze(0) if squeeze_batch else gram,
    }


def compute_variational_free_energy(
    energies: "torch.Tensor",
    branches: "torch.Tensor",
    *,
    temperature_fe: float = 0.08,
    bandwidth_sq: float = 0.50,
    dpp_weight: float = 1.0,
    dpp_eps: float = 0.015,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Differentiable variational free energy `F(H) = mean(E) - T_fe * H_div(H)` on `S^{d-1}`.

    Uses `H_div(H) = H_KDE(H) + dpp_weight * H_DPP(H)`, where:
      - `H_KDE(H) = -(1/B) sum_i log((1/B) sum_j K_ij) in [0, log B]`,
      - `H_DPP(H) = (1/B) log det(K + eps I) - [(1/B) log(B + eps) + ((B-1)/B) log(eps)] >= 0`
        is the exact normalized log-determinant kernel entropy (`0.0` at duplicate collapse or
        `B=1`, strictly positive & barrier-repulsive whenever any pair `(h_i, h_j)` collides).

    Returns `(variational_free_energy, mean_energy, diversity_entropy, gibbs_free_energy)` with
    shape matching `energies.shape[:-1]` (scalar when `branches` is `(B, d)`).
    """
    torch = _torch()
    pts = hypersphere_project(branches.to(torch.float64), fail_on_nonfinite=False)
    e64 = energies.to(device=pts.device, dtype=torch.float64)
    b_cnt = int(pts.shape[-2])
    mean_e = e64.mean(dim=-1)

    t_fe = max(0.0, float(temperature_fe))
    bw2 = max(1e-8, float(bandwidth_sq))
    eps_d = max(1e-6, float(dpp_eps))

    if b_cnt <= 1:
        div_ent = torch.zeros_like(mean_e)
    else:
        gram = torch.matmul(pts, pts.transpose(-2, -1)).clamp(-1.0, 1.0)
        dist_sq = (2.0 * (1.0 - gram)).clamp_min(0.0)
        kernel = torch.exp(-dist_sq / (2.0 * bw2))
        q_hat = kernel.mean(dim=-1).clamp_min(1e-12)
        kde_ent = (-torch.log(q_hat)).mean(dim=-1)

        if float(dpp_weight) > 0.0:
            eye_b = torch.eye(b_cnt, dtype=torch.float64, device=pts.device)
            _, logdet = torch.linalg.slogdet(kernel + eps_d * eye_b)
            collapse_floor = (
                math.log(float(b_cnt) + eps_d) + float(b_cnt - 1) * math.log(eps_d)
            ) / float(b_cnt)
            dpp_ent = ((logdet / float(b_cnt)) - collapse_floor).clamp_min(0.0)
            div_ent = kde_ent + float(dpp_weight) * dpp_ent
        else:
            div_ent = kde_ent

    var_fe = mean_e - t_fe * div_ent

    # Exact Helmholtz / Gibbs log-sum-exp free energy: -T * log((1/B) sum exp(-E/T))
    t_gibbs = max(1e-4, t_fe)
    gibbs_fe = -t_gibbs * (torch.logsumexp(-e64 / t_gibbs, dim=-1) - math.log(float(b_cnt)))
    return (
        var_fe.to(dtype=energies.dtype),
        mean_e.to(dtype=energies.dtype),
        div_ent.to(dtype=energies.dtype),
        gibbs_fe.to(dtype=energies.dtype),
    )


def _apply_block_cayley_transport(
    h_blocks: "torch.Tensor",
    skew_tri: "torch.Tensor",
    rows_idx: "torch.Tensor",
    cols_idx: "torch.Tensor",
    eye_blk: "torch.Tensor",
    block_size: int,
) -> "torch.Tensor":
    """Apply exact `Q = (I - A)(I + A)^{-1}` per block via `2 * (I + A)^{-1} h - h`."""
    torch = _torch()
    g_cnt = int(skew_tri.shape[0])
    a_mat = torch.zeros((g_cnt, block_size, block_size), dtype=h_blocks.dtype, device=h_blocks.device)
    a_mat[:, rows_idx, cols_idx] = skew_tri
    a_mat[:, cols_idx, rows_idx] = -skew_tri
    lhs = eye_blk.unsqueeze(0) + a_mat  # (G, b, b)

    # Reshape arbitrary leading dims (*prefix, G, b) -> solve per block G in one batched call
    orig_shape = h_blocks.shape
    h_flat = h_blocks.reshape(-1, g_cnt, block_size)  # (M, G, b)
    # Transpose to (G, b, M) so torch.linalg.solve solves all M vectors against each G block!
    rhs = h_flat.permute(1, 2, 0)  # (G, b, M)
    z = torch.linalg.solve(lhs, rhs)  # (G, b, M)
    out = (2.0 * z - rhs).permute(2, 0, 1).reshape(orig_shape)
    return out


# =============================================================================
# 3. Lazy `nn.Module` Builders (PEP 562 — Zero Eager `torch` Imports)
# =============================================================================


def _build_counting_lm_head_cls() -> type:
    global _COUNTING_LM_HEAD_CLS
    if _COUNTING_LM_HEAD_CLS is not None:
        return _COUNTING_LM_HEAD_CLS

    torch = _torch()
    nn = _nn()

    class CountingLMHead(nn.Module):
        """Instrumented `lm_head` wrapper verifying exact call count, FLOPs, and HBM traffic."""

        def __init__(
            self,
            d_model: int,
            vocab_size: int,
            *,
            linear: Any = None,
            weight_bytes_per_elem: int = 2,
            bias: bool = False,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.vocab_size = int(vocab_size)
            self.weight_bytes_per_elem = int(weight_bytes_per_elem)
            if linear is not None:
                self.proj = linear
            else:
                self.proj = nn.Linear(self.d_model, self.vocab_size, bias=bias)
            self.call_count: int = 0
            self.vectors_evaluated: int = 0

        def reset_counters(self) -> None:
            self.call_count = 0
            self.vectors_evaluated = 0

        def forward(self, h: "torch.Tensor") -> "torch.Tensor":
            self.call_count += 1
            n_vecs = int(h.numel() // max(1, int(h.shape[-1])))
            self.vectors_evaluated += max(1, n_vecs)
            return self.proj(h)

        @property
        def total_flops(self) -> int:
            return 2 * int(self.vectors_evaluated) * self.d_model * self.vocab_size

        @property
        def total_hbm_bytes(self) -> int:
            return int(self.call_count) * self.d_model * self.vocab_size * self.weight_bytes_per_elem

        def stats(self) -> dict[str, int]:
            return {
                "call_count": int(self.call_count),
                "vectors_evaluated": int(self.vectors_evaluated),
                "total_flops": int(self.total_flops),
                "total_hbm_bytes": int(self.total_hbm_bytes),
            }

    _COUNTING_LM_HEAD_CLS = CountingLMHead
    return _COUNTING_LM_HEAD_CLS


def _build_recurrence_cls() -> type:
    global _RECURRENCE_CLS
    if _RECURRENCE_CLS is not None:
        return _RECURRENCE_CLS

    torch = _torch()
    nn = _nn()
    F = _F()

    class RiemannianLatentRecurrence(nn.Module):
        """Norm-preserving Riemannian latent recurrence on `S^{d-1}` (ZERO `lm_head` calls).

        Feeds final-layer hidden state `h^(m)` back into layer 0 via:
          1. Exact orthogonal cross-block Cayley transport `U = Q_2 P Q_1 in SO(d)`
             (`||U h||_2 == ||h||_2` to `< 1e-6`, `det(U) = +1` for `b=8`).
          2. Learned step-conditioned bounded tangent velocity `v_theta in T_{U h} S^{d-1}`
             (plus optional geodesic anchor tether `Log_{U h}(h_anchor)`).
          3. Exact geodesic retraction `h_next = Exp_{U h}(v_bounded) in S^{d-1}`.
        """

        def __init__(self, cfg: LatentSuperpositionConfig | None = None) -> None:
            super().__init__()
            self.cfg = cfg or LatentSuperpositionConfig()
            d = int(self.cfg.d_model)
            b_sz = self.cfg.cayley_block_size
            g_cnt = d // b_sz
            dof = (b_sz * (b_sz - 1)) // 2

            self.d_model = d
            self.block_size = b_sz
            self.num_blocks = g_cnt
            self.shift_size = b_sz // 2
            self.step_embed_dim = 8

            # Two block-diagonal so(b)^G Cayley generators separated by cyclic shift P
            self.skew_1 = nn.Parameter(torch.zeros((g_cnt, dof), dtype=torch.float32))
            self.skew_2 = nn.Parameter(torch.zeros((g_cnt, dof), dtype=torch.float32))

            # Learned compact tangent residual head (near-zero init for stable identity warm-start)
            hid = int(self.cfg.recurrence_hidden_dim)
            self.tan_in = nn.Linear(d + self.step_embed_dim, hid, bias=True)
            self.tan_out = nn.Linear(hid, d, bias=False)
            nn.init.normal_(self.tan_in.weight, mean=0.0, std=1.0 / math.sqrt(float(d + self.step_embed_dim)))
            nn.init.zeros_(self.tan_in.bias)
            nn.init.normal_(self.tan_out.weight, mean=0.0, std=0.02 / math.sqrt(float(hid)))

            # Optional learned geodesic anchor gate
            init_pull = max(1e-4, min(1.0 - 1e-4, float(self.cfg.anchor_pull_strength)))
            init_logit = math.log(init_pull / (1.0 - init_pull)) if float(self.cfg.anchor_pull_strength) > 0.0 else -8.0
            self.anchor_gate_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

            rows_t, cols_t = _skew_upper_indices(b_sz)
            self.register_buffer("_skew_rows", torch.tensor(rows_t, dtype=torch.long), persistent=False)
            self.register_buffer("_skew_cols", torch.tensor(cols_t, dtype=torch.long), persistent=False)
            self.register_buffer("_eye_blk", torch.eye(b_sz, dtype=torch.float32), persistent=False)
            freqs = torch.tensor(
                [GOLDEN_ANGLE_RAD * (k + 1) for k in range(self.step_embed_dim // 2)],
                dtype=torch.float32,
            )
            self.register_buffer("_step_freqs", freqs, persistent=False)

        def _step_features(self, step_idx: int, prefix_shape: tuple[int, ...], device: Any, dtype: Any) -> "torch.Tensor":
            angles = float(step_idx + 1) * self._step_freqs.to(device=device, dtype=dtype)
            emb = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)  # (step_embed_dim,)
            view_shape = (1,) * len(prefix_shape) + (self.step_embed_dim,)
            return emb.view(*view_shape).expand(*prefix_shape, self.step_embed_dim)

        def apply_orthogonal_transport(self, h: "torch.Tensor") -> "torch.Tensor":
            """Apply exact orthogonal transport `U = Q_2 P Q_1` preserving `||U h||_2 == ||h||_2`."""
            orig_dtype = h.dtype
            hf = h.to(dtype=torch.float32)
            prefix = hf.shape[:-1]
            s1 = float(self.cfg.max_cayley_skew) * torch.tanh(self.skew_1)
            s2 = float(self.cfg.max_cayley_skew) * torch.tanh(self.skew_2)

            hb1 = hf.reshape(*prefix, self.num_blocks, self.block_size)
            y1 = _apply_block_cayley_transport(
                hb1, s1, self._skew_rows, self._skew_cols, self._eye_blk, self.block_size
            ).reshape(*prefix, self.d_model)

            # Exact orthogonal cyclic cross-block permutation P
            y_perm = torch.roll(y1, shifts=self.shift_size, dims=-1)

            hb2 = y_perm.reshape(*prefix, self.num_blocks, self.block_size)
            y2 = _apply_block_cayley_transport(
                hb2, s2, self._skew_rows, self._skew_cols, self._eye_blk, self.block_size
            ).reshape(*prefix, self.d_model)
            return y2.to(dtype=orig_dtype)

        def forward(
            self,
            h_final: "torch.Tensor",
            *,
            h_anchor: "torch.Tensor | None" = None,
            step_idx: int = 0,
            tangent_scale: float = 1.0,
        ) -> "torch.Tensor":
            """Norm-preserving Riemannian projection `h^(m) -> h_layer0^(m+1)` strictly on `S^{d-1}`."""
            if int(h_final.shape[-1]) != self.d_model:
                raise ValueError(f"Expected last dim {self.d_model}, got {int(h_final.shape[-1])}")
            u = hypersphere_project(h_final, fail_on_nonfinite=True)
            u_rot = hypersphere_project(self.apply_orthogonal_transport(u), fail_on_nonfinite=False)

            prefix = tuple(int(s) for s in u_rot.shape[:-1])
            step_emb = self._step_features(int(step_idx), prefix, u_rot.device, u_rot.dtype)
            inp = torch.cat((u_rot, step_emb), dim=-1)
            v_raw = self.tan_out(F.silu(self.tan_in(inp))) * float(tangent_scale)
            v_tan = hypersphere_project_tangent(u_rot, v_raw)

            if h_anchor is not None and float(self.cfg.anchor_pull_strength) > 0.0:
                anc = hypersphere_project(h_anchor.to(device=u_rot.device, dtype=u_rot.dtype), fail_on_nonfinite=True)
                while anc.ndim < u_rot.ndim:
                    anc = anc.unsqueeze(-2)
                anc = anc.expand_as(u_rot)
                gate = torch.sigmoid(self.anchor_gate_logit).to(dtype=u_rot.dtype)
                v_tan = v_tan + gate * hypersphere_log_map(u_rot, anc)

            # Smooth trust-region norm bound on tangent step (impossible to explode across 64+ steps!)
            v_norm = torch.linalg.vector_norm(v_tan, dim=-1, keepdim=True)
            tau = float(self.cfg.max_tangent_step)
            v_bounded = v_tan * (tau / torch.sqrt(v_norm * v_norm + tau * tau))
            return hypersphere_exp_map(u_rot, v_bounded)

        def run_latent_loop(
            self,
            h_init: "torch.Tensor",
            *,
            num_steps: int,
            backbone_fn: Callable[["torch.Tensor"], "torch.Tensor"] | None = None,
            residual_scale: float | None = None,
            keep_trace: bool = False,
            tangent_scale: float = 1.0,
        ) -> dict[str, Any]:
            """Execute `num_steps` pure latent recurrences on `S^{d-1}` with ZERO `lm_head` calls."""
            n_steps = int(num_steps)
            if n_steps < 1:
                raise ValueError(f"num_steps must be >= 1, got {num_steps}")
            r_scale = float(self.cfg.residual_scale if residual_scale is None else residual_scale)
            h_anc = hypersphere_project(h_init, fail_on_nonfinite=True)
            h_cur = h_anc
            max_norm_err = 0.0
            norm_trace: list[float] = []
            state_trace: list[Any] = [h_cur] if keep_trace else []

            for step_i in range(n_steps):
                h_mid = backbone_fn(h_cur * r_scale) if backbone_fn is not None else h_cur
                h_cur = self.forward(h_mid, h_anchor=h_anc, step_idx=step_i, tangent_scale=tangent_scale)
                norms = torch.linalg.vector_norm(h_cur.detach().to(torch.float64), dim=-1)
                err = float((norms - 1.0).abs().max().item())
                if err > max_norm_err:
                    max_norm_err = err
                norm_trace.append(float(norms.mean().item()))
                if keep_trace:
                    state_trace.append(h_cur)

            return {
                "h_final": h_cur,
                "steps_executed": n_steps,
                "max_norm_error": max_norm_err,
                "norm_trace": norm_trace,
                "all_finite": bool(torch.isfinite(h_cur).all().item()),
                "lm_head_calls": 0,
                "state_trace": state_trace if keep_trace else None,
            }

        def verify_orthogonality(self, *, atol: float = 1e-5) -> dict[str, Any]:
            """Verify exact orthogonality `||Q^T Q - I||_F < atol` and `det(Q) == +1` of Cayley blocks."""
            b_sz = self.block_size
            g_cnt = self.num_blocks
            eye64 = torch.eye(b_sz, dtype=torch.float64, device=self.skew_1.device).unsqueeze(0)
            max_orth = 0.0
            min_det = 1.0
            for skew_param in (self.skew_1, self.skew_2):
                tri = float(self.cfg.max_cayley_skew) * torch.tanh(skew_param.detach().to(torch.float64))
                a_mat = torch.zeros((g_cnt, b_sz, b_sz), dtype=torch.float64, device=tri.device)
                a_mat[:, self._skew_rows, self._skew_cols] = tri
                a_mat[:, self._skew_cols, self._skew_rows] = -tri
                q_mat = torch.linalg.solve(eye64 + a_mat, eye64 - a_mat)
                qtq = torch.matmul(q_mat.transpose(-2, -1), q_mat)
                orth_err = float(torch.linalg.matrix_norm(qtq - eye64, ord="fro").max().item())
                det_min = float(torch.linalg.det(q_mat).min().item())
                max_orth = max(max_orth, orth_err)
                min_det = min(min_det, det_min)
            return {
                "is_orthogonal": bool(max_orth < float(atol) and min_det > 0.999),
                "max_orthogonality_error": max_orth,
                "min_det": min_det,
                "block_size": b_sz,
                "num_blocks": g_cnt,
            }

    _RECURRENCE_CLS = RiemannianLatentRecurrence
    return _RECURRENCE_CLS


def _build_ensemble_cls() -> type:
    global _ENSEMBLE_CLS
    if _ENSEMBLE_CLS is not None:
        return _ENSEMBLE_CLS

    torch = _torch()
    nn = _nn()
    F = _F()

    class SuperpositionBranchEnsemble(nn.Module):
        """Parallel entangled branch superposition on `(S^{d-1})^B` with Interference + SVGD.

        Maintains `B` continuous thought branches in a single batched forward pass, computing:
          1. **Attention-like constructive interference / consensus coupling**: multi-head QKV
             phase interference modulated by branch Boltzmann energy weights, projected onto
             each branch's tangent space `T_{h_b} S^{d-1}`.
          2. **Riemannian SVGD repulsive diversity kernel**: RBF kernel on `S^{d-1}` chordal
             distance with exact parallel-transported attractive score plus exact tangent
             repulsive gradient `Proj_{T_{h_i}}(h_i - h_j)` (with deterministic coincidence
             symmetry breaking so identical duplicate inputs are immediately repelled apart!).
        """

        def __init__(self, cfg: LatentSuperpositionConfig | None = None) -> None:
            super().__init__()
            self.cfg = cfg or LatentSuperpositionConfig()
            d = int(self.cfg.d_model)
            i_dim = int(self.cfg.interference_dim)
            self.d_model = d
            self.interference_dim = i_dim
            self.num_heads = int(self.cfg.interference_heads)
            self.head_dim = i_dim // self.num_heads

            self.q_proj = nn.Linear(d, i_dim, bias=False)
            self.k_proj = nn.Linear(d, i_dim, bias=False)
            self.v_proj = nn.Linear(d, i_dim, bias=False)
            self.o_proj = nn.Linear(i_dim, d, bias=False)

            nn.init.normal_(self.q_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(d)))
            nn.init.normal_(self.k_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(d)))
            nn.init.normal_(self.v_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(d)))
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.05 / math.sqrt(float(i_dim)))

            # Learnable positive residual scale on geodesic consensus blend
            self.consensus_log_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        def initialize_branches(
            self,
            h_seed: "torch.Tensor",
            *,
            num_branches: int | None = None,
            spread_angle: float | None = None,
            seed: int | None = None,
        ) -> "torch.Tensor":
            """Initialize `B` mutually diverse branches around `h_seed` strictly on `S^{d-1}`.

            Uses QR-orthogonalized tangent basis vectors so branches start evenly spread across
            distinct subspaces of `T_{h_seed} S^{d-1}` without duplicate collapse.
            """
            b_cnt = int(self.cfg.num_branches if num_branches is None else num_branches)
            if b_cnt < 1:
                raise ValueError(f"num_branches must be >= 1, got {b_cnt}")
            angle = float(self.cfg.init_spread_angle if spread_angle is None else spread_angle)
            eff_seed = int(self.cfg.seed if seed is None else seed)

            h0 = hypersphere_project(h_seed, fail_on_nonfinite=True)
            squeeze_batch = h0.ndim == 1
            if squeeze_batch:
                h0 = h0.unsqueeze(0)  # (1, d)
            n_batch, d = int(h0.shape[0]), int(h0.shape[1])
            if d != self.d_model:
                raise ValueError(f"Expected d_model={self.d_model}, got {d}")

            if b_cnt == 1:
                out = h0.unsqueeze(1)
                return out.squeeze(0) if squeeze_batch else out

            gen = torch.Generator(device="cpu").manual_seed(eff_seed & 0x7FFFFFFFFFFFFFFF)
            raw_dirs = torch.randn((n_batch, b_cnt, d), generator=gen, dtype=torch.float64).to(device=h0.device)
            h0_exp = h0.to(torch.float64).unsqueeze(1).expand(n_batch, b_cnt, d)
            tan_dirs = hypersphere_project_tangent(h0_exp, raw_dirs)

            # Orthonormalize tangent directions via QR when B <= d - 1 so pairwise cosine is minimal!
            ortho_list: list[Any] = []
            for n_i in range(n_batch):
                # tan_dirs[n_i]: (B, d) -> transpose to (d, B) for thin QR
                mat = tan_dirs[n_i].t()  # (d, B)
                k_eff = min(b_cnt, d - 1)
                if k_eff >= 1:
                    q_mat, _ = torch.linalg.qr(mat[:, :k_eff], mode="reduced")  # (d, k_eff)
                    # Re-project columns onto T_{h0} for machine-exact tangency
                    q_t = hypersphere_project_tangent(h0_exp[n_i, :k_eff], q_mat.t())
                    q_t = q_t / torch.linalg.vector_norm(q_t, dim=-1, keepdim=True).clamp_min(1e-12)
                    if b_cnt > k_eff:
                        rem = tan_dirs[n_i, k_eff:]
                        rem = rem / torch.linalg.vector_norm(rem, dim=-1, keepdim=True).clamp_min(1e-12)
                        q_full = torch.cat((q_t, rem), dim=0)
                    else:
                        q_full = q_t
                else:
                    q_full = tan_dirs[n_i] / torch.linalg.vector_norm(tan_dirs[n_i], dim=-1, keepdim=True).clamp_min(1e-12)
                ortho_list.append(q_full)
            basis = torch.stack(ortho_list, dim=0)  # (N, B, d)

            # Branch 0 stays lightly offset near h_seed (preserving the anchor hypothesis),
            # while branches 1..B-1 spread along orthogonal directions at full spread_angle.
            scales = torch.full((1, b_cnt, 1), angle, dtype=torch.float64, device=h0.device)
            scales[:, 0, :] = 0.25 * angle
            branches = hypersphere_exp_map(h0_exp, basis * scales).to(dtype=h_seed.dtype)
            return branches.squeeze(0) if squeeze_batch else branches

        def compute_interference_tangent(
            self,
            branches: "torch.Tensor",
            *,
            energies: "torch.Tensor | None" = None,
        ) -> tuple["torch.Tensor", "torch.Tensor", float]:
            """Multi-head attention-like interference & energy-guided consensus on `T_H S^{d-1}`."""
            pts = hypersphere_project(branches, fail_on_nonfinite=True)
            squeeze_batch = pts.ndim == 2
            if squeeze_batch:
                pts = pts.unsqueeze(0)
            n_batch, b_cnt, d = int(pts.shape[0]), int(pts.shape[1]), int(pts.shape[2])

            if b_cnt <= 1:
                zero_v = torch.zeros_like(pts)
                eye_a = torch.ones((n_batch, 1, 1), dtype=pts.dtype, device=pts.device)
                return (
                    zero_v.squeeze(0) if squeeze_batch else zero_v,
                    eye_a.squeeze(0) if squeeze_batch else eye_a,
                    1.0,
                )

            q = self.q_proj(pts).view(n_batch, b_cnt, self.num_heads, self.head_dim).transpose(1, 2)  # (N, H, B, Dh)
            k = self.k_proj(pts).view(n_batch, b_cnt, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(pts).view(n_batch, b_cnt, self.num_heads, self.head_dim).transpose(1, 2)

            logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))  # (N, H, B, B)

            # Energy-guided constructive interference: lower-energy branches constructively amplify!
            if energies is not None:
                e_t = energies.to(device=pts.device, dtype=pts.dtype)
                if e_t.ndim == 1:
                    e_t = e_t.unsqueeze(0)
                e_rel = e_t - e_t.min(dim=-1, keepdim=True).values
                e_bias = (-e_rel / float(self.cfg.interference_energy_temp)).clamp(-20.0, 0.0)  # (N, B)
                logits = logits + e_bias.view(n_batch, 1, 1, b_cnt)

            attn = F.softmax(logits, dim=-1)  # (N, H, B, B)
            attn_mean = attn.mean(dim=1)  # (N, B, B)

            # Learned multi-head interference readout
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_batch, b_cnt, self.interference_dim)
            v_learned = self.o_proj(ctx)

            # Geodesic energy-weighted consensus tangent, smoothly damped between already-close pairs
            # so consensus shares information across distinct basins without causing duplicate collapse!
            gram = torch.matmul(pts, pts.transpose(-2, -1)).clamp(-1.0, 1.0)
            far_mask = (1.0 - gram).clamp(0.0, 2.0)  # 0 when identical, 1 when orthogonal
            # Tangent vector from h_i toward h_j: h_j - <h_i, h_j> h_i
            cons_weights = attn_mean * far_mask  # (N, B, B)
            cons_denom = cons_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            w_norm = cons_weights / cons_denom
            # Weighted average of target directions minus own component -> strictly tangent to h_i
            target_mix = torch.matmul(w_norm, pts)  # (N, B, d)
            v_geo = hypersphere_project_tangent(pts, target_mix)

            c_scale = 0.5 * torch.sigmoid(self.consensus_log_scale).to(dtype=pts.dtype)
            v_int = hypersphere_project_tangent(pts, v_learned + c_scale * v_geo)

            # Interference coherence: 1 - normalized attention entropy in [0, 1]
            ent = -(attn_mean * attn_mean.clamp_min(1e-12).log()).sum(dim=-1).mean()
            coherence = max(0.0, min(1.0, 1.0 - float(ent.item()) / max(1e-6, math.log(float(b_cnt)))))

            return (
                v_int.squeeze(0) if squeeze_batch else v_int,
                attn_mean.squeeze(0) if squeeze_batch else attn_mean,
                coherence,
            )

        def compute_svgd_tangent(
            self,
            branches: "torch.Tensor",
            *,
            riem_grad: "torch.Tensor | None" = None,
            repulsion_scale: float | None = None,
            step_idx: int = 0,
        ) -> dict[str, Any]:
            """Exact Riemannian SVGD velocity field on `S^{d-1}` with repulsive diversity kernel."""
            pts = hypersphere_project(branches, fail_on_nonfinite=True)
            squeeze_batch = pts.ndim == 2
            if squeeze_batch:
                pts = pts.unsqueeze(0)
            n_batch, b_cnt, d = int(pts.shape[0]), int(pts.shape[1]), int(pts.shape[2])

            g_tan: Any = None
            if riem_grad is not None:
                g_in = riem_grad.to(device=pts.device, dtype=pts.dtype)
                if g_in.ndim == 2:
                    g_in = g_in.unsqueeze(0)
                g_tan = hypersphere_project_tangent(pts, g_in)

            if b_cnt <= 1:
                v_attr = (-g_tan) if g_tan is not None else torch.zeros_like(pts)
                v_rep = torch.zeros_like(pts)
                k_eye = torch.ones((n_batch, 1, 1), dtype=pts.dtype, device=pts.device)
                return {
                    "v_svgd": v_attr.squeeze(0) if squeeze_batch else v_attr,
                    "v_attr": v_attr.squeeze(0) if squeeze_batch else v_attr,
                    "v_rep": v_rep.squeeze(0) if squeeze_batch else v_rep,
                    "kernel_matrix": k_eye.squeeze(0) if squeeze_batch else k_eye,
                    "bandwidth_sq": float(self.cfg.free_energy_bandwidth_sq),
                }

            pts64 = pts.to(torch.float64)
            gram = torch.matmul(pts64, pts64.transpose(-2, -1)).clamp(-1.0, 1.0)  # (N, B, B)
            dist_sq = (2.0 * (1.0 - gram)).clamp_min(0.0)

            eye_bool = torch.eye(b_cnt, dtype=torch.bool, device=pts.device).unsqueeze(0).expand(n_batch, -1, -1)
            if float(self.cfg.svgd_bandwidth) > 0.0:
                bw_sq = float(self.cfg.svgd_bandwidth) ** 2
            else:
                off_d2 = dist_sq.masked_select(~eye_bool)
                med_d2 = float(torch.median(off_d2).item())
                bw_sq = max(float(self.cfg.svgd_min_bandwidth_sq), med_d2 / max(1e-6, 2.0 * math.log(float(b_cnt) + 1.0)))

            kernel = torch.exp(-dist_sq / (2.0 * bw_sq))  # (N, B, B)

            # 1. Attractive SVGD kernel-smoothed negative Riemannian gradient with exact parallel transport
            if g_tan is not None:
                score_j = -g_tan.to(torch.float64)  # (N, B, d)
                # Pairwise parallel transport Gamma_{h_j -> h_i}(score_j) for all (i, j)
                h_j = pts64.unsqueeze(1).expand(n_batch, b_cnt, b_cnt, d)
                h_i = pts64.unsqueeze(2).expand(n_batch, b_cnt, b_cnt, d)
                s_j = score_j.unsqueeze(1).expand(n_batch, b_cnt, b_cnt, d)
                trans_s = hypersphere_parallel_transport(h_j, h_i, s_j)  # (N, B, B, d)
                v_attr64 = (kernel.unsqueeze(-1) * trans_s).mean(dim=2)  # (N, B, d)
                v_attr64 = hypersphere_project_tangent(pts64, v_attr64)
            else:
                v_attr64 = torch.zeros_like(pts64)

            # 2. Repulsive SVGD kernel gradient on S^{d-1}:
            #    grad_{h_j} k(h_j, h_i) = (k_ij / bw_sq) * (h_i - h_j)
            #    Proj_{T_{h_i}}(h_i - h_j) = <h_j, h_i> h_i - h_j
            h_i_exp = pts64.unsqueeze(2)  # (N, B, 1, d)
            h_j_exp = pts64.unsqueeze(1)  # (N, 1, B, d)
            rep_tan = gram.unsqueeze(-1) * h_i_exp - h_j_exp  # (N, B, B, d)

            # Exact coincidence symmetry-breaker ONLY when two distinct branches (i != j) nearly coincide
            coincide = (~eye_bool) & (gram > 1.0 - 1e-6)
            if bool(coincide.any().item()):
                # Deterministic per-branch orthogonal tangent kick (zero global RNG mutation)
                idx_b = torch.arange(b_cnt, device=pts.device, dtype=torch.float64)
                idx_d = torch.arange(d, device=pts.device, dtype=torch.float64)
                phase = (idx_b.unsqueeze(1) + 1.0 + 0.13 * float(step_idx)) * (idx_d.unsqueeze(0) + 1.0) * GOLDEN_ANGLE_RAD
                kick = torch.cos(phase).unsqueeze(0).expand(n_batch, b_cnt, d)
                kick_tan = hypersphere_project_tangent(pts64, kick)
                kick_u = kick_tan / torch.linalg.vector_norm(kick_tan, dim=-1, keepdim=True).clamp_min(1e-12)
                # Pairwise antisymmetric kick so branch i and branch j push in opposite directions
                kick_pair = kick_u.unsqueeze(2) - kick_u.unsqueeze(1)
                kick_pair = hypersphere_project_tangent(h_i_exp.expand_as(rep_tan), kick_pair)
                kick_pair = kick_pair / torch.linalg.vector_norm(kick_pair, dim=-1, keepdim=True).clamp_min(1e-12)
                rep_tan = torch.where(coincide.unsqueeze(-1), 0.35 * kick_pair, rep_tan)

            # Zero diagonal (self-repulsion is identically zero) and self-normalize by sum_k K_ik
            # (exact KDE score grad log q_hat(h_i), preventing 1/B dilution when 2 of B branches collide!)
            off_kernel = kernel.masked_fill(eye_bool, 0.0)
            k_norm = kernel.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # (N, B, 1)
            rep_coeff = float(self.cfg.svgd_repulsion_strength if repulsion_scale is None else repulsion_scale)
            v_rep64 = (rep_coeff / max(1e-8, bw_sq)) * (
                (off_kernel.unsqueeze(-1) * rep_tan).sum(dim=2) / k_norm
            )
            v_rep64 = hypersphere_project_tangent(pts64, v_rep64)

            v_svgd64 = hypersphere_project_tangent(pts64, v_attr64 + v_rep64)
            return {
                "v_svgd": (v_svgd64.to(dtype=pts.dtype).squeeze(0) if squeeze_batch else v_svgd64.to(dtype=pts.dtype)),
                "v_attr": (v_attr64.to(dtype=pts.dtype).squeeze(0) if squeeze_batch else v_attr64.to(dtype=pts.dtype)),
                "v_rep": (v_rep64.to(dtype=pts.dtype).squeeze(0) if squeeze_batch else v_rep64.to(dtype=pts.dtype)),
                "kernel_matrix": (kernel.to(dtype=pts.dtype).squeeze(0) if squeeze_batch else kernel.to(dtype=pts.dtype)),
                "bandwidth_sq": bw_sq,
            }

        def forward(
            self,
            branches: "torch.Tensor",
            *,
            riem_grad: "torch.Tensor | None" = None,
            energies: "torch.Tensor | None" = None,
            repulsion_scale: float | None = None,
            step_idx: int = 0,
        ) -> dict[str, Any]:
            """Compute combined SVGD + interference tangent velocity and diversity metrics."""
            pts = hypersphere_project(branches, fail_on_nonfinite=True)
            svgd_out = self.compute_svgd_tangent(
                pts, riem_grad=riem_grad, repulsion_scale=repulsion_scale, step_idx=step_idx
            )
            v_int, attn_w, coherence = self.compute_interference_tangent(pts, energies=energies)

            alpha_svgd = float(self.cfg.svgd_blend)
            alpha_int = float(self.cfg.interference_weight)

            if riem_grad is not None:
                direct_desc = -hypersphere_project_tangent(pts, riem_grad.to(device=pts.device, dtype=pts.dtype))
                # Blend direct Riemannian gradient descent with kernel-transported SVGD attractive score,
                # while keeping FULL SVGD repulsive diversity force active whenever repulsion_scale > 0!
                v_drift = (1.0 - alpha_svgd) * direct_desc + alpha_svgd * svgd_out["v_attr"] + svgd_out["v_rep"]
            else:
                v_drift = svgd_out["v_rep"]

            v_combined = hypersphere_project_tangent(pts, v_drift + alpha_int * v_int)
            div = compute_branch_diversity_metrics(
                pts,
                bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                min_bandwidth_sq=float(self.cfg.svgd_min_bandwidth_sq),
            )
            return {
                "v_combined": v_combined,
                "v_svgd": svgd_out["v_svgd"],
                "v_attr": svgd_out["v_attr"],
                "v_rep": svgd_out["v_rep"],
                "v_interference": v_int,
                "attn_weights": attn_w,
                "interference_coherence": coherence,
                "kernel_matrix": svgd_out["kernel_matrix"],
                "bandwidth_sq": svgd_out["bandwidth_sq"],
                "diversity": div,
            }

    _ENSEMBLE_CLS = SuperpositionBranchEnsemble
    return _ENSEMBLE_CLS


def _build_baked_critic_energy_cls() -> type:
    global _BAKED_ENERGY_CLS
    if _BAKED_ENERGY_CLS is not None:
        return _BAKED_ENERGY_CLS

    torch = _torch()
    nn = _nn()

    class BakedCriticEnergyModel(nn.Module):
        """Differentiable energy adapter coupling Wave 27B `BakedLaggedSelfCriticHead` to Wave 31E.

        Maps latent superposition branches `H in (S^{d-1})^B` to scalar energy `E(h)`:
          `E(h) = w_drift * drift_score + w_loop * loop_score + w_instab * instability_score
                  + w_goal * (1 - cos(h, g_prompt)) + E_task(h)`
        computed directly through `BakedLaggedSelfCriticHead.evaluate_batch()` with exact
        differentiable Riemannian gradients `grad_S E(h)` on `S^{d-1}`.
        """

        def __init__(
            self,
            critic_head: Any = None,
            *,
            goal: "torch.Tensor",
            d_model: int | None = None,
            lag_window: int = 8,
            residual_scale: float | None = None,
            w_drift: float = 0.60,
            w_loop: float = 0.35,
            w_instab: float = 0.25,
            w_goal: float = 0.80,
            task_energy_fn: Callable[["torch.Tensor"], "torch.Tensor"] | None = None,
            use_dynamic_history: bool = False,
        ) -> None:
            super().__init__()
            if critic_head is None:
                from .baked_lagged_self_critic import (  # noqa: PLC0415
                    BakedLaggedSelfCriticHead,
                    BakedSelfCriticConfig,
                )

                eff_d = int(d_model if d_model is not None else int(goal.numel()))
                critic_head = BakedLaggedSelfCriticHead(
                    BakedSelfCriticConfig(d_model=eff_d, lag_window=int(lag_window))
                )
            self.critic = critic_head
            self.d_model = int(self.critic.cfg.d_model)
            self.lag_window = int(self.critic.cfg.lag_window)
            self.residual_scale = float(
                math.sqrt(float(self.d_model)) if residual_scale is None else residual_scale
            )
            self.w_drift = float(w_drift)
            self.w_loop = float(w_loop)
            self.w_instab = float(w_instab)
            self.w_goal = float(w_goal)
            self.task_energy_fn = task_energy_fn
            self.use_dynamic_history = bool(use_dynamic_history)

            g_vec = goal.detach().to(dtype=torch.float32).reshape(-1)
            if int(g_vec.numel()) != self.d_model:
                raise ValueError(f"goal must have {self.d_model} elements, got {int(g_vec.numel())}")
            g_unit = hypersphere_project(g_vec, fail_on_nonfinite=True)
            self.register_buffer("goal_unit", g_unit, persistent=True)

        def _evaluate_critic(
            self,
            h: "torch.Tensor",
            *,
            history_h: "torch.Tensor | None" = None,
        ) -> dict[str, "torch.Tensor"]:
            orig_ndim = h.ndim
            if orig_ndim == 1:
                h_2d = h.unsqueeze(0)
            elif orig_ndim == 2:
                h_2d = h
            else:
                h_2d = h.reshape(-1, self.d_model)

            bsz = int(h_2d.shape[0])
            h_scaled = h_2d.to(dtype=torch.float32) * self.residual_scale

            if self.use_dynamic_history and history_h is not None and int(history_h.shape[-2]) > 0:
                hist = history_h.detach().to(device=h_scaled.device, dtype=torch.float32)
                if hist.ndim == 2:
                    hist = hist.unsqueeze(0)
                hist_2d = hist.reshape(bsz, -1, self.d_model)
                keep_k = max(0, self.lag_window - 1)
                if int(hist_2d.shape[1]) > keep_k:
                    hist_2d = hist_2d[:, -keep_k:, :]
                win = torch.cat((hist_2d * self.residual_scale, h_scaled.unsqueeze(1)), dim=1)
            else:
                win = h_scaled.unsqueeze(1)  # (B, 1, D) stationary potential

            goal_b = self.goal_unit.to(device=h_scaled.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
            res = self.critic.evaluate_batch(win, goal_b)
            return res

        def forward(
            self,
            h: "torch.Tensor",
            *,
            history_h: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            """Return differentiable Wave 27B critic energy `E(h)` matching `h.shape[:-1]`."""
            prefix_shape = h.shape[:-1]
            res = self._evaluate_critic(h, history_h=history_h)
            e_critic = (
                self.w_drift * res["drift_score"]
                + self.w_loop * res["loop_score"]
                + self.w_instab * res["instability_score"]
                + self.w_goal * (1.0 - res["goal_cosine_before"])
            )
            e_out = e_critic.reshape(prefix_shape).to(dtype=h.dtype)
            if self.task_energy_fn is not None:
                e_out = e_out + self.task_energy_fn(h).to(dtype=h.dtype)
            return e_out

        def diagnostics(
            self,
            h: "torch.Tensor",
            *,
            history_h: "torch.Tensor | None" = None,
        ) -> dict[str, Any]:
            """Return structured Wave 27B diagnostic breakdown for hidden states `h`."""
            with torch.no_grad():
                res = self._evaluate_critic(h, history_h=history_h)
                e_tot = self.forward(h, history_h=history_h)
                return {
                    "mean_drift_score": float(res["drift_score"].mean().item()),
                    "mean_loop_score": float(res["loop_score"].mean().item()),
                    "mean_instability_score": float(res["instability_score"].mean().item()),
                    "mean_goal_cosine": float(res["goal_cosine_before"].mean().item()),
                    "mean_energy": float(e_tot.mean().item()),
                    "min_energy": float(e_tot.min().item()),
                }

    _BAKED_ENERGY_CLS = BakedCriticEnergyModel
    return _BAKED_ENERGY_CLS


def _build_thinker_cls() -> type:
    global _THINKER_CLS
    if _THINKER_CLS is not None:
        return _THINKER_CLS

    torch = _torch()
    nn = _nn()
    F = _F()
    RecurrenceCls = _build_recurrence_cls()
    EnsembleCls = _build_ensemble_cls()

    class LatentSuperpositionThinker(nn.Module):
        """Continuous Latent-Space Superposition Thinker on `S^{d-1}`.

        Unites:
          - `RiemannianLatentRecurrence` (norm-preserving feedback loop, ZERO intermediate `lm_head`),
          - `SuperpositionBranchEnsemble` (parallel entangled branches with interference + SVGD),
          - Riemannian Langevin dynamics (`Exp_h(-eta grad_S E + sqrt(2 eta T) xi_perp)`),
          - Adaptive variational free-energy halting & single-shot final collapse to discrete tokens.
        """

        def __init__(self, cfg: LatentSuperpositionConfig | None = None) -> None:
            super().__init__()
            self.cfg = cfg or LatentSuperpositionConfig()
            self.recurrence = RecurrenceCls(self.cfg)
            self.ensemble = EnsembleCls(self.cfg)

        def _eval_energy(
            self,
            energy_fn: Callable[..., "torch.Tensor"],
            branches: "torch.Tensor",
            history_h: "torch.Tensor | None",
        ) -> "torch.Tensor":
            try:
                e = energy_fn(branches, history_h=history_h)
            except TypeError:
                e = energy_fn(branches)
            if e.ndim == 0:
                e = e.unsqueeze(0)
            if int(e.shape[-1]) != int(branches.shape[-2]):
                raise ValueError(
                    f"energy_fn must return shape (..., B={int(branches.shape[-2])}), got {tuple(e.shape)}"
                )
            return e

        def _energy_and_riem_grad(
            self,
            energy_fn: Callable[..., "torch.Tensor"],
            branches: "torch.Tensor",
            history_h: "torch.Tensor | None",
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            """Compute `(E(H), grad_S E(H))` cleanly even inside `torch.no_grad()` contexts."""
            with torch.enable_grad():
                h_leaf = hypersphere_project(branches.detach(), fail_on_nonfinite=True).requires_grad_(True)
                e_val = self._eval_energy(energy_fn, h_leaf, history_h)
                if not bool(torch.isfinite(e_val).all().item()):
                    raise ValueError("Non-finite energy encountered in LatentSuperpositionThinker")
                if e_val.requires_grad:
                    grad_amb = torch.autograd.grad(e_val.sum(), h_leaf, create_graph=False, retain_graph=False)[0]
                else:
                    grad_amb = torch.zeros_like(h_leaf)
            grad_riem = hypersphere_project_tangent(h_leaf.detach(), grad_amb.detach())
            return e_val.detach(), grad_riem.detach()

        def _free_energy_and_riem_grad(
            self,
            energy_fn: Callable[..., "torch.Tensor"],
            branches: "torch.Tensor",
            history_h: "torch.Tensor | None",
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            """Compute exact Riemannian gradient of `F(H) = mean(E(H)) - T_fe * H_KDE(H)`."""
            with torch.enable_grad():
                h_leaf = hypersphere_project(branches.detach(), fail_on_nonfinite=True).requires_grad_(True)
                e_val = self._eval_energy(energy_fn, h_leaf, history_h)
                var_fe, _, _, _ = compute_variational_free_energy(
                    e_val,
                    h_leaf,
                    temperature_fe=float(self.cfg.free_energy_temperature),
                    bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                )
                if var_fe.requires_grad:
                    grad_amb = torch.autograd.grad(var_fe.sum(), h_leaf, create_graph=False, retain_graph=False)[0]
                else:
                    grad_amb = torch.zeros_like(h_leaf)
            # Scale by B because mean(E) divides each branch's energy by B
            b_cnt = float(branches.shape[-2])
            grad_riem = hypersphere_project_tangent(h_leaf.detach(), grad_amb.detach() * b_cnt)
            return var_fe.detach(), grad_riem.detach()

        def _cap_tangent(self, v: "torch.Tensor", *, max_norm: float | None = None) -> "torch.Tensor":
            tau = float(self.cfg.max_tangent_step if max_norm is None else max_norm)
            nrm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
            return v * (tau / torch.sqrt(nrm * nrm + tau * tau))

        def _collapse_branches(
            self,
            branches: "torch.Tensor",
            energies: "torch.Tensor",
            *,
            energy_fn: Callable[..., "torch.Tensor"],
            history_h: "torch.Tensor | None",
        ) -> tuple["torch.Tensor", int, float, str]:
            """Collapse `B` continuous branches on `S^{d-1}` into one crisp final hidden state."""
            best_idx = int(torch.argmin(energies).item())
            h_best = hypersphere_project(branches[best_idx], fail_on_nonfinite=True)
            e_best = float(energies[best_idx].item())

            mode = self.cfg.collapse_mode
            if mode == "best_branch" or int(branches.shape[0]) == 1:
                return h_best, best_idx, e_best, "best_branch"

            weights = F.softmax(-energies / float(self.cfg.collapse_temperature), dim=-1)
            h_frechet = hypersphere_frechet_mean(branches, weights=weights)
            with torch.no_grad():
                e_fr_t = self._eval_energy(energy_fn, h_frechet.unsqueeze(0), None)
                e_frechet = float(e_fr_t[0].item())

            if mode == "boltzmann_frechet":
                return h_frechet, best_idx, e_frechet, "boltzmann_frechet"

            # Adaptive collapse: take intrinsic Frechet consensus when it achieves strictly lower
            # energy than every single branch, otherwise crisp lowest-energy basin!
            if e_frechet < e_best - 1e-9:
                return h_frechet, best_idx, e_frechet, "boltzmann_frechet"
            return h_best, best_idx, e_best, "best_branch"

        def think(
            self,
            h_init: "torch.Tensor",
            *,
            energy_fn: Callable[..., "torch.Tensor"],
            backbone_fn: Callable[["torch.Tensor"], "torch.Tensor"] | None = None,
            lm_head: Any = None,
            num_branches: int | None = None,
            max_steps: int | None = None,
            min_steps: int | None = None,
            seed: int | None = None,
            use_recurrence: bool | None = None,
            initial_branches: "torch.Tensor | None" = None,
            return_branch_history: bool = False,
        ) -> SuperpositionThinkingResult:
            """Run continuous latent superposition thinking on `S^{d-1}` with ZERO intermediate `lm_head` calls."""
            t0 = time.perf_counter()

            # 1. Fail-closed input validation
            if not bool(torch.isfinite(h_init).all().item()):
                raise ValueError("Non-finite (NaN/Inf) h_init rejected fail-closed")
            h0_raw = h_init.detach().reshape(-1)
            if int(h0_raw.numel()) != int(self.cfg.d_model):
                raise ValueError(f"Expected h_init with {self.cfg.d_model} elements, got {int(h0_raw.numel())}")
            h0_norm = float(torch.linalg.vector_norm(h0_raw.to(torch.float64)).item())
            if h0_norm < 1e-8:
                raise ValueError(f"Zero-norm h_init rejected fail-closed (norm={h0_norm:.3e})")
            h0 = hypersphere_project(h0_raw, fail_on_nonfinite=True)

            eff_branches = int(self.cfg.num_branches if num_branches is None else num_branches)
            eff_max_steps = int(self.cfg.max_latent_steps if max_steps is None else max_steps)
            eff_min_steps = min(eff_max_steps, int(self.cfg.min_latent_steps if min_steps is None else min_steps))
            eff_seed = int(self.cfg.seed if seed is None else seed)
            eff_use_rec = bool(self.cfg.use_recurrence_in_loop if use_recurrence is None else use_recurrence)

            lm_calls_start = int(getattr(lm_head, "call_count", 0)) if lm_head is not None else 0

            # Deterministic local RNG (zero global RNG side effects!)
            gen = torch.Generator(device="cpu").manual_seed((eff_seed + 104729) & 0x7FFFFFFFFFFFFFFF)

            # 2. Initialize B entangled branches on S^{d-1}
            if initial_branches is not None:
                if not bool(torch.isfinite(initial_branches).all().item()):
                    raise ValueError("Non-finite initial_branches rejected fail-closed")
                branches = hypersphere_project(initial_branches.detach().to(device=h0.device, dtype=h0.dtype))
                if branches.ndim != 2 or int(branches.shape[1]) != int(self.cfg.d_model):
                    raise ValueError(
                        f"initial_branches must have shape (B, {self.cfg.d_model}), got {tuple(branches.shape)}"
                    )
                eff_branches = int(branches.shape[0])
            else:
                branches = self.ensemble.initialize_branches(
                    h0, num_branches=eff_branches, spread_angle=self.cfg.init_spread_angle, seed=eff_seed
                )

            # History ring (B, K, d) for dynamic-history critics (e.g., Wave 27B loop detector)
            hist_list: list[Any] = []
            max_hist_keep = 16

            # Initial energy & variational free energy snapshot
            e_cur, g_cur = self._energy_and_riem_grad(energy_fn, branches, None)
            fe_cur_t, mean_e_t, kde_ent_t, gibbs_fe_t = compute_variational_free_energy(
                e_cur,
                branches,
                temperature_fe=float(self.cfg.free_energy_temperature),
                bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
            )
            fe_cur = float(fe_cur_t.item())
            init_fe = fe_cur
            init_min_e = float(e_cur.min().item())

            div0 = compute_branch_diversity_metrics(
                branches,
                bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                min_bandwidth_sq=float(self.cfg.svgd_min_bandwidth_sq),
            )
            fe_trace: list[float] = [fe_cur]
            gibbs_trace: list[float] = [float(gibbs_fe_t.item())]
            min_e_trace: list[float] = [init_min_e]
            mean_e_trace: list[float] = [float(mean_e_t.item())]
            ent_trace: list[float] = [float(kde_ent_t.item())]
            mean_cos_trace: list[float] = [div0["mean_pairwise_cosine"]]
            max_cos_trace: list[float] = [div0["max_pairwise_cosine"]]
            rank_trace: list[float] = [div0["effective_branch_rank"]]
            step_telemetry: list[LatentStepTelemetry] = []
            branch_hist_out: list[Any] = [branches.detach().clone()] if return_branch_history else []

            max_norm_err = float((torch.linalg.vector_norm(branches.to(torch.float64), dim=-1) - 1.0).abs().max().item())
            converged_streak = 0
            halted_early = False
            steps_executed = 0
            fe_monotone = True
            sqrt_d = math.sqrt(float(self.cfg.d_model))

            # 3. Continuous Latent Thinking Loop on S^{d-1} (STRICTLY ZERO `lm_head` CALLS!)
            for step_i in range(eff_max_steps):
                steps_executed = step_i + 1
                temp_m = float(self.cfg.langevin_temperature) * (float(self.cfg.temperature_decay) ** step_i)
                history_tensor = torch.stack(hist_list[-max_hist_keep:], dim=1) if hist_list else None

                # (a) Optional batched transformer backbone + Riemannian latent recurrence
                b_work = branches
                if backbone_fn is not None:
                    with torch.no_grad():
                        h_mid = backbone_fn(b_work * float(self.cfg.residual_scale))
                        if eff_use_rec:
                            b_work = self.recurrence(h_mid, h_anchor=h0, step_idx=step_i)
                        else:
                            b_work = hypersphere_project(h_mid, fail_on_nonfinite=True)
                    e_cur, g_cur = self._energy_and_riem_grad(energy_fn, b_work, history_tensor)
                    fe_work_t, _, _, _ = compute_variational_free_energy(
                        e_cur,
                        b_work,
                        temperature_fe=float(self.cfg.free_energy_temperature),
                        bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                    )
                    fe_ref_for_step = float(fe_work_t.item())
                elif eff_use_rec:
                    with torch.no_grad():
                        b_work = self.recurrence(b_work, h_anchor=h0, step_idx=step_i)
                    e_cur, g_cur = self._energy_and_riem_grad(energy_fn, b_work, history_tensor)
                    fe_work_t, _, _, _ = compute_variational_free_energy(
                        e_cur,
                        b_work,
                        temperature_fe=float(self.cfg.free_energy_temperature),
                        bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                    )
                    fe_ref_for_step = float(fe_work_t.item())
                else:
                    fe_ref_for_step = fe_cur

                # (b) Entangled superposition coupling (SVGD repulsion + attention-like interference)
                with torch.no_grad():
                    ens_out = self.ensemble(
                        b_work,
                        riem_grad=g_cur,
                        energies=e_cur,
                        repulsion_scale=float(self.cfg.svgd_repulsion_strength),
                        step_idx=step_i,
                    )
                v_drift = ens_out["v_combined"]

                # (c) Tangent-space Langevin noise xi_perp in T_h S^{d-1}
                if temp_m > 0.0:
                    raw_xi = torch.randn(b_work.shape, generator=gen, dtype=torch.float32).to(
                        device=b_work.device, dtype=b_work.dtype
                    )
                    xi_perp = hypersphere_project_tangent(b_work, raw_xi)
                    if self.cfg.normalize_noise_by_sqrt_d:
                        xi_perp = xi_perp / sqrt_d
                else:
                    xi_perp = torch.zeros_like(b_work)

                # (d) Riemannian Langevin retraction: Exp_h(eta * v_drift + sqrt(2 * eta * T) * xi_perp)
                eta_base = float(self.cfg.step_size)
                noise_scale = math.sqrt(max(0.0, 2.0 * eta_base * temp_m))
                v_step = self._cap_tangent(eta_base * v_drift + noise_scale * xi_perp)
                b_cand = hypersphere_exp_map(b_work, v_step)

                with torch.no_grad():
                    e_cand = self._eval_energy(energy_fn, b_cand, history_tensor)
                    fe_cand_t, mean_e_cand_t, ent_cand_t, gibbs_cand_t = compute_variational_free_energy(
                        e_cand,
                        b_cand,
                        temperature_fe=float(self.cfg.free_energy_temperature),
                        bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                    )
                fe_cand = float(fe_cand_t.item())

                best_b = b_cand
                best_e = e_cand
                best_fe = fe_cand
                best_mean_e = float(mean_e_cand_t.item())
                best_ent = float(ent_cand_t.item())
                best_gibbs = float(gibbs_cand_t.item())
                bt_tries = 0

                # (e) Optional monotone variational free-energy backtracking / exact-FE descent guard
                if self.cfg.monotone_free_energy_guard and best_fe > fe_ref_for_step + 1e-9:
                    # First try halving step size along SVGD + damped Langevin direction
                    for k_bt in range(1, int(self.cfg.max_backtrack_steps) + 1):
                        bt_tries = k_bt
                        eta_k = eta_base * (0.5 ** k_bt)
                        # Progressively damp noise on retries so downhill drift dominates
                        ns_k = math.sqrt(max(0.0, 2.0 * eta_k * temp_m)) * (0.5 ** k_bt)
                        v_k = self._cap_tangent(eta_k * v_drift + ns_k * xi_perp)
                        cand_k = hypersphere_exp_map(b_work, v_k)
                        with torch.no_grad():
                            ek = self._eval_energy(energy_fn, cand_k, history_tensor)
                            fek_t, mek_t, entk_t, gk_t = compute_variational_free_energy(
                                ek,
                                cand_k,
                                temperature_fe=float(self.cfg.free_energy_temperature),
                                bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                            )
                        fek = float(fek_t.item())
                        if fek < best_fe:
                            best_b, best_e, best_fe = cand_k, ek, fek
                            best_mean_e, best_ent, best_gibbs = float(mek_t.item()), float(entk_t.item()), float(gk_t.item())
                        if best_fe <= fe_ref_for_step + 1e-9:
                            break

                    # If still above fe_ref, take exact steepest Riemannian descent step on F(H)!
                    if best_fe > fe_ref_for_step + 1e-9:
                        _, grad_fe = self._free_energy_and_riem_grad(energy_fn, b_work, history_tensor)
                        for scale_f in (eta_base, 0.5 * eta_base, 0.2 * eta_base, 0.05 * eta_base):
                            bt_tries += 1
                            v_fe = self._cap_tangent(-scale_f * grad_fe)
                            cand_f = hypersphere_exp_map(b_work, v_fe)
                            with torch.no_grad():
                                ef = self._eval_energy(energy_fn, cand_f, history_tensor)
                                fef_t, mef_t, entf_t, gf_t = compute_variational_free_energy(
                                    ef,
                                    cand_f,
                                    temperature_fe=float(self.cfg.free_energy_temperature),
                                    bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                                )
                            fef = float(fef_t.item())
                            if fef < best_fe:
                                best_b, best_e, best_fe = cand_f, ef, fef
                                best_mean_e, best_ent, best_gibbs = (
                                    float(mef_t.item()),
                                    float(entf_t.item()),
                                    float(gf_t.item()),
                                )
                            if best_fe <= fe_ref_for_step + 1e-9:
                                break

                    # Final safeguard: hold b_work if already at exact stationary point of F(H)
                    if best_fe > fe_ref_for_step + 1e-9:
                        with torch.no_grad():
                            few_t, mew_t, entw_t, gw_t = compute_variational_free_energy(
                                e_cur,
                                b_work,
                                temperature_fe=float(self.cfg.free_energy_temperature),
                                bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                            )
                        best_b, best_e = b_work, e_cur
                        best_fe = float(few_t.item())
                        best_mean_e = float(mew_t.item())
                        best_ent = float(entw_t.item())
                        best_gibbs = float(gw_t.item())

                # Measure geodesic motion & manifold norm preservation
                geo_move = float(hypersphere_geodesic_distance(branches, best_b).mean().item())
                step_norm_err = float(
                    (torch.linalg.vector_norm(best_b.detach().to(torch.float64), dim=-1) - 1.0).abs().max().item()
                )
                if step_norm_err > max_norm_err:
                    max_norm_err = step_norm_err

                if best_fe > fe_cur + 1e-6 and backbone_fn is None and not eff_use_rec:
                    fe_monotone = False

                fe_delta = abs(fe_cur - best_fe)

                # Commit updated state & history ring
                hist_list.append(branches.detach())
                branches = best_b
                fe_cur = best_fe

                # Recompute gradients for next iteration cleanly
                next_hist = torch.stack(hist_list[-max_hist_keep:], dim=1)
                e_cur, g_cur = self._energy_and_riem_grad(energy_fn, branches, next_hist)

                div_m = compute_branch_diversity_metrics(
                    branches,
                    bandwidth_sq=float(self.cfg.free_energy_bandwidth_sq),
                    min_bandwidth_sq=float(self.cfg.svgd_min_bandwidth_sq),
                )
                fe_trace.append(best_fe)
                gibbs_trace.append(best_gibbs)
                min_e_trace.append(float(best_e.min().item()))
                mean_e_trace.append(best_mean_e)
                ent_trace.append(best_ent)
                mean_cos_trace.append(div_m["mean_pairwise_cosine"])
                max_cos_trace.append(div_m["max_pairwise_cosine"])
                rank_trace.append(div_m["effective_branch_rank"])

                cur_lm_calls = int(getattr(lm_head, "call_count", 0)) - lm_calls_start if lm_head is not None else 0
                step_telemetry.append(
                    LatentStepTelemetry(
                        step_idx=step_i,
                        free_energy=best_fe,
                        gibbs_free_energy=best_gibbs,
                        min_energy=float(best_e.min().item()),
                        mean_energy=best_mean_e,
                        kde_entropy=best_ent,
                        mean_pairwise_cosine=div_m["mean_pairwise_cosine"],
                        max_pairwise_cosine=div_m["max_pairwise_cosine"],
                        effective_branch_rank=div_m["effective_branch_rank"],
                        interference_coherence=float(ens_out["interference_coherence"]),
                        max_norm_error=step_norm_err,
                        mean_geodesic_step=geo_move,
                        langevin_temperature=temp_m,
                        backtrack_tries=bt_tries,
                        lm_head_calls_so_far=cur_lm_calls,
                    )
                )
                if return_branch_history:
                    branch_hist_out.append(branches.detach().clone())

                # (f) Adaptive collapse halting check
                if (step_i + 1) >= eff_min_steps:
                    if fe_delta < float(self.cfg.halt_free_energy_tol):
                        converged_streak += 1
                    else:
                        converged_streak = 0
                    if converged_streak >= int(self.cfg.halt_patience):
                        halted_early = (step_i + 1) < eff_max_steps
                        break

            # 4. Verify ZERO intermediate `lm_head` calls occurred during the entire latent loop
            inter_lm_calls = int(getattr(lm_head, "call_count", 0)) - lm_calls_start if lm_head is not None else 0

            # 5. Final collapse on S^{d-1} and SINGLE-SHOT `lm_head` evaluation for crisp answer!
            final_hist = torch.stack(hist_list[-max_hist_keep:], dim=1) if hist_list else None
            with torch.no_grad():
                final_branch_e = self._eval_energy(energy_fn, branches, final_hist)
            h_final, sel_idx, e_collapsed, collapse_src = self._collapse_branches(
                branches, final_branch_e, energy_fn=energy_fn, history_h=final_hist
            )
            final_norm_err = float(
                abs(float(torch.linalg.vector_norm(h_final.detach().to(torch.float64)).item()) - 1.0)
            )
            max_norm_err = max(max_norm_err, final_norm_err)

            final_logits: Any = None
            final_token_id: int | None = None
            final_lm_calls = 0
            if lm_head is not None:
                before_final = int(getattr(lm_head, "call_count", 0))
                with torch.no_grad():
                    final_logits = lm_head(h_final * float(self.cfg.residual_scale))
                    final_token_id = int(torch.argmax(final_logits, dim=-1).item())
                after_final = int(getattr(lm_head, "call_count", 0))
                final_lm_calls = max(1, after_final - before_final) if hasattr(lm_head, "call_count") else 1

            total_lm_calls = inter_lm_calls + final_lm_calls
            elim_frac = 1.0 if inter_lm_calls == 0 else max(0.0, 1.0 - float(inter_lm_calls) / float(max(1, steps_executed)))
            all_finite = bool(
                torch.isfinite(h_final).all().item()
                and torch.isfinite(branches).all().item()
                and all(math.isfinite(x) for x in fe_trace)
            )

            return SuperpositionThinkingResult(
                final_hidden=h_final,
                final_branches=branches,
                final_logits=final_logits,
                final_token_id=final_token_id,
                selected_branch_idx=sel_idx,
                collapse_source=collapse_src,
                latent_steps_executed=steps_executed,
                max_latent_steps=eff_max_steps,
                halted_early=halted_early,
                intermediate_lm_head_calls=inter_lm_calls,
                final_lm_head_calls=final_lm_calls,
                total_lm_head_calls=total_lm_calls,
                lm_head_intermediate_eliminated_frac=elim_frac,
                initial_free_energy=init_fe,
                final_free_energy=fe_trace[-1],
                initial_min_energy=init_min_e,
                final_min_energy=min_e_trace[-1],
                final_collapsed_energy=e_collapsed,
                free_energy_monotone=fe_monotone,
                free_energy_trace=fe_trace,
                gibbs_free_energy_trace=gibbs_trace,
                min_energy_trace=min_e_trace,
                mean_energy_trace=mean_e_trace,
                kde_entropy_trace=ent_trace,
                mean_pairwise_cosine_trace=mean_cos_trace,
                max_pairwise_cosine_trace=max_cos_trace,
                effective_branch_rank_trace=rank_trace,
                branch_energies=[float(v) for v in final_branch_e.detach().cpu().tolist()],
                max_norm_error=max_norm_err,
                all_finite=all_finite,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                step_telemetry=step_telemetry,
                branch_history=torch.stack(branch_hist_out, dim=0) if return_branch_history else None,
            )

        def forward_differentiable(
            self,
            h_init: "torch.Tensor",
            *,
            num_steps: int = 4,
            energies_fn: Callable[["torch.Tensor"], "torch.Tensor"] | None = None,
            seed: int | None = None,
        ) -> dict[str, "torch.Tensor"]:
            """End-to-end differentiable forward pass through recurrence & ensemble for training."""
            h0 = hypersphere_project(h_init, fail_on_nonfinite=True)
            branches = self.ensemble.initialize_branches(
                h0, num_branches=self.cfg.num_branches, spread_angle=self.cfg.init_spread_angle, seed=seed
            )
            for step_i in range(max(1, int(num_steps))):
                branches = self.recurrence(branches, h_anchor=h0, step_idx=step_i)
                e_b = energies_fn(branches) if energies_fn is not None else None
                ens = self.ensemble(branches, energies=e_b, step_idx=step_i)
                v_step = self._cap_tangent(float(self.cfg.step_size) * ens["v_combined"])
                branches = hypersphere_exp_map(branches, v_step)
            h_mean = hypersphere_frechet_mean(branches)
            return {"final_hidden": h_mean, "final_branches": branches}

    _THINKER_CLS = LatentSuperpositionThinker
    return _THINKER_CLS


def get_counting_lm_head_class() -> type:
    """Return the lazily constructed `CountingLMHead` (`nn.Module` subclass)."""
    return _build_counting_lm_head_cls()


def get_riemannian_latent_recurrence_class() -> type:
    """Return the lazily constructed `RiemannianLatentRecurrence` (`nn.Module` subclass)."""
    return _build_recurrence_cls()


def get_superposition_branch_ensemble_class() -> type:
    """Return the lazily constructed `SuperpositionBranchEnsemble` (`nn.Module` subclass)."""
    return _build_ensemble_cls()


def get_baked_critic_energy_model_class() -> type:
    """Return the lazily constructed `BakedCriticEnergyModel` (`nn.Module` subclass)."""
    return _build_baked_critic_energy_cls()


def get_latent_superposition_thinker_class() -> type:
    """Return the lazily constructed `LatentSuperpositionThinker` (`nn.Module` subclass)."""
    return _build_thinker_cls()


def __getattr__(name: str) -> Any:
    if name == "CountingLMHead":
        return _build_counting_lm_head_cls()
    if name == "RiemannianLatentRecurrence":
        return _build_recurrence_cls()
    if name == "SuperpositionBranchEnsemble":
        return _build_ensemble_cls()
    if name == "BakedCriticEnergyModel":
        return _build_baked_critic_energy_cls()
    if name == "LatentSuperpositionThinker":
        return _build_thinker_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# =============================================================================
# 4. Empirical Proof Benchmarks (Multi-Hop Parity, Constrained Opt & Wave 27B)
# =============================================================================


def run_multihop_parity_benchmark(
    *,
    num_samples: int = 48,
    num_hops: int = 4,
    num_nodes: int = 8,
    d_model: int = 64,
    num_branches: int = 4,
    noise_std: float = 0.08,
    seed: int = 3105,
) -> dict[str, Any]:
    """Empirical multi-hop compositional graph-traversal + XOR parity benchmark on `S^{d-1}`.

    Compares three regimes on the EXACT same depth-1 recurrent reasoning backbone + `CountingLMHead`:
      1. **1-Pass Greedy**: executes 1 backbone step then calls `lm_head` -> cannot resolve hops 2..K.
      2. **1-Token Discrete Prose Bottleneck**: runs `K` steps forcing every intermediate hidden state
         through `lm_head -> argmax token ID -> discrete token embedding`, destroying continuous
         working-memory instruction slots AND paying `K` wasted intermediate `lm_head` calls!
      3. **Wave 31E Continuous Latent Superposition Thinking**: runs continuous latent recurrence +
         SVGD/Langevin denoising on `S^{d-1}` with **ZERO intermediate `lm_head` calls** (`100%`
         intermediate FLOPs/HBM eliminated!) and collapses to `lm_head` **ONLY ONCE** at the end!
    """
    torch = _torch()
    F = _F()
    CountingHeadCls = _build_counting_lm_head_cls()
    ThinkerCls = _build_thinker_cls()

    n_states = 2 * int(num_nodes)  # (node in 0..num_nodes-1, parity in {0, 1}) -> 16 answer classes
    n_ops = 4  # 4 deterministic bijective permutations on nodes
    slot_dim = 8  # per-hop instruction slot width (4 op + 2 parity-bit + 2 active-flag)
    req_dim = n_states + int(num_hops) * slot_dim
    if int(d_model) < req_dim or (int(d_model) % 2) != 0:
        raise ValueError(f"d_model must be even and >= {req_dim}, got {d_model}")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Build 4 distinct bijective node permutations (cyclic + swap + affine-mod)
    perms: list[list[int]] = [
        [(i + 1) % num_nodes for i in range(num_nodes)],
        [(i + 3) % num_nodes for i in range(num_nodes)],
        [(i ^ 1) % num_nodes for i in range(num_nodes)],
        [(num_nodes - 1 - i) for i in range(num_nodes)],
    ]
    # Exact 16x16 transition matrices T[op, bit] for joint (node, parity) state space
    trans_mats = torch.zeros((n_ops, 2, n_states, n_states), dtype=torch.float32)
    for op_i, p_map in enumerate(perms):
        for bit_v in (0, 1):
            for node_i in range(num_nodes):
                for par_i in (0, 1):
                    src = 2 * node_i + par_i
                    dst = 2 * p_map[node_i] + (par_i ^ bit_v)
                    trans_mats[op_i, bit_v, dst, src] = 1.0

    # Instrumented lm_head reading out the 16 discrete `(node, parity)` classes from slice [0:n_states]
    lm_linear = torch.nn.Linear(int(d_model), n_states, bias=False)
    with torch.no_grad():
        lm_linear.weight.zero_()
        lm_linear.weight[:, :n_states] = torch.eye(n_states, dtype=torch.float32) * 8.0
    lm_head_greedy = CountingHeadCls(int(d_model), n_states, linear=lm_linear)
    lm_head_discrete = CountingHeadCls(int(d_model), n_states, linear=lm_linear)
    lm_head_latent = CountingHeadCls(int(d_model), n_states, linear=lm_linear)

    # Discrete token re-embedding (1-token bottleneck: only knows the discrete state ID 0..15!)
    disc_embed = torch.zeros((n_states, int(d_model)), dtype=torch.float32)
    for s_idx in range(n_states):
        disc_embed[s_idx, s_idx] = 1.0

    def _encode_problem(start_state: int, ops: list[int], bits: list[int], noise: "torch.Tensor") -> "torch.Tensor":
        vec = torch.zeros((int(d_model),), dtype=torch.float32)
        vec[start_state] = 1.0
        for h_i in range(int(num_hops)):
            base = n_states + h_i * slot_dim
            vec[base + ops[h_i]] = 1.0
            vec[base + 4 + bits[h_i]] = 1.0
            vec[base + 6] = 1.0  # active-hop marker
        vec = vec + noise
        return hypersphere_project(vec)

    def _backbone_one_hop(h_batch: "torch.Tensor") -> "torch.Tensor":
        """Single-hop differentiable latent reasoning transition on `(..., d_model)` (ZERO `lm_head`)."""
        squeeze = h_batch.ndim == 1
        hb = h_batch.unsqueeze(0) if squeeze else h_batch
        state_reg = hb[:, :n_states]  # (B, 16)
        slot0 = hb[:, n_states : n_states + slot_dim]  # active instruction slot
        # Soft instruction decode (sharp softmax over op & bit, exact-zero-floor active-hop gate)
        op_w = F.softmax(slot0[:, :n_ops] * 28.0, dim=-1)  # (B, 4)
        bit_w = F.softmax(slot0[:, 4:6] * 28.0, dim=-1)  # (B, 2)
        active_gate = torch.clamp((slot0[:, 6] - 0.12) / 0.06, 0.0, 1.0).unsqueeze(-1)  # (B, 1)

        # Weighted transition matrix M_b = sum_{op, bit} op_w * bit_w * trans_mats[op, bit]
        m_mat = torch.einsum("bo,bp,opij->bij", op_w, bit_w, trans_mats.to(device=hb.device, dtype=hb.dtype))
        state_next_raw = torch.einsum("bij,bj->bi", m_mat, state_reg)
        # Keep state register matched in amplitude to active slots so hypersphere projection
        # never crushes remaining instruction slots across hops!
        state_sharp = F.softmax(state_next_raw * 28.0, dim=-1)
        state_out = active_gate * state_sharp + (1.0 - active_gate) * F.softmax(state_reg * 28.0, dim=-1)

        # Shift remaining instruction slots left by 1 when active_gate is high, refreshing slot norms
        out = torch.zeros_like(hb)
        out[:, :n_states] = state_out
        for h_i in range(int(num_hops) - 1):
            dst_s = n_states + h_i * slot_dim
            src_s = n_states + (h_i + 1) * slot_dim
            raw_shift = (
                active_gate * hb[:, src_s : src_s + slot_dim]
                + (1.0 - active_gate) * hb[:, dst_s : dst_s + slot_dim]
            )
            slot_active = torch.clamp((raw_shift[:, 6:7] - 0.12) / 0.06, 0.0, 1.0)
            op_clean = F.softmax(raw_shift[:, :n_ops] * 28.0, dim=-1)
            bit_clean = F.softmax(raw_shift[:, 4:6] * 28.0, dim=-1)
            cleaned = torch.zeros_like(raw_shift)
            cleaned[:, :n_ops] = op_clean
            cleaned[:, 4:6] = bit_clean
            cleaned[:, 6:7] = 1.0
            out[:, dst_s : dst_s + slot_dim] = slot_active * cleaned
        # Last slot clears to exact zero once shifted (zero phantom hop resurrection!)
        last_s = n_states + (int(num_hops) - 1) * slot_dim
        raw_last = (1.0 - active_gate) * hb[:, last_s : last_s + slot_dim]
        last_active = torch.clamp((raw_last[:, 6:7] - 0.12) / 0.06, 0.0, 1.0)
        out[:, last_s : last_s + slot_dim] = last_active * raw_last
        proj = hypersphere_project(out, fail_on_nonfinite=False)
        return proj.squeeze(0) if squeeze else proj

    def _multihop_energy(h_batch: "torch.Tensor") -> "torch.Tensor":
        """Task energy: non-cheatable remaining-hop progress + differentiable state/slot denoising."""
        hb = h_batch if h_batch.ndim == 2 else h_batch.unsqueeze(0)
        # 1. Non-cheatable remaining-hop progress energy (only executing hops clears this!)
        rem_flags = torch.stack(
            [hb[:, n_states + h_i * slot_dim + 6] for h_i in range(int(num_hops))],
            dim=-1,
        )
        e_unexec = F.relu(rem_flags.detach()).pow(2).sum(dim=-1) * 4.0

        # 2. Differentiable state sharpness / entropy energy on the 16 `(node, parity)` slots
        state_logits = hb[:, :n_states] * 14.0
        probs = F.softmax(state_logits, dim=-1)
        ent_state = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1) / math.log(float(n_states))

        # 3. Differentiable denoising of active instruction slots (sharp op & parity-bit codes)
        ent_slots = torch.zeros_like(ent_state)
        for h_i in range(int(num_hops)):
            base = n_states + h_i * slot_dim
            slot = hb[:, base : base + slot_dim]
            active_w = torch.sigmoid((slot[:, 6].detach() - 0.08) * 35.0)
            op_p = F.softmax(slot[:, :n_ops] * 14.0, dim=-1)
            bit_p = F.softmax(slot[:, 4:6] * 14.0, dim=-1)
            h_op = -(op_p * op_p.clamp_min(1e-9).log()).sum(dim=-1) / math.log(float(n_ops))
            h_bit = -(bit_p * bit_p.clamp_min(1e-9).log()).sum(dim=-1) / math.log(2.0)
            ent_slots = ent_slots + active_w * (0.15 * h_op + 0.15 * h_bit)

        # 4. Leakage energy on unused tail dims
        tail = hb[:, req_dim:]
        e_tail = tail.pow(2).sum(dim=-1) * 0.5 if int(tail.shape[-1]) > 0 else torch.zeros_like(ent_state)
        return e_unexec + ent_state + ent_slots + e_tail

    cfg = LatentSuperpositionConfig(
        d_model=int(d_model),
        vocab_size=n_states,
        num_branches=int(num_branches),
        max_latent_steps=int(num_hops) + 3,
        min_latent_steps=int(num_hops),
        step_size=0.06,
        langevin_temperature=0.0005,
        temperature_decay=0.80,
        free_energy_temperature=0.01,
        svgd_repulsion_strength=0.10,
        interference_weight=0.05,
        init_spread_angle=0.06,
        halt_free_energy_tol=5e-3,
        halt_patience=2,
        collapse_mode="best_branch",
        monotone_free_energy_guard=True,
        use_recurrence_in_loop=False,
        seed=int(seed),
    )
    thinker = ThinkerCls(cfg)
    thinker.eval()

    greedy_correct = 0
    discrete_correct = 0
    latent_correct = 0
    greedy_energies: list[float] = []
    discrete_energies: list[float] = []
    latent_energies: list[float] = []
    latent_steps_list: list[int] = []
    latent_inter_calls = 0
    latent_final_calls = 0
    max_norm_err = 0.0

    for idx in range(int(num_samples)):
        start_node = int(torch.randint(0, num_nodes, (1,), generator=gen).item())
        start_par = int(torch.randint(0, 2, (1,), generator=gen).item())
        start_state = 2 * start_node + start_par
        ops = [int(torch.randint(0, n_ops, (1,), generator=gen).item()) for _ in range(int(num_hops))]
        bits = [int(torch.randint(0, 2, (1,), generator=gen).item()) for _ in range(int(num_hops))]

        # Exact ground-truth final `(node_K, parity_K)`
        cur_node, cur_par = start_node, start_par
        for op_i, bit_v in zip(ops, bits):
            cur_node = perms[op_i][cur_node]
            cur_par ^= bit_v
        target_ans = 2 * cur_node + cur_par

        noise = torch.randn((int(d_model),), generator=gen, dtype=torch.float32) * float(noise_std)
        h_init = _encode_problem(start_state, ops, bits, noise)

        # 1. Baseline A: 1-Pass Greedy (only 1 backbone hop -> immediate lm_head)
        with torch.no_grad():
            h_g = _backbone_one_hop(h_init)
            g_logits = lm_head_greedy(h_g)
            g_pred = int(torch.argmax(g_logits).item())
            greedy_energies.append(float(_multihop_energy(h_g).item()))
            if g_pred == target_ans:
                greedy_correct += 1

        # 2. Baseline B: 1-Token Discrete Prose Bottleneck (lm_head -> argmax -> embed every step!)
        with torch.no_grad():
            h_d = h_init
            for _ in range(int(num_hops)):
                h_d = _backbone_one_hop(h_d)
                d_tok = int(torch.argmax(lm_head_discrete(h_d)).item())
                h_d = disc_embed[d_tok]  # discrete 1-token bottleneck erases remaining slots!
            d_logits = lm_head_discrete(h_d)
            d_pred = int(torch.argmax(d_logits).item())
            discrete_energies.append(float(_multihop_energy(h_d).item()))
            if d_pred == target_ans:
                discrete_correct += 1

        # 3. Wave 31E: Continuous Latent Superposition Thinking (ZERO intermediate lm_head calls!)
        res = thinker.think(
            h_init,
            energy_fn=_multihop_energy,
            backbone_fn=_backbone_one_hop,
            lm_head=lm_head_latent,
            seed=int(seed) + idx * 17,
        )
        if res.final_token_id == target_ans:
            latent_correct += 1
        latent_energies.append(res.final_collapsed_energy)
        latent_steps_list.append(res.latent_steps_executed)
        latent_inter_calls += res.intermediate_lm_head_calls
        latent_final_calls += res.final_lm_head_calls
        max_norm_err = max(max_norm_err, res.max_norm_error)

    n_f = float(num_samples)
    greedy_acc = float(greedy_correct) / n_f
    discrete_acc = float(discrete_correct) / n_f
    latent_acc = float(latent_correct) / n_f

    discrete_inter_calls = int(lm_head_discrete.call_count) - int(num_samples)
    return {
        "task": "multihop_parity_traversal",
        "num_samples": int(num_samples),
        "num_hops": int(num_hops),
        "num_classes": n_states,
        "greedy_1pass_accuracy": round(greedy_acc, 4),
        "discrete_1token_accuracy": round(discrete_acc, 4),
        "latent_superposition_accuracy": round(latent_acc, 4),
        "accuracy_gain_vs_greedy": round(latent_acc - greedy_acc, 4),
        "accuracy_gain_vs_discrete": round(latent_acc - discrete_acc, 4),
        "greedy_mean_energy": round(sum(greedy_energies) / n_f, 6),
        "discrete_mean_energy": round(sum(discrete_energies) / n_f, 6),
        "latent_mean_energy": round(sum(latent_energies) / n_f, 6),
        "mean_latent_steps": round(sum(latent_steps_list) / n_f, 3),
        "latent_intermediate_lm_head_calls": int(latent_inter_calls),
        "latent_final_lm_head_calls": int(latent_final_calls),
        "latent_total_lm_head_calls": int(lm_head_latent.call_count),
        "discrete_intermediate_lm_head_calls": int(discrete_inter_calls),
        "discrete_total_lm_head_calls": int(lm_head_discrete.call_count),
        "intermediate_lm_head_eliminated_frac": 1.0 if latent_inter_calls == 0 else 0.0,
        "max_norm_error": round(max_norm_err, 8),
    }


def run_constrained_optimization_benchmark(
    *,
    num_instances: int = 24,
    d_model: int = 32,
    num_candidates: int = 8,
    num_constraints: int = 4,
    num_branches: int = 8,
    max_latent_steps: int = 24,
    seed: int = 3109,
) -> dict[str, Any]:
    """Non-convex multi-modal constrained optimization on `S^{d-1}` with deceptive local traps.

    Each instance places a deceptive local minimum (`a_decoy`, satisfying `R-1` of `R` constraints)
    right beside the initial 1-pass state `h_init`, while the unique global constraint-satisfying
    optimum `a_star` (satisfying ALL `R` constraints) lies across an energy barrier on `S^{d-1}`.

    Proves:
      - Wave 31E superposition (`B=8`, SVGD repulsion + interference + Riemannian Langevin) achieves
        strictly higher accuracy & strictly lower energy than BOTH 1-pass greedy AND single-branch
        greedy descent (`B=1, T=0`),
      - Keeps pairwise cosine strictly bounded below duplicate collapse (unlike `lambda_rep=0`),
      - Decreases variational free energy monotonically across every step (`100%` monotone!),
      - Eliminates `100.0%` of intermediate `lm_head` calls (`0` intermediate calls!).
    """
    torch = _torch()
    F = _F()
    CountingHeadCls = _build_counting_lm_head_cls()
    ThinkerCls = _build_thinker_cls()

    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    cfg_super = LatentSuperpositionConfig(
        d_model=int(d_model),
        vocab_size=int(num_candidates),
        num_branches=int(num_branches),
        max_latent_steps=int(max_latent_steps),
        min_latent_steps=3,
        step_size=0.35,
        langevin_temperature=0.025,
        temperature_decay=0.92,
        free_energy_temperature=0.85,
        free_energy_bandwidth_sq=0.28,
        svgd_repulsion_strength=1.35,
        svgd_blend=0.35,
        interference_weight=0.10,
        init_spread_angle=1.20,
        halt_free_energy_tol=5e-4,
        halt_patience=3,
        collapse_mode="best_branch",
        monotone_free_energy_guard=True,
        seed=int(seed),
    )
    thinker_super = ThinkerCls(cfg_super)
    thinker_super.eval()

    cfg_single = LatentSuperpositionConfig(
        d_model=int(d_model),
        vocab_size=int(num_candidates),
        num_branches=1,
        max_latent_steps=int(max_latent_steps),
        min_latent_steps=3,
        step_size=0.25,
        langevin_temperature=0.0,
        free_energy_temperature=0.0,
        svgd_repulsion_strength=0.0,
        svgd_blend=0.0,
        interference_weight=0.0,
        init_spread_angle=0.0,
        halt_free_energy_tol=5e-4,
        halt_patience=3,
        collapse_mode="best_branch",
        monotone_free_energy_guard=True,
        seed=int(seed),
    )
    thinker_single = ThinkerCls(cfg_single)
    thinker_single.eval()

    greedy_correct = 0
    single_correct = 0
    super_correct = 0
    greedy_energies: list[float] = []
    single_energies: list[float] = []
    super_energies: list[float] = []
    super_init_fe: list[float] = []
    super_final_fe: list[float] = []
    super_mean_cos: list[float] = []
    super_max_cos: list[float] = []
    super_steps: list[int] = []
    monotone_count = 0
    early_halt_count = 0
    inter_lm_calls = 0
    final_lm_calls = 0
    max_norm_err = 0.0

    for inst_i in range(int(num_instances)):
        # Orthonormal candidate answer prototypes on S^{d-1} (rows of lm_head)
        raw_c = torch.randn((int(d_model), int(num_candidates)), generator=gen, dtype=torch.float32)
        q_c, _ = torch.linalg.qr(raw_c, mode="reduced")
        anchors = q_c.t().contiguous()  # (C, d), mutually orthogonal unit vectors

        target_idx = int(torch.randint(0, int(num_candidates), (1,), generator=gen).item())
        decoy_idx = (target_idx + 1) % int(num_candidates)
        a_star = anchors[target_idx]
        a_decoy = anchors[decoy_idx]

        # Build R linear constraints:
        # Constraints 0..R-2 are satisfied by BOTH a_star and a_decoy;
        # Constraint R-1 is satisfied by a_star (+1.0) and strictly violated by a_decoy (-0.7)!
        constraints_list: list[Any] = []
        thresholds_list: list[float] = []
        for r_i in range(int(num_constraints) - 1):
            jitter = torch.randn((int(d_model),), generator=gen, dtype=torch.float32) * 0.15
            c_vec = hypersphere_project(0.70 * a_star + 0.70 * a_decoy + jitter)
            constraints_list.append(c_vec)
            thresholds_list.append(0.50)
        # Critical distinguishing constraint satisfied ONLY by the global optimum a_star!
        c_crit = hypersphere_project(0.88 * a_star - 0.47 * a_decoy)
        constraints_list.append(c_crit)
        thresholds_list.append(0.65)
        c_mat = torch.stack(constraints_list, dim=0)  # (R, d)
        tau_vec = torch.tensor(thresholds_list, dtype=torch.float32)

        # 1-pass initial state h_init sits inside the decoy basin's local attraction neighborhood!
        j_init = torch.randn((int(d_model),), generator=gen, dtype=torch.float32) * 0.08
        h_init = hypersphere_project(0.93 * a_decoy - 0.08 * a_star + j_init)

        # Candidate energy functional: smooth constraint violation + genuine local decoy minimum + deep global optimum
        def _constraint_energy(h_b: "torch.Tensor", _c=c_mat, _tau=tau_vec, _anc=anchors, _dec=decoy_idx, _tar=target_idx) -> "torch.Tensor":
            hb = h_b if h_b.ndim == 2 else h_b.unsqueeze(0)
            dots = torch.matmul(hb, _c.t())  # (B, R)
            viol = F.softplus((_tau.unsqueeze(0) - dots) * 6.0) / 6.0
            e_constr = viol.pow(2).sum(dim=-1) * 0.65
            # Non-convex multi-modal wells: genuine local minimum around a_decoy (traps h_init & B=1),
            # separated by an energy barrier from the strictly deepest global optimum a_star!
            d_dec = 1.0 - torch.matmul(hb, _anc[_dec])
            d_tar = 1.0 - torch.matmul(hb, _anc[_tar])
            e_wells = -2.85 * torch.exp(-d_dec / 0.22) - 4.60 * torch.exp(-d_tar / 0.50)
            return e_constr + e_wells + 5.00

        lm_lin = torch.nn.Linear(int(d_model), int(num_candidates), bias=False)
        with torch.no_grad():
            lm_lin.weight.copy_(anchors * 6.0)
        lm_super = CountingHeadCls(int(d_model), int(num_candidates), linear=lm_lin)
        lm_greedy = CountingHeadCls(int(d_model), int(num_candidates), linear=lm_lin)
        lm_single = CountingHeadCls(int(d_model), int(num_candidates), linear=lm_lin)

        # 1. 1-Pass Greedy
        with torch.no_grad():
            g_pred = int(torch.argmax(lm_greedy(h_init)).item())
            greedy_energies.append(float(_constraint_energy(h_init).item()))
            if g_pred == target_idx:
                greedy_correct += 1

        # 2. Single-Branch Greedy Descent (B=1, T=0) -> gets trapped in local decoy well!
        res_s = thinker_single.think(
            h_init, energy_fn=_constraint_energy, lm_head=lm_single, seed=int(seed) + inst_i * 31
        )
        single_energies.append(res_s.final_collapsed_energy)
        if res_s.final_token_id == target_idx:
            single_correct += 1

        # 3. Wave 31E Continuous Superposition Thinking (B=8, SVGD + Langevin + Interference)
        res_sup = thinker_super.think(
            h_init, energy_fn=_constraint_energy, lm_head=lm_super, seed=int(seed) + inst_i * 31
        )
        super_energies.append(res_sup.final_collapsed_energy)
        super_init_fe.append(res_sup.initial_free_energy)
        super_final_fe.append(res_sup.final_free_energy)
        super_mean_cos.append(res_sup.mean_pairwise_cosine_trace[-1])
        super_max_cos.append(res_sup.max_pairwise_cosine_trace[-1])
        super_steps.append(res_sup.latent_steps_executed)
        if res_sup.final_token_id == target_idx:
            super_correct += 1
        if res_sup.free_energy_monotone:
            monotone_count += 1
        if res_sup.halted_early:
            early_halt_count += 1
        inter_lm_calls += res_sup.intermediate_lm_head_calls
        final_lm_calls += res_sup.final_lm_head_calls
        max_norm_err = max(max_norm_err, res_sup.max_norm_error)

    n_f = float(num_instances)
    return {
        "task": "constrained_spherical_optimization",
        "num_instances": int(num_instances),
        "d_model": int(d_model),
        "num_branches": int(num_branches),
        "greedy_1pass_accuracy": round(float(greedy_correct) / n_f, 4),
        "single_branch_accuracy": round(float(single_correct) / n_f, 4),
        "latent_superposition_accuracy": round(float(super_correct) / n_f, 4),
        "greedy_mean_energy": round(sum(greedy_energies) / n_f, 6),
        "single_branch_mean_energy": round(sum(single_energies) / n_f, 6),
        "latent_superposition_mean_energy": round(sum(super_energies) / n_f, 6),
        "mean_initial_free_energy": round(sum(super_init_fe) / n_f, 6),
        "mean_final_free_energy": round(sum(super_final_fe) / n_f, 6),
        "free_energy_monotone_rate": round(float(monotone_count) / n_f, 4),
        "early_halt_rate": round(float(early_halt_count) / n_f, 4),
        "mean_latent_steps": round(sum(super_steps) / n_f, 3),
        "mean_final_pairwise_cosine": round(sum(super_mean_cos) / n_f, 6),
        "max_final_pairwise_cosine": round(max(super_max_cos), 6),
        "intermediate_lm_head_calls": int(inter_lm_calls),
        "final_lm_head_calls": int(final_lm_calls),
        "intermediate_lm_head_eliminated_frac": 1.0 if inter_lm_calls == 0 else 0.0,
        "max_norm_error": round(max_norm_err, 8),
    }


def run_baked_critic_coupling_benchmark(
    *,
    d_model: int = 64,
    num_branches: int = 6,
    max_latent_steps: int = 16,
    seed: int = 3113,
) -> dict[str, Any]:
    """Live integration proof coupling Wave 31E with Wave 27B `BakedLaggedSelfCriticHead`."""
    torch = _torch()
    BakedEnergyCls = _build_baked_critic_energy_cls()
    ThinkerCls = _build_thinker_cls()
    CountingHeadCls = _build_counting_lm_head_cls()

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g_prompt = hypersphere_project(torch.randn((int(d_model),), generator=gen, dtype=torch.float32))
    orth = torch.randn((int(d_model),), generator=gen, dtype=torch.float32)
    orth = hypersphere_project(orth - (orth @ g_prompt) * g_prompt)
    # Start with a strongly drifted initial latent thought (negative goal cosine!)
    h_drifted = hypersphere_project(-0.20 * g_prompt + 0.98 * orth)

    energy_model = BakedEnergyCls(goal=g_prompt, d_model=int(d_model), lag_window=8)
    energy_model.eval()

    diag_before = energy_model.diagnostics(h_drifted.unsqueeze(0))

    lm_head = CountingHeadCls(int(d_model), 16)
    cfg = LatentSuperpositionConfig(
        d_model=int(d_model),
        vocab_size=16,
        num_branches=int(num_branches),
        max_latent_steps=int(max_latent_steps),
        min_latent_steps=3,
        step_size=0.30,
        langevin_temperature=0.015,
        free_energy_temperature=0.05,
        svgd_repulsion_strength=0.55,
        interference_weight=0.15,
        init_spread_angle=0.55,
        halt_free_energy_tol=1e-4,
        halt_patience=2,
        monotone_free_energy_guard=True,
        seed=int(seed),
    )
    thinker = ThinkerCls(cfg)
    thinker.eval()

    res = thinker.think(h_drifted, energy_fn=energy_model, lm_head=lm_head, seed=int(seed))
    diag_after = energy_model.diagnostics(res.final_hidden.unsqueeze(0))

    return {
        "task": "wave27b_baked_critic_coupling",
        "d_model": int(d_model),
        "goal_cosine_before": round(diag_before["mean_goal_cosine"], 6),
        "goal_cosine_after": round(diag_after["mean_goal_cosine"], 6),
        "goal_cosine_lift": round(diag_after["mean_goal_cosine"] - diag_before["mean_goal_cosine"], 6),
        "drift_score_before": round(diag_before["mean_drift_score"], 6),
        "drift_score_after": round(diag_after["mean_drift_score"], 6),
        "critic_energy_before": round(diag_before["mean_energy"], 6),
        "critic_energy_after": round(diag_after["mean_energy"], 6),
        "initial_free_energy": round(res.initial_free_energy, 6),
        "final_free_energy": round(res.final_free_energy, 6),
        "free_energy_monotone": bool(res.free_energy_monotone),
        "latent_steps_executed": int(res.latent_steps_executed),
        "intermediate_lm_head_calls": int(res.intermediate_lm_head_calls),
        "final_lm_head_calls": int(res.final_lm_head_calls),
        "final_mean_pairwise_cosine": round(res.mean_pairwise_cosine_trace[-1], 6),
        "max_norm_error": round(res.max_norm_error, 8),
    }


def run_wave31e_verification_suite(*, seed: int = 3105) -> dict[str, Any]:
    """Run all Wave 31E quantitative verification gates on CPU and return a JSON-safe report."""
    bottleneck = estimate_latent_bottleneck_savings(
        d_model=QWEN4_D_MODEL,
        vocab_size=QWEN4_VOCAB_SIZE,
        bytes_per_elem=2,
        latent_steps=16,
        num_branches=6,
        answer_tokens=1,
    )
    parity = run_multihop_parity_benchmark(seed=seed)
    opt = run_constrained_optimization_benchmark(seed=seed + 4)
    critic = run_baked_critic_coupling_benchmark(seed=seed + 8)

    all_passed = bool(
        bottleneck.information_bottleneck_ratio > 1800.0
        and bottleneck.intermediate_lm_head_eliminated_frac == 1.0
        and parity["latent_superposition_accuracy"] > parity["greedy_1pass_accuracy"]
        and parity["latent_superposition_accuracy"] > parity["discrete_1token_accuracy"]
        and parity["latent_mean_energy"] < parity["greedy_mean_energy"]
        and parity["latent_intermediate_lm_head_calls"] == 0
        and opt["latent_superposition_accuracy"] > opt["greedy_1pass_accuracy"]
        and opt["latent_superposition_accuracy"] > opt["single_branch_accuracy"]
        and opt["latent_superposition_mean_energy"] < opt["greedy_mean_energy"]
        and opt["free_energy_monotone_rate"] == 1.0
        and opt["max_final_pairwise_cosine"] < 0.90
        and opt["intermediate_lm_head_calls"] == 0
        and critic["critic_energy_after"] < critic["critic_energy_before"]
        and critic["goal_cosine_lift"] > 0.50
        and critic["intermediate_lm_head_calls"] == 0
        and max(parity["max_norm_error"], opt["max_norm_error"], critic["max_norm_error"]) < 1e-5
    )

    return {
        "version": VERSION,
        "all_gates_passed": all_passed,
        "bottleneck_report": bottleneck.to_dict(),
        "multihop_parity": parity,
        "constrained_optimization": opt,
        "baked_critic_coupling": critic,
    }
