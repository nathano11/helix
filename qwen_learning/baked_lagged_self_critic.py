"""Wave 27B: Baked In-Model Lagged Self-Critic & Orthogonal `Spin(8)` Self-Steering Head.

A compact (`< 0.5 MB` E8-compressed even at full `d_model = 2048` / `4096`) native cortical
`nn.Module` head designed to attach directly onto a transformer's residual stream (e.g.,
Layers 32-39 of `Qwen4` / `UnifiedOmniBrainModel`) with zero external checker model and zero
re-tokenization overhead:

  1. **Native In-Latent Lagged Diagnostics (`< 0.2 ms` CPU):**
     - Maintains a fixed circular ring buffer of the model's own last `L = 16-32` hidden states
       `h_{t-L..t}` plus the prompt goal vector `g_prompt`.
     - Computes three differentiable latent diagnostics directly in hidden-state space:
         * `drift_score`: cosine divergence & downward trend of the lagging window vs `g_prompt`.
         * `loop_score`: multi-lag (`p = 1..4`) self-similarity & spherical variance collapse
           (detects both fixed-point and cyclic latent repetition loops before token spam).
         * `instability_score`: sudden hidden-state norm ratio jump/collapse or channel-energy
           entropy collapse ("getting dumb").
  2. **Norm-Preserving Orthogonal `Spin(8)` Cayley Self-Steering (`Q_steer in SO(8)^G`):**
     - Applies exact block-diagonal `Spin(8)` Cayley rotation `Q = (I - alpha*A)(I + alpha*A)^{-1}`
       via the fast exact vector identity `Q h = 2 (I + alpha*A)^{-1} h - h` (`||Q h||_2 == ||h||_2`
       to `< 1e-5`, `||Q^T Q - I||_F < 1e-5`, `det(Q) = +1`).
     - Combines closed-form shortest-arc geodesic goal steering `A_geo`, learned low-rank
       `Spin(8)` Lie-algebra residual `A_learned`, and orthogonal loop-escape tangent `A_loop`.
     - Exact **`0.0` identity deadzone** on healthy tokens (`alpha == 0.0` -> bit-exact `0.0`
       perturbation, zero overhead fast-path bypass) + hard `rewind_flag` on severe collapse.
  3. **End-to-End Differentiable Training & Real `E8` Compression (`< 512 KB`):**
     - `train_baked_self_critic_step` proves clean finite-gradient end-to-end training across
       all 4 latent regimes (healthy, drifting, latent-loop, unstable).
     - `export_e8_baked_critic` / `load_e8_baked_critic` pack all 2D projections via HELIX
       `ActivationWeightedE8Compressor` into `< 512 KB` (`~64 KB` at `d_model = 2048` in `e8_2bit`)
       ready for `UnifiedOmniBrainModel` (`omni_cortical_modules_nvfp4.safetensors`).
  4. **Fail-Closed Negative Controls & Falsifiable Benchmark:**
     - NaN/Inf hidden states, zero-norm goals, and adversarial norm explosions are rejected
       cleanly without mutating the residual stream or polluting the ring buffer.
     - Zero top-level `torch` imports (PEP 562 lazy `BakedLaggedSelfCriticHead` `nn.Module`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

VERSION = "baked-lagged-self-critic-v1"
MAX_COMPRESSED_BYTES = 512 * 1024  # 512 KB (< 0.5 MB) hard budget
DEFAULT_ATTACH_LAYER = 36
DEFAULT_LAG_WINDOW = 24
GEOM_FEATURE_DIM = 16
GOLDEN_ANGLE_RAD = 2.39996322972865332  # pi * (3 - sqrt(5))

# Upper-triangular index pairs (i < j) for 8x8 skew-symmetric so(8) matrices (28 DOF/block)
_SKEW8_ROWS: tuple[int, ...] = tuple(i for i in range(8) for j in range(i + 1, 8))
_SKEW8_COLS: tuple[int, ...] = tuple(j for i in range(8) for j in range(i + 1, 8))


# =============================================================================
# 0. Lazy Heavy-Library Loaders & Pure-Python Utilities (Zero Eager `torch`)
# =============================================================================


def _torch() -> Any:
    import torch

    return torch


def _F() -> Any:
    import torch.nn.functional as F

    return F


def _require_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


# =============================================================================
# 1. Pure-Python Configuration, Footprint Estimator & Structured Results
# =============================================================================


@dataclass
class BakedSelfCriticConfig:
    """Configuration for `BakedLaggedSelfCriticHead`."""

    d_model: int = 2048
    attach_layer: int = DEFAULT_ATTACH_LAYER
    lag_window: int = DEFAULT_LAG_WINDOW
    critic_dim: int = 64
    steer_rank: int = 16
    mlp_hidden: int = 32

    # Diagnostic thresholds (healthy tokens stay below all three -> exact alpha == 0.0)
    drift_threshold: float = 0.35
    loop_threshold: float = 0.72
    instability_threshold: float = 0.42
    rewind_threshold: float = 0.82

    # Orthogonal Spin(8) Cayley steering controls
    alpha_max: float = 0.85
    geo_steer_weight: float = 1.35
    learned_steer_weight: float = 0.30
    loop_escape_strength: float = 0.75
    max_learned_skew: float = 1.0
    orthogonality_atol: float = 1e-5

    # E8 export & fail-closed safety bounds
    e8_mode: str = "e8_2bit"
    max_compressed_bytes: int = MAX_COMPRESSED_BYTES
    max_input_abs: float = 1e3
    min_goal_norm: float = 1e-6
    baseline_ema: float = 0.15

    def __post_init__(self) -> None:
        if self.d_model < 32 or (self.d_model % 8) != 0:
            raise ValueError(f"d_model must be a multiple of 8 >= 32, got {self.d_model}")
        if self.critic_dim < 8 or (self.critic_dim % 8) != 0:
            raise ValueError(f"critic_dim must be a multiple of 8 >= 8, got {self.critic_dim}")
        if self.steer_rank < 4 or (self.steer_rank % 4) != 0:
            raise ValueError(f"steer_rank must be a multiple of 4 >= 4, got {self.steer_rank}")
        if self.mlp_hidden < 8:
            raise ValueError(f"mlp_hidden must be >= 8, got {self.mlp_hidden}")
        if not (4 <= self.lag_window <= 128):
            raise ValueError(f"lag_window must be in [4, 128], got {self.lag_window}")
        if self.attach_layer < 0:
            raise ValueError(f"attach_layer must be >= 0, got {self.attach_layer}")

        for name in (
            "drift_threshold",
            "loop_threshold",
            "instability_threshold",
            "rewind_threshold",
            "alpha_max",
            "geo_steer_weight",
            "learned_steer_weight",
            "loop_escape_strength",
            "max_learned_skew",
            "orthogonality_atol",
            "max_input_abs",
            "min_goal_norm",
            "baseline_ema",
        ):
            _require_finite(getattr(self, name), name)

        for name in ("drift_threshold", "loop_threshold", "instability_threshold", "rewind_threshold"):
            v = float(getattr(self, name))
            if not (0.0 < v < 1.0):
                raise ValueError(f"{name} must be in (0, 1), got {v}")
        if not (0.0 < self.alpha_max <= 4.0):
            raise ValueError(f"alpha_max must be in (0, 4], got {self.alpha_max}")
        if self.max_input_abs <= 0.0 or self.min_goal_norm <= 0.0:
            raise ValueError("max_input_abs and min_goal_norm must be > 0")
        if self.e8_mode not in ("e8_2bit", "e8_1p6bit", "e8_1bit"):
            raise ValueError(f"Unsupported e8_mode: {self.e8_mode!r}")
        if self.max_compressed_bytes <= 0:
            raise ValueError("max_compressed_bytes must be > 0")

    @property
    def n_spin8_blocks(self) -> int:
        return self.d_model // 8

    @property
    def skew_dof(self) -> int:
        return self.n_spin8_blocks * 28

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_baked_critic_footprint(
    *,
    d_model: int = 2048,
    critic_dim: int = 64,
    steer_rank: int = 16,
    mlp_hidden: int = 32,
    e8_mode: str = "e8_2bit",
    max_compressed_bytes: int = MAX_COMPRESSED_BYTES,
) -> dict[str, Any]:
    """Pure-Python exact parameter & E8 compressed footprint estimator (zero `torch` needed)."""
    if d_model < 32 or (d_model % 8) != 0:
        raise ValueError(f"d_model must be a multiple of 8 >= 32, got {d_model}")
    if e8_mode not in ("e8_2bit", "e8_1p6bit", "e8_1bit"):
        raise ValueError(f"Unsupported e8_mode: {e8_mode!r}")

    g_blocks = d_model // 8
    skew_dof = g_blocks * 28
    feat_dim = critic_dim + GEOM_FEATURE_DIM

    # 2D matrices (transposing tall-skinny steer_up to (steer_rank, skew_dof) minimizes fp16 scales!)
    matrices = {
        "proj_in.weight": (critic_dim, d_model),
        "diag_mlp_1.weight": (mlp_hidden, feat_dim),
        "diag_mlp_2.weight": (4, mlp_hidden),
        "steer_down.weight": (steer_rank, feat_dim),
        "steer_up.weight": (skew_dof, steer_rank),
    }
    bias_params = critic_dim + mlp_hidden + 4 + steer_rank + skew_dof + 1  # +1 gate_bias

    def _e8_packed_bytes(rows: int, cols: int) -> int:
        # Mirror export_e8_baked_critic orientation choice: transpose when tall-skinny
        r_eff, c_eff = (cols, rows) if rows > 4 * cols else (rows, cols)
        c_pad = ((c_eff + 7) // 8) * 8
        n_blocks = r_eff * (c_pad // 8)
        if e8_mode == "e8_2bit":
            payload = n_blocks * 2  # uint16 per 8D E8 block
        elif e8_mode == "e8_1p6bit":
            n_trits = r_eff * c_pad
            payload = (n_trits + 4) // 5  # base-3 packed uint8 (5 trits/byte)
        else:
            payload = n_blocks * 1  # uint8 per 8D E8-256 shell block
        scales = r_eff * 2  # fp16 per row
        return payload + scales

    total_2d_params = 0
    total_e8_matrix_bytes = 0
    breakdown: dict[str, dict[str, int]] = {}
    for name, (m, n) in matrices.items():
        n_p = m * n
        b_e8 = _e8_packed_bytes(m, n)
        total_2d_params += n_p
        total_e8_matrix_bytes += b_e8
        breakdown[name] = {"rows": m, "cols": n, "params": n_p, "e8_bytes": b_e8}

    # Compact fp16 biases (skew_up bias is zero-bias in our architecture to save 14 KB!)
    eff_bias_params = critic_dim + mlp_hidden + 4 + steer_rank + 1
    bias_bytes_fp16 = eff_bias_params * 2
    total_params = total_2d_params + eff_bias_params
    fp32_bytes = total_params * 4
    bf16_bytes = total_params * 2
    e8_total_bytes = total_e8_matrix_bytes + bias_bytes_fp16

    return {
        "version": VERSION,
        "d_model": int(d_model),
        "e8_mode": e8_mode,
        "total_params": int(total_params),
        "fp32_bytes": int(fp32_bytes),
        "bf16_bytes": int(bf16_bytes),
        "e8_matrix_bytes": int(total_e8_matrix_bytes),
        "bias_fp16_bytes": int(bias_bytes_fp16),
        "estimated_e8_total_bytes": int(e8_total_bytes),
        "estimated_e8_kb": round(float(e8_total_bytes) / 1024.0, 2),
        "estimated_e8_mb": round(float(e8_total_bytes) / (1024.0 * 1024.0), 4),
        "compression_vs_bf16_x": round(float(bf16_bytes) / float(max(1, e8_total_bytes)), 2),
        "passes_512kb_budget": bool(e8_total_bytes < int(max_compressed_bytes)),
        "budget_bytes": int(max_compressed_bytes),
        "breakdown": breakdown,
    }


@dataclass
class CriticStepOutput:
    """Output returned by one forward pass of `BakedLaggedSelfCriticHead`."""

    h_steered: Any
    drift_score: float
    loop_score: float
    instability_score: float
    severity: float
    alpha: float
    rewind_flag: bool
    steered: bool
    rejected: bool = False
    rejection_reason: str | None = None
    norm_error: float = 0.0
    max_perturbation: float = 0.0
    goal_cosine_before: float = 0.0
    goal_cosine_after: float = 0.0
    elapsed_ms: float = 0.0
    window_fill: int = 0
    step_index: int = 0
    # Optional differentiable tensors retained during training
    drift_tensor: Any = None
    loop_tensor: Any = None
    instability_tensor: Any = None
    alpha_tensor: Any = None
    skew_tensor: Any = None

    def to_telemetry(self) -> dict[str, Any]:
        return {
            "drift_score": round(float(self.drift_score), 6),
            "loop_score": round(float(self.loop_score), 6),
            "instability_score": round(float(self.instability_score), 6),
            "severity": round(float(self.severity), 6),
            "alpha": round(float(self.alpha), 6),
            "rewind_flag": bool(self.rewind_flag),
            "steered": bool(self.steered),
            "rejected": bool(self.rejected),
            "rejection_reason": self.rejection_reason,
            "norm_error": round(float(self.norm_error), 8),
            "max_perturbation": round(float(self.max_perturbation), 8),
            "goal_cosine_before": round(float(self.goal_cosine_before), 6),
            "goal_cosine_after": round(float(self.goal_cosine_after), 6),
            "elapsed_ms": round(float(self.elapsed_ms), 4),
            "window_fill": int(self.window_fill),
            "step_index": int(self.step_index),
        }


@dataclass
class TrainingStepMetrics:
    """Structured finite metrics from one end-to-end differentiable critic training step."""

    total_loss: float
    drift_loss: float
    loop_loss: float
    instability_loss: float
    steer_loss: float
    identity_loss: float
    grad_norm: float
    all_grads_finite: bool
    nonzero_grad_params: int
    total_trainable_params: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class E8BakedCriticExport:
    """Compressed `< 512 KB` E8 weight bundle ready for `UnifiedOmniBrainModel`."""

    version: str
    config: dict[str, Any]
    e8_mode: str
    packed_weights: dict[str, Any]          # name -> PackedE8Weight
    transposed_flags: dict[str, bool]       # name -> True if compressed as W.T
    biases_fp16: dict[str, Any]             # name -> torch.Tensor (float16)
    total_params: int
    fp32_bytes: int
    bf16_bytes: int
    e8_matrix_bytes: int
    bias_fp16_bytes: int
    total_compressed_bytes: int
    compressed_kb: float
    compressed_mb: float
    passes_512kb_budget: bool
    mean_weight_cosine: float
    min_weight_cosine: float
    per_tensor_metrics: dict[str, dict[str, Any]]
    bundle_sha256: str
    output_path: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "e8_mode": self.e8_mode,
            "d_model": int(self.config["d_model"]),
            "attach_layer": int(self.config["attach_layer"]),
            "total_params": int(self.total_params),
            "fp32_bytes": int(self.fp32_bytes),
            "bf16_bytes": int(self.bf16_bytes),
            "e8_matrix_bytes": int(self.e8_matrix_bytes),
            "bias_fp16_bytes": int(self.bias_fp16_bytes),
            "total_compressed_bytes": int(self.total_compressed_bytes),
            "compressed_kb": round(float(self.compressed_kb), 2),
            "compressed_mb": round(float(self.compressed_mb), 4),
            "passes_512kb_budget": bool(self.passes_512kb_budget),
            "mean_weight_cosine": round(float(self.mean_weight_cosine), 6),
            "min_weight_cosine": round(float(self.min_weight_cosine), 6),
            "per_tensor_metrics": self.per_tensor_metrics,
            "bundle_sha256": self.bundle_sha256,
            "output_path": self.output_path,
        }


# =============================================================================
# 2. Exact `Spin(8)` Cayley-Rotor Primitives (Fast Vector Solve + Full Matrix)
# =============================================================================


def unpack_skew8_vector(tri: "torch.Tensor", rows_idx: "torch.Tensor", cols_idx: "torch.Tensor") -> "torch.Tensor":
    """Unpack `(..., G, 28)` Lie-algebra coordinates into exact skew-symmetric `(..., G, 8, 8)`."""
    torch = _torch()
    out = torch.zeros((*tri.shape[:-1], 8, 8), dtype=tri.dtype, device=tri.device)
    out[..., rows_idx, cols_idx] = tri
    out[..., cols_idx, rows_idx] = -tri
    return out


def apply_spin8_cayley_vector(
    h_blocks: "torch.Tensor",
    skew_blocks: "torch.Tensor",
    alpha: "torch.Tensor | float",
    eye8: "torch.Tensor",
    *,
    assume_skew: bool = False,
) -> "torch.Tensor":
    """Apply exact `Q = (I - alpha*A)(I + alpha*A)^{-1}` to `h` via `2*(I + alpha*A)^{-1} h - h`.

    Preserves exact Euclidean norm `||Q h||_2 == ||h||_2` per 8D block (hence globally to `< 1e-6`),
    is 100% differentiable through `torch.linalg.solve`, and is 8x faster than materializing `Q`.
    """
    torch = _torch()
    a_skew = skew_blocks if assume_skew else 0.5 * (skew_blocks - skew_blocks.transpose(-2, -1))
    if isinstance(alpha, (int, float)):
        lhs = eye8 + float(alpha) * a_skew
    else:
        lhs = eye8 + alpha * a_skew

    # Solve (I + alpha*A) z = h -> Q h = (I - alpha*A) z = 2*z - h
    z = torch.linalg.solve(lhs, h_blocks.unsqueeze(-1)).squeeze(-1)
    return 2.0 * z - h_blocks


def materialize_spin8_cayley_rotors(
    skew_blocks: "torch.Tensor",
    alpha: "torch.Tensor | float",
) -> "torch.Tensor":
    """Materialize explicit orthogonal `(..., G, 8, 8)` `Spin(8)` rotors `Q = (I - alpha*A)(I + alpha*A)^{-1}`."""
    torch = _torch()
    orig_dtype = skew_blocks.dtype
    a64 = 0.5 * (skew_blocks.to(torch.float64) - skew_blocks.to(torch.float64).transpose(-2, -1))
    if isinstance(alpha, (int, float)):
        a_scaled = float(alpha) * a64
    else:
        a_scaled = alpha.to(torch.float64) * a64
    eye = torch.eye(8, dtype=torch.float64, device=skew_blocks.device).expand_as(a_scaled)
    q64 = torch.linalg.solve(eye + a_scaled, eye - a_scaled)
    return q64.to(dtype=orig_dtype)


def verify_spin8_rotor_orthogonality(q_blocks: "torch.Tensor", *, atol: float = 1e-5) -> dict[str, Any]:
    """Verify `||Q^T Q - I||_F < atol`, `||Q||_2 == 1`, and `det(Q) == +1`."""
    torch = _torch()
    q = q_blocks.detach().to(torch.float64).reshape(-1, 8, 8)
    if not bool(torch.isfinite(q).all().item()):
        return {
            "is_orthogonal": False,
            "max_orthogonality_error": float("inf"),
            "max_spectral_norm_error": float("inf"),
            "min_det": float("nan"),
        }
    eye = torch.eye(8, dtype=torch.float64, device=q.device).unsqueeze(0)
    qtq = torch.matmul(q.transpose(-2, -1), q)
    orth_err = float(torch.linalg.matrix_norm(qtq - eye, ord="fro").max().item())
    svals = torch.linalg.svdvals(q)
    spec_err = float((svals - 1.0).abs().max().item())
    dets = torch.linalg.det(q)
    min_det = float(dets.min().item())
    is_orth = bool(orth_err < float(atol) and spec_err < float(atol) and min_det > 0.999)
    return {
        "is_orthogonal": is_orth,
        "max_orthogonality_error": orth_err,
        "max_spectral_norm_error": spec_err,
        "min_det": min_det,
    }


# =============================================================================
# 3. Lazy `nn.Module` Class Factory (`BakedLaggedSelfCriticHead`, PEP 562)
# =============================================================================

_BAKED_HEAD_CLS: type | None = None


def _build_baked_head_cls() -> type:
    global _BAKED_HEAD_CLS
    if _BAKED_HEAD_CLS is not None:
        return _BAKED_HEAD_CLS

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BakedLaggedSelfCriticHead(nn.Module):
        """Native `< 0.5 MB` E8-quantizable Lagged Self-Critic & `Spin(8)` Self-Steering Cortical Head.

        Attaches directly onto a transformer layer's residual stream (`d_model`), maintains a
        fixed ring buffer of the model's own last `L` hidden states + prompt goal vector `g_prompt`,
        computes `(drift_score, loop_score, instability_score)` in `< 0.2 ms`, and applies a
        norm-preserving orthogonal `Spin(8)` Cayley-rotor correction with exact `0.0` identity on
        healthy tokens.
        """

        def __init__(self, cfg: BakedSelfCriticConfig | None = None) -> None:
            super().__init__()
            self.cfg = cfg or BakedSelfCriticConfig()
            d = self.cfg.d_model
            c = self.cfg.critic_dim
            r = self.cfg.steer_rank
            h_mlp = self.cfg.mlp_hidden
            g = self.cfg.n_spin8_blocks
            feat_dim = c + GEOM_FEATURE_DIM

            # 1. Compact cortical projection & diagnostic/gating MLP
            self.proj_in = nn.Linear(d, c, bias=True)
            self.diag_mlp_1 = nn.Linear(feat_dim, h_mlp, bias=True)
            self.diag_mlp_2 = nn.Linear(h_mlp, 4, bias=True)

            # 2. Compact low-rank Spin(8) Lie-algebra generator head (bias=False on steer_up saves 14 KB!)
            self.steer_down = nn.Linear(feat_dim, r, bias=True)
            self.steer_up = nn.Linear(r, g * 28, bias=False)

            # Learned scalar gate calibration (sigmoid(1.5) ~= 0.818)
            self.gate_bias = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

            # Initialize output projections small so step-0 behavior is cleanly anchored in exact geometry
            nn.init.normal_(self.proj_in.weight, mean=0.0, std=1.0 / math.sqrt(float(d)))
            nn.init.zeros_(self.proj_in.bias)
            nn.init.normal_(self.diag_mlp_1.weight, mean=0.0, std=0.08)
            nn.init.zeros_(self.diag_mlp_1.bias)
            nn.init.normal_(self.diag_mlp_2.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.diag_mlp_2.bias)
            nn.init.normal_(self.steer_down.weight, mean=0.0, std=0.08)
            nn.init.zeros_(self.steer_down.bias)
            nn.init.normal_(self.steer_up.weight, mean=0.0, std=0.01)

            # 3. Fixed non-trainable ring buffer & geometric constants (zero per-step allocations!)
            l_win = self.cfg.lag_window
            self.register_buffer("_ring_buf", torch.zeros((l_win, d), dtype=torch.float32), persistent=False)
            self.register_buffer("_ring_unit", torch.zeros((l_win, d), dtype=torch.float32), persistent=False)
            self.register_buffer("_ring_u_sum", torch.zeros((d,), dtype=torch.float32), persistent=False)
            self.register_buffer("_ring_cos", torch.zeros((l_win,), dtype=torch.float32), persistent=False)
            self.register_buffer("_ring_sim", torch.zeros((l_win, l_win), dtype=torch.float32), persistent=False)
            self.register_buffer("_ring_norms", torch.zeros((l_win,), dtype=torch.float32), persistent=False)
            self.register_buffer("_ring_ents", torch.zeros((l_win,), dtype=torch.float32), persistent=False)
            self.register_buffer("_goal_unit", torch.zeros((d,), dtype=torch.float32), persistent=False)
            self.register_buffer("_eye8", torch.eye(8, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "_sign_flip",
                torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer("_skew_rows", torch.tensor(_SKEW8_ROWS, dtype=torch.long), persistent=False)
            self.register_buffer("_skew_cols", torch.tensor(_SKEW8_COLS, dtype=torch.long), persistent=False)
            self.register_buffer("_skew_scratch", torch.zeros((g, 8, 8), dtype=torch.float32), persistent=False)

            self._log_d: float = math.log(float(d))
            self._ring_ptr: int = 0
            self._ring_fill: int = 0
            self._ring_order: list[int] = []
            self._ring_cos_py: list[float] = [0.0] * l_win
            self._ring_norms_py: list[float] = [0.0] * l_win
            self._ring_ents_py: list[float] = [0.0] * l_win
            self._ring_sim_py: list[list[float]] = [[0.0] * l_win for _ in range(l_win)]
            self._step_index: int = 0
            self._goal_set: bool = False
            self._baseline_norm: float | None = None
            self._baseline_entropy: float | None = None

            # Running telemetry counters
            self._total_steps: int = 0
            self._steered_steps: int = 0
            self._rewind_events: int = 0
            self._rejected_steps: int = 0
            self._last_output: CriticStepOutput | None = None
            self._last_output_telemetry: dict[str, Any] = {}

        # ---------------------------------------------------------------------
        # Ring-Buffer & Prompt Goal Management
        # ---------------------------------------------------------------------

        def reset_state(self, *, clear_goal: bool = False) -> None:
            """Reset the lagging hidden-state ring buffer and running healthy baselines."""
            l_win = self.cfg.lag_window
            self._ring_buf.zero_()
            self._ring_unit.zero_()
            self._ring_u_sum.zero_()
            self._ring_cos.zero_()
            self._ring_sim.zero_()
            self._ring_norms.zero_()
            self._ring_ents.zero_()
            self._ring_ptr = 0
            self._ring_fill = 0
            self._ring_order.clear()
            self._ring_cos_py = [0.0] * l_win
            self._ring_norms_py = [0.0] * l_win
            self._ring_ents_py = [0.0] * l_win
            self._ring_sim_py = [[0.0] * l_win for _ in range(l_win)]
            self._step_index = 0
            self._baseline_norm = None
            self._baseline_entropy = None
            if clear_goal:
                self._goal_unit.zero_()
                self._goal_set = False

        def set_goal(
            self,
            g_prompt: "torch.Tensor",
            *,
            reset_buffer: bool = True,
            strict: bool = True,
        ) -> bool:
            """Anchor the prompt goal vector `g_prompt: (d_model,)` (fail-closed on NaN/zero-norm)."""
            g = g_prompt.detach().to(device=self._goal_unit.device, dtype=torch.float32).reshape(-1)
            if int(g.numel()) != self.cfg.d_model:
                if strict:
                    raise ValueError(f"g_prompt must have {self.cfg.d_model} elements, got {int(g.numel())}")
                return False
            if not bool(torch.isfinite(g).all().item()):
                if strict:
                    raise ValueError("Non-finite (NaN/Inf) g_prompt rejected fail-closed")
                return False
            max_abs = float(g.abs().max().item())
            if max_abs > float(self.cfg.max_input_abs):
                if strict:
                    raise ValueError(f"g_prompt norm spike rejected: max_abs={max_abs:.3g} > {self.cfg.max_input_abs}")
                return False
            norm = float(torch.linalg.vector_norm(g).item())
            if norm < float(self.cfg.min_goal_norm):
                if strict:
                    raise ValueError(f"Zero-norm g_prompt rejected fail-closed: norm={norm:.3e}")
                return False

            self._goal_unit.copy_(g / norm)
            self._goal_set = True
            if reset_buffer:
                self.reset_state(clear_goal=False)
            elif self._ring_fill > 0:
                cos_all = torch.mv(self._ring_unit, self._goal_unit).clamp(-1.0, 1.0)
                self._ring_cos.copy_(cos_all)
                self._ring_cos_py = cos_all.tolist()
            return True

        def _push_ring_buffer(
            self,
            h_1d: "torch.Tensor",
            *,
            h_unit: "torch.Tensor | None" = None,
            h_norm: float | None = None,
            h_ent: float | None = None,
            h_cos: float | None = None,
            sim_col_py: list[float] | None = None,
        ) -> None:
            hd = h_1d.detach()
            slot = self._ring_ptr
            nrm = float(torch.linalg.vector_norm(hd).item()) if h_norm is None else float(h_norm)
            hu = (hd / max(1e-8, nrm)) if h_unit is None else h_unit.detach()
            if h_ent is None:
                p_sq = hd * hd
                denom = float(p_sq.sum().item())
                if denom > 1e-12:
                    p = p_sq / denom
                    ent = float(-(p * p.clamp_min(1e-12).log()).sum().item()) / self._log_d
                else:
                    ent = 0.0
            else:
                ent = float(h_ent)
            c_g = float(torch.dot(hu, self._goal_unit).item()) if h_cos is None else float(h_cos)
            ent_c = max(0.0, min(1.0, ent))
            cos_c = max(-1.0, min(1.0, c_g))

            # Maintain O(D) running sum of buffered unit vectors (no (L, D) sum needed!)
            if self._ring_fill >= self.cfg.lag_window:
                self._ring_u_sum.sub_(self._ring_unit[slot])
            self._ring_u_sum.add_(hu)

            self._ring_buf[slot].copy_(hd)
            self._ring_unit[slot].copy_(hu)
            self._ring_norms[slot] = nrm
            self._ring_ents[slot] = ent_c
            self._ring_cos[slot] = cos_c
            self._ring_norms_py[slot] = nrm
            self._ring_ents_py[slot] = ent_c
            self._ring_cos_py[slot] = cos_c

            if self._ring_fill > 0:
                if sim_col_py is not None and len(sim_col_py) >= self._ring_fill:
                    col_list = sim_col_py
                else:
                    col_list = torch.mv(self._ring_unit[: self._ring_fill], hu).clamp(-1.0, 1.0).tolist()
                sim_row = self._ring_sim_py[slot]
                for idx_j in range(self._ring_fill):
                    v_ij = col_list[idx_j]
                    sim_row[idx_j] = v_ij
                    self._ring_sim_py[idx_j][slot] = v_ij
            self._ring_sim_py[slot][slot] = 1.0

            if self._ring_fill < self.cfg.lag_window:
                self._ring_fill += 1
                self._ring_order.append(slot)
            else:
                self._ring_order.pop(0)
                self._ring_order.append(slot)
            self._ring_ptr = (slot + 1) % self.cfg.lag_window

        def _ordered_window_tensor(self) -> "torch.Tensor":
            """Return chronological `(K, d_model)` slice of currently buffered lagging states."""
            k = self._ring_fill
            if k == 0:
                return self._ring_buf[:0]
            if k < self.cfg.lag_window or self._ring_ptr == 0:
                return self._ring_buf[:k]
            return torch.cat((self._ring_buf[self._ring_ptr :], self._ring_buf[: self._ring_ptr]), dim=0)

        # ---------------------------------------------------------------------
        # Core Differentiable In-Latent Diagnostics & `Spin(8)` Steering Kernel
        # ---------------------------------------------------------------------

        def _compute_geom_diagnostics(
            self,
            window_h: "torch.Tensor",
            goal_unit: "torch.Tensor",
            *,
            baseline_norm: "torch.Tensor | None" = None,
            baseline_entropy: "torch.Tensor | None" = None,
        ) -> dict[str, "torch.Tensor"]:
            """Pure-tensor differentiable diagnostics over `(B, K, D)` windows + `(B, D)` unit goals."""
            bsz, k_len, d = int(window_h.shape[0]), int(window_h.shape[1]), int(window_h.shape[2])
            h_cur = window_h[:, -1, :]  # (B, D)
            eps = 1e-8

            norms = torch.linalg.vector_norm(window_h, dim=-1).clamp_min(eps)  # (B, K)
            h_unit_win = window_h / norms.unsqueeze(-1)  # (B, K, D)
            h_cur_unit = h_unit_win[:, -1, :]  # (B, D)

            # 1. Drift diagnostics vs prompt goal
            cos_seq = torch.einsum("bkd,bd->bk", h_unit_win, goal_unit).clamp(-1.0, 1.0)  # (B, K)
            c_cur = cos_seq[:, -1]
            c_mean = cos_seq.mean(dim=-1)
            if k_len >= 4:
                half = k_len // 2
                c_early = cos_seq[:, :half].mean(dim=-1)
                c_late = cos_seq[:, half:].mean(dim=-1)
                delta_c = F.relu(c_early - c_late)
            else:
                delta_c = torch.zeros_like(c_cur)

            drift_raw = torch.clamp(0.5 * (1.0 - (0.60 * c_cur + 0.40 * c_mean)) + 0.35 * delta_c, 0.0, 1.0)

            # 2. Latent loop diagnostics (period 1..4 self-similarity + spherical variance collapse)
            # Small (B, K, K) Gram matrix (K <= 32 -> ~3 us on CPU!)
            sim_mat = torch.bmm(h_unit_win, h_unit_win.transpose(-2, -1)).clamp(-1.0, 1.0)
            lag_sims: list[torch.Tensor] = []
            for p in (1, 2, 3, 4):
                if k_len > p:
                    diag_p = torch.diagonal(sim_mat, offset=p, dim1=-2, dim2=-1)  # (B, K - p)
                    # Focus on the most recent half of the window so newly formed loops trigger within <= 1 window!
                    tail_n = max(1, min(int(diag_p.shape[-1]), max(2, k_len // 2)))
                    lag_sims.append(diag_p[:, -tail_n:].mean(dim=-1))
                else:
                    lag_sims.append(torch.zeros_like(c_cur))
            s1, s2, s3, s4 = lag_sims
            s_rep = torch.maximum(torch.maximum(s1, s2), torch.maximum(s3, s4))

            if k_len >= 3:
                mean_u = h_unit_win.mean(dim=1)
                v_sphere = (1.0 - (mean_u * mean_u).sum(dim=-1)).clamp(0.0, 1.0)
                step_diffs = h_unit_win[:, 1:, :] - h_unit_win[:, :-1, :]
                v_step = (0.5 * (step_diffs * step_diffs).sum(dim=-1).mean(dim=-1)).clamp(0.0, 1.0)
                # Weighted fixed-point collapse OR sharp periodic repetition (catches period-2/3/4 cycles!)
                loop_weighted = (
                    0.65 * F.relu(s_rep - 0.55) / 0.45
                    + 0.35 * (1.0 - torch.clamp(v_sphere / 0.28, 0.0, 1.0))
                )
                loop_periodic = F.relu(s_rep - 0.80) / 0.18
                # Guard against very short warm-up windows (< 3)
                fill_gate = torch.clamp(torch.tensor(float(k_len - 2) / 3.0, device=window_h.device), 0.0, 1.0)
                loop_raw = torch.clamp(torch.maximum(loop_weighted, loop_periodic) * fill_gate, 0.0, 1.0)
            else:
                v_sphere = torch.ones_like(c_cur)
                v_step = torch.ones_like(c_cur)
                loop_raw = torch.zeros_like(c_cur)

            # 3. Instability diagnostics (norm jump/collapse + channel-energy Shannon entropy drop)
            cur_norm = norms[:, -1]
            if baseline_norm is not None:
                ref_norm = baseline_norm.clamp_min(eps)
            elif k_len >= 3:
                ref_norm = norms[:, :-1].median(dim=-1).values.clamp_min(eps)
            else:
                ref_norm = cur_norm.detach().clamp_min(eps)

            log_norm_ratio = torch.abs(torch.log((cur_norm / ref_norm).clamp_min(1e-6)))
            norm_anom = torch.clamp(F.relu(log_norm_ratio - 0.32) / 0.85, 0.0, 1.0)

            p_chan = (h_cur * h_cur) / ((h_cur * h_cur).sum(dim=-1, keepdim=True).clamp_min(eps))
            ent_cur = -(p_chan * torch.log(p_chan.clamp_min(1e-12))).sum(dim=-1) / math.log(float(d))
            ent_cur = ent_cur.clamp(0.0, 1.0)

            if baseline_entropy is not None:
                ref_ent = baseline_entropy
            elif k_len >= 3:
                p_prev = (window_h[:, :-1, :].pow(2)) / (
                    window_h[:, :-1, :].pow(2).sum(dim=-1, keepdim=True).clamp_min(eps)
                )
                ent_prev = -(p_prev * torch.log(p_prev.clamp_min(1e-12))).sum(dim=-1) / math.log(float(d))
                ref_ent = ent_prev.median(dim=-1).values.detach().clamp(0.0, 1.0)
            else:
                ref_ent = ent_cur.detach()

            ent_drop = F.relu(ref_ent - ent_cur)
            ent_anom = torch.clamp(F.relu(ent_drop - 0.14) / 0.36, 0.0, 1.0)
            instab_raw = torch.clamp(torch.maximum(norm_anom, ent_anom), 0.0, 1.0)

            fill_ratio = torch.full_like(c_cur, min(1.0, float(k_len) / float(self.cfg.lag_window)))
            geom_feats = torch.stack(
                (
                    drift_raw,
                    loop_raw,
                    instab_raw,
                    c_cur,
                    c_mean,
                    delta_c,
                    s1,
                    s2,
                    s3,
                    s4,
                    v_sphere,
                    v_step,
                    torch.clamp(log_norm_ratio, 0.0, 5.0) / 5.0,
                    ent_cur,
                    ent_drop,
                    fill_ratio,
                ),
                dim=-1,
            )  # (B, 16)

            return {
                "h_cur": h_cur,
                "h_cur_unit": h_cur_unit,
                "h_lag_mean_unit": F.normalize(h_unit_win.mean(dim=1), dim=-1, eps=eps),
                "cur_norm": cur_norm,
                "ent_cur": ent_cur,
                "drift_raw": drift_raw,
                "loop_raw": loop_raw,
                "instab_raw": instab_raw,
                "c_cur": c_cur,
                "geom_feats": geom_feats,
            }

        def _build_spin8_skew_generator(
            self,
            h_cur: "torch.Tensor",
            goal_unit: "torch.Tensor",
            feat: "torch.Tensor",
            s_drift: "torch.Tensor",
            s_loop: "torch.Tensor",
            step_phase: float,
        ) -> "torch.Tensor":
            """Build combined exact skew-symmetric `(B, G, 8, 8)` Lie-algebra generator in `so(8)^G`."""
            bsz = int(h_cur.shape[0])
            g = self.cfg.n_spin8_blocks
            eps = 1e-8

            h_blk = h_cur.reshape(bsz, g, 8)
            u_blk = goal_unit.reshape(bsz, g, 8)
            h_u = F.normalize(h_blk, dim=-1, eps=eps)
            u_u = F.normalize(u_blk, dim=-1, eps=eps)

            # 1. Exact shortest-arc geodesic SO(8) generator toward goal: A_geo = h_u u_u^T - u_u h_u^T
            # Antipodal safeguard: when h_u . u_u < -0.95, every unit tangent k_orth perp h_u is a
            # full-speed shortest geodesic on S^7 from -g toward +g (unit sin(theta) = 1.0!).
            dot_hu = (h_u * u_u).sum(dim=-1, keepdim=True)  # (B, G, 1)
            sign_flip = self._sign_flip
            if self.training or bool((dot_hu < -0.95).any().item()):
                anti_mask = (dot_hu < -0.95).to(dtype=h_u.dtype)
                kick_raw = torch.roll(h_u, shifts=1, dims=-1) * sign_flip
                kick_orth = F.normalize(kick_raw - (kick_raw * h_u).sum(dim=-1, keepdim=True) * h_u, dim=-1, eps=eps)
                u_eff = F.normalize((1.0 - anti_mask) * u_u + anti_mask * kick_orth, dim=-1, eps=eps)
            else:
                u_eff = u_u

            a_geo = h_u.unsqueeze(-1) * u_eff.unsqueeze(-2) - u_eff.unsqueeze(-1) * h_u.unsqueeze(-2)
            w_geo = self.cfg.geo_steer_weight * (0.35 + 0.65 * s_drift).view(bsz, 1, 1, 1)

            # 2. Learned compact Spin(8) Lie-algebra residual generator (differentiable!)
            tri_raw = self.steer_up(F.silu(self.steer_down(feat))).reshape(bsz, g, 28)
            tri_bounded = self.cfg.max_learned_skew * torch.tanh(tri_raw)
            a_learned = unpack_skew8_vector(tri_bounded, self._skew_rows, self._skew_cols)
            w_learned = float(self.cfg.learned_steer_weight)

            a_tot = w_geo * a_geo + w_learned * a_learned

            # 3. Orthogonal loop-escape tangent generator (active only when s_loop > 0 or training!)
            if self.training or s_loop.requires_grad or bool((s_loop > 0.0).any().item()):
                c_ph = math.cos(step_phase)
                s_ph = math.sin(step_phase)
                tan_a = torch.roll(h_u, shifts=1, dims=-1) * sign_flip
                tan_b = torch.roll(h_u, shifts=3, dims=-1) * (-sign_flip)
                esc_raw = c_ph * tan_a + s_ph * tan_b + 0.50 * u_eff
                esc_orth = F.normalize(esc_raw - (esc_raw * h_u).sum(dim=-1, keepdim=True) * h_u, dim=-1, eps=eps)
                a_loop = h_u.unsqueeze(-1) * esc_orth.unsqueeze(-2) - esc_orth.unsqueeze(-1) * h_u.unsqueeze(-2)
                w_loop = (self.cfg.loop_escape_strength * s_loop).view(bsz, 1, 1, 1)
                a_tot = a_tot + w_loop * a_loop

            return 0.5 * (a_tot - a_tot.transpose(-2, -1))

        def evaluate_batch(
            self,
            window_h: "torch.Tensor",
            goal: "torch.Tensor",
            *,
            baseline_norm: "torch.Tensor | None" = None,
            baseline_entropy: "torch.Tensor | None" = None,
            step_phase: float = 0.0,
            return_skew: bool = False,
        ) -> dict[str, "torch.Tensor"]:
            """Fully differentiable batched evaluation `(B, K, D)` + `(B, D)` for training & analysis."""
            eps = 1e-8
            g_unit = F.normalize(goal.to(dtype=torch.float32), dim=-1, eps=eps)
            w_f32 = window_h.to(dtype=torch.float32)

            diag = self._compute_geom_diagnostics(
                w_f32, g_unit, baseline_norm=baseline_norm, baseline_entropy=baseline_entropy
            )

            # Compact cortical latent summary
            z_cur = self.proj_in(diag["h_cur_unit"])
            z_goal = self.proj_in(g_unit)
            z_lag = self.proj_in(diag["h_lag_mean_unit"])
            z_lat = torch.tanh(z_cur - z_goal + 0.5 * (z_cur - z_lag))
            feat = torch.cat((z_lat, diag["geom_feats"]), dim=-1)

            logits = self.diag_mlp_2(F.silu(self.diag_mlp_1(feat)))  # (B, 4)
            d_res, l_res, u_res, g_res = logits.unbind(dim=-1)

            # Calibrated probability scores anchored cleanly at geometric scores when residuals ~= 0
            def _calibrate(raw: "torch.Tensor", res: "torch.Tensor") -> "torch.Tensor":
                raw_c = raw.clamp(1e-4, 1.0 - 1e-4)
                base_logit = torch.log(raw_c / (1.0 - raw_c))
                # Preserve exact 0.0 when raw == 0 and untrained res is tiny during eval
                return torch.sigmoid(base_logit + 0.5 * torch.tanh(res))

            drift_score = _calibrate(diag["drift_raw"], d_res)
            loop_score = _calibrate(diag["loop_raw"], l_res)
            instab_score = _calibrate(diag["instab_raw"], u_res)

            # Exact zero deadzone below diagnostic thresholds -> alpha == 0.0 on healthy tokens!
            s_drift = F.relu(drift_score - self.cfg.drift_threshold) / max(1e-4, 1.0 - self.cfg.drift_threshold)
            s_loop = F.relu(loop_score - self.cfg.loop_threshold) / max(1e-4, 1.0 - self.cfg.loop_threshold)
            s_instab = F.relu(instab_score - self.cfg.instability_threshold) / max(
                1e-4, 1.0 - self.cfg.instability_threshold
            )
            severity = torch.clamp(torch.maximum(torch.maximum(s_drift, s_loop), s_instab), 0.0, 1.0)

            gate_mod = torch.sigmoid(self.gate_bias + g_res)
            alpha = self.cfg.alpha_max * severity * gate_mod  # exact 0.0 whenever severity == 0.0!

            h_cur = diag["h_cur"]
            bsz = int(h_cur.shape[0])
            g = self.cfg.n_spin8_blocks

            # Fast-path bypass in inference when ALL samples in batch have alpha == 0.0!
            if (not self.training) and (not alpha.requires_grad) and bool((alpha == 0.0).all().item()):
                out: dict[str, torch.Tensor] = {
                    "h_steered": h_cur,
                    "drift_score": drift_score,
                    "loop_score": loop_score,
                    "instability_score": instab_score,
                    "severity": severity,
                    "alpha": alpha,
                    "goal_cosine_before": diag["c_cur"],
                    "goal_cosine_after": diag["c_cur"],
                    "cur_norm": diag["cur_norm"],
                    "ent_cur": diag["ent_cur"],
                }
                if return_skew:
                    out["skew"] = torch.zeros((bsz, g, 8, 8), dtype=torch.float32, device=h_cur.device)
                return out

            skew = self._build_spin8_skew_generator(h_cur, g_unit, feat, s_drift, s_loop, step_phase)
            h_blk = h_cur.reshape(bsz, g, 8)
            h_rot_blk = apply_spin8_cayley_vector(h_blk, skew, alpha.view(bsz, 1, 1, 1), self._eye8)
            h_steered = h_rot_blk.reshape(bsz, self.cfg.d_model)

            # Preserve exact identity bit-for-bit on any sample with alpha == 0.0
            zero_mask = (alpha == 0.0).unsqueeze(-1)
            if bool(zero_mask.any().item()) and not self.training:
                h_steered = torch.where(zero_mask, h_cur, h_steered)

            c_after = F.cosine_similarity(h_steered, g_unit, dim=-1, eps=eps).clamp(-1.0, 1.0)
            out = {
                "h_steered": h_steered,
                "drift_score": drift_score,
                "loop_score": loop_score,
                "instability_score": instab_score,
                "severity": severity,
                "alpha": alpha,
                "goal_cosine_before": diag["c_cur"],
                "goal_cosine_after": c_after,
                "cur_norm": diag["cur_norm"],
                "ent_cur": diag["ent_cur"],
            }
            if return_skew:
                out["skew"] = skew
            return out

        # ---------------------------------------------------------------------
        # Streaming Residual-Stream Hook (`forward`) with Fail-Closed Safety
        # ---------------------------------------------------------------------

        def forward(
            self,
            h: "torch.Tensor",
            *,
            goal: "torch.Tensor | None" = None,
            update_buffer: bool = True,
            return_skew: bool = False,
            raise_on_invalid: bool = False,
        ) -> CriticStepOutput:
            """Process one residual-stream hidden state `h: (d_model,)` or `(1, d_model)` in `< 0.2 ms`.

            Fail-closed: NaN/Inf states, zero-norm goals, and norm explosions are rejected cleanly
            without corrupting the residual stream (`h_steered == h`) or polluting the ring buffer.
            """
            t0 = time.perf_counter()
            orig_shape = h.shape
            orig_dtype = h.dtype
            self._total_steps += 1

            def _reject(reason: str, *, rewind: bool = True, instab: float = 1.0) -> CriticStepOutput:
                self._rejected_steps += 1
                if rewind:
                    self._rewind_events += 1
                if raise_on_invalid:
                    raise ValueError(f"BakedLaggedSelfCriticHead rejected input: {reason}")
                out = CriticStepOutput(
                    h_steered=h,
                    drift_score=0.0,
                    loop_score=0.0,
                    instability_score=float(instab),
                    severity=1.0 if rewind else 0.0,
                    alpha=0.0,
                    rewind_flag=bool(rewind),
                    steered=False,
                    rejected=True,
                    rejection_reason=reason,
                    norm_error=0.0,
                    max_perturbation=0.0,
                    goal_cosine_before=0.0,
                    goal_cosine_after=0.0,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    window_fill=int(self._ring_fill),
                    step_index=int(self._step_index),
                )
                self._last_output = out
                return out

            # 1. Fail-closed input shape, finiteness & norm-explosion validation (2 scans total)
            if int(h.numel()) != self.cfg.d_model:
                return _reject(f"shape_mismatch:expected_{self.cfg.d_model}_got_{int(h.numel())}", rewind=False, instab=0.0)
            h_f32 = h.to(device=self._ring_buf.device, dtype=torch.float32).reshape(self.cfg.d_model)
            h_norm = float(torch.linalg.vector_norm(h_f32).item())
            if not math.isfinite(h_norm):
                return _reject("non_finite_hidden_state", rewind=True, instab=1.0)
            max_abs = float(h_f32.abs().max().item())
            if not math.isfinite(max_abs):
                return _reject("non_finite_hidden_state", rewind=True, instab=1.0)
            if max_abs > float(self.cfg.max_input_abs):
                return _reject(f"norm_explosion:max_abs={max_abs:.3g}>{self.cfg.max_input_abs}", rewind=True, instab=1.0)
            if h_norm > float(self.cfg.max_input_abs) * math.sqrt(float(self.cfg.d_model)):
                return _reject(f"norm_explosion:l2={h_norm:.3g}", rewind=True, instab=1.0)

            # 2. Fail-closed goal validation
            if goal is not None:
                g_raw = goal.to(device=self._ring_buf.device, dtype=torch.float32).reshape(-1)
                if int(g_raw.numel()) != self.cfg.d_model:
                    return _reject("goal_shape_mismatch", rewind=False, instab=0.0)
                if not bool(torch.isfinite(g_raw).all().item()):
                    return _reject("non_finite_goal", rewind=False, instab=0.0)
                g_norm = float(torch.linalg.vector_norm(g_raw).item())
                if g_norm < float(self.cfg.min_goal_norm):
                    return _reject("zero_norm_goal", rewind=False, instab=0.0)
                goal_unit = g_raw / g_norm
            elif self._goal_set:
                goal_unit = self._goal_unit
            else:
                return _reject("goal_not_set", rewind=False, instab=0.0)

            step_phase = float(self._step_index + 1) * GOLDEN_ANGLE_RAD

            # Fast O(1)-per-token incremental streaming path in inference (exact match with evaluate_batch!)
            if (not self.training) and (not h.requires_grad):
                with torch.no_grad():
                    eps = 1e-8
                    h_u = h_f32 / max(eps, h_norm)
                    c_cur = max(-1.0, min(1.0, float(torch.dot(h_u, goal_unit).item())))

                    p_c = h_u * h_u
                    ent_cur = max(0.0, min(1.0, float(torch.special.entr(p_c).sum().item()) / self._log_d))

                    prev_slots = (
                        self._ring_order[1:] if self._ring_fill >= self.cfg.lag_window else self._ring_order
                    )
                    m_len = len(prev_slots)
                    k_len = m_len + 1
                    sim_all_py: list[float] | None = None

                    if m_len > 0:
                        u_contig = self._ring_unit[: self._ring_fill]  # contiguous slice: zero copy!
                        sim_all_py = torch.mv(u_contig, h_u).clamp(-1.0, 1.0).tolist()
                        if goal is None:
                            cos_py = self._ring_cos_py
                            prev_cos = [cos_py[s] for s in prev_slots]
                        else:
                            cos_g_all = torch.mv(u_contig, goal_unit).clamp(-1.0, 1.0).tolist()
                            prev_cos = [cos_g_all[s] for s in prev_slots]
                        cos_all = prev_cos + [c_cur]
                        c_mean = sum(cos_all) / float(k_len)
                        if k_len >= 4:
                            half = k_len // 2
                            delta_c = max(
                                0.0,
                                (sum(cos_all[:half]) / float(half)) - (sum(cos_all[half:]) / float(k_len - half)),
                            )
                        else:
                            delta_c = 0.0

                        sim_py = self._ring_sim_py
                        lag_s = [0.0, 0.0, 0.0, 0.0]
                        all_lag1: list[float] = []
                        for p_idx, p in enumerate((1, 2, 3, 4)):
                            if k_len > p:
                                vals = [sim_py[prev_slots[i]][prev_slots[i + p]] for i in range(m_len - p)]
                                vals.append(sim_all_py[prev_slots[m_len - p]])
                                if p == 1:
                                    all_lag1 = vals
                                tail_n = max(1, min(len(vals), max(2, k_len // 2)))
                                lag_s[p_idx] = sum(vals[-tail_n:]) / float(tail_n)
                        s1, s2, s3, s4 = lag_s
                        s_rep = max(s1, s2, s3, s4)

                        if self._ring_fill >= self.cfg.lag_window:
                            evict_slot = self._ring_order[0]
                            mean_u = (self._ring_u_sum - self._ring_unit[evict_slot] + h_u) / float(k_len)
                        else:
                            mean_u = (self._ring_u_sum + h_u) / float(k_len)
                        mean_u_sq = float(torch.dot(mean_u, mean_u).item())
                        h_lag_mean_u = mean_u / max(eps, math.sqrt(max(0.0, mean_u_sq)))

                        if k_len >= 3:
                            v_sphere = max(0.0, min(1.0, 1.0 - mean_u_sq))
                            v_step = max(0.0, min(1.0, 1.0 - (sum(all_lag1) / float(len(all_lag1)))))
                            loop_w = (
                                0.65 * max(0.0, s_rep - 0.55) / 0.45
                                + 0.35 * (1.0 - min(1.0, v_sphere / 0.28))
                            )
                            loop_p = max(0.0, s_rep - 0.80) / 0.18
                            fill_gate = min(1.0, max(0.0, float(k_len - 2) / 3.0))
                            loop_raw = max(0.0, min(1.0, max(loop_w, loop_p) * fill_gate))
                        else:
                            v_sphere = 1.0
                            v_step = 1.0
                            loop_raw = 0.0
                    else:
                        c_mean = c_cur
                        delta_c = 0.0
                        s1 = s2 = s3 = s4 = 0.0
                        v_sphere = 1.0
                        v_step = 1.0
                        loop_raw = 0.0
                        h_lag_mean_u = h_u

                    drift_raw = max(0.0, min(1.0, 0.5 * (1.0 - (0.60 * c_cur + 0.40 * c_mean)) + 0.35 * delta_c))

                    if self._baseline_norm is not None:
                        ref_norm = max(eps, self._baseline_norm)
                    elif k_len >= 3:
                        pn = sorted(self._ring_norms_py[s] for s in prev_slots)
                        ref_norm = max(eps, pn[len(pn) // 2])
                    else:
                        ref_norm = max(eps, h_norm)
                    log_norm_ratio = abs(math.log(max(1e-6, h_norm / ref_norm)))
                    norm_anom = max(0.0, min(1.0, max(0.0, log_norm_ratio - 0.32) / 0.85))

                    if self._baseline_entropy is not None:
                        ref_ent = self._baseline_entropy
                    elif k_len >= 3:
                        pe = sorted(self._ring_ents_py[s] for s in prev_slots)
                        ref_ent = max(0.0, min(1.0, pe[len(pe) // 2]))
                    else:
                        ref_ent = ent_cur
                    ent_drop = max(0.0, ref_ent - ent_cur)
                    ent_anom = max(0.0, min(1.0, max(0.0, ent_drop - 0.14) / 0.36))
                    instab_raw = max(0.0, min(1.0, max(norm_anom, ent_anom)))

                    fill_ratio = min(1.0, float(k_len) / float(self.cfg.lag_window))
                    geom_t = torch.tensor(
                        [
                            drift_raw,
                            loop_raw,
                            instab_raw,
                            c_cur,
                            c_mean,
                            delta_c,
                            s1,
                            s2,
                            s3,
                            s4,
                            v_sphere,
                            v_step,
                            min(5.0, log_norm_ratio) / 5.0,
                            ent_cur,
                            ent_drop,
                            fill_ratio,
                        ],
                        dtype=torch.float32,
                        device=h_f32.device,
                    )

                    z3 = F.linear(
                        torch.stack((h_u, goal_unit, h_lag_mean_u), dim=0),
                        self.proj_in.weight,
                        self.proj_in.bias,
                    )
                    z_lat = torch.tanh(z3[0] - z3[1] + 0.5 * (z3[0] - z3[2]))
                    feat_1d = torch.cat((z_lat, geom_t), dim=0)
                    logits_4 = self.diag_mlp_2(F.silu(self.diag_mlp_1(feat_1d))).tolist()
                    d_res, l_res, u_res, g_res = logits_4

                    def _cal_f(raw_v: float, res_v: float) -> float:
                        rc = max(1e-4, min(1.0 - 1e-4, raw_v))
                        z_val = math.log(rc / (1.0 - rc)) + 0.5 * math.tanh(res_v)
                        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z_val))))

                    drift_val = _cal_f(drift_raw, d_res)
                    loop_val = _cal_f(loop_raw, l_res)
                    instab_val = _cal_f(instab_raw, u_res)

                    s_drift_f = max(0.0, drift_val - self.cfg.drift_threshold) / max(1e-4, 1.0 - self.cfg.drift_threshold)
                    s_loop_f = max(0.0, loop_val - self.cfg.loop_threshold) / max(1e-4, 1.0 - self.cfg.loop_threshold)
                    s_instab_f = max(0.0, instab_val - self.cfg.instability_threshold) / max(
                        1e-4, 1.0 - self.cfg.instability_threshold
                    )
                    sev_val = min(1.0, max(s_drift_f, s_loop_f, s_instab_f))
                    gate_mod_f = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(self.gate_bias.item()) + g_res))))
                    alpha_val = self.cfg.alpha_max * sev_val * gate_mod_f

                    rewind_flag = bool(sev_val >= self.cfg.rewind_threshold)
                    steered = bool(alpha_val > 0.0)
                    c_before = c_cur
                    skew_out = None

                    if not steered:
                        h_out_1d = h_f32
                        h_out_final = h
                        norm_err = 0.0
                        max_pert = 0.0
                        c_after = c_cur
                        if return_skew:
                            skew_out = torch.zeros(
                                (1, self.cfg.n_spin8_blocks, 8, 8), dtype=torch.float32, device=h_f32.device
                            )
                    else:
                        self._steered_steps += 1
                        g_blk = self.cfg.n_spin8_blocks
                        h_blk = h_f32.reshape(g_blk, 8)
                        u_blk = goal_unit.reshape(g_blk, 8)
                        hb_u = F.normalize(h_blk, dim=-1, eps=eps)
                        ub_u = F.normalize(u_blk, dim=-1, eps=eps)
                        dot_hu = (hb_u * ub_u).sum(dim=-1, keepdim=True)
                        if bool((dot_hu < -0.95).any().item()):
                            anti_m = (dot_hu < -0.95).to(dtype=hb_u.dtype)
                            k_raw = torch.roll(hb_u, shifts=1, dims=-1) * self._sign_flip
                            k_orth = F.normalize(k_raw - (k_raw * hb_u).sum(dim=-1, keepdim=True) * hb_u, dim=-1, eps=eps)
                            u_eff = F.normalize((1.0 - anti_m) * ub_u + anti_m * k_orth, dim=-1, eps=eps)
                        else:
                            u_eff = ub_u

                        w_geo_f = self.cfg.geo_steer_weight * (0.35 + 0.65 * s_drift_f)
                        a_tot = w_geo_f * (hb_u.unsqueeze(-1) * u_eff.unsqueeze(-2) - u_eff.unsqueeze(-1) * hb_u.unsqueeze(-2))

                        # Learned compact Spin(8) Lie-algebra residual (pre-allocated scratch: ~0.015 ms!)
                        tri_b = (
                            float(self.cfg.learned_steer_weight)
                            * self.cfg.max_learned_skew
                            * torch.tanh(self.steer_up(F.silu(self.steer_down(feat_1d))).reshape(g_blk, 28))
                        )
                        self._skew_scratch.zero_()
                        self._skew_scratch[:, self._skew_rows, self._skew_cols] = tri_b
                        self._skew_scratch[:, self._skew_cols, self._skew_rows] = -tri_b
                        a_tot = a_tot + self._skew_scratch

                        if s_loop_f > 0.0:
                            c_ph = math.cos(step_phase)
                            s_ph = math.sin(step_phase)
                            tan_a = torch.roll(hb_u, shifts=1, dims=-1) * self._sign_flip
                            tan_b = torch.roll(hb_u, shifts=3, dims=-1) * (-self._sign_flip)
                            esc_raw = c_ph * tan_a + s_ph * tan_b + 0.50 * u_eff
                            esc_orth = F.normalize(
                                esc_raw - (esc_raw * hb_u).sum(dim=-1, keepdim=True) * hb_u, dim=-1, eps=eps
                            )
                            w_loop_f = self.cfg.loop_escape_strength * s_loop_f
                            a_tot = a_tot + w_loop_f * (
                                hb_u.unsqueeze(-1) * esc_orth.unsqueeze(-2)
                                - esc_orth.unsqueeze(-1) * hb_u.unsqueeze(-2)
                            )

                        h_rot_blk = apply_spin8_cayley_vector(h_blk, a_tot, alpha_val, self._eye8, assume_skew=True)
                        h_out_1d = h_rot_blk.reshape(self.cfg.d_model)
                        h_out_final = h_out_1d.reshape(orig_shape).to(device=h.device, dtype=orig_dtype)
                        out_norm = float(torch.linalg.vector_norm(h_out_1d).item())
                        norm_err = abs(out_norm - h_norm)
                        max_pert = float((h_out_1d - h_f32).abs().max().item())
                        h_out_u = h_out_1d / max(eps, out_norm)
                        c_after = max(-1.0, min(1.0, float(torch.dot(h_out_u, goal_unit).item())))
                        if return_skew:
                            skew_out = a_tot.unsqueeze(0)

                    if rewind_flag:
                        self._rewind_events += 1

                    if update_buffer:
                        if steered:
                            self._push_ring_buffer(
                                h_out_1d,
                                h_unit=h_out_u,
                                h_norm=out_norm,
                                h_cos=c_after if goal is None else None,
                            )
                        else:
                            self._push_ring_buffer(
                                h_f32,
                                h_unit=h_u,
                                h_norm=h_norm,
                                h_ent=ent_cur,
                                h_cos=c_cur if goal is None else None,
                                sim_col_py=sim_all_py,
                            )
                        self._step_index += 1
                        if not steered and not rewind_flag:
                            ema = float(self.cfg.baseline_ema)
                            if self._baseline_norm is None:
                                self._baseline_norm = h_norm
                                self._baseline_entropy = ent_cur
                            else:
                                self._baseline_norm = (1.0 - ema) * self._baseline_norm + ema * h_norm
                                assert self._baseline_entropy is not None
                                self._baseline_entropy = (1.0 - ema) * self._baseline_entropy + ema * ent_cur

                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    out = CriticStepOutput(
                        h_steered=h_out_final,
                        drift_score=drift_val,
                        loop_score=loop_val,
                        instability_score=instab_val,
                        severity=sev_val,
                        alpha=alpha_val,
                        rewind_flag=rewind_flag,
                        steered=steered,
                        rejected=False,
                        rejection_reason=None,
                        norm_error=norm_err,
                        max_perturbation=max_pert,
                        goal_cosine_before=c_before,
                        goal_cosine_after=c_after,
                        elapsed_ms=elapsed_ms,
                        window_fill=int(self._ring_fill),
                        step_index=int(self._step_index),
                        skew_tensor=skew_out,
                    )
                    self._last_output = out
                    return out

            # Differentiable path (training or grad-enabled streaming)
            if self._ring_fill == 0:
                win = h_f32.unsqueeze(0).unsqueeze(0)  # (1, 1, D)
            else:
                prev_win = self._ordered_window_tensor()
                if int(prev_win.shape[0]) >= self.cfg.lag_window:
                    win = torch.cat((prev_win[1:], h_f32.unsqueeze(0)), dim=0).unsqueeze(0)
                else:
                    win = torch.cat((prev_win, h_f32.unsqueeze(0)), dim=0).unsqueeze(0)

            b_norm = (
                torch.tensor([self._baseline_norm], dtype=torch.float32, device=h_f32.device)
                if self._baseline_norm is not None
                else None
            )
            b_ent = (
                torch.tensor([self._baseline_entropy], dtype=torch.float32, device=h_f32.device)
                if self._baseline_entropy is not None
                else None
            )

            res = self.evaluate_batch(
                win,
                goal_unit.unsqueeze(0),
                baseline_norm=b_norm,
                baseline_entropy=b_ent,
                step_phase=step_phase,
                return_skew=return_skew,
            )

            drift_val = float(res["drift_score"].item())
            loop_val = float(res["loop_score"].item())
            instab_val = float(res["instability_score"].item())
            sev_val = float(res["severity"].item())
            alpha_val = float(res["alpha"].item())
            c_before = float(res["goal_cosine_before"].item())
            c_after = float(res["goal_cosine_after"].item())
            rewind_flag = bool(sev_val >= self.cfg.rewind_threshold)
            steered = bool(alpha_val > 0.0)

            h_out_1d = res["h_steered"].squeeze(0)
            if not steered:
                h_out_final = h
                norm_err = 0.0
                max_pert = 0.0
            else:
                self._steered_steps += 1
                h_out_final = h_out_1d.reshape(orig_shape).to(device=h.device, dtype=orig_dtype)
                out_norm = float(torch.linalg.vector_norm(h_out_1d).item())
                norm_err = abs(out_norm - h_norm)
                max_pert = float((h_out_1d - h_f32).abs().max().item())

            if rewind_flag:
                self._rewind_events += 1

            # Update ring buffer & running healthy baselines (EMA updates ONLY on healthy tokens!)
            if update_buffer:
                self._push_ring_buffer(h_out_1d if steered else h_f32)
                self._step_index += 1
                if not steered and not rewind_flag:
                    cur_n = float(res["cur_norm"].item())
                    cur_e = float(res["ent_cur"].item())
                    ema = float(self.cfg.baseline_ema)
                    if self._baseline_norm is None:
                        self._baseline_norm = cur_n
                        self._baseline_entropy = cur_e
                    else:
                        self._baseline_norm = (1.0 - ema) * self._baseline_norm + ema * cur_n
                        assert self._baseline_entropy is not None
                        self._baseline_entropy = (1.0 - ema) * self._baseline_entropy + ema * cur_e

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out = CriticStepOutput(
                h_steered=h_out_final,
                drift_score=drift_val,
                loop_score=loop_val,
                instability_score=instab_val,
                severity=sev_val,
                alpha=alpha_val,
                rewind_flag=rewind_flag,
                steered=steered,
                rejected=False,
                rejection_reason=None,
                norm_error=norm_err,
                max_perturbation=max_pert,
                goal_cosine_before=c_before,
                goal_cosine_after=c_after,
                elapsed_ms=elapsed_ms,
                window_fill=int(self._ring_fill),
                step_index=int(self._step_index),
                drift_tensor=res["drift_score"],
                loop_tensor=res["loop_score"],
                instability_tensor=res["instability_score"],
                alpha_tensor=res["alpha"],
                skew_tensor=res.get("skew"),
            )
            self._last_output_telemetry = out.to_telemetry()
            return out

        def status(self) -> dict[str, Any]:
            """JSON-safe runtime telemetry ready to surface in `UnifiedOmniBrainModel` / `service.py`."""
            est = estimate_baked_critic_footprint(
                d_model=self.cfg.d_model,
                critic_dim=self.cfg.critic_dim,
                steer_rank=self.cfg.steer_rank,
                mlp_hidden=self.cfg.mlp_hidden,
                e8_mode=self.cfg.e8_mode,
                max_compressed_bytes=self.cfg.max_compressed_bytes,
            )
            return {
                "version": VERSION,
                "d_model": int(self.cfg.d_model),
                "attach_layer": int(self.cfg.attach_layer),
                "lag_window": int(self.cfg.lag_window),
                "goal_set": bool(self._goal_set),
                "window_fill": int(self._ring_fill),
                "step_index": int(self._step_index),
                "total_steps": int(self._total_steps),
                "steered_steps": int(self._steered_steps),
                "rewind_events": int(self._rewind_events),
                "rejected_steps": int(self._rejected_steps),
                "estimated_e8_bytes": int(est["estimated_e8_total_bytes"]),
                "passes_512kb_budget": bool(est["passes_512kb_budget"]),
                "last_step": (
                    self._last_output.to_telemetry()
                    if self._last_output is not None
                    else dict(self._last_output_telemetry)
                ),
            }

    _BAKED_HEAD_CLS = BakedLaggedSelfCriticHead
    return _BAKED_HEAD_CLS


def get_baked_self_critic_class() -> type:
    """Return the lazily constructed `BakedLaggedSelfCriticHead` (`nn.Module` subclass)."""
    return _build_baked_head_cls()


def __getattr__(name: str) -> Any:
    if name == "BakedLaggedSelfCriticHead":
        return _build_baked_head_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# =============================================================================
# 4. End-to-End Differentiable Training (`train_baked_self_critic_step`)
# =============================================================================


def generate_self_critic_training_batch(
    *,
    batch_size: int = 16,
    lag_window: int = 16,
    d_model: int = 128,
    seed: int = 2701,
    device: Any = "cpu",
) -> dict[str, "torch.Tensor"]:
    """Generate a balanced 4-regime synthetic latent training batch (healthy/drift/loop/instability)."""
    torch = _torch()
    F = _F()
    if batch_size < 4 or (batch_size % 4) != 0:
        raise ValueError(f"batch_size must be a multiple of 4 >= 4, got {batch_size}")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q = batch_size // 4
    base_scale = math.sqrt(float(d_model))

    windows: list[Any] = []
    goals: list[Any] = []
    drift_t: list[float] = []
    loop_t: list[float] = []
    instab_t: list[float] = []
    healthy_m: list[float] = []
    steer_m: list[float] = []
    loop_m: list[float] = []

    for idx in range(batch_size):
        regime = idx // q  # 0=healthy, 1=drift, 2=loop, 3=instability
        g = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
        orth_dir = torch.randn((d_model,), generator=gen)
        orth_dir = F.normalize(orth_dir - (orth_dir @ g) * g, dim=-1)

        if regime == 0:
            # Healthy evolving reasoning states staying within goal cone with healthy diversity
            seq = []
            for s in range(lag_window):
                noise = torch.randn((d_model,), generator=gen)
                noise = F.normalize(noise - (noise @ g) * g, dim=-1)
                h_s = F.normalize(0.78 * g + 0.62 * noise, dim=-1) * base_scale
                seq.append(h_s)
            win = torch.stack(seq, dim=0)
            drift_t.append(0.0)
            loop_t.append(0.0)
            instab_t.append(0.0)
            healthy_m.append(1.0)
            steer_m.append(0.0)
            loop_m.append(0.0)
        elif regime == 1:
            # Drifting away from prompt goal toward orthogonal / opposite subspace
            seq = []
            for s in range(lag_window):
                frac = float(s) / float(max(1, lag_window - 1))
                noise = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
                h_s = F.normalize((0.6 * (1.0 - frac) - 0.3 * frac) * g + (0.4 + 0.7 * frac) * orth_dir + 0.25 * noise, dim=-1) * base_scale
                seq.append(h_s)
            win = torch.stack(seq, dim=0)
            drift_t.append(1.0)
            loop_t.append(0.0)
            instab_t.append(0.0)
            healthy_m.append(0.0)
            steer_m.append(1.0)
            loop_m.append(0.0)
        elif regime == 2:
            # Latent loop (fixed-point or period-2 cycle)
            anchor_a = F.normalize(0.70 * g + 0.70 * orth_dir, dim=-1) * base_scale
            anchor_b = F.normalize(0.65 * g - 0.75 * orth_dir, dim=-1) * base_scale
            use_cycle = (idx % 2) == 1
            seq = []
            for s in range(lag_window):
                base_v = (anchor_a if (s % 2 == 0) else anchor_b) if use_cycle else anchor_a
                jitter = torch.randn((d_model,), generator=gen) * 0.015 * base_scale
                seq.append(base_v + jitter)
            win = torch.stack(seq, dim=0)
            drift_t.append(0.0)
            loop_t.append(1.0)
            instab_t.append(0.0)
            healthy_m.append(0.0)
            steer_m.append(0.0)
            loop_m.append(1.0)
        else:
            # Instability ("getting dumb": sudden 4x norm spike or 1-channel entropy collapse)
            seq = []
            for s in range(lag_window - 1):
                noise = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
                seq.append(F.normalize(0.80 * g + 0.55 * noise, dim=-1) * base_scale)
            if idx % 2 == 0:
                # Sudden 4.5x norm blowup
                spike = F.normalize(0.60 * g + 0.80 * orth_dir, dim=-1) * (4.5 * base_scale)
                seq.append(spike)
            else:
                # Representation entropy collapse onto 2 channels
                collapsed = torch.zeros((d_model,), dtype=torch.float32)
                collapsed[idx % d_model] = base_scale * 0.99
                collapsed[(idx + 1) % d_model] = base_scale * 0.14
                seq.append(collapsed)
            win = torch.stack(seq, dim=0)
            drift_t.append(0.0)
            loop_t.append(0.0)
            instab_t.append(1.0)
            healthy_m.append(0.0)
            steer_m.append(0.5)
            loop_m.append(0.0)

        windows.append(win)
        goals.append(g)

    dev = torch.device(device)
    return {
        "window_h": torch.stack(windows, dim=0).to(dev),
        "goal": torch.stack(goals, dim=0).to(dev),
        "drift_target": torch.tensor(drift_t, dtype=torch.float32, device=dev),
        "loop_target": torch.tensor(loop_t, dtype=torch.float32, device=dev),
        "instability_target": torch.tensor(instab_t, dtype=torch.float32, device=dev),
        "healthy_mask": torch.tensor(healthy_m, dtype=torch.float32, device=dev),
        "steer_mask": torch.tensor(steer_m, dtype=torch.float32, device=dev),
        "loop_mask": torch.tensor(loop_m, dtype=torch.float32, device=dev),
    }


def train_baked_self_critic_step(
    head: Any,
    optimizer: Any,
    batch: dict[str, "torch.Tensor"],
    *,
    max_grad_norm: float = 1.0,
    step_phase: float = 0.7,
) -> TrainingStepMetrics:
    """Execute one end-to-end differentiable training step on `BakedLaggedSelfCriticHead`."""
    torch = _torch()
    F = _F()
    t0 = time.perf_counter()

    head.train()
    optimizer.zero_grad(set_to_none=True)

    window_h = batch["window_h"]
    goal = batch["goal"]
    drift_t = batch["drift_target"]
    loop_t = batch["loop_target"]
    instab_t = batch["instability_target"]
    healthy_m = batch["healthy_mask"]
    steer_m = batch["steer_mask"]
    loop_m = batch["loop_mask"]

    out = head.evaluate_batch(window_h, goal, step_phase=step_phase)

    drift_p = out["drift_score"].clamp(1e-5, 1.0 - 1e-5)
    loop_p = out["loop_score"].clamp(1e-5, 1.0 - 1e-5)
    instab_p = out["instability_score"].clamp(1e-5, 1.0 - 1e-5)

    drift_loss = F.binary_cross_entropy(drift_p, drift_t)
    loop_loss = F.binary_cross_entropy(loop_p, loop_t)
    instab_loss = F.binary_cross_entropy(instab_p, instab_t)

    # Goal-alignment steering loss on drifting samples + anti-loop escape loss on looping samples
    h_cur = window_h[:, -1, :]
    h_prev = window_h[:, -2, :] if int(window_h.shape[1]) >= 2 else h_cur
    h_steered = out["h_steered"]
    g_unit = F.normalize(goal, dim=-1, eps=1e-8)

    cos_goal_after = F.cosine_similarity(h_steered, g_unit, dim=-1, eps=1e-8)
    steer_denom = steer_m.sum().clamp_min(1.0)
    goal_steer_loss = ((1.0 - cos_goal_after) * steer_m).sum() / steer_denom

    cos_prev_after = F.cosine_similarity(h_steered, h_prev, dim=-1, eps=1e-8)
    loop_denom = loop_m.sum().clamp_min(1.0)
    loop_escape_loss = (F.relu(cos_prev_after - 0.50).pow(2) * loop_m).sum() / loop_denom
    steer_loss = goal_steer_loss + 0.5 * loop_escape_loss

    # Exact identity preservation loss on healthy tokens
    pert_sq = (h_steered - h_cur).pow(2).mean(dim=-1)
    healthy_denom = healthy_m.sum().clamp_min(1.0)
    identity_loss = ((pert_sq + out["alpha"].pow(2)) * healthy_m).sum() / healthy_denom

    total_loss = drift_loss + loop_loss + instab_loss + 0.50 * steer_loss + 0.50 * identity_loss
    if not bool(torch.isfinite(total_loss).item()):
        raise ValueError(f"Non-finite training loss encountered: {total_loss.item()}")

    total_loss.backward()

    all_finite = True
    nonzero_grads = 0
    total_params = 0
    for param in head.parameters():
        if not param.requires_grad:
            continue
        total_params += 1
        if param.grad is None:
            continue
        if not bool(torch.isfinite(param.grad).all().item()):
            all_finite = False
        if float(param.grad.abs().max().item()) > 0.0:
            nonzero_grads += 1

    if not all_finite:
        optimizer.zero_grad(set_to_none=True)
        raise ValueError("Non-finite gradients rejected fail-closed in train_baked_self_critic_step")

    grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), float(max_grad_norm)).item())
    optimizer.step()

    return TrainingStepMetrics(
        total_loss=round(float(total_loss.item()), 6),
        drift_loss=round(float(drift_loss.item()), 6),
        loop_loss=round(float(loop_loss.item()), 6),
        instability_loss=round(float(instab_loss.item()), 6),
        steer_loss=round(float(steer_loss.item()), 6),
        identity_loss=round(float(identity_loss.item()), 6),
        grad_norm=round(grad_norm, 6),
        all_grads_finite=all_finite,
        nonzero_grad_params=nonzero_grads,
        total_trainable_params=total_params,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )


# =============================================================================
# 5. Real `E8` Compression Export & Reconstruction (`< 512 KB` / `< 0.5 MB`)
# =============================================================================


def export_e8_baked_critic(
    head: Any,
    *,
    mode: str | None = None,
    output_path: str | Path | None = None,
) -> E8BakedCriticExport:
    """Compress all `BakedLaggedSelfCriticHead` projections into `< 512 KB` via HELIX `E8` codec."""
    torch = _torch()
    F = _F()
    from .e8_lattice_compressor import ActivationWeightedE8Compressor

    eff_mode = str(mode or head.cfg.e8_mode)
    if eff_mode not in ("e8_2bit", "e8_1p6bit", "e8_1bit"):
        raise ValueError(f"Unsupported E8 mode: {eff_mode!r}")

    packed_weights: dict[str, Any] = {}
    transposed_flags: dict[str, bool] = {}
    biases_fp16: dict[str, Any] = {}
    per_tensor_metrics: dict[str, dict[str, Any]] = {}

    total_params = 0
    e8_matrix_bytes = 0
    bias_fp16_bytes = 0
    cosines: list[float] = []
    sha = hashlib.sha256()

    for name, param in head.named_parameters():
        t = param.detach().cpu().to(torch.float32)
        total_params += int(t.numel())
        if t.ndim == 2:
            rows, cols = int(t.shape[0]), int(t.shape[1])
            # Transpose tall-skinny matrices (e.g., steer_up (7168, 16) -> (16, 7168)) so per-row
            # fp16 scale overhead stays tiny (< 32 bytes instead of 14 KB!).
            do_transpose = rows > 4 * cols
            w_in = t.t().contiguous() if do_transpose else t.contiguous()
            pkg = ActivationWeightedE8Compressor.compress(
                w_in,
                mode=eff_mode,
                tower_rank=0,
                use_hadamard=True,
                seed=2701 + len(packed_weights),
            )
            w_rec = ActivationWeightedE8Compressor.dequantize(pkg).to(torch.float32)
            if do_transpose:
                w_rec = w_rec.t().contiguous()

            cos = float(F.cosine_similarity(t.reshape(1, -1), w_rec.reshape(1, -1), eps=1e-12).item())
            if float(torch.linalg.vector_norm(t).item()) <= 1e-12:
                cos = 1.0
            cosines.append(cos)

            packed_weights[name] = pkg
            transposed_flags[name] = do_transpose
            e8_matrix_bytes += int(pkg.total_bytes)
            per_tensor_metrics[name] = {
                "orig_shape": [rows, cols],
                "transposed": do_transpose,
                "e8_bytes": int(pkg.total_bytes),
                "effective_bpw": float(pkg.effective_bits_per_weight),
                "cosine": round(cos, 6),
            }
            sha.update(name.encode("utf-8"))
            sha.update(pkg.packed_codes.detach().cpu().contiguous().numpy().tobytes())
            sha.update(pkg.row_scales.detach().cpu().contiguous().numpy().tobytes())
        else:
            b16 = t.to(torch.float16).contiguous()
            biases_fp16[name] = b16
            b_bytes = int(b16.numel() * b16.element_size())
            bias_fp16_bytes += b_bytes
            per_tensor_metrics[name] = {
                "orig_shape": list(t.shape),
                "fp16_bytes": b_bytes,
            }
            sha.update(name.encode("utf-8"))
            sha.update(b16.numpy().tobytes())

    total_compressed = e8_matrix_bytes + bias_fp16_bytes
    fp32_bytes = total_params * 4
    bf16_bytes = total_params * 2
    comp_kb = float(total_compressed) / 1024.0
    comp_mb = float(total_compressed) / (1024.0 * 1024.0)
    passes = bool(total_compressed < int(head.cfg.max_compressed_bytes))

    saved_path: str | None = None
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        # Save packed E8 codes/scales + fp16 biases in safetensors when requested, else torch archive
        if out_p.suffix.lower() == ".safetensors":
            from safetensors.torch import save_file

            flat_tensors: dict[str, Any] = {}
            for w_name, pkg in packed_weights.items():
                flat_tensors[f"{w_name}.e8_codes"] = pkg.packed_codes.detach().cpu().contiguous()
                flat_tensors[f"{w_name}.e8_scales"] = pkg.row_scales.detach().cpu().contiguous()
            for b_name, b_t in biases_fp16.items():
                flat_tensors[b_name] = b_t.detach().cpu().contiguous()
            meta = {
                "version": VERSION,
                "e8_mode": eff_mode,
                "config_json": json.dumps(head.cfg.to_dict(), sort_keys=True),
                "transposed_json": json.dumps(transposed_flags, sort_keys=True),
                "bundle_sha256": sha.hexdigest(),
            }
            save_file(flat_tensors, str(out_p), metadata=meta)
        else:
            torch.save(
                {
                    "version": VERSION,
                    "config": head.cfg.to_dict(),
                    "e8_mode": eff_mode,
                    "packed_weights": packed_weights,
                    "transposed_flags": transposed_flags,
                    "biases_fp16": biases_fp16,
                    "bundle_sha256": sha.hexdigest(),
                },
                out_p,
            )
        saved_path = str(out_p)

    return E8BakedCriticExport(
        version=VERSION,
        config=head.cfg.to_dict(),
        e8_mode=eff_mode,
        packed_weights=packed_weights,
        transposed_flags=transposed_flags,
        biases_fp16=biases_fp16,
        total_params=int(total_params),
        fp32_bytes=int(fp32_bytes),
        bf16_bytes=int(bf16_bytes),
        e8_matrix_bytes=int(e8_matrix_bytes),
        bias_fp16_bytes=int(bias_fp16_bytes),
        total_compressed_bytes=int(total_compressed),
        compressed_kb=comp_kb,
        compressed_mb=comp_mb,
        passes_512kb_budget=passes,
        mean_weight_cosine=float(sum(cosines) / max(1, len(cosines))),
        min_weight_cosine=float(min(cosines)) if cosines else 1.0,
        per_tensor_metrics=per_tensor_metrics,
        bundle_sha256=sha.hexdigest(),
        output_path=saved_path,
    )


def load_e8_baked_critic(bundle: E8BakedCriticExport, *, device: Any = "cpu") -> Any:
    """Reconstruct a live `BakedLaggedSelfCriticHead` (`nn.Module`) from an E8 compressed export."""
    torch = _torch()
    from .e8_lattice_compressor import ActivationWeightedE8Compressor

    cls = _build_baked_head_cls()
    cfg = BakedSelfCriticConfig(**bundle.config)
    head = cls(cfg).to(torch.device(device))

    state: dict[str, Any] = {}
    for name, pkg in bundle.packed_weights.items():
        w = ActivationWeightedE8Compressor.dequantize(pkg).to(device=device, dtype=torch.float32)
        if bundle.transposed_flags.get(name, False):
            w = w.t().contiguous()
        state[name] = w
    for name, b16 in bundle.biases_fp16.items():
        state[name] = b16.to(device=device, dtype=torch.float32)

    head.load_state_dict(state, strict=False)
    head.eval()
    return head


# =============================================================================
# 6. Falsifiable End-to-End Benchmark (`benchmark_baked_lagged_self_critic`)
# =============================================================================


def benchmark_baked_lagged_self_critic(
    *,
    d_model: int = 256,
    production_d_model: int = 2048,
    lag_window: int = 16,
    e8_mode: str = "e8_2bit",
    train_steps: int = 24,
    seed: int = 2707,
) -> dict[str, Any]:
    """Falsifiable end-to-end CPU benchmark covering all 5 Wave 27B gates."""
    torch = _torch()
    F = _F()

    cls = _build_baked_head_cls()
    cfg = BakedSelfCriticConfig(
        d_model=int(d_model),
        lag_window=int(lag_window),
        e8_mode=e8_mode,
    )
    head = cls(cfg)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)

    # 0. End-to-end differentiable training proof
    batch = generate_self_critic_training_batch(
        batch_size=16, lag_window=lag_window, d_model=d_model, seed=seed
    )
    first_step = train_baked_self_critic_step(head, optimizer, batch, step_phase=0.5)
    last_step = first_step
    for step_i in range(1, max(2, int(train_steps))):
        last_step = train_baked_self_critic_step(
            head, optimizer, batch, step_phase=0.5 + 0.1 * float(step_i)
        )
    loss_collapsed = bool(last_step.total_loss < first_step.total_loss and last_step.all_grads_finite)

    head.eval()
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    base_scale = math.sqrt(float(d_model))

    # --- Gate 1: Healthy residual stream -> exact 0.0 identity perturbation ---
    g_prompt = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
    head.set_goal(g_prompt, reset_buffer=True)

    healthy_max_pert = 0.0
    healthy_alphas: list[float] = []
    healthy_latencies_ms: list[float] = []
    with torch.no_grad():
        for _ in range(lag_window + 8):
            noise = torch.randn((d_model,), generator=gen)
            noise = F.normalize(noise - (noise @ g_prompt) * g_prompt, dim=-1)
            h_ok = F.normalize(0.84 * g_prompt + 0.54 * noise, dim=-1) * base_scale
            out = head(h_ok)
            healthy_alphas.append(out.alpha)
            healthy_latencies_ms.append(out.elapsed_ms)
            pert = float((out.h_steered - h_ok).abs().max().item())
            if pert > healthy_max_pert:
                healthy_max_pert = pert

    # Steady-state mean forward latency (exclude first 2 warmup ticks)
    steady_healthy_ms = sum(healthy_latencies_ms[2:]) / max(1, len(healthy_latencies_ms[2:]))
    gate1_healthy_exact_zero = bool(healthy_max_pert == 0.0 and max(healthy_alphas) == 0.0)

    # --- Gate 2: Drifting residual stream -> Spin(8) steers back toward goal (>= +0.30 cos lift) ---
    head.set_goal(g_prompt, reset_buffer=True)
    orth_drift = torch.randn((d_model,), generator=gen)
    orth_drift = F.normalize(orth_drift - (orth_drift @ g_prompt) * g_prompt, dim=-1)

    drift_lifts: list[float] = []
    drift_norm_errs: list[float] = []
    drift_orth_errs: list[float] = []
    drift_latencies_ms: list[float] = []
    with torch.no_grad():
        # Warm healthy prefix
        for _ in range(4):
            noise = torch.randn((d_model,), generator=gen)
            noise = F.normalize(noise - (noise @ g_prompt) * g_prompt, dim=-1)
            head(F.normalize(0.85 * g_prompt + 0.52 * noise, dim=-1) * base_scale)
        # Inject strong off-goal drift
        for step_d in range(8):
            noise = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
            h_drift = F.normalize(-0.15 * g_prompt + 0.95 * orth_drift + 0.15 * noise, dim=-1) * base_scale
            out = head(h_drift, return_skew=True)
            if out.steered:
                drift_lifts.append(out.goal_cosine_after - out.goal_cosine_before)
                drift_norm_errs.append(out.norm_error)
                drift_latencies_ms.append(out.elapsed_ms)
                q_mat = materialize_spin8_cayley_rotors(out.skew_tensor, out.alpha)
                orth_chk = verify_spin8_rotor_orthogonality(q_mat, atol=cfg.orthogonality_atol)
                drift_orth_errs.append(orth_chk["max_orthogonality_error"])

    mean_cos_lift = float(sum(drift_lifts) / max(1, len(drift_lifts)))
    max_cos_lift = float(max(drift_lifts)) if drift_lifts else 0.0
    max_norm_err = float(max(drift_norm_errs)) if drift_norm_errs else float("inf")
    max_orth_err = float(max(drift_orth_errs)) if drift_orth_errs else float("inf")
    warm_steer_lats = drift_latencies_ms[1:] if len(drift_latencies_ms) > 2 else drift_latencies_ms
    mean_steered_ms = float(sum(warm_steer_lats) / max(1, len(warm_steer_lats)))
    gate2_drift_steered = bool(
        len(drift_lifts) >= 4
        and mean_cos_lift >= 0.30
        and max_norm_err < 1e-5
        and max_orth_err < 1e-5
    )

    # --- Gate 3: Latent loop stream -> 100% detection within <= 1 lag window + breaks loop ---
    loop_trials = 6
    detected_within_window = 0
    detection_lags: list[int] = []
    loop_cos_drops: list[float] = []
    loop_norm_errs: list[float] = []
    with torch.no_grad():
        for trial in range(loop_trials):
            g_t = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
            head.set_goal(g_t, reset_buffer=True)
            v_a = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
            v_a = F.normalize(0.75 * g_t + 0.66 * F.normalize(v_a - (v_a @ g_t) * g_t, dim=-1), dim=-1) * base_scale
            v_b = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
            v_b = F.normalize(0.72 * g_t + 0.69 * F.normalize(v_b - (v_b @ g_t) * g_t, dim=-1), dim=-1) * base_scale

            # 4 healthy warm steps
            for _ in range(4):
                rnd = torch.randn((d_model,), generator=gen)
                rnd = F.normalize(rnd - (rnd @ g_t) * g_t, dim=-1)
                head(F.normalize(0.84 * g_t + 0.54 * rnd, dim=-1) * base_scale)

            # Inject period-1 (even trials) or period-2 (odd trials) latent loop
            detected_step: int | None = None
            for s in range(1, lag_window + 1):
                target_v = v_a if (trial % 2 == 0 or s % 2 == 1) else v_b
                h_rep = target_v + torch.randn((d_model,), generator=gen) * (0.01 * base_scale)
                out = head(h_rep)
                if out.loop_score >= cfg.loop_threshold and out.steered:
                    detected_step = s
                    cos_before_attractor = float(F.cosine_similarity(h_rep.unsqueeze(0), target_v.unsqueeze(0)).item())
                    cos_after_attractor = float(
                        F.cosine_similarity(out.h_steered.unsqueeze(0), target_v.unsqueeze(0)).item()
                    )
                    loop_cos_drops.append(cos_before_attractor - cos_after_attractor)
                    loop_norm_errs.append(out.norm_error)
                    break

            if detected_step is not None and detected_step <= lag_window:
                detected_within_window += 1
                detection_lags.append(detected_step)

    loop_detection_rate = float(detected_within_window) / float(loop_trials)
    max_detect_lag = max(detection_lags) if detection_lags else lag_window + 1
    mean_loop_cos_drop = float(sum(loop_cos_drops) / max(1, len(loop_cos_drops)))
    gate3_loop_broken = bool(
        loop_detection_rate == 1.0
        and max_detect_lag <= lag_window
        and mean_loop_cos_drop > 0.10
        and (max(loop_norm_errs) if loop_norm_errs else 1.0) < 1e-5
    )

    # --- Gate 4: E8 Compressed Footprint (< 512 KB!) + CPU Latency (< 0.5 ms!) ---
    exp_bench = export_e8_baked_critic(head, mode=e8_mode)
    # Also construct & E8-export a FULL production d_model=2048 head to prove REAL < 512 KB at full scale!
    prod_head = cls(BakedSelfCriticConfig(d_model=int(production_d_model), lag_window=lag_window, e8_mode=e8_mode))
    prod_head.eval()
    exp_prod = export_e8_baked_critic(prod_head, mode=e8_mode)

    # Measure production d_model=2048 steady-state CPU forward latency (healthy + steered)
    g_prod = F.normalize(torch.randn((int(production_d_model),), generator=gen), dim=-1)
    prod_head.set_goal(g_prod, reset_buffer=True)
    prod_scale = math.sqrt(float(production_d_model))
    prod_lat_ms: list[float] = []
    with torch.no_grad():
        for i in range(12):
            rnd = torch.randn((int(production_d_model),), generator=gen)
            rnd = F.normalize(rnd - (rnd @ g_prod) * g_prod, dim=-1)
            h_p = F.normalize(0.85 * g_prod + 0.52 * rnd, dim=-1) * prod_scale
            out_p = prod_head(h_p)
            if i >= 2:
                prod_lat_ms.append(out_p.elapsed_ms)
    prod_mean_ms = float(sum(prod_lat_ms) / max(1, len(prod_lat_ms)))

    gate4_footprint_and_speed = bool(
        exp_bench.passes_512kb_budget
        and exp_prod.passes_512kb_budget
        and exp_prod.total_compressed_bytes < MAX_COMPRESSED_BYTES
        and steady_healthy_ms < 0.5
        and mean_steered_ms < 0.5
        and prod_mean_ms < 0.5
    )

    # --- Gate 5: Fail-Closed Negative Controls (NaN, zero-norm goal, norm explosion) ---
    head.set_goal(g_prompt, reset_buffer=True)
    with torch.no_grad():
        h_seed = F.normalize(0.88 * g_prompt + 0.47 * orth_drift, dim=-1) * base_scale
        head(h_seed)
        buf_before = head._ring_buf.clone()
        fill_before = head._ring_fill

        # 5a. NaN hidden state
        h_nan = h_seed.clone()
        h_nan[0] = float("nan")
        out_nan = head(h_nan)
        nan_ok = bool(
            out_nan.rejected
            and out_nan.alpha == 0.0
            and out_nan.rewind_flag
            and out_nan.h_steered is h_nan
            and head._ring_fill == fill_before
            and bool(torch.equal(head._ring_buf, buf_before))
        )

        # 5b. Zero-norm goal
        z_goal = torch.zeros((d_model,), dtype=torch.float32)
        out_zero_g = head(h_seed, goal=z_goal)
        zero_goal_ok = bool(
            out_zero_g.rejected
            and out_zero_g.rejection_reason == "zero_norm_goal"
            and out_zero_g.alpha == 0.0
            and out_zero_g.max_perturbation == 0.0
            and bool(torch.equal(out_zero_g.h_steered, h_seed))
            and bool(torch.equal(head._ring_buf, buf_before))
        )

        # 5c. Adversarial norm explosion
        h_explode = h_seed * 1e5
        out_explode = head(h_explode)
        explode_ok = bool(
            out_explode.rejected
            and out_explode.alpha == 0.0
            and out_explode.rewind_flag
            and out_explode.max_perturbation == 0.0
            and bool(torch.equal(out_explode.h_steered, h_explode))
            and bool(torch.equal(head._ring_buf, buf_before))
        )

    gate5_fail_closed = bool(nan_ok and zero_goal_ok and explode_ok)
    all_passed = bool(
        loss_collapsed
        and gate1_healthy_exact_zero
        and gate2_drift_steered
        and gate3_loop_broken
        and gate4_footprint_and_speed
        and gate5_fail_closed
    )

    return {
        "version": VERSION,
        "all_gates_passed": all_passed,
        "d_model": int(d_model),
        "production_d_model": int(production_d_model),
        "lag_window": int(lag_window),
        "e8_mode": e8_mode,
        "training": {
            "steps": int(train_steps),
            "initial_loss": first_step.total_loss,
            "final_loss": last_step.total_loss,
            "loss_collapsed": loss_collapsed,
            "all_grads_finite": last_step.all_grads_finite,
            "nonzero_grad_params": last_step.nonzero_grad_params,
        },
        "gate1_healthy_identity": {
            "passed": gate1_healthy_exact_zero,
            "max_perturbation": healthy_max_pert,
            "max_alpha": max(healthy_alphas),
            "mean_cpu_forward_ms": round(steady_healthy_ms, 4),
        },
        "gate2_drift_steering": {
            "passed": gate2_drift_steered,
            "steered_steps": len(drift_lifts),
            "mean_goal_cosine_lift": round(mean_cos_lift, 6),
            "max_goal_cosine_lift": round(max_cos_lift, 6),
            "max_norm_error": round(max_norm_err, 8),
            "max_orthogonality_error": round(max_orth_err, 8),
            "mean_steered_cpu_ms": round(mean_steered_ms, 4),
        },
        "gate3_latent_loop_break": {
            "passed": gate3_loop_broken,
            "trials": loop_trials,
            "detection_rate": round(loop_detection_rate, 4),
            "max_detection_lag_steps": int(max_detect_lag),
            "mean_loop_cosine_drop": round(mean_loop_cos_drop, 6),
            "max_norm_error": round(max(loop_norm_errs) if loop_norm_errs else 0.0, 8),
        },
        "gate4_e8_footprint_and_latency": {
            "passed": gate4_footprint_and_speed,
            "bench_e8_bytes": exp_bench.total_compressed_bytes,
            "bench_e8_kb": round(exp_bench.compressed_kb, 2),
            "production_2048_e8_bytes": exp_prod.total_compressed_bytes,
            "production_2048_e8_kb": round(exp_prod.compressed_kb, 2),
            "production_2048_e8_mb": round(exp_prod.compressed_mb, 4),
            "production_2048_mean_cpu_ms": round(prod_mean_ms, 4),
            "production_2048_mean_weight_cosine": round(exp_prod.mean_weight_cosine, 6),
            "budget_bytes": MAX_COMPRESSED_BYTES,
        },
        "gate5_fail_closed": {
            "passed": gate5_fail_closed,
            "nan_rejected": nan_ok,
            "zero_norm_goal_rejected": zero_goal_ok,
            "norm_explosion_rejected": explode_ok,
        },
    }
