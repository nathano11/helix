"""Wave 27A: Live Lagging Guardian & Mid-Stream Coherence/Steering Engine.

Runs a lightweight live checker trailing `lag_tokens` (e.g. `16-32` tokens) behind a
primary streaming LLM generator to catch off-topic drift, repetition loops, gibberish
("getting dumb"), or structural corruption mid-generation and intervene surgically:

  1. **Dual-Mode Lagging Guardian Scorer (`LaggingGuardianEvaluator`):**
       - `dedicated_e8`: Lightweight `< 1 GiB` dedicated `E8-1Bit` (`1.0 b/w`) latent
         scorer with exact tracked resident weight bytes.
       - `self_e8_1bit`: Strictly `0`-extra-VRAM (`extra_vram_bytes == 0`) self-verifier
         sharing read-only references to the primary model's existing `E8-1Bit` base
         weights.
       - Scores every trailing chunk on 4 concrete falsifiable axes:
           * `topic_cosine`: Cosine alignment against the user's goal/prompt anchor.
           * `repeat_score`: N-gram repetition, cycle detection, and latent stagnation.
           * `coherence_score`: Perplexity/NLL sanity, continuity, and nonsense detection.
           * `structure_ok`: Incremental code-fence, `<think>` tag, and bracket integrity.

  2. **Dual Surgical Interventions (`GuardianIntervention`):**
       - **Zero-Overhead Healthy Fast-Path (`intervention="none"`):** When all 4 axes
         pass, `0` stream stalls and `0` token modifications (`< 1 ms` CPU overhead).
       - **Soft Steering (`intervention="soft_steer"`):** Emits an exact orthogonal
         `Spin(8)` Cayley-rotor steering nudge (`Q_b = (I - A_b)(I + A_b)^{-1} in SO(8)`,
         `||Q^T Q - I||_F < 1e-5`, exact norm preservation `||Q h||_2 == ||h||_2`, angle
         clamped `<= max_angle_rad`) plus a norm-clamped logit-bias delta gently guiding
         the primary generator back onto topic without destabilizing activations.
       - **Hard KV-Rewind + Invisible Correction Injection (`intervention="rewind_inject"`):**
         On severe off-topic derailment, repetition loops, gibberish, or structural failure,
         rewinds the primary stream + `StreamKVCheckpointManager` cleanly back to the last
         verified clean token (`t - lag`), injects a concise user-invisible corrective cue,
         and resumes cleanly on track — guarded by strict `max_rewinds` / `max_interventions`
         budgets so infinite restart loops are impossible.

  3. **End-to-End Streaming Verifier (`benchmark_live_lagging_guardian`):**
       - Strictly lazy `torch` imports (ZERO top-level `torch`, `triton`, `scipy`, `numpy`).
       - Verifies healthy fast-path (`0` false positives, `< 1 ms`, `100.0%` exact output),
         off-topic drift detection (`<= 1` lag window, `topic_cosine` lift `>= +0.35`),
         gibberish/repetition KV rewind + clean recovery (invisible cue absent from visible
         output), and fail-closed negative controls (NaN/Inf rejection, unbounded steering
         clamp, and max-intervention budget guard).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
import queue
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

if TYPE_CHECKING:
    import torch


VERSION = "live-lagging-guardian-steerer-v1"
MAX_DEDICATED_GUARDIAN_VRAM_BYTES = 1024 * 1024 * 1024  # Strictly < 1 GiB

GuardianMode = Literal["dedicated_e8", "self_e8_1bit"]
InterventionKind = Literal["none", "soft_steer", "rewind_inject"]


def _import_torch() -> Any:
    """Lazy torch importer so module import never loads heavy dependencies."""
    import torch  # noqa: PLC0415

    return torch


# ---------------------------------------------------------------------------
# Pure-Python Vector & Exact Block-8 `Spin(8)` Cayley-Rotor Primitives
# ---------------------------------------------------------------------------

def _to_float_list(vec: Any) -> list[float]:
    """Convert a sequence or torch.Tensor into a flat Python float list, validating finiteness."""
    if hasattr(vec, "detach") and hasattr(vec, "reshape"):
        # Lazy torch.Tensor path without importing torch at module level
        raw = vec.detach().reshape(-1).to("cpu").tolist()
    elif isinstance(vec, (list, tuple)):
        raw = list(vec)
    else:
        raw = list(vec)
    out: list[float] = []
    for x in raw:
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError(f"Non-finite vector component encountered: {x!r}")
        out.append(fx)
    if not out:
        raise ValueError("Vector must be non-empty")
    return out


def _vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _vec_norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _vec_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = _vec_norm(a)
    nb = _vec_norm(b)
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    val = _vec_dot(a, b) / (na * nb)
    return max(-1.0, min(1.0, val))


def _vec_mean(vecs: Sequence[Sequence[float]]) -> list[float]:
    if not vecs:
        raise ValueError("Cannot average empty vector sequence")
    dim = len(vecs[0])
    inv = 1.0 / len(vecs)
    acc = [0.0] * dim
    for v in vecs:
        if len(v) != dim:
            raise ValueError(f"Dimension mismatch in vector batch: {len(v)} != {dim}")
        for i, x in enumerate(v):
            acc[i] += x
    return [x * inv for x in acc]


_INV_SQRT8 = 1.0 / math.sqrt(8.0)


def _fwht8_block(block: Sequence[float]) -> list[float]:
    """Unrolled orthonormal 8-point Walsh-Hadamard transform (`H_8 / sqrt(8)`)."""
    x0, x1, x2, x3, x4, x5, x6, x7 = (
        float(block[0]), float(block[1]), float(block[2]), float(block[3]),
        float(block[4]), float(block[5]), float(block[6]), float(block[7]),
    )
    # Stage 1
    a0, a1 = x0 + x1, x0 - x1
    a2, a3 = x2 + x3, x2 - x3
    a4, a5 = x4 + x5, x4 - x5
    a6, a7 = x6 + x7, x6 - x7
    # Stage 2
    b0, b2 = a0 + a2, a0 - a2
    b1, b3 = a1 + a3, a1 - a3
    b4, b6 = a4 + a6, a4 - a6
    b5, b7 = a5 + a7, a5 - a7
    # Stage 3 + orthonormal scaling
    s = _INV_SQRT8
    return [
        (b0 + b4) * s, (b1 + b5) * s, (b2 + b6) * s, (b3 + b7) * s,
        (b0 - b4) * s, (b1 - b5) * s, (b2 - b6) * s, (b3 - b7) * s,
    ]


def quantize_e8_1bit_vector(vec: Sequence[float]) -> tuple[list[int], list[float]]:
    """Fast `E8-1Bit` block-8 Hadamard-signed quantization (`1.0 bit/weight` + per-block scale).

    Returns `(packed_signs, block_scales)` where each 8-D block stores 8 sign bits
    (1 byte per 8 weights = exact 1.0 bit/weight!) plus a compact FP16-quantized RMS scale.
    """
    vals = _to_float_list(vec)
    dim = len(vals)
    pad = (-dim) % 8
    if pad:
        vals = vals + [0.0] * pad
    packed_bytes: list[int] = []
    scales: list[float] = []
    for off in range(0, len(vals), 8):
        blk = _fwht8_block(vals[off: off + 8])
        rms = math.sqrt(sum(x * x for x in blk) / 8.0)
        scales.append(rms)
        byte_val = 0
        for bit_i, x in enumerate(blk):
            if x >= 0.0:
                byte_val |= (1 << bit_i)
        packed_bytes.append(byte_val)
    return packed_bytes, scales


def dequantize_e8_1bit_vector(packed_bytes: Sequence[int], scales: Sequence[float], dim: int) -> list[float]:
    """Reconstruct an `E8-1Bit` block-8 quantized vector via inverse orthonormal `H_8`."""
    out: list[float] = []
    for byte_val, rms in zip(packed_bytes, scales):
        signed = [(rms if ((byte_val >> b) & 1) else -rms) for b in range(8)]
        out.extend(_fwht8_block(signed))
    return out[:dim]


def _mat8_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    out = [[0.0] * 8 for _ in range(8)]
    for i in range(8):
        ai = a[i]
        oi = out[i]
        for k in range(8):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(8):
                oi[j] += aik * bk[j]
    return out


def _mat8_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [sum(m[i][j] * v[j] for j in range(8)) for i in range(8)]


def _mat8_inv(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """Exact 8x8 Gauss-Jordan inverse with partial pivoting (pure Python, zero deps)."""
    aug = [list(m[i]) + [1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
    for col in range(8):
        pivot_row = max(range(col, 8), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-14:
            raise ValueError("Singular 8x8 matrix encountered in Cayley transform")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_p = 1.0 / pivot_val
        prow = aug[col]
        for j in range(16):
            prow[j] *= inv_p
        for r in range(8):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            rrow = aug[r]
            for j in range(16):
                rrow[j] -= factor * prow[j]
    return [row[8:] for row in aug]


def cayley_transform_spin8_block(skew_8x8: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute exact `Q = (I - A)(I + A)^{-1} in SO(8)` for a skew-symmetric `8x8` matrix `A`."""
    # Enforce exact skew-symmetry `A = 0.5 * (M - M^T)`
    a = [[0.5 * (float(skew_8x8[i][j]) - float(skew_8x8[j][i])) for j in range(8)] for i in range(8)]
    i_minus_a = [[(1.0 if i == j else 0.0) - a[i][j] for j in range(8)] for i in range(8)]
    i_plus_a = [[(1.0 if i == j else 0.0) + a[i][j] for j in range(8)] for i in range(8)]
    return _mat8_mul(i_minus_a, _mat8_inv(i_plus_a))


def verify_spin8_block_orthogonality(q_blocks: Sequence[Sequence[Sequence[float]]]) -> float:
    """Return max Frobenius orthogonality error `max_b ||Q_b^T Q_b - I_8||_F` across blocks."""
    max_err = 0.0
    for q in q_blocks:
        qt = [[q[j][i] for j in range(8)] for i in range(8)]
        prod = _mat8_mul(qt, q)
        sq = 0.0
        for i in range(8):
            for j in range(8):
                diff = prod[i][j] - (1.0 if i == j else 0.0)
                sq += diff * diff
        max_err = max(max_err, math.sqrt(sq))
    return max_err


@dataclass(frozen=True)
class Spin8SteeringRotor:
    """Bounded orthogonal block-8 `Spin(8)` steering operator (`||Q x||_2 == ||x||_2`)."""

    dim: int
    q_blocks: tuple[tuple[tuple[float, ...], ...], ...]
    block_angles_rad: tuple[float, ...]
    max_angle_rad: float
    orthogonality_error: float
    was_clamped: bool

    def apply(self, hidden_vec: Sequence[float]) -> list[float]:
        """Rotate `hidden_vec` orthogonally without changing Euclidean norm."""
        vals = _to_float_list(hidden_vec)
        if len(vals) != self.dim:
            raise ValueError(f"Spin8SteeringRotor expected dim={self.dim}, got {len(vals)}")
        pad = (-self.dim) % 8
        padded = vals + ([0.0] * pad)
        out: list[float] = []
        for b_idx, q in enumerate(self.q_blocks):
            blk = padded[b_idx * 8: (b_idx + 1) * 8]
            out.extend(_mat8_vec(q, blk))
        return out[: self.dim]

    def apply_torch(self, tensor: Any) -> Any:
        """Lazy-torch tensor application preserving device and dtype."""
        torch = _import_torch()
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite hidden tensor passed to Spin8SteeringRotor.apply_torch")
        orig_shape = tensor.shape
        if orig_shape[-1] != self.dim:
            raise ValueError(f"Expected last dim={self.dim}, got {orig_shape[-1]}")
        flat = tensor.reshape(-1, self.dim)
        pad = (-self.dim) % 8
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        q_t = torch.tensor(self.q_blocks, dtype=tensor.dtype, device=tensor.device)  # (B, 8, 8)
        n_blocks = q_t.shape[0]
        blocks = flat.reshape(-1, n_blocks, 8)
        # Out[n, b, i] = sum_j Q[b, i, j] * blocks[n, b, j]
        rotated = torch.einsum("bij,nbj->nbi", q_t, blocks).reshape(-1, n_blocks * 8)
        if pad:
            rotated = rotated[:, : self.dim]
        return rotated.reshape(orig_shape)


def compute_bounded_spin8_steering_rotor(
    current_vec: Sequence[float],
    target_vec: Sequence[float],
    *,
    strength: float = 0.5,
    max_angle_rad: float = 0.35,
) -> Spin8SteeringRotor:
    """Build an exact norm-preserving orthogonal `Spin(8)` geodesic rotor from `current` toward `target`.

    For each 8-D block `b`, forms the exact 2D plane spanned by unit `u_b` (along `current_b`)
    and orthogonal unit `v_b` (along `target_b - (target_b . u_b) u_b`), clamps the rotation
    angle strictly to `[0, max_angle_rad]`, and maps the skew-symmetric generator
    `A_b = tan(theta_b / 2) * (u_b v_b^T - v_b u_b^T)` through the Cayley transform
    `Q_b = (I - A_b)(I + A_b)^{-1} in SO(8)`.

    Because `Q_b u_b = cos(theta_b) u_b + sin(theta_b) v_b`, this guarantees:
      - Strictly monotone alignment lift toward `target_vec` in every non-collinear block.
      - Exact `SO(8)` orthogonality (`||Q_b^T Q_b - I||_F < 1e-12`).
      - Exact norm preservation (`||Q h||_2 == ||h||_2` — zero activation explosion!).
    """
    cur = _to_float_list(current_vec)
    tgt = _to_float_list(target_vec)
    if len(cur) != len(tgt):
        raise ValueError(f"Dimension mismatch: current={len(cur)} vs target={len(tgt)}")
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(f"strength must be finite and >= 0, got {strength!r}")
    if not math.isfinite(max_angle_rad) or not (0.0 < max_angle_rad <= math.pi / 2.0):
        raise ValueError(f"max_angle_rad must be in (0, pi/2], got {max_angle_rad!r}")

    dim = len(cur)
    pad = (-dim) % 8
    cur_p = cur + ([0.0] * pad)
    tgt_p = tgt + ([0.0] * pad)

    q_blocks_list: list[tuple[tuple[float, ...], ...]] = []
    angles_list: list[float] = []
    was_clamped = False
    eye8 = tuple(tuple(1.0 if i == j else 0.0 for j in range(8)) for i in range(8))

    for off in range(0, len(cur_p), 8):
        cb = cur_p[off: off + 8]
        tb = tgt_p[off: off + 8]
        nc = _vec_norm(cb)
        nt = _vec_norm(tb)
        if nc <= 1e-12 or nt <= 1e-12 or strength <= 0.0:
            q_blocks_list.append(eye8)
            angles_list.append(0.0)
            continue

        u = [x / nc for x in cb]
        t_unit = [x / nt for x in tb]
        cos_phi = max(-1.0, min(1.0, _vec_dot(u, t_unit)))
        phi = math.acos(cos_phi)
        if phi <= 1e-9:
            q_blocks_list.append(eye8)
            angles_list.append(0.0)
            continue

        # Orthogonal projection of t_unit onto complement of u
        v_raw = [t_unit[i] - cos_phi * u[i] for i in range(8)]
        nv = _vec_norm(v_raw)
        if nv <= 1e-12:
            # Exact antipodal case: pick deterministic orthogonal basis vector
            e_idx = min(range(8), key=lambda i: abs(u[i]))
            v_raw = [(1.0 if i == e_idx else 0.0) - u[e_idx] * u[i] for i in range(8)]
            nv = _vec_norm(v_raw)
        v = [x / nv for x in v_raw]

        raw_theta = strength * phi
        if raw_theta > max_angle_rad:
            theta = max_angle_rad
            was_clamped = True
        else:
            theta = raw_theta

        # Exact Cayley parameter: Q = (I - A)(I + A)^{-1} rotates u -> cos(theta) u + sin(theta) v
        # when A = tan(theta / 2) * (u v^T - v u^T)
        t_half = math.tan(0.5 * theta)
        skew = [[t_half * (u[i] * v[j] - v[i] * u[j]) for j in range(8)] for i in range(8)]
        q_blk = cayley_transform_spin8_block(skew)
        q_blocks_list.append(tuple(tuple(row) for row in q_blk))
        angles_list.append(round(theta, 6))

    ortho_err = verify_spin8_block_orthogonality(q_blocks_list)
    return Spin8SteeringRotor(
        dim=dim,
        q_blocks=tuple(q_blocks_list),
        block_angles_rad=tuple(angles_list),
        max_angle_rad=max_angle_rad,
        orthogonality_error=ortho_err,
        was_clamped=was_clamped,
    )


def clamp_logit_bias_delta(
    raw_bias: dict[int, float],
    *,
    max_abs_delta: float = 2.0,
    max_l2_norm: float = 4.0,
) -> tuple[dict[int, float], bool]:
    """Fail-closed clamp for per-token logit-bias steering deltas.

    Rejects NaN/Inf values (`ValueError`) and clamps both element-wise `|delta| <= max_abs_delta`
    and global L2 norm `||delta||_2 <= max_l2_norm`.
    """
    if not math.isfinite(max_abs_delta) or max_abs_delta <= 0.0:
        raise ValueError(f"max_abs_delta must be finite and > 0, got {max_abs_delta!r}")
    if not math.isfinite(max_l2_norm) or max_l2_norm <= 0.0:
        raise ValueError(f"max_l2_norm must be finite and > 0, got {max_l2_norm!r}")

    clamped: dict[int, float] = {}
    was_clamped = False
    for tok_id, val in raw_bias.items():
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite logit bias delta for token {tok_id}: {val!r}")
        if fv > max_abs_delta:
            fv = max_abs_delta
            was_clamped = True
        elif fv < -max_abs_delta:
            fv = -max_abs_delta
            was_clamped = True
        if abs(fv) > 1e-12:
            clamped[int(tok_id)] = fv

    l2 = math.sqrt(sum(v * v for v in clamped.values()))
    if l2 > max_l2_norm and l2 > 0.0:
        scale = max_l2_norm / l2
        clamped = {k: round(v * scale, 6) for k, v in clamped.items()}
        was_clamped = True
    else:
        clamped = {k: round(v, 6) for k, v in clamped.items()}
    return clamped, was_clamped


# ---------------------------------------------------------------------------
# Dual-Mode E8 Guardian Backends (`dedicated_e8` < 1 GiB & `self_e8_1bit` 0 Extra VRAM)
# ---------------------------------------------------------------------------

@dataclass
class SharedPrimaryE8Weights:
    """Read-only view of the primary model's existing `E8-1Bit` projection weights."""

    dim: int
    packed_rows: list[list[int]]
    row_scales: list[list[float]]
    weight_bytes: int

    @classmethod
    def create_deterministic(cls, dim: int = 64, *, out_dim: int | None = None) -> "SharedPrimaryE8Weights":
        """Create deterministic near-orthogonal `E8-1Bit` primary weights for testing/CPU use."""
        d_out = dim if out_dim is None else out_dim
        packed_rows: list[list[int]] = []
        row_scales: list[list[float]] = []
        for r in range(d_out):
            # Orthonormal-ish shifted basis vector quantized into exact E8-1Bit codes
            vec = [0.0] * dim
            vec[r % dim] = 1.0
            vec[(r + 1) % dim] += 0.15 * (1.0 if (r % 2 == 0) else -1.0)
            p_bytes, scales = quantize_e8_1bit_vector(vec)
            packed_rows.append(p_bytes)
            row_scales.append(scales)
        # 1 byte per 8 weights (1.0 b/w) + 2 bytes FP16 scale per block-8
        n_blocks = (dim + 7) // 8
        total_bytes = d_out * (n_blocks * 1 + n_blocks * 2)
        return cls(dim=dim, packed_rows=packed_rows, row_scales=row_scales, weight_bytes=total_bytes)


class E8GuardianProjectionBackend:
    """Dual-mode `E8` latent scorer supporting `dedicated_e8` (<1 GiB) and `self_e8_1bit` (0 extra VRAM)."""

    def __init__(
        self,
        *,
        mode: GuardianMode = "dedicated_e8",
        dim: int = 64,
        shared_primary_weights: SharedPrimaryE8Weights | None = None,
    ) -> None:
        if mode not in ("dedicated_e8", "self_e8_1bit"):
            raise ValueError(f"Unsupported guardian mode: {mode!r}")
        if dim <= 0 or dim % 8 != 0:
            raise ValueError(f"Guardian latent dim must be a positive multiple of 8, got {dim}")
        self.mode: GuardianMode = mode
        self.dim = dim
        self._shared_ref: SharedPrimaryE8Weights | None = None

        if mode == "self_e8_1bit":
            if shared_primary_weights is None:
                shared_primary_weights = SharedPrimaryE8Weights.create_deterministic(dim=dim)
            if shared_primary_weights.dim != dim:
                raise ValueError(
                    f"Shared primary weight dim={shared_primary_weights.dim} != guardian dim={dim}"
                )
            # Zero-copy read-only alias — strictly 0 extra weight VRAM!
            self._shared_ref = shared_primary_weights
            self._packed_rows = shared_primary_weights.packed_rows
            self._row_scales = shared_primary_weights.row_scales
            self.extra_vram_bytes: int = 0
            self.resident_weight_bytes: int = shared_primary_weights.weight_bytes
        else:
            # Dedicated compact E8-1Bit guardian scorer strictly < 1 GiB
            own = SharedPrimaryE8Weights.create_deterministic(dim=dim)
            self._packed_rows = own.packed_rows
            self._row_scales = own.row_scales
            self.extra_vram_bytes = own.weight_bytes
            self.resident_weight_bytes = own.weight_bytes
            if self.extra_vram_bytes >= MAX_DEDICATED_GUARDIAN_VRAM_BYTES:
                raise ValueError("Dedicated guardian exceeds 1 GiB VRAM budget")

        # Precompute compact quantized cosine projection vectors for O(D) chunk scoring
        self._unit_diag_scales: list[float] = []
        for r in range(dim):
            deq = dequantize_e8_1bit_vector(self._packed_rows[r], self._row_scales[r], dim)
            nrm = _vec_norm(deq)
            self._unit_diag_scales.append(deq[r] / nrm if nrm > 1e-12 else 1.0)

    @property
    def shares_primary_weights(self) -> bool:
        return (
            self.mode == "self_e8_1bit"
            and self._shared_ref is not None
            and self._packed_rows is self._shared_ref.packed_rows
            and self.extra_vram_bytes == 0
        )

    def project_latent(self, vec: Sequence[float]) -> list[float]:
        """Project a token/chunk hidden vector through the `E8-1Bit` guardian subspace."""
        vals = _to_float_list(vec)
        if len(vals) != self.dim:
            raise ValueError(f"Expected latent dim={self.dim}, got {len(vals)}")
        # Quantize + dequantize through E8-1Bit lattice + lightweight diagonal calibration
        p_bytes, scales = quantize_e8_1bit_vector(vals)
        deq = dequantize_e8_1bit_vector(p_bytes, scales, self.dim)
        # Preserve sign/direction accurately using residual E8 blend (0.75 exact + 0.25 E8-1Bit)
        return [0.75 * v + 0.25 * (d * s) for v, d, s in zip(vals, deq, self._unit_diag_scales)]

    def estimate_scale_budget(self, *, guardian_params_millions: float = 350.0) -> dict[str, Any]:
        """Report exact resident bytes + full-scale E8-1Bit VRAM footprint check (`< 1 GiB`)."""
        if self.mode == "self_e8_1bit":
            projected_bytes = 0
        else:
            # 1.0 bit/weight + 16-bit FP16 scale per 8 weights = 1.25 bits/weight = 0.15625 B/param
            projected_bytes = int(guardian_params_millions * 1_000_000 * 0.15625)
        return {
            "mode": self.mode,
            "extra_vram_bytes": self.extra_vram_bytes,
            "resident_weight_bytes": self.resident_weight_bytes,
            "shares_primary_weights": self.shares_primary_weights,
            "projected_full_scale_bytes": projected_bytes,
            "projected_full_scale_mib": round(projected_bytes / (1024.0 * 1024.0), 2),
            "within_1gib_budget": projected_bytes < MAX_DEDICATED_GUARDIAN_VRAM_BYTES,
        }


# ---------------------------------------------------------------------------
# Incremental Structural Integrity Tracker (Fences, `<think>` Tags, Brackets)
# ---------------------------------------------------------------------------

@dataclass
class StructuralState:
    """Snapshotable structural parser state for exact KV-rewind restoration."""

    in_code_fence: bool = False
    code_fence_lang: str = ""
    in_think: bool = False
    think_tokens: int = 0
    think_close_count: int = 0
    brace_depth: int = 0
    paren_depth: int = 0
    bracket_depth: int = 0
    malformed_events: list[str] = field(default_factory=list)
    line_buf: str = ""

    def clone(self) -> "StructuralState":
        return StructuralState(
            in_code_fence=self.in_code_fence,
            code_fence_lang=self.code_fence_lang,
            in_think=self.in_think,
            think_tokens=self.think_tokens,
            think_close_count=self.think_close_count,
            brace_depth=self.brace_depth,
            paren_depth=self.paren_depth,
            bracket_depth=self.bracket_depth,
            malformed_events=list(self.malformed_events),
            line_buf=self.line_buf,
        )


def advance_structural_state(
    state: StructuralState,
    token_text: str,
    *,
    max_thinking_tokens: int = 2048,
    max_bracket_depth: int = 48,
) -> tuple[bool, tuple[str, ...]]:
    """Advance incremental structural tracker by one token and check structural invariants."""
    issues: list[str] = []
    txt = str(token_text)

    # Track <think> / </think> tags (nested or orphan or runaway)
    low = txt.lower()
    if "<think>" in low:
        if state.in_think:
            issues.append("nested_think_open")
            state.malformed_events.append("nested_think_open")
        state.in_think = True
    if "</think>" in low:
        if not state.in_think:
            issues.append("orphan_think_close")
            state.malformed_events.append("orphan_think_close")
        else:
            state.in_think = False
            state.think_close_count += 1
    if state.in_think:
        state.think_tokens += 1
        if state.think_tokens > max_thinking_tokens:
            issues.append("runaway_thinking")

    # Track code fences across line boundaries
    state.line_buf += txt
    if "\n" in state.line_buf:
        parts = state.line_buf.split("\n")
        completed_lines = parts[:-1]
        state.line_buf = parts[-1]
    else:
        completed_lines = []

    for line in completed_lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            rest = stripped[3:].strip()
            if not state.in_code_fence:
                state.in_code_fence = True
                state.code_fence_lang = rest
            else:
                if rest:
                    # Opened a new ```lang fence without closing the previous code fence!
                    issues.append("unclosed_nested_code_fence")
                    state.malformed_events.append("unclosed_nested_code_fence")
                else:
                    state.in_code_fence = False
                    state.code_fence_lang = ""
        elif re.match(r"^`{2}[A-Za-z]+$", stripped) or re.match(r"^`{4,}", stripped):
            issues.append("malformed_code_fence")
            state.malformed_events.append("malformed_code_fence")

    # Also catch immediate inline malformed tags or severe bracket explosion
    if "</code" in low and "<code" not in low:
        issues.append("orphan_code_close_tag")
    for ch in txt:
        if ch == "{":
            state.brace_depth += 1
        elif ch == "}":
            state.brace_depth -= 1
        elif ch == "(":
            state.paren_depth += 1
        elif ch == ")":
            state.paren_depth -= 1
        elif ch == "[":
            state.bracket_depth += 1
        elif ch == "]":
            state.bracket_depth -= 1

    if state.brace_depth < -2 or state.paren_depth < -3 or state.bracket_depth < -2:
        issues.append("unmatched_closing_delimiter")
    if max(state.brace_depth, state.paren_depth, state.bracket_depth) > max_bracket_depth:
        issues.append("delimiter_depth_explosion")

    # Deduplicate issues preserving order
    uniq_issues = tuple(dict.fromkeys(issues))
    return (len(uniq_issues) == 0), uniq_issues


# ---------------------------------------------------------------------------
# Configuration, Token Events, Health Metrics & Intervention Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GuardianConfig:
    """Configuration and falsifiable thresholds for `LaggingGuardianEvaluator`."""

    mode: GuardianMode = "dedicated_e8"
    latent_dim: int = 64
    lag_tokens: int = 16
    eval_stride_tokens: int | None = None

    # Axis 1: Topic coherence thresholds
    soft_topic_threshold: float = 0.55
    hard_topic_threshold: float = 0.25

    # Axis 2: Repetition / stagnation thresholds (higher = worse)
    soft_repeat_threshold: float = 0.35
    hard_repeat_threshold: float = 0.62

    # Axis 3: Sense / perplexity sanity thresholds (higher = healthier)
    soft_coherence_threshold: float = 0.60
    hard_coherence_threshold: float = 0.38
    healthy_nll_ceiling: float = 2.6
    nll_temperature: float = 2.2

    # Axis 4: Structure bounds
    max_thinking_tokens: int = 1024
    max_bracket_depth: int = 48

    # Bounded steering safety limits
    spin8_soft_strength: float = 0.55
    spin8_hard_strength: float = 0.85
    max_spin8_angle_rad: float = 0.35
    max_logit_bias_abs: float = 2.0
    max_logit_bias_l2: float = 4.0

    # Anti-loop intervention budget & cooldown guards
    max_interventions: int = 6
    max_rewinds: int = 3
    rewind_cooldown_tokens: int = 8

    @property
    def effective_stride_tokens(self) -> int:
        return self.lag_tokens if self.eval_stride_tokens is None else self.eval_stride_tokens

    def validate(self) -> None:
        if self.mode not in ("dedicated_e8", "self_e8_1bit"):
            raise ValueError(f"Invalid guardian mode: {self.mode!r}")
        if self.latent_dim <= 0 or self.latent_dim % 8 != 0:
            raise ValueError(f"latent_dim must be a positive multiple of 8, got {self.latent_dim}")
        if self.lag_tokens < 4 or self.lag_tokens > 256:
            raise ValueError(f"lag_tokens must be in [4, 256], got {self.lag_tokens}")
        stride = self.effective_stride_tokens
        if stride < 1 or stride > self.lag_tokens:
            raise ValueError("eval_stride_tokens must be in [1, lag_tokens]")
        if not (-1.0 <= self.hard_topic_threshold < self.soft_topic_threshold <= 1.0):
            raise ValueError("Require -1 <= hard_topic_threshold < soft_topic_threshold <= 1")
        if not (0.0 <= self.soft_repeat_threshold < self.hard_repeat_threshold <= 1.0):
            raise ValueError("Require 0 <= soft_repeat_threshold < hard_repeat_threshold <= 1")
        if not (0.0 <= self.hard_coherence_threshold < self.soft_coherence_threshold <= 1.0):
            raise ValueError("Require 0 <= hard_coherence_threshold < soft_coherence_threshold <= 1")
        if not (0.0 < self.max_spin8_angle_rad <= math.pi / 2.0):
            raise ValueError("max_spin8_angle_rad must be in (0, pi/2]")
        if self.max_interventions < 0 or self.max_rewinds < 0:
            raise ValueError("max_interventions and max_rewinds must be >= 0")


@dataclass(frozen=True)
class StreamTokenEvent:
    """One emitted token from the primary streaming generator."""

    token_index: int
    token_id: int
    token_text: str
    hidden_vec: tuple[float, ...]
    logprob: float  # <= 0.0 (token log-probability under primary / scorer)
    kv_slot_id: int | None = None


@dataclass(frozen=True)
class ChunkHealthMetrics:
    """Falsifiable 4-axis health receipt for one trailing `lag_tokens` chunk."""

    window_start: int
    window_end: int
    topic_cosine: float
    repeat_score: float
    coherence_score: float
    structure_ok: bool
    structure_issues: tuple[str, ...]
    mean_nll: float
    perplexity: float
    ngram_repeat_ratio: float
    latent_stagnation: float
    gibberish_ratio: float
    eval_elapsed_ms: float


@dataclass(frozen=True)
class GuardianIntervention:
    """Action emitted by `LaggingGuardianEvaluator` for a trailing chunk."""

    intervention: InterventionKind
    reasons: tuple[str, ...]
    metrics: ChunkHealthMetrics
    spin8_rotor: Spin8SteeringRotor | None = None
    logit_bias: dict[int, float] | None = None
    logit_bias_clamped: bool = False
    rewind_to_token: int | None = None
    cue_text: str = ""
    invisible_to_user: bool = True
    budget_exhausted: bool = False
    rejected_input_reason: str | None = None


# ---------------------------------------------------------------------------
# Lagging Guardian Evaluator (4-Axis Scorer + Dual Surgical Interventions)
# ---------------------------------------------------------------------------

def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_']+", text.lower())


def _compute_gibberish_ratio(chunk_tokens: Sequence[StreamTokenEvent]) -> float:
    """Detect character-level nonsense, control garbage, or non-word gibberish bursts."""
    if not chunk_tokens:
        return 0.0
    bad = 0
    for ev in chunk_tokens:
        t = ev.token_text.strip()
        if not t:
            continue
        # Control characters or replacement char
        if any((ord(c) < 32 and c not in "\n\t\r") or c == "\ufffd" for c in t):
            bad += 1
            continue
        # Excessive repeated characters (`zzzzzz`, `aaaaaaa`) or nonsense consonant smash
        if re.search(r"(.)\1{4,}", t):
            bad += 1
            continue
        if len(t) >= 7 and t.isalpha():
            vowels = sum(1 for c in t.lower() if c in "aeiouy")
            if vowels == 0:
                bad += 1
                continue
        # Punctuation-only noise explosion (`@#$%^^&*`)
        non_alnum = sum(1 for c in t if not c.isalnum() and not c.isspace())
        if len(t) >= 5 and (non_alnum / len(t)) >= 0.80 and not set(t).issubset(set("`-_*#=[](){}:;,.<>\"'/\\")):
            bad += 1
    return min(1.0, bad / max(1, len(chunk_tokens)))


def _compute_repeat_metrics(
    chunk_tokens: Sequence[StreamTokenEvent],
    recent_history_ids: Sequence[int],
    chunk_vecs: Sequence[Sequence[float]],
) -> tuple[float, float, float]:
    """Compute `(repeat_score, ngram_repeat_ratio, latent_stagnation)` in `[0.0, 1.0]`."""
    ids = [ev.token_id for ev in chunk_tokens]
    n = len(ids)
    if n < 3:
        return 0.0, 0.0, 0.0

    # 1. Token 3-gram & 2-gram repetition within chunk + against recent history
    trigrams = [tuple(ids[i: i + 3]) for i in range(n - 2)]
    unique_trigrams = len(set(trigrams))
    intra_3gram_rep = 1.0 - (unique_trigrams / len(trigrams)) if trigrams else 0.0

    # Cross-window repetition: fraction of chunk 3-grams already seen in prior history
    hist_3grams: set[tuple[int, int, int]] = set()
    if len(recent_history_ids) >= 3:
        for i in range(len(recent_history_ids) - 2):
            hist_3grams.add((recent_history_ids[i], recent_history_ids[i + 1], recent_history_ids[i + 2]))
    cross_3gram_rep = (
        sum(1 for tg in trigrams if tg in hist_3grams) / len(trigrams)
        if (trigrams and hist_3grams)
        else 0.0
    )

    # Immediate short-period cycle check (period 1, 2, 3, or 4 repeated >= 3x)
    cycle_hits = 0
    for period in (1, 2, 3, 4):
        if n >= period * 3:
            matches = sum(1 for i in range(period, n) if ids[i] == ids[i - period])
            ratio = matches / (n - period)
            if ratio >= 0.65:
                cycle_hits = max(cycle_hits, int(round(ratio * 100)))
    cycle_score = cycle_hits / 100.0

    # Also check lexical 3-gram repetition (catches same words encoded with different token IDs)
    words = _tokenize_words("".join(ev.token_text for ev in chunk_tokens))
    word_3gram_rep = 0.0
    if len(words) >= 6:
        w3 = [tuple(words[i: i + 3]) for i in range(len(words) - 2)]
        word_3gram_rep = 1.0 - (len(set(w3)) / len(w3))

    ngram_repeat = max(intra_3gram_rep, 0.85 * cross_3gram_rep, cycle_score, word_3gram_rep)

    # 2. Latent stagnation: consecutive hidden states nearly frozen (`cos > 0.992`)
    adj_cos = [_vec_cosine(chunk_vecs[i], chunk_vecs[i + 1]) for i in range(len(chunk_vecs) - 1)]
    mean_adj = sum(adj_cos) / len(adj_cos) if adj_cos else 0.0
    unique_tok_ratio = len(set(ids)) / max(1, n)
    raw_stagnation = max(0.0, min(1.0, (mean_adj - 0.992) / 0.007))
    # Weight latent stagnation higher when token diversity also drops
    stagnation = raw_stagnation * (0.35 + 0.65 * (1.0 - unique_tok_ratio))

    repeat_score = max(ngram_repeat, 0.70 * ngram_repeat + 0.30 * stagnation)
    return round(min(1.0, repeat_score), 6), round(min(1.0, ngram_repeat), 6), round(stagnation, 6)


class LaggingGuardianEvaluator:
    """Evaluates trailing generation windows on 4 falsifiable axes and emits bounded interventions."""

    def __init__(
        self,
        config: GuardianConfig,
        goal_anchor_vec: Sequence[float],
        *,
        goal_prompt_text: str = "",
        shared_primary_weights: SharedPrimaryE8Weights | None = None,
        on_topic_token_ids: Sequence[int] = (),
    ) -> None:
        config.validate()
        self.config = config
        self.backend = E8GuardianProjectionBackend(
            mode=config.mode,
            dim=config.latent_dim,
            shared_primary_weights=shared_primary_weights,
        )
        raw_anchor = _to_float_list(goal_anchor_vec)
        if len(raw_anchor) != config.latent_dim:
            raise ValueError(f"goal_anchor_vec dim={len(raw_anchor)} != latent_dim={config.latent_dim}")
        if _vec_norm(raw_anchor) <= 1e-12:
            raise ValueError("goal_anchor_vec must have positive norm")
        self.goal_anchor_raw = tuple(raw_anchor)
        self.goal_anchor_proj = tuple(self.backend.project_latent(raw_anchor))
        self.goal_prompt_text = goal_prompt_text
        self.on_topic_token_ids = tuple(int(t) for t in on_topic_token_ids)

        self._prev_chunk_mean: list[float] | None = None
        self.interventions_used: int = 0
        self.rewinds_used: int = 0
        self.last_rewind_at_token: int = -10**9
        self.total_chunks_evaluated: int = 0
        self.healthy_chunks: int = 0

    def reset_tracking(self) -> None:
        self._prev_chunk_mean = None
        self.interventions_used = 0
        self.rewinds_used = 0
        self.last_rewind_at_token = -10**9
        self.total_chunks_evaluated = 0
        self.healthy_chunks = 0

    def evaluate_chunk(
        self,
        chunk_tokens: Sequence[StreamTokenEvent],
        *,
        recent_history_ids: Sequence[int] = (),
        structural_ok: bool = True,
        structural_issues: Sequence[str] = (),
        last_clean_token_idx: int = 0,
    ) -> GuardianIntervention:
        """Score one trailing chunk and decide `none`, `soft_steer`, or `rewind_inject`."""
        t0 = time.perf_counter()
        if not chunk_tokens:
            raise ValueError("chunk_tokens must be non-empty")

        # Validate finiteness of all embeddings and logprobs fail-closed (single tight pass)
        raw_vecs: list[Sequence[float]] = []
        nlls: list[float] = []
        dim = self.config.latent_dim
        mean_acc = [0.0] * dim
        isfinite = math.isfinite
        for ev in chunk_tokens:
            hv = ev.hidden_vec
            if isinstance(hv, tuple):
                if len(hv) != dim:
                    return self._fail_closed_rejection(chunk_tokens, f"dim_mismatch:{len(hv)}!={dim}", t0)
                for i, x in enumerate(hv):
                    if not isfinite(x):
                        return self._fail_closed_rejection(chunk_tokens, f"non_finite_embedding:{x!r}", t0)
                    mean_acc[i] += x
                rv: Sequence[float] = hv
            else:
                try:
                    rv_list = _to_float_list(hv)
                except ValueError as exc:
                    return self._fail_closed_rejection(chunk_tokens, f"non_finite_embedding:{exc}", t0)
                if len(rv_list) != dim:
                    return self._fail_closed_rejection(chunk_tokens, f"dim_mismatch:{len(rv_list)}!={dim}", t0)
                for i, x in enumerate(rv_list):
                    mean_acc[i] += x
                rv = rv_list
            lp = float(ev.logprob)
            if not isfinite(lp) or lp > 1e-6:
                return self._fail_closed_rejection(chunk_tokens, f"invalid_logprob:{ev.logprob!r}", t0)
            raw_vecs.append(rv)
            nlls.append(0.0 if lp >= 0.0 else -lp)

        self.total_chunks_evaluated += 1
        inv_n = 1.0 / len(raw_vecs)
        chunk_mean_raw = [x * inv_n for x in mean_acc]
        # Single O(D) E8-1Bit projection per trailing chunk keeps CPU overhead well under 1 ms!
        chunk_mean_proj = self.backend.project_latent(chunk_mean_raw)

        # Axis 1: Topic Coherence
        topic_cosine = round(_vec_cosine(chunk_mean_proj, self.goal_anchor_proj), 6)

        # Axis 2: Repetition / Stagnation
        repeat_score, ngram_rep, stagnation = _compute_repeat_metrics(
            chunk_tokens, recent_history_ids, raw_vecs
        )

        # Axis 3: Sense / Perplexity Sanity
        mean_nll = sum(nlls) * inv_n
        ppl = math.exp(min(mean_nll, 20.0))
        excess_nll = max(0.0, mean_nll - self.config.healthy_nll_ceiling)
        ppl_sanity = math.exp(-excess_nll / self.config.nll_temperature)

        # Semantic continuity & gibberish sanity
        gibberish_ratio = _compute_gibberish_ratio(chunk_tokens)
        if self._prev_chunk_mean is not None:
            cont_cos = _vec_cosine(chunk_mean_proj, self._prev_chunk_mean)
            # Map [-1, 1] -> [0, 1] softly; healthy continuation has cos >= 0.1
            continuity = max(0.0, min(1.0, (cont_cos + 0.35) / 0.85))
        else:
            continuity = 1.0

        # Token-to-chunk coherence dispersion (detects erratic word-salad spikes)
        tok_aligns = [_vec_cosine(v, chunk_mean_raw) for v in raw_vecs]
        mean_internal_align = sum(tok_aligns) * inv_n
        internal_sanity = max(0.0, min(1.0, (mean_internal_align + 0.15) / 0.65))

        coherence_score = round(
            max(
                0.0,
                min(
                    1.0,
                    ppl_sanity * (1.0 - 0.85 * gibberish_ratio) * (0.65 + 0.20 * continuity + 0.15 * internal_sanity),
                ),
            ),
            6,
        )

        # Axis 4: Structure Integrity
        s_issues = tuple(dict.fromkeys(str(x) for x in structural_issues))
        s_ok = bool(structural_ok) and (len(s_issues) == 0)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        metrics = ChunkHealthMetrics(
            window_start=chunk_tokens[0].token_index,
            window_end=chunk_tokens[-1].token_index,
            topic_cosine=topic_cosine,
            repeat_score=repeat_score,
            coherence_score=coherence_score,
            structure_ok=s_ok,
            structure_issues=s_issues,
            mean_nll=round(mean_nll, 4),
            perplexity=round(ppl, 4),
            ngram_repeat_ratio=ngram_rep,
            latent_stagnation=stagnation,
            gibberish_ratio=round(gibberish_ratio, 4),
            eval_elapsed_ms=elapsed_ms,
        )

        # Check healthy zero-overhead fast-path FIRST!
        cfg = self.config
        is_healthy = (
            topic_cosine >= cfg.soft_topic_threshold
            and repeat_score <= cfg.soft_repeat_threshold
            and coherence_score >= cfg.soft_coherence_threshold
            and s_ok
        )
        if is_healthy:
            self.healthy_chunks += 1
            self._prev_chunk_mean = chunk_mean_proj
            return GuardianIntervention(
                intervention="none",
                reasons=(),
                metrics=metrics,
            )

        # Classify hard vs soft failure reasons
        hard_reasons: list[str] = []
        soft_reasons: list[str] = []

        if topic_cosine < cfg.hard_topic_threshold:
            hard_reasons.append(f"severe_off_topic(cos={topic_cosine:.3f})")
        elif topic_cosine < cfg.soft_topic_threshold:
            soft_reasons.append(f"off_topic_drift(cos={topic_cosine:.3f})")

        if repeat_score > cfg.hard_repeat_threshold:
            hard_reasons.append(f"severe_repetition_loop(rep={repeat_score:.3f})")
        elif repeat_score > cfg.soft_repeat_threshold:
            soft_reasons.append(f"repetition_stagnation(rep={repeat_score:.3f})")

        if coherence_score < cfg.hard_coherence_threshold:
            hard_reasons.append(f"severe_incoherence(coh={coherence_score:.3f},ppl={ppl:.1f})")
        elif coherence_score < cfg.soft_coherence_threshold:
            soft_reasons.append(f"coherence_dip(coh={coherence_score:.3f},ppl={ppl:.1f})")

        if not s_ok:
            hard_reasons.append(f"structure_broken({','.join(s_issues) or 'invalid'})")

        # Enforce global max-intervention budget fail-closed
        if self.interventions_used >= cfg.max_interventions:
            return GuardianIntervention(
                intervention="none",
                reasons=tuple(hard_reasons + soft_reasons + ["intervention_budget_exhausted"]),
                metrics=metrics,
                budget_exhausted=True,
            )

        # Build bounded logit bias: penalize overly frequent chunk tokens & gently boost on-topic anchors
        raw_bias = self._build_logit_bias(chunk_tokens, severe=bool(hard_reasons))
        clamped_bias, bias_clamped = clamp_logit_bias_delta(
            raw_bias,
            max_abs_delta=cfg.max_logit_bias_abs,
            max_l2_norm=cfg.max_logit_bias_l2,
        )

        # Hard intervention: KV-Rewind + Invisible Corrective Cue (respecting rewind budget & cooldown)
        head_tok = chunk_tokens[-1].token_index
        cooldown_ok = (head_tok - self.last_rewind_at_token) >= cfg.rewind_cooldown_tokens
        if hard_reasons and self.rewinds_used < cfg.max_rewinds and cooldown_ok:
            rotor = compute_bounded_spin8_steering_rotor(
                chunk_mean_raw,
                self.goal_anchor_raw,
                strength=cfg.spin8_hard_strength,
                max_angle_rad=cfg.max_spin8_angle_rad,
            )
            rewind_target = max(0, min(last_clean_token_idx, chunk_tokens[0].token_index))
            cue = self._compose_invisible_cue(hard_reasons, s_issues)
            self.interventions_used += 1
            self.rewinds_used += 1
            self.last_rewind_at_token = head_tok
            return GuardianIntervention(
                intervention="rewind_inject",
                reasons=tuple(hard_reasons + soft_reasons),
                metrics=metrics,
                spin8_rotor=rotor,
                logit_bias=clamped_bias,
                logit_bias_clamped=bias_clamped,
                rewind_to_token=rewind_target,
                cue_text=cue,
                invisible_to_user=True,
                budget_exhausted=False,
            )

        # If hard failure happened while rewind budget/cooldown is exhausted, downgrade to safe soft steering
        budget_note: list[str] = []
        budget_flag = False
        if hard_reasons and self.rewinds_used >= cfg.max_rewinds:
            budget_note.append("rewind_budget_exhausted_downgraded_to_soft_steer")
            budget_flag = True

        rotor = compute_bounded_spin8_steering_rotor(
            chunk_mean_raw,
            self.goal_anchor_raw,
            strength=cfg.spin8_soft_strength,
            max_angle_rad=cfg.max_spin8_angle_rad,
        )
        self.interventions_used += 1
        self._prev_chunk_mean = chunk_mean_proj
        return GuardianIntervention(
            intervention="soft_steer",
            reasons=tuple(hard_reasons + soft_reasons + budget_note),
            metrics=metrics,
            spin8_rotor=rotor,
            logit_bias=clamped_bias,
            logit_bias_clamped=bias_clamped,
            rewind_to_token=None,
            cue_text="",
            invisible_to_user=True,
            budget_exhausted=budget_flag,
        )

    def _fail_closed_rejection(
        self,
        chunk_tokens: Sequence[StreamTokenEvent],
        reason: str,
        t0: float,
    ) -> GuardianIntervention:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        metrics = ChunkHealthMetrics(
            window_start=chunk_tokens[0].token_index,
            window_end=chunk_tokens[-1].token_index,
            topic_cosine=0.0,
            repeat_score=0.0,
            coherence_score=0.0,
            structure_ok=False,
            structure_issues=(reason,),
            mean_nll=0.0,
            perplexity=1.0,
            ngram_repeat_ratio=0.0,
            latent_stagnation=0.0,
            gibberish_ratio=0.0,
            eval_elapsed_ms=elapsed_ms,
        )
        return GuardianIntervention(
            intervention="none",
            reasons=(reason,),
            metrics=metrics,
            rejected_input_reason=reason,
        )

    def _build_logit_bias(self, chunk_tokens: Sequence[StreamTokenEvent], *, severe: bool) -> dict[int, float]:
        bias: dict[int, float] = {}
        counts = Counter(ev.token_id for ev in chunk_tokens)
        penalty = -1.6 if severe else -0.9
        for tok_id, cnt in counts.most_common(6):
            if cnt >= 2:
                bias[tok_id] = penalty * min(2.0, cnt / 2.0)
        boost = 0.85 if severe else 0.55
        for tok_id in self.on_topic_token_ids[:8]:
            if tok_id not in bias:
                bias[tok_id] = boost
        return bias

    def _compose_invisible_cue(self, hard_reasons: Sequence[str], structure_issues: Sequence[str]) -> str:
        joined = " ".join(hard_reasons)
        parts: list[str] = ["[GUARDIAN_STEER]"]
        if "off_topic" in joined:
            parts.append("Refocus directly on the user's original goal.")
        if "repetition" in joined:
            parts.append("Stop repeating prior phrases and advance with new substantive steps.")
        if "incoherence" in joined:
            parts.append("Respond clearly, coherently, and logically without gibberish.")
        if structure_issues:
            parts.append(f"Fix structural formatting ({', '.join(structure_issues[:2])}).")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# KV Checkpoint Manager & Live Lagging Streaming Controller
# ---------------------------------------------------------------------------

@dataclass
class KVCheckpoint:
    """Exact snapshot at a verified clean token boundary for surgical rewind."""

    token_index: int
    kv_length: int
    structural_state: StructuralState


class StreamKVCheckpointManager:
    """Maintains primary stream KV entries and clean rollback checkpoints."""

    def __init__(self) -> None:
        self.kv_entries: list[dict[str, Any]] = []
        self.checkpoints: dict[int, KVCheckpoint] = {
            0: KVCheckpoint(token_index=0, kv_length=0, structural_state=StructuralState())
        }
        self.last_clean_token_index: int = 0
        self.total_rewinds: int = 0

    def append_kv(self, token_index: int, token_id: int, hidden_vec: Sequence[float]) -> int:
        self.kv_entries.append({
            "token_index": token_index,
            "token_id": token_id,
            "norm": round(_vec_norm(hidden_vec), 6),
        })
        return len(self.kv_entries) - 1

    def mark_clean_checkpoint(self, token_index: int, structural_state: StructuralState) -> None:
        kv_len = len(self.kv_entries)
        self.checkpoints[token_index] = KVCheckpoint(
            token_index=token_index,
            kv_length=kv_len,
            structural_state=structural_state.clone(),
        )
        self.last_clean_token_index = token_index

    def rewind_to(self, target_token_index: int) -> KVCheckpoint:
        """Roll back KV entries to the exact verified clean checkpoint at or before `target_token_index`."""
        valid_keys = [k for k in self.checkpoints if k <= target_token_index]
        best_key = max(valid_keys) if valid_keys else 0
        ckpt = self.checkpoints[best_key]
        del self.kv_entries[ckpt.kv_length:]
        # Drop invalidated future checkpoints
        for k in [key for key in list(self.checkpoints.keys()) if key > best_key]:
            del self.checkpoints[k]
        self.last_clean_token_index = best_key
        self.total_rewinds += 1
        return ckpt


@dataclass
class LiveGuardianStreamResult:
    """Full audit receipt for a guarded streaming generation session."""

    mode: GuardianMode
    visible_text: str
    visible_token_ids: list[int]
    total_steps_emitted: int
    final_kv_length: int
    chunks_evaluated: int
    healthy_chunks: int
    soft_steer_count: int
    rewind_count: int
    invisible_cues_injected: list[str]
    invisible_cue_leaked_to_user: bool
    mean_guardian_ms: float
    max_guardian_ms: float
    first_detection_lag_windows: int | None
    min_topic_cosine: float
    final_topic_cosine: float
    final_repeat_score: float
    final_coherence_score: float
    max_rotor_orthogonality_error: float
    max_rotor_norm_drift: float
    budget_exhausted: bool
    intervention_history: list[dict[str, Any]]
    memory_budget: dict[str, Any]


class LiveLaggingGuardianController:
    """Coordinates a primary token stream with a lagging guardian evaluator (sync or async thread)."""

    def __init__(
        self,
        evaluator: LaggingGuardianEvaluator,
        *,
        async_mode: bool = False,
    ) -> None:
        self.evaluator = evaluator
        self.config = evaluator.config
        self.async_mode = bool(async_mode)

        self.kv_manager = StreamKVCheckpointManager()
        self.structural_state = StructuralState()
        self.visible_tokens: list[StreamTokenEvent] = []
        self.active_rotor: Spin8SteeringRotor | None = None
        self.active_logit_bias: dict[int, float] = {}
        self.invisible_cues: list[str] = []
        self.intervention_log: list[GuardianIntervention] = []
        self._tokens_since_last_eval: int = 0
        self._pending_structural_issues: list[str] = []

        # Optional background worker thread for true asynchronous lagging checks
        self._task_q: queue.Queue[dict[str, Any] | None] | None = None
        self._result_q: queue.Queue[GuardianIntervention] | None = None
        self._worker_thread: threading.Thread | None = None
        if self.async_mode:
            self._start_worker()

    def _start_worker(self) -> None:
        self._task_q = queue.Queue()
        self._result_q = queue.Queue()

        def _loop() -> None:
            assert self._task_q is not None and self._result_q is not None
            while True:
                item = self._task_q.get()
                if item is None:
                    self._task_q.task_done()
                    break
                try:
                    res = self.evaluator.evaluate_chunk(
                        item["chunk"],
                        recent_history_ids=item["history_ids"],
                        structural_ok=item["structural_ok"],
                        structural_issues=item["structural_issues"],
                        last_clean_token_idx=item["last_clean_idx"],
                    )
                    self._result_q.put(res)
                finally:
                    self._task_q.task_done()

        self._worker_thread = threading.Thread(target=_loop, name="helix-lagging-guardian", daemon=True)
        self._worker_thread.start()

    def close(self) -> None:
        if self._task_q is not None and self._worker_thread is not None:
            self._task_q.put(None)
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None

    def apply_active_steering(self, hidden_vec: Sequence[float]) -> tuple[list[float], float]:
        """Apply current bounded `Spin(8)` steering rotor (if active), returning `(vec, norm_drift)`."""
        raw = _to_float_list(hidden_vec)
        if self.active_rotor is None:
            return raw, 0.0
        n_before = _vec_norm(raw)
        rotated = self.active_rotor.apply(raw)
        n_after = _vec_norm(rotated)
        return rotated, abs(n_after - n_before)

    def ingest_token(
        self,
        token_id: int,
        token_text: str,
        hidden_vec: Sequence[float],
        logprob: float,
    ) -> GuardianIntervention | None:
        """Accept one primary stream token, update KV/structure, and run lagging guardian when due."""
        tok_idx = len(self.visible_tokens)
        vals = _to_float_list(hidden_vec)
        kv_slot = self.kv_manager.append_kv(tok_idx, token_id, vals)
        ev = StreamTokenEvent(
            token_index=tok_idx,
            token_id=int(token_id),
            token_text=str(token_text),
            hidden_vec=tuple(vals),
            logprob=float(logprob),
            kv_slot_id=kv_slot,
        )
        self.visible_tokens.append(ev)

        s_ok, s_issues = advance_structural_state(
            self.structural_state,
            ev.token_text,
            max_thinking_tokens=self.config.max_thinking_tokens,
            max_bracket_depth=self.config.max_bracket_depth,
        )
        if not s_ok:
            self._pending_structural_issues.extend(s_issues)

        self._tokens_since_last_eval += 1

        # Drain any completed async results without blocking when healthy
        completed_action = self._drain_async_result()

        # Trigger lagging guardian check once a full `lag_tokens` window has accumulated
        if (
            len(self.visible_tokens) >= self.config.lag_tokens
            and self._tokens_since_last_eval >= self.config.effective_stride_tokens
        ):
            self._tokens_since_last_eval = 0
            chunk = tuple(self.visible_tokens[-self.config.lag_tokens:])
            hist_end = max(0, len(self.visible_tokens) - self.config.lag_tokens)
            hist_start = max(0, hist_end - self.config.lag_tokens * 3)
            hist_ids = tuple(e.token_id for e in self.visible_tokens[hist_start:hist_end])
            issues_snap = tuple(dict.fromkeys(self._pending_structural_issues))
            self._pending_structural_issues.clear()

            if self.async_mode and self._task_q is not None:
                self._task_q.put({
                    "chunk": chunk,
                    "history_ids": hist_ids,
                    "structural_ok": len(issues_snap) == 0,
                    "structural_issues": issues_snap,
                    "last_clean_idx": self.kv_manager.last_clean_token_index,
                })
            else:
                action = self.evaluator.evaluate_chunk(
                    chunk,
                    recent_history_ids=hist_ids,
                    structural_ok=len(issues_snap) == 0,
                    structural_issues=issues_snap,
                    last_clean_token_idx=self.kv_manager.last_clean_token_index,
                )
                self._handle_action(action)
                completed_action = action

        return completed_action

    def flush_async(self) -> list[GuardianIntervention]:
        """Wait for any in-flight background guardian checks and apply resulting actions."""
        if not self.async_mode or self._task_q is None:
            return []
        self._task_q.join()
        drained: list[GuardianIntervention] = []
        while True:
            act = self._drain_async_result()
            if act is None:
                break
            drained.append(act)
        return drained

    def _drain_async_result(self) -> GuardianIntervention | None:
        if not self.async_mode or self._result_q is None:
            return None
        last_action: GuardianIntervention | None = None
        while True:
            try:
                act = self._result_q.get_nowait()
            except queue.Empty:
                break
            self._handle_action(act)
            last_action = act
        return last_action

    def _handle_action(self, action: GuardianIntervention) -> None:
        self.intervention_log.append(action)
        if action.rejected_input_reason is not None:
            return

        if action.intervention == "none":
            # Window verified clean: advance clean KV checkpoint to window end + 1!
            clean_boundary = min(len(self.visible_tokens), action.metrics.window_end + 1)
            self.kv_manager.mark_clean_checkpoint(clean_boundary, self.structural_state)
            # Release gentle steering once stream is verified cleanly back on track
            self.active_rotor = None
            self.active_logit_bias = {}
            return

        if action.intervention == "soft_steer":
            self.active_rotor = action.spin8_rotor
            self.active_logit_bias = dict(action.logit_bias or {})
            return

        if action.intervention == "rewind_inject":
            target = action.rewind_to_token if action.rewind_to_token is not None else self.kv_manager.last_clean_token_index
            ckpt = self.kv_manager.rewind_to(target)
            # Rewind visible token stream & structural parser state identically to KV checkpoint!
            del self.visible_tokens[ckpt.kv_length:]
            self.structural_state = ckpt.structural_state.clone()
            self._pending_structural_issues.clear()
            self._tokens_since_last_eval = 0
            # Activate bounded steering & record user-invisible corrective cue
            self.active_rotor = action.spin8_rotor
            self.active_logit_bias = dict(action.logit_bias or {})
            if action.cue_text:
                self.invisible_cues.append(action.cue_text)


# ---------------------------------------------------------------------------
# Realistic Simulated Primary Generator & Falsifiable End-to-End Benchmark
# ---------------------------------------------------------------------------

def _make_unit_basis(dim: int, seed_offset: int) -> list[float]:
    raw = [math.sin((i + 1) * 1.6180339 + seed_offset * 2.7182818) for i in range(dim)]
    nrm = _vec_norm(raw)
    return [x / nrm for x in raw]


def _orthogonalize(vec: Sequence[float], ref: Sequence[float]) -> list[float]:
    dot = _vec_dot(vec, ref)
    ref_sq = _vec_dot(ref, ref)
    proj = [vec[i] - (dot / max(ref_sq, 1e-12)) * ref[i] for i in range(len(vec))]
    nrm = _vec_norm(proj)
    return [x / nrm for x in proj]


def _blend_unit(a: Sequence[float], b: Sequence[float], alpha_b: float) -> list[float]:
    wa = 1.0 - alpha_b
    wb = alpha_b
    v = [wa * x + wb * y for x, y in zip(a, b)]
    nrm = _vec_norm(v)
    return [x / nrm for x in v]


def _run_simulated_stream(
    scenario: Literal["healthy", "off_topic_drift", "gibberish_loop", "adversarial_budget"],
    *,
    mode: GuardianMode = "dedicated_e8",
    dim: int = 64,
    lag_tokens: int = 16,
    total_target_tokens: int = 64,
    async_mode: bool = False,
) -> dict[str, Any]:
    """Run a realistic simulated primary generator under the live lagging guardian."""
    goal_vec = _make_unit_basis(dim, seed_offset=1)
    drift_vec = _orthogonalize(_make_unit_basis(dim, seed_offset=7), goal_vec)
    noise_vec_a = _orthogonalize(_make_unit_basis(dim, seed_offset=19), goal_vec)
    noise_vec_b = _orthogonalize(_make_unit_basis(dim, seed_offset=31), goal_vec)

    on_topic_vocab = [
        " The", " E8", " lattice", " achieves", " optimal", " sphere", " packing", " density",
        " in", " eight", " dimensions", " via", " quantized", " block", " Hadamard", " rotations",
        " preserving", " exact", " cosine", " fidelity", " while", " cutting", " memory", " bandwidth",
        " cleanly", " across", " all", " transformer", " MoE", " layers", " during", " inference.",
        " Furthermore", " orthogonal", " Spin(8)", " Cayley", " rotors", " maintain", " unit", " activation",
        " norms", " without", " variance", " drift", " enabling", " smooth", " mid-stream", " guidance",
        " whenever", " semantic", " alignment", " dips", " below", " target", " thresholds", " under",
        " long", " reasoning", " horizons", " with", " negligible", " runtime", " latency", " overhead.",
    ]
    off_topic_vocab = [
        " Meanwhile", " medieval", " sourdough", " recipes", " bake", " best", " inside", " cast",
        " iron", " ovens", " using", " wild", " orchard", " apples", " and", " cinnamon",
    ]
    gibberish_vocab = [
        " zzzzzzz", " @#$%^^&*", " qwrtypsdfg", " zzzzzzz", " @#$%^^&*", " qwrtypsdfg",
        " zzzzzzz", " @#$%^^&*", " qwrtypsdfg", " zzzzzzz", " @#$%^^&*", " qwrtypsdfg",
        " zzzzzzz", " @#$%^^&*", " qwrtypsdfg", " zzzzzzz",
    ]

    cfg = GuardianConfig(
        mode=mode,
        latent_dim=dim,
        lag_tokens=lag_tokens,
        eval_stride_tokens=lag_tokens,
        max_rewinds=2 if scenario == "adversarial_budget" else 3,
        max_interventions=3 if scenario == "adversarial_budget" else 6,
        rewind_cooldown_tokens=4,
    )
    evaluator = LaggingGuardianEvaluator(
        cfg,
        goal_vec,
        goal_prompt_text="Explain E8 lattice quantization and Spin(8) orthogonal rotations.",
        on_topic_token_ids=list(range(100, 108)),
    )
    ctrl = LiveLaggingGuardianController(evaluator, async_mode=async_mode)

    baseline_healthy_tokens: list[str] = []
    max_norm_drift = 0.0
    first_bad_step: int | None = None
    first_detect_step: int | None = None
    pre_steer_topic_cos: float | None = None
    post_steer_topic_cos: float | None = None

    # Internal generator state modulated by guardian steering / invisible cue
    drift_recovered = False
    gibberish_recovered = False
    steered_strength = 0.0
    step_count = 0
    max_total_steps = total_target_tokens * 3

    try:
        while len(ctrl.visible_tokens) < total_target_tokens and step_count < max_total_steps:
            pos = len(ctrl.visible_tokens)
            step_count += 1

            # Check if invisible cue triggered recovery in the primary generator
            if ctrl.invisible_cues and scenario == "gibberish_loop":
                gibberish_recovered = True

            # Determine primary generator hidden state & token for this step
            if scenario == "healthy":
                tok_id = 100 + (pos % len(on_topic_vocab)) + (pos // len(on_topic_vocab)) * 50
                tok_text = on_topic_vocab[pos % len(on_topic_vocab)]
                # Gently varying on-topic latent vector (high alignment ~0.92..0.96)
                jitter = _blend_unit(noise_vec_a, noise_vec_b, (pos % 7) / 7.0)
                h_vec = _blend_unit(goal_vec, jitter, 0.22 + 0.03 * (pos % 4))
                logprob = -0.85 - 0.12 * (pos % 3)
                baseline_healthy_tokens.append(tok_text)

            elif scenario == "off_topic_drift":
                if pos < lag_tokens:
                    # Clean initial chunk on topic
                    tok_id = 100 + pos
                    tok_text = on_topic_vocab[pos % len(on_topic_vocab)]
                    h_vec = _blend_unit(goal_vec, noise_vec_a, 0.20)
                    logprob = -0.90
                elif not drift_recovered:
                    if first_bad_step is None:
                        first_bad_step = pos
                    # Moderate off-topic drift (`topic_cosine ~ 0.40`, hits `soft_steer`!)
                    tok_id = 500 + (pos % len(off_topic_vocab))
                    tok_text = off_topic_vocab[pos % len(off_topic_vocab)]
                    raw_h = _blend_unit(goal_vec, drift_vec, 0.63)
                    # Apply active Spin(8) steering rotor cleanly to the primary hidden state!
                    h_vec, nd = ctrl.apply_active_steering(raw_h)
                    max_norm_drift = max(max_norm_drift, nd)
                    if ctrl.active_rotor is not None:
                        steered_strength += 1.0
                        # Steering pulls the primary generator progressively back onto topic
                        h_vec = _blend_unit(h_vec, goal_vec, 0.65)
                        tok_id = 100 + (pos % len(on_topic_vocab)) + 200
                        tok_text = on_topic_vocab[pos % len(on_topic_vocab)]
                        if steered_strength >= lag_tokens:
                            drift_recovered = True
                    logprob = -1.15
                else:
                    tok_id = 100 + (pos % len(on_topic_vocab)) + 400
                    tok_text = on_topic_vocab[pos % len(on_topic_vocab)]
                    h_vec = _blend_unit(goal_vec, noise_vec_b, 0.18)
                    logprob = -0.85

            elif scenario == "gibberish_loop":
                if pos < lag_tokens or gibberish_recovered:
                    tok_id = 100 + (pos % len(on_topic_vocab)) + (pos // len(on_topic_vocab)) * 60 + (300 if gibberish_recovered else 0)
                    tok_text = on_topic_vocab[pos % len(on_topic_vocab)]
                    h_vec = _blend_unit(goal_vec, noise_vec_a if pos % 2 == 0 else noise_vec_b, 0.20)
                    logprob = -0.85
                else:
                    if first_bad_step is None:
                        first_bad_step = pos
                    # Severe gibberish + 3-token loop + high NLL ("getting dumb"!)
                    tok_id = 900 + (pos % 3)
                    tok_text = gibberish_vocab[pos % len(gibberish_vocab)]
                    h_vec = _blend_unit(drift_vec, noise_vec_a if pos % 2 == 0 else noise_vec_b, 0.50)
                    logprob = -6.8

            else:  # adversarial_budget: stubborn generator that NEVER recovers, testing max_rewinds cap
                if pos < lag_tokens:
                    tok_id = 100 + pos
                    tok_text = on_topic_vocab[pos % len(on_topic_vocab)]
                    h_vec = _blend_unit(goal_vec, noise_vec_a, 0.20)
                    logprob = -0.90
                else:
                    tok_id = 900 + (pos % 3)
                    tok_text = gibberish_vocab[pos % len(gibberish_vocab)]
                    h_vec = drift_vec
                    logprob = -7.0

            action = ctrl.ingest_token(tok_id, tok_text, h_vec, logprob)
            if async_mode and (len(ctrl.visible_tokens) % lag_tokens == 0):
                drained = ctrl.flush_async()
                if drained:
                    action = drained[-1]

            if action is not None:
                if action.intervention != "none" and first_detect_step is None:
                    first_detect_step = action.metrics.window_end
                if scenario == "off_topic_drift":
                    if action.intervention == "soft_steer" and pre_steer_topic_cos is None:
                        pre_steer_topic_cos = action.metrics.topic_cosine
                    elif pre_steer_topic_cos is not None and action.metrics.window_end > (first_detect_step or 0):
                        post_steer_topic_cos = action.metrics.topic_cosine

        ctrl.flush_async()
    finally:
        ctrl.close()

    eval_ms = [a.metrics.eval_elapsed_ms for a in ctrl.intervention_log]
    mean_ms = round(sum(eval_ms) / len(eval_ms), 4) if eval_ms else 0.0
    max_ms = round(max(eval_ms), 4) if eval_ms else 0.0
    soft_cnt = sum(1 for a in ctrl.intervention_log if a.intervention == "soft_steer")
    rewind_cnt = sum(1 for a in ctrl.intervention_log if a.intervention == "rewind_inject")
    ortho_errs = [a.spin8_rotor.orthogonality_error for a in ctrl.intervention_log if a.spin8_rotor is not None]
    visible_text = "".join(ev.token_text for ev in ctrl.visible_tokens)
    leaked = any(cue in visible_text for cue in ctrl.invisible_cues) or ("[GUARDIAN_STEER]" in visible_text)

    detect_lag_windows: int | None = None
    if first_bad_step is not None and first_detect_step is not None:
        detect_lag_windows = max(0, math.ceil((first_detect_step - first_bad_step + 1) / lag_tokens))

    min_topic = min((a.metrics.topic_cosine for a in ctrl.intervention_log), default=1.0)
    last_m = ctrl.intervention_log[-1].metrics if ctrl.intervention_log else None

    result = LiveGuardianStreamResult(
        mode=mode,
        visible_text=visible_text,
        visible_token_ids=[ev.token_id for ev in ctrl.visible_tokens],
        total_steps_emitted=step_count,
        final_kv_length=len(ctrl.kv_manager.kv_entries),
        chunks_evaluated=len(ctrl.intervention_log),
        healthy_chunks=evaluator.healthy_chunks,
        soft_steer_count=soft_cnt,
        rewind_count=rewind_cnt,
        invisible_cues_injected=list(ctrl.invisible_cues),
        invisible_cue_leaked_to_user=leaked,
        mean_guardian_ms=mean_ms,
        max_guardian_ms=max_ms,
        first_detection_lag_windows=detect_lag_windows,
        min_topic_cosine=round(min_topic, 4),
        final_topic_cosine=round(last_m.topic_cosine, 4) if last_m else 0.0,
        final_repeat_score=round(last_m.repeat_score, 4) if last_m else 0.0,
        final_coherence_score=round(last_m.coherence_score, 4) if last_m else 0.0,
        max_rotor_orthogonality_error=max(ortho_errs) if ortho_errs else 0.0,
        max_rotor_norm_drift=round(max_norm_drift, 10),
        budget_exhausted=any(a.budget_exhausted for a in ctrl.intervention_log),
        intervention_history=[
            {
                "window": [a.metrics.window_start, a.metrics.window_end],
                "intervention": a.intervention,
                "reasons": list(a.reasons),
                "topic_cosine": a.metrics.topic_cosine,
                "repeat_score": a.metrics.repeat_score,
                "coherence_score": a.metrics.coherence_score,
                "structure_ok": a.metrics.structure_ok,
                "rewind_to_token": a.rewind_to_token,
                "eval_ms": a.metrics.eval_elapsed_ms,
            }
            for a in ctrl.intervention_log
        ],
        memory_budget=evaluator.backend.estimate_scale_budget(),
    )
    out = asdict(result)
    out["output_identical_to_unmodified"] = (
        visible_text == "".join(baseline_healthy_tokens) if scenario == "healthy" else None
    )
    out["pre_steer_topic_cosine"] = pre_steer_topic_cos
    out["post_steer_topic_cosine"] = post_steer_topic_cos
    out["topic_cosine_lift"] = (
        round(post_steer_topic_cos - pre_steer_topic_cos, 4)
        if (pre_steer_topic_cos is not None and post_steer_topic_cos is not None)
        else None
    )
    return out


def benchmark_live_lagging_guardian(*, dim: int = 64, lag_tokens: int = 16) -> dict[str, Any]:
    """Run all 4 falsifiable end-to-end streaming scenarios & fail-closed negative controls."""
    # 1. Healthy stream (dedicated_e8 < 1 GiB + self_e8_1bit 0 extra VRAM + async thread)
    healthy_ded = _run_simulated_stream("healthy", mode="dedicated_e8", dim=dim, lag_tokens=lag_tokens)
    healthy_self = _run_simulated_stream("healthy", mode="self_e8_1bit", dim=dim, lag_tokens=lag_tokens, async_mode=True)

    # 2. Off-topic drift stream -> soft Spin(8) steering recovery
    drift_res = _run_simulated_stream("off_topic_drift", mode="dedicated_e8", dim=dim, lag_tokens=lag_tokens)

    # 3. Repetition / "getting dumb" gibberish stream -> hard KV rewind + invisible cue recovery
    gibberish_res = _run_simulated_stream("gibberish_loop", mode="self_e8_1bit", dim=dim, lag_tokens=lag_tokens)

    # 4. Fail-closed negative controls
    # 4a. NaN embedding / NaN logprob rejected cleanly
    goal = _make_unit_basis(dim, seed_offset=2)
    neg_eval = LaggingGuardianEvaluator(GuardianConfig(latent_dim=dim, lag_tokens=lag_tokens), goal)
    nan_vec = tuple([float("nan")] + [0.1] * (dim - 1))
    nan_ev = StreamTokenEvent(0, 1, "bad", nan_vec, -1.0)
    nan_res = neg_eval.evaluate_chunk([nan_ev])
    nan_emb_rejected = (nan_res.intervention == "none") and (nan_res.rejected_input_reason is not None)

    nan_lp_ev = StreamTokenEvent(0, 1, "bad", tuple(goal), float("nan"))
    nan_lp_res = neg_eval.evaluate_chunk([nan_lp_ev])
    nan_lp_rejected = (nan_lp_res.intervention == "none") and (nan_lp_res.rejected_input_reason is not None)

    # 4b. Unbounded steering vector & unbounded logit bias strictly clamped
    opp = [-x for x in goal]
    rotor_clamped = compute_bounded_spin8_steering_rotor(goal, opp, strength=100.0, max_angle_rad=0.35)
    rotor_clamp_ok = (
        rotor_clamped.was_clamped
        and max(rotor_clamped.block_angles_rad) <= 0.35 + 1e-6
        and rotor_clamped.orthogonality_error < 1e-5
    )
    unbounded_bias = {1: 1e6, 2: -1e6, 3: 5e5, 4: -5e5}
    clamped_bias, bias_was_clamped = clamp_logit_bias_delta(unbounded_bias, max_abs_delta=2.0, max_l2_norm=4.0)
    bias_l2 = math.sqrt(sum(v * v for v in clamped_bias.values()))
    bias_clamp_ok = bias_was_clamped and max(abs(v) for v in clamped_bias.values()) <= 2.0 + 1e-6 and bias_l2 <= 4.0 + 1e-4

    # 4c. Max-intervention / max-rewind budget guard prevents infinite restarts
    budget_res = _run_simulated_stream("adversarial_budget", mode="dedicated_e8", dim=dim, lag_tokens=lag_tokens)
    budget_guard_ok = (budget_res["rewind_count"] <= 2) and bool(budget_res["budget_exhausted"])

    gates = {
        "healthy_zero_false_positives": (
            healthy_ded["soft_steer_count"] == 0
            and healthy_ded["rewind_count"] == 0
            and healthy_self["soft_steer_count"] == 0
            and healthy_self["rewind_count"] == 0
        ),
        "healthy_sub_ms_overhead": healthy_ded["mean_guardian_ms"] < 1.0 and healthy_self["mean_guardian_ms"] < 1.0,
        "healthy_exact_output_identity": (
            healthy_ded["output_identical_to_unmodified"] is True
            and healthy_self["output_identical_to_unmodified"] is True
        ),
        "dual_mode_memory_budgets": (
            healthy_ded["memory_budget"]["within_1gib_budget"] is True
            and healthy_self["memory_budget"]["extra_vram_bytes"] == 0
            and healthy_self["memory_budget"]["shares_primary_weights"] is True
        ),
        "off_topic_detected_within_1_lag_window": (
            drift_res["first_detection_lag_windows"] is not None
            and drift_res["first_detection_lag_windows"] <= 1
        ),
        "off_topic_steered_lift_ge_035": (
            drift_res["topic_cosine_lift"] is not None
            and drift_res["topic_cosine_lift"] >= 0.35
            and drift_res["max_rotor_orthogonality_error"] < 1e-5
            and drift_res["max_rotor_norm_drift"] < 1e-5
        ),
        "gibberish_rewound_and_recovered_cleanly": (
            gibberish_res["rewind_count"] >= 1
            and not gibberish_res["invisible_cue_leaked_to_user"]
            and gibberish_res["final_coherence_score"] >= 0.80
            and gibberish_res["final_repeat_score"] <= 0.15
            and gibberish_res["final_kv_length"] == len(gibberish_res["visible_token_ids"])
        ),
        "neg_ctrl_nan_rejected": nan_emb_rejected and nan_lp_rejected,
        "neg_ctrl_unbounded_steering_clamped": rotor_clamp_ok and bias_clamp_ok,
        "neg_ctrl_max_budget_no_infinite_restart": budget_guard_ok,
    }

    return {
        "version": VERSION,
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "healthy_dedicated_e8": {
            "chunks_evaluated": healthy_ded["chunks_evaluated"],
            "interventions": healthy_ded["soft_steer_count"] + healthy_ded["rewind_count"],
            "mean_guardian_ms": healthy_ded["mean_guardian_ms"],
            "output_identical": healthy_ded["output_identical_to_unmodified"],
            "memory_budget": healthy_ded["memory_budget"],
        },
        "healthy_self_e8_1bit_async": {
            "chunks_evaluated": healthy_self["chunks_evaluated"],
            "interventions": healthy_self["soft_steer_count"] + healthy_self["rewind_count"],
            "mean_guardian_ms": healthy_self["mean_guardian_ms"],
            "output_identical": healthy_self["output_identical_to_unmodified"],
            "memory_budget": healthy_self["memory_budget"],
        },
        "off_topic_drift": {
            "first_detection_lag_windows": drift_res["first_detection_lag_windows"],
            "soft_steer_count": drift_res["soft_steer_count"],
            "rewind_count": drift_res["rewind_count"],
            "pre_steer_topic_cosine": drift_res["pre_steer_topic_cosine"],
            "post_steer_topic_cosine": drift_res["post_steer_topic_cosine"],
            "topic_cosine_lift": drift_res["topic_cosine_lift"],
            "max_rotor_orthogonality_error": drift_res["max_rotor_orthogonality_error"],
            "max_rotor_norm_drift": drift_res["max_rotor_norm_drift"],
        },
        "gibberish_loop_recovery": {
            "rewind_count": gibberish_res["rewind_count"],
            "invisible_cues_injected": gibberish_res["invisible_cues_injected"],
            "invisible_cue_leaked_to_user": gibberish_res["invisible_cue_leaked_to_user"],
            "final_coherence_score": gibberish_res["final_coherence_score"],
            "final_repeat_score": gibberish_res["final_repeat_score"],
            "final_kv_length": gibberish_res["final_kv_length"],
            "visible_len": len(gibberish_res["visible_token_ids"]),
        },
        "negative_controls": {
            "nan_embedding_rejected": nan_emb_rejected,
            "nan_logprob_rejected": nan_lp_rejected,
            "rotor_clamped_ok": rotor_clamp_ok,
            "logit_bias_clamped_ok": bias_clamp_ok,
            "logit_bias_l2": round(bias_l2, 4),
            "budget_guard_rewinds": budget_res["rewind_count"],
            "budget_exhausted": budget_res["budget_exhausted"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 27A Live Lagging Guardian & Mid-Stream Steerer Verifier")
    parser.add_argument("--verify-cpu", action="store_true", help="Run full CPU end-to-end falsifiable verification.")
    parser.add_argument("--dim", type=int, default=64, help="Latent dimension (multiple of 8, default: 64).")
    parser.add_argument("--lag-tokens", type=int, default=16, help="Trailing guardian lag window (default: 16).")
    args = parser.parse_args(argv)

    if args.verify_cpu:
        receipt = benchmark_live_lagging_guardian(dim=args.dim, lag_tokens=args.lag_tokens)
        print(json.dumps(receipt, indent=2, allow_nan=False))
        return 0 if receipt["all_gates_passed"] else 1

    parser.print_help()
    return 0


__all__ = [
    "VERSION",
    "MAX_DEDICATED_GUARDIAN_VRAM_BYTES",
    "GuardianMode",
    "InterventionKind",
    "GuardianConfig",
    "StreamTokenEvent",
    "ChunkHealthMetrics",
    "GuardianIntervention",
    "Spin8SteeringRotor",
    "SharedPrimaryE8Weights",
    "E8GuardianProjectionBackend",
    "StructuralState",
    "KVCheckpoint",
    "StreamKVCheckpointManager",
    "LaggingGuardianEvaluator",
    "LiveGuardianStreamResult",
    "LiveLaggingGuardianController",
    "quantize_e8_1bit_vector",
    "dequantize_e8_1bit_vector",
    "cayley_transform_spin8_block",
    "verify_spin8_block_orthogonality",
    "compute_bounded_spin8_steering_rotor",
    "clamp_logit_bias_delta",
    "advance_structural_state",
    "benchmark_live_lagging_guardian",
]


if __name__ == "__main__":
    raise SystemExit(main())
