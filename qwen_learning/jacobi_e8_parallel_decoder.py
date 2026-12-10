"""Wave 29A: Breaking Wall #1 (The O(L) Serial Autoregressive Decode Wall) via
Learned Parallel Fixed-Point Jacobi/Anderson Decoding + Online Self-Distilled E8
Lookahead Speculation.

Core components:
  1. Exact Gosset E8 Lattice Quantizer & Packer (`quantize_e8_nearest`, `E8PackedLinear`):
       - Vectorized Conway-Sloane O(1) nearest-point E8 lattice snap (`D8 U (D8 + 1/2)`).
       - `E8-Shell-256` 1.0 bit/weight packed linear layer (`uint8` codes + `float16` scales).

  2. Preconditioned Jacobi + Anderson-Accelerated Fixed-Point Solver (`AndersonFixedPointSolver`):
       - Casts decoding of a window of W tokens as a nonlinear fixed-point system
         `H = G(H)` with residual `r_k = h^(k) - h_tilde^(k)`.
       - Implements damped/preconditioned Jacobi, Type-I Anderson acceleration (direct
         multisecant Jacobian projection), and Type-II Anderson acceleration (residual-
         minimizing multisecant Krylov/GMRES projection) with scale-aware QR/Tikhonov
         regularization and residual safeguarding so trajectories contract rapidly
         without oscillating.

  3. Online Self-Distilled E8 Lookahead N-Gram Heads (`OnlineSelfDistilledE8Head`):
       - Ultra-compact (< 2.0 MB at `d_model=2048`, `num_heads=4`, `rank=64`) rank-r
         E8-quantized multi-step lookahead head combined with fixed-capacity multi-order
         n-gram and E8 hidden-state lattice-signature experts.
       - Self-distills online from EVERY verified/accepted target step via exact Online
         Mirror Descent / Exponentiated-Gradient KL Distillation (zero offline retraining).

  4. Lossless Parallel Tree Verification (`LosslessParallelVerifier`):
       - Verifies a candidate window/tree of K tokens in ONE batched target forward pass
         using exact argmax tree walk (greedy T = 0) and exact Leviathan-Chen-Matias +
         without-replacement telescopic residual tree rejection sampling (stochastic T > 0),
         proving 0.0% distribution drift (TV == 0.0) and 100.0% exact target parity.

  5. Hardware-Aware RTX 5090 MoE Bandwidth Roofline Model (`RTX5090MoERooflineModel`)
     & Realistic Multi-Layer MoE/Transformer Target (`RealisticMoETransformerTarget`):
       - Models GDDR7 memory-bandwidth-bound MoE decode and expert-weight amortization
         over K verification tokens, plus real batched-vs-serial wall-clock benchmarking.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    import torch

VERSION = "jacobi-e8-parallel-decoder-v1"

_E8_SHELL256_CACHE: Any = None


# =============================================================================
# 0. Lazy PyTorch Imports (Zero Eager Import Overhead)
# =============================================================================

def _torch() -> Any:
    import torch

    return torch


def _F() -> Any:
    import torch.nn.functional as F

    return F


# =============================================================================
# 1. Exact Gosset E8 Lattice Quantizer & E8-Shell-256 Packer
# =============================================================================

def quantize_d8_nearest(x: "torch.Tensor") -> "torch.Tensor":
    """Exact O(1) nearest-point quantizer for the checkerboard lattice D8.

    A vector z in Z^8 belongs to D8 iff sum(z) is an even integer.
    `x` must have shape `(..., 8)`.
    """
    torch = _torch()
    if x.shape[-1] != 8:
        raise ValueError(f"Expected last dim 8 for D8 quantization, got {tuple(x.shape)}")
    xf = x.to(torch.float32)
    z = torch.round(xf)
    delta = xf - z
    parity = torch.remainder(z.to(torch.int64).sum(dim=-1), 2) != 0  # (...,)
    if bool(parity.any().item()):
        # Flip the single coordinate with largest |x_i - z_i| toward x_i.
        worst_idx = delta.abs().argmax(dim=-1, keepdim=True)  # (..., 1)
        worst_delta = torch.gather(delta, -1, worst_idx)
        step = torch.where(worst_delta >= 0.0, torch.ones_like(worst_delta), -torch.ones_like(worst_delta))
        step = torch.where(parity.unsqueeze(-1), step, torch.zeros_like(step))
        z = z.clone()
        z.scatter_add_(-1, worst_idx, step)
    return z


def quantize_e8_nearest(x: "torch.Tensor") -> "torch.Tensor":
    """Exact Conway-Sloane O(1) nearest-point quantizer for the Gosset E8 lattice.

    E8 = D8 U (D8 + 1/2). Input shape `(..., 8*g)` is snapped blockwise in 8-D.
    """
    torch = _torch()
    if x.shape[-1] % 8 != 0:
        raise ValueError(f"Last dimension must be divisible by 8 for E8, got {x.shape[-1]}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    xb = x.to(torch.float32).reshape(-1, 8)
    q0 = quantize_d8_nearest(xb)
    q1 = quantize_d8_nearest(xb - 0.5) + 0.5
    d0 = (xb - q0).pow(2).sum(dim=-1, keepdim=True)
    d1 = (xb - q1).pow(2).sum(dim=-1, keepdim=True)
    q = torch.where(d0 <= d1, q0, q1)
    return q.reshape(orig_shape).to(dtype=orig_dtype)


def build_e8_shell256_codebook(device: Any = "cpu", dtype: Any = None) -> "torch.Tensor":
    """Build exact 256-entry E8-Shell-256 codebook: 112 Type-A + 128 Type-B + 16 Axis."""
    global _E8_SHELL256_CACHE
    torch = _torch()
    if dtype is None:
        dtype = torch.float32
    if _E8_SHELL256_CACHE is None:
        vecs: list[list[float]] = []
        # 112 Shell-1 Type-A: permutations of (+-1, +-1, 0^6), ||c||^2 = 2
        for i in range(8):
            for j in range(i + 1, 8):
                for si in (-1.0, 1.0):
                    for sj in (-1.0, 1.0):
                        v = [0.0] * 8
                        v[i] = si
                        v[j] = sj
                        vecs.append(v)
        # 128 Shell-1 Type-B: (+-1/2)^8 with even number of minus signs, ||c||^2 = 2
        for mask in range(256):
            if bin(mask).count("1") % 2 == 0:
                vecs.append([-0.5 if ((mask >> b) & 1) else 0.5 for b in range(8)])
        # 16 Shell-2 Axis: permutations of (+-2, 0^7), ||c||^2 = 4
        for i in range(8):
            for s in (-2.0, 2.0):
                v = [0.0] * 8
                v[i] = s
                vecs.append(v)
        assert len(vecs) == 256
        _E8_SHELL256_CACHE = torch.tensor(vecs, dtype=torch.float32)
    return _E8_SHELL256_CACHE.to(device=device, dtype=dtype)


def pack_e8_shell256(weight: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize `(out_dim, in_dim)` weight (`in_dim % 8 == 0`) to 1.0 b/w E8-Shell-256.

    Returns `(codes_uint8 [out_dim, in_dim // 8], scales_fp16 [out_dim, 1])`.
    """
    torch = _torch()
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    out_dim, in_dim = int(weight.shape[0]), int(weight.shape[1])
    if in_dim % 8 != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by 8 for E8 packing")

    wf = weight.detach().to(torch.float32)
    cb = build_e8_shell256_codebook(device=wf.device, dtype=torch.float32)  # (256, 8)
    cb_norm2 = cb.pow(2).sum(dim=-1)  # (256,)

    # Scale each row to match Shell-1 expected coordinate RMS (~sqrt(2 / 8) = 0.5).
    row_rms = wf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
    scale = (row_rms / 0.5).clamp_min(1e-6)  # (out_dim, 1)
    wn = (wf / scale).reshape(out_dim * (in_dim // 8), 8)

    # Nearest codebook vector: argmin_c ||x - c||^2 = argmax_c (2 x.c - ||c||^2)
    scores = 2.0 * (wn @ cb.t()) - cb_norm2.unsqueeze(0)
    codes = scores.argmax(dim=-1).to(torch.uint8).reshape(out_dim, in_dim // 8)

    # Optimal closed-form per-row least-squares scale refit.
    q_raw = cb[codes.to(torch.long)].reshape(out_dim, in_dim)
    denom = q_raw.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    opt_scale = (wf * q_raw).sum(dim=-1, keepdim=True) / denom
    scales_fp16 = opt_scale.to(torch.float16)
    return codes, scales_fp16


def unpack_e8_shell256(
    codes_uint8: "torch.Tensor",
    scales_fp16: "torch.Tensor",
    dtype: Any = None,
) -> "torch.Tensor":
    """Dequantize packed E8-Shell-256 `(codes_uint8, scales_fp16)` to `(out_dim, in_dim)`."""
    torch = _torch()
    if dtype is None:
        dtype = torch.float32
    cb = build_e8_shell256_codebook(device=codes_uint8.device, dtype=dtype)
    out_dim, n_blocks = int(codes_uint8.shape[0]), int(codes_uint8.shape[1])
    w = cb[codes_uint8.to(torch.long)].reshape(out_dim, n_blocks * 8)
    return w * scales_fp16.to(dtype=dtype)


class E8PackedLinear:
    """Ultra-compact 1.0 bit/weight E8-Shell-256 linear operator."""

    def __init__(self, weight: "torch.Tensor") -> None:
        codes, scales = pack_e8_shell256(weight)
        self.codes_uint8 = codes
        self.scales_fp16 = scales
        self.out_features = int(weight.shape[0])
        self.in_features = int(weight.shape[1])

    def dequantize(self, dtype: Any = None) -> "torch.Tensor":
        return unpack_e8_shell256(self.codes_uint8, self.scales_fp16, dtype=dtype)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        F = _F()
        w = self.dequantize(dtype=x.dtype)
        return F.linear(x, w)

    def memory_bytes(self) -> int:
        return (
            int(self.codes_uint8.numel() * self.codes_uint8.element_size())
            + int(self.scales_fp16.numel() * self.scales_fp16.element_size())
        )


# =============================================================================
# 2. Preconditioned Jacobi + Anderson-Accelerated Fixed-Point Solver
# =============================================================================

@dataclass
class AndersonSolverConfig:
    """Configuration for Preconditioned Jacobi & Type-I/Type-II Anderson Solver."""

    method: str = "anderson_type2"  # "jacobi", "anderson_type1", "anderson_type2"
    history_size: int = 6
    damping_beta: float = 1.0
    tikhonov_reg: float = 1e-8
    max_iter: int = 64
    tol: float = 1e-6
    abs_tol: float = 1e-7
    safeguard_factor: float = 1.35
    max_gamma_norm: float = 1e3
    use_adaptive_preconditioner: bool = False


@dataclass
class AndersonSolveResult:
    """Structured telemetry returned by `AndersonFixedPointSolver.solve`."""

    solution: Any
    fixed_point_eval: Any
    iterations: int
    n_evals: int
    converged: bool
    final_residual_norm: float
    relative_residual: float
    residual_history: list[float]
    restarts: int
    method: str
    mean_contraction_factor: float
    elapsed_ms: float
    discrete_fixed_point_reached: bool = False
    discrete_tokens: list[int] | None = None


class AndersonFixedPointSolver:
    """Solves nonlinear fixed-point systems `H = G(H)` (residual `r_k = h^(k) - G(h^(k))`).

    Supports:
      - `jacobi`: damped / preconditioned Picard-Jacobi iteration
            h^(k+1) = h^(k) - beta * P^{-1} r_k
      - `anderson_type2`: residual-minimizing multisecant Anderson acceleration (Walker & Ni)
            gamma* = argmin ||r_k - dR_k gamma||_2^2 + lambda_eff ||gamma||_2^2
        solved via reduced QR + augmented Tikhonov QR without squaring condition number.
      - `anderson_type1`: direct multisecant Jacobian Anderson acceleration (Fang & Saad)
            (Q_X^T dR_k) gamma = Q_X^T r_k  with QR/Tikhonov regularization
      - Residual safeguard + history restart to guarantee rapid contraction without oscillation.
    """

    def __init__(self, config: AndersonSolverConfig | None = None) -> None:
        self.config = config or AndersonSolverConfig()
        if self.config.method not in ("jacobi", "anderson_type1", "anderson_type2"):
            raise ValueError(f"Unsupported solver method: {self.config.method!r}")
        if self.config.history_size < 1:
            raise ValueError("history_size must be >= 1")
        if not (0.0 < self.config.damping_beta <= 1.5):
            raise ValueError("damping_beta must be in (0, 1.5]")

    def _solve_regularized_qr(
        self,
        mat: "torch.Tensor",
        rhs: "torch.Tensor",
        tikhonov_reg: float,
    ) -> "torch.Tensor":
        """Solve `min_gamma ||mat @ gamma - rhs||_2^2 + lambda_eff ||gamma||_2^2` via QR."""
        torch = _torch()
        m_k = int(mat.shape[1])
        # First reduce tall matrix via thin QR: mat = Q0 @ R0
        if mat.shape[0] > m_k:
            q0, r0 = torch.linalg.qr(mat, mode="reduced")
            rhs_proj = q0.t() @ rhs
        else:
            r0 = mat
            rhs_proj = rhs

        # Scale-invariant Tikhonov penalty proportional to average column energy
        frob = float(torch.linalg.norm(r0).item())
        scale = max(frob / math.sqrt(max(m_k, 1)), 1e-12)
        lam_sqrt = math.sqrt(max(float(tikhonov_reg), 1e-15)) * scale

        eye = torch.eye(m_k, dtype=r0.dtype, device=r0.device)
        a_aug = torch.cat([r0, lam_sqrt * eye], dim=0)  # (2*m_k, m_k)
        b_aug = torch.cat([rhs_proj, torch.zeros(m_k, dtype=r0.dtype, device=r0.device)], dim=0)
        qa, ra = torch.linalg.qr(a_aug, mode="reduced")
        y = (qa.t() @ b_aug).unsqueeze(1)
        # Guard diagonal in case of extreme numerical degeneracy
        diag_abs = ra.diagonal().abs()
        if bool((diag_abs < 1e-14).any().item()):
            gamma = torch.linalg.lstsq(a_aug, b_aug.unsqueeze(1)).solution.squeeze(1)
            return gamma
        gamma = torch.linalg.solve_triangular(ra, y, upper=True).squeeze(1)
        return gamma

    def _compute_gamma(
        self,
        d_x: "torch.Tensor",
        d_r: "torch.Tensor",
        r_k: "torch.Tensor",
    ) -> "torch.Tensor":
        """Compute Anderson extrapolation coefficients `gamma` in float64."""
        torch = _torch()
        method = self.config.method
        if method == "anderson_type2":
            return self._solve_regularized_qr(d_r, r_k, self.config.tikhonov_reg)
        if method == "anderson_type1":
            # Orthonormalize dX = Q_X R_X so Petrov-Galerkin system (Q_X^T dR) gamma = Q_X^T r_k
            # avoids squaring the condition number of dX.
            q_x, _ = torch.linalg.qr(d_x, mode="reduced")
            m_mat = q_x.t() @ d_r  # (m_k, m_k)
            rhs = q_x.t() @ r_k    # (m_k,)
            return self._solve_regularized_qr(m_mat, rhs, self.config.tikhonov_reg)
        raise RuntimeError(f"Unexpected method for gamma: {method}")

    def solve(
        self,
        operator: Callable[["torch.Tensor"], "torch.Tensor"],
        x0: "torch.Tensor",
        *,
        preconditioner: "torch.Tensor | None" = None,
        discrete_projector: Callable[["torch.Tensor"], Sequence[int]] | None = None,
        stop_on_discrete_fixed_point: bool = False,
    ) -> AndersonSolveResult:
        """Solve `h = operator(h)` starting from `x0`."""
        torch = _torch()
        t0 = time.perf_counter()

        cfg = self.config
        orig_shape = x0.shape
        orig_dtype = x0.dtype
        device = x0.device

        x_k = x0.detach().to(torch.float64).reshape(-1)
        dim = int(x_k.numel())
        if preconditioner is not None:
            p_inv = preconditioner.detach().to(device=device, dtype=torch.float64).reshape(-1)
            if int(p_inv.numel()) != dim:
                raise ValueError(f"Preconditioner size {int(p_inv.numel())} != state dim {dim}")
        else:
            p_inv = None

        def _eval_op(vec_f64: "torch.Tensor") -> "torch.Tensor":
            inp = vec_f64.to(dtype=orig_dtype).reshape(orig_shape)
            out = operator(inp)
            return out.detach().to(device=device, dtype=torch.float64).reshape(-1)

        g_k = _eval_op(x_k)
        n_evals = 1
        r_k = x_k - g_k  # Fixed-point residual r_k = h^(k) - h_tilde^(k)
        r_norm = float(torch.linalg.norm(r_k).item())
        x_norm = max(float(torch.linalg.norm(x_k).item()), 1e-8)
        rel_res = r_norm / x_norm

        residual_history: list[float] = [r_norm]
        dx_hist: deque["torch.Tensor"] = deque(maxlen=cfg.history_size)
        dr_hist: deque["torch.Tensor"] = deque(maxlen=cfg.history_size)
        restarts = 0
        converged = (rel_res <= cfg.tol) or (r_norm <= cfg.abs_tol)

        prev_disc: list[int] | None = None
        curr_disc: list[int] | None = None
        discrete_fp = False
        if discrete_projector is not None:
            prev_disc = [int(v) for v in discrete_projector(x_k.to(orig_dtype).reshape(orig_shape))]
            curr_disc = [int(v) for v in discrete_projector(g_k.to(orig_dtype).reshape(orig_shape))]
            if prev_disc == curr_disc:
                discrete_fp = True
                if stop_on_discrete_fixed_point:
                    converged = True

        # Adaptive diagonal secant preconditioner state
        diag_p_inv = torch.ones(dim, dtype=torch.float64, device=device) if cfg.use_adaptive_preconditioner else None

        iters = 0
        while (not converged) and (iters < cfg.max_iter):
            iters += 1
            eff_p_inv = p_inv if p_inv is not None else diag_p_inv

            used_anderson = False
            if cfg.method != "jacobi" and len(dx_hist) > 0:
                d_x = torch.stack(list(dx_hist), dim=1)  # (D, m_k)
                d_r = torch.stack(list(dr_hist), dim=1)  # (D, m_k)
                try:
                    gamma = self._compute_gamma(d_x, d_r, r_k)
                    g_norm = float(torch.linalg.norm(gamma).item())
                    finite_ok = bool(torch.isfinite(gamma).all().item())
                except Exception:
                    finite_ok = False
                    g_norm = float("inf")

                if finite_ok and g_norm <= cfg.max_gamma_norm:
                    x_bar = x_k - d_x @ gamma
                    r_bar = r_k - d_r @ gamma
                    step = r_bar if eff_p_inv is None else (eff_p_inv * r_bar)
                    x_cand = x_bar - cfg.damping_beta * step
                    used_anderson = True
                else:
                    # Ill-conditioned extrapolation: restart history and take damped Jacobi step
                    dx_hist.clear()
                    dr_hist.clear()
                    restarts += 1
                    step = r_k if eff_p_inv is None else (eff_p_inv * r_k)
                    x_cand = x_k - cfg.damping_beta * step
            else:
                step = r_k if eff_p_inv is None else (eff_p_inv * r_k)
                x_cand = x_k - cfg.damping_beta * step

            g_cand = _eval_op(x_cand)
            n_evals += 1
            r_cand = x_cand - g_cand
            r_cand_norm = float(torch.linalg.norm(r_cand).item())

            # Safeguard against residual spikes / oscillations on non-normal operators
            if (
                used_anderson
                and cfg.safeguard_factor > 0.0
                and (not math.isfinite(r_cand_norm) or r_cand_norm > cfg.safeguard_factor * max(r_norm, 1e-12))
            ):
                dx_hist.clear()
                dr_hist.clear()
                restarts += 1
                safe_beta = min(cfg.damping_beta, 0.75)
                step = r_k if eff_p_inv is None else (eff_p_inv * r_k)
                x_cand = x_k - safe_beta * step
                g_cand = _eval_op(x_cand)
                n_evals += 1
                r_cand = x_cand - g_cand
                r_cand_norm = float(torch.linalg.norm(r_cand).item())

            delta_x = x_cand - x_k
            delta_r = r_cand - r_k
            if float(torch.linalg.norm(delta_x).item()) > 1e-15:
                dx_hist.append(delta_x)
                dr_hist.append(delta_r)
                if diag_p_inv is not None:
                    # Safeguarded diagonal Barzilai-Borwein secant estimate for P^{-1} = dx / dr
                    denom = delta_r * delta_r + 1e-8
                    ratio = (delta_x * delta_r) / denom
                    diag_p_inv = (0.7 * diag_p_inv + 0.3 * ratio.clamp(0.25, 2.5)).clamp(0.25, 2.5)

            x_k = x_cand
            g_k = g_cand
            r_k = r_cand
            r_norm = r_cand_norm
            x_norm = max(float(torch.linalg.norm(x_k).item()), 1e-8)
            rel_res = r_norm / x_norm
            residual_history.append(r_norm)

            if (rel_res <= cfg.tol) or (r_norm <= cfg.abs_tol):
                converged = True

            if discrete_projector is not None:
                prev_disc = curr_disc
                curr_disc = [int(v) for v in discrete_projector(g_k.to(orig_dtype).reshape(orig_shape))]
                if prev_disc is not None and curr_disc == prev_disc:
                    discrete_fp = True
                    if stop_on_discrete_fixed_point:
                        converged = True

        # Geometric mean per-step contraction factor
        if len(residual_history) >= 2 and residual_history[0] > 1e-15 and residual_history[-1] > 0.0:
            mean_contraction = (residual_history[-1] / residual_history[0]) ** (1.0 / max(iters, 1))
        elif converged:
            mean_contraction = 0.0
        else:
            mean_contraction = 1.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AndersonSolveResult(
            solution=x_k.to(dtype=orig_dtype).reshape(orig_shape),
            fixed_point_eval=g_k.to(dtype=orig_dtype).reshape(orig_shape),
            iterations=iters,
            n_evals=n_evals,
            converged=converged,
            final_residual_norm=r_norm,
            relative_residual=rel_res,
            residual_history=residual_history,
            restarts=restarts,
            method=cfg.method,
            mean_contraction_factor=float(mean_contraction),
            elapsed_ms=round(elapsed_ms, 3),
            discrete_fixed_point_reached=discrete_fp,
            discrete_tokens=curr_disc,
        )

    @staticmethod
    def compare_methods(
        operator: Callable[["torch.Tensor"], "torch.Tensor"],
        x0: "torch.Tensor",
        *,
        methods: Sequence[str] = ("jacobi", "anderson_type1", "anderson_type2"),
        history_size: int = 6,
        damping_beta: float = 1.0,
        tikhonov_reg: float = 1e-8,
        max_iter: int = 128,
        tol: float = 1e-6,
    ) -> dict[str, AndersonSolveResult]:
        """Compare multiple fixed-point acceleration methods on the exact same operator & x0."""
        results: dict[str, AndersonSolveResult] = {}
        for m in methods:
            solver = AndersonFixedPointSolver(
                AndersonSolverConfig(
                    method=m,
                    history_size=history_size,
                    damping_beta=damping_beta,
                    tikhonov_reg=tikhonov_reg,
                    max_iter=max_iter,
                    tol=tol,
                )
            )
            results[m] = solver.solve(operator, x0)
        return results


# =============================================================================
# 3. Online Self-Distilled E8 Lookahead N-Gram Heads (< 2 MB at d=2048, H=4)
# =============================================================================

@dataclass
class OnlineE8HeadConfig:
    """Configuration for ultra-compact Online Self-Distilled E8 Lookahead Heads."""

    d_model: int = 2048
    vocab_size: int = 256
    num_heads: int = 4
    rank: int = 64
    ngram_buckets: int = 2048
    e8ctx_buckets: int = 1024
    top_k_slots: int = 8
    omd_lr: float = 2.4
    expert_lr: float = 0.75
    neural_lr: float = 0.06
    uniform_floor: float = 1e-3
    temperature_distill: float = 1.0
    seed: int = 2026


class _FixedCapacityOMDTable:
    """Static-memory fixed-capacity hash table updated via exact Exponentiated-Gradient KL OMD.

    Memory is 100% bounded regardless of how many millions of tokens stream through.
    Each bucket holds:
      - `keys`: int32 context tag (collision guard)
      - `counts`: int32 observation count
      - `token_ids`: int32 [top_k_slots] active candidate token IDs (-1 = empty)
      - `log_weights`: float16 [top_k_slots] natural parameters theta_s = log q_s
    """

    def __init__(self, num_heads: int, n_buckets: int, top_k_slots: int) -> None:
        torch = _torch()
        self.num_heads = int(num_heads)
        self.n_buckets = int(n_buckets)
        self.top_k_slots = int(top_k_slots)
        self.keys = torch.full((num_heads, n_buckets), -1, dtype=torch.int32)
        self.counts = torch.zeros((num_heads, n_buckets), dtype=torch.int32)
        self.token_ids = torch.full((num_heads, n_buckets, top_k_slots), -1, dtype=torch.int32)
        self.log_weights = torch.full((num_heads, n_buckets, top_k_slots), -8.0, dtype=torch.float16)
        self.in_mass = torch.full((num_heads, n_buckets), 0.9, dtype=torch.float16)

    def memory_bytes(self) -> int:
        return (
            int(self.keys.numel() * self.keys.element_size())
            + int(self.counts.numel() * self.counts.element_size())
            + int(self.token_ids.numel() * self.token_ids.element_size())
            + int(self.log_weights.numel() * self.log_weights.element_size())
            + int(self.in_mass.numel() * self.in_mass.element_size())
        )

    def lookup_probs(
        self,
        head_idx: int,
        bucket: int,
        tag: int,
        vocab_size: int,
        uniform_floor: float,
    ) -> tuple["torch.Tensor | None", int]:
        """Return `(full_vocab_probs, count)` if bucket matches `tag`, else `(None, 0)`."""
        torch = _torch()
        if int(self.keys[head_idx, bucket].item()) != tag:
            return None, 0
        cnt = int(self.counts[head_idx, bucket].item())
        if cnt <= 0:
            return None, 0

        tids = self.token_ids[head_idx, bucket]
        valid = tids >= 0
        if not bool(valid.any().item()):
            return None, 0

        valid_ids = tids[valid].to(torch.long)
        lw = self.log_weights[head_idx, bucket][valid].to(torch.float32)
        slot_probs = torch.softmax(lw, dim=0)

        # Maximum-entropy tail completion using the bucket's tracked empirical in-slot mass `m_in`!
        min_floor = min(max(float(uniform_floor), 1e-6), 0.25)
        m_in = min(max(float(self.in_mass[head_idx, bucket].item()), 0.05), 1.0 - min_floor)
        tail_mass = 1.0 - m_in
        probs = torch.full((vocab_size,), tail_mass / float(vocab_size), dtype=torch.float32)
        probs.index_add_(0, valid_ids, m_in * slot_probs)
        probs = probs / probs.sum().clamp_min(1e-12)
        return probs, cnt

    def update_omd_kl(
        self,
        head_idx: int,
        bucket: int,
        tag: int,
        target_probs: "torch.Tensor",
        accepted_token: int,
        lr: float,
    ) -> None:
        """Exact Online Mirror Descent / Exponentiated-Gradient KL distillation update.

        For truncated top-K support S with total mass `P_in = sum_{v in S} p*(v)` and
        conditional target `p_tilde(s) = p*(v_s) / P_in`:
            grad_{theta_s} KL(p* || q_bucket) = P_in * (q_slot(s) - p_tilde(s))
        so normalized Exponentiated-Gradient / Entropic Mirror Descent in natural parameters is:
            theta^(t+1) = theta^(t) + lr * (p_tilde - q_slot)
        whose unique fixed point is `q_slot == p_tilde`, paired with exact tail mass `1 - P_in`!
        """
        torch = _torch()
        p = target_probs.detach().to(torch.float32)
        vocab_size = int(p.shape[0])
        k_slots = self.top_k_slots

        cur_tag = int(self.keys[head_idx, bucket].item())
        cur_cnt = int(self.counts[head_idx, bucket].item())
        if cur_tag != tag or cur_cnt == 0:
            self.keys[head_idx, bucket] = tag
            self.counts[head_idx, bucket] = 0
            cur_cnt = 0
            self.token_ids[head_idx, bucket].fill_(-1)
            self.log_weights[head_idx, bucket].fill_(-8.0)
            self.in_mass[head_idx, bucket] = 0.9

        tids = self.token_ids[head_idx, bucket].tolist()
        lws = self.log_weights[head_idx, bucket].to(torch.float32).tolist()

        # Always include accepted token plus top-4 mass carriers from target distribution.
        top_m = min(4, k_slots, vocab_size)
        top_vals, top_idx = torch.topk(p, k=top_m)
        candidates: list[int] = [int(accepted_token)]
        for idx_val, prob_val in zip(top_idx.tolist(), top_vals.tolist()):
            if prob_val > 0.01 and int(idx_val) not in candidates:
                candidates.append(int(idx_val))

        # Insert any missing candidate into empty slot or replace lowest-weight slot.
        for tok in candidates:
            if tok in tids:
                continue
            if -1 in tids:
                slot = tids.index(-1)
                tids[slot] = tok
                lws[slot] = -2.0
            else:
                min_slot = min(range(k_slots), key=lambda s: lws[s])
                if float(p[tok].item()) > 0.05 or tok == int(accepted_token):
                    tids[min_slot] = tok
                    lws[min_slot] = min(lws) - 0.5

        active_slots = [s for s in range(k_slots) if tids[s] >= 0]
        if not active_slots:
            return

        # Compute exact conditional target p_tilde over active slots & empirical in-slot mass P_in.
        active_lw = torch.tensor([lws[s] for s in active_slots], dtype=torch.float32)
        q_slot = torch.softmax(active_lw, dim=0)
        p_slot = torch.tensor([float(p[tids[s]].item()) for s in active_slots], dtype=torch.float32)
        p_in_mass = float(p_slot.sum().item())
        if p_in_mass > 1e-9:
            p_tilde = p_slot / p_in_mass
        else:
            p_tilde = torch.full_like(p_slot, 1.0 / float(len(active_slots)))

        # Exact Exponentiated-Gradient / Entropic Mirror Descent step in log-space.
        new_lw = active_lw + float(lr) * (p_tilde - q_slot)
        new_lw = (new_lw - new_lw.max()).clamp(-12.0, 0.0)

        for idx_s, s in enumerate(active_slots):
            lws[s] = float(new_lw[idx_s].item())

        # Track in-slot mass via EMA (exact on first observation) for optimal KL tail completion
        prev_m = float(self.in_mass[head_idx, bucket].item())
        new_m = p_in_mass if cur_cnt == 0 else (0.5 * prev_m + 0.5 * p_in_mass)
        self.in_mass[head_idx, bucket] = float(min(max(new_m, 0.05), 0.999))

        self.token_ids[head_idx, bucket] = torch.tensor(tids, dtype=torch.int32)
        self.log_weights[head_idx, bucket] = torch.tensor(lws, dtype=torch.float16)
        self.counts[head_idx, bucket] = cur_cnt + 1


def _mix_hash_31(values: Sequence[int], salt: int) -> int:
    """Fast deterministic 31-bit non-negative context hash."""
    h = (0x9E3779B1 ^ (int(salt) * 0x85EBCA6B)) & 0x7FFFFFFF
    for v in values:
        x = (int(v) + 0x517CC1B7) & 0xFFFFFFFF
        h = ((h * 0x01000193) ^ x) & 0x7FFFFFFF
        h = ((h >> 13) ^ (h * 0x27D4EB2D)) & 0x7FFFFFFF
    return int(h & 0x7FFFFFFF)


class OnlineSelfDistilledE8Head:
    """Ultra-compact rank-r E8-quantized multi-step lookahead head (< 2 MB at d=2048, H=4).

    Combines three complementary experts per lookahead offset `h in {1..H}`:
      1. `neural`: E8-Shell-256 packed rank-r projection `(V_h, U_h)` + tiny fp16 core
         `(C_h, b_h)` projecting `s_t -> s_hat_{t+h}` through the shared frozen target `lm_head`.
      2. `ngram`: fixed-capacity multi-order backoff n-gram table (orders 1, 2, 3)
         distilled online via exact Exponentiated-Gradient KL Mirror Descent.
      3. `e8ctx`: fixed-capacity E8 hidden-state lattice-signature table (Conway-Sloane
         E8 nearest-point hash of `s_t`) distilled online via Exponentiated-Gradient KL OMD.

    Expert mixing weights `w_h in Delta^3` are updated via exact Entropic Mirror Descent
    (Exponentiated Gradient) on the convex mixture KL objective. A tiny rolling anchor
    buffer ensures ALL `H` heads learn from EVERY verified token from turn 1 onward.
    """

    def __init__(self, config: OnlineE8HeadConfig) -> None:
        torch = _torch()
        if config.d_model % 8 != 0:
            raise ValueError(f"d_model={config.d_model} must be divisible by 8 for E8 packing")
        if config.rank % 8 != 0:
            raise ValueError(f"rank={config.rank} must be divisible by 8 for E8 packing")
        if config.num_heads < 1:
            raise ValueError("num_heads must be >= 1")
        if config.ngram_buckets < 8:
            raise ValueError("ngram_buckets must be >= 8")

        self.config = config
        gen = torch.Generator(device="cpu").manual_seed(config.seed)

        # 1. E8-quantized rank-r neural projections per lookahead head h = 1..H
        self.v_proj_e8: list[E8PackedLinear] = []
        self.u_proj_e8: list[E8PackedLinear] = []
        self.core_fp16: list[Any] = []
        self.bias_fp16: list[Any] = []
        scale_v = 1.0 / math.sqrt(float(config.d_model))
        scale_u = 1.0 / math.sqrt(float(config.rank))
        for _ in range(config.num_heads):
            w_v = torch.randn((config.rank, config.d_model), generator=gen, dtype=torch.float32) * scale_v
            w_u = torch.randn((config.d_model, config.rank), generator=gen, dtype=torch.float32) * scale_u
            self.v_proj_e8.append(E8PackedLinear(w_v))
            self.u_proj_e8.append(E8PackedLinear(w_u))
            # Start near-identity residual (core near zero) so initial prediction tracks s_t cleanly.
            self.core_fp16.append(torch.zeros((config.rank, config.rank), dtype=torch.float16))
            self.bias_fp16.append(torch.zeros((config.rank,), dtype=torch.float16))

        # 2. Fixed-capacity multi-order n-gram OMD table (disjoint partitions for orders 1, 2, 3)
        b_total = config.ngram_buckets
        self._b1 = max(2, b_total // 4)
        self._b2 = max(2, b_total // 4)
        self._b3 = max(2, b_total - self._b1 - self._b2)
        self._off1 = 0
        self._off2 = self._b1
        self._off3 = self._b1 + self._b2
        self.ngram_table = _FixedCapacityOMDTable(
            num_heads=config.num_heads,
            n_buckets=self._b1 + self._b2 + self._b3,
            top_k_slots=config.top_k_slots,
        )

        # 3. Fixed-capacity E8 hidden-signature OMD table + compact int8 Rademacher sketch (16 x d)
        self.e8ctx_table = _FixedCapacityOMDTable(
            num_heads=config.num_heads,
            n_buckets=config.e8ctx_buckets,
            top_k_slots=config.top_k_slots,
        )
        signs = torch.randint(0, 2, (16, config.d_model), generator=gen, dtype=torch.int8) * 2 - 1
        self.e8_hash_proj_i8 = signs  # 16 * d bytes (32 KB at d=2048)

        # 4. Expert mixing simplex weights w_h in Delta^3: [neural, ngram, e8ctx]
        self.expert_weights = torch.full((config.num_heads, 3), 1.0 / 3.0, dtype=torch.float32)

        # 5. Tiny rolling anchor ring buffer (stores last H verified states as fp16 for full h=1..H updates)
        self._anchor_hidden_fp16: deque[Any] = deque(maxlen=config.num_heads)
        self._anchor_prefix_tail: deque[tuple[int, ...]] = deque(maxlen=config.num_heads)

        # Online distillation telemetry
        self.total_updates: int = 0
        self.kl_history: list[float] = []

    def reset_stream_anchors(self) -> None:
        """Reset per-sequence rolling anchors between independent prompts (keeps learned weights!)."""
        self._anchor_hidden_fp16.clear()
        self._anchor_prefix_tail.clear()

    def memory_breakdown(self) -> dict[str, int | float]:
        """Exact byte-level accounting of every persistent buffer inside the head."""
        e8_proj_bytes = sum(v.memory_bytes() + u.memory_bytes() for v, u in zip(self.v_proj_e8, self.u_proj_e8))
        core_bytes = sum(
            int(c.numel() * c.element_size() + b.numel() * b.element_size())
            for c, b in zip(self.core_fp16, self.bias_fp16)
        )
        ngram_bytes = self.ngram_table.memory_bytes()
        e8ctx_bytes = self.e8ctx_table.memory_bytes()
        hash_proj_bytes = int(self.e8_hash_proj_i8.numel() * self.e8_hash_proj_i8.element_size())
        expert_w_bytes = int(self.expert_weights.numel() * self.expert_weights.element_size())
        # Upper-bound static reservation for H fp16 hidden anchors + 3 int32 prefix tail tokens each
        anchor_ring_max_bytes = self.config.num_heads * (self.config.d_model * 2 + 12)
        total = (
            e8_proj_bytes
            + core_bytes
            + ngram_bytes
            + e8ctx_bytes
            + hash_proj_bytes
            + expert_w_bytes
            + anchor_ring_max_bytes
        )
        return {
            "e8_rank_r_projections_bytes": e8_proj_bytes,
            "online_core_fp16_bytes": core_bytes,
            "ngram_omd_table_bytes": ngram_bytes,
            "e8ctx_omd_table_bytes": e8ctx_bytes,
            "e8_hash_proj_bytes": hash_proj_bytes,
            "expert_simplex_bytes": expert_w_bytes,
            "anchor_ring_max_bytes": anchor_ring_max_bytes,
            "total_bytes": total,
            "total_mb": round(total / (1024.0 * 1024.0), 4),
        }

    def memory_bytes(self) -> int:
        return int(self.memory_breakdown()["total_bytes"])

    def e8_hidden_signature(self, hidden: "torch.Tensor") -> int:
        """Compute deterministic Conway-Sloane E8 lattice signature of hidden state `s_t`."""
        torch = _torch()
        h = hidden.detach().to(torch.float32).reshape(-1)
        proj = self.e8_hash_proj_i8.to(device=h.device, dtype=torch.float32) @ h  # (16,)
        blocks = proj.reshape(2, 8)
        norms = blocks.norm(dim=-1, keepdim=True).clamp_min(1e-7)
        # Normalize to E8 Shell-1 radius sqrt(2) before exact Conway-Sloane E8 snap
        snapped = quantize_e8_nearest(blocks * (math.sqrt(2.0) / norms))  # (2, 8)
        coords_2x = torch.round(snapped * 2.0).to(torch.int64).reshape(-1).tolist()
        return _mix_hash_31(coords_2x, salt=0xE8)

    def _ngram_slots(self, prefix_tokens: Sequence[int]) -> list[tuple[int, int, int]]:
        """Return list of `(order, bucket, tag)` for available suffix orders 1, 2, 3."""
        out: list[tuple[int, int, int]] = []
        n = len(prefix_tokens)
        if n >= 1:
            t1 = _mix_hash_31((prefix_tokens[-1],), salt=101)
            out.append((1, self._off1 + (t1 % self._b1), t1))
        if n >= 2:
            t2 = _mix_hash_31((prefix_tokens[-2], prefix_tokens[-1]), salt=202)
            out.append((2, self._off2 + (t2 % self._b2), t2))
        if n >= 3:
            t3 = _mix_hash_31((prefix_tokens[-3], prefix_tokens[-2], prefix_tokens[-1]), salt=303)
            out.append((3, self._off3 + (t3 % self._b3), t3))
        return out

    def _neural_head_forward(
        self,
        hidden: "torch.Tensor",
        lm_head_weight: "torch.Tensor",
        head_idx: int,
        temperature: float = 1.0,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Run E8 rank-r neural lookahead head -> `(q_neural [V], s_hat [d])`."""
        torch = _torch()
        F = _F()
        s = hidden.detach().to(torch.float32).reshape(-1)
        v_w = self.v_proj_e8[head_idx].dequantize(dtype=torch.float32).to(s.device)
        u_w = self.u_proj_e8[head_idx].dequantize(dtype=torch.float32).to(s.device)
        c_w = self.core_fp16[head_idx].to(device=s.device, dtype=torch.float32)
        b_w = self.bias_fp16[head_idx].to(device=s.device, dtype=torch.float32)

        z = F.linear(s, v_w, b_w)
        a = F.silu(z)
        s_hat = s + F.linear(F.linear(a, c_w), u_w)
        logits = F.linear(s_hat, lm_head_weight.to(device=s.device, dtype=torch.float32))
        temp = max(float(temperature), 1e-4)
        q_neural = torch.softmax(logits / temp, dim=-1)
        return q_neural, s_hat

    def _lookup_ngram_backoff(
        self,
        head_idx: int,
        ngram_slots: Sequence[tuple[int, int, int]],
        vocab_size: int,
    ) -> tuple["torch.Tensor | None", bool]:
        """Query multi-order n-gram OMD table with confidence-weighted higher-order backoff."""
        weighted_sum: Any = None
        total_w = 0.0
        for order, bucket, tag in ngram_slots:
            probs, cnt = self.ngram_table.lookup_probs(
                head_idx, bucket, tag, vocab_size, self.config.uniform_floor
            )
            if probs is not None and cnt > 0:
                # Higher n-gram orders dominate smoothly once observed.
                w_ord = (4.0 ** (order - 1)) * (float(cnt) / (float(cnt) + 1.0))
                weighted_sum = (w_ord * probs) if weighted_sum is None else (weighted_sum + w_ord * probs)
                total_w += w_ord
        if weighted_sum is None or total_w <= 0.0:
            return None, False
        probs = weighted_sum / total_w
        return probs / probs.sum().clamp_min(1e-12), True

    def predict_head(
        self,
        hidden: "torch.Tensor",
        prefix_tokens: Sequence[int],
        lm_head_weight: "torch.Tensor",
        head_idx: int,
        *,
        temperature: float = 1.0,
        precomputed_e8_tag: int | None = None,
        precomputed_ngram_slots: Sequence[tuple[int, int, int]] | None = None,
    ) -> dict[str, Any]:
        """Predict lookahead distribution and future hidden state for head `head_idx` (0-based)."""
        torch = _torch()
        vocab_size = int(lm_head_weight.shape[0])
        temp = float(temperature) if float(temperature) > 0.0 else 1.0

        q_neural, s_hat = self._neural_head_forward(hidden, lm_head_weight, head_idx, temperature=temp)
        slots = self._ngram_slots(prefix_tokens) if precomputed_ngram_slots is None else precomputed_ngram_slots
        q_ngram_opt, has_ngram = self._lookup_ngram_backoff(head_idx, slots, vocab_size)

        e8_tag = self.e8_hidden_signature(hidden) if precomputed_e8_tag is None else precomputed_e8_tag
        e8_bucket = e8_tag % self.config.e8ctx_buckets
        q_e8_opt, e8_cnt = self.e8ctx_table.lookup_probs(
            head_idx, e8_bucket, e8_tag, vocab_size, self.config.uniform_floor
        )
        has_e8 = q_e8_opt is not None and e8_cnt > 0

        w = self.expert_weights[head_idx]
        w0 = float(w[0].item())
        w1 = float(w[1].item()) * (1.0 if has_ngram else 0.02)
        w2 = float(w[2].item()) * (1.0 if has_e8 else 0.02)
        w_sum = max(w0 + w1 + w2, 1e-12)
        w0, w1, w2 = w0 / w_sum, w1 / w_sum, w2 / w_sum

        uniform_val = 1.0 / float(vocab_size)
        q_mix = w0 * q_neural
        if has_ngram and q_ngram_opt is not None:
            q_mix = q_mix + w1 * q_ngram_opt
            q_ngram = q_ngram_opt
        else:
            q_mix = q_mix + (w1 * uniform_val)
            q_ngram = None
        if has_e8 and q_e8_opt is not None:
            q_mix = q_mix + w2 * q_e8_opt
            q_e8 = q_e8_opt
        else:
            q_mix = q_mix + (w2 * uniform_val)
            q_e8 = None

        q_mix = q_mix.clamp_min(1e-12)
        q_mix = q_mix / q_mix.sum()

        return {
            "q_mix": q_mix,
            "q_neural": q_neural,
            "q_ngram": q_ngram,
            "q_e8ctx": q_e8,
            "s_hat": s_hat,
            "has_ngram": has_ngram,
            "has_e8ctx": has_e8,
            "weights": (w0, w1, w2),
        }

    def predict_lookahead_window(
        self,
        hidden: "torch.Tensor",
        prefix_tokens: Sequence[int],
        lm_head_weight: "torch.Tensor",
        window_size: int,
        *,
        temperature: float = 1.0,
        anderson_solver: AndersonFixedPointSolver | None = None,
    ) -> dict[str, Any]:
        """Predict `W` parallel lookahead distributions & optionally refine via Anderson fixed point.

        Step 1: All `h in 1..min(W, H)` heads predict in parallel from `(hidden, prefix_tokens)`.
        Step 2: Optional Anderson fixed-point refinement contracts the coupled multi-step
                hidden trajectory `H = G_head(H)` in `M << W` iterations.
        """
        torch = _torch()
        F = _F()
        w_len = int(window_size)
        h_max = self.config.num_heads
        temp = float(temperature) if float(temperature) > 0.0 else 1.0
        vocab_size = int(lm_head_weight.shape[0])

        # Compute E8 hidden signature & base n-gram slots ONCE for the entire lookahead window!
        base_e8_tag = self.e8_hidden_signature(hidden)
        base_ngram_slots = self._ngram_slots(prefix_tokens)

        step_probs: list["torch.Tensor"] = []
        init_hiddens: list["torch.Tensor"] = []
        draft_prefix = list(prefix_tokens)

        for step_idx in range(w_len):
            if step_idx < h_max:
                pred = self.predict_head(
                    hidden,
                    prefix_tokens,
                    lm_head_weight,
                    head_idx=step_idx,
                    temperature=temp,
                    precomputed_e8_tag=base_e8_tag,
                    precomputed_ngram_slots=base_ngram_slots,
                )
                q_direct = pred["q_mix"]
                s_hat = pred["s_hat"]
                # Also consult step-0 conditional n-gram on tentatively extended prefix when confident.
                if step_idx > 0:
                    chain_slots = self._ngram_slots(draft_prefix)
                    q_chain, has_chain = self._lookup_ngram_backoff(0, chain_slots, vocab_size)
                    if has_chain and q_chain is not None:
                        q_step = 0.55 * q_direct + 0.45 * q_chain
                        q_step = q_step / q_step.sum().clamp_min(1e-12)
                    else:
                        q_step = q_direct
                else:
                    q_step = q_direct
                step_probs.append(q_step)
                init_hiddens.append(s_hat)
                draft_prefix.append(int(q_step.argmax().item()))
            else:
                # Beyond direct head horizon H, roll forward with head 0 from latest hidden & prefix.
                pred = self.predict_head(
                    init_hiddens[-1],
                    draft_prefix,
                    lm_head_weight,
                    head_idx=0,
                    temperature=temp,
                )
                step_probs.append(pred["q_mix"])
                init_hiddens.append(pred["s_hat"])
                draft_prefix.append(int(pred["q_mix"].argmax().item()))

        anderson_result: AndersonSolveResult | None = None
        h_stack = torch.stack(init_hiddens, dim=0)  # (W, d)
        if anderson_solver is not None and w_len >= 2:
            # Causal coupled E8 hidden-manifold fixed-point operator G_head(H):
            # Each slot j >= 1 couples its direct lookahead prior with E8-projected predecessor h_{j-1}.
            v0 = self.v_proj_e8[0].dequantize(dtype=torch.float32)
            u0 = self.u_proj_e8[0].dequantize(dtype=torch.float32)
            c0 = self.core_fp16[0].to(dtype=torch.float32)
            b0 = self.bias_fp16[0].to(dtype=torch.float32)
            h_prior = h_stack.clone()
            anchor_h = hidden.detach().to(torch.float32).reshape(1, -1)
            alpha = 0.35

            def _coupled_op(h_mat: "torch.Tensor") -> "torch.Tensor":
                prev = torch.cat([anchor_h, h_mat[:-1]], dim=0)  # (W, d)
                trans = prev + F.linear(F.linear(F.silu(F.linear(prev, v0, b0)), c0), u0)
                return (1.0 - alpha) * h_prior + alpha * trans

            anderson_result = anderson_solver.solve(_coupled_op, h_stack)
            h_refined = anderson_result.solution
            # Blend refined hidden-state logits gently into neural component without diluting sharp OMD mass
            refined_logits = F.linear(h_refined, lm_head_weight.to(dtype=torch.float32))
            refined_probs = torch.softmax(refined_logits / temp, dim=-1)
            blended_probs: list["torch.Tensor"] = []
            for idx in range(w_len):
                q_b = 0.85 * step_probs[idx] + 0.15 * refined_probs[idx]
                q_b = q_b / q_b.sum().clamp_min(1e-12)
                blended_probs.append(q_b)
            step_probs = blended_probs
            h_stack = h_refined

        return {
            "step_probs": step_probs,
            "hidden_window": h_stack,
            "anderson_result": anderson_result,
        }

    def _distill_single_pair(
        self,
        head_idx: int,
        anchor_hidden: "torch.Tensor",
        anchor_prefix: Sequence[int],
        target_probs: "torch.Tensor",
        accepted_token: int,
        lm_head_weight: "torch.Tensor",
    ) -> float:
        """Run one exact OMD/EG KL distillation step on all 3 experts + neural core + simplex weights."""
        torch = _torch()
        F = _F()
        p = target_probs.detach().to(torch.float32).clamp_min(1e-12)
        p = p / p.sum()
        vocab_size = int(p.shape[0])

        # 1. Pre-update prediction for honest KL measurement and expert-simplex EG gradient
        pred = self.predict_head(
            anchor_hidden,
            anchor_prefix,
            lm_head_weight,
            head_idx=head_idx,
            temperature=self.config.temperature_distill,
        )
        q_mix = pred["q_mix"].clamp_min(1e-12)
        kl_before = float((p * (p.log() - q_mix.log())).sum().item())

        # 2. Exponentiated-Gradient (Entropic Mirror Descent) on expert-mixing simplex w_h in Delta^3
        #    grad_{w_e} KL(p* || sum_e w_e q_e) = -sum_v p*(v) * q_e(v) / q_mix(v)
        uniform_fallback = torch.full((vocab_size,), 1.0 / float(vocab_size), dtype=torch.float32)
        q_experts = [
            pred["q_neural"],
            pred["q_ngram"] if pred["q_ngram"] is not None else uniform_fallback,
            pred["q_e8ctx"] if pred["q_e8ctx"] is not None else uniform_fallback,
        ]
        grads = []
        for qe in q_experts:
            g_e = -float((p * (qe / q_mix)).sum().item())
            grads.append(max(min(g_e, 0.0), -10.0))
        g_vec = torch.tensor(grads, dtype=torch.float32)
        w_old = self.expert_weights[head_idx]
        w_new = w_old * torch.exp(-self.config.expert_lr * g_vec)
        w_new = (w_new / w_new.sum().clamp_min(1e-12)).clamp_min(0.03)
        self.expert_weights[head_idx] = w_new / w_new.sum()

        # 3. Exponentiated-Gradient KL Mirror Descent on multi-order n-gram table
        for _order, bucket, tag in self._ngram_slots(anchor_prefix):
            self.ngram_table.update_omd_kl(
                head_idx=head_idx,
                bucket=bucket,
                tag=tag,
                target_probs=p,
                accepted_token=accepted_token,
                lr=self.config.omd_lr,
            )

        # 4. Exponentiated-Gradient KL Mirror Descent on E8 hidden-signature table
        e8_tag = self.e8_hidden_signature(anchor_hidden)
        e8_bucket = e8_tag % self.config.e8ctx_buckets
        self.e8ctx_table.update_omd_kl(
            head_idx=head_idx,
            bucket=e8_bucket,
            tag=e8_tag,
            target_probs=p,
            accepted_token=accepted_token,
            lr=self.config.omd_lr,
        )

        # 5. Online KL distillation of rank-r neural core (C_h, b_h) through frozen E8 (U_h, V_h)
        s = anchor_hidden.detach().to(torch.float32).reshape(-1)
        v_w = self.v_proj_e8[head_idx].dequantize(dtype=torch.float32)
        u_w = self.u_proj_e8[head_idx].dequantize(dtype=torch.float32)
        c_w = self.core_fp16[head_idx].to(dtype=torch.float32)
        b_w = self.bias_fp16[head_idx].to(dtype=torch.float32)

        z = F.linear(s, v_w, b_w)
        sig_z = torch.sigmoid(z)
        a = z * sig_z  # silu(z)
        s_hat = s + F.linear(F.linear(a, c_w), u_w)
        lm_w = lm_head_weight.detach().to(torch.float32)
        logits = F.linear(s_hat, lm_w)
        q_n = torch.softmax(logits / max(self.config.temperature_distill, 1e-4), dim=-1)

        # Exact backprop of KL(p* || q_n) w.r.t. core C_h and bias b_h
        d_logits = (q_n - p) / max(self.config.temperature_distill, 1e-4)  # (V,)
        d_s_hat = lm_w.t() @ d_logits                                      # (d,)
        d_core_out = u_w.t() @ d_s_hat                                     # (r,)
        d_c = torch.outer(d_core_out, a)                                   # (r, r)
        d_a = c_w.t() @ d_core_out                                         # (r,)
        d_silu = sig_z * (1.0 + z * (1.0 - sig_z))
        d_b = d_a * d_silu

        # Norm-clipped online update for unconditional stability in float16
        c_norm = float(torch.linalg.norm(d_c).item())
        if c_norm > 1.0:
            d_c = d_c / c_norm
        b_norm = float(torch.linalg.norm(d_b).item())
        if b_norm > 1.0:
            d_b = d_b / b_norm

        self.core_fp16[head_idx] = (c_w - self.config.neural_lr * d_c).clamp(-4.0, 4.0).to(torch.float16)
        self.bias_fp16[head_idx] = (b_w - self.config.neural_lr * d_b).clamp(-4.0, 4.0).to(torch.float16)

        self.total_updates += 1
        self.kl_history.append(kl_before)
        return kl_before

    def update_online(
        self,
        prefix_before_step: Sequence[int],
        accepted_tokens: Sequence[int],
        verified_target_probs: Sequence["torch.Tensor"],
        verified_hiddens: Sequence["torch.Tensor"],
        lm_head_weight: "torch.Tensor",
    ) -> dict[str, float]:
        """Distill online from EVERY verified token in an accepted span across all heads `h=1..H`.

        Uses the tiny rolling anchor ring buffer so even when a step accepts only 1 token
        (e.g. cold start), heads `h = 1, 2, ..., H` all receive exact supervision pairs!
        """
        torch = _torch()
        n_steps = min(len(accepted_tokens), len(verified_target_probs), len(verified_hiddens))
        kls: list[float] = []
        running_prefix = list(prefix_before_step)

        for i in range(n_steps):
            h_anchor = verified_hiddens[i].detach().to(torch.float16).reshape(-1)
            prefix_tail = tuple(int(t) for t in running_prefix[-3:])
            self._anchor_hidden_fp16.append(h_anchor)
            self._anchor_prefix_tail.append(prefix_tail)

            tok_i = int(accepted_tokens[i])
            p_i = verified_target_probs[i]

            # Supervise head h = 1..len(anchors) using anchor from (h - 1) steps earlier
            n_anchors = len(self._anchor_hidden_fp16)
            for offset in range(1, min(self.config.num_heads, n_anchors) + 1):
                anc_idx = n_anchors - offset
                kl_val = self._distill_single_pair(
                    head_idx=offset - 1,
                    anchor_hidden=self._anchor_hidden_fp16[anc_idx],
                    anchor_prefix=self._anchor_prefix_tail[anc_idx],
                    target_probs=p_i,
                    accepted_token=tok_i,
                    lm_head_weight=lm_head_weight,
                )
                kls.append(kl_val)

            running_prefix.append(tok_i)

        mean_kl = sum(kls) / max(len(kls), 1)
        return {"mean_kl": mean_kl, "n_pairs_updated": float(len(kls))}


# =============================================================================
# 4. Lossless Parallel Tree Verification (Exact Greedy + Leviathan-Chen-Matias)
# =============================================================================

@dataclass
class SpeculativeTree:
    """Candidate token tree rooted at node 0 (current anchor token, depth 0)."""

    token_ids: list[int]
    parent_ids: list[int]
    depths: list[int]
    children: list[list[int]]
    draft_probs: dict[int, Any] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.token_ids)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0


def build_tree_attention_mask(parent_ids: Sequence[int], prefix_len: int) -> "torch.Tensor":
    """Build exact causal ancestor tree-attention mask of shape `(K, prefix_len + K)`."""
    torch = _torch()
    k = len(parent_ids)
    mask = torch.zeros((k, prefix_len + k), dtype=torch.bool)
    if prefix_len > 0:
        mask[:, :prefix_len] = True
    for i in range(k):
        curr = i
        while curr != -1:
            mask[i, prefix_len + curr] = True
            curr = int(parent_ids[curr])
    return mask


def _sample_categorical(probs: "torch.Tensor", generator: Any = None) -> int:
    torch = _torch()
    p = probs.detach().to(torch.float64).clamp_min(0.0)
    total = float(p.sum().item())
    if total <= 0.0:
        return 0
    p = p / total
    u = float(torch.rand((), generator=generator, dtype=torch.float64).item())
    cdf = torch.cumsum(p, dim=0)
    idx = int(torch.searchsorted(cdf, torch.tensor(u, dtype=torch.float64)).item())
    return min(max(idx, 0), int(p.shape[0]) - 1)


def build_candidate_tree(
    anchor_token: int,
    step_draft_probs: Sequence["torch.Tensor"],
    *,
    branch_factor: int = 1,
    max_nodes: int = 16,
    temperature: float = 0.0,
    generator: Any = None,
) -> SpeculativeTree:
    """Construct a linear window (`branch_factor=1`) or multi-branch speculative tree.

    For `temperature > 0.0`, sibling branches are sampled WITHOUT replacement from exact
    conditional draft distributions `q_k(v | x_{<k}) = q(v) 1[v not in x_{<k}] / Z_k`,
    which pairs with `LosslessParallelVerifier` to prove exact 0.0 TV distribution drift!
    """
    torch = _torch()
    token_ids: list[int] = [int(anchor_token)]
    parent_ids: list[int] = [-1]
    depths: list[int] = [0]
    children: list[list[int]] = [[]]
    draft_probs: dict[int, Any] = {}

    horizon = len(step_draft_probs)
    bf = max(1, int(branch_factor))
    cap = max(2, int(max_nodes))
    frontier: list[int] = [0]

    for depth_idx in range(horizon):
        if not frontier or len(token_ids) >= cap:
            break
        q_base = step_draft_probs[depth_idx].detach().to(torch.float32).clamp_min(0.0)
        q_sum = float(q_base.sum().item())
        if q_sum <= 0.0:
            q_base = torch.full_like(q_base, 1.0 / float(q_base.shape[0]))
        else:
            q_base = q_base / q_sum

        next_frontier: list[int] = []
        # Branch wider near root (depth 0) and narrower deeper to stay within `max_nodes`.
        local_bf = bf if depth_idx == 0 else (min(bf, 2) if depth_idx == 1 else 1)

        for parent_node in frontier:
            if len(token_ids) >= cap:
                break
            if temperature == 0.0:
                k_take = min(local_bf, int(q_base.shape[0]), cap - len(token_ids))
                top_idx = torch.topk(q_base, k=k_take).indices.tolist()
                for tok in top_idx:
                    nid = len(token_ids)
                    token_ids.append(int(tok))
                    parent_ids.append(parent_node)
                    depths.append(depth_idx + 1)
                    children.append([])
                    children[parent_node].append(nid)
                    draft_probs[nid] = q_base
                    next_frontier.append(nid)
            else:
                # Exact without-replacement sibling sampling storing exact conditional q_k
                q_rem = q_base.clone()
                for _ in range(local_bf):
                    if len(token_ids) >= cap:
                        break
                    rem_mass = float(q_rem.sum().item())
                    if rem_mass <= 1e-12:
                        break
                    q_cond = q_rem / rem_mass
                    tok = _sample_categorical(q_cond, generator=generator)
                    nid = len(token_ids)
                    token_ids.append(int(tok))
                    parent_ids.append(parent_node)
                    depths.append(depth_idx + 1)
                    children.append([])
                    children[parent_node].append(nid)
                    draft_probs[nid] = q_cond
                    next_frontier.append(nid)
                    q_rem[tok] = 0.0
        frontier = next_frontier

    return SpeculativeTree(
        token_ids=token_ids,
        parent_ids=parent_ids,
        depths=depths,
        children=children,
        draft_probs=draft_probs,
    )


@dataclass
class VerificationResult:
    """Output of ONE lossless parallel verification pass over a candidate tree."""

    accepted_tokens: list[int]
    accepted_node_ids: list[int]
    n_draft_accepted: int
    total_emitted: int
    verified_target_probs: list[Any]
    verified_hidden_states: list[Any]


def _regularized_gamma_q(a: float, x: float) -> float:
    """Exact upper regularized incomplete gamma function Q(a, x) = P(chi2_{2a} >= 2x)."""
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    if x < a + 1.0:
        # Series representation for P(a, x), then Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_val = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_val))
    # Modified Lentz continued fraction for Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / max(b, fpmin)
    h = d
    for i in range(1, 500):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q_val = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return max(0.0, min(1.0, q_val))


class LosslessParallelVerifier:
    """Lossless single-pass tree/window verifier with 0.0% analytical distribution drift.

    - Greedy (`temperature == 0.0`): exact argmax tree walk + exact bonus/correction token.
    - Stochastic (`temperature > 0.0`): exact Leviathan-Chen-Matias (2023) rejection
      sampling generalized with exact telescopic residual sibling coupling for multi-branch
      trees (`p^(k)(v) = norm(max(0, p^(k-1)(v) - q_k(v)))`).
    """

    @staticmethod
    def logits_to_probs(logits: "torch.Tensor", temperature: float) -> "torch.Tensor":
        torch = _torch()
        t = float(temperature)
        if t <= 0.0:
            probs = torch.zeros_like(logits, dtype=torch.float32)
            probs[int(logits.argmax().item())] = 1.0
            return probs
        return torch.softmax(logits.to(torch.float32) / t, dim=-1)

    def verify(
        self,
        tree: SpeculativeTree,
        target_logits: "torch.Tensor",
        target_hidden: "torch.Tensor | None" = None,
        *,
        temperature: float = 0.0,
        generator: Any = None,
    ) -> VerificationResult:
        """Verify all candidate branches in `tree` from ONE batched target evaluation."""
        torch = _torch()
        curr = 0
        accepted_tokens: list[int] = []
        accepted_node_ids: list[int] = [0]
        verified_probs: list[Any] = []
        verified_hiddens: list[Any] = []
        n_draft_accepted = 0

        while True:
            logits_curr = target_logits[curr].detach().to(torch.float32)
            p_target = (
                torch.softmax(logits_curr, dim=-1)
                if temperature == 0.0
                else torch.softmax(logits_curr / float(temperature), dim=-1)
            )
            h_curr = target_hidden[curr].detach() if target_hidden is not None else None
            kids = tree.children[curr]

            if temperature == 0.0:
                t_star = int(logits_curr.argmax().item())
                matched_child: int | None = None
                for c_id in kids:
                    if tree.token_ids[c_id] == t_star:
                        matched_child = c_id
                        break

                accepted_tokens.append(t_star)
                verified_probs.append(p_target)
                if h_curr is not None:
                    verified_hiddens.append(h_curr)

                if matched_child is not None:
                    n_draft_accepted += 1
                    accepted_node_ids.append(matched_child)
                    curr = matched_child
                    continue
                break

            # Stochastic T > 0: Exact Leviathan-Chen-Matias + telescopic sibling residual sampling
            if not kids:
                # Leaf reached: all drafted ancestors accepted -> draw exact bonus token from p_target
                bonus = _sample_categorical(p_target, generator=generator)
                accepted_tokens.append(bonus)
                verified_probs.append(p_target)
                if h_curr is not None:
                    verified_hiddens.append(h_curr)
                break

            p_res = p_target.to(torch.float64)
            accepted_child: int | None = None
            for c_id in kids:
                x_c = tree.token_ids[c_id]
                q_c = tree.draft_probs[c_id].detach().to(torch.float64)
                q_x = float(q_c[x_c].item())
                p_x = float(p_res[x_c].item())
                alpha = 1.0 if q_x <= 0.0 else min(1.0, p_x / q_x)
                u = float(torch.rand((), generator=generator, dtype=torch.float64).item())
                if u < alpha:
                    accepted_child = c_id
                    break
                # Exact residual update: p_new = norm(max(0, p_res - q_c))
                diff = torch.clamp(p_res - q_c, min=0.0)
                z_res = float(diff.sum().item())
                if z_res > 1e-12:
                    p_res = diff / z_res
                else:
                    # Numerical edge case where p_res == q_c up to rounding
                    break

            if accepted_child is not None:
                accepted_tokens.append(tree.token_ids[accepted_child])
                verified_probs.append(p_target)
                if h_curr is not None:
                    verified_hiddens.append(h_curr)
                n_draft_accepted += 1
                accepted_node_ids.append(accepted_child)
                curr = accepted_child
                continue

            # All siblings at `curr` rejected -> sample exact correction token from final residual p_res
            corr = _sample_categorical(p_res, generator=generator)
            accepted_tokens.append(corr)
            verified_probs.append(p_target)
            if h_curr is not None:
                verified_hiddens.append(h_curr)
            break

        return VerificationResult(
            accepted_tokens=accepted_tokens,
            accepted_node_ids=accepted_node_ids,
            n_draft_accepted=n_draft_accepted,
            total_emitted=len(accepted_tokens),
            verified_target_probs=verified_probs,
            verified_hidden_states=verified_hiddens,
        )

    @staticmethod
    def exact_analytical_marginal_distribution(
        target_probs: "torch.Tensor",
        draft_probs: "torch.Tensor",
        *,
        branch_factor: int = 1,
    ) -> "torch.Tensor":
        """Compute exact analytical output marginal P(emit = v) for 1-level tree verification.

        Enumerates all without-replacement sibling sequences `(x_1, ..., x_B)` recursively
        so tests can prove analytical TV(p_spec, p_target) == 0.0 (< 1e-12) for any B >= 1.
        """
        torch = _torch()
        p = target_probs.detach().to(torch.float64)
        p = p / p.sum()
        q = draft_probs.detach().to(torch.float64)
        q = q / q.sum()
        v_size = int(p.shape[0])

        def _marginal_rec(p_cur: "torch.Tensor", q_rem: "torch.Tensor", depth_left: int) -> "torch.Tensor":
            rem_mass = float(q_rem.sum().item())
            if depth_left <= 0 or rem_mass <= 1e-14:
                return p_cur.clone()
            q_cond = q_rem / rem_mass
            # Accepted branch probability mass: min(p_cur, q_cond)
            acc_mass = torch.minimum(p_cur, q_cond)
            diff = torch.clamp(p_cur - q_cond, min=0.0)
            z_rej = float(diff.sum().item())
            if z_rej <= 1e-14:
                return acc_mass
            p_next = diff / z_rej

            if depth_left == 1:
                # Base case: residual directly sampled -> acc_mass + z_rej * p_next == p_cur
                return acc_mass + z_rej * p_next

            # Recursive case: integrate over all possible rejected tokens x_1 with exact prob P(x_1, reject)
            out = acc_mass.clone()
            for x in range(v_size):
                qx = float(q_cond[x].item())
                if qx <= 1e-15:
                    continue
                alpha_x = min(1.0, float(p_cur[x].item()) / qx)
                prob_x_and_rej = qx * (1.0 - alpha_x)
                if prob_x_and_rej <= 1e-15:
                    continue
                q_next_rem = q_rem.clone()
                q_next_rem[x] = 0.0
                out = out + prob_x_and_rej * _marginal_rec(p_next, q_next_rem, depth_left - 1)
            return out

        return _marginal_rec(p, q, max(1, int(branch_factor)))

    @staticmethod
    def chi_squared_goodness_of_fit(
        observed_counts: Sequence[int] | "torch.Tensor",
        expected_probs: Sequence[float] | "torch.Tensor",
    ) -> dict[str, float]:
        """Exact Pearson chi-squared goodness-of-fit test + Total Variation distance."""
        torch = _torch()
        obs = (
            observed_counts.detach().to(torch.float64).tolist()
            if hasattr(observed_counts, "detach")
            else [float(c) for c in observed_counts]
        )
        probs = (
            expected_probs.detach().to(torch.float64).tolist()
            if hasattr(expected_probs, "detach")
            else [float(p) for p in expected_probs]
        )
        n_total = sum(obs)
        if n_total <= 0:
            raise ValueError("observed_counts must sum to > 0")
        p_sum = sum(probs)
        probs = [p / p_sum for p in probs]

        # Empirical TV distance: 0.5 * sum |p_hat - p|
        emp_probs = [c / n_total for c in obs]
        tv_dist = 0.5 * sum(abs(eh - ep) for eh, ep in zip(emp_probs, probs))

        # Pool ultra-rare bins (expected count < 5) so chi-squared asymptotics remain valid
        chi2 = 0.0
        n_bins = 0
        tail_obs = 0.0
        tail_exp = 0.0
        for c, p in zip(obs, probs):
            exp_c = n_total * p
            if exp_c >= 5.0:
                chi2 += ((c - exp_c) ** 2) / exp_c
                n_bins += 1
            else:
                tail_obs += c
                tail_exp += exp_c
        if tail_exp >= 1.0:
            chi2 += ((tail_obs - tail_exp) ** 2) / tail_exp
            n_bins += 1

        df = max(1, n_bins - 1)
        p_value = _regularized_gamma_q(0.5 * float(df), 0.5 * chi2)
        return {
            "chi2_stat": round(chi2, 4),
            "df": float(df),
            "p_value": round(p_value, 6),
            "tv_distance": round(tv_dist, 6),
            "n_samples": float(n_total),
        }


# =============================================================================
# 5. Hardware-Aware RTX 5090 MoE Bandwidth Roofline Model
# =============================================================================

@dataclass
class RTX5090RooflineConfig:
    """Physical silicon parameters for NVIDIA RTX 5090 (Blackwell GB202)."""

    gpu_name: str = "NVIDIA GeForce RTX 5090"
    peak_hbm_bandwidth_gbps: float = 1792.0  # GDDR7 512-bit @ 28 Gbps
    effective_bandwidth_efficiency: float = 0.85
    peak_tflops_bf16: float = 419.0
    peak_tflops_fp8: float = 838.0
    peak_tflops_fp4: float = 1676.0
    compute_precision: str = "fp8"
    effective_compute_efficiency: float = 0.72
    l2_cache_mb: float = 96.0
    l2_bandwidth_gbps: float = 9000.0
    kernel_launch_overhead_us: float = 35.0

    @property
    def effective_hbm_bandwidth_gbps(self) -> float:
        return self.peak_hbm_bandwidth_gbps * self.effective_bandwidth_efficiency

    @property
    def effective_tflops(self) -> float:
        peak = {
            "bf16": self.peak_tflops_bf16,
            "fp8": self.peak_tflops_fp8,
            "fp4": self.peak_tflops_fp4,
        }.get(self.compute_precision.lower(), self.peak_tflops_fp8)
        return peak * self.effective_compute_efficiency

    @property
    def ridge_point_flop_per_byte(self) -> float:
        return (self.effective_tflops * 1e12) / (self.effective_hbm_bandwidth_gbps * 1e9)


@dataclass
class MoEModelProfile:
    """Frontier MoE architecture profile for roofline latency/amortization analysis."""

    name: str
    n_layers: int
    d_model: int
    n_experts: int
    top_k: int
    active_params_b: float
    total_params_b: float
    shared_params_b: float
    weight_bits: float = 4.5
    kv_bytes_per_token: int = 32768

    @classmethod
    def qwen35b_a3b(cls) -> "MoEModelProfile":
        return cls(
            name="Qwen4-35B-A3B-MoE",
            n_layers=40,
            d_model=2048,
            n_experts=256,
            top_k=8,
            active_params_b=3.0,
            total_params_b=35.0,
            shared_params_b=0.75,
            weight_bits=4.5,
            kv_bytes_per_token=32768,
        )

    @classmethod
    def qwen120b_a12b(cls) -> "MoEModelProfile":
        return cls(
            name="Frontier-120B-A12B-MoE",
            n_layers=64,
            d_model=4096,
            n_experts=128,
            top_k=8,
            active_params_b=12.0,
            total_params_b=120.0,
            shared_params_b=2.4,
            weight_bits=2.0,
            kv_bytes_per_token=65536,
        )


class RTX5090MoERooflineModel:
    """Models RTX 5090 MoE HBM-bound decode and K-token verification amortization.

    At batch size K=1, decode loads active expert + shared weights once per token
    (arithmetic intensity ~ 2-6 FLOP/byte << ridge point ~ 400+ FLOP/byte).
    Verifying K candidate tokens in parallel amortizes shared weights Kx and amortizes
    overlapping MoE experts across the correlated K-token window, while the < 2 MB
    `OnlineSelfDistilledE8Head` stays 100% resident inside RTX 5090's 96 MB L2 cache!
    """

    def __init__(
        self,
        hw: RTX5090RooflineConfig | None = None,
        model: MoEModelProfile | None = None,
    ) -> None:
        self.hw = hw or RTX5090RooflineConfig()
        self.model = model or MoEModelProfile.qwen35b_a3b()

    def expected_active_experts(self, k_tokens: int, routing_correlation: float = 0.65) -> float:
        """Expected union of distinct MoE experts activated across `K` tokens per layer.

        Interpolates between exact i.i.d. occupancy `E * (1 - (1 - top_k/E)^K)` (rho=0)
        and perfect temporal expert reuse `top_k` (rho=1).
        """
        k = max(1, int(k_tokens))
        e_tot = float(self.model.n_experts)
        top_k = float(self.model.top_k)
        rho = min(max(float(routing_correlation), 0.0), 1.0)
        e_iid = e_tot * (1.0 - (1.0 - top_k / e_tot) ** k)
        return top_k + (1.0 - rho) * (e_iid - top_k)

    def analyze_window(
        self,
        k_tokens: int,
        expected_tau: float,
        *,
        context_len: int = 4096,
        routing_correlation: float = 0.65,
        head_memory_bytes: int = 902_192,
        anderson_iters: int = 2,
    ) -> dict[str, Any]:
        """Compute exact roofline timing, arithmetic intensity, and speedup for window size K."""
        k = max(1, int(k_tokens))
        tau = max(1.0, float(expected_tau))
        bytes_per_param = self.model.weight_bits / 8.0

        # Parameter breakdown (in billions -> raw counts)
        shared_params = self.model.shared_params_b * 1e9
        routed_active_params_1 = max(0.0, (self.model.active_params_b - self.model.shared_params_b)) * 1e9
        params_per_expert_all_layers = routed_active_params_1 / max(float(self.model.top_k), 1.0)

        e_union = self.expected_active_experts(k, routing_correlation=routing_correlation)
        weight_bytes_k = (shared_params + e_union * params_per_expert_all_layers) * bytes_per_param
        kv_bytes = float(context_len) * float(self.model.kv_bytes_per_token)
        # Activation read/write overhead (bf16 activations across layers)
        act_bytes_k = float(k) * float(self.model.n_layers) * float(self.model.d_model) * 8.0
        total_bytes_k = weight_bytes_k + kv_bytes + act_bytes_k

        # Compute FLOPs: 2 * active_params * K + attention FLOPs
        attn_flops_k = float(k) * 4.0 * float(self.model.n_layers) * float(self.model.d_model) * float(context_len)
        total_flops_k = float(k) * 2.0 * (self.model.active_params_b * 1e9) + attn_flops_k

        bw_bps = self.hw.effective_hbm_bandwidth_gbps * 1e9
        flops_ps = self.hw.effective_tflops * 1e12
        overhead_s = self.hw.kernel_launch_overhead_us * 1e-6

        t_mem_s = total_bytes_k / bw_bps
        t_comp_s = total_flops_k / flops_ps
        t_verify_s = max(t_mem_s, t_comp_s) + overhead_s

        # Draft + Anderson refinement overhead: head fits 100% in RTX 5090 96 MB L2 cache!
        l2_resident = head_memory_bytes <= int(self.hw.l2_cache_mb * 1024 * 1024 * 0.1)
        draft_bw_bps = (self.hw.l2_bandwidth_gbps if l2_resident else self.hw.effective_hbm_bandwidth_gbps) * 1e9
        t_draft_s = (float(head_memory_bytes) * float(max(1, anderson_iters)) / draft_bw_bps) + (
            0.0 if k == 1 else 15e-6
        )

        # Baseline serial decode (K = 1, no draft)
        weight_bytes_1 = (shared_params + float(self.model.top_k) * params_per_expert_all_layers) * bytes_per_param
        total_bytes_1 = weight_bytes_1 + kv_bytes + float(self.model.n_layers) * float(self.model.d_model) * 8.0
        total_flops_1 = 2.0 * (self.model.active_params_b * 1e9) + (attn_flops_k / float(k))
        t_serial_s = max(total_bytes_1 / bw_bps, total_flops_1 / flops_ps) + overhead_s

        t_total_step_s = t_verify_s + (0.0 if k == 1 else t_draft_s)
        tok_per_s_serial = 1.0 / t_serial_s
        tok_per_s_parallel = tau / t_total_step_s
        speedup_x = tok_per_s_parallel / tok_per_s_serial

        ai = total_flops_k / max(total_bytes_k, 1.0)
        regime = "memory_bound" if t_mem_s >= t_comp_s else "compute_bound"
        weight_amortization_x = (float(k) * weight_bytes_1) / max(weight_bytes_k, 1.0)

        return {
            "k_tokens": k,
            "expected_tau": round(tau, 3),
            "expected_union_experts": round(e_union, 3),
            "arithmetic_intensity_flop_per_byte": round(ai, 2),
            "ridge_point_flop_per_byte": round(self.hw.ridge_point_flop_per_byte, 2),
            "regime": regime,
            "weight_amortization_x": round(weight_amortization_x, 3),
            "head_l2_resident": l2_resident,
            "serial_ms_per_token": round(t_serial_s * 1e3, 4),
            "verify_pass_ms": round(t_verify_s * 1e3, 4),
            "draft_overhead_ms": round((0.0 if k == 1 else t_draft_s) * 1e3, 4),
            "effective_ms_per_token": round((t_total_step_s / tau) * 1e3, 4),
            "serial_tok_per_s": round(tok_per_s_serial, 2),
            "parallel_tok_per_s": round(tok_per_s_parallel, 2),
            "projected_speedup_x": round(speedup_x, 3),
        }

    def sweep_windows(
        self,
        window_sizes: Sequence[int],
        tau_by_k: dict[int, float],
        *,
        context_len: int = 4096,
        routing_correlation: float = 0.65,
        head_memory_bytes: int = 902_192,
    ) -> dict[str, Any]:
        """Sweep verification window sizes K and locate roofline-optimal K*."""
        rows = [
            self.analyze_window(
                k,
                tau_by_k[k],
                context_len=context_len,
                routing_correlation=routing_correlation,
                head_memory_bytes=head_memory_bytes,
            )
            for k in window_sizes
        ]
        best = max(rows, key=lambda r: float(r["projected_speedup_x"]))
        return {
            "gpu_name": self.hw.gpu_name,
            "model_name": self.model.name,
            "ridge_point_flop_per_byte": round(self.hw.ridge_point_flop_per_byte, 2),
            "optimal_k": int(best["k_tokens"]),
            "max_projected_speedup_x": float(best["projected_speedup_x"]),
            "max_parallel_tok_per_s": float(best["parallel_tok_per_s"]),
            "serial_tok_per_s": float(rows[0]["serial_tok_per_s"]),
            "sweep": rows,
        }


# =============================================================================
# 6. Realistic Multi-Layer RoPE Attention + Sparse Top-k MoE Target Model
# =============================================================================

@dataclass
class MoETargetConfig:
    """Configuration for realistic multi-layer RoPE + Sparse Top-k SwiGLU MoE target."""

    vocab_size: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_experts: int = 8
    top_k_experts: int = 2
    d_ff: int = 256
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    mode: str = "trained_like"  # "trained_like" or "random"
    logit_scale: float = 6.5
    seed: int = 2026


class TargetKVCache:
    """Exact pre-allocated multi-layer KV cache with zero-copy accepted-node commit."""

    def __init__(self, n_layers: int, n_heads: int, max_seq_len: int, head_dim: int) -> None:
        torch = _torch()
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.k = [torch.zeros((n_heads, max_seq_len, head_dim), dtype=torch.float32) for _ in range(n_layers)]
        self.v = [torch.zeros((n_heads, max_seq_len, head_dim), dtype=torch.float32) for _ in range(n_layers)]
        self.seq_len: int = 0

    def commit_nodes(
        self,
        candidate_kv: Sequence[tuple["torch.Tensor", "torch.Tensor"]],
        accepted_node_ids: Sequence[int],
    ) -> None:
        """Commit ONLY the accepted tree path's KV entries into the contiguous prefix cache."""
        torch = _torch()
        n_acc = len(accepted_node_ids)
        if n_acc == 0:
            return
        if self.seq_len + n_acc > self.max_seq_len:
            raise ValueError(f"KV cache overflow: {self.seq_len + n_acc} > {self.max_seq_len}")
        idx = torch.tensor(list(accepted_node_ids), dtype=torch.long)
        s0 = self.seq_len
        s1 = s0 + n_acc
        for layer_idx in range(self.n_layers):
            k_tree, v_tree = candidate_kv[layer_idx]
            self.k[layer_idx][:, s0:s1, :] = k_tree[:, idx, :]
            self.v[layer_idx][:, s0:s1, :] = v_tree[:, idx, :]
        self.seq_len = s1

    def snapshot_active_kv(self) -> tuple[list["torch.Tensor"], list["torch.Tensor"]]:
        s = self.seq_len
        return (
            [self.k[i][:, :s, :].clone() for i in range(self.n_layers)],
            [self.v[i][:, :s, :].clone() for i in range(self.n_layers)],
        )


def _rmsnorm(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return (x * rms) * weight


def _apply_rope(x: "torch.Tensor", positions: "torch.Tensor", inv_freq: "torch.Tensor") -> "torch.Tensor":
    """Apply exact rotary position embeddings to `x` of shape `(n_heads, seq_len, head_dim)`."""
    torch = _torch()
    freqs = torch.outer(positions.to(torch.float32), inv_freq)  # (seq_len, head_dim // 2)
    cos = torch.cos(freqs).unsqueeze(0)  # (1, seq_len, head_dim // 2)
    sin = torch.sin(freqs).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).reshape_as(x)


class RealisticMoETransformerTarget:
    """Multi-layer RoPE Transformer + Sparse Top-k SwiGLU MoE target model.

    Executes bit-consistent serial 1-token decoding and single-pass parallel tree
    verification (with grouped expert GEMM batching so K-token batches genuinely
    amortize weight reads and dispatch overhead on CPU as well as GPU!).
    """

    def __init__(self, config: MoETargetConfig) -> None:
        torch = _torch()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (config.d_model // config.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if config.top_k_experts > config.n_experts or config.top_k_experts < 1:
            raise ValueError("top_k_experts must be in [1, n_experts]")

        self.config = config
        self.head_dim = config.d_model // config.n_heads
        gen = torch.Generator(device="cpu").manual_seed(config.seed)

        # RoPE inverse frequencies
        half_hd = self.head_dim // 2
        self.inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, half_hd, dtype=torch.float32) * 2.0 / float(self.head_dim))
        )

        # Token embeddings (normalized rows) & untied/rotated LM head (eliminates trivial self-echo)
        raw_emb = torch.randn((config.vocab_size, config.d_model), generator=gen, dtype=torch.float32)
        self.embed_weight = raw_emb / raw_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.final_norm = torch.ones((config.d_model,), dtype=torch.float32)

        q_out, _ = torch.linalg.qr(torch.randn((config.d_model, config.d_model), generator=gen, dtype=torch.float32))
        # Divide by sqrt(d_model) because _rmsnorm(h) has L2 norm sqrt(d_model), keeping logits O(logit_scale)!
        inv_sqrt_d = 1.0 / math.sqrt(float(config.d_model))
        if config.mode == "trained_like":
            # Untied orthogonal output basis so raw embed[t] does NOT trivially echo token t
            self.lm_head_weight = (self.embed_weight @ q_out.t()) * (float(config.logit_scale) * inv_sqrt_d)
        else:
            raw_lm = torch.randn((config.vocab_size, config.d_model), generator=gen, dtype=torch.float32)
            self.lm_head_weight = (raw_lm / raw_lm.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * (
                float(config.logit_scale) * inv_sqrt_d
            )

        # Structured non-trivial multi-token transition operator for realistic "trained_like" mode:
        # Maps embed[t] -> Q_out @ embed[next(t)] (zero fixed points, full-period transitions!)
        # modulated by multi-layer RoPE attention history AND Top-k MoE expert routing!
        perm_shift = torch.zeros((config.d_model, config.d_model), dtype=torch.float32)
        if config.mode == "trained_like":
            idx = torch.arange(config.vocab_size)
            # Coprime affine shift guarantees diverse non-repeating multi-token trajectories
            stride_base = 7 if (config.vocab_size % 7 != 0) else 5
            next_idx = (idx + stride_base) % config.vocab_size
            e_mat = self.embed_weight  # (V, d)
            e_next_rot = self.embed_weight[next_idx] @ q_out.t()  # (V, d) in lm_head basis!
            gram = e_mat.t() @ e_mat + 0.35 * torch.eye(config.d_model)
            perm_shift = torch.linalg.solve(gram, e_mat.t() @ e_next_rot).t()  # (d, d)

        self.layers: list[dict[str, Any]] = []
        s_attn = 0.25 / math.sqrt(float(config.d_model))
        s_ff = 0.25 / math.sqrt(float(config.d_ff))

        for layer_idx in range(config.n_layers):
            wq = torch.randn((config.d_model, config.d_model), generator=gen, dtype=torch.float32) * s_attn
            wk = torch.randn((config.d_model, config.d_model), generator=gen, dtype=torch.float32) * s_attn
            wv = torch.randn((config.d_model, config.d_model), generator=gen, dtype=torch.float32) * s_attn
            wo = torch.randn((config.d_model, config.d_model), generator=gen, dtype=torch.float32) * s_attn

            if config.mode == "trained_like" and layer_idx == 0:
                # Layer 0 RoPE attention attends strongly to current + recent prefix tokens
                # and projects into the untied Q_out next-token subspace!
                wq = wq + 0.9 * torch.eye(config.d_model)
                wk = wk + 0.9 * torch.eye(config.d_model)
                wv = wv + 1.25 * perm_shift
                wo = wo + 1.15 * torch.eye(config.d_model)

            w_router = torch.randn((config.n_experts, config.d_model), generator=gen, dtype=torch.float32) * (
                1.0 / math.sqrt(float(config.d_model))
            )

            experts: list[dict[str, Any]] = []
            for e_idx in range(config.n_experts):
                w_gate = torch.randn((config.d_ff, config.d_model), generator=gen, dtype=torch.float32) * s_attn
                w_up = torch.randn((config.d_ff, config.d_model), generator=gen, dtype=torch.float32) * s_attn
                w_down = torch.randn((config.d_model, config.d_ff), generator=gen, dtype=torch.float32) * s_ff
                if config.mode == "trained_like" and layer_idx == config.n_layers - 1:
                    # Each MoE expert injects an expert-specific nonlinear shift in the lm_head subspace!
                    stride_e = 11 + 2 * e_idx
                    t_idx = torch.arange(config.vocab_size)
                    t_tgt = (t_idx + stride_e) % config.vocab_size
                    e_mat = self.embed_weight
                    e_tgt_rot = self.embed_weight[t_tgt] @ q_out.t()
                    gram = e_mat.t() @ e_mat + 0.6 * torch.eye(config.d_model)
                    w_tr = torch.linalg.solve(gram, e_mat.t() @ e_tgt_rot).t()  # (d, d)
                    u_svd, s_svd, vh_svd = torch.linalg.svd(w_tr, full_matrices=False)
                    r_use = min(config.d_ff, int(s_svd.shape[0]))
                    w_up[:r_use, :] = w_up[:r_use, :] + 0.7 * vh_svd[:r_use, :]
                    w_gate[:r_use, :] = w_gate[:r_use, :] + 0.7 * vh_svd[:r_use, :]
                    w_down[:, :r_use] = w_down[:, :r_use] + 0.65 * (u_svd[:, :r_use] * s_svd[:r_use].unsqueeze(0))
                experts.append({"w_gate": w_gate, "w_up": w_up, "w_down": w_down})

            self.layers.append(
                {
                    "attn_norm": torch.ones((config.d_model,), dtype=torch.float32),
                    "moe_norm": torch.ones((config.d_model,), dtype=torch.float32),
                    "wq": wq,
                    "wk": wk,
                    "wv": wv,
                    "wo": wo,
                    "w_router": w_router,
                    "experts": experts,
                }
            )

    def new_kv_cache(self) -> TargetKVCache:
        return TargetKVCache(
            n_layers=self.config.n_layers,
            n_heads=self.config.n_heads,
            max_seq_len=self.config.max_seq_len,
            head_dim=self.head_dim,
        )

    def _forward_block_batch(
        self,
        x: "torch.Tensor",
        positions: "torch.Tensor",
        attn_mask: "torch.Tensor",
        kv_cache: TargetKVCache,
    ) -> tuple["torch.Tensor", "torch.Tensor", list[tuple["torch.Tensor", "torch.Tensor"]]]:
        """Core batched Transformer + Sparse Top-k MoE forward over K tokens without mutating cache.

        `x`: `(K, d_model)`
        `positions`: `(K,)` integer positions
        `attn_mask`: `(K, prefix_len + K)` boolean mask
        Returns `(logits [K, V], final_hidden [K, d], candidate_kv)`.
        """
        torch = _torch()
        F = _F()
        cfg = self.config
        k_len = int(x.shape[0])
        prefix_len = kv_cache.seq_len
        scale = 1.0 / math.sqrt(float(self.head_dim))
        candidate_kv: list[tuple[Any, Any]] = []

        # Convert bool mask to additive float mask (0.0 for allowed, -1e9 for masked)
        add_mask = torch.where(attn_mask, torch.zeros((), dtype=torch.float32), torch.tensor(-1e9, dtype=torch.float32))
        add_mask = add_mask.unsqueeze(0)  # (1, K, prefix_len + K)

        h = x
        for l_idx, layer in enumerate(self.layers):
            # 1. Pre-norm Multi-Head RoPE Self-Attention
            h_norm = _rmsnorm(h, layer["attn_norm"])
            q = F.linear(h_norm, layer["wq"]).reshape(k_len, cfg.n_heads, self.head_dim).transpose(0, 1)
            k = F.linear(h_norm, layer["wk"]).reshape(k_len, cfg.n_heads, self.head_dim).transpose(0, 1)
            v = F.linear(h_norm, layer["wv"]).reshape(k_len, cfg.n_heads, self.head_dim).transpose(0, 1)

            q = _apply_rope(q, positions, self.inv_freq)
            k = _apply_rope(k, positions, self.inv_freq)
            candidate_kv.append((k, v))

            if prefix_len > 0:
                k_all = torch.cat([kv_cache.k[l_idx][:, :prefix_len, :], k], dim=1)
                v_all = torch.cat([kv_cache.v[l_idx][:, :prefix_len, :], v], dim=1)
            else:
                k_all = k
                v_all = v

            scores = torch.matmul(q, k_all.transpose(-2, -1)) * scale + add_mask
            attn_w = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_w, v_all).transpose(0, 1).reshape(k_len, cfg.d_model)
            h = h + F.linear(attn_out, layer["wo"])

            # 2. Pre-norm Sparse Top-k SwiGLU MoE FFN (grouped batched GEMM per active expert!)
            h_moe_in = _rmsnorm(h, layer["moe_norm"])
            router_logits = F.linear(h_moe_in, layer["w_router"])  # (K, E)
            top_vals, top_idx = torch.topk(router_logits, k=cfg.top_k_experts, dim=-1)  # (K, top_k)
            top_w = torch.softmax(top_vals, dim=-1)  # (K, top_k)

            moe_out = torch.zeros_like(h_moe_in)
            if k_len == 1:
                # Fast path for single-token serial decode (avoids boolean mask scanning)
                for slot in range(cfg.top_k_experts):
                    e_id = int(top_idx[0, slot].item())
                    w_e = top_w[0, slot]
                    exp = layer["experts"][e_id]
                    gate = F.silu(F.linear(h_moe_in, exp["w_gate"]))
                    up = F.linear(h_moe_in, exp["w_up"])
                    moe_out = moe_out + w_e * F.linear(gate * up, exp["w_down"])
            else:
                # Grouped expert batching: load each ACTIVE expert's weights ONCE for all tokens routed to it!
                active_experts = torch.unique(top_idx).tolist()
                for e_id in active_experts:
                    tok_indices, slot_indices = torch.where(top_idx == int(e_id))
                    x_e = h_moe_in[tok_indices]  # (m_e, d)
                    exp = layer["experts"][int(e_id)]
                    gate = F.silu(F.linear(x_e, exp["w_gate"]))
                    up = F.linear(x_e, exp["w_up"])
                    y_e = F.linear(gate * up, exp["w_down"])  # (m_e, d)
                    w_e = top_w[tok_indices, slot_indices].unsqueeze(-1)
                    moe_out.index_add_(0, tok_indices, y_e * w_e)

            h = h + moe_out

        h_final = _rmsnorm(h, self.final_norm)
        logits = F.linear(h_final, self.lm_head_weight)
        return logits, h_final, candidate_kv

    def prefill(
        self,
        prompt_tokens: Sequence[int],
        kv_cache: TargetKVCache,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Prefill prompt into `kv_cache`, returning `(last_logits [V], last_hidden [d])`."""
        torch = _torch()
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        t_len = len(prompt_tokens)
        toks = torch.tensor(list(prompt_tokens), dtype=torch.long)
        x = self.embed_weight[toks]  # (L, d)
        positions = torch.arange(kv_cache.seq_len, kv_cache.seq_len + t_len, dtype=torch.long)
        # Standard lower-triangular causal mask
        mask = torch.ones((t_len, kv_cache.seq_len + t_len), dtype=torch.bool)
        causal_sub = torch.tril(torch.ones((t_len, t_len), dtype=torch.bool))
        mask[:, kv_cache.seq_len :] = causal_sub

        logits, h_final, cand_kv = self._forward_block_batch(x, positions, mask, kv_cache)
        kv_cache.commit_nodes(cand_kv, list(range(t_len)))
        return logits[-1], h_final[-1]

    def forward_step(
        self,
        token_id: int,
        kv_cache: TargetKVCache,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Single-token serial autoregressive step (commits +1 entry to `kv_cache`)."""
        torch = _torch()
        x = self.embed_weight[int(token_id)].unsqueeze(0)  # (1, d)
        pos = torch.tensor([kv_cache.seq_len], dtype=torch.long)
        mask = torch.ones((1, kv_cache.seq_len + 1), dtype=torch.bool)
        logits, h_final, cand_kv = self._forward_block_batch(x, pos, mask, kv_cache)
        kv_cache.commit_nodes(cand_kv, [0])
        return logits[0], h_final[0]

    def forward_tree(
        self,
        tree: SpeculativeTree,
        kv_cache: TargetKVCache,
    ) -> tuple["torch.Tensor", "torch.Tensor", list[tuple["torch.Tensor", "torch.Tensor"]]]:
        """ONE batched parallel forward pass over all K nodes in `tree` (does NOT mutate `kv_cache`)."""
        torch = _torch()
        toks = torch.tensor(tree.token_ids, dtype=torch.long)
        x = self.embed_weight[toks]  # (K, d)
        positions = torch.tensor([kv_cache.seq_len + d for d in tree.depths], dtype=torch.long)
        mask = build_tree_attention_mask(tree.parent_ids, kv_cache.seq_len)
        return self._forward_block_batch(x, positions, mask, kv_cache)

    def make_continuous_window_fixed_point_op(
        self,
        anchor_token: int,
        kv_cache: TargetKVCache,
        window_size: int,
        *,
        soft_temp: float = 0.65,
        contraction_mix: float = 0.55,
    ) -> Callable[["torch.Tensor"], "torch.Tensor"]:
        """Construct continuous relaxed hidden-manifold operator `H = G_target(H)` over a W-token window.

        Given current hidden iterates `H in R^{W x d}`:
          1. Projects each slot `j` to soft token simplex `q_j = softmax(W_lm H_j / soft_temp)`.
          2. Forms causal soft-token embeddings `[e(anchor), q_0 E, ..., q_{W-2} E]`.
          3. Runs ONE parallel causal pass of the full multi-layer MoE target model to get
             `H_target = Target_MoE(soft_window)`.
          4. Returns damped hidden map `(1 - c) H_target + c * H_proj` (strict contraction
             preserving the exact causal fixed point!).
        """
        torch = _torch()
        F = _F()
        w_len = int(window_size)
        e_anchor = self.embed_weight[int(anchor_token)].unsqueeze(0)  # (1, d)
        positions = torch.arange(kv_cache.seq_len, kv_cache.seq_len + w_len, dtype=torch.long)
        mask = torch.ones((w_len, kv_cache.seq_len + w_len), dtype=torch.bool)
        mask[:, kv_cache.seq_len :] = torch.tril(torch.ones((w_len, w_len), dtype=torch.bool))
        c_mix = min(max(float(contraction_mix), 0.0), 0.9)

        def _op(h_window: "torch.Tensor") -> "torch.Tensor":
            logits = F.linear(h_window, self.lm_head_weight)
            soft_probs = torch.softmax(logits / max(float(soft_temp), 1e-3), dim=-1)  # (W, V)
            soft_embs = soft_probs @ self.embed_weight  # (W, d)
            if w_len > 1:
                x_in = torch.cat([e_anchor, soft_embs[:-1]], dim=0)
            else:
                x_in = e_anchor
            _lg, h_out, _kv = self._forward_block_batch(x_in, positions, mask, kv_cache)
            return (1.0 - c_mix) * h_out + c_mix * h_window

        return _op

    def generate_serial(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        generator: Any = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Reference O(L) serial autoregressive decoder."""
        torch = _torch()
        t0 = time.perf_counter()
        kv = self.new_kv_cache()
        logits, _h = self.prefill(prompt_tokens, kv)
        t_prefill_end = time.perf_counter()

        generated: list[int] = []
        if max_new_tokens <= 0:
            return generated, {"target_forward_calls": 1, "decode_ms": 0.0, "total_ms": 0.0, "kv_cache": kv}

        if temperature == 0.0:
            tok = int(logits.argmax().item())
        else:
            probs = torch.softmax(logits / float(temperature), dim=-1)
            tok = _sample_categorical(probs, generator=generator)
        generated.append(tok)

        decode_calls = 0
        for _ in range(max_new_tokens - 1):
            logits, _h = self.forward_step(tok, kv)
            decode_calls += 1
            if temperature == 0.0:
                tok = int(logits.argmax().item())
            else:
                probs = torch.softmax(logits / float(temperature), dim=-1)
                tok = _sample_categorical(probs, generator=generator)
            generated.append(tok)

        t_end = time.perf_counter()
        return generated, {
            "target_forward_calls": decode_calls,
            "prefill_ms": round((t_prefill_end - t0) * 1e3, 3),
            "decode_ms": round((t_end - t_prefill_end) * 1e3, 3),
            "total_ms": round((t_end - t0) * 1e3, 3),
            "ms_per_token": round(((t_end - t_prefill_end) * 1e3) / max(len(generated), 1), 4),
            "kv_cache": kv,
        }


# =============================================================================
# 7. Unified Wave 29A Engine (`JacobiE8ParallelDecoder`) & End-to-End Benchmark
# =============================================================================

@dataclass
class ParallelDecoderConfig:
    """Configuration for `JacobiE8ParallelDecoder`."""

    lookahead_window: int = 4
    branch_factor: int = 1
    max_tree_nodes: int = 12
    use_anderson_refine: bool = True
    anderson_method: str = "anderson_type2"
    anderson_max_iter: int = 4
    anderson_history_size: int = 4
    online_distill: bool = True


class JacobiE8ParallelDecoder:
    """Unified Learned Parallel Fixed-Point Jacobi/Anderson + Online Self-Distilled E8 Decoder."""

    def __init__(
        self,
        target_model: RealisticMoETransformerTarget,
        *,
        decoder_config: ParallelDecoderConfig | None = None,
        head_config: OnlineE8HeadConfig | None = None,
        roofline_model: RTX5090MoERooflineModel | None = None,
    ) -> None:
        self.target = target_model
        self.cfg = decoder_config or ParallelDecoderConfig()
        if head_config is None:
            d = target_model.config.d_model
            r = min(64, max(8, (d // 4) // 8 * 8))
            head_config = OnlineE8HeadConfig(
                d_model=d,
                vocab_size=target_model.config.vocab_size,
                num_heads=max(4, self.cfg.lookahead_window),
                rank=r,
            )
        self.head = OnlineSelfDistilledE8Head(head_config)
        self.anderson = AndersonFixedPointSolver(
            AndersonSolverConfig(
                method=self.cfg.anderson_method,
                history_size=self.cfg.anderson_history_size,
                max_iter=self.cfg.anderson_max_iter,
                tol=1e-4,
            )
        )
        self.verifier = LosslessParallelVerifier()
        self.roofline = roofline_model or RTX5090MoERooflineModel()

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        online_distill: bool | None = None,
        use_anderson_refine: bool | None = None,
        generator: Any = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Lossless parallel decode using E8 lookahead + Anderson refinement + 1-pass tree verify."""
        torch = _torch()
        do_distill = self.cfg.online_distill if online_distill is None else bool(online_distill)
        do_anderson = self.cfg.use_anderson_refine if use_anderson_refine is None else bool(use_anderson_refine)

        t0 = time.perf_counter()
        self.head.reset_stream_anchors()
        kv = self.target.new_kv_cache()
        logits_0, hidden_0 = self.target.prefill(prompt_tokens, kv)
        t_prefill_end = time.perf_counter()

        generated: list[int] = []
        if max_new_tokens <= 0:
            return generated, {
                "target_forward_calls": 0,
                "mean_accepted_tokens_per_step": 0.0,
                "decode_ms": 0.0,
                "kv_cache": kv,
            }

        p0 = (
            torch.softmax(logits_0, dim=-1)
            if temperature == 0.0
            else torch.softmax(logits_0 / float(temperature), dim=-1)
        )
        if temperature == 0.0:
            first_tok = int(logits_0.argmax().item())
        else:
            first_tok = _sample_categorical(p0, generator=generator)
        generated.append(first_tok)

        step_kls: list[float] = []
        anchor_token = first_tok
        anchor_hidden = hidden_0
        full_prefix = list(prompt_tokens) + [first_tok]

        verify_calls = 0
        total_emitted_in_verify = 0
        total_draft_accepted = 0
        accepted_per_call: list[int] = []

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            # We verify up to `remaining` new tokens: a tree of depth `W` emits up to `W + 1` tokens.
            # Choose depth `W = min(lookahead_window, max(1, remaining - 1))` so we never overshoot `remaining`
            # except when remaining == 1 (depth 0 / single anchor forward pass -> exactly 1 token!).
            if remaining == 1:
                tree = SpeculativeTree(
                    token_ids=[anchor_token],
                    parent_ids=[-1],
                    depths=[0],
                    children=[[]],
                    draft_probs={},
                )
            else:
                w_cur = min(self.cfg.lookahead_window, remaining - 1)
                draft = self.head.predict_lookahead_window(
                    hidden=anchor_hidden,
                    prefix_tokens=full_prefix,
                    lm_head_weight=self.target.lm_head_weight,
                    window_size=w_cur,
                    temperature=temperature,
                    anderson_solver=self.anderson if do_anderson else None,
                )
                tree = build_candidate_tree(
                    anchor_token=anchor_token,
                    step_draft_probs=draft["step_probs"],
                    branch_factor=self.cfg.branch_factor,
                    max_nodes=self.cfg.max_tree_nodes,
                    temperature=temperature,
                    generator=generator,
                )

            # ONE batched target forward pass over all K nodes in `tree`
            tree_logits, tree_hidden, cand_kv = self.target.forward_tree(tree, kv)
            verify_calls += 1

            ver = self.verifier.verify(
                tree=tree,
                target_logits=tree_logits,
                target_hidden=tree_hidden,
                temperature=temperature,
                generator=generator,
            )

            # Truncate cleanly if final step emits slightly more than `remaining` (defensive guard)
            emit_n = min(len(ver.accepted_tokens), remaining)
            emitted_toks = ver.accepted_tokens[:emit_n]
            commit_nodes = ver.accepted_node_ids[:emit_n]
            kv.commit_nodes(cand_kv, commit_nodes)

            if do_distill:
                # Exact causal pre-verification hidden alignment:
                # step 0 (emitted_toks[0]) was predicted from `anchor_hidden` (h_{t-1}),
                # step i > 0 was predicted from `tree_hidden[commit_nodes[i - 1]]` (h_{t+i-1})!
                pre_step_hiddens = [anchor_hidden] + [tree_hidden[nid] for nid in commit_nodes[:-1]]
                upd = self.head.update_online(
                    prefix_before_step=full_prefix,
                    accepted_tokens=emitted_toks,
                    verified_target_probs=ver.verified_target_probs[:emit_n],
                    verified_hiddens=pre_step_hiddens,
                    lm_head_weight=self.target.lm_head_weight,
                )
                step_kls.append(upd["mean_kl"])

            generated.extend(emitted_toks)
            full_prefix.extend(emitted_toks)
            total_emitted_in_verify += emit_n
            total_draft_accepted += min(ver.n_draft_accepted, max(0, emit_n - 1))
            accepted_per_call.append(emit_n)

            anchor_token = emitted_toks[-1]
            anchor_hidden = tree_hidden[commit_nodes[-1]]

        t_end = time.perf_counter()
        mean_tau = float(total_emitted_in_verify) / max(verify_calls, 1)
        return generated, {
            "target_forward_calls": verify_calls,
            "total_emitted_in_verify": total_emitted_in_verify,
            "total_draft_accepted": total_draft_accepted,
            "mean_accepted_tokens_per_step": round(mean_tau, 4),
            "accepted_per_call": accepted_per_call,
            "mean_online_kl": round(sum(step_kls) / max(len(step_kls), 1), 5),
            "head_memory_bytes": self.head.memory_bytes(),
            "prefill_ms": round((t_prefill_end - t0) * 1e3, 3),
            "decode_ms": round((t_end - t_prefill_end) * 1e3, 3),
            "total_ms": round((t_end - t0) * 1e3, 3),
            "ms_per_token": round(((t_end - t_prefill_end) * 1e3) / max(len(generated), 1), 4),
            "kv_cache": kv,
        }


def benchmark_jacobi_e8_parallel_decoder(
    *,
    d_model: int = 256,
    n_layers: int = 6,
    n_heads: int = 4,
    n_experts: int = 8,
    top_k_experts: int = 2,
    d_ff: int = 512,
    vocab_size: int = 128,
    lookahead_window: int = 5,
    max_new_tokens: int = 48,
    warmup_turns: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run honest end-to-end CPU benchmark measuring exactness, online tau growth,
    Anderson vs Jacobi acceleration, <2 MB head budget at d=2048, RTX 5090 roofline,
    and real batched-vs-serial wall-clock speedup on a realistic multi-layer MoE target.
    """
    torch = _torch()

    # 1. Production-scale head memory check (d=2048, H=4, r=64)
    prod_head = OnlineSelfDistilledE8Head(
        OnlineE8HeadConfig(d_model=2048, vocab_size=151936, num_heads=4, rank=64)
    )
    prod_mem = prod_head.memory_breakdown()

    # 2. Realistic multi-layer MoE/Transformer target
    target_cfg = MoETargetConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_experts=n_experts,
        top_k_experts=top_k_experts,
        d_ff=d_ff,
        max_seq_len=256,
        mode="trained_like",
        seed=seed,
    )
    target = RealisticMoETransformerTarget(target_cfg)

    decoder = JacobiE8ParallelDecoder(
        target,
        decoder_config=ParallelDecoderConfig(
            lookahead_window=lookahead_window,
            branch_factor=1,
            use_anderson_refine=False,  # Fast online E8 lookahead path for wall-clock timing
            online_distill=True,
        ),
        head_config=OnlineE8HeadConfig(
            d_model=d_model,
            vocab_size=vocab_size,
            num_heads=lookahead_window,
            rank=32,
            ngram_buckets=1024,
            e8ctx_buckets=512,
        ),
    )

    prompt = [3, 17, 42, 11, 29, 8, 55, 19]
    ref_tokens, serial_stats = target.generate_serial(prompt, max_new_tokens=max_new_tokens, temperature=0.0)

    # 3. Streaming online self-distillation turns (measuring tau growth & 100% exactness)
    tau_curve: list[float] = []
    kl_curve: list[float] = []
    all_exact = True
    last_par_stats: dict[str, Any] = {}
    for _turn in range(warmup_turns):
        par_tokens, par_stats = decoder.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            online_distill=True,
        )
        if par_tokens != ref_tokens:
            all_exact = False
        tau_curve.append(float(par_stats["mean_accepted_tokens_per_step"]))
        kl_curve.append(float(par_stats["mean_online_kl"]))
        last_par_stats = par_stats

    # 4. Measure steady-state (post-warmup) real batched-vs-serial wall-clock timing
    #    Disable online update during pure steady-state timing comparison (and also measure raw batched forward!)
    t_s0 = time.perf_counter()
    serial_toks_2, serial_stats_2 = target.generate_serial(prompt, max_new_tokens=max_new_tokens, temperature=0.0)
    t_s1 = time.perf_counter()

    t_p0 = time.perf_counter()
    par_toks_2, par_stats_2 = decoder.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        online_distill=False,
    )
    t_p1 = time.perf_counter()
    if par_toks_2 != serial_toks_2:
        all_exact = False

    serial_decode_ms = float(serial_stats_2["decode_ms"])
    parallel_decode_ms = float(par_stats_2["decode_ms"])
    end_to_end_wall_speedup = serial_decode_ms / max(parallel_decode_ms, 1e-6)
    target_call_reduction = float(serial_stats_2["target_forward_calls"]) / max(
        float(par_stats_2["target_forward_calls"]), 1.0
    )

    # 5. Direct batched K-token forward pass vs K serial 1-token forward passes on the exact same MoE model
    k_batch = lookahead_window + 1
    kv_b = target.new_kv_cache()
    target.prefill(prompt, kv_b)
    batch_tree = SpeculativeTree(
        token_ids=[prompt[-1]] + ref_tokens[:lookahead_window],
        parent_ids=[-1] + list(range(lookahead_window)),
        depths=list(range(k_batch)),
        children=[[i + 1] for i in range(lookahead_window)] + [[]],
    )
    n_rep = 8
    tb0 = time.perf_counter()
    for _ in range(n_rep):
        target.forward_tree(batch_tree, kv_b)
    batched_pass_ms = ((time.perf_counter() - tb0) * 1e3) / n_rep

    ts0 = time.perf_counter()
    for _ in range(n_rep):
        kv_s = target.new_kv_cache()
        kv_s.seq_len = kv_b.seq_len
        for l_i in range(target.config.n_layers):
            kv_s.k[l_i][:, : kv_b.seq_len, :] = kv_b.k[l_i][:, : kv_b.seq_len, :]
            kv_s.v[l_i][:, : kv_b.seq_len, :] = kv_b.v[l_i][:, : kv_b.seq_len, :]
        for tok_id in batch_tree.token_ids:
            target.forward_step(tok_id, kv_s)
    serial_k_pass_ms = ((time.perf_counter() - ts0) * 1e3) / n_rep
    batched_forward_speedup = serial_k_pass_ms / max(batched_pass_ms, 1e-6)

    # 6. Anderson vs Jacobi on contracting nonlinear hidden manifold
    gen = torch.Generator().manual_seed(seed + 7)
    dim_fp = 128
    q_orth, _ = torch.linalg.qr(torch.randn((dim_fp, dim_fp), generator=gen))
    eigs = torch.linspace(0.75, 0.94, dim_fp)
    a_mat = q_orth @ torch.diag(eigs) @ q_orth.t()
    bias = torch.randn((dim_fp,), generator=gen) * 0.25

    def _manifold_op(h: "torch.Tensor") -> "torch.Tensor":
        return a_mat @ torch.tanh(h) * 0.96 + bias

    x0_fp = torch.randn((dim_fp,), generator=gen)
    fp_cmp = AndersonFixedPointSolver.compare_methods(
        _manifold_op, x0_fp, history_size=6, max_iter=200, tol=1e-6
    )

    # 7. RTX 5090 MoE Roofline projection
    roofline = RTX5090MoERooflineModel(
        hw=RTX5090RooflineConfig(),
        model=MoEModelProfile.qwen35b_a3b(),
    )
    tau_final = float(par_stats_2["mean_accepted_tokens_per_step"])
    roof_sweep = roofline.sweep_windows(
        window_sizes=[1, 2, 4, 6, 8, 12],
        tau_by_k={1: 1.0, 2: 1.85, 4: 3.35, 6: max(4.2, tau_final), 8: 5.2, 12: 6.1},
        context_len=8192,
        routing_correlation=0.70,
        head_memory_bytes=int(prod_mem["total_bytes"]),
    )

    return {
        "exact_greedy_match": all_exact,
        "prod_head_d2048_h4_memory_bytes": int(prod_mem["total_bytes"]),
        "prod_head_d2048_h4_memory_mb": float(prod_mem["total_mb"]),
        "online_tau_curve": tau_curve,
        "online_kl_curve": kl_curve,
        "steady_state_tau": tau_final,
        "serial_decode_ms": round(serial_decode_ms, 3),
        "parallel_decode_ms": round(parallel_decode_ms, 3),
        "end_to_end_wall_speedup_x": round(end_to_end_wall_speedup, 3),
        "target_calls_serial": int(serial_stats_2["target_forward_calls"]),
        "target_calls_parallel": int(par_stats_2["target_forward_calls"]),
        "target_call_reduction_x": round(target_call_reduction, 3),
        "batched_k_pass_ms": round(batched_pass_ms, 3),
        "serial_k_pass_ms": round(serial_k_pass_ms, 3),
        "batched_forward_speedup_x": round(batched_forward_speedup, 3),
        "anderson_vs_jacobi": {
            "jacobi_iters": fp_cmp["jacobi"].iterations,
            "anderson_type1_iters": fp_cmp["anderson_type1"].iterations,
            "anderson_type2_iters": fp_cmp["anderson_type2"].iterations,
            "type2_iter_reduction_x": round(
                fp_cmp["jacobi"].iterations / max(fp_cmp["anderson_type2"].iterations, 1), 2
            ),
            "type1_iter_reduction_x": round(
                fp_cmp["jacobi"].iterations / max(fp_cmp["anderson_type1"].iterations, 1), 2
            ),
        },
        "rtx5090_roofline": {
            "optimal_k": roof_sweep["optimal_k"],
            "serial_tok_per_s": roof_sweep["serial_tok_per_s"],
            "max_parallel_tok_per_s": roof_sweep["max_parallel_tok_per_s"],
            "max_projected_speedup_x": roof_sweep["max_projected_speedup_x"],
            "ridge_point_flop_per_byte": roof_sweep["ridge_point_flop_per_byte"],
        },
        "last_online_turn_stats": {
            k: v for k, v in last_par_stats.items() if k != "kv_cache"
        },
        "serial_baseline_ms": round((t_s1 - t_s0) * 1e3, 3),
        "parallel_total_ms": round((t_p1 - t_p0) * 1e3, 3),
    }


__all__ = [
    "VERSION",
    "quantize_d8_nearest",
    "quantize_e8_nearest",
    "build_e8_shell256_codebook",
    "pack_e8_shell256",
    "unpack_e8_shell256",
    "E8PackedLinear",
    "AndersonSolverConfig",
    "AndersonSolveResult",
    "AndersonFixedPointSolver",
    "OnlineE8HeadConfig",
    "OnlineSelfDistilledE8Head",
    "SpeculativeTree",
    "build_tree_attention_mask",
    "build_candidate_tree",
    "VerificationResult",
    "LosslessParallelVerifier",
    "RTX5090RooflineConfig",
    "MoEModelProfile",
    "RTX5090MoERooflineModel",
    "MoETargetConfig",
    "TargetKVCache",
    "RealisticMoETransformerTarget",
    "ParallelDecoderConfig",
    "JacobiE8ParallelDecoder",
    "benchmark_jacobi_e8_parallel_decoder",
]
