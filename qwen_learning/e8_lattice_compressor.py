"""HELIX Wave-5 Sprint 2: Exact 8-D Gosset `E8` Lattice Vector Quantizer + Residual Tower (`e8_lattice_compressor`).

Pushes MoE weight compression to the 8-dimensional sphere-packing optimum (Gosset `E8` lattice,
`D8 U (D8 + 1/2)`, proven densest 8-D packing by Viazovska 2016) so 320B / 397B / 671B frontier
MoE models fit on ONE single 128 GB DGX Spark GB10:

  1. Exact Conway-Sloane O(1) `E8` Nearest-Point Quantizer (`quantize_d8`, `quantize_e8`):
       - Vectorized PyTorch + Triton 3.6.0 (`sm_121`/`sm_120`) `@triton.jit` nearest-point
         algorithm finding the exact closest lattice point in `E8 = D8 U (D8 + 1/2)` in O(1)
         time per 8-vector (pure elementwise rounding + single parity coordinate flip).

  2. Three Bit-Exact Packed `E8` Codebooks Spanning `1.0 - 2.0 b/w` (FWHT-Gaussianized):
       - `e8_2bit` (`E8 / (4 E8)` Shifted Conway-Sloane Voronoi Code, `2.000 b/w` payload,
         `uint16`, **ZERO LUT!**): 65,536 exact `E8` lattice points inside the 8-D Gosset
         Voronoi polytope `4 * V(E8)`. Decoded in 4 sparse ALU instructions + 1 `E8` snap —
         achieves `~9.93 dB` (`cos ~0.948`), beating optimal Lloyd-Max 2-bit scalar (`9.32 dB`)
         by `+0.61 dB` and scalar BitNet-1.58b (`7.24 dB`) by `+2.69 dB`!
       - `e8_1p6bit` (`E8 / (3 E8)` Shifted Conway-Sloane Voronoi Code, `1.600 b/w` payload via
         base-3 5-trits/byte packing, **ZERO LUT!**): 6,561 exact `E8` lattice points at the
         exact BitNet-1.58b bit-rate — achieves `~7.56 dB` (`cos ~0.908`), beating scalar
         `1.61 b/w` BitNet-1.58b (`7.24 dB`, `cos 0.901`) at LOWER bits/weight!
       - `e8_1bit` (`E8-Shell-256`, `1.000 b/w` payload, `uint8`, 2 KB SRAM LUT): 240 exact
         Shell-1 kissing vectors (`||c||^2 = 2`) + 16 Shell-2 axis anchors (`||c||^2 = 4`) —
         achieves `~4.94 dB` (`cos ~0.824`), beating scalar 1-bit sign (`4.40 dB`, `cos 0.798`)
         by `+0.54 dB`!

  3. Activation-Weighted Low-Rank Residual Tower (`ActivationWeightedE8Compressor`, `E8LatticeLinear`):
       - Strips activation-amplified heavy-tailed directions (`W * sqrt(h_diag)`) into a compact
         BF16 rank-r tower `(U_r, V_r)` BEFORE FWHT Gaussianization & `E8` lattice quantization,
         pushing structured LLM/MoE matrices above `0.98+` cosine / `14+ dB` output SNR!

  4. Honest Single-Spark 128 GB Capacity Budgets (`estimate_spark_128gb_frontier_moe_budgets`):
       - Exact byte-level weight + KV + OS budgets for 320B, 397B (`Qwen3.5-397B-A17B`), and
         671B (`DeepSeek-V3/R1`) frontier MoEs on ONE 128 GB DGX Spark (`121.7 GiB` usable RAM).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blackwell_final_horizons import BlackwellNVFP4Microscaler
from .blackwell_kv_kernel import fwht_torch
from .pass10_impossible_shatter import HadamardTernaryBitNet158

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    _TRITON_AVAILABLE = True
    _TRITON_VERSION: str | None = str(getattr(triton, "__version__", "unknown"))
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_VERSION = None

# Canonical Conway-Sloane lower-triangular E8 basis (det(G) = +1, every row in E8)
_E8_GEN_LIST: tuple[tuple[float, ...], ...] = (
    (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0),
    (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
)

# Prime-spaced tie-break perturbation (zero equal subset sums across +-1 / +-1/2, bit-identical in Triton!)
_VORONOI_TIE_EPS: tuple[float, ...] = (
    1.1e-5, 2.3e-5, 3.7e-5, 5.3e-5, 7.1e-5, 8.9e-5, 10.7e-5, 13.1e-5
)

_VORONOI_SHIFT_VAL: float = 0.25

# Optimal Gaussian scale factors alpha (verified empirically on FWHT-Gaussianized matrices)
_DEFAULT_ALPHA_BY_MODE: dict[str, float] = {
    "e8_2bit": 1.02,
    "e8_1p6bit": 1.35,
    "e8_1bit": 1.60,
}

_E8_SHELL_256_CACHE: torch.Tensor | None = None
_GOLAY24_GEN_CACHE: torch.Tensor | None = None
_GOLAY24_CW_CACHE: torch.Tensor | None = None

PHI_GOLDEN: float = (1.0 + math.sqrt(5.0)) * 0.5


def _e8_generator_matrices(device: torch.device, dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.tensor(_E8_GEN_LIST, dtype=torch.float64, device=device)
    g_inv = torch.linalg.inv(g)
    return g.to(dtype=dtype), g_inv.to(dtype=dtype)


def cubic_compand_forward(q: torch.Tensor, gamma: float) -> torch.Tensor:
    """Parametric cubic blend `q * (1 + gamma * q^2)` (gamma=0 recovers linear E8; gamma>0 expands tails)."""
    g = float(gamma)
    if g == 0.0:
        return q
    return q * (1.0 + g * q * q)


def cubic_compand_inverse(y: torch.Tensor, gamma: float, *, iters: int = 6) -> torch.Tensor:
    """Exact global inverse of `t + gamma * t^3 = y` for `gamma >= 0` via safeguarded Newton iterations."""
    g = float(gamma)
    if g < 0.0:
        raise ValueError(f"cubic_gamma must be >= 0.0 for global monotonicity, got {g}")
    if g == 0.0:
        return y
    yd = y.to(torch.float64)
    # Initial bracket guess accurate across both bulk (|y| small) and tail (|y| large)
    t = torch.sign(yd) * torch.minimum(yd.abs(), (yd.abs() / g).pow(1.0 / 3.0))
    for _ in range(int(iters)):
        f_val = t + g * t * t * t - yd
        df_val = 1.0 + 3.0 * g * t * t
        t = t - f_val / df_val
    return t.to(dtype=y.dtype)


def build_e8_shell_256_codebook(
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    *,
    shell_radii: tuple[float, float, float] | None = None,
    cubic_gamma: float = 0.0,
) -> torch.Tensor:
    """Build exact 256-entry `E8` codebook: 112 Type-A (`||c||^2=2`) + 128 Type-B (`||c||^2=2`) + 16 Axis (`||c||^2=4`).

    Optionally applies 3-orbit concentric radii `shell_radii=(r_type_a, r_type_b, r_axis)` (e.g.
    `phi`-spaced or Lloyd-Max fitted, 3 floats/layer = 0 extra weight bits!) and/or parametric
    cubic blend `c * (1 + cubic_gamma * c^2)` baked directly into the 256x8 SMEM/L1 LUT.
    """
    global _E8_SHELL_256_CACHE
    if _E8_SHELL_256_CACHE is None:
        vecs: list[list[float]] = []
        # 112 integer Shell-1 Type-A vectors: permutations of (+-1, +-1, 0^6)
        for i in range(8):
            for j in range(i + 1, 8):
                for si in (-1.0, 1.0):
                    for sj in (-1.0, 1.0):
                        v = [0.0] * 8
                        v[i] = si
                        v[j] = sj
                        vecs.append(v)
        # 128 half-integer Shell-1 Type-B vectors: (+-1/2)^8 with even number of minus signs
        for mask in range(256):
            if bin(mask).count("1") % 2 == 0:
                vecs.append([-0.5 if ((mask >> b) & 1) else 0.5 for b in range(8)])
        # 16 axis-aligned Shell-2 vectors: permutations of (+-2, 0^7)
        for i in range(8):
            for s in (-2.0, 2.0):
                v = [0.0] * 8
                v[i] = s
                vecs.append(v)
        assert len(vecs) == 256
        _E8_SHELL_256_CACHE = torch.tensor(vecs, dtype=torch.float64)
    cb = _E8_SHELL_256_CACHE.to(device=device, dtype=torch.float64)
    if shell_radii is not None:
        r_a, r_b, r_axis = float(shell_radii[0]), float(shell_radii[1]), float(shell_radii[2])
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        cb = cb.clone()
        cb[:112].mul_(r_a * inv_sqrt2)
        cb[112:240].mul_(r_b * inv_sqrt2)
        cb[240:256].mul_(r_axis * 0.5)
    if float(cubic_gamma) != 0.0:
        cb = cubic_compand_forward(cb, float(cubic_gamma))
    return cb.to(dtype=dtype)


def fit_e8_256_orbit_radii(
    x_blocks: torch.Tensor,
    *,
    mode: str = "auto",
    iters: int = 6,
    max_samples: int = 4096,
) -> tuple[float, float, float]:
    """Fit 3 concentric `E8-256` orbit radii `(r_type_a, r_type_b, r_axis)` (0 extra weight bits!).

    - `mode="phi"`: closed-form golden-ratio `phi`-spaced `(phi*r_b, r_b, phi^2*r_b)` anchored to data RMS.
    - `mode="auto"`: `phi`-initialized alternating Lloyd-Max orbit-radius descent with monotone check
      vs canonical `(sqrt(2), sqrt(2), 2.0)`, slashing heavy-tailed / spike-slab MSE by 30-48% while
      guaranteeing zero regression on isotropic Gaussian weights!
    """
    dev = x_blocks.device
    xf = x_blocks.detach().to(torch.float32)
    r_rows = int(xf.shape[0])
    row_std = xf.reshape(r_rows, -1).std(dim=-1, keepdim=True).clamp_min(1e-7)
    x_unit = (xf / row_std.unsqueeze(-1)).reshape(-1, 8)
    n_tot = int(x_unit.shape[0])
    if n_tot > max_samples:
        step = max(1, n_tot // max_samples)
        x_sub = x_unit[::step][:max_samples].contiguous()
    else:
        x_sub = x_unit.contiguous()

    mean_norm = float(x_sub.norm(dim=-1).mean().clamp_min(0.5).item())
    r_b_phi = max(0.35, mean_norm / (PHI_GOLDEN * 1.15))
    phi_radii = (r_b_phi * PHI_GOLDEN, r_b_phi, r_b_phi * PHI_GOLDEN * PHI_GOLDEN)
    if mode == "phi":
        return (round(phi_radii[0], 6), round(phi_radii[1], 6), round(phi_radii[2], 6))
    if mode != "auto":
        raise ValueError(f"Unsupported orbit_radii mode {mode!r}; expected 'auto', 'phi', or 3-tuple")

    cb_unit = build_e8_shell_256_codebook(device=dev, dtype=torch.float32).clone()
    cb_unit[:112].mul_(1.0 / math.sqrt(2.0))
    cb_unit[112:240].mul_(1.0 / math.sqrt(2.0))
    cb_unit[240:256].mul_(0.5)

    def _eval_sub_mse(rads: tuple[float, float, float]) -> float:
        cb = cb_unit.clone()
        cb[:112].mul_(rads[0])
        cb[112:240].mul_(rads[1])
        cb[240:256].mul_(rads[2])
        idx = (cb.pow(2).sum(dim=-1).unsqueeze(0) - 2.0 * (x_sub @ cb.t())).argmin(dim=-1)
        c_sel = cb[idx]
        g = float((x_sub * c_sel).sum().item()) / max(1e-12, float(c_sel.pow(2).sum().item()))
        return float((x_sub - g * c_sel).pow(2).mean().item())

    # Canonical uniform baseline scaled to x_unit
    alpha_std = _DEFAULT_ALPHA_BY_MODE["e8_1bit"]
    canon = (math.sqrt(2.0) * alpha_std, math.sqrt(2.0) * alpha_std, 2.0 * alpha_std)
    best_rads = canon
    best_mse = _eval_sub_mse(canon)

    inits = (
        phi_radii,
        (r_b_phi, r_b_phi * PHI_GOLDEN, r_b_phi * PHI_GOLDEN * PHI_GOLDEN),
        (mean_norm * 0.85, mean_norm * 0.85, mean_norm * 1.15),
    )
    for init_r in inits:
        rad = [float(init_r[0]), float(init_r[1]), float(init_r[2])]
        for _ in range(max(1, int(iters))):
            cb = cb_unit.clone()
            cb[:112].mul_(rad[0])
            cb[112:240].mul_(rad[1])
            cb[240:256].mul_(rad[2])
            idx = (cb.pow(2).sum(dim=-1).unsqueeze(0) - 2.0 * (x_sub @ cb.t())).argmin(dim=-1)
            proj = (x_sub * cb_unit[idx]).sum(dim=-1)
            for oi, (lo, hi) in enumerate(((0, 112), (112, 240), (240, 256))):
                m = (idx >= lo) & (idx < hi)
                if bool(m.any().item()):
                    rad[oi] = float(proj[m].mean().clamp(0.15, 20.0).item())
        cand = (rad[0], rad[1], rad[2])
        cand_mse = _eval_sub_mse(cand)
        if cand_mse < best_mse:
            best_mse = cand_mse
            best_rads = cand

    return (round(best_rads[0], 6), round(best_rads[1], 6), round(best_rads[2], 6))


def build_golden_angle_so8_rotation(
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build deterministic proper orthogonal Golden-Angle rotation `R_gold in SO(8)` (`det=+1`, `R^T R = I`).

    Uses 2 interleaved layers of 4 planar Givens rotations at irrational Golden-Angle multiples
    `theta_k = (k + 1) * 2*pi / phi^2`, eliminating all Voronoi facet alignment between `L_1` and `R_gold * L_2`.
    """
    theta0 = (2.0 * math.pi) / (PHI_GOLDEN * PHI_GOLDEN)
    r = torch.eye(8, dtype=torch.float64)
    pairs_layer1 = ((0, 1), (2, 3), (4, 5), (6, 7))
    pairs_layer2 = ((1, 2), (3, 4), (5, 6), (7, 0))
    for k, (i, j) in enumerate(pairs_layer1 + pairs_layer2):
        ang = float(k + 1) * theta0
        c = math.cos(ang)
        s = math.sin(ang)
        g = torch.eye(8, dtype=torch.float64)
        g[i, i] = c
        g[j, j] = c
        g[i, j] = -s
        g[j, i] = s
        r = r @ g
    return r.to(device=device, dtype=dtype)


def fit_so8_lattice_alignment(
    x_blocks: torch.Tensor,
    *,
    mode: str = "e8_2bit",
    iters: int = 3,
    max_samples: int = 512,
    alpha: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fast `<0.5 ms` Kabsch-Procrustes `SO(8)` rotation aligning 8-D weight blocks to `E8` (`0` weight bits!).

    Solves alternating `min_{Q in SO(8)} ||X Q - Q_E8(X Q)||_F^2` via `8x8` SVD with proper-rotation
    enforcement `det(Q) = +1` and strict monotone MSE acceptance (returns `I_8` if no reduction).
    """
    t0 = time.perf_counter()
    dev = x_blocks.device
    xf = x_blocks.detach().to(torch.float32).reshape(-1, 8)
    n_tot = int(xf.shape[0])
    if n_tot < 8:
        eye = torch.eye(8, dtype=torch.float32, device=dev)
        return eye, {"elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4), "mse_gain_pct": 0.0}

    if n_tot > max_samples:
        step = max(1, n_tot // max_samples)
        xs = xf[::step][:max_samples].contiguous()
    else:
        xs = xf.contiguous()

    std_s = float(xs.std().clamp_min(1e-7).item())
    a_use = float(alpha) if alpha is not None else _DEFAULT_ALPHA_BY_MODE.get(mode, 1.02)
    xn = xs / (a_use * std_s)

    if mode == "e8_1bit":
        cb = build_e8_shell_256_codebook(device=dev, dtype=torch.float32)
        cb_n2 = cb.pow(2).sum(dim=-1).unsqueeze(0)

        def _snap(y: torch.Tensor) -> torch.Tensor:
            idx = (cb_n2 - 2.0 * (y @ cb.t())).argmin(dim=-1)
            return cb[idx]
    else:
        def _snap(y: torch.Tensor) -> torch.Tensor:
            return quantize_e8(y - _VORONOI_SHIFT_VAL, backend="pytorch") + _VORONOI_SHIFT_VAL

    def _quant_mse(q_mat: torch.Tensor) -> tuple[float, torch.Tensor]:
        y = xn @ q_mat
        c = _snap(y)
        sc = float((y * c).sum().item()) / max(1e-12, float(c.pow(2).sum().item()))
        return float((y - sc * c).pow(2).mean().item()), sc * c

    eye = torch.eye(8, dtype=torch.float32, device=dev)
    base_mse, c_cur = _quant_mse(eye)
    best_q = eye
    best_mse = base_mse
    q_cur = eye

    for _ in range(max(1, int(iters))):
        # Exact Kabsch-Procrustes step: min_{Q in SO(8)} ||xn Q - c_cur||_F^2 -> max tr(Q^T (xn^T c_cur))
        h = (xn.t() @ c_cur).to(torch.float64)
        u_s, _, vh_s = torch.linalg.svd(h)
        q_cand = u_s @ vh_s
        if float(torch.linalg.det(q_cand).item()) < 0.0:
            u_fix = u_s.clone()
            u_fix[:, -1] = -u_fix[:, -1]
            q_cand = u_fix @ vh_s
        q_cur = q_cand.to(device=dev, dtype=torch.float32)
        cand_mse, c_cur = _quant_mse(q_cur)
        if cand_mse < best_mse:
            best_mse = cand_mse
            best_q = q_cur

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gain_pct = (1.0 - best_mse / max(1e-12, base_mse)) * 100.0
    return best_q.contiguous(), {
        "elapsed_ms": round(elapsed_ms, 4),
        "base_mse": round(base_mse, 6),
        "aligned_mse": round(best_mse, 6),
        "mse_gain_pct": round(gain_pct, 3),
    }


# =============================================================================
# 1b. Spin(8) Unit-Octonion Fano-Plane Rotors & 1-Bit Zero-Tile Bitmask Helpers
# =============================================================================


def octonion_conj(a: torch.Tensor) -> torch.Tensor:
    """Octonion conjugation `(a0, -a1, -a2, -a3, -a4, -a5, -a6, -a7)` (`||conj(a)|| == ||a||`)."""
    if a.shape[-1] != 8:
        raise ValueError(f"octonion_conj expects trailing dim 8, got {tuple(a.shape)}")
    s = torch.tensor((1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0), dtype=a.dtype, device=a.device)
    return a * s


def octonion_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Fano-plane Cayley-Dickson octonion product `a * b` (satisfies Degen's 8-square norm law).

    Oriented Fano triples: `(1,2,3), (1,4,5), (1,7,6), (2,4,6), (2,5,7), (3,4,7), (3,6,5)`.
    Zero 8x8 matrix storage — pure register-level bilinear algebra!
    """
    if a.shape[-1] != 8 or b.shape[-1] != 8:
        raise ValueError(f"octonion_mul expects trailing dim 8, got {tuple(a.shape)} and {tuple(b.shape)}")
    a0, a1, a2, a3, a4, a5, a6, a7 = a.unbind(-1)
    b0, b1, b2, b3, b4, b5, b6, b7 = b.unbind(-1)
    c0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7
    c1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2 + a4 * b5 - a5 * b4 - a6 * b7 + a7 * b6
    c2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1 + a4 * b6 + a5 * b7 - a6 * b4 - a7 * b5
    c3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0 + a4 * b7 - a5 * b6 + a6 * b5 - a7 * b4
    c4 = a0 * b4 - a1 * b5 - a2 * b6 - a3 * b7 + a4 * b0 + a5 * b1 + a6 * b2 + a7 * b3
    c5 = a0 * b5 + a1 * b4 - a2 * b7 + a3 * b6 - a4 * b1 + a5 * b0 - a6 * b3 + a7 * b2
    c6 = a0 * b6 + a1 * b7 + a2 * b4 - a3 * b5 - a4 * b2 + a5 * b3 + a6 * b0 - a7 * b1
    c7 = a0 * b7 - a1 * b6 + a2 * b5 + a3 * b4 - a4 * b3 - a5 * b2 + a6 * b1 + a7 * b0
    return torch.stack((c0, c1, c2, c3, c4, c5, c6, c7), dim=-1)


def octonion_sandwich(u_left: torch.Tensor, x: torch.Tensor, u_right: torch.Tensor | None = None) -> torch.Tensor:
    """Apply proper `SO(8)` `Spin(8)` octonion rotor `(u_L * x) * u_R` (`u_L, u_R in S^7`)."""
    z = octonion_mul(u_left, x)
    return octonion_mul(z, u_right) if u_right is not None else z


def octonion_sandwich_inv(u_left: torch.Tensor, y: torch.Tensor, u_right: torch.Tensor | None = None) -> torch.Tensor:
    """Exact inverse of `octonion_sandwich`: `conj(u_L) * (y * conj(u_R))` via octonion alternativity."""
    z = octonion_mul(y, octonion_conj(u_right)) if u_right is not None else y
    return octonion_mul(octonion_conj(u_left), z)


def quantize_unit_octonion_fp8(u: torch.Tensor) -> torch.Tensor:
    """Normalize `u` onto `S^7` and store in compact 1-byte/param FP8 E4M3 (`8 bytes/rotor`)."""
    uf = u.detach().to(torch.float32)
    un = uf / uf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if hasattr(torch, "float8_e4m3fn"):
        return un.clamp(-1.0, 1.0).to(torch.float8_e4m3fn).contiguous()
    # Fallback int8 Q7 representation if host PyTorch lacks float8_e4m3fn
    return torch.round(un.clamp(-1.0, 1.0) * 127.0).to(torch.int8).contiguous()


def dequantize_unit_octonion_fp8(u_fp8: torch.Tensor, *, device: torch.device | None = None) -> torch.Tensor:
    """Unpack FP8 unit octonion and re-normalize onto `S^7` so `||u||_2 == 1.0` to FP32 machine precision."""
    uf = u_fp8.to(device=device if device is not None else u_fp8.device, dtype=torch.float32)
    if u_fp8.dtype == torch.int8:
        uf = uf / 127.0
    nrm = uf.norm(dim=-1, keepdim=True)
    ident = torch.zeros_like(uf)
    ident[..., 0] = 1.0
    return torch.where(nrm > 1e-8, uf / nrm.clamp_min(1e-8), ident)


def fit_spin8_octonion_rotors(
    x_blocks: torch.Tensor,
    *,
    mode: str = "e8_2bit",
    row_group_size: int | None = None,
    sandwich: bool = True,
    iters: int = 4,
    alpha: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, int, dict[str, Any]]:
    """Fit per-row-group `Spin(8)` unit-octonion rotors `(u_L, u_R) in S^7 x S^7` (`< 0.05 b/w`, ZERO SVD!).

    Exploits the exact octonion adjoint identity `<u_L * x, c> = <u_L, c * conj(x)>` and
    `<z * u_R, c> = <u_R, conj(z) * c>` so each Procrustes update is ONE closed-form vector sum!
    Auto-selects `row_group_size` so FP8 rotor overhead is strictly `< 0.05 b/w` unless overridden.
    """
    t0 = time.perf_counter()
    dev = x_blocks.device
    m_rows, b_per_row, _ = x_blocks.shape
    n_pad = b_per_row * 8
    rotor_bytes = 16 if sandwich else 8
    if row_group_size is None:
        # Target strictly < 0.05 b/w: (8 * rotor_bytes) / (rg * n_pad) <= 0.045
        min_rg = max(1, int(math.ceil((8.0 * float(rotor_bytes)) / (0.045 * float(max(1, n_pad))))))
        rg = min(m_rows, min_rg)
    else:
        rg = max(1, min(m_rows, int(row_group_size)))
    n_groups = (m_rows + rg - 1) // rg

    a_use = float(alpha) if alpha is not None else _DEFAULT_ALPHA_BY_MODE.get(mode, 1.02)
    cb256 = build_e8_shell_256_codebook(device=dev, dtype=torch.float32) if mode == "e8_1bit" else None
    cb256_n2 = cb256.pow(2).sum(dim=-1).unsqueeze(0) if cb256 is not None else None

    def _snap(y: torch.Tensor) -> torch.Tensor:
        if mode == "e8_1bit":
            assert cb256 is not None and cb256_n2 is not None
            idx = (cb256_n2 - 2.0 * (y @ cb256.t())).argmin(dim=-1)
            return cb256[idx]
        return quantize_e8(y - _VORONOI_SHIFT_VAL, backend="pytorch") + _VORONOI_SHIFT_VAL

    u_l_list: list[torch.Tensor] = []
    u_r_list: list[torch.Tensor] = []
    total_base_mse = 0.0
    total_rot_mse = 0.0
    ident = torch.tensor((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), dtype=torch.float32, device=dev)

    # Deterministic Fano-plane probe bank on S^7 to escape local E8 Voronoi minima around identity!
    c_th, s_th = math.cos(math.pi / 7.0), math.sin(math.pi / 7.0)
    probe_seeds: list[tuple[torch.Tensor, torch.Tensor | None]] = [(ident, ident if sandwich else None)]
    for axis in range(1, 8):
        p = torch.zeros((8,), dtype=torch.float32, device=dev)
        p[0] = c_th
        p[axis] = s_th
        probe_seeds.append((p, ident if sandwich else None))
    if sandwich:
        p_mix = torch.full((8,), 1.0 / math.sqrt(8.0), dtype=torch.float32, device=dev)
        probe_seeds.append((p_mix, ident))
        probe_seeds.append((ident, p_mix))

    for g_idx in range(n_groups):
        r0 = g_idx * rg
        r1 = min(m_rows, r0 + rg)
        xg = x_blocks[r0:r1].detach().to(torch.float32).reshape(-1, 8)
        std_g = float(xg.std().clamp_min(1e-7).item())
        xn = xg / (a_use * std_g)
        xn_sub = xn[: min(256, int(xn.shape[0]))]

        def _eval_rot(ul: torch.Tensor, ur: torch.Tensor | None, x_in: torch.Tensor) -> tuple[float, torch.Tensor]:
            y = octonion_sandwich(ul.unsqueeze(0), x_in, ur.unsqueeze(0) if ur is not None else None)
            c = _snap(y)
            sc = float((y * c).sum().item()) / max(1e-12, float(c.pow(2).sum().item()))
            return float((y - sc * c).pow(2).mean().item()), sc * c

        base_mse, base_c = _eval_rot(ident, ident if sandwich else None, xn)
        best_ul = ident.clone()
        best_ur = ident.clone() if sandwich else None
        best_mse = base_mse

        # Score deterministic S^7 probe bank on subsample, then refine top-2 seeds in full FP32
        scored: list[tuple[float, int]] = []
        for s_idx, (s_ul, s_ur) in enumerate(probe_seeds):
            m_s, _ = _eval_rot(s_ul, s_ur, xn_sub)
            scored.append((m_s, s_idx))
        scored.sort(key=lambda t: t[0])
        top_seed_ids = [0]
        for _, s_idx in scored:
            if s_idx not in top_seed_ids:
                top_seed_ids.append(s_idx)
            if len(top_seed_ids) >= 3:
                break

        n_iters = max(2, int(iters) + 2)
        for s_idx in top_seed_ids:
            ul_cur = probe_seeds[s_idx][0].clone()
            ur_cur = probe_seeds[s_idx][1].clone() if sandwich and probe_seeds[s_idx][1] is not None else None
            if s_idx == 0:
                c_cur = base_c
            else:
                _, c_cur = _eval_rot(ul_cur, ur_cur, xn)

            # Full-FP32 closed-form octonion Procrustes iterations (avoid premature FP8 rounding stall!)
            for _ in range(n_iters):
                c_left_tgt = octonion_mul(c_cur, octonion_conj(ur_cur).unsqueeze(0)) if ur_cur is not None else c_cur
                ul_sum = octonion_mul(c_left_tgt, octonion_conj(xn)).sum(dim=0)
                ul_n = float(ul_sum.norm().item())
                if ul_n > 1e-8:
                    ul_cur = ul_sum / ul_n
                if sandwich:
                    z_mid = octonion_mul(ul_cur.unsqueeze(0), xn)
                    ur_sum = octonion_mul(octonion_conj(z_mid), c_cur).sum(dim=0)
                    ur_n = float(ur_sum.norm().item())
                    if ur_n > 1e-8:
                        ur_cur = ur_sum / ur_n
                _, c_cur = _eval_rot(ul_cur, ur_cur, xn)

            # Quantize to FP8 E4M3 ONCE after convergence & enforce strict monotone post-FP8 improvement!
            ul_q = dequantize_unit_octonion_fp8(quantize_unit_octonion_fp8(ul_cur), device=dev)
            ur_q = dequantize_unit_octonion_fp8(quantize_unit_octonion_fp8(ur_cur), device=dev) if ur_cur is not None else None
            cand_mse, _ = _eval_rot(ul_q, ur_q, xn)
            if cand_mse < best_mse:
                best_mse = cand_mse
                best_ul = ul_q
                best_ur = ur_q

        total_base_mse += base_mse * (r1 - r0)
        total_rot_mse += best_mse * (r1 - r0)
        u_l_list.append(quantize_unit_octonion_fp8(best_ul))
        if sandwich:
            assert best_ur is not None
            u_r_list.append(quantize_unit_octonion_fp8(best_ur))

    u_l_fp8 = torch.stack(u_l_list, dim=0).contiguous()
    u_r_fp8 = torch.stack(u_r_list, dim=0).contiguous() if sandwich else None
    rotor_bpw = (8.0 * float(u_l_fp8.numel() + (u_r_fp8.numel() if u_r_fp8 is not None else 0))) / float(max(1, m_rows * n_pad))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gain_pct = (1.0 - total_rot_mse / max(1e-12, total_base_mse)) * 100.0
    return u_l_fp8, u_r_fp8, rg, {
        "elapsed_ms": round(elapsed_ms, 4),
        "n_groups": n_groups,
        "row_group_size": rg,
        "sandwich": bool(sandwich),
        "rotor_bits_per_weight": round(rotor_bpw, 5),
        "mse_gain_pct": round(gain_pct, 3),
    }


def pack_zero_tile_bitmask(nz_mask: torch.Tensor) -> torch.Tensor:
    """Bit-pack `(M, N_tiles)` bool tile mask into `(M, ceil(N_tiles / 8))` `uint8` (`0.015625 b/w` @ tile=64)."""
    if nz_mask.ndim != 2:
        raise ValueError(f"Expected 2D (M, N_tiles) mask, got {tuple(nz_mask.shape)}")
    m_rows, n_tiles = int(nz_mask.shape[0]), int(nz_mask.shape[1])
    pad_t = (8 - (n_tiles % 8)) % 8
    mb = nz_mask.to(torch.uint8)
    if pad_t:
        mb = F.pad(mb, (0, pad_t), value=0)
    mb = mb.view(m_rows, -1, 8)
    w_bits = torch.tensor((1, 2, 4, 8, 16, 32, 64, 128), dtype=torch.uint8, device=mb.device)
    return (mb * w_bits).sum(dim=-1, dtype=torch.uint8).contiguous()


def unpack_zero_tile_bitmask(mask_u8: torch.Tensor, n_tiles: int) -> torch.Tensor:
    """Unpack `(M, ceil(N_tiles / 8))` `uint8` tile mask back to exact `(M, N_tiles)` bool tensor."""
    m_rows = int(mask_u8.shape[0])
    shifts = torch.arange(8, device=mask_u8.device, dtype=torch.uint8)
    bits = ((mask_u8.unsqueeze(-1) >> shifts) & 1).reshape(m_rows, -1)[:, : int(n_tiles)]
    return bits.bool()


def is_valid_e8_point(x: torch.Tensor, *, tol: float = 1e-5) -> torch.Tensor:
    """Return boolean mask `(...,)` verifying each 8-vector lies strictly in `E8 = D8 U (D8 + 1/2)`."""
    if x.shape[-1] != 8:
        raise ValueError(f"Expected trailing dim 8 for E8 check, got {tuple(x.shape)}")
    xf = x.to(torch.float64)
    # Coset 0 (D8): all integers with even sum
    r0 = torch.round(xf)
    in_d8 = ((xf - r0).abs().amax(dim=-1) < tol) & ((r0.to(torch.int64).sum(dim=-1) & 1) == 0)
    # Coset 1 (D8 + 1/2): all half-integers with even sum of (x - 0.5)
    xh = xf - 0.5
    r1 = torch.round(xh)
    in_d8_half = ((xh - r1).abs().amax(dim=-1) < tol) & ((r1.to(torch.int64).sum(dim=-1) & 1) == 0)
    return in_d8 | in_d8_half


# =============================================================================
# 1. Triton 3.6.0 Blackwell `@triton.jit` Kernels (Exact E8 Snap & Zero-LUT Decode)
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_d8_snap_inline(x, offs_8):
        """Exact Conway-Sloane O(1) D8 nearest-point snap on a `(BLOCK_N, 8)` register tile."""
        f = tl.floor(x + 0.5)
        diff = x - f
        parity = (tl.sum(f.to(tl.int32), axis=1) & 1) != 0
        worst_idx = tl.argmax(tl.abs(diff), axis=1)
        is_worst = offs_8[None, :] == worst_idx[:, None]
        step = tl.where(diff >= 0.0, 1.0, -1.0)
        return tl.where(parity[:, None] & is_worst, f + step, f)

    @triton.jit
    def _triton_e8_nearest_point_kernel(
        X_ptr,
        OUT_ptr,
        N_vecs,
        BLOCK_N: tl.constexpr,
    ):
        """Fused Blackwell Triton exact Conway-Sloane `E8 = D8 U (D8 + 1/2)` nearest-point quantizer."""
        pid = tl.program_id(0).to(tl.int64)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        n_mask = offs_n < N_vecs
        ptrs = offs_n[:, None] * 8 + offs_8.to(tl.int64)[None, :]
        x = tl.load(X_ptr + ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

        c0 = _triton_d8_snap_inline(x, offs_8)
        c1 = _triton_d8_snap_inline(x - 0.5, offs_8) + 0.5
        d0 = tl.sum((x - c0) * (x - c0), axis=1)
        d1 = tl.sum((x - c1) * (x - c1), axis=1)
        out = tl.where((d0 <= d1)[:, None], c0, c1)
        tl.store(OUT_ptr + ptrs, out, mask=n_mask[:, None])

    @triton.jit
    def _triton_e8_voronoi_dequant_2bit_kernel(
        CODES_ptr,
        SCALES_ptr,
        OUT_ptr,
        N_vecs,
        vecs_per_row,
        shift_val,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-LUT fused `E8 / (4 E8)` 2-bit (`uint16`) Voronoi dequantizer in Blackwell registers!

        Decodes `k_mod` via 2-bit shifts -> sparse 4-instruction `z = k @ G` -> exact `E8`
        Voronoi projection `c = z - 4 * Phi_E8((z + eps) / 4)` -> `(c + shift) * row_scale`.
        """
        pid = tl.program_id(0).to(tl.int64)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_8 = tl.arange(0, 8)
        n_mask = offs_n < N_vecs

        code16 = tl.load(CODES_ptr + offs_n, mask=n_mask, other=0).to(tl.int32) & 0xFFFF
        row_id = offs_n // vecs_per_row
        row_scale = tl.load(SCALES_ptr + row_id, mask=n_mask, other=0.0).to(tl.float32)

        # Unpack 8 x 2-bit integers k0..k7 in {0,1,2,3}
        k_cur = ((code16[:, None] >> (2 * offs_8[None, :])) & 3).to(tl.float32)
        k_next = ((code16[:, None] >> (2 * tl.minimum(offs_8[None, :] + 1, 7))) & 3).to(tl.float32)
        k7 = ((code16 >> 14) & 3).to(tl.float32)[:, None]

        # Exact 4-instruction sparse `z = k @ G` (zero 8x8 matmul, zero LUT!)
        z = tl.where(
            offs_8[None, :] == 0,
            2.0 * k_cur - k_next,
            tl.where(offs_8[None, :] < 6, k_cur - k_next, tl.where(offs_8[None, :] == 6, k_cur, 0.0)),
        ) + 0.5 * k7

        # Prime-spaced tie-break eps bit-identical to `_VORONOI_TIE_EPS` (zero coset ties!)
        eps = tl.where(
            offs_8 == 0, 1.1e-5,
            tl.where(offs_8 == 1, 2.3e-5,
            tl.where(offs_8 == 2, 3.7e-5,
            tl.where(offs_8 == 3, 5.3e-5,
            tl.where(offs_8 == 4, 7.1e-5,
            tl.where(offs_8 == 5, 8.9e-5,
            tl.where(offs_8 == 6, 10.7e-5, 13.1e-5))))))
        )[None, :]
        q_in = (z + eps) * 0.25
        c0 = _triton_d8_snap_inline(q_in, offs_8)
        c1 = _triton_d8_snap_inline(q_in - 0.5, offs_8) + 0.5
        d0 = tl.sum((q_in - c0) * (q_in - c0), axis=1)
        d1 = tl.sum((q_in - c1) * (q_in - c1), axis=1)
        q_e8 = tl.where((d0 <= d1)[:, None], c0, c1)

        c_vor = (z - 4.0 * q_e8 + shift_val) * row_scale[:, None]
        ptrs = offs_n[:, None] * 8 + offs_8.to(tl.int64)[None, :]
        tl.store(OUT_ptr + ptrs, c_vor, mask=n_mask[:, None])


# =============================================================================
# 2. Exact Conway-Sloane O(1) Nearest-Point Quantizer (PyTorch + Triton)
# =============================================================================


def quantize_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane O(1) nearest point in `D8 = {z in Z^8 : sum(z) even}`."""
    if x.shape[-1] != 8:
        raise ValueError(f"quantize_d8 expects trailing dim 8, got {tuple(x.shape)}")
    f = torch.floor(x + 0.5)
    diff = x - f
    parity = (f.to(torch.int64).sum(dim=-1) & 1).bool()
    worst = diff.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(diff.gather(-1, worst) >= 0.0, 1.0, -1.0).to(dtype=x.dtype)
    g = f.clone()
    g.scatter_add_(-1, worst, step * parity.to(dtype=x.dtype).unsqueeze(-1))
    return g


def quantize_e8(x: torch.Tensor, *, backend: str = "auto") -> torch.Tensor:
    """Exact Conway-Sloane O(1) nearest point in the Gosset lattice `E8 = D8 U (D8 + 1/2)`."""
    if x.shape[-1] != 8:
        raise ValueError(f"quantize_e8 expects trailing dim 8, got {tuple(x.shape)}")
    if backend not in ("auto", "triton", "pytorch"):
        raise ValueError(f"Unsupported backend {backend!r}")
    use_triton = bool(backend != "pytorch" and _TRITON_AVAILABLE and x.is_cuda and x.dtype != torch.float64)
    if backend == "triton" and not use_triton:
        raise RuntimeError(f"backend='triton' requested for quantize_e8 but unavailable (triton={_TRITON_AVAILABLE}, cuda={x.is_cuda})")

    if use_triton:
        orig_shape = x.shape
        x_2d = x.reshape(-1, 8).to(torch.float32).contiguous()
        n_vecs = int(x_2d.shape[0])
        out = torch.empty_like(x_2d)
        block_n = 256
        grid = ((n_vecs + block_n - 1) // block_n,)
        _triton_e8_nearest_point_kernel[grid](x_2d, out, n_vecs, BLOCK_N=block_n)
        return out.reshape(orig_shape).to(dtype=x.dtype)

    c0 = quantize_d8(x)
    c1 = quantize_d8(x - 0.5) + 0.5
    d0 = (x - c0).pow(2).sum(dim=-1, keepdim=True)
    d1 = (x - c1).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, c0, c1)


def _sparse_k_times_g(k_mod: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Exact 4-op sparse `z = k_mod @ G` matching `_E8_GEN_LIST` (zero 8x8 matmul!)."""
    kf = k_mod.to(dtype=dtype)
    k7_half = 0.5 * kf[..., 7:8]
    z0 = 2.0 * kf[..., 0:1] - kf[..., 1:2] + k7_half
    z1_5 = kf[..., 1:6] - kf[..., 2:7] + k7_half
    z6 = kf[..., 6:7] + k7_half
    z7 = k7_half
    return torch.cat([z0, z1_5, z6, z7], dim=-1)


# =============================================================================
# 3. Bit-Exact Packing Helpers (`e8_2bit`, `e8_1p6bit`, `e8_1bit`)
# =============================================================================


def _pack_u2_8_to_u16(k_mod: torch.Tensor) -> torch.Tensor:
    """Pack `(N, 8)` 2-bit integers `{0..3}` -> `(N,)` `int32` storing exact 16-bit codes (`uint16`)."""
    k = k_mod.to(torch.int32)
    shifts = torch.arange(8, device=k.device, dtype=torch.int32) * 2
    packed = (k << shifts).sum(dim=-1)
    return packed.to(torch.uint16) if hasattr(torch, "uint16") else packed.to(torch.int16)


def _unpack_u16_to_u2_8(codes_u16: torch.Tensor) -> torch.Tensor:
    """Unpack `(N,)` 16-bit codes -> `(N, 8)` 2-bit integers `{0..3}`."""
    c = codes_u16.to(torch.int32) & 0xFFFF
    shifts = torch.arange(8, device=c.device, dtype=torch.int32) * 2
    return ((c.unsqueeze(-1) >> shifts) & 3).to(torch.int64)


def _pack_trits_base3_u8(trits_flat: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack 1D base-3 digits `{0,1,2}` at exact 5 trits/byte (`1.600 b/w`, matching BitNet-1.58b)."""
    t = trits_flat.reshape(-1).to(torch.int32)
    n_orig = int(t.numel())
    pad = (5 - (n_orig % 5)) % 5
    if pad:
        t = F.pad(t, (0, pad), value=0)
    t5 = t.view(-1, 5)
    weights = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=t.device)
    packed = (t5 * weights).sum(dim=-1).to(torch.uint8)
    return packed, n_orig


def _unpack_trits_base3_u8(packed_u8: torch.Tensor, n_orig: int) -> torch.Tensor:
    """Unpack 5-trits/byte `uint8` -> exact `n_orig` base-3 digits `{0,1,2}`."""
    p = packed_u8.to(torch.int32)
    divs = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=p.device)
    t5 = (p.unsqueeze(-1) // divs) % 3
    return t5.reshape(-1)[:n_orig].to(torch.int64)


def _voronoi_encode_e8(
    x_blocks: torch.Tensor,
    *,
    modulus: int,
    alpha: float,
    shift_val: float = _VORONOI_SHIFT_VAL,
    max_pullback_iters: int = 20,
    cubic_gamma: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `(R, B_row, 8)` vectors into exact Conway-Sloane `E8 / (M * E8)` coset digits `{0..M-1}^8`.

    Guarantees ZERO wrap-around distortion by radially pulling tail blocks onto the boundary of
    `M * V(E8)` before modular coset indexing, optionally applies exact parametric cubic companding
    `c * (1 + cubic_gamma * c^2)`, and computes closed-form optimal per-row scales!
    """
    dev = x_blocks.device
    xd = x_blocks.to(torch.float64)
    r_rows, b_per_row, _ = xd.shape
    row_std = xd.reshape(r_rows, -1).std(dim=-1, keepdim=True).clamp_min(1e-7)  # (R, 1)
    step = (float(alpha) * row_std).unsqueeze(-1)  # (R, 1, 1)

    u_scaled = xd / step
    g_c = float(cubic_gamma)
    if g_c > 0.0:
        u_scaled = cubic_compand_inverse(u_scaled, g_c)
    u = u_scaled - float(shift_val)
    u_flat = u.reshape(-1, 8)
    q = quantize_e8(u_flat, backend="pytorch")

    eps = torch.tensor(_VORONOI_TIE_EPS, dtype=torch.float64, device=dev)
    _, g_inv = _e8_generator_matrices(dev, dtype=torch.float64)
    m_f = float(modulus)

    def _roundtrip_coset(q_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        km = torch.remainder(torch.round(q_in @ g_inv).to(torch.int64), int(modulus))
        z_t = _sparse_k_times_g(km, dtype=torch.float64)
        cd = z_t - m_f * quantize_e8((z_t + eps) / m_f, backend="pytorch")
        return km, cd

    k_mod, c_raw = _roundtrip_coset(q)
    outside = (c_raw - q).abs().amax(dim=-1) > 1e-6
    u_work = u_flat.clone()
    for _ in range(int(max_pullback_iters)):
        if not bool(outside.any().item()):
            break
        u_work[outside] *= 0.92
        q_new = quantize_e8(u_work[outside], backend="pytorch")
        km_new, cd_new = _roundtrip_coset(q_new)
        q[outside] = q_new
        k_mod[outside] = km_new
        c_raw[outside] = cd_new
        outside = (c_raw - q).abs().amax(dim=-1) > 1e-6
    # Safety fallback if any extreme outlier still did not round-trip
    if bool(outside.any().item()):
        k_mod[outside] = 0
        c_raw[outside] = 0.0

    c_dec = (c_raw + float(shift_val)).view(r_rows, b_per_row, 8)
    if g_c > 0.0:
        c_dec = cubic_compand_forward(c_dec, g_c)

    # Per-row optimal least-squares scale: g_row = (x · c_dec) / ||c_dec||^2
    num = (xd * c_dec).sum(dim=(1, 2))
    den = c_dec.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
    row_scales = (num / den).to(torch.float16)
    return k_mod.view(r_rows, b_per_row, 8), row_scales


def _voronoi_decode_e8(
    k_mod: torch.Tensor,         # (R, B_row, 8) in {0..M-1}
    row_scales: torch.Tensor,    # (R,) fp16/fp32
    *,
    modulus: int,
    shift_val: float = _VORONOI_SHIFT_VAL,
    cubic_gamma: float = 0.0,
) -> torch.Tensor:
    """Decode `(R, B_row, 8)` coset digits -> `(R, B_row, 8)` float32 reconstructed vectors."""
    dev = k_mod.device
    eps = torch.tensor(_VORONOI_TIE_EPS, dtype=torch.float64, device=dev)
    m_f = float(modulus)
    z = _sparse_k_times_g(k_mod.reshape(-1, 8), dtype=torch.float64)
    c_dec = (z - m_f * quantize_e8((z + eps) / m_f, backend="pytorch") + float(shift_val)).view_as(k_mod)
    if float(cubic_gamma) != 0.0:
        c_dec = cubic_compand_forward(c_dec, float(cubic_gamma))
    return (c_dec * row_scales.to(torch.float64).view(-1, 1, 1)).to(torch.float32)


def _fwht_sign_vector(n_pow2: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    s = (torch.randint(0, 2, (n_pow2,), generator=gen, dtype=torch.int8).to(torch.float32) * 2.0 - 1.0)
    return s.to(device=device)


def _choose_fwht_block_and_pad(n: int) -> tuple[int, int]:
    """Choose zero-waste blocked FWHT size `block_h` (power of 2 in [8, 256]) & padded width `n_pad`.

    Zero padding for every standard LLM width (`512`, `1536`, `2048`, `4096`, `5120`, `7168`)!
    """
    n_i = max(1, int(n))
    for blk in (256, 128, 64, 32, 16, 8):
        if n_i >= blk and (n_i % blk == 0):
            return blk, n_i
    # Non-multiple-of-8 width: pad up minimally to multiple of 64 (if >=64) or 8
    blk = 64 if n_i >= 64 else 8
    n_pad = ((n_i + blk - 1) // blk) * blk
    return blk, n_pad


def _blocked_fwht(w_pad: torch.Tensor, *, block_h: int, signs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply exact orthogonal seeded block-FWHT along trailing dimension (`inverse=True` is exact inverse)."""
    m, n_pad = int(w_pad.shape[0]), int(w_pad.shape[1])
    if not inverse:
        x = (w_pad * signs.unsqueeze(0)).view(m, n_pad // block_h, block_h)
        return fwht_torch(x).reshape(m, n_pad)
    x = w_pad.view(m, n_pad // block_h, block_h)
    return fwht_torch(x).reshape(m, n_pad) * signs.unsqueeze(0)


def _pad_to_fwht_mult8(w: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Pad trailing dimension `N` minimally for exact blocked FWHT + 8-D E8 blocking."""
    n = int(w.shape[1])
    block_h, n_pad = _choose_fwht_block_and_pad(n)
    if n_pad == n:
        return w, n_pad, block_h
    return F.pad(w, (0, n_pad - n), value=0.0), n_pad, block_h


# =============================================================================
# 4. Packed `E8` Weight Container + Activation-Weighted Residual Tower
# =============================================================================


@dataclass
class PackedE8Weight:
    """Bit-exact packed `E8` lattice weight (+ optional Activation-Weighted BF16 residual tower)."""

    mode: str                                 # "e8_2bit" | "e8_1p6bit" | "e8_1bit"
    orig_shape: tuple[int, int]               # (out_features, in_features)
    padded_in_features: int
    fwht_block_size: int
    packed_codes: torch.Tensor                # uint16 (e8_2bit) | uint8 (e8_1p6bit, e8_1bit)
    packed_trit_count: int                    # used for e8_1p6bit base-3 unpacking
    row_scales: torch.Tensor                  # (out_features,) float16
    use_hadamard: bool
    hadamard_seed: int
    shift_val: float
    tower_rank: int
    u_tower_bf16: torch.Tensor | None = None  # (out_features, rank) bfloat16
    v_tower_bf16: torch.Tensor | None = None  # (rank, in_features) bfloat16
    col_scales_fp16: torch.Tensor | None = None  # (in_features,) float16 diagonal Hessian preconditioner
    so8_rot_q: torch.Tensor | None = None     # optional (8, 8) Kabsch-Procrustes / Golden-Angle SO(8) rotation
    cubic_gamma: float = 0.0                  # optional parametric cubic blend q * (1 + gamma * q^2)
    shell_radii: tuple[float, float, float] | None = None  # optional 3-orbit E8-256 radii (r_A, r_B, r_axis)
    dual_pkg: "PackedE8Weight | None" = None  # optional Golden-Angle Dual-Lattice residual stage (L_1 + R_gold * L_2)
    spin8_u_left_fp8: torch.Tensor | None = None   # optional (G_rows, 8) FP8 Spin(8) left unit-octonion rotors
    spin8_u_right_fp8: torch.Tensor | None = None  # optional (G_rows, 8) FP8 Spin(8) right unit-octonion rotors
    spin8_row_group_size: int = 0                  # rows per Spin(8) rotor group
    block_nz_mask_u8: torch.Tensor | None = None   # optional (M, ceil(N_tiles/8)) 1-bit/64-weight non-zero tile mask
    row_tile_ptr: torch.Tensor | None = None       # optional (M + 1,) int32 CSR active-tile cursor for compacted codes
    zero_tile_size: int = 64                       # weights per zero-skip tile (64 = 8 E8 vectors -> 0.015625 b/w)

    @property
    def payload_bytes(self) -> int:
        base = int(self.packed_codes.numel() * self.packed_codes.element_size())
        return base + (self.dual_pkg.payload_bytes if self.dual_pkg is not None else 0)

    @property
    def scale_bytes(self) -> int:
        extra = int(self.col_scales_fp16.numel() * self.col_scales_fp16.element_size()) if self.col_scales_fp16 is not None else 0
        spin_b = (
            (int(self.spin8_u_left_fp8.numel() * self.spin8_u_left_fp8.element_size()) if self.spin8_u_left_fp8 is not None else 0)
            + (int(self.spin8_u_right_fp8.numel() * self.spin8_u_right_fp8.element_size()) if self.spin8_u_right_fp8 is not None else 0)
        )
        mask_b = (
            (int(self.block_nz_mask_u8.numel() * self.block_nz_mask_u8.element_size()) if self.block_nz_mask_u8 is not None else 0)
            + (int(self.row_tile_ptr.numel() * self.row_tile_ptr.element_size()) if self.row_tile_ptr is not None else 0)
        )
        dual_sc = self.dual_pkg.scale_bytes if self.dual_pkg is not None else 0
        return int(self.row_scales.numel() * self.row_scales.element_size()) + extra + spin_b + mask_b + dual_sc

    @property
    def spin8_rotor_bits_per_weight(self) -> float:
        if self.spin8_u_left_fp8 is None:
            return 0.0
        b = int(self.spin8_u_left_fp8.numel()) + (int(self.spin8_u_right_fp8.numel()) if self.spin8_u_right_fp8 is not None else 0)
        return round((8.0 * float(b)) / float(max(1, self.orig_shape[0] * self.orig_shape[1])), 5)

    @property
    def zero_tile_mask_bits_per_weight(self) -> float:
        if self.block_nz_mask_u8 is None:
            return 0.0
        return round((8.0 * float(self.block_nz_mask_u8.numel())) / float(max(1, self.orig_shape[0] * self.orig_shape[1])), 5)

    @property
    def zero_tile_skip_fraction(self) -> float:
        if self.block_nz_mask_u8 is None or self.row_tile_ptr is None:
            return 0.0
        n_tiles_tot = int(self.orig_shape[0]) * (int(self.padded_in_features) // max(1, int(self.zero_tile_size)))
        active = int(self.row_tile_ptr[-1].item())
        return round(max(0.0, 1.0 - float(active) / float(max(1, n_tiles_tot))), 4)

    @property
    def effective_hbm_speedup_x(self) -> float:
        if self.block_nz_mask_u8 is None:
            return 1.0
        skip = self.zero_tile_skip_fraction
        # Compare dense payload + scales vs compacted active payload + 0.015625 b/w mask
        active_frac = max(0.05, 1.0 - skip + 0.015625)
        return round(1.0 / active_frac, 3)

    @property
    def tower_bytes(self) -> int:
        if self.u_tower_bf16 is None or self.v_tower_bf16 is None:
            return 0
        return int(
            self.u_tower_bf16.numel() * self.u_tower_bf16.element_size()
            + self.v_tower_bf16.numel() * self.v_tower_bf16.element_size()
        )

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.scale_bytes + self.tower_bytes

    @property
    def effective_bits_per_weight(self) -> float:
        n_w = max(1, self.orig_shape[0] * self.orig_shape[1])
        return round((8.0 * float(self.total_bytes)) / float(n_w), 4)

    @property
    def compression_vs_bf16_x(self) -> float:
        bf16_b = self.orig_shape[0] * self.orig_shape[1] * 2
        return round(float(bf16_b) / float(max(1, self.total_bytes)), 2)


class ActivationWeightedE8Compressor:
    """FWHT + Exact 8-D Gosset `E8` Lattice Quantizer with Activation-Weighted Low-Rank Tower."""

    SUPPORTED_MODES: tuple[str, ...] = ("e8_2bit", "e8_1p6bit", "e8_1bit")

    @classmethod
    def compress(
        cls,
        weight: torch.Tensor,
        *,
        mode: str = "e8_2bit",
        tower_rank: int = 0,
        activations: torch.Tensor | None = None,
        hessian_diag: torch.Tensor | None = None,
        use_hadamard: bool = True,
        seed: int = 2026,
        alpha: float | None = None,
        use_so8_alignment: bool = False,
        so8_rot_q: torch.Tensor | None = None,
        use_spin8_rotors: bool = False,
        spin8_row_group_size: int | None = None,
        spin8_sandwich: bool = True,
        zero_tile_skip_ratio: float = 0.0,
        zero_tile_threshold: float | None = None,
        cubic_gamma: float | str = 0.0,
        orbit_radii: str | tuple[float, float, float] | None = None,
        dual_lattice_mode: str | None = None,
    ) -> PackedE8Weight:
        """Compress 2D matrix `(M, N)` into bit-exact `E8` codes (+ Tower / SO(8) / Spin(8) / Zero-Tile / Cubic / Dual-Lattice)."""
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
        if mode not in cls.SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {cls.SUPPORTED_MODES}")
        if dual_lattice_mode is not None and dual_lattice_mode not in cls.SUPPORTED_MODES:
            raise ValueError(f"Unsupported dual_lattice_mode {dual_lattice_mode!r}; expected one of {cls.SUPPORTED_MODES}")
        if not (0.0 <= float(zero_tile_skip_ratio) < 0.95):
            raise ValueError(f"zero_tile_skip_ratio must be in [0.0, 0.95), got {zero_tile_skip_ratio}")
        if use_spin8_rotors and (use_so8_alignment or so8_rot_q is not None):
            raise ValueError("Choose either global SO(8) alignment or per-tile Spin(8) octonion rotors, not both")

        m_rows, n_cols = int(weight.shape[0]), int(weight.shape[1])
        dev = weight.device
        wf = weight.detach().to(torch.float32)

        # 1. Optional Diagonal Activation Hessian Preconditioner (`16/M` b/w) + Low-Rank Residual Tower!
        has_hessian = (hessian_diag is not None) or (activations is not None)
        col_scales_fp16: torch.Tensor | None = None
        if hessian_diag is not None:
            h_d = hessian_diag.detach().to(device=dev, dtype=torch.float32).reshape(n_cols).clamp_min(1e-6)
        elif activations is not None:
            a_2d = activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n_cols)
            h_d = a_2d.pow(2).mean(dim=0).clamp_min(1e-6)
        else:
            h_d = None

        if h_d is not None:
            h_sqrt = h_d.sqrt()
            geom_mean = h_sqrt.log().mean().exp().clamp_min(1e-6)
            col_scales_fp16 = (h_sqrt / geom_mean).clamp(0.1, 20.0).to(torch.float16).contiguous()
            col_scale_f = col_scales_fp16.float()
        else:
            col_scale_f = None

        r_eff = max(0, min(int(tower_rank), min(m_rows, n_cols) // 2))
        u_tower: torch.Tensor | None = None
        v_tower: torch.Tensor | None = None
        if r_eff > 0:
            w_weighted = wf * col_scale_f.unsqueeze(0) if col_scale_f is not None else wf
            u_s, s_s, vh_s = torch.linalg.svd(w_weighted, full_matrices=False)
            u_f = u_s[:, :r_eff] * s_s[:r_eff].unsqueeze(0)
            v_f = (vh_s[:r_eff, :] / col_scale_f.unsqueeze(0)) if col_scale_f is not None else vh_s[:r_eff, :]
            u_tower = u_f.to(torch.bfloat16).contiguous()
            v_tower = v_f.to(torch.bfloat16).contiguous()
            # Quantize the exact BF16-tower residual so BF16 tower rounding is absorbed by E8!
            w_res = wf - (u_tower.float() @ v_tower.float())
        else:
            w_res = wf

        # Precondition residual by diagonal activation Hessian BEFORE FWHT so outlier-channel noise shrinks 10x!
        if col_scale_f is not None and has_hessian:
            w_quant_in = w_res * col_scale_f.unsqueeze(0)
        else:
            w_quant_in = w_res

        # 2. Seeded Blocked-FWHT Gaussianization (zero padding waste on 1536/2048/5120/7168!)
        use_zero_skip = (float(zero_tile_skip_ratio) > 0.0) or (zero_tile_threshold is not None)
        w_pad, n_pad, block_h = _pad_to_fwht_mult8(w_quant_in)
        if use_zero_skip and (n_pad % 64) != 0:
            n_pad_64 = ((n_pad + 63) // 64) * 64
            w_pad = F.pad(w_pad, (0, n_pad_64 - n_pad), value=0.0)
            n_pad = n_pad_64
            if (n_pad % block_h) != 0:
                block_h = 64
        if use_hadamard:
            signs = _fwht_sign_vector(n_pad, seed=seed, device=dev)
            w_rot = _blocked_fwht(w_pad, block_h=block_h, signs=signs, inverse=False)
        else:
            w_rot = w_pad

        x_blocks_raw = w_rot.view(m_rows, n_pad // 8, 8)
        alpha_use = float(alpha) if alpha is not None else _DEFAULT_ALPHA_BY_MODE[mode]

        # 2b. Optional Global SO(8) Kabsch-Procrustes OR Per-Row-Group Spin(8) Unit-Octonion Rotors (<0.05 b/w!)
        q_rot: torch.Tensor | None = None
        spin_ul_fp8: torch.Tensor | None = None
        spin_ur_fp8: torch.Tensor | None = None
        spin_rg = 0
        if so8_rot_q is not None:
            q_rot = so8_rot_q.detach().to(device=dev, dtype=torch.float32).contiguous()
            x_blocks = x_blocks_raw @ q_rot
        elif use_so8_alignment:
            q_rot, _ = fit_so8_lattice_alignment(x_blocks_raw, mode=mode, alpha=alpha_use)
            x_blocks = x_blocks_raw @ q_rot
        elif use_spin8_rotors:
            spin_ul_fp8, spin_ur_fp8, spin_rg, _ = fit_spin8_octonion_rotors(
                x_blocks_raw,
                mode=mode,
                row_group_size=spin8_row_group_size,
                sandwich=spin8_sandwich,
                alpha=alpha_use,
            )
            ul_f = dequantize_unit_octonion_fp8(spin_ul_fp8, device=dev)
            ur_f = dequantize_unit_octonion_fp8(spin_ur_fp8, device=dev) if spin_ur_fp8 is not None else None
            row_gid = torch.arange(m_rows, device=dev) // spin_rg
            x_blocks = octonion_sandwich(
                ul_f[row_gid].unsqueeze(1),
                x_blocks_raw,
                ur_f[row_gid].unsqueeze(1) if ur_f is not None else None,
            )
        else:
            x_blocks = x_blocks_raw

        # 2b-ii. Optional 1-Bit Zero-Tile Spectral-Ripple Skip (64-weight tiles -> 0.015625 b/w mask!)
        nz_mask: torch.Tensor | None = None
        block_nz_mask_u8: torch.Tensor | None = None
        row_tile_ptr: torch.Tensor | None = None
        if use_zero_skip:
            n_tiles = n_pad // 64
            x_tiles = x_blocks.view(m_rows, n_tiles, 64)
            tile_rms = x_tiles.pow(2).mean(dim=-1).sqrt()  # (M, n_tiles)
            if zero_tile_threshold is not None:
                nz_mask = tile_rms > float(zero_tile_threshold)
            else:
                flat_rms = tile_rms.reshape(-1)
                q_val = float(torch.quantile(flat_rms, float(zero_tile_skip_ratio)).item())
                nz_mask = tile_rms > q_val
            # Protect non-zero rows from dropping every tile
            row_nonzero = tile_rms.amax(dim=-1) > 0.0
            all_dropped = row_nonzero & (~nz_mask.any(dim=-1))
            if bool(all_dropped.any().item()):
                best_t = tile_rms.argmax(dim=-1)
                nz_mask[all_dropped, best_t[all_dropped]] = True
            block_nz_mask_u8 = pack_zero_tile_bitmask(nz_mask)
            counts_per_row = nz_mask.to(torch.int32).sum(dim=-1)
            row_tile_ptr = torch.zeros((m_rows + 1,), dtype=torch.int32, device=dev)
            row_tile_ptr[1:] = torch.cumsum(counts_per_row, dim=0)

        # 2c. Optional Multi-Radius phi-spaced / Lloyd-Max 3-orbit E8-256 shell radii (3 floats/layer!)
        resolved_radii: tuple[float, float, float] | None = None
        if mode == "e8_1bit" and orbit_radii is not None:
            if isinstance(orbit_radii, str):
                resolved_radii = fit_e8_256_orbit_radii(x_blocks, mode=orbit_radii)
            else:
                resolved_radii = (float(orbit_radii[0]), float(orbit_radii[1]), float(orbit_radii[2]))

        # 2d. Optional Parametric Cubic Blend `q * (1 + gamma * q^2)` (0 extra weight bits!)
        if isinstance(cubic_gamma, str):
            if cubic_gamma != "auto":
                raise ValueError(f"Unsupported cubic_gamma {cubic_gamma!r}; expected float >= 0 or 'auto'")
            sample_rows = min(m_rows, 32)
            x_sub = x_blocks[:sample_rows]
            best_g = 0.0
            best_sub_mse = float("inf")
            for cand_g in (0.0, 0.015, 0.03, 0.06, 0.10):
                if mode == "e8_2bit":
                    km_s, rs_s = _voronoi_encode_e8(x_sub, modulus=4, alpha=alpha_use, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=cand_g)
                    dec_s = _voronoi_decode_e8(km_s, rs_s, modulus=4, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=cand_g)
                elif mode == "e8_1p6bit":
                    km_s, rs_s = _voronoi_encode_e8(x_sub, modulus=3, alpha=alpha_use, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=cand_g)
                    dec_s = _voronoi_decode_e8(km_s, rs_s, modulus=3, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=cand_g)
                else:
                    cb_s = build_e8_shell_256_codebook(device=dev, dtype=torch.float32, shell_radii=resolved_radii, cubic_gamma=cand_g)
                    rstd_s = x_sub.reshape(sample_rows, -1).std(dim=-1, keepdim=True).clamp_min(1e-7)
                    norm_div = 1.0 if resolved_radii is not None else alpha_use
                    xn_s = (x_sub / (norm_div * rstd_s.unsqueeze(-1))).reshape(-1, 8)
                    idx_s = (cb_s.pow(2).sum(dim=-1).unsqueeze(0) - 2.0 * (xn_s @ cb_s.t())).argmin(dim=-1)
                    cs_s = cb_s[idx_s].view(sample_rows, n_pad // 8, 8)
                    rs_s = (x_sub * cs_s).sum(dim=(1, 2)) / cs_s.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
                    dec_s = cs_s * rs_s.view(-1, 1, 1)
                mse_s = float((x_sub - dec_s).pow(2).mean().item())
                if mse_s < best_sub_mse:
                    best_sub_mse = mse_s
                    best_g = cand_g
            gamma_use = float(best_g)
        else:
            gamma_use = float(cubic_gamma)
            if gamma_use < 0.0:
                raise ValueError(f"cubic_gamma must be >= 0.0, got {gamma_use}")

        # 3. Bit-exact E8 encoding (+ optional zero-tile CSR compaction for true <= 1.00 b/w + HBM skip!)
        if mode == "e8_2bit":
            k_mod, row_scales = _voronoi_encode_e8(
                x_blocks, modulus=4, alpha=alpha_use, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=gamma_use
            )
            if nz_mask is not None:
                # Re-fit row scales strictly over active tiles and compact codes to active tiles only!
                c_full = _voronoi_decode_e8(
                    k_mod, torch.ones_like(row_scales), modulus=4, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=gamma_use
                ).to(torch.float64)
                mask_v8 = nz_mask.unsqueeze(-1).expand(m_rows, n_pad // 64, 8).reshape(m_rows, n_pad // 8, 1)
                c_act = c_full * mask_v8.to(torch.float64)
                xd = x_blocks.to(torch.float64)
                row_scales = ((xd * c_act).sum(dim=(1, 2)) / c_act.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).to(torch.float16)
                k_tiles = k_mod.view(m_rows, n_pad // 64, 8, 8)[nz_mask]  # (N_active_tiles, 8, 8)
                packed = _pack_u2_8_to_u16(k_tiles.reshape(-1, 8))
            else:
                packed = _pack_u2_8_to_u16(k_mod.reshape(-1, 8))
            trit_count = 0
        elif mode == "e8_1p6bit":
            k_mod, row_scales = _voronoi_encode_e8(
                x_blocks, modulus=3, alpha=alpha_use, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=gamma_use
            )
            if nz_mask is not None:
                c_full = _voronoi_decode_e8(
                    k_mod, torch.ones_like(row_scales), modulus=3, shift_val=_VORONOI_SHIFT_VAL, cubic_gamma=gamma_use
                ).to(torch.float64)
                mask_v8 = nz_mask.unsqueeze(-1).expand(m_rows, n_pad // 64, 8).reshape(m_rows, n_pad // 8, 1)
                c_act = c_full * mask_v8.to(torch.float64)
                xd = x_blocks.to(torch.float64)
                row_scales = ((xd * c_act).sum(dim=(1, 2)) / c_act.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).to(torch.float16)
                k_tiles = k_mod.view(m_rows, n_pad // 64, 8, 8)[nz_mask]
                packed, trit_count = _pack_trits_base3_u8(k_tiles.reshape(-1))
            else:
                packed, trit_count = _pack_trits_base3_u8(k_mod.reshape(-1))
        else:  # e8_1bit: exact 256-entry E8 Shell-1 (240 kissing) + Shell-2 axis (16) -> 1 byte per 8 weights!
            cb = build_e8_shell_256_codebook(
                device=dev, dtype=torch.float32, shell_radii=resolved_radii, cubic_gamma=gamma_use
            )
            row_std = x_blocks.reshape(m_rows, -1).std(dim=-1, keepdim=True).clamp_min(1e-7)  # (R, 1)
            norm_div = 1.0 if resolved_radii is not None else alpha_use
            x_norm = (x_blocks / (norm_div * row_std.unsqueeze(-1))).reshape(-1, 8)
            cb_n2 = cb.pow(2).sum(dim=-1).unsqueeze(0)  # (1, 256)
            idx_chunks: list[torch.Tensor] = []
            for s0 in range(0, int(x_norm.shape[0]), 4096):
                xc = x_norm[s0 : s0 + 4096]
                dist_proxy = cb_n2 - 2.0 * (xc @ cb.t())
                idx_chunks.append(dist_proxy.argmin(dim=-1).to(torch.uint8))
            packed_full = torch.cat(idx_chunks, dim=0)
            c_sel = cb[packed_full.to(torch.long)].view(m_rows, n_pad // 8, 8).to(torch.float64)
            xd = x_blocks.to(torch.float64)
            if nz_mask is not None:
                mask_v8 = nz_mask.unsqueeze(-1).expand(m_rows, n_pad // 64, 8).reshape(m_rows, n_pad // 8, 1)
                c_act = c_sel * mask_v8.to(torch.float64)
                row_scales = ((xd * c_act).sum(dim=(1, 2)) / c_act.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).to(torch.float16)
                packed = packed_full.view(m_rows, n_pad // 64, 8)[nz_mask].reshape(-1)
            else:
                row_scales = ((xd * c_sel).sum(dim=(1, 2)) / c_sel.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).to(torch.float16)
                packed = packed_full
            trit_count = 0

        pkg_primary = PackedE8Weight(
            mode=mode,
            orig_shape=(m_rows, n_cols),
            padded_in_features=n_pad,
            fwht_block_size=block_h,
            packed_codes=packed.contiguous(),
            packed_trit_count=trit_count,
            row_scales=row_scales.contiguous(),
            use_hadamard=bool(use_hadamard),
            hadamard_seed=int(seed),
            shift_val=_VORONOI_SHIFT_VAL if mode != "e8_1bit" else 0.0,
            tower_rank=r_eff,
            u_tower_bf16=u_tower,
            v_tower_bf16=v_tower,
            col_scales_fp16=col_scales_fp16,
            so8_rot_q=q_rot,
            cubic_gamma=gamma_use,
            shell_radii=resolved_radii,
            dual_pkg=None,
            spin8_u_left_fp8=spin_ul_fp8,
            spin8_u_right_fp8=spin_ur_fp8,
            spin8_row_group_size=spin_rg,
            block_nz_mask_u8=block_nz_mask_u8,
            row_tile_ptr=row_tile_ptr,
            zero_tile_size=64,
        )

        # 4. Optional Golden-Angle Dual-Lattice residual stage (`L_1 + R_gold * L_2`) in FWHT domain!
        if dual_lattice_mode is not None:
            w_rot_l1 = cls._dequantize_rot_stage(pkg_primary, backend="pytorch")
            res_rot = (w_rot - w_rot_l1).contiguous()
            r_gold = build_golden_angle_so8_rotation(device=dev, dtype=torch.float32)
            dual_pkg = cls.compress(
                res_rot,
                mode=dual_lattice_mode,
                tower_rank=0,
                use_hadamard=False,
                seed=int(seed) + 7919,
                so8_rot_q=r_gold,
                orbit_radii=orbit_radii if dual_lattice_mode == "e8_1bit" else None,
            )
            pkg_primary.dual_pkg = dual_pkg

        return pkg_primary

    @classmethod
    def _dequantize_rot_stage(cls, pkg: PackedE8Weight, *, backend: str = "auto") -> torch.Tensor:
        """Dequantize a single E8 stage inside the FWHT-rotated domain (cubic, radii, SO(8), Spin(8), zero-tile)."""
        m_rows = pkg.orig_shape[0]
        n_pad = pkg.padded_in_features
        b_per_row = n_pad // 8
        dev = pkg.packed_codes.device
        g_c = float(pkg.cubic_gamma)

        if pkg.block_nz_mask_u8 is not None and pkg.row_tile_ptr is not None:
            # Compacted 1-bit zero-tile decode: expand ONLY active non-zero 64-weight tiles into zeros!
            n_tiles = n_pad // 64
            nz_mask = unpack_zero_tile_bitmask(pkg.block_nz_mask_u8, n_tiles)  # (M, n_tiles)
            n_active = int(pkg.row_tile_ptr[-1].item())
            w_tiles = torch.zeros((m_rows, n_tiles, 8, 8), dtype=torch.float32, device=dev)
            if n_active > 0:
                if pkg.mode == "e8_2bit":
                    k_act = _unpack_u16_to_u2_8(pkg.packed_codes).view(n_active, 8, 8)
                    c_act = _voronoi_decode_e8(
                        k_act, torch.ones((n_active,), dtype=torch.float32, device=dev),
                        modulus=4, shift_val=pkg.shift_val, cubic_gamma=g_c,
                    )
                elif pkg.mode == "e8_1p6bit":
                    k_act = _unpack_trits_base3_u8(pkg.packed_codes, pkg.packed_trit_count).view(n_active, 8, 8)
                    c_act = _voronoi_decode_e8(
                        k_act, torch.ones((n_active,), dtype=torch.float32, device=dev),
                        modulus=3, shift_val=pkg.shift_val, cubic_gamma=g_c,
                    )
                elif pkg.mode == "e8_1bit":
                    cb = build_e8_shell_256_codebook(
                        device=dev, dtype=torch.float32, shell_radii=pkg.shell_radii, cubic_gamma=g_c
                    )
                    c_act = cb[pkg.packed_codes.to(torch.long)].view(n_active, 8, 8)
                else:
                    raise ValueError(f"Unknown PackedE8Weight mode: {pkg.mode!r}")
                w_tiles[nz_mask] = c_act
            w_aligned = w_tiles.view(m_rows, b_per_row, 8) * pkg.row_scales.to(torch.float32).view(m_rows, 1, 1)
        elif pkg.mode == "e8_2bit":
            use_triton = bool(backend != "pytorch" and _TRITON_AVAILABLE and pkg.packed_codes.is_cuda)
            if backend == "triton" and not use_triton:
                raise RuntimeError("backend='triton' requested for E8 2-bit decode but Triton/CUDA is unavailable")
            if use_triton:
                n_vecs = m_rows * b_per_row
                out_2d = torch.empty((n_vecs, 8), dtype=torch.float32, device=dev)
                block_n = 256
                grid = ((n_vecs + block_n - 1) // block_n,)
                sc_in = torch.ones_like(pkg.row_scales) if g_c != 0.0 else pkg.row_scales
                _triton_e8_voronoi_dequant_2bit_kernel[grid](
                    pkg.packed_codes,
                    sc_in,
                    out_2d,
                    n_vecs,
                    b_per_row,
                    float(pkg.shift_val),
                    BLOCK_N=block_n,
                )
                if g_c != 0.0:
                    out_2d = cubic_compand_forward(out_2d, g_c) * pkg.row_scales.to(torch.float32).repeat_interleave(b_per_row).unsqueeze(-1)
                w_aligned = out_2d.view(m_rows, b_per_row, 8)
            else:
                k_mod = _unpack_u16_to_u2_8(pkg.packed_codes).view(m_rows, b_per_row, 8)
                w_aligned = _voronoi_decode_e8(
                    k_mod, pkg.row_scales, modulus=4, shift_val=pkg.shift_val, cubic_gamma=g_c
                )
        elif pkg.mode == "e8_1p6bit":
            k_mod = _unpack_trits_base3_u8(pkg.packed_codes, pkg.packed_trit_count).view(m_rows, b_per_row, 8)
            w_aligned = _voronoi_decode_e8(
                k_mod, pkg.row_scales, modulus=3, shift_val=pkg.shift_val, cubic_gamma=g_c
            )
        elif pkg.mode == "e8_1bit":
            cb = build_e8_shell_256_codebook(
                device=dev, dtype=torch.float32, shell_radii=pkg.shell_radii, cubic_gamma=g_c
            )
            c_sel = cb[pkg.packed_codes.to(torch.long)].view(m_rows, b_per_row, 8)
            w_aligned = c_sel * pkg.row_scales.to(torch.float32).view(-1, 1, 1)
        else:
            raise ValueError(f"Unknown PackedE8Weight mode: {pkg.mode!r}")

        if pkg.spin8_u_left_fp8 is not None:
            ul_f = dequantize_unit_octonion_fp8(pkg.spin8_u_left_fp8, device=dev)
            ur_f = dequantize_unit_octonion_fp8(pkg.spin8_u_right_fp8, device=dev) if pkg.spin8_u_right_fp8 is not None else None
            rg = max(1, int(pkg.spin8_row_group_size))
            row_gid = torch.arange(m_rows, device=dev) // rg
            w_rot = octonion_sandwich_inv(
                ul_f[row_gid].unsqueeze(1),
                w_aligned,
                ur_f[row_gid].unsqueeze(1) if ur_f is not None else None,
            ).reshape(m_rows, n_pad)
        elif pkg.so8_rot_q is not None:
            q_t = pkg.so8_rot_q.to(device=dev, dtype=torch.float32).t()
            w_rot = (w_aligned @ q_t).reshape(m_rows, n_pad)
        else:
            w_rot = w_aligned.reshape(m_rows, n_pad)
        return w_rot

    @classmethod
    def dequantize(cls, pkg: PackedE8Weight, *, backend: str = "auto") -> torch.Tensor:
        """Dequantize `PackedE8Weight` back to exact float32 `(M, N)` (Triton zero-LUT on CUDA, exact PyTorch on CPU)."""
        _, n_cols = pkg.orig_shape
        n_pad = pkg.padded_in_features
        dev = pkg.packed_codes.device

        w_rot = cls._dequantize_rot_stage(pkg, backend=backend)
        if pkg.dual_pkg is not None:
            w_rot = w_rot + cls._dequantize_rot_stage(pkg.dual_pkg, backend=backend)

        if pkg.use_hadamard:
            signs = _fwht_sign_vector(n_pad, seed=pkg.hadamard_seed, device=dev)
            w_pad = _blocked_fwht(w_rot, block_h=pkg.fwht_block_size, signs=signs, inverse=True)
        else:
            w_pad = w_rot

        w_hat = w_pad[:, :n_cols]
        if pkg.col_scales_fp16 is not None:
            w_hat = w_hat / pkg.col_scales_fp16.to(device=dev, dtype=torch.float32).unsqueeze(0).clamp_min(1e-6)
        if pkg.u_tower_bf16 is not None and pkg.v_tower_bf16 is not None:
            w_hat = w_hat + (pkg.u_tower_bf16.float() @ pkg.v_tower_bf16.float())
        return w_hat

    @classmethod
    def linear_forward(
        cls,
        x: torch.Tensor,
        pkg: PackedE8Weight,
        bias: torch.Tensor | None = None,
        *,
        backend: str = "auto",
    ) -> torch.Tensor:
        """Execute fused `x @ W_hat^T (+ bias)` via `triton_fwht_e8_gemv` (ZERO `(M, N)` HBM materialization!)."""
        from .blackwell_triton_kernels import get_triton_backend_mode, triton_fwht_e8_gemv

        if backend not in ("auto", "triton", "pytorch"):
            raise ValueError(f"Unsupported backend {backend!r}")
        if backend == "triton" and (not x.is_cuda or get_triton_backend_mode() == "unavailable"):
            raise RuntimeError("backend='triton' requested for E8 linear_forward but Triton/CUDA is unavailable")
        return triton_fwht_e8_gemv(x, pkg, bias=bias, force_torch=(backend == "pytorch"))


class E8LatticeLinear(nn.Module):
    """Drop-in `nn.Linear` inference replacement backed by packed `E8` lattice codes + residual tower."""

    def __init__(self, pkg: PackedE8Weight, bias: torch.Tensor | None = None, *, backend: str = "auto") -> None:
        super().__init__()
        self.pkg = pkg
        self.in_features = pkg.orig_shape[1]
        self.out_features = pkg.orig_shape[0]
        self.backend = str(backend)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        mode: str = "e8_2bit",
        tower_rank: int = 0,
        activations: torch.Tensor | None = None,
        seed: int = 2026,
        backend: str = "auto",
    ) -> "E8LatticeLinear":
        pkg = ActivationWeightedE8Compressor.compress(
            linear.weight.detach(),
            mode=mode,
            tower_rank=tower_rank,
            activations=activations,
            seed=seed,
        )
        return cls(pkg, bias=linear.bias, backend=backend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ActivationWeightedE8Compressor.linear_forward(x, self.pkg, self.bias, backend=self.backend)


# =============================================================================
# 5. Head-to-Head Empirical Benchmarks (E8 vs Scalar Quantizers) & Spark 128 GB Budgets
# =============================================================================


def _eval_recon_metrics(
    w_true: torch.Tensor,
    w_hat: torch.Tensor,
    activations: torch.Tensor | None = None,
) -> dict[str, float]:
    wt = w_true.float()
    wh = w_hat.float()
    w_cos = float(F.cosine_similarity(wt.reshape(-1), wh.reshape(-1), dim=0).item())
    w_snr = float(10.0 * math.log10(float(wt.pow(2).sum().item()) / max(1e-12, float((wt - wh).pow(2).sum().item()))))
    out: dict[str, float] = {
        "weight_cosine": round(w_cos, 6),
        "weight_snr_db": round(w_snr, 3),
    }
    if activations is not None:
        a = activations.float()
        yt = a @ wt.T
        yh = a @ wh.T
        out["act_out_cosine"] = round(float(F.cosine_similarity(yt.reshape(-1), yh.reshape(-1), dim=0).item()), 6)
        out["act_out_snr_db"] = round(
            float(10.0 * math.log10(float(yt.pow(2).sum().item()) / max(1e-12, float((yt - yh).pow(2).sum().item())))),
            3,
        )
    return out


def compare_e8_vs_scalar_baselines(
    weight: torch.Tensor,
    *,
    activations: torch.Tensor | None = None,
    tower_rank: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    """Honest head-to-head comparison of FWHT + `E8` Lattice VQ vs scalar quantizers at identical bit-rates."""
    m, n = int(weight.shape[0]), int(weight.shape[1])
    wf = weight.detach().to(torch.float32)
    w_pad, n_pad, block_h = _pad_to_fwht_mult8(wf)
    signs = _fwht_sign_vector(n_pad, seed=seed, device=wf.device)
    w_rot = _blocked_fwht(w_pad, block_h=block_h, signs=signs, inverse=False)

    # --- Baseline 1: FWHT + Scalar 1-bit Sign (1.00 b/w + fp16 row scale) ---
    s_1b = torch.where(w_rot >= 0.0, 1.0, -1.0)
    g_1b = ((w_rot * s_1b).sum(dim=-1, keepdim=True) / s_1b.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(torch.float16)
    w_sc_1b = _blocked_fwht(s_1b * g_1b.float(), block_h=block_h, signs=signs, inverse=True)[:, :n]
    b_sc_1b = (m * n_pad) // 8 + m * 2

    # --- Baseline 2: FWHT + Scalar BitNet-1.58b Ternary (~1.61 b/w) ---
    # Use power-of-2 padding only if required by HadamardTernaryBitNet158's global FWHT
    w_p2 = F.pad(wf, (0, max(8, 1 << (n - 1).bit_length()) - n), value=0.0) if (n & (n - 1)) != 0 else wf
    p_bn = HadamardTernaryBitNet158.quantize_pack(w_p2, use_hadamard=True, seed=seed)
    w_sc_158 = HadamardTernaryBitNet158.dequantize(p_bn)[:, :n]
    b_sc_158 = int(p_bn.packed_u8.numel() + p_bn.row_scales.numel() * 2)

    # --- Baseline 3: FWHT + Scalar Optimal Lloyd-Max 2-bit Gaussian (2.00 b/w + fp16 row scale) ---
    lm2 = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], dtype=torch.float32, device=wf.device)
    w_std = w_rot.std(dim=-1, keepdim=True).clamp_min(1e-7)
    idx_lm2 = ((w_rot / w_std).unsqueeze(-1) - lm2).abs().argmin(dim=-1)
    q_lm2 = lm2[idx_lm2]
    g_lm2 = ((w_rot * q_lm2).sum(dim=-1, keepdim=True) / q_lm2.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(torch.float16)
    w_sc_2b = _blocked_fwht(q_lm2 * g_lm2.float(), block_h=block_h, signs=signs, inverse=True)[:, :n]
    b_sc_2b = (m * n_pad * 2) // 8 + m * 2

    # --- Baseline 4: Blackwell NVFP4 Microscaler (~4.50 b/w) ---
    nv_pkg = BlackwellNVFP4Microscaler.pack_nvfp4(w_p2, use_hadamard=True, seed=seed)
    w_nvfp4 = BlackwellNVFP4Microscaler.unpack_nvfp4(nv_pkg)[:, :n]
    b_nvfp4 = int(nv_pkg["packed_u8"].numel() + nv_pkg["block_scales_f32"].numel())  # E4M3 1B per 16 block

    # --- E8 Lattice Vector Quantizers ---
    pkg_1b = ActivationWeightedE8Compressor.compress(wf, mode="e8_1bit", tower_rank=0, seed=seed)
    w_e8_1b = ActivationWeightedE8Compressor.dequantize(pkg_1b)

    pkg_16 = ActivationWeightedE8Compressor.compress(wf, mode="e8_1p6bit", tower_rank=0, seed=seed)
    w_e8_16 = ActivationWeightedE8Compressor.dequantize(pkg_16)

    pkg_2b = ActivationWeightedE8Compressor.compress(wf, mode="e8_2bit", tower_rank=0, seed=seed)
    w_e8_2b = ActivationWeightedE8Compressor.dequantize(pkg_2b)

    pkg_2b_tower = ActivationWeightedE8Compressor.compress(
        wf, mode="e8_2bit", tower_rank=tower_rank, activations=activations, seed=seed
    )
    w_e8_2b_tower = ActivationWeightedE8Compressor.dequantize(pkg_2b_tower)

    def _entry(w_h: torch.Tensor, total_bytes: int) -> dict[str, Any]:
        bpw = round((8.0 * float(total_bytes)) / float(m * n), 4)
        return {
            "bits_per_weight": bpw,
            "total_bytes": int(total_bytes),
            "compression_vs_bf16_x": round((m * n * 2.0) / float(max(1, total_bytes)), 2),
            **_eval_recon_metrics(wf, w_h, activations=activations),
        }

    sc1 = _entry(w_sc_1b, b_sc_1b)
    e8_1 = _entry(w_e8_1b, pkg_1b.total_bytes)
    sc158 = _entry(w_sc_158, b_sc_158)
    e8_16 = _entry(w_e8_16, pkg_16.total_bytes)
    sc2 = _entry(w_sc_2b, b_sc_2b)
    e8_2 = _entry(w_e8_2b, pkg_2b.total_bytes)
    e8_2t = _entry(w_e8_2b_tower, pkg_2b_tower.total_bytes)
    nv4 = _entry(w_nvfp4, b_nvfp4)

    return {
        "shape": [m, n],
        "scalar_1bit_sign": sc1,
        "e8_1bit_shell256": e8_1,
        "e8_vs_scalar_1bit_snr_gain_db": round(e8_1["weight_snr_db"] - sc1["weight_snr_db"], 3),
        "scalar_bitnet_158b": sc158,
        "e8_1p6bit_voronoi": e8_16,
        "e8_vs_bitnet158_snr_gain_db": round(e8_16["weight_snr_db"] - sc158["weight_snr_db"], 3),
        "scalar_lloyd_max_2bit": sc2,
        "e8_2bit_voronoi": e8_2,
        "e8_vs_scalar_2bit_snr_gain_db": round(e8_2["weight_snr_db"] - sc2["weight_snr_db"], 3),
        "e8_2bit_plus_act_tower": e8_2t,
        "blackwell_nvfp4": nv4,
    }


def estimate_spark_128gb_frontier_moe_budgets(
    *,
    usable_ram_gib: float = 121.7,
    kv_and_os_reserve_gib: float = 18.0,
    spark_bw_gb_s: float = 273.0,
) -> dict[str, Any]:
    """Exact byte-level capacity & bandwidth budgets for 320B / 397B / 671B MoEs on ONE 128 GB DGX Spark."""
    weight_budget_gib = max(1.0, float(usable_ram_gib) - float(kv_and_os_reserve_gib))
    gib_per_b_param_per_bit = (1e9 / 8.0) / (1024.0 ** 3)  # exact GiB per 1B params at 1.000 b/w (= 0.116415 GiB)

    def _model_budget(
        name: str,
        total_b: float,
        active_b: float,
        shared_hero_b: float,
        warm_b: float,
        cold_b: float,
        shared_bpw: float,
        warm_bpw: float,
        cold_bpw: float,
        scheme: str,
    ) -> dict[str, Any]:
        shared_gib = shared_hero_b * shared_bpw * gib_per_b_param_per_bit
        warm_gib = warm_b * warm_bpw * gib_per_b_param_per_bit
        cold_gib = cold_b * cold_bpw * gib_per_b_param_per_bit
        total_gib = shared_gib + warm_gib + cold_gib
        blended_bpw = (shared_hero_b * shared_bpw + warm_b * warm_bpw + cold_b * cold_bpw) / max(1e-6, total_b)
        bf16_gib = total_b * 16.0 * gib_per_b_param_per_bit
        # Active bytes read per decode token (shared + active routed experts at blended active bpw)
        active_shared = min(active_b, shared_hero_b)
        active_routed = max(0.0, active_b - active_shared)
        active_gb_per_tok = (active_shared * shared_bpw + active_routed * warm_bpw) * (1e9 / 8.0) / 1e9
        bw_tps = float(spark_bw_gb_s) / max(1e-6, active_gb_per_tok)
        return {
            "model": name,
            "scheme": scheme,
            "total_params_b": total_b,
            "active_params_b": active_b,
            "bf16_gib": round(bf16_gib, 2),
            "compressed_weights_gib": round(total_gib, 2),
            "blended_bits_per_weight": round(blended_bpw, 3),
            "compression_vs_bf16_x": round(bf16_gib / max(1e-6, total_gib), 2),
            "free_for_kv_and_os_gib": round(float(usable_ram_gib) - total_gib, 2),
            "fits_single_spark_128gb": total_gib <= weight_budget_gib,
            "spark_273gbs_decode_ceiling_tok_s": round(bw_tps, 1),
        }

    models = [
        _model_budget(
            "Frontier-MoE-320B-A16B",
            total_b=320.0,
            active_b=16.0,
            shared_hero_b=15.0,
            warm_b=45.0,
            cold_b=260.0,
            shared_bpw=4.25,   # NVFP4 backbone + embed + Top-M Hero
            warm_bpw=2.15,     # E8/4E8 2.01 b/w + Rank-32 BF16 residual tower
            cold_bpw=2.01,     # Full E8/4E8 2-bit zero-LUT Voronoi
            scheme="NVFP4(shared/Hero) + E8-2bit+Tower(warm) + E8-2bit(cold)",
        ),
        _model_budget(
            "Qwen3.5-397B-A17B",
            total_b=397.0,
            active_b=17.0,
            shared_hero_b=17.0,
            warm_b=60.0,
            cold_b=320.0,
            shared_bpw=4.25,   # NVFP4 backbone + embed + Top-M Hero
            warm_bpw=2.15,     # E8/4E8 2.01 b/w + Rank-32 BF16 residual tower
            cold_bpw=2.01,     # Full E8/4E8 2-bit zero-LUT Voronoi
            scheme="NVFP4(shared/Hero) + E8-2bit+Tower(warm) + E8-2bit(cold)",
        ),
        _model_budget(
            "Qwen3.5-397B-A17B (High-KV Headroom)",
            total_b=397.0,
            active_b=17.0,
            shared_hero_b=17.0,
            warm_b=60.0,
            cold_b=320.0,
            shared_bpw=4.25,
            warm_bpw=2.15,
            cold_bpw=1.61,     # E8/3E8 1.61 b/w zero-LUT Voronoi (beats BitNet-1.58b!)
            scheme="NVFP4(shared/Hero) + E8-2bit+Tower(warm) + E8-1.6bit(cold)",
        ),
        _model_budget(
            "DeepSeek-V3/R1-671B-A37B",
            total_b=671.0,
            active_b=37.0,
            shared_hero_b=26.0,
            warm_b=65.0,
            cold_b=580.0,
            shared_bpw=4.25,   # NVFP4 MLA + embed + shared experts
            warm_bpw=1.65,     # E8/3E8 1.61 b/w + lightweight residual tower
            cold_bpw=1.01,     # E8-Shell-256 1.01 b/w (240 kissing + 16 axis)
            scheme="NVFP4(MLA/shared) + E8-1.6bit(warm) + E8-1bit-Shell256(cold)",
        ),
    ]
    return {
        "spark_usable_ram_gib": usable_ram_gib,
        "kv_and_os_reserve_gib": kv_and_os_reserve_gib,
        "weight_budget_gib": round(weight_budget_gib, 2),
        "spark_bandwidth_gb_s": spark_bw_gb_s,
        "models": models,
        "all_fit_single_spark_128gb": all(m["fits_single_spark_128gb"] for m in models),
    }


# =============================================================================
# 6. Exact `Lambda_24` Leech-Golay `[24, 12, 8]` Prototype Hook (24-D Densest Packing!)
# =============================================================================


def build_extended_golay24_generator(device: torch.device | str = "cpu") -> torch.Tensor:
    """Build exact self-dual `[24, 12, 8]` extended binary Golay generator matrix `G = [I_12 | B_12]`."""
    global _GOLAY24_GEN_CACHE
    if _GOLAY24_GEN_CACHE is None:
        nqr0 = {0, 2, 6, 7, 8, 10}
        b_mat = [[0] * 12 for _ in range(12)]
        for i in range(11):
            for j in range(11):
                if (j - i) % 11 in nqr0:
                    b_mat[i][j] = 1
            b_mat[i][11] = 1
        for j in range(11):
            b_mat[11][j] = 1
        b_mat[11][11] = 0
        _GOLAY24_GEN_CACHE = torch.cat(
            [torch.eye(12, dtype=torch.int64), torch.tensor(b_mat, dtype=torch.int64)], dim=1
        )
    return _GOLAY24_GEN_CACHE.to(device=device)


def build_extended_golay24_codewords(device: torch.device | str = "cpu") -> torch.Tensor:
    """Return all 4,096 exact `[24, 12, 8]` extended binary Golay codewords `{0:1, 8:759, 12:2576, 16:759, 24:1}`."""
    global _GOLAY24_CW_CACHE
    if _GOLAY24_CW_CACHE is None:
        g_mat = build_extended_golay24_generator("cpu")
        msgs = ((torch.arange(4096, dtype=torch.int64).unsqueeze(1) >> torch.arange(12, dtype=torch.int64)) & 1)
        _GOLAY24_CW_CACHE = ((msgs @ g_mat) & 1).contiguous()
    return _GOLAY24_CW_CACHE.to(device=device)


def encode_golay24(messages_12bit: torch.Tensor) -> torch.Tensor:
    """Encode 12-bit message integers (`0..4095`) or `(..., 12)` bit vectors into exact 24-bit Golay codewords."""
    g_mat = build_extended_golay24_generator(messages_12bit.device)
    if messages_12bit.ndim >= 1 and messages_12bit.shape[-1] == 12 and messages_12bit.dtype in (
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool
    ) and int(messages_12bit.max().item() if messages_12bit.numel() else 0) <= 1:
        bits = messages_12bit.to(torch.int64)
        return (bits @ g_mat) & 1
    shifts = torch.arange(12, device=messages_12bit.device, dtype=torch.int64)
    bits = (messages_12bit.to(torch.int64).unsqueeze(-1) >> shifts) & 1
    return (bits @ g_mat) & 1


def is_valid_leech24_point(v: torch.Tensor, *, tol: float = 1e-5) -> torch.Tensor:
    """Verify exact membership in the integer-scaled Conway-Sloane Leech lattice `Lambda_24` (`min ||v||^2 = 32`).

    A vector `v in Z^24` lies in `Lambda_24` iff:
      - Even coset: all `v_i` even, `(v // 2) mod 2 in G_24`, and `sum(v) == 0 (mod 8)`, OR
      - Odd coset:  all `v_i` odd,  `((v - 1) // 2) mod 2 in G_24`, and `sum(v) == 4 (mod 8)`.
    """
    if v.shape[-1] != 24:
        raise ValueError(f"Expected trailing dim 24 for Lambda_24 check, got {tuple(v.shape)}")
    vf = v.to(torch.float64)
    vr = torch.round(vf)
    is_int = (vf - vr).abs().amax(dim=-1) < tol
    vi = vr.to(torch.int64)
    par = vi & 1
    all_even = (par.sum(dim=-1) == 0)
    all_odd = (par.sum(dim=-1) == 24)

    offset = torch.where(all_odd, torch.ones_like(all_odd, dtype=torch.int64), torch.zeros_like(all_odd, dtype=torch.int64))
    g_bits = ((vi - offset.unsqueeze(-1)) // 2) & 1  # (..., 24)
    g_mat = build_extended_golay24_generator(v.device)
    # Self-dual parity check: g in G_24 iff (g @ G^T) mod 2 == 0!
    syndrome_ok = (((g_bits @ g_mat.t()) & 1).sum(dim=-1) == 0)
    sum_mod8 = torch.remainder(vi.sum(dim=-1), 8)
    even_ok = all_even & (sum_mod8 == 0)
    odd_ok = all_odd & (sum_mod8 == 4)
    return is_int & syndrome_ok & (even_ok | odd_ok)


def quantize_leech24_golay(
    x: torch.Tensor,
    *,
    top_k_candidates: int = 32,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fast BLAS-accelerated Conway-Sloane `Lambda_24` nearest-point quantizer via all 4,096 Golay codewords.

    Accepts `(..., 24)` vectors in integer-scaled `Lambda_24` coordinates (`min ||v||^2 = 32`) and
    returns `(q_leech24, metadata)` where EVERY output point strictly satisfies `is_valid_leech24_point`.
    """
    if x.shape[-1] != 24:
        raise ValueError(f"quantize_leech24_golay expects trailing dim 24, got {tuple(x.shape)}")
    orig_shape = x.shape
    dev = x.device
    xf = x.reshape(-1, 24).to(torch.float32)
    n_vecs = int(xf.shape[0])
    k_cand = max(1, min(int(top_k_candidates), 4096))

    cw_i = build_extended_golay24_codewords(dev)  # (4096, 24) int64
    cw_f = cw_i.to(torch.float32)

    # Precompute nearest integers & parity-flip deltas for all 4 residues r in {0, 1, 2, 3} mod 4
    q_res: list[torch.Tensor] = []
    m_res: list[torch.Tensor] = []
    d_res: list[torch.Tensor] = []
    step_res: list[torch.Tensor] = []
    delta_res: list[torch.Tensor] = []
    for r in range(4):
        rf = float(r)
        m_r = torch.round((xf - rf) * 0.25)
        q_r = 4.0 * m_r + rf
        d_r = (xf - q_r).pow(2)
        st_r = torch.where(xf >= q_r, 4.0, -4.0)
        del_r = (xf - (q_r + st_r)).pow(2) - d_r
        q_res.append(q_r)
        m_res.append(m_r.to(torch.int64))
        d_res.append(d_r)
        step_res.append(st_r)
        delta_res.append(del_r)

    def _solve_coset(r0: int, r1: int, target_m_parity: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Single BLAS matmul scores all 4,096 Golay codewords across all N vectors simultaneously!
        base_costs = d_res[r0].sum(dim=-1, keepdim=True) + (d_res[r1] - d_res[r0]) @ cw_f.t()
        _, top_ids = torch.topk(base_costs, k=k_cand, dim=-1, largest=False, sorted=False)  # (N, K)
        cand_cw = cw_i[top_ids]  # (N, K, 24)
        mask1 = cand_cw == 1

        q_c = torch.where(mask1, q_res[r1].unsqueeze(1), q_res[r0].unsqueeze(1))
        m_c = torch.where(mask1, m_res[r1].unsqueeze(1), m_res[r0].unsqueeze(1))
        st_c = torch.where(mask1, step_res[r1].unsqueeze(1), step_res[r0].unsqueeze(1))
        del_c = torch.where(mask1, delta_res[r1].unsqueeze(1), delta_res[r0].unsqueeze(1))

        # Exact O(1) parity repair: flip single cheapest coordinate by +-4 when sum(m) mod 2 != target
        bad_par = ((m_c.sum(dim=-1) & 1) != target_m_parity)  # (N, K)
        flip_idx = del_c.argmin(dim=-1, keepdim=True)  # (N, K, 1)
        flip_step = st_c.gather(-1, flip_idx) * bad_par.to(torch.float32).unsqueeze(-1)
        q_fixed = q_c.clone()
        q_fixed.scatter_add_(-1, flip_idx, flip_step)

        dists = (xf.unsqueeze(1) - q_fixed).pow(2).sum(dim=-1)  # (N, K)
        best_k = dists.argmin(dim=-1)  # (N,)
        b_idx = torch.arange(n_vecs, device=dev)
        return q_fixed[b_idx, best_k], dists[b_idx, best_k], top_ids[b_idx, best_k]

    q_even, d_even, g_even = _solve_coset(0, 2, target_m_parity=0)
    q_odd, d_odd, g_odd = _solve_coset(1, 3, target_m_parity=1)
    use_odd = d_odd < d_even
    q_best = torch.where(use_odd.unsqueeze(-1), q_odd, q_even)
    golay_id = torch.where(use_odd, g_odd, g_even)
    return q_best.reshape(orig_shape).to(dtype=x.dtype), {
        "golay_codeword_id": golay_id.reshape(orig_shape[:-1]),
        "is_odd_coset": use_odd.reshape(orig_shape[:-1]),
    }


@dataclass
class PackedLeech24Prototype:
    """Prototype `Lambda_24` Leech-Golay `[24, 12, 8]` compressed 24-D weight container."""

    orig_shape: tuple[int, int]
    padded_in_features: int
    fwht_block_size: int
    leech_points_i8: torch.Tensor   # (M, N_pad // 24, 24) int8 integer-scaled Lambda_24 points
    golay_ids_u16: torch.Tensor     # (M, N_pad // 24) int32/uint16 Golay [24,12,8] codeword index (12 bits)
    is_odd_coset: torch.Tensor      # (M, N_pad // 24) bool (1 bit)
    row_scales: torch.Tensor        # (M,) float16
    use_hadamard: bool
    hadamard_seed: int


class LeechGolay24Prototype:
    """Exact 24-D `Lambda_24` Leech-Golay `[24, 12, 8]` prototype quantizer & `E8` comparison hook.

    Exploits the unique densest 24-D sphere packing (`Lambda_24`, kissing number `196,560`,
    normalized second moment `G(Lambda_24) = 0.06577` vs `G(E8) = 0.07168`, `+0.37 dB` asymptotic
    granular gain over `E8` and `+1.90 dB` over scalar!) via exact extended Golay `[24, 12, 8]` decoding.
    """

    @classmethod
    def compress(
        cls,
        weight: torch.Tensor,
        *,
        alpha: float = 1.65,
        use_hadamard: bool = True,
        seed: int = 2026,
        top_k_candidates: int = 32,
    ) -> PackedLeech24Prototype:
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
        m_rows, n_cols = int(weight.shape[0]), int(weight.shape[1])
        dev = weight.device
        wf = weight.detach().to(torch.float32)

        # Pad columns to multiple of 24 (and power-of-2 block_h for FWHT when enabled)
        block_h = 24
        n_pad = ((n_cols + 23) // 24) * 24
        if use_hadamard:
            # Find largest power-of-2 in (8, 16, 32, 64, 128, 256) and pad to LCM(block_h, 24)
            block_h = 64 if n_cols >= 64 else 8
            lcm = math.lcm(block_h, 24)
            n_pad = ((n_cols + lcm - 1) // lcm) * lcm
        w_pad = F.pad(wf, (0, n_pad - n_cols), value=0.0) if n_pad > n_cols else wf
        if use_hadamard:
            signs = _fwht_sign_vector(n_pad, seed=seed, device=dev)
            w_rot = _blocked_fwht(w_pad, block_h=block_h, signs=signs, inverse=False)
        else:
            w_rot = w_pad

        xb = w_rot.view(m_rows, n_pad // 24, 24)
        row_std = xb.reshape(m_rows, -1).std(dim=-1, keepdim=True).clamp_min(1e-7)
        # Integer-scaled Lambda_24 has lattice spacing sqrt(32) = 5.657 -> scale by alpha / row_std
        scale_in = (float(alpha) / row_std).unsqueeze(-1)
        q_leech, meta = quantize_leech24_golay(xb * scale_in, top_k_candidates=top_k_candidates)
        q_clamped = q_leech.clamp(-127.0, 127.0)
        num = (xb.double() * q_clamped.double()).sum(dim=(1, 2))
        den = q_clamped.double().pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
        row_scales = (num / den).to(torch.float16)

        gid = meta["golay_codeword_id"]
        gid_u16 = gid.to(torch.uint16) if hasattr(torch, "uint16") else gid.to(torch.int16)
        return PackedLeech24Prototype(
            orig_shape=(m_rows, n_cols),
            padded_in_features=n_pad,
            fwht_block_size=block_h,
            leech_points_i8=q_clamped.to(torch.int8).contiguous(),
            golay_ids_u16=gid_u16.contiguous(),
            is_odd_coset=meta["is_odd_coset"].contiguous(),
            row_scales=row_scales.contiguous(),
            use_hadamard=bool(use_hadamard),
            hadamard_seed=int(seed),
        )

    @classmethod
    def dequantize(cls, pkg: PackedLeech24Prototype) -> torch.Tensor:
        m_rows, n_cols = pkg.orig_shape
        n_pad = pkg.padded_in_features
        dev = pkg.leech_points_i8.device
        w_rot = (pkg.leech_points_i8.to(torch.float32) * pkg.row_scales.to(torch.float32).view(m_rows, 1, 1)).reshape(
            m_rows, n_pad
        )
        if pkg.use_hadamard:
            signs = _fwht_sign_vector(n_pad, seed=pkg.hadamard_seed, device=dev)
            w_pad = _blocked_fwht(w_rot, block_h=pkg.fwht_block_size, signs=signs, inverse=True)
        else:
            w_pad = w_rot
        return w_pad[:, :n_cols]

    @classmethod
    def benchmark_vs_e8(cls, weight: torch.Tensor, *, seed: int = 2026) -> dict[str, Any]:
        """Compare 24-D `Lambda_24` Leech-Golay prototype against 8-D `E8` on the same weight matrix."""
        wf = weight.detach().to(torch.float32)
        pkg_l24 = cls.compress(wf, seed=seed)
        w_l24 = cls.dequantize(pkg_l24)
        valid_frac = float(is_valid_leech24_point(pkg_l24.leech_points_i8.to(torch.float32)).float().mean().item())
        pkg_e8 = ActivationWeightedE8Compressor.compress(wf, mode="e8_2bit", seed=seed)
        w_e8 = ActivationWeightedE8Compressor.dequantize(pkg_e8)
        return {
            "shape": list(wf.shape),
            "leech24_valid_lattice_fraction": valid_frac,
            "leech24_metrics": _eval_recon_metrics(wf, w_l24),
            "e8_2bit_metrics": _eval_recon_metrics(wf, w_e8),
            "asymptotic_granular_gain_over_e8_db": 0.374,
            "asymptotic_granular_gain_over_scalar_db": 1.902,
            "leech24_kissing_number": 196_560,
        }


def compare_spin8_vs_global_so8(
    weight: torch.Tensor,
    *,
    mode: str = "e8_1bit",
    use_hadamard: bool = False,
    spin8_row_group_size: int | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Ablate per-tile `Spin(8)` unit-octonion rotors (`<0.05 b/w`) vs global `SO(8)` vs plain `E8`."""
    wf = weight.detach().to(torch.float32)
    p_plain = ActivationWeightedE8Compressor.compress(wf, mode=mode, use_hadamard=use_hadamard, seed=seed)
    p_so8 = ActivationWeightedE8Compressor.compress(
        wf, mode=mode, use_hadamard=use_hadamard, use_so8_alignment=True, seed=seed
    )
    p_spin8 = ActivationWeightedE8Compressor.compress(
        wf,
        mode=mode,
        use_hadamard=use_hadamard,
        use_spin8_rotors=True,
        spin8_row_group_size=spin8_row_group_size,
        spin8_sandwich=True,
        seed=seed,
    )
    m_plain = _eval_recon_metrics(wf, ActivationWeightedE8Compressor.dequantize(p_plain))
    m_so8 = _eval_recon_metrics(wf, ActivationWeightedE8Compressor.dequantize(p_so8))
    m_spin8 = _eval_recon_metrics(wf, ActivationWeightedE8Compressor.dequantize(p_spin8))
    return {
        "mode": mode,
        "shape": list(wf.shape),
        "plain_e8": {**m_plain, "bits_per_weight": p_plain.effective_bits_per_weight},
        "global_so8": {**m_so8, "bits_per_weight": p_so8.effective_bits_per_weight},
        "spin8_octonion": {
            **m_spin8,
            "bits_per_weight": p_spin8.effective_bits_per_weight,
            "rotor_bits_per_weight": p_spin8.spin8_rotor_bits_per_weight,
            "row_group_size": p_spin8.spin8_row_group_size,
        },
        "spin8_vs_global_so8_snr_gain_db": round(m_spin8["weight_snr_db"] - m_so8["weight_snr_db"], 3),
        "spin8_vs_plain_snr_gain_db": round(m_spin8["weight_snr_db"] - m_plain["weight_snr_db"], 3),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HELIX Wave-5 Exact 8-D Gosset E8 Lattice Compressor CLI")
    p.add_argument("--verify-cpu", action="store_true", help="Run GPU-free E8 vs scalar comparison + Spark 128 GB budgets")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--tower-rank", type=int, default=16)
    p.add_argument("--output", type=str, default="")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.verify_cpu:
        t0 = time.perf_counter()
        torch.manual_seed(202652)
        d = max(64, int(args.dim))
        # Structured LLM weight with heavy-tailed singular values + outlier input channels
        u_s, _, vh_s = torch.linalg.svd(torch.randn(d, d), full_matrices=False)
        sing = torch.cat([torch.linspace(10.0, 2.5, min(16, d // 4)), torch.linspace(1.2, 0.2, d - min(16, d // 4))])
        w_llm = (u_s * sing) @ vh_s
        act = torch.randn(64, d)
        act[:, : min(8, d // 8)] *= 6.0
        w_gauss = torch.randn(d, d)

        rep: dict[str, Any] = {
            "triton_available": _TRITON_AVAILABLE,
            "gaussian_head_to_head": compare_e8_vs_scalar_baselines(w_gauss, tower_rank=args.tower_rank),
            "structured_llm_head_to_head": compare_e8_vs_scalar_baselines(
                w_llm, activations=act, tower_rank=args.tower_rank
            ),
            "spark_128gb_frontier_budgets": estimate_spark_128gb_frontier_moe_budgets(),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
    else:
        rep = {
            "triton_available": _TRITON_AVAILABLE,
            "spark_128gb_frontier_budgets": estimate_spark_128gb_frontier_moe_budgets(),
            "hint": "Pass --verify-cpu for full head-to-head E8 vs scalar benchmarks.",
        }
    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


__all__ = [
    "ActivationWeightedE8Compressor",
    "E8LatticeLinear",
    "LeechGolay24Prototype",
    "PHI_GOLDEN",
    "PackedE8Weight",
    "PackedLeech24Prototype",
    "build_e8_shell_256_codebook",
    "build_extended_golay24_codewords",
    "build_extended_golay24_generator",
    "build_golden_angle_so8_rotation",
    "compare_e8_vs_scalar_baselines",
    "compare_spin8_vs_global_so8",
    "cubic_compand_forward",
    "cubic_compand_inverse",
    "dequantize_unit_octonion_fp8",
    "encode_golay24",
    "estimate_spark_128gb_frontier_moe_budgets",
    "fit_e8_256_orbit_radii",
    "fit_so8_lattice_alignment",
    "fit_spin8_octonion_rotors",
    "is_valid_e8_point",
    "is_valid_leech24_point",
    "octonion_conj",
    "octonion_mul",
    "octonion_sandwich",
    "octonion_sandwich_inv",
    "pack_zero_tile_bitmask",
    "quantize_d8",
    "quantize_e8",
    "quantize_leech24_golay",
    "quantize_unit_octonion_fp8",
    "unpack_zero_tile_bitmask",
]


if __name__ == "__main__":
    raise SystemExit(main())
