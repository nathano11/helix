"""HELIX Wave 10B: Cross-Domain Statistical Physics Spin-Glass / SQA E8 Lattice Quantizer.

Formulates the NP-hard Hessian-coupled 8-D Gosset `E8` lattice rounding problem

    min_{q in s * C_E8^B}  E(q) = (q - w) H_aligned (q - w)^T

as a frustrated vector Potts / Ising spin-glass Hamiltonian with 8x8 inter-block
coupling tensors `J_{a,b} = H_{a,b}` and local Hessian fields `h_{m,b} = sum_j e_{m,j} H_{j,b}`.

Warm-started bit-exact from greedy Block-8 `ldlq_e8_quantize`, `IsingAnnealedE8Quantizer`
escapes greedy local minima at **0.0 extra weight bits** via four exact physical mechanisms:

  1. Exact Incremental Spin-Glass Energy Accounting (`< 1e-11` FP64 parity):
       - Single-block move `delta_b = q'_b - q_b`:
           dE_1 = 2 <delta_b, h_b> + delta_b H_{b,b} delta_b^T
       - Coupled-pair frustrated dimer move `(delta_a, delta_b)`:
           dE_2 = dE_1(delta_a) + dE_1(delta_b) + 2 delta_a H_{a,b} delta_b^T
       - Vectorized O(B) local-field update across all `(R, M)` replicas and rows.

  2. Trotterized Path-Integral Simulated Quantum Annealing (SQA) + Parallel Tempering (PT):
       - `R` replicas span a scale-invariant inverse-temperature ladder `beta_0 < ... < beta_{R-1}`
         coupled on a periodic Trotter ring with annealed transverse field `Gamma(t) -> Gamma_end`
         and Suzuki-Trotter coupling `J_perp(t) = -(1 / (2 beta_eff)) ln tanh(beta_eff Gamma(t) / R)`.
       - Exact Metropolis-Hastings replica-exchange swaps teleport newly discovered basins
         from hot replicas into cold replicas without bias.

  3. Exact Coupled-Pair Quantum-Tunneling Sweeps on Top Frustrated Pairs `(a, b)`:
       - Ranks off-diagonal couplings by `||H_{a,b}||_F` and evaluates the exact `K_p x K_p`
         joint pair energy surface (including SVD antiferromagnetic-relief directions of `H_{a,b}`)
         to tunnel directly across single-spin barriers where `dE_a > 0` and `dE_b > 0` yet
         `dE_{a,b} < 0`.

  4. Zero-Temperature Deterministic Quench + Closed-Form Hessian Rescale + Monotone Guard:
       - Runs deterministic 1-block and 2-block tunneling quench on the global best classical
         basin per row, updates FP16 row scales via closed-form
         `s_m* = (w_m H c_m^T) / (c_m H c_m^T)`, and enforces a strict per-row fail-closed
         monotone acceptance guard (`E_sqa[m] <= E_ldlq[m]` on every row) before repacking
         into a bit-exact standard `PackedE8Weight` (`pkg_sqa.total_bytes == pkg_ldlq.total_bytes`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from .e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    PackedE8Weight,
    _VORONOI_SHIFT_VAL,
    _blocked_fwht,
    _e8_generator_matrices,
    _unpack_trits_base3_u8,
    _unpack_u16_to_u2_8,
    build_e8_shell_256_codebook,
    cubic_compand_forward,
)
from .quality_boost_compression import (
    LDLQHessianContext,
    _eval_hessian_output_metrics,
    _get_voronoi_coset_lut,
    _pack_ldlq_weight_from_raw,
    _voronoi_snap_single_block_fixed_scale,
    compute_damped_activation_hessian,
    ldlq_e8_quantize,
    prepare_ldlq_hessian_context,
)


# =============================================================================
# 1. Numeric Sanitization & Exact Spin-Glass Hamiltonian Accounting
# =============================================================================


def _safe_finite(value: float, fallback: float = 0.0) -> float:
    fval = float(value)
    return fval if math.isfinite(fval) else float(fallback)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        return _safe_finite(obj, 0.0)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return _safe_finite(float(obj.item()), 0.0)
        return _sanitize_json(obj.detach().cpu().tolist())
    return str(obj)


def _normalize_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def compute_hessian_quadratic_energy(
    err_3d: torch.Tensor,
    h_aligned_f64: torch.Tensor,
) -> torch.Tensor:
    """Compute exact FP64 per-row Hessian quadratic energy `E_m = e_m H_aligned e_m^T`.

    Args:
      err_3d: Residual tensor of shape `(..., B, 8)` or `(..., N_pad)`.
      h_aligned_f64: Symmetric SPD Hessian `(N_pad, N_pad)`.

    Returns:
      Exact FP64 energy tensor of shape `err_3d.shape[:-2]` (for 3D+) or `err_3d.shape[:-1]` (for 2D).
    """
    n_pad = int(h_aligned_f64.shape[0])
    h64 = h_aligned_f64.detach().to(dtype=torch.float64)
    if err_3d.ndim >= 2 and int(err_3d.shape[-1]) == 8 and int(err_3d.shape[-2]) * 8 == n_pad:
        lead_shape = err_3d.shape[:-2]
        e2d = err_3d.detach().to(device=h64.device, dtype=torch.float64).reshape(-1, n_pad)
    elif int(err_3d.shape[-1]) == n_pad:
        lead_shape = err_3d.shape[:-1]
        e2d = err_3d.detach().to(device=h64.device, dtype=torch.float64).reshape(-1, n_pad)
    else:
        raise ValueError(
            f"err_3d shape {tuple(err_3d.shape)} incompatible with Hessian width {n_pad}"
        )
    eh = e2d @ h64
    energy = (eh * e2d).sum(dim=-1)
    return energy.view(lead_shape)


def compute_single_block_delta_energy(
    delta_b: torch.Tensor,
    h_field_b: torch.Tensor,
    h_bb: torch.Tensor,
) -> torch.Tensor:
    """Exact incremental energy change `dE_1 = 2 <delta_b, h_b> + delta_b H_{b,b} delta_b^T`."""
    d64 = delta_b.to(dtype=torch.float64)
    hb64 = h_field_b.to(device=d64.device, dtype=torch.float64)
    hbb64 = h_bb.to(device=d64.device, dtype=torch.float64)
    quad = ((d64 @ hbb64) * d64).sum(dim=-1)
    lin = 2.0 * (d64 * hb64).sum(dim=-1)
    return lin + quad


def compute_coupled_pair_delta_energy(
    delta_a: torch.Tensor,
    delta_b: torch.Tensor,
    h_field_a: torch.Tensor,
    h_field_b: torch.Tensor,
    h_aa: torch.Tensor,
    h_bb: torch.Tensor,
    h_ab: torch.Tensor,
) -> torch.Tensor:
    """Exact incremental energy change for simultaneous coupled-pair move `(delta_a, delta_b)`.

    `dE_2 = dE_1(delta_a) + dE_1(delta_b) + 2 delta_a H_{a,b} delta_b^T`.
    """
    da64 = delta_a.to(dtype=torch.float64)
    db64 = delta_b.to(device=da64.device, dtype=torch.float64)
    ha64 = h_field_a.to(device=da64.device, dtype=torch.float64)
    hb64 = h_field_b.to(device=da64.device, dtype=torch.float64)
    haa64 = h_aa.to(device=da64.device, dtype=torch.float64)
    hbb64 = h_bb.to(device=da64.device, dtype=torch.float64)
    hab64 = h_ab.to(device=da64.device, dtype=torch.float64)
    de_a = compute_single_block_delta_energy(da64, ha64, haa64)
    de_b = compute_single_block_delta_energy(db64, hb64, hbb64)
    cross = 2.0 * ((da64 @ hab64) * db64).sum(dim=-1)
    return de_a + de_b + cross


def verify_exact_incremental_energy_delta(
    w_aligned_3d: torch.Tensor,
    q_init_3d: torch.Tensor,
    h_aligned_f64: torch.Tensor,
    *,
    n_single_moves: int = 16,
    n_pair_moves: int = 16,
    seed: int = 2026,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify incremental single-block and coupled-pair `dE` + `h_field` updates vs full FP64 evaluation."""
    dev = h_aligned_f64.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        w64 = w_aligned_3d.detach().to(device=dev, dtype=torch.float64)
        q64 = q_init_3d.detach().to(device=dev, dtype=torch.float64).clone()
        h64 = 0.5 * (h_aligned_f64.detach().to(dtype=torch.float64) + h_aligned_f64.detach().to(dtype=torch.float64).t())
        m_rows, b_cnt, d8 = q64.shape
        if d8 != 8 or b_cnt * 8 != int(h64.shape[0]):
            raise ValueError(
                f"Expected q_init_3d (M, B, 8) matching Hessian ({int(h64.shape[0])}, {int(h64.shape[0])}), "
                f"got {tuple(q64.shape)}"
            )
        if b_cnt < 2 and n_pair_moves > 0:
            raise ValueError("verify_exact_incremental_energy_delta requires B >= 2 blocks for pair moves")

        h_blk = h64.view(b_cnt, 8, b_cnt, 8).permute(0, 2, 1, 3).contiguous()
        e_res = q64 - w64
        h_field = (e_res.reshape(m_rows, b_cnt * 8) @ h64).view(m_rows, b_cnt, 8)
        e_tracked = (e_res * h_field).sum(dim=(1, 2))

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        max_single_err = 0.0
        for _ in range(max(1, int(n_single_moves))):
            b = int(torch.randint(0, b_cnt, (1,), generator=gen).item())
            delta_b = torch.randn((m_rows, 8), generator=gen, dtype=torch.float64).to(device=dev) * 0.25
            de_inc = compute_single_block_delta_energy(delta_b, h_field[:, b, :], h_blk[b, b])

            e_before_full = compute_hessian_quadratic_energy(e_res, h64)
            q64[:, b, :] = q64[:, b, :] + delta_b
            e_res[:, b, :] = e_res[:, b, :] + delta_b
            h_field = h_field + (delta_b @ h64[b * 8 : (b + 1) * 8, :]).view(m_rows, b_cnt, 8)
            e_tracked = e_tracked + de_inc
            e_after_full = compute_hessian_quadratic_energy(e_res, h64)

            step_err = float(((e_after_full - e_before_full) - de_inc).abs().amax().item())
            max_single_err = max(max_single_err, step_err)

        max_pair_err = 0.0
        for _ in range(max(0, int(n_pair_moves))):
            a = int(torch.randint(0, b_cnt, (1,), generator=gen).item())
            b = int(torch.randint(0, b_cnt - 1, (1,), generator=gen).item())
            if b >= a:
                b += 1
            da = torch.randn((m_rows, 8), generator=gen, dtype=torch.float64).to(device=dev) * 0.25
            db = torch.randn((m_rows, 8), generator=gen, dtype=torch.float64).to(device=dev) * 0.25
            de_inc = compute_coupled_pair_delta_energy(
                da, db, h_field[:, a, :], h_field[:, b, :], h_blk[a, a], h_blk[b, b], h_blk[a, b]
            )

            e_before_full = compute_hessian_quadratic_energy(e_res, h64)
            q64[:, a, :] = q64[:, a, :] + da
            q64[:, b, :] = q64[:, b, :] + db
            e_res[:, a, :] = e_res[:, a, :] + da
            e_res[:, b, :] = e_res[:, b, :] + db
            h_field = h_field + (
                da @ h64[a * 8 : (a + 1) * 8, :] + db @ h64[b * 8 : (b + 1) * 8, :]
            ).view(m_rows, b_cnt, 8)
            e_tracked = e_tracked + de_inc
            e_after_full = compute_hessian_quadratic_energy(e_res, h64)

            step_err = float(((e_after_full - e_before_full) - de_inc).abs().amax().item())
            max_pair_err = max(max_pair_err, step_err)

        e_final_full = compute_hessian_quadratic_energy(q64 - w64, h64)
        max_cum_err = float((e_tracked - e_final_full).abs().amax().item())
        h_field_full = ((q64 - w64).reshape(m_rows, b_cnt * 8) @ h64).view(m_rows, b_cnt, 8)
        max_field_err = float((h_field - h_field_full).abs().amax().item())

        tol_f = float(tol)
        passed = bool(
            math.isfinite(max_single_err)
            and math.isfinite(max_pair_err)
            and math.isfinite(max_cum_err)
            and math.isfinite(max_field_err)
            and max_single_err < tol_f
            and max_pair_err < tol_f
            and max_cum_err < tol_f
            and max_field_err < tol_f
        )
        return _sanitize_json(
            {
                "n_single_moves": int(n_single_moves),
                "n_pair_moves": int(n_pair_moves),
                "max_abs_single_delta_err": max_single_err,
                "max_abs_pair_delta_err": max_pair_err,
                "max_abs_cumulative_energy_err": max_cum_err,
                "max_abs_field_err": max_field_err,
                "tolerance": tol_f,
                "parity_passed": passed,
            }
        )


# =============================================================================
# 2. Spin-Glass / SQA Config & E8 Lattice Geometry Precomputation
# =============================================================================


@dataclass(frozen=True)
class SpinGlassAnnealConfig:
    """Configuration for Parallel-Tempering + Trotterized SQA + Coupled-Pair Tunneling."""

    n_replicas: int = 4
    n_sweeps: int = 8
    n_outer_passes: int = 2
    beta_min: float = 0.6
    beta_max: float = 28.0
    gamma_start: float = 2.0
    gamma_end: float = 0.05
    enable_replica_exchange: bool = True
    enable_trotter_coupling: bool = True
    enable_coupled_pair_tunneling: bool = True
    top_frustrated_pairs: int = 24
    pair_candidate_k: int = 12
    voronoi_candidate_k: int = 40
    quench_passes: int = 3
    seed: int = 2026

    def __post_init__(self) -> None:
        if int(self.n_replicas) < 1:
            raise ValueError(f"n_replicas must be >= 1, got {self.n_replicas}")
        if int(self.n_sweeps) < 0:
            raise ValueError(f"n_sweeps must be >= 0, got {self.n_sweeps}")
        if int(self.n_outer_passes) < 1:
            raise ValueError(f"n_outer_passes must be >= 1, got {self.n_outer_passes}")
        if not (math.isfinite(self.beta_min) and self.beta_min > 0.0):
            raise ValueError(f"beta_min must be finite and > 0, got {self.beta_min}")
        if not (math.isfinite(self.beta_max) and self.beta_max >= self.beta_min):
            raise ValueError(f"beta_max must be finite and >= beta_min ({self.beta_min}), got {self.beta_max}")
        if not (math.isfinite(self.gamma_start) and self.gamma_start >= 0.0):
            raise ValueError(f"gamma_start must be finite and >= 0, got {self.gamma_start}")
        if not (math.isfinite(self.gamma_end) and 0.0 <= self.gamma_end <= self.gamma_start):
            raise ValueError(
                f"gamma_end must be finite in [0, gamma_start ({self.gamma_start})], got {self.gamma_end}"
            )
        if int(self.top_frustrated_pairs) < 0:
            raise ValueError(f"top_frustrated_pairs must be >= 0, got {self.top_frustrated_pairs}")
        if int(self.pair_candidate_k) < 2:
            raise ValueError(f"pair_candidate_k must be >= 2, got {self.pair_candidate_k}")
        if int(self.voronoi_candidate_k) < 4:
            raise ValueError(f"voronoi_candidate_k must be >= 4, got {self.voronoi_candidate_k}")
        if int(self.quench_passes) < 0:
            raise ValueError(f"quench_passes must be >= 0, got {self.quench_passes}")


_E8_SHORT_ROOT_COSET_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_e8_short_vectors_and_coset_deltas(
    modulus: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(vecs_256_f64, dk_mod_256_i64)` for the 240 E8 roots + 16 axis vectors in `E8 / (M E8)`."""
    m_int = int(modulus)
    key = (m_int, str(device))
    cached = _E8_SHORT_ROOT_COSET_CACHE.get(key)
    if cached is not None:
        return cached

    vecs = build_e8_shell_256_codebook(device=device, dtype=torch.float64)  # (256, 8)
    _, g_inv = _e8_generator_matrices(device, dtype=torch.float64)
    dk_int = torch.round(vecs @ g_inv).to(torch.int64)
    dk_mod = torch.remainder(dk_int, m_int).contiguous()
    _E8_SHORT_ROOT_COSET_CACHE[key] = (vecs.contiguous(), dk_mod)
    return _E8_SHORT_ROOT_COSET_CACHE[key]


def _select_top_frustrated_pairs(
    h_blk_f64: torch.Tensor,
    max_pairs: int,
) -> list[tuple[int, int, float]]:
    """Select up to `max_pairs` strongly coupled off-diagonal block pairs `(a, b)` ranked by `||H_{a,b}||_F`."""
    b_cnt = int(h_blk_f64.shape[0])
    if b_cnt < 2 or max_pairs <= 0:
        return []
    norms = h_blk_f64.pow(2).sum(dim=(-1, -2)).sqrt()  # (B, B)
    diag_scale = float(torch.diagonal(norms).mean().clamp_min(1e-12).item())
    threshold = 1e-10 * diag_scale
    pairs: list[tuple[int, int, float]] = []
    for a in range(b_cnt):
        for b in range(a + 1, b_cnt):
            val = float(norms[a, b].item())
            if val > threshold:
                pairs.append((a, b, val))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[: int(max_pairs)]


def _compute_suzuki_trotter_j_perp(
    gamma_t: float,
    beta_eff: float,
    n_replicas: int,
) -> float:
    """Suzuki-Trotter inter-slice ferromagnetic coupling `J_perp = -(1/(2 beta)) ln tanh(beta Gamma / R)`."""
    if n_replicas < 2 or gamma_t <= 0.0:
        return 0.0
    arg = max(1e-4, min(6.0, (float(beta_eff) * float(gamma_t)) / float(n_replicas)))
    th = max(1e-7, min(1.0 - 1e-7, math.tanh(arg)))
    j_perp = -math.log(th) / max(1e-8, 2.0 * float(beta_eff))
    # Cap at moderate scale relative to unit normalized energy so replicas stay ergodic
    return max(0.0, min(1.5, float(j_perp)))


def _build_beta_ladder(
    n_replicas: int,
    beta_min: float,
    beta_max: float,
    device: torch.device,
) -> torch.Tensor:
    """Geometric inverse-temperature ladder `[beta_min, ..., beta_max]` of shape `(R,)`."""
    if n_replicas == 1:
        return torch.tensor([float(beta_max)], dtype=torch.float64, device=device)
    log_lo = math.log(float(beta_min))
    log_hi = math.log(float(beta_max))
    return torch.exp(torch.linspace(log_lo, log_hi, int(n_replicas), dtype=torch.float64, device=device))


def _unpack_pkg_to_aligned_codes(
    pkg: PackedE8Weight,
    *,
    cb_1bit_f64: torch.Tensor | None,
    voronoi_lut_f64: torch.Tensor | None,
    radix_weights: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Unpack a standard `PackedE8Weight` into exact FP64 aligned codebook vectors `c_all` `(M, B, 8)`."""
    m_rows = int(pkg.orig_shape[0])
    b_cnt = int(pkg.padded_in_features) // 8
    dev = pkg.packed_codes.device
    g_c = float(pkg.cubic_gamma)

    if pkg.mode == "e8_1bit":
        assert cb_1bit_f64 is not None
        idx_init = pkg.packed_codes.to(device=dev, dtype=torch.long).view(m_rows, b_cnt).contiguous()
        c_init = cb_1bit_f64[idx_init]  # (M, B, 8) fp64
        return idx_init, None, c_init

    assert voronoi_lut_f64 is not None and radix_weights is not None
    if pkg.mode == "e8_1p6bit":
        k_mod = _unpack_trits_base3_u8(pkg.packed_codes, pkg.packed_trit_count).view(m_rows, b_cnt, 8)
    elif pkg.mode == "e8_2bit":
        k_mod = _unpack_u16_to_u2_8(pkg.packed_codes).view(m_rows, b_cnt, 8)
    else:
        raise ValueError(f"Unsupported E8 mode {pkg.mode!r}")
    k_mod_l = k_mod.to(device=dev, dtype=torch.long).contiguous()
    lut_idx = (k_mod_l * radix_weights).sum(dim=-1)
    c_init = voronoi_lut_f64[lut_idx] + float(pkg.shift_val)
    if g_c != 0.0:
        c_init = cubic_compand_forward(c_init, g_c)
    return None, k_mod_l, c_init


def _closed_form_hessian_row_scales_fp16(
    w_aligned_2d: torch.Tensor,
    c_all_2d: torch.Tensor,
    h_aligned_f64: torch.Tensor,
    cur_scales_fp16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact closed-form Hessian-optimal FP16 row scales with strict per-row monotone guard."""
    hw_2d = w_aligned_2d @ h_aligned_f64
    hc_2d = c_all_2d @ h_aligned_f64
    num_h = (w_aligned_2d * hc_2d).sum(dim=-1)
    den_h = (c_all_2d * hc_2d).sum(dim=-1)
    s_cur_f64 = cur_scales_fp16.to(torch.float64)
    s_opt = torch.where(den_h > 1e-12, num_h / den_h.clamp_min(1e-12), s_cur_f64)
    s_opt = torch.where(torch.isfinite(s_opt), s_opt.clamp(-65000.0, 65000.0), s_cur_f64)
    s_opt_fp16 = s_opt.to(torch.float16)

    s_cur_w = cur_scales_fp16.to(torch.float64).unsqueeze(-1)
    s_opt_w = s_opt_fp16.to(torch.float64).unsqueeze(-1)
    e_cur = ((c_all_2d * s_cur_w - w_aligned_2d) * (hc_2d * s_cur_w - hw_2d)).sum(dim=-1)
    e_opt = ((c_all_2d * s_opt_w - w_aligned_2d) * (hc_2d * s_opt_w - hw_2d)).sum(dim=-1)
    pick_opt = e_opt < e_cur
    best_s = torch.where(pick_opt, s_opt_fp16, cur_scales_fp16)
    best_e = torch.where(pick_opt, e_opt, e_cur)
    return best_s.contiguous(), best_e


# =============================================================================
# 3. Core Ising / SQA Spin-Glass Lattice Quantizer (`IsingAnnealedE8Quantizer`)
# =============================================================================


class IsingAnnealedE8Quantizer:
    """Statistical-Physics Spin-Glass / SQA E8 Lattice Quantizer (0.0 extra weight bits).

    Warm-starts from `ldlq_e8_quantize` and performs vectorized Parallel-Tempering +
    Trotterized Transverse-Field Simulated Quantum Annealing (`SQA`) + Coupled-Pair
    Frustrated Dimer Tunneling + Deterministic Zero-Temperature Quench + Closed-Form
    Hessian FP16 Row Rescaling with a strict per-row monotone never-worse guarantee.
    """

    SUPPORTED_MODES: tuple[str, ...] = ("e8_1bit", "e8_1p6bit", "e8_2bit")

    def __init__(self, config: SpinGlassAnnealConfig | None = None) -> None:
        self.config: SpinGlassAnnealConfig = config if config is not None else SpinGlassAnnealConfig()

    def _run_sqa_1bit(
        self,
        *,
        w_aligned_3d: torch.Tensor,   # (M, B, 8) fp64
        idx_init: torch.Tensor,       # (M, B) int64
        scales_fp16: torch.Tensor,    # (M,) fp16
        cb_f64: torch.Tensor,         # (256, 8) fp64
        h_aligned_f64: torch.Tensor,  # (N_pad, N_pad) fp64
        h_blk_f64: torch.Tensor,      # (B, B, 8, 8) fp64
        pairs: list[tuple[int, int, float]],
        gen: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Vectorized PT + SQA + Coupled-Pair Tunneling for exact 256-codeword `e8_1bit`."""
        cfg = self.config
        dev = w_aligned_3d.device
        m_rows, b_cnt, _ = w_aligned_3d.shape
        n_pad = b_cnt * 8
        r_cnt = int(cfg.n_replicas)

        cb_t = cb_f64.t().contiguous()  # (8, 256)
        # Precompute exact within-block quadratic self-energy: (B, 256)
        # cb_self_h[b, k] = c_k H_{b,b} c_k^T
        cb_self_h = torch.einsum("ki,bij,kj->bk", cb_f64, h_blk_f64[torch.arange(b_cnt, device=dev), torch.arange(b_cnt, device=dev)], cb_f64).contiguous()

        s_f64 = scales_fp16.to(device=dev, dtype=torch.float64)  # (M,)
        active_row = s_f64.abs() > 1e-12
        # Scale-invariant characteristic single-block energy per row: median_b(s_m^2 * ||H_{b,b}||_F / 4)
        diag_blk_norm = h_blk_f64[torch.arange(b_cnt, device=dev), torch.arange(b_cnt, device=dev)].pow(2).sum(dim=(-1, -2)).sqrt()
        med_blk_norm = float(diag_blk_norm.median().clamp_min(1e-12).item())
        row_e_scale = (s_f64.pow(2) * med_blk_norm * 0.25).clamp_min(1e-12)  # (M,)

        beta_ladder = _build_beta_ladder(r_cnt, cfg.beta_min, cfg.beta_max, dev)  # (R,)
        # Effective per-replica, per-row inverse temperature: (R, M)
        beta_rm = beta_ladder.unsqueeze(1) / row_e_scale.unsqueeze(0)
        beta_mid = float(beta_ladder[r_cnt // 2].item())

        # Precompute flat H_rows slices for O(B) field updates
        h_rows_blk = [h_aligned_f64[b * 8 : (b + 1) * 8, :].contiguous() for b in range(b_cnt)]
        s2_m = s_f64.pow(2).unsqueeze(-1)
        two_s_m = (2.0 * s_f64).unsqueeze(-1)
        k_pair = min(int(cfg.pair_candidate_k), 256)

        single_moves_accepted = 0
        pair_moves_accepted = 0
        pair_barrier_tunnels = 0
        swaps_attempted = 0
        swaps_accepted = 0
        quench_single_moves = 0
        quench_pair_moves = 0
        max_quench_drift = 0.0

        def _quench_1bit(
            start_idx: torch.Tensor,
            *,
            do_pairs: bool,
            n_passes: int,
        ) -> tuple[torch.Tensor, torch.Tensor, float]:
            nonlocal quench_single_moves, quench_pair_moves, pair_barrier_tunnels
            q_idx_l = start_idx.clone()
            q_vec_l = cb_f64[q_idx_l] * s_f64.view(m_rows, 1, 1)
            q_res_l = q_vec_l - w_aligned_3d
            q_hf_l = (q_res_l.reshape(m_rows, n_pad) @ h_aligned_f64).view(m_rows, b_cnt, 8)
            q_e_l = (q_res_l * q_hf_l).sum(dim=(1, 2))
            m_arange_l = torch.arange(m_rows, device=dev)
            for _qp in range(int(n_passes)):
                moved = False
                for b in range(b_cnt):
                    h_bb = h_blk_f64[b, b]
                    cur_ib = q_idx_l[:, b]
                    cur_qb = q_vec_l[:, b, :]
                    g_b = q_hf_l[:, b, :] - (cur_qb @ h_bb)
                    cand_eb = s2_m * cb_self_h[b].unsqueeze(0) + two_s_m * (g_b @ cb_t)
                    cur_eb = cand_eb.gather(1, cur_ib.unsqueeze(1)).squeeze(1)
                    best_eb, new_ib = cand_eb.min(dim=-1)
                    de_best = best_eb - cur_eb
                    accept = active_row & (de_best < -1e-12) & (new_ib != cur_ib)
                    if bool(accept.any().item()):
                        moved = True
                        quench_single_moves += int(accept.sum().item())
                        upd_ib = torch.where(accept, new_ib, cur_ib)
                        new_qb = cb_f64[upd_ib] * s_f64.unsqueeze(-1)
                        delta_b = new_qb - cur_qb
                        q_idx_l[:, b] = upd_ib
                        q_vec_l[:, b, :] = new_qb
                        q_res_l[:, b, :] = new_qb - w_aligned_3d[:, b, :]
                        q_hf_l = q_hf_l + (delta_b @ h_rows_blk[b]).view(m_rows, b_cnt, 8)
                        q_e_l = q_e_l + torch.where(accept, de_best, torch.zeros_like(de_best))
                if do_pairs and len(pairs) > 0:
                    for a, b, _strength in pairs:
                        h_aa = h_blk_f64[a, a]
                        h_bb = h_blk_f64[b, b]
                        h_ab = h_blk_f64[a, b]
                        cur_ia = q_idx_l[:, a]
                        cur_ib = q_idx_l[:, b]
                        cur_qa = q_vec_l[:, a, :]
                        cur_qb = q_vec_l[:, b, :]
                        hf_a = q_hf_l[:, a, :]
                        hf_b = q_hf_l[:, b, :]
                        g_a = hf_a - (cur_qa @ h_aa)
                        g_b = hf_b - (cur_qb @ h_bb)
                        eb_a = s2_m * cb_self_h[a].unsqueeze(0) + two_s_m * (g_a @ cb_t)
                        eb_b = s2_m * cb_self_h[b].unsqueeze(0) + two_s_m * (g_b @ cb_t)
                        top_a = torch.topk(eb_a, k=k_pair - 1, dim=-1, largest=False).indices
                        top_b = torch.topk(eb_b, k=k_pair - 1, dim=-1, largest=False).indices
                        cand_ia = torch.cat([cur_ia.unsqueeze(1), top_a], dim=1)
                        cand_ib = torch.cat([cur_ib.unsqueeze(1), top_b], dim=1)
                        cand_qa = cb_f64[cand_ia] * s_f64.view(-1, 1, 1)
                        cand_qb = cb_f64[cand_ib] * s_f64.view(-1, 1, 1)
                        da = cand_qa - cur_qa.unsqueeze(1)
                        db = cand_qb - cur_qb.unsqueeze(1)
                        de_a = 2.0 * (da * hf_a.unsqueeze(1)).sum(dim=-1) + ((da @ h_aa) * da).sum(dim=-1)
                        de_b = 2.0 * (db * hf_b.unsqueeze(1)).sum(dim=-1) + ((db @ h_bb) * db).sum(dim=-1)
                        cross = 2.0 * torch.bmm(da @ h_ab, db.transpose(1, 2))
                        de_pair = de_a.unsqueeze(2) + de_b.unsqueeze(1) + cross
                        de_pair[:, 0, 0] = 0.0
                        de_flat = de_pair.reshape(m_rows, k_pair * k_pair)
                        best_dp, best_pf = de_flat.min(dim=-1)
                        accept_p = active_row & (best_dp < -1e-12)
                        if bool(accept_p.any().item()):
                            moved = True
                            quench_pair_moves += int(accept_p.sum().item())
                            pa = torch.where(accept_p, best_pf // k_pair, torch.zeros_like(best_pf))
                            pb = torch.where(accept_p, best_pf % k_pair, torch.zeros_like(best_pf))
                            de_pa_s = de_a[m_arange_l, pa]
                            de_pb_s = de_b[m_arange_l, pb]
                            tunnels_q = accept_p & (de_pa_s > 1e-12) & (de_pb_s > 1e-12)
                            pair_barrier_tunnels += int(tunnels_q.sum().item())

                            sel_da = da[m_arange_l, pa]
                            sel_db = db[m_arange_l, pb]
                            q_idx_l[:, a] = cand_ia[m_arange_l, pa]
                            q_idx_l[:, b] = cand_ib[m_arange_l, pb]
                            q_vec_l[:, a, :] = cur_qa + sel_da
                            q_vec_l[:, b, :] = cur_qb + sel_db
                            q_res_l[:, a, :] = q_vec_l[:, a, :] - w_aligned_3d[:, a, :]
                            q_res_l[:, b, :] = q_vec_l[:, b, :] - w_aligned_3d[:, b, :]
                            q_hf_l = q_hf_l + (sel_da @ h_rows_blk[a] + sel_db @ h_rows_blk[b]).view(m_rows, b_cnt, 8)
                            q_e_l = q_e_l + torch.where(accept_p, best_dp, torch.zeros_like(best_dp))
                if not moved:
                    break
            e_scr_l = compute_hessian_quadratic_energy(q_vec_l - w_aligned_3d, h_aligned_f64)
            drift_l = float((q_e_l - e_scr_l).abs().amax().item())
            return q_idx_l, e_scr_l, drift_l

        # ---- Phase 0: Basin-Hopping Greedy 1-Block Anchor (when annealing sweeps > 0) ----
        if int(cfg.n_sweeps) > 0 and int(cfg.quench_passes) > 0:
            seed_idx, _e_anc, d_anc = _quench_1bit(idx_init, do_pairs=False, n_passes=int(cfg.quench_passes))
            max_quench_drift = max(max_quench_drift, d_anc)
        else:
            seed_idx = idx_init

        # Replicate anchor state across R Trotter / PT replicas: (R, M, B)
        idx_rm = seed_idx.unsqueeze(0).expand(r_cnt, m_rows, b_cnt).clone()
        c_rm = cb_f64[idx_rm]  # (R, M, B, 8)
        q_rm = c_rm * s_f64.view(1, m_rows, 1, 1)
        e_res = q_rm - w_aligned_3d.unsqueeze(0)  # (R, M, B, 8)
        h_field = (e_res.reshape(r_cnt * m_rows, n_pad) @ h_aligned_f64).view(r_cnt, m_rows, b_cnt, 8)
        e_cur = (e_res * h_field).sum(dim=(2, 3))  # (R, M)

        best_e = e_cur[0].clone()     # (M,)
        best_idx = seed_idx.clone()   # (M, B)

        s_rm = s_f64.unsqueeze(0).expand(r_cnt, m_rows).reshape(r_cnt * m_rows)
        s2_rm = s_rm.pow(2).unsqueeze(-1)  # (RM, 1)
        two_s_rm = (2.0 * s_rm).unsqueeze(-1)  # (RM, 1)
        beta_flat = beta_rm.reshape(r_cnt * m_rows, 1)
        active_flat = active_row.unsqueeze(0).expand(r_cnt, m_rows).reshape(r_cnt * m_rows)

        # ---- Phase A: Parallel-Tempering + Trotterized SQA Sweeps ----
        for sweep in range(int(cfg.n_sweeps)):
            frac = float(sweep) / float(max(1, int(cfg.n_sweeps) - 1)) if int(cfg.n_sweeps) > 1 else 1.0
            gamma_t = float(cfg.gamma_start) + (float(cfg.gamma_end) - float(cfg.gamma_start)) * frac
            j_perp = (
                _compute_suzuki_trotter_j_perp(gamma_t, beta_mid, r_cnt)
                if (cfg.enable_trotter_coupling and r_cnt >= 2)
                else 0.0
            )
            order = torch.randperm(b_cnt, generator=gen).tolist()

            for b in order:
                h_bb = h_blk_f64[b, b]
                cur_idx_b = idx_rm[:, :, b].reshape(r_cnt * m_rows)  # (RM,)
                cur_q_b = q_rm[:, :, b, :].reshape(r_cnt * m_rows, 8)  # (RM, 8)
                hf_b = h_field[:, :, b, :].reshape(r_cnt * m_rows, 8)  # (RM, 8)
                # External field independent of current block b: g_b = h_b - q_b H_{b,b}
                g_b = hf_b - (cur_q_b @ h_bb)
                # Exact classical block energy across ALL 256 codewords:
                # E_b(c_k) = s^2 * (c_k H_{b,b} c_k^T) + 2 s <c_k, g_b>
                cand_eb = s2_rm * cb_self_h[b].unsqueeze(0) + two_s_rm * (g_b @ cb_t)  # (RM, 256)
                cur_eb = cand_eb.gather(1, cur_idx_b.unsqueeze(1))  # (RM, 1)
                de_cl = cand_eb - cur_eb  # EXACT delta E_1 for every codeword!

                # Trotter inter-slice transverse-field coupling (keeps exact classical dE tracked separately!)
                if j_perp > 0.0:
                    q_prev = torch.roll(q_rm[:, :, b, :], shifts=1, dims=0)
                    q_next = torch.roll(q_rm[:, :, b, :], shifts=-1, dims=0)
                    q_nbr = (0.5 * (q_prev + q_next)).reshape(r_cnt * m_rows, 8)
                    # Normalized squared distance scaled by row_e_scale so J_perp is scale-invariant
                    norm_fac = (j_perp * row_e_scale).unsqueeze(0).expand(r_cnt, m_rows).reshape(r_cnt * m_rows, 1)
                    inv_s2 = (1.0 / s2_rm.clamp_min(1e-12))
                    # ||s*c - q_nbr||^2 = s^2 ||c||^2 - 2 s <c, q_nbr> + ||q_nbr||^2
                    cb_n2 = cb_f64.pow(2).sum(dim=-1).unsqueeze(0)  # (1, 256)
                    trot_all = (s2_rm * cb_n2 - two_s_rm * (q_nbr @ cb_t)) * inv_s2
                    trot_cur = trot_all.gather(1, cur_idx_b.unsqueeze(1))
                    de_eff = (de_cl / float(r_cnt)) + norm_fac * (trot_all - trot_cur)
                else:
                    de_eff = de_cl

                logits = -(beta_flat * de_eff)
                logits = logits - logits.amax(dim=-1, keepdim=True)
                probs = torch.softmax(logits, dim=-1)
                u_rand = torch.rand((r_cnt * m_rows, 1), generator=gen, dtype=torch.float64).to(device=dev)
                cdf = torch.cumsum(probs, dim=-1)
                cdf[:, -1] = 1.0
                new_idx_b = torch.searchsorted(cdf, u_rand).squeeze(-1).clamp(0, 255)
                new_idx_b = torch.where(active_flat, new_idx_b, cur_idx_b)

                changed = new_idx_b != cur_idx_b
                if bool(changed.any().item()):
                    single_moves_accepted += int(changed.sum().item())
                    new_q_b = cb_f64[new_idx_b] * s_rm.unsqueeze(-1)
                    delta_b = new_q_b - cur_q_b
                    de_chosen = de_cl.gather(1, new_idx_b.unsqueeze(1)).squeeze(1)

                    idx_rm[:, :, b] = new_idx_b.view(r_cnt, m_rows)
                    q_rm[:, :, b, :] = new_q_b.view(r_cnt, m_rows, 8)
                    e_res[:, :, b, :] = q_rm[:, :, b, :] - w_aligned_3d[:, b, :].unsqueeze(0)
                    h_field = h_field + (delta_b @ h_rows_blk[b]).view(r_cnt, m_rows, b_cnt, 8)
                    e_cur = e_cur + de_chosen.view(r_cnt, m_rows)

                    # Track global lowest classical energy state per row across all replicas
                    min_e_r, min_r_idx = e_cur.min(dim=0)
                    improved = min_e_r < best_e
                    if bool(improved.any().item()):
                        best_e = torch.where(improved, min_e_r, best_e)
                        row_arange = torch.arange(m_rows, device=dev)
                        best_cand_idx = idx_rm[min_r_idx, row_arange, :]
                        best_idx = torch.where(improved.unsqueeze(-1), best_cand_idx, best_idx)

            # ---- Coupled-Pair Quantum-Tunneling Moves on Top Frustrated Pairs ----
            if cfg.enable_coupled_pair_tunneling and len(pairs) > 0:
                for a, b, _strength in pairs:
                    h_aa = h_blk_f64[a, a]
                    h_bb = h_blk_f64[b, b]
                    h_ab = h_blk_f64[a, b]

                    cur_ia = idx_rm[:, :, a].reshape(r_cnt * m_rows)
                    cur_ib = idx_rm[:, :, b].reshape(r_cnt * m_rows)
                    cur_qa = q_rm[:, :, a, :].reshape(r_cnt * m_rows, 8)
                    cur_qb = q_rm[:, :, b, :].reshape(r_cnt * m_rows, 8)
                    hf_a = h_field[:, :, a, :].reshape(r_cnt * m_rows, 8)
                    hf_b = h_field[:, :, b, :].reshape(r_cnt * m_rows, 8)

                    # Select top-(k_pair-1) lowest single-block energy candidates + guaranteed current state at pos 0
                    g_a = hf_a - (cur_qa @ h_aa)
                    g_b = hf_b - (cur_qb @ h_bb)
                    eb_a = s2_rm * cb_self_h[a].unsqueeze(0) + two_s_rm * (g_a @ cb_t)
                    eb_b = s2_rm * cb_self_h[b].unsqueeze(0) + two_s_rm * (g_b @ cb_t)
                    top_a = torch.topk(eb_a, k=k_pair - 1, dim=-1, largest=False).indices
                    top_b = torch.topk(eb_b, k=k_pair - 1, dim=-1, largest=False).indices
                    cand_ia = torch.cat([cur_ia.unsqueeze(1), top_a], dim=1)  # (RM, Kp)
                    cand_ib = torch.cat([cur_ib.unsqueeze(1), top_b], dim=1)  # (RM, Kp)

                    cand_qa = cb_f64[cand_ia] * s_rm.view(-1, 1, 1)  # (RM, Kp, 8)
                    cand_qb = cb_f64[cand_ib] * s_rm.view(-1, 1, 1)  # (RM, Kp, 8)
                    da = cand_qa - cur_qa.unsqueeze(1)  # (RM, Kp, 8), da[:, 0] == 0
                    db = cand_qb - cur_qb.unsqueeze(1)  # (RM, Kp, 8), db[:, 0] == 0

                    de_a = 2.0 * (da * hf_a.unsqueeze(1)).sum(dim=-1) + ((da @ h_aa) * da).sum(dim=-1)  # (RM, Kp)
                    de_b = 2.0 * (db * hf_b.unsqueeze(1)).sum(dim=-1) + ((db @ h_bb) * db).sum(dim=-1)  # (RM, Kp)
                    cross = 2.0 * torch.bmm(da @ h_ab, db.transpose(1, 2))  # (RM, Kp, Kp)
                    de_pair = de_a.unsqueeze(2) + de_b.unsqueeze(1) + cross  # (RM, Kp, Kp)
                    de_pair[:, 0, 0] = 0.0

                    de_pair_flat = de_pair.reshape(r_cnt * m_rows, k_pair * k_pair)
                    logits_p = -(beta_flat * de_pair_flat)
                    logits_p = logits_p - logits_p.amax(dim=-1, keepdim=True)
                    probs_p = torch.softmax(logits_p, dim=-1)
                    u_p = torch.rand((r_cnt * m_rows, 1), generator=gen, dtype=torch.float64).to(device=dev)
                    cdf_p = torch.cumsum(probs_p, dim=-1)
                    cdf_p[:, -1] = 1.0
                    pick_flat = torch.searchsorted(cdf_p, u_p).squeeze(-1).clamp(0, k_pair * k_pair - 1)
                    pick_flat = torch.where(active_flat, pick_flat, torch.zeros_like(pick_flat))

                    pa = pick_flat // k_pair
                    pb = pick_flat % k_pair
                    rm_arange = torch.arange(r_cnt * m_rows, device=dev)
                    new_ia = cand_ia[rm_arange, pa]
                    new_ib = cand_ib[rm_arange, pb]
                    changed_p = (new_ia != cur_ia) | (new_ib != cur_ib)
                    if bool(changed_p.any().item()):
                        pair_moves_accepted += int(changed_p.sum().item())
                        # Count genuine tunneling moves where both single-block moves > 0 yet joint dE < 0
                        de_pa_single = de_a[rm_arange, pa]
                        de_pb_single = de_b[rm_arange, pb]
                        de_chosen_p = de_pair_flat[rm_arange, pick_flat]
                        tunnels = changed_p & (de_pa_single > 1e-12) & (de_pb_single > 1e-12) & (de_chosen_p < -1e-12)
                        pair_barrier_tunnels += int(tunnels.sum().item())

                        sel_da = da[rm_arange, pa]
                        sel_db = db[rm_arange, pb]
                        idx_rm[:, :, a] = new_ia.view(r_cnt, m_rows)
                        idx_rm[:, :, b] = new_ib.view(r_cnt, m_rows)
                        q_rm[:, :, a, :] = (cur_qa + sel_da).view(r_cnt, m_rows, 8)
                        q_rm[:, :, b, :] = (cur_qb + sel_db).view(r_cnt, m_rows, 8)
                        e_res[:, :, a, :] = q_rm[:, :, a, :] - w_aligned_3d[:, a, :].unsqueeze(0)
                        e_res[:, :, b, :] = q_rm[:, :, b, :] - w_aligned_3d[:, b, :].unsqueeze(0)
                        h_field = h_field + (
                            sel_da @ h_rows_blk[a] + sel_db @ h_rows_blk[b]
                        ).view(r_cnt, m_rows, b_cnt, 8)
                        e_cur = e_cur + de_chosen_p.view(r_cnt, m_rows)

                        min_e_r, min_r_idx = e_cur.min(dim=0)
                        improved = min_e_r < best_e
                        if bool(improved.any().item()):
                            best_e = torch.where(improved, min_e_r, best_e)
                            row_arange = torch.arange(m_rows, device=dev)
                            best_cand_idx = idx_rm[min_r_idx, row_arange, :]
                            best_idx = torch.where(improved.unsqueeze(-1), best_cand_idx, best_idx)

            # ---- Parallel-Tempering Replica Exchange ----
            if cfg.enable_replica_exchange and r_cnt >= 2:
                parity = sweep & 1
                for r in range(parity, r_cnt - 1, 2):
                    swaps_attempted += m_rows
                    # Exact Metropolis-Hastings criterion: exp((beta_r - beta_{r+1}) * (E_r - E_{r+1}))
                    log_acc = (beta_rm[r] - beta_rm[r + 1]) * (e_cur[r] - e_cur[r + 1])
                    u_sw = torch.rand((m_rows,), generator=gen, dtype=torch.float64).to(device=dev)
                    do_swap = (log_acc >= 0.0) | (u_sw < torch.exp(log_acc.clamp(max=0.0)))
                    do_swap = do_swap & active_row
                    if bool(do_swap.any().item()):
                        swaps_accepted += int(do_swap.sum().item())
                        m2 = do_swap.unsqueeze(-1)
                        m3 = do_swap.view(m_rows, 1, 1)
                        tmp_idx = idx_rm[r].clone()
                        idx_rm[r] = torch.where(m2, idx_rm[r + 1], idx_rm[r])
                        idx_rm[r + 1] = torch.where(m2, tmp_idx, idx_rm[r + 1])

                        tmp_q = q_rm[r].clone()
                        q_rm[r] = torch.where(m3, q_rm[r + 1], q_rm[r])
                        q_rm[r + 1] = torch.where(m3, tmp_q, q_rm[r + 1])

                        tmp_er = e_res[r].clone()
                        e_res[r] = torch.where(m3, e_res[r + 1], e_res[r])
                        e_res[r + 1] = torch.where(m3, tmp_er, e_res[r + 1])

                        tmp_hf = h_field[r].clone()
                        h_field[r] = torch.where(m3, h_field[r + 1], h_field[r])
                        h_field[r + 1] = torch.where(m3, tmp_hf, h_field[r + 1])

                        tmp_e = e_cur[r].clone()
                        e_cur[r] = torch.where(do_swap, e_cur[r + 1], e_cur[r])
                        e_cur[r + 1] = torch.where(do_swap, tmp_e, e_cur[r + 1])

        # ---- Phase B: Multi-Basin Zero-Temperature 1-Block + Coupled-Pair Quench ----
        q_idx, e_scratch, d_b1 = _quench_1bit(
            best_idx,
            do_pairs=bool(cfg.enable_coupled_pair_tunneling),
            n_passes=int(cfg.quench_passes),
        )
        max_quench_drift = max(max_quench_drift, d_b1)

        if int(cfg.n_sweeps) > 0 and int(cfg.quench_passes) > 0:
            # Also quench coldest PT replica endpoint and keep strictly lowest basin per row
            q_cold, e_cold, d_b2 = _quench_1bit(
                idx_rm[-1],
                do_pairs=bool(cfg.enable_coupled_pair_tunneling),
                n_passes=int(cfg.quench_passes),
            )
            max_quench_drift = max(max_quench_drift, d_b2)
            pick_cold = e_cold < e_scratch
            q_idx = torch.where(pick_cold.unsqueeze(-1), q_cold, q_idx)
            e_scratch = torch.where(pick_cold, e_cold, e_scratch)

        # Exact incremental energy drift check across BOTH Phase A (PT+SQA) and Phase B (Quench)
        e_phase_a_scratch = compute_hessian_quadratic_energy(e_res, h_aligned_f64)
        drift_phase_a = float((e_cur - e_phase_a_scratch).abs().amax().item())
        max_drift = max(drift_phase_a, max_quench_drift)
        c_final = cb_f64[q_idx]
        stats = {
            "single_moves_accepted": single_moves_accepted,
            "pair_moves_accepted": pair_moves_accepted,
            "quench_single_moves": quench_single_moves,
            "quench_pair_moves": quench_pair_moves,
            "pair_barrier_tunnels": pair_barrier_tunnels,
            "replica_swaps_attempted": swaps_attempted,
            "replica_swaps_accepted": swaps_accepted,
            "max_incremental_energy_drift": max_drift,
        }
        return q_idx, c_final, e_scratch, stats

    def _run_sqa_voronoi(
        self,
        *,
        w_aligned_3d: torch.Tensor,   # (M, B, 8) fp64
        k_mod_init: torch.Tensor,     # (M, B, 8) int64
        scales_fp16: torch.Tensor,    # (M,) fp16
        modulus: int,
        shift_val: float,
        cubic_gamma: float,
        voronoi_lut_f64: torch.Tensor,  # (M^8, 8) fp64
        radix_weights: torch.Tensor,    # (8,) int64
        h_aligned_f64: torch.Tensor,    # (N_pad, N_pad) fp64
        h_blk_f64: torch.Tensor,        # (B, B, 8, 8) fp64
        pairs: list[tuple[int, int, float]],
        gen: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Vectorized PT + SQA + Coupled-Pair Tunneling for `e8_1p6bit` (`M=3`) & `e8_2bit` (`M=4`)."""
        cfg = self.config
        dev = w_aligned_3d.device
        m_rows, b_cnt, _ = w_aligned_3d.shape
        n_pad = b_cnt * 8
        r_cnt = int(cfg.n_replicas)
        mod_int = int(modulus)
        g_c = float(cubic_gamma)

        _, g_inv = _e8_generator_matrices(dev, dtype=torch.float64)
        short_vecs_256, dk_mod_256 = _get_e8_short_vectors_and_coset_deltas(mod_int, dev)
        short_vecs_t = short_vecs_256.t().contiguous()  # (8, 256)

        # Precompute diagonal inverses H_{b,b}^{-1} and softest E8 roots per block b (ellipsoidal neighbors!)
        idx_diag = torch.arange(b_cnt, device=dev)
        h_diag = h_blk_f64[idx_diag, idx_diag]  # (B, 8, 8)
        h_diag_inv = torch.linalg.inv(
            h_diag + 1e-12 * torch.eye(8, dtype=torch.float64, device=dev).unsqueeze(0)
        )
        # Quadratic cost r^T H_{b,b} r for every short E8 vector -> pick softest ellipsoid directions
        k_cand_total = int(cfg.voronoi_candidate_k)
        k_soft = max(4, min(256, k_cand_total // 2))
        k_align = max(2, min(256, k_cand_total - k_soft - 2))
        root_h_cost = torch.einsum("ki,bij,kj->bk", short_vecs_256, h_diag, short_vecs_256)  # (B, 256)
        soft_root_idx_per_b = torch.topk(root_h_cost, k=k_soft, dim=-1, largest=False).indices  # (B, k_soft)

        # Precompute SVD antiferromagnetic-relief E8 root directions for every frustrated pair (a, b)
        pair_svd_roots: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        for a, b, _strength in pairs:
            u_s, _, vh_s = torch.linalg.svd(h_blk_f64[a, b])
            # Top 2 left/right singular vectors with +/- signs -> 4 aligned E8 roots each
            dirs_a = torch.stack([u_s[:, 0], -u_s[:, 0], u_s[:, 1], -u_s[:, 1]], dim=0)  # (4, 8)
            dirs_b = torch.stack([vh_s[0, :], -vh_s[0, :], vh_s[1, :], -vh_s[1, :]], dim=0)  # (4, 8)
            ra = (dirs_a @ short_vecs_t).argmax(dim=-1)  # (4,)
            rb = (dirs_b @ short_vecs_t).argmax(dim=-1)  # (4,)
            pair_svd_roots[(a, b)] = (dk_mod_256[ra], dk_mod_256[rb])  # each (4, 8)

        def _decode_km(km: torch.Tensor) -> torch.Tensor:
            l_idx = (km * radix_weights).sum(dim=-1)
            c_out = voronoi_lut_f64[l_idx] + float(shift_val)
            if g_c != 0.0:
                c_out = cubic_compand_forward(c_out, g_c)
            return c_out

        def _build_block_candidates(
            b: int,
            km_cur: torch.Tensor,     # (N_st, 8) int64
            q_cur: torch.Tensor,      # (N_st, 8) fp64
            hf_b: torch.Tensor,       # (N_st, 8) fp64
            s_vec: torch.Tensor,      # (N_st,) fp64
            s_safe_vec: torch.Tensor, # (N_st,) fp64
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Generate exact valid Voronoi coset candidates around the continuous Hessian optimum `q*_b`."""
            n_st = int(km_cur.shape[0])
            h_bb = h_blk_f64[b, b]
            # Exact continuous optimum in R^8: q*_b = -(h_b - q_b H_{b,b}) H_{b,b}^{-1}
            g_b = hf_b - (q_cur @ h_bb)
            q_star = -(g_b @ h_diag_inv[b])  # (N_st, 8)
            km_snap, c_snap = _voronoi_snap_single_block_fixed_scale(
                q_star,
                s_safe_vec,
                modulus=mod_int,
                shift_val=shift_val,
                cubic_gamma=g_c,
                g_inv=g_inv,
                voronoi_lut=voronoi_lut_f64,
                radix_weights=radix_weights,
            )
            km_snap = km_snap.to(torch.int64)
            # Residual vector in lattice units -> select top-k_align E8 roots aligned with residual!
            u_res = (q_star / s_safe_vec.unsqueeze(-1)) - c_snap  # (N_st, 8)
            align_scores = u_res @ short_vecs_t  # (N_st, 256)
            top_align_idx = torch.topk(align_scores, k=k_align, dim=-1, largest=True).indices  # (N_st, k_align)
            dk_align = dk_mod_256[top_align_idx]  # (N_st, k_align, 8)
            dk_soft = dk_mod_256[soft_root_idx_per_b[b]].unsqueeze(0).expand(n_st, k_soft, 8)

            cand_km_snap_align = torch.remainder(km_snap.unsqueeze(1) + dk_align, mod_int)
            cand_km_snap_soft = torch.remainder(km_snap.unsqueeze(1) + dk_soft, mod_int)
            # Combine: [cur, snap, snap + aligned_roots, snap + soft_hessian_roots]
            cand_km = torch.cat(
                [km_cur.unsqueeze(1), km_snap.unsqueeze(1), cand_km_snap_align, cand_km_snap_soft],
                dim=1,
            )  # (N_st, K, 8)
            cand_c = _decode_km(cand_km)
            cand_q = cand_c * s_vec.view(n_st, 1, 1)
            delta = cand_q - q_cur.unsqueeze(1)  # (N_st, K, 8), delta[:, 0] == 0
            de_cl = 2.0 * (delta * hf_b.unsqueeze(1)).sum(dim=-1) + ((delta @ h_bb) * delta).sum(dim=-1)
            de_cl[:, 0] = 0.0
            return cand_km, cand_q, de_cl

        s_f64 = scales_fp16.to(device=dev, dtype=torch.float64)
        active_row = s_f64.abs() > 1e-12
        s_safe_m = torch.where(active_row, s_f64, torch.ones_like(s_f64))

        diag_blk_norm = h_diag.pow(2).sum(dim=(-1, -2)).sqrt()
        med_blk_norm = float(diag_blk_norm.median().clamp_min(1e-12).item())
        row_e_scale = (s_f64.pow(2) * med_blk_norm * 0.25).clamp_min(1e-12)

        beta_ladder = _build_beta_ladder(r_cnt, cfg.beta_min, cfg.beta_max, dev)
        beta_rm = beta_ladder.unsqueeze(1) / row_e_scale.unsqueeze(0)
        beta_mid = float(beta_ladder[r_cnt // 2].item())

        h_rows_blk = [h_aligned_f64[b * 8 : (b + 1) * 8, :].contiguous() for b in range(b_cnt)]
        s_rm = s_f64.unsqueeze(0).expand(r_cnt, m_rows).reshape(r_cnt * m_rows)
        s_safe_rm = s_safe_m.unsqueeze(0).expand(r_cnt, m_rows).reshape(r_cnt * m_rows)
        s2_rm = s_rm.pow(2).unsqueeze(-1).clamp_min(1e-12)
        beta_flat = beta_rm.reshape(r_cnt * m_rows, 1)
        active_flat = active_row.unsqueeze(0).expand(r_cnt, m_rows).reshape(r_cnt * m_rows)
        rm_arange = torch.arange(r_cnt * m_rows, device=dev)
        k_pair = int(cfg.pair_candidate_k)
        n_svd_pair = min(4, max(0, k_pair - 2))

        single_moves_accepted = 0
        pair_moves_accepted = 0
        pair_barrier_tunnels = 0
        swaps_attempted = 0
        swaps_accepted = 0
        quench_single_moves = 0
        quench_pair_moves = 0
        max_quench_drift = 0.0

        def _build_pair_block_pool(
            b: int,
            km_cur: torch.Tensor,
            q_cur: torch.Tensor,
            hf_b: torch.Tensor,
            s_vec: torch.Tensor,
            s_safe_vec: torch.Tensor,
            dk_svd: torch.Tensor,
            *,
            include_snap: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Build fast exact `k_pair` pool around `km_cur`: current + optional snap + SVD relief + gradient E8 roots."""
            n_st = int(km_cur.shape[0])
            h_bb = h_blk_f64[b, b]
            km_parts: list[torch.Tensor] = [km_cur.unsqueeze(1)]
            used = 1

            if include_snap and k_pair >= 3:
                g_b = hf_b - (q_cur @ h_bb)
                q_star = -(g_b @ h_diag_inv[b])
                km_snap, _ = _voronoi_snap_single_block_fixed_scale(
                    q_star,
                    s_safe_vec,
                    modulus=mod_int,
                    shift_val=shift_val,
                    cubic_gamma=g_c,
                    g_inv=g_inv,
                    voronoi_lut=voronoi_lut_f64,
                    radix_weights=radix_weights,
                )
                km_parts.append(km_snap.to(torch.int64).unsqueeze(1))
                used += 1

            parts_dk: list[torch.Tensor] = []
            n_svd_use = min(n_svd_pair, max(0, k_pair - used - 1))
            if n_svd_use > 0:
                parts_dk.append(dk_svd[:n_svd_use].unsqueeze(0).expand(n_st, n_svd_use, 8))
                used += n_svd_use

            n_extra = max(1, k_pair - used)
            grad_dir = -(hf_b / s_safe_vec.unsqueeze(-1))
            n_grad = max(1, (n_extra + 1) // 2)
            n_soft_p = max(0, n_extra - n_grad)
            top_grad = torch.topk(grad_dir @ short_vecs_t, k=n_grad, dim=-1, largest=True).indices
            parts_dk.append(dk_mod_256[top_grad])
            if n_soft_p > 0:
                parts_dk.append(
                    dk_mod_256[soft_root_idx_per_b[b, :n_soft_p]].unsqueeze(0).expand(n_st, n_soft_p, 8)
                )

            all_dk = torch.cat(parts_dk, dim=1)
            km_cands = torch.remainder(km_cur.unsqueeze(1) + all_dk, mod_int)
            km_parts.append(km_cands)
            pool_km = torch.cat(km_parts, dim=1)  # (N_st, k_pair, 8)
            q_other = _decode_km(pool_km[:, 1:, :]) * s_vec.view(n_st, 1, 1)
            pool_q = torch.cat([q_cur.unsqueeze(1), q_other], dim=1)
            d_other = q_other - q_cur.unsqueeze(1)
            de_other = 2.0 * (d_other * hf_b.unsqueeze(1)).sum(dim=-1) + ((d_other @ h_bb) * d_other).sum(dim=-1)
            pool_de = torch.cat([torch.zeros((n_st, 1), dtype=torch.float64, device=dev), de_other], dim=1)
            return pool_km, pool_q, pool_de

        def _quench_voronoi(
            start_km: torch.Tensor,
            *,
            do_pairs: bool,
            n_passes: int,
        ) -> tuple[torch.Tensor, torch.Tensor, float]:
            nonlocal quench_single_moves, quench_pair_moves, pair_barrier_tunnels
            q_km_l = start_km.clone()
            q_vec_l = _decode_km(q_km_l) * s_f64.view(m_rows, 1, 1)
            q_res_l = q_vec_l - w_aligned_3d
            q_hf_l = (q_res_l.reshape(m_rows, n_pad) @ h_aligned_f64).view(m_rows, b_cnt, 8)
            q_e_l = (q_res_l * q_hf_l).sum(dim=(1, 2))
            m_arange_l = torch.arange(m_rows, device=dev)
            for _qp in range(int(n_passes)):
                moved = False
                for b in range(b_cnt):
                    cur_kb = q_km_l[:, b, :]
                    cur_qb = q_vec_l[:, b, :]
                    hf_b = q_hf_l[:, b, :]
                    cand_km, cand_q, de_cl = _build_block_candidates(b, cur_kb, cur_qb, hf_b, s_f64, s_safe_m)
                    best_de, best_k = de_cl.min(dim=-1)
                    accept = active_row & (best_de < -1e-12)
                    if bool(accept.any().item()):
                        moved = True
                        quench_single_moves += int(accept.sum().item())
                        pick_k = torch.where(accept, best_k, torch.zeros_like(best_k))
                        new_kb = cand_km[m_arange_l, pick_k]
                        new_qb = cand_q[m_arange_l, pick_k]
                        delta_b = new_qb - cur_qb
                        q_km_l[:, b, :] = new_kb
                        q_vec_l[:, b, :] = new_qb
                        q_res_l[:, b, :] = new_qb - w_aligned_3d[:, b, :]
                        q_hf_l = q_hf_l + (delta_b @ h_rows_blk[b]).view(m_rows, b_cnt, 8)
                        q_e_l = q_e_l + torch.where(accept, best_de, torch.zeros_like(best_de))
                if do_pairs and len(pairs) > 0:
                    for a, b, _strength in pairs:
                        h_ab = h_blk_f64[a, b]
                        dk_svd_a, dk_svd_b = pair_svd_roots[(a, b)]
                        cur_ka = q_km_l[:, a, :]
                        cur_kb = q_km_l[:, b, :]
                        cur_qa = q_vec_l[:, a, :]
                        cur_qb = q_vec_l[:, b, :]
                        hf_a = q_hf_l[:, a, :]
                        hf_b = q_hf_l[:, b, :]
                        pool_ka, pool_qa, de_a = _build_pair_block_pool(
                            a, cur_ka, cur_qa, hf_a, s_f64, s_safe_m, dk_svd_a, include_snap=True
                        )
                        pool_kb, pool_qb, de_b = _build_pair_block_pool(
                            b, cur_kb, cur_qb, hf_b, s_f64, s_safe_m, dk_svd_b, include_snap=True
                        )
                        kp_a = int(pool_ka.shape[1])
                        kp_b = int(pool_kb.shape[1])
                        da = pool_qa - cur_qa.unsqueeze(1)
                        db = pool_qb - cur_qb.unsqueeze(1)
                        cross = 2.0 * torch.bmm(da @ h_ab, db.transpose(1, 2))
                        de_pair = de_a.unsqueeze(2) + de_b.unsqueeze(1) + cross
                        de_pair[:, 0, 0] = 0.0
                        de_flat = de_pair.reshape(m_rows, kp_a * kp_b)
                        best_dp, best_pf = de_flat.min(dim=-1)
                        accept_p = active_row & (best_dp < -1e-12)
                        if bool(accept_p.any().item()):
                            moved = True
                            quench_pair_moves += int(accept_p.sum().item())
                            pa = torch.where(accept_p, best_pf // kp_b, torch.zeros_like(best_pf))
                            pb = torch.where(accept_p, best_pf % kp_b, torch.zeros_like(best_pf))
                            de_pa_s = de_a[m_arange_l, pa]
                            de_pb_s = de_b[m_arange_l, pb]
                            tunnels_q = accept_p & (de_pa_s > 1e-12) & (de_pb_s > 1e-12)
                            pair_barrier_tunnels += int(tunnels_q.sum().item())

                            sel_da = da[m_arange_l, pa]
                            sel_db = db[m_arange_l, pb]
                            q_km_l[:, a, :] = pool_ka[m_arange_l, pa]
                            q_km_l[:, b, :] = pool_kb[m_arange_l, pb]
                            q_vec_l[:, a, :] = cur_qa + sel_da
                            q_vec_l[:, b, :] = cur_qb + sel_db
                            q_res_l[:, a, :] = q_vec_l[:, a, :] - w_aligned_3d[:, a, :]
                            q_res_l[:, b, :] = q_vec_l[:, b, :] - w_aligned_3d[:, b, :]
                            q_hf_l = q_hf_l + (sel_da @ h_rows_blk[a] + sel_db @ h_rows_blk[b]).view(m_rows, b_cnt, 8)
                            q_e_l = q_e_l + torch.where(accept_p, best_dp, torch.zeros_like(best_dp))
                if not moved:
                    break
            e_scr_l = compute_hessian_quadratic_energy(q_vec_l - w_aligned_3d, h_aligned_f64)
            drift_l = float((q_e_l - e_scr_l).abs().amax().item())
            return q_km_l, e_scr_l, drift_l

        # ---- Phase 0: Basin-Hopping Greedy 1-Block Anchor (when annealing sweeps > 0) ----
        if int(cfg.n_sweeps) > 0 and int(cfg.quench_passes) > 0:
            seed_km, _e_anc, d_anc = _quench_voronoi(k_mod_init, do_pairs=False, n_passes=int(cfg.quench_passes))
            max_quench_drift = max(max_quench_drift, d_anc)
        else:
            seed_km = k_mod_init

        km_rm = seed_km.unsqueeze(0).expand(r_cnt, m_rows, b_cnt, 8).clone()
        c_rm = _decode_km(km_rm)
        q_rm = c_rm * s_f64.view(1, m_rows, 1, 1)
        e_res = q_rm - w_aligned_3d.unsqueeze(0)
        h_field = (e_res.reshape(r_cnt * m_rows, n_pad) @ h_aligned_f64).view(r_cnt, m_rows, b_cnt, 8)
        e_cur = (e_res * h_field).sum(dim=(2, 3))

        best_e = e_cur[0].clone()
        best_km = seed_km.clone()

        # ---- Phase A: Parallel-Tempering + Trotterized SQA Sweeps ----
        for sweep in range(int(cfg.n_sweeps)):
            frac = float(sweep) / float(max(1, int(cfg.n_sweeps) - 1)) if int(cfg.n_sweeps) > 1 else 1.0
            gamma_t = float(cfg.gamma_start) + (float(cfg.gamma_end) - float(cfg.gamma_start)) * frac
            j_perp = (
                _compute_suzuki_trotter_j_perp(gamma_t, beta_mid, r_cnt)
                if (cfg.enable_trotter_coupling and r_cnt >= 2)
                else 0.0
            )
            order = torch.randperm(b_cnt, generator=gen).tolist()

            for b in order:
                cur_km_b = km_rm[:, :, b, :].reshape(r_cnt * m_rows, 8)
                cur_q_b = q_rm[:, :, b, :].reshape(r_cnt * m_rows, 8)
                hf_b = h_field[:, :, b, :].reshape(r_cnt * m_rows, 8)

                cand_km, cand_q, de_cl = _build_block_candidates(b, cur_km_b, cur_q_b, hf_b, s_rm, s_safe_rm)
                k_eff = int(cand_km.shape[1])

                if j_perp > 0.0:
                    q_prev = torch.roll(q_rm[:, :, b, :], shifts=1, dims=0)
                    q_next = torch.roll(q_rm[:, :, b, :], shifts=-1, dims=0)
                    q_nbr = (0.5 * (q_prev + q_next)).reshape(r_cnt * m_rows, 1, 8)
                    norm_fac = (j_perp * row_e_scale).unsqueeze(0).expand(r_cnt, m_rows).reshape(r_cnt * m_rows, 1)
                    trot_all = (cand_q - q_nbr).pow(2).sum(dim=-1) / s2_rm
                    de_eff = (de_cl / float(r_cnt)) + norm_fac * (trot_all - trot_all[:, :1])
                else:
                    de_eff = de_cl

                logits = -(beta_flat * de_eff)
                logits = logits - logits.amax(dim=-1, keepdim=True)
                probs = torch.softmax(logits, dim=-1)
                u_rand = torch.rand((r_cnt * m_rows, 1), generator=gen, dtype=torch.float64).to(device=dev)
                cdf = torch.cumsum(probs, dim=-1)
                cdf[:, -1] = 1.0
                pick = torch.searchsorted(cdf, u_rand).squeeze(-1).clamp(0, k_eff - 1)
                pick = torch.where(active_flat, pick, torch.zeros_like(pick))

                new_km_b = cand_km[rm_arange, pick]
                changed = (new_km_b != cur_km_b).any(dim=-1)
                if bool(changed.any().item()):
                    single_moves_accepted += int(changed.sum().item())
                    new_q_b = cand_q[rm_arange, pick]
                    delta_b = new_q_b - cur_q_b
                    de_chosen = de_cl[rm_arange, pick]

                    km_rm[:, :, b, :] = new_km_b.view(r_cnt, m_rows, 8)
                    q_rm[:, :, b, :] = new_q_b.view(r_cnt, m_rows, 8)
                    e_res[:, :, b, :] = q_rm[:, :, b, :] - w_aligned_3d[:, b, :].unsqueeze(0)
                    h_field = h_field + (delta_b @ h_rows_blk[b]).view(r_cnt, m_rows, b_cnt, 8)
                    e_cur = e_cur + de_chosen.view(r_cnt, m_rows)

                    min_e_r, min_r_idx = e_cur.min(dim=0)
                    improved = min_e_r < best_e
                    if bool(improved.any().item()):
                        best_e = torch.where(improved, min_e_r, best_e)
                        row_arange = torch.arange(m_rows, device=dev)
                        best_cand_km = km_rm[min_r_idx, row_arange, :, :]
                        best_km = torch.where(improved.view(m_rows, 1, 1), best_cand_km, best_km)

            # ---- Coupled-Pair Quantum-Tunneling Sweeps ----
            if cfg.enable_coupled_pair_tunneling and len(pairs) > 0:
                for a, b, _strength in pairs:
                    h_ab = h_blk_f64[a, b]
                    dk_svd_a, dk_svd_b = pair_svd_roots[(a, b)]
                    cur_ka = km_rm[:, :, a, :].reshape(r_cnt * m_rows, 8)
                    cur_kb = km_rm[:, :, b, :].reshape(r_cnt * m_rows, 8)
                    cur_qa = q_rm[:, :, a, :].reshape(r_cnt * m_rows, 8)
                    cur_qb = q_rm[:, :, b, :].reshape(r_cnt * m_rows, 8)
                    hf_a = h_field[:, :, a, :].reshape(r_cnt * m_rows, 8)
                    hf_b = h_field[:, :, b, :].reshape(r_cnt * m_rows, 8)

                    pool_ka, pool_qa, de_a = _build_pair_block_pool(a, cur_ka, cur_qa, hf_a, s_rm, s_safe_rm, dk_svd_a)
                    pool_kb, pool_qb, de_b = _build_pair_block_pool(b, cur_kb, cur_qb, hf_b, s_rm, s_safe_rm, dk_svd_b)
                    kp_a = int(pool_ka.shape[1])
                    kp_b = int(pool_kb.shape[1])
                    da = pool_qa - cur_qa.unsqueeze(1)
                    db = pool_qb - cur_qb.unsqueeze(1)
                    cross = 2.0 * torch.bmm(da @ h_ab, db.transpose(1, 2))
                    de_pair = de_a.unsqueeze(2) + de_b.unsqueeze(1) + cross
                    de_pair[:, 0, 0] = 0.0

                    de_flat = de_pair.reshape(r_cnt * m_rows, kp_a * kp_b)
                    logits_p = -(beta_flat * de_flat)
                    logits_p = logits_p - logits_p.amax(dim=-1, keepdim=True)
                    probs_p = torch.softmax(logits_p, dim=-1)
                    u_p = torch.rand((r_cnt * m_rows, 1), generator=gen, dtype=torch.float64).to(device=dev)
                    cdf_p = torch.cumsum(probs_p, dim=-1)
                    cdf_p[:, -1] = 1.0
                    pick_f = torch.searchsorted(cdf_p, u_p).squeeze(-1).clamp(0, kp_a * kp_b - 1)
                    pick_f = torch.where(active_flat, pick_f, torch.zeros_like(pick_f))

                    pa = pick_f // kp_b
                    pb = pick_f % kp_b
                    new_ka = pool_ka[rm_arange, pa]
                    new_kb = pool_kb[rm_arange, pb]
                    changed_p = (new_ka != cur_ka).any(dim=-1) | (new_kb != cur_kb).any(dim=-1)
                    if bool(changed_p.any().item()):
                        pair_moves_accepted += int(changed_p.sum().item())
                        de_pa_s = de_a[rm_arange, pa]
                        de_pb_s = de_b[rm_arange, pb]
                        de_ch_p = de_flat[rm_arange, pick_f]
                        tunnels = changed_p & (de_pa_s > 1e-12) & (de_pb_s > 1e-12) & (de_ch_p < -1e-12)
                        pair_barrier_tunnels += int(tunnels.sum().item())

                        sel_da = da[rm_arange, pa]
                        sel_db = db[rm_arange, pb]
                        km_rm[:, :, a, :] = new_ka.view(r_cnt, m_rows, 8)
                        km_rm[:, :, b, :] = new_kb.view(r_cnt, m_rows, 8)
                        q_rm[:, :, a, :] = (cur_qa + sel_da).view(r_cnt, m_rows, 8)
                        q_rm[:, :, b, :] = (cur_qb + sel_db).view(r_cnt, m_rows, 8)
                        e_res[:, :, a, :] = q_rm[:, :, a, :] - w_aligned_3d[:, a, :].unsqueeze(0)
                        e_res[:, :, b, :] = q_rm[:, :, b, :] - w_aligned_3d[:, b, :].unsqueeze(0)
                        h_field = h_field + (
                            sel_da @ h_rows_blk[a] + sel_db @ h_rows_blk[b]
                        ).view(r_cnt, m_rows, b_cnt, 8)
                        e_cur = e_cur + de_ch_p.view(r_cnt, m_rows)

                        min_e_r, min_r_idx = e_cur.min(dim=0)
                        improved = min_e_r < best_e
                        if bool(improved.any().item()):
                            best_e = torch.where(improved, min_e_r, best_e)
                            row_arange = torch.arange(m_rows, device=dev)
                            best_cand_km = km_rm[min_r_idx, row_arange, :, :]
                            best_km = torch.where(improved.view(m_rows, 1, 1), best_cand_km, best_km)

            # ---- Parallel-Tempering Replica Exchange ----
            if cfg.enable_replica_exchange and r_cnt >= 2:
                parity = sweep & 1
                for r in range(parity, r_cnt - 1, 2):
                    swaps_attempted += m_rows
                    log_acc = (beta_rm[r] - beta_rm[r + 1]) * (e_cur[r] - e_cur[r + 1])
                    u_sw = torch.rand((m_rows,), generator=gen, dtype=torch.float64).to(device=dev)
                    do_swap = ((log_acc >= 0.0) | (u_sw < torch.exp(log_acc.clamp(max=0.0)))) & active_row
                    if bool(do_swap.any().item()):
                        swaps_accepted += int(do_swap.sum().item())
                        m3 = do_swap.view(m_rows, 1, 1)
                        tmp_km = km_rm[r].clone()
                        km_rm[r] = torch.where(m3, km_rm[r + 1], km_rm[r])
                        km_rm[r + 1] = torch.where(m3, tmp_km, km_rm[r + 1])

                        tmp_q = q_rm[r].clone()
                        q_rm[r] = torch.where(m3, q_rm[r + 1], q_rm[r])
                        q_rm[r + 1] = torch.where(m3, tmp_q, q_rm[r + 1])

                        tmp_er = e_res[r].clone()
                        e_res[r] = torch.where(m3, e_res[r + 1], e_res[r])
                        e_res[r + 1] = torch.where(m3, tmp_er, e_res[r + 1])

                        tmp_hf = h_field[r].clone()
                        h_field[r] = torch.where(m3, h_field[r + 1], h_field[r])
                        h_field[r + 1] = torch.where(m3, tmp_hf, h_field[r + 1])

                        tmp_e = e_cur[r].clone()
                        e_cur[r] = torch.where(do_swap, e_cur[r + 1], e_cur[r])
                        e_cur[r + 1] = torch.where(do_swap, tmp_e, e_cur[r + 1])

        # ---- Phase B: Multi-Basin Zero-Temperature 1-Block + Coupled-Pair Quench ----
        q_km, e_scratch, d_b1 = _quench_voronoi(
            best_km,
            do_pairs=bool(cfg.enable_coupled_pair_tunneling),
            n_passes=int(cfg.quench_passes),
        )
        max_quench_drift = max(max_quench_drift, d_b1)

        if int(cfg.n_sweeps) > 0 and int(cfg.quench_passes) > 0:
            q_cold, e_cold, d_b2 = _quench_voronoi(
                km_rm[-1],
                do_pairs=bool(cfg.enable_coupled_pair_tunneling),
                n_passes=int(cfg.quench_passes),
            )
            max_quench_drift = max(max_quench_drift, d_b2)
            pick_cold = e_cold < e_scratch
            q_km = torch.where(pick_cold.view(m_rows, 1, 1), q_cold, q_km)
            e_scratch = torch.where(pick_cold, e_cold, e_scratch)

        e_phase_a_scratch = compute_hessian_quadratic_energy(e_res, h_aligned_f64)
        drift_phase_a = float((e_cur - e_phase_a_scratch).abs().amax().item())
        max_drift = max(drift_phase_a, max_quench_drift)
        c_final = _decode_km(q_km)
        stats = {
            "single_moves_accepted": single_moves_accepted,
            "pair_moves_accepted": pair_moves_accepted,
            "quench_single_moves": quench_single_moves,
            "quench_pair_moves": quench_pair_moves,
            "pair_barrier_tunnels": pair_barrier_tunnels,
            "replica_swaps_attempted": swaps_attempted,
            "replica_swaps_accepted": swaps_accepted,
            "max_incremental_energy_drift": max_drift,
        }
        return q_km, c_final, e_scratch, stats

    def quantize(
        self,
        weight: torch.Tensor,
        *,
        activations: torch.Tensor | None = None,
        hessian: torch.Tensor | None = None,
        hessian_ctx: LDLQHessianContext | None = None,
        mode: str = "e8_1p6bit",
        tower_rank: int = 0,
        use_hadamard: bool = True,
        use_so8_alignment: bool = False,
        so8_rot_q: torch.Tensor | None = None,
        orbit_radii: tuple[float, float, float] | str | None = None,
        cubic_gamma: float = 0.0,
        damp_ratio: float = 0.01,
        ldlq_refine_passes: int = 2,
        alpha: float | None = None,
        seed: int = 2026,
    ) -> tuple[PackedE8Weight, dict[str, Any]]:
        """Quantize `weight` `(M, N)` via warm-started Spin-Glass / SQA `E8` lattice annealing (0 extra bits)."""
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {self.SUPPORTED_MODES}")
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix (M, N), got shape {tuple(weight.shape)}")
        if int(weight.shape[0]) <= 0 or int(weight.shape[1]) <= 0:
            raise ValueError(f"weight dimensions must be positive, got {tuple(weight.shape)}")
        if not bool(torch.isfinite(weight).all().item()):
            raise ValueError("weight tensor contains NaN or Inf values")
        if hessian_ctx is None and activations is None and hessian is None:
            raise ValueError("IsingAnnealedE8Quantizer.quantize requires `hessian_ctx`, `activations`, or `hessian`")
        if activations is not None and not bool(torch.isfinite(activations).all().item()):
            raise ValueError("activations tensor contains NaN or Inf values")
        if hessian is not None and not bool(torch.isfinite(hessian).all().item()):
            raise ValueError("hessian tensor contains NaN or Inf values")

        t0 = time.perf_counter()
        dev = _normalize_device(weight.device)
        m_rows, n_cols = int(weight.shape[0]), int(weight.shape[1])

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            wf = weight.detach().to(device=dev, dtype=torch.float32)

            # 1. Warm-start from greedy Block-8 LDLQ E8 quantizer
            pkg_ldlq, ldlq_report = ldlq_e8_quantize(
                wf,
                activations=activations,
                hessian=hessian,
                hessian_ctx=hessian_ctx,
                mode=mode,
                tower_rank=tower_rank,
                use_hadamard=use_hadamard,
                use_so8_alignment=use_so8_alignment,
                so8_rot_q=so8_rot_q,
                orbit_radii=orbit_radii,
                cubic_gamma=cubic_gamma,
                damp_ratio=damp_ratio,
                n_refine_passes=ldlq_refine_passes,
                alpha=alpha,
                seed=seed,
                compute_dtype=torch.float64,
                skip_baseline_eval=False,
            )
            w_ldlq_hat = ActivationWeightedE8Compressor.dequantize(pkg_ldlq, backend="pytorch")

            # 2. Reconstruct exact FP64 aligned coordinate space matching `pkg_ldlq`
            if hessian_ctx is not None:
                h_spd = hessian_ctx.h_spd_f64.to(device=dev, dtype=torch.float64)
            elif hessian is not None:
                h_raw = hessian.detach().to(device=dev, dtype=torch.float64)
                if h_raw.shape != (n_cols, n_cols):
                    raise ValueError(f"hessian shape {tuple(h_raw.shape)} != ({n_cols}, {n_cols})")
                h_raw = 0.5 * (h_raw + h_raw.t())
                diag_mean = max(1e-8, float(torch.diagonal(h_raw).mean().item()))
                h_spd = h_raw + max(1e-8, float(damp_ratio) * diag_mean) * torch.eye(
                    n_cols, dtype=torch.float64, device=dev
                )
            else:
                assert activations is not None
                h_spd = compute_damped_activation_hessian(activations.to(device=dev), damp_ratio=damp_ratio)

            ctx = prepare_ldlq_hessian_context(
                n_cols=n_cols,
                hessian=h_spd,
                hessian_is_damped=True,
                col_scales_fp16=pkg_ldlq.col_scales_fp16,
                use_col_precond=False,
                use_hadamard=pkg_ldlq.use_hadamard,
                seed=pkg_ldlq.hadamard_seed,
                so8_rot_q=pkg_ldlq.so8_rot_q,
                damp_ratio=damp_ratio,
                device=dev,
                compute_dtype=torch.float64,
            )

            u_tower = pkg_ldlq.u_tower_bf16
            v_tower = pkg_ldlq.v_tower_bf16
            r_eff = int(pkg_ldlq.tower_rank)
            w_res = (
                wf - (u_tower.float() @ v_tower.float())
                if (u_tower is not None and v_tower is not None)
                else wf
            )
            if ctx.col_scales_fp16 is not None:
                c_f64 = ctx.col_scales_fp16.to(device=dev, dtype=torch.float64).clamp_min(1e-6)
                w_quant_in = (w_res.to(torch.float64) * c_f64.unsqueeze(0)).to(torch.float32)
            else:
                w_quant_in = w_res
            w_pad = (
                F.pad(w_quant_in, (0, ctx.n_pad - n_cols), value=0.0)
                if ctx.n_pad > n_cols
                else w_quant_in
            )
            w_rot = (
                _blocked_fwht(w_pad, block_h=ctx.block_h, signs=ctx.signs_f32, inverse=False)
                if (ctx.use_hadamard and ctx.signs_f32 is not None)
                else w_pad
            )
            x_blocks_raw = w_rot.view(m_rows, ctx.b_per_row, 8)
            w_aligned_3d = (
                (x_blocks_raw @ ctx.so8_rot_q) if ctx.so8_rot_q is not None else x_blocks_raw
            ).to(torch.float64)
            w_aligned_2d = w_aligned_3d.reshape(m_rows, ctx.n_pad)

            h_aligned_f64 = ctx.h_aligned_work.to(dtype=torch.float64).contiguous()
            b_cnt = ctx.b_per_row
            h_blk_f64 = h_aligned_f64.view(b_cnt, 8, b_cnt, 8).permute(0, 2, 1, 3).contiguous()
            pairs = _select_top_frustrated_pairs(h_blk_f64, self.config.top_frustrated_pairs)

            # 3. Unpack LDLQ starting state bit-exact
            if mode == "e8_1bit":
                cb_1bit_f64 = build_e8_shell_256_codebook(
                    device=dev,
                    dtype=torch.float64,
                    shell_radii=pkg_ldlq.shell_radii,
                    cubic_gamma=float(pkg_ldlq.cubic_gamma),
                )
                voronoi_lut_f64 = None
                radix_weights = None
            else:
                cb_1bit_f64 = None
                mod_int = 4 if mode == "e8_2bit" else 3
                voronoi_lut_f64, radix_weights = _get_voronoi_coset_lut(mod_int, dev, torch.float64)

            idx_ldlq, km_ldlq, c_ldlq = _unpack_pkg_to_aligned_codes(
                pkg_ldlq,
                cb_1bit_f64=cb_1bit_f64,
                voronoi_lut_f64=voronoi_lut_f64,
                radix_weights=radix_weights,
            )
            scales_ldlq_fp16 = pkg_ldlq.row_scales.to(device=dev, dtype=torch.float16).contiguous()
            q_ldlq_3d = c_ldlq * scales_ldlq_fp16.to(torch.float64).view(m_rows, 1, 1)
            e_ldlq_rows = compute_hessian_quadratic_energy(q_ldlq_3d - w_aligned_3d, h_aligned_f64)

            # 4. Outer Passes: PT + SQA + Coupled-Pair Tunneling + Closed-Form FP16 Scale Update
            gen = torch.Generator(device="cpu").manual_seed(int(self.config.seed))
            cur_idx = idx_ldlq.clone() if idx_ldlq is not None else None
            cur_km = km_ldlq.clone() if km_ldlq is not None else None
            cur_scales = scales_ldlq_fp16.clone()
            best_overall_e = e_ldlq_rows.clone()
            best_overall_idx = idx_ldlq.clone() if idx_ldlq is not None else None
            best_overall_km = km_ldlq.clone() if km_ldlq is not None else None
            best_overall_scales = scales_ldlq_fp16.clone()

            agg_stats: dict[str, Any] = {
                "single_moves_accepted": 0,
                "pair_moves_accepted": 0,
                "quench_single_moves": 0,
                "quench_pair_moves": 0,
                "pair_barrier_tunnels": 0,
                "replica_swaps_attempted": 0,
                "replica_swaps_accepted": 0,
                "max_incremental_energy_drift": 0.0,
            }

            for _outer in range(int(self.config.n_outer_passes)):
                if mode == "e8_1bit":
                    assert cur_idx is not None and cb_1bit_f64 is not None
                    out_idx, c_cand, _e_fixed_s, st = self._run_sqa_1bit(
                        w_aligned_3d=w_aligned_3d,
                        idx_init=cur_idx,
                        scales_fp16=cur_scales,
                        cb_f64=cb_1bit_f64,
                        h_aligned_f64=h_aligned_f64,
                        h_blk_f64=h_blk_f64,
                        pairs=pairs,
                        gen=gen,
                    )
                    out_km = None
                else:
                    assert cur_km is not None and voronoi_lut_f64 is not None and radix_weights is not None
                    mod_int = 4 if mode == "e8_2bit" else 3
                    out_km, c_cand, _e_fixed_s, st = self._run_sqa_voronoi(
                        w_aligned_3d=w_aligned_3d,
                        k_mod_init=cur_km,
                        scales_fp16=cur_scales,
                        modulus=mod_int,
                        shift_val=float(pkg_ldlq.shift_val),
                        cubic_gamma=float(pkg_ldlq.cubic_gamma),
                        voronoi_lut_f64=voronoi_lut_f64,
                        radix_weights=radix_weights,
                        h_aligned_f64=h_aligned_f64,
                        h_blk_f64=h_blk_f64,
                        pairs=pairs,
                        gen=gen,
                    )
                    out_idx = None

                for k_sum in (
                    "single_moves_accepted",
                    "pair_moves_accepted",
                    "quench_single_moves",
                    "quench_pair_moves",
                    "pair_barrier_tunnels",
                    "replica_swaps_attempted",
                    "replica_swaps_accepted",
                ):
                    agg_stats[k_sum] += int(st[k_sum])
                agg_stats["max_incremental_energy_drift"] = max(
                    float(agg_stats["max_incremental_energy_drift"]),
                    float(st["max_incremental_energy_drift"]),
                )

                # Closed-form Hessian-optimal FP16 row scale update
                new_scales, e_after_scale = _closed_form_hessian_row_scales_fp16(
                    w_aligned_2d,
                    c_cand.reshape(m_rows, ctx.n_pad),
                    h_aligned_f64,
                    cur_scales,
                )

                improved = e_after_scale < best_overall_e
                if bool(improved.any().item()):
                    best_overall_e = torch.where(improved, e_after_scale, best_overall_e)
                    best_overall_scales = torch.where(improved, new_scales, best_overall_scales)
                    if mode == "e8_1bit":
                        assert best_overall_idx is not None and out_idx is not None
                        best_overall_idx = torch.where(improved.unsqueeze(-1), out_idx, best_overall_idx)
                    else:
                        assert best_overall_km is not None and out_km is not None
                        best_overall_km = torch.where(improved.view(m_rows, 1, 1), out_km, best_overall_km)

                # Seed next outer pass from best state found so far
                cur_scales = best_overall_scales.clone()
                if mode == "e8_1bit":
                    assert best_overall_idx is not None
                    cur_idx = best_overall_idx.clone()
                else:
                    assert best_overall_km is not None
                    cur_km = best_overall_km.clone()

            # 5. Pack candidate SQA weight and enforce STRICT per-row monotone fail-closed guard
            #    on BOTH exact Hessian objective AND exact activation output MSE (when activations provided)!
            pkg_cand = _pack_ldlq_weight_from_raw(
                mode=mode,
                m_rows=m_rows,
                n_cols=n_cols,
                ctx=ctx,
                idx_slice=best_overall_idx.to(torch.uint8) if best_overall_idx is not None else None,
                k_mod_slice=best_overall_km.to(torch.uint8) if best_overall_km is not None else None,
                scales_fp16=best_overall_scales,
                gamma_use=float(pkg_ldlq.cubic_gamma),
                resolved_radii=pkg_ldlq.shell_radii,
                tower_rank=r_eff,
                u_tower=u_tower,
                v_tower=v_tower,
            )
            w_cand_hat = ActivationWeightedE8Compressor.dequantize(pkg_cand, backend="pytorch")

            # Exact per-row evaluation in original weight space (handles padding & undamped activations cleanly!)
            wf64 = wf.to(torch.float64)
            diff_ldlq = w_ldlq_hat.to(torch.float64) - wf64
            diff_cand = w_cand_hat.to(torch.float64) - wf64
            e_orig_ldlq_rows = ((diff_ldlq @ h_spd) * diff_ldlq).sum(dim=-1)
            e_orig_cand_rows = ((diff_cand @ h_spd) * diff_cand).sum(dim=-1)
            row_accept = e_orig_cand_rows < e_orig_ldlq_rows

            if activations is not None:
                x64 = activations.detach().reshape(-1, n_cols).to(device=dev, dtype=torch.float64)
                act_err_ldlq = (x64 @ diff_ldlq.t()).pow(2).sum(dim=0)
                act_err_cand = (x64 @ diff_cand.t()).pow(2).sum(dim=0)
                row_accept = row_accept & (act_err_cand <= act_err_ldlq + 1e-12)

            rows_improved = int(row_accept.sum().item())
            if rows_improved == m_rows:
                pkg_sqa = pkg_cand
                w_sqa_hat = w_cand_hat
            elif rows_improved == 0:
                pkg_sqa = pkg_ldlq
                w_sqa_hat = w_ldlq_hat
            else:
                # Row-wise hybrid merge guaranteeing EVERY row is strictly non-regressing!
                final_scales = torch.where(row_accept, best_overall_scales, scales_ldlq_fp16)
                if mode == "e8_1bit":
                    assert best_overall_idx is not None and idx_ldlq is not None
                    final_idx = torch.where(row_accept.unsqueeze(-1), best_overall_idx, idx_ldlq).to(torch.uint8)
                    final_km = None
                else:
                    assert best_overall_km is not None and km_ldlq is not None
                    final_km = torch.where(row_accept.view(m_rows, 1, 1), best_overall_km, km_ldlq).to(torch.uint8)
                    final_idx = None
                pkg_sqa = _pack_ldlq_weight_from_raw(
                    mode=mode,
                    m_rows=m_rows,
                    n_cols=n_cols,
                    ctx=ctx,
                    idx_slice=final_idx,
                    k_mod_slice=final_km,
                    scales_fp16=final_scales,
                    gamma_use=float(pkg_ldlq.cubic_gamma),
                    resolved_radii=pkg_ldlq.shell_radii,
                    tower_rank=r_eff,
                    u_tower=u_tower,
                    v_tower=v_tower,
                )
                w_sqa_hat = ActivationWeightedE8Compressor.dequantize(pkg_sqa, backend="pytorch")

            # Bit-exact storage parity assertion (0.0 extra bits!)
            if pkg_sqa.total_bytes != pkg_ldlq.total_bytes:
                raise RuntimeError(
                    f"SQA byte budget mismatch: pkg_sqa.total_bytes={pkg_sqa.total_bytes} "
                    f"!= pkg_ldlq.total_bytes={pkg_ldlq.total_bytes}"
                )

            # 6. Final exact metrics in both Hessian quadratic form and activation output space
            diff_final = w_sqa_hat.to(torch.float64) - wf64
            e_final_rows = ((diff_final @ h_spd) * diff_final).sum(dim=-1)
            max_row_regression = float((e_final_rows - e_orig_ldlq_rows).amax().clamp_min(0.0).item())
            e_ldlq_total = float(e_orig_ldlq_rows.sum().item())
            e_sqa_total = float(e_final_rows.sum().item())
            energy_reduction_pct = (
                (1.0 - e_sqa_total / max(1e-18, e_ldlq_total)) * 100.0
                if e_ldlq_total > 1e-18
                else 0.0
            )
            hess_ldlq_m = _eval_hessian_output_metrics(wf, w_ldlq_hat, hessian=h_spd)
            hess_sqa_m = _eval_hessian_output_metrics(wf, w_sqa_hat, hessian=h_spd)
            eval_ldlq_m = _eval_hessian_output_metrics(wf, w_ldlq_hat, activations=activations, hessian=h_spd)
            eval_sqa_m = _eval_hessian_output_metrics(wf, w_sqa_hat, activations=activations, hessian=h_spd)

            l2_drift_ldlq = math.sqrt(max(0.0, e_ldlq_total))
            l2_drift_sqa = math.sqrt(max(0.0, e_sqa_total))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            report: dict[str, Any] = {
                "mode": mode,
                "shape": [m_rows, n_cols],
                "padded_in_features": int(ctx.n_pad),
                "n_blocks_8d": int(b_cnt),
                "n_frustrated_pairs": int(len(pairs)),
                "effective_bits_per_weight": float(pkg_sqa.effective_bits_per_weight),
                "ldlq_bits_per_weight": float(pkg_ldlq.effective_bits_per_weight),
                "extra_bits_per_weight": 0.0,
                "sqa_total_bytes": int(pkg_sqa.total_bytes),
                "ldlq_total_bytes": int(pkg_ldlq.total_bytes),
                "bit_exact_storage_parity": bool(pkg_sqa.total_bytes == pkg_ldlq.total_bytes),
                "hessian_energy_ldlq": e_ldlq_total,
                "hessian_energy_sqa": e_sqa_total,
                "hessian_energy_reduction_pct": round(energy_reduction_pct, 4),
                "hessian_l2_drift_ldlq": l2_drift_ldlq,
                "hessian_l2_drift_sqa": l2_drift_sqa,
                "hessian_snr_db_ldlq": float(hess_ldlq_m["out_snr_db"]),
                "hessian_snr_db_sqa": float(hess_sqa_m["out_snr_db"]),
                "hessian_snr_gain_db": round(
                    float(hess_sqa_m["out_snr_db"]) - float(hess_ldlq_m["out_snr_db"]), 4
                ),
                "out_mse_ldlq": float(eval_ldlq_m["out_mse"]),
                "out_mse_sqa": float(eval_sqa_m["out_mse"]),
                "out_cosine_ldlq": float(eval_ldlq_m["out_cosine"]),
                "out_cosine_sqa": float(eval_sqa_m["out_cosine"]),
                "out_snr_db_ldlq": float(eval_ldlq_m["out_snr_db"]),
                "out_snr_db_sqa": float(eval_sqa_m["out_snr_db"]),
                "out_snr_gain_db": round(
                    float(eval_sqa_m["out_snr_db"]) - float(eval_ldlq_m["out_snr_db"]), 4
                ),
                "rows_total": m_rows,
                "rows_improved": rows_improved,
                "rows_improved_pct": round(100.0 * float(rows_improved) / float(max(1, m_rows)), 2),
                "max_row_regression": max_row_regression,
                "monotone_never_worse": bool(
                    e_sqa_total <= e_ldlq_total + 1e-12 and max_row_regression <= 1e-12
                ),
                "strictly_beat_ldlq": bool(e_sqa_total < e_ldlq_total - 1e-12),
                "ldlq_baseline_report": ldlq_report,
                "anneal_stats": agg_stats,
                "config": {
                    "n_replicas": int(self.config.n_replicas),
                    "n_sweeps": int(self.config.n_sweeps),
                    "n_outer_passes": int(self.config.n_outer_passes),
                    "beta_min": float(self.config.beta_min),
                    "beta_max": float(self.config.beta_max),
                    "gamma_start": float(self.config.gamma_start),
                    "gamma_end": float(self.config.gamma_end),
                    "enable_replica_exchange": bool(self.config.enable_replica_exchange),
                    "enable_trotter_coupling": bool(self.config.enable_trotter_coupling),
                    "enable_coupled_pair_tunneling": bool(self.config.enable_coupled_pair_tunneling),
                    "top_frustrated_pairs": int(self.config.top_frustrated_pairs),
                    "pair_candidate_k": int(self.config.pair_candidate_k),
                    "voronoi_candidate_k": int(self.config.voronoi_candidate_k),
                    "quench_passes": int(self.config.quench_passes),
                    "seed": int(self.config.seed),
                },
                "elapsed_ms": round(elapsed_ms, 3),
            }
            return pkg_sqa, _sanitize_json(report)


# =============================================================================
# 4. Coupled-Pair Barrier Tunneling Proof & Falsifiable Benchmark Harness
# =============================================================================


def demonstrate_frustrated_pair_tunneling(
    *,
    coupling_strength: float = 0.92,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Construct a frustrated 2-block `E8` spin-glass barrier trapped against ALL single-block moves.

    Constructs exact 16x16 SPD Hessian `H = [[I_8, rho I_8], [rho I_8, I_8]]` (`0 < rho < 1`)
    and a target vector `w = (w_a, w_b)` in the `e8_1bit` shell codebook where:
      - Starting at `q_trapped = (c_a0, c_b0)`, EVERY single-block move on block 0 increases
        energy (`min_single_de_a > 0`) and EVERY single-block move on block 1 increases
        energy (`min_single_de_b > 0`) — ANY single-spin greedy solver is mathematically frozen!
      - Simultaneous coupled-pair quantum tunneling flips `(c_a0, c_b0) -> (c_a1, c_b1)` with
        strictly negative `dE_2 < 0`, verified to `< 1e-11` against exact full Hessian energy!
    """
    rho = float(coupling_strength)
    if not (0.5 < rho < 0.999):
        raise ValueError(f"coupling_strength must lie in (0.5, 0.999), got {rho}")
    dev = _normalize_device(device)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        cb = build_e8_shell_256_codebook(device=dev, dtype=torch.float64)  # (256, 8)
        eye8 = torch.eye(8, dtype=torch.float64, device=dev)
        h_16 = torch.zeros((16, 16), dtype=torch.float64, device=dev)
        h_16[:8, :8] = eye8
        h_16[8:, 8:] = eye8
        h_16[:8, 8:] = rho * eye8
        h_16[8:, :8] = rho * eye8
        h_blk = h_16.view(2, 8, 2, 8).permute(0, 2, 1, 3).contiguous()

        # Pick two orthogonal Shell-1 E8 vectors: c0 = (1, 1, 0^6), c1 = (0, 0, 1, 1, 0^4)
        # Target w = (0.38 * (c0 + c1), -0.38 * (c0 + c1))? Better: construct symmetric saddle!
        # Let c_pos = (1, 1, 0^6), c_neg = (-1, -1, 0^6) = -c_pos.
        # Suppose true continuous target is w_a = 0.08 * c_pos, w_b = -0.08 * c_pos (tiny anti-aligned offset),
        # while the trapped initial state is q_trapped = (c_neg, c_pos) (WRONG polarity!).
        # Notice:
        #   - E(c_neg, c_pos) has cross-term 2 * rho * <e_a, e_b> strongly NEGATIVE because e_a ~ -c_pos, e_b ~ +c_pos!
        #   - Changing ONLY block 0 from c_neg to ANY other codeword destroys that huge negative cross-term
        #     `2 * rho * <c_neg, c_pos> = -4*rho` -> raises energy by `> 0`!
        #   - Changing ONLY block 1 from c_pos to ANY other codeword ALSO destroys `-4*rho` -> raises energy!
        #   - Flipping BOTH jointly to `(c_pos, c_neg)` preserves the full `-4*rho` antiferromagnetic relief
        #     WHILE aligning BOTH blocks with `(w_a, w_b)` -> strictly drops total energy!
        idx_pos = 0
        idx_neg = 0
        target_pos = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=dev)
        target_neg = -target_pos
        idx_pos = int((cb - target_pos).abs().amax(dim=-1).argmin().item())
        idx_neg = int((cb - target_neg).abs().amax(dim=-1).argmin().item())

        c_pos = cb[idx_pos]
        c_neg = cb[idx_neg]
        w_3d = torch.stack([0.12 * c_pos, -0.12 * c_pos], dim=0).unsqueeze(0)  # (1, 2, 8)
        q_trap = torch.stack([c_neg, c_pos], dim=0).unsqueeze(0)               # (1, 2, 8)
        e_res = q_trap - w_3d
        hf = (e_res.reshape(1, 16) @ h_16).view(1, 2, 8)
        e_trap = float(compute_hessian_quadratic_energy(e_res, h_16).item())

        # Exhaustively test ALL 255 non-trivial single-block moves on block 0 and block 1
        da_all = cb - c_neg.unsqueeze(0)  # (256, 8)
        db_all = cb - c_pos.unsqueeze(0)  # (256, 8)
        de_a_all = compute_single_block_delta_energy(da_all, hf[0, 0].unsqueeze(0), h_blk[0, 0])
        de_b_all = compute_single_block_delta_energy(db_all, hf[0, 1].unsqueeze(0), h_blk[1, 1])
        mask_a = torch.arange(256, device=dev) != idx_neg
        mask_b = torch.arange(256, device=dev) != idx_pos
        min_single_a = float(de_a_all[mask_a].min().item())
        min_single_b = float(de_b_all[mask_b].min().item())

        # Coupled-pair simultaneous tunneling flip: (idx_neg, idx_pos) -> (idx_pos, idx_neg)
        da_tun = (c_pos - c_neg).unsqueeze(0)
        db_tun = (c_neg - c_pos).unsqueeze(0)
        de_pair_inc = float(
            compute_coupled_pair_delta_energy(
                da_tun, db_tun, hf[:, 0, :], hf[:, 1, :], h_blk[0, 0], h_blk[1, 1], h_blk[0, 1]
            ).item()
        )
        q_after = torch.stack([c_pos, c_neg], dim=0).unsqueeze(0)
        e_after = float(compute_hessian_quadratic_energy(q_after - w_3d, h_16).item())
        exact_diff = e_after - e_trap
        delta_err = abs(de_pair_inc - exact_diff)

        # End-to-end solver verification: single-block quench STAYS trapped, coupled-pair quench TUNNELS!
        idx_trap = torch.tensor([[idx_neg, idx_pos]], dtype=torch.long, device=dev)
        scales_one = torch.tensor([1.0], dtype=torch.float16, device=dev)
        pairs_16 = _select_top_frustrated_pairs(h_blk, max_pairs=1)

        q_no_pair = IsingAnnealedE8Quantizer(
            SpinGlassAnnealConfig(
                n_replicas=1,
                n_sweeps=0,
                n_outer_passes=1,
                enable_coupled_pair_tunneling=False,
                quench_passes=2,
            )
        )
        _, _, e_no_pair_t, _ = q_no_pair._run_sqa_1bit(
            w_aligned_3d=w_3d,
            idx_init=idx_trap,
            scales_fp16=scales_one,
            cb_f64=cb,
            h_aligned_f64=h_16,
            h_blk_f64=h_blk,
            pairs=pairs_16,
            gen=torch.Generator(device="cpu").manual_seed(2026),
        )
        e_solver_single_only = float(e_no_pair_t.item())

        q_with_pair = IsingAnnealedE8Quantizer(
            SpinGlassAnnealConfig(
                n_replicas=1,
                n_sweeps=0,
                n_outer_passes=1,
                enable_coupled_pair_tunneling=True,
                top_frustrated_pairs=1,
                pair_candidate_k=256,
                quench_passes=2,
            )
        )
        _, _, e_with_pair_t, st_pair = q_with_pair._run_sqa_1bit(
            w_aligned_3d=w_3d,
            idx_init=idx_trap,
            scales_fp16=scales_one,
            cb_f64=cb,
            h_aligned_f64=h_16,
            h_blk_f64=h_blk,
            pairs=pairs_16,
            gen=torch.Generator(device="cpu").manual_seed(2026),
        )
        e_solver_coupled = float(e_with_pair_t.item())

        return _sanitize_json(
            {
                "coupling_strength": rho,
                "energy_trapped": e_trap,
                "energy_tunneled": e_after,
                "solver_single_only_energy": e_solver_single_only,
                "solver_coupled_pair_energy": e_solver_coupled,
                "solver_pair_barrier_tunnels": int(st_pair["pair_barrier_tunnels"]),
                "min_single_block_delta_e_block0": min_single_a,
                "min_single_block_delta_e_block1": min_single_b,
                "single_block_greedy_trapped": bool(
                    min_single_a > 0.0 and min_single_b > 0.0 and abs(e_solver_single_only - e_trap) < 1e-12
                ),
                "coupled_pair_delta_e_incremental": de_pair_inc,
                "coupled_pair_delta_e_exact": exact_diff,
                "incremental_vs_exact_abs_err": delta_err,
                "tunneling_succeeded": bool(
                    min_single_a > 0.0
                    and min_single_b > 0.0
                    and de_pair_inc < -1e-6
                    and delta_err < 1e-10
                    and abs(e_solver_single_only - e_trap) < 1e-12
                    and e_solver_coupled < e_trap - 1e-6
                    and int(st_pair["pair_barrier_tunnels"]) >= 1
                ),
            }
        )


def make_frustrated_llm_benchmark_workload(
    *,
    out_features: int = 64,
    in_features: int = 128,
    n_tokens: int = 256,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a realistic strongly-correlated LLM activation + structured weight benchmark workload."""
    dev = _normalize_device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Correlated multi-factor + autoregressive Transformer activation distribution with outlier channels
    n_factors = max(8, in_features // 8)
    factors = torch.randn((n_tokens, n_factors), generator=gen, dtype=torch.float32)
    loadings = torch.randn((n_factors, in_features), generator=gen, dtype=torch.float32) / math.sqrt(float(n_factors))
    x = 1.65 * (factors @ loadings) + 0.25 * torch.randn((n_tokens, in_features), generator=gen, dtype=torch.float32)
    # Inject realistic heavy-tailed outlier channels + block-coupled correlation
    col_profile = torch.ones((in_features,), dtype=torch.float32)
    col_profile[::16] = 3.5
    col_profile[1::16] = 2.2
    x = x * col_profile.unsqueeze(0)
    # Add short-range AR(1) correlation across neighboring channels
    for j in range(1, in_features):
        x[:, j] = 0.78 * x[:, j - 1] + 0.62 * x[:, j]

    # Structured weight matrix (low-rank + Gaussian bulk + heavy-tail modulation)
    r_w = max(8, min(out_features, in_features) // 4)
    u_w = torch.randn((out_features, r_w), generator=gen, dtype=torch.float32)
    v_w = torch.randn((r_w, in_features), generator=gen, dtype=torch.float32) / math.sqrt(float(r_w))
    w = (0.55 * (u_w @ v_w) + 0.85 * torch.randn((out_features, in_features), generator=gen, dtype=torch.float32)) * (
        1.0 / math.sqrt(float(in_features))
    )
    return w.to(device=dev), x.to(device=dev)


def benchmark_sqa_vs_ldlq(
    *,
    out_features: int = 64,
    in_features: int = 128,
    n_tokens: int = 256,
    modes: tuple[str, ...] = ("e8_1bit", "e8_1p6bit"),
    config: SpinGlassAnnealConfig | None = None,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run full falsifiable SQA-vs-LDLQ benchmark across `modes` plus identity-Hessian negative control."""
    dev = _normalize_device(device)
    cfg = config if config is not None else SpinGlassAnnealConfig(seed=int(seed))
    quantizer = IsingAnnealedE8Quantizer(cfg)
    w, x = make_frustrated_llm_benchmark_workload(
        out_features=out_features,
        in_features=in_features,
        n_tokens=n_tokens,
        seed=seed,
        device=dev,
    )

    mode_results: dict[str, Any] = {}
    all_beat_ldlq = True
    all_zero_extra_bits = True
    all_monotone = True
    max_inc_drift = 0.0

    for mode in modes:
        _pkg_sqa, rep = quantizer.quantize(
            w,
            activations=x,
            mode=mode,
            use_hadamard=True,
            damp_ratio=0.01,
            ldlq_refine_passes=2,
            seed=seed,
        )
        mode_results[mode] = rep
        all_beat_ldlq = all_beat_ldlq and bool(rep["strictly_beat_ldlq"])
        all_zero_extra_bits = all_zero_extra_bits and bool(
            rep["bit_exact_storage_parity"] and rep["extra_bits_per_weight"] == 0.0
        )
        all_monotone = all_monotone and bool(rep["monotone_never_worse"])
        max_inc_drift = max(max_inc_drift, float(rep["anneal_stats"]["max_incremental_energy_drift"]))

    # Negative Control: Identity Hessian H = I (zero off-diagonal frustration -> monotone never-worse)
    h_eye = torch.eye(in_features, dtype=torch.float64, device=dev)
    _pkg_nc, nc_rep = quantizer.quantize(
        w[:32],
        hessian=h_eye,
        mode=modes[0],
        use_hadamard=True,
        damp_ratio=0.0,
        ldlq_refine_passes=2,
        seed=seed,
    )

    # Exact incremental energy accounting audit (single-block + coupled-pair moves vs scratch FP64)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    b_audit = max(4, min(8, in_features // 8))
    n_audit = b_audit * 8
    a_mat = torch.randn((n_audit, n_audit), generator=gen, dtype=torch.float64)
    h_audit = ((a_mat.t() @ a_mat) / float(n_audit) + 0.05 * torch.eye(n_audit, dtype=torch.float64)).to(device=dev)
    w_audit = torch.randn((8, b_audit, 8), generator=gen, dtype=torch.float64).to(device=dev)
    q_audit = torch.randn((8, b_audit, 8), generator=gen, dtype=torch.float64).to(device=dev)
    delta_audit = verify_exact_incremental_energy_delta(w_audit, q_audit, h_audit, seed=seed)

    # Coupled-pair barrier tunneling proof
    tunnel_proof = demonstrate_frustrated_pair_tunneling(device=dev)

    gate_passed = bool(
        all_beat_ldlq
        and all_zero_extra_bits
        and all_monotone
        and bool(nc_rep["monotone_never_worse"])
        and bool(nc_rep["bit_exact_storage_parity"])
        and bool(delta_audit["parity_passed"])
        and bool(tunnel_proof["tunneling_succeeded"])
        and max_inc_drift < 1e-6
    )

    summary = _sanitize_json(
        {
            "modes": list(modes),
            "shape": [int(out_features), int(in_features)],
            "n_tokens": int(n_tokens),
            "mode_results": mode_results,
            "identity_hessian_negative_control": nc_rep,
            "incremental_energy_delta_audit": delta_audit,
            "frustrated_pair_tunneling_proof": tunnel_proof,
            "max_anneal_incremental_energy_drift": max_inc_drift,
            "all_modes_strictly_beat_ldlq": all_beat_ldlq,
            "all_modes_zero_extra_bits": all_zero_extra_bits,
            "all_modes_monotone_never_worse": all_monotone,
            "gate_passed": gate_passed,
        }
    )
    # Fail-closed finite JSON check
    json.dumps(summary, allow_nan=False)
    return summary
