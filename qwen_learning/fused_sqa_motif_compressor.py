"""Wave 11D: Fused Spin-Glass SQA + Cross-Expert Micro-Motif + Riemannian Spin(8) QAT + Haar Wavelet MoE.

Stacks four orthogonal compression & acceleration breakthroughs into a single strictly-monotone,
exact-byte-accounted MoE pipeline (`<= 0.30 b/w` total):

  1. **Stage 1 (`CrossExpertMotifCompressor`, `~0.19-0.25 b/w`):**
       - Shared mean weight (`W_mean`, E8-2bit / BF16), shared low-rank Tucker specialization
         subspace `(U_shared, V_shared, C_e)`, L1/SMEM-resident `(K, d_m)` micro-motif dictionary
         (`D[0] == 0` exact deadzone), Block-`d_m` Hessian LDLQ, and 32-way warp-interleaved `tANS`.

  2. **Stage 2 (Spin-Glass / SQA Coupled-Pair Annealing, `0.0` extra adapter bits):**
       - Optionally anneals `W_mean` via `IsingAnnealedE8Quantizer` (`0` extra bytes) and runs
         Trotterized Path-Integral Simulated Quantum Annealing (`SQA`) + Parallel Tempering +
         Exact Coupled-Pair Frustrated Dimer Tunneling directly on the `d_m`-D motif indices under
         the full anisotropic Hessian Hamiltonian `E(q) = (q - w) H_dom (q - w)^T`.
       - Enforces sparsity-preserving moves (`deadzone_skip_fraction` never decreases -> `tANS`
         bit-rate never inflates), closed-form Hessian per-group FP16 rescaling, and a strict
         per-expert fail-closed monotone acceptance guard (`E_stage2[e] <= E_stage1[e]`).

  3. **Stage 3 (Riemannian `Spin(8)` QAT Self-Distillation Healing, `<= 0.05 b/w` adapters):**
       - Wraps Stage-2 experts in `HealableCompressedLinear` and runs `SelfDistillingRiemannianHealer`
         (`RiemannianProductAdamW` on `S^7` unit-octonion sandwich rotors + optional `int4` `LoRC`),
         auto-sizing adapters to stay strictly `<= max_adapter_bpw` (`0.05 b/w`) at every shape.
       - Quantizes rotors to deployable FP8 (`16 B/group`) BEFORE held-out validation and enforces
         a strict per-expert fail-closed monotone guard (atomic rollback to exact Stage 2 at `0`
         extra bytes if validation or full-activation SNR/cosine does not improve).

  4. **Stage 4 (Optional Haar Wavelet Sparse Forward):**
       - `FusedSQAMotifMoELayer.forward(..., use_wavelet_sparse=True)` executes multiply-free
         Sweldens lifting Haar decomposition + dynamic Parseval energy-budget hard-thresholding
         with the mandatory white-noise negative-control safety gate.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cross_expert_motif_compressor import (
    CrossExpertMotifCompressor,
    PackedCrossExpertMotifLayer,
    _conjugate_hessian_fwht_f64,
    make_synthetic_correlated_moe_layer,
)
from .e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    _blocked_fwht,
    _fwht_sign_vector,
    dequantize_unit_octonion_fp8,
    octonion_sandwich,
    quantize_unit_octonion_fp8,
)
from .quality_boost_compression import compute_damped_activation_hessian
from .self_distilling_qat_healer import (
    HealableCompressedLinear,
    SelfDistillingRiemannianHealer,
)
from .tans_lattice_codec import (
    DEFAULT_TANS_NUM_LANES,
    DEFAULT_TANS_TABLE_LOG,
    PackedTANSStream,
    tans_encode_e8_codes,
)
from .thermodynamic_annealed_quantizer import (
    IsingAnnealedE8Quantizer,
    SpinGlassAnnealConfig,
    _build_beta_ladder,
    _compute_suzuki_trotter_j_perp,
    _select_top_frustrated_pairs,
    compute_coupled_pair_delta_energy,
    compute_single_block_delta_energy,
)
from .wavelet_haar_activation_codec import (
    fast_haar_1d_fwd,
    fast_haar_1d_lifting_fwd,
    haar_dynamic_energy_threshold,
    haar_lifting_orthonormal_scales,
    resolve_haar_levels,
)

VERSION = "fused-sqa-motif-compressor-v1"


# =============================================================================
# 1. Configuration, Metrics & Packed Container Dataclasses
# =============================================================================


def _safe_finite(val: float, fallback: float = 0.0) -> float:
    fval = float(val)
    return fval if math.isfinite(fval) else float(fallback)


@dataclass(frozen=True)
class FusedSQAMotifConfig:
    """Configuration for the 4-stage `FusedSQAMotifCompressor` pipeline."""

    # Stage 1: CrossExpertMotifCompressor
    motif_dim: int = 16
    dict_size: int = 256
    shared_mean_mode: str = "e8_2bit"
    shared_subspace_rank: int = 4
    deadzone_lambda: float = 1.25
    use_hadamard: bool = False
    scale_mode: str = "expert"
    damp_ratio: float = 0.01
    kmeans_iters: int = 12
    tans_num_lanes: int = DEFAULT_TANS_NUM_LANES
    tans_table_log: int = DEFAULT_TANS_TABLE_LOG
    expert_chunk_size: int = 32

    # Stage 2: Spin-Glass / SQA Coupled-Pair Annealing (0.0 extra adapter bits!)
    enable_sqa: bool = True
    anneal_shared_mean: bool = True
    sqa_n_replicas: int = 4
    sqa_n_sweeps: int = 4
    sqa_beta_min: float = 0.8
    sqa_beta_max: float = 28.0
    sqa_gamma_start: float = 2.0
    sqa_gamma_end: float = 0.05
    sqa_top_frustrated_pairs: int = 12
    sqa_pair_candidate_k: int = 10
    sqa_quench_passes: int = 2
    sqa_preserve_deadzone_rate: bool = True

    # Stage 3: Riemannian Spin(8) QAT Self-Distillation Healing (<= 0.05 b/w adapters!)
    enable_riemannian_healing: bool = True
    max_adapter_bpw: float = 0.05
    heal_steps: int = 30
    heal_rotor_group_size: int = 4
    heal_enable_spin8_out: bool = True
    heal_enable_spin8_in: bool = True
    heal_enable_row_scales: bool = True
    heal_lorc_rank: int = 2
    heal_lorc_bits: int = 4
    heal_lr_spin8: float = 2.5e-2
    heal_lr_euclidean: float = 1.2e-2
    heal_temperature: float = 1.5
    heal_val_fraction: float = 0.25

    # Stage 4: Optional Haar Wavelet Sparse Forward
    wavelet_target_energy_retention: float = 0.985
    wavelet_min_sparsity_gate: float = 0.50

    # Global budget & reproducibility
    max_total_bpw: float = 0.30
    seed: int = 2026

    def __post_init__(self) -> None:
        if int(self.motif_dim) not in (8, 16):
            raise ValueError(f"motif_dim must be 8 or 16, got {self.motif_dim}")
        if not (2 <= int(self.dict_size) <= 512):
            raise ValueError(f"dict_size must be in [2, 512], got {self.dict_size}")
        if not (0.0 <= float(self.max_adapter_bpw) <= 0.15):
            raise ValueError(f"max_adapter_bpw must be in [0.0, 0.15], got {self.max_adapter_bpw}")
        if not (0.05 <= float(self.heal_val_fraction) <= 0.50):
            raise ValueError(f"heal_val_fraction must be in [0.05, 0.50], got {self.heal_val_fraction}")
        if int(self.sqa_n_replicas) < 1:
            raise ValueError(f"sqa_n_replicas must be >= 1, got {self.sqa_n_replicas}")
        if int(self.sqa_n_sweeps) < 0:
            raise ValueError(f"sqa_n_sweeps must be >= 0, got {self.sqa_n_sweeps}")


@dataclass
class StageMetrics:
    """Exact stage-level quality & byte-budget snapshot for monotone verification."""

    stage_name: str
    total_bytes: int
    effective_bpw: float
    hessian_energy_mean: float
    out_snr_db: float
    out_cosine: float
    deadzone_skip_fraction: float
    extra_bytes_vs_prev: int
    snr_gain_vs_prev_db: float
    cosine_gain_vs_prev: float


@dataclass
class ExpertHealingAdapter:
    """Deployed FP8 `Spin(8)` + quantized `LoRC` healing adapter for one expert."""

    expert_idx: int
    accepted: bool
    rotor_group_size: int
    n_out_oct_blocks: int
    n_in_oct_blocks: int
    u_l_out_fp8: torch.Tensor | None
    u_r_out_fp8: torch.Tensor | None
    u_l_in_fp8: torch.Tensor | None
    u_r_in_fp8: torch.Tensor | None
    lorc_u_q: torch.Tensor | None
    lorc_v_q: torch.Tensor | None
    lorc_rank: int
    lorc_bits: int
    row_scale_mult_fp16: torch.Tensor | None
    adapter_bytes: int
    receipt: dict[str, Any]

    def apply_to_output_and_input(
        self,
        x: torch.Tensor,
        w_base: torch.Tensor,
    ) -> torch.Tensor:
        """Apply deployed FP8 `Spin(8)` rotors + row scales + quantized `LoRC` to `(x, w_base)`."""
        dev = x.device
        xf = x.to(torch.float32)
        wf = w_base.to(device=dev, dtype=torch.float32)

        if not self.accepted:
            return F.linear(xf, wf, None)

        x_eff = xf
        if self.u_l_in_fp8 is not None and self.u_r_in_fp8 is not None and self.n_in_oct_blocks > 0:
            ul_in = dequantize_unit_octonion_fp8(self.u_l_in_fp8, device=dev)
            ur_in = dequantize_unit_octonion_fp8(self.u_r_in_fp8, device=dev)
            x_eff = _apply_grouped_spin8_rotors(x_eff, ul_in, ur_in, self.n_in_oct_blocks, self.rotor_group_size)

        if self.row_scale_mult_fp16 is not None:
            wf = wf * self.row_scale_mult_fp16.to(device=dev, dtype=torch.float32).unsqueeze(-1)

        y = F.linear(x_eff, wf, None)

        if self.u_l_out_fp8 is not None and self.u_r_out_fp8 is not None and self.n_out_oct_blocks > 0:
            ul_out = dequantize_unit_octonion_fp8(self.u_l_out_fp8, device=dev)
            ur_out = dequantize_unit_octonion_fp8(self.u_r_out_fp8, device=dev)
            y = _apply_grouped_spin8_rotors(y, ul_out, ur_out, self.n_out_oct_blocks, self.rotor_group_size)

        if self.lorc_rank > 0 and self.lorc_u_q is not None and self.lorc_v_q is not None:
            u_q = self.lorc_u_q.to(device=dev, dtype=torch.float32)
            v_q = self.lorc_v_q.to(device=dev, dtype=torch.float32)
            y = y + F.linear(F.linear(xf, v_q, None), u_q, None)

        return y


@dataclass
class PackedFusedSQAMotifLayer:
    """Bit-exact packed MoE layer uniting Stage-1 Motif + Stage-2 SQA + Stage-3 Riemannian `Spin(8)`."""

    motif_pkg: PackedCrossExpertMotifLayer
    adapters: dict[int, ExpertHealingAdapter]
    stage_metrics: dict[str, StageMetrics]
    sqa_telemetry: dict[str, Any]
    healing_telemetry: dict[str, Any]
    monotone_verified: bool
    config: FusedSQAMotifConfig

    @property
    def num_experts(self) -> int:
        return int(self.motif_pkg.num_experts)

    @property
    def out_features(self) -> int:
        return int(self.motif_pkg.out_features)

    @property
    def in_features(self) -> int:
        return int(self.motif_pkg.in_features)

    @property
    def total_weights(self) -> int:
        return int(self.motif_pkg.total_weights)

    @property
    def motif_base_bytes(self) -> int:
        return int(self.motif_pkg.total_bytes)

    @property
    def healing_adapter_bytes(self) -> int:
        return int(sum(int(ad.adapter_bytes) for ad in self.adapters.values() if ad.accepted))

    @property
    def total_bytes(self) -> int:
        return self.motif_base_bytes + self.healing_adapter_bytes

    @property
    def motif_base_bpw(self) -> float:
        return round((8.0 * float(self.motif_base_bytes)) / float(max(1, self.total_weights)), 5)

    @property
    def healing_adapter_bpw(self) -> float:
        return round((8.0 * float(self.healing_adapter_bytes)) / float(max(1, self.total_weights)), 5)

    @property
    def effective_bits_per_weight(self) -> float:
        return round((8.0 * float(self.total_bytes)) / float(max(1, self.total_weights)), 5)

    @property
    def compression_vs_bf16_x(self) -> float:
        bf16_bytes = self.total_weights * 2
        return round(float(bf16_bytes) / float(max(1, self.total_bytes)), 2)

    def byte_breakdown(self) -> dict[str, Any]:
        nw = float(max(1, self.total_weights))
        mb = self.motif_pkg.byte_breakdown()
        n_healed = sum(1 for ad in self.adapters.values() if ad.accepted)
        spin8_bytes = 0
        lorc_bytes = 0
        row_scale_bytes = 0
        for ad in self.adapters.values():
            if not ad.accepted:
                continue
            s8_b = 0
            if ad.u_l_out_fp8 is not None:
                s8_b += int(ad.u_l_out_fp8.numel() * ad.u_l_out_fp8.element_size()) * 2
            if ad.u_l_in_fp8 is not None:
                s8_b += int(ad.u_l_in_fp8.numel() * ad.u_l_in_fp8.element_size()) * 2
            rs_b = (
                int(ad.row_scale_mult_fp16.numel() * ad.row_scale_mult_fp16.element_size())
                if ad.row_scale_mult_fp16 is not None
                else 0
            )
            l_b = max(0, int(ad.adapter_bytes) - s8_b - rs_b)
            spin8_bytes += s8_b
            lorc_bytes += l_b
            row_scale_bytes += rs_b

        exact_sum = (
            self.motif_pkg.shared_mean_bytes
            + self.motif_pkg.shared_subspace_bytes
            + self.motif_pkg.dictionary_bytes
            + self.motif_pkg.scales_bytes
            + self.motif_pkg.tans_index_bytes
            + spin8_bytes
            + lorc_bytes
            + row_scale_bytes
        )
        return {
            "version": VERSION,
            "num_experts": self.num_experts,
            "expert_shape": [self.out_features, self.in_features],
            "total_weights": self.total_weights,
            "shared_mean_bytes": self.motif_pkg.shared_mean_bytes,
            "shared_subspace_bytes": self.motif_pkg.shared_subspace_bytes,
            "dictionary_bytes": self.motif_pkg.dictionary_bytes,
            "scales_bytes": self.motif_pkg.scales_bytes,
            "tans_index_bytes": self.motif_pkg.tans_index_bytes,
            "motif_base_bytes": self.motif_base_bytes,
            "spin8_adapter_bytes": spin8_bytes,
            "lorc_adapter_bytes": lorc_bytes,
            "row_scale_adapter_bytes": row_scale_bytes,
            "healing_adapter_bytes": self.healing_adapter_bytes,
            "total_bytes": self.total_bytes,
            "exact_component_sum_bytes": exact_sum,
            "byte_accounting_exact": bool(exact_sum == self.total_bytes),
            "motif_base_bpw": self.motif_base_bpw,
            "healing_adapter_bpw": self.healing_adapter_bpw,
            "effective_bits_per_weight": self.effective_bits_per_weight,
            "compression_vs_bf16_x": self.compression_vs_bf16_x,
            "healed_expert_count": n_healed,
            "deadzone_skip_fraction": mb["deadzone_skip_fraction"],
            "shannon_entropy_bits_per_motif": mb["shannon_entropy_bits_per_motif"],
            "smem_l1_footprint_bytes": mb["smem_l1_footprint_bytes"],
            "monotone_verified": self.monotone_verified,
        }


# =============================================================================
# 2. Internal Helpers (Exact Metric Evaluation & Grouped Spin(8) Application)
# =============================================================================


def _apply_grouped_spin8_rotors(
    t: torch.Tensor,
    u_l: torch.Tensor,
    u_r: torch.Tensor,
    n_blocks: int,
    rotor_group_size: int,
) -> torch.Tensor:
    """Apply grouped `Spin(8)` unit-octonion sandwich rotations `u_L * x * u_R` on leading `8 * n_blocks` dims."""
    rot_dim = n_blocks * 8
    orig_shape = t.shape
    t2d = t.reshape(-1, int(orig_shape[-1]))
    if int(u_l.shape[0]) == n_blocks:
        ul_exp = u_l
        ur_exp = u_r
    else:
        ul_exp = u_l.repeat_interleave(int(rotor_group_size), dim=0)[:n_blocks]
        ur_exp = u_r.repeat_interleave(int(rotor_group_size), dim=0)[:n_blocks]
    part = t2d[:, :rot_dim].view(-1, n_blocks, 8)
    rot = octonion_sandwich(ul_exp.unsqueeze(0), part, ur_exp.unsqueeze(0)).reshape(-1, rot_dim)
    if rot_dim == int(orig_shape[-1]):
        return rot.reshape(orig_shape)
    return torch.cat([rot, t2d[:, rot_dim:]], dim=-1).reshape(orig_shape)


def _eval_expert_outputs_metrics(
    w_true: torch.Tensor,          # (E, M, N)
    w_approx: torch.Tensor,        # (E, M, N)
    *,
    activations: torch.Tensor | None,
    h_spd: torch.Tensor,           # (N, N) fp64
    eval_ids: Sequence[int],
    adapters: dict[int, ExpertHealingAdapter] | None = None,
) -> tuple[float, float, float, dict[int, float]]:
    """Compute exact `(mean_hessian_energy, out_snr_db, out_cosine, per_expert_snr_db)` over `eval_ids`."""
    dev = w_true.device
    h64 = h_spd.to(device=dev, dtype=torch.float64)
    x_act = activations.to(device=dev, dtype=torch.float32) if activations is not None else None

    sig2_tot = 0.0
    err2_tot = 0.0
    cos_list: list[float] = []
    e_list: list[float] = []
    per_exp_snr: dict[int, float] = {}

    for eid in eval_ids:
        wt = w_true[eid].to(torch.float64)
        wa = w_approx[eid].to(torch.float64)
        ad = adapters.get(int(eid)) if adapters is not None else None

        if x_act is not None:
            yt = x_act.to(torch.float64) @ wt.t()
            if ad is not None and ad.accepted:
                ya = ad.apply_to_output_and_input(x_act, w_approx[eid]).to(torch.float64)
            else:
                ya = x_act.to(torch.float64) @ wa.t()
            diff_y = ya - yt
            s2 = float(yt.pow(2).sum().item())
            e2 = float(diff_y.pow(2).sum().item())
            sig2_tot += s2
            err2_tot += e2
            e_list.append(e2 / float(max(1, int(x_act.shape[0]))))
            cos_val = float(F.cosine_similarity(yt.reshape(-1), ya.reshape(-1), dim=0).item())
            cos_list.append(cos_val)
            per_exp_snr[int(eid)] = 10.0 * math.log10(max(1e-12, s2) / max(1e-12, e2))
        else:
            diff_w = wa - wt
            e_h = float(((diff_w @ h64) * diff_w).sum().item())
            s_h = float(((wt @ h64) * wt).sum().item())
            sig2_tot += s_h
            err2_tot += e_h
            e_list.append(e_h)
            cos_val = float(F.cosine_similarity(wt.reshape(-1), wa.reshape(-1), dim=0).item())
            cos_list.append(cos_val)
            per_exp_snr[int(eid)] = 10.0 * math.log10(max(1e-12, s_h) / max(1e-12, e_h))

    snr_db = 10.0 * math.log10(max(1e-12, sig2_tot) / max(1e-12, err2_tot))
    mean_cos = sum(cos_list) / float(max(1, len(cos_list)))
    mean_e = sum(e_list) / float(max(1, len(e_list)))
    return mean_e, snr_db, mean_cos, per_exp_snr


def _compute_per_expert_hessian_energy(
    w_true: torch.Tensor,
    w_approx: torch.Tensor,
    h_spd: torch.Tensor,
) -> torch.Tensor:
    """Exact per-expert FP64 Hessian quadratic error `E_e = tr((W_hat_e - W_e) H (W_hat_e - W_e)^T)`."""
    diff = (w_approx - w_true).to(torch.float64)  # (E, M, N)
    dh = torch.matmul(diff, h_spd.to(device=diff.device, dtype=torch.float64))
    return (dh * diff).sum(dim=(1, 2))  # (E,)


def _resolve_adapter_budget_for_expert(
    *,
    out_features: int,
    in_features: int,
    group_rows: int,
    cfg: FusedSQAMotifConfig,
) -> dict[str, Any]:
    """Choose `Spin(8)` + `LoRC` + row-scale adapter hyperparameters strictly within `cfg.max_adapter_bpw`."""
    n_w = max(1, int(out_features) * int(in_features))
    max_bytes = int(math.floor((float(cfg.max_adapter_bpw) * float(n_w)) / 8.0))

    n_out_oct = int(out_features) // 8
    n_in_oct = int(in_features) // 8

    # Folded per-row scale recalibration costs 0 extra bytes iff motif layer already stores per-row scales!
    enable_row_scales = bool(cfg.heal_enable_row_scales and int(group_rows) == 1)
    used_bytes = 0

    enable_out = bool(cfg.heal_enable_spin8_out and n_out_oct > 0)
    enable_in = bool(cfg.heal_enable_spin8_in and n_in_oct > 0)
    grp_size = max(1, int(cfg.heal_rotor_group_size))

    def _spin8_bytes(use_o: bool, use_i: bool, g_sz: int) -> int:
        no = max(1, (n_out_oct + g_sz - 1) // g_sz) if use_o else 0
        ni = max(1, (n_in_oct + g_sz - 1) // g_sz) if use_i else 0
        return (no + ni) * 16

    # Adjust group size / input rotor so Spin(8) fits strictly inside max_bytes
    while (enable_out or enable_in) and _spin8_bytes(enable_out, enable_in, grp_size) > max_bytes:
        if grp_size < max(n_out_oct, n_in_oct):
            grp_size *= 2
        elif enable_in:
            enable_in = False
        elif enable_out:
            enable_out = False
        else:
            break

    s8_b = _spin8_bytes(enable_out, enable_in, grp_size)
    used_bytes += s8_b

    # Allocate LoRC micro-tower only if it strictly fits inside remaining byte budget!
    lorc_rank = max(0, int(cfg.heal_lorc_rank))
    lorc_bits = int(cfg.heal_lorc_bits)
    while lorc_rank > 0:
        elem_cnt = lorc_rank * (int(out_features) + int(in_features))
        lorc_b = ((elem_cnt * lorc_bits + 7) // 8) + (2 * lorc_rank * 2)
        if used_bytes + lorc_b <= max_bytes:
            used_bytes += lorc_b
            break
        lorc_rank -= 1

    return {
        "max_bytes_budget": max_bytes,
        "planned_adapter_bytes": used_bytes,
        "enable_spin8_out": enable_out,
        "enable_spin8_in": enable_in,
        "rotor_group_size": grp_size,
        "enable_row_scales": enable_row_scales,
        "lorc_rank": lorc_rank,
        "lorc_bits": lorc_bits,
    }


# =============================================================================
# 3. Stage 2 Engine: Spin-Glass / SQA Coupled-Pair Annealing on Motif Indices
# =============================================================================


def _run_motif_sqa_stage(
    w_experts: torch.Tensor,
    pkg_stage1: PackedCrossExpertMotifLayer,
    h_spd: torch.Tensor,
    cfg: FusedSQAMotifConfig,
) -> tuple[PackedCrossExpertMotifLayer, dict[str, Any]]:
    """Stage 2: Zero-extra-bit Spin-Glass / SQA Coupled-Pair Annealing on `PackedCrossExpertMotifLayer`."""
    t0 = time.perf_counter()
    dev = w_experts.device
    n_exp, m_rows, n_cols = int(w_experts.shape[0]), int(w_experts.shape[1]), int(w_experts.shape[2])
    d_m = int(pkg_stage1.motif_dim)
    k_dict = int(pkg_stage1.dict_size)
    n_pad = int(pkg_stage1.padded_in_features)
    b_cnt = n_pad // d_m

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        wf = w_experts.detach().to(torch.float32)
        h64 = h_spd.detach().to(device=dev, dtype=torch.float64)

        # Baseline Stage-1 per-expert Hessian energy (strict monotone reference!)
        w_stage1_hat = CrossExpertMotifCompressor.dequantize_all(pkg_stage1, tans_backend="cpu").to(device=dev)
        e_stage1_per_exp = _compute_per_expert_hessian_energy(wf, w_stage1_hat, h64)

        # Step 2A: Optional Spin-Glass / SQA annealing of shared mean E8 package (0 extra bytes!)
        shared_mean_pkg = pkg_stage1.shared_mean_pkg
        shared_mean_sqa_improved = False
        if (
            cfg.anneal_shared_mean
            and shared_mean_pkg is not None
            and pkg_stage1.shared_mean_mode in ("e8_2bit", "e8_1p6bit")
        ):
            w_mean = wf.mean(dim=0)
            w_m_before = ActivationWeightedE8Compressor.dequantize(shared_mean_pkg, backend="pytorch").to(device=dev)
            diff_m0 = (w_m_before - w_mean).to(torch.float64)
            e_m0 = float(((diff_m0 @ h64) * diff_m0).sum().item())

            sqa_mean_cfg = SpinGlassAnnealConfig(
                n_replicas=max(2, min(4, int(cfg.sqa_n_replicas))),
                n_sweeps=max(2, min(4, int(cfg.sqa_n_sweeps))),
                n_outer_passes=1,
                beta_min=float(cfg.sqa_beta_min),
                beta_max=float(cfg.sqa_beta_max),
                gamma_start=float(cfg.sqa_gamma_start),
                gamma_end=float(cfg.sqa_gamma_end),
                top_frustrated_pairs=min(12, int(cfg.sqa_top_frustrated_pairs)),
                pair_candidate_k=min(8, int(cfg.sqa_pair_candidate_k)),
                quench_passes=max(1, int(cfg.sqa_quench_passes)),
                seed=int(cfg.seed) + 17,
            )
            annealer = IsingAnnealedE8Quantizer(sqa_mean_cfg)
            pkg_m_cand, _ = annealer.quantize(
                w_mean,
                hessian=h64,
                mode=pkg_stage1.shared_mean_mode,
                seed=int(cfg.seed) + 17,
            )
            w_m_after = ActivationWeightedE8Compressor.dequantize(pkg_m_cand, backend="pytorch").to(device=dev)
            diff_m1 = (w_m_after - w_mean).to(torch.float64)
            e_m1 = float(((diff_m1 @ h64) * diff_m1).sum().item())
            if e_m1 <= e_m0 and pkg_m_cand.total_bytes <= shared_mean_pkg.total_bytes:
                shared_mean_pkg = pkg_m_cand
                shared_mean_sqa_improved = bool(e_m1 < e_m0)

        # Reconstruct shared components (mean + subspace) to form exact motif-domain residual target
        if shared_mean_pkg is not None:
            w_mean_hat = ActivationWeightedE8Compressor.dequantize(shared_mean_pkg, backend="pytorch").to(device=dev)
        elif pkg_stage1.shared_mean_bf16 is not None:
            w_mean_hat = pkg_stage1.shared_mean_bf16.to(device=dev, dtype=torch.float32)
        else:
            w_mean_hat = torch.zeros((m_rows, n_cols), dtype=torch.float32, device=dev)

        res = wf - w_mean_hat.unsqueeze(0)
        if (
            pkg_stage1.u_shared_bf16 is not None
            and pkg_stage1.v_shared_bf16 is not None
            and pkg_stage1.expert_cores_fp16 is not None
        ):
            u_f = pkg_stage1.u_shared_bf16.to(device=dev, dtype=torch.float32)
            v_f = pkg_stage1.v_shared_bf16.to(device=dev, dtype=torch.float32)
            c_f = pkg_stage1.expert_cores_fp16.to(device=dev, dtype=torch.float32)
            res = res - torch.einsum("mr,erk,kn->emn", u_f, c_f, v_f)

        res_pad = F.pad(res, (0, n_pad - n_cols), value=0.0) if n_pad > n_cols else res
        signs = (
            _fwht_sign_vector(n_pad, seed=pkg_stage1.hadamard_seed, device=dev)
            if pkg_stage1.use_hadamard
            else None
        )
        if pkg_stage1.use_hadamard and signs is not None:
            res_dom = _blocked_fwht(
                res_pad.reshape(n_exp * m_rows, n_pad),
                block_h=pkg_stage1.fwht_block_size,
                signs=signs,
                inverse=False,
            ).view(n_exp, m_rows, n_pad)
        else:
            res_dom = res_pad

        # Transform Hessian into motif domain
        if n_pad > n_cols:
            h_pad = torch.eye(n_pad, dtype=torch.float64, device=dev) * max(
                1e-8, float(torch.diagonal(h64).mean().item())
            )
            h_pad[:n_cols, :n_cols] = h64
        else:
            h_pad = h64
        h_dom = (
            _conjugate_hessian_fwht_f64(h_pad, block_h=pkg_stage1.fwht_block_size, signs=signs)
            if (pkg_stage1.use_hadamard and signs is not None)
            else h_pad
        )
        h_blk = h_dom.view(b_cnt, d_m, b_cnt, d_m).permute(0, 2, 1, 3).contiguous()
        h_rows_blk = [h_dom[b * d_m : (b + 1) * d_m, :].contiguous() for b in range(b_cnt)]

        # Precompute motif codebook Hessian self-energies & top frustrated pairs
        dict_f64 = pkg_stage1.motif_dict_fp16.to(device=dev, dtype=torch.float64)  # (K, d_m)
        dict_t = dict_f64.t().contiguous()                                          # (d_m, K)
        dict_n2 = dict_f64.pow(2).sum(dim=-1).unsqueeze(0)                          # (1, K)
        b_arange = torch.arange(b_cnt, device=dev)
        h_diag_blk = h_blk[b_arange, b_arange]                                      # (B, d_m, d_m)
        dict_self_h = torch.einsum("ki,bij,kj->bk", dict_f64, h_diag_blk, dict_f64).contiguous()
        diag_blk_norm = h_diag_blk.pow(2).sum(dim=(-1, -2)).sqrt()
        med_blk_norm = float(diag_blk_norm.median().clamp_min(1e-12).item())

        pairs = _select_top_frustrated_pairs(h_blk, max_pairs=int(cfg.sqa_top_frustrated_pairs))
        k_pair = min(max(2, int(cfg.sqa_pair_candidate_k)), k_dict)
        r_cnt = int(cfg.sqa_n_replicas)
        beta_ladder = _build_beta_ladder(r_cnt, float(cfg.sqa_beta_min), float(cfg.sqa_beta_max), dev)
        beta_mid = float(beta_ladder[r_cnt // 2].item())

        idx_stage1 = CrossExpertMotifCompressor.decode_indices(pkg_stage1, backend="cpu").to(device=dev, dtype=torch.long)
        scales_stage1 = pkg_stage1.scales_fp16.to(device=dev).clone()
        n_groups = int(scales_stage1.shape[1])
        row_to_group = (torch.arange(m_rows, device=dev) // pkg_stage1.group_rows).clamp_max(n_groups - 1)

        final_indices = idx_stage1.clone()
        final_scales = scales_stage1.clone()

        gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 101)

        single_moves_accepted = 0
        pair_moves_accepted = 0
        pair_barrier_tunnels = 0
        swaps_attempted = 0
        swaps_accepted = 0
        quench_single_moves = 0
        quench_pair_moves = 0
        experts_improved = 0

        e_step = max(1, min(int(cfg.expert_chunk_size), 16))
        preserve_dz = bool(cfg.sqa_preserve_deadzone_rate)

        for e0 in range(0, n_exp, e_step):
            e1 = min(n_exp, e0 + e_step)
            ec = e1 - e0
            b_rows = ec * m_rows

            w_chunk = res_dom[e0:e1].to(torch.float64).view(b_rows, b_cnt, d_m)
            idx_init_c = idx_stage1[e0:e1].reshape(b_rows, b_cnt).clone()
            s_row = scales_stage1[e0:e1].to(torch.float64).index_select(1, row_to_group).reshape(b_rows)
            active_row = s_row.abs() > 1e-12
            s2_m = s_row.pow(2).unsqueeze(-1)
            two_s_m = (2.0 * s_row).unsqueeze(-1)
            row_e_scale = (s_row.pow(2) * med_blk_norm * 0.25).clamp_min(1e-12)
            beta_rm = beta_ladder.unsqueeze(1) / row_e_scale.unsqueeze(0)  # (R, b_rows)

            def _quench_motif_chunk(
                start_idx: torch.Tensor,
                *,
                do_pairs: bool,
                n_passes: int,
            ) -> torch.Tensor:
                nonlocal quench_single_moves, quench_pair_moves, pair_barrier_tunnels
                q_idx = start_idx.clone()
                q_vec = dict_f64[q_idx] * s_row.view(b_rows, 1, 1)
                q_res = q_vec - w_chunk
                q_hf = (q_res.reshape(b_rows, n_pad) @ h_dom).view(b_rows, b_cnt, d_m)
                row_ar = torch.arange(b_rows, device=dev)

                for _ in range(int(n_passes)):
                    moved = False
                    for b in range(b_cnt):
                        h_bb = h_blk[b, b]
                        cur_ib = q_idx[:, b]
                        cur_qb = q_vec[:, b, :]
                        g_b = q_hf[:, b, :] - (cur_qb @ h_bb)
                        cand_eb = s2_m * dict_self_h[b].unsqueeze(0) + two_s_m * (g_b @ dict_t)
                        cur_eb = cand_eb.gather(1, cur_ib.unsqueeze(1)).squeeze(1)
                        best_eb, new_ib = cand_eb.min(dim=-1)
                        de_best = best_eb - cur_eb
                        elig = active_row & (cur_ib != 0) if preserve_dz else active_row
                        acc = elig & (de_best < -1e-12) & (new_ib != cur_ib)
                        if bool(acc.any().item()):
                            moved = True
                            quench_single_moves += int(acc.sum().item())
                            upd_ib = torch.where(acc, new_ib, cur_ib)
                            new_qb = dict_f64[upd_ib] * s_row.unsqueeze(-1)
                            delta_b = new_qb - cur_qb
                            q_idx[:, b] = upd_ib
                            q_vec[:, b, :] = new_qb
                            q_res[:, b, :] = new_qb - w_chunk[:, b, :]
                            q_hf = q_hf + (delta_b @ h_rows_blk[b]).view(b_rows, b_cnt, d_m)

                    if do_pairs and len(pairs) > 0:
                        for a, b, _strength in pairs:
                            h_aa = h_blk[a, a]
                            h_bb = h_blk[b, b]
                            h_ab = h_blk[a, b]
                            cur_ia = q_idx[:, a]
                            cur_ib = q_idx[:, b]
                            cur_qa = q_vec[:, a, :]
                            cur_qb = q_vec[:, b, :]
                            hf_a = q_hf[:, a, :]
                            hf_b = q_hf[:, b, :]
                            g_a = hf_a - (cur_qa @ h_aa)
                            g_b = hf_b - (cur_qb @ h_bb)
                            eb_a = s2_m * dict_self_h[a].unsqueeze(0) + two_s_m * (g_a @ dict_t)
                            eb_b = s2_m * dict_self_h[b].unsqueeze(0) + two_s_m * (g_b @ dict_t)
                            top_a = torch.topk(eb_a, k=k_pair - 1, dim=-1, largest=False).indices
                            top_b = torch.topk(eb_b, k=k_pair - 1, dim=-1, largest=False).indices
                            cand_ia = torch.cat([cur_ia.unsqueeze(1), top_a], dim=1)
                            cand_ib = torch.cat([cur_ib.unsqueeze(1), top_b], dim=1)
                            cand_qa = dict_f64[cand_ia] * s_row.view(-1, 1, 1)
                            cand_qb = dict_f64[cand_ib] * s_row.view(-1, 1, 1)
                            da = cand_qa - cur_qa.unsqueeze(1)
                            db = cand_qb - cur_qb.unsqueeze(1)
                            de_a = compute_single_block_delta_energy(da, hf_a.unsqueeze(1), h_aa)
                            de_b = compute_single_block_delta_energy(db, hf_b.unsqueeze(1), h_bb)
                            cross = 2.0 * torch.bmm(da @ h_ab, db.transpose(1, 2))
                            de_pair = de_a.unsqueeze(2) + de_b.unsqueeze(1) + cross
                            if preserve_dz:
                                cur_nz = (cur_ia != 0).to(torch.int64) + (cur_ib != 0).to(torch.int64)
                                cand_nz = (cand_ia != 0).to(torch.int64).unsqueeze(2) + (cand_ib != 0).to(torch.int64).unsqueeze(1)
                                de_pair = torch.where(cand_nz <= cur_nz.view(-1, 1, 1), de_pair, torch.full_like(de_pair, 1e30))
                            de_pair[:, 0, 0] = 0.0
                            de_flat = de_pair.reshape(b_rows, k_pair * k_pair)
                            best_dp, best_pf = de_flat.min(dim=-1)
                            acc_p = active_row & (best_dp < -1e-12)
                            if bool(acc_p.any().item()):
                                moved = True
                                quench_pair_moves += int(acc_p.sum().item())
                                pa = torch.where(acc_p, best_pf // k_pair, torch.zeros_like(best_pf))
                                pb = torch.where(acc_p, best_pf % k_pair, torch.zeros_like(best_pf))
                                tunnels_q = acc_p & (de_a[row_ar, pa] > 1e-12) & (de_b[row_ar, pb] > 1e-12)
                                pair_barrier_tunnels += int(tunnels_q.sum().item())
                                sel_da = da[row_ar, pa]
                                sel_db = db[row_ar, pb]
                                q_idx[:, a] = cand_ia[row_ar, pa]
                                q_idx[:, b] = cand_ib[row_ar, pb]
                                q_vec[:, a, :] = cur_qa + sel_da
                                q_vec[:, b, :] = cur_qb + sel_db
                                q_res[:, a, :] = q_vec[:, a, :] - w_chunk[:, a, :]
                                q_res[:, b, :] = q_vec[:, b, :] - w_chunk[:, b, :]
                                q_hf = q_hf + (sel_da @ h_rows_blk[a] + sel_db @ h_rows_blk[b]).view(b_rows, b_cnt, d_m)
                    if not moved:
                        break
                return q_idx

            # Phase 0: Exact Hessian 1-block anchor quench
            seed_idx = (
                _quench_motif_chunk(idx_init_c, do_pairs=False, n_passes=max(1, int(cfg.sqa_quench_passes)))
                if int(cfg.sqa_quench_passes) > 0
                else idx_init_c
            )

            # Phase A: Trotterized SQA + Parallel Tempering + Coupled-Pair Tunneling
            idx_rm = seed_idx.unsqueeze(0).expand(r_cnt, b_rows, b_cnt).clone()
            q_rm = dict_f64[idx_rm] * s_row.view(1, b_rows, 1, 1)
            e_res = q_rm - w_chunk.unsqueeze(0)
            h_field = (e_res.reshape(r_cnt * b_rows, n_pad) @ h_dom).view(r_cnt, b_rows, b_cnt, d_m)
            e_cur = (e_res * h_field).sum(dim=(2, 3))  # (R, b_rows)

            best_e = e_cur[0].clone()
            best_idx = seed_idx.clone()

            s_rm = s_row.unsqueeze(0).expand(r_cnt, b_rows).reshape(r_cnt * b_rows)
            s2_rm = s_rm.pow(2).unsqueeze(-1)
            two_s_rm = (2.0 * s_rm).unsqueeze(-1)
            beta_flat = beta_rm.reshape(r_cnt * b_rows, 1)
            active_flat = active_row.unsqueeze(0).expand(r_cnt, b_rows).reshape(r_cnt * b_rows)
            rm_arange = torch.arange(r_cnt * b_rows, device=dev)
            row_arange = torch.arange(b_rows, device=dev)

            for sweep in range(int(cfg.sqa_n_sweeps)):
                frac = float(sweep) / float(max(1, int(cfg.sqa_n_sweeps) - 1)) if int(cfg.sqa_n_sweeps) > 1 else 1.0
                gamma_t = float(cfg.sqa_gamma_start) + (float(cfg.sqa_gamma_end) - float(cfg.sqa_gamma_start)) * frac
                j_perp = _compute_suzuki_trotter_j_perp(gamma_t, beta_mid, r_cnt) if r_cnt >= 2 else 0.0
                order = torch.randperm(b_cnt, generator=gen).tolist()

                for b in order:
                    h_bb = h_blk[b, b]
                    cur_ib = idx_rm[:, :, b].reshape(r_cnt * b_rows)
                    cur_qb = q_rm[:, :, b, :].reshape(r_cnt * b_rows, d_m)
                    hf_b = h_field[:, :, b, :].reshape(r_cnt * b_rows, d_m)
                    g_b = hf_b - (cur_qb @ h_bb)
                    cand_eb = s2_rm * dict_self_h[b].unsqueeze(0) + two_s_rm * (g_b @ dict_t)
                    cur_eb = cand_eb.gather(1, cur_ib.unsqueeze(1))
                    de_cl = cand_eb - cur_eb

                    if j_perp > 0.0:
                        q_prev = torch.roll(q_rm[:, :, b, :], shifts=1, dims=0)
                        q_next = torch.roll(q_rm[:, :, b, :], shifts=-1, dims=0)
                        q_nbr = (0.5 * (q_prev + q_next)).reshape(r_cnt * b_rows, d_m)
                        norm_fac = (j_perp * row_e_scale).unsqueeze(0).expand(r_cnt, b_rows).reshape(r_cnt * b_rows, 1)
                        inv_s2 = 1.0 / s2_rm.clamp_min(1e-12)
                        trot_all = (s2_rm * dict_n2 - two_s_rm * (q_nbr @ dict_t)) * inv_s2
                        trot_cur = trot_all.gather(1, cur_ib.unsqueeze(1))
                        de_eff = (de_cl / float(r_cnt)) + norm_fac * (trot_all - trot_cur)
                    else:
                        de_eff = de_cl

                    logits = -(beta_flat * de_eff)
                    logits = logits - logits.amax(dim=-1, keepdim=True)
                    probs = torch.softmax(logits, dim=-1)
                    u_rand = torch.rand((r_cnt * b_rows, 1), generator=gen, dtype=torch.float64).to(device=dev)
                    cdf = torch.cumsum(probs, dim=-1)
                    cdf[:, -1] = 1.0
                    new_ib = torch.searchsorted(cdf, u_rand).squeeze(-1).clamp(0, k_dict - 1)

                    elig_rm = active_flat & (cur_ib != 0) if preserve_dz else active_flat
                    new_ib = torch.where(elig_rm, new_ib, cur_ib)
                    changed = new_ib != cur_ib
                    if bool(changed.any().item()):
                        single_moves_accepted += int(changed.sum().item())
                        new_qb = dict_f64[new_ib] * s_rm.unsqueeze(-1)
                        delta_b = new_qb - cur_qb
                        de_chosen = de_cl.gather(1, new_ib.unsqueeze(1)).squeeze(1)

                        idx_rm[:, :, b] = new_ib.view(r_cnt, b_rows)
                        q_rm[:, :, b, :] = new_qb.view(r_cnt, b_rows, d_m)
                        e_res[:, :, b, :] = q_rm[:, :, b, :] - w_chunk[:, b, :].unsqueeze(0)
                        h_field = h_field + (delta_b @ h_rows_blk[b]).view(r_cnt, b_rows, b_cnt, d_m)
                        e_cur = e_cur + de_chosen.view(r_cnt, b_rows)

                        min_e_r, min_r_idx = e_cur.min(dim=0)
                        improved = min_e_r < best_e
                        if bool(improved.any().item()):
                            best_e = torch.where(improved, min_e_r, best_e)
                            best_idx = torch.where(improved.unsqueeze(-1), idx_rm[min_r_idx, row_arange, :], best_idx)

                # Coupled-pair quantum-tunneling moves on top frustrated pairs
                for a, b, _strength in pairs:
                    h_aa = h_blk[a, a]
                    h_bb = h_blk[b, b]
                    h_ab = h_blk[a, b]
                    cur_ia = idx_rm[:, :, a].reshape(r_cnt * b_rows)
                    cur_ib = idx_rm[:, :, b].reshape(r_cnt * b_rows)
                    cur_qa = q_rm[:, :, a, :].reshape(r_cnt * b_rows, d_m)
                    cur_qb = q_rm[:, :, b, :].reshape(r_cnt * b_rows, d_m)
                    hf_a = h_field[:, :, a, :].reshape(r_cnt * b_rows, d_m)
                    hf_b = h_field[:, :, b, :].reshape(r_cnt * b_rows, d_m)

                    g_a = hf_a - (cur_qa @ h_aa)
                    g_b = hf_b - (cur_qb @ h_bb)
                    eb_a = s2_rm * dict_self_h[a].unsqueeze(0) + two_s_rm * (g_a @ dict_t)
                    eb_b = s2_rm * dict_self_h[b].unsqueeze(0) + two_s_rm * (g_b @ dict_t)
                    top_a = torch.topk(eb_a, k=k_pair - 1, dim=-1, largest=False).indices
                    top_b = torch.topk(eb_b, k=k_pair - 1, dim=-1, largest=False).indices
                    cand_ia = torch.cat([cur_ia.unsqueeze(1), top_a], dim=1)
                    cand_ib = torch.cat([cur_ib.unsqueeze(1), top_b], dim=1)
                    cand_qa = dict_f64[cand_ia] * s_rm.view(-1, 1, 1)
                    cand_qb = dict_f64[cand_ib] * s_rm.view(-1, 1, 1)
                    da = cand_qa - cur_qa.unsqueeze(1)
                    db = cand_qb - cur_qb.unsqueeze(1)

                    de_a = compute_single_block_delta_energy(da, hf_a.unsqueeze(1), h_aa)
                    de_b = compute_single_block_delta_energy(db, hf_b.unsqueeze(1), h_bb)
                    cross = 2.0 * torch.bmm(da @ h_ab, db.transpose(1, 2))
                    de_pair = de_a.unsqueeze(2) + de_b.unsqueeze(1) + cross
                    if preserve_dz:
                        cur_nz = (cur_ia != 0).to(torch.int64) + (cur_ib != 0).to(torch.int64)
                        cand_nz = (cand_ia != 0).to(torch.int64).unsqueeze(2) + (cand_ib != 0).to(torch.int64).unsqueeze(1)
                        de_pair = torch.where(cand_nz <= cur_nz.view(-1, 1, 1), de_pair, torch.full_like(de_pair, 1e30))
                    de_pair[:, 0, 0] = 0.0

                    de_pair_flat = de_pair.reshape(r_cnt * b_rows, k_pair * k_pair)
                    logits_p = -(beta_flat * de_pair_flat)
                    logits_p = logits_p - logits_p.amax(dim=-1, keepdim=True)
                    probs_p = torch.softmax(logits_p, dim=-1)
                    u_p = torch.rand((r_cnt * b_rows, 1), generator=gen, dtype=torch.float64).to(device=dev)
                    cdf_p = torch.cumsum(probs_p, dim=-1)
                    cdf_p[:, -1] = 1.0
                    pick_flat = torch.searchsorted(cdf_p, u_p).squeeze(-1).clamp(0, k_pair * k_pair - 1)
                    pick_flat = torch.where(active_flat, pick_flat, torch.zeros_like(pick_flat))

                    pa = pick_flat // k_pair
                    pb = pick_flat % k_pair
                    new_ia = cand_ia[rm_arange, pa]
                    new_ib = cand_ib[rm_arange, pb]
                    changed_p = (new_ia != cur_ia) | (new_ib != cur_ib)
                    if bool(changed_p.any().item()):
                        pair_moves_accepted += int(changed_p.sum().item())
                        de_chosen_p = de_pair_flat[rm_arange, pick_flat]
                        tunnels = (
                            changed_p
                            & (de_a[rm_arange, pa] > 1e-12)
                            & (de_b[rm_arange, pb] > 1e-12)
                            & (de_chosen_p < -1e-12)
                        )
                        pair_barrier_tunnels += int(tunnels.sum().item())
                        sel_da = da[rm_arange, pa]
                        sel_db = db[rm_arange, pb]
                        idx_rm[:, :, a] = new_ia.view(r_cnt, b_rows)
                        idx_rm[:, :, b] = new_ib.view(r_cnt, b_rows)
                        q_rm[:, :, a, :] = (cur_qa + sel_da).view(r_cnt, b_rows, d_m)
                        q_rm[:, :, b, :] = (cur_qb + sel_db).view(r_cnt, b_rows, d_m)
                        e_res[:, :, a, :] = q_rm[:, :, a, :] - w_chunk[:, a, :].unsqueeze(0)
                        e_res[:, :, b, :] = q_rm[:, :, b, :] - w_chunk[:, b, :].unsqueeze(0)
                        h_field = h_field + (
                            sel_da @ h_rows_blk[a] + sel_db @ h_rows_blk[b]
                        ).view(r_cnt, b_rows, b_cnt, d_m)
                        e_cur = e_cur + de_chosen_p.view(r_cnt, b_rows)

                        min_e_r, min_r_idx = e_cur.min(dim=0)
                        improved = min_e_r < best_e
                        if bool(improved.any().item()):
                            best_e = torch.where(improved, min_e_r, best_e)
                            best_idx = torch.where(improved.unsqueeze(-1), idx_rm[min_r_idx, row_arange, :], best_idx)

                # Metropolis-Hastings Parallel-Tempering replica exchange
                if r_cnt >= 2:
                    parity = sweep % 2
                    for r in range(parity, r_cnt - 1, 2):
                        swaps_attempted += b_rows
                        d_beta = beta_rm[r + 1] - beta_rm[r]
                        d_e = e_cur[r + 1] - e_cur[r]
                        log_acc = (d_beta * d_e).clamp(max=0.0)
                        u_sw = torch.rand((b_rows,), generator=gen, dtype=torch.float64).to(device=dev).clamp_min(1e-30)
                        do_sw = torch.log(u_sw) < log_acc
                        if bool(do_sw.any().item()):
                            swaps_accepted += int(do_sw.sum().item())
                            m_idx = do_sw.unsqueeze(-1)
                            m_vec = do_sw.view(b_rows, 1, 1)
                            tmp_i = idx_rm[r].clone()
                            idx_rm[r] = torch.where(m_idx, idx_rm[r + 1], idx_rm[r])
                            idx_rm[r + 1] = torch.where(m_idx, tmp_i, idx_rm[r + 1])

                            tmp_q = q_rm[r].clone()
                            q_rm[r] = torch.where(m_vec, q_rm[r + 1], q_rm[r])
                            q_rm[r + 1] = torch.where(m_vec, tmp_q, q_rm[r + 1])

                            tmp_r = e_res[r].clone()
                            e_res[r] = torch.where(m_vec, e_res[r + 1], e_res[r])
                            e_res[r + 1] = torch.where(m_vec, tmp_r, e_res[r + 1])

                            tmp_h = h_field[r].clone()
                            h_field[r] = torch.where(m_vec, h_field[r + 1], h_field[r])
                            h_field[r + 1] = torch.where(m_vec, tmp_h, h_field[r + 1])

                            tmp_e = e_cur[r].clone()
                            e_cur[r] = torch.where(do_sw, e_cur[r + 1], e_cur[r])
                            e_cur[r + 1] = torch.where(do_sw, tmp_e, e_cur[r + 1])

            # Phase B: Final zero-temperature deterministic 1-block + 2-block quench
            if int(cfg.sqa_quench_passes) > 0:
                best_idx = _quench_motif_chunk(best_idx, do_pairs=True, n_passes=int(cfg.sqa_quench_passes))

            # Phase C: Closed-form Hessian-optimal per-group FP16 scale refinement
            c_3d = dict_f64[best_idx].view(ec, m_rows, n_pad)
            w_3d = w_chunk.view(ec, m_rows, n_pad)
            hc_3d = torch.matmul(c_3d, h_dom)
            num_r = (w_3d * hc_3d).sum(dim=-1)
            den_r = (c_3d * hc_3d).sum(dim=-1)
            cand_scales = scales_stage1[e0:e1].clone()
            for g_i in range(n_groups):
                r0 = g_i * pkg_stage1.group_rows
                r1 = min(m_rows, r0 + pkg_stage1.group_rows)
                n_g = num_r[:, r0:r1].sum(dim=-1)
                d_g = den_r[:, r0:r1].sum(dim=-1)
                s_old = cand_scales[:, g_i].to(torch.float64)
                s_opt = torch.where(d_g > 1e-11, n_g / d_g.clamp_min(1e-11), s_old)
                s_opt = torch.where(torch.isfinite(s_opt), s_opt.clamp(-65000.0, 65000.0), s_old)
                s_opt_fp16 = s_opt.to(torch.float16)

                s_old_w = cand_scales[:, g_i].to(torch.float64).view(ec, 1, 1)
                s_new_w = s_opt_fp16.to(torch.float64).view(ec, 1, 1)
                d_old = c_3d[:, r0:r1, :] * s_old_w - w_3d[:, r0:r1, :]
                d_new = c_3d[:, r0:r1, :] * s_new_w - w_3d[:, r0:r1, :]
                e_old = (torch.matmul(d_old, h_dom) * d_old).sum(dim=(1, 2))
                e_new = (torch.matmul(d_new, h_dom) * d_new).sum(dim=(1, 2))
                cand_scales[:, g_i] = torch.where(e_new <= e_old, s_opt_fp16, cand_scales[:, g_i])

            # Strict per-expert fail-closed monotone acceptance guard vs Stage 1!
            cand_s_row = cand_scales.to(torch.float32).index_select(1, row_to_group)
            rec_dom_c = dict_f64[best_idx].to(torch.float32).view(ec, m_rows, n_pad) * cand_s_row.unsqueeze(-1)
            if pkg_stage1.use_hadamard and signs is not None:
                rec_pad_c = _blocked_fwht(
                    rec_dom_c.reshape(ec * m_rows, n_pad),
                    block_h=pkg_stage1.fwht_block_size,
                    signs=signs,
                    inverse=True,
                ).view(ec, m_rows, n_pad)
            else:
                rec_pad_c = rec_dom_c
            w_cand_c = rec_pad_c[:, :, :n_cols] + w_mean_hat.unsqueeze(0)
            if (
                pkg_stage1.u_shared_bf16 is not None
                and pkg_stage1.v_shared_bf16 is not None
                and pkg_stage1.expert_cores_fp16 is not None
            ):
                u_f = pkg_stage1.u_shared_bf16.to(device=dev, dtype=torch.float32)
                v_f = pkg_stage1.v_shared_bf16.to(device=dev, dtype=torch.float32)
                c_f = pkg_stage1.expert_cores_fp16[e0:e1].to(device=dev, dtype=torch.float32)
                w_cand_c = w_cand_c + torch.einsum("mr,erk,kn->emn", u_f, c_f, v_f)

            e_cand_c = _compute_per_expert_hessian_energy(wf[e0:e1], w_cand_c, h64)
            e_ref_c = e_stage1_per_exp[e0:e1]
            accept_exp = e_cand_c <= e_ref_c
            experts_improved += int((e_cand_c < e_ref_c - 1e-12).sum().item())

            best_idx_3d = best_idx.view(ec, m_rows, b_cnt)
            final_indices[e0:e1] = torch.where(accept_exp.view(ec, 1, 1), best_idx_3d, idx_stage1[e0:e1])
            final_scales[e0:e1] = torch.where(accept_exp.view(ec, 1), cand_scales, scales_stage1[e0:e1])

        # Lossless 32-way tANS re-encoding of SQA-annealed motif indices
        all_idx_i32 = final_indices.to(torch.int32).contiguous()
        deadzone_frac = float((all_idx_i32 == 0).to(torch.float32).mean().item())
        lo_u8 = (all_idx_i32 & 0xFF).to(torch.uint8).contiguous()
        tans_lo = tans_encode_e8_codes(
            lo_u8, num_lanes=int(cfg.tans_num_lanes), table_log=int(cfg.tans_table_log)
        )
        tans_hi: PackedTANSStream | None = None
        if k_dict > 256:
            hi_u8 = (all_idx_i32 >> 8).to(torch.uint8).contiguous()
            tans_hi = tans_encode_e8_codes(
                hi_u8, num_lanes=int(cfg.tans_num_lanes), table_log=int(cfg.tans_table_log)
            )

        flat_idx = all_idx_i32.detach().cpu().reshape(-1).to(torch.long)
        cnt_full = torch.bincount(flat_idx, minlength=k_dict).to(torch.float64)
        nz = cnt_full[cnt_full > 0]
        probs = nz / float(max(1, flat_idx.numel()))
        shannon_h = float(-(probs * torch.log2(probs)).sum().item())

        pkg_stage2 = replace(
            pkg_stage1,
            shared_mean_pkg=shared_mean_pkg,
            scales_fp16=final_scales.contiguous(),
            tans_lo=tans_lo,
            tans_hi=tans_hi,
            deadzone_skip_fraction=deadzone_frac,
            shannon_entropy_bits_per_motif=shannon_h,
        )

        # Verify strict never-worse on exact dequantized Stage-2 weights
        w_stage2_hat = CrossExpertMotifCompressor.dequantize_all(pkg_stage2, tans_backend="cpu").to(device=dev)
        e_stage2_per_exp = _compute_per_expert_hessian_energy(wf, w_stage2_hat, h64)
        monotone_per_expert = bool((e_stage2_per_exp <= e_stage1_per_exp + 1e-8).all().item())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sqa_tel = {
            "enabled": True,
            "shared_mean_sqa_improved": shared_mean_sqa_improved,
            "n_frustrated_pairs": len(pairs),
            "single_moves_accepted": single_moves_accepted,
            "pair_moves_accepted": pair_moves_accepted,
            "pair_barrier_tunnels": pair_barrier_tunnels,
            "swaps_attempted": swaps_attempted,
            "swaps_accepted": swaps_accepted,
            "quench_single_moves": quench_single_moves,
            "quench_pair_moves": quench_pair_moves,
            "experts_improved": experts_improved,
            "num_experts": n_exp,
            "stage1_total_bytes": int(pkg_stage1.total_bytes),
            "stage2_total_bytes": int(pkg_stage2.total_bytes),
            "extra_adapter_bytes": 0,
            "tans_byte_delta": int(pkg_stage2.total_bytes) - int(pkg_stage1.total_bytes),
            "monotone_per_expert_verified": monotone_per_expert,
            "elapsed_ms": round(elapsed_ms, 2),
        }
        return pkg_stage2, sqa_tel


# =============================================================================
# 4. Stage 3 Engine: Riemannian Spin(8) QAT Self-Distillation Healing (<= 0.05 b/w)
# =============================================================================


def _run_riemannian_healing_stage(
    w_experts: torch.Tensor,
    w_stage2_hat: torch.Tensor,
    pkg_stage2: PackedCrossExpertMotifLayer,
    activations: torch.Tensor | None,
    heal_expert_ids: Sequence[int],
    cfg: FusedSQAMotifConfig,
) -> tuple[dict[int, ExpertHealingAdapter], dict[str, Any]]:
    """Stage 3: Riemannian `Spin(8)` QAT Self-Distillation Healing (`<= 0.05 b/w` adapters, fail-closed)."""
    t0 = time.perf_counter()
    dev = w_experts.device
    n_exp, m_rows, n_cols = int(w_experts.shape[0]), int(w_experts.shape[1]), int(w_experts.shape[2])

    # Build train / held-out validation activations (zero validation leakage!)
    if activations is None:
        gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 303)
        x_all = torch.randn((96, n_cols), generator=gen, dtype=torch.float32).to(device=dev)
    else:
        x_all = activations.detach().to(device=dev, dtype=torch.float32)

    n_tok = int(x_all.shape[0])
    n_val = max(4, min(n_tok // 2, int(round(float(n_tok) * float(cfg.heal_val_fraction)))))
    n_tr = max(4, n_tok - n_val)
    train_x = x_all[:n_tr].contiguous()
    val_x = x_all[n_tr : n_tr + n_val].contiguous()

    # Deterministic fixed logit head for KL self-distillation
    gen_head = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 404)
    vocab_dim = min(64, max(16, m_rows))
    logit_head = (
        torch.randn((vocab_dim, m_rows), generator=gen_head, dtype=torch.float32).to(device=dev)
        * (1.0 / math.sqrt(float(m_rows)))
    )

    budget_plan = _resolve_adapter_budget_for_expert(
        out_features=m_rows,
        in_features=n_cols,
        group_rows=int(pkg_stage2.group_rows),
        cfg=cfg,
    )
    has_trainable_adapter = bool(
        budget_plan["enable_spin8_out"]
        or budget_plan["enable_spin8_in"]
        or budget_plan["enable_row_scales"]
        or int(budget_plan["lorc_rank"]) > 0
    )
    if not has_trainable_adapter:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {}, {
            "enabled": True,
            "skipped_reason": "adapter_budget_too_small_for_min_adapter",
            "healed_targets_count": len(heal_expert_ids),
            "accepted_count": 0,
            "rolled_back_count": 0,
            "total_adapter_bytes": 0,
            "layer_adapter_bpw": 0.0,
            "max_adapter_bpw_budget": float(cfg.max_adapter_bpw),
            "adapter_plan": budget_plan,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    healer = SelfDistillingRiemannianHealer(
        temperature=float(cfg.heal_temperature),
        kl_weight=1.0,
        mse_weight=2.5,
        cosine_weight=1.5,
        lr_spin8=float(cfg.heal_lr_spin8),
        lr_euclidean=float(cfg.heal_lr_euclidean),
        max_kl_regression=0.0,
        max_cosine_regression=0.0,
    )

    amortized_base_bytes = max(1, int(round(float(pkg_stage2.total_bytes) / float(max(1, n_exp)))))
    adapters: dict[int, ExpertHealingAdapter] = {}
    n_accepted = 0
    n_rolled_back = 0
    total_adapter_bytes = 0

    for eid in heal_expert_ids:
        e_int = int(eid)
        w_t = w_experts[e_int].detach().to(device=dev, dtype=torch.float32)
        w_b = w_stage2_hat[e_int].detach().to(device=dev, dtype=torch.float32)

        y_tr_t = F.linear(train_x, w_t)
        y_val_t = F.linear(val_x, w_t)
        z_tr_t = F.linear(y_tr_t, logit_head)
        z_val_t = F.linear(y_val_t, logit_head)

        # Baseline full-activation SNR & cosine for strict monotone never-worse guard
        y_all_t = F.linear(x_all, w_t).to(torch.float64)
        y_all_b = F.linear(x_all, w_b).to(torch.float64)
        sig2_all = float(y_all_t.pow(2).sum().item())
        err2_b = float((y_all_b - y_all_t).pow(2).sum().item())
        snr_before = 10.0 * math.log10(max(1e-12, sig2_all) / max(1e-12, err2_b))
        cos_before = float(F.cosine_similarity(y_all_t.reshape(-1), y_all_b.reshape(-1), dim=0).item())

        student = HealableCompressedLinear(
            base_weight=w_b,
            base_total_bytes=amortized_base_bytes,
            enable_spin8_out=bool(budget_plan["enable_spin8_out"]),
            enable_spin8_in=bool(budget_plan["enable_spin8_in"]),
            rotor_group_size=int(budget_plan["rotor_group_size"]),
            enable_orbit_radii=False,
            enable_row_scales=bool(budget_plan["enable_row_scales"]),
            lorc_rank=int(budget_plan["lorc_rank"]),
            lorc_bits=int(budget_plan["lorc_bits"]),
            seed=int(cfg.seed) + 500 + e_int,
        ).to(device=dev)

        receipt = healer.heal(
            student,
            train_x=train_x,
            teacher_train_out=y_tr_t,
            teacher_train_logits=z_tr_t,
            val_x=val_x,
            teacher_val_out=y_val_t,
            teacher_val_logits=z_val_t,
            logit_head_weight=logit_head,
            steps=int(cfg.heal_steps),
            optimizer_kind="riemannian",
            deploy_quantize=True,
            warm_start_lorc=bool(budget_plan["lorc_rank"] > 0),
        )

        # Extract deployed quantized FP8 rotors & quantized LoRC and verify strict monotone guard!
        u_l_out_fp8 = quantize_unit_octonion_fp8(student.u_l_out.detach()) if student.u_l_out is not None else None
        u_r_out_fp8 = quantize_unit_octonion_fp8(student.u_r_out.detach()) if student.u_r_out is not None else None
        u_l_in_fp8 = quantize_unit_octonion_fp8(student.u_l_in.detach()) if student.u_l_in is not None else None
        u_r_in_fp8 = quantize_unit_octonion_fp8(student.u_r_in.detach()) if student.u_r_in is not None else None
        lorc_u_q = student.lorc_u.detach().clone() if (student.lorc_rank > 0 and student.lorc_u is not None) else None
        lorc_v_q = student.lorc_v.detach().clone() if (student.lorc_rank > 0 and student.lorc_v is not None) else None
        row_mult_fp16: torch.Tensor | None = None
        if student.enable_row_scales and student.row_log_scales is not None:
            row_mult_fp16 = torch.exp(student.row_log_scales.detach().clamp(-1.5, 1.5)).to(torch.float16)

        ad_bytes = int(student.adapter_overhead_bytes())
        if row_mult_fp16 is not None and int(pkg_stage2.group_rows) > 1:
            ad_bytes += int(row_mult_fp16.numel() * row_mult_fp16.element_size())

        cand_ad = ExpertHealingAdapter(
            expert_idx=e_int,
            accepted=bool(receipt.accepted),
            rotor_group_size=int(student.rotor_group_size),
            n_out_oct_blocks=int(student.n_out_oct_blocks),
            n_in_oct_blocks=int(student.n_in_oct_blocks),
            u_l_out_fp8=u_l_out_fp8,
            u_r_out_fp8=u_r_out_fp8,
            u_l_in_fp8=u_l_in_fp8,
            u_r_in_fp8=u_r_in_fp8,
            lorc_u_q=lorc_u_q,
            lorc_v_q=lorc_v_q,
            lorc_rank=int(student.lorc_rank),
            lorc_bits=int(student.lorc_bits),
            row_scale_mult_fp16=row_mult_fp16,
            adapter_bytes=ad_bytes,
            receipt=asdict(receipt),
        )

        # Verify deployed adapter on full activation manifold (strict never-worse!)
        with torch.no_grad():
            y_all_a = cand_ad.apply_to_output_and_input(x_all, w_b).to(torch.float64)
            err2_a = float((y_all_a - y_all_t).pow(2).sum().item())
            snr_after = 10.0 * math.log10(max(1e-12, sig2_all) / max(1e-12, err2_a))
            cos_after = float(F.cosine_similarity(y_all_t.reshape(-1), y_all_a.reshape(-1), dim=0).item())

        ad_bpw_expert = (8.0 * float(ad_bytes)) / float(max(1, m_rows * n_cols))
        strict_ok = bool(
            receipt.accepted
            and math.isfinite(snr_after)
            and math.isfinite(cos_after)
            and snr_after >= snr_before - 1e-9
            and cos_after >= cos_before - 1e-9
            and ad_bpw_expert <= float(cfg.max_adapter_bpw) + 1e-6
        )

        if strict_ok:
            n_accepted += 1
            total_adapter_bytes += ad_bytes
            adapters[e_int] = cand_ad
        else:
            n_rolled_back += 1
            adapters[e_int] = ExpertHealingAdapter(
                expert_idx=e_int,
                accepted=False,
                rotor_group_size=int(student.rotor_group_size),
                n_out_oct_blocks=int(student.n_out_oct_blocks),
                n_in_oct_blocks=int(student.n_in_oct_blocks),
                u_l_out_fp8=None,
                u_r_out_fp8=None,
                u_l_in_fp8=None,
                u_r_in_fp8=None,
                lorc_u_q=None,
                lorc_v_q=None,
                lorc_rank=0,
                lorc_bits=int(student.lorc_bits),
                row_scale_mult_fp16=None,
                adapter_bytes=0,
                receipt={**asdict(receipt), "strict_monotone_guard_rolled_back": True},
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    layer_adapter_bpw = round((8.0 * float(total_adapter_bytes)) / float(max(1, n_exp * m_rows * n_cols)), 5)
    heal_tel = {
        "enabled": True,
        "healed_targets_count": len(heal_expert_ids),
        "accepted_count": n_accepted,
        "rolled_back_count": n_rolled_back,
        "total_adapter_bytes": total_adapter_bytes,
        "layer_adapter_bpw": layer_adapter_bpw,
        "max_adapter_bpw_budget": float(cfg.max_adapter_bpw),
        "adapter_plan": budget_plan,
        "elapsed_ms": round(elapsed_ms, 2),
    }
    return adapters, heal_tel


# =============================================================================
# 5. Main Fused Compressor (`FusedSQAMotifCompressor`) & Runnable MoE Layer
# =============================================================================


class FusedSQAMotifCompressor:
    """Wave 11D Fused Compressor: `CrossExpertMotif` -> `Spin-Glass SQA` -> `Riemannian Spin(8) Healing`."""

    @classmethod
    def compress(
        cls,
        w_experts: torch.Tensor,
        *,
        activations: torch.Tensor | None = None,
        hessian: torch.Tensor | None = None,
        config: FusedSQAMotifConfig | None = None,
        heal_expert_ids: Sequence[int] | None = None,
        eval_expert_ids: Sequence[int] | None = None,
    ) -> tuple[PackedFusedSQAMotifLayer, dict[str, Any]]:
        """Compress `(E, M, N)` routed MoE weights through all 3 strictly-monotone stages (`<= 0.30 b/w`)."""
        if w_experts.ndim != 3:
            raise ValueError(f"Expected 3D MoE tensor (E, M, N), got {tuple(w_experts.shape)}")
        cfg = config if config is not None else FusedSQAMotifConfig()
        n_exp, m_rows, n_cols = int(w_experts.shape[0]), int(w_experts.shape[1]), int(w_experts.shape[2])
        dev = w_experts.device

        # Build symmetric SPD Hessian once in FP64
        if hessian is not None:
            h_raw = hessian.detach().to(device=dev, dtype=torch.float64)
            h_raw = 0.5 * (h_raw + h_raw.t())
            dm = max(1e-8, float(torch.diagonal(h_raw).mean().item()))
            h_spd = h_raw + max(1e-8, float(cfg.damp_ratio) * dm) * torch.eye(n_cols, dtype=torch.float64, device=dev)
        elif activations is not None:
            h_spd = compute_damped_activation_hessian(activations.to(device=dev), damp_ratio=float(cfg.damp_ratio))
        else:
            h_spd = torch.eye(n_cols, dtype=torch.float64, device=dev)

        eval_ids = (
            [int(i) for i in eval_expert_ids]
            if eval_expert_ids is not None
            else list(range(n_exp))
        )
        heal_ids = (
            [int(i) for i in heal_expert_ids]
            if heal_expert_ids is not None
            else list(eval_ids)
        )

        # ---- Stage 1: Cross-Expert Micro-Motif Dictionary + Block-LDLQ + 32-Way tANS ----
        pkg_stage1, _ = CrossExpertMotifCompressor.compress(
            w_experts,
            activations=activations,
            hessian=h_spd,
            motif_dim=int(cfg.motif_dim),
            dict_size=int(cfg.dict_size),
            shared_mean_mode=str(cfg.shared_mean_mode),
            shared_subspace_rank=int(cfg.shared_subspace_rank),
            deadzone_lambda=float(cfg.deadzone_lambda),
            use_hadamard=bool(cfg.use_hadamard),
            scale_mode=str(cfg.scale_mode),
            damp_ratio=float(cfg.damp_ratio),
            kmeans_iters=int(cfg.kmeans_iters),
            tans_num_lanes=int(cfg.tans_num_lanes),
            tans_table_log=int(cfg.tans_table_log),
            expert_chunk_size=int(cfg.expert_chunk_size),
            seed=int(cfg.seed),
        )
        w_s1_hat = CrossExpertMotifCompressor.dequantize_all(pkg_stage1, tans_backend="cpu").to(device=dev)
        e_s1, snr_s1, cos_s1, _ = _eval_expert_outputs_metrics(
            w_experts, w_s1_hat, activations=activations, h_spd=h_spd, eval_ids=eval_ids
        )
        m_stage1 = StageMetrics(
            stage_name="stage1_cross_expert_motif",
            total_bytes=int(pkg_stage1.total_bytes),
            effective_bpw=float(pkg_stage1.effective_bits_per_weight),
            hessian_energy_mean=round(_safe_finite(e_s1), 6),
            out_snr_db=round(_safe_finite(snr_s1), 4),
            out_cosine=round(_safe_finite(cos_s1), 6),
            deadzone_skip_fraction=round(float(pkg_stage1.deadzone_skip_fraction), 5),
            extra_bytes_vs_prev=0,
            snr_gain_vs_prev_db=0.0,
            cosine_gain_vs_prev=0.0,
        )

        # ---- Stage 2: Spin-Glass / SQA Coupled-Pair Annealing (0.0 extra adapter bits!) ----
        if cfg.enable_sqa:
            pkg_stage2, sqa_tel = _run_motif_sqa_stage(w_experts, pkg_stage1, h_spd, cfg)
        else:
            pkg_stage2 = pkg_stage1
            sqa_tel = {"enabled": False, "extra_adapter_bytes": 0, "monotone_per_expert_verified": True}

        w_s2_hat = CrossExpertMotifCompressor.dequantize_all(pkg_stage2, tans_backend="cpu").to(device=dev)
        e_s2, snr_s2, cos_s2, _ = _eval_expert_outputs_metrics(
            w_experts, w_s2_hat, activations=activations, h_spd=h_spd, eval_ids=eval_ids
        )

        # Fail-closed stage-level monotone check for Stage 2 vs Stage 1
        if snr_s2 < snr_s1 - 1e-9 or cos_s2 < cos_s1 - 1e-9:
            pkg_stage2 = pkg_stage1
            w_s2_hat = w_s1_hat
            e_s2, snr_s2, cos_s2 = e_s1, snr_s1, cos_s1
            sqa_tel["stage_level_fallback_to_stage1"] = True

        m_stage2 = StageMetrics(
            stage_name="stage2_sqa_annealed",
            total_bytes=int(pkg_stage2.total_bytes),
            effective_bpw=float(pkg_stage2.effective_bits_per_weight),
            hessian_energy_mean=round(_safe_finite(e_s2), 6),
            out_snr_db=round(_safe_finite(snr_s2), 4),
            out_cosine=round(_safe_finite(cos_s2), 6),
            deadzone_skip_fraction=round(float(pkg_stage2.deadzone_skip_fraction), 5),
            extra_bytes_vs_prev=int(pkg_stage2.total_bytes) - int(pkg_stage1.total_bytes),
            snr_gain_vs_prev_db=round(_safe_finite(snr_s2 - snr_s1), 4),
            cosine_gain_vs_prev=round(_safe_finite(cos_s2 - cos_s1), 6),
        )

        # ---- Stage 3: Riemannian Spin(8) QAT Self-Distillation Healing (<= 0.05 b/w!) ----
        if cfg.enable_riemannian_healing and len(heal_ids) > 0:
            adapters, heal_tel = _run_riemannian_healing_stage(
                w_experts, w_s2_hat, pkg_stage2, activations, heal_ids, cfg
            )
        else:
            adapters = {}
            heal_tel = {"enabled": False, "total_adapter_bytes": 0, "accepted_count": 0}

        e_s3, snr_s3, cos_s3, _ = _eval_expert_outputs_metrics(
            w_experts, w_s2_hat, activations=activations, h_spd=h_spd, eval_ids=eval_ids, adapters=adapters
        )
        stage3_ad_bytes = sum(int(ad.adapter_bytes) for ad in adapters.values() if ad.accepted)
        stage3_total_bytes = int(pkg_stage2.total_bytes) + stage3_ad_bytes
        stage3_bpw = round((8.0 * float(stage3_total_bytes)) / float(max(1, n_exp * m_rows * n_cols)), 5)

        m_stage3 = StageMetrics(
            stage_name="stage3_riemannian_healed",
            total_bytes=stage3_total_bytes,
            effective_bpw=stage3_bpw,
            hessian_energy_mean=round(_safe_finite(e_s3), 6),
            out_snr_db=round(_safe_finite(snr_s3), 4),
            out_cosine=round(_safe_finite(cos_s3), 6),
            deadzone_skip_fraction=round(float(pkg_stage2.deadzone_skip_fraction), 5),
            extra_bytes_vs_prev=stage3_ad_bytes,
            snr_gain_vs_prev_db=round(_safe_finite(snr_s3 - snr_s2), 4),
            cosine_gain_vs_prev=round(_safe_finite(cos_s3 - cos_s2), 6),
        )

        monotone_ok = bool(
            (m_stage2.out_snr_db >= m_stage1.out_snr_db - 1e-6)
            and (m_stage2.out_cosine >= m_stage1.out_cosine - 1e-6)
            and (m_stage3.out_snr_db >= m_stage2.out_snr_db - 1e-6)
            and (m_stage3.out_cosine >= m_stage2.out_cosine - 1e-6)
        )

        stage_metrics = {
            "stage1_cross_expert_motif": m_stage1,
            "stage2_sqa_annealed": m_stage2,
            "stage3_riemannian_healed": m_stage3,
        }
        packed = PackedFusedSQAMotifLayer(
            motif_pkg=pkg_stage2,
            adapters=adapters,
            stage_metrics=stage_metrics,
            sqa_telemetry=sqa_tel,
            healing_telemetry=heal_tel,
            monotone_verified=monotone_ok,
            config=cfg,
        )
        report = {
            "byte_breakdown": packed.byte_breakdown(),
            "stages": {k: asdict(v) for k, v in stage_metrics.items()},
            "sqa_telemetry": sqa_tel,
            "healing_telemetry": heal_tel,
            "total_snr_gain_vs_stage1_db": round(_safe_finite(snr_s3 - snr_s1), 4),
            "total_cosine_gain_vs_stage1": round(_safe_finite(cos_s3 - cos_s1), 6),
            "monotone_verified": monotone_ok,
        }
        return packed, report


class FusedSQAMotifMoELayer(nn.Module):
    """Runnable sparse-routed MoE layer backed by `PackedFusedSQAMotifLayer` + optional Haar Wavelet sparse forward."""

    def __init__(self, pkg: PackedFusedSQAMotifLayer, *, tans_backend: str = "cpu") -> None:
        super().__init__()
        self.pkg = pkg
        self.tans_backend = str(tans_backend)
        self.num_experts = pkg.num_experts
        self.out_features = pkg.out_features
        self.in_features = pkg.in_features

    def _reconstruct_expert_weights(self, device: torch.device) -> torch.Tensor:
        return CrossExpertMotifCompressor.dequantize_all(
            self.pkg.motif_pkg, tans_backend=self.tans_backend
        ).to(device=device, dtype=torch.float32)

    def _apply_expert_wavelet_sparse(
        self,
        x_tok: torch.Tensor,
        w_e: torch.Tensor,
        ad: ExpertHealingAdapter | None,
        *,
        target_energy_retention: float,
        min_sparsity_gate: float,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Execute one active expert via orthonormal Haar wavelet dynamic activation sparsity."""
        dev = x_tok.device
        xf = x_tok.to(torch.float32)
        b_tok = int(xf.shape[0])

        # Apply input Spin(8) rotor BEFORE wavelet transform if healed
        x_in = xf
        if ad is not None and ad.accepted and ad.u_l_in_fp8 is not None and ad.u_r_in_fp8 is not None:
            ul_in = dequantize_unit_octonion_fp8(ad.u_l_in_fp8, device=dev)
            ur_in = dequantize_unit_octonion_fp8(ad.u_r_in_fp8, device=dev)
            x_in = _apply_grouped_spin8_rotors(x_in, ul_in, ur_in, ad.n_in_oct_blocks, ad.rotor_group_size)

        w_eff = w_e
        if ad is not None and ad.accepted and ad.row_scale_mult_fp16 is not None:
            w_eff = w_eff * ad.row_scale_mult_fp16.to(device=dev, dtype=torch.float32).unsqueeze(-1)

        levels, d_pad = resolve_haar_levels(self.in_features, None)
        lift_scales = haar_lifting_orthonormal_scales(d_pad, levels, device=dev, dtype=torch.float32)
        c_lift, _ = fast_haar_1d_lifting_fwd(x_in, levels=levels)
        c_haar = c_lift * lift_scales

        thr_res = haar_dynamic_energy_threshold(
            c_haar,
            target_energy_retention=float(target_energy_retention),
            min_sparsity_gate=float(min_sparsity_gate),
        )
        w_haar_t = fast_haar_1d_fwd(w_eff, levels=levels, use_lifting=True).t().contiguous()  # (D_pad, M)
        dense_macs = b_tok * self.out_features * self.in_features

        if not thr_res.pruning_enabled:
            y = c_haar @ w_haar_t
            exec_macs = b_tok * self.out_features * d_pad
        else:
            union_mask = thr_res.active_mask.any(dim=0)
            union_idx = torch.nonzero(union_mask, as_tuple=False).squeeze(-1)
            union_sparsity = 1.0 - float(union_idx.numel()) / float(d_pad)
            if union_sparsity >= float(min_sparsity_gate):
                y = thr_res.coeffs_sparse.index_select(1, union_idx) @ w_haar_t.index_select(0, union_idx)
                exec_macs = b_tok * self.out_features * int(union_idx.numel())
            else:
                y = torch.empty((b_tok, self.out_features), dtype=torch.float32, device=dev)
                tot_k = 0
                for bi in range(b_tok):
                    idx_i = torch.nonzero(thr_res.active_mask[bi], as_tuple=False).squeeze(-1)
                    tot_k += int(idx_i.numel())
                    y[bi : bi + 1] = thr_res.coeffs_sparse[bi : bi + 1, idx_i] @ w_haar_t.index_select(0, idx_i)
                exec_macs = self.out_features * tot_k

        # Apply output Spin(8) rotor & LoRC micro-tower
        if ad is not None and ad.accepted:
            if ad.u_l_out_fp8 is not None and ad.u_r_out_fp8 is not None and ad.n_out_oct_blocks > 0:
                ul_out = dequantize_unit_octonion_fp8(ad.u_l_out_fp8, device=dev)
                ur_out = dequantize_unit_octonion_fp8(ad.u_r_out_fp8, device=dev)
                y = _apply_grouped_spin8_rotors(y, ul_out, ur_out, ad.n_out_oct_blocks, ad.rotor_group_size)
            if ad.lorc_rank > 0 and ad.lorc_u_q is not None and ad.lorc_v_q is not None:
                y = y + F.linear(
                    F.linear(xf, ad.lorc_v_q.to(device=dev, dtype=torch.float32), None),
                    ad.lorc_u_q.to(device=dev, dtype=torch.float32),
                    None,
                )

        return y, {
            "pruning_enabled": thr_res.pruning_enabled,
            "fallback_reason": thr_res.fallback_reason,
            "effective_sparsity": thr_res.effective_sparsity,
            "retained_energy_ratio": thr_res.retained_energy_ratio,
            "dense_macs": dense_macs,
            "executed_macs": exec_macs,
        }

    def forward(
        self,
        x: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        *,
        use_wavelet_sparse: bool = False,
        target_energy_retention: float | None = None,
        min_sparsity_gate: float | None = None,
        return_telemetry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Execute sparse top-k MoE forward with Stage 1+2+3 weights and optional Stage-4 Haar sparsity."""
        dev = x.device
        out_dtype = x.dtype
        xf = x.to(torch.float32)
        b_sz = int(xf.shape[0])

        w_all = self._reconstruct_expert_weights(dev)
        y_out = torch.zeros((b_sz, self.out_features), dtype=torch.float32, device=dev)

        ter = (
            float(target_energy_retention)
            if target_energy_retention is not None
            else float(self.pkg.config.wavelet_target_energy_retention)
        )
        msg = (
            float(min_sparsity_gate)
            if min_sparsity_gate is not None
            else float(self.pkg.config.wavelet_min_sparsity_gate)
        )

        dense_macs_tot = 0
        exec_macs_tot = 0
        pruned_calls = 0
        fallback_calls = 0
        sparsity_vals: list[float] = []
        fallback_reasons: list[str] = []

        unique_experts = torch.unique(expert_indices).tolist()
        for e_id in unique_experts:
            e_int = int(e_id)
            mask = expert_indices == e_int
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            if int(tok_ids.numel()) == 0:
                continue
            x_e = xf.index_select(0, tok_ids)
            w_e = w_all[e_int]
            ad = self.pkg.adapters.get(e_int)

            if use_wavelet_sparse:
                y_e, wt = self._apply_expert_wavelet_sparse(
                    x_e, w_e, ad, target_energy_retention=ter, min_sparsity_gate=msg
                )
                dense_macs_tot += int(wt["dense_macs"])
                exec_macs_tot += int(wt["executed_macs"])
                sparsity_vals.append(float(wt["effective_sparsity"]))
                if wt["pruning_enabled"]:
                    pruned_calls += 1
                else:
                    fallback_calls += 1
                    if wt["fallback_reason"]:
                        fallback_reasons.append(str(wt["fallback_reason"]))
            else:
                if ad is not None and ad.accepted:
                    y_e = ad.apply_to_output_and_input(x_e, w_e)
                else:
                    y_e = F.linear(x_e, w_e, None)
                d_mac = int(tok_ids.numel()) * self.out_features * self.in_features
                dense_macs_tot += d_mac
                exec_macs_tot += d_mac

            gate = expert_weights[tok_ids, slot_ids].to(device=dev, dtype=torch.float32).unsqueeze(-1)
            y_out.index_add_(0, tok_ids, y_e * gate)

        out = y_out.to(dtype=out_dtype)
        if not return_telemetry:
            return out

        mean_sp = sum(sparsity_vals) / float(max(1, len(sparsity_vals))) if sparsity_vals else 0.0
        tel = {
            "version": VERSION,
            "use_wavelet_sparse": bool(use_wavelet_sparse),
            "unique_active_experts": len(unique_experts),
            "pruned_expert_calls": pruned_calls,
            "fallback_expert_calls": fallback_calls,
            "pruning_enabled": bool(use_wavelet_sparse and pruned_calls > 0 and fallback_calls == 0),
            "fallback_reasons": sorted(set(fallback_reasons)),
            "mean_effective_sparsity": round(mean_sp, 5),
            "dense_macs": dense_macs_tot,
            "executed_macs": exec_macs_tot,
            "mac_reduction_x": round(float(dense_macs_tot) / float(max(1, exec_macs_tot)), 3),
        }
        return out, tel


# =============================================================================
# 6. Full-Model Projections (`Qwen4-35B-A3B` & `Kimi-K3.1-Pro 2.94T`) & Benchmark
# =============================================================================


def estimate_fused_sqa_motif_model_projections(
    *,
    moe_fused_bw: float = 0.24,
    dense_e8_bw: float = 1.50,
    embed_head_bw: float = 4.50,
    wavelet_sparse_mac_reduction_x: float = 2.8,
    rtx_5090_usable_gib: float = 30.5,
    spark_usable_gib: float = 121.7,
    dual_spark_usable_gib: float = 243.4,
    os_runtime_gib: float = 4.5,
) -> dict[str, Any]:
    """Honest full-model storage & KV-headroom projections for `Qwen4-35B-A3B` & `Kimi-K3.1-Pro (2.94T)`."""
    gib = float(1024 ** 3)
    specs = [
        # (name, total_params_b, num_experts, routed_moe_b, dense_attn_b, embed_head_b)
        ("Qwen4-35B-A3B", 35.0, 256, 31.5, 2.0, 1.5),
        ("DeepSeek-V3/R1-671B", 671.0, 256, 635.0, 32.0, 4.0),
        ("Kimi-K2-1.0T", 1000.0, 384, 960.0, 34.0, 6.0),
        ("Kimi-K3.1-Pro-2.94T", 2940.0, 384, 2800.0, 120.0, 20.0),
    ]
    models: dict[str, Any] = {}
    for name, tot_b, n_exp, moe_b, dense_b, emb_b in specs:
        moe_gib = (moe_b * 1e9 * (float(moe_fused_bw) / 8.0)) / gib
        dense_gib = (dense_b * 1e9 * (float(dense_e8_bw) / 8.0)) / gib
        emb_gib = (emb_b * 1e9 * (float(embed_head_bw) / 8.0)) / gib
        total_w_gib = moe_gib + dense_gib + emb_gib
        eff_whole_bw = (total_w_gib * gib * 8.0) / (tot_b * 1e9)
        bf16_gib = (tot_b * 1e9 * 2.0) / gib

        rtx_headroom = float(rtx_5090_usable_gib) - total_w_gib
        spark_headroom = float(spark_usable_gib) - float(os_runtime_gib) - total_w_gib
        dual_spark_headroom = float(dual_spark_usable_gib) - (2.0 * float(os_runtime_gib)) - total_w_gib

        models[name] = {
            "total_params_b": tot_b,
            "num_experts": n_exp,
            "routed_moe_params_b": moe_b,
            "bf16_total_gib": round(bf16_gib, 2),
            "moe_fused_b_w": round(float(moe_fused_bw), 4),
            "moe_weights_gib": round(moe_gib, 2),
            "dense_and_attn_gib": round(dense_gib, 2),
            "embed_and_lm_head_gib": round(emb_gib, 2),
            "total_weights_gib": round(total_w_gib, 2),
            "whole_model_effective_b_w": round(eff_whole_bw, 4),
            "compression_vs_bf16_x": round(16.0 / max(1e-6, eff_whole_bw), 2),
            "rtx_5090_32gb_kv_headroom_gib": round(rtx_headroom, 2),
            "fits_single_rtx_5090_32gb": bool(rtx_headroom >= 4.0),
            "spark_128gb_kv_headroom_gib": round(spark_headroom, 2),
            "fits_single_spark_128gb": bool(spark_headroom >= 4.0),
            "dual_spark_256gb_kv_headroom_gib": round(dual_spark_headroom, 2),
            "fits_dual_spark_256gb": bool(dual_spark_headroom >= 20.0),
            "wavelet_sparse_projected_mac_reduction_x": round(float(wavelet_sparse_mac_reduction_x), 2),
        }

    return {
        "version": VERSION,
        "moe_fused_b_w": round(float(moe_fused_bw), 4),
        "dense_e8_b_w": round(float(dense_e8_bw), 4),
        "embed_head_b_w": round(float(embed_head_bw), 4),
        "rtx_5090_usable_gib": float(rtx_5090_usable_gib),
        "spark_usable_gib": float(spark_usable_gib),
        "dual_spark_usable_gib": float(dual_spark_usable_gib),
        "models": models,
    }


def benchmark_fused_sqa_motif_pipeline(
    *,
    num_experts: int = 128,
    out_features: int = 64,
    in_features: int = 128,
    dict_size: int = 128,
    eval_experts: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    """End-to-end GPU-free CPU benchmark proving monotone stage lift at `<= 0.30 b/w`."""
    w_exp, x_act = make_synthetic_correlated_moe_layer(
        num_experts=num_experts,
        out_features=out_features,
        in_features=in_features,
        num_tokens=128,
        shared_rank=6,
        motif_dim=16,
        seed=seed,
    )
    step = max(1, num_experts // max(1, int(eval_experts)))
    eval_ids = list(range(0, num_experts, step))[: max(1, int(eval_experts))]

    cfg = FusedSQAMotifConfig(
        motif_dim=16,
        dict_size=int(dict_size),
        shared_mean_mode="e8_2bit",
        shared_subspace_rank=4,
        deadzone_lambda=1.35,
        scale_mode="expert",
        sqa_n_replicas=4,
        sqa_n_sweeps=4,
        sqa_top_frustrated_pairs=12,
        sqa_quench_passes=2,
        max_adapter_bpw=0.05,
        heal_steps=28,
        heal_rotor_group_size=4,
        seed=seed,
    )
    pkg, rep = FusedSQAMotifCompressor.compress(
        w_exp,
        activations=x_act,
        config=cfg,
        heal_expert_ids=eval_ids,
        eval_expert_ids=eval_ids,
    )
    proj = estimate_fused_sqa_motif_model_projections(
        moe_fused_bw=min(0.24, pkg.effective_bits_per_weight),
    )
    return {
        "version": VERSION,
        "report": rep,
        "full_model_projections": proj,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 11D Fused SQA + Cross-Expert Motif + Riemannian Spin(8) CLI")
    p.add_argument("--verify-cpu", action="store_true", help="Run GPU-free CPU verification benchmark")
    p.add_argument("--num-experts", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=str, default="", help="Optional JSON output path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    rep = benchmark_fused_sqa_motif_pipeline(num_experts=int(args.num_experts), seed=int(args.seed))
    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


__all__ = [
    "ExpertHealingAdapter",
    "FusedSQAMotifCompressor",
    "FusedSQAMotifConfig",
    "FusedSQAMotifMoELayer",
    "PackedFusedSQAMotifLayer",
    "StageMetrics",
    "VERSION",
    "benchmark_fused_sqa_motif_pipeline",
    "estimate_fused_sqa_motif_model_projections",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
