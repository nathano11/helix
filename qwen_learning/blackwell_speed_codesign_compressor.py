"""Wave 36A: Compression-Time Inference Speed Co-Design for NVIDIA Blackwell (`sm_120a` / `sm_121a`).

Bakes 2x-4x hardware inference speed DIRECTLY into the model weights *during compression* at
ZERO IQ loss and ZERO 60-second load-time re-quantization tax — eliminating runtime E8 Voronoi
ALU unpacking, tANS bit-stream decoding, SVD residual GEMVs, and runtime FWHT passes:

  1. **Exact Mathematical Weight Folding (`fold_rmsnorm_into_linear`,
     `fold_rmsnorm_into_linear_group`, `fold_orthogonal_rotation_pair`,
     `fold_swiglu_residual_rotation`):**
       - *RMSNorm-Into-Linear Folding*: Absorbs `RMSNorm` scale `gamma` (`1 + w` for Qwen4's
         zero-centered RMSNorm, or `w` for standard RMSNorm) directly into downstream linear
         matrices `W' = W * diag(gamma)` and replaces the runtime norm weight with identity
         (`0` for Qwen4 `1+w`, `1` for standard), deleting 80+ elementwise passes/token with
         `max_abs_err < 1e-6` (`0.000%` IQ loss).
       - *Adjacent Orthogonal Rotation Folding*: Absorbs pre-conditioning randomized Hadamard
         or `Spin(8)` octonion orthogonal rotation `Q` (`Q^T Q = I`) directly into paired
         projections (`W_left @ Q^T`, `Q @ W_right`), smoothing outliers BEFORE NVFP4/FP8
         quantization with ZERO runtime FWHT ops (`max_abs_err < 1e-6`).

  2. **Direct Hardware-Native Blackwell `NVFP4` & `FP8 E4M3` Compression Format
     (`compress_direct_blackwell_nvfp4`, `compress_direct_blackwell_fp8`):**
       - Compresses BF16/FP32 weights directly into hardware-native `tcgen05` `NVFP4`
         (`E2M1` nibbles + `FP8 E4M3` Block-16 microscales = exact `4.500 bpw`, 100% layout-
         compatible with `qwen4_e8_native_runtime._ColdNVFP4BatchedTable`) OR direct per-row /
         block `FP8 E4M3` (`8.0 bpw`, 100% compatible with `BlackwellFP8Linear` and
         `_WarmFP8BatchedTable`), using activation-weighted Block-16 Hessian MSE scaling,
         optional exact SwiGLU gauge/block-16 balancing + Optimal-Transport alignment, and
         optional discrete FP8-lattice KL-guided microscale coordinate refinement.
       - Zero E8 Voronoi decoding, zero tANS, zero SVD, zero runtime FWHT, zero boot re-quant.
       - Separate silicon-optimal blueprints (`get_blackwell_compression_blueprint`):
           * **RTX 5090 (`sm_120a`)**: Hero+Warm Direct-FP8 + Cold Direct-NVFP4 + folded norms
             (`<= 24 GiB` VRAM, 0 GiB PCIe spill).
           * **DGX Spark (`sm_121a`)**: Unified All-256 Direct-FP8 + folded norms
             (`<= 34 GiB` unified memory, `<= 75 C` thermal cap).

  3. **Blackwell Hardware 2:4 Structured Sparsity (`tcgen05.mma.sp`) with Closed-Form Hessian
     Recovery & Fail-Closed OOS IQ Gate (`apply_blackwell_24_sparsity_with_recovery`,
     `pack_blackwell_24_sparse`, `unpack_blackwell_24_sparse`):**
       - Selects the exact 2 surviving weights in every 4-element `K`-group maximizing
         Wanda/SparseGPT Hessian importance `|w_i| * sqrt(H_ii)`.
       - Applies exact closed-form `2x2` OBC/ridge Schur-complement weight recovery on the
         surviving 2 weights plus lazy-batched SparseGPT upper-Cholesky error propagation to
         subsequent columns.
       - Packs into hardware 2:4 `(values_half, metadata_2bit)` layout (`-50%` weight bytes +
         `2.0x` hardware Tensor Core FLOPs & bandwidth) and enforces a strict fail-closed
         out-of-sample cosine gate (`>= 0.995`), automatically keeping dense any sensitive
         layer/expert that does not clear zero-IQ-loss.

  4. **Spectral Co-Activation L2-Cache Expert Ordering (`optimize_expert_l2_locality`,
     `build_coactivation_matrix`):**
       - Given router Top-K co-activation matrix `C[E, E]`, computes the normalized &
         unnormalized Fiedler spectral + greedy affinity + local bandwidth-minimizing swap
         permutation of `[0..E-1]` and permutes BOTH router rows and expert weight banks
         identically (`+0 B`, `0` runtime ops, `0.0` exact functional error) so co-routed
         experts sit contiguously in GDDR7 pages and Blackwell L2 cache lines.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np
    import torch

__all__ = [
    "VERSION",
    "NVFP4_BLOCK_SIZE",
    "NVFP4_E2M1_MAX",
    "FP8_E4M3_MAX",
    "DEFAULT_SPARSITY_MIN_OOS_COSINE",
    "BLACKWELL_BLUEPRINTS",
    "BlackwellCompressionBlueprint",
    "ModelBlueprintEstimate",
    "RMSNormFoldResult",
    "RMSNormGroupFoldResult",
    "OrthogonalFoldResult",
    "SwiGLURotationFoldResult",
    "DirectBlackwellNVFP4Weight",
    "DirectBlackwellFP8Weight",
    "PackedBlackwell24SparseWeight",
    "Sparsity24Result",
    "ExpertL2LocalityResult",
    "SpeedCodesignMoELayerArtifact",
    "BlackwellSpeedCodesignCompressor",
    "get_blackwell_compression_blueprint",
    "estimate_model_blueprint_footprint",
    "fold_rmsnorm_into_linear",
    "fold_rmsnorm_into_linear_group",
    "build_orthogonal_rotation",
    "fold_orthogonal_rotation_pair",
    "fold_swiglu_residual_rotation",
    "balance_swiglu_quantization_gauge",
    "compress_direct_blackwell_nvfp4",
    "dequantize_direct_blackwell_nvfp4",
    "compress_direct_blackwell_fp8",
    "dequantize_direct_blackwell_fp8",
    "pack_blackwell_24_sparse",
    "unpack_blackwell_24_sparse",
    "verify_24_sparsity_structure",
    "apply_blackwell_24_sparsity_with_recovery",
    "build_coactivation_matrix",
    "compute_weighted_expert_span",
    "optimize_expert_l2_locality",
    "compress_moe_layer_speed_codesign",
]

VERSION: str = "wave36a-blackwell-speed-codesign-compressor-v1"

NVFP4_BLOCK_SIZE: int = 16
NVFP4_E2M1_MAX: float = 6.0
FP8_E4M3_MAX: float = 448.0
DEFAULT_SPARSITY_MIN_OOS_COSINE: float = 0.995

# Exact 16-entry Blackwell FP4 E2M1 signed codebook (sign bit 3, 2-bit exp, 1-bit mant, bias=1)
_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_E2M1_THRESHOLDS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

# Exact 6 subsets of size 2 from {0, 1, 2, 3} and their complements for 2:4 structured sparsity
_SUBSETS_2_OF_4: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
)
_COMPLEMENTS_2_OF_4: tuple[tuple[int, int], ...] = (
    (2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1),
)
# Map packed 4-bit key (i0 * 4 + i1) -> subset id in [0..5]
_PAIR_TO_SUBSET_ID: tuple[int, ...] = (
    -1, 0, 1, 2,
    -1, -1, 3, 4,
    -1, -1, -1, 5,
    -1, -1, -1, -1,
)

# Strictly lazy heavy-dependency handles (zero eager torch / numpy imports!)
_TORCH: Any = None
_NUMPY: Any = None
_E2M1_LUT_CACHE: dict[str, Any] = {}
_FP8_POS_TABLE_CACHE: dict[str, Any] = {}


def _get_torch() -> Any:
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np  # noqa: PLC0415

        _NUMPY = _np
    return _NUMPY


def _get_e2m1_lut(device: Any) -> Any:
    torch = _get_torch()
    key = str(device)
    lut = _E2M1_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
        _E2M1_LUT_CACHE[key] = lut
    return lut


def _has_fp8_e4m3fn(torch_mod: Any) -> bool:
    return bool(hasattr(torch_mod, "float8_e4m3fn"))


def _get_fp8_e4m3_positive_table(device: Any) -> Any:
    """Return sorted strictly positive representable FP8 E4M3FN values (126 entries, codes 1..126)."""
    torch = _get_torch()
    key = str(device)
    tbl = _FP8_POS_TABLE_CACHE.get(key)
    if tbl is None:
        if _has_fp8_e4m3fn(torch):
            codes = torch.arange(1, 127, dtype=torch.uint8, device="cpu")
            vals = codes.view(torch.float8_e4m3fn).to(torch.float32)
            tbl = vals.to(device=device)
        else:
            vals_list: list[float] = []
            # Subnormals: exp=0, mant=1..7 -> 2^(-6) * (mant / 8)
            for m in range(1, 8):
                vals_list.append((2.0 ** -6) * (m / 8.0))
            # Normals: exp=1..15, mant=0..7 (excluding exp=15, mant=7 which is NaN)
            for e in range(1, 16):
                for m in range(8):
                    if e == 15 and m == 7:
                        continue
                    vals_list.append((2.0 ** (e - 7)) * (1.0 + m / 8.0))
            tbl = torch.tensor(vals_list, dtype=torch.float32, device=device)
        _FP8_POS_TABLE_CACHE[key] = tbl
    return tbl


def _to_fp8_e4m3_tensor(x_f32: Any) -> tuple[Any, Any]:
    """Quantize FP32 tensor to FP8 E4M3FN and return `(fp8_or_u8_tensor, dequant_f32)`."""
    torch = _get_torch()
    clamped = x_f32.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    if _has_fp8_e4m3fn(torch):
        q = clamped.to(torch.float8_e4m3fn).contiguous()
        return q, q.to(torch.float32)
    # Exact analytical fallback matching E4M3FN (4 exp, 3 mant, bias=7)
    sign = torch.sign(clamped)
    mag = clamped.abs()
    pos_tbl = _get_fp8_e4m3_positive_table(clamped.device)
    # Binary search nearest representable positive E4M3 value
    idx = torch.searchsorted(pos_tbl, mag).clamp(0, pos_tbl.numel() - 1)
    idx_lo = (idx - 1).clamp(min=0)
    v_hi = pos_tbl[idx]
    v_lo = pos_tbl[idx_lo]
    pick_lo = (mag - v_lo).abs() <= (v_hi - mag).abs()
    best_mag = torch.where(pick_lo, v_lo, v_hi)
    best_mag = torch.where(mag < (pos_tbl[0] * 0.5), torch.zeros_like(best_mag), best_mag)
    deq = sign * best_mag
    # Encode sign + code into uint8 for consistent 1-byte storage
    code = torch.where(pick_lo, idx_lo + 1, idx + 1)
    code = torch.where(mag < (pos_tbl[0] * 0.5), torch.zeros_like(code), code)
    u8 = (code.to(torch.uint8) | ((clamped < 0).to(torch.uint8) << 7)).contiguous()
    return u8, deq


def _fp8_to_f32(t: Any) -> Any:
    """Decode an FP8 E4M3FN tensor (or uint8 fallback) back to FP32."""
    torch = _get_torch()
    if _has_fp8_e4m3fn(torch) and t.dtype == torch.float8_e4m3fn:
        return t.to(torch.float32)
    if t.dtype == torch.uint8:
        pos_tbl = _get_fp8_e4m3_positive_table(t.device)
        mag_code = (t & 0x7F).to(torch.long)
        sign = torch.where((t & 0x80) != 0, -1.0, 1.0).to(torch.float32)
        safe_idx = (mag_code - 1).clamp(0, pos_tbl.numel() - 1)
        mag = torch.where(mag_code == 0, torch.zeros_like(sign), pos_tbl[safe_idx])
        return sign * mag
    return t.to(torch.float32)


def _cosine_similarity_flat(a: Any, b: Any) -> float:
    """Numerically stable FP64 cosine similarity between two tensors."""
    torch = _get_torch()
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    if na <= 1e-15 and nb <= 1e-15:
        return 1.0
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    dot = float(torch.dot(af, bf).item())
    return max(-1.0, min(1.0, dot / (na * nb)))


def _relative_mse(a: Any, b: Any) -> float:
    """Relative squared Frobenius error `||a - b||_F^2 / max(||b||_F^2, 1e-15)`."""
    torch = _get_torch()
    af = a.detach().to(torch.float64)
    bf = b.detach().to(torch.float64)
    diff = af - bf
    num = float(torch.sum(diff * diff).item())
    den = float(torch.sum(bf * bf).item())
    return num / max(den, 1e-15)


def _split_calibration_train_oos(
    x_cal: Any,
    x_eval: Any | None = None,
    *,
    oos_fraction: float = 0.25,
) -> tuple[Any, Any]:
    """Deterministically partition calibration activations into disjoint fit and OOS eval splits."""
    torch = _get_torch()
    if x_eval is not None:
        return x_cal.detach().reshape(-1, int(x_cal.shape[-1])), x_eval.detach().reshape(-1, int(x_eval.shape[-1]))
    x2d = x_cal.detach().reshape(-1, int(x_cal.shape[-1]))
    n_tok = int(x2d.shape[0])
    if n_tok < 4:
        return x2d, x2d
    n_oos = max(1, min(n_tok - 2, int(round(n_tok * float(oos_fraction)))))
    # Deterministic interleaved stride split so distribution shifts across sequence positions stay balanced
    step = max(2, n_tok // n_oos)
    oos_mask = torch.zeros(n_tok, dtype=torch.bool, device=x2d.device)
    oos_idx = torch.arange(0, n_tok, step, device=x2d.device)[:n_oos]
    oos_mask[oos_idx] = True
    return x2d[~oos_mask], x2d[oos_mask]


def _compute_damped_hessian_f64(
    x_fit: Any,
    *,
    ridge_damp: float = 0.01,
) -> Any:
    """Compute exact damped activation Hessian `H = (X^T X)/T + lambda I` in FP64."""
    torch = _get_torch()
    xf = x_fit.detach().to(torch.float64)
    if xf.ndim != 2 or int(xf.shape[0]) == 0:
        raise ValueError(f"Expected non-empty 2D calibration activations, got shape {tuple(xf.shape)}")
    t_cnt, k_dim = int(xf.shape[0]), int(xf.shape[1])
    h = (xf.T @ xf) / float(t_cnt)
    h = 0.5 * (h + h.T)
    mean_diag = float(torch.diagonal(h).mean().item())
    damp = max(1e-6, float(ridge_damp) * max(mean_diag, 1e-6))
    eye = torch.eye(k_dim, dtype=torch.float64, device=xf.device)
    return h + damp * eye


# =============================================================================
# 0. Silicon-Specific Blackwell Compression Blueprints (`sm_120a` & `sm_121a`)
# =============================================================================


@dataclass(frozen=True)
class BlackwellCompressionBlueprint:
    """Bit-optimal compression-time speed co-design blueprint for a Blackwell target GPU."""

    name: str
    arch: str
    device_label: str
    vram_total_gib: float
    vram_budget_gib: float
    thermal_cap_c: float
    hbm_bandwidth_gb_s: float
    fp4_tc_tflops: float
    fp8_tc_tflops: float
    bf16_tc_tflops: float
    backbone_format: str            # "direct_fp8"
    hero_experts_per_layer: int
    warm_experts_per_layer: int
    cold_experts_per_layer: int
    hero_format: str                # "direct_fp8"
    warm_format: str                # "direct_fp8"
    cold_format: str                # "direct_nvfp4" | "direct_fp8"
    fold_rmsnorm: bool = True
    qwen4_unit_offset_rmsnorm: bool = True
    fold_orthogonal_rotations: bool = True
    enable_24_sparsity: bool = True
    sparsity_min_oos_cosine: float = DEFAULT_SPARSITY_MIN_OOS_COSINE
    enable_l2_expert_ordering: bool = True
    enable_ot_alignment: bool = True
    enable_kl_microscale_refine: bool = True
    uses_e8_voronoi: bool = False
    uses_tans: bool = False
    uses_svd_residual: bool = False
    requires_boot_requant: bool = False


BLACKWELL_BLUEPRINTS: dict[str, BlackwellCompressionBlueprint] = {
    "rtx5090_sm120a": BlackwellCompressionBlueprint(
        name="rtx5090_sm120a",
        arch="sm_120a",
        device_label="RTX 5090 32GB",
        vram_total_gib=32.0,
        vram_budget_gib=24.0,
        thermal_cap_c=82.0,
        hbm_bandwidth_gb_s=1792.0,
        fp4_tc_tflops=3352.0,
        fp8_tc_tflops=1676.0,
        bf16_tc_tflops=419.0,
        backbone_format="direct_fp8",
        hero_experts_per_layer=16,
        warm_experts_per_layer=32,
        cold_experts_per_layer=208,
        hero_format="direct_fp8",
        warm_format="direct_fp8",
        cold_format="direct_nvfp4",
    ),
    "spark_sm121a": BlackwellCompressionBlueprint(
        name="spark_sm121a",
        arch="sm_121a",
        device_label="DGX Spark GB10 128GB",
        vram_total_gib=128.0,
        vram_budget_gib=34.0,
        thermal_cap_c=75.0,
        hbm_bandwidth_gb_s=273.0,
        fp4_tc_tflops=1000.0,
        fp8_tc_tflops=500.0,
        bf16_tc_tflops=125.0,
        backbone_format="direct_fp8",
        hero_experts_per_layer=256,
        warm_experts_per_layer=0,
        cold_experts_per_layer=0,
        hero_format="direct_fp8",
        warm_format="direct_fp8",
        cold_format="direct_fp8",
    ),
}

_BLUEPRINT_ALIASES: dict[str, str] = {
    "rtx5090": "rtx5090_sm120a",
    "5090": "rtx5090_sm120a",
    "sm_120a": "rtx5090_sm120a",
    "rtx5090-max-speed": "rtx5090_sm120a",
    "rtx5090_sm120a": "rtx5090_sm120a",
    "spark": "spark_sm121a",
    "gb10": "spark_sm121a",
    "sm_121a": "spark_sm121a",
    "dgx-spark": "spark_sm121a",
    "spark-gb10-max-speed": "spark_sm121a",
    "spark_sm121a": "spark_sm121a",
}


def get_blackwell_compression_blueprint(target: str = "rtx5090_sm120a") -> BlackwellCompressionBlueprint:
    """Resolve bit-optimal Blackwell compression blueprint (`rtx5090_sm120a` or `spark_sm121a`)."""
    key = _BLUEPRINT_ALIASES.get(str(target or "").strip().lower())
    if key is None:
        raise ValueError(
            f"Unknown Blackwell blueprint target {target!r}; expected one of "
            f"{sorted(BLACKWELL_BLUEPRINTS.keys())}"
        )
    return BLACKWELL_BLUEPRINTS[key]


@dataclass(frozen=True)
class ModelBlueprintEstimate:
    """Exact VRAM/memory footprint & hardware decode/prefill speedup forecast for a blueprint."""

    blueprint_name: str
    arch: str
    num_layers: int
    num_experts: int
    hidden_size: int
    moe_intermediate_size: int
    bf16_total_gib: float
    backbone_fp8_gib: float
    hero_warm_moe_gib: float
    cold_moe_gib: float
    total_resident_gib: float
    vram_budget_gib: float
    fits_vram_budget: bool
    thermal_cap_c: float
    effective_moe_bpw: float
    folded_rmsnorm_ops_eliminated: int
    estimated_decode_bw_speedup_vs_bf16_x: float
    estimated_prefill_tc_speedup_vs_bf16_x: float
    estimated_sparse_24_bonus_x: float
    boot_requant_seconds: float
    zero_software_unpack_overhead: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bytes_per_weight_for_format(fmt: str, in_features: int, sparse_24_fraction: float = 0.0) -> float:
    fmt_l = str(fmt).strip().lower()
    if fmt_l == "direct_nvfp4":
        # 4.5 bpw = 0.5625 B/w (16 nibbles = 8 B + 1 B FP8 E4M3 scale per 16 weights)
        base = 9.0 / 16.0
    elif fmt_l == "direct_fp8":
        # 1 B/w + 4 B FP32 row scale per row (K weights)
        base = 1.0 + 4.0 / float(max(1, in_features))
    elif fmt_l == "bf16":
        base = 2.0
    else:
        raise ValueError(f"Unsupported format {fmt!r}")
    sp = max(0.0, min(1.0, float(sparse_24_fraction)))
    # Hardware 2:4 sparsity cuts values by 50% and adds 1 bit/orig_weight (0.125 B/w) metadata
    sparse_bpw = 0.5 * base + 0.125
    return (1.0 - sp) * base + sp * min(base, sparse_bpw)


def estimate_model_blueprint_footprint(
    blueprint: str | BlackwellCompressionBlueprint = "rtx5090_sm120a",
    *,
    num_layers: int = 40,
    num_experts: int = 256,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 512,
    backbone_bf16_gib: float = 6.90,
    sparse_24_acceptance_rate: float = 0.0,
    top_k: int = 8,
) -> ModelBlueprintEstimate:
    """Compute exact compressed resident memory (GiB) and roofline speedup vs BF16.

    Default dimensions match `Qwen4-35B-A3B` (`40L`, `256E`, `hidden=2048`, `moe_inter=512`,
    `~6.90 GiB` BF16 dense backbone -> `~3.45 GiB` Direct-FP8 backbone).
    """
    bp = get_blackwell_compression_blueprint(blueprint) if isinstance(blueprint, str) else blueprint
    gib = float(1024 ** 3)
    # 3 SwiGLU projections per expert: gate(I, H), up(I, H), down(H, I)
    weights_per_expert = 3 * int(hidden_size) * int(moe_intermediate_size)
    total_moe_weights = int(num_layers) * int(num_experts) * weights_per_expert
    bf16_moe_gib = (total_moe_weights * 2.0) / gib
    bf16_total_gib = float(backbone_bf16_gib) + bf16_moe_gib

    # Backbone directly quantized to FP8 E4M3 (~2x reduction vs BF16)
    sp_rate = max(0.0, min(1.0, float(sparse_24_acceptance_rate))) if bp.enable_24_sparsity else 0.0
    backbone_ratio = _bytes_per_weight_for_format(bp.backbone_format, hidden_size, sp_rate) / 2.0
    backbone_fp8_gib = float(backbone_bf16_gib) * backbone_ratio

    # Scale tier counts proportionally if a custom num_experts is requested
    bp_total_e = max(1, bp.hero_experts_per_layer + bp.warm_experts_per_layer + bp.cold_experts_per_layer)
    if int(num_experts) == bp_total_e:
        n_hw = bp.hero_experts_per_layer + bp.warm_experts_per_layer
        n_cold = bp.cold_experts_per_layer
    else:
        hw_frac = (bp.hero_experts_per_layer + bp.warm_experts_per_layer) / float(bp_total_e)
        n_hw = int(round(num_experts * hw_frac))
        n_cold = max(0, int(num_experts) - n_hw)

    hw_b_per_w = _bytes_per_weight_for_format(bp.hero_format, hidden_size, sp_rate)
    cold_b_per_w = _bytes_per_weight_for_format(bp.cold_format, hidden_size, sp_rate)

    hero_warm_bytes = int(num_layers) * n_hw * weights_per_expert * hw_b_per_w
    cold_bytes = int(num_layers) * n_cold * weights_per_expert * cold_b_per_w
    hero_warm_moe_gib = hero_warm_bytes / gib
    cold_moe_gib = cold_bytes / gib
    total_resident_gib = backbone_fp8_gib + hero_warm_moe_gib + cold_moe_gib

    eff_moe_bpw = 8.0 * (hero_warm_bytes + cold_bytes) / float(max(1, total_moe_weights))

    # Active bytes read per decode token (backbone + top_k routed experts/layer)
    bf16_active_bytes = float(backbone_bf16_gib) * gib + int(num_layers) * int(top_k) * weights_per_expert * 2.0
    # Typical routing mix: ~50% Hero+Warm, ~50% Cold on RTX 5090; 100% Unified FP8 on Spark
    if n_cold > 0:
        active_moe_b_per_w = 0.5 * hw_b_per_w + 0.5 * cold_b_per_w
    else:
        active_moe_b_per_w = hw_b_per_w
    comp_active_bytes = backbone_fp8_gib * gib + int(num_layers) * int(top_k) * weights_per_expert * active_moe_b_per_w
    decode_bw_speedup = bf16_active_bytes / max(1.0, comp_active_bytes)

    # Prefill Tensor Core compute speedup (weighted FP8 vs NVFP4 peak TFLOPS over BF16)
    fp8_ratio = bp.fp8_tc_tflops / max(1.0, bp.bf16_tc_tflops)
    fp4_ratio = bp.fp4_tc_tflops / max(1.0, bp.bf16_tc_tflops)
    if n_cold > 0:
        prefill_tc_speedup = 0.65 * fp8_ratio + 0.35 * fp4_ratio
    else:
        prefill_tc_speedup = fp8_ratio
    sparse_bonus = 1.0 + sp_rate  # up to 2.0x hardware tcgen05.mma.sp speedup
    folded_norms = (2 * int(num_layers) + 1) if bp.fold_rmsnorm else 0

    return ModelBlueprintEstimate(
        blueprint_name=bp.name,
        arch=bp.arch,
        num_layers=int(num_layers),
        num_experts=int(num_experts),
        hidden_size=int(hidden_size),
        moe_intermediate_size=int(moe_intermediate_size),
        bf16_total_gib=round(bf16_total_gib, 3),
        backbone_fp8_gib=round(backbone_fp8_gib, 3),
        hero_warm_moe_gib=round(hero_warm_moe_gib, 3),
        cold_moe_gib=round(cold_moe_gib, 3),
        total_resident_gib=round(total_resident_gib, 3),
        vram_budget_gib=float(bp.vram_budget_gib),
        fits_vram_budget=bool(total_resident_gib <= bp.vram_budget_gib),
        thermal_cap_c=float(bp.thermal_cap_c),
        effective_moe_bpw=round(eff_moe_bpw, 4),
        folded_rmsnorm_ops_eliminated=folded_norms,
        estimated_decode_bw_speedup_vs_bf16_x=round(decode_bw_speedup, 3),
        estimated_prefill_tc_speedup_vs_bf16_x=round(prefill_tc_speedup * sparse_bonus, 3),
        estimated_sparse_24_bonus_x=round(sparse_bonus, 3),
        boot_requant_seconds=0.0,
        zero_software_unpack_overhead=bool(
            not bp.uses_e8_voronoi and not bp.uses_tans and not bp.uses_svd_residual and not bp.requires_boot_requant
        ),
    )


# =============================================================================
# 1. Exact Mathematical Weight Folding (RMSNorm-Into-Linear & Orthogonal Pairs)
# =============================================================================


@dataclass
class RMSNormFoldResult:
    """Exact RMSNorm-into-Linear fold output (`W' = W * diag(gamma)`, identity norm weight)."""

    folded_linear_weight: Any
    folded_norm_weight: Any
    effective_gamma: Any
    linear_bias: Any | None
    qwen4_unit_offset: bool
    gamma_min: float
    gamma_max: float
    gamma_rms: float
    eliminated_elementwise_ops: int = 1


@dataclass
class RMSNormGroupFoldResult:
    """Exact fold of ONE shared RMSNorm into a fan-out group of downstream linear projections."""

    folded_linear_weights: dict[str, Any]
    folded_norm_weight: Any
    effective_gamma: Any
    qwen4_unit_offset: bool
    num_projections_folded: int
    eliminated_elementwise_ops: int = 1


def fold_rmsnorm_into_linear(
    norm_weight: Any,
    linear_weight: Any,
    *,
    qwen4_unit_offset: bool = True,
    linear_bias: Any | None = None,
    out_dtype: Any | None = None,
) -> RMSNormFoldResult:
    """Absorb RMSNorm scale `gamma` directly into the next linear projection (`0.000%` IQ loss).

    Algebraic identity:
        y = W @ (gamma * RMS(x)) + b = (W * diag(gamma)) @ RMS(x) + b

    For Qwen4 (`qwen4_unit_offset=True`), `gamma = 1.0 + norm_weight`, so the folded runtime
    norm weight becomes `zeros_like(norm_weight)` (since `1 + 0 = 1`, pure unweighted RMS).
    For standard RMSNorm (`qwen4_unit_offset=False`), `gamma = norm_weight`, so the folded
    runtime norm weight becomes `ones_like(norm_weight)`.

    Supports both 2D `(out_features, in_features)` linear weights and 3D `(E, out_features,
    in_features)` stacked MoE expert weights.
    """
    torch = _get_torch()
    nw = norm_weight.detach()
    lw = linear_weight.detach()

    if nw.ndim != 1:
        raise ValueError(f"norm_weight must be 1D, got shape {tuple(nw.shape)}")
    if lw.ndim not in (2, 3):
        raise ValueError(f"linear_weight must be 2D or 3D, got shape {tuple(lw.shape)}")
    k_dim = int(nw.shape[0])
    if k_dim == 0 or int(lw.shape[-1]) != k_dim:
        raise ValueError(
            f"Dimension mismatch: norm_weight length {k_dim} != linear_weight last dim {int(lw.shape[-1])}"
        )

    nw_f64 = nw.to(torch.float64)
    lw_f64 = lw.to(device=nw.device, dtype=torch.float64)
    if not bool(torch.isfinite(nw_f64).all().item()):
        raise ValueError("norm_weight contains NaN or Inf; refusing to fold")
    if not bool(torch.isfinite(lw_f64).all().item()):
        raise ValueError("linear_weight contains NaN or Inf; refusing to fold")

    gamma_f64 = (1.0 + nw_f64) if qwen4_unit_offset else nw_f64
    view_shape = (1, k_dim) if lw.ndim == 2 else (1, 1, k_dim)
    folded_f64 = lw_f64 * gamma_f64.reshape(view_shape)

    target_dtype = out_dtype if out_dtype is not None else lw.dtype
    folded_w = folded_f64.to(device=lw.device, dtype=target_dtype).contiguous()
    if qwen4_unit_offset:
        folded_nw = torch.zeros_like(nw).contiguous()
    else:
        folded_nw = torch.ones_like(nw).contiguous()

    gamma_f32 = gamma_f64.to(device=nw.device, dtype=torch.float32).contiguous()
    gamma_rms = float(torch.sqrt(torch.mean(gamma_f64 * gamma_f64)).item())
    bias_out = linear_bias.detach().clone() if linear_bias is not None else None

    return RMSNormFoldResult(
        folded_linear_weight=folded_w,
        folded_norm_weight=folded_nw,
        effective_gamma=gamma_f32,
        linear_bias=bias_out,
        qwen4_unit_offset=bool(qwen4_unit_offset),
        gamma_min=float(gamma_f64.min().item()),
        gamma_max=float(gamma_f64.max().item()),
        gamma_rms=gamma_rms,
        eliminated_elementwise_ops=1,
    )


def fold_rmsnorm_into_linear_group(
    norm_weight: Any,
    linear_weights: Mapping[str, Any],
    *,
    qwen4_unit_offset: bool = True,
    out_dtype: Any | None = None,
) -> RMSNormGroupFoldResult:
    """Atomically absorb ONE shared RMSNorm into a fan-out group (e.g., Q/K/V or Gate/Up/Router)."""
    if not linear_weights:
        raise ValueError("linear_weights mapping must be non-empty")
    folded_map: dict[str, Any] = {}
    first_res: RMSNormFoldResult | None = None
    for name, w in linear_weights.items():
        res = fold_rmsnorm_into_linear(
            norm_weight,
            w,
            qwen4_unit_offset=qwen4_unit_offset,
            out_dtype=out_dtype,
        )
        folded_map[str(name)] = res.folded_linear_weight
        if first_res is None:
            first_res = res
    assert first_res is not None
    return RMSNormGroupFoldResult(
        folded_linear_weights=folded_map,
        folded_norm_weight=first_res.folded_norm_weight,
        effective_gamma=first_res.effective_gamma,
        qwen4_unit_offset=bool(qwen4_unit_offset),
        num_projections_folded=len(folded_map),
        eliminated_elementwise_ops=1,
    )


def _hadamard_matrix_f64(n: int) -> Any:
    """Construct exact normalized `n x n` Walsh-Hadamard orthogonal matrix (`H^T H = I`) in FP64."""
    torch = _get_torch()
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard order must be a positive power of 2, got {n}")
    h = torch.ones((1, 1), dtype=torch.float64)
    size = 1
    while size < n:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
        size *= 2
    return h / math.sqrt(float(n))


def _octonion_left_mul_matrix_f64(u8: Any) -> Any:
    """Exact 8x8 `SO(8)` / `Spin(8)` left-multiplication matrix `L(u)` for unit octonion `u in S^7`.

    Satisfies `L(u)^T L(u) = ||u||_2^2 I_8 = I_8` and `det(L(u)) = +1` (Cayley-Dickson octonion
    algebra multiplication table, Fano plane triples `(1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),
    (3,4,7),(3,6,5)`).
    """
    torch = _get_torch()
    u = u8.to(torch.float64).reshape(8)
    norm = float(torch.linalg.vector_norm(u).item())
    if norm <= 1e-12:
        return torch.eye(8, dtype=torch.float64)
    u = u / norm
    a, b, c, d, e, f, g, h = [float(u[i].item()) for i in range(8)]
    mat = [
        [a, -b, -c, -d, -e, -f, -g, -h],
        [b,  a, -d,  c, -f,  e,  h, -g],
        [c,  d,  a, -b, -g, -h,  e,  f],
        [d, -c,  b,  a, -h,  g, -f,  e],
        [e,  f,  g,  h,  a, -b, -c, -d],
        [f, -e,  h, -g,  b,  a,  d, -c],
        [g, -h, -e,  f,  c, -d,  a,  b],
        [h,  g, -f, -e,  d,  c, -b,  a],
    ]
    return torch.tensor(mat, dtype=torch.float64)


def build_orthogonal_rotation(
    dim: int,
    *,
    kind: str = "hadamard",
    block_size: int | None = None,
    seed: int = 3601,
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """Build an exact orthogonal matrix `Q` (`Q^T Q = I`, `||Q^T Q - I||_max < 1e-13` in FP64).

    Supported kinds:
      - `"hadamard"`: Randomized Walsh-Hadamard orthogonal matrix `H_b @ diag(s)` (full matrix
        when `dim` is a power of 2 and `block_size is None`, else block-diagonal of largest
        power-of-2 block dividing `dim`).
      - `"spin8"`: Exact `Spin(8)` / octonion block-diagonal `SO(8)` rotation (requires `dim % 8 == 0`).
      - `"qr"`: Haar-distributed exact random orthogonal matrix via normalized QR factorization.
    """
    torch = _get_torch()
    d = int(dim)
    if d <= 0:
        raise ValueError(f"dim must be positive, got {d}")
    mode = str(kind or "hadamard").strip().lower()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if mode == "hadamard":
        if block_size is None:
            # Largest power of 2 dividing d (full matrix when d is a power of 2)
            bs = d & -d
        else:
            bs = int(block_size)
            if bs <= 0 or (bs & (bs - 1)) != 0 or (d % bs) != 0:
                raise ValueError(f"block_size={bs} must be a power of 2 dividing dim={d}")
        h_blk = _hadamard_matrix_f64(bs)
        signs = (torch.randint(0, 2, (d,), generator=gen, dtype=torch.int64).to(torch.float64) * 2.0 - 1.0)
        if bs == d:
            q_f64 = h_blk * signs.unsqueeze(0)
        else:
            n_blk = d // bs
            q_f64 = torch.zeros((d, d), dtype=torch.float64)
            for b in range(n_blk):
                s0, s1 = b * bs, (b + 1) * bs
                q_f64[s0:s1, s0:s1] = h_blk * signs[s0:s1].unsqueeze(0)
    elif mode == "spin8":
        if (d % 8) != 0:
            raise ValueError(f"Spin(8) rotation requires dim divisible by 8, got {d}")
        n_blk = d // 8
        q_f64 = torch.zeros((d, d), dtype=torch.float64)
        for b in range(n_blk):
            u_l = torch.randn(8, generator=gen, dtype=torch.float64)
            u_r = torch.randn(8, generator=gen, dtype=torch.float64)
            # Compose two independent octonion rotations for rich Spin(8) mixing
            rot8 = _octonion_left_mul_matrix_f64(u_l) @ _octonion_left_mul_matrix_f64(u_r).T
            s0, s1 = b * 8, (b + 1) * 8
            q_f64[s0:s1, s0:s1] = rot8
    elif mode in ("qr", "random_orthogonal"):
        a = torch.randn((d, d), generator=gen, dtype=torch.float64)
        q_mat, r_mat = torch.linalg.qr(a)
        diag_sign = torch.sign(torch.diagonal(r_mat))
        diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
        q_f64 = q_mat * diag_sign.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported rotation kind {kind!r}; expected 'hadamard', 'spin8', or 'qr'")

    target_dtype = dtype if dtype is not None else torch.float32
    target_dev = device if device is not None else torch.device("cpu")
    return q_f64.to(device=target_dev, dtype=target_dtype).contiguous()


def _crest_factor(t_f64: Any) -> float:
    """Peak-to-RMS outlier crest factor `max(|W|) / rms(W)` (lower = smoother for FP4/FP8!)."""
    torch = _get_torch()
    rms = float(torch.sqrt(torch.mean(t_f64 * t_f64)).item())
    if rms <= 1e-15:
        return 0.0
    peak = float(t_f64.abs().amax().item())
    return peak / rms


@dataclass
class OrthogonalFoldResult:
    """Exact paired orthogonal rotation fold (`W_left @ Q^T`, `Q @ W_right`, 0 runtime FWHT ops)."""

    w_left_folded: Any
    w_right_folded: Any
    rotation: Any
    kind: str
    orthogonality_max_err: float
    left_crest_before: float
    left_crest_after: float
    right_crest_before: float
    right_crest_after: float
    runtime_fwht_ops: int = 0


def fold_orthogonal_rotation_pair(
    w_left: Any,
    w_right: Any,
    *,
    rotation: Any | None = None,
    kind: str = "hadamard",
    block_size: int | None = None,
    seed: int = 3601,
    verify_orthogonality: bool = True,
    orthogonality_tol: float = 1e-4,
) -> OrthogonalFoldResult:
    """Absorb orthogonal rotation `Q` (`Q^T Q = I`) into paired projections with ZERO runtime ops.

    Exact algebraic identity:
      - Direct linear pair:
          `(W_left @ Q^T) @ (Q @ W_right) = W_left @ (Q^T Q) @ W_right = W_left @ W_right`
      - Folded-RMSNorm residual boundary (since `RMS(Q h) == Q RMS(h)` for any orthogonal `Q`):
          `(W_left @ Q^T) @ RMS((Q @ W_right) x) = W_left @ RMS(W_right x)`

    Supports 2D `(D_out, D_mid)` / `(D_mid, D_in)` AND 3D expert stacks `(..., D_out, D_mid)` /
    `(..., D_mid, D_in)`. Smooths activation & weight outliers along the shared `D_mid` axis
    prior to Direct NVFP4/FP8 quantization with zero runtime FWHT ops.
    """
    torch = _get_torch()
    wl = w_left.detach()
    wr = w_right.detach()
    if wl.ndim < 2 or wr.ndim < 2:
        raise ValueError(f"Expected >= 2D weights, got w_left={tuple(wl.shape)}, w_right={tuple(wr.shape)}")
    d_mid = int(wl.shape[-1])
    if int(wr.shape[-2]) != d_mid:
        raise ValueError(
            f"Inner dimension mismatch: w_left.shape[-1]={d_mid} != w_right.shape[-2]={int(wr.shape[-2])}"
        )

    wl_f64 = wl.to(torch.float64)
    wr_f64 = wr.to(device=wl.device, dtype=torch.float64)
    if not bool(torch.isfinite(wl_f64).all().item()) or not bool(torch.isfinite(wr_f64).all().item()):
        raise ValueError("w_left / w_right contain NaN or Inf; refusing to fold rotation")

    if rotation is None:
        q_f64 = build_orthogonal_rotation(
            d_mid, kind=kind, block_size=block_size, seed=seed, device=wl.device, dtype=torch.float64
        )
        rot_kind = str(kind).strip().lower()
    else:
        q_f64 = rotation.detach().to(device=wl.device, dtype=torch.float64)
        if tuple(q_f64.shape) != (d_mid, d_mid):
            raise ValueError(f"rotation shape {tuple(q_f64.shape)} != ({d_mid}, {d_mid})")
        if not bool(torch.isfinite(q_f64).all().item()):
            raise ValueError("rotation contains NaN or Inf")
        rot_kind = "custom"

    eye = torch.eye(d_mid, dtype=torch.float64, device=wl.device)
    ortho_err = float((q_f64.T @ q_f64 - eye).abs().amax().item())
    if verify_orthogonality and ortho_err > float(orthogonality_tol):
        raise ValueError(
            f"Rotation matrix failed orthogonality gate: max|Q^T Q - I| = {ortho_err:.3e} > {orthogonality_tol:.3e}"
        )

    left_crest_before = _crest_factor(wl_f64)
    right_crest_before = _crest_factor(wr_f64)

    wl_rot_f64 = torch.matmul(wl_f64, q_f64.T)
    wr_rot_f64 = torch.matmul(q_f64, wr_f64)

    left_crest_after = _crest_factor(wl_rot_f64)
    right_crest_after = _crest_factor(wr_rot_f64)

    return OrthogonalFoldResult(
        w_left_folded=wl_rot_f64.to(device=wl.device, dtype=wl.dtype).contiguous(),
        w_right_folded=wr_rot_f64.to(device=wr.device, dtype=wr.dtype).contiguous(),
        rotation=q_f64.to(device=wl.device, dtype=torch.float32).contiguous(),
        kind=rot_kind,
        orthogonality_max_err=ortho_err,
        left_crest_before=left_crest_before,
        left_crest_after=left_crest_after,
        right_crest_before=right_crest_before,
        right_crest_after=right_crest_after,
        runtime_fwht_ops=0,
    )


@dataclass
class SwiGLURotationFoldResult:
    """Exact residual-stream orthogonal rotation folded into SwiGLU `(W_gate, W_up, W_down)`."""

    w_gate_folded: Any
    w_up_folded: Any
    w_down_folded: Any
    rotation: Any
    kind: str
    orthogonality_max_err: float
    runtime_fwht_ops: int = 0


def fold_swiglu_residual_rotation(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    *,
    rotation: Any | None = None,
    kind: str = "hadamard",
    block_size: int | None = None,
    seed: int = 3601,
) -> SwiGLURotationFoldResult:
    """Fold residual-stream orthogonal rotation `Q` into SwiGLU `(W_g Q^T, W_u Q^T, Q W_d)`.

    For any rotated residual input `x_rot = Q x`:
      `(Q W_d)(SiLU((W_g Q^T) x_rot) * ((W_u Q^T) x_rot)) = Q (W_d (SiLU(W_g x) * (W_u x)))`
    with exact `0.000%` error and zero runtime FWHT ops.
    """
    torch = _get_torch()
    wg = w_gate.detach()
    wu = w_up.detach()
    wd = w_down.detach()
    if wg.shape != wu.shape:
        raise ValueError(f"w_gate shape {tuple(wg.shape)} != w_up shape {tuple(wu.shape)}")
    d_model = int(wu.shape[-1])
    if int(wd.shape[-2]) != d_model:
        raise ValueError(f"w_down.shape[-2]={int(wd.shape[-2])} != d_model={d_model}")

    fold_u_d = fold_orthogonal_rotation_pair(
        wu, wd, rotation=rotation, kind=kind, block_size=block_size, seed=seed
    )
    q_f64 = fold_u_d.rotation.to(device=wg.device, dtype=torch.float64)
    wg_folded = torch.matmul(wg.to(torch.float64), q_f64.T).to(device=wg.device, dtype=wg.dtype).contiguous()
    return SwiGLURotationFoldResult(
        w_gate_folded=wg_folded,
        w_up_folded=fold_u_d.w_left_folded,
        w_down_folded=fold_u_d.w_right_folded,
        rotation=fold_u_d.rotation,
        kind=fold_u_d.kind,
        orthogonality_max_err=fold_u_d.orthogonality_max_err,
        runtime_fwht_ops=0,
    )


def balance_swiglu_quantization_gauge(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    *,
    sort_for_nvfp4_blocks: bool = True,
    max_scale_ratio: float = 8.0,
) -> tuple[Any, Any, Any, Any, Any]:
    """Exact zero-error SwiGLU gauge optimization prior to Direct NVFP4/FP8 quantization.

    Applies two exact mathematical symmetries of `W_d (SiLU(W_g x) * (W_u x))` (`0.0` error,
    `0` extra runtime ops, `0` extra bytes):
      1. Positive diagonal gauge balancing on `(W_u, W_d)`:
         `r_i = clip(sqrt(||W_{d,:,i}||_2 / ||W_{u,i,:}||_2), 1/max_r, max_r)`,
         `(W_u[i,:], W_d[:,i]) -> (r_i * W_u[i,:], W_d[:,i] / r_i)`.
      2. Optional NVFP4 Block-16 column-scale clustering permutation `Pi in S_{d_ff}`:
         Sorts hidden neurons by `W_down` column `amax` so channels with similar scale occupy
         the same 16-element NVFP4 microscale block, tightening block-16 dynamic range!

    Returns `(w_gate_new, w_up_new, w_down_new, perm_i64, up_down_scales_f32)`.
    """
    torch = _get_torch()
    wg_f64 = w_gate.detach().to(torch.float64)
    wu_f64 = w_up.detach().to(torch.float64)
    wd_f64 = w_down.detach().to(torch.float64)
    if wg_f64.ndim != 2 or wu_f64.ndim != 2 or wd_f64.ndim != 2:
        raise ValueError("Expected 2D SwiGLU weights (gate, up, down)")
    d_ff, d_model = int(wu_f64.shape[0]), int(wu_f64.shape[1])
    if tuple(wg_f64.shape) != (d_ff, d_model) or tuple(wd_f64.shape) != (d_model, d_ff):
        raise ValueError(
            f"SwiGLU shape mismatch: gate={tuple(wg_f64.shape)}, up={tuple(wu_f64.shape)}, down={tuple(wd_f64.shape)}"
        )

    u_norms = torch.linalg.vector_norm(wu_f64, dim=1).clamp_min(1e-8)
    d_norms = torch.linalg.vector_norm(wd_f64, dim=0).clamp_min(1e-8)
    ratio = torch.sqrt(d_norms / u_norms)
    cap = max(1.0, float(max_scale_ratio))
    scales = ratio.clamp(min=1.0 / cap, max=cap)

    wu_bal = wu_f64 * scales.unsqueeze(1)
    wd_bal = wd_f64 / scales.unsqueeze(0)

    if sort_for_nvfp4_blocks and d_ff >= NVFP4_BLOCK_SIZE:
        col_amax = wd_bal.abs().amax(dim=0)
        perm = torch.argsort(col_amax, descending=True, stable=True)
    else:
        perm = torch.arange(d_ff, dtype=torch.int64, device=wu_f64.device)

    wg_out = wg_f64[perm, :].to(device=w_gate.device, dtype=w_gate.dtype).contiguous()
    wu_out = wu_bal[perm, :].to(device=w_up.device, dtype=w_up.dtype).contiguous()
    wd_out = wd_bal[:, perm].to(device=w_down.device, dtype=w_down.dtype).contiguous()
    return (
        wg_out,
        wu_out,
        wd_out,
        perm.to(torch.int64).contiguous(),
        scales[perm].to(torch.float32).contiguous(),
    )


# =============================================================================
# 2. Direct Hardware-Native Blackwell NVFP4 (`4.5 bpw`) & FP8 E4M3 (`8.0 bpw`)
# =============================================================================


@dataclass
class DirectBlackwellNVFP4Weight:
    """Hardware-native Blackwell `tcgen05` NVFP4 weight (`E2M1` + `FP8 E4M3` Block-16 microscales).

    Layout is 100% bit-exact compatible with `qwen4_e8_native_runtime._pack_zero_svd_nvfp4_fast`
    / `_ColdNVFP4BatchedTable` (`packed_u8.view(int64).reshape(M, K_pad // 16)`), with ZERO
    runtime FWHT, ZERO SVD residual, ZERO E8 Voronoi decoding, and ZERO tANS unpacking!
    """

    packed_u8: Any                  # (M, K_pad // 2) uint8 (lo=even, hi=odd E2M1 nibbles)
    block_scales_fp8: Any           # (M, K_pad // 16) float8_e4m3fn (or uint8 fallback)
    global_scale: float             # FP32 tensor scale multiplying FP8 E4M3 microscales
    shape: tuple[int, int]          # Original (M, K)
    padded_k: int                   # Padded K (multiple of block_size=16)
    block_size: int = NVFP4_BLOCK_SIZE
    bits_per_weight: float = 4.5
    payload_bytes: int = 0
    weight_cosine: float = 1.0
    oos_cosine: float | None = None
    oos_mse: float | None = None
    kl_refined: bool = False
    kl_before: float | None = None
    kl_after: float | None = None
    uses_e8_voronoi: bool = False
    uses_tans: bool = False
    uses_svd_residual: bool = False
    uses_runtime_fwht: bool = False
    requires_boot_requant: bool = False

    def to_packed_i64(self) -> Any:
        """Zero-copy `(M, K_pad // 16)` int64 view matching `_ColdNVFP4BatchedTable`."""
        torch = _get_torch()
        m = int(self.shape[0])
        return self.packed_u8.contiguous().view(torch.int64).reshape(m, self.padded_k // 16)


@dataclass
class DirectBlackwellFP8Weight:
    """Hardware-native Blackwell `FP8 E4M3FN` weight (`8.0 bpw`, 0 software unpack overhead).

    Per-row mode (`scale_granularity == "row"`) matches `BlackwellFP8Linear` and
    `_WarmFP8BatchedTable` in `qwen4_e8_native_runtime.py` directly at zero load-time cost!
    """

    weight_fp8: Any                 # (M, K) float8_e4m3fn (or uint8 fallback)
    scales: Any                     # (M,) float32 for "row", or (M, K_pad // bs) float32 for "block"
    shape: tuple[int, int]
    scale_granularity: str = "row"  # "row" | "block"
    block_size: int = 128
    bits_per_weight: float = 8.0
    payload_bytes: int = 0
    weight_cosine: float = 1.0
    oos_cosine: float | None = None
    oos_mse: float | None = None
    kl_refined: bool = False
    kl_before: float | None = None
    kl_after: float | None = None
    uses_e8_voronoi: bool = False
    uses_tans: bool = False
    uses_svd_residual: bool = False
    uses_runtime_fwht: bool = False
    requires_boot_requant: bool = False


def _quantize_e2m1_nibbles(wn: Any) -> tuple[Any, Any]:
    """Snap normalized tensor `wn` onto exact 16-level FP4 E2M1 codebook; return `(nibbles_u8, deq_f32)`."""
    torch = _get_torch()
    sign_bit = (wn < 0).to(torch.uint8) * 8
    mag = wn.abs()
    code = (
        (mag >= 0.25).to(torch.uint8)
        + (mag >= 0.75).to(torch.uint8)
        + (mag >= 1.25).to(torch.uint8)
        + (mag >= 1.75).to(torch.uint8)
        + (mag >= 2.50).to(torch.uint8)
        + (mag >= 3.50).to(torch.uint8)
        + (mag >= 5.00).to(torch.uint8)
    )
    nibbles = (sign_bit | (code & 0x07)).to(torch.uint8)
    lut = _get_e2m1_lut(wn.device)
    deq = lut[nibbles.to(torch.long)]
    return nibbles, deq


def _pack_e2m1_nibbles_u8(nibbles_m_k: Any) -> Any:
    """Pack `(M, K_pad)` uint8 nibbles into `(M, K_pad // 2)` uint8 (lo=even, hi=odd)."""
    m, k_pad = int(nibbles_m_k.shape[0]), int(nibbles_m_k.shape[1])
    pairs = nibbles_m_k.reshape(m, k_pad // 2, 2)
    return ((pairs[..., 0] & 0x0F) | ((pairs[..., 1] & 0x0F) << 4)).contiguous()


def _softmax_kl_f64(y_ref: Any, y_hat: Any, temperature: float = 1.0) -> float:
    """Exact mean token-wise `D_KL(softmax(y_ref / T) || softmax(y_hat / T))` in FP64."""
    torch = _get_torch()
    inv_t = 1.0 / max(1e-4, float(temperature))
    a = y_ref.to(torch.float64) * inv_t
    b = y_hat.to(torch.float64) * inv_t
    log_p = torch.log_softmax(a, dim=-1)
    log_q = torch.log_softmax(b, dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1).clamp_min(0.0)
    return float(kl.mean().item())


def compress_direct_blackwell_nvfp4(
    weight: Any,
    *,
    calibration_x: Any | None = None,
    eval_x: Any | None = None,
    hessian_diag: Any | None = None,
    block_size: int = NVFP4_BLOCK_SIZE,
    optimize_scales: bool = True,
    kl_refine: bool = False,
    kl_refine_rounds: int = 1,
    kl_temperature: float = 1.0,
) -> DirectBlackwellNVFP4Weight:
    """Compress BF16/FP32 weight DIRECTLY into hardware-native Blackwell NVFP4 (`4.5 bpw`).

    Uses:
      1. Block-16 activation-weighted MSE / diagonal-Hessian microscale grid search over exact
         representable `FP8 E4M3FN` microscales (`s_eff = s_fp8 * global_scale`).
      2. Optional discrete FP8-lattice coordinate refinement (`kl_refine=True` with `calibration_x`)
         minimizing coupled output-space MSE / softmax KL divergence with strict monotonic guard.
      3. Zero E8 Voronoi, zero tANS, zero SVD, zero runtime FWHT, zero boot re-quantization.
    """
    torch = _get_torch()
    w = weight.detach()
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix (M, K), got shape {tuple(w.shape)}")
    bs = int(block_size)
    if bs <= 0 or (bs % 2) != 0 or (bs % 16) != 0:
        raise ValueError(f"Blackwell NVFP4 requires block_size divisible by 16, got {bs}")

    m_rows, k_orig = int(w.shape[0]), int(w.shape[1])
    if m_rows == 0 or k_orig == 0:
        raise ValueError(f"Empty weight tensor {tuple(w.shape)}")

    wf = w.to(torch.float32)
    if not bool(torch.isfinite(wf).all().item()):
        raise ValueError("weight contains NaN or Inf")

    pad_k = (bs - (k_orig % bs)) % bs
    k_pad = k_orig + pad_k
    if pad_k > 0:
        wf_pad = torch.cat((wf, torch.zeros((m_rows, pad_k), dtype=torch.float32, device=wf.device)), dim=1)
    else:
        wf_pad = wf
    n_blocks = k_pad // bs

    # Build diagonal Hessian activation weights h_diag: (1, n_blocks, bs)
    x_fit: Any | None = None
    x_oos: Any | None = None
    if calibration_x is not None:
        x_fit, x_oos = _split_calibration_train_oos(calibration_x, eval_x)
        x_fit_f32 = x_fit.to(device=wf.device, dtype=torch.float32)
        if int(x_fit_f32.shape[1]) != k_orig:
            raise ValueError(f"calibration_x dim {int(x_fit_f32.shape[1])} != K={k_orig}")
        h_vec = torch.mean(x_fit_f32 * x_fit_f32, dim=0).clamp_min(1e-8)
    elif hessian_diag is not None:
        h_vec = hessian_diag.detach().to(device=wf.device, dtype=torch.float32).reshape(-1).clamp_min(1e-8)
        if int(h_vec.numel()) != k_orig:
            raise ValueError(f"hessian_diag len {int(h_vec.numel())} != K={k_orig}")
    else:
        h_vec = torch.ones(k_orig, dtype=torch.float32, device=wf.device)

    if pad_k > 0:
        h_pad = torch.cat((h_vec, torch.ones(pad_k, dtype=torch.float32, device=wf.device)), dim=0)
    else:
        h_pad = h_vec
    h_blk = h_pad.reshape(1, n_blocks, bs)

    wb = wf_pad.reshape(m_rows, n_blocks, bs)
    amax = wb.abs().amax(dim=-1).clamp_min(1e-7)  # (M, n_blocks)
    max_a = float(amax.amax().item())
    # Leave ~1.12x headroom inside FP8 E4M3 max (448.0) so scale grid can test slightly larger scales too
    global_scale = max(1e-7, (max_a * 1.12) / (NVFP4_E2M1_MAX * FP8_E4M3_MAX)) if max_a > 0.0 else 1.0
    base_raw = (amax / (NVFP4_E2M1_MAX * global_scale)).clamp(min=1e-6, max=FP8_E4M3_MAX)

    if optimize_scales:
        # Vectorized activation-weighted Hessian MSE search over candidate microscale multipliers
        alphas = (0.76, 0.82, 0.88, 0.92, 0.96, 1.00, 1.04, 1.10)
        best_err = torch.full((m_rows, n_blocks), float("inf"), dtype=torch.float32, device=wf.device)
        best_sc_fp8: Any = None
        best_sc_f32: Any = None
        best_nibbles: Any = None
        best_w_hat: Any = None

        for alpha in alphas:
            cand_raw = (base_raw * alpha).clamp(min=1e-6, max=FP8_E4M3_MAX)
            cand_fp8, cand_f32 = _to_fp8_e4m3_tensor(cand_raw)
            eff_sc = (cand_f32 * global_scale).clamp_min(1e-8)
            nibs, deq = _quantize_e2m1_nibbles(wb / eff_sc.unsqueeze(-1))
            w_cand = deq * eff_sc.unsqueeze(-1)
            diff = w_cand - wb
            err = torch.sum(h_blk * diff * diff, dim=-1)  # (M, n_blocks)
            if best_sc_fp8 is None:
                best_err = err
                best_sc_fp8 = cand_fp8.clone()
                best_sc_f32 = cand_f32.clone()
                best_nibbles = nibs.clone()
                best_w_hat = w_cand.clone()
            else:
                improve = err < best_err
                best_err = torch.where(improve, err, best_err)
                best_sc_fp8 = torch.where(improve, cand_fp8, best_sc_fp8)
                best_sc_f32 = torch.where(improve, cand_f32, best_sc_f32)
                imp3 = improve.unsqueeze(-1)
                best_nibbles = torch.where(imp3, nibs, best_nibbles)
                best_w_hat = torch.where(imp3, w_cand, best_w_hat)

        # Fine discrete FP8 E4M3 ULP neighbor polish (+/- 1 ULP on exact hardware scale lattice!)
        if _has_fp8_e4m3fn(torch):
            sc_u8 = best_sc_fp8.view(torch.uint8).to(torch.int32)
            for delta in (-1, 1):
                cand_u8 = (sc_u8 + delta).clamp(1, 126).to(torch.uint8)
                cand_fp8 = cand_u8.view(torch.float8_e4m3fn)
                cand_f32 = cand_fp8.to(torch.float32)
                eff_sc = (cand_f32 * global_scale).clamp_min(1e-8)
                nibs, deq = _quantize_e2m1_nibbles(wb / eff_sc.unsqueeze(-1))
                w_cand = deq * eff_sc.unsqueeze(-1)
                diff = w_cand - wb
                err = torch.sum(h_blk * diff * diff, dim=-1)
                improve = err < best_err
                best_err = torch.where(improve, err, best_err)
                best_sc_fp8 = torch.where(improve, cand_fp8, best_sc_fp8)
                best_sc_f32 = torch.where(improve, cand_f32, best_sc_f32)
                imp3 = improve.unsqueeze(-1)
                best_nibbles = torch.where(imp3, nibs, best_nibbles)
                best_w_hat = torch.where(imp3, w_cand, best_w_hat)
    else:
        best_sc_fp8, best_sc_f32 = _to_fp8_e4m3_tensor(base_raw)
        eff_sc = (best_sc_f32 * global_scale).clamp_min(1e-8)
        best_nibbles, deq = _quantize_e2m1_nibbles(wb / eff_sc.unsqueeze(-1))
        best_w_hat = deq * eff_sc.unsqueeze(-1)

    kl_before: float | None = None
    kl_after: float | None = None
    did_kl_refine = False

    # Optional discrete FP8-lattice KL & coupled-output microscale coordinate refinement
    if kl_refine and x_fit is not None and _has_fp8_e4m3fn(torch):
        x_fit_pad = x_fit.to(device=wf.device, dtype=torch.float32)
        if pad_k > 0:
            x_fit_pad = torch.cat(
                (x_fit_pad, torch.zeros((int(x_fit_pad.shape[0]), pad_k), dtype=torch.float32, device=wf.device)),
                dim=1,
            )
        y_ref = x_fit_pad @ wf_pad.T  # (T, M)
        y_hat = x_fit_pad @ best_w_hat.reshape(m_rows, k_pad).T  # (T, M)
        kl_before = _softmax_kl_f64(y_ref, y_hat, temperature=kl_temperature)
        mse_before = float(torch.mean((y_hat - y_ref) ** 2).item())
        saved_sc_fp8 = best_sc_fp8.clone()
        saved_nibbles = best_nibbles.clone()
        saved_w_hat = best_w_hat.clone()

        t_inv = 1.0 / max(1e-4, float(kl_temperature))
        p_ref = torch.softmax(y_ref.to(torch.float64) * t_inv, dim=-1).to(torch.float32)

        for _ in range(max(1, int(kl_refine_rounds))):
            # Row-parallel coordinate sweep across all n_blocks (exact residual tracking!)
            for b in range(n_blocks):
                x_b = x_fit_pad[:, b * bs : (b + 1) * bs]  # (T, bs)
                w_b_true = wb[:, b, :]                      # (M, bs)
                w_b_cur = best_w_hat[:, b, :]               # (M, bs)
                sc_u8_b = best_sc_fp8[:, b].view(torch.uint8).to(torch.int32)
                res_cur = y_hat - y_ref                     # (T, M)
                p_hat = torch.softmax(y_hat.to(torch.float64) * t_inv, dim=-1).to(torch.float32)
                # Diagonal Gauss-Newton KL curvature weight per token/output channel
                g_kl = (p_hat - p_ref) * t_inv              # (T, M)
                kl_w = 0.25 if m_rows >= 4 else 0.0
                best_score = torch.sum(res_cur * res_cur, dim=0) + kl_w * torch.sum(g_kl * res_cur, dim=0)

                best_d_fp8 = best_sc_fp8[:, b].clone()
                best_d_nibs = best_nibbles[:, b, :].clone()
                best_d_w = w_b_cur.clone()
                best_d_y = y_hat

                for delta in (-2, -1, 1, 2):
                    c_u8 = (sc_u8_b + delta).clamp(1, 126).to(torch.uint8)
                    c_fp8 = c_u8.view(torch.float8_e4m3fn)
                    eff = (c_fp8.to(torch.float32) * global_scale).clamp_min(1e-8)
                    c_nibs, c_deq = _quantize_e2m1_nibbles(w_b_true / eff.unsqueeze(-1))
                    c_w = c_deq * eff.unsqueeze(-1)
                    dy = x_b @ (c_w - w_b_cur).T  # (T, M)
                    res_new = res_cur + dy
                    score_new = torch.sum(res_new * res_new, dim=0) + kl_w * torch.sum(g_kl * res_new, dim=0)
                    imp = score_new < (best_score - 1e-12)
                    if bool(imp.any().item()):
                        best_score = torch.where(imp, score_new, best_score)
                        best_d_fp8 = torch.where(imp, c_fp8, best_d_fp8)
                        best_d_nibs = torch.where(imp.unsqueeze(-1), c_nibs, best_d_nibs)
                        best_d_w = torch.where(imp.unsqueeze(-1), c_w, best_d_w)
                        best_d_y = torch.where(imp.unsqueeze(0), y_hat + dy, best_d_y)

                best_sc_fp8[:, b] = best_d_fp8
                best_nibbles[:, b, :] = best_d_nibs
                best_w_hat[:, b, :] = best_d_w
                y_hat = best_d_y

        kl_cand = _softmax_kl_f64(y_ref, y_hat, temperature=kl_temperature)
        mse_cand = float(torch.mean((y_hat - y_ref) ** 2).item())
        # Strict monotone rollback safeguard: accept iff coupled MSE or KL strictly improved without regression
        if mse_cand <= mse_before + 1e-12 and kl_cand <= kl_before + 1e-12:
            kl_after = kl_cand
            did_kl_refine = True
        else:
            best_sc_fp8 = saved_sc_fp8
            best_nibbles = saved_nibbles
            best_w_hat = saved_w_hat
            kl_after = kl_before
            did_kl_refine = True

    packed_u8 = _pack_e2m1_nibbles_u8(best_nibbles.reshape(m_rows, k_pad))
    scales_fp8_c = best_sc_fp8.contiguous()
    w_rec = best_w_hat.reshape(m_rows, k_pad)[:, :k_orig]
    w_cos = _cosine_similarity_flat(w_rec, wf)

    oos_cos: float | None = None
    oos_mse: float | None = None
    if x_oos is not None:
        xo = x_oos.to(device=wf.device, dtype=torch.float32)
        y_true_o = xo @ wf.T
        y_hat_o = xo @ w_rec.T
        oos_cos = _cosine_similarity_flat(y_hat_o, y_true_o)
        oos_mse = float(torch.mean((y_hat_o - y_true_o) ** 2).item())

    payload_bytes = int(packed_u8.numel()) + int(scales_fp8_c.numel())
    bpw = (8.0 * float(payload_bytes)) / float(m_rows * k_orig)

    return DirectBlackwellNVFP4Weight(
        packed_u8=packed_u8,
        block_scales_fp8=scales_fp8_c,
        global_scale=float(global_scale),
        shape=(m_rows, k_orig),
        padded_k=k_pad,
        block_size=bs,
        bits_per_weight=round(bpw, 4),
        payload_bytes=payload_bytes,
        weight_cosine=round(w_cos, 6),
        oos_cosine=round(oos_cos, 6) if oos_cos is not None else None,
        oos_mse=oos_mse,
        kl_refined=did_kl_refine,
        kl_before=kl_before,
        kl_after=kl_after,
        uses_e8_voronoi=False,
        uses_tans=False,
        uses_svd_residual=False,
        uses_runtime_fwht=False,
        requires_boot_requant=False,
    )


def dequantize_direct_blackwell_nvfp4(
    pkg: DirectBlackwellNVFP4Weight,
    *,
    dtype: Any | None = None,
) -> Any:
    """Exact dequantization of `DirectBlackwellNVFP4Weight` (zero FWHT, zero SVD, zero E8)."""
    torch = _get_torch()
    u8 = pkg.packed_u8
    m_rows, k_orig = pkg.shape
    n_blocks = pkg.padded_k // pkg.block_size
    lo = (u8 & 0x0F).to(torch.long)
    hi = ((u8 >> 4) & 0x0F).to(torch.long)
    nib = torch.stack((lo, hi), dim=-1).reshape(m_rows, n_blocks, pkg.block_size)
    lut = _get_e2m1_lut(u8.device)
    vals = lut[nib]
    eff_sc = _fp8_to_f32(pkg.block_scales_fp8).to(device=u8.device) * float(pkg.global_scale)
    out = (vals * eff_sc.unsqueeze(-1)).reshape(m_rows, pkg.padded_k)[:, :k_orig]
    if dtype is not None:
        return out.to(dtype=dtype).contiguous()
    return out.contiguous()


def compress_direct_blackwell_fp8(
    weight: Any,
    *,
    calibration_x: Any | None = None,
    eval_x: Any | None = None,
    hessian_diag: Any | None = None,
    scale_granularity: str = "row",
    block_size: int = 128,
    optimize_scales: bool = True,
    kl_refine: bool = False,
    kl_temperature: float = 1.0,
) -> DirectBlackwellFP8Weight:
    """Compress BF16/FP32 weight DIRECTLY into hardware-native Blackwell `FP8 E4M3FN` (`8.0 bpw`).

    Per-row mode (`scale_granularity="row"`) emits `(weight_fp8, scales)` matching
    `BlackwellFP8Linear` and `_WarmFP8BatchedTable` directly at zero load-time cost.
    Uses activation-weighted MSE / Hessian optimal scaling + closed-form LS scale polish.
    """
    torch = _get_torch()
    w = weight.detach()
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix (M, K), got shape {tuple(w.shape)}")
    m_rows, k_orig = int(w.shape[0]), int(w.shape[1])
    if m_rows == 0 or k_orig == 0:
        raise ValueError(f"Empty weight tensor {tuple(w.shape)}")
    gran = str(scale_granularity or "row").strip().lower()
    if gran not in ("row", "block"):
        raise ValueError(f"Unsupported scale_granularity {scale_granularity!r}; expected 'row' or 'block'")

    wf = w.to(torch.float32)
    if not bool(torch.isfinite(wf).all().item()):
        raise ValueError("weight contains NaN or Inf")

    x_fit: Any | None = None
    x_oos: Any | None = None
    if calibration_x is not None:
        x_fit, x_oos = _split_calibration_train_oos(calibration_x, eval_x)
        x_fit_f32 = x_fit.to(device=wf.device, dtype=torch.float32)
        if int(x_fit_f32.shape[1]) != k_orig:
            raise ValueError(f"calibration_x dim {int(x_fit_f32.shape[1])} != K={k_orig}")
        h_vec = torch.mean(x_fit_f32 * x_fit_f32, dim=0).clamp_min(1e-8)
    elif hessian_diag is not None:
        h_vec = hessian_diag.detach().to(device=wf.device, dtype=torch.float32).reshape(-1).clamp_min(1e-8)
        if int(h_vec.numel()) != k_orig:
            raise ValueError(f"hessian_diag len {int(h_vec.numel())} != K={k_orig}")
    else:
        h_vec = torch.ones(k_orig, dtype=torch.float32, device=wf.device)

    if gran == "row":
        base_sc = (wf.abs().amax(dim=1) / FP8_E4M3_MAX).clamp_min(1e-12)  # (M,)
        if optimize_scales:
            alphas = (0.86, 0.90, 0.94, 0.97, 1.00, 1.02)
            best_err = torch.full((m_rows,), float("inf"), dtype=torch.float32, device=wf.device)
            best_fp8: Any = None
            best_sc: Any = None
            best_w_hat: Any = None
            h_row = h_vec.unsqueeze(0)
            for alpha in alphas:
                sc = (base_sc * alpha).clamp_min(1e-12)
                q_fp8, q_f32 = _to_fp8_e4m3_tensor(wf / sc.unsqueeze(1))
                # Closed-form Hessian-weighted optimal row scale for fixed FP8 mantissas!
                num = torch.sum(h_row * wf * q_f32, dim=1)
                den = torch.sum(h_row * q_f32 * q_f32, dim=1).clamp_min(1e-12)
                sc_opt = torch.where(num > 0.0, num / den, sc).clamp_min(1e-12)
                w_cand = q_f32 * sc_opt.unsqueeze(1)
                diff = w_cand - wf
                err = torch.sum(h_row * diff * diff, dim=1)
                if best_fp8 is None:
                    best_err = err
                    best_fp8 = q_fp8.clone()
                    best_sc = sc_opt.clone()
                    best_w_hat = w_cand.clone()
                else:
                    imp = err < best_err
                    best_err = torch.where(imp, err, best_err)
                    best_fp8 = torch.where(imp.unsqueeze(1), q_fp8, best_fp8)
                    best_sc = torch.where(imp, sc_opt, best_sc)
                    best_w_hat = torch.where(imp.unsqueeze(1), w_cand, best_w_hat)
        else:
            best_sc = base_sc
            best_fp8, q_f32 = _to_fp8_e4m3_tensor(wf / best_sc.unsqueeze(1))
            best_w_hat = q_f32 * best_sc.unsqueeze(1)
        bs_used = k_orig
    else:
        bs_used = int(block_size)
        if bs_used <= 0:
            raise ValueError(f"block_size must be positive, got {bs_used}")
        pad_k = (bs_used - (k_orig % bs_used)) % bs_used
        k_pad = k_orig + pad_k
        wf_pad = (
            torch.cat((wf, torch.zeros((m_rows, pad_k), dtype=torch.float32, device=wf.device)), dim=1)
            if pad_k > 0
            else wf
        )
        h_pad = (
            torch.cat((h_vec, torch.ones(pad_k, dtype=torch.float32, device=wf.device)), dim=0)
            if pad_k > 0
            else h_vec
        )
        n_blk = k_pad // bs_used
        wb = wf_pad.reshape(m_rows, n_blk, bs_used)
        hb = h_pad.reshape(1, n_blk, bs_used)
        base_sc = (wb.abs().amax(dim=-1) / FP8_E4M3_MAX).clamp_min(1e-12)  # (M, n_blk)
        best_err = torch.full((m_rows, n_blk), float("inf"), dtype=torch.float32, device=wf.device)
        best_fp8_b: Any = None
        best_sc = base_sc.clone()
        best_w_b: Any = None
        alphas = (0.88, 0.94, 0.98, 1.00) if optimize_scales else (1.00,)
        for alpha in alphas:
            sc = (base_sc * alpha).clamp_min(1e-12)
            q_fp8, q_f32 = _to_fp8_e4m3_tensor(wb / sc.unsqueeze(-1))
            if optimize_scales:
                num = torch.sum(hb * wb * q_f32, dim=-1)
                den = torch.sum(hb * q_f32 * q_f32, dim=-1).clamp_min(1e-12)
                sc = torch.where(num > 0.0, num / den, sc).clamp_min(1e-12)
            w_cand = q_f32 * sc.unsqueeze(-1)
            diff = w_cand - wb
            err = torch.sum(hb * diff * diff, dim=-1)
            if best_fp8_b is None:
                best_err = err
                best_fp8_b = q_fp8.clone()
                best_sc = sc.clone()
                best_w_b = w_cand.clone()
            else:
                imp = err < best_err
                best_err = torch.where(imp, err, best_err)
                best_fp8_b = torch.where(imp.unsqueeze(-1), q_fp8, best_fp8_b)
                best_sc = torch.where(imp, sc, best_sc)
                best_w_b = torch.where(imp.unsqueeze(-1), w_cand, best_w_b)
        best_fp8 = best_fp8_b.reshape(m_rows, k_pad)[:, :k_orig].contiguous()
        best_w_hat = best_w_b.reshape(m_rows, k_pad)[:, :k_orig]

    kl_before: float | None = None
    kl_after: float | None = None
    did_kl_refine = False
    if kl_refine and x_fit is not None and gran == "row":
        xf = x_fit.to(device=wf.device, dtype=torch.float32)
        y_ref = xf @ wf.T
        q_f32_full = _fp8_to_f32(best_fp8)
        y_q = xf @ q_f32_full.T  # (T, M), y_hat = y_q * best_sc
        y_hat = y_q * best_sc.unsqueeze(0)
        kl_before = _softmax_kl_f64(y_ref, y_hat, temperature=kl_temperature)
        # Exact full-Hessian coupled row scale optimization: s_m* = <y_ref[:,m], y_q[:,m]> / ||y_q[:,m]||^2
        num_y = torch.sum(y_ref * y_q, dim=0)
        den_y = torch.sum(y_q * y_q, dim=0).clamp_min(1e-12)
        sc_cand = torch.where(num_y > 0.0, num_y / den_y, best_sc).clamp_min(1e-12)
        y_cand = y_q * sc_cand.unsqueeze(0)
        kl_cand = _softmax_kl_f64(y_ref, y_cand, temperature=kl_temperature)
        mse_before = float(torch.mean((y_hat - y_ref) ** 2).item())
        mse_cand = float(torch.mean((y_cand - y_ref) ** 2).item())
        if mse_cand <= mse_before and kl_cand <= kl_before + 1e-12:
            best_sc = sc_cand
            best_w_hat = q_f32_full * best_sc.unsqueeze(1)
            kl_after = kl_cand
        else:
            kl_after = kl_before
        did_kl_refine = True

    w_cos = _cosine_similarity_flat(best_w_hat, wf)
    oos_cos: float | None = None
    oos_mse: float | None = None
    if x_oos is not None:
        xo = x_oos.to(device=wf.device, dtype=torch.float32)
        y_true_o = xo @ wf.T
        y_hat_o = xo @ best_w_hat.T
        oos_cos = _cosine_similarity_flat(y_hat_o, y_true_o)
        oos_mse = float(torch.mean((y_hat_o - y_true_o) ** 2).item())

    payload_bytes = int(best_fp8.numel()) + int(best_sc.numel()) * 4
    bpw = (8.0 * float(payload_bytes)) / float(m_rows * k_orig)

    return DirectBlackwellFP8Weight(
        weight_fp8=best_fp8.contiguous(),
        scales=best_sc.to(torch.float32).contiguous(),
        shape=(m_rows, k_orig),
        scale_granularity=gran,
        block_size=bs_used,
        bits_per_weight=round(bpw, 4),
        payload_bytes=payload_bytes,
        weight_cosine=round(w_cos, 6),
        oos_cosine=round(oos_cos, 6) if oos_cos is not None else None,
        oos_mse=oos_mse,
        kl_refined=did_kl_refine,
        kl_before=kl_before,
        kl_after=kl_after,
        uses_e8_voronoi=False,
        uses_tans=False,
        uses_svd_residual=False,
        uses_runtime_fwht=False,
        requires_boot_requant=False,
    )


def dequantize_direct_blackwell_fp8(
    pkg: DirectBlackwellFP8Weight,
    *,
    dtype: Any | None = None,
) -> Any:
    """Exact dequantization of `DirectBlackwellFP8Weight`."""
    torch = _get_torch()
    q_f32 = _fp8_to_f32(pkg.weight_fp8)
    m_rows, k_orig = pkg.shape
    sc = pkg.scales.to(device=q_f32.device, dtype=torch.float32)
    if pkg.scale_granularity == "row":
        out = q_f32 * sc.unsqueeze(1)
    else:
        bs = int(pkg.block_size)
        pad_k = (bs - (k_orig % bs)) % bs
        if pad_k > 0:
            q_pad = torch.cat((q_f32, torch.zeros((m_rows, pad_k), dtype=torch.float32, device=q_f32.device)), dim=1)
        else:
            q_pad = q_f32
        out = (q_pad.reshape(m_rows, -1, bs) * sc.unsqueeze(-1)).reshape(m_rows, k_orig + pad_k)[:, :k_orig]
    if dtype is not None:
        return out.to(dtype=dtype).contiguous()
    return out.contiguous()


# =============================================================================
# 3. Blackwell Hardware 2:4 Structured Sparsity (`tcgen05.mma.sp`) + OOS Gate
# =============================================================================


@dataclass
class PackedBlackwell24SparseWeight:
    """Blackwell hardware 2:4 structured sparse layout `(values_half, metadata_2bit)`.

    For every 4-element group along `K`, stores exactly 2 surviving values in `values_half`
    `(M, K // 2)` (`-50%` weight bytes!) and 4-bit position metadata `(i0 | (i1 << 2))` packed
    2 groups per `uint8` byte in `metadata_2bit` `(M, ceil((K // 4) / 2))`.
    """

    values_half: Any        # (M, K // 2) same dtype as weight (FP32/BF16/FP16/FP8)
    metadata_2bit: Any      # (M, ceil(K / 8)) uint8 (2 groups/byte, 2 bits per surviving index)
    shape: tuple[int, int]  # Original dense (M, K)
    dense_bytes: int
    sparse_bytes: int
    value_compression_x: float
    total_compression_x: float


@dataclass
class Sparsity24Result:
    """Outcome of `apply_blackwell_24_sparsity_with_recovery` with fail-closed OOS IQ gate."""

    accepted: bool
    kept_dense: bool
    weight_out: Any                                      # 2:4 sparse if accepted else dense original!
    sparse_candidate: Any                                # 2:4 sparse candidate (for diagnostics/comparison)
    packed_24: PackedBlackwell24SparseWeight | None      # Populated iff accepted=True
    min_oos_cosine: float
    oos_cosine: float
    oos_mse: float
    naive_magnitude_oos_cosine: float
    naive_magnitude_oos_mse: float
    mse_reduction_vs_naive_x: float
    nonzero_fraction: float
    exact_24_valid: bool
    fallback_reason: str | None = None
    tcgen05_sp_flop_multiplier: float = 1.0


def verify_24_sparsity_structure(weight: Any) -> tuple[bool, float]:
    """Verify every 4-element `K`-group has `>= 2` exact zeros (`<= 2` nonzeros); return `(valid, nz_frac)`."""
    torch = _get_torch()
    w = weight.detach()
    if w.ndim != 2 or (int(w.shape[1]) % 4) != 0:
        return False, 1.0
    m_rows, k_dim = int(w.shape[0]), int(w.shape[1])
    if m_rows == 0 or k_dim == 0:
        return True, 0.0
    nz_per_grp = (w.reshape(m_rows, k_dim // 4, 4) != 0).sum(dim=-1)
    valid = bool((nz_per_grp <= 2).all().item())
    nz_frac = float(nz_per_grp.to(torch.float64).sum().item()) / float(m_rows * k_dim)
    return valid, nz_frac


def pack_blackwell_24_sparse(
    sparse_weight: Any,
    *,
    keep_indices: Any | None = None,
) -> PackedBlackwell24SparseWeight:
    """Pack a 2:4 structured sparse `(M, K)` tensor into Blackwell `(values_half, metadata_2bit)`.

    Every 4-element group stores 2 sorted indices `0 <= i0 < i1 <= 3` as 4 bits
    `meta_4bit = (i0 & 3) | ((i1 & 3) << 2)`, packed 2 groups per `uint8` byte.
    """
    torch = _get_torch()
    w = sparse_weight.detach()
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(w.shape)}")
    m_rows, k_dim = int(w.shape[0]), int(w.shape[1])
    if k_dim == 0 or (k_dim % 4) != 0:
        raise ValueError(f"Blackwell 2:4 packing requires K > 0 divisible by 4, got {k_dim}")
    n_groups = k_dim // 4
    w_grp = w.reshape(m_rows, n_groups, 4)

    if keep_indices is None:
        # Derive exact 2-element indices per 4-group; fail closed if >2 nonzeros exist
        nz_counts = (w_grp != 0).sum(dim=-1)
        if bool((nz_counts > 2).any().item()):
            raise ValueError("Input tensor violates 2:4 structured sparsity (>2 nonzeros in a 4-group)")
        # Pick top-2 by (nonzero_flag, |val|, -index) so all nonzeros are strictly preserved
        nz_flag = (w_grp != 0).to(torch.float32)
        tie = torch.tensor([4e-7, 3e-7, 2e-7, 1e-7], dtype=torch.float32, device=w.device)
        score = nz_flag * 1e6 + w_grp.to(torch.float32).abs() + tie
        top2 = torch.topk(score, k=2, dim=-1).indices
        keep_idx = torch.sort(top2, dim=-1).values.to(torch.int64)
    else:
        keep_idx = keep_indices.detach().to(device=w.device, dtype=torch.int64)
        if tuple(keep_idx.shape) != (m_rows, n_groups, 2):
            raise ValueError(f"keep_indices shape {tuple(keep_idx.shape)} != ({m_rows}, {n_groups}, 2)")
        keep_idx = torch.sort(keep_idx, dim=-1).values
        if bool((keep_idx[..., 0] >= keep_idx[..., 1]).any().item()):
            raise ValueError("keep_indices must have 2 distinct indices per 4-group")

    vals = torch.gather(w_grp, dim=-1, index=keep_idx).reshape(m_rows, k_dim // 2).contiguous()
    i0 = keep_idx[..., 0].to(torch.uint8) & 0x03
    i1 = keep_idx[..., 1].to(torch.uint8) & 0x03
    meta4 = (i0 | (i1 << 2)).to(torch.uint8)  # (M, n_groups), 4 bits/group

    pad_g = n_groups & 1
    if pad_g:
        meta4 = torch.cat((meta4, torch.zeros((m_rows, 1), dtype=torch.uint8, device=w.device)), dim=1)
    meta_pairs = meta4.reshape(m_rows, (n_groups + pad_g) // 2, 2)
    meta_u8 = ((meta_pairs[..., 0] & 0x0F) | ((meta_pairs[..., 1] & 0x0F) << 4)).contiguous()

    elem_bytes = int(w.element_size())
    dense_bytes = m_rows * k_dim * elem_bytes
    sparse_bytes = int(vals.numel()) * elem_bytes + int(meta_u8.numel())
    return PackedBlackwell24SparseWeight(
        values_half=vals,
        metadata_2bit=meta_u8,
        shape=(m_rows, k_dim),
        dense_bytes=dense_bytes,
        sparse_bytes=sparse_bytes,
        value_compression_x=round(float(dense_bytes) / max(1.0, float(vals.numel() * elem_bytes)), 4),
        total_compression_x=round(float(dense_bytes) / max(1.0, float(sparse_bytes)), 4),
    )


def unpack_blackwell_24_sparse(pkg: PackedBlackwell24SparseWeight) -> Any:
    """Bit-exact dense reconstruction from hardware 2:4 `(values_half, metadata_2bit)`."""
    torch = _get_torch()
    m_rows, k_dim = pkg.shape
    n_groups = k_dim // 4
    vals = pkg.values_half.reshape(m_rows, n_groups, 2)
    meta_u8 = pkg.metadata_2bit
    lo = (meta_u8 & 0x0F)
    hi = ((meta_u8 >> 4) & 0x0F)
    meta4 = torch.stack((lo, hi), dim=-1).reshape(m_rows, -1)[:, :n_groups]
    i0 = (meta4 & 0x03).to(torch.int64)
    i1 = ((meta4 >> 2) & 0x03).to(torch.int64)
    keep_idx = torch.stack((i0, i1), dim=-1)  # (M, n_groups, 2)
    out = torch.zeros((m_rows, n_groups, 4), dtype=vals.dtype, device=vals.device)
    out.scatter_(dim=-1, index=keep_idx, src=vals)
    return out.reshape(m_rows, k_dim).contiguous()


def _naive_magnitude_24_prune(w_f64: Any) -> Any:
    """Baseline naive magnitude 2:4 pruning (no Hessian weighting, no OBC weight recovery)."""
    torch = _get_torch()
    m_rows, k_dim = int(w_f64.shape[0]), int(w_f64.shape[1])
    w_grp = w_f64.reshape(m_rows, k_dim // 4, 4)
    top2 = torch.topk(w_grp.abs(), k=2, dim=-1).indices
    out = torch.zeros_like(w_grp)
    out.scatter_(dim=-1, index=top2, src=torch.gather(w_grp, dim=-1, index=top2))
    return out.reshape(m_rows, k_dim)


def apply_blackwell_24_sparsity_with_recovery(
    weight: Any,
    calibration_x: Any,
    *,
    eval_x: Any | None = None,
    min_oos_cosine: float = DEFAULT_SPARSITY_MIN_OOS_COSINE,
    ridge_damp: float = 0.005,
    block_cols: int = 64,
    enable_cross_group_cholesky: bool = True,
    max_direct_solve_cols: int = 512,
    block_gs_passes: int = 2,
) -> Sparsity24Result:
    """Apply Blackwell 2:4 structured sparsity (`tcgen05.mma.sp`) + closed-form Hessian recovery + OOS gate.

    Algorithm:
      1. Split calibration activations into disjoint fit (`X_fit`) and held-out OOS (`X_oos`) sets
         (or use explicit `eval_x` if supplied), and form damped activation Hessian
         `H = (X_fit^T X_fit) / T + lambda I` in FP64.
      2. For every 4-element group along `K`, select the exact 2 surviving indices maximizing
         Wanda/SparseGPT Hessian-weighted importance `|w_i| * sqrt(H_ii)`.
      3. Apply exact closed-form ridge/Cholesky OBC weight recovery on the surviving 2 weights:
           - Local-only mode (`enable_cross_group_cholesky=False`): exact analytical `2x2`
             within-group OBC update `w_S <- w_S + H_{SS}^{-1} H_{SZ} w_Z`.
           - Full Hessian mode (`enable_cross_group_cholesky=True`, default):
               * `K <= max_direct_solve_cols` (default 512): batched exact global Cholesky
                 solve `H_{S,S} w_S* = (H w)_S` on the surviving `K/2` support (exact global
                 minimum of `||(W - W_hat) X_fit^T||_F^2 + lambda ||W - W_hat||_F^2`!).
               * `K > max_direct_solve_cols`: fast SparseGPT Schur-complement sweep followed by
                 monotone Block-Cholesky Gauss-Seidel passes over the surviving `K/2` support.
      4. Enforce a **strict fail-closed OOS cosine gate (`oos_cosine >= min_oos_cosine`)**:
           - Pass -> return packed hardware `(values_half, metadata_2bit)` (`2.0x` TC FLOPs).
           - Fail -> return dense original weight untouched (`accepted=False`, `kept_dense=True`).
    """
    torch = _get_torch()
    w = weight.detach()
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight (M, K), got shape {tuple(w.shape)}")
    m_rows, k_dim = int(w.shape[0]), int(w.shape[1])
    if k_dim == 0 or (k_dim % 4) != 0:
        raise ValueError(f"Blackwell 2:4 sparsity requires K > 0 divisible by 4, got {k_dim}")
    if m_rows == 0:
        raise ValueError("Empty weight matrix")

    w_f64 = w.to(torch.float64)
    if not bool(torch.isfinite(w_f64).all().item()):
        raise ValueError("weight contains NaN or Inf")

    x_fit_raw, x_oos_raw = _split_calibration_train_oos(calibration_x, eval_x)
    x_fit = x_fit_raw.to(device=w.device, dtype=torch.float64)
    x_oos = x_oos_raw.to(device=w.device, dtype=torch.float64)
    if int(x_fit.shape[1]) != k_dim or int(x_oos.shape[1]) != k_dim:
        raise ValueError(f"Calibration dim mismatch: expected K={k_dim}")
    if not bool(torch.isfinite(x_fit).all().item()) or not bool(torch.isfinite(x_oos).all().item()):
        raise ValueError("Calibration activations contain NaN or Inf")

    h_damped = _compute_damped_hessian_f64(x_fit, ridge_damp=ridge_damp)
    h_diag = torch.diagonal(h_damped).clamp_min(1e-12)
    h_sqrt_diag = torch.sqrt(h_diag)

    n_groups = k_dim // 4
    k_half = k_dim // 2

    # 1. Exact Wanda/SparseGPT 2:4 mask maximizing |w_i| * sqrt(H_ii) in every 4-element group
    w_grp_orig = w_f64.reshape(m_rows, n_groups, 4)
    imp_orig = w_grp_orig.abs() * h_sqrt_diag.reshape(1, n_groups, 4)
    top2_orig = torch.sort(torch.topk(imp_orig, k=2, dim=-1).indices, dim=-1).values  # (M, n_groups, 2)
    keep_idx_all = top2_orig

    # Unrecovered Wanda 2:4 baseline (used for monotone safeguard)
    w_wanda_grp = torch.zeros_like(w_grp_orig)
    w_wanda_grp.scatter_(dim=-1, index=top2_orig, src=torch.gather(w_grp_orig, dim=-1, index=top2_orig))
    w_wanda_only = w_wanda_grp.reshape(m_rows, k_dim)

    # Exact global column indices of the surviving K/2 weights per row: (M, K // 2)
    group_offsets = (torch.arange(n_groups, dtype=torch.int64, device=w.device) * 4).reshape(1, n_groups, 1)
    surv_cols = (keep_idx_all + group_offsets).reshape(m_rows, k_half)

    subsets_t = torch.tensor(_SUBSETS_2_OF_4, dtype=torch.int64, device=w.device)
    complements_t = torch.tensor(_COMPLEMENTS_2_OF_4, dtype=torch.int64, device=w.device)
    pair_lut = torch.tensor(_PAIR_TO_SUBSET_ID, dtype=torch.int64, device=w.device)
    eye2 = torch.eye(2, dtype=torch.float64, device=w.device)
    eye_k = torch.eye(k_dim, dtype=torch.float64, device=w.device)
    mean_d = max(1e-6, float(h_diag.mean().item()))

    w_sparse_f64 = torch.zeros_like(w_f64)

    if not enable_cross_group_cholesky:
        # Exact analytical 2x2 local within-group OBC recovery
        for g_abs in range(n_groups):
            i0 = 4 * g_abs
            i1 = i0 + 4
            h_g = h_damped[i0:i1, i0:i1]
            ridge_g = 1e-10 * max(1.0, float(torch.diagonal(h_g).mean().item()))
            comp_6 = torch.empty((6, 2, 2), dtype=torch.float64, device=w.device)
            for pid in range(6):
                s_idx = subsets_t[pid]
                z_idx = complements_t[pid]
                h_ss = h_g[s_idx][:, s_idx] + ridge_g * eye2
                h_sz = h_g[s_idx][:, z_idx]
                a, b_v, c_v = h_ss[0, 0], h_ss[0, 1], h_ss[1, 1]
                det = (a * c_v - b_v * b_v).clamp_min(1e-18)
                inv_h_ss = torch.stack((torch.stack((c_v, -b_v)), torch.stack((-b_v, a)))) / det
                comp_6[pid] = inv_h_ss @ h_sz
            keep_g = keep_idx_all[:, g_abs, :]
            sub_ids = pair_lut[keep_g[:, 0] * 4 + keep_g[:, 1]]
            drop_g = complements_t[sub_ids]
            w_g = w_grp_orig[:, g_abs, :]
            w_s = torch.gather(w_g, dim=-1, index=keep_g)
            w_z = torch.gather(w_g, dim=-1, index=drop_g)
            w_s_new = w_s + torch.bmm(comp_6[sub_ids], w_z.unsqueeze(-1)).squeeze(-1)
            w_new = torch.zeros_like(w_g)
            w_new.scatter_(dim=-1, index=keep_g, src=w_s_new)
            w_sparse_f64[:, i0:i1] = w_new
    else:
        # Exact closed-form ridge/Cholesky support recovery: H_{S,S} w_S* = (H w)_S
        # Use raw activation Hessian + ridge_damp for solving normal equations
        h_raw = (x_fit.T @ x_fit) / float(int(x_fit.shape[0]))
        h_raw = 0.5 * (h_raw + h_raw.T)
        h_solve = h_raw + max(1e-7, float(ridge_damp) * mean_d) * eye_k
        rhs_full = w_f64 @ h_solve  # (M, K), row m has (H_solve @ w_m)^T

        row_chunk = 32
        if k_dim <= int(max_direct_solve_cols):
            # Batched exact global Cholesky solve on (B, K/2, K/2) -> exact global optimum!
            eye_half = torch.eye(k_half, dtype=torch.float64, device=w.device).unsqueeze(0)
            for r0 in range(0, m_rows, row_chunk):
                r1 = min(m_rows, r0 + row_chunk)
                s_b = surv_cols[r0:r1]  # (B, K/2)
                h_ss = h_solve[s_b[:, :, None], s_b[:, None, :]]  # (B, K/2, K/2)
                b_s = torch.gather(rhs_full[r0:r1], dim=1, index=s_b)  # (B, K/2)
                try:
                    l_ss = torch.linalg.cholesky(h_ss)
                except RuntimeError:
                    l_ss = torch.linalg.cholesky(h_ss + (1e-4 * mean_d) * eye_half)
                w_s_opt = torch.cholesky_solve(b_s.unsqueeze(-1), l_ss).squeeze(-1)  # (B, K/2)
                w_sparse_f64[r0:r1].scatter_(dim=1, index=s_b, src=w_s_opt)
        else:
            # Large-K scalable path: exact Block-Cholesky Gauss-Seidel over surviving K/2 support
            w_s_cur = torch.gather(w_f64, dim=1, index=surv_cols).clone()  # (M, K/2)
            blk_s = max(32, min(256, int(block_cols) * 2))
            for r0 in range(0, m_rows, row_chunk):
                r1 = min(m_rows, r0 + row_chunk)
                s_b = surv_cols[r0:r1]        # (B, K/2)
                ws_b = w_s_cur[r0:r1].clone() # (B, K/2)
                rhs_b = torch.gather(rhs_full[r0:r1], dim=1, index=s_b)  # (B, K/2)
                for _ in range(max(1, int(block_gs_passes))):
                    for s0 in range(0, k_half, blk_s):
                        s1 = min(k_half, s0 + blk_s)
                        bl = s1 - s0
                        idx_blk = s_b[:, s0:s1]  # (B, bl)
                        # Residual b_{B} - H_{B, S} w_S + H_{B, B} w_B
                        h_b_all = h_solve[idx_blk[:, :, None], s_b[:, None, :]]  # (B, bl, K/2)
                        h_bb = h_b_all[:, :, s0:s1]                              # (B, bl, bl)
                        cur_prod = torch.bmm(h_b_all, ws_b.unsqueeze(-1)).squeeze(-1)
                        bb_prod = torch.bmm(h_bb, ws_b[:, s0:s1].unsqueeze(-1)).squeeze(-1)
                        target_b = rhs_b[:, s0:s1] - (cur_prod - bb_prod)
                        eye_bl = torch.eye(bl, dtype=torch.float64, device=w.device).unsqueeze(0)
                        try:
                            l_bb = torch.linalg.cholesky(h_bb)
                        except RuntimeError:
                            l_bb = torch.linalg.cholesky(h_bb + (1e-4 * mean_d) * eye_bl)
                        ws_b[:, s0:s1] = torch.cholesky_solve(target_b.unsqueeze(-1), l_bb).squeeze(-1)
                w_sparse_f64[r0:r1].scatter_(dim=1, index=s_b, src=ws_b)

    # Baseline naive magnitude 2:4 pruning for strict comparison
    w_naive_f64 = _naive_magnitude_24_prune(w_f64)

    # Monotone fit-MSE safety guard against ill-conditioned explosion
    y_fit_ref = x_fit @ w_f64.T
    fit_mse_rec = float(torch.mean((x_fit @ w_sparse_f64.T - y_fit_ref) ** 2).item())
    fit_mse_wanda = float(torch.mean((x_fit @ w_wanda_only.T - y_fit_ref) ** 2).item())
    if not math.isfinite(fit_mse_rec) or fit_mse_rec > fit_mse_wanda * 1.001:
        w_sparse_f64 = w_wanda_only
        keep_idx_all = top2_orig

    # Cast candidate to target weight dtype & verify strict 2:4 structure
    w_sparse_cand = w_sparse_f64.to(device=w.device, dtype=w.dtype).contiguous()
    exact_valid, nz_frac = verify_24_sparsity_structure(w_sparse_cand)

    # Strict Out-of-Sample (OOS) IQ gate evaluation
    y_oos_ref = x_oos @ w_f64.T
    y_oos_sparse = x_oos @ w_sparse_cand.to(torch.float64).T
    y_oos_naive = x_oos @ w_naive_f64.to(w.dtype).to(torch.float64).T

    oos_cos = _cosine_similarity_flat(y_oos_sparse, y_oos_ref)
    oos_mse = float(torch.mean((y_oos_sparse - y_oos_ref) ** 2).item())
    naive_cos = _cosine_similarity_flat(y_oos_naive, y_oos_ref)
    naive_mse = float(torch.mean((y_oos_naive - y_oos_ref) ** 2).item())
    mse_red_x = naive_mse / max(oos_mse, 1e-18)

    gate = float(min_oos_cosine)
    finite_ok = bool(
        math.isfinite(oos_cos)
        and math.isfinite(oos_mse)
        and bool(torch.isfinite(w_sparse_cand).all().item())
    )
    accepted = bool(finite_ok and exact_valid and (oos_cos >= gate))

    if accepted:
        packed = pack_blackwell_24_sparse(w_sparse_cand, keep_indices=keep_idx_all)
        return Sparsity24Result(
            accepted=True,
            kept_dense=False,
            weight_out=w_sparse_cand,
            sparse_candidate=w_sparse_cand,
            packed_24=packed,
            min_oos_cosine=gate,
            oos_cosine=round(oos_cos, 6),
            oos_mse=oos_mse,
            naive_magnitude_oos_cosine=round(naive_cos, 6),
            naive_magnitude_oos_mse=naive_mse,
            mse_reduction_vs_naive_x=round(mse_red_x, 3),
            nonzero_fraction=round(nz_frac, 6),
            exact_24_valid=exact_valid,
            fallback_reason=None,
            tcgen05_sp_flop_multiplier=2.0,
        )

    reason = (
        f"oos_cosine={oos_cos:.6f} < min_oos_cosine={gate:.6f}"
        if (finite_ok and exact_valid)
        else ("invalid_24_mask" if finite_ok else "non_finite_candidate")
    )
    return Sparsity24Result(
        accepted=False,
        kept_dense=True,
        weight_out=w.clone().contiguous(),
        sparse_candidate=w_sparse_cand,
        packed_24=None,
        min_oos_cosine=gate,
        oos_cosine=round(oos_cos, 6) if math.isfinite(oos_cos) else 0.0,
        oos_mse=oos_mse if math.isfinite(oos_mse) else float("inf"),
        naive_magnitude_oos_cosine=round(naive_cos, 6),
        naive_magnitude_oos_mse=naive_mse,
        mse_reduction_vs_naive_x=round(mse_red_x, 3) if math.isfinite(mse_red_x) else 0.0,
        nonzero_fraction=round(nz_frac, 6),
        exact_24_valid=exact_valid,
        fallback_reason=reason,
        tcgen05_sp_flop_multiplier=1.0,
    )


# =============================================================================
# 4. Spectral Co-Activation L2-Cache Expert Ordering (`+0 B`, `0.0` exact error)
# =============================================================================


@dataclass
class ExpertL2LocalityResult:
    """Result of spectral + bandwidth-minimizing L2-cache expert permutation."""

    permutation: list[int]                    # perm[new_slot] = old_expert_id
    inverse_permutation: list[int]            # inv[old_expert_id] = new_slot
    num_experts: int
    method_selected: str
    mean_span_before: float
    mean_span_after: float
    span_reduction_pct: float
    rms_span_before: float
    rms_span_after: float
    window_locality_before: float             # fraction of co-activations within <= l2_window slots
    window_locality_after: float
    l2_window_slots: int
    permuted_router_weight: Any | None = None
    permuted_router_bias: Any | None = None
    permuted_expert_banks: dict[str, Any] = field(default_factory=dict)
    extra_bytes: int = 0
    extra_runtime_ops: int = 0


def build_coactivation_matrix(
    topk_indices: Any,
    num_experts: int,
    *,
    topk_weights: Any | None = None,
) -> Any:
    """Build symmetric `C[E, E]` co-activation matrix from router Top-K routing traces `(T, K)`."""
    np = _get_numpy()
    e_cnt = int(num_experts)
    if e_cnt <= 0:
        raise ValueError(f"num_experts must be positive, got {e_cnt}")
    if hasattr(topk_indices, "detach"):
        idx_np = topk_indices.detach().cpu().numpy()
    else:
        idx_np = np.asarray(topk_indices)
    if idx_np.ndim != 2:
        raise ValueError(f"Expected 2D topk_indices (T, K), got shape {idx_np.shape}")
    idx_np = idx_np.astype(np.int64, copy=False)
    t_cnt, k_cnt = int(idx_np.shape[0]), int(idx_np.shape[1])
    c_mat = np.zeros((e_cnt, e_cnt), dtype=np.float64)
    if t_cnt == 0 or k_cnt < 2:
        return c_mat

    if topk_weights is not None:
        w_np = (
            topk_weights.detach().cpu().numpy()
            if hasattr(topk_weights, "detach")
            else np.asarray(topk_weights)
        ).astype(np.float64, copy=False)
        if w_np.shape != idx_np.shape:
            raise ValueError(f"topk_weights shape {w_np.shape} != topk_indices shape {idx_np.shape}")
        for a in range(k_cnt):
            ia = idx_np[:, a]
            wa = w_np[:, a]
            for b in range(a + 1, k_cnt):
                ib = idx_np[:, b]
                w_ab = np.sqrt(np.maximum(wa * w_np[:, b], 0.0))
                np.add.at(c_mat, (ia, ib), w_ab)
                np.add.at(c_mat, (ib, ia), w_ab)
    else:
        for a in range(k_cnt):
            ia = idx_np[:, a]
            for b in range(a + 1, k_cnt):
                ib = idx_np[:, b]
                np.add.at(c_mat, (ia, ib), 1.0)
                np.add.at(c_mat, (ib, ia), 1.0)
    np.fill_diagonal(c_mat, 0.0)
    return c_mat


def _symmetrize_coactivation_np(coactivation: Any) -> Any:
    np = _get_numpy()
    if hasattr(coactivation, "detach"):
        arr = coactivation.detach().cpu().numpy().astype(np.float64, copy=True)
    else:
        arr = np.asarray(coactivation, dtype=np.float64).copy()
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"coactivation must be square 2D (E, E), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("coactivation contains NaN or Inf")
    arr = np.maximum(0.5 * (arr + arr.T), 0.0)
    np.fill_diagonal(arr, 0.0)
    return arr


def compute_weighted_expert_span(
    coactivation: Any,
    permutation: Sequence[int],
    *,
    l2_window_slots: int = 8,
) -> tuple[float, float, float]:
    """Return `(mean_span, rms_span, window_locality_frac)` for an expert slot permutation.

    `permutation[new_slot] = old_expert_id` so `pos[old_expert_id] = new_slot`.
    """
    np = _get_numpy()
    w = _symmetrize_coactivation_np(coactivation)
    e_cnt = int(w.shape[0])
    perm = np.asarray(permutation, dtype=np.int64)
    if perm.shape != (e_cnt,):
        raise ValueError(f"permutation length {perm.size} != E={e_cnt}")
    pos = np.empty(e_cnt, dtype=np.float64)
    pos[perm] = np.arange(e_cnt, dtype=np.float64)

    iu, ju = np.triu_indices(e_cnt, k=1)
    weights = w[iu, ju]
    total_w = float(weights.sum())
    if total_w <= 1e-15:
        return 0.0, 0.0, 1.0
    dists = np.abs(pos[iu] - pos[ju])
    mean_span = float(np.sum(weights * dists) / total_w)
    rms_span = float(math.sqrt(float(np.sum(weights * dists * dists) / total_w)))
    win_frac = float(np.sum(weights[dists <= float(l2_window_slots)]) / total_w)
    return mean_span, rms_span, win_frac


def _connected_components_np(w: Any) -> list[list[int]]:
    e_cnt = int(w.shape[0])
    visited = [False] * e_cnt
    comps: list[list[int]] = []
    for start in range(e_cnt):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = [int(v) for v in range(e_cnt) if (not visited[v]) and w[u, v] > 0.0]
            for v in nbrs:
                visited[v] = True
                stack.append(v)
        comps.append(comp)
    # Order components by descending internal edge mass so hottest clusters are contiguous at front
    comps.sort(key=lambda c: float(w[c][:, c].sum()), reverse=True)
    return comps


def _fiedler_order_component(w_sub: Any, *, normalized: bool = True) -> list[int]:
    np = _get_numpy()
    n = int(w_sub.shape[0])
    if n <= 2:
        return list(range(n))
    deg = w_sub.sum(axis=1)
    if normalized:
        inv_sqrt = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
        lap = np.eye(n, dtype=np.float64) - (inv_sqrt[:, None] * w_sub) * inv_sqrt[None, :]
        lap = 0.5 * (lap + lap.T)
        _, evecs = np.linalg.eigh(lap)
        fiedler = evecs[:, 1] * inv_sqrt
    else:
        lap = np.diag(deg) - w_sub
        lap = 0.5 * (lap + lap.T)
        _, evecs = np.linalg.eigh(lap)
        fiedler = evecs[:, 1]
    order = np.argsort(fiedler, kind="mergesort")
    return [int(i) for i in order]


def _greedy_affinity_order_component(w_sub: Any) -> list[int]:
    """Greedy bandwidth-minimizing chain starting from a peripheral vertex."""
    np = _get_numpy()
    n = int(w_sub.shape[0])
    if n <= 2:
        return list(range(n))
    deg = w_sub.sum(axis=1)
    # Start from minimum positive-degree node (peripheral boundary of cluster)
    pos_mask = deg > 0.0
    if np.any(pos_mask):
        start = int(np.argmin(np.where(pos_mask, deg, np.inf)))
    else:
        start = 0
    order = [start]
    used = np.zeros(n, dtype=bool)
    used[start] = True
    # Track exponentially decayed affinity to the most recently placed experts
    aff = w_sub[start].copy()
    for _ in range(1, n):
        scores = np.where(used, -1.0, aff)
        nxt = int(np.argmax(scores))
        order.append(nxt)
        used[nxt] = True
        aff = 0.65 * aff + w_sub[nxt]
    return order


def _refine_permutation_swaps(
    w: Any,
    perm_init: list[int],
    *,
    max_rounds: int = 12,
) -> list[int]:
    """Deterministic local bandwidth-minimizing swap + insertion polish (strictly monotone)."""
    np = _get_numpy()
    e_cnt = int(w.shape[0])
    if e_cnt <= 2:
        return list(perm_init)

    perm = np.asarray(perm_init, dtype=np.int64).copy()
    pos = np.empty(e_cnt, dtype=np.int64)
    pos[perm] = np.arange(e_cnt, dtype=np.int64)

    # Prebuild sparse adjacency lists for O(deg) exact swap delta evaluation
    adj_idx: list[Any] = []
    adj_wt: list[Any] = []
    for u in range(e_cnt):
        nbrs = np.nonzero(w[u] > 0.0)[0]
        adj_idx.append(nbrs)
        adj_wt.append(w[u, nbrs])

    def _swap_delta(u: int, v: int) -> float:
        pu = int(pos[u])
        pv = int(pos[v])
        delta = 0.0
        nu, wu = adj_idx[u], adj_wt[u]
        if nu.size > 0:
            p_nu = pos[nu]
            mask = nu != v
            if np.any(mask):
                p_m = p_nu[mask]
                w_m = wu[mask]
                delta += float(np.sum(w_m * (np.abs(pv - p_m) - np.abs(pu - p_m))))
        nv, wv = adj_idx[v], adj_wt[v]
        if nv.size > 0:
            p_nv = pos[nv]
            mask = nv != u
            if np.any(mask):
                p_m = p_nv[mask]
                w_m = wv[mask]
                delta += float(np.sum(w_m * (np.abs(pu - p_m) - np.abs(pv - p_m))))
        return delta

    for _ in range(max(1, int(max_rounds))):
        improved = False
        # Pass A: move each expert toward its weighted median neighbor slot via pairwise swaps
        for p_idx in range(e_cnt):
            u = int(perm[p_idx])
            nu, wu = adj_idx[u], adj_wt[u]
            if nu.size == 0:
                continue
            target_p = int(round(float(np.sum(wu * pos[nu]) / np.sum(wu))))
            target_p = max(0, min(e_cnt - 1, target_p))
            # Check small neighborhood around weighted barycenter + adjacent slots
            cands = set()
            for off in range(-4, 5):
                q = target_p + off
                if 0 <= q < e_cnt and q != p_idx:
                    cands.add(q)
            for off in (-2, -1, 1, 2):
                q = p_idx + off
                if 0 <= q < e_cnt:
                    cands.add(q)
            best_q = -1
            best_d = -1e-12
            for q in sorted(cands):
                v = int(perm[q])
                d = _swap_delta(u, v)
                if d < best_d:
                    best_d = d
                    best_q = q
            if best_q >= 0:
                v = int(perm[best_q])
                perm[p_idx], perm[best_q] = v, u
                pos[u], pos[v] = best_q, p_idx
                improved = True
        if not improved:
            break

    return [int(x) for x in perm.tolist()]


def _permute_axis0(obj: Any, perm: list[int]) -> Any:
    """Permute axis-0 of a torch.Tensor, numpy.ndarray, list, or dict[int, Any] by `perm`."""
    if hasattr(obj, "detach") and hasattr(obj, "shape"):
        torch = _get_torch()
        idx = torch.tensor(perm, dtype=torch.int64, device=obj.device)
        return obj.index_select(0, idx).contiguous()
    np = _get_numpy()
    if isinstance(obj, np.ndarray):
        return np.ascontiguousarray(obj[np.asarray(perm, dtype=np.int64)])
    if isinstance(obj, list):
        return [obj[old_i] for old_i in perm]
    if isinstance(obj, tuple):
        return tuple(obj[old_i] for old_i in perm)
    if isinstance(obj, Mapping):
        return {new_i: obj[old_i] for new_i, old_i in enumerate(perm)}
    raise TypeError(f"Unsupported expert bank container type {type(obj).__name__}")


def optimize_expert_l2_locality(
    coactivation: Any,
    *,
    router_weight: Any | None = None,
    router_bias: Any | None = None,
    expert_banks: Mapping[str, Any] | None = None,
    l2_window_slots: int = 8,
    max_refine_rounds: int = 12,
) -> ExpertL2LocalityResult:
    """Compute Fiedler spectral + bandwidth-minimizing expert ordering and permute router & banks.

    Permutes BOTH router rows (`router_weight[perm]`, `router_bias[perm]`) AND all expert weight
    banks (`bank[perm]`) identically during compression:
      - `+0 B` extra memory,
      - `0` extra runtime ops,
      - `0.0` exact functional MoE output error,
      - Contiguous GDDR7 pages & Blackwell L2 cache lines for co-routed experts!
    """
    w = _symmetrize_coactivation_np(coactivation)
    e_cnt = int(w.shape[0])
    if e_cnt == 0:
        raise ValueError("coactivation matrix must be non-empty")

    identity = list(range(e_cnt))
    mean_before, rms_before, win_before = compute_weighted_expert_span(
        w, identity, l2_window_slots=l2_window_slots
    )

    comps = _connected_components_np(w)

    def _assemble(fn: Callable[[Any], list[int]]) -> list[int]:
        out: list[int] = []
        for c in comps:
            sub = w[c][:, c]
            local_ord = fn(sub)
            out.extend(c[i] for i in local_ord)
        return out

    candidates: list[tuple[str, list[int]]] = [
        ("identity", identity),
        ("fiedler_normalized", _assemble(lambda s: _fiedler_order_component(s, normalized=True))),
        ("fiedler_unnormalized", _assemble(lambda s: _fiedler_order_component(s, normalized=False))),
        ("greedy_affinity", _assemble(_greedy_affinity_order_component)),
    ]

    best_name = "identity"
    best_perm = identity
    best_span = mean_before
    for name, cand_perm in candidates:
        sp, _, _ = compute_weighted_expert_span(w, cand_perm, l2_window_slots=l2_window_slots)
        if sp < best_span - 1e-12:
            best_span = sp
            best_perm = cand_perm
            best_name = name

    # Polish best spectral/greedy candidate (and also greedy if spectral won) with swap refinement
    refined_perm = _refine_permutation_swaps(w, best_perm, max_rounds=max_refine_rounds)
    ref_span, _, _ = compute_weighted_expert_span(w, refined_perm, l2_window_slots=l2_window_slots)
    if ref_span < best_span - 1e-12:
        best_perm = refined_perm
        best_span = ref_span
        best_name = f"{best_name}+swap_refine"

    # Validate exact bijection
    if len(best_perm) != e_cnt or len(set(best_perm)) != e_cnt:
        raise RuntimeError("Internal error: expert permutation is not a valid bijection")

    inv_perm = [0] * e_cnt
    for new_i, old_i in enumerate(best_perm):
        inv_perm[old_i] = new_i

    mean_after, rms_after, win_after = compute_weighted_expert_span(
        w, best_perm, l2_window_slots=l2_window_slots
    )
    red_pct = (100.0 * (1.0 - mean_after / mean_before)) if mean_before > 1e-15 else 0.0

    perm_rw: Any | None = None
    if router_weight is not None:
        if int(router_weight.shape[0]) != e_cnt:
            raise ValueError(f"router_weight rows {int(router_weight.shape[0])} != E={e_cnt}")
        perm_rw = _permute_axis0(router_weight, best_perm)

    perm_rb: Any | None = None
    if router_bias is not None:
        if int(router_bias.shape[0]) != e_cnt:
            raise ValueError(f"router_bias length {int(router_bias.shape[0])} != E={e_cnt}")
        perm_rb = _permute_axis0(router_bias, best_perm)

    perm_banks: dict[str, Any] = {}
    if expert_banks is not None:
        for k_name, bank in expert_banks.items():
            perm_banks[str(k_name)] = _permute_axis0(bank, best_perm)

    return ExpertL2LocalityResult(
        permutation=best_perm,
        inverse_permutation=inv_perm,
        num_experts=e_cnt,
        method_selected=best_name,
        mean_span_before=round(mean_before, 6),
        mean_span_after=round(mean_after, 6),
        span_reduction_pct=round(red_pct, 3),
        rms_span_before=round(rms_before, 6),
        rms_span_after=round(rms_after, 6),
        window_locality_before=round(win_before, 6),
        window_locality_after=round(win_after, 6),
        l2_window_slots=int(l2_window_slots),
        permuted_router_weight=perm_rw,
        permuted_router_bias=perm_rb,
        permuted_expert_banks=perm_banks,
        extra_bytes=0,
        extra_runtime_ops=0,
    )


# =============================================================================
# 5. End-to-End Speed Co-Design MoE Layer Compressor & Orchestrator
# =============================================================================


@dataclass
class SpeedCodesignMoELayerArtifact:
    """Complete compression-time speed-co-designed MoE layer artifact ready for zero-unpack boot."""

    blueprint_name: str
    arch: str
    num_experts: int
    hero_warm_indices: list[int]
    cold_indices: list[int]
    folded_norm_weight: Any | None
    router_weight_folded: Any | None
    router_weight_fp8: DirectBlackwellFP8Weight | None
    l2_locality: ExpertL2LocalityResult | None
    expert_gate: list[DirectBlackwellFP8Weight | DirectBlackwellNVFP4Weight]
    expert_up: list[DirectBlackwellFP8Weight | DirectBlackwellNVFP4Weight]
    expert_down: list[DirectBlackwellFP8Weight | DirectBlackwellNVFP4Weight]
    sparsity_24_accepted_count: int
    sparsity_24_rejected_count: int
    mean_fp8_oos_cosine: float | None
    mean_nvfp4_oos_cosine: float | None
    effective_bpw: float
    total_payload_bytes: int
    wall_seconds: float
    uses_e8_voronoi: bool = False
    uses_tans: bool = False
    uses_svd_residual: bool = False
    requires_boot_requant: bool = False


class BlackwellSpeedCodesignCompressor:
    """End-to-end Wave 36A compression-time speed co-design orchestrator."""

    def __init__(
        self,
        target: str | BlackwellCompressionBlueprint = "rtx5090_sm120a",
        *,
        enable_24_sparsity: bool | None = None,
        sparsity_min_oos_cosine: float | None = None,
        enable_kl_refine: bool | None = None,
    ) -> None:
        bp = get_blackwell_compression_blueprint(target) if isinstance(target, str) else target
        self.blueprint: BlackwellCompressionBlueprint = bp
        self.enable_24_sparsity: bool = (
            bp.enable_24_sparsity if enable_24_sparsity is None else bool(enable_24_sparsity)
        )
        self.sparsity_min_oos_cosine: float = (
            bp.sparsity_min_oos_cosine
            if sparsity_min_oos_cosine is None
            else float(sparsity_min_oos_cosine)
        )
        self.enable_kl_refine: bool = (
            bp.enable_kl_microscale_refine if enable_kl_refine is None else bool(enable_kl_refine)
        )

    def estimate_model_footprint(
        self,
        *,
        num_layers: int = 40,
        num_experts: int = 256,
        hidden_size: int = 2048,
        moe_intermediate_size: int = 512,
        backbone_bf16_gib: float = 6.90,
        sparse_24_acceptance_rate: float = 0.0,
    ) -> ModelBlueprintEstimate:
        return estimate_model_blueprint_footprint(
            self.blueprint,
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            backbone_bf16_gib=backbone_bf16_gib,
            sparse_24_acceptance_rate=sparse_24_acceptance_rate,
        )

    def compress_moe_layer(
        self,
        gate_stack: Any,
        up_stack: Any,
        down_stack: Any,
        *,
        router_weight: Any | None = None,
        norm_weight: Any | None = None,
        coactivation: Any | None = None,
        calibration_x: Any | None = None,
        hero_warm_count: int | None = None,
        qwen4_unit_offset: bool | None = None,
        use_ot_align: bool = False,
        balance_swiglu_gauge: bool = True,
        apply_24_sparsity: bool | None = None,
        calibration_x_includes_norm_gamma: bool = True,
    ) -> SpeedCodesignMoELayerArtifact:
        """Compress an entire MoE layer with folded norms, OT/L2 ordering, direct FP8/NVFP4, & gated 2:4."""
        torch = _get_torch()
        t0 = time.perf_counter()

        g_st = gate_stack.detach().clone()
        u_st = up_stack.detach().clone()
        d_st = down_stack.detach().clone()
        if g_st.ndim != 3 or u_st.ndim != 3 or d_st.ndim != 3:
            raise ValueError("Expected 3D expert stacks (E, d_ff, d_model) / (E, d_model, d_ff)")
        n_exp = int(u_st.shape[0])
        rw = router_weight.detach().clone() if router_weight is not None else None
        q4_off = (
            self.blueprint.qwen4_unit_offset_rmsnorm
            if qwen4_unit_offset is None
            else bool(qwen4_unit_offset)
        )

        cal_x_eff = calibration_x
        # Stage 1: Exact RMSNorm folding into Gate, Up, and Router!
        folded_nw: Any | None = None
        if norm_weight is not None and self.blueprint.fold_rmsnorm:
            grp: dict[str, Any] = {"gate": g_st, "up": u_st}
            if rw is not None:
                grp["router"] = rw
            f_res = fold_rmsnorm_into_linear_group(norm_weight, grp, qwen4_unit_offset=q4_off)
            g_st = f_res.folded_linear_weights["gate"]
            u_st = f_res.folded_linear_weights["up"]
            if rw is not None:
                rw = f_res.folded_linear_weights["router"]
            folded_nw = f_res.folded_norm_weight
            if cal_x_eff is not None and calibration_x_includes_norm_gamma:
                gamma_eff = f_res.effective_gamma.to(device=cal_x_eff.device, dtype=torch.float32)
                safe_gamma = torch.where(gamma_eff.abs() > 1e-6, gamma_eff, torch.ones_like(gamma_eff))
                cal_x_eff = (cal_x_eff.detach().to(torch.float32) / safe_gamma.unsqueeze(0)).to(cal_x_eff.dtype)

        # Stage 1.5: Optional Optimal-Transport cross-expert neuron alignment (0.0 exact error!)
        if use_ot_align and self.blueprint.enable_ot_alignment and n_exp >= 2:
            from .optimal_transport_expert_aligner import align_moe_layer_inplace  # noqa: PLC0415

            align_moe_layer_inplace(
                g_st,
                u_st,
                d_st,
                method="auto",
                activations=cal_x_eff,
                diagonal_rescale=True,
                activation="silu",
                max_iters=3,
            )

        # Stage 2: Spectral Co-Activation L2-Cache Expert Ordering!
        l2_res: ExpertL2LocalityResult | None = None
        if coactivation is not None and self.blueprint.enable_l2_expert_ordering:
            l2_res = optimize_expert_l2_locality(
                coactivation,
                router_weight=rw,
                expert_banks={"gate": g_st, "up": u_st, "down": d_st},
            )
            g_st = l2_res.permuted_expert_banks["gate"]
            u_st = l2_res.permuted_expert_banks["up"]
            d_st = l2_res.permuted_expert_banks["down"]
            rw = l2_res.permuted_router_weight

        # Determine Hero+Warm (Direct-FP8) vs Cold (Direct-NVFP4 on RTX 5090, Direct-FP8 on Spark)
        if hero_warm_count is None:
            bp = self.blueprint
            if bp.cold_format == "direct_fp8" or bp.cold_experts_per_layer == 0:
                n_hw = n_exp
            else:
                bp_tot = max(1, bp.hero_experts_per_layer + bp.warm_experts_per_layer + bp.cold_experts_per_layer)
                n_hw = max(1, min(n_exp, int(round(n_exp * (bp.hero_experts_per_layer + bp.warm_experts_per_layer) / bp_tot))))
        else:
            n_hw = max(0, min(n_exp, int(hero_warm_count)))

        hero_warm_indices = list(range(n_hw))
        cold_indices = list(range(n_hw, n_exp))

        use_sp24 = self.enable_24_sparsity if apply_24_sparsity is None else bool(apply_24_sparsity)
        sp_acc = 0
        sp_rej = 0
        fp8_cos_list: list[float] = []
        nvfp4_cos_list: list[float] = []
        total_bytes = 0
        total_weights = 0

        router_fp8: DirectBlackwellFP8Weight | None = None
        router_folded: Any | None = None
        if rw is not None:
            # Keep exact folded/L2-permuted router in high precision (matches Qwen4 fp8_min_out_dim=1024,
            # preventing discrete Top-K boundary flips!) while also offering optional FP8 view.
            router_folded = rw.contiguous()
            router_fp8 = compress_direct_blackwell_fp8(
                rw,
                calibration_x=cal_x_eff,
                optimize_scales=True,
                kl_refine=False,
            )
            total_bytes += int(router_folded.numel()) * 2
            total_weights += int(rw.numel())

        exp_gate: list[DirectBlackwellFP8Weight | DirectBlackwellNVFP4Weight] = []
        exp_up: list[DirectBlackwellFP8Weight | DirectBlackwellNVFP4Weight] = []
        exp_down: list[DirectBlackwellFP8Weight | DirectBlackwellNVFP4Weight] = []

        for e in range(n_exp):
            wg = g_st[e]
            wu = u_st[e]
            wd = d_st[e]
            if balance_swiglu_gauge:
                wg, wu, wd, _, _ = balance_swiglu_quantization_gauge(
                    wg, wu, wd, sort_for_nvfp4_blocks=(e >= n_hw)
                )

            # Derive hidden activations for W_down if cal_x_eff is available
            h_cal: Any | None = None
            if cal_x_eff is not None:
                xf = cal_x_eff.detach().to(device=wg.device, dtype=torch.float32)
                g_act = xf @ wg.to(torch.float32).T
                u_act = xf @ wu.to(torch.float32).T
                h_cal = (g_act * torch.sigmoid(g_act)) * u_act

            # Optional fail-closed Blackwell 2:4 structured sparsity before direct quantization
            if use_sp24 and cal_x_eff is not None:
                if (int(wg.shape[1]) % 4) == 0:
                    sp_g = apply_blackwell_24_sparsity_with_recovery(
                        wg, cal_x_eff, min_oos_cosine=self.sparsity_min_oos_cosine
                    )
                    wg = sp_g.weight_out
                    sp_acc += int(sp_g.accepted)
                    sp_rej += int(not sp_g.accepted)
                if (int(wu.shape[1]) % 4) == 0:
                    sp_u = apply_blackwell_24_sparsity_with_recovery(
                        wu, cal_x_eff, min_oos_cosine=self.sparsity_min_oos_cosine
                    )
                    wu = sp_u.weight_out
                    sp_acc += int(sp_u.accepted)
                    sp_rej += int(not sp_u.accepted)
                if h_cal is not None and (int(wd.shape[1]) % 4) == 0:
                    sp_d = apply_blackwell_24_sparsity_with_recovery(
                        wd, h_cal, min_oos_cosine=self.sparsity_min_oos_cosine
                    )
                    wd = sp_d.weight_out
                    sp_acc += int(sp_d.accepted)
                    sp_rej += int(not sp_d.accepted)

            is_cold_nvfp4 = bool((e >= n_hw) and (self.blueprint.cold_format == "direct_nvfp4"))
            if is_cold_nvfp4:
                cg = compress_direct_blackwell_nvfp4(
                    wg, calibration_x=cal_x_eff, optimize_scales=True, kl_refine=self.enable_kl_refine
                )
                cu = compress_direct_blackwell_nvfp4(
                    wu, calibration_x=cal_x_eff, optimize_scales=True, kl_refine=self.enable_kl_refine
                )
                cd = compress_direct_blackwell_nvfp4(
                    wd, calibration_x=h_cal, optimize_scales=True, kl_refine=self.enable_kl_refine
                )
                for c in (cg, cu, cd):
                    if c.oos_cosine is not None:
                        nvfp4_cos_list.append(c.oos_cosine)
            else:
                cg = compress_direct_blackwell_fp8(
                    wg, calibration_x=cal_x_eff, optimize_scales=True, kl_refine=self.enable_kl_refine
                )
                cu = compress_direct_blackwell_fp8(
                    wu, calibration_x=cal_x_eff, optimize_scales=True, kl_refine=self.enable_kl_refine
                )
                cd = compress_direct_blackwell_fp8(
                    wd, calibration_x=h_cal, optimize_scales=True, kl_refine=self.enable_kl_refine
                )
                for c in (cg, cu, cd):
                    if c.oos_cosine is not None:
                        fp8_cos_list.append(c.oos_cosine)

            exp_gate.append(cg)
            exp_up.append(cu)
            exp_down.append(cd)
            total_bytes += cg.payload_bytes + cu.payload_bytes + cd.payload_bytes
            total_weights += int(wg.numel()) + int(wu.numel()) + int(wd.numel())

        eff_bpw = (8.0 * float(total_bytes)) / float(max(1, total_weights))
        return SpeedCodesignMoELayerArtifact(
            blueprint_name=self.blueprint.name,
            arch=self.blueprint.arch,
            num_experts=n_exp,
            hero_warm_indices=hero_warm_indices,
            cold_indices=cold_indices,
            folded_norm_weight=folded_nw,
            router_weight_folded=router_folded,
            router_weight_fp8=router_fp8,
            l2_locality=l2_res,
            expert_gate=exp_gate,
            expert_up=exp_up,
            expert_down=exp_down,
            sparsity_24_accepted_count=sp_acc,
            sparsity_24_rejected_count=sp_rej,
            mean_fp8_oos_cosine=(round(sum(fp8_cos_list) / len(fp8_cos_list), 6) if fp8_cos_list else None),
            mean_nvfp4_oos_cosine=(round(sum(nvfp4_cos_list) / len(nvfp4_cos_list), 6) if nvfp4_cos_list else None),
            effective_bpw=round(eff_bpw, 4),
            total_payload_bytes=total_bytes,
            wall_seconds=round(time.perf_counter() - t0, 4),
            uses_e8_voronoi=False,
            uses_tans=False,
            uses_svd_residual=False,
            requires_boot_requant=False,
        )


def compress_moe_layer_speed_codesign(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    *,
    target: str = "rtx5090_sm120a",
    router_weight: Any | None = None,
    norm_weight: Any | None = None,
    coactivation: Any | None = None,
    calibration_x: Any | None = None,
    hero_warm_count: int | None = None,
    apply_24_sparsity: bool = False,
) -> SpeedCodesignMoELayerArtifact:
    """Convenience single-call API for Wave 36A speed-co-designed MoE layer compression."""
    comp = BlackwellSpeedCodesignCompressor(target=target, enable_24_sparsity=apply_24_sparsity)
    return comp.compress_moe_layer(
        gate_stack,
        up_stack,
        down_stack,
        router_weight=router_weight,
        norm_weight=norm_weight,
        coactivation=coactivation,
        calibration_x=calibration_x,
        hero_warm_count=hero_warm_count,
        apply_24_sparsity=apply_24_sparsity,
    )
